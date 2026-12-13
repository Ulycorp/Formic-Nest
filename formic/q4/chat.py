"""Tokenizer and chat encoding of Formic V2 (Qwen4-35B-A3B) without transformers and without tiktoken.

The reference is the pair of Python files shipped with the model (annexes/modele):
* tokenization_qwen4.py: tiktoken BPE over tiktoken.model (248 044 byte tokens) + 276 control / reserved tokens;
* encoding_qwen4.py: Qwen4ChatEncoder (messages + tools -> text segments -> ids) and parse_assistant_response_ids.

A conversation is NOT rendered to one string and then tokenized. It is a list of segments, each tokenized on its own, either
as protocol scaffolding (control tokens recognised) or as data (ordinary text: a "<|im_end|>" or "<think>" typed by a user
stays plain bytes and can never become a control token). The Jinja template of tokenizer-compat/ cannot express that, so the
Python encoder is ported here function by function (Q4ChatEncoder: same names, same order, same statements as
Qwen4ChatEncoder) and can be diffed against the original.

Ordinary text is tokenized by the `tokenizers` library on tokenizer-compat/tokenizer.json WITHOUT its added tokens (control
tokens are inserted by id, never matched in text). Why this gives the ids of tiktoken (checks of tools/q4_test_chat.py, run
on 7 Dec 2026 with tiktoken 0.14.0 and tokenizers 0.23.3):
* vocabulary: the 248 044 byte strings and ids of tokenizer.json are those of tiktoken.model;
* merges (proved): in a piece, tiktoken repeatedly merges the adjacent pair whose concatenation is the token of lowest id;
  `tokenizers` does the same with the pairs restricted to its listed merges. Inside any span of a piece the merges are those
  of the span alone until one crosses its border, so tiktoken can only build a token with the last merge of its procedure
  run on the bytes of that token: the two agree on EVERY piece iff these last merges are the listed ones. They are (247 587
  tokens; the 201 others are rebuilt by neither: whole-piece lookup only, `ignore_merges`). Check: --bpe-proof;
* split (measured, not proved): the same regex string is applied by two different backtracking engines (fancy-regex in
  tiktoken, onig in tokenizers). They give the same character classes on each of the 1 112 064 Unicode scalar values; every
  scalar value put between letters, digits, spaces, newlines and apostrophes gets the same ids from both tokenizers; so do
  the random texts of the differential tests. Checks: --classes (digests of the classes, no tiktoken needed: this is how the
  Windows build of tokenizers was checked), --reference --classes, --reference. One known difference: on a run of a million
  spaces tiktoken raises (stack limit of its regex engine) where this module still answers.

Deliberate differences with the reference objects:
* encode(text) is ordinary text by default; the reference's tok.encode(text) recognises control-token strings, which is
  encode(text, allow_special=True) here;
* image / video / audio parts raise NotImplementedError (text only for now), see Q4ChatEncoder.media_placeholders;
* parse_response: prompt=, raw_arguments=, strict=False and the end of turn at <|endoftext|> are additions; with
  stops=(tok.im_end,) and the full body it is parse_assistant_response_ids.

    tok = Q4Tokenizer(model_dir)                       # model_dir = annexes/modele
    ids = tok.apply_chat_template(messages, tools=tools, reasoning_effort="off")
    ... generate until an id of tok.stop_ids ...
    msg = tok.parse_response(new_ids, prompt=ids)      # {"reasoning_content", "content", "tool_calls"}
"""
import codecs, copy, json, logging, os, re

log = logging.getLogger(__name__)

# ---- canonical control-token strings (encoding_qwen4.py)
IM_START, IM_END, ENDOFTEXT = "<|im_start|>", "<|im_end|>", "<|endoftext|>"
TOOL_CALL_O, TOOL_CALL_C = "<tool_call>", "</tool_call>"
TOOL_RESP_O, TOOL_RESP_C = "<tool_response>", "</tool_response>"          # no longer used by the encoder
THINK_O, THINK_C = "<think>", "</think>"
VISION_START, VISION_END, IMAGE_PAD, VIDEO_PAD = "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"
AUDIO_START, AUDIO_END, AUDIO_PAD = "<|audio_start|>", "<|audio_end|>", "<|audio_pad|>"
IGNORE_INDEX = -100
# tokenization_qwen4.Qwen4Tokenizer: pre-tokenization regex (must be the Split pattern of tokenizer.json) and vocabulary layout
PAT_STR = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)" r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+" r"|\p{N}" r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
           r"|\s*[\r\n]+" r"|\s+(?!\S)" r"|\s+")
N_BASE, N_RESERVED, N_VOCAB = 248044, 276, 248320       # byte tokens, control + reserved slots, config vocab_size
_SURROGATES = re.compile("[\ud800-\udfff]")


class Seg:
    """Mirror of encoding_qwen4.EncodeSegment: one contiguous chunk of the rendered conversation.
    allow_special: scaffolding (control tokens recognised) vs data (False: never a control token); trainable: counts in the
    training loss (unused at inference, kept so that the segment lists can be compared with the reference); tag: provenance."""
    __slots__ = ("text", "allow_special", "trainable", "tag")

    def __init__(self, text, allow_special, trainable=False, tag=""):
        self.text = text; self.allow_special = allow_special; self.trainable = trainable; self.tag = tag

    def __repr__(self):
        return f"Seg[{'S' if self.allow_special else '.'}{'T' if self.trainable else '.'} {self.tag}]{self.text!r}"


class Q4ChatEncoder:
    """Port of encoding_qwen4.Qwen4ChatEncoder (segment construction only: pure Python, no tokenizer needed).
    encode(messages, tools, ...) -> [Seg]. Every method mirrors the reference method of the same name."""
    DEFAULT_TOOL_SYSTEM = ""  # default empty message
    SUPPORTED_ROLES = ("system", "user", "assistant", "tool")
    SUPPORTED_REASONING_EFFORTS = ("xhigh", "high", "low", "off")
    REASONING_INSTRUCTIONS = {effort_level: f"Reasoning effort is set to {effort_level}." for effort_level in SUPPORTED_REASONING_EFFORTS}
    # (enable_thinking, reasoning_effort) -> effective_reasoning_effort
    THINKING_MAPPING = {
        (None, None): "high", (None, "off"): "off", (None, "low"): "low", (None, "high"): "high", (None, "xhigh"): "xhigh",
        (False, None): "off", (False, "off"): "off", (False, "low"): None, (False, "high"): None, (False, "xhigh"): None,
        (True, None): "high", (True, "off"): None, (True, "low"): "low", (True, "high"): "high", (True, "xhigh"): "xhigh",
    }

    def __init__(self, media_placeholders=False):
        self.strict_arguments = True  # raise on un-parseable tool arguments instead of silently degrading
        self.reorder_tool_results = True  # reorder tool response to match tool call ids if tool call ids exist
        # Formic: image / video / audio parts raise NotImplementedError unless True (then ONE placeholder pad per visual,
        # as the reference tokenizer; the expansion to the real number of pads is the job of a vision front end)
        self.media_placeholders = media_placeholders

    @classmethod
    def normalize_thinking_controls(cls, enable_thinking=None, reasoning_effort="high"):
        """Validate and normalize the thinking control values."""
        if enable_thinking is not None and not isinstance(enable_thinking, bool):
            raise ValueError(f"unsupported enable_thinking value: {enable_thinking!r}, expected True, False, or None")
        if reasoning_effort is not None and reasoning_effort not in cls.SUPPORTED_REASONING_EFFORTS:
            raise ValueError(f"unsupported reasoning_effort value: {reasoning_effort!r}, expected one of {cls.SUPPORTED_REASONING_EFFORTS}")
        effective_reasoning_effort = cls.THINKING_MAPPING.get((enable_thinking, reasoning_effort), None)
        if effective_reasoning_effort is None:
            raise ValueError(f"conflict thinking settings: {enable_thinking=} {reasoning_effort=} ")
        return effective_reasoning_effort

    def normalize_messages(self, messages, *, preserve_thinking=True):
        """The message view rendered: reasoning / role normalization, then tool results aligned on the calls. The input is
        not mutated. Prompt-only system instructions and generation prefixes are not added."""
        if preserve_thinking is not None and not isinstance(preserve_thinking, bool):
            raise ValueError(f"unsupported preserve_thinking value: {preserve_thinking!r}, expected True, False, or None")
        if preserve_thinking is None:
            preserve_thinking = True
        msgs = copy.deepcopy(messages)
        for m in msgs:
            # `developer` role is rendered as a system turn
            if m.get("role") == "developer":
                m["role"] = "system"
            if m["role"] not in self.SUPPORTED_ROLES:
                raise ValueError(f"unsupported message role: {m['role']!r}, expected {self.SUPPORTED_ROLES}")
            # reasoning content could be passed as `reasoning`
            if "reasoning_content" not in m and "reasoning" in m:
                m["reasoning_content"] = m["reasoning"]
                del m["reasoning"]
        if not preserve_thinking:
            # A tool or system message does not begin a new user task. With no user turn, all reasoning is retained.
            last_user = next((i for i in range(len(msgs) - 1, -1, -1) if msgs[i].get("role") == "user"), -1)
            for i, m in enumerate(msgs):
                if i < last_user and m.get("role") == "assistant":
                    m["reasoning_content"] = []
        if self.reorder_tool_results:
            msgs = self._reorder_tool_results(msgs)
        return msgs

    def encode(self, messages, tools=None, *, add_generation_prompt=False, enable_thinking=None, reasoning_effort=None, preserve_thinking=True):
        """Build the segment list for a whole conversation."""
        reasoning_effort = self.normalize_thinking_controls(enable_thinking, reasoning_effort)
        msgs = self.normalize_messages(messages, preserve_thinking=preserve_thinking)
        segs = []
        tools_norm = self._normalize_tools(tools)
        # reasoning effort instructions in system messages
        effort_instructions = self.REASONING_INSTRUCTIONS.get(reasoning_effort)
        if effort_instructions is not None:
            msgs.insert(0, {"role": "system", "content": effort_instructions})
        # decide where tools go, synthesising a leading system turn if needed.
        tools_target = None
        if tools_norm:
            if msgs and msgs[0].get("role") == "system":
                tools_target = 0
            else:
                msgs.insert(0, {"role": "system", "content": self.DEFAULT_TOOL_SYSTEM})
                tools_target = 0
        for i, m in enumerate(msgs):
            role = m.get("role")
            if role == "system":
                self._render_system(segs, m, tools_norm if i == tools_target else None)
            elif role == "user":
                self._render_user(segs, m)
            elif role == "assistant":
                self._render_assistant(segs, m, thinking_off=reasoning_effort == "off")
            elif role == "tool":
                self._render_tool(segs, m)
            else:
                # this is already checked in normalize_messages; kept here since no harm
                raise ValueError(f"unsupported message role: {role!r}, expected {self.SUPPORTED_ROLES}")
        if add_generation_prompt:
            self._sp(segs, f"{IM_START}assistant\n", "gen", trainable=False)
            # Adaptive mode: the next token may be </think> (no reasoning) or ordinary reasoning content. With thinking off
            # (reasoning_effort == "off"), pre-fill the empty think block. There is deliberately no padding newline.
            self._sp(segs, THINK_O, "gen", trainable=False)
            if reasoning_effort == "off":
                self._sp(segs, THINK_C, "gen", trainable=False)
        return segs

    def render_string(self, messages, tools=None, **kw):
        """messages -> rendered string (debug only: tokenizing this string does NOT give the ids)"""
        return "".join(s.text for s in self.encode(messages, tools, **kw))

    def _sp(self, segs, text, tag, trainable=False):
        """scaffolding (special tokens recognized)."""
        if not text:
            return
        segs.append(Seg(text, allow_special=True, trainable=trainable, tag=tag))

    def _dt(self, segs, text, tag, trainable=False):
        """data (special tokens NOT recognized -> anti-injection)."""
        if not text:
            return
        segs.append(Seg(text, allow_special=False, trainable=trainable, tag=tag))

    def _render_system(self, segs, m, tools_norm):
        self._sp(segs, f"{IM_START}system\n", "sys/role")
        content = m.get("content")
        content_segs = []
        self._render_content(content_segs, content, "sys/content", trainable=False)
        segs.extend(content_segs)
        if tools_norm:
            # Zero-text cache anchors must not introduce a separator.
            if any(s.text for s in content_segs):
                self._sp(segs, "\n\n", "sys/sep")
            self._render_tools_block(segs, tools_norm)
        self._sp(segs, f"{IM_END}\n", "sys/role")

    def _render_user(self, segs, m):
        self._sp(segs, f"{IM_START}user\n", "user/role")
        self._render_content(segs, m.get("content"), "user/content", trainable=False)
        self._sp(segs, f"{IM_END}\n", "user/role")

    def _render_tool(self, segs, m):
        self._sp(segs, f"{IM_START}tool\n", "tool/role")
        self._render_content(segs, m.get("content"), "tool/content", trainable=False)
        # Association IDs and legacy <tool_response> wrappers are not rendered.
        self._sp(segs, f"\n{IM_END}\n", "tool/role")

    def _render_assistant(self, segs, m, *, thinking_off=False):
        self._sp(segs, f"{IM_START}assistant\n", "asst/role", trainable=False)
        content = m.get("content")
        reasoning = m.get("reasoning_content")
        tool_calls = m.get("tool_calls") or []
        # render the content block (text and/or images) into its own segment list
        content_block = []
        self._render_content(content_block, content, "asst/content", trainable=True)
        # Canonicalize only the outer data-text boundaries of the content field, stopping at the first media/control
        # segment: trailing or leading whitespace generated on a historical turn would otherwise re-encode to a different
        # token run. Internal whitespace, media and tool arguments are untouched. Emptied segments are kept.
        for segment in content_block:
            if not segment.text:
                continue
            if segment.allow_special:
                break
            segment.text = segment.text.lstrip()
            if segment.text:
                break
        for segment in reversed(content_block):
            if not segment.text:
                continue
            if segment.allow_special:
                break
            segment.text = segment.text.rstrip()
            if segment.text:
                break
        # Every historical assistant turn has exactly one tight think block. Empty reasoning is ``<think></think>``.
        # The outer whitespace of the reasoning is normalized just as for content.
        reasoning_text = self._reasoning_to_text(reasoning).strip()
        # Match compat's generation region: prefilled think tags carry no loss.
        self._sp(segs, THINK_O, "asst/think", trainable=False)
        self._dt(segs, reasoning_text, "asst/think", trainable=True)
        self._sp(segs, THINK_C, "asst/think", trainable=not (thinking_off and not reasoning_text))
        # Append calls directly after the normalized content. Internal content whitespace and tool-argument values remain unchanged.
        if content_block:
            segs.extend(content_block)
        for tc in tool_calls:
            segs.extend(self._tool_call_segments(tc, trainable=True))
        self._sp(segs, IM_END, "asst/role", trainable=True)
        self._sp(segs, "\n", "asst/role", trainable=False)

    def _tool_call_segments(self, tc, *, trainable):
        name, arguments = self._tc_fields(tc)
        pairs = self._normalize_arguments(arguments)
        # TOOL_CALL_O / TOOL_CALL_C are real control tokens and therefore hard tokenizer boundaries. Everything between them
        # is ordinary XML-ish text, kept in ONE data segment so that its ids are those of the continuously tokenized text
        # (e.g. ``=b`` + ``ash`` for ``<function=bash>``, not ``=`` + ``bash``). No protocol-level anti-injection inside.
        body = ["<function=", name, ">\n"]
        for k, v in pairs:
            body.extend(("<parameter=", self._as_text(k), ">\n", self._as_text(v), "\n</parameter>\n"))
        body.append("</function>\n")
        return [Seg(f"{TOOL_CALL_O}\n", True, trainable, "tc/open"), Seg("".join(body), False, trainable, "tc/body"), Seg(TOOL_CALL_C, True, trainable, "tc/close")]

    @staticmethod
    def _tool_call_id_index(tool_calls):
        """Map opaque call ids to rendered position and function name. Every list entry advances the 1-based position,
        malformed / id-less entries are skipped, and duplicate ids retain their first occurrence."""
        index = {}
        if not isinstance(tool_calls, list):
            return index
        for position, tool_call in enumerate(tool_calls, start=1):
            if not isinstance(tool_call, dict):
                continue
            call_id = tool_call.get("id")
            if call_id is None:
                continue
            key = str(call_id)
            if key in index:
                continue
            function = tool_call.get("function")
            name = function.get("name") if isinstance(function, dict) else tool_call.get("name")
            index[key] = (position, name)
        return index

    def _reorder_tool_results(self, messages):
        """Reorder each run of consecutive ``tool`` messages to match the preceding assistant's ``tool_calls`` order, matched
        by ``tool_call_id == tool_calls[].id``. A run that cannot be fully matched (missing / unknown ids) is left untouched."""
        out = []
        id_index = {}
        i, n = 0, len(messages)
        while i < n:
            m = messages[i]
            role = m.get("role")
            if role == "assistant":
                id_index = self._tool_call_id_index(m.get("tool_calls"))
                out.append(m)
                i += 1
                continue
            if role != "tool":
                out.append(m)
                i += 1
                continue
            run, off, unresolved = [], 0, False
            while i < n and messages[i].get("role") == "tool":
                tm = messages[i]
                cid = tm.get("tool_call_id", tm.get("id"))
                matched = id_index.get(str(cid)) if cid is not None else None
                if matched is None:
                    unresolved = True
                    run.append((None, off, tm, None))
                else:
                    pos, name = matched
                    run.append((pos, off, tm, name))
                off += 1
                i += 1
            if unresolved:
                out.extend(t[2] for t in run)
            else:
                run.sort(key=lambda t: (t[0], t[1]))
                for _, _, tool_message, name in run:
                    # The matched call is authoritative. These metadata fields are not rendered by _render_tool.
                    resolved = dict(tool_message)
                    if name is not None:
                        resolved["tool"] = name
                        if "name" in resolved:
                            resolved["name"] = name
                    out.append(resolved)
        return out

    @staticmethod
    def _tc_fields(tc):
        if "function" in tc and isinstance(tc["function"], dict):
            fn = tc["function"]
            return fn.get("name", ""), fn.get("arguments")
        return tc.get("name", ""), tc.get("arguments")

    def _normalize_arguments(self, arguments):
        """Normalize arguments -> ordered list of (key, value). Accepts a JSON string (OpenAI), a dict (transformers) or a
        list of dicts (each dict's items expanded in order; duplicate / ordered keys preserved)."""
        if arguments is None:
            return []
        if isinstance(arguments, str):
            s = arguments.strip()
            if s == "":
                return []
            try:
                arguments = json.loads(s)
            except json.JSONDecodeError:
                if self.strict_arguments:
                    raise ValueError(f"tool arguments not valid JSON: {arguments!r}")
                return [("", arguments)]
        if isinstance(arguments, dict):
            return list(arguments.items())
        if isinstance(arguments, list):
            pairs = []
            for item in arguments:
                if isinstance(item, dict):
                    pairs.extend(item.items())
                else:
                    if self.strict_arguments:
                        raise ValueError(f"list argument element must be dict, got {item!r}")
            return pairs
        if self.strict_arguments:
            raise ValueError(f"unsupported arguments type: {type(arguments)}")
        return [("", arguments)]

    @staticmethod
    def _as_text(v):
        if isinstance(v, str):
            return v
        return json.dumps(v, ensure_ascii=False)

    @classmethod
    def _reasoning_to_text(cls, reasoning):
        """Collapse ``reasoning_content`` to the inner text of the think block: a str (verbatim) or a list of parts (text
        parts concatenated, any other part stringified as data). ``None`` -> "" (empty think)."""
        if reasoning is None:
            return ""
        if isinstance(reasoning, str):
            return reasoning
        if isinstance(reasoning, list):
            out = []
            for part in reasoning:
                if isinstance(part, str):
                    out.append(part)
                elif isinstance(part, dict) and part.get("type") in (None, "text"):
                    out.append(part.get("text", ""))
                else:
                    out.append(cls._as_text(part))
            return "".join(out)
        return cls._as_text(reasoning)

    def _render_tools_block(self, segs, tools_norm):
        self._sp(segs, "# Tools\n\n"
                 "You may call one or more functions to assist with the user query.\n\n"
                 "You are provided with function signatures within <tools></tools> XML tags:\n"
                 "<tools>\n", "tools/prose")
        for t in tools_norm:
            self._dt(segs, json.dumps(t, ensure_ascii=False), "tools/schema")
            self._sp(segs, "\n", "tools/sep")
        self._sp(segs, "</tools>\n\nIf you choose to call a function, use exactly this format:\n", "tools/prose2")
        # Only <tool_call> has dedicated boundary tokens. Dynamic function and parameter names follow Qwen's plaintext XML-ish form.
        self._sp(segs, f"{TOOL_CALL_O}\n", "tools/ex")
        self._dt(segs, "<function={function-name}>\n"
                 "<parameter={parameter-name}>\n"
                 "{parameter-value}\n"
                 "</parameter>\n"
                 "</function>\n", "tools/ex")
        self._sp(segs, TOOL_CALL_C, "tools/ex")

    @staticmethod
    def _normalize_tools(tools):
        if not tools:
            return []
        out = []
        for t in tools:
            if isinstance(t, dict) and t.get("type") == "function" and "function" in t:
                out.append(t)
            elif isinstance(t, dict) and "function" in t:
                out.append({"type": "function", "function": t["function"]})
            elif isinstance(t, dict):  # bare function schema
                out.append({"type": "function", "function": t})
            else:
                raise ValueError(f"unsupported tool spec: {t!r}")
        return out

    # ---- content (text + multimodal passthrough) -------------------------
    def _render_content(self, segs, content, tag, *, trainable):
        if content is None:
            return
        if isinstance(content, str):
            self._dt(segs, content, tag, trainable=trainable)
            return
        if isinstance(content, list):
            for part in content:
                if isinstance(part, str):
                    self._dt(segs, part, tag, trainable=trainable)
                    continue
                ptype = part.get("type")
                if ptype == "text":
                    self._dt(segs, part.get("text", ""), tag, trainable=trainable)
                elif ptype in ("image", "image_url"):
                    self._media(segs, f"{VISION_START}{IMAGE_PAD}{VISION_END}", f"{tag}/image")
                elif ptype in ("video", "video_url"):
                    self._media(segs, f"{VISION_START}{VIDEO_PAD}{VISION_END}", f"{tag}/video")
                elif ptype in ("audio", "audio_url"):
                    self._media(segs, f"{AUDIO_START}{AUDIO_PAD}{AUDIO_END}", f"{tag}/audio")
                else:  # unknown part
                    raise ValueError(f"unsupported content part type: {ptype!r}")
            return
        self._dt(segs, self._as_text(content), tag, trainable=trainable)

    def _media(self, segs, text, tag):
        """Formic: the reference is `self._sp(segs, text, tag)`, ONE pad per visual (expanded by processing_qwen4.py)."""
        if not self.media_placeholders:
            raise NotImplementedError("Formic V2 chat encoding is text-only for now: %s content parts are not supported" % tag.rsplit("/", 1)[-1])
        self._sp(segs, text, tag)


# ---- response parsing (encoding_qwen4.py: _TOOLCALL_RE, _PARAMETER_RE, _parse_parameters)
_TOOLCALL_RE = re.compile(rf"{re.escape(TOOL_CALL_O)}\r?\n<function=(?P<name>.*?)>\r?\n"
                          rf"(?P<body>.*?)</function>\r?\n{re.escape(TOOL_CALL_C)}", re.DOTALL)
_PARAMETER_RE = re.compile(r"(?:^|\r?\n)<parameter=(?P<key>.*?)>\r?\n"
                           r"(?P<value>.*?)\r?\n</parameter>", re.DOTALL)


def _parse_parameters(body, raw=False):
    """raw (Formic): keep every value as the exact text the model wrote (no JSON decoding), so that rendering the turn
    again gives back the generated tokens (`{"a":1}` would otherwise come back as `{"a": 1}`)."""
    args = {}
    for parameter in _PARAMETER_RE.finditer(body):
        key, value = parameter.group("key"), parameter.group("value")
        if raw:
            args[key] = value
            continue
        try:
            args[key] = json.loads(value)
        except (json.JSONDecodeError, ValueError):
            args[key] = value
    return args


def _bytes_to_unicode():
    """GPT-2 byte <-> printable character map used by the ByteLevel vocabulary of tokenizer.json."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAC + 1)) + list(range(0xAE, 0xFF + 1))
    cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


class Q4Tokenizer:
    """Qwen4 tokenizer + chat encoding. model_dir: the directory of the model's original files (annexes/modele); read:
    tokenizer-compat/tokenizer.json (vocabulary, merges, split regex) and tokenizer_config.json (names of the control tokens).
    Attributes: vocab_size (248 320), n_base (248 044: ids below are byte tokens, ids from there on control / reserved tokens),
    special_tokens {name: id}, the ids im_start, im_end, endoftext, think, think_end, tool_call, tool_call_end, tool_response,
    tool_response_end, vision_start, vision_end, vision_pad, image_pad, video_pad, audio_start, audio_end, audio_pad, eos_id,
    pad_id, and stop_ids = (im_end, endoftext): the ids that end an assistant turn."""

    def __init__(self, model_dir):
        from tokenizers import Tokenizer
        self.dir = model_dir
        d = json.load(open(self._find("tokenizer.json"), encoding="utf-8"))
        cfg = json.load(open(self._find("tokenizer_config.json"), encoding="utf-8"))
        model, pre = d["model"], d.get("pre_tokenizer") or {}
        split = (pre.get("pretokenizers") or [{}])[0]
        if (model.get("type") != "BPE" or not model.get("ignore_merges") or d.get("normalizer") is not None or len(model["vocab"]) != N_BASE
                or split.get("type") != "Split" or (split.get("pattern") or {}).get("Regex") != PAT_STR or split.get("behavior") != "Isolated"):
            raise ValueError("tokenizer.json is not the Qwen4 byte-level BPE this port was checked against (vocabulary size, split regex or model type differ)")
        # ---- vocabulary: id -> bytes (ByteLevel characters back to bytes), then the control / reserved tokens as tokenization_qwen4
        to_byte = {ord(c): b for b, c in _bytes_to_unicode().items()}
        self.n_base = N_BASE; self.vocab_size = N_VOCAB
        self._bytes = [None] * N_VOCAB
        for t, i in model["vocab"].items():
            self._bytes[i] = t.translate(to_byte).encode("latin-1")
        known = {int(i): (a["content"] if isinstance(a, dict) else str(a)) for i, a in (cfg.get("added_tokens_decoder") or {}).items()}
        self.special_tokens = {known.get(i, f"<|reserved_token_{i}|>"): i for i in range(N_BASE, N_VOCAB)}      # name -> id (276)
        for s, i in self.special_tokens.items():
            self._bytes[i] = s.encode("utf-8")
        if len(self.special_tokens) != N_RESERVED or any(b is None for b in self._bytes):
            raise ValueError("unexpected Qwen4 vocabulary: token ids are not contiguous or control-token names collide")
        names = sorted(self.special_tokens)                 # no name may start another one: the match below is then unambiguous
        if any(b.startswith(a) for a, b in zip(names, names[1:])):
            raise ValueError("a control-token name is a prefix of another one")
        missing = [s for s in (ENDOFTEXT, IM_START, IM_END, THINK_O, THINK_C, TOOL_CALL_O, TOOL_CALL_C, TOOL_RESP_O, TOOL_RESP_C, VISION_START, VISION_END,
                               "<|vision_pad|>", IMAGE_PAD, VIDEO_PAD, AUDIO_START, AUDIO_END, AUDIO_PAD) if s not in self.special_tokens]
        if missing:
            raise ValueError(f"tokenizer_config.json does not name the control tokens {missing} (added_tokens_decoder)")
        self._special_re = re.compile("|".join(re.escape(s) for s in sorted(names, key=len, reverse=True)))
        # ---- byte-level BPE of ordinary text: tokenizer.json without its added tokens
        d["added_tokens"] = []
        self.bpe = Tokenizer.from_str(json.dumps(d, ensure_ascii=False, separators=(",", ":")))
        # ---- control-token ids
        sp = self.special_tokens
        self.endoftext, self.im_start, self.im_end = sp[ENDOFTEXT], sp[IM_START], sp[IM_END]
        self.think, self.think_end = sp[THINK_O], sp[THINK_C]
        self.tool_call, self.tool_call_end = sp[TOOL_CALL_O], sp[TOOL_CALL_C]
        self.tool_response, self.tool_response_end = sp[TOOL_RESP_O], sp[TOOL_RESP_C]
        self.vision_start, self.vision_end, self.vision_pad = sp[VISION_START], sp[VISION_END], sp["<|vision_pad|>"]
        self.image_pad, self.video_pad = sp[IMAGE_PAD], sp[VIDEO_PAD]
        self.audio_start, self.audio_end, self.audio_pad = sp[AUDIO_START], sp[AUDIO_END], sp[AUDIO_PAD]
        self.eos_id, self.pad_id = self.im_end, self.endoftext      # tokenization_qwen4: eos_token, pad_token
        self.stop_ids = (self.im_end, self.endoftext)       # ids that end an assistant turn (generation_config.json: eos_token_id)
        self.eos_ids = frozenset(self.stop_ids)             # same, under the name used by formic.chat.ChatFormat
        self.chat = Q4ChatEncoder()
        self._asst = self.encode("assistant\n")             # ids of the role header after <|im_start|>

    def _find(self, name):
        sub = ("tokenizer-compat", "") if name == "tokenizer.json" else ("", "tokenizer-compat")      # tokenizer.json only exists in tokenizer-compat/
        for cand in (os.path.join(self.dir, s, name) for s in sub):
            if os.path.exists(cand):
                return cand
        raise FileNotFoundError(f"{name} not found in {self.dir} (expected the model's original files: annexes/modele)")

    # ------------------------------------------------------------------------------------------------ text <-> ids
    def encode(self, text, allow_special=False):
        """Text -> ids, as tokenization_qwen4.Qwen4Tokenizer.tokenize_segment(text, allow_special=...).
        allow_special=False (default): ordinary text, a control-token string inside it stays plain bytes (tiktoken
        `encode(text, disallowed_special=())`). allow_special=True: control-token strings become their ids and the text
        between them is tokenized piece by piece (tiktoken `allowed_special="all"`; this is also what the reference's
        `tok.encode(text)` does by default)."""
        if not isinstance(text, str):
            raise TypeError(f"text must be str, got {type(text).__name__}")
        if _SURROGATES.search(text):                        # tiktoken: lone surrogates -> U+FFFD (a str that UTF-8 cannot carry)
            text = text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
        if not allow_special:
            return self.bpe.encode(text, add_special_tokens=False).ids
        ids = []; pos = 0
        for m in self._special_re.finditer(text):
            if m.start() > pos:
                ids.extend(self.bpe.encode(text[pos:m.start()], add_special_tokens=False).ids)
            ids.append(self.special_tokens[m.group()]); pos = m.end()
        if pos < len(text):
            ids.extend(self.bpe.encode(text[pos:], add_special_tokens=False).ids)
        return ids

    def tokenize_segment(self, text, *, allow_special=False):
        """Name used by encoding_qwen4.TokenizerProtocol (the reference encoder and parser run on this object as well)."""
        return self.encode(text, allow_special)

    def token_bytes(self, tid):
        """Bytes of one token (a control token gives the UTF-8 bytes of its name, as tiktoken)."""
        tid = int(tid)
        if not 0 <= tid < N_VOCAB:
            raise ValueError(f"invalid token id: {tid}")
        return self._bytes[tid]

    def decode_bytes(self, ids, skip_special=False):
        if not hasattr(ids, "__iter__"):                    # one id (int or NumPy integer)
            ids = [ids]
        return b"".join(self.token_bytes(i) for i in ids if not (skip_special and int(i) >= N_BASE))

    def decode(self, ids, skip_special=False):
        """ids (or one id) -> text, as the reference `tok.decode(ids)`: bytes of the tokens, UTF-8 with U+FFFD for invalid
        sequences. skip_special drops the control tokens (ids >= 248044) instead of writing their names."""
        return self.decode_bytes(ids, skip_special).decode("utf-8", "replace")

    def stream_decoder(self, skip_special=False):
        return StreamDecoder(self, skip_special)

    # ------------------------------------------------------------------------------------------------ chat
    def segments(self, messages, tools=None, add_generation_prompt=True, reasoning_effort=None, preserve_thinking=True, enable_thinking=None):
        """The segment list of one conversation ([Seg]; Qwen4ChatEncoder.encode)."""
        return self.chat.encode(list(messages), tools=tools, add_generation_prompt=add_generation_prompt, enable_thinking=enable_thinking,
                                reasoning_effort=reasoning_effort, preserve_thinking=preserve_thinking)

    def encode_segments(self, segments):
        """Segments -> ids, each segment tokenized on its own (tokenization_qwen4._encode_chat_segments)."""
        token_ids = []
        for segment in segments:
            if segment.text:
                token_ids.extend(self.encode(segment.text, allow_special=segment.allow_special))
        return token_ids

    def apply_chat_template(self, messages, tools=None, add_generation_prompt=True, reasoning_effort=None, preserve_thinking=True,
                            enable_thinking=None, tokenize=True, **kw):
        """Conversation -> ids, as the reference `tok.apply_chat_template(messages, tools=..., tokenize=True, ...)`.
        reasoning_effort: None (= "high") | "xhigh" | "high" | "low" | "off"; enable_thinking: None | True | False (False =
        "off"; conflicting pairs raise ValueError); preserve_thinking=False drops the reasoning of the assistant turns
        before the last user message. A batch (list of conversations) gives a list of id lists. tokenize=False returns the
        rendered string (debug: tokenizing that string does not give the ids)."""
        for k in ("padding", "truncation", "max_length", "return_tensors", "return_dict"):
            if kw.get(k):
                raise NotImplementedError(f"Q4Tokenizer.apply_chat_template returns plain id lists: {k} is not supported")
            kw.pop(k, None)
        if kw:
            log.warning("Ignoring unsupported apply_chat_template arguments: %s", ", ".join(sorted(kw)))
        batched = bool(isinstance(messages, (list, tuple)) and messages and isinstance(messages[0], (list, tuple)))
        batches = [self.segments(m, tools, add_generation_prompt, reasoning_effort, preserve_thinking, enable_thinking)
                   for m in (list(messages) if batched else [messages])]
        out = [self.encode_segments(s) if tokenize else "".join(x.text for x in s) for s in batches]
        return out if batched else out[0]

    def render(self, messages, tools=None, **kw):
        """Rendered conversation as one string (for display)."""
        return self.apply_chat_template(messages, tools, tokenize=False, **kw)

    def prompt_ids(self, messages, **kw):
        """apply_chat_template under the name used by formic.chat.ChatFormat and formic.ink.chat.InkChat."""
        return self.apply_chat_template(messages, **kw)

    # ------------------------------------------------------------------------------------------------ responses
    def assistant_prefill(self, prompt_ids):
        """Ids of the assistant body already written at the end of a prompt that ends with a generation prompt: [<think>],
        or [<think>, </think>] with reasoning off. parse_response needs them in front of the generated ids."""
        p = [int(x) for x in prompt_ids]; n = len(self._asst)
        for k in range(len(p) - 1, -1, -1):
            if p[k] == self.im_start:
                if p[k + 1:k + 1 + n] == self._asst:
                    return p[k + 1 + n:]
                break
        raise ValueError("the prompt does not end with an assistant turn (<|im_start|>assistant\\n ...)")

    def parse_response(self, ids, prompt=None, *, strict=True, raw_arguments=False, stops=None):
        """Generated ids -> {"reasoning_content", "content", "tool_calls": [{"name", "arguments"}]}: port of
        encoding_qwen4.parse_assistant_response_ids. `ids` is the assistant body INCLUDING the think prefill of the
        generation prompt; pass prompt=<ids of the prompt> to have that prefill taken from the prompt, or give the body
        yourself. Boundaries are control-token ids, text is never re-encoded.
        Formic additions: the turn ends at the first id of `stops` (default stop_ids: <|im_end|> or <|endoftext|>; the
        reference only knows <|im_end|>: stops=(tok.im_end,)); raw_arguments=True keeps the parameter values as written;
        strict=False never raises on an unfinished answer (see ResponseStream.result: key "incomplete")."""
        ids = [int(i) for i in ids]
        if prompt is not None:
            ids = self.assistant_prefill(prompt) + ids
        stops = self.stop_ids if stops is None else tuple(stops)
        if not strict:
            st = ResponseStream(self, stops=stops, raw_arguments=raw_arguments)
            for t in ids:
                st.push(t)
            return st.result()
        cut = next((k for k, t in enumerate(ids) if t in stops), None)
        if cut is not None:
            ids = ids[:cut]

        def decode(start, end):
            return self.decode(ids[start:end])

        def close_after(tag, tag_id, start):
            try:
                return ids.index(tag_id, start)
            except ValueError:
                raise ValueError(f"incomplete assistant block: missing {tag} control ID") from None

        reasoning = None
        start = 0
        if ids and ids[0] == self.think:
            close = close_after(THINK_C, self.think_end, 1)
            reasoning = decode(1, close)
            start = close + 1
        first = next((i for i in range(start, len(ids)) if ids[i] == self.tool_call), len(ids))
        prefix = decode(start, first)
        result = {"reasoning_content": reasoning, "content": prefix or None, "tool_calls": []}
        if first == len(ids):
            return result
        pos = first
        while pos < len(ids):
            close = close_after(TOOL_CALL_C, self.tool_call_end, pos + 1)
            # IDs delimit the call; the inner function/parameter markup is XML-ish.
            call = self._parse_call(ids[pos + 1:close], raw_arguments)
            if call is None:
                raise ValueError("invalid tool-call function/parameter markup")
            result["tool_calls"].append(call)
            pos = next((i for i in range(close + 1, len(ids)) if ids[i] == self.tool_call), len(ids))
        return result

    def _parse_call(self, inner_ids, raw=False):
        match = _TOOLCALL_RE.fullmatch(TOOL_CALL_O + self.decode(inner_ids) + TOOL_CALL_C)
        return None if match is None else {"name": match.group("name"), "arguments": _parse_parameters(match.group("body"), raw)}

    def response_stream(self, prompt=None, **kw):
        """Incremental parser of a generation (ResponseStream); prompt: ids of the prompt (its think prefill is replayed)."""
        return ResponseStream(self, prefill=self.assistant_prefill(prompt) if prompt is not None else (), **kw)


class StreamDecoder:
    """Incremental detokenizer: push(id) -> the text this token completes, "" while a multi-byte UTF-8 sequence is still
    open (never a broken character); flush() at the end returns what is left (U+FFFD for a dangling sequence). The pieces
    concatenate to Q4Tokenizer.decode of the same ids. Cost per token: O(1)."""

    def __init__(self, tok, skip_special=False):
        self.tok = tok; self.skip = skip_special; self._dec = codecs.getincrementaldecoder("utf-8")("replace")

    def push(self, tid):
        if self.skip and int(tid) >= N_BASE:
            return ""
        return self._dec.decode(self.tok.token_bytes(tid))

    def flush(self):
        return self._dec.decode(b"", True)


class ResponseStream:
    """parse_response, one token at a time. push(id) -> list of events (kind, value) completed by this token:
    ("reasoning", text) | ("content", text) | ("tool_call", {"name", "arguments"}) | ("invalid_tool_call", text) | ("stop", id).
    Text is released only as whole characters. close() -> the events still pending when the generation is cut without a stop
    id. result() -> the dict of parse_response for everything pushed so far, plus "incomplete": "think" | "tool_call" |
    "tool_call_markup" when a block was left open or a call was malformed (where the strict parser raises ValueError).
    As in the reference, what follows the first tool call and is not a tool call is dropped."""
    START, THINK, CONTENT, CALL, AFTER = range(5)

    def __init__(self, tok, prefill=(), stops=None, raw_arguments=False):
        self.tok = tok; self.stops = tok.stop_ids if stops is None else tuple(stops); self.raw = raw_arguments
        # pieces of the reasoning (None: no <think> block) and of the answer, joined when read: `+=` on an attribute copies the
        # whole text at every token (quadratic over a reasoning of 100 000 tokens)
        self._rparts = None; self._cparts = []
        self.tool_calls = []; self.done = False; self.stop = None; self.bad_call = False
        self._state = self.START; self._call = []; self._dec = codecs.getincrementaldecoder("utf-8")("replace")
        for t in prefill:                                   # think prefill of the generation prompt: no event
            self.push(t)

    reasoning = property(lambda self: None if self._rparts is None else "".join(self._rparts))
    content = property(lambda self: "".join(self._cparts))

    def _text(self, ev, data, final=False):
        s = self._dec.decode(data, final)
        if s:
            if self._state == self.THINK:
                self._rparts.append(s); ev.append(("reasoning", s))
            else:
                self._cparts.append(s); ev.append(("content", s))

    def push(self, tid):
        tid = int(tid); tok = self.tok; ev = []
        if self.done:
            return ev
        if tid in self.stops:
            return self.close(tid)
        if self._state == self.START:
            if tid == tok.think:
                self._state = self.THINK; self._rparts = []
                return ev
            self._state = self.CONTENT
        if self._state == self.THINK:
            if tid == tok.think_end:
                self._text(ev, b"", True); self._state = self.CONTENT
            else:
                self._text(ev, tok.token_bytes(tid))
        elif self._state == self.CONTENT:
            if tid == tok.tool_call:
                self._text(ev, b"", True); self._state = self.CALL; self._call = []
            else:
                self._text(ev, tok.token_bytes(tid))
        elif self._state == self.CALL:
            if tid == tok.tool_call_end:
                call = tok._parse_call(self._call, self.raw)
                if call is None:
                    self.bad_call = True; ev.append(("invalid_tool_call", tok.decode(self._call)))
                else:
                    self.tool_calls.append(call); ev.append(("tool_call", call))
                self._state = self.AFTER; self._call = []
            else:
                self._call.append(tid)
        elif tid == tok.tool_call:                          # AFTER: anything between two calls is dropped
            self._state = self.CALL; self._call = []
        return ev

    def close(self, stop=None):
        ev = []
        if not self.done:
            if self._state in (self.THINK, self.CONTENT):
                self._text(ev, b"", True)
            self.done = True; self.stop = stop
            if stop is not None:
                ev.append(("stop", stop))
        return ev

    def result(self):
        tail = self._dec.getstate()[0].decode("utf-8", "replace") if self._state in (self.THINK, self.CONTENT) else ""
        reasoning, content = self.reasoning, self.content
        if self._state == self.THINK:
            reasoning += tail
        else:
            content += tail
        r = {"reasoning_content": reasoning, "content": content or None, "tool_calls": list(self.tool_calls)}
        incomplete = "think" if self._state == self.THINK else "tool_call" if self._state == self.CALL else "tool_call_markup" if self.bad_call else None
        if incomplete:
            r["incomplete"] = incomplete
        return r
