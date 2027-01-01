"""Output side of the engine API: incremental detokenisation, channels (reasoning / answer / tool call), stop strings, and
incremental parsing of tool calls for both chat templates (W0 / W1).

Inkling (Formic V1.5): an assistant turn is a sequence of messages, each `<|message_model|>[name]<|content_X|>body<|end_message|>`,
closed by `<|content_model_end_sampling|>` (200006). X = thinking (reasoning), text (answer), invoke_tool_json (tool call: body =
{"name": ..., "args": {...}}), invoke_tool_text, xml.
Qwen (F1): `<think>\\n reasoning \\n</think>\\n\\n answer`, tool calls as
`<tool_call>\\n<function=NAME>\\n<parameter=P>\\nVALUE\\n</parameter>\\n</function>\\n</tool_call>`, end `<|im_end|>`.

The parsers are fed token by token; they never look ahead, so feeding a whole output at once or one token at a time gives the
same events (criterion AG1)."""
import codecs
import html
import json
import re
import uuid


class IncrementalDetok:
    """Text of a growing id list without re-decoding everything: decode(ids[p:]) against decode(ids[p:r]) (the method of vLLM's
    detokenize_incrementally); text is released only when it does not end with a partial UTF-8 sequence. For byte-level BPE
    tokenizers the concatenation of the released pieces equals decode(ids)."""

    def __init__(self, decode):
        self.decode = decode; self.ids = []; self.p = 0; self.r = 0

    def push(self, tid):
        self.ids.append(int(tid))
        prefix = self.decode(self.ids[self.p:self.r]) if self.r > self.p else ""
        full = self.decode(self.ids[self.p:])
        if len(full) > len(prefix) and not full.endswith("\ufffd"):
            new = full[len(prefix):]
            self.p, self.r = self.r, len(self.ids)
            return new
        return ""

    def flush(self):
        """remaining text at the end of the stream (a trailing partial sequence is returned as decoded, with U+FFFD)"""
        prefix = self.decode(self.ids[self.p:self.r]) if self.r > self.p else ""
        full = self.decode(self.ids[self.p:])
        self.p = self.r = len(self.ids)
        return full[len(prefix):] if len(full) > len(prefix) else ""


class StopMatcher:
    """Stop strings over a text stream: holds back the longest suffix that could start a stop string. push(text) -> (text to
    release, matched)."""

    def __init__(self, stops):
        self.stops = [s for s in (stops or []) if s]; self.buf = ""; self.hit = False
        self.keep = max((len(s) for s in self.stops), default=1) - 1

    def push(self, text):
        if self.hit:
            return "", True
        if not self.stops:
            return text, False
        self.buf += text
        cut = min((i for i in (self.buf.find(s) for s in self.stops) if i >= 0), default=-1)
        if cut >= 0:
            out = self.buf[:cut]; self.buf = ""; self.hit = True
            return out, True
        if len(self.buf) > self.keep:
            n = len(self.buf) - self.keep
            out, self.buf = self.buf[:n], self.buf[n:]
            return out, False
        return "", False

    def flush(self):
        out, self.buf = ("" if self.hit else self.buf), ""
        return out


def _call_id():
    return "call_" + uuid.uuid4().hex[:24]


def validate_args(args, schema):
    """Minimal JSON-schema check of tool arguments (type object, required keys, property types, enum). -> error string or None.
    Unknown schema keywords are ignored (the constrained-JSON automaton of W2 enforces the full grammar it supports)."""
    if not isinstance(args, dict):
        return "arguments are not a JSON object"
    if not schema:
        return None
    for k in schema.get("required", []) or []:
        if k not in args:
            return f"missing required argument {k!r}"
    props = schema.get("properties") or {}
    tmap = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "object": dict, "array": list, "null": type(None)}
    for k, v in args.items():
        ps = props.get(k)
        if ps is None:
            if schema.get("additionalProperties") is False:
                return f"unexpected argument {k!r}"
            continue
        t = ps.get("type")
        types = t if isinstance(t, list) else ([t] if t else [])
        if types:
            ok = False
            for tt in types:
                py = tmap.get(tt)
                if py is None:
                    ok = True; break
                if isinstance(v, bool) and tt in ("integer", "number"):
                    continue
                if isinstance(v, py):
                    ok = True; break
            if not ok:
                return f"argument {k!r}: expected {t}, got {type(v).__name__}"
        if "enum" in ps and v not in ps["enum"]:
            return f"argument {k!r}: {v!r} not in {ps['enum']}"
    return None


def _tool_schemas(tools):
    out = {}
    for t in tools or []:
        fn = t.get("function", t)
        if isinstance(fn, dict) and fn.get("name"):
            out[fn["name"]] = fn.get("parameters") or {}
    return out


class _Base:
    """Common bookkeeping. Subclasses call self._text(channel, piece, tid) / self._tool(...)."""

    def __init__(self, decode, stops=None, tools=None):
        self.decode = decode; self.events = []; self.stopped = False
        self._parts = {"content": [], "reasoning": []}   # pieces of each channel, joined when read (`+=` on a dict entry copies
        #                                                  the whole text at every token: quadratic over a long reasoning)
        self.stop = {"content": StopMatcher(stops), "reasoning": StopMatcher(stops)}
        self.calls = []; self.schemas = _tool_schemas(tools); self.ids = []
        self.n_kept = 0                     # tokens of the output up to (and including) the token that completed a stop string

    @property
    def text(self):
        """{"content": ..., "reasoning": ...}: the text of each channel so far"""
        return {k: "".join(v) for k, v in self._parts.items()}

    def _text(self, channel, piece, tid):
        if not piece or self.stopped:
            return
        out, hit = self.stop[channel].push(piece)
        if out:
            self._parts[channel].append(out)
            self.events.append(dict(kind="text", channel=channel, text=out, token_ids=[tid]))
        if hit:
            self.stopped = True

    def _tool(self, name, raw, fmt):
        call = dict(id=_call_id(), name=name, arguments=None, raw=raw, valid=False, error=None, format=fmt)
        try:
            args = json.loads(raw) if fmt == "json" else raw
            if fmt == "json":
                if not isinstance(args, dict) or "args" not in args and "arguments" not in args:
                    raise ValueError('expected {"name": ..., "args": {...}}')
                if args.get("name", name) != name and name:
                    raise ValueError(f"name mismatch: header {name!r}, body {args.get('name')!r}")
                name = name or args.get("name")
                args = args.get("args", args.get("arguments"))
            call["name"] = name; call["arguments"] = args
            if self.schemas and name not in self.schemas:
                call["error"] = f"unknown tool {name!r}"
            else:
                call["error"] = validate_args(args, self.schemas.get(name))
            call["valid"] = call["error"] is None
        except (ValueError, TypeError) as ex:
            call["error"] = f"unparsable tool call: {ex}"
        self.calls.append(call)
        self.events.append(dict(kind="tool_call", data={k: v for k, v in call.items()}))

    def feed(self, tid):
        """one output token -> list of events produced (dicts)"""
        self.events = []
        if not self.stopped:
            self.ids.append(int(tid)); self._feed(int(tid))
            self.n_kept = len(self.ids)
        return self.events

    def finish(self):
        self.events = []
        if not self.stopped:
            self._finish()
            for ch in ("reasoning", "content"):
                rest = self.stop[ch].flush()
                if rest:
                    self._parts[ch].append(rest)
                    self.events.append(dict(kind="text", channel=ch, text=rest, token_ids=[]))
        return self.events


class InklingOutput(_Base):
    MSG_MODEL, END_MSG, END_TURN = 200001, 200010, 200006
    CONTENT = {200008: "reasoning", 200004: "content", 200049: "tool_json", 200057: "tool_text", 200024: "xml",
               200022: "tool_error", 200005: "image"}

    def __init__(self, decode, stops=None, tools=None, special_ids=()):
        super().__init__(decode, stops, tools)
        self.state = "between"            # between messages | header (name) | body
        self.kind = None; self.name_ids = []; self.body_ids = []; self.dt = None
        self.special = set(special_ids) | set(self.CONTENT) | {self.MSG_MODEL, self.END_MSG, self.END_TURN}

    def _feed(self, t):
        if t == self.MSG_MODEL:
            self._close(); self.state = "header"; self.name_ids = []; self.kind = None; return
        if t in self.CONTENT:
            self._close(keep_header=True); self.kind = self.CONTENT[t]; self.state = "body"; self.body_ids = []
            self.dt = IncrementalDetok(self.decode); return
        if t in (self.END_MSG, self.END_TURN):
            self._close(); self.state = "between"; return
        if t in self.special:
            return
        if self.state == "header":
            self.name_ids.append(t); return
        if self.state == "body":
            self.body_ids.append(t)
            if self.kind in ("reasoning", "content"):
                self._text(self.kind, self.dt.push(t), t)
            return
        # text outside any message (should not happen with this template): treat as answer text
        if self.dt is None:
            self.dt = IncrementalDetok(self.decode)
        self._text("content", self.dt.push(t), t)

    def _close(self, keep_header=False):
        if self.state == "body":
            if self.kind in ("reasoning", "content") and self.dt is not None:
                self._text(self.kind, self.dt.flush(), -1)
            elif self.kind in ("tool_json", "tool_text"):
                name = self.decode(self.name_ids).strip()
                self._tool(name, self.decode(self.body_ids), "json" if self.kind == "tool_json" else "text")
        self.dt = None
        if not keep_header:
            self.name_ids = []

    def _finish(self):
        if self.state == "body" and self.kind in ("tool_json", "tool_text"):
            # an unterminated tool call (length limit): reported as such, never silently dropped
            self.calls.append(dict(id=_call_id(), name=self.decode(self.name_ids).strip(), arguments=None, raw=self.decode(self.body_ids),
                                   valid=False, error="unterminated tool call (generation ended inside it)", format="json"))
            self.events.append(dict(kind="tool_call", data=dict(self.calls[-1])))
            self.state = "between"
        else:
            self._close()


class MuseOutput(_Base):
    """Formic Muse 1.5: a turn is a sequence of messages, `<|start|>assistant to=RECIPIENT<|message|>body<|eom|>`, the last one closed by <|eot|>; the
    prompt ends with `<|start|>assistant`. RECIPIENT: self (reasoning), user or commentary (text), else the name of a tool, whose call is the body:
    <atem:function_calls><atem:invoke name="NAME"><atem:parameter name="KEY">VALUE</atem:parameter>...</atem:invoke></atem:function_calls>"""
    START, MESSAGE, EOM, EOT, END = 200022, 200023, 200007, 200008, 200001

    def __init__(self, decode, stops=None, tools=None, to=None):
        super().__init__(decode, stops, tools); self.state = "header"; self.head = []; self.body = []; self.kind = None; self.to = None; self.dt = None; self.n_text = 0
        if to: self._open(to)

    def _open(self, to):
        self.to = to; self.kind = {"self": "reasoning", "user": "content", "commentary": "content", "": "content"}.get(to, "tool"); self.body = []; self.state = "body"; self.dt = IncrementalDetok(self.decode)
        if self.kind == "content" and self._parts["content"]: self._text("content", "\n\n", -1)      # an update before the tools, then the answer

    def _feed(self, t):
        if t == self.MESSAGE and self.state == "header":
            h = self.decode(self.head); m = re.search(r"to=(\S+)", h); self.head = []; self._open(m.group(1) if m else "")
        elif t == self.START: self._close(); self.state = "header"; self.head = []
        elif t in (self.EOM, self.EOT, self.END): self._close(); self.state = "between"
        elif self.state == "header": self.head.append(t)
        elif self.state == "body":
            if self.kind == "tool": self.body.append(t)
            else: self._text(self.kind, self.dt.push(t), t)

    def _close(self):
        if self.state != "body": return
        if self.kind != "tool": self._text(self.kind, self.dt.flush(), -1)
        else: self._calls(self.decode(self.body), True)
        self.state = "between"

    def _calls(self, raw, closed):
        n = 0
        for m in re.finditer(r'<atem:invoke name="([^"]*)">(.*?)(</atem:invoke>|$)', raw, re.S):
            n += 1; name = html.unescape(m.group(1)).strip(); sch = self.schemas.get(name) or {}; props = sch.get("properties") or {}; args = {}
            for k, v in re.findall(r'<atem:parameter name="([^"]*)">(.*?)</atem:parameter>', m.group(2), re.S):
                k = html.unescape(k); args[k] = self._value(v, props.get(k) or {})
            call = dict(id=_call_id(), name=name, arguments=args, raw=raw, valid=False, error=None, format="atem")
            if not m.group(3): call["error"] = "unterminated tool call (generation ended inside it)"; call["arguments"] = None if not closed else args
            elif self.schemas and name not in self.schemas: call["error"] = f"unknown tool {name!r}"
            else: call["error"] = validate_args(args, sch)
            call["valid"] = call["error"] is None; self.calls.append(call); self.events.append(dict(kind="tool_call", data=dict(call)))
        if not n:
            call = dict(id=_call_id(), name=None, arguments=None, raw=raw, valid=False, error="unparsable tool call: no <atem:invoke> block", format="atem"); self.calls.append(call); self.events.append(dict(kind="tool_call", data=dict(call)))

    @staticmethod
    def _value(v, schema):
        """a value is written as it is when it is a text, in JSON otherwise: the schema of the tool says which one"""
        t = schema.get("type"); t = t if isinstance(t, list) else [t] if t else []
        if not t:
            for k in ("anyOf", "oneOf"): t += [x.get("type") for x in schema.get(k) or [] if isinstance(x, dict) and x.get("type")]
        if t == ["string"]: return v
        try: x = json.loads(v)
        except ValueError: return v
        return v if isinstance(x, str) or ("string" in t and not (x is None and "null" in t)) else x

    def _finish(self):
        if self.state == "body" and self.kind == "tool": self._calls(self.decode(self.body), False)
        else: self._close()


class QwenOutput(_Base):
    """F1 output: reasoning until </think> when the prompt opened a <think> block, then the answer; <tool_call> blocks parsed
    (XML function / parameter form). Parameter values are JSON-decoded when they parse as JSON (numbers, booleans, objects),
    otherwise kept as strings (the template writes strings raw, other values with tojson).
    Whitespace the template puts around its markup ("\n" before </think>, "\n\n" after it and before <tool_call>) is not part of
    the text: trailing whitespace of a channel is held back until non-blank text follows, and dropped at a markup token / the end."""

    def __init__(self, decode, token_id, stops=None, tools=None, thinking=True):
        super().__init__(decode, stops, tools)
        self.T_THINK, self.T_ETHINK = token_id("<think>"), token_id("</think>")
        self.T_CALL, self.T_ECALL = token_id("<tool_call>"), token_id("</tool_call>")
        self.ENDS = {x for x in (token_id("<|im_end|>"), token_id("<|endoftext|>")) if x is not None}
        self.mode = "reasoning" if thinking else "content"
        self.dt = IncrementalDetok(decode); self.call_ids = []
        self.lead = True; self.ws = ""          # leading blanks of the channel are dropped; trailing blanks held back

    def _emit(self, piece, t):
        if not piece:
            return
        if self.lead:
            piece = piece.lstrip()
            if not piece:
                return
            self.lead = False
        body = piece.rstrip()
        if body:
            self._text(self.mode, self.ws + body, t); self.ws = piece[len(body):]
        else:
            self.ws += piece

    def _switch(self, mode):
        self._flush(); self.mode = mode; self.dt = IncrementalDetok(self.decode); self.lead = True; self.ws = ""

    def _feed(self, t):
        if t == self.T_THINK:
            return self._switch("reasoning")
        if t == self.T_ETHINK:
            return self._switch("content")
        if t == self.T_CALL:
            self._flush(); self.mode = "call"; self.call_ids = []; return
        if t == self.T_ECALL and self.mode == "call":
            self._parse_call(self.decode(self.call_ids)); self.mode = "content"; self.dt = IncrementalDetok(self.decode)
            self.lead = True; self.ws = ""; return
        if self.mode == "call":
            self.call_ids.append(t); return
        if t in self.ENDS:
            self._flush(); self.mode = "end"; return
        if self.mode == "end":
            return
        self._emit(self.dt.push(t), t)

    def _flush(self):
        if self.mode in ("reasoning", "content"):
            self._emit(self.dt.flush(), -1)
        self.ws = ""

    def _parse_call(self, body):
        import re
        m = re.search(r"<function=([^>\n]+)>(.*?)(</function>|$)", body, re.S)
        if not m:
            self.calls.append(dict(id=_call_id(), name=None, arguments=None, raw=body, valid=False,
                                   error="unparsable tool call: no <function=...> block", format="xml"))
            self.events.append(dict(kind="tool_call", data=dict(self.calls[-1]))); return
        name = m.group(1).strip(); args = {}
        for pm in re.finditer(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", m.group(2), re.S):
            k, v = pm.group(1).strip(), pm.group(2)
            try:
                vv = json.loads(v)
                args[k] = vv if not isinstance(vv, str) else v
            except ValueError:
                args[k] = v
        call = dict(id=_call_id(), name=name, arguments=args, raw=body, valid=False, error=None, format="xml")
        if m.group(3) != "</function>":
            call["error"] = "unterminated <function> block"
        elif self.schemas and name not in self.schemas:
            call["error"] = f"unknown tool {name!r}"
        else:
            call["error"] = validate_args(args, self.schemas.get(name))
        call["valid"] = call["error"] is None
        self.calls.append(call); self.events.append(dict(kind="tool_call", data=dict(call)))

    def _finish(self):
        if self.mode == "call":
            self.calls.append(dict(id=_call_id(), name=None, arguments=None, raw=self.decode(self.call_ids), valid=False,
                                   error="unterminated tool call (generation ended inside it)", format="xml"))
            self.events.append(dict(kind="tool_call", data=dict(self.calls[-1])))
        else:
            self._flush()


def _surely_text(v):
    """True when no continuation of v can be a JSON value: the reference parser (json.loads of the whole parameter, else the
    raw text) will keep it as text, so it can be streamed as a string now. Conservative: an error near the end of v, a
    string still open, a prefix of a literal or of a number stay undecided."""
    t = v.lstrip()
    if not t:
        return False
    try:
        val, end = json.JSONDecoder().raw_decode(t); rest = t[end:]
        if isinstance(val, (int, float)) and not isinstance(val, bool) and re.fullmatch(r"[0-9eE+\-.]*", rest):
            return False                                   # `1e`, `12.`: still the start of a number
        return bool(rest.strip())                          # a complete value followed by something else
    except json.JSONDecodeError as ex:
        return ex.pos < len(t) - 8 and not ex.msg.startswith("Unterminated string")


class CallStream:
    """One `<tool_call>` block read as it is written: feed(text) -> [("begin", name) | ("delta", piece of the JSON arguments)].
    The pieces concatenate to a JSON object equal to `args` (the arguments of the finished call). A parameter the tool schema
    declares as a string, or whose text can no longer be a JSON value, is sent while it is written; another one (number,
    boolean, object, a JSON string in quotes) is sent when its closing tag arrives. Same grammar as the model's parser
    (formic.q4.chat._TOOLCALL_RE / _PARAMETER_RE): `\n<function=NAME>\n(<parameter=KEY>\nVALUE\n</parameter>\n)*</function>\n`."""
    _FN = re.compile(r"\A\r?\n<function=(.*?)>\r?\n", re.S)
    _PA = re.compile(r"\A(?:\r?\n)?<parameter=(.*?)>\r?\n", re.S)
    _END = re.compile(r"\r?\n</parameter>")

    def __init__(self, index, cid, schemas=None):
        self.index, self.id = index, cid; self.schemas = schemas or {}; self.buf = ""; self.stage = 0; self.name = None; self.args = {}
        self.key = None; self.mode = None; self.sent = 0; self.tried = 0; self.nkeys = 0; self.out = []; self.closed = False

    began = property(lambda self: self.name is not None)

    def feed(self, text):
        self.buf += text; self._run(); out, self.out = self.out, []
        return out

    def finish(self):
        """the block ended (or the generation was cut): what is still open is closed, so that the pieces sent form a JSON object"""
        if self.began and not self.closed:
            if self.stage == 2:
                self._value(self.buf, True)
            self.out.append(("delta", "}")); self.closed = True; self.stage = 3
        out, self.out = self.out, []
        return out

    def _pre(self):
        return ("" if self.nkeys == 0 else ", ") + json.dumps(self.key, ensure_ascii=False) + ": "

    def _is_string_param(self):
        sch = ((self.schemas.get(self.name) or {}).get("properties") or {}).get(self.key) or {}
        return sch.get("type") == "string"

    def _value(self, v, final):
        if self.mode is None:
            parsed = None
            if final:
                try:
                    parsed = json.loads(v); self.mode = "json"
                except ValueError:
                    self.mode = "str"
                if self.mode == "json" and self._is_string_param() and not isinstance(parsed, str):
                    self.mode = "str"                      # the schema wants text: `123` or `{"a": 1}` stay what the model wrote
            elif v.strip() and ((self._is_string_param() and not v.lstrip().startswith('"')) or (len(v) - self.tried >= 48 and _surely_text(v))):
                self.mode = "str"
            else:
                if len(v) - self.tried >= 48: self.tried = len(v)
                return
            if self.mode == "json":
                self.args[self.key] = parsed; self.out.append(("delta", self._pre() + json.dumps(parsed, ensure_ascii=False))); self.nkeys += 1
                return
            self.out.append(("delta", self._pre() + '"'))
        if self.mode == "str":
            new = v[self.sent:]; self.sent = len(v)
            if new:
                self.out.append(("delta", json.dumps(new, ensure_ascii=False)[1:-1]))
            if final:
                self.out.append(("delta", '"')); self.args[self.key] = v; self.nkeys += 1

    def _run(self):
        while True:
            if self.stage == 0:
                m = self._FN.match(self.buf)
                if not m:
                    if len(self.buf) > 512: self.stage = 9   # not the expected markup: the finished block is parsed as a whole
                    return
                self.name = m.group(1); self.buf = self.buf[m.end():]; self.stage = 1; self.out.append(("begin", self.name)); self.out.append(("delta", "{"))
            elif self.stage == 1:
                m = self._PA.match(self.buf)
                if m:
                    self.key = m.group(1); self.buf = self.buf[m.end():]; self.stage = 2; self.mode = None; self.sent = 0; self.tried = 0
                    continue
                b = self.buf.lstrip("\r\n")
                if b.startswith("</function>"):
                    self.out.append(("delta", "}")); self.closed = True; self.stage = 3
                    return
                if not b or "<parameter=".startswith(b[:11]) or b.startswith("<parameter=") or "</function>".startswith(b[:11]):
                    return                                 # the start of a tag: wait for the rest
                # text between two parameters (the model's parser skips it too): up to the next tag
                cand = [i for i in (self.buf.find("\n<parameter=", 1), self.buf.find("</function>", 1)) if i >= 0]
                if not cand:
                    self.buf = self.buf[-12:]
                    return
                self.buf = self.buf[min(cand):]
            elif self.stage == 2:
                m = self._END.search(self.buf)
                if m:
                    v = self.buf[:m.start()]; self.buf = self.buf[m.end():]; self._value(v, True); self.stage = 1
                    continue
                hold = 0                                   # what could be the start of the closing tag is held back
                for k in range(min(len(self.buf), 14), 0, -1):
                    if "\r\n</parameter>".startswith(self.buf[-k:]) or "\n</parameter>".startswith(self.buf[-k:]):
                        hold = k
                        break
                self._value(self.buf[:len(self.buf) - hold], False)
                return
            else:
                return


class Q4Output(_Base):
    """Formic V2 (Qwen4) output, on the model's own incremental parser (formic.q4.chat.ResponseStream: the reasoning until
    </think> when the prompt opened a <think> block, then the answer, then the <tool_call> blocks), with the stop strings and
    the tool schemas of the API. Blank text at the start of a channel is dropped and trailing blanks are held back until text
    follows: the template puts line breaks around its markup, they are not part of the answer."""

    def __init__(self, tok, prompt_ids, stops=None, tools=None):
        super().__init__(tok.decode, stops, tools)
        self.rs = tok.response_stream(prompt_ids); self.tok = tok
        self.lead = {"reasoning": True, "content": True}; self.ws = {"reasoning": "", "content": ""}
        self.cs = None; self.cdec = None; self.ncall = 0   # the tool call being written, read as it comes (CallStream)

    def _piece(self, ch, piece, t):
        if self.lead[ch]:
            piece = piece.lstrip()
            if not piece:
                return
            self.lead[ch] = False
        body = piece.rstrip()
        if body:
            self._text(ch, self.ws[ch] + body, t); self.ws[ch] = piece[len(body):]
        else:
            self.ws[ch] += piece

    def _call(self, name, args, raw, error=None):
        cs, self.cs = self.cs, None; streamed = bool(cs and cs.began)
        if streamed:                                       # what was sent while it was written is the call: same name, same arguments
            self._stream(cs, cs.finish()); name, args = cs.name, cs.args
            if error and error.startswith("unparsable"): error = None
        call = dict(id=cs.id if streamed else _call_id(), name=name, arguments=args, raw=raw, valid=False, error=error, format="xml", streamed=streamed,
                    index=cs.index if streamed else self.ncall)
        if not streamed: self.ncall += 1
        if error is None:
            call["error"] = f"unknown tool {name!r}" if (self.schemas and name not in self.schemas) else validate_args(args, self.schemas.get(name))
        call["valid"] = call["error"] is None
        self.calls.append(call); self.events.append(dict(kind="tool_call", data=dict(call)))

    def _stream(self, cs, out):
        for kind, val in out:
            if kind == "begin":
                self.ncall += 1; self.events.append(dict(kind="tool_call_begin", data=dict(index=cs.index, id=cs.id, name=val)))
            else:
                self.events.append(dict(kind="tool_call_delta", data=dict(index=cs.index, id=cs.id, arguments=val)))

    def _events(self, evs, t):
        for kind, val in evs:
            if kind in ("reasoning", "content"):
                self._piece(kind, val, t)
            elif kind == "tool_call":
                self._call(val["name"], val["arguments"], None)
            elif kind == "invalid_tool_call":
                self._call(None, None, val, "unparsable tool call")

    def _feed(self, t):
        rs = self.rs; was = rs._state == rs.CALL; evs = rs.push(t); now = rs._state == rs.CALL
        if now and not was:                                # <tool_call> opened
            self.cs = CallStream(self.ncall, _call_id(), self.schemas); self.cdec = codecs.getincrementaldecoder("utf-8")("replace")
        elif now and self.cs is not None:                  # a token inside the block
            self._stream(self.cs, self.cs.feed(self.cdec.decode(self.tok.token_bytes(t))))
        self._events(evs, t)

    def _finish(self):
        self._events(self.rs.close(), -1)
        if self.rs.result().get("incomplete") == "tool_call":
            self._call(None, None, None, "unterminated tool call (generation ended inside it)")


class RawOutput(_Base):
    """Packages without a chat template (synthetic test packages): every token is answer text (or its id when there is no
    tokenizer)."""

    def __init__(self, decode=None, stops=None):
        super().__init__(decode or (lambda ids: "".join(f"<{i}>" for i in ids)), stops)
        self.dt = IncrementalDetok(self.decode)

    def _feed(self, t):
        self._text("content", self.dt.push(t), t)

    def _finish(self):
        self._text("content", self.dt.flush(), -1)
