"""Constrained decoding (W2): character automata (JSON guided by a JSON schema; the XML tool-call form of the F1 template) and the
allowed-token mask they induce at each step. The mask goes to the logits processor (formic/api/logits.py -> native/lp.inc), so a
forbidden token gets -inf before the selection; with speculation a forbidden draft is simply rejected (its row is masked).

States are immutable tuples (hashable): the mask of a state is computed once and cached. Mask of a state S = the tokens whose
whole text the automaton accepts from S (special tokens are refused, except the end token once the value is complete).

Supported schema subset: type object (properties, required, additionalProperties), array (items), string (enum, const),
integer, number, boolean, null, enum / const at any level, and "anything" for a missing / unknown schema. Whitespace runs between
JSON tokens: up to WS_MAX characters."""
import json
import numpy as np

WS = " \t\n\r"
WS_MAX = 16
DIG = "0123456789"


# ------------------------------------------------------------------------------------------------ JSON automaton
def _norm(schema):
    if not isinstance(schema, dict):
        return ("any",)
    if "const" in schema:
        return ("enum", (json.dumps(schema["const"], ensure_ascii=False, separators=(",", ":")),))
    if "enum" in schema:
        return ("enum", tuple(json.dumps(v, ensure_ascii=False, separators=(",", ":")) for v in schema["enum"]))
    t = schema.get("type")
    if isinstance(t, list):
        t = t[0] if len(t) == 1 else None
    if t == "object" or (t is None and "properties" in schema):
        props = schema.get("properties") or {}
        req = tuple(k for k in schema.get("required", []) or [] if k in props)
        extra = schema.get("additionalProperties", False if props else True)
        return ("obj", tuple((k, _norm(v)) for k, v in props.items()), req, bool(extra))
    if t == "array":
        return ("arr", _norm(schema.get("items")))
    if t in ("string", "integer", "number", "boolean", "null"):
        return (t,)
    return ("any",)


ANY = ("any",)


class JsonAutomaton:
    """step(state, ch) -> new state or None. A state = (stack, ws) where stack is a tuple of frames; frame kinds:
       ("val", schema)                  expecting a value of schema
       ("obj", schema, seen, phase)     phase: "k0" (after '{'), "k" (after ','), ":", "c" (after a value: ',' or '}')
       ("arr", schema, phase)           phase: "v0" (after '['), "c" (after a value)
       ("str", kind, esc, buf, cands)   kind "key" / "val"; buf kept only when cands (allowed full strings) restrict it
       ("num", text, integer)
       ("lit", rest)                    remaining characters of a literal (true / false / null / enum value)
       ("done",)                        complete value"""

    def __init__(self, schema=None):
        self.root = _norm(schema) if schema is not None else ANY

    def start(self):
        return ((("val", self.root),), 0)

    @staticmethod
    def complete(state):
        st, _ = state
        return len(st) == 1 and (st[0][0] == "done" or (st[0][0] == "num" and st[0][1] in NUM_END)
                                 or (st[0][0] == "elit" and st[0][2] in st[0][1]))

    def step(self, state, ch):
        st, ws = state
        if not st:
            return None
        top = st[-1]; k = top[0]
        if k == "done":
            if ch in WS and ws < WS_MAX:
                return (st, ws + 1)
            return None
        if k == "str":
            return self._str(st, top, ch)
        if k == "num":
            _, q, integer = top
            nq = _num_step(q, ch, integer)
            if nq is not None:
                return (st[:-1] + (("num", nq, integer),), 0)
            if q not in NUM_END:
                return None
            return self.step((self._pop_value(st[:-1]), 0), ch)    # the number ended: ch goes to the parent
        if k == "lit":
            rest = top[1]
            if ch != rest[0]:
                return None
            return (self._pop_value(st[:-1]), 0) if len(rest) == 1 else (st[:-1] + (("lit", rest[1:]),), 0)
        if k == "elit":                                                # enum of non-string values (e.g. 1 and 10): longest match
            _, opts, txt = top
            nt = txt + ch
            if any(o.startswith(nt) for o in opts):
                return (st[:-1] + (("elit", opts, nt),), 0)
            if txt not in opts:
                return None
            return self.step((self._pop_value(st[:-1]), 0), ch)
        if ch in WS:
            return (st, ws + 1) if ws < WS_MAX else None
        if k == "val":
            return self._value(st[:-1], top[1], ch)
        if k == "obj":
            _, sch, seen, ph = top
            props = dict(sch[1]) if sch[0] == "obj" else {}
            req = sch[2] if sch[0] == "obj" else ()
            extra = sch[3] if sch[0] == "obj" else True
            if ph in ("k0", "k"):
                if ch == "}" and ph == "k0" and all(r in seen for r in req):
                    return (self._pop_value(st[:-1]), 0)
                if ch == '"':
                    cands = None if extra else tuple(x for x in props if x not in seen)
                    if cands is not None and not cands:
                        return None
                    return (st + (("str", "key", False, "", cands),), 0)
                return None
            if ph == ":":
                if ch != ":":
                    return None
                key = seen[-1] if seen else None
                vs = props.get(key, ANY if extra else None)
                if vs is None:
                    return None
                return (st[:-1] + (("obj", sch, seen, "c"), ("val", vs)), 0)
            if ph == "c":
                if ch == ",":
                    remaining = [x for x in props if x not in seen]
                    if not extra and not remaining:
                        return None
                    return (st[:-1] + (("obj", sch, seen, "k"),), 0)
                if ch == "}" and all(r in seen for r in req):
                    return (self._pop_value(st[:-1]), 0)
                return None
        if k == "arr":
            _, items, ph = top
            if ph == "v0" and ch == "]":
                return (self._pop_value(st[:-1]), 0)
            if ph == "c":
                if ch == ",":
                    return (st[:-1] + (("arr", items, "c"), ("val", items)), 0)
                if ch == "]":
                    return (self._pop_value(st[:-1]), 0)
                return None
            if ph == "v0":
                return self._value(st[:-1] + (("arr", items, "c"),), items, ch)
        return None

    def _pop_value(self, st):
        """a value ended: parent = st (its top expects the next structural character)"""
        if not st:
            return (("done",),)
        return st

    def _value(self, base, sch, ch):
        kind = sch[0]
        if kind == "enum":
            opts = [o for o in sch[1] if o.startswith(ch)]
            if not opts:
                return None
            if opts[0][0] == '"' and all(o[0] == '"' for o in opts):
                return (base + (("str", "val", False, "", tuple(json.loads(o) for o in opts)),), 0)
            return (base + (("elit", tuple(opts), ch),), 0)            # non-string values: their JSON text, character by character
        if ch == "{" and kind in ("obj", "any"):
            return (base + (("obj", sch if kind == "obj" else ("obj", (), (), True), (), "k0"),), 0)
        if ch == "[" and kind in ("arr", "any"):
            return (base + (("arr", sch[1] if kind == "arr" else ANY, "v0"),), 0)
        if ch == '"' and kind in ("string", "any"):
            return (base + (("str", "val", False, None, None),), 0)
        if (ch in DIG or ch == "-") and kind in ("integer", "number", "any"):
            return (base + (("num", _num_step("s", ch, kind == "integer"), kind == "integer"),), 0)
        for lit, kk in (("true", "boolean"), ("false", "boolean"), ("null", "null")):
            if ch == lit[0] and kind in (kk, "any"):
                return (base + (("lit", lit[1:]),), 0)
        return None

    def _str(self, st, top, ch):
        _, kind, esc, buf, cands = top
        if isinstance(esc, str):                                       # \\uXXXX: esc = the hex digits read so far
            if ch not in "0123456789abcdefABCDEF":
                return None
            h = esc + ch
            if len(h) < 4:
                return (st[:-1] + (("str", kind, h, buf, cands),), 0)
            nb = None if buf is None else buf + chr(int(h, 16))
            return (st[:-1] + (("str", kind, False, nb, cands),), 0) if _cand_ok(nb, cands, partial=True) else None
        if esc:
            if ch in '"\\/bfnrt':
                nb = None if buf is None else buf + json.loads('"\\' + ch + '"')
                return (st[:-1] + (("str", kind, False, nb, cands),), 0) if _cand_ok(nb, cands, partial=True) else None
            if ch == "u" and cands is None:                            # (with candidates: a partial \\u could lead nowhere)
                return (st[:-1] + (("str", kind, "", buf, cands),), 0)
            return None
        if ch == "\\":
            if cands is not None:                                      # only if an escape can still match a candidate
                nxt = {c[len(buf)] for c in cands if len(c) > len(buf) and c.startswith(buf)}
                if not nxt & set('"\\/\b\f\n\r\t'):
                    return None
            return (st[:-1] + (("str", kind, True, buf, cands),), 0)
        if ch == '"':
            if cands is not None and buf not in cands:
                return None
            if kind == "key":
                parent = st[-2]
                _, sch, seen, _ = parent
                key = buf if buf is not None else ""
                if key in seen:
                    return None
                return (st[:-2] + (("obj", sch, seen + (key,), ":"),), 0)
            return (self._pop_value(st[:-1]), 0)
        if ord(ch) < 0x20:
            return None
        if kind == "key" and buf is None:
            buf = ""
        nb = None if buf is None else buf + ch
        if cands is not None and not _cand_ok(nb, cands, partial=True):
            return None
        if kind == "key" and cands is None:
            return (st[:-1] + (("str", kind, False, nb, None),), 0)      # free keys: kept for the duplicate check
        return (st[:-1] + (("str", kind, False, nb if cands is not None else None, cands),), 0)


def _cand_ok(buf, cands, partial):
    if cands is None or buf is None:
        return True
    return any(c.startswith(buf) for c in cands) if partial else buf in cands


NUM_END = ("zero", "int", "frac", "exp")        # accepting states of the JSON number DFA


def _num_step(q, ch, integer):
    """JSON number DFA: s -'-'-> m ; s|m -'0'-> zero ; s|m -[1-9]-> int ; int -d-> int ; zero|int -'.'-> f0 -d-> frac -d-> frac ;
    zero|int|frac -[eE]-> e0 -[+-]-> es ; e0|es|exp -d-> exp. Every reachable state can still reach an accepting one."""
    d = ch in DIG
    if q == "s":
        return "m" if ch == "-" else ("zero" if ch == "0" else ("int" if d else None))
    if q == "m":
        return "zero" if ch == "0" else ("int" if d else None)
    if q == "int" and d:
        return "int"
    if q in ("zero", "int") and ch == "." and not integer:
        return "f0"
    if q in ("f0", "frac") and d:
        return "frac"
    if q in ("zero", "int", "frac") and ch in "eE" and not integer:
        return "e0"
    if q == "e0" and ch in "+-":
        return "es"
    if q in ("e0", "es", "exp") and d:
        return "exp"
    return None


# ------------------------------------------------------------------------------------------------ XML tool-call automaton (F1 / Qwen)
class QwenCallAutomaton:
    """`\\n<function=NAME>\\n` then for each parameter `<parameter=P>\\nVALUE\\n</parameter>\\n`, then `</function>\\n`; VALUE: free
    text without the closing sequence (string parameters) or a JSON value of the parameter's schema. State tuples:
       ("lit", rest, then)      fixed text, then the state `then`
       ("name", buf)            function name (one of the tools)
       ("pname", fn, seen, buf) parameter name
       ("sval", fn, seen, tail) free string value; tail = longest suffix that is a prefix of "\\n</parameter>"
       ("jval", fn, seen, js)   JSON value (js = JsonAutomaton state), then "\\n</parameter>"
       ("after", fn, seen)      after a parameter: "<parameter=" or "</function>"
       ("done",)"""
    CLOSE = "\n</parameter>"

    def __init__(self, tools):
        self.fns = {}
        for t in tools or []:
            f = t.get("function", t)
            p = f.get("parameters") or {}
            self.fns[f["name"]] = dict(props=p.get("properties") or {}, req=tuple(p.get("required") or []))

    def start(self):
        return ("lit", "\n<function=", ("name", ""))

    @staticmethod
    def complete(state):
        return state[0] == "done" or (state[0] == "lit" and state[1] == "" and state[2] == ("done",))

    def step(self, s, ch):
        k = s[0]
        if k == "lit":
            rest, then = s[1], s[2]
            if not rest:
                return self.step(then, ch)
            if ch != rest[0]:
                return None
            return ("lit", rest[1:], then)
        if k == "name":
            buf = s[1]
            if ch == ">":
                return ("lit", "\n", ("after", buf, ())) if buf in self.fns else None
            nb = buf + ch
            return ("name", nb) if any(n.startswith(nb) for n in self.fns) else None
        if k == "after":                                   # ("after", fn, seen[, buf]): "<parameter=" or "</function>"
            fn, seen = s[1], s[2]; buf = (s[3] if len(s) > 3 else "") + ch
            f = self.fns[fn]
            opts = []
            if any(p not in seen for p in f["props"]):
                opts.append("<parameter=")
            if all(r in seen for r in f["req"]):
                opts.append("</function>")
            for o in opts:
                if o == buf:
                    return ("lit", "\n", ("done",)) if o == "</function>" else ("pname", fn, seen, "")
            return ("after", fn, seen, buf) if any(o.startswith(buf) for o in opts) else None
        if k == "pname":
            fn, seen, buf = s[1], s[2], s[3]
            props = self.fns[fn]["props"]
            if ch == ">":
                if buf not in props or buf in seen:
                    return None
                sch = props[buf]; ns = seen + (buf,)
                if (sch or {}).get("type") == "string" and "enum" not in sch:
                    return ("lit", "\n", ("sval", fn, ns, ""))
                ja = JsonAutomaton(sch)
                return ("lit", "\n", ("jval", fn, ns, ja.start(), ja))
            nb = buf + ch
            return ("pname", fn, seen, nb) if any(p.startswith(nb) and p not in seen for p in props) else None
        if k == "sval":
            fn, seen, tail = s[1], s[2], s[3]
            t2 = tail + ch
            while t2 and not self.CLOSE.startswith(t2):
                t2 = t2[1:]
            if t2 == self.CLOSE:
                return ("lit", "\n", ("after", fn, seen))
            return ("sval", fn, seen, t2)
        if k == "jval":
            fn, seen, js, ja = s[1], s[2], s[3], s[4]
            if ch == "\n" and ja.complete(js):                    # a complete value: the newline opens "</parameter>"
                return ("lit", "</parameter>\n", ("after", fn, seen))
            n = ja.step(js, ch)
            return None if n is None else ("jval", fn, seen, n, ja)
        return None


# ------------------------------------------------------------------------------------------------ token masks
class Vocab:
    """decoded text of every token id (cached per decode function), first characters, plain-string flags"""
    _cache = {}

    def __init__(self, decode, V, special_ids=(), key=None):
        key = (key if key is not None else id(decode), V)
        if key in Vocab._cache:
            self.__dict__ = Vocab._cache[key].__dict__; return
        self.V = V
        self.text = [decode([i]) for i in range(V)]
        sp = set(special_ids)
        self.ok = np.array([bool(t) and i not in sp and not (t.startswith("<|") and t.endswith("|>")) for i, t in enumerate(self.text)])
        self.first = np.array([ord(t[0]) if t else -1 for t in self.text], np.int64)
        self.plain = np.array([bool(t) and all(c not in '"\\' and ord(c) >= 0x20 for c in t) for t in self.text]) & self.ok
        self.lead_ws = np.array([len(t) - len(t.lstrip(WS)) for t in self.text], np.int64)     # leading whitespace run
        Vocab._cache[key] = self


class MaskedAutomaton:
    """automaton + vocabulary -> mask(state); end_ids allowed once the automaton is complete."""

    def __init__(self, auto, vocab, end_ids=()):
        self.a, self.v, self.end = auto, vocab, list(end_ids); self.cache = {}

    def run(self, state, text):
        for ch in text:
            state = self.a.step(state, ch)
            if state is None:
                return None
        return state

    def mask(self, state):
        base, k = _ws_split(state)
        if k:                                  # k blanks already used: the mask of the same state without them, minus the tokens
            m0 = self.mask(base)               # whose leading blanks would exceed WS_MAX (the rest of a token never depends on k)
            return m0 & (self.v.lead_ws + k <= WS_MAX)
        key = _hkey(state)
        m = self.cache.get(key)
        if m is not None:
            return m
        v = self.v
        firsts = np.unique(v.first[v.ok])
        allow_first = np.array([self.a.step(state, chr(c)) is not None for c in firsts.tolist()])
        cand = v.ok & np.isin(v.first, firsts[allow_first])
        m = np.zeros(v.V, bool)
        idx = np.flatnonzero(cand)
        plain_fast = _free_string(state)
        if plain_fast:
            pf = idx[v.plain[idx]]; m[pf] = True; idx = idx[~v.plain[idx]]
        for i in idx.tolist():
            if self.run(state, v.text[i]) is not None:
                m[i] = True
        if self.a.complete(state):
            m[self.end] = True
        self.cache[key] = m
        return m


def _ws_split(state):
    """(the same state with its blank counter at 0, blank counter) for states outside JSON strings; (state, 0) otherwise"""
    if not isinstance(state, tuple) or not state:
        return state, 0
    if state[0] == "json":
        b, k = _ws_split(state[1]); return ("json", b), k
    if state[0] == "lead":
        return ("lead", 0, state[2]), state[1]
    if state[0] == "jval":
        b, k = _ws_split(state[3]); return state[:3] + (b,) + state[4:], k
    if len(state) == 2 and isinstance(state[0], tuple) and isinstance(state[1], int):
        st, ws = state
        if ws and st and st[-1][0] not in ("str", "num", "lit", "elit"):
            return (st, 0), ws
    return state, 0


def _hkey(state):
    if isinstance(state, tuple) and state and state[0] == "jval":
        return ("jval",) + state[1:4]
    return state


def _free_string(state):
    """inside a JSON string without candidate restriction (any plain character keeps the state shape)"""
    if isinstance(state, tuple) and state and state[0] == "json":
        return _free_string(state[1])
    if isinstance(state, tuple) and state and state[0] == "jval":
        return _free_string(state[3])
    try:
        st = state[0] if isinstance(state[0], tuple) else None
        if st and st[-1][0] == "str" and st[-1][4] is None and st[-1][2] is False:
            return st[-1][1] == "val"
    except (TypeError, IndexError):
        pass
    if isinstance(state, tuple) and state and state[0] == "sval":
        return False
    return False


# ------------------------------------------------------------------------------------------------ per-model constraints
_AUTO_CACHE = {}          # automata (and their per-state masks) shared between requests: key = vocabulary, schema
class InklingConstraint:
    """Inkling: the body of a tool-call message (after <|content_invoke_tool_json|>) must be {"name": <tool>, "args": <its schema>};
    with response_format, the body of an answer message (after <|content_text|>) must be JSON of the given schema. Then only
    <|end_message|> is allowed. Outside those bodies: no mask."""
    INVOKE, TEXT, END_MSG, MSG = 200049, 200004, 200010, 200001

    def __init__(self, decode, V, tools=None, response_schema=None, json_mode=False, vocab_key=None):
        self.vocab = Vocab(decode, V, special_ids=range(199998, 200064), key=vocab_key)
        self.decode = decode; self.tools = {}
        for t in tools or []:
            f = t.get("function", t); self.tools[f["name"]] = f.get("parameters") or {}
        self.resp = (response_schema if response_schema is not None else ({} if json_mode else None))
        self.autos = {}
        self.hist = []                                  # tokens since the last message header
        self.state = None; self.ma = None

    def _body_auto(self, kind, header_name):
        key = (kind, header_name)
        gkey = (id(self.vocab), kind, header_name, json.dumps(self.tools.get(header_name) if kind == "tool" else self.resp, sort_keys=True),
                tuple(sorted(self.tools)) if kind == "tool" else ())
        if key not in self.autos and gkey in _AUTO_CACHE:
            self.autos[key] = _AUTO_CACHE[gkey]
        if key not in self.autos:
            if kind == "tool":
                if header_name in self.tools:
                    sch = {"type": "object", "properties": {"name": {"const": header_name}, "args": self.tools[header_name] or {"type": "object"}},
                           "required": ["name", "args"], "additionalProperties": False}
                else:
                    sch = {"type": "object", "properties": {"name": {"enum": sorted(self.tools)}, "args": {"type": "object"}},
                           "required": ["name", "args"], "additionalProperties": False}
            else:
                sch = self.resp if self.resp else None
            self.autos[key] = MaskedAutomaton(JsonAutomaton(sch), self.vocab, end_ids=[self.END_MSG])
            if len(_AUTO_CACHE) > 64:
                _AUTO_CACHE.clear()
            _AUTO_CACHE[gkey] = self.autos[key]
        return self.autos[key]

    def _advance(self, st, t):
        """(header ids, mode, auto, state) after token t"""
        hdr, mode, ma, s = st
        if t == self.MSG:
            return ([], "header", None, None)
        if mode == "header":
            if t == self.INVOKE and self.tools:
                ma = self._body_auto("tool", self.decode(hdr).strip()); return (hdr, "body", ma, ma.a.start())
            if t == self.TEXT and self.resp is not None:
                ma = self._body_auto("resp", None); return (hdr, "body", ma, ma.a.start())
            if t >= 199998:
                return (hdr, "free", None, None)
            return (hdr + [t], "header", None, None)
        if mode == "body":
            if t == self.END_MSG:
                return (hdr, "free", None, None)
            s2 = ma.run(s, self.vocab.text[t]) if (s is not None and 0 <= t < self.vocab.V and self.vocab.ok[t]) else None
            return (hdr, "body", ma, s2)               # None: a token outside the grammar (only possible unconstrained)
        return st

    def init(self):
        self.cur = ([], "free", None, None)

    def advance(self, t):
        if not hasattr(self, "cur"):
            self.init()
        self.cur = self._advance(self.cur, int(t))

    def mask_after(self, extra=()):
        if not hasattr(self, "cur"):
            self.init()
        st = self.cur
        for t in extra:
            st = self._advance(st, int(t))
        hdr, mode, ma, s = st
        if mode != "body" or s is None:
            return None
        return ma.mask(s)


class QwenConstraint:
    """F1: inside <tool_call> ... </tool_call> the XML form of the template with the tools' names / parameters / value types;
    with response_format, the answer (after </think>, or from the start without thinking) must be JSON then <|im_end|>."""

    def __init__(self, decode, token_id, V, tools=None, response_schema=None, json_mode=False, thinking=True, vocab_key=None):
        self.T_CALL, self.T_ECALL = token_id("<tool_call>"), token_id("</tool_call>")
        self.T_ETHINK, self.T_END = token_id("</think>"), token_id("<|im_end|>")
        specials = [x for x in (self.T_CALL, self.T_ECALL, self.T_ETHINK, self.T_END, token_id("<think>"), token_id("<|endoftext|>")) if x is not None]
        self.vocab = Vocab(decode, V, special_ids=specials, key=vocab_key)
        ck = (id(self.vocab), "qcall", json.dumps(tools, sort_keys=True, default=str))
        if tools and ck not in _AUTO_CACHE:
            _AUTO_CACHE[ck] = MaskedAutomaton(QwenCallAutomaton(tools), self.vocab, end_ids=[self.T_ECALL])
        self.call = _AUTO_CACHE[ck] if tools else None
        resp = response_schema if response_schema is not None else ({} if json_mode else None)
        self.resp = None
        if resp is not None:
            ja = JsonAutomaton(resp if resp else None)
            self.resp = MaskedAutomaton(_LeadingWs(ja), self.vocab, end_ids=[self.T_END])
        if thinking:
            self.cur = ("think", None)
        elif self.resp is not None:
            self.cur = ("resp", self.resp.a.start())
        else:
            self.cur = ("free", None)
        # the response cache is per vocabulary + schema (shared between requests, like the tool-call automaton)
        if self.resp is not None:
            rk = (id(self.vocab), "qresp", json.dumps(resp, sort_keys=True, default=str))
            self.resp = _AUTO_CACHE.setdefault(rk, self.resp)
            if self.cur[0] == "resp":
                self.cur = ("resp", self.resp.a.start())

    def _advance(self, st, t):
        mode, s = st
        if mode == "think":
            if t == self.T_ETHINK:
                return ("resp", self.resp.a.start()) if self.resp else ("free", None)
            return st
        if mode == "free":
            if t == self.T_CALL and self.call:
                return ("call", self.call.a.start())
            return st
        if mode == "call":
            if t == self.T_ECALL:
                return ("free", None)
            s2 = self.call.run(s, self.vocab.text[t]) if (s is not None and self.vocab.ok[t]) else None
            return ("call", s2)
        if mode == "resp":
            if t == self.T_END:
                return ("free", None)
            s2 = self.resp.run(s, self.vocab.text[t]) if (s is not None and self.vocab.ok[t]) else None
            return ("resp", s2)
        return st

    def advance(self, t):
        self.cur = self._advance(self.cur, int(t))

    def mask_after(self, extra=()):
        st = self.cur
        for t in extra:
            st = self._advance(st, int(t))
        mode, s = st
        if mode == "call" and s is not None:
            return self.call.mask(s)
        if mode == "resp" and s is not None:
            return self.resp.mask(s)
        return None


class _LeadingWs:
    """JSON automaton that also accepts leading whitespace (the F1 answer starts with "\\n\\n" after </think>)"""

    def __init__(self, ja):
        self.ja = ja

    def start(self):
        return ("lead", 0, self.ja.start())

    def complete(self, s):
        return s[0] == "json" and self.ja.complete(s[1])

    def step(self, s, ch):
        if s[0] == "lead":
            if ch in WS and s[1] < WS_MAX:
                return ("lead", s[1] + 1, s[2])
            n = self.ja.step(s[2], ch)
            return None if n is None else ("json", n)
        n = self.ja.step(s[1], ch)
        return None if n is None else ("json", n)
