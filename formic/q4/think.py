"""Reasoning guard of Formic V2 (Qwen4-35B-A3B): the reasoning of an answer always ends, and a healthy one is left untouched.

What goes wrong. The model closes its reasoning (</think>) right after a short sentence that says what comes next: "Let me run
the tests." When it does not close there -- one draw out of ten -- it writes another such sentence, and every one of them makes
the next closing less likely: measured on this package (one agent turn, 2026-12-26), 0.89 after the first, 0.70 after four
more, 0.11 after eight, 0.01 after twenty-four. Under top_p 0.95 the closing token then leaves the candidates: the loop cannot
end any more. A reasoning that looped once and stays in the history makes the next one loop much more often. The official
weights do it too (huggingface.co/Qwen/Qwen4-35B-A3B/discussions/132). A long reasoning can also run into the limit of the
request without ever closing: the client then gets an empty answer.

What the guard does while a reasoning is written, one token at a time, on the rows the engine draws from:
  * memory: at the end of a sentence that only announces ("Let me do it.", "OK, running it now."), the probability of closing
    is never lower than the highest one the model gave at the announcements just before. Anything new -- a sentence that says
    something, code, a doubt ("Wait, ...") -- clears the memory;
  * stop: `announce_max` announcements in a row, a passage written for the third time, or a run of tokens that repeats itself:
    the reasoning is closed at the end of the sentence (never the answer, never a tool call);
  * reserve: near the limit of the request the reasoning is closed while there is room left to answer (an eighth of the limit,
    a quarter when the request has tools; 1 024 to 4 096 tokens, never more than a third of the limit); `budget` closes it after a chosen number of tokens.
Nothing else is changed: as long as no rule applies the row is drawn as it is, with the same uniform, so an answer is the one
the engine gave without the guard, token for token, at equal seed.

clean_reasoning() is the other half: the reasoning of an earlier turn that did loop is put back in the prompt without its
repetitions (a healthy one is returned as it is)."""
import re
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
import numpy as np

THINK_O, THINK_C = 248068, 248069

# Longest reasoning of a request with tools when nobody says otherwise: in 346 answers of a real agent session (2026-12-13) the
# longest one that led anywhere had 10 497 tokens, reasoning and call together.
AGENT_BUDGET = 16384
# The last words of a reasoning closed at its limit, or while it repeated itself. Measured on this package (2026-12-26, long
# reasonings closed at 26 places): 17 right answers with the sentence, 13 without; none was left unfinished. Not written when the
# request has tools: the right one was called 36 times out of 40 without a sentence, 31 with this one (4 answers without a call).
CLOSING = "\n\nI have thought enough: I give my best answer now."
# What the model reads in its own reasoning when it has been going on for very long: it stays free to go on.
REMINDER = "\n\nI have been thinking about this for a long time. Let me settle on the best answer I have and finish."


@dataclass
class Rules:
    memory: bool = True          # the closing probability remembered over consecutive announcements
    stop: bool = True            # announcements in a row / repetitions: the reasoning is closed
    announce_max: int = 6        # announcements in a row that close the reasoning (healthy reasonings measured: at most 2)
    reserve: int = -1            # tokens kept for the answer (-1: an eighth of the limit, a quarter with tools, 1 024 to 4 096, at most a third; 0: none)
    tools: bool = False          # the answer may be a tool call: a file to write is longer than an explanation
    budget: int = 0              # longest reasoning in tokens (0: no limit)
    remind: int = 0              # every so many tokens of reasoning, REMINDER is written in it (0: never)

    def kept(self, max_new):
        if self.reserve >= 0: return min(self.reserve, max_new)
        return max(min(1024, max_new // 3), min(4096, max_new // (4 if self.tools else 8)))       # (an answer after a closing: 490 tokens in the middle, 837 at most)


# ---------------------------------------------------------------- sentences
# Words that may come before an announcement ("OK, now let me ...").
_LEAD = (r"(?:(?:ok(?:ay)?|alright|all right|right|good|great|perfect|fine|yes|yep|yeah|so|now|then|and|well|sure|done|ready|next|finally|again|anyway|enough|just|"
         r"bon|bien|tr[eè]s bien|parfait|donc|alors|maintenant|ensuite|puis|et|oui|d'accord|allez|voil[aà]|"
         r"gut|also|jetzt|dann|nun|bueno|vale|ahora|entonces|perfecto)(?![\w-])[\s,.;:!…–—-]*|(?:好的?|那么?|现在|接下来|然后|所以)[\s，、。！,.!]*)*")
# What announces an action, or the answer. _GO: the beginning of the sentence is enough; _ALONE: the whole sentence.
_VERB = (r"(?:runn|read|call|execut|apply|writ|edit|creat|updat|fix|mak|implement|add|send|search|open|launch|issu|perform|finaliz|answer|respond|output|produc|generat|submitt|invok|"
         r"proceed|start|begin|continu|mov|do|go|patch|try|grab|fetch|load|print|test|inspect|look|renam|list|grepp|install|commit|deliver|provid|return|check)ing")
_GO = (r"(?:let me|let's|let us|lemme|i'll|i will|i shall|i(?:'m| am) (?:just )?(?:going to|gonna|about to|now " + _VERB + "|" + _VERB + r")|i(?:'m| am) ready|i should (?:now|just|stop)|i (?:really |just )?(?:need|have|must|ought) (?:to )?(?:just|stop|really|now|(?:output|act|call|emit|issue|go|proceed)(?= (?:now|ahead|it|this|something|the (?:tool|call|command|read|edit))\b|\W*$))|i want to|"
       r"i(?:'m| am) stuck|i keep (?:failing|repeating|saying|announcing)|enough of this|done (?:deliberating|thinking|planning|talking)|"
       r"time to|going to|about to|"
       r"je (?:vais|lance|lis|passe|commence|m'y)|j'(?:y vais|ex[eé]cute|applique|appelle|[eé]cris|ouvre)|allons-y|on (?:y va|lance|passe [aà]|commence)|c'est parti|"
       r"(?:lan[cç]|lis|appel|ex[eé]cut|appliqu|[eé]criv|modifi|commen[cç]|proc[eé]d|pass)ons|"
       r"ich (?:werde|lese|f[uü]hre)|lass(?:t)? (?:mich|uns)|los geht|voy a|vamos a|procedo)(?![\w-])")
_GOZ = r"(?:让我们?|我(?:来|将|要|会|现在|先|就|直接)|开始|执行|调用|运行|继续)"
_SAYS = r"(?!.*\b(?:shows?|is|are|was|were|gives?|means?|would|will|requires?|reveals?|returns?|makes?|needs?|takes?|has|have|had|fails?|works?|seems?|looks?|can|could|should|may|might)\b)"
_ALONE = (r"(?:go(?: ahead| on| now| for it)?(?: and \w+(?: it| this| now)?)?|proceed(?: now| with (?:it|this|that))?|start(?: now)?|begin(?: now)?|continue|do (?:it|this|that|so)(?: now)?|here (?:(?:we|i) go|goes|it is|it goes)|this is it|moving on|no more \w+|stop (?:stalling|repeating)|"
          r"(?:read|run|execute|apply|write|edit|call|fix|make|send|search|open|launch|issue|perform|finalize|submit|invoke|act|emit|do|grep|bash|glob|sed|cat|list|typecheck|commit|test)(?: (?:it|this|that|now|away|file|the (?:file|tool|call|edit|command|read|tests?|search)|tool|call|command))*|"
          + _VERB + r"\b" + _SAYS + r"[^,]*|(?:the |my )?(?:final |correct |best )?answer(?: is| would be|:)?\W*(?:option\W*)?\w{0,4}|"
          r"(?:la )?r[eé]ponse(?: finale)?(?: est|\s?:)?\W*\w{0,4}|答案(?:是|：|:)?\W*\w{0,4})\W*$")
# Announces more thinking, not an action: closing there is left to the model alone.
_MORE = re.compile(r"\b(?:think|reconsider|consider|double[- ]?check|re-?check|check|verify|re-?verify|re-?examine|examine|re-?evaluate|evaluate|re-?calculate|calculate|re-?compute|compute|derive|analy[sz]e|"
                   r"reason|recall|remember|reflect|count|enumerate|estimate|try|see|figure|work (?:out|through|this)|walk through|explore|look (?:again|closer|more)|re-?read|re-?think|revisit|assume|suppose|define|denote|"
                   r"break (?:this|it) down|clarify|be careful|be precise|compare|simplify|solve|expand|test (?:this|it) with|"
                   r"r[eé]fl[eé]chi\w*|v[eé]rifi\w*|rev[eé]rifi\w*|re?calcul\w*|r[eé]examin\w*|reconsid[eé]r\w*|consid[eé]r\w*|analys\w*|r[eé]capitul\w*|compt(?:er|ons)|voir|regard\w*|compar\w*|"
                   r"pr[uü]f\w*|[uü]berleg\w*|pensar|verificar|comprobar)\b|想|检查|验证|考虑|分析|计算|思考|看看|确认", re.I)
_ANN = re.compile("^" + _LEAD + "(?:" + _GO + "|" + _GOZ + "|" + _ALONE + ")", re.I); _ACK = re.compile("^" + _LEAD + r"\W*$", re.I)
_DOUBT = re.compile(r"\b(?:wait|but|hmm+|however|actually|hold on|unless|what if|maybe|perhaps|alternatively|instead|except|not sure|unsure|mais|attends?|attention|cependant|en fait|peut-[eê]tre|sauf|aber|warte|moment|pero|espera)\b|\?|但|等等|不过|其实|可能|也许", re.I)
_SOFT = re.compile(r"\b(let me|let's|i'll|i will|i should|need to|have to|must|now|just|and) actually\b", re.I)      # "let me actually run it" is no doubt
_CODE = re.compile(r"[=(){}\[\];<>|\\]|\d{3,}|\*\*\w|^\s*(?:[-*#>+]|\d+[.)])\s|https?:")
_CJK = re.compile(r"[\u3400-\u9fff\u3040-\u30ff\uac00-\ud7af]")
_FINAL = ".!?…。！？:："                                    # what ends a sentence (followed by a blank, except in Chinese and Japanese)
_CLOSERS = "\"'”’»)*_`"


def words(s):
    """length of a sentence in words (two Chinese or Japanese characters count as one)"""
    c = len(_CJK.findall(s)); return len(_CJK.sub(" ", s).split()) + (c + 1) // 2


def norm(s):
    return " ".join(re.findall(r"\w+", s.lower()))


@lru_cache(maxsize=4096)
def kind(s):
    """'go': a short sentence that only announces an action or the answer; 'more': one that announces more thinking;
    'text': anything else (it may say something new)."""
    s = _SOFT.sub(r"\1", s.strip()); a = re.sub(r"\((\w{1,3})\)", r"\1", re.sub(r"[`\"“”«»*_]", "", s)).strip()       # "(B)" is an answer, not code
    if not s or words(s) > 12 or _CODE.search(a) or _DOUBT.search(s): return "text"
    if _ACK.match(a): return "go"
    if not _ANN.match(a): return "text"
    return "more" if _MORE.search(a) else "go"


def _cut(buf):
    """(sentence, rest) when buf holds a finished sentence -- closed by a blank, or by a line break -- else None"""
    for i, c in enumerate(buf):
        if c == "\n": return buf[:i], buf[i + 1:]
        if c in _FINAL:
            j = i + 1
            while j < len(buf) and (buf[j] in _FINAL or buf[j] in _CLOSERS): j += 1
            if j < len(buf) and buf[j] in " \t": return buf[:j], buf[j + 1:]
            if c in "。！？" and j < len(buf): return buf[:j], buf[j:]
    return None


def ends_sentence(buf):
    s = buf.rstrip(_CLOSERS); return bool(s) and s[-1] in _FINAL


def period(a, span, most, share):
    """the period with which the last `span` tokens of a repeat themselves (span tokens equal, at `share`, to those p before), else 0"""
    n = len(a)
    if n < span + 1: return 0
    x = a[n - span:]; last = a[-1]
    for p in range(1, min(most, n - span) + 1):
        if a[-1 - p] == last and np.count_nonzero(x == a[n - span - p:n - p]) >= share * span: return p
    return 0


# spans watched: (tokens, longest period, share of equal tokens). A short pattern is seen sooner, and must then be almost exact (a
# table or a list of records written in the reasoning is not a loop); the last line is close to the one measured in arXiv 2612.11997
# (window 2 048, period up to 1 024, 90 %, from token 3 072 on).
SPANS = ((256, 24, 0.98), (640, 96, 0.98), (2048, 1024, 0.95))


class Sentences:
    """What the sentences of a reasoning say, one after the other: how many in a row bring nothing new."""

    def __init__(self):
        self.seen = {}; self.code = False; self.run = 0; self.stale = 0; self.mem = 0.0; self.more = 0

    def add(self, s, p=0.0):
        """a finished sentence, and the probability of closing the model gave at its end. Returns its kind ('blank', 'go',
        'more', 'again': already written, 'text')."""
        t = s.strip()
        if t.startswith("```"): self.code = not self.code; self._new(); return "text"
        if not t: return "blank"
        if self.code: self._new(); return "text"
        k = kind(t); q = norm(t); n = self.seen.get(q, 0) if q else 0
        if q: self.seen[q] = n + 1
        if k == "text" and n and not _CODE.search(t) and ends_sentence(t): k = "again"
        if k == "go": self.run += 1; self.mem = max(self.mem, p)
        elif k == "more":
            self.run += 1
            if p >= 0.1: self.mem = max(self.mem, p)
        elif k == "again":
            if n >= 2 and words(t) >= 3: self.stale += 1        # the third time, or more
        else: self._new()
        return k

    def _new(self):
        self.run = 0; self.stale = 0; self.mem = 0.0


class ThinkGuard:
    """The guard of one answer. The engine (engine.Drawing) calls row() with the best logits of a position before the token is drawn, and push()
    with the token drawn; row(..., real=False) is for a draft (nothing is remembered)."""

    CLOSE = THINK_C

    def __init__(self, tok, max_new, temperature=1.0, rules=None, prompt_ids=None, phrase=(), reminder=()):
        self.r = rules or Rules(); self.tok = tok; self.phrase = [int(x) for x in phrase]; self.reminder = [int(x) for x in reminder]; self.next = self.r.remind if self.reminder else 0; self.reminded = 0; self.T = float(temperature) if temperature and temperature > 0 else 0.0
        self.open = prompt_ids is None or (len(prompt_ids) > 0 and int(prompt_ids[-1]) == THINK_O)
        self.max_new = int(max_new); self.last = self.max_new - self.r.kept(self.max_new) if self.r.reserve != 0 else self.max_new + 1
        self.wait = min(128, max(1, (self.max_new - self.last) // 2))
        if self.r.budget > 0: self.last = min(self.last, self.r.budget); self.wait = min(128, max(1, (self.max_new - self.last) // 2))
        self.n = 0; self.buf = ""; self.S = Sentences(); self.ids = []; self.pc = 0.0; self.refused = 0; self.why = None; self.loop = 0; self.raised = 0; self.forced = deque()
        self.dec = None; self._blank = {}

    # ------------------------------------------------ the text of the tokens
    def _text(self, t):
        if self.dec is None:
            import codecs
            self.dec = codecs.getincrementaldecoder("utf-8")("replace")
        return self.dec.decode(self.tok.token_bytes(t))

    def blank(self, t):
        """the token starts with a blank, or closes the reasoning: the sentence before it is finished"""
        b = self._blank.get(t)
        if b is None:
            try: x = self.tok.token_bytes(t)
            except Exception: x = b""
            b = self._blank[t] = t == THINK_C or x[:1] in (b" ", b"\n", b"\t", b"\r")
        return b

    # ------------------------------------------------ one position
    def row(self, v, ix, real=True):
        """v, ix: the best logits of the position and their tokens, decreasing. Returns None (draw as usual), a token to write
        whatever the row says, or a probability (float): the one of closing here -- the token is drawn as usual, then replaced by
        </think> with the probability that is missing (engine.Drawing): the text is the one without the guard, closed sooner."""
        if not self.open: return None
        if self.forced: return self.forced[0]
        due = self.why is not None or self.n >= self.last
        end = ends_sentence(self.buf)
        if not end and not due:
            if real: self.pc = 0.0
            return None
        z = np.asarray(v, dtype=np.float64) / (self.T or 1.0); p = np.exp(z - z[0]); p /= p.sum()
        w = np.flatnonzero(np.asarray(ix) == THINK_C); pc = float(p[w[0]]) if len(w) else 0.0
        if real: self.pc = pc
        fin = end and sum(float(p[i]) for i in range(len(p)) if self.blank(int(ix[i]))) >= 0.5       # the model itself ends the sentence here
        if due:
            late = self.n - (self.last if self.why is None else self.loop)
            if not fin and late < self.wait: return None        # the sentence is finished first, unless it goes on
            if self.phrase and real and self.max_new - self.n >= 8 * len(self.phrase):      # (a very short limit: every token left is for the answer)
                self.why = self.why or self._due(); self.forced = deque(self.phrase + [THINK_C]); return self.forced[0]
            return THINK_C
        if not fin or self.S.code: return None
        if self.next and self.n >= self.next and real:
            self.next += self.r.remind; self.reminded += 1; self.forced = deque(self.reminder); return self.forced[0]
        k = kind(self.buf); s = self.S
        if k == "text": return None
        if self.r.stop and s.run + 1 >= self.r.announce_max: return THINK_C
        if not self.r.memory or k != "go" or s.run < 1: return None
        f = max(s.mem, pc)
        if f <= 0.01: return None
        if not self.T:                                         # always the best token: closed once a draw would have been more likely than not to
            return THINK_C if 1.0 - (1.0 - f) ** (s.run + 1) >= 0.5 else None
        return f                                               # drawn as usual, then closed with what is missing to reach f

    def push(self, t):
        """the token written at this position"""
        t = int(t)
        if not self.open: return
        self.n += 1
        if self.forced and t == self.forced[0]: self.forced.popleft()
        if t == THINK_C:
            self.open = False
            if self.why is None and self.n - 1 >= self.last: self.why = self._due()
            elif self.why is None and self.r.stop and kind(self.buf) != "text" and self.S.run + 1 >= self.r.announce_max: self.why = "announcements"
            return
        self.ids.append(t); self.buf += self._text(t)
        if "\n" in self.buf or len(self.buf) > 1 and (self.buf[-1] in " \t" or self.blank(t)) or _CJK.search(self.buf[-2:] or ""):
            while True:
                c = _cut(self.buf)
                if c is None: break
                self.S.add(c[0], self.pc); self.buf = c[1]
        if len(self.buf) > 4000: self.S._new(); self.buf = self.buf[-200:]
        if self.r.stop and self.why is None:
            if self.S.stale >= 8: self._loop("repeated sentences")
            elif self.n % 64 == 0 and self.n >= 256:
                a = np.asarray(self.ids[-(SPANS[-1][0] + SPANS[-1][1] + 1):])
                for span, most, share in SPANS:
                    if (span < 2048 or self.n >= 3072) and period(a, span, most, share): self._loop("repetition"); break

    def _due(self):
        return "budget" if self.r.budget and self.last == self.r.budget else "limit"

    def _loop(self, why):
        self.why = why; self.loop = self.n

    def stats(self):
        """for the counters of the answer: tokens of reasoning, and what closed it when the guard did"""
        return dict(tokens=self.n - (0 if self.open else 1), closed=("open" if self.open else self.why or "model"))


# ---------------------------------------------------------------- the reasoning of earlier turns
def _split(text):
    """[(sentence, what separates it from the next one)], whose concatenation is the text"""
    out = []; i = 0; n = len(text)
    while i < n:
        j = i
        while j < n:
            c = text[j]
            if c == "\n": break
            if c in _FINAL:
                k = j + 1
                while k < n and (text[k] in _FINAL or text[k] in _CLOSERS): k += 1
                if k >= n or text[k] in " \t\n" or c in "。！？": j = k; break
                j = k; continue
            j += 1
        k = j
        while k < n and text[k] in " \t\n": k += 1
        if k == i: k = i + 1; j = k
        out.append((text[i:j], text[j:k])); i = k
    return out


def _unroll(text):
    """a passage that repeats itself at once (the same characters, 8 times or more, over 200 characters or more) is written once"""
    n = len(text)
    if n < 256: return text
    a = np.frombuffer(text.encode("utf-32-le"), dtype=np.uint32)
    for p in range(1, min(400, n // 8) + 1):
        need = max(200, 7 * p); eq = a[p:] == a[:-p]
        if np.count_nonzero(eq) < need: continue
        e = np.concatenate(([0], np.cumsum(~eq))); brk = np.flatnonzero(~eq); st = np.concatenate(([0], brk + 1)); en = np.concatenate((brk, [len(eq)]))
        j = int(np.argmax(en - st))
        if en[j] - st[j] >= need:                              # text[st : en + p] is a repetition of period p: its first period is kept
            return _unroll(text[:st[j] + p] + text[en[j] + p:])
    return text


@lru_cache(maxsize=8192)
def clean_reasoning(text):
    """The reasoning of an earlier turn as it goes back in the prompt: unchanged unless it looped. In a reasoning that did, a run
    of four announcements or more keeps its first one, a passage repeated on the spot is written once, and a sentence of more
    than 12 words already written twice is not written a third time."""
    if len(text) < 24: return text
    t = _unroll(text); parts = _split(t); S = Sentences(); out = []; run = []; hit = t is not text and t != text; long_ = {}
    def flush(end):
        nonlocal hit, run
        if len(run) >= 4: hit = True; out.append((run[0][0], run[-1][1] if not end else "")); 
        else: out.extend(run)
        run = []
    for s, sep in parts:
        was = S.code; k = S.add(s)
        if k == "blank": (run if run else out).append((s, sep)) if s or sep else None; continue
        if k in ("go", "more"): run.append((s, sep)); continue
        if k == "again" and not was:
            q = norm(s)
            if S.seen.get(q, 0) >= 3 and words(s) > 12: hit = True; continue
            if run: run.append((s, sep)); continue              # an old sentence between two announcements does not end the run
        flush(False); out.append((s, sep))
    flush(True)
    if not hit: return text
    return "".join(s + sep for s, sep in out).rstrip()
