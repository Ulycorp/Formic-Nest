"""Prefix cache shared between requests and turns (W3, criterion ST2).

The two models carry recurrent / convolution states (F1: GDN + conv; Inkling: conv histories, sliding KV rings), so a state cannot be
cut back to an arbitrary position: only positions where a snapshot was taken can be restored, then the rest of the prompt is fed
(prefill = token-by-token decoding, bit for bit: criteria I3 / G3). Snapshot positions:
  * the end of every prompt (multi-turn chats, tool loops: the next prompt extends it even when the template re-renders the
    previous answer differently from the generated tokens);
  * the longest common prefix with a recent prompt (a shared system prompt / tool declaration): learned from the last prompts, taken
    during the prefill of the second prompt that shares it.
Entries are evicted least-recently-used beyond the byte budget. Restoring an entry and feeding the rest gives the logits of a full
recompute (tools/state_test.py, ST1) -> same tokens (ST2, tools/prefix_test.py)."""
from collections import OrderedDict


def lcp(a, b):
    n = min(len(a), len(b)); i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


class Entry:
    __slots__ = ("tokens", "snap", "nbytes", "aux", "hits")

    def __init__(self, tokens, snap, nbytes, aux=None):
        self.tokens, self.snap, self.nbytes, self.aux, self.hits = tuple(tokens), snap, int(nbytes), aux, 0


class PrefixCache:
    def __init__(self, budget_bytes, min_tokens=32, recent=16):
        self.budget = int(budget_bytes); self.min_tokens = int(min_tokens)
        self.entries = OrderedDict(); self.used = 0
        self.recent = []; self.n_recent = int(recent)
        self.stats = dict(lookups=0, hits=0, reused_tokens=0, saved=0, evicted=0, bytes=0)

    def enabled(self):
        return self.budget > 0

    def best(self, ids, floor=0):
        """longest entry that is a strict prefix of ids and longer than floor (tokens already usable from the live state)"""
        self.stats["lookups"] += 1
        best = None
        for e in self.entries.values():
            n = len(e.tokens)
            if floor < n < len(ids) and (best is None or n > len(best.tokens)) and tuple(ids[:n]) == e.tokens:
                best = e
        if best is not None:
            self.entries.move_to_end(best.tokens); best.hits += 1
            self.stats["hits"] += 1; self.stats["reused_tokens"] += len(best.tokens)
        return best

    def boundary(self, ids):
        """position worth a snapshot during this prompt's prefill: the longest common prefix (>= min_tokens, < len(ids)) with a
        recent prompt, if no entry already sits there; None otherwise"""
        b = 0
        for r in self.recent:
            c = lcp(r, ids)
            if c < len(ids) and c > b:
                b = c
        if b >= self.min_tokens and tuple(ids[:b]) not in self.entries:
            return b
        return None

    def note_prompt(self, ids):
        t = tuple(ids)
        self.recent = [r for r in self.recent if r != t][-(self.n_recent - 1):] + [t]

    def has(self, tokens):
        return tuple(tokens) in self.entries

    def put(self, tokens, snap, nbytes, aux=None):
        t = tuple(tokens)
        if not self.enabled() or len(t) < self.min_tokens or nbytes > self.budget:
            return False
        if t in self.entries:
            self.entries.move_to_end(t); return True
        while self.entries and self.used + nbytes > self.budget:
            _, old = self.entries.popitem(last=False); self.used -= old.nbytes; self.stats["evicted"] += 1
            free = getattr(old.snap, "free", None)
            if free:
                free()
        self.entries[t] = Entry(t, snap, nbytes, aux); self.used += nbytes
        self.stats["saved"] += 1; self.stats["bytes"] = self.used
        return True

    def clear(self):
        for e in self.entries.values():
            free = getattr(e.snap, "free", None)
            if free:
                free()
        self.entries.clear(); self.used = 0; self.stats["bytes"] = 0

    def info(self):
        return dict(self.stats, entries=len(self.entries), budget=self.budget)
