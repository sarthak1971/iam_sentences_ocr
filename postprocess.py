"""Lexicon + confusion-aware post-processing for HTR output.

Only touches alphabetic tokens that are NOT already valid words, and only
accepts a correction when it is cheap under an HTR-specific confusion cost.
Usage:
    pp = PostProcessor(extra_words=training_label_words)
    fixed = pp.correct_line(prediction_text)
"""
import os
import re
import math
import symspellpy
from symspellpy import SymSpell, Verbosity

# Characters the recogniser commonly mixes up (symmetric). Substituting within
# a group costs little; any other substitution costs 1.0.
CONFUSION_GROUPS = [
    "ce", "ao", "oe", "ae", "ou", "nu", "nr", "rv", "rs", "ri", "il", "lt",
    "ft", "fl", "tl", "ij", "hb", "hk", "bl", "mn", "wu", "tr", "gq", "gy",
    "py", "ya", "sa", "ep", "dl", "dd", "cl", "ei", "ni", "ui", "ln", "hn",
]
CONF = {}
for g in CONFUSION_GROUPS:
    CONF[(g[0], g[1])] = CONF[(g[1], g[0])] = 0.4

SUB_DEFAULT, INDEL = 1.0, 0.9


def weighted_edit(a: str, b: str) -> float:
    a, b = a.lower(), b.lower()
    prev = [j * INDEL for j in range(len(b) + 1)]
    for i in range(1, len(a) + 1):
        cur = [i * INDEL]
        for j in range(1, len(b) + 1):
            sub = 0.0 if a[i - 1] == b[j - 1] else CONF.get((a[i - 1], b[j - 1]), SUB_DEFAULT)
            cur.append(min(prev[j] + INDEL, cur[j - 1] + INDEL, prev[j - 1] + sub))
        prev = cur
    return prev[-1]


def match_case(src: str, dst: str) -> str:
    if src.isupper() and len(src) > 1:
        return dst.upper()
    if src[:1].isupper():
        return dst[:1].upper() + dst[1:]
    return dst


class PostProcessor:
    def __init__(self, extra_words=(), extra_count=5_000_000,
                 max_cost=1.3, min_len=3, freq_weight=0.08, protect_capitalised=True,
                 use_context=True, context_ratio=50.0, cap_cost=0.5, ctx_min=0):
        self.sym = SymSpell(max_dictionary_edit_distance=2, prefix_length=7)
        path = os.path.join(os.path.dirname(symspellpy.__file__),
                             "frequency_dictionary_en_82_765.txt")
        self.sym.load_dictionary(path, term_index=0, count_index=1)
        # words seen in YOUR training labels (IAM vocabulary, names, etc.)
        for w in set(extra_words):
            w = w.lower()
            if w.isalpha():
                self.sym.create_dictionary_entry(w, extra_count)
        self.bigrams = {}
        bpath = os.path.join(os.path.dirname(symspellpy.__file__),
                             "frequency_bigramdictionary_en_243_342.txt")
        for line in open(bpath, encoding="utf8"):
            a, b, c = line.split()
            self.bigrams[(a, b)] = int(c)
        self.use_context, self.context_ratio, self.cap_cost, self.ctx_min = use_context, context_ratio, cap_cost, ctx_min
        self.max_cost, self.min_len = max_cost, min_len
        self.freq_weight, self.protect_cap = freq_weight, protect_capitalised

    def _known(self, w: str) -> bool:
        return w.lower() in self.sym.words

    def correct_word(self, w: str) -> str:
        if len(w) < self.min_len or not w.isalpha() or self._known(w):
            return w
        # capitalised unknown words are usually names / foreign words: leave alone
        cap_only_cheap = self.protect_cap and w[0].isupper() and not w.isupper()
        cands = self.sym.lookup(w.lower(), Verbosity.ALL, max_edit_distance=2)
        best, best_score = None, 1e9
        for c in cands:
            cost = weighted_edit(w, c.term)
            if cost > (self.cap_cost if cap_only_cheap else self.max_cost):
                continue
            score = cost - self.freq_weight * math.log10(c.count + 1)
            if score < best_score:
                best, best_score = c.term, score
        return match_case(w, best) if best else w

    # --- contractions: the model often writes n't as it / uit / ut ---------
    CONTRACTIONS = ["don't", "didn't", "doesn't", "can't", "couldn't", "wouldn't",
                    "shouldn't", "isn't", "wasn't", "weren't", "aren't", "haven't",
                    "hasn't", "hadn't", "won't", "needn't"]

    def fix_contraction(self, w: str):
        wl = w.lower()
        if wl in self.sym.words or "'" in w or len(w) < 3:
            return None
        best, best_c = None, 1.2
        for c in self.CONTRACTIONS:
            if abs(len(c) - len(wl)) > 2:
                continue
            cost = weighted_edit(wl, c.replace("'", ""))      # compare without apostrophe
            if cost < best_c:
                best, best_c = c, cost
        return match_case(w, best) if best else None

    def _bg(self, a, b):
        return self.bigrams.get((a.lower(), b.lower()), 0) + 1

    def _context_fix(self, toks):
        """Real-word errors (nest->next, mine->nine): swap a word for a close
        look-alike only if the bigram evidence is overwhelmingly better."""
        out = list(toks)
        for i, w in enumerate(toks):
            if not w.isalpha() or len(w) < 3 or (w[0].isupper() and not w.isupper()):
                continue
            prev = out[i - 1] if i > 0 and out[i - 1].isalpha() else None
            nxt = toks[i + 1] if i + 1 < len(toks) and toks[i + 1].isalpha() else None
            if prev is None and nxt is None:
                continue
            def ctx(x):
                s = 1.0
                if prev: s *= self._bg(prev, x)
                if nxt:  s *= self._bg(x, nxt)
                return s
            base = ctx(w)
            best, best_s = None, max(base * self.context_ratio, self.ctx_min)
            for c in self.sym.lookup(w.lower(), Verbosity.ALL, max_edit_distance=1):
                if c.term == w.lower() or weighted_edit(w, c.term) > 0.5:
                    continue
                s = ctx(c.term)
                if s > best_s:
                    best, best_s = c.term, s
            if best:
                out[i] = match_case(w, best)
        return out

    def correct_line(self, text: str) -> str:
        toks = text.strip().split(" ")
        fixed = []
        for t in toks:
            c = self.fix_contraction(t)
            fixed.append(c if c else self.correct_word(t))
        if self.use_context:
            fixed = self._context_fix(fixed)
        return " ".join(fixed)