"""Shared hash + n-gram utilities used by train_fasttext_lr.py and the
parity-check script. Kept tiny on purpose so importing it has no side effects."""
import unicodedata

NGRAMS = (3, 4, 5)
N_BUCKETS = 1 << 18


def to_ngrams(text, orders=NGRAMS):
    s = "<" + unicodedata.normalize("NFKC", text) + ">"
    out = []
    for n in orders:
        if len(s) >= n:
            for i in range(len(s) - n + 1):
                out.append(s[i:i + n])
    return out


def hash_ngram(g, mod=N_BUCKETS):
    """FNV-1a 32-bit over UTF-8 bytes. Must match the JS implementation in
    src/distilled.js — both encode to UTF-8 first so supplementary-plane
    chars (emoji, CJK) hash the same in Python and JS."""
    h = 0x811c9dc5
    for byte in g.encode("utf-8"):
        h ^= byte
        h = (h * 0x01000193) & 0xffffffff
    return h % mod
