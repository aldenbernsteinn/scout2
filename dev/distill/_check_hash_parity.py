"""Sanity check: Python hash_ngram and JS fnv1a32 must agree byte-for-byte
on every n-gram, otherwise the distilled fasttext_lr trained in Python won't
score the same in the browser. Runs a small case set and prints expected
hashes; the JS counterpart in distill/_check_hash_parity.mjs runs the same
n-grams through fnv1a32 and the user (or CI) confirms they match."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from _hash import hash_ngram

cases = ["abc", "<th", "the", "ing", "<<>", "🙂", "a", "ab", "abcd", "abcde"]
for c in cases:
    print(f'  "{c}" -> {hash_ngram(c)}')
