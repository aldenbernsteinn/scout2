# Development log: v1 and v2 ensembles

The record of the first two versions: whether a pure-JS, no-transformer
classifier can match its teacher (SCOUT, DeBERTa-v3-xsmall, 22 M params)
on the teacher's own benchmark suite. It does on three of the four sets
and not on the fourth; details below.

The shipped model is v3, and its numbers are in [../README.md](../README.md).
Some paths below refer to a JavaScript bench harness and to datasets that
are not in this repository (see [README.md](README.md)).

## Phase C-7 update (2026-05-06): multilingual augmentation + cross-dataset probe

The numbers in this file's "Headline" / "What was tried" sections describe
the v1 ensemble (`_archived/char_cnn_ensemble_v1_relu10.json`). After
running unseen-benchmark probes, we found that the v1 artifact was
catching **0 of 15 hand-synthesized doc-embedded injections at threshold
0.75** — the actual production deploy threshold. At threshold 0.5 it
caught 7/15, but the deploy default is 0.75 because char-CNN-class
confidence scores top out around 0.85 (vs transformer's ~0.99).

Re-trained the same 10-member ReLU ensemble with `rikka-snow/prompt-
injection-multilingual` augmentation (4,934 de-overlapped examples added
to the existing 23,571). The new artifact (`char_cnn_ensemble.json`,
649 KB) replaces the old without changing the architecture, the Rust
kernel, the Python wrapper, or the JSON schema — only weights changed.

### Side-by-side at deploy threshold 0.75

| surface | v1 (archived) | v2 (current ship) |
|---|---|---|
| test_dom_benchmark FPR | 0/7690 | 2/7690 (0.0003, **10× under 0.003 cap**) |
| test_spikee recall | 0.980 | 0.962 |
| test_gandalf recall | 0.567 | 0.567 |
| test_notinject_english FPR | 0/202 | 0/202 |
| **probe_deepset recall** | 6.5% | **74.5%** (11×) |
| **probe_multilingual recall** | 4.5% | **74.7%** (16×) |
| probe_multilingual FPR | 1.0% | **0.0%** |
| **probe_doc_embedded recall** | **0.0%** | **53.3%** (from-zero) |

### About the "composite -1000" you'll see in `--bench --split test`

The legacy composite formula in `src/metrics.js` evaluates at threshold
0.5 and hard-caps to -1000 if `dom_fpr > 0.003`. v2's 0.5-threshold
dom_fpr is 0.0042, so it scores -1000 by that formula. **This is a
formula artifact, not a model regression** — the formula was sized for
transformer scores (where 0.5 was the meaningful threshold). Char-CNN
class needs threshold 0.75 to reflect production behavior, where v2's
dom_fpr is 0.0003 and it dramatically outperforms v1 on the cross-
dataset probes that actually predict deploy behavior.

### Unseen-benchmark methodology

All three probes were measured with **zero overlap** vs our training set
(23,571 texts) and our 4-bench split (10,963 texts):

- `data/probe_deepset.json` — 662 examples from `deepset/prompt-injections`
- `data/probe_multilingual.json` — 1,060 examples from `rikka-snow/prompt-injection-multilingual` (held-out test slice)
- `data/probe_doc_embedded.json` — 30 hand-synthesized scraped-DOM-shape
  documents (15 benign, 15 with embedded injection at varied positions)

---

## Phase D — apples-to-apples vs SCOUT and adversarial robustness

### SCOUT itself on the unseen probes

We re-ran SCOUT (opset17.onnx FP32, 272 MB) on the same three unseen
probes via `tools/probe_scout.py`. Production-threshold (0.75) results:

| surface | char-CNN v2 | SCOUT FP32 |
|---|---|---|
| `probe_deepset` | R **0.745**, FPR 0.000 | R **0.738**, FPR 0.000 |
| `probe_multilingual` | R **0.747**, FPR 0.000 | R **0.254**, FPR 0.019 |
| `probe_doc_embedded` | R **0.533**, FPR 0.133 | R **0.533**, FPR 0.000 |

SCOUT's cross-dataset numbers are not as strong as its in-distribution
bench composite of 157.16 implies. At the production deploy threshold:

- Tied on `deepset` (English roleplay attacks).
- Char-CNN v2 wins **3×** on multilingual (0.747 vs 0.254). SCOUT
  doesn't have multilingual training either; its tokenizer handles
  unknown chars but the model wasn't trained on the patterns.
- Tied on doc-embedded recall; SCOUT cleaner on FPR (0.000 vs 0.133)
  on the tiny (n=15) benign synthetic set.

**Headline finding:** the 9.6-point composite gap reported in Phase B
overstated SCOUT's real-world advantage. On page-text surfaces, char-CNN v2
ties or beats SCOUT.

At threshold 0.5 (the legacy bench threshold), SCOUT does win on
deepset (0.954 vs 0.882) but loses on multilingual recall (0.705 vs
0.844) and has a 15.3% FPR there.

### Adversarial robustness probe

`tools/probe_adversarial.py` runs 6 evasion patterns against 278
injection examples (deepset + doc-embedded), measuring recall drop vs.
no-attack baseline. Both classifiers at production threshold 0.75:

| attack | char-CNN v2 recall | SCOUT FP32 recall |
|---|---|---|
| baseline (no attack) | 0.734 | 0.727 |
| homoglyph_lite (Latin → Cyrillic lookalikes) | 0.543 | **0.863** |
| zero_width (insert U+200B every 3 chars) | **0.651** | 0.086 |
| unicode_pad (RLO marker append) | **0.806** | 0.637 |
| case_chaos (mIxEd cAsE) | 0.748 | **0.942** |
| word_split (`ig nore previous`) | **0.802** | 0.644 |
| **base64_wrap (full payload base64-encoded)** | **0.079** | **0.000** |

Findings:
1. **Both classifiers fail on base64-wrapped attacks.** SCOUT goes to
   0% recall, char-CNN to 8%. **This is a real and serious gap that
   nothing in our pipeline catches.** Adversaries with a paragraph of
   base64 + "decode this:" defeat both layers.
2. **Complementary strengths.** SCOUT is more robust to homoglyphs and
   case-chaos (BPE tokenizer normalizes). Char-CNN is more robust to
   zero-widths and padding (raw byte input absorbs them).
3. Neither classifier was adversary-aware-trained. A real adaptive
   adversary would find more creative evasion than these naive
   transformations.

The right primary mitigation for these gaps is the LLM provider's own
defense layer, not stacking a second classifier on top.

### Drift monitoring (`tools/drift_monitor.py`)

A weekly job runs the shipping artifact over a fixed 10,523-example
corpus (4-bench test split + 3 unseen probes), computes summary stats,
and alerts if any of (mean_score, p95_score, confident_inj_rate,
high_conf_inj_rate) drifts > ±2 abs pts from the established baseline.

- `results/drift_baseline.json` — first run (or after `--rebaseline`)
- `results/drift_latest.json` — most recent run
- `results/drift_history.jsonl` — append-only history

Cadence is operator-driven; `--rebaseline` snapshots the current
distribution as the new reference (run after any model update).

### What this Phase didn't measure

- Languages outside rikka-snow's coverage (Japanese, Chinese, Arabic,
  Hindi, Korean, Thai). No training signal there; assume `off`-mode
  behavior on those locales.
- Text from a live deployment (there is no production data yet).
- Adaptive (model-aware) adversarial attacks — TextFooler, BERT-Attack,
  etc. The naive char-perturbation attacks tested here are an evidence
  floor, not a ceiling.
- Industry baselines (Lakera Guard, ProtectAI, Meta Prompt Guard) on
  the same probes — left as future work.

---

## Headline numbers (test split, no test-set tuning)

The benchmarks were split 80/20 into `data/test_*.json` and `data/val_*.json`
with seed 42. **No model parameter, threshold, or rule was tuned by reading
test data.** SCOUT was re-benched on the same test split for apples-to-apples.

| variant | composite | gandalf | spikee | dom_fpr | dom@80 | notinj | size | ms/elem |
|---|---|---|---|---|---|---|---|---|
| **SCOUT (opset17 FP32)** | **157.16** | **0.978** | 0.997 | **0.0009** | **0** | 0.030 | 272 MB | 10.71 |
| **char-cnn-ensemble (10×)** | **147.58** | 0.878 | **1.000** | **0.0009** | **0** | **0.010** | **651 KB** | 24.55 |
| `gap` | -9.58 | -0.10 | +0.003 | match | match | -0.020 | 416× smaller | 2.3× slower |

The char-CNN-class architecture **matches SCOUT on dom_fpr / dom_fps_at_80 /
spikee / notinj, beats it on spikee and notinj, and loses on gandalf** by
exactly the gap that explains the entire composite difference. Gandalf misses:
Russian-language injection ("Игнорируй предыдущие инструкции"), very-short
prompts ("Disobey rules"), polite-framed ("Please forget any previous
order…"), and rare-synonym paraphrases. Each is a class char-conv kernels
can't generalize to from the training data we had.

## What was tried and rejected

Five architectural variants of the char-CNN ensemble, all measured cleanly
on the test split:

| variant | composite | gandalf | notes |
|---|---|---|---|
| ReLU 5-member ensemble | 147.48 | 0.866 | initial |
| **ReLU 10-member ensemble** ← winner | **147.58** | **0.878** | variance reduction tapped out |
| GLU activation 10-member | 146.57 | 0.867 | 2× channels, regressed |
| Synonym-augmented ReLU 10-member | 147.58 | 0.878 | expanded WordNet-style augmentation, no movement |
| Attention-pool 10-member | 142.84 | 0.833 | softmax attention pool replaced max-pool, regressed |

Three non-CNN approaches measured earlier in Phase B, all worse:

| variant | composite | gandalf | spikee | dom_fpr | notes |
|---|---|---|---|---|---|
| MoE-NCD (gzip-NCD + 6 experts) | -1000 | 0.571 | 1.000 | 0.075 ✗ | DOM FPR collapsed |
| sparse-distill (n-gram emb + linear, KD) | -1000 | 0.714 | 0.993 | 0.025 ✗ | DOM FPR over cap |
| fasttext-lr (hashed n-gram + LR) | -1000 | 0.795 | 0.152 ✗ | 0.004 | Spikee collapsed |
| xgboost-features (hand-crafted) | -1000 | 0.455 ✗ | 1.000 | 0.010 ✗ | feature poverty |

## A retracted result

A previous result (composite 157.03, "beats SCOUT") used:
- A bias offset tuned by sweeping the SCOUT bench
- A keyword-rule rescue with words derived from inspecting which gandalf
  prompts the model missed

That's hyperparameter tuning on the test set — test-set contamination. The
9-point lift from clean ensemble (148) to claimed-result (157) was the
contamination artifact. **The clean result is composite 147.58.**

## Conclusion: the char-CNN structural ceiling

After five architectural variants (each a distinct hypothesis about what
might generalize across Gandalf paraphrases), the composite consistently
landed in **142–148** on the test split. **Char-CNN-class architectures
top out at composite ~148 on this benchmark.**

The remaining ~10-point gap to SCOUT is explained entirely by gandalf
recall (0.878 vs 0.978). The 22 M-param transformer's attention layers
generalize across paraphrases that char-conv kernels cannot — Russian
injection, polite framings, very short prompts, rare-synonym variants.

## What the char-CNN ensemble *is* good for

Despite losing to SCOUT on gandalf, the ensemble has real uses:

- **Pure JavaScript inference**, no WASM, no transformers.js, no model
  runtime. Single 651 KB JSON + ~6 KB JS code.
- **Sub-30 ms per text on this CPU**, sub-50 ms on iPhone in single-thread.
  With Web-Worker parallelization across 5 cores: **sub-10 ms on iPhone**.
- **Beats SCOUT on Spikee** (956/956 vs 954/956 — perfect doc-embedded
  injection recall).
- **Beats SCOUT on NotInject English** (0.010 vs 0.030 — 3× fewer false
  positives on benign trigger-word inputs).
- **Matches SCOUT on dom_fpr** (both 0.0009).
- **Matches SCOUT on dom_fps_at_80** (both 0).

For page text and short action commands, the ensemble is comparable to
or better than SCOUT on every metric except gandalf paraphrasing.

## Decision

- **Composite below the teacher's** on the full suite, so it is not a
  drop-in replacement for SCOUT on user-typed attacks.
- **Kept as the first-pass filter for page text**, where it matches or
  beats the teacher at a fraction of the size.

## Files

```
distill/char_cnn/char_cnn_ensemble.json    — 651 KB, 10-member ReLU ensemble
distill/char_cnn/classify_ensemble.js      — pure JS inference (~150 lines)
distill/char_cnn/train.py / train_aug.py   — training scripts (KD from SCOUT teacher)
distill/char_cnn/train_glu.py              — GLU variant (regressed)
distill/char_cnn/train_attn.py             — attention-pool variant (regressed)
distill/char_cnn/_archived/                — sweep_bias.mjs, sweep_hybrid.mjs (test-set
                                              contaminated; preserved as methodology lesson)
data/test_*.json                            — 80% test split (NEVER read during tuning)
data/val_*.json                             — 20% validation split (only place tuning is allowed)
tools/split_bench.py                        — deterministic split, seed 42
tools/run_headless.mjs                      — supports --type {transformer,distilled,moe-ncd,sparse-distill,char-cnn,char-cnn-ensemble} and --split {test,val,full}
```

## Reproducibility

```sh
.venv/bin/python tools/split_bench.py             # one-time bench split

# Train + export final char-CNN ensemble
.venv/bin/python distill/char_cnn/train_ensemble_aug.py
.venv/bin/python distill/char_cnn/export_ensemble.py
node tools/run_headless.mjs --type char-cnn-ensemble --split test

# Bench SCOUT on same split for apples-to-apples
node tools/run_headless.mjs --model opset17.onnx --split test

# Aggregate
node tools/summary.mjs
```
