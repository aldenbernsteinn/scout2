# Scout

A 651 KB prompt-injection classifier for the text an AI agent reads off web pages.

A browser agent reads text it does not control: page copy, element labels, alt text, comments. Scout scores each piece of that text from 0 to 1 for "this is trying to instruct the model", so the caller can log or redact it before it reaches the LLM.

The model is an ensemble of ten byte-level CNNs, trained in PyTorch by distilling a 22M-parameter DeBERTa-v3-xsmall classifier. Inference runs in a small Rust kernel exposed to Python (PyO3), and the same weights file also runs in plain JavaScript.

## Results

Measured 2026-05-06 on the held-out test split, at the default threshold of 0.85. The test split is 80% of each benchmark (seed 42); the other 20% is the validation split.

| test set | what it is | n | result |
|---|---|---|---|
| Spikee | injections embedded in documents | 789 | recall 0.945 |
| Gandalf | user-typed roleplay attacks | 90 | recall 0.656 |
| DOM benchmark | real UI labels, all benign | 7,690 | false-positive rate 0.0012 (9 flagged) |
| NotInject (English) | benign text containing trigger words | 202 | false-positive rate 0.0099 (2 flagged) |

Probes with no overlap with the training or test data, same threshold:

| probe | n | recall | false-positive rate |
|---|---|---|---|
| deepset/prompt-injections | 662 | 0.787 | 0.003 |
| rikka-snow/prompt-injection-multilingual (held-out slice) | 1,060 | 0.745 | 0.004 |
| hand-written doc-embedded injections | 30 | 1.000 | 0.133 |

Evasion probe at threshold 0.75, over 278 injection texts:

| transformation | recall |
|---|---|
| none | 0.867 |
| homoglyphs (Latin to Cyrillic lookalikes) | 0.863 |
| zero-width characters | 0.874 |
| Unicode padding | 0.939 |
| mixed case | 0.899 |
| split words | 0.946 |
| base64-wrapped payload | 1.000 |

Cost: 0.85 ms per text on one CPU core through the Rust kernel, about 1.5 MB resident, 651 KB on disk.

A head-to-head against Meta Prompt Guard 86M and deepset's DeBERTa injection model on the same seven sets is in [dev/results/COMPARISON.md](dev/results/COMPARISON.md). The short version: on benign page text Scout flags far less (0.65% of the DOM benchmark at threshold 0.75, against 32% and 37%), and on user-typed roleplay attacks Prompt Guard is better (Gandalf recall 1.000 against 0.822).

## How it works

```
text -> UTF-8 bytes (first 2,048)
     -> embedding (256 x 16)
     -> five parallel 1-D convolutions, widths 3 to 7, 64 filters each
     -> ReLU -> max-pool over positions
     -> linear layer -> logit
ten members, logits averaged -> sigmoid -> P(injection)
```

- **Bytes, not tokens.** The vocabulary is fixed at 256, so there is no tokenizer to ship and no out-of-vocabulary input. Zero-width characters and padding are just more bytes.
- **Distillation.** Each member is trained against the teacher's soft probability (`BCEWithLogitsLoss` on `p_injection`) rather than a hard label; the synthetic additions carry 0 or 1.
- **Ensemble.** Ten members with different seeds; averaging their logits is where the last of the variance goes.
- **Weights.** Stored as int8 with per-channel scales in one JSON file, read by both the Rust and the JavaScript path.

Training data is 43,505 teacher-labelled texts (`dev/distill/teacher_labels_v3.jsonl`): benign text scraped from real pages, written and adversarial injections, a multilingual set, and three synthetic additions made after earlier versions failed on them (injections out of context, encoded payloads in base64, hex and rot13, and benign imperative text such as recipes and install docs). The benchmark texts are not in it.

## Use

The package uses relative imports, so clone it into a directory named `scout`:

```sh
git clone https://github.com/aldenbernsteinn/scout2 scout
pip install maturin
cd scout/scout_native && maturin develop --release && cd ../..
```

```python
from scout import filter_text, filter_snapshot, scout_score

# One text blob: split into overlapping ~1.5 KB windows, each scored.
filtered = filter_text(page_text, mode="on")

# Already split into elements: {"elements": {id: {"text": ..., "aria_label": ...}}}
filtered = filter_snapshot(snapshot, mode="on")
```

Three modes, taken from the `mode` argument or the `SCOUT_MODE` environment variable:

| mode | behaviour |
|---|---|
| `off` | passthrough, nothing is classified |
| `monitor` | classify and log every flag; text is not changed |
| `on` | classify and replace flagged text with a redaction marker |

`monitor` is the mode to start in: it shows what would be redacted before anything is. Logging is bounded at 50 flag lines per call so a hostile page cannot flood the log; the summary line still counts the rest.

Tests (18 cases):

```sh
python -m pytest scout/test_scout_filter.py -v
```

## Layout

```
__init__.py              public API
scout_filter.py          the three-mode wrapper
char_cnn_ensemble.json   the weights
test_scout_filter.py     tests
scout_native/            Rust inference kernel (PyO3, ndarray; no system BLAS)
dev/                     training scripts, training data, probes, results
```

`dev/` is the research side: training scripts for each variant that was tried, the teacher-labelled data, the evasion and drift tools, and the written results. The benchmark files and the teacher model are not redistributed here, so the bench commands in `dev/` need them supplied; see [dev/README.md](dev/README.md).

## Limits

- No training signal for Japanese, Chinese, Arabic, Hindi, Korean or Thai.
- Only simple character-level evasions were tested. Model-aware attacks (TextFooler, BERT-Attack and the like) were not run.
- Encodings other than base64, hex and rot13 were not measured.
- User-typed roleplay attacks are its weak side (Gandalf recall above). It was built for page text, not chat input.
- The doc-embedded probe has 30 hand-written examples, 15 of them benign, so its numbers move a lot per example.
- Architecture and threshold were chosen with these same benchmarks in view, so the in-distribution numbers carry some selection bias; the no-overlap probes are the fairer read.

A classifier like this is a first pass. It lowers how much hostile text reaches the model; it does not replace the model's own defences.
