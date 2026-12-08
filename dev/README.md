# dev: training and measurement

Everything used to train, probe and compare the Scout ensemble. The shipped package is one directory up; this tree is excluded from a production image by `../.dockerignore`.

## What is here

```
distill/
  teacher_labels.jsonl          every text the teacher labelled, benchmarks included (34,534)
  teacher_labels_clean.jsonl    the same with the benchmark texts removed (23,571); v1 training set
  teacher_labels_multi.jsonl    + multilingual augmentation (28,505); v2 training set
  teacher_labels_v3.jsonl       + the three v3 augmentations (43,505); training set of the shipped model
  augment_*.jsonl               the augmentation sets on their own
  generate_teacher_labels.py    runs the DeBERTa teacher over the corpus
  v3_data/                      builds the v3 augmentations and corpus
  char_cnn/
    train.py, train_aug.py      one member
    train_ensemble*.py          ten members, one per seed
    export_ensemble*.py         members -> one int8 JSON
    classify_ensemble.py        Python entry point and bench CLI (Rust kernel underneath)
    classify_ensemble.js        the same model in plain JavaScript
    parity_compare.mjs          checks the JavaScript and Rust paths agree
    train_glu.py, train_attn.py variants that were tried and lost (see RESULTS.md)
    _archived/                  earlier weights, and two sweeps kept as a record of a retracted result
  train_fasttext_lr.py, train_xgboost_features.py   non-CNN baselines that lost
tools/
  split_bench.py                80/20 test/validation split of each benchmark, seed 42
  probe_scout.py                the teacher on the no-overlap probes
  probe_adversarial.py          six evasion transformations
  bench_competitors.py          Scout against Prompt Guard 86M and deepset's model
  drift_monitor.py              score-distribution drift against a fixed corpus
results/
  COMPARISON.md                 the head-to-head, with competitor_bench.json as raw numbers
RESULTS.md                      development log for v1 and v2
```

Each row of a `teacher_labels*.jsonl` file is `{"text", "p_injection", "label", "source"}`: the text, the teacher's probability, the original label where there was one, and which set it came from.

## What is not here

The scripts expect three things that are not redistributed in this repository:

- `data/`: the four benchmarks (Spikee, Gandalf, NotInject English, the DOM benchmark) as `{text, label}` JSON, their `test_`/`val_` splits from `tools/split_bench.py`, and the three probes (`deepset/prompt-injections`, a held-out slice of `rikka-snow/prompt-injection-multilingual`, and 30 hand-written doc-embedded examples).
- `models/`: the teacher as ONNX (272 MB), and its tokenizer from the teacher project, which the scripts look for at `~/SCOUT`.
- The JavaScript bench harness that RESULTS.md refers to (`tools/run_headless.mjs`, `src/metrics.js`). The Python CLI below computes the same metrics.

## Commands

Run from this directory, with `scout_native` built into the active environment (`maturin develop --release` in `../scout_native`).

```sh
# the four benchmarks on the test split
python distill/char_cnn/classify_ensemble.py --bench --split test

# no-overlap probes and evasion probe
python tools/probe_scout.py
python tools/probe_adversarial.py

# compare two weight files across all seven sets
python distill/char_cnn/compare_ensembles.py A.json B.json

# head-to-head with Prompt Guard 86M and deepset (downloads both, about 580 MB)
python tools/bench_competitors.py

# retrain and export the shipped model
python distill/char_cnn/train_ensemble_v3.py
python distill/char_cnn/export_ensemble_v3.py
```

When a new ensemble is good enough to ship, one file moves: `distill/char_cnn/char_cnn_ensemble.json` is copied over `../char_cnn_ensemble.json`. The wrapper, the Rust kernel and the tests do not change.
