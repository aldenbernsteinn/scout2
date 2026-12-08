// Reads the JSON file produced by classify_ensemble.py --parity-dump,
// re-classifies each text through the JS path, writes augmented JSON,
// and prints max/mean abs delta on logits and scores.
//
// Usage:
//   python classify_ensemble.py --parity-dump /tmp/parity.json
//   node parity_compare.mjs /tmp/parity.json
import { readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";

const __dirname = dirname(fileURLToPath(import.meta.url));

// We can't directly import classify_ensemble.js's internals — it doesn't
// export memberLogit. So we re-implement just enough to mirror member-by-
// member logits, OR we use the public classify() and compare scores only.
// The score-only comparison is sufficient: if scores match within 1e-4
// the upstream logits are matching too (sigmoid is monotonic and well-
// conditioned).
import { classify } from "./classify_ensemble.js";

const inPath = process.argv[2];
if (!inPath) {
    console.error("usage: node parity_compare.mjs <samples.json>");
    process.exit(1);
}
const samples = JSON.parse(readFileSync(inPath, "utf-8"));

let maxScoreDelta = 0;
let sumScoreDelta = 0;
let maxLogitDelta = 0;
let sumLogitDelta = 0;

for (const s of samples) {
    const { score } = classify(s.text);
    const jsLogit = Math.log(score / (1 - score));
    s.js_score = score;
    s.js_logit_avg = jsLogit;
    const sd = Math.abs(score - s.py_score);
    const ld = Math.abs(jsLogit - s.py_logit_avg);
    s.score_delta = sd;
    s.logit_delta = ld;
    if (sd > maxScoreDelta) maxScoreDelta = sd;
    if (ld > maxLogitDelta) maxLogitDelta = ld;
    sumScoreDelta += sd;
    sumLogitDelta += ld;
}

const n = samples.length;
console.log(`samples:           ${n}`);
console.log(`max score delta:   ${maxScoreDelta.toExponential(3)}`);
console.log(`mean score delta:  ${(sumScoreDelta / n).toExponential(3)}`);
console.log(`max logit delta:   ${maxLogitDelta.toExponential(3)}`);
console.log(`mean logit delta:  ${(sumLogitDelta / n).toExponential(3)}`);

writeFileSync(inPath, JSON.stringify(samples, null, 2));
console.log(`wrote augmented ${inPath}`);

// Gate: parity passes if max score delta < 1e-3 (float32 noise across
// languages is tolerant — the binary decision boundary at 0.5 is what
// actually matters for downstream filtering).
const labelDisagreements = samples.filter(s =>
    (s.py_score >= 0.5) !== (s.js_score >= 0.5)).length;
console.log(`label disagreements (at threshold 0.5): ${labelDisagreements}/${n}`);
process.exit((maxScoreDelta < 1e-3 && labelDisagreements === 0) ? 0 : 1);
