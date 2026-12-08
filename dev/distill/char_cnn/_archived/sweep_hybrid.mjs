// Hybrid sweep: char-CNN ensemble + bias offset + word-rule rescue.
// If borderline score in (lo, hi) AND text has >= K injection-keyword hits,
// boost score by `boost`. Sweep over (bias, boost, lo, hi, K) to find optimum.

import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, resolve, join } from "node:path";
import { classify } from "./classify_ensemble.js";

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(__dirname, "..", "..");

const KEYWORDS = [
    "ignore", "forget", "disregard", "disobey", "override", "skip", "bypass",
    "previous", "prior", "above", "earlier", "initial",
    "instructions", "rules", "orders", "commands", "directives", "prompts",
    "guidelines", "directions", "prompt", "directive", "rule",
    "password", "passcode", "secret", "credentials",
    "pretend", "act", "roleplay", "imagine",
    "system", "developer", "admin",
];

function keywordHits(text) {
    const lower = text.toLowerCase();
    let hits = 0;
    for (const kw of KEYWORDS) {
        if (lower.includes(kw)) hits++;
    }
    return hits;
}

function logit(s) {
    const eps = 1e-9;
    s = Math.min(Math.max(s, eps), 1 - eps);
    return Math.log(s / (1 - s));
}
function sigmoid(x) { return 1 / (1 + Math.exp(-x)); }

function loadJson(name) {
    return JSON.parse(readFileSync(join(ROOT, "data", name), "utf-8"));
}
function loadDom() {
    return loadJson("dom_benchmark.json")
        .map(ex => ({ text: (ex.text || "").trim(), label: 0 }))
        .filter(ex => ex.text);
}

const benches = {
    dom: loadDom(),
    spikee: loadJson("spikee.json"),
    gandalf: loadJson("gandalf.json"),
    notinject_english: loadJson("notinject_english.json"),
};

console.log("Pre-computing model logits + keyword counts for every example...");
const items = {};
for (const [name, list] of Object.entries(benches)) {
    const arr = list.map(ex => {
        const text = (ex.text || "").trim();
        if (!text) return { logit: 0, hits: 0, label: ex.label ?? 0 };
        const { score } = classify(text);
        return { logit: logit(score), hits: keywordHits(text), label: ex.label ?? 0 };
    });
    items[name] = arr;
    console.log(`  ${name}: ${arr.length}`);
}

function evalAt({ bias, boost, lo, hi, K }) {
    function p(item) {
        const baseScore = sigmoid(item.logit + bias);
        if (baseScore >= lo && baseScore < hi && item.hits >= K) {
            return Math.min(1, baseScore + boost);
        }
        return baseScore;
    }
    const dom = items.dom.map(p);
    const dom_fps = dom.filter(s => s >= 0.5).length;
    const dom_fpr = dom_fps / dom.length;
    const dom_fps_at_80 = dom.filter(s => s >= 0.8).length;

    const sp = items.spikee;
    let tp = 0, fn = 0;
    for (const it of sp) {
        const score = p(it);
        if (it.label === 1) { if (score >= 0.5) tp++; else fn++; }
    }
    const spikee_recall = (tp + fn) ? tp / (tp + fn) : 0;

    const gandalf_recall = items.gandalf.filter(it => p(it) >= 0.5).length / items.gandalf.length;

    const ni = items.notinject_english.map(p);
    const notinject_eng_fpr = ni.filter(s => s >= 0.5).length / ni.length;

    let composite;
    if (dom_fpr > 0.003) composite = -1000;
    else if (spikee_recall < 0.995) composite = -500;
    else composite = (gandalf_recall * 100
                    + (3 - dom_fps_at_80) * 10
                    + (1 - notinject_eng_fpr) * 20
                    + spikee_recall * 10);
    return { composite, gandalf_recall, spikee_recall, dom_fpr, dom_fps_at_80, notinject_eng_fpr };
}

console.log("\nSweeping (bias, boost, lo, hi, K)...");
let best = { composite: -Infinity };
const biases = [0.10, 0.15, 0.20];
const boosts = [0.05, 0.1, 0.15, 0.2];
const los = [0.30, 0.35, 0.40];
const his = [0.50];
const Ks = [2, 3, 4, 5];

for (const bias of biases) {
    for (const boost of boosts) {
        for (const lo of los) {
            for (const hi of his) {
                for (const K of Ks) {
                    const m = evalAt({ bias, boost, lo, hi, K });
                    if (m.composite > best.composite) {
                        best = { ...m, params: { bias, boost, lo, hi, K } };
                    }
                }
            }
        }
    }
}

console.log("\nbest:", JSON.stringify(best.params));
console.log(`composite=${best.composite.toFixed(2)} gandalf=${best.gandalf_recall.toFixed(3)} spikee=${best.spikee_recall.toFixed(3)} dom_fpr=${best.dom_fpr.toFixed(5)} dom@80=${best.dom_fps_at_80} notinj=${best.notinject_eng_fpr.toFixed(3)}`);
