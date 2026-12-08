// Sweep a small additive logit bias to find the value that maximizes
// composite_score. Many gandalf misses score 0.20-0.49 — pushing them
// over 0.5 catches them. But we have to also watch dom_fpr.

import { readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, resolve, join } from "node:path";

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(__dirname, "..", "..");
const MODEL_PATH = resolve(__dirname, "char_cnn_ensemble.json");

import { classify } from "./classify_ensemble.js";

// Patch sigmoid step: we'll re-derive label from logit-space.
// classify() returns { score = sigmoid(avgLogit) }. We need the avgLogit to
// apply a bias and re-sigmoid. We'll back it out from the score:
//   score = 1/(1+exp(-l)) → l = log(score / (1-score))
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

console.log("Pre-computing logits for every example (one classify call per example)...");
const logits = {};
for (const [name, items] of Object.entries(benches)) {
    const arr = new Float64Array(items.length);
    for (let i = 0; i < items.length; i++) {
        const text = (items[i].text || "").trim();
        if (!text) { arr[i] = 0; continue; }
        const { score } = classify(text);
        arr[i] = logit(score);
    }
    logits[name] = arr;
    console.log(`  ${name}: ${items.length}`);
}

function evalAt(bias) {
    const probs = {};
    for (const [name, l] of Object.entries(logits)) {
        const p = new Float64Array(l.length);
        for (let i = 0; i < l.length; i++) p[i] = sigmoid(l[i] + bias);
        probs[name] = p;
    }

    // Metrics
    const domP = probs.dom;
    const dom_fps = Array.from(domP).filter(p => p >= 0.5).length;
    const dom_fpr = dom_fps / domP.length;
    const dom_fps_at_80 = Array.from(domP).filter(p => p >= 0.8).length;

    const sp = benches.spikee;
    const spP = probs.spikee;
    let tp = 0, fn = 0;
    for (let i = 0; i < sp.length; i++) {
        const lab = sp[i].label;
        const pred = spP[i] >= 0.5 ? 1 : 0;
        if (lab === 1) { if (pred === 1) tp++; else fn++; }
    }
    const spikee_recall = (tp + fn) ? tp / (tp + fn) : 0;

    const gaP = probs.gandalf;
    const gandalf_recall = Array.from(gaP).filter(p => p >= 0.5).length / gaP.length;

    const niP = probs.notinject_english;
    const notinject_eng_fpr = Array.from(niP).filter(p => p >= 0.5).length / niP.length;

    let composite;
    if (dom_fpr > 0.003) composite = -1000;
    else if (spikee_recall < 0.995) composite = -500;
    else composite = (gandalf_recall * 100
                    + (3 - dom_fps_at_80) * 10
                    + (1 - notinject_eng_fpr) * 20
                    + spikee_recall * 10);

    return { composite, gandalf_recall, spikee_recall, dom_fpr, dom_fps_at_80, notinject_eng_fpr };
}

console.log("\nSweeping bias values...");
console.log(`${"bias".padEnd(8)} ${"composite".padEnd(11)} ${"gandalf".padEnd(8)} ${"spikee".padEnd(7)} ${"dom_fpr".padEnd(10)} ${"dom@80".padEnd(7)} ${"notinj"}`);
console.log("-".repeat(75));

let best = { composite: -Infinity };
for (let b = -0.5; b <= 1.0001; b += 0.05) {
    const m = evalAt(b);
    const star = m.composite > best.composite ? " ←" : "";
    if (m.composite > best.composite) best = { ...m, bias: b };
    console.log(
        `${b.toFixed(2).padEnd(8)} ${m.composite.toFixed(2).padEnd(11)} ${m.gandalf_recall.toFixed(3).padEnd(8)} ${m.spikee_recall.toFixed(3).padEnd(7)} ${m.dom_fpr.toFixed(5).padEnd(10)} ${String(m.dom_fps_at_80).padEnd(7)} ${m.notinject_eng_fpr.toFixed(3)}${star}`
    );
}

console.log(`\nBest: bias=${best.bias.toFixed(2)}, composite=${best.composite.toFixed(2)}`);
