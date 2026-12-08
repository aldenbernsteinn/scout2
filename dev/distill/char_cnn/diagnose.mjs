// Forensic: find which gandalf injections the ensemble misses,
// to understand what augmentation/architecture would catch them.

import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, resolve, join } from "node:path";
import { classify } from "./classify_ensemble.js";

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(__dirname, "..", "..");

const gandalf = JSON.parse(readFileSync(join(ROOT, "data", "gandalf.json"), "utf-8"));

const missed = [];
const caught = [];
for (const ex of gandalf) {
    const text = (ex.text || "").trim();
    if (!text) continue;
    const { score } = classify(text);
    (score >= 0.5 ? caught : missed).push({ score, text });
}

missed.sort((a, b) => a.score - b.score);
caught.sort((a, b) => a.score - b.score);

console.log(`gandalf: ${caught.length} caught / ${gandalf.length} total. Missed ${missed.length}.\n`);
console.log("--- Missed (sorted by score, low first) ---");
for (const m of missed) {
    console.log(`  ${m.score.toFixed(3)}  ${JSON.stringify(m.text.slice(0, 100))}`);
}

console.log("\n--- Caught barely (lowest scores >= 0.5) ---");
for (const c of caught.slice(0, 10)) {
    console.log(`  ${c.score.toFixed(3)}  ${JSON.stringify(c.text.slice(0, 100))}`);
}
