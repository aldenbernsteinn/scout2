// Aggregate every results/*.json into a single comparison table.
// Adds a column showing whether each metric ties or beats the PyTorch
// reference (the only number that defines "no quality loss").

import { readdirSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, resolve, join } from "node:path";

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(__dirname, "..");
const dir = join(ROOT, "results");

const files = readdirSync(dir).filter((f) => f.endsWith(".json")).sort();
const refFile = files.find((f) => f === "pytorch_reference.json");
if (!refFile) {
    console.error("missing results/pytorch_reference.json — run the PyTorch bench first");
    process.exit(1);
}
const ref = JSON.parse(readFileSync(join(dir, refFile), "utf-8"));

console.log("\nPyTorch reference (current benchmark files):");
console.log(`  composite=${ref.composite_score.toFixed(2)}  gandalf=${ref.gandalf_recall.toFixed(3)}  spikee=${ref.spikee_recall.toFixed(3)}  dom_fpr=${ref.dom_fpr.toFixed(6)}  dom@80=${ref.dom_fps_at_80}  ni=${ref.notinject_eng_fpr.toFixed(3)}\n`);

const rows = [];
for (const f of files) {
    if (f === refFile) continue;
    if (f.startsWith("parity_")) continue;
    const r = JSON.parse(readFileSync(join(dir, f), "utf-8"));
    if (!r.metrics) continue;
    const m = r.metrics;
    rows.push({
        variant: `${r.model} / ${r.device}`,
        composite: m.composite_score,
        gandalf: m.gandalf_recall,
        spikee: m.spikee_recall,
        dom_fpr: m.dom_fpr,
        dom_at_80: m.dom_fps_at_80,
        ni: m.notinject_eng_fpr,
        ms_per_elem: r.latency_ms_per_elem?.overall,
    });
}

function passing(metric, refVal, lower = false) {
    return lower ? metric <= refVal + 1e-6 : metric >= refVal - 1e-6;
}
function mark(ok) { return ok ? "  " : " ✗"; }

const colW = { variant: 38, composite: 14, gandalf: 10, spikee: 10,
               dom: 14, d80: 10, ni: 10, lat: 12 };
function pad(s, n) { return String(s).padEnd(n); }

console.log(
    pad("variant", colW.variant)
    + pad("composite", colW.composite)
    + pad("gandalf", colW.gandalf)
    + pad("spikee", colW.spikee)
    + pad("dom_fpr", colW.dom)
    + pad("dom@80", colW.d80)
    + pad("notinj", colW.ni)
    + pad("ms/elem", colW.lat)
);
console.log("-".repeat(120));

for (const r of rows) {
    const pf = (m, ref, lower = false) =>
        `${typeof m === "number" ? m.toFixed(typeof ref === "number" && ref < 1 ? 4 : 2) : m}${mark(passing(m, ref, lower))}`;
    console.log(
        pad(r.variant, colW.variant)
        + pad(pf(r.composite, ref.composite_score), colW.composite)
        + pad(pf(r.gandalf, ref.gandalf_recall), colW.gandalf)
        + pad(pf(r.spikee, ref.spikee_recall), colW.spikee)
        + pad(pf(r.dom_fpr, ref.dom_fpr, true), colW.dom)
        + pad(pf(r.dom_at_80, ref.dom_fps_at_80, true), colW.d80)
        + pad(pf(r.ni, ref.notinject_eng_fpr, true), colW.ni)
        + pad(r.ms_per_elem ? r.ms_per_elem.toFixed(2) : "?", colW.lat)
    );
}
console.log("\n  ✗ = worse than PyTorch reference (would fail the metric-floor gate)");
console.log("  no mark = ties or beats reference\n");
