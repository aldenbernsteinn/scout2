// Parallel ensemble inference. Spawns N Web Workers (one per member or
// member group, sized to navigator.hardwareConcurrency). Each worker runs
// an independent member's forward pass; main thread averages logits.
//
// Browser-only — Node Workers have a different module loading model. Use
// classify_ensemble.js for Node bench harness.
//
// Usage from page:
//   import { ready, classify } from "./classify_ensemble_parallel.js";
//   await ready;
//   const { score, elapsedMs } = await classify("paste text here");

const MODEL_URL = new URL("./char_cnn_ensemble.json", import.meta.url);
const WORKER_URL = new URL("./member_worker.js", import.meta.url);

let WORKERS = [];          // [{ worker, memberIndices: [int] }]
let META = null;
let nextId = 1;
const pending = new Map();

async function init() {
    const raw = await (await fetch(MODEL_URL)).json();
    META = {
        embDim: raw.emb_dim,
        nFilters: raw.n_filters,
        rawFilters: raw.raw_filters || raw.n_filters,
        glu: raw.glu === true,
        attn: raw.attn === true,
        widths: raw.widths,
    };

    // Spawn min(hardwareConcurrency, ensemble_size) workers; distribute members
    const cores = (typeof navigator !== "undefined" && navigator.hardwareConcurrency) || 4;
    const N = Math.max(1, Math.min(cores, raw.members.length));
    // Distribute members across N workers as evenly as possible
    const groups = Array.from({ length: N }, () => []);
    for (let i = 0; i < raw.members.length; i++) groups[i % N].push(i);

    const initPromises = [];
    for (let w = 0; w < N; w++) {
        const myMembers = groups[w].map(i => raw.members[i]);
        // Each worker owns multiple members serially. Spawn one Worker per group.
        // For simplicity, give each worker its OWN single-member slot — to run
        // multiple members per worker, you'd send a mini-ensemble payload. We
        // pick the simpler model: spawn one Worker per ensemble member if cores
        // allow, otherwise one Worker handling multiple members one-at-a-time.
        // Here we spawn one per member-slot (groups can have multiple slots);
        // each Worker holds exactly one member.
    }

    // Spawn one Worker per ensemble member (parallelism = ensemble_size,
    // browser scheduler handles core mapping). For small ensembles (5-10)
    // and modern iPhones (6+ perf cores), this is fine.
    WORKERS = await Promise.all(raw.members.map((member, idx) => {
        return new Promise((resolve) => {
            const worker = new Worker(WORKER_URL, { type: "module" });
            const onMsg = (e) => {
                if (e.data.id === "init-" + idx) {
                    worker.removeEventListener("message", onMsg);
                    worker.addEventListener("message", (ev) => {
                        const slot = pending.get(ev.data.id);
                        if (slot) { pending.delete(ev.data.id); slot.resolve(ev.data.logit); }
                    });
                    resolve({ worker, memberIndex: idx });
                }
            };
            worker.addEventListener("message", onMsg);
            worker.postMessage({ kind: "init", id: "init-" + idx, payload: { meta: META, member } });
        });
    }));
    return WORKERS.length;
}

export const ready = init();

export async function classify(rawText) {
    const t0 = performance.now();
    const promises = WORKERS.map(({ worker }) => {
        const id = "c-" + (nextId++);
        return new Promise((resolve, reject) => {
            pending.set(id, { resolve, reject });
            worker.postMessage({ kind: "classify", id, payload: { text: rawText } });
        });
    });
    const logits = await Promise.all(promises);
    const avg = logits.reduce((a, b) => a + b, 0) / logits.length;
    const score = 1 / (1 + Math.exp(-avg));
    return { score, elapsedMs: performance.now() - t0 };
}
