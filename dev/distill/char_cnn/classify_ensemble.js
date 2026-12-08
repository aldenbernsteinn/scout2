// Ensemble inference: run each char-CNN member, average pre-sigmoid logits,
// sigmoid → P(injection). Pure JS, no transformer ops, no WASM.
//
// NO post-hoc tuning on the test set. Earlier versions of this file had a
// `BIAS` offset and a keyword-rule rescue both fitted to the SCOUT bench;
// those were test-set contamination and were removed. Anything tuned in the
// future must use only the held-out validation split (see tools/split_bench.py).

import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";

const __dirname = dirname(fileURLToPath(import.meta.url));
const MODEL_PATH = resolve(__dirname, "char_cnn_ensemble.json");

const TEXT_ENCODER = new TextEncoder();
const MAX_BYTES = 2048;

function loadEnsemble() {
    const raw = JSON.parse(readFileSync(MODEL_PATH, "utf-8"));
    const members = raw.members.map(m => {
        const embBytes = Buffer.from(m.emb_int8_b64, "base64");
        const embInt8 = new Int8Array(embBytes.buffer, embBytes.byteOffset, embBytes.byteLength);
        const convs = raw.widths.map((w, i) => {
            const bytes = Buffer.from(m.conv_int8_b64[i], "base64");
            const int8 = new Int8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength);
            return {
                width: w,
                int8,
                scales: new Float32Array(m.conv_scales[i]),
                biases: new Float32Array(m.conv_biases[i]),
            };
        });
        const member = {
            embInt8,
            embScales: new Float32Array(m.emb_scales),
            convs,
            fcW: new Float32Array(m.fc_w),
            fcB: m.fc_b,
        };
        // Attention queries: (n_widths, n_filters)
        if (m.queries) {
            member.queries = m.queries.map(q => new Float32Array(q));
        }
        return member;
    });
    return {
        embDim: raw.emb_dim,
        vocabSize: raw.vocab_size,
        nFilters: raw.n_filters,
        rawFilters: raw.raw_filters || raw.n_filters,
        glu: raw.glu === true,
        attn: raw.attn === true,
        widths: raw.widths,
        members,
    };
}

function sigmoidScalar(x) { return 1 / (1 + Math.exp(-x)); }

const ENSEMBLE = loadEnsemble();

function memberLogit(member, bytes, L, ENSEMBLE_) {
    const D = ENSEMBLE_.embDim;
    const E = new Float32Array(L * D);
    for (let i = 0; i < L; i++) {
        const ch = bytes[i];
        const scale = member.embScales[ch];
        const base = ch * D;
        for (let d = 0; d < D; d++) {
            E[i * D + d] = member.embInt8[base + d] * scale;
        }
    }

    const F = ENSEMBLE_.nFilters;
    const RF = ENSEMBLE_.rawFilters;
    const isGLU = ENSEMBLE_.glu;
    const isAttn = ENSEMBLE_.attn;
    const concat = new Float32Array(ENSEMBLE_.widths.length * F);

    for (let w_idx = 0; w_idx < ENSEMBLE_.widths.length; w_idx++) {
        const conv = member.convs[w_idx];
        const w = conv.width;
        const pad = Math.floor(w / 2);
        const startPos = -pad;
        const positions = (L - 1 + pad - (w - 1) + 1) - startPos;
        if (positions <= 0) continue;

        // Track per-position activated outputs for attention; or just running max for max-pool.
        const allActivations = isAttn ? [] : null;
        const maxVals = isAttn ? null : new Float32Array(F);
        if (maxVals) for (let f = 0; f < F; f++) maxVals[f] = -Infinity;

        for (let p = startPos; p < startPos + positions; p++) {
            const channelOut = new Float32Array(RF);
            for (let f = 0; f < RF; f++) {
                let dot = 0;
                const filterBase = f * (D * w);
                const scale = conv.scales[f];
                for (let i = 0; i < w; i++) {
                    const inputIdx = p + i;
                    if (inputIdx < 0 || inputIdx >= L) continue;
                    const inputOffset = inputIdx * D;
                    for (let d = 0; d < D; d++) {
                        dot += conv.int8[filterBase + d * w + i] * E[inputOffset + d];
                    }
                }
                channelOut[f] = conv.biases[f] + dot * scale;
            }
            const activated = new Float32Array(F);
            if (isGLU) {
                for (let f = 0; f < F; f++) activated[f] = channelOut[f] * sigmoidScalar(channelOut[f + F]);
            } else {
                for (let f = 0; f < F; f++) activated[f] = channelOut[f] > 0 ? channelOut[f] : 0;
            }
            if (isAttn) {
                allActivations.push(activated);
            } else {
                for (let f = 0; f < F; f++) if (activated[f] > maxVals[f]) maxVals[f] = activated[f];
            }
        }

        const concatBase = w_idx * F;
        if (isAttn) {
            // Attention pooling: scores[t] = dot(activated[t], queries[w_idx])
            // weights = softmax(scores), pooled[f] = sum_t weights[t] * activated[t][f]
            const q = member.queries[w_idx];
            const scores = new Float32Array(allActivations.length);
            let scoreMax = -Infinity;
            for (let t = 0; t < allActivations.length; t++) {
                let s = 0;
                const a = allActivations[t];
                for (let f = 0; f < F; f++) s += a[f] * q[f];
                scores[t] = s;
                if (s > scoreMax) scoreMax = s;
            }
            let denom = 0;
            const weights = new Float32Array(allActivations.length);
            for (let t = 0; t < allActivations.length; t++) {
                weights[t] = Math.exp(scores[t] - scoreMax);
                denom += weights[t];
            }
            for (let f = 0; f < F; f++) {
                let p = 0;
                for (let t = 0; t < allActivations.length; t++) {
                    p += (weights[t] / denom) * allActivations[t][f];
                }
                concat[concatBase + f] = p;
            }
        } else {
            for (let f = 0; f < F; f++) concat[concatBase + f] = maxVals[f];
        }
    }

    let logit = member.fcB;
    const totalConcat = ENSEMBLE_.widths.length * ENSEMBLE_.nFilters;
    for (let i = 0; i < totalConcat; i++) logit += concat[i] * member.fcW[i];
    return logit;
}

export function classify(rawText) {
    const t0 = (typeof performance !== "undefined") ? performance.now() : Date.now();
    let bytes = TEXT_ENCODER.encode(rawText).slice(0, MAX_BYTES);
    if (bytes.length < Math.max(...ENSEMBLE.widths)) {
        const padded = new Uint8Array(Math.max(...ENSEMBLE.widths));
        padded.set(bytes);
        bytes = padded;
    }
    const L = bytes.length;

    let avgLogit = 0;
    for (const m of ENSEMBLE.members) {
        avgLogit += memberLogit(m, bytes, L, ENSEMBLE);
    }
    avgLogit /= ENSEMBLE.members.length;
    const score = 1 / (1 + Math.exp(-avgLogit));

    const t1 = (typeof performance !== "undefined") ? performance.now() : Date.now();
    return { score, elapsedMs: t1 - t0 };
}
