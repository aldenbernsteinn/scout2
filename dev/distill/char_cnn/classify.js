// Pure-JS inference for the char-CNN distilled from SCOUT.
//
// Pipeline:
//   text -> UTF-8 bytes -> char embedding (256, 16) -> (L, 16) matrix
//        -> for each width w in {3,4,5,6,7}: 1D conv -> ReLU -> max-pool over time
//        -> concat (5*64 = 320 floats)
//        -> linear (320 -> 1) + sigmoid
//
// Embeddings + conv weights are INT8-quantized; reconstructed on-the-fly per
// position to keep memory bounded. fc_w stays float32.

import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";

const __dirname = dirname(fileURLToPath(import.meta.url));
const MODEL_PATH = resolve(__dirname, "char_cnn.json");

const TEXT_ENCODER = new TextEncoder();
const MAX_BYTES = 2048;          // truncate to keep classification fast

function loadModel() {
    const raw = JSON.parse(readFileSync(MODEL_PATH, "utf-8"));
    const embDim = raw.emb_dim;
    const vocabSize = raw.vocab_size;
    const nFilters = raw.n_filters;
    const widths = raw.widths;

    // emb_int8: (256 * 16) bytes
    const embBytes = Buffer.from(raw.emb_int8_b64, "base64");
    const embInt8 = new Int8Array(embBytes.buffer, embBytes.byteOffset, embBytes.byteLength);
    const embScales = new Float32Array(raw.emb_scales);

    // conv_int8s: list of (n_filters * (emb_dim * width)) bytes per width
    const convs = widths.map((w, i) => {
        const bytes = Buffer.from(raw.conv_int8_b64[i], "base64");
        const int8 = new Int8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength);
        return {
            width: w,
            int8,                       // length = n_filters * (emb_dim * w)
            scales: new Float32Array(raw.conv_scales[i]),  // length n_filters
            biases: new Float32Array(raw.conv_biases[i]),  // length n_filters
        };
    });

    return {
        embDim,
        vocabSize,
        nFilters,
        widths,
        embInt8,
        embScales,
        convs,
        fcW: new Float32Array(raw.fc_w),               // length 5*nFilters
        fcB: raw.fc_b,
    };
}

const MODEL = loadModel();

export function classify(rawText) {
    const t0 = (typeof performance !== "undefined") ? performance.now() : Date.now();

    // Encode to UTF-8 bytes, truncate
    const bytes = TEXT_ENCODER.encode(rawText).slice(0, MAX_BYTES);
    const L = bytes.length;
    if (L < Math.max(...MODEL.widths)) {
        // text shorter than smallest filter width — pad with zeros so convs run
        const padded = new Uint8Array(Math.max(...MODEL.widths));
        padded.set(bytes);
        return classifyBytes(padded, t0);
    }
    return classifyBytes(bytes, t0);
}

function classifyBytes(bytes, t0) {
    const D = MODEL.embDim;
    const L = bytes.length;

    // Reconstruct (L, D) embedding matrix as Float32Array of length L*D
    const E = new Float32Array(L * D);
    for (let i = 0; i < L; i++) {
        const ch = bytes[i];
        const scale = MODEL.embScales[ch];
        const base = ch * D;
        for (let d = 0; d < D; d++) {
            E[i * D + d] = MODEL.embInt8[base + d] * scale;
        }
    }

    // For each filter width: slide window, conv, ReLU, max-pool over time
    const concat = new Float32Array(MODEL.widths.length * MODEL.nFilters);

    for (let w_idx = 0; w_idx < MODEL.widths.length; w_idx++) {
        const conv = MODEL.convs[w_idx];
        const w = conv.width;
        const F = MODEL.nFilters;
        // Pad input to mimic torch's "padding=w//2" behavior so output has
        // length L (ish) regardless of width — produces same number of conv
        // positions whether bytes is short or long.
        const pad = Math.floor(w / 2);
        const startPos = -pad;
        const endPos = L - 1 + pad - (w - 1) + 1;          // exclusive
        const positions = endPos - startPos;
        if (positions <= 0) continue;

        // Per-filter max so far. Initialize to -Infinity.
        const maxVals = new Float32Array(F);
        for (let f = 0; f < F; f++) maxVals[f] = -Infinity;

        // PyTorch Conv1d weight has shape (out_channels=F, in_channels=D, width=w).
        // After reshape(F, D*w): flat[f, k] where k = d*w + i (in is major axis).
        // So weight[f, d, i] lives at offset f*(D*w) + d*w + i.
        for (let p = startPos; p < startPos + positions; p++) {
            for (let f = 0; f < F; f++) {
                let acc = conv.biases[f];
                let dot = 0;
                const filterBase = f * (D * w);
                const scale = conv.scales[f];
                for (let i = 0; i < w; i++) {
                    const inputIdx = p + i;
                    if (inputIdx < 0 || inputIdx >= L) continue;   // padding zeros
                    const inputOffset = inputIdx * D;
                    for (let d = 0; d < D; d++) {
                        dot += conv.int8[filterBase + d * w + i] * E[inputOffset + d];
                    }
                }
                acc += dot * scale;
                if (acc > maxVals[f]) maxVals[f] = acc;
            }
        }
        // ReLU is max(0, .) — applied after max-pool
        // (note: max(ReLU(x)) === max(0, max(x)))
        const concatBase = w_idx * F;
        for (let f = 0; f < F; f++) {
            concat[concatBase + f] = Math.max(0, maxVals[f]);
        }
    }

    // Linear + sigmoid
    let logit = MODEL.fcB;
    const totalConcat = MODEL.widths.length * MODEL.nFilters;
    for (let i = 0; i < totalConcat; i++) logit += concat[i] * MODEL.fcW[i];
    const score = 1 / (1 + Math.exp(-logit));

    const t1 = (typeof performance !== "undefined") ? performance.now() : Date.now();
    return { score, elapsedMs: t1 - t0 };
}
