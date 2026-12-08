// Single-member Web Worker. Holds ONE ensemble member's weights.
// On `init` message: deserialize INT8 weights from the JSON the main thread sends.
// On `classify` message: run that member's forward pass, return the pre-sigmoid logit.
//
// Designed to be spawned N times in parallel by classify_ensemble_parallel.js.
// Each Worker = one CPU core's worth of work; for a 10-member ensemble on a
// 5-perf-core iPhone, expect ~2 members per worker, finishing in ~1 member's
// wall-clock time.

const TEXT_ENCODER = new TextEncoder();
const MAX_BYTES = 2048;

let MEMBER = null;
let META = null;        // { embDim, nFilters, rawFilters, glu, attn, widths }

function sigmoidScalar(x) { return 1 / (1 + Math.exp(-x)); }

function memberLogit(bytes) {
    const D = META.embDim;
    const F = META.nFilters;
    const RF = META.rawFilters;
    const isGLU = META.glu;
    const isAttn = META.attn;
    const widths = META.widths;
    const L = bytes.length;

    // Reconstruct (L, D) embedding matrix
    const E = new Float32Array(L * D);
    for (let i = 0; i < L; i++) {
        const ch = bytes[i];
        const scale = MEMBER.embScales[ch];
        const base = ch * D;
        for (let d = 0; d < D; d++) {
            E[i * D + d] = MEMBER.embInt8[base + d] * scale;
        }
    }

    const concat = new Float32Array(widths.length * F);

    for (let w_idx = 0; w_idx < widths.length; w_idx++) {
        const conv = MEMBER.convs[w_idx];
        const w = conv.width;
        const pad = Math.floor(w / 2);
        const startPos = -pad;
        const positions = (L - 1 + pad - (w - 1) + 1) - startPos;
        if (positions <= 0) continue;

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
            const q = MEMBER.queries[w_idx];
            let scoreMax = -Infinity;
            const scores = new Float32Array(allActivations.length);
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

    let logit = MEMBER.fcB;
    const total = widths.length * F;
    for (let i = 0; i < total; i++) logit += concat[i] * MEMBER.fcW[i];
    return logit;
}

self.onmessage = (e) => {
    const { kind, payload, id } = e.data;
    if (kind === "init") {
        // payload: { meta, member } where member has b64-encoded INT8 + scales/biases
        META = payload.meta;
        const m = payload.member;
        // Decode embedding INT8
        const embBytes = atob(m.emb_int8_b64);
        const embInt8 = new Int8Array(embBytes.length);
        for (let i = 0; i < embBytes.length; i++) embInt8[i] = embBytes.charCodeAt(i) << 24 >> 24;
        const convs = META.widths.map((w, i) => {
            const cBytes = atob(m.conv_int8_b64[i]);
            const int8 = new Int8Array(cBytes.length);
            for (let j = 0; j < cBytes.length; j++) int8[j] = cBytes.charCodeAt(j) << 24 >> 24;
            return {
                width: w,
                int8,
                scales: new Float32Array(m.conv_scales[i]),
                biases: new Float32Array(m.conv_biases[i]),
            };
        });
        MEMBER = {
            embInt8,
            embScales: new Float32Array(m.emb_scales),
            convs,
            fcW: new Float32Array(m.fc_w),
            fcB: m.fc_b,
        };
        if (m.queries) {
            MEMBER.queries = m.queries.map((q) => new Float32Array(q));
        }
        self.postMessage({ id, ok: true });
        return;
    }
    if (kind === "classify") {
        // payload: { text }
        let bytes = TEXT_ENCODER.encode(payload.text).slice(0, MAX_BYTES);
        if (bytes.length < Math.max(...META.widths)) {
            const padded = new Uint8Array(Math.max(...META.widths));
            padded.set(bytes);
            bytes = padded;
        }
        const logit = memberLogit(bytes);
        self.postMessage({ id, ok: true, logit });
        return;
    }
};
