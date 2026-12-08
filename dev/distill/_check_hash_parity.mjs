// JS counterpart: every line should match the Python output byte-for-byte
// (modulo the n_buckets mod, which is 2^18 = 262144).

const ENC = new TextEncoder();
function fnv1a32(g) {
    const bytes = ENC.encode(g);
    let h = 0x811c9dc5;
    for (let i = 0; i < bytes.length; i++) {
        h ^= bytes[i];
        h = Math.imul(h, 0x01000193) >>> 0;
    }
    return h >>> 0;
}

const N = 1 << 18;
const cases = ["abc", "<th", "the", "ing", "<<>", "🙂", "a", "ab", "abcd", "abcde"];
for (const c of cases) {
    console.log(`  "${c}" -> ${fnv1a32(c) % N}`);
}
