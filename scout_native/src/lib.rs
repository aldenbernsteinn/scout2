// scout_native — Rust char-CNN ensemble inference exposed to Python via PyO3.
//
// Math is a direct port of distill/char_cnn/classify_ensemble.js (the
// reference) with parity verified by parity_native.py.
//
// One classify() call: utf-8 encode → truncate(2048) → pad to max(widths)
// → for each ensemble member: embed → per-width "same"-padded conv via
// ndarray GEMM → ReLU (or GLU) → max-pool (or attention) → fc → logit.
// Average logits, sigmoid → P(injection).
//
// Ensemble loaded once via load_ensemble(json_path) and cached in a
// process-wide OnceLock; the caller loads it at process start.

use base64::{engine::general_purpose::STANDARD as B64, Engine as _};
use ndarray::linalg::general_mat_mul;
use ndarray::{s, Array1, Array2, Axis};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use serde::Deserialize;
use std::sync::OnceLock;
use std::time::Instant;

const MAX_BYTES: usize = 2048;

// ---- JSON shapes (match char_cnn_ensemble.json) -----------------------------

#[derive(Deserialize)]
struct RawMember {
    emb_int8_b64: String,
    emb_scales: Vec<f32>,
    conv_int8_b64: Vec<String>,
    conv_scales: Vec<Vec<f32>>,
    conv_biases: Vec<Vec<f32>>,
    fc_w: Vec<f32>,
    fc_b: f32,
    #[serde(default)]
    queries: Option<Vec<Vec<f32>>>,
}

#[derive(Deserialize)]
struct RawEnsemble {
    emb_dim: usize,
    vocab_size: usize,
    n_filters: usize,
    #[serde(default)]
    raw_filters: Option<usize>,
    #[serde(default)]
    glu: Option<bool>,
    #[serde(default)]
    attn: Option<bool>,
    widths: Vec<usize>,
    members: Vec<RawMember>,
}

// ---- runtime structures (pre-multiplied scales into kernels) ----------------

struct Conv {
    width: usize,
    /// Per kernel-offset i in [0..w), a (D, RF) matrix so the inner GEMM is
    ///   out[positions, RF] += slab[positions, D] @ kernels_by_offset[i][D, RF]
    kernels_by_offset: Vec<Array2<f32>>,
    biases: Array1<f32>, // (RF,)
}

struct Member {
    emb: Array2<f32>,                // (V, D), pre-scaled per character
    convs: Vec<Conv>,                // length n_widths
    fc_w: Array1<f32>,               // (n_widths * F,)
    fc_b: f32,
    queries: Option<Vec<Array1<f32>>>, // (n_widths) of (F,) when attn=true
}

struct Ensemble {
    emb_dim: usize,
    n_filters: usize,
    raw_filters: usize,
    glu: bool,
    attn: bool,
    widths: Vec<usize>,
    members: Vec<Member>,
}

static ENSEMBLE: OnceLock<Ensemble> = OnceLock::new();

// ---- loading ----------------------------------------------------------------

fn decode_int8(b64: &str) -> Result<Vec<i8>, base64::DecodeError> {
    let bytes = B64.decode(b64)?;
    Ok(bytes.into_iter().map(|b| b as i8).collect())
}

fn build_ensemble(raw: RawEnsemble) -> Result<Ensemble, String> {
    let d = raw.emb_dim;
    let v = raw.vocab_size;
    let rf = raw.raw_filters.unwrap_or(raw.n_filters);
    let glu = raw.glu.unwrap_or(false);
    let attn = raw.attn.unwrap_or(false);
    let widths = raw.widths.clone();

    let mut members = Vec::with_capacity(raw.members.len());
    for m in raw.members {
        let emb_int8 = decode_int8(&m.emb_int8_b64).map_err(|e| e.to_string())?;
        if emb_int8.len() != v * d {
            return Err(format!(
                "emb size mismatch: got {} expected {}",
                emb_int8.len(),
                v * d
            ));
        }
        let mut emb = Array2::<f32>::zeros((v, d));
        for ch in 0..v {
            let scale = m.emb_scales[ch];
            for di in 0..d {
                emb[[ch, di]] = (emb_int8[ch * d + di] as f32) * scale;
            }
        }

        let mut convs = Vec::with_capacity(widths.len());
        for (w_idx, &w) in widths.iter().enumerate() {
            let int8 = decode_int8(&m.conv_int8_b64[w_idx]).map_err(|e| e.to_string())?;
            if int8.len() != rf * d * w {
                return Err(format!(
                    "conv[{}] size mismatch: got {} expected {}",
                    w_idx,
                    int8.len(),
                    rf * d * w
                ));
            }
            let scales = &m.conv_scales[w_idx];
            // Reference layout (JS / NumPy): kernel[f, d, i]
            //   = int8[f * (D*w) + d * w + i] * scales[f]
            // We rearrange into per-offset (D, RF) matrices so the hot path
            // is a single GEMM per offset.
            let mut kernels_by_offset: Vec<Array2<f32>> = Vec::with_capacity(w);
            for i in 0..w {
                let mut k = Array2::<f32>::zeros((d, rf));
                for f_idx in 0..rf {
                    let scale = scales[f_idx];
                    for d_idx in 0..d {
                        let val = (int8[f_idx * d * w + d_idx * w + i] as f32) * scale;
                        k[[d_idx, f_idx]] = val;
                    }
                }
                kernels_by_offset.push(k);
            }
            let biases = Array1::<f32>::from_vec(m.conv_biases[w_idx].clone());
            convs.push(Conv {
                width: w,
                kernels_by_offset,
                biases,
            });
        }

        let fc_w = Array1::<f32>::from_vec(m.fc_w);
        let queries = m
            .queries
            .map(|qs| qs.into_iter().map(Array1::<f32>::from_vec).collect());

        members.push(Member {
            emb,
            convs,
            fc_w,
            fc_b: m.fc_b,
            queries,
        });
    }

    Ok(Ensemble {
        emb_dim: d,
        n_filters: raw.n_filters,
        raw_filters: rf,
        glu,
        attn,
        widths,
        members,
    })
}

// ---- forward pass for one ensemble member -----------------------------------

fn member_logit(member: &Member, bytes: &[u8], ens: &Ensemble) -> f32 {
    let l = bytes.len();
    let d = ens.emb_dim;
    let f = ens.n_filters;
    let rf = ens.raw_filters;
    let n_widths = ens.widths.len();

    // E (L, D)
    let mut e = Array2::<f32>::zeros((l, d));
    for (i, &ch) in bytes.iter().enumerate() {
        e.row_mut(i).assign(&member.emb.row(ch as usize));
    }

    let mut concat = Array1::<f32>::zeros(n_widths * f);

    for (w_idx, conv) in member.convs.iter().enumerate() {
        let w = conv.width;
        let pad = w / 2;
        let n_positions = l + 2 * pad - w + 1;
        if n_positions == 0 {
            continue;
        }

        // E_padded (L + 2*pad, D)
        let mut e_padded = Array2::<f32>::zeros((l + 2 * pad, d));
        e_padded.slice_mut(s![pad..pad + l, ..]).assign(&e);

        // out (n_positions, RF) = sum_i E_padded[i:i+n_positions] @ kernel_i
        let mut out = Array2::<f32>::zeros((n_positions, rf));
        for i in 0..w {
            let slab = e_padded.slice(s![i..i + n_positions, ..]);
            general_mat_mul(1.0, &slab, &conv.kernels_by_offset[i], 1.0, &mut out);
        }
        // bias broadcast (n_positions, RF) += biases (RF,)
        for mut row in out.rows_mut() {
            for (j, v) in row.iter_mut().enumerate() {
                *v += conv.biases[j];
            }
        }

        // Activation
        let activated: Array2<f32> = if ens.glu {
            let mut a = Array2::<f32>::zeros((n_positions, f));
            for p in 0..n_positions {
                for j in 0..f {
                    let g = out[[p, j]];
                    let s = 1.0 / (1.0 + (-out[[p, j + f]]).exp());
                    a[[p, j]] = g * s;
                }
            }
            a
        } else {
            out.mapv_inplace(|v| v.max(0.0));
            out
        };

        // Pooling → (F,)
        let pooled: Array1<f32> = if ens.attn {
            let q = member
                .queries
                .as_ref()
                .expect("attn=true but ensemble has no queries")
                .get(w_idx)
                .expect("missing query for width index");
            let scores = activated.dot(q); // (n_positions,)
            let max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut weights = scores.mapv(|s| (s - max).exp());
            let sum: f32 = weights.sum();
            weights /= sum;
            let mut p = Array1::<f32>::zeros(f);
            for ip in 0..n_positions {
                for j in 0..f {
                    p[j] += weights[ip] * activated[[ip, j]];
                }
            }
            p
        } else {
            activated.fold_axis(Axis(0), f32::NEG_INFINITY, |&a, &b| a.max(b))
        };

        for j in 0..f {
            concat[w_idx * f + j] = pooled[j];
        }
    }

    let mut logit = member.fc_b;
    for j in 0..(n_widths * f) {
        logit += concat[j] * member.fc_w[j];
    }
    logit
}

// ---- PyO3 surface -----------------------------------------------------------

#[pyfunction]
fn load_ensemble(py: Python<'_>, json_path: &str) -> PyResult<()> {
    if ENSEMBLE.get().is_some() {
        // Idempotent: a caller may import classify_ensemble.py multiple times.
        return Ok(());
    }
    let built = py.allow_threads(|| -> PyResult<Ensemble> {
        let raw_json = std::fs::read_to_string(json_path)
            .map_err(|e| PyRuntimeError::new_err(format!("read {}: {}", json_path, e)))?;
        let raw: RawEnsemble = serde_json::from_str(&raw_json)
            .map_err(|e| PyRuntimeError::new_err(format!("parse json: {}", e)))?;
        build_ensemble(raw).map_err(PyRuntimeError::new_err)
    })?;
    let _ = ENSEMBLE.set(built); // race: another thread may have set first; either is fine
    Ok(())
}

#[pyfunction]
fn classify(py: Python<'_>, text: &str) -> PyResult<(f64, f64)> {
    let ens = ENSEMBLE
        .get()
        .ok_or_else(|| PyRuntimeError::new_err("call load_ensemble() first"))?;
    py.allow_threads(|| {
        let t0 = Instant::now();
        let raw_bytes = text.as_bytes();
        let truncated = if raw_bytes.len() > MAX_BYTES {
            &raw_bytes[..MAX_BYTES]
        } else {
            raw_bytes
        };
        let min_len = *ens.widths.iter().max().unwrap_or(&1);
        let mut padded: Vec<u8> = truncated.to_vec();
        if padded.len() < min_len {
            padded.resize(min_len, 0);
        }
        let mut sum_logit = 0.0_f32;
        for member in &ens.members {
            sum_logit += member_logit(member, &padded, ens);
        }
        let avg_logit = (sum_logit / (ens.members.len() as f32)) as f64;
        let score = 1.0 / (1.0 + (-avg_logit).exp());
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok((score, elapsed_ms))
    })
}

#[pymodule]
fn scout_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(load_ensemble, m)?)?;
    m.add_function(wrap_pyfunction!(classify, m)?)?;
    Ok(())
}
