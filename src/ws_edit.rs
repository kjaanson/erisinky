//! Unified LoopCD-Calibrated Weight-Space Editing & Fast Linear Algebra (`Accelerate` AMX + `.ipatch` sidecar).
//!
//! Implements all 5 weight-space editing tiers calibrated directly against the 3-pass `LoopCD-Adaptive` (`w=0.5`) teacher:
//! - **Tier 1B**: MoE per-layer channel-gain folding (`row_gain`, `0.00 ms` runtime) & `exp_bias` calibration (`pb`).
//! - **Tier 2A**: LoopCD activation `imatrix` (`24 x 1152` F32) for weighted MSE `dnQ4` repack (`0.00 ms` runtime).
//! - **Tier 3B**: `DSpark` weight-space alignment (`fuse_alpha`, `delta_h_bias` -> `fold_bias`, `step_temp`) to LoopCD.
//! - **Tier 4A/4B**: `N_PASS = 2` closed-form `ReplaceMe` Ridge bridge (`[b_p1; b_p1 - b_p0] -> b_p2` + post-Coda
//!   `fout_2p -> h_lcd^*`) AND `pb`-only `LoopW` + Coda KL-distilled weight patches (`0.00 ms` runtime).
//! - **Tier 5**: Surgical anti-repetition weight-space editing (Takehi/Lazaridis pro-loop localization + AlphaEdit
//!   null-space projection `V_safe = orth(lambda * (K_0^T K_0 + lambda I)^{-1} V_loop)`) folded into `pb` & `dnQ4`.
//!
//! Default behavior (no `.ipatch` loaded): **0 bytes allocated, 0 extra dispatches, `0.000000` invariance**.

use crate::engine::{E, FF, N_PHYS};
use crate::metal::Buf;
use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

pub const IPATCH_MAGIC: &[u8; 8] = b"INKWS001";

// =============================================================================
// 1. Apple Accelerate (AMX Hardware BLAS / LAPACK) — Zero External Dependencies
// =============================================================================

#[link(name = "Accelerate", kind = "framework")]
extern "C" {
    fn cblas_sgemm(
        order: i32,
        trans_a: i32,
        trans_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
    fn sposv_(
        uplo: *const u8,
        n: *const i32,
        nrhs: *const i32,
        a: *mut f32,
        lda: *const i32,
        b: *mut f32,
        ldb: *const i32,
        info: *mut i32,
    );
    fn ssyevd_(
        jobz: *const u8,
        uplo: *const u8,
        n: *const i32,
        a: *mut f32,
        lda: *const i32,
        w: *mut f32,
        work: *mut f32,
        lwork: *const i32,
        iwork: *mut i32,
        liwork: *const i32,
        info: *mut i32,
    );
    fn sgesdd_(
        jobz: *const u8,
        m: *const i32,
        n: *const i32,
        a: *mut f32,
        lda: *const i32,
        s: *mut f32,
        u: *mut f32,
        ldu: *const i32,
        vt: *mut f32,
        ldvt: *const i32,
        work: *mut f32,
        lwork: *const i32,
        iwork: *mut i32,
        info: *mut i32,
    );
}

const CBLAS_ROW_MAJOR: i32 = 101;
const CBLAS_NO_TRANS: i32 = 111;
const CBLAS_TRANS: i32 = 112;

/// Closed-form Ridge regression via Apple Accelerate AMX (`cblas_sgemm` + Cholesky `sposv_`):
/// Solves `min_W ||X W^T - Y||_F^2 + lambda ||W_no_bias||_F^2` where:
/// - `x` is row-major `[n_samples, d_in]`
/// - `y` is row-major `[n_samples, d_out]`
/// - If `last_col_is_bias` is true, the last input column gets minimal regularization (`1e-4`) so biases aren't shrunk.
/// Returns row-major `W` of shape `[d_out, d_in]` such that `y_hat = W * x`.
pub fn solve_ridge(
    x: &[f32],
    y: &[f32],
    n_samples: usize,
    d_in: usize,
    d_out: usize,
    lambda: f32,
    last_col_is_bias: bool,
) -> Result<Vec<f32>, String> {
    solve_ridge_ex(x, y, n_samples, d_in, d_out, lambda, if last_col_is_bias { Some(1e-4) } else { None })
}

/// Closed-form Ridge regression with explicit bias regularization (`bias_lambda`: `None` = regularize all cols equally).
pub fn solve_ridge_ex(
    x: &[f32],
    y: &[f32],
    n_samples: usize,
    d_in: usize,
    d_out: usize,
    lambda: f32,
    bias_lambda: Option<f32>,
) -> Result<Vec<f32>, String> {
    assert_eq!(x.len(), n_samples * d_in);
    assert_eq!(y.len(), n_samples * d_out);
    if n_samples == 0 || d_in == 0 || d_out == 0 {
        return Err("solve_ridge: empty matrix".into());
    }

    // 1. G = X^T X  [d_in, d_in] (symmetric)
    let mut g = vec![0.0f32; d_in * d_in];
    unsafe {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_TRANS,
            CBLAS_NO_TRANS,
            d_in as i32,
            d_in as i32,
            n_samples as i32,
            1.0,
            x.as_ptr(),
            d_in as i32,
            x.as_ptr(),
            d_in as i32,
            0.0,
            g.as_mut_ptr(),
            d_in as i32,
        );
    }
    let reg_cols = if bias_lambda.is_some() { d_in.saturating_sub(1) } else { d_in };
    for i in 0..reg_cols {
        g[i * d_in + i] += lambda.max(1e-6);
    }
    if let Some(blam) = bias_lambda {
        if d_in > 0 {
            let b = d_in - 1;
            g[b * d_in + b] += blam.max(1e-6);
        }
    }

    // 2. RHS = X^T Y  [d_in, d_out] row-major -> transpose to col-major [d_in, d_out] (which is [d_out, d_in] row-major!)
    //    Notice: B_colmajor[col * d_in + row] == (Y^T X)[col, row] == (d_out x d_in) row-major!
    //    Computing B = Y^T X directly gives exact Fortran column-major layout for sposv_ with ZERO extra transpose!
    let mut w_out = vec![0.0f32; d_out * d_in];
    unsafe {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_TRANS,
            CBLAS_NO_TRANS,
            d_out as i32,
            d_in as i32,
            n_samples as i32,
            1.0,
            y.as_ptr(),
            d_out as i32,
            x.as_ptr(),
            d_in as i32,
            0.0,
            w_out.as_mut_ptr(),
            d_in as i32,
        );
    }

    // 3. Cholesky solve G * X = B in-place (G is symmetric -> row-major == col-major; B is col-major [d_in, d_out]!)
    let uplo = b'U';
    let n_i = d_in as i32;
    let nrhs_i = d_out as i32;
    let mut info = 0i32;
    unsafe {
        sposv_(
            &uplo,
            &n_i,
            &nrhs_i,
            g.as_mut_ptr(),
            &n_i,
            w_out.as_mut_ptr(),
            &n_i,
            &mut info,
        );
    }
    if info != 0 {
        return Err(format!("Accelerate sposv_ failed with info={info} (lambda={lambda})"));
    }
    // w_out is now [d_out, d_in] row-major (col-major [d_in, d_out])!
    Ok(w_out)
}

/// Evaluate relative RMSE `||X W^T - Y||_F / ||Y||_F` on a held-out split (`W` is `[d_out, d_in]` row-major).
pub fn eval_linear_rel_rmse(x: &[f32], y: &[f32], w: &[f32], n_samples: usize, d_in: usize, d_out: usize) -> f64 {
    let mut pred = vec![0.0f32; n_samples * d_out];
    unsafe {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_TRANS,
            n_samples as i32,
            d_out as i32,
            d_in as i32,
            1.0,
            x.as_ptr(),
            d_in as i32,
            w.as_ptr(),
            d_in as i32,
            0.0,
            pred.as_mut_ptr(),
            d_out as i32,
        );
    }
    let mut err2 = 0.0f64;
    let mut y2 = 0.0f64;
    for i in 0..y.len() {
        let d = (pred[i] - y[i]) as f64;
        err2 += d * d;
        y2 += (y[i] as f64) * (y[i] as f64);
    }
    (err2 / y2.max(1e-20)).sqrt()
}

/// **Plato's Key** (Hazy Research, Nov 2026) closed-form Orthogonal Procrustes rotation + global scalar scale
/// via Apple Accelerate LAPACK `sgesdd_` SVD:
/// Fits `y ≈ mu_y + s * Q @ (x - mu_x)` with `Q^T Q = I_d` (`cond(Q) = 1.0`, zero eigenvalue shrinkage,
/// 100% angle & relative-norm preserving on OOD & rare EOS tokens!).
/// - `x`, `y`: row-major `[n_samples, d]`
/// - `centered`: if true, centers `x` and `y` by their means before Procrustes (`bias = mu_y - s * Q @ mu_x`);
///   if false, fits pure uncentered `y ≈ s * Q @ x` (`bias = 0`).
/// Returns `(w_mat [d, d] row-major = s * Q, bias [d], scale s, q_orth [d, d] row-major)`.
pub fn solve_procrustes(
    x: &[f32],
    y: &[f32],
    n_samples: usize,
    d: usize,
    centered: bool,
) -> Result<(Vec<f32>, Vec<f32>, f32, Vec<f32>), String> {
    assert_eq!(x.len(), n_samples * d);
    assert_eq!(y.len(), n_samples * d);
    if n_samples == 0 || d == 0 {
        return Err("solve_procrustes: empty input".into());
    }

    let mut mu_x = vec![0.0f32; d];
    let mut mu_y = vec![0.0f32; d];
    if centered {
        let inv_n = 1.0f64 / (n_samples as f64);
        let mut sx = vec![0.0f64; d];
        let mut sy = vec![0.0f64; d];
        for i in 0..n_samples {
            let off = i * d;
            for c in 0..d {
                sx[c] += x[off + c] as f64;
                sy[c] += y[off + c] as f64;
            }
        }
        for c in 0..d {
            mu_x[c] = (sx[c] * inv_n) as f32;
            mu_y[c] = (sy[c] * inv_n) as f32;
        }
    }

    let mut xc = vec![0.0f32; n_samples * d];
    let mut yc = vec![0.0f32; n_samples * d];
    let mut x_norm2 = 0.0f64;
    for i in 0..n_samples {
        let off = i * d;
        for c in 0..d {
            let vx = x[off + c] - mu_x[c];
            let vy = y[off + c] - mu_y[c];
            xc[off + c] = vx;
            yc[off + c] = vy;
            x_norm2 += (vx as f64) * (vx as f64);
        }
    }
    if x_norm2 < 1e-20 {
        return Err("solve_procrustes: zero-variance source".into());
    }

    // Cross-covariance M = Yc^T Xc ([d, d] row-major).
    // Interpreted in Fortran column-major, this buffer is A = M^T = Xc^T Yc.
    let mut a_buf = vec![0.0f32; d * d];
    unsafe {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_TRANS,
            CBLAS_NO_TRANS,
            d as i32,
            d as i32,
            n_samples as i32,
            1.0,
            yc.as_ptr(),
            d as i32,
            xc.as_ptr(),
            d as i32,
            0.0,
            a_buf.as_mut_ptr(),
            d as i32,
        );
    }

    // SVD of A = M^T = U_col * diag(S) * Vt_col -> Q = M_polar = (U_col * Vt_col)^T = Vt_col^T * U_col^T!
    // In row-major memory: buf_vt holds Vt_col^T, buf_u holds U_col^T -> Q_row = buf_vt * buf_u!
    let jobz = b'A';
    let d_i = d as i32;
    let mut s_vals = vec![0.0f32; d];
    let mut u_buf = vec![0.0f32; d * d];
    let mut vt_buf = vec![0.0f32; d * d];
    let mut iwork = vec![0i32; 8 * d];
    let mut work_q = [0.0f32; 1];
    let lwork_q = -1i32;
    let mut info = 0i32;
    unsafe {
        sgesdd_(
            &jobz,
            &d_i,
            &d_i,
            a_buf.as_mut_ptr(),
            &d_i,
            s_vals.as_mut_ptr(),
            u_buf.as_mut_ptr(),
            &d_i,
            vt_buf.as_mut_ptr(),
            &d_i,
            work_q.as_mut_ptr(),
            &lwork_q,
            iwork.as_mut_ptr(),
            &mut info,
        );
    }
    if info != 0 {
        return Err(format!("Accelerate sgesdd_ workspace query failed: info={info}"));
    }
    let lwork = (work_q[0] as usize).max(4 * d * d + 7 * d);
    let mut work = vec![0.0f32; lwork];
    let lwork_i = lwork as i32;
    unsafe {
        sgesdd_(
            &jobz,
            &d_i,
            &d_i,
            a_buf.as_mut_ptr(),
            &d_i,
            s_vals.as_mut_ptr(),
            u_buf.as_mut_ptr(),
            &d_i,
            vt_buf.as_mut_ptr(),
            &d_i,
            work.as_mut_ptr(),
            &lwork_i,
            iwork.as_mut_ptr(),
            &mut info,
        );
    }
    if info != 0 {
        return Err(format!("Accelerate sgesdd_ failed: info={info}"));
    }

    let mut q_orth = vec![0.0f32; d * d];
    unsafe {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_NO_TRANS,
            d as i32,
            d as i32,
            d as i32,
            1.0,
            vt_buf.as_ptr(),
            d as i32,
            u_buf.as_ptr(),
            d as i32,
            0.0,
            q_orth.as_mut_ptr(),
            d as i32,
        );
    }

    let tr_sigma: f64 = s_vals.iter().map(|&v| v as f64).sum();
    let scale = (tr_sigma / x_norm2) as f32;
    let w_mat: Vec<f32> = q_orth.iter().map(|&v| v * scale).collect();

    let mut bias = vec![0.0f32; d];
    if centered {
        for r in 0..d {
            let mut dot = 0.0f64;
            let row = r * d;
            for c in 0..d {
                dot += (w_mat[row + c] as f64) * (mu_x[c] as f64);
            }
            bias[r] = (mu_y[r] as f64 - dot) as f32;
        }
    }

    Ok((w_mat, bias, scale, q_orth))
}

/// Per-channel diagonal affine Ridge bridge (`6,912` params vs `10.6M` — immune to cross-channel OOD blowup!):
/// For each channel `c in 0..E`, fits `y_c = w0_c * x1_c + w1_c * (x1_c - x0_c) + b_c` with Ridge penalty
/// `lambda` on `(w0_c, w1_c)` and `bias_lambda` on `b_c`, packed into `[E, 2*E]` FP16 + `[E]` FP32 bias.
pub fn solve_diag_pair_ridge(
    p0: &[f32],
    p1: &[f32],
    tgt: &[f32],
    n_samples: usize,
    lambda: f64,
    bias_lambda: f64,
) -> (Vec<u16>, Vec<f32>) {
    let mut w_f16 = vec![0u16; E * 2 * E];
    let mut bias = vec![0.0f32; E];
    for c in 0..E {
        let mut g = [[0.0f64; 3]; 3];
        let mut r = [0.0f64; 3];
        for i in 0..n_samples {
            let idx = i * E + c;
            let x1 = p1[idx] as f64;
            let dx = (p1[idx] - p0[idx]) as f64;
            let y = (tgt[idx] - p1[idx]) as f64;
            let f = [x1, dx, 1.0];
            for a in 0..3 {
                r[a] += f[a] * y;
                for b in 0..3 {
                    g[a][b] += f[a] * f[b];
                }
            }
        }
        g[0][0] += lambda;
        g[1][1] += lambda;
        g[2][2] += bias_lambda;
        // 3x3 Gaussian elimination with partial pivoting
        let mut aug = [[0.0f64; 4]; 3];
        for a in 0..3 {
            for b in 0..3 { aug[a][b] = g[a][b]; }
            aug[a][3] = r[a];
        }
        for col in 0..3 {
            let mut piv = col;
            for row in (col + 1)..3 {
                if aug[row][col].abs() > aug[piv][col].abs() { piv = row; }
            }
            aug.swap(col, piv);
            let d = aug[col][col];
            if d.abs() < 1e-18 { continue; }
            for row in (col + 1)..3 {
                let f = aug[row][col] / d;
                for k in col..4 { aug[row][k] -= f * aug[col][k]; }
            }
        }
        let mut sol = [0.0f64; 3];
        for row in (0..3).rev() {
            let mut s = aug[row][3];
            for k in (row + 1)..3 { s -= aug[row][k] * sol[k]; }
            sol[row] = if aug[row][row].abs() > 1e-18 { s / aug[row][row] } else { 0.0 };
        }
        let w0 = (sol[0] as f32).clamp(-0.6, 0.6);
        let w1 = (sol[1] as f32).clamp(-0.8, 0.8);
        w_f16[c * 2 * E + c] = f32_to_f16(w0);
        w_f16[c * 2 * E + E + c] = f32_to_f16(w1);
        bias[c] = sol[2] as f32;
    }
    (w_f16, bias)
}

/// Top-`r` right singular / principal directions of row-major matrix `M` (`[n_rows, d]`) via symmetric
/// eigendecomposition of `M^T M` (`[d, d]`) using Apple Accelerate `ssyevd_`.
/// Returns row-major `[r, d]` orthonormal rows ordered from largest to smallest eigenvalue.
pub fn top_r_principal_dirs(m: &[f32], n_rows: usize, d: usize, r: usize) -> Result<Vec<f32>, String> {
    assert_eq!(m.len(), n_rows * d);
    let r_eff = r.min(d).min(n_rows);
    if r_eff == 0 {
        return Ok(Vec::new());
    }
    let mut cov = vec![0.0f32; d * d];
    unsafe {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_TRANS,
            CBLAS_NO_TRANS,
            d as i32,
            d as i32,
            n_rows as i32,
            1.0 / (n_rows as f32),
            m.as_ptr(),
            d as i32,
            m.as_ptr(),
            d as i32,
            0.0,
            cov.as_mut_ptr(),
            d as i32,
        );
    }
    let jobz = b'V';
    let uplo = b'U';
    let n_i = d as i32;
    let mut w = vec![0.0f32; d];
    let mut work_q = [0.0f32; 1];
    let mut iwork_q = [0i32; 1];
    let lwork_q = -1i32;
    let liwork_q = -1i32;
    let mut info = 0i32;
    unsafe {
        ssyevd_(
            &jobz, &uplo, &n_i, cov.as_mut_ptr(), &n_i, w.as_mut_ptr(),
            work_q.as_mut_ptr(), &lwork_q, iwork_q.as_mut_ptr(), &liwork_q, &mut info,
        );
    }
    if info != 0 {
        return Err(format!("ssyevd_ workspace query failed: info={info}"));
    }
    let lwork = (work_q[0] as usize).max(1) as i32;
    let liwork = (iwork_q[0] as usize).max(1) as i32;
    let mut work = vec![0.0f32; lwork as usize];
    let mut iwork = vec![0i32; liwork as usize];
    unsafe {
        ssyevd_(
            &jobz, &uplo, &n_i, cov.as_mut_ptr(), &n_i, w.as_mut_ptr(),
            work.as_mut_ptr(), &lwork, iwork.as_mut_ptr(), &liwork, &mut info,
        );
    }
    if info != 0 {
        return Err(format!("ssyevd_ failed: info={info}"));
    }
    // Fortran col-major: eigenvectors are stored in columns of `cov` in ascending eigenvalue order!
    // Column j (stored contiguously at cov[j*d .. (j+1)*d]) is the j-th eigenvector!
    let mut out = Vec::with_capacity(r_eff * d);
    for k in 0..r_eff {
        let col = d - 1 - k;
        out.extend_from_slice(&cov[col * d..(col + 1) * d]);
    }
    Ok(out)
}

/// AlphaEdit Null-Space Projector (Fang et al., ICLR 2025 Oral, arXiv:2410.02355):
/// Given contrastive loop directions `v_loop` (`[r, d]`) and preserved activation keys `k0` (`[n_k0, d]`),
/// computes `V_safe = orthonormalize(lambda * (K_0^T K_0 + lambda I)^{-1} V_loop^T)^T` (`[r, d]`),
/// mathematically guaranteeing minimal perturbation on `K_0` (code + clean LoopCD factual states)!
pub fn alphaedit_project_nullspace(
    v_loop: &[f32],
    k0: &[f32],
    n_k0: usize,
    r: usize,
    d: usize,
    lambda: f32,
) -> Result<Vec<f32>, String> {
    assert_eq!(v_loop.len(), r * d);
    assert_eq!(k0.len(), n_k0 * d);
    if r == 0 || d == 0 {
        return Ok(Vec::new());
    }
    // C = (1/n_k0) K_0^T K_0 + lambda * I  [d, d]
    let mut c = vec![0.0f32; d * d];
    if n_k0 > 0 {
        unsafe {
            cblas_sgemm(
                CBLAS_ROW_MAJOR,
                CBLAS_TRANS,
                CBLAS_NO_TRANS,
                d as i32,
                d as i32,
                n_k0 as i32,
                1.0 / (n_k0 as f32),
                k0.as_ptr(),
                d as i32,
                k0.as_ptr(),
                d as i32,
                0.0,
                c.as_mut_ptr(),
                d as i32,
            );
        }
    }
    let lam = lambda.max(1e-6);
    for i in 0..d {
        c[i * d + i] += lam;
    }
    // B col-major [d, r] == row-major [r, d] = lambda * v_loop
    let mut v_proj: Vec<f32> = v_loop.iter().map(|&v| v * lam).collect();
    let uplo = b'U';
    let n_i = d as i32;
    let nrhs_i = r as i32;
    let mut info = 0i32;
    unsafe {
        sposv_(
            &uplo,
            &n_i,
            &nrhs_i,
            c.as_mut_ptr(),
            &n_i,
            v_proj.as_mut_ptr(),
            &n_i,
            &mut info,
        );
    }
    if info != 0 {
        return Err(format!("alphaedit sposv_ failed with info={info}"));
    }
    // Modified Gram-Schmidt orthonormalization across the r projected rows
    let mut kept_rows = Vec::with_capacity(r * d);
    for i in 0..r {
        let mut row = v_proj[i * d..(i + 1) * d].to_vec();
        let n_prev = kept_rows.len() / d;
        for p in 0..n_prev {
            let prev = &kept_rows[p * d..(p + 1) * d];
            let dot: f64 = row.iter().zip(prev.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
            for j in 0..d {
                row[j] -= (dot as f32) * prev[j];
            }
        }
        let norm = row.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
        if norm > 1e-6 {
            let inv = (1.0 / norm) as f32;
            for x in &mut row {
                *x *= inv;
            }
            kept_rows.extend_from_slice(&row);
        }
    }
    Ok(kept_rows)
}

// =============================================================================
// 2. Unified `.ipatch` Weight-Space Patch Format & GPU Bridge State
// =============================================================================

#[inline]
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x7FFFFF;
    if exp == 255 {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7C00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (mant | 0x800000) >> (14 - e);
        return sign | ((m + 1) >> 1) as u16;
    }
    sign | ((e as u16) << 10) | (((mant + 0x1000) >> 13) as u16)
}

#[inline]
pub fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    if (bits & 0x7FFFFFFF) > 0x7F800000 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let rounding = 0x7FFF + ((bits >> 16) & 1);
    (bits.wrapping_add(rounding) >> 16) as u16
}

#[inline]
pub fn bf16_to_f32(u: u16) -> f32 {
    f32::from_bits((u as u32) << 16)
}

/// Direct `pb` unified-memory patch entry (F32 or BF16 tensor in `eng.pb`).
#[derive(Clone, Debug)]
pub struct PbPatch {
    pub name: String,
    pub pb_off: u32,
    pub is_bf16: bool,
    pub vals: Vec<f32>,
}

/// Tier 3B: `DSpark` weight-space calibration against 3-pass `LoopCD-Adaptive` (`w=0.5`) logits.
#[derive(Clone, Debug)]
pub struct DsLoopCdCalib {
    pub fuse_alpha: [[f32; 4]; 4],
    pub step_temp: [f32; 7],
    pub delta_h_bias: Vec<f32>, // length E (or empty if unused)
}

/// Tier 4A: `N_PASS = 2` closed-form `ReplaceMe` + `LoopCD-Hidden` linear bridge weights (FP16 matrices + FP32 biases).
#[derive(Clone, Debug)]
pub struct ReplaceMeBridge {
    /// `[E, 2*E]` fp16 weights mapping `[b0_p1; b0_p1 - b0_p0] -> delta_b0`
    pub b0_w_f16: Vec<u16>,
    pub b0_bias: Vec<f32>,
    /// `[E, 2*E]` fp16 weights mapping `[b1_p1; b1_p1 - b1_p0] -> delta_b1`
    pub b1_w_f16: Vec<u16>,
    pub b1_bias: Vec<f32>,
    /// Optional post-Coda `[E, E]` fp16 weights mapping `fout_2p -> delta_fout` targeting 3-pass `LoopCD-Adaptive` `h_lcd^*`
    pub out_w_f16: Vec<u16>,
    pub out_bias: Vec<f32>,
}

/// Tier 5: AlphaEdit null-space pro-loop basis for late-layer `moe_down` projection (`0.00 ms` runtime!).
#[derive(Clone, Debug)]
pub struct AlphaEditDnProj {
    pub layer_start: u32,
    pub layer_end: u32, // exclusive
    pub rank: u32,
    pub eta: f32,
    /// Row-major `[(layer_end - layer_start) * rank * E]` orthonormal `V_safe` rows per layer.
    pub v_safe: Vec<f32>,
}

/// Complete serializable `.ipatch` bundle combining any subset of Tiers 1B, 2A, 3B, 4A, 4B, 5.
#[derive(Clone, Debug, Default)]
pub struct WsPatch {
    pub imatrix: Option<Vec<f32>>,              // [N_PHYS * FF]
    pub row_gain: Option<Vec<f32>>,             // [N_PHYS * E]
    pub pb_patches: Vec<PbPatch>,               // exp_bias, LoopW, Coda, output_norm, ffn_post_conv, etc.
    pub dspark_calib: Option<DsLoopCdCalib>,    // Tier 3B
    pub bridge: Option<ReplaceMeBridge>,        // Tier 4A
    pub alphaedit_dn: Option<AlphaEditDnProj>,  // Tier 5
}

/// Live GPU buffers for `ReplaceMeBridge` attached to `Engine`.
pub struct WsBridgeGpu {
    pub b0_w: Buf,
    pub b0_b: Buf,
    pub b1_w: Buf,
    pub b1_b: Buf,
    pub out_wb: Option<(Buf, Buf)>,
    pub scratch: Buf, // [8 * E] f32 output staging to avoid in-place read/write alias
    /// True when `b0_w`/`b1_w` are `[E, E]` warm-start Pass-0 bridges (`prelude -> (b0_p0, b1_p0)`),
    /// false when they are `[E, 2*E]` Pass-1->Pass-2 pair bridges.
    pub is_p0_bridge: bool,
    pub active: bool,
}

impl WsPatch {
    pub fn save(&self, path: &Path) -> Result<(), String> {
        let mut f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
        let write_u32 = |f: &mut File, v: u32| f.write_all(&v.to_le_bytes()).map_err(|e| e.to_string());
        let write_f32s = |f: &mut File, s: &[f32]| -> Result<(), String> {
            f.write_all(&(s.len() as u32).to_le_bytes()).map_err(|e| e.to_string())?;
            let bytes = unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) };
            f.write_all(bytes).map_err(|e| e.to_string())
        };
        let write_u16s = |f: &mut File, s: &[u16]| -> Result<(), String> {
            f.write_all(&(s.len() as u32).to_le_bytes()).map_err(|e| e.to_string())?;
            let bytes = unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 2) };
            f.write_all(bytes).map_err(|e| e.to_string())
        };

        f.write_all(IPATCH_MAGIC).map_err(|e| e.to_string())?;
        let mut mask = 0u32;
        if self.imatrix.is_some() { mask |= 1 << 0; }
        if self.row_gain.is_some() { mask |= 1 << 1; }
        if !self.pb_patches.is_empty() { mask |= 1 << 2; }
        if self.dspark_calib.is_some() { mask |= 1 << 3; }
        if self.bridge.is_some() { mask |= 1 << 4; }
        if self.alphaedit_dn.is_some() { mask |= 1 << 5; }
        write_u32(&mut f, mask)?;

        if let Some(ref im) = self.imatrix { write_f32s(&mut f, im)?; }
        if let Some(ref rg) = self.row_gain { write_f32s(&mut f, rg)?; }
        if !self.pb_patches.is_empty() {
            f.write_all(&(self.pb_patches.len() as u32).to_le_bytes()).map_err(|e| e.to_string())?;
            for p in &self.pb_patches {
                let nb = p.name.as_bytes();
                f.write_all(&(nb.len() as u32).to_le_bytes()).map_err(|e| e.to_string())?;
                f.write_all(nb).map_err(|e| e.to_string())?;
                f.write_all(&p.pb_off.to_le_bytes()).map_err(|e| e.to_string())?;
                f.write_all(&(p.is_bf16 as u32).to_le_bytes()).map_err(|e| e.to_string())?;
                write_f32s(&mut f, &p.vals)?;
            }
        }
        if let Some(ref dc) = self.dspark_calib {
            let flat_fa: Vec<f32> = dc.fuse_alpha.iter().flatten().copied().collect();
            write_f32s(&mut f, &flat_fa)?;
            write_f32s(&mut f, &dc.step_temp)?;
            write_f32s(&mut f, &dc.delta_h_bias)?;
        }
        if let Some(ref br) = self.bridge {
            write_u16s(&mut f, &br.b0_w_f16)?;
            write_f32s(&mut f, &br.b0_bias)?;
            write_u16s(&mut f, &br.b1_w_f16)?;
            write_f32s(&mut f, &br.b1_bias)?;
            write_u16s(&mut f, &br.out_w_f16)?;
            write_f32s(&mut f, &br.out_bias)?;
        }
        if let Some(ref ae) = self.alphaedit_dn {
            f.write_all(&ae.layer_start.to_le_bytes()).map_err(|e| e.to_string())?;
            f.write_all(&ae.layer_end.to_le_bytes()).map_err(|e| e.to_string())?;
            f.write_all(&ae.rank.to_le_bytes()).map_err(|e| e.to_string())?;
            f.write_all(&ae.eta.to_le_bytes()).map_err(|e| e.to_string())?;
            write_f32s(&mut f, &ae.v_safe)?;
        }
        Ok(())
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic).map_err(|e| e.to_string())?;
        if &magic != IPATCH_MAGIC {
            return Err(format!("invalid .ipatch magic in {}", path.display()));
        }
        let read_u32 = |f: &mut File| -> Result<u32, String> {
            let mut b = [0u8; 4];
            f.read_exact(&mut b).map_err(|e| e.to_string())?;
            Ok(u32::from_le_bytes(b))
        };
        let read_f32 = |f: &mut File| -> Result<f32, String> {
            let mut b = [0u8; 4];
            f.read_exact(&mut b).map_err(|e| e.to_string())?;
            Ok(f32::from_le_bytes(b))
        };
        let read_f32s = |f: &mut File| -> Result<Vec<f32>, String> {
            let n = read_u32(f)? as usize;
            let mut out = vec![0.0f32; n];
            let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * 4) };
            f.read_exact(bytes).map_err(|e| e.to_string())?;
            Ok(out)
        };
        let read_u16s = |f: &mut File| -> Result<Vec<u16>, String> {
            let n = read_u32(f)? as usize;
            let mut out = vec![0u16; n];
            let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * 2) };
            f.read_exact(bytes).map_err(|e| e.to_string())?;
            Ok(out)
        };

        let mask = read_u32(&mut f)?;
        let mut p = WsPatch::default();
        if (mask & (1 << 0)) != 0 {
            let v = read_f32s(&mut f)?;
            if v.len() != N_PHYS * FF { return Err(format!("bad imatrix len {}", v.len())); }
            p.imatrix = Some(v);
        }
        if (mask & (1 << 1)) != 0 {
            let v = read_f32s(&mut f)?;
            if v.len() != N_PHYS * E { return Err(format!("bad row_gain len {}", v.len())); }
            p.row_gain = Some(v);
        }
        if (mask & (1 << 2)) != 0 {
            let cnt = read_u32(&mut f)? as usize;
            for _ in 0..cnt {
                let nlen = read_u32(&mut f)? as usize;
                let mut nb = vec![0u8; nlen];
                f.read_exact(&mut nb).map_err(|e| e.to_string())?;
                let name = String::from_utf8(nb).map_err(|e| e.to_string())?;
                let pb_off = read_u32(&mut f)?;
                let is_bf16 = read_u32(&mut f)? != 0;
                let vals = read_f32s(&mut f)?;
                p.pb_patches.push(PbPatch { name, pb_off, is_bf16, vals });
            }
        }
        if (mask & (1 << 3)) != 0 {
            let flat_fa = read_f32s(&mut f)?;
            let st = read_f32s(&mut f)?;
            let dhb = read_f32s(&mut f)?;
            if flat_fa.len() != 16 || st.len() != 7 {
                return Err("bad dspark_calib dimensions".into());
            }
            let mut fuse_alpha = [[0.0f32; 4]; 4];
            for r in 0..4 {
                for c in 0..4 {
                    fuse_alpha[r][c] = flat_fa[r * 4 + c];
                }
            }
            let mut step_temp = [1.0f32; 7];
            step_temp.copy_from_slice(&st);
            p.dspark_calib = Some(DsLoopCdCalib { fuse_alpha, step_temp, delta_h_bias: dhb });
        }
        if (mask & (1 << 4)) != 0 {
            let b0_w_f16 = read_u16s(&mut f)?;
            let b0_bias = read_f32s(&mut f)?;
            let b1_w_f16 = read_u16s(&mut f)?;
            let b1_bias = read_f32s(&mut f)?;
            let out_w_f16 = read_u16s(&mut f)?;
            let out_bias = read_f32s(&mut f)?;
            p.bridge = Some(ReplaceMeBridge { b0_w_f16, b0_bias, b1_w_f16, b1_bias, out_w_f16, out_bias });
        }
        if (mask & (1 << 5)) != 0 {
            let layer_start = read_u32(&mut f)?;
            let layer_end = read_u32(&mut f)?;
            let rank = read_u32(&mut f)?;
            let eta = read_f32(&mut f)?;
            let v_safe = read_f32s(&mut f)?;
            p.alphaedit_dn = Some(AlphaEditDnProj { layer_start, layer_end, rank, eta, v_safe });
        }
        Ok(p)
    }

    pub fn summary(&self) -> String {
        let mut parts = Vec::new();
        if self.imatrix.is_some() { parts.push("imatrix".into()); }
        if self.row_gain.is_some() { parts.push("row_gain".into()); }
        if !self.pb_patches.is_empty() { parts.push(format!("pb({})", self.pb_patches.len())); }
        if self.dspark_calib.is_some() { parts.push("dspark".into()); }
        if let Some(ref br) = self.bridge {
            let tag = if br.b0_w_f16.len() == E * E {
                "p0_bridge(pre->b0+b1)"
            } else if br.out_w_f16.is_empty() {
                "bridge(b0+b1)"
            } else {
                "bridge(b0+b1+out)"
            };
            parts.push(tag.into());
        }
        if let Some(ref ae) = self.alphaedit_dn {
            parts.push(format!("alphaedit(L{}..{},r={},eta={:.2})", ae.layer_start, ae.layer_end, ae.rank, ae.eta));
        }
        if parts.is_empty() { "empty".into() } else { parts.join("+") }
    }
}

/// Runtime harvest buffers attached to `Engine` ONLY during `calibrate-loopcd` (`None` in normal inference!).
pub struct WsHarvestGpu {
    pub prelude: Buf,   // [8 * E] f32 prelude output (after ip=5)
    pub b0: [Buf; 3],   // [8 * E] f32 per loop pass (0, 1, 2)
    pub b1: [Buf; 3],   // [8 * E] f32 per loop pass (0, 1, 2)
    pub fout: Buf,      // [8 * E] f32 final post-coda output
    pub layer_h: Buf,   // [N_PHYS * 8 * E] f32 per-layer output (for AlphaEdit K_0 / V_loop)
    pub act_sq: Buf,    // [N_PHYS * FF] f32 accumulated act^2 (for imatrix)
    pub yd_sq: Buf,     // [N_PHYS * E] f32 accumulated MoE out^2 (for row_gain)
    pub exp_mass: Buf,  // [N_PHYS * NEXP] f32 accumulated MoE expert weight mass (for pro-loop localization)
    pub capture_layers: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_accelerate_ridge_exact_recovery() {
        // Recover known linear map Y = X * W_true^T + b with exact Accelerate AMX Ridge solve
        let n = 64usize;
        let d_in = 8usize;
        let d_out = 4usize;
        let mut w_true = vec![0.0f32; d_out * (d_in + 1)];
        for r in 0..d_out {
            for c in 0..d_in {
                w_true[r * (d_in + 1) + c] = ((r * 7 + c * 3) as f32 - 12.0) * 0.1;
            }
            w_true[r * (d_in + 1) + d_in] = (r as f32) * 0.5 - 0.75; // bias
        }
        let mut x = vec![0.0f32; n * (d_in + 1)];
        let mut y = vec![0.0f32; n * d_out];
        let mut rng = 42u64;
        let mut next_f = || {
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            ((rng & 0xFFFF) as f32 / 32768.0) - 1.0
        };
        for i in 0..n {
            for c in 0..d_in {
                x[i * (d_in + 1) + c] = next_f();
            }
            x[i * (d_in + 1) + d_in] = 1.0;
            for r in 0..d_out {
                let mut acc = 0.0f32;
                for c in 0..=d_in {
                    acc += x[i * (d_in + 1) + c] * w_true[r * (d_in + 1) + c];
                }
                y[i * d_out + r] = acc;
            }
        }
        let w_hat = solve_ridge(&x, &y, n, d_in + 1, d_out, 1e-5, true).expect("ridge");
        let max_err = w_hat.iter().zip(w_true.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err < 1e-3, "ridge recovery error too high: {max_err}");
        let rel = eval_linear_rel_rmse(&x, &y, &w_hat, n, d_in + 1, d_out);
        assert!(rel < 1e-4, "rel RMSE too high: {rel}");
    }

    #[test]
    fn test_alphaedit_nullspace_orthogonality_and_preservation() {
        let d = 32usize;
        let n_k0 = 40usize;
        // K_0 lives strictly in coordinates 0..12 (preserved code subspace!)
        let mut k0 = vec![0.0f32; n_k0 * d];
        let mut rng = 999u64;
        let mut next_f = || {
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            ((rng & 0xFFFF) as f32 / 32768.0) - 1.0
        };
        for i in 0..n_k0 {
            for c in 0..12 {
                k0[i * d + c] = next_f() * 2.0;
            }
        }
        // Raw loop directions mix preserved coords (0..12) AND null-space coords (12..32)
        let r = 3usize;
        let mut v_loop = vec![0.0f32; r * d];
        for ri in 0..r {
            for c in 0..d {
                v_loop[ri * d + c] = next_f();
            }
        }
        let v_safe = alphaedit_project_nullspace(&v_loop, &k0, n_k0, r, d, 1e-4).expect("alphaedit");
        assert_eq!(v_safe.len(), r * d);
        // 1. Orthonormality check: V_safe V_safe^T == I_r
        for i in 0..r {
            for j in 0..r {
                let dot: f32 = (0..d).map(|c| v_safe[i * d + c] * v_safe[j * d + c]).sum();
                let exp = if i == j { 1.0 } else { 0.0 };
                assert!((dot - exp).abs() < 1e-4, "orthonormality failed ({i},{j}): {dot}");
            }
        }
        // 2. Null-space preservation check: K_0 * V_safe^T ~ 0 (energy in preserved 0..12 subspace near 0!)
        for i in 0..r {
            let leak: f32 = (0..12).map(|c| v_safe[i * d + c].powi(2)).sum::<f32>().sqrt();
            assert!(leak < 1e-2, "AlphaEdit leaked into preserved K_0 subspace: {leak}");
        }
    }

    #[test]
    fn test_top_r_principal_dirs_and_ipatch_roundtrip() {
        let d = 16usize;
        let n = 48usize;
        let mut m = vec![0.0f32; n * d];
        for i in 0..n {
            let s = (i as f32) - 24.0;
            m[i * d + 3] = s * 3.0; // dominant axis = e_3
            m[i * d + 7] = ((i % 5) as f32 - 2.0) * 1.0; // secondary axis = e_7
        }
        let dirs = top_r_principal_dirs(&m, n, d, 2).expect("pca");
        assert!(dirs[3].abs() > 0.99, "expected dominant dir along e_3, got {}", dirs[3]);
        assert!(dirs[d + 7].abs() > 0.99, "expected second dir along e_7, got {}", dirs[d + 7]);

        let patch = WsPatch {
            imatrix: Some(vec![1.25f32; N_PHYS * FF]),
            row_gain: Some(vec![0.98f32; N_PHYS * E]),
            pb_patches: vec![PbPatch { name: "exp_bias.0".into(), pb_off: 128, is_bf16: false, vals: vec![0.1, -0.2] }],
            dspark_calib: Some(DsLoopCdCalib {
                fuse_alpha: [[0.25; 4]; 4],
                step_temp: [0.9, 0.95, 1.0, 1.0, 1.0, 1.0, 1.0],
                delta_h_bias: vec![0.01f32; E],
            }),
            bridge: None,
            alphaedit_dn: Some(AlphaEditDnProj { layer_start: 14, layer_end: 16, rank: 2, eta: 0.35, v_safe: vec![0.0f32; 2 * 2 * E] }),
        };
        let tmp = std::env::temp_dir().join("inkling_test_ws.ipatch");
        patch.save(&tmp).expect("save");
        let loaded = WsPatch::load(&tmp).expect("load");
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(loaded.summary(), patch.summary());
        assert_eq!(loaded.pb_patches[0].vals, vec![0.1, -0.2]);
        assert_eq!(loaded.dspark_calib.as_ref().unwrap().step_temp[0], 0.9);
    }

    #[test]
    fn test_platos_key_procrustes_exact_recovery() {
        let d = 24usize;
        let n = 128usize;
        // Build a non-symmetric orthogonal matrix Q via Householder reflections + Givens rotations
        let mut q_true = vec![0.0f32; d * d];
        for i in 0..d { q_true[i * d + i] = 1.0; }
        for k in 0..6 {
            let a = (k * 3) % d;
            let b = (k * 3 + 7) % d;
            let theta = 0.37f32 * (k as f32 + 1.0);
            let (cs, sn) = (theta.cos(), theta.sin());
            for c in 0..d {
                let va = q_true[a * d + c];
                let vb = q_true[b * d + c];
                q_true[a * d + c] = cs * va - sn * vb;
                q_true[b * d + c] = sn * va + cs * vb;
            }
        }
        let s_true = 1.73f32;
        let mut rng = 424242u64;
        let mut next_f = || {
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            ((rng & 0xFFFF) as f32 / 32768.0) - 1.0
        };
        let shift: Vec<f32> = (0..d).map(|_| next_f() * 0.5).collect();
        let mut x = vec![0.0f32; n * d];
        let mut y = vec![0.0f32; n * d];
        for i in 0..n {
            for c in 0..d { x[i * d + c] = next_f() + 0.3; }
            for r in 0..d {
                let mut acc = shift[r];
                for c in 0..d { acc += s_true * q_true[r * d + c] * x[i * d + c]; }
                y[i * d + r] = acc;
            }
        }
        let (w_hat, b_hat, s_hat, q_hat) = solve_procrustes(&x, &y, n, d, true).expect("procrustes");
        assert!((s_hat - s_true).abs() < 1e-4, "scale mismatch: {s_hat} vs {s_true}");
        // Verify orthogonality Q^T Q = I
        for i in 0..d {
            for j in 0..d {
                let dot: f32 = (0..d).map(|r| q_hat[r * d + i] * q_hat[r * d + j]).sum();
                let exp = if i == j { 1.0 } else { 0.0 };
                assert!((dot - exp).abs() < 1e-4, "Q^T Q[{i},{j}]={dot}");
            }
        }
        // Verify exact recovery y_hat == y
        let mut max_err = 0.0f32;
        for i in 0..n {
            for r in 0..d {
                let mut pred = b_hat[r];
                for c in 0..d { pred += w_hat[r * d + c] * x[i * d + c]; }
                max_err = max_err.max((pred - y[i * d + r]).abs());
            }
        }
        assert!(max_err < 1e-4, "Procrustes recovery error too high: {max_err}");
    }
}
