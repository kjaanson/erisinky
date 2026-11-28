// ---------------------------------------------------------------------------------------------
// Vision encoder (Inkling 2 "inkling2v" mmproj): ViT-L-ish, 1024 wide, 16 heads x 64, 23 pre-norm blocks with LayerNorm,
// learned + 2D-RoPE positions, bidirectional attention, GELU(erf) MLP, 2x2 patch merge and a 2-layer GELU projector.
// Weights live in the mmproj file, bound at buffer 0 (byte offsets); activations in their own arena at buffer 2.
// Linear layers use the engine's GEMMs (k_gemm3 / k_gemm_t, BF16 weights); these kernels do everything around them.

#define VD 1024
#define VHD 64
#define VNH 16
#define VPS 20                  // patch size
#define VPK (3 * VPS * VPS)     // 1200 inputs per patch
#define VGRID 32                // the learned position table is 32 x 32

// erf with max abs error 1.5e-7 (Abramowitz & Stegun 7.1.26); Metal has no erf
inline float v_erf(float x) {
    const float s = sign(x), a = fabs(x);
    const float t = 1.0f / (1.0f + 0.3275911f * a);
    const float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * exp(-a * a);
    return s * y;
}
inline float v_gelu(float x) { return 0.5f * x * (1.0f + v_erf(x * 0.70710678118654752f)); }

// patch embedding (conv 20x20 stride 20 as a dot product over [c][ky][kx]) + bilinearly resized position table; row 0 = CLS.
// pix: [H][W][3] normalized floats. grid: (ceil(np / VPB), VD / 256), 256 threads: one output channel per thread.
#define VPB 6
struct VPatchArgs { uint pw_off, pos_off, cls_off, clspos_off, pix_off, out_off, W, H, gw, gh; };
kernel void k_v_patch(device const uchar * Wt [[buffer(0)]], device float * A [[buffer(2)]], constant VPatchArgs & a [[buffer(5)]],
                      uint2 tgp [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float sp[VPB][VPK];
    const uint np = a.gw * a.gh, p0 = tgp.x * VPB, o = tgp.y * 256 + tid;
    for (uint i = tid; i < VPB * VPK; i += 256) {
        const uint j = i / VPK, k = i % VPK, p = p0 + j;
        float v = 0.0f;
        if (p < np) {
            const uint c = k / (VPS * VPS), ky = (k / VPS) % VPS, kx = k % VPS, py = p / a.gw, px = p % a.gw;
            v = A[a.pix_off + ((py * VPS + ky) * a.W + px * VPS + kx) * 3 + c];
        }
        sp[j][k] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const float * w = (device const float *) (Wt + a.pw_off) + (ulong) o * VPK;
    float acc[VPB];
    for (int j = 0; j < VPB; j++) acc[j] = 0.0f;
    for (uint k = 0; k < VPK; k += 4) {
        const float4 w4 = *(device const float4 *) (w + k);
        for (int j = 0; j < VPB; j++) acc[j] += dot(w4, *(threadgroup const float4 *) (&sp[j][k]));
    }
    device const float * pos = (device const float *) (Wt + a.pos_off);
    const float sfx = float(a.gw) / VGRID, sfy = float(a.gh) / VGRID;
    for (int j = 0; j < VPB; j++) {
        const uint p = p0 + j;
        if (p >= np) break;
        const uint py = p / a.gw, px = p % a.gw;
        // ggml_interpolate bilinear (half-pixel centers, clamped), as llama.cpp resizes the table
        const float fx = (float(px) + 0.5f) / sfx - 0.5f, fy = (float(py) + 0.5f) / sfy - 0.5f;
        const int x0 = clamp(int(floor(fx)), 0, VGRID - 1), x1 = clamp(int(floor(fx)) + 1, 0, VGRID - 1);
        const int y0 = clamp(int(floor(fy)), 0, VGRID - 1), y1 = clamp(int(floor(fy)) + 1, 0, VGRID - 1);
        const float dx = clamp(fx - float(x0), 0.0f, 1.0f), dy = clamp(fy - float(y0), 0.0f, 1.0f);
        const float pa = pos[(y0 * VGRID + x0) * VD + o], pb = pos[(y0 * VGRID + x1) * VD + o];
        const float pc = pos[(y1 * VGRID + x0) * VD + o], pd = pos[(y1 * VGRID + x1) * VD + o];
        const float pe = pa * (1 - dx) * (1 - dy) + pb * dx * (1 - dy) + pc * (1 - dx) * dy + pd * dx * dy;
        A[a.out_off + (1 + p) * VD + o] = acc[j] + pe;
    }
    if (tgp.x == 0) {
        device const float * cls = (device const float *) (Wt + a.cls_off), * cp = (device const float *) (Wt + a.clspos_off);
        A[a.out_off + o] = cls[o] + cp[o];
    }
}

// LayerNorm over VD with weight and bias; one row per threadgroup, 256 threads
struct VLnArgs { uint in_off, out_off, w_off, b_off; float eps; };
kernel void k_v_ln(device const uchar * Wt [[buffer(0)]], device float * A [[buffer(2)]], constant VLnArgs & a [[buffer(5)]],
                   uint row [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                   ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sh[32];
    const float4 x = *(device const float4 *) (A + a.in_off + row * VD + tid * 4);
    const float mean = tg_sum(x.x + x.y + x.z + x.w, sh, sg, lane, 8) / VD;
    const float4 d = x - mean;
    const float var = tg_sum(dot(d, d), sh, sg, lane, 8) / VD;
    const float r = rsqrt(var + a.eps);
    const float4 w = ((device const float4 *) (Wt + a.w_off))[tid], b = ((device const float4 *) (Wt + a.b_off))[tid];
    *(device float4 *) (A + a.out_off + row * VD + tid * 4) = d * r * w + b;
}

// q/k/v biases, 2D RoPE on q and k (per head: dims 0-31 rotate by x, 32-63 by y, adjacent pairs, base 10000;
// CLS at (0,0), patch (px,py) at (px+1, py+1)), then q, k, v as half for the attention. q/k/v: [N][VD] f32 each.
// grid: N rows, 256 threads (each two pairs of each of q and k, four values of v)
struct VQkvArgs { uint q_off, k_off, v_off, qb_off, kb_off, vb_off, qh_off, kh_off, vh_off, gw; };
kernel void k_v_qkv(device const uchar * Wt [[buffer(0)]], device float * A [[buffer(2)]], constant VQkvArgs & a [[buffer(5)]],
                    uint n [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    device const float * qb = (device const float *) (Wt + a.qb_off), * kb = (device const float *) (Wt + a.kb_off), * vb = (device const float *) (Wt + a.vb_off);
    device half * qh = (device half *) (A + a.qh_off), * kh = (device half *) (A + a.kh_off), * vh = (device half *) (A + a.vh_off);
    const float px = n == 0 ? 0.0f : float((n - 1) % a.gw + 1), py = n == 0 ? 0.0f : float((n - 1) / a.gw + 1);
    for (uint pr = tid; pr < VD / 2; pr += 256) {
        const uint c = pr * 2, d = c % VHD, half_ = d / 32, i = (d % 32) / 2;
        const float th = (half_ ? py : px) * precise::pow(10000.0f, -float(2 * i) / 32.0f);
        const float cs = precise::cos(th), sn = precise::sin(th);
        const float q0 = A[a.q_off + n * VD + c] + qb[c], q1 = A[a.q_off + n * VD + c + 1] + qb[c + 1];
        const float k0 = A[a.k_off + n * VD + c] + kb[c], k1 = A[a.k_off + n * VD + c + 1] + kb[c + 1];
        qh[n * VD + c] = half(q0 * cs - q1 * sn); qh[n * VD + c + 1] = half(q0 * sn + q1 * cs);
        kh[n * VD + c] = half(k0 * cs - k1 * sn); kh[n * VD + c + 1] = half(k0 * sn + k1 * cs);
        vh[n * VD + c] = half(A[a.v_off + n * VD + c] + vb[c]); vh[n * VD + c + 1] = half(A[a.v_off + n * VD + c + 1] + vb[c + 1]);
    }
}

// bidirectional flash attention, simdgroup matrices: a threadgroup = 32 queries (4 simdgroups x 8) of one head,
// keys in blocks of 32. q/k/v half [N][VD], out f32 [N][VD]. grid: (ceil(N/32), VNH), 128 threads.
#define VA_KB 32
struct VAttnArgs { uint qh_off, kh_off, vh_off, out_off, N; float scale; };
kernel void k_v_attn(device float * A [[buffer(2)]], constant VAttnArgs & a [[buffer(5)]],
                     uint2 tgp [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                     ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    // [K tile half 32x64 | V tile half 32x64 | S float 4x8x32 | P half 4x8x32 | D float 4x8x8]
    threadgroup uchar smem[4096 + 4096 + 4096 + 2048 + 1024];
    threadgroup half  * ks = (threadgroup half *) smem;
    threadgroup half  * vs = (threadgroup half *) (smem + 4096);
    threadgroup float * sS = (threadgroup float *) (smem + 8192) + sg * (8 * VA_KB);
    threadgroup half  * sP = (threadgroup half *) (smem + 12288) + sg * (8 * VA_KB);
    threadgroup float * sD = (threadgroup float *) (smem + 14336) + sg * 64;
    device const half * Q = (device const half *) (A + a.qh_off), * K = (device const half *) (A + a.kh_off), * V = (device const half *) (A + a.vh_off);
    const uint h = tgp.y, t0 = tgp.x * 32, N = a.N;
    // stage Q (32 x 64) in the K area, then into registers (pre-scaled)
    for (uint i = tid; i < 32 * VHD; i += 128) {
        const uint r = i / VHD, d = i % VHD;
        ks[i] = t0 + r < N ? half(float(Q[(t0 + r) * VD + h * VHD + d]) * a.scale) : half(0);
    }
    for (int i = lane; i < 64; i += 32) sD[i] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_half8x8 qm[VHD / 8];
    for (int d = 0; d < VHD / 8; d++) simdgroup_load(qm[d], ks + sg * 8 * VHD + d * 8, VHD);
    const uint r = lane / 4, part = lane % 4;
    float m = -1e30f, l = 0.0f;
    simdgroup_float8x8 om[VHD / 8];
    for (int d = 0; d < VHD / 8; d++) om[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kc = 0; kc < N; kc += VA_KB) {
        const uint nk = min((uint) VA_KB, N - kc);
        for (uint i = tid; i < VA_KB * VHD / 4; i += 128) {
            const uint j = i / (VHD / 4), d4 = i % (VHD / 4), kr = kc + min(j, nk - 1);
            ((threadgroup half4 *) ks)[i] = *(device const half4 *) (K + kr * VD + h * VHD + d4 * 4);
            ((threadgroup half4 *) vs)[i] = *(device const half4 *) (V + kr * VD + h * VHD + d4 * 4);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int jj = 0; jj < VA_KB / 8; jj++) {
            simdgroup_float8x8 sm = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (int d = 0; d < VHD / 8; d++) {
                simdgroup_half8x8 kt;
                simdgroup_load(kt, ks + jj * 8 * VHD + d * 8, VHD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(sm, qm[d], kt, sm);
            }
            simdgroup_store(sm, sS + jj * 8, VA_KB);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float s8[8], bm = -1e30f;
        for (int q = 0; q < 8; q++) {
            const uint j = part * 8 + q;
            const float s = j < nk ? sS[r * VA_KB + j] : -1e30f;
            s8[q] = s; bm = max(bm, s);
        }
        bm = max(bm, simd_shuffle_xor(bm, 1)); bm = max(bm, simd_shuffle_xor(bm, 2));
        const float mn = max(m, bm), f = exp(m - mn);
        float ps = 0;
        for (int q = 0; q < 8; q++) { const float p = exp(s8[q] - mn); ps += p; sP[r * VA_KB + part * 8 + q] = half(p); }
        ps += simd_shuffle_xor(ps, 1); ps += simd_shuffle_xor(ps, 2);
        l = l * f + ps; m = mn;
        if (part == 0) sD[r * 8 + r] = f;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 dm;
        simdgroup_load(dm, sD, 8);
        simdgroup_half8x8 pm[VA_KB / 8];
        for (int jj = 0; jj < VA_KB / 8; jj++) simdgroup_load(pm[jj], sP + jj * 8, VA_KB);
        for (int d = 0; d < VHD / 8; d++) {
            simdgroup_multiply(om[d], dm, om[d]);
            for (int jj = 0; jj < VA_KB / 8; jj++) {
                simdgroup_half8x8 vm;
                simdgroup_load(vm, vs + jj * 8 * VHD + d * 8, VHD);
                simdgroup_multiply_accumulate(om[d], pm[jj], vm, om[d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // out = O / l: stage O (8 x 64 floats per simdgroup) over the K/V area
    threadgroup float * so = (threadgroup float *) smem + sg * (8 * VHD);
    for (int d = 0; d < VHD / 8; d++) simdgroup_store(om[d], so + d * 8, VHD);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint tt = t0 + sg * 8 + r;
    if (tt < N) {
        const float il = 1.0f / l;
        for (int c = 0; c < VHD / 4; c++) {
            const uint d = part * (VHD / 4) + c;
            A[a.out_off + tt * VD + h * VHD + d] = so[r * VHD + d] * il;
        }
    }
}

// x[n][c] += ls[c] * (y[n][c] + b[c]) over n*VD elements; grid: ceil(n*VD/1024), 256 threads x 4
struct VResArgs { uint x_off, y_off, b_off, ls_off, n; };
kernel void k_v_resid(device const uchar * Wt [[buffer(0)]], device float * A [[buffer(2)]], constant VResArgs & a [[buffer(5)]],
                      uint g [[thread_position_in_grid]]) {
    if (g * 4 >= a.n * VD) return;
    const uint c = (g * 4) % VD;
    const float4 b = *(device const float4 *) ((device const float *) (Wt + a.b_off) + c), ls = *(device const float4 *) ((device const float *) (Wt + a.ls_off) + c);
    device float4 * x = (device float4 *) (A + a.x_off) + g;
    *x += ls * (*((device const float4 *) (A + a.y_off) + g) + b);
}

// y[n][c] = act(y[n][c] + b[c]) over n rows of C (b_off == ~0u: no bias; gelu: GELU(erf) or identity)
struct VBiasArgs { uint y_off, b_off, C, n, gelu; };
kernel void k_v_bias_act(device const uchar * Wt [[buffer(0)]], device float * A [[buffer(2)]], constant VBiasArgs & a [[buffer(5)]],
                         uint g [[thread_position_in_grid]]) {
    if (g * 4 >= a.n * a.C) return;
    const uint c = (g * 4) % a.C;
    float4 v = *((device float4 *) (A + a.y_off) + g);
    if (a.b_off != ~0u) v += *(device const float4 *) ((device const float *) (Wt + a.b_off) + c);
    if (a.gelu) v = float4(v_gelu(v.x), v_gelu(v.y), v_gelu(v.z), v_gelu(v.w));
    *((device float4 *) (A + a.y_off) + g) = v;
}

// 2x2 patch merge, CLS dropped: merged token (my, mx) (row-major) = patches [(2my,2mx), (2my,2mx+1), (2my+1,2mx), (2my+1,2mx+1)]
// x: [1 + gh*gw][VD] -> out: [gh/2 * gw/2][4 VD]; grid: ceil(M*4*VD/1024), 256 threads x 4
struct VMergeArgs { uint x_off, out_off, gw, gh; };
kernel void k_v_merge(device float * A [[buffer(2)]], constant VMergeArgs & a [[buffer(5)]], uint g [[thread_position_in_grid]]) {
    const uint mw = a.gw / 2, M = mw * (a.gh / 2);
    if (g * 4 >= M * 4 * VD) return;
    const uint e = g * 4, m = e / (4 * VD), j = (e / VD) % 4, c = e % VD;
    const uint my = m / mw, mx = m % mw, p = (2 * my + j / 2) * a.gw + 2 * mx + j % 2;
    *(device float4 *) (A + a.out_off + e) = *(device const float4 *) (A + a.x_off + (1 + p) * VD + c);
}
