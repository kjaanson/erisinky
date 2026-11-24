//! Vision encoder for Inkling 2 Mini: the "inkling2v" mmproj file (LM Studio's mmproj-Inkling-2-Mini-BF16.gguf).
//! Turns an image into rows of model embeddings (E wide) that `Engine::set_embeddings` feeds to the model in place of
//! token ids, as llama.cpp's libmtmd does (tools/mtmd/models/inkling2v.cpp). Runs on the GPU with the engine's
//! GEMMs and the kernels in vision.metal.

use crate::engine::{Engine, E};
use crate::gguf::*;
use crate::metal::*;
use objc2_metal::{MTLBuffer, MTLCommandBuffer};

pub const PATCH: usize = 20;
pub const MERGE: usize = 2;
/// images are padded to multiples of this; one embedding row per ALIGN x ALIGN pixels
pub const ALIGN: usize = PATCH * MERGE;
/// llama.cpp's limit on rows per image (larger images are scaled down)
pub const MAX_TOKENS: usize = 4096;
const VD: usize = 1024;
const VFF: usize = 4096;
const T_F32: u32 = 0;
const T_BF16: u32 = 30;

struct VLayer { ln1: (u64, u64), q: (u64, u64), k: (u64, u64), v: (u64, u64), o: (u64, u64), ls1: u64, ln2: (u64, u64), up: (u64, u64), down: (u64, u64), ls2: u64 }

pub struct Vision {
    g: Gguf,
    w: Buf,
    layers: Vec<VLayer>,
    patch: u64, pos: u64, cls: u64, cls_pos: u64, pre_ln: (u64, u64),
    mm1: u64, mm1_b: Option<u64>, mm2: u64, mm2_b: Option<u64>,
    eps: f32,
}

#[repr(C)] #[derive(Clone, Copy, Default)]
struct VPatchArgs { pw_off: u32, pos_off: u32, cls_off: u32, clspos_off: u32, pix_off: u32, out_off: u32, w: u32, h: u32, gw: u32, gh: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct VLnArgs { in_off: u32, out_off: u32, w_off: u32, b_off: u32, eps: f32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct VQkvArgs { q_off: u32, k_off: u32, v_off: u32, qb_off: u32, kb_off: u32, vb_off: u32, qh_off: u32, kh_off: u32, vh_off: u32, gw: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct VAttnArgs { qh_off: u32, kh_off: u32, vh_off: u32, out_off: u32, n: u32, scale: f32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct VResArgs { x_off: u32, y_off: u32, b_off: u32, ls_off: u32, n: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct VBiasArgs { y_off: u32, b_off: u32, c: u32, n: u32, gelu: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct VMergeArgs { x_off: u32, out_off: u32, gw: u32, gh: u32 }

/// Size (multiple of ALIGN) an image of w x h is scaled to so that it gives at most `max_tokens` rows, aspect ratio
/// kept (llama.cpp's calc_size_preserved_ratio); None if it fits as is (it is then only padded).
pub fn fit(w: usize, h: usize, max_tokens: usize) -> Option<(usize, usize)> {
    let max_px = (max_tokens * ALIGN * ALIGN) as f32;
    if (w.div_ceil(ALIGN) * h.div_ceil(ALIGN) * ALIGN * ALIGN) as f32 <= max_px { return None; }
    let beta = ((h * w) as f32 / max_px).sqrt();
    let fl = |x: f32| (((x / ALIGN as f32).floor() as usize) * ALIGN).max(ALIGN);
    Some((fl(w as f32 / beta), fl(h as f32 / beta)))
}

/// llama.cpp's preprocessing of RGB8 pixels (w x h, already `fit`): padded right and bottom to multiples of ALIGN with
/// -1 (in 0..255 units, as the reference does), then (x - 127.5) / 127.5. Returns ([H][W][3] floats, W, H).
pub fn preprocess(rgb: &[u8], w: usize, h: usize) -> (Vec<f32>, usize, usize) {
    assert_eq!(rgb.len(), w * h * 3);
    let (pw, ph) = (w.div_ceil(ALIGN) * ALIGN, h.div_ceil(ALIGN) * ALIGN);
    let pad = (-1.0f32 - 127.5) / 127.5;
    let mut out = vec![pad; pw * ph * 3];
    for y in 0..h {
        for i in 0..w * 3 { out[(y * pw) * 3 + i] = (rgb[(y * w) * 3 + i] as f32 - 127.5) / 127.5; }
    }
    (out, pw, ph)
}

impl Vision {
    pub fn load(eng: &Engine, path: &str) -> Vision {
        let t0 = std::time::Instant::now();
        let g = Gguf::open(path).expect("open mmproj gguf");
        let s = |k: &str| match g.kv.get(k) { Some(Value::S(s)) => s.clone(), _ => String::new() };
        assert_eq!(s("clip.vision.projector_type"), "inkling2v", "not an Inkling 2 vision projector: {path}");
        assert_eq!(g.u("clip.vision.embedding_length") as usize, VD);
        assert_eq!(g.u("clip.vision.patch_size") as usize, PATCH);
        assert_eq!(g.u("clip.vision.spatial_merge_size") as usize, MERGE);
        assert_eq!(g.u("clip.vision.attention.head_count"), 16);
        assert_eq!(g.u("clip.vision.feed_forward_length") as usize, VFF);
        assert_eq!(g.u("clip.vision.projection_dim") as usize, E, "projector output does not match the model");
        if let Some(Value::AF(m)) = g.kv.get("clip.vision.image_mean") { assert!(m.iter().all(|&x| (x - 0.5).abs() < 1e-6), "image_mean {m:?}"); }
        if let Some(Value::AF(m)) = g.kv.get("clip.vision.image_std") { assert!(m.iter().all(|&x| (x - 0.5).abs() < 1e-6), "image_std {m:?}"); }
        let n_layer = g.u("clip.vision.block_count") as usize;
        let eps = g.f("clip.vision.attention.layer_norm_epsilon") as f32;
        let t = |name: &str, ty: u32| { let t = g.tensor(name); assert_eq!(t.ty, ty, "{name}: type {}", t.ty); t.file_off };
        let f = |name: &str| t(name, T_F32);
        let b = |name: &str| t(name, T_BF16);
        let layers = (0..n_layer).map(|i| {
            let n = |x: &str| format!("v.blk.{i}.{x}");
            VLayer {
                ln1: (f(&n("ln1.weight")), f(&n("ln1.bias"))), ln2: (f(&n("ln2.weight")), f(&n("ln2.bias"))),
                q: (b(&n("attn_q.weight")), f(&n("attn_q.bias"))), k: (b(&n("attn_k.weight")), f(&n("attn_k.bias"))),
                v: (b(&n("attn_v.weight")), f(&n("attn_v.bias"))), o: (b(&n("attn_out.weight")), f(&n("attn_out.bias"))),
                up: (b(&n("ffn_up.weight")), f(&n("ffn_up.bias"))), down: (b(&n("ffn_down.weight")), f(&n("ffn_down.bias"))),
                ls1: f(&n("ls1.weight")), ls2: f(&n("ls2.weight")),
            }
        }).collect();
        assert_eq!(g.tensor("v.position_embd.weight").ne, vec![VD as u64, 1024]);
        assert!(g.opt("v.patch_embd.bias").is_none() && g.opt("v.post_ln.weight").is_none(), "unexpected tensors in {path}");
        let ob = |name: &str| g.opt(name).map(|_| f(name));
        let v = Vision {
            patch: f("v.patch_embd.weight"), pos: f("v.position_embd.weight"), cls: f("v.class_embd"), cls_pos: f("v.class_position_embd.weight"),
            pre_ln: (f("v.pre_ln.weight"), f("v.pre_ln.bias")),
            mm1: b("mm.1.weight"), mm1_b: ob("mm.1.bias"), mm2: b("mm.2.weight"), mm2_b: ob("mm.2.bias"),
            layers, eps, w: eng.gpu.buffer_nocopy(g.map, g.map_len), g,
        };
        assert!(v.g.map_len < u32::MAX as usize);
        eprintln!("[inkling] loaded vision encoder {} ({n_layer} layers, {:.0} MiB) in {:.2}s", path.rsplit('/').next().unwrap_or(path),
                  v.g.file_len as f64 / 1048576.0, t0.elapsed().as_secs_f64());
        v
    }

    /// Embedding rows (n_tokens x E, row-major over the merged patch grid) of an image preprocessed by `preprocess`
    /// ([h][w][3], w and h multiples of ALIGN).
    pub fn encode(&self, eng: &Engine, pix: &[f32], w: usize, h: usize) -> Vec<f32> {
        assert!(w % ALIGN == 0 && h % ALIGN == 0 && pix.len() == w * h * 3);
        let (gw, gh) = (w / PATCH, h / PATCH);
        let np = gw * gh;
        let n = np + 1;
        let m = np / (MERGE * MERGE);
        assert!(m <= MAX_TOKENS, "image too large: {m} rows (scale it with vision::fit)");
        // activation arena (floats): pixels | x (residual) | h (normed; later the merged patches) | big: q,k,v,attn (later
        // the FFN hidden and projector hidden) | t (GEMM outputs; at the end the result) | q,k,v as half
        let nd = n * VD;
        let pix_off = 0usize;
        let x = (pix.len()).div_ceil(64) * 64;
        let hh = x + nd;
        let big = hh + nd;
        let t = big + 4 * nd;
        let qh = t + nd;
        let total = qh + 3 * nd / 2 + 64;
        assert!(total < u32::MAX as usize);
        let act = eng.gpu.buffer(total * 4);
        unsafe { std::ptr::copy_nonoverlapping(pix.as_ptr(), (act.contents().as_ptr() as *mut f32).add(pix_off), pix.len()); }
        let cb = eng.gpu.cmd();
        let e = Enc::new(&cb);
        e.buf(&self.w, 0, 0); e.buf(&self.w, 0, 1); e.buf(&act, 0, 2);
        let go = |name: &str, args: &dyn Fn(&Enc), grid: (usize, usize, usize), tg: usize| {
            e.pso(&eng.gpu.pso(name)); args(&e); e.dispatch(grid, tg); e.barrier();
        };
        let u = |v: usize| v as u32;
        let o = |v: u64| v as u32;
        let ln = |i: usize, out: usize, (wo, bo): (u64, u64), rows: usize| {
            let a = VLnArgs { in_off: u(i), out_off: u(out), w_off: o(wo), b_off: o(bo), eps: self.eps };
            go("k_v_ln", &|e| e.bytes(&a, 5), (rows, 1, 1), 256);
        };
        let ew = |count: usize| (count.div_ceil(4).div_ceil(256), 1, 1);
        let bias_act = |y: usize, b: Option<u64>, c: usize, rows: usize, gelu: bool| {
            let a = VBiasArgs { y_off: u(y), b_off: b.map(o).unwrap_or(u32::MAX), c: u(c), n: u(rows), gelu: gelu as u32 };
            go("k_v_bias_act", &|e| e.bytes(&a, 5), ew(rows * c), 256);
        };
        let resid = |y: usize, b: u64, ls: u64| {
            let a = VResArgs { x_off: u(x), y_off: u(y), b_off: o(b), ls_off: o(ls), n: u(n) };
            go("k_v_resid", &|e| e.bytes(&a, 5), ew(nd), 256);
        };

        let pa = VPatchArgs { pw_off: o(self.patch), pos_off: o(self.pos), cls_off: o(self.cls), clspos_off: o(self.cls_pos), pix_off: u(pix_off),
                              out_off: u(x), w: u(w), h: u(h), gw: u(gw), gh: u(gh) };
        go("k_v_patch", &|e| e.bytes(&pa, 5), (np.div_ceil(6), VD / 256, 1), 256);
        ln(x, x, self.pre_ln, n);
        let (vd, vff) = (VD as u32, VFF as u32);
        for l in &self.layers {
            ln(x, hh, l.ln1, n);
            eng.gemm_ext(&e, &[(l.q.0, T_BF16, vd, vd, u(hh), u(big)), (l.k.0, T_BF16, vd, vd, u(hh), u(big + nd)), (l.v.0, T_BF16, vd, vd, u(hh), u(big + 2 * nd))], n);
            let qa = VQkvArgs { q_off: u(big), k_off: u(big + nd), v_off: u(big + 2 * nd), qb_off: o(l.q.1), kb_off: o(l.k.1), vb_off: o(l.v.1),
                                qh_off: u(qh), kh_off: u(qh + nd / 2), vh_off: u(qh + nd), gw: u(gw) };
            go("k_v_qkv", &|e| e.bytes(&qa, 5), (n, 1, 1), 256);
            let aa = VAttnArgs { qh_off: u(qh), kh_off: u(qh + nd / 2), vh_off: u(qh + nd), out_off: u(big + 3 * nd), n: u(n), scale: 1.0 / (64f32).sqrt() };
            go("k_v_attn", &|e| e.bytes(&aa, 5), (n.div_ceil(32), 16, 1), 128);
            eng.gemm_ext(&e, &[(l.o.0, T_BF16, vd, vd, u(big + 3 * nd), u(t))], n);
            resid(t, l.o.1, l.ls1);
            ln(x, hh, l.ln2, n);
            eng.gemm_ext(&e, &[(l.up.0, T_BF16, vff, vd, u(hh), u(big))], n);
            bias_act(big, Some(l.up.1), VFF, n, true);
            eng.gemm_ext(&e, &[(l.down.0, T_BF16, vd, vff, u(big), u(t))], n);
            resid(t, l.down.1, l.ls2);
        }
        let ma = VMergeArgs { x_off: u(x), out_off: u(hh), gw: u(gw), gh: u(gh) };
        go("k_v_merge", &|e| e.bytes(&ma, 5), ew(m * 4 * VD), 256);
        eng.gemm_ext(&e, &[(self.mm1, T_BF16, vff, vff, u(hh), u(big))], m);
        bias_act(big, self.mm1_b, VFF, m, true);
        eng.gemm_ext(&e, &[(self.mm2, T_BF16, E as u32, vff, u(big), u(t))], m);
        if self.mm2_b.is_some() { bias_act(t, self.mm2_b, E, m, false); }
        e.end();
        cb.commit();
        cb.waitUntilCompleted();
        if let Some(err) = cb.error() { panic!("vision encoder: GPU command buffer failed: {}", err.localizedDescription()); }
        unsafe { std::slice::from_raw_parts((act.contents().as_ptr() as *const f32).add(t), m * E).to_vec() }
    }

    /// `preprocess` + `encode` for RGB8 pixels (w x h, already `fit`)
    pub fn encode_rgb(&self, eng: &Engine, rgb: &[u8], w: usize, h: usize) -> Vec<f32> {
        let (pix, pw, ph) = preprocess(rgb, w, h);
        self.encode(eng, &pix, pw, ph)
    }
}
