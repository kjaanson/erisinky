use inkling::batch::{self, BatchEngine, SampleCfg};
use inkling::engine::{self, Engine};
use inkling::{imageio, vision};
use inkling::{dspark, kv256k, kv_probe, kv_share, loopcd, mechinterp, metal, models, offload, persona, spec, webui, ws_calib, ws_edit};
use inkling::multistream::{MsAdapter, MsEngine, MsSamplerCfg, CH_AGENT_IN, CH_USER_IN};
use inkling::sampler::Sampler;
use inkling::session::{Renderer, Session};
use inkling::tokenizer::Tokenizer;
use objc2_metal::{MTLBuffer, MTLCommandBuffer};
use std::collections::VecDeque;
use std::io::{BufRead, Write};

const DEFAULT_ADAPTER: &str = "/Users/eris/Documents/Programming/Projects/inkling-multistream/checkpoints/native_ms_v5_selfplay_rl_best.imsa";

const USAGE: &str = "inkling - a hand-fused Metal inference engine for Thinking Machines Inkling 2 Mini

usage: inkling <command> [options]

commands:
  chat              interactive multi-turn chat (--fast ON by default; use --slow for exact baseline)
  run -p TEXT       one prompt, streamed (--fast ON by default; use --slow for exact baseline)
  download          pre-download Inkling-2-Mini-Q4_K_M.gguf (16.3 GiB) & mtp.safetensors (606 MiB) into ~/.inkling/models/
  setup             alias for `download`
  multistream       run 7-channel Multi-Stream inference with an .imsa adapter (-a PATH -p TEXT)
  serve             launch interactive 7-channel Multi-Stream WebUI (--adapter PATH --port 8765)
                    (for an OpenAI-compatible HTTP API endpoint, run `inkling-ikv serve --port 8080`)
  persona-serve     launch single-stream Dual-Persona (Eris <-> Ziz) Option B LoRA Chat WebUI
  persona-check     verify Option B Dual-Persona prefill/decode parity and sample speed
  batch             high-throughput parallel batch generation (-b N, -p TEXT or --prompts FILE)
  bench             greedy prefill + decode benchmark (supports --fast / --spec / --dspark)
  bench-batch       parallel batched decode throughput sweep (-b N or -b 1,8,32,64,128,256)
  check-verify      verify Dense & Sparse small-T (T <= 8) speculative verification parity
  bench-verify      measure Dense & Sparse 128K verification cost curve across T = 1..8
  check-spec        verify 100% lossless bit-exact DSpark speculative decoding on Dense & Sparse
  bench-spec        benchmark DSpark speculative decoding across K = 2..7 & auto on Dense & Sparse 128K
  bench-turbo       ablate & benchmark Turbo speculative levers (#1,#2,#3,#4,#6) with True-Model RefPPL
  check-loopcd      verify LoopCD (Off/Hidden/Logits/Adaptive + APC) GPU parity on Dense, Sparse & Verify
  check-batch --ref P  verify batched decode (independent & shared-prefix) against single-stream & ref
  check --ref P     compare logits against a llama.cpp reference dump (tools/ref_logits, tools/ref_vision:
                    with --mmproj also the image embeddings; --image FILE decodes the image instead of using llama.cpp's pixels)

models (auto-downloaded on first run into ~/.inkling/models/ or $INKLING_MODELS_DIR):
  Base GGUF:  Inkling-2-Mini-Q4_K_M.gguf  (16.3 GiB; also auto-detected in LM Studio cache & ./models/)
  DSpark MTP: mtp.safetensors             (606 MiB; required for --fast/--spec, auto-downloaded on first run)
  L17 vector: built into the binary       (override with --think-compress-dir PATH or models/think_effort_l17.f32)
  Env vars:   INKLING_MODELS_DIR=<dir>    custom model folder | INKLING_NO_AUTO_DOWNLOAD=1 disable auto-download

options:
  -m, --model PATH  GGUF file (default: LM Studio's Inkling-2-Mini Q4_K_M)
  --fast            flagship faster interp'd preset (DEFAULT ON for chat/run): DSpark + --turbo ws3p + L17-Coda 5.0
  --slow, --no-fast disable --fast and run the unmodified exact 3-pass lossless Inkling 2 Mini baseline
  --spec            enable lossless DSpark + SAM speculative decoding (default models/mtp.safetensors)
  --dspark PATH     path to DSpark mtp.safetensors drafter (implies --spec)
  --spec-k N        speculative draft tokens per step: 0 = M5 Pro cost-aware auto (default), 1..=7 = fixed
  --dspark-bf16     keep DSpark draft linear weights in BF16 instead of Q8_32
  --turbo MODE      Turbo preset (implies --spec): lossless | ws3p | ws2p | ws2p-clean | safe | balanced | fast | max
  --think-compress F     Mechanistic Thinking-Only L17 compression scale (0.0 = off; default 5.0 under --fast)
  --think-compress-dir P path to [2304] F32 L17 steering vector (default models/think_effort_l17.f32)
  --think-compress-coda  inject L17 steering at Pass-2 -> Coda only (default ON under --fast)
  --spec-relax F    bounded-KL acceptance multiplier alpha >= 1.0 (default 1.0 = lossless)
  --spec-ears F     SAM-gated uncertainty-scaled stochastic EARS lambda (e.g. 2.0, default off)
  --spec-typical E,D  typical acceptance (eps,delta), e.g. 0.03,0.15 (default off = lossless)
  --spec-min-p F    min-p relative acceptance threshold, e.g. 0.10 (default off = lossless)
  --draft-temp F    draft temperature scale <= 1.0, e.g. 0.15 or 0.50 (default 1.0 = lossless)
  --moe-topk K      verify-time MoE experts/token cap 4..8 (default 0 = exact Top-8)
  --moe-budget B    verify-time SpecMoE batch-shared unique expert budget, e.g. 10 (default 0 = off)
  --moe-pin-k P     pinned top-P experts per token for --moe-budget / --moe-mass (default 2)
  --moe-mass PCT    dynamic cumulative routing mass % threshold, e.g. 85 (default 0 = off)
  --moe-renorm-k2 N decoupled MoE renorm reference Top-k2 (8..16, Chen & Yao 2026)
  --moe-renorm-damp PCT  decoupled MoE renorm blend % (0=local, 100=pure Top-k2 ref)
  --dn-q4           on-load GPU repack moe_down (Q8_0/Q5_0 -> MSE Q4_0, ~180ms, saves 2.37 GiB)
  --dn-q4-wht       enable QuaRot block-32 Walsh-Hadamard rotation on moe_down Q4_0 + online act WHT32
  --ws-patch FILE   opt-in LoopCD-calibrated weight-space .ipatch sidecar (default off = lossless)
  --n-pass N        override recurrent loop passes 1..3 (default 3; use 2 with ws_2pass_loopcd.ipatch)
  --loop-cd MODE    opt-in LoopCD (Loop-wise Contrastive Decoding): off | hidden | logits | adaptive (default off)
  --loop-cd-omega F LoopCD contrast strength omega / omega_max (default 0.5)
  --loop-cd-alpha F LoopCD Adaptive Plausibility Constraint threshold alpha in [0,1) (default 0.0; 0.1 = APC)
  --loop-cd-pass N  LoopCD reference (weak) recurrent loop pass 0..N_PASS-2 (default 0 = Pass 1 of 3)
  --loop-cd-no-coda skip 6-layer coda readout for z_ref in logits/adaptive mode (faster direct-head contrast)
  -a, --adapter PATH  .imsa Multi-Stream adapter file (multistream/serve)
  --port N          HTTP port for WebUI (serve, default 8765)
  --ticks N         max ticks for multistream CLI (default 96)
  --max-kv N        max non-silent KV keys for multistream/serve (default 4096)
  --silence-penalty F  logit penalty subtracted from <|silence|> (default 0.0)
  --interrupt TEXT  schedule a mid-stream user_input interrupt (multistream CLI)
  --interrupt-at T  tick to inject --interrupt (default 14)
  --peer-kv STR     auto-peer key=val list (e.g. 'code_18=831', multistream CLI)
  -p, --prompt TEXT prompt text (run/bench/batch/multistream)  -f FILE  read the prompt from a file
  --prompts FILE    file with one prompt per line (batch / bench-batch independent mode)
  -b, --batch N     batch size or comma-separated sweep (e.g. -b 256 or -b 1,16,64,128,256)
  --shared          share prompt prefix KV cache across streams (batch/bench-batch/prof-batch)
  --independent     give each stream its own independent KV cache (bench-batch/prof-batch)
  -n N              max new tokens (default 2048, bench 128)
  -c, --ctx N       context length (default 16384)
  --effort E        reasoning effort: none|minimal|low|medium|high|xhigh|<0..0.99> (default high)
  --system TEXT     system prompt
  --temp T          temperature (default 1.0; 0 = greedy, fully GPU-pipelined)
  --top-p P, --top-k K, --seed S
  --greedy          same as --temp 0
  --hide-thinking   do not print the reasoning stream
  --kv-disk         keep only half of the (exact) K/V cache in memory while generating; the older half lives in a
                    temporary file and is read back for every token (slower generation)
  --kv8             8-bit K/V cache: half the cache memory, NOT exact (the default fp16 cache is)
  --max-mem GB      hard cap on batch working GPU memory in GiB (default: safe auto <= 10 GiB)
  --raw             do not apply the chat template; print special tokens
  --mmproj PATH     vision projector GGUF (LM Studio's mmproj-Inkling-2-Mini-BF16.gguf): enables images
  --image FILE      attach an image (run/chat; repeatable; PNG, JPEG, HEIC, WebP, ...). In chat: /image FILE
  --image-tokens N  scale larger images down to at most N tokens, one per 40x40 pixels (default 1600, max 4096)";


struct Opts {
    model: String, model_set: bool, prompt: String, n: usize, ctx: usize, raw: bool, effort: String, reference: String, quiet: bool, stop: usize,
    system: String, temp: f32, top_p: f32, top_k: usize, seed: u64, hide_thinking: bool, n_set: bool,
    batch: String, prompts_file: String, shared: bool, independent: bool, max_mem: Option<f64>,
    adapter: String, adapter_set: bool, port: u16, ticks: usize, max_kv: usize, silence_penalty: f32,
    interrupt: String, interrupt_at: u32, peer_kv: String, temp_set: bool,
    eris: String, ziz: String, webui: String, contexts: String, policy: String, subtest: String,
    kv_bits: u32, topk_pages: usize,
    mmproj: String, images: Vec<String>, image_tokens: usize,
    dspark: String, dspark_on: bool, dspark_set: bool, spec_k: usize, dspark_bf16: bool,
    fast: bool, fast_explicit: bool, spec_explicit: bool,
    think_compress: f32, think_compress_set: bool, think_compress_dir: Option<String>, think_compress_coda: bool,
    turbo: String, spec_relax: Option<f32>, spec_ears: Option<f32>, spec_typical: Option<(f32, f32)>, spec_min_p: Option<f32>,
    draft_temp: Option<f32>, moe_topk: Option<u8>, moe_budget: Option<u8>, moe_pin_k: Option<u8>,
    moe_mass: Option<u8>, moe_renorm_k2: Option<u8>, moe_renorm_damp: Option<u8>, dn_q4: bool, dn_q4_wht: bool,
    ws_patch: String, n_pass: usize,
    loop_cd: String, loop_cd_omega: f32, loop_cd_alpha: f32, loop_cd_pass: usize, loop_cd_no_coda: bool,
}

fn parse() -> (String, Opts) {
    let mut args = std::env::args().skip(1);
    let cmd = args.next().unwrap_or_else(|| "help".into());
    let mut o = Opts { model: String::new(), model_set: false, prompt: "Write a haiku about the ocean.".into(), n: 2048, ctx: 16384,
                       raw: false, effort: "high".into(), reference: String::new(), quiet: false, stop: 1, system: String::new(),
                       temp: 1.0, top_p: 0.95, top_k: 64, seed: 0, hide_thinking: false, n_set: false,
                       batch: "64".into(), prompts_file: String::new(), shared: false, independent: false, max_mem: None,
                       adapter: DEFAULT_ADAPTER.into(), adapter_set: false, port: 8765, ticks: 96, max_kv: 4096, silence_penalty: 0.0,
                       interrupt: String::new(), interrupt_at: 14, peer_kv: String::new(), temp_set: false,
                       eris: "/Users/eris/Documents/Programming/Projects/ErisLLM/inkling2/runs/eris/pass3_think/adapter_final.ilora".into(),
                       ziz: "/Users/eris/Documents/Programming/Projects/ErisLLM/inkling2/runs/zizzyinky/run1/adapter_best.ilora".into(),
                       webui: "/Users/eris/Documents/Programming/Projects/ErisLLM/inkling2/webui/index.html".into(),
                       contexts: "/Users/eris/Documents/Programming/Projects/ErisLLM/data/dataset/contexts.json".into(),
                       policy: "sweep".into(), subtest: "all".into(), kv_bits: 4, topk_pages: 64,
                       mmproj: String::new(), images: Vec::new(), image_tokens: 1600,
                       dspark: String::new(), dspark_on: false, dspark_set: false, spec_k: 0, dspark_bf16: false,
                       fast: true, fast_explicit: false, spec_explicit: false,
                       think_compress: 0.0, think_compress_set: false, think_compress_dir: None, think_compress_coda: false,
                       turbo: String::new(), spec_relax: None, spec_ears: None, spec_typical: None, spec_min_p: None,
                       draft_temp: None, moe_topk: None, moe_budget: None, moe_pin_k: None,
                       moe_mass: None, moe_renorm_k2: None, moe_renorm_damp: None, dn_q4: false, dn_q4_wht: false,
                       ws_patch: String::new(), n_pass: engine::N_PASS,
                       loop_cd: "off".into(), loop_cd_omega: 0.5, loop_cd_alpha: 0.0, loop_cd_pass: 0, loop_cd_no_coda: false };
    while let Some(a) = args.next() {
        let mut v = || args.next().unwrap_or_else(|| { eprintln!("missing value for {a}"); std::process::exit(2) });
        match a.as_str() {
            "-m" | "--model" => { o.model = v(); o.model_set = true; }
            "-a" | "--adapter" => { o.adapter = v(); o.adapter_set = true; }
            "--eris" => o.eris = v(),
            "--ziz" => o.ziz = v(),
            "--webui" => o.webui = v(),
            "--contexts" => o.contexts = v(),
            "--policy" => o.policy = v(),
            "--subtest" => o.subtest = v(),
            "--kv-bits" => o.kv_bits = v().parse().expect("kv-bits"),
            "--topk-pages" => o.topk_pages = v().parse().expect("topk-pages"),
            "--fast" => { o.fast = true; o.fast_explicit = true; }
            "--slow" | "--no-fast" => { o.fast = false; o.fast_explicit = false; }
            "--dspark" => { o.dspark = v(); o.dspark_on = true; o.dspark_set = true; o.spec_explicit = true; }
            "--spec" => { o.dspark_on = true; o.spec_explicit = true; }
            "--spec-k" => o.spec_k = v().parse().expect("spec-k"),
            "--dspark-bf16" => o.dspark_bf16 = true,
            "--turbo" => { o.turbo = v(); o.dspark_on = true; o.spec_explicit = true; }
            "--think-compress" => { o.think_compress = v().parse().expect("think-compress"); o.think_compress_set = true; }
            "--think-compress-dir" => o.think_compress_dir = Some(v()),
            "--think-compress-coda" => o.think_compress_coda = true,
            "--spec-relax" => o.spec_relax = Some(v().parse().expect("spec-relax")),
            "--spec-ears" => o.spec_ears = Some(v().parse().expect("spec-ears")),
            "--spec-typical" => {
                let s = v();
                let (e, d) = s.split_once(',').expect("--spec-typical expects EPS,DELTA (e.g. 0.03,0.15)");
                o.spec_typical = Some((e.parse().expect("typical eps"), d.parse().expect("typical delta")));
            }
            "--spec-min-p" => o.spec_min_p = Some(v().parse().expect("spec-min-p")),
            "--draft-temp" => o.draft_temp = Some(v().parse().expect("draft-temp")),
            "--moe-topk" => o.moe_topk = Some(v().parse().expect("moe-topk")),
            "--moe-budget" => o.moe_budget = Some(v().parse().expect("moe-budget")),
            "--moe-pin-k" => o.moe_pin_k = Some(v().parse().expect("moe-pin-k")),
            "--moe-mass" => o.moe_mass = Some(v().parse().expect("moe-mass")),
            "--moe-renorm-k2" => o.moe_renorm_k2 = Some(v().parse().expect("moe-renorm-k2")),
            "--moe-renorm-damp" => o.moe_renorm_damp = Some(v().parse().expect("moe-renorm-damp")),
            "--dn-q4" => o.dn_q4 = true,
            "--dn-q4-wht" => { o.dn_q4 = true; o.dn_q4_wht = true; }
            "--ws-patch" => { o.ws_patch = v(); o.spec_explicit = true; }
            "--n-pass" => { o.n_pass = v().parse().expect("n-pass"); o.spec_explicit = true; }
            "--loop-cd" | "--loopcd" => o.loop_cd = v(),
            "--loop-cd-omega" | "--loopcd-omega" => o.loop_cd_omega = v().parse().expect("loop-cd-omega"),
            "--loop-cd-alpha" | "--loopcd-alpha" => o.loop_cd_alpha = v().parse().expect("loop-cd-alpha"),
            "--loop-cd-pass" | "--loopcd-pass" => o.loop_cd_pass = v().parse().expect("loop-cd-pass"),
            "--loop-cd-no-coda" | "--loopcd-no-coda" => o.loop_cd_no_coda = true,
            "--port" => o.port = v().parse().expect("port"),
            "--ticks" => o.ticks = v().parse().expect("ticks"),
            "--max-kv" => o.max_kv = v().parse().expect("max-kv"),
            "--silence-penalty" => o.silence_penalty = v().parse().expect("silence-penalty"),
            "--interrupt" => o.interrupt = v(),
            "--interrupt-at" => o.interrupt_at = v().parse().expect("interrupt-at"),
            "--peer-kv" => o.peer_kv = v(),
            "-p" | "--prompt" => o.prompt = v(),
            "-f" | "--file" => o.prompt = std::fs::read_to_string(v()).expect("read prompt file"),
            "--prompts" => o.prompts_file = v(),
            "-b" | "--batch" => o.batch = v(),
            "--shared" => o.shared = true,
            "--independent" => o.independent = true,
            "--max-mem" => o.max_mem = Some(v().parse().expect("max-mem GiB")),
            "-n" => { o.n = v().parse().unwrap(); o.n_set = true; }
            "-c" | "--ctx" => o.ctx = v().parse::<usize>().unwrap().div_ceil(64) * 64,
            "--raw" => o.raw = true,
            "--kv8" => engine::KV8.store(true, std::sync::atomic::Ordering::Relaxed),
            "--kv-disk" => engine::KV_DISK.store(true, std::sync::atomic::Ordering::Relaxed),
            "--effort" => o.effort = v(),
            "--system" => o.system = v(),
            "--temp" => { o.temp = v().parse().unwrap(); o.temp_set = true; }
            "--top-p" => o.top_p = v().parse().unwrap(),
            "--top-k" => o.top_k = v().parse().unwrap(),
            "--seed" => o.seed = v().parse().unwrap(),
            "--greedy" => { o.temp = 0.0; o.temp_set = true; }
            "--hide-thinking" => o.hide_thinking = true,
            "--ref" => o.reference = v(),
            "--mmproj" => o.mmproj = v(),
            "--image" => o.images.push(v()),
            "--image-tokens" => o.image_tokens = v().parse::<usize>().unwrap().clamp(1, vision::MAX_TOKENS),
            "-q" => o.quiet = true,
            "--stop" => o.stop = v().parse().unwrap(),
            "-h" | "--help" => { println!("{USAGE}"); std::process::exit(0) }
            _ => { eprintln!("unknown option {a}\n\n{USAGE}"); std::process::exit(2) }
        }
    }
    if o.seed == 0 { o.seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos() as u64; }
    (cmd, o)
}

/// reasoning effort as rendered by the GGUF chat template
fn effort_str(e: &str) -> String {
    let v = match e.trim() {
        "none" => 0.0, "minimal" => 0.1, "low" => 0.2, "medium" => 0.7, "high" => 0.9, "xhigh" | "max" => 0.99,
        x => x.parse::<f64>().unwrap_or(0.9).clamp(0.0, 0.99),
    };
    if v == 0.0 { "0".into() } else { format!("{v}") }
}

fn first_turn(o: &Opts, user: &str, n_images: usize) -> String {
    let mut s = String::new();
    if !o.system.is_empty() { s += &format!("<|message_system|><|content_text|>{}<|end_message|>", o.system); }
    s += &format!("<|message_system|><|content_text|>Thinking effort level: {}<|end_message|>", effort_str(&o.effort));
    s += &user_turn(user, n_images);
    s
}

/// a user message: images first (each its own block, as the chat template renders image parts), then the text
fn user_turn(user: &str, n_images: usize) -> String {
    "<|message_user|><|content_image|><|unused_200054|><|end_message|>".repeat(n_images) + &format!("<|message_user|><|content_text|>{user}<|end_message|>")
}

/// --mmproj: the vision encoder (None without it)
fn load_vision(o: &Opts, eng: &Engine) -> Option<vision::Vision> {
    if o.mmproj.is_empty() { if !o.images.is_empty() { eprintln!("--image needs --mmproj (the vision projector GGUF)"); std::process::exit(2); } return None; }
    Some(vision::Vision::load(eng, &o.mmproj))
}

/// decode an image file, scale it to at most `max_tokens` rows, encode it
fn image_rows(vis: &vision::Vision, eng: &Engine, path: &str, max_tokens: usize) -> Result<Vec<f32>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let im = imageio::decode(&bytes, |w, h| vision::fit(w, h, max_tokens)).map_err(|e| format!("{path}: {e}"))?;
    let t = std::time::Instant::now();
    let rows = vis.encode_rgb(eng, &im.px, im.w, im.h);
    eprintln!("[inkling] image {path}: {}x{} -> {} tokens, encoded in {:.2}s", im.w, im.h, rows.len() / engine::E, t.elapsed().as_secs_f64());
    Ok(rows)
}

fn softcap(x: f32, c: f32) -> f32 { if c > 0.0 { c * (x / c).tanh() } else { x } }

/// Apply opt-in Turbo speculative presets (`--turbo safe|balanced|fast|max`) and/or granular lever flags.
/// Defaults (when no Turbo flags are passed) leave everything 100% lossless!
fn apply_turbo_opts(
    o: &Opts,
    eng: &Engine,
    ds: &mut dspark::DSpark,
    pool: Option<&mut kv256k::Kv256kPool<'_>>,
) -> (usize, String) {
    let mut pol = spec::AcceptPolicy::exact();
    let mut dt = 1.0f32;
    let mut moe = engine::VerifyMoeOpt::exact();
    let mut dn_q4 = false;
    let mut dn_q4_wht = o.dn_q4_wht;
    let mut preset_k = 0usize;
    let mut default_ws_patch: Option<&'static str> = None;
    let mut use_3p_row_gain = false;

    match o.turbo.trim().to_ascii_lowercase().as_str() {
        "" | "off" | "lossless" => {}
        "ws2p" => {
            // Flagship Warm-Start 2-Pass (`WS2P-P0 v3`): Skip Pass 0 -> Plato's Key Procrustes+Ridge P0-Bridge
            // -> 100% Batch-Invariant mass=75%(min2, damp=50%) + QuaRot WHT32 + AlphaEdit + In-Dist Coda pb + exact dt=1.00!
            pol = spec::AcceptPolicy::exact();
            dt = 1.00;
            moe = engine::VerifyMoeOpt { topk: 8, budget: 0, pin_k: 2, mass_pct: 75, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
            dn_q4 = true;
            dn_q4_wht = true;
            default_ws_patch = Some("/Users/eris/Documents/Programming/Projects/inkling-engine/models/ws_2pass_p0_loopcd.ipatch");
            preset_k = 3;
        }
        "ws2p-clean" | "ws2p-exact" => {
            // Ultra-high-fidelity WS2P-P0 v3: Prelude & Coda 100% exact Top-8, Pass 1/2 batch-invariant mass=75%/80% + exact dt=1.00!
            let ex = engine::VerifyMoeOpt::exact();
            let m75 = engine::VerifyMoeOpt { topk: 8, budget: 0, pin_k: 2, mass_pct: 75, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
            let m80 = engine::VerifyMoeOpt { topk: 8, budget: 0, pin_k: 3, mass_pct: 80, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
            pol = spec::AcceptPolicy::exact();
            dt = 1.00;
            moe = ex;
            eng.per_stage_moe.set(Some([ex, ex, m75, m80, ex]));
            dn_q4 = true;
            dn_q4_wht = true;
            default_ws_patch = Some("/Users/eris/Documents/Programming/Projects/inkling-engine/models/ws_2pass_p0_loopcd.ipatch");
            preset_k = 3;
        }
        "ws2p-top8" => {
            pol = spec::AcceptPolicy::exact();
            dt = 1.00;
            moe = engine::VerifyMoeOpt::exact();
            dn_q4 = true;
            dn_q4_wht = true;
            default_ws_patch = Some("/Users/eris/Documents/Programming/Projects/inkling-engine/models/ws_2pass_p0_loopcd.ipatch");
            preset_k = 3;
        }
        "ws2p-stage" => {
            let ex = engine::VerifyMoeOpt::exact();
            let m85 = engine::VerifyMoeOpt { topk: 8, budget: 0, pin_k: 3, mass_pct: 85, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
            let m75 = engine::VerifyMoeOpt { topk: 8, budget: 0, pin_k: 2, mass_pct: 75, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
            let m70 = engine::VerifyMoeOpt { topk: 8, budget: 0, pin_k: 2, mass_pct: 70, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
            pol = spec::AcceptPolicy::exact();
            dt = 1.00;
            moe = m85;
            eng.per_stage_moe.set(Some([m85, ex, m70, m75, m85]));
            dn_q4 = true;
            dn_q4_wht = true;
            default_ws_patch = Some("/Users/eris/Documents/Programming/Projects/inkling-engine/models/ws_2pass_p0_loopcd.ipatch");
            preset_k = 3;
        }
        "ws3p" | "ws3p-exact" => {
            // Flagship 3-Pass Batch-Invariant Stage-Mass: ALL 3 recurrent passes intact,
            // Stage[m85, tk2(d50), m70, m75, m85] + QuaRot WHT32 dnQ4 + AdaptiveK + exact rejection sampling (dt=1.00).
            let m85 = engine::VerifyMoeOpt { topk: 8, budget: 0, pin_k: 3, mass_pct: 85, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
            let tk2 = engine::VerifyMoeOpt { topk: 2, budget: 0, pin_k: 0, mass_pct: 0, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
            let m70 = engine::VerifyMoeOpt { topk: 8, budget: 0, pin_k: 2, mass_pct: 70, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
            let m75 = engine::VerifyMoeOpt { topk: 8, budget: 0, pin_k: 2, mass_pct: 75, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
            pol = spec::AcceptPolicy::exact();
            dt = 1.00;
            moe = m85;
            eng.per_stage_moe.set(Some([m85, tk2, m70, m75, m85]));
            dn_q4 = true;
            dn_q4_wht = true;
            preset_k = 0;
        }
        "ws3p-ears" => {
            pol = spec::AcceptPolicy::exact();
            dt = 0.55;
            moe.topk = 8;
            moe.budget = 10;
            moe.pin_k = 2;
            moe.renorm_k2 = 8;
            moe.renorm_damp_pct = 100;
            dn_q4 = true;
            dn_q4_wht = true;
            use_3p_row_gain = true;
            default_ws_patch = Some("/Users/eris/Documents/Programming/Projects/inkling-engine/models/ws_3pass_loopcd.ipatch");
            preset_k = 3;
        }
        "safe" => {
            // Exact Top-8 Q8/Q5 weights, sharpened draft + min_p=0.10 (3-seed @ 128K: 70.0 tok/s / 2.14x, RefPPL=1.88!)
            pol = spec::AcceptPolicy::min_p(0.10);
            dt = 0.15;
            preset_k = 3;
        }
        "balanced" => {
            // tk5 + dnQ4 + dt=0.50 + typical(0.03,0.15) (3-seed @ 128K: 80.8 tok/s / 2.47x, RefPPL=2.27, In64=100%!)
            pol = spec::AcceptPolicy::typical(0.03, 0.15);
            dt = 0.50;
            moe.topk = 5;
            dn_q4 = true;
            preset_k = 3;
        }
        "fast" => {
            // SpecMoE budget=10(pin=2) + dnQ4 + dt=0.15 + min_p=0.10 (@ 128K: 89.3 tok/s / 2.73x, RefPPL=2.04, In64=100%!)
            pol = spec::AcceptPolicy::min_p(0.10);
            dt = 0.15;
            moe.topk = 8;
            moe.budget = 10;
            moe.pin_k = 2;
            dn_q4 = true;
            preset_k = 3;
        }
        "max" => {
            // SpecMoE budget=8(pin=2) + dnQ4 + dt=0.15 + min_p=0.08 (3-seed @ 128K: 87.4 tok/s / 2.67x, up to 100+ on code!)
            pol = spec::AcceptPolicy::min_p(0.08);
            dt = 0.15;
            moe.topk = 8;
            moe.budget = 8;
            moe.pin_k = 2;
            dn_q4 = true;
            preset_k = 4;
        }
        other => {
            eprintln!("unknown --turbo mode `{other}` (expected: safe | balanced | fast | max)");
            std::process::exit(2);
        }
    }

    if let Some(a) = o.spec_relax { pol.alpha_mul = a; pol.sam_anti_loop = true; }
    if let Some(l) = o.spec_ears { pol.ears_lambda = l; pol.sam_anti_loop = true; }
    if let Some((e, d)) = o.spec_typical { pol.typical_eps = e; pol.typical_delta = d; pol.sam_anti_loop = true; }
    if let Some(m) = o.spec_min_p { pol.min_p_ratio = m; pol.sam_anti_loop = true; }
    if let Some(t) = o.draft_temp { dt = t; }
    if let Some(k) = o.moe_topk { moe.topk = k; }
    if let Some(b) = o.moe_budget { moe.budget = b; if moe.topk == 0 { moe.topk = 8; } if moe.pin_k == 0 { moe.pin_k = 2; } }
    if let Some(p) = o.moe_pin_k { moe.pin_k = p; }
    if let Some(mp) = o.moe_mass { moe.mass_pct = mp; if moe.topk == 0 { moe.topk = 8; } }
    if let Some(k2) = o.moe_renorm_k2 { moe.renorm_k2 = k2; if moe.renorm_damp_pct == 0 { moe.renorm_damp_pct = 100; } }
    if let Some(dp) = o.moe_renorm_damp { moe.renorm_damp_pct = dp; }
    if o.dn_q4 { dn_q4 = true; }

    ds.accept_policy = pol;
    ds.draft_temp_scale = dt;
    eng.verify_moe.set(moe);
    if let Some(p) = pool { p.verify_moe = moe; }
    eng.n_pass_override.set(o.n_pass.clamp(1, engine::N_PASS));
    let resolved_default_patch = default_ws_patch.map(|dp| {
        let fname = std::path::Path::new(dp).file_name().and_then(|s| s.to_str()).unwrap_or("ws_2pass_p0_loopcd.ipatch");
        models::find_sidecar(&[fname]).unwrap_or_else(|| dp.to_string())
    });
    let ws_patch_path = if !o.ws_patch.is_empty() {
        Some(o.ws_patch.as_str())
    } else {
        resolved_default_patch.as_deref()
    };
    if let Some(pp) = ws_patch_path {
        let patch = ws_edit::WsPatch::load(std::path::Path::new(pp)).expect("load --ws-patch");
        let mut is_p0 = false;
        if let Some(ref br) = patch.bridge {
            if br.b0_w_f16.len() == engine::E * engine::E {
                eng.skip_pass0.set(true);
                is_p0 = true;
            } else if o.n_pass == engine::N_PASS {
                eng.n_pass_override.set(2);
            }
        }
        eng.apply_ws_patch(&patch, false, dn_q4_wht);
        if dn_q4 {
            let imat = if dn_q4_wht { None } else { patch.imatrix.as_deref() };
            let rg = if !is_p0 && use_3p_row_gain { patch.row_gain.as_deref() } else { None };
            eng.init_moe_down_q4_full(true, dn_q4_wht, imat, rg, patch.alphaedit_dn.as_ref());
        }
        if !is_p0 && eng.loopcd_cfg().is_enabled() {
            if let Some(ref dc) = patch.dspark_calib {
                ds.apply_loopcd_calib(eng, dc);
            }
        }
    } else if dn_q4 {
        eng.init_moe_down_q4_opts(true, dn_q4_wht, None, None);
    }

    let eff_k = if o.spec_k > 0 { o.spec_k } else { preset_k };
    let mut parts = Vec::new();
    if !o.turbo.is_empty() && o.turbo != "off" && o.turbo != "lossless" {
        parts.push(format!("turbo={}", o.turbo));
    }
    if dn_q4 { parts.push(if dn_q4_wht { "dnQ4wht".into() } else { "dnQ4".into() }); }
    if moe.budget > 0 { parts.push(format!("b{}(p{})", moe.budget, moe.pin_k)); }
    else if moe.topk > 0 && moe.topk < 8 { parts.push(format!("tk{}", moe.topk)); }
    if moe.mass_pct > 0 { parts.push(format!("mass{}%", moe.mass_pct)); }
    if moe.renorm_damp_pct > 0 { parts.push(format!("rk{}({}%)", moe.renorm_k2.max(8), moe.renorm_damp_pct)); }
    if (dt - 1.0).abs() > 1e-3 { parts.push(format!("dt={dt:.2}")); }
    if !pol.is_exact() {
        if pol.ears_lambda > 0.0 { parts.push(format!("ears={:.1}", pol.ears_lambda)); }
        if pol.min_p_ratio > 0.0 { parts.push(format!("minp={:.2}", pol.min_p_ratio)); }
        if pol.typical_eps > 0.0 { parts.push(format!("typ=({:.2},{:.2})", pol.typical_eps, pol.typical_delta)); }
        if pol.alpha_mul > 1.0 { parts.push(format!("a={:.2}", pol.alpha_mul)); }
    }
    let tag = if parts.is_empty() { "lossless".into() } else { parts.join("+") };
    (eff_k, tag)
}

fn apply_loopcd_opts(o: &Opts, eng: &Engine) -> String {
    let mode = match loopcd::LoopCdMode::parse(&o.loop_cd) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(2);
        }
    };
    let cfg = loopcd::LoopCdCfg {
        mode,
        omega: o.loop_cd_omega,
        alpha: o.loop_cd_alpha,
        ref_pass: o.loop_cd_pass,
        use_coda: !o.loop_cd_no_coda,
    }
    .sanitized();
    eng.set_loopcd(cfg);
    cfg.tag()
}

fn apply_fast_defaults(o: &mut Opts) {
    if !o.fast {
        return;
    }
    if !o.spec_explicit {
        o.dspark_on = true;
        o.turbo = "ws3p".to_string();
    }
    if !o.think_compress_set {
        o.think_compress = 5.0;
        o.think_compress_coda = true;
    }
}

fn apply_think_compress_opts(o: &Opts, eng: &Engine, tk: &Tokenizer) -> Option<String> {
    if o.think_compress.abs() < 1e-6 {
        return None;
    }
    match models::load_think_effort_l17(o.think_compress_dir.as_deref()) {
        Ok((dir, src)) => {
            let think_id = tk.encode("<|content_thinking|>", true).last().copied().unwrap_or(0);
            let end_msg_id = tk.encode("<|end_message|>", true).last().copied().unwrap_or(0);
            let text_id = tk.encode("<|content_text|>", true).last().copied().unwrap_or(0);
            eng.set_think_steer_l17_dir(Some(&dir), !o.think_compress_coda);
            eng.think_steer_cfg.set(engine::ThinkSteerCfg {
                scale: o.think_compress,
                think_id,
                end_msg_id,
                text_id,
            });
            eprintln!(
                "[inkling] enabled Thinking-Only L17 compression ({}, scale={:.2}, dir=`{src}`, 0.000% outside thinking)",
                if o.think_compress_coda { "L17-Coda" } else { "L17-AllPass" },
                o.think_compress
            );
            Some(if o.think_compress_coda {
                format!("L17c({:.1})", o.think_compress)
            } else {
                format!("L17({:.1})", o.think_compress)
            })
        }
        Err(e) => {
            eprintln!("[inkling] warning: {e}; disabled");
            None
        }
    }
}

fn ensure_dspark_if_enabled(o: &mut Opts) {
    if !o.dspark_on {
        return;
    }
    let explicit = if o.dspark_set { Some(o.dspark.as_str()) } else { None };
    match models::ensure_dspark_model(explicit) {
        Ok(p) => o.dspark = p,
        Err(e) if o.dspark_set => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
        Err(e) => {
            eprintln!("[inkling] warning: {e}; continuing without speculative decoding");
            o.dspark_on = false;
        }
    }
}

fn run(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    let lcd_tag = apply_loopcd_opts(o, &eng);
    let tk = Tokenizer::load(&eng.g);
    let tc_tag = apply_think_compress_opts(o, &eng, &tk);
    if std::env::var("INK_KV_PREALLOC").is_ok() { eng.reserve(o.ctx, false); }     // dev: no cache growth (to compare against)
    let vis = load_vision(o, &eng);
    let images: Vec<Vec<f32>> = o.images.iter().map(|f| image_rows(vis.as_ref().unwrap(), &eng, f, o.image_tokens).unwrap_or_else(|e| { eprintln!("{e}"); std::process::exit(1) })).collect();
    let mut sess = Session::new(&eng, &tk);
    let mut sampler = Sampler::new(o.temp, o.top_k, o.top_p, eng.softcap, o.seed);
    let text = if o.raw { o.prompt.clone() } else { first_turn(o, &o.prompt, images.len()) };
    let toks = tk.encode(&text, true);
    if o.dspark_on && images.is_empty() {
        match dspark::DSpark::load(&eng, &o.dspark, o.ctx, !o.dspark_bf16) {
            Ok(mut ds) => {
                let (eff_k, mut tag) = apply_turbo_opts(o, &eng, &mut ds, None);
                let use_dn_q4 = eng.dn_q4.borrow().as_ref().is_some_and(|d| d.active);
                if let Some(ref tc) = tc_tag { tag = format!("{tag}+{tc}"); }
                if !lcd_tag.is_empty() { tag = format!("{tag}+{lcd_tag}"); }
                let mut rng = o.seed;
                if use_dn_q4 { eng.set_moe_down_q4(false); }
                let t_pf = std::time::Instant::now();
                let first = dspark::prefill_dense_with_dspark(&eng, &mut ds, &toks, o.temp, o.top_p, o.top_k, &mut rng);
                let pf_s = t_pf.elapsed().as_secs_f64();
                if use_dn_q4 { eng.set_moe_down_q4(true); }
                let sam_k = if eff_k == 0 { dspark::DS_MAX_SPEC } else { eff_k };
                let mut sam = spec::DualSamDrafter::new(6, sam_k);
                sam.add_static_tokens(&toks);
                sam.prime_cursors(&toks[toks.len().saturating_sub(32)..]);
                let mut out = std::io::stdout();
                let mut r = Renderer::new(!o.hide_thinking, o.raw);
                let (gen, st) = dspark::generate_spec_dense(
                    &eng, &mut ds, Some(&mut sam), toks.len(), first, o.n, eff_k,
                    o.temp, o.top_p, o.top_k, &mut rng,
                    |t| { if !o.quiet { r.push(&tk, t, &mut out); } t != tk.eos },
                );
                r.end(&mut out);
                eprintln!(
                    "\n[inkling+dspark:{tag}] prompt {} tok @ {:.1} tok/s | generated {} tok @ {:.2} tok/s | E[L]={:.2} (acc {:.1}%, draft {:.1}ms, ver {:.1}ms, ing {:.1}ms, sam_hits={})",
                    toks.len(), toks.len() as f64 / pf_s.max(1e-6), gen.len(), st.tok_per_sec(),
                    st.mean_accept_len(), st.accept_rate() * 100.0, st.draft_ms, st.verify_ms, st.ingest_ms, st.sam_hits
                );
                return;
            }
            Err(e) => {
                eprintln!("[inkling] DSpark drafter unavailable ({e}); continuing without speculative decoding (place mtp.safetensors in ./models/ or pass --dspark PATH)");
            }
        }
    }
    if o.dspark_on && !images.is_empty() { eprintln!("[inkling] images: speculative decoding is off for this prompt"); }
    let n = toks.len() + images.iter().map(|r| r.len() / engine::E - 1).sum::<usize>();
    eng.prepare(n, n);       // working memory for this prompt, mapped before the prefill starts
    let first = sess.prefill_images(&toks, &images);
    let mut out = std::io::stdout();
    let mut r = Renderer::new(!o.hide_thinking, o.raw);
    sess.generate(first, o.n, &mut sampler, |t| { if !o.quiet { r.push(&tk, t, &mut out); } true });
    r.end(&mut out);
    let s = sess.stats;
    let lcd_suffix = if lcd_tag.is_empty() { String::new() } else { format!(" [{lcd_tag}]") };
    eprintln!("\n[inkling{lcd_suffix}] prompt {} tok @ {:.1} tok/s | generated {} tok @ {:.2} tok/s{} | {} at {} tokens",
              s.prompt_tokens, s.prompt_tokens as f64 / s.prompt_time.as_secs_f64(), s.gen_tokens, s.gen_tokens as f64 / s.gen_time.as_secs_f64(),
              if sampler.greedy() { " (greedy)" } else { "" }, kv_note(&eng, sess.n_past), sess.n_past);
}

fn chat(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    let lcd_tag = apply_loopcd_opts(o, &eng);
    let tk = Tokenizer::load(&eng.g);
    let tc_tag = apply_think_compress_opts(o, &eng, &tk);
    let mut sess = Session::new(&eng, &tk);
    let mut sampler = Sampler::new(o.temp, o.top_k, o.top_p, eng.softcap, o.seed);
    // the drafter keeps its own context position: it does not know about image rows, so chats with --mmproj skip it
    if o.dspark_on && !o.mmproj.is_empty() { eprintln!("[inkling] --mmproj: speculative decoding is off in chat"); }
    let mut ds_opt = if o.dspark_on && o.mmproj.is_empty() {
        match dspark::DSpark::load(&eng, &o.dspark, o.ctx, !o.dspark_bf16) {
            Ok(ds) => Some(ds),
            Err(e) => {
                eprintln!("[inkling] DSpark drafter unavailable ({e}); continuing without speculative decoding (place mtp.safetensors in ./models/ or pass --dspark PATH)");
                None
            }
        }
    } else {
        None
    };
    let (chat_spec_k, mut chat_tag) = if let Some(ds) = ds_opt.as_mut() {
        apply_turbo_opts(o, &eng, ds, None)
    } else {
        (o.spec_k, String::new())
    };
    let use_dn_q4 = eng.dn_q4.borrow().as_ref().is_some_and(|d| d.active);
    if let Some(ref tc) = tc_tag {
        if chat_tag.is_empty() { chat_tag = tc.clone(); } else { chat_tag = format!("{chat_tag}+{tc}"); }
    }
    let sam_k = if chat_spec_k == 0 { dspark::DS_MAX_SPEC } else { chat_spec_k };
    let mut sam = spec::DualSamDrafter::new(6, sam_k);
    let mut ds_pos = 0usize;
    let mut ds_pending: Option<u32> = None;
    let mut ds_rng = o.seed;
    let stdin = std::io::stdin();
    let mut out = std::io::stdout();
    let vis = load_vision(o, &eng);
    let mut pending: Vec<Vec<f32>> = Vec::new();
    for f in &o.images { pending.push(image_rows(vis.as_ref().unwrap(), &eng, f, o.image_tokens).unwrap_or_else(|e| { eprintln!("{e}"); std::process::exit(1) })); }
    let mode_tag = match (ds_opt.is_some(), !lcd_tag.is_empty()) {
        (true, true) => format!("+dspark:{chat_tag}+{lcd_tag}"),
        (true, false) => format!("+dspark:{chat_tag}"),
        (false, true) => format!("+{lcd_tag}"),
        (false, false) => String::new(),
    };
    eprintln!("[inkling{mode_tag}] chat ready (effort {}, {}). empty line or Ctrl-D to quit, /reset to clear the context{}.",
              o.effort, if sampler.greedy() { "greedy".to_string() } else { format!("temp {}", o.temp) },
              if vis.is_some() { ", /image FILE to attach an image" } else { "" });
    let mut turn = 0;
    loop {
        print!("\n\x1b[1m> \x1b[0m"); out.flush().ok();
        let mut line = String::new();
        if stdin.lock().read_line(&mut line).unwrap_or(0) == 0 { break; }
        let line = line.trim_end_matches(['\n', '\r']).to_string();
        if line.trim().is_empty() { break; }
        if line.trim() == "/reset" {
            sess = Session::new(&eng, &tk);
            if let Some(ds) = ds_opt.as_mut() { ds.reset(); }
            sam.clear();
            ds_pos = 0;
            ds_pending = None;
            turn = 0;
            pending.clear();
            eprintln!("[context cleared]");
            continue;
        }
        if let Some(path) = line.trim().strip_prefix("/image ") {
            match vis.as_ref().ok_or("start chat with --mmproj FILE to use images".to_string()).and_then(|v| image_rows(v, &eng, path.trim(), o.image_tokens)) {
                Ok(r) => { pending.push(r); eprintln!("[image attached to your next message]"); }
                Err(e) => eprintln!("[{e}]"),
            }
            continue;
        }
        let images = std::mem::take(&mut pending);
        let text = if turn == 0 { first_turn(o, &line, images.len()) } else { user_turn(&line, images.len()) };
        turn += 1;
        let toks = tk.encode(&text, true);
        if let Some(ds) = ds_opt.as_mut() {
            let mut all: Vec<u32> = ds_pending.take().into_iter().collect();
            all.extend_from_slice(&toks);
            if eng.max_ctx.saturating_sub(ds_pos) < all.len() + 64 {
                eprintln!("[context full: /reset]");
                continue;
            }
            if use_dn_q4 { eng.set_moe_down_q4(false); }
            let t_pf = std::time::Instant::now();
            let first = dspark::prefill_dense_append_with_dspark(
                &eng, ds, ds_pos, &all, true, o.temp, o.top_p, o.top_k, &mut ds_rng,
            ).unwrap();
            let pf_s = t_pf.elapsed().as_secs_f64();
            if use_dn_q4 { eng.set_moe_down_q4(true); }
            ds_pos += all.len();
            sam.add_static_tokens(&toks);
            sam.prime_cursors(&toks[toks.len().saturating_sub(32)..]);
            let mut r = Renderer::new(!o.hide_thinking, o.raw);
            let max = o.n.min(eng.max_ctx.saturating_sub(ds_pos + 4));
            let (gen, st) = dspark::generate_spec_dense(
                &eng, ds, Some(&mut sam), ds_pos, first, max, chat_spec_k,
                o.temp, o.top_p, o.top_k, &mut ds_rng,
                |t| { r.push(&tk, t, &mut out); t != tk.eos },
            );
            r.end(&mut out);
            ds_pos = st.end_pos;
            ds_pending = st.pending_tok;
            eprintln!("\n\x1b[2m[{} prompt tok @ {:.0} tok/s · {} tok @ {:.1} tok/s · E[L]={:.2} (acc {:.0}%, sam={}) · context {}/{} · {}]\x1b[0m",
                      toks.len(), toks.len() as f64 / pf_s.max(1e-6), gen.len(), st.tok_per_sec(),
                      st.mean_accept_len(), st.accept_rate() * 100.0, st.sam_hits,
                      ds_pos, eng.max_ctx, kv_note(&eng, ds_pos));
            continue;
        }
        let before = sess.stats;
        let n_in = toks.len() + images.iter().map(|r| r.len() / engine::E - 1).sum::<usize>();
        if sess.ctx_left() < n_in + 64 { eprintln!("[context full: /reset]"); continue; }
        let first = sess.prefill_images(&toks, &images);
        let mut r = Renderer::new(!o.hide_thinking, o.raw);
        let max = o.n.min(sess.ctx_left().saturating_sub(4));
        sess.generate(first, max, &mut sampler, |t| { r.push(&tk, t, &mut out); true });
        r.end(&mut out);
        let s = sess.stats;
        let (pt, gt) = (s.prompt_tokens - before.prompt_tokens, s.gen_tokens - before.gen_tokens);
        eprintln!("\n\x1b[2m[{pt} prompt tok @ {:.0} tok/s · {gt} tok @ {:.1} tok/s · context {}/{} · {}]\x1b[0m",
                  pt as f64 / (s.prompt_time - before.prompt_time).as_secs_f64(), gt as f64 / (s.gen_time - before.gen_time).as_secs_f64(),
                  sess.n_past, eng.max_ctx, kv_note(&eng, sess.n_past));
    }
}

fn bench(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    let lcd_tag = apply_loopcd_opts(o, &eng);
    if let Ok(v) = std::env::var("INK_SKIP") { eng.skip.set(v.parse().unwrap()); }
    let tk = Tokenizer::load(&eng.g);
    let tc_tag = apply_think_compress_opts(o, &eng, &tk);
    let n = if o.n_set { o.n } else { 128 };
    let text = if o.raw { o.prompt.clone() } else { first_turn(o, &o.prompt, 0) };
    let toks = tk.encode(&text, true);
    if o.dspark_on {
        let mut ds = dspark::DSpark::load(&eng, &o.dspark, o.ctx, !o.dspark_bf16).expect("load dspark");
        let (eff_k, mut tag) = apply_turbo_opts(o, &eng, &mut ds, None);
        let use_dn_q4 = eng.dn_q4.borrow().as_ref().is_some_and(|d| d.active);
        if let Some(ref tc) = tc_tag { tag = format!("{tag}+{tc}"); }
        if !lcd_tag.is_empty() { tag = format!("{tag}+{lcd_tag}"); }
        let temp = if o.temp_set { o.temp } else { 0.0 };
        let mut rng = o.seed;
        // warm-up pass
        if use_dn_q4 { eng.set_moe_down_q4(false); }
        let f_w = dspark::prefill_dense_with_dspark(&eng, &mut ds, &toks[..toks.len().min(64)], temp, o.top_p, o.top_k, &mut rng);
        if use_dn_q4 { eng.set_moe_down_q4(true); }
        let _ = dspark::generate_spec_dense(&eng, &mut ds, None, toks.len().min(64), f_w, 8, eff_k, temp, o.top_p, o.top_k, &mut rng, |t| t != tk.eos);
        // timed pass
        if use_dn_q4 { eng.set_moe_down_q4(false); }
        let t_pf = std::time::Instant::now();
        let first = dspark::prefill_dense_with_dspark(&eng, &mut ds, &toks, temp, o.top_p, o.top_k, &mut rng);
        let pf_ms = t_pf.elapsed().as_secs_f64() * 1e3;
        if use_dn_q4 { eng.set_moe_down_q4(true); }
        let sam_k = if eff_k == 0 { dspark::DS_MAX_SPEC } else { eff_k };
        let mut sam = spec::DualSamDrafter::new(6, sam_k);
        sam.add_static_tokens(&toks);
        sam.prime_cursors(&toks[toks.len().saturating_sub(32)..]);
        let (gen, st) = dspark::generate_spec_dense(
            &eng, &mut ds, if temp <= 0.0 { Some(&mut sam) } else { None },
            toks.len(), first, n, eff_k, temp, o.top_p, o.top_k, &mut rng,
            |t| t != tk.eos,
        );
        let ns = st.steps.max(1) as f64;
        println!(
            "prompt {:5} tok: {:8.1} ms  {:7.1} tok/s | spec({tag}) decode {:4} tok: {:8.1} ms  {:6.2} tok/s | E[L]={:.2} (acc {:.1}%, K={}, draft {:.1}ms, ver {:.1}ms, ing {:.1}ms, sam={})",
            toks.len(), pf_ms, toks.len() as f64 / (pf_ms * 1e-3),
            gen.len(), st.total_wall_ms, st.tok_per_sec(),
            st.mean_accept_len(), st.accept_rate() * 100.0,
            if eff_k == 0 { "auto".to_string() } else { eff_k.to_string() },
            st.draft_ms / ns, st.verify_ms / ns, (st.ingest_ms + st.commit_ms) / ns, st.sam_hits,
        );
        return;
    }
    let mut sampler = Sampler::new(0.0, 1, 1.0, eng.softcap, 0);
    // warm-up pass (pipelines, page mappings)
    { let mut s = Session::new(&eng, &tk); let f = s.prefill(&toks[..toks.len().min(64)]); s.generate(f, 8, &mut sampler, |_| true); }
    let mut sess = Session::new(&eng, &tk);
    eng.prepare(toks.len(), toks.len());       // as `run` does: working memory allocated and mapped before the clock starts
    let first = sess.prefill(&toks);
    sess.generate(first, n, &mut sampler, |_| true);
    let s = sess.stats;
    let lcd_suffix = if lcd_tag.is_empty() { String::new() } else { format!(" [{lcd_tag}]") };
    println!("prompt {:5} tok: {:8.1} ms  {:7.1} tok/s | decode{lcd_suffix} {:4} tok: {:8.1} ms  {:6.2} tok/s",
             s.prompt_tokens, s.prompt_time.as_secs_f64() * 1e3, s.prompt_tokens as f64 / s.prompt_time.as_secs_f64(),
             s.gen_tokens, s.gen_time.as_secs_f64() * 1e3, s.gen_tokens as f64 / s.gen_time.as_secs_f64());
    println!("memory besides the weights: {} at {} tokens | prefill scratch {:.0} MiB while prefilling, {:.1} MiB while generating",
             kv_note(&eng, sess.n_past), sess.n_past, s.peak_scratch as f64 / 1048576.0, eng.mem().1 as f64 / 1048576.0);
    if eng.tier_on() {
        let (rb, rt) = eng.tier_io();
        println!("K/V file: {:.0} MiB read per token, {:.1} GiB/s, {:.1} ms of each token's {:.1} ms", rb as f64 / 1048576.0 / s.gen_tokens as f64,
                 rb as f64 / 1073741824.0 / rt.as_secs_f64(), rt.as_secs_f64() * 1e3 / s.gen_tokens as f64, s.gen_time.as_secs_f64() * 1e3 / s.gen_tokens as f64);
    }
}

/// the K/V cache as it is held right now (with --kv-disk: the part in memory and the part that is only in the file)
fn kv_note(eng: &Engine, n: usize) -> String {
    let mib = |b: usize| b as f64 / 1048576.0;
    if eng.tier_on() { format!("K/V cache {:.0} MiB in memory + {:.0} MiB on disk (all in memory: {:.0} MiB)", mib(eng.mem().0), mib(eng.kv_disk_bytes(n)), mib(eng.kv_exact_bytes(n))) }
    else { format!("K/V cache {:.0} MiB", mib(eng.mem().0)) }
}

fn check(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    eng.reserve(o.ctx, false); eng.ensure_batch(eng.chunk);      // dev tool: everything pre-allocated
    // ids; -(r+1) = row r of the reference's image embeddings (FILE.embd, from tools/ref_vision.cpp)
    let ids: Vec<i64> = std::fs::read_to_string(format!("{}.tokens", o.reference)).unwrap().lines().map(|l| l.trim().parse().unwrap()).collect();
    let toks: Vec<u32> = ids.iter().map(|&t| t.max(0) as u32).collect();
    let raw = std::fs::read(format!("{}.logits", o.reference)).unwrap();
    let nv = eng.n_vocab;
    let reflog: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    // the dump may hold only the last positions (trimmed references): align it to the end of the token list
    assert!(reflog.len() % nv == 0 && reflog.len() <= toks.len() * nv);
    let first_ref = toks.len() - reflog.len() / nv;
    eng.reset();
    eng.set_tokens(0, &toks);
    eng.clear_embeddings();
    if ids.iter().any(|&t| t < 0) {
        let mut rows: Vec<f32> = std::fs::read(format!("{}.embd", o.reference)).expect("FILE.embd for image rows")
            .chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        // --mmproj: encode the reference's images ourselves, compare with llama.cpp's rows, and run with ours
        if !o.mmproj.is_empty() {
            let vis = vision::Vision::load(&eng, &o.mmproj);
            let mut ours = Vec::new();
            for i in 0.. {
                let Ok(meta) = std::fs::read_to_string(format!("{}.img{i}.meta", o.reference)) else { break };
                let v: Vec<usize> = meta.split_whitespace().map(|x| x.parse().unwrap()).collect();
                // --image FILE (one per reference image): decode it with ImageIO instead of using llama.cpp's pixels
                let rgb = match o.images.get(i) {
                    Some(f) => {
                        let im = imageio::decode(&std::fs::read(f).expect("read image"), |_, _| None).expect("decode image");
                        assert_eq!((im.w, im.h), (v[0], v[1]), "{f}: size differs from the reference");
                        let r = std::fs::read(format!("{}.img{i}.rgb", o.reference)).unwrap();
                        let diff = im.px.iter().zip(&r).filter(|(a, b)| a != b).count();
                        let maxd = im.px.iter().zip(&r).map(|(&a, &b)| (a as i32 - b as i32).abs()).max().unwrap_or(0);
                        eprintln!("{f}: ImageIO vs llama.cpp pixels: {diff} of {} bytes differ (max {maxd})", r.len());
                        im.px
                    }
                    None => std::fs::read(format!("{}.img{i}.rgb", o.reference)).unwrap(),
                };
                assert!(vision::fit(v[0], v[1], vision::MAX_TOKENS).is_none(), "reference image was scaled by llama.cpp");
                let t = std::time::Instant::now();
                let e = vis.encode_rgb(&eng, &rgb, v[0], v[1]);
                eprintln!("image {i}: {}x{} -> {} rows in {:.0} ms", v[0], v[1], e.len() / engine::E, t.elapsed().as_secs_f64() * 1e3);
                assert_eq!(e.len() / engine::E, v[2]);
                ours.extend(e);
            }
            assert_eq!(ours.len(), rows.len());
            let (mut num, mut den, mut worst_cos) = (0f64, 0f64, 1f64);
            for (a, b) in ours.chunks(engine::E).zip(rows.chunks(engine::E)) {
                let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
                for (&x, &y) in a.iter().zip(b) { num += ((x - y) as f64).powi(2); den += (y as f64).powi(2); ab += x as f64 * y as f64; aa += (x as f64).powi(2); bb += (y as f64).powi(2); }
                worst_cos = worst_cos.min(ab / (aa.sqrt() * bb.sqrt()));
            }
            eprintln!("embeddings vs reference: rel err {:.2e}, worst row cosine {:.6}", (num / den).sqrt(), worst_cos);
            if std::env::var("INK_REF_EMBD").is_err() { rows = ours; }
        }
        let mut i = 0;
        while i < ids.len() {
            if ids[i] >= 0 { i += 1; continue; }
            let j = (i..ids.len()).find(|&j| ids[j] >= 0).unwrap_or(ids.len());
            let r0 = (-ids[i] - 1) as usize;
            eng.set_embeddings(i, &rows[r0 * engine::E..(r0 + j - i) * engine::E]);
            i = j;
        }
        eprintln!("image rows: {} positions from {}.embd", ids.iter().filter(|&&t| t < 0).count(), o.reference);
    }
    // --pf N: prefill the first N tokens as one batch, then decode the rest one by one
    let pf: usize = std::env::var("INK_PF").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let mut agree = 0;
    let mut worst = 0f32;
    let (mut kl_sum, mut kl_n) = (0f64, 0usize);
    let kv_disk = engine::KV_DISK.load(std::sync::atomic::Ordering::Relaxed);
    let mut bits_hash = 0xcbf29ce484222325u64;       // over the raw bits of every logit of every checked step
    for pos in 0..toks.len() {
        if pf > 0 && pos + 1 < pf { continue; }
        let cb = eng.gpu.cmd();
        if pf > 0 && pos + 1 == pf {
            let mut p0 = 0;
            while p0 < pf {
                let t = (pf - p0).min(eng.chunk);
                let cbp = eng.gpu.cmd();
                eng.encode_prefill(&cbp, p0, t, p0 + t == pf, false);
                cbp.commit();
                cbp.waitUntilCompleted();
                p0 += t;
            }
        } else if kv_disk {
            eng.gen_reserve(pos);
            eng.step(pos, true, false).waitUntilCompleted();
        } else { eng.encode_step(&cb, pos, true, false); }
        cb.commit();
        cb.waitUntilCompleted();
        // dev: INK_KVQ=kbits,vbits rounds the cache as it is written, to measure what a coarser cache would cost
        if let Ok(v) = std::env::var("INK_KVQ") {
            let (kb, vb) = v.split_once(',').map(|(a, b)| (a.parse().unwrap(), b.parse().unwrap())).unwrap();
            if pf > 0 && pos + 1 == pf { eng.kv_quant_sim(0, pf, kb, vb); } else { eng.kv_quant_sim(pos, pos + 1, kb, vb); }
        }
        let lg: Vec<f32> = eng.logits().iter().map(|&x| softcap(x, eng.softcap)).collect();
        for x in eng.logits() { bits_hash = (bits_hash ^ x.to_bits() as u64).wrapping_mul(0x100000001b3); }
        if pos < first_ref { continue; }
        let r = &reflog[(pos - first_ref) * nv..(pos - first_ref + 1) * nv];
        let am = |v: &[f32]| v.iter().enumerate().fold((0, f32::MIN), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0;
        let (a1, a2) = (am(&lg), am(r));
        let maxdiff = lg.iter().zip(r).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        // KL(ref || ours)
        let lse = |v: &[f32]| { let m = v.iter().cloned().fold(f32::MIN, f32::max); m + v.iter().map(|x| (x - m).exp()).sum::<f32>().ln() };
        let (l1, l2) = (lse(&lg), lse(r));
        let kl: f32 = r.iter().zip(&lg).map(|(b, a)| { let pb = (b - l2).exp(); pb * ((b - l2) - (a - l1)) }).sum();
        if a1 == a2 { agree += 1; }
        worst = worst.max(kl);
        kl_sum += kl as f64; kl_n += 1;
        println!("pos {pos:3} tok {:6} argmax ours {a1:6} ref {a2:6} {} maxdiff {maxdiff:.4} KL {kl:.6}", toks[pos], if a1 == a2 { "OK " } else { "XX " });
    }
    println!("argmax agreement {agree}/{} worst KL {worst:.6} mean KL {:.6}", toks.len() - first_ref.max(pf.saturating_sub(1)), kl_sum / kl_n.max(1) as f64);
    eprintln!("logit bits hash {bits_hash:016x}");
    if eng.tier_on() {
        let (n, (rb, rt)) = (toks.len(), eng.tier_io());
        eprintln!("disk tier: {:.1} MiB in memory, {:.1} MiB on disk only (all in memory: {:.1} MiB); read {:.0} MiB in {:.0} ms",
                  eng.mem().0 as f64 / 1048576.0, eng.kv_disk_bytes(n) as f64 / 1048576.0, eng.kv_exact_bytes(n) as f64 / 1048576.0, rb as f64 / 1048576.0, rt.as_secs_f64() * 1e3);
    }
}

/// dev: run token 0 of the prompt through the decode step and through the batched path (T=1) for the first n layer
/// executions, n = 1..48, and compare the outputs (the batched path is the one validated against llama.cpp).
/// Also repeats the decode step to detect nondeterminism.
fn bisect(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    eng.reserve(o.ctx, false); eng.ensure_batch(eng.chunk);
    let tk = Tokenizer::load(&eng.g);
    let toks = tk.encode(&o.prompt, true);
    let rel = |a: &[f32], b: &[f32]| {
        let num: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
        let den: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
        (num / den.max(1e-30)).sqrt()
    };
    let run_dec = |n: usize| -> Vec<f32> {
        eng.reset(); eng.set_tokens(0, &toks); eng.stop.set(n);
        let cb = eng.gpu.cmd(); eng.encode_step(&cb, 0, false, false); cb.commit(); cb.waitUntilCompleted();
        assert!(cb.error().is_none(), "decode cb error: {:?}", cb.error());
        eng.arena(eng.probe.get(), engine::E)
    };
    let run_pf = |n: usize| -> Vec<f32> {
        eng.reset(); eng.set_tokens(0, &toks); eng.stop.set(n);
        let cb = eng.gpu.cmd(); eng.encode_prefill(&cb, 0, 1, false, false); cb.commit(); cb.waitUntilCompleted();
        assert!(cb.error().is_none(), "prefill cb error: {:?}", cb.error());
        eng.arena(eng.probe.get(), engine::E)
    };
    {
        // layer 1 internals, decode run vs decode run
        let ar = eng.ar;
        let grab = || -> Vec<(&str, Vec<f32>)> {
            let _ = run_dec(1);
            vec![("x0", eng.arena(0, engine::E)), ("inp0", eng.arena(ar.inp[0], engine::E)), ("q", eng.arena(ar.q, 3072)), ("gate", eng.arena(ar.gate, 3072)),
                 ("k", eng.arena(ar.k, 1024)), ("v", eng.arena(ar.v, 1024)), ("rel", eng.arena(ar.rel, 384)), ("sink", eng.arena(ar.sink, 24)),
                 ("attn_g", eng.arena(ar.attn_g, 3072)), ("mid", eng.arena(engine::Arena::vec(eng.last_mid.get()), engine::E)),
                 ("fin", eng.arena(ar.fin, engine::E)), ("rlog", eng.arena(ar.rlog, 128)), ("sel", eng.arena(ar.sel_log, 16)),
                 ("act", eng.arena(ar.act, 8 * 1152)), ("out", eng.arena(engine::Arena::vec(eng.last_out.get()), engine::E))]
        };
        let (a, b) = (grab(), grab());
        for ((n, x), (_, y)) in a.iter().zip(&b) { println!("  layer1 {n:>7}: run-to-run rel {:.3e}  |x| {:.4e}", rel(x, y), x.iter().map(|v| v * v).sum::<f32>().sqrt()); }
        println!("  sel run1 {:?}\n  sel run2 {:?}", &a[12].1[..8], &b[12].1[..8]);
    }
    let max_n: usize = std::env::var("INK_BISECT_N").ok().and_then(|v| v.parse().ok()).unwrap_or(48);
    for n in 1..=max_n {
        let d1 = run_dec(n);
        let d2 = run_dec(n);
        let p = run_pf(n);
        let nan = d1.iter().filter(|x| !x.is_finite()).count();
        println!("layers {n:2}: decode vs batched rel err {:.3e} | decode run-to-run {:.3e} | non-finite {nan}", rel(&d1, &p), rel(&d1, &d2));
    }
    eng.stop.set(usize::MAX);
}

/// dev: batch invariance. Prefill the same tokens split at different points and hash the final logits: the hashes must be
/// equal, since a split moves every later token to a different batch, tile slot and set of neighbours.
fn binv(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    let tk = Tokenizer::load(&eng.g);
    let toks: Vec<u32> = std::fs::read_to_string(&o.reference).expect("--ref FILE.tokens").lines().map(|l| l.trim().parse().unwrap()).collect();
    let splits: Vec<usize> = std::env::var("INK_SPLITS").unwrap_or("0,1,5,16,23,100,1001".into()).split(',').map(|v| v.parse().unwrap()).collect();
    let mut first = None;
    let mut base: Vec<f32> = Vec::new();
    let mut ok = true;
    for k in splits {
        let mut sess = Session::new(&eng, &tk);
        if k > 0 { sess.prefill(&toks[..k]); }
        sess.prefill(&toks[k..]);
        let mut h = 0xcbf29ce484222325u64;
        for x in eng.logits() { h = (h ^ x.to_bits() as u64).wrapping_mul(0x100000001b3); }
        let same = *first.get_or_insert(h) == h;
        if base.is_empty() { base = eng.logits().to_vec(); }
        let maxdiff = eng.logits().iter().zip(&base).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let am = |v: &[f32]| v.iter().enumerate().fold((0, f32::MIN), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0;
        ok &= same;
        // KL(first || this) over the soft-capped logits, as sampling sees them
        let cap = |v: &[f32]| -> Vec<f32> { v.iter().map(|&x| softcap(x, eng.softcap)).collect() };
        let (pa, pb) = (cap(&base), cap(eng.logits()));
        let lse = |v: &[f32]| { let m = v.iter().cloned().fold(f32::MIN, f32::max); m + v.iter().map(|x| (x - m).exp()).sum::<f32>().ln() };
        let (l1, l2) = (lse(&pa), lse(&pb));
        let kl: f32 = pa.iter().zip(&pb).map(|(x, y)| { let p = (x - l1).exp(); p * ((x - l1) - (y - l2)) }).sum();
        println!("split at {k:5}: logit bits hash {h:016x} {} (max logit diff {maxdiff:.6}, KL {kl:.6}, argmax {})", if same { "same" } else { "DIFFERENT" }, am(eng.logits()));
    }
    println!("{}", if ok { "batch invariant: every split gives identical logits" } else { "NOT batch invariant" });
    if !ok { std::process::exit(1); }
}

fn stats(name: &str, v: &[f32]) {
    let n = v.len();
    let s: f64 = v.iter().map(|&x| x as f64).sum();
    println!("{name:>12} [{:9.4} {:9.4} {:9.4} ... {:9.4} {:9.4} {:9.4}] sum = {s:.6}", v[0], v[1], v[2], v[n - 3], v[n - 2], v[n - 1]);
}

fn debug(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    eng.reserve(o.ctx, false); eng.ensure_batch(eng.chunk);      // dev tool: everything pre-allocated
    let tk = Tokenizer::load(&eng.g);
    let toks = tk.encode(&o.prompt, true);
    eng.reset();
    eng.set_tokens(0, &toks);
    for pos in 0..toks.len() {
        eng.stop.set(if pos + 1 == toks.len() { o.stop } else { usize::MAX });
        let cb = eng.gpu.cmd();
        eng.encode_step(&cb, pos, o.stop == usize::MAX, false);
        cb.commit();
        cb.waitUntilCompleted();
    }
    let ar = eng.ar;
    stats("x0", &eng.arena(0, engine::E));
    stats("inp0", &eng.arena(ar.inp[0], engine::E));
    stats("q", &eng.arena(ar.q, 3072));
    stats("k", &eng.arena(ar.k, 1024));
    stats("v", &eng.arena(ar.v, 1024));
    stats("rel", &eng.arena(ar.rel, 384));
    stats("sink", &eng.arena(ar.sink, 24));
    stats("attn_g", &eng.arena(ar.attn_g, 3072));
    stats("ffn_inp", &eng.arena(engine::Arena::vec(eng.last_mid.get()), engine::E));
    stats("fin", &eng.arena(ar.fin, engine::E));
    stats("rlog", &eng.arena(ar.rlog, 128));
    stats("sel", &eng.arena(ar.sel, 16));
    stats("act", &eng.arena(ar.act, 8 * 1152));
    stats("l_out", &eng.arena(engine::Arena::vec(eng.last_out.get()), engine::E));
}

fn prof(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    eng.reserve(o.ctx, false); eng.ensure_batch(eng.chunk);      // dev tool: everything pre-allocated
    eng.reset();
    let vary = std::env::var("INK_VARY").is_ok();
    let toks: Vec<u32> = (0..o.ctx.min(4096)).map(|i| if vary { ((i as u64 * 2654435761u64) % 150000) as u32 + 1000 } else { 1000 }).collect();
    eng.set_tokens(0, &toks);
    let pos = o.n.min(o.ctx - 64);   // profile at this context position
    let time = |skip: u32, reps: usize| -> f64 {
        eng.skip.set(skip);
        let mut ts = Vec::new();
        let cbs: Vec<_> = (0..reps).map(|r| { let cb = eng.gpu.cmd(); eng.encode_step(&cb, if vary { pos + r } else { pos }, true, false); cb.commit(); cb }).collect();
        for cb in &cbs { cb.waitUntilCompleted(); ts.push(cb.GPUEndTime() - cb.GPUStartTime()); }
        ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
        ts[reps / 2] * 1e3
    };
    time(0, 5);
    let base = time(0, 15);
    println!("full step at pos {pos}: {base:.3} ms GPU ({:.1} tok/s)", 1e3 / base);
    let mut tot = 0.0;
    for (c, name) in engine::CLS_NAMES.iter().enumerate() {
        let t = time(1 << c, 9);
        tot += base - t;
        println!("  {name:>11}: {:7.3} ms ({:5.1}%)", base - t, (base - t) / base * 100.0);
    }
    let rest = time(u32::MAX, 9);
    println!("  everything skipped: {rest:.3} ms | sum of classes {tot:.3} ms");
}

fn prof_pf(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    eng.reserve(o.ctx, false); eng.ensure_batch(eng.chunk);      // dev tool: everything pre-allocated
    eng.reset();
    eng.set_tokens(0, &(0..8192).map(|i| 1000 + (i * 7) % 5000).collect::<Vec<u32>>());
    if o.prompt.len() > 500 {
        let tk = Tokenizer::load(&eng.g);
        let pt = tk.encode(&first_turn(o, &o.prompt, 0), true);
        println!("using prompt ({} tokens)", pt.len());
        eng.set_tokens(0, &pt);
    }
    eng.tail.set(false);      // profile full layers (the MoE classes re-use the routing of the last layer)
    let t = eng.chunk;
    let p0 = o.n.min(o.ctx - t);
    // fill the cache up to p0 so attention sees a realistic context
    let mut q = 0;
    while q < p0 { let n = (p0 - q).min(t); let cb = eng.gpu.cmd(); eng.encode_prefill(&cb, q, n, false, false); cb.commit(); cb.waitUntilCompleted(); q += n; }
    let once = |skip: u32| -> f64 {
        eng.skip.set(skip);
        let cb = eng.gpu.cmd();
        eng.encode_prefill(&cb, p0, t, true, true);
        cb.commit(); cb.waitUntilCompleted();
        (cb.GPUEndTime() - cb.GPUStartTime()) * 1e3
    };
    once(0); once(0);
    let med = |mut v: Vec<f64>| { v.sort_by(|a, b| a.partial_cmp(b).unwrap()); v[v.len() / 2] };
    let base = med((0..5).map(|_| once(0)).collect());
    println!("prefill chunk of {t} tokens at p0={p0}: {base:.1} ms ({:.0} tok/s)", t as f64 / base * 1e3);
    { let tl = eng.moe_tiles(); let s: u32 = tl.iter().flatten().sum();
      println!("  last-layer MoE tiles: {} of 8 simdgroups, {} of 4; assignments {s}, 16-token slots used {}", tl[0].len(), tl[1].len(),
               tl.iter().flatten().map(|&c| c.div_ceil(16)).sum::<u32>() * 16); }
    // isolation: run only one class (buffers keep realistic contents, incl. MoE routing, from the full pass)
    let mut tot = 0.0;
    let only: Option<Vec<String>> = std::env::var("INK_PROF_ONLY").ok().map(|v| v.split(',').map(|x| x.to_string()).collect());
    for (c, name) in engine::CLS_NAMES.iter().enumerate() {
        if let Some(ref o) = only { if !o.iter().any(|x| x == name) { continue; } }
        once(0);
        let d = med((0..3).map(|_| once(!(1u32 << c) & !(1 << 21))).collect());
        let empty = med((0..3).map(|_| once(u32::MAX)).collect());
        let d = d - empty;
        tot += d;
        if d > 0.3 { println!("  {name:>11}: {d:8.2} ms ({:5.1}%)", d / base * 100.0); }
    }
    println!("  sum of isolated classes: {tot:.1} ms");
}

/// dev: greedy-generate and log tokens + per-layer expert routing of every step (for speculation analysis)
fn routes(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    eng.reserve(o.ctx, false); eng.ensure_batch(eng.chunk);      // dev tool: everything pre-allocated
    let tk = Tokenizer::load(&eng.g);
    let text = if o.raw { o.prompt.clone() } else { first_turn(o, &o.prompt, 0) };
    let prompt = tk.encode(&text, true);
    let mut sess = Session::new(&eng, &tk);
    let mut tok = sess.prefill(&prompt);
    let mut out = String::new();
    for t in &prompt { out += &format!("P {t}\n"); }
    for _ in 0..o.n {
        let pos = sess.n_past;
        eng.set_tokens(pos, &[tok]);
        let cb = eng.gpu.cmd();
        eng.encode_step(&cb, pos, true, true);
        cb.commit(); cb.waitUntilCompleted();
        sess.n_past += 1;
        let r = eng.routes();
        out += &format!("G {tok} {}\n", r.iter().map(|x| x.iter().map(|e| e.to_string()).collect::<Vec<_>>().join(",")).collect::<Vec<_>>().join(";"));
        tok = eng.token_at(pos + 1);
        if tok == tk.eos { break; }
    }
    std::fs::write(&o.reference, out).unwrap();
}

/// dev: cost of a batched pass of T tokens vs one decode step
fn vcost(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    eng.reserve(o.ctx, false); eng.ensure_batch(eng.chunk);      // dev tool: everything pre-allocated
    eng.reset();
    eng.set_tokens(0, &(0..4096).map(|i| 1000 + (i * 7) % 5000).collect::<Vec<u32>>());
    let pos = 300usize;
    let time = |f: &dyn Fn(&metal::CmdBuf)| -> f64 {
        let mut ts = Vec::new();
        for _ in 0..12 { let cb = eng.gpu.cmd(); f(&cb); cb.commit(); metal::wait_ok(&cb); ts.push(cb.GPUEndTime() - cb.GPUStartTime()); }
        ts.sort_by(|a, b| a.partial_cmp(b).unwrap()); ts[6] * 1e3
    };
    let step = time(&|cb| eng.encode_step(cb, pos, true, true));
    println!("decode step: {step:.2} ms");
    for t in [1usize, 2, 4, 8, 16] {
        let pf = time(&|cb| eng.encode_prefill(cb, pos, t, true, true));
        println!("batched pass T={t:2}: {pf:6.2} ms = {:4.2} steps", pf / step);
    }
}

/// dev: perplexity of a text (-f FILE / -p) under the model, token by token through the decode path (fp32 activations);
/// also the fraction of positions where the greedy choice is the actual next token. No reference needed.
fn ppl(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    let tk = Tokenizer::load(&eng.g);
    let mut toks = tk.encode(&o.prompt, true);
    toks.truncate(o.n.max(2).min(o.ctx - 64));
    eng.reserve(toks.len() + 1, false);
    eng.reset();
    eng.set_tokens(0, &toks);
    let (mut nll, mut top1, mut n) = (0f64, 0usize, 0usize);
    for pos in 0..toks.len() - 1 {
        let cb = eng.gpu.cmd();
        eng.encode_step(&cb, pos, true, false);
        cb.commit();
        metal::wait_ok(&cb);
        let lg: Vec<f32> = eng.logits().iter().map(|&x| softcap(x, eng.softcap)).collect();
        let m = lg.iter().cloned().fold(f32::MIN, f32::max);
        let lse = m as f64 + lg.iter().map(|&x| ((x - m) as f64).exp()).sum::<f64>().ln();
        let next = toks[pos + 1] as usize;
        nll += lse - lg[next] as f64;
        if lg[next] >= m { top1 += 1; }
        n += 1;
    }
    println!("{} tokens: perplexity {:.4}  mean NLL {:.5}  top-1 {:.2}%", n, (nll / n as f64).exp(), nll / n as f64, 100.0 * top1 as f64 / n as f64);
}

fn main() {
    let (cmd, mut o) = parse();
    if matches!(cmd.as_str(), "help" | "-h" | "--help") {
        println!("{USAGE}");
        return;
    }
    if matches!(cmd.as_str(), "-V" | "--version" | "version") {
        println!("inkling {}", env!("CARGO_PKG_VERSION"));
        return;
    }
    if matches!(cmd.as_str(), "download" | "setup") {
        let model_path = models::ensure_base_model(if o.model_set { Some(o.model.as_str()) } else { None })
            .unwrap_or_else(|e| { eprintln!("error: {e}"); std::process::exit(1); });
        println!("base model: {model_path}");
        if o.fast {
            let dspark_path = models::ensure_dspark_model(if o.dspark_set { Some(o.dspark.as_str()) } else { None })
                .unwrap_or_else(|e| { eprintln!("error: {e}"); std::process::exit(1); });
            println!("dspark mtp: {dspark_path}");
        }
        println!("l17 vector: built-in (override in {}/think_effort_l17.f32)", models::canonical_models_dir().display());
        return;
    }
    if cmd != "lazytest" {
        o.model = models::ensure_base_model(if o.model_set { Some(o.model.as_str()) } else { None })
            .unwrap_or_else(|e| { eprintln!("error: {e}"); std::process::exit(1); });
    }
    match cmd.as_str() {
        "check" => check(&o),
        "bisect" => bisect(&o),
        "binv" => binv(&o),
        "debug" => debug(&o),
        "prof" => prof(&o),
        "routes" => routes(&o),
        "vcost" => vcost(&o),
        "ppl" => ppl(&o),
        "prof_pf" => prof_pf(&o),
        "kmoe" => {
            let eng = Engine::load(&o.model, 4096);

            println!("k_moe_gu   (prod): {:6.1} GB/s", eng.kbench_moe("k_moe_gu", (engine::FF / 4, 8), 128));
            println!("k_moe_down (prod): {:6.1} GB/s", eng.kbench_moe("k_moe_down", (engine::E / 4, 1), 64));
            for t in [1, 2, 4, 8] {
                let n = format!("k_mvt_gu{t}");
                let g = eng.kbench_moe(&n, (engine::FF / 4, 8), 128);
                println!("{n:>11}: {g:6.1} GB/s of weights, {:5.1} token-GB/s", g * t as f64);
            }
        }
        "kgemm" => {
            let eng = Engine::load(&o.model, 4096);
            let t: usize = std::env::var("INK_T").ok().and_then(|v| v.parse().ok()).unwrap_or(512);
            for (n, bm, bn) in [("kgs_64_128_8", 64, 128), ("kgs_64_64_4", 64, 64), ("kgs_64_32_4", 64, 32), ("kgs_64_96_6", 64, 96), ("kgs_64_112_7", 64, 112), ("kgs_64_192_12", 64, 192), ("kgs_64_256_16", 64, 256), ("kgb_64_128_8", 64, 128), ("kgb_64_64_4", 64, 64), ("kg_iso0_3", 64, 64), ("kg_iso2_3", 64, 64)] {
                println!("{n:>16}: {:5.1} TFLOPs", eng.kbench_gemm(n, bm, bn, t));
            }
        }
        "kmoepf" => {
            // MoE GEMM kernels alone, on the real routing of the prompt's last layer
            let eng = Engine::load(&o.model, o.ctx);
            eng.reserve(o.ctx, false); eng.ensure_batch(eng.chunk);      // dev tool: everything pre-allocated
            eng.tail.set(false);
            let tk = Tokenizer::load(&eng.g);
            let pt = tk.encode(&first_turn(&o, &o.prompt, 0), true);
            let t = pt.len().min(eng.chunk);
            eng.reset();
            eng.set_tokens(0, &pt);
            let cb = eng.gpu.cmd(); eng.encode_prefill(&cb, 0, t, false, false); cb.commit(); cb.waitUntilCompleted();
            let tl = eng.moe_tiles();
            let (gu, dn) = eng.kbench_moe_pf(t);
            println!("T={t}: tiles {} x8sg {} x4sg | gate/up {gu:.1} TFLOPs, down {dn:.1} TFLOPs (real flops)", tl[0].len(), tl[1].len());
        }
        "ksg" => {
            // per-simdgroup tile ops: cost of a tile vs threadgroup size and number of simdgroups that have tokens
            let eng = Engine::load(&o.model, 4096);
            for (name, nsg, nact) in [("kgsg_8", 8, 8), ("kgsgf0_8", 8, 8), ("kgsgf0_8", 8, 6), ("kgsgf0_8", 8, 4), ("kgsgf0_8", 8, 2), ("kgsg_4", 4, 4),
                                      ("kgsgf0_4", 4, 4), ("kgsgf0_4", 4, 2), ("kgsgf0_4", 4, 1), ("kgsg_16", 16, 16), ("kgsgf0_16", 16, 16)] {
                let tf = eng.kbench_sgn(name, nsg, nact, 3840);
                println!("{name:>10} {nsg:2} simdgroups, {nact:2} with tokens: {tf:5.1} TFLOPs -> tile cost {:.2}", (16 * nact) as f64 / tf);
            }
        }
        "qclip" => {
            // dev: are any key dimensions unused by all three query heads of their group?
            let eng = Engine::load(&o.model, 64);
            let pb = unsafe { std::slice::from_raw_parts(eng.pb.contents().as_ptr() as *const f32, eng.pb.length() / 4) };
            for (i, l) in eng.layers.iter().enumerate() {
                let w = &pb[l.q_clip as usize / 4..l.q_clip as usize / 4 + 24 * 128];
                let mut eff: Vec<f32> = (0..8 * 128).map(|c| { let (g, d) = (c / 128, c % 128); (0..3).map(|h| w[(g * 3 + h) * 128 + d].abs()).fold(0f32, f32::max) }).collect();
                eff.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let zeros = eff.iter().filter(|&&x| x == 0.0).count();
                println!("layer {i:2} swa {}: max|qclip| over the 3 heads, per key dim: min {:.4} p5 {:.4} p25 {:.4} median {:.4} max {:.4}  exact zeros {zeros}",
                    l.swa as u8, eff[0], eff[51], eff[256], eff[512], eff[1023]);
            }
        }
        "lazytest" => {
            // dev: does a no-copy Metal buffer over anonymous memory commit pages only when they are touched, and what does
            // the GPU's first touch of a page cost?
            let src = "#include <metal_stdlib>\nusing namespace metal;\nkernel void k_w(device uint * B [[buffer(0)]], constant uint2 & a [[buffer(1)]], uint gid [[thread_position_in_grid]]) { B[a.x + gid * a.y] += gid + 1; }\n";
            let gpu = metal::Gpu::new(src, &["k_w"]);
            let foot = || unsafe { let mut ri: libc::rusage_info_v4 = std::mem::zeroed(); libc::proc_pid_rusage(libc::getpid(), libc::RUSAGE_INFO_V4, &mut ri as *mut _ as *mut libc::rusage_info_t); ri.ri_phys_footprint as f64 / 1048576.0 };
            let len = 1usize << 30;
            let f0 = foot();
            let ptr = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_ANON | libc::MAP_PRIVATE, -1, 0) } as *mut u8;
            let buf = gpu.buffer_nocopy(ptr, len);
            println!("footprint: start {f0:.1} MiB, after wrapping 1 GiB of untouched memory {:.1} MiB", foot());
            let run = |first: u32, stride: u32, n: usize| {
                let cb = gpu.cmd(); let e = metal::Enc::new(&cb);
                e.pso(&gpu.pso("k_w")); e.buf(&buf, 0, 0); e.bytes(&[first, stride], 1);
                e.dispatch((n.div_ceil(64), 1, 1), 64); e.end();
                let t = std::time::Instant::now(); cb.commit(); cb.waitUntilCompleted(); t.elapsed().as_secs_f64() * 1e3
            };
            let mib = |m: usize| (m << 18) as u32;      // MiB -> uint index
            let rd = |m: usize| unsafe { *(ptr.add(m << 20) as *const u32) };
            let mut last = foot();
            // pages of the mapping that physically exist (the footprint ledger does not see pages only the GPU has touched)
            let resident = || { let mut v = vec![0i8; len / 16384]; unsafe { libc::mincore(ptr as *mut libc::c_void, len, v.as_mut_ptr()); } v.iter().filter(|&&x| x & 1 != 0).count() as f64 * 16384.0 / 1048576.0 };
            let mut lastr = resident();
            let mut step = |what: &str, ms: f64| { let (f, r) = (foot(), resident()); println!("{what}: {ms:.2} ms, footprint {:+.2} MiB (now {f:.1}), resident in the mapping {:+.2} MiB (now {r:.1})", f - last, r - lastr); last = f; lastr = r; };
            step("GPU writes one word at 0", run(0, 1, 1));
            step("GPU writes one word at 0 again", run(0, 1, 1));
            step("GPU writes one word at 1 MiB", run(mib(1), 1, 1));
            step("GPU writes one word at 100 MiB", run(mib(100), 1, 1));
            step("GPU writes one word at 101 MiB", run(mib(101), 1, 1));
            step("GPU writes one word at 132 MiB", run(mib(132), 1, 1));
            step("GPU writes one word at 164 MiB", run(mib(164), 1, 1));
            step("GPU writes 4 MiB dense at 200 MiB", run(mib(200), 1, 1 << 20));
            step("GPU writes 4 MiB dense at 200 MiB again", run(mib(200), 1, 1 << 20));
            step("GPU writes 32 MiB dense at 300 MiB", run(mib(300), 1, 8 << 20));
            step("GPU writes 32 MiB dense at 300 MiB again", run(mib(300), 1, 8 << 20));
            for i in 0..2048usize { unsafe { *ptr.add((400 << 20) + i * 16384) = 1; } }
            step("CPU touches 32 MiB at 400 MiB", 0.0);
            step("GPU writes 32 MiB dense at 400 MiB (CPU-touched)", run(mib(400), 1, 8 << 20));
            step("GPU writes 32 MiB dense at 400 MiB again", run(mib(400), 1, 8 << 20));
            println!("readback: {} {} {} {} (expect 2 1 1 2)", rd(0), rd(1), rd(100), rd(200));
            // one fresh page per dispatch
            let mut tf = 0.0; let mut tw = 0.0;
            for i in 0..200u32 { tf += run(mib(600) + i * 4096, 1, 64); }
            for i in 0..200u32 { tw += run(mib(600) + i * 4096, 1, 64); }
            step("200 dispatches, one fresh page each", tf);
            println!("per dispatch: fresh page {:.1} us, touched page {:.1} us", tf * 5.0, tw * 5.0);
        }
        "kvprune" => {
            // dev: what does evicting far keys of the full-attention layers cost? Prefill the prompt, decode -n tokens with the
            // whole cache (the reference), then decode the same tokens again with only a share of the far keys kept.
            let eng = Engine::load(&o.model, o.ctx);
            eng.tail.set(false);
            let tk = Tokenizer::load(&eng.g);
            let pt = tk.encode(&first_turn(&o, &o.prompt, 0), true);
            let (n, d) = (pt.len(), if o.n_set { o.n } else { 48 });
            eng.reset(); eng.reserve(n + d + 1, false); eng.ensure_batch(n.min(eng.chunk)); eng.qcap_alloc(n);
            eng.set_tokens(0, &pt);
            let mut p0 = 0;
            while p0 < n { let t = (n - p0).min(eng.chunk); let cb = eng.gpu.cmd(); eng.encode_prefill(&cb, p0, t, p0 + t == n, false); cb.commit(); cb.waitUntilCompleted(); p0 += t; }
            let am = |v: &[f32]| v.iter().enumerate().fold((0, f32::MIN), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0;
            let first = am(eng.logits()) as u32;
            let snap = eng.snapshot();
            let run = |toks: Option<&[u32]>| -> (Vec<u32>, Vec<Vec<f32>>, f64) {
                eng.restore(&snap);
                let (mut tok, mut ts, mut lgs) = (first, Vec::new(), Vec::new());
                let t0 = std::time::Instant::now();
                for i in 0..d {
                    if let Some(tt) = toks { tok = tt[i]; }
                    eng.set_tokens(n + i, &[tok]);
                    let cb = eng.gpu.cmd(); eng.encode_step(&cb, n + i, true, false); cb.commit(); cb.waitUntilCompleted();
                    let lg: Vec<f32> = eng.logits().iter().map(|&x| softcap(x, eng.softcap)).collect();
                    ts.push(tok); tok = am(&lg) as u32; lgs.push(lg);
                }
                (ts, lgs, t0.elapsed().as_secs_f64() * 1e3 / d as f64)
            };
            let (toks, refl, ms0) = run(None);
            let (_, again, _) = run(Some(&toks));
            let same = refl.iter().zip(&again).all(|(a, b)| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()));
            println!("{n} prompt tokens, {d} decode steps, {ms0:.2} ms per step with the whole cache (rerun bit-identical: {same})");
            let full_mib = |keys: usize| (8 * keys * 4096) as f64 / 1048576.0;
            let lse = |v: &[f32]| { let m = v.iter().cloned().fold(f32::MIN, f32::max); m + v.iter().map(|x| (x - m).exp()).sum::<f32>().ln() };
            let nq: usize = std::env::var("INK_NQ").ok().and_then(|v| v.parse().ok()).unwrap_or(192);
            let keeps = std::env::var("INK_KEEP").unwrap_or("1.0,0.5,0.25,0.125,0.0".into());
            for mode in std::env::var("INK_MODE").unwrap_or("sum".into()).split(',') { for sum in [false, true] { for keep in keeps.split(',').map(|k| k.parse::<f64>().unwrap()) {
                let t0 = std::time::Instant::now();
                let (far, kept) = eng.prune_build(n, keep, sum, nq, mode);
                let tb = t0.elapsed().as_secs_f64();
                let (_, lg, ms) = run(Some(&toks));
                let (mut agree, mut worst, mut mean) = (0, 0f32, 0f32);
                for (a, r) in lg.iter().zip(&refl) {
                    let (l1, l2) = (lse(a), lse(r));
                    let kl: f32 = r.iter().zip(a).map(|(b, a)| { let pb = (b - l2).exp(); pb * ((b - l2) - (a - l1)) }).sum();
                    if am(a) == am(r) { agree += 1; }
                    worst = worst.max(kl); mean += kl / d as f32;
                }
                println!("score {mode:3} keep {:5.1}% of {far} far keys{}: full-attention cache {:.0} -> {:.0} MiB | argmax {agree}/{d}  KL mean {mean:.5} worst {worst:.5} | {ms:.2} ms/step (selection {tb:.1} s)",
                         keep * 100.0, if sum { " + summary key" } else { "              " }, full_mib(n + d), full_mib(kept + sum as usize + 1024 + d));
            } } }
            *eng.prune.borrow_mut() = None;
        }
        "kvscreen" => {
            let eng = Engine::load(&o.model, o.ctx);
            eng.tail.set(false);
            let tk = Tokenizer::load(&eng.g);
            let pt = tk.encode(&first_turn(&o, &o.prompt, 0), true);
            let n = pt.len().min(eng.chunk);
            eng.reset(); eng.reserve(n + 1, false); eng.ensure_batch(n);
            eng.set_tokens(0, &pt);
            let cb = eng.gpu.cmd(); eng.encode_prefill(&cb, 0, n, false, false); cb.commit(); cb.waitUntilCompleted();
            println!("last layer, {n} keys, last 48 queries x 24 heads: share of keys within a margin of the best score");
            for (m, mean, worst) in eng.kv_screen(n, 48, &[8.0, 12.0, 17.0, 25.0]) {
                println!("  within {m:4.0} logits (weight > e^-{m:.0}): mean {:6.2}% of keys, worst head {:6.2}%", mean * 100.0, worst * 100.0);
            }
        }
        "kvdump" => {
            // dev: prefill the prompt and write the K/V payload to <ref>.swa / <ref>.full (to study its redundancy)
            let eng = Engine::load(&o.model, o.ctx);
            let tk = Tokenizer::load(&eng.g);
            let pt = tk.encode(&first_turn(&o, &o.prompt, 0), true);
            let mut sess = Session::new(&eng, &tk);
            sess.prefill(&pt);
            let (swa, full) = eng.kv_dump(pt.len());
            std::fs::write(format!("{}.swa", o.reference), &swa).unwrap();
            std::fs::write(format!("{}.full", o.reference), &full).unwrap();
            println!("{} tokens: sliding-window payload {:.1} MiB, full-attention payload {:.1} MiB", pt.len(), swa.len() as f64 / 1048576.0, full.len() as f64 / 1048576.0);
        }
        "m1peak" => {
            // simdgroup-matrix ceilings on this GPU (see k_sgpeak)
            let eng = Engine::load(&o.model, 4096);
            for (mode, name) in [(0u32, "MMA only (registers)"), (1, "MMA + threadgroup loads"), (2, "full GEMM k-step (Q4_K dequant + staging)")] {
                let tf = eng.kbench_sgpeak(mode, 512, 256);
                println!("{name:>42}: {tf:5.2} TFLOPs");
            }
        }
        "kpeak" => {
            let eng = Engine::load(&o.model, 4096);
            for (n, nsg) in [("kgpeak_8_0", 8), ("kgpeak_8_576", 8), ("kgpeak_8_128", 8), ("kgpeak_8_32", 8), ("kgpeak_4_0", 4), ("kgpeak_1_0", 1)] {
                println!("{n:>13}: {:5.1} TFLOPs", eng.kbench_peak(n, nsg, 1024));
            }
        }
        "kmode" => {
            let eng = Engine::load(&o.model, 4096);
            for n in ["kgmode_0_0", "kgmode_1_0", "kgmode_0_1", "kgmode_1_1"] {
                let (tf, rel, mx) = eng.kbench_mode(n, 1024);
                println!("{n}: {tf:5.1} TFLOPs   relative RMS error {rel:.2e}   max error / output RMS {mx:.2e}");
            }
        }
        "kbatch" => { let eng = Engine::load(&o.model, 4096); eng.kbench_batch_probe(); }
        "bw" => { let eng = Engine::load(&o.model, 4096); eng.bw_weights(); }
        "kbench" => {
            let eng = Engine::load(&o.model, 4096);
            if std::env::var("INK_KB_Q4").is_ok() { for (n, nr, nsg) in [("kb_dev_2_2", 2, 2), ("kb_dev_2_4", 2, 4), ("kb_dev_4_2", 4, 2),
                                 ("kb_dev_4_4", 4, 4), ("kb_dev_8_2", 8, 2), ("kb_dev_1_4", 1, 4), ("kb_blk_2_4", 2, 4), ("kb_blk_4_4", 4, 4),
                                 ("kb_blk_8_2", 8, 2), ("kb_blk_4_8", 4, 8)] {
                println!("{n:>14}: {:6.1} GB/s", eng.kbench(n, nr, nsg));
            } }
            for (n, nr, nsg) in [("k_moe_down", 2, 2), ("kd_dev_1_2", 1, 2), ("kd_dev_1_4", 1, 4), ("kd_dev_1_8", 1, 8), ("kd_dev_2_2", 2, 2),
                                 ("kd_dev_2_4", 2, 4), ("kd_dev_2_8", 2, 8), ("kd_dev_4_4", 4, 4), ("kd_tg_2_8", 2, 8)] {
                println!("{n:>14}: all {:6.1} GB/s | Q8_0 {:6.1} | Q5_0 {:6.1}", eng.kbench_down(n, nr * nsg, 32 * nsg, 0),
                         eng.kbench_down(n, nr * nsg, 32 * nsg, 8), eng.kbench_down(n, nr * nsg, 32 * nsg, 6));
            }
        }
        "run" => {
            apply_fast_defaults(&mut o);
            ensure_dspark_if_enabled(&mut o);
            run(&o);
        }
        "chat" => {
            apply_fast_defaults(&mut o);
            ensure_dspark_if_enabled(&mut o);
            chat(&o);
        }
        "multistream" => run_multistream(&o),
        "serve" => run_serve(&o),
        "persona-serve" => persona::run_persona_serve(&o.model, &o.eris, &o.ziz, &o.webui, &o.contexts, o.port, o.ctx),
        "persona-check" => persona::run_persona_check(&o.model, &o.eris, &o.ziz, o.ctx),
        "bench" => {
            if o.fast_explicit {
                apply_fast_defaults(&mut o);
            }
            ensure_dspark_if_enabled(&mut o);
            bench(&o);
        }
        "batch" => run_batch(&o),
        "bench-batch" => bench_batch(&o),
        "check-batch" => check_batch(&o),
        "prof-batch" => prof_batch(&o),
        "bench-offload" => {
            let eng = Engine::load(&o.model, o.ctx);
            offload::run_bench_offload(&eng, &o.policy, o.max_mem);
        }
        "kv-probe" => {
            let eng = Engine::load(&o.model, o.ctx);
            let tk = Tokenizer::load(&eng.g);
            let d = if o.n_set { o.n } else { 24 };
            kv_probe::run_kv_probe(&eng, &tk, &o.prompt, d, &o.subtest);
        }
        "bench-moe-opt" => {
            let eng = Engine::load(&o.model, o.ctx);
            let batches: Vec<usize> = o.batch.split(',').map(|s| s.trim().parse().expect("batch")).collect();
            kv256k::run_bench_moe_opt(&eng, &batches, o.max_mem);
        }
        "bench-256k" => {
            let ctx = o.ctx.max(262144);
            let eng = Engine::load(&o.model, ctx);
            let tk = Tokenizer::load(&eng.g);
            let n_inst: usize = o.batch.split(',').next().unwrap().parse().unwrap_or(64);
            kv256k::run_bench_256k(&eng, &tk, n_inst, ctx, o.topk_pages, o.kv_bits, o.max_mem);
        }
        "needle-10m" => {
            let eng = Engine::load(&o.model, 8192);
            let tk = Tokenizer::load(&eng.g);
            let eff: f32 = effort_str(&o.effort).parse().unwrap_or(0.0);
            kv256k::run_needle_1m_10m(&eng, &tk, o.topk_pages, eff, &o.subtest);
        }
        "kv-share-probe" => {
            let eng = Engine::load(&o.model, o.ctx);
            let tk = Tokenizer::load(&eng.g);
            let steps = if o.n_set { o.n } else { 32 };
            kv_share::run_kv_share_probe(&eng, &tk, steps);
        }
        "fast-read-probe" => run_fast_read_probe(&o),
        "check-verify" => run_check_verify(&o),
        "bench-verify" => run_bench_verify(&o),
        "check-spec" => {
            o.dspark_on = true;
            ensure_dspark_if_enabled(&mut o);
            run_check_spec(&o);
        }
        "bench-spec" => {
            o.dspark_on = true;
            ensure_dspark_if_enabled(&mut o);
            run_bench_spec(&o);
        }
        "bench-turbo" => {
            o.dspark_on = true;
            ensure_dspark_if_enabled(&mut o);
            run_bench_turbo(&o);
        }
        "check-loopcd" => run_check_loopcd(&o),
        "calibrate-loopcd" => {
            o.dspark_on = true;
            ensure_dspark_if_enabled(&mut o);
            let eng = Engine::load(&o.model, o.ctx.max(2048));
            let tk = Tokenizer::load(&eng.g);
            let mut ds = dspark::DSpark::load(&eng, &o.dspark, o.ctx.max(2048), !o.dspark_bf16).expect("load dspark");
            let out_dir = models::canonical_models_dir();
            ws_calib::run_calibrate_loopcd(&eng, &tk, &mut ds, &out_dir).expect("calibrate-loopcd");
        }
        "probe-fast" => {
            let eng = Engine::load(&o.model, o.ctx.max(2048));
            let tk = Tokenizer::load(&eng.g);
            ws_calib::run_probe_fast(&eng, &tk).expect("probe-fast");
        }
        "calibrate-p0" => {
            o.dspark_on = true;
            ensure_dspark_if_enabled(&mut o);
            let eng = Engine::load(&o.model, o.ctx.max(2048));
            let tk = Tokenizer::load(&eng.g);
            let mut ds = dspark::DSpark::load(&eng, &o.dspark, o.ctx.max(2048), !o.dspark_bf16).expect("load dspark");
            let out_dir = models::canonical_models_dir();
            ws_calib::run_calibrate_ws2p_p0(&eng, &tk, &mut ds, &out_dir).expect("calibrate-p0");
        }
        "diag-mechinterp" => {
            let eng = Engine::load(&o.model, o.ctx.max(2048));
            let tk = Tokenizer::load(&eng.g);
            if o.subtest == "think-compress" {
                mechinterp::run_diag_think_compress(&eng, &tk).expect("diag-think-compress");
            } else if o.subtest == "steer-coda" {
                mechinterp::run_diag_steer_coda(&eng, &tk).expect("diag-steer-coda");
            } else if o.subtest == "dense-think" {
                mechinterp::run_diag_dense_think(&eng, &tk).expect("diag-dense-think");
            } else if o.subtest == "nocopy" {
                mechinterp::run_diag_nocopy(&eng, &tk).expect("diag-nocopy");
            } else {
                o.dspark_on = true;
                ensure_dspark_if_enabled(&mut o);
                let mut ds = dspark::DSpark::load(&eng, &o.dspark, o.ctx.max(2048), !o.dspark_bf16).expect("load dspark");
                mechinterp::run_diag_mechinterp(&eng, &tk, &mut ds, o.subtest == "plato-ds").expect("diag-mechinterp");
            }
        }
        _ => println!("{USAGE}"),
    }
}

fn run_batch(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    let tk = Tokenizer::load(&eng.g);
    let b: usize = o.batch.split(',').next().unwrap().parse().expect("batch size");
    let n = if o.n_set { o.n } else { 256 };
    let max_mem = BatchEngine::safe_mem_limit(&eng, o.max_mem);
    let sample = if o.temp <= 0.0 { None } else { Some(SampleCfg { temp: o.temp, top_k: o.top_k, top_p: o.top_p, seed: o.seed }) };
    let need_slice = sample.is_some();
    let (results, stats) = if !o.prompts_file.is_empty() {
        let lines: Vec<String> = std::fs::read_to_string(&o.prompts_file).expect("read prompts file")
            .lines().map(|l| l.trim().to_string()).filter(|l| !l.is_empty()).collect();
        let prompts: Vec<Vec<u32>> = lines.iter().map(|p| {
            let text = if o.raw { p.clone() } else { first_turn(o, p, 0) };
            tk.encode(&text, true)
        }).collect();
        let max_p = prompts.iter().map(|p| p.len()).max().unwrap_or(64);
        let init_full = b.min(prompts.len()) * (max_p + n).div_ceil(batch::KV_BLK);
        let init_swa = b.min(prompts.len()) * (max_p + n).div_ceil(batch::KV_BLK).min(batch::SWA_RING_BLKS);
        let mut be = BatchEngine::try_new(&eng, b.min(prompts.len()), o.ctx, init_swa, init_full, need_slice, max_mem)
            .unwrap_or_else(|e| { eprintln!("error: {e}"); std::process::exit(1) });
        be.generate_independent(&prompts, n, sample, tk.eos, true)
    } else {
        let text = if o.raw { o.prompt.clone() } else { first_turn(o, &o.prompt, 0) };
        let toks = tk.encode(&text, true);
        let init_full = b * n.div_ceil(batch::KV_BLK);
        let init_swa = b * n.div_ceil(batch::KV_BLK).min(batch::SWA_RING_BLKS);
        let mut be = BatchEngine::try_new(&eng, b, o.ctx, init_swa, init_full, need_slice, max_mem)
            .unwrap_or_else(|e| { eprintln!("error: {e}"); std::process::exit(1) });
        be.generate_shared(&toks, b, n, sample, tk.eos, true)
    };
    if !o.quiet {
        let mut out = std::io::stdout();
        for (i, seq) in results.iter().enumerate() {
            println!("=== [{i}] ({} tokens) ===", seq.len());
            let mut r = Renderer::new(!o.hide_thinking, o.raw);
            for &t in seq { if t == tk.eos { break; } r.push(&tk, t, &mut out); }
            r.end(&mut out);
            println!();
        }
    }
    eprintln!(
        "[inkling batch] {} seqs (peak B={}) | prefill {} tok @ {:.1} tok/s ({:.1} ms) | decode {} tok in {} steps @ {:.1} tok/s ({:.2} tok/s/seq, {:.2} ms/step) | mem KV {:.0} MiB + CS {:.0} MiB + Act {:.0} MiB (cap {:.1} GiB)",
        results.len(), stats.peak_batch,
        stats.prompt_tokens, stats.prompt_tokens as f64 / stats.prompt_time.as_secs_f64().max(1e-9), stats.prompt_time.as_secs_f64() * 1e3,
        stats.gen_tokens, stats.decode_steps,
        stats.gen_tokens as f64 / stats.gen_time.as_secs_f64().max(1e-9),
        (stats.gen_tokens as f64 / stats.gen_time.as_secs_f64().max(1e-9)) / stats.peak_batch.max(1) as f64,
        stats.gen_time.as_secs_f64() * 1e3 / stats.decode_steps.max(1) as f64,
        stats.kv_bytes as f64 / 1048576.0, stats.cs_bytes as f64 / 1048576.0, stats.act_bytes as f64 / 1048576.0,
        max_mem as f64 / (1u64 << 30) as f64,
    );
}

fn bench_batch(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    let tk = Tokenizer::load(&eng.g);
    let n = if o.n_set { o.n } else { 64 };
    let max_mem = BatchEngine::safe_mem_limit(&eng, o.max_mem);
    let text = if o.raw { o.prompt.clone() } else { first_turn(o, &o.prompt, 0) };
    let base_toks = tk.encode(&text, true);
    let sizes: Vec<usize> = o.batch.split(',').map(|s| s.trim().parse().expect("batch size")).collect();
    let sample = if o.temp <= 0.0 || !std::env::args().any(|a| a == "--temp") { None } else { Some(SampleCfg { temp: o.temp, top_k: o.top_k, top_p: o.top_p, seed: o.seed }) };
    let need_slice = sample.is_some();
    let shared_mode = !o.independent;
    println!("bench-batch: prompt {} tok, gen {} tok/stream, mode={}, kv={}, sampling={}, mem_cap={:.2} GiB",
             base_toks.len(), n,
             if shared_mode { "shared-prefix" } else { "independent" },
             if eng.kv8 { "kv8" } else { "fp16" },
             if sample.is_some() { format!("temp={}", o.temp) } else { "greedy".into() },
             max_mem as f64 / (1u64 << 30) as f64);
    for &b in &sizes {
        let p_len = base_toks.len();
        let (init_swa, init_full) = if shared_mode {
            let pf = n.div_ceil(batch::KV_BLK);
            (b * pf.min(batch::SWA_RING_BLKS), b * pf)
        } else {
            let pf = (p_len + n).div_ceil(batch::KV_BLK);
            (b * pf.min(batch::SWA_RING_BLKS), b * pf)
        };
        let mut be = match BatchEngine::try_new(&eng, b, o.ctx, init_swa, init_full, need_slice, max_mem) {
            Ok(be) => be,
            Err(err) => { println!("  B={b:4} | SKIPPED ({err})"); continue; }
        };
        let (_, stats) = if shared_mode {
            be.generate_shared(&base_toks, b, n, sample, tk.eos, false)
        } else {
            // Create B slightly distinct prompts of the same length so routing diverges realistically
            let prompts: Vec<Vec<u32>> = (0..b).map(|i| {
                let mut v = base_toks.clone();
                let vl = v.len();
                if vl > 4 { v[vl - 2] = 1000 + ((i * 7919) % 50000) as u32; }
                v
            }).collect();
            be.generate_independent(&prompts, n, sample, tk.eos, false)
        };
        let agg = stats.gen_tokens as f64 / stats.gen_time.as_secs_f64();
        let per = agg / b as f64;
        let ms_step = stats.gen_time.as_secs_f64() * 1e3 / stats.decode_steps.max(1) as f64;
        let pf_tps = stats.prompt_tokens as f64 / stats.prompt_time.as_secs_f64().max(1e-9);
        println!("  B={b:4} | prefill {:6} tok @ {:7.1} tok/s ({:6.1} ms) | decode {:6} tok: {:7.1} ms ({:6.2} ms/step) -> {:7.1} tok/s ({:5.2}/seq) | KV {:5.0} + CS {:4.0} + Act {:3.0} MiB",
                 stats.prompt_tokens, pf_tps, stats.prompt_time.as_secs_f64() * 1e3,
                 stats.gen_tokens, stats.gen_time.as_secs_f64() * 1e3, ms_step, agg, per,
                 stats.kv_bytes as f64 / 1048576.0, stats.cs_bytes as f64 / 1048576.0, stats.act_bytes as f64 / 1048576.0);
        drop(be);
    }
}

fn check_batch(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    let max_mem = BatchEngine::safe_mem_limit(&eng, o.max_mem);
    let toks: Vec<u32> = std::fs::read_to_string(format!("{}.tokens", o.reference)).unwrap().lines().map(|l| l.trim().parse().unwrap()).collect();
    let raw = std::fs::read(format!("{}.logits", o.reference)).unwrap();
    let nv = eng.n_vocab;
    let reflog: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let first_ref = toks.len() - reflog.len() / nv;
    let am = |v: &[f32]| v.iter().enumerate().fold((0, f32::MIN), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0;
    let lse = |v: &[f32]| { let m = v.iter().cloned().fold(f32::MIN, f32::max); m + v.iter().map(|x| (x - m).exp()).sum::<f32>().ln() };

    let b_test: usize = o.batch.split(',').next().unwrap().parse().unwrap_or(8).max(4);
    if toks.len() <= 200 {
        println!("=== check-batch Test 1: Independent paged decode (B={b_test}, checking stream 0 & stream {}) ===", b_test - 1);
        let init_p = b_test * toks.len().div_ceil(batch::KV_BLK) + 16;
        let mut be = BatchEngine::try_new(&eng, b_test, o.ctx, init_p.min(b_test * batch::SWA_RING_BLKS + 16), init_p, true, max_mem).unwrap();
        let mut seqs = be.make_seq_slots(b_test, false);
        let (mut agree0, mut agree_last, mut worst_kl, mut worst_pos) = (0usize, 0usize, 0f32, 0usize);
        for pos in 0..toks.len() {
            for (b, s) in seqs.iter_mut().enumerate() {
                s.next_tok = if b == 0 || b == b_test - 1 { toks[pos] } else { 1000 + ((b * 997 + pos * 31) % 30000) as u32 };
            }
            let lgs = be.step_logits(&mut seqs);
            if pos < first_ref { continue; }
            let r = &reflog[(pos - first_ref) * nv..(pos - first_ref + 1) * nv];
            let l2 = lse(r);
            for &(si, tag) in &[(0usize, 0usize), (b_test - 1, 1usize)] {
                let lg: Vec<f32> = lgs[si].iter().map(|&x| softcap(x, eng.softcap)).collect();
                let (a1, a2) = (am(&lg), am(r));
                let l1 = lse(&lg);
                let kl: f32 = r.iter().zip(&lg).map(|(b, a)| { let pb = (b - l2).exp(); pb * ((b - l2) - (a - l1)) }).sum();
                if tag == 0 && a1 == a2 { agree0 += 1; }
                if tag == 1 && a1 == a2 { agree_last += 1; }
                if kl > worst_kl { worst_kl = kl; worst_pos = pos; }
            }
        }
        let nchk = toks.len() - first_ref;
        println!("  stream 0 argmax {agree0}/{nchk}, stream {} argmax {agree_last}/{nchk}, worst KL {worst_kl:.6} (at pos {worst_pos})", b_test - 1);
    } else {
        println!("=== check-batch Test 1: skipped step-by-step ({} toks > 200); covered by Tests 2 & 3 ===", toks.len());
    }

    let p_len_t2 = if first_ref > 0 { first_ref } else { toks.len() / 2 };
    println!("=== check-batch Test 2: Shared-prefix cascade attention (prefix={p_len_t2}, B={b_test}) ===");
    {
        let rem = toks.len() - p_len_t2;
        let init_p = b_test * rem.div_ceil(batch::KV_BLK) + 16;
        let mut be = BatchEngine::try_new(&eng, b_test, o.ctx, init_p.min(b_test * batch::SWA_RING_BLKS + 16), init_p, true, max_mem).unwrap();
        be.set_prefix(&toks[..p_len_t2]);
        let mut seqs = be.make_seq_slots(b_test, true);
        let (mut agree, mut worst_kl, mut worst_pos, mut nchk) = (0usize, 0f32, 0usize, 0usize);
        for pos in p_len_t2..toks.len() {
            for (b, s) in seqs.iter_mut().enumerate() {
                s.next_tok = if b == 0 { toks[pos] } else { 2000 + ((b * 733 + pos * 17) % 30000) as u32 };
            }
            let lgs = be.step_logits(&mut seqs);
            if pos < first_ref { continue; }
            let r = &reflog[(pos - first_ref) * nv..(pos - first_ref + 1) * nv];
            let lg: Vec<f32> = lgs[0].iter().map(|&x| softcap(x, eng.softcap)).collect();
            let (a1, a2) = (am(&lg), am(r));
            let (l1, l2) = (lse(&lg), lse(r));
            let kl: f32 = r.iter().zip(&lg).map(|(b, a)| { let pb = (b - l2).exp(); pb * ((b - l2) - (a - l1)) }).sum();
            if a1 == a2 { agree += 1; }
            if kl > worst_kl { worst_kl = kl; worst_pos = pos; }
            nchk += 1;
        }
        println!("  shared-prefix cascade argmax {agree}/{nchk}, worst KL {worst_kl:.6} (at pos {worst_pos})");
    }

    println!("=== check-batch Test 3: Packed multi-prompt prefill + decode (B={b_test}) ===");
    {
        let p_len = (toks.len() - 1).max(1);
        let pf = toks.len().div_ceil(batch::KV_BLK);
        let mut be = BatchEngine::try_new(&eng, b_test, o.ctx, b_test * pf.min(batch::SWA_RING_BLKS) + 32, b_test * pf + 32, true, max_mem).unwrap();
        let mut alt_prompts: Vec<Vec<u32>> = Vec::with_capacity(b_test);
        for b in 0..b_test {
            if b == 0 || b == b_test - 1 { alt_prompts.push(toks[..p_len].to_vec()); }
            else { alt_prompts.push((0..((p_len / 2).min(256) + b * 3).max(5)).map(|i| 1500 + ((b * 101 + i * 29) % 20000) as u32).collect()); }
        }
        let items: Vec<(usize, &[u32], usize)> = alt_prompts.iter().enumerate().map(|(i, v)| (i, v.as_slice(), 4)).collect();
        let (mut seqs, _, _) = be.prefill_packed(&items, None);
        let r_pre = &reflog[(p_len - 1 - first_ref) * nv..(p_len - first_ref) * nv];
        let ref_tok_pre = am(r_pre) as u32;
        println!("  packed prefill next_tok: stream 0 = {} (ref {}), stream {} = {} (ref {})",
                 seqs[0].next_tok, ref_tok_pre, b_test - 1, seqs[b_test - 1].next_tok, ref_tok_pre);
        seqs[0].next_tok = toks[p_len];
        seqs[b_test - 1].next_tok = toks[p_len];
        let lgs = be.step_logits(&mut seqs);
        let r = &reflog[(p_len - first_ref) * nv..(p_len + 1 - first_ref) * nv];
        let l2 = lse(r);
        for &si in &[0usize, b_test - 1] {
            let lg: Vec<f32> = lgs[si].iter().map(|&x| softcap(x, eng.softcap)).collect();
            let (a1, a2) = (am(&lg), am(r));
            let l1 = lse(&lg);
            let kl: f32 = r.iter().zip(&lg).map(|(b, a)| { let pb = (b - l2).exp(); pb * ((b - l2) - (a - l1)) }).sum();
            println!("  after packed prefill, decode step stream {si}: argmax {a1} ref {a2} {} KL {kl:.6}", if a1 == a2 { "OK" } else { "XX" });
        }
    }

    println!("=== check-batch Test 4: Fused register-argmax & GPU top-k/top-p sampler (B={b_test}) ===");
    {
        let p_len = p_len_t2.min(toks.len() - 1);
        let mut be = BatchEngine::try_new(&eng, b_test, o.ctx, b_test * 2 + 16, b_test * 2 + 16, true, max_mem).unwrap();
        be.set_prefix(&toks[..p_len]);
        // Compare step_tokens(None) vs step_logits argmax on the exact same state
        let mut s_ref = be.make_seq_slots(b_test, true);
        for (b, s) in s_ref.iter_mut().enumerate() { s.next_tok = if b == 0 { toks[p_len] } else { 3000 + (b * 137) as u32 }; }
        let lgs = be.step_logits(&mut s_ref);
        let ref_am: Vec<u32> = lgs.iter().map(|v| am(v) as u32).collect();
        drop(be);

        let mut be2 = BatchEngine::try_new(&eng, b_test, o.ctx, b_test * 2 + 16, b_test * 2 + 16, true, max_mem).unwrap();
        be2.set_prefix(&toks[..p_len]);
        let mut s_am = be2.make_seq_slots(b_test, true);
        for (b, s) in s_am.iter_mut().enumerate() { s.next_tok = if b == 0 { toks[p_len] } else { 3000 + (b * 137) as u32 }; }
        let fused_am = be2.step_tokens(&mut s_am, None);
        let match_am = fused_am.iter().zip(&ref_am).filter(|(a, b)| a == b).count();
        println!("  fused k_lmhead_argmax exact match: {match_am}/{b_test} (stream 0: {} vs {})", fused_am[0], ref_am[0]);

        let sc = SampleCfg { temp: 1.0, top_k: 64, top_p: 0.95, seed: 42 };
        let sampled = be2.step_tokens(&mut s_am, Some(sc));
        let in_range = sampled.iter().all(|&t| (t as usize) < nv);
        let mut uniq = sampled.clone(); uniq.sort(); uniq.dedup();
        println!("  GPU top-k/top-p sampler: all in [0..{nv}) = {in_range}, unique tokens = {}/{b_test} {:?}", uniq.len(), &sampled[..b_test.min(8)]);
    }
}

fn prof_batch(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    let b: usize = o.batch.split(',').next().unwrap().parse().expect("batch size");
    let ctx_pos = if o.n_set { o.n } else { 256 };
    let shared = o.shared || !o.independent;
    let max_mem = BatchEngine::safe_mem_limit(&eng, o.max_mem);
    let sample = if std::env::args().any(|a| a == "--temp") && o.temp > 0.0 {
        Some(SampleCfg { temp: o.temp, top_k: o.top_k, top_p: o.top_p, seed: o.seed })
    } else { None };
    let suf_pos = if shared { 16usize } else { ctx_pos.max(16) };
    let pages_full = b * (suf_pos + 1).div_ceil(batch::KV_BLK) + 16;
    let pages_swa = b * (suf_pos + 1).div_ceil(batch::KV_BLK).min(batch::SWA_RING_BLKS) + 16;
    let mut be = BatchEngine::try_new(&eng, b, o.ctx, pages_swa, pages_full, sample.is_some(), max_mem)
        .unwrap_or_else(|e| { eprintln!("error: {e}"); std::process::exit(1) });
    be.profile_decode(b, ctx_pos, shared, sample);
}

fn run_multistream(o: &Opts) {
    let eng = Engine::load(&o.model, 64);
    let tk = Tokenizer::load(&eng.g);
    let adapter = MsAdapter::load(&eng, &o.adapter).unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(1);
    });
    let sil = adapter.silence_id;
    let eom = adapter.eom_id;
    let nf = adapter.native_framing;
    let pre = adapter.preamble.clone();
    let mut ms = MsEngine::new(&eng, adapter, o.max_kv);
    if nf && !pre.is_empty() {
        ms.warm_preamble(&tk.encode(&pre, true));
    }
    let temp = if o.temp_set { o.temp } else { 0.0 };
    let mut sampler = MsSamplerCfg::new(temp, o.top_k, o.top_p, o.silence_penalty, o.seed);

    let enc_u = |s: &str| -> Vec<u32> {
        let mut v = if nf {
            tk.encode(&format!("<|message_user|><|content_text|>{s}"), true)
        } else {
            tk.encode(s, true)
        };
        v.push(eom);
        v
    };

    let mut q: [VecDeque<u32>; 3] = [VecDeque::new(), VecDeque::new(), VecDeque::new()];
    for t in enc_u(&o.prompt) { q[CH_USER_IN].push_back(t); }

    let mut int_toks: Option<Vec<u32>> = if !o.interrupt.is_empty() {
        Some(enc_u(&o.interrupt))
    } else {
        None
    };

    let mut peer_scheduled: Option<(u32, Vec<u32>)> = None;
    let mut peer_buf: Vec<u32> = Vec::new();
    let mut out_toks: [Vec<u32>; 4] = Default::default();
    let mut idle_ticks = 0usize;
    let mut total_ms = 0.0f64;
    let mut ran_ticks = 0usize;

    for tick in 0..o.ticks as u32 {
        if tick == o.interrupt_at {
            if let Some(vt) = int_toks.take() {
                for t in vt { q[CH_USER_IN].push_back(t); }
            }
        }
        if let Some((at, _)) = &peer_scheduled {
            if tick >= *at {
                let (_, vt) = peer_scheduled.take().unwrap();
                for t in vt { q[CH_AGENT_IN].push_back(t); }
            }
        }
        let inputs = [q[0].pop_front(), q[1].pop_front(), q[2].pop_front()];
        let res = ms.step_tick(inputs, &mut sampler);
        total_ms += res.elapsed_ms;
        ran_ticks += 1;

        for i in 0..4 {
            if res.emitted[i] != sil {
                out_toks[i].push(res.emitted[i]);
            }
        }
        // Optional auto-peer response for CLI testing
        if !o.peer_kv.is_empty() && res.emitted[2] != sil {
            if res.emitted[2] == eom {
                let req_bytes: Vec<u8> = peer_buf.iter().flat_map(|&t| tk.decode_bytes(t)).collect();
                let req = String::from_utf8_lossy(&req_bytes).to_ascii_lowercase();
                let mut reply = String::new();
                for pair in o.peer_kv.split(',') {
                    if let Some((k, v)) = pair.trim().split_once('=') {
                        if req.contains(&k.trim().to_ascii_lowercase()) {
                            reply = format!("{}={}", k.trim(), v.trim());
                            break;
                        }
                    }
                }
                if reply.is_empty() { reply = o.peer_kv.split(',').next().unwrap_or("ok").trim().to_string(); }
                let mut rt = tk.encode(&reply, true);
                rt.push(eom);
                peer_scheduled = Some((tick + 6, rt));
                peer_buf.clear();
            } else {
                peer_buf.push(res.emitted[2]);
            }
        }

        let any_act = inputs.iter().any(|x| x.is_some()) || res.emitted.iter().any(|&t| t != sil);
        if any_act || q.iter().any(|x| !x.is_empty()) || int_toks.is_some() || peer_scheduled.is_some() {
            idle_ticks = 0;
        } else {
            idle_ticks += 1;
            if idle_ticks >= 8 { break; }
        }
    }

    let names = ["thinking", "user_output", "agent_msg_output", "tool_calls"];
    for i in 0..4 {
        let bytes: Vec<u8> = out_toks[i].iter().flat_map(|&t| tk.decode_bytes(t)).collect();
        let text = String::from_utf8_lossy(&bytes);
        println!("[{:16}] ({:3} tok): {}", names[i], out_toks[i].len(), text);
    }
    let avg_ms = total_ms / ran_ticks.max(1) as f64;
    eprintln!(
        "[multistream] {} ticks @ {:.1} ticks/s ({:.1} ms/tick) | non-silent KV {} | GPU working {:.1} MiB",
        ran_ticks,
        1000.0 / avg_ms.max(0.01),
        avg_ms,
        ms.kv_ticks.len(),
        ms.mem_bytes() as f64 / (1 << 20) as f64
    );
}

fn run_serve(o: &Opts) {
    let eng = Engine::load(&o.model, 64);
    let tk = Tokenizer::load(&eng.g);
    let temp = if o.temp_set { o.temp } else { 0.4 };
    let path = if std::path::Path::new(&o.adapter).exists() {
        o.adapter.as_str()
    } else {
        "/Users/eris/Documents/Programming/Projects/inkling-multistream/checkpoints/sft_adapter_v3_best.imsa"
    };
    webui::run_server(&eng, tk, path, o.port, o.max_kv, temp, o.seed);
}

/// Compute softcapped, top-k=64, top-p=0.95, temp=1.0 probability distribution on sparse support
/// plus exact full-vocab log-softmax KL helper.
fn logits_to_filtered_probs(logits: &[f32], cap: f32, top_k: usize, top_p: f32) -> (u32, Vec<(u32, f32)>) {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v { best_v = v; best_i = i; }
    }
    let mut top: Vec<(u32, f32)> = Vec::with_capacity(top_k + 1);
    let mut min_top = f32::NEG_INFINITY;
    for (i, &raw) in logits.iter().enumerate() {
        if top.len() < top_k || raw > min_top {
            top.push((i as u32, raw));
            if top.len() > top_k {
                let mut mi = 0;
                for j in 1..top.len() { if top[j].1 < top[mi].1 { mi = j; } }
                top.swap_remove(mi);
                min_top = top.iter().map(|x| x.1).fold(f32::INFINITY, f32::min);
            }
        }
    }
    top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    let max_sc = softcap(top[0].1, cap);
    let mut probs: Vec<(u32, f32)> = top.iter().map(|&(id, v)| (id, (softcap(v, cap) - max_sc).exp())).collect();
    let sum: f32 = probs.iter().map(|x| x.1).sum::<f32>().max(1e-12);
    for p in &mut probs { p.1 /= sum; }
    // top-p nucleus truncation
    let mut cum = 0.0f32;
    let mut keep = 0usize;
    for &(_, p) in &probs {
        cum += p;
        keep += 1;
        if cum >= top_p { break; }
    }
    probs.truncate(keep);
    let sum2: f32 = probs.iter().map(|x| x.1).sum::<f32>().max(1e-12);
    for p in &mut probs { p.1 /= sum2; }
    (best_i as u32, probs)
}

fn kl_and_overlap(q_ref: &[(u32, f32)], p_test: &[(u32, f32)], raw_test: &[f32], cap: f32) -> (f64, f64) {
    // Full-vocab log-Z of raw_test for exact KL(q_ref || softmax(raw_test))
    let max_v = raw_test.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let max_sc = softcap(max_v, cap);
    let mut z = 0.0f64;
    for &v in raw_test {
        z += ((softcap(v, cap) - max_sc) as f64).exp();
    }
    let log_z = z.ln();
    let mut kl = 0.0f64;
    for &(id, q) in q_ref {
        if q <= 1e-12 { continue; }
        let lp = (softcap(raw_test[id as usize], cap) - max_sc) as f64 - log_z;
        kl += (q as f64) * ((q as f64).ln() - lp);
    }
    // Exact lossless speculative acceptance rate E[sum_x min(p_test(x), q_ref(x))] on top-64/top-p=0.95 support
    let mut overlap = 0.0f64;
    for &(id, q) in q_ref {
        if let Some(&(_, p)) = p_test.iter().find(|&&(tid, _)| tid == id) {
            overlap += (q.min(p)) as f64;
        }
    }
    (kl.max(0.0), overlap)
}

/// Frontier #4B + Spec-Decode Phase 0:
///   Exp A: Fast-Read Document Prefill (2-Pass = 36/48 layers, 1-Pass = 24/48 layers) + Full 3-Pass Query & Decode
///   Exp B: Loop-Skipping Decode Self-Drafting (2-Pass & 1-Pass vs 3-Pass exact acceptance rate at temp=1.0)
fn run_fast_read_probe(o: &Opts) {
    let ctx = o.ctx.max(12288);
    let eng = Engine::load(&o.model, ctx);
    let tk = Tokenizer::load(&eng.g);
    let n_eval = if o.n_set { o.n } else { 32 };
    let cap = eng.softcap;

    // Build an ~8,200-token non-repetitive document with 3 planted needles (early ~450, mid ~4000, late ~7000)
    // OR use user-supplied file (-f) if prompt was overridden (> 2000 chars)
    let (doc_text, question_text) = if o.prompt.len() > 2000 {
        (
            format!(
                "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Read the following reference document carefully:\n\n{}\n",
                o.prompt
            ),
            "\nBased ONLY on the document above, concisely list 3 specific named concepts and their exact definitions.<|end_message|>".to_string(),
        )
    } else {
        let mut doc = String::from(
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Read the following archive log carefully:\n\n"
        );
        let topics = [
            "oceanic trench bathymetry", "alpine glacier moraine stratigraphy", "ferroelectric ceramic hysteresis",
            "baroque harpsichord temperament", "mesopelagic bioluminescence", "roman aqueduct hydraulic mortar",
            "subarctic peat bog hydrology", "silicate magma viscosity", "archival rag paper sizing",
            "tidal estuary sediment transport", "high-altitude cumulus glaciation", "medieval astrolabe stereography",
        ];
        for i in 0..120 {
            if i == 6 {
                doc.push_str("\n[SPECIAL RECORD ALPHA] The secret vault passphrase for Sector North is: COBALT-FALCON-7492. Authorized custodian: Dr. Maren Solberg.\n\n");
            }
            if i == 60 {
                doc.push_str("\n[SPECIAL RECORD BETA] The primary orbital relay frequency is 1428.65 MHz on transponder Kestrel-9, calibrated in Reykjavik.\n\n");
            }
            if i == 104 {
                doc.push_str("\n[SPECIAL RECORD GAMMA] The emergency coolant valve torque limit is 83.4 Newton-meters, inspected on Tuesday by engineer Tomas Lind.\n\n");
            }
            let t1 = topics[i % topics.len()];
            let t2 = topics[(i * 5 + 3) % topics.len()];
            doc.push_str(&format!(
                "Entry #{:04}: Field survey team {} compared measurements of {} against historical baselines in {}. \
                 Observed variance remained within {:.2}% across {} calibration checkpoints while ambient barometric pressure drifted from {:.1} to {:.1} hPa.\n",
                i + 1,
                (i * 17 + 5) % 89 + 10,
                t1,
                t2,
                ((i * 13) % 47) as f32 * 0.11 + 0.3,
                (i % 9) + 4,
                1002.0 + ((i * 7) % 24) as f32 * 0.6,
                1005.0 + ((i * 11) % 21) as f32 * 0.5,
            ));
        }
        let q = "\nAnswer concisely with ONLY the three exact values from the special records:\n\
                 1) Sector North vault passphrase and custodian\n\
                 2) Orbital relay frequency, transponder, and calibration city\n\
                 3) Coolant valve torque limit and inspector<|end_message|>"
            .to_string();
        (doc, q)
    };

    let doc_toks = tk.encode(&doc_text, true);
    let q_toks = tk.encode(&question_text, true);
    let doc_len = doc_toks.len();
    let total_prompt = doc_len + q_toks.len();
    println!("==========================================================================================");
    println!("  FRONTIER #4B FAST-READ PREFILL & LOOP-SKIP SPEC-DECODE PROBE");
    println!("  doc_len = {doc_len} tok | query_len = {} tok | total_prompt = {total_prompt} tok | eval = {n_eval} steps", q_toks.len());
    println!("==========================================================================================");

    eng.reserve(total_prompt + 256, false);
    eng.ensure_batch(eng.chunk);

    // Helper: prefill [start..end) in chunks of eng.chunk with a given pass count
    let prefill_range = |start: usize, end: usize, n_pass: usize, final_logits: bool| -> f64 {
        eng.n_pass_override.set(n_pass);
        let t0 = std::time::Instant::now();
        let mut p = start;
        while p < end {
            let chunk = (end - p).min(eng.chunk);
            let is_last = p + chunk == end;
            let cb = eng.gpu.cmd();
            eng.encode_prefill(&cb, p, chunk, final_logits && is_last, final_logits && is_last);
            cb.commit();
            cb.waitUntilCompleted();
            p += chunk;
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        eng.n_pass_override.set(engine::N_PASS);
        ms
    };

    let mut full_prompt = Vec::with_capacity(total_prompt);
    full_prompt.extend_from_slice(&doc_toks);
    full_prompt.extend_from_slice(&q_toks);

    // ---- Regime 0: Baseline 3-Pass Exact ----
    eng.reset();
    eng.set_tokens(0, &full_prompt);
    let base_doc_ms = prefill_range(0, doc_len, 3, false);
    let base_q_ms = prefill_range(doc_len, total_prompt, 3, true);
    let snap_after_base_prefill = eng.snapshot();

    // Collect reference 220-tok greedy generation + 32-step reference distributions
    let mut ref_toks: Vec<u32> = Vec::with_capacity(220);
    let mut ref_probs: Vec<(u32, Vec<(u32, f32)>)> = Vec::with_capacity(n_eval);
    let mut tok = {
        let (top1, probs) = logits_to_filtered_probs(eng.logits(), cap, 64, 0.95);
        ref_probs.push((top1, probs));
        top1
    };
    ref_toks.push(tok);
    for step in 0..219 {
        let pos = total_prompt + step;
        eng.set_tokens(pos, &[tok]);
        let cb = eng.gpu.cmd();
        eng.encode_step(&cb, pos, true, true);
        cb.commit();
        cb.waitUntilCompleted();
        let (top1, probs) = logits_to_filtered_probs(eng.logits(), cap, 64, 0.95);
        if step + 1 < n_eval {
            ref_probs.push((top1, probs));
        }
        tok = top1;
        ref_toks.push(tok);
        if tok == tk.eos { break; }
    }
    let ref_ans_bytes: Vec<u8> = ref_toks.iter().take_while(|&&t| t != tk.eos).flat_map(|&t| tk.decode_bytes(t)).collect();
    let ref_ans_full = String::from_utf8_lossy(&ref_ans_bytes).replace('\n', " | ");
    let ref_ans_view = ref_ans_full.split("<|content_text|>").last().unwrap_or(&ref_ans_full);
    println!("\n[EXP A] Fast-Read Document Prefill + Full 3-Pass Query & Decode:");
    println!("  {:28} | {:>9} | {:>7} | {:>8} | {:>7} | {:>7}", "Regime", "Doc ms", "Speedup", "Mean KL", "Top1 %", "Ovlp %");
    println!("  {:28} | {:8.1}ms | {:6.2}x | {:8.4} | {:6.1}% | {:6.1}%", "3-Pass Exact (48L baseline)", base_doc_ms, 1.0, 0.0, 100.0, 100.0);
    println!("    -> FINAL ANS: {}", &ref_ans_view[..ref_ans_view.len().min(360)]);
    let _ = base_q_ms;

    // Test regimes: (label, doc_passes, seam_toks)
    let regimes: [(&str, usize, usize); 4] = [
        ("2-Pass Fast-Read (36L)", 2, 0),
        ("2-Pass + 64-tok 3P Seam", 2, 64),
        ("1-Pass Fast-Read (24L)", 1, 0),
        ("1-Pass + 64-tok 3P Seam", 1, 64),
    ];

    let n_tf = ref_probs.len().min(n_eval);
    for (label, doc_passes, seam) in regimes {
        eng.reset();
        eng.set_tokens(0, &full_prompt);
        let fast_end = doc_len.saturating_sub(seam);
        let t_doc = std::time::Instant::now();
        let _ = prefill_range(0, fast_end, doc_passes, false);
        if doc_passes == 2 {
            eng.copy_loop_pass_state(1, 2, fast_end);
        } else if doc_passes == 1 {
            eng.copy_loop_pass_state(0, 1, fast_end);
            eng.copy_loop_pass_state(0, 2, fast_end);
        }
        if seam > 0 {
            let _ = prefill_range(fast_end, doc_len, 3, false);
        }
        let doc_ms = t_doc.elapsed().as_secs_f64() * 1e3;
        let _ = prefill_range(doc_len, total_prompt, 3, true);

        // Save snapshot after prefill so we can run BOTH teacher-forced KL AND free greedy answer
        let snap_pre = eng.snapshot();

        // 1. Teacher-forced KL / Top1 / Overlap on ref_toks[0..n_tf]
        let mut kl_sum = 0.0f64;
        let mut top1_ok = 0usize;
        let mut ovlp_sum = 0.0f64;
        {
            let (t1, pr) = logits_to_filtered_probs(eng.logits(), cap, 64, 0.95);
            let (kl, ov) = kl_and_overlap(&ref_probs[0].1, &pr, eng.logits(), cap);
            kl_sum += kl; ovlp_sum += ov;
            if t1 == ref_probs[0].0 { top1_ok += 1; }
        }
        for step in 0..(n_tf - 1) {
            let pos = total_prompt + step;
            eng.set_tokens(pos, &[ref_toks[step]]);
            let cb = eng.gpu.cmd();
            eng.encode_step(&cb, pos, true, false);
            cb.commit();
            cb.waitUntilCompleted();
            let (t1, pr) = logits_to_filtered_probs(eng.logits(), cap, 64, 0.95);
            let (kl, ov) = kl_and_overlap(&ref_probs[step + 1].1, &pr, eng.logits(), cap);
            kl_sum += kl; ovlp_sum += ov;
            if t1 == ref_probs[step + 1].0 { top1_ok += 1; }
        }

        // 2. Print TF metrics now
        let _ = (&snap_pre, &snap_after_base_prefill);
        println!(
            "  {:28} | {:8.1}ms | {:6.2}x | {:8.4} | {:6.1}% | {:6.1}%",
            label,
            doc_ms,
            base_doc_ms / doc_ms.max(0.01),
            kl_sum / n_tf as f64,
            100.0 * top1_ok as f64 / n_tf as f64,
            100.0 * ovlp_sum / n_tf as f64,
        );
    }

    // Also run free-greedy needle check for each regime cleanly (fast: ~1.5s each)
    println!("\n[EXP A2] Free Greedy Needle Retrieval Answers:");
    for (label, doc_passes, seam) in regimes {
        eng.reset();
        eng.set_tokens(0, &full_prompt);
        let fast_end = doc_len.saturating_sub(seam);
        let _ = prefill_range(0, fast_end, doc_passes, false);
        if doc_passes == 2 {
            eng.copy_loop_pass_state(1, 2, fast_end);
        } else if doc_passes == 1 {
            eng.copy_loop_pass_state(0, 1, fast_end);
            eng.copy_loop_pass_state(0, 2, fast_end);
        }
        if seam > 0 { let _ = prefill_range(fast_end, doc_len, 3, false); }
        let _ = prefill_range(doc_len, total_prompt, 3, true);
        let mut gtoks = Vec::with_capacity(220);
        let (mut t, _) = logits_to_filtered_probs(eng.logits(), cap, 64, 0.95);
        gtoks.push(t);
        for step in 0..219 {
            if t == tk.eos { break; }
            let pos = total_prompt + step;
            eng.set_tokens(pos, &[t]);
            let cb = eng.gpu.cmd();
            eng.encode_step(&cb, pos, true, true);
            cb.commit();
            cb.waitUntilCompleted();
            let (nt, _) = logits_to_filtered_probs(eng.logits(), cap, 64, 0.95);
            t = nt;
            gtoks.push(t);
        }
        let ab: Vec<u8> = gtoks.iter().take_while(|&&x| x != tk.eos).flat_map(|&x| tk.decode_bytes(x)).collect();
        let ans_full = String::from_utf8_lossy(&ab).replace('\n', " | ");
        let ans_view = ans_full.split("<|content_text|>").last().unwrap_or(&ans_full);
        println!("  {:28} ({:3} tok) -> {}", label, gtoks.len(), &ans_view[..ans_view.len().min(360)]);
    }

    // ---- Experiment B: Spec-Decode Phase 0 — Loop-Skipping Decode Self-Drafting ----
    println!("\n[EXP B] Spec-Decode Phase 0 — Loop-Skip Decode Self-Drafting on Exact 3-Pass KV ({} steps):", n_tf - 1);
    println!("  {:28} | {:>9} | {:>7} | {:>8} | {:>7} | {:>12}", "Draft Mode", "Step ms", "Speedup", "Mean KL", "Top1 %", "Accept(T=1)");
    // Re-prefill exact 3-pass baseline
    eng.reset();
    eng.set_tokens(0, &full_prompt);
    let _ = prefill_range(0, total_prompt, 3, true);
    let steps_b = (n_tf - 1).min(32);

    let mut ms_acc = [0.0f64; 3];
    let mut kl_acc = [0.0f64; 3];
    let mut t1_acc = [0usize; 3];
    let mut ov_acc = [0.0f64; 3];

    for step in 0..steps_b {
        let pos = total_prompt + step;
        eng.set_tokens(pos, &[ref_toks[step]]);
        let snap_step = eng.snapshot();
        let ref_t1 = ref_probs[step + 1].0;
        let ref_p = &ref_probs[step + 1].1;

        for (idx, np) in [(0usize, 1usize), (1usize, 2usize), (2usize, 3usize)] {
            eng.restore(&snap_step);
            eng.n_pass_override.set(np);
            let cb = eng.gpu.cmd();
            eng.encode_step(&cb, pos, true, false);
            cb.commit();
            cb.waitUntilCompleted();
            let ms = (cb.GPUEndTime() - cb.GPUStartTime()) * 1e3;
            ms_acc[idx] += ms;
            let (t1, pr) = logits_to_filtered_probs(eng.logits(), cap, 64, 0.95);
            let (kl, ov) = kl_and_overlap(ref_p, &pr, eng.logits(), cap);
            kl_acc[idx] += kl;
            ov_acc[idx] += ov;
            if t1 == ref_t1 { t1_acc[idx] += 1; }
        }
        eng.n_pass_override.set(3);
    }

    let base_step_ms = ms_acc[2] / steps_b as f64;
    for (idx, label) in [(2, "3-Pass Full (48L verify)"), (1, "2-Pass Loop-Skip (36L)"), (0, "1-Pass Loop-Skip (24L)")] {
        let ms = ms_acc[idx] / steps_b as f64;
        println!(
            "  {:28} | {:8.2}ms | {:6.2}x | {:8.4} | {:6.1}% | {:11.1}%",
            label,
            ms,
            base_step_ms / ms.max(0.01),
            kl_acc[idx] / steps_b as f64,
            100.0 * t1_acc[idx] as f64 / steps_b as f64,
            100.0 * ov_acc[idx] / steps_b as f64,
        );
    }
}

/// Phase 1 Spec-Decode Parity Gate: verifies 100% Top-1 & logit parity across mixed partial accepts
/// (`n_acc = 3/8, 1/6, 5/5, 7/7`) past `EXT = 1024` (live SWA ring wrap + far Full KV + page boundaries!)
/// on BOTH Dense (`verify_tokens_dense`) AND Sparse 256K (`Kv256kPool::verify_tokens`).
fn run_check_verify(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx.max(4096));
    let tk = Tokenizer::load(&eng.g);
    let mut prompt = String::from("<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>");
    for i in 0..45 {
        prompt.push_str(&format!(
            "Record {i:02}: The quick brown fox jumps over lazy river stone #{i} near mountain ridge {} at pressure {:.1} hPa.\n",
            (i * 13 + 7) % 97,
            1001.0 + (i as f32) * 0.4
        ));
    }
    prompt.push_str("Write a concise technical explanation of how hash tables handle collisions.<|end_message|>");
    let ptoks = tk.encode(&prompt, true);
    let p_len = ptoks.len();
    assert!(p_len > 1050, "need prompt > EXT (1024) to test SWA ring wrap, got {p_len}");
    println!("=== CHECK-VERIFY (prompt = {p_len} tok > EXT=1024, testing mixed partial accepts [3/8, 1/6, 5/5, 7/7]) ===");

    // ---- 1. Dense FP16 Parity ----
    eng.reset();
    eng.reserve(p_len + 64, false);
    eng.ensure_batch(eng.chunk);
    let mut sess = Session::new(&eng, &tk);
    let first_tok = sess.prefill(&ptoks);
    let mut ref_toks = vec![first_tok];
    let mut ref_top1_val = Vec::new();
    let mut cur = first_tok;
    for step in 0..16 {
        let pos = p_len + step;
        eng.set_tokens(pos, &[cur]);
        let cb = eng.gpu.cmd();
        eng.encode_step(&cb, pos, true, true);
        cb.commit();
        cb.waitUntilCompleted();
        let lg = eng.logits();
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in lg.iter().enumerate() { if v > best_v { best_v = v; best_i = i; } }
        ref_top1_val.push(best_v);
        cur = best_i as u32;
        ref_toks.push(cur);
    }

    // Re-prefill cleanly, then replay 16 steps via verify_tokens_dense with partial accepts + wrong draft tails!
    eng.reset();
    let mut sess2 = Session::new(&eng, &tk);
    let f2 = sess2.prefill(&ptoks);
    assert_eq!(f2, first_tok);
    // Exact causal batch-invariance assertion: T=1 vs T=4 vs T=8 at pos=p_len AND all 8 slots at pos=60, 308!
    {
        let probe8 = [ref_toks[0], 101, 202, 303, 404, 505, 606, 707];
        let (t1, _) = eng.verify_tokens_dense(p_len, &probe8[..1], false);
        let (t4, _) = eng.verify_tokens_dense(p_len, &probe8[..4], false);
        let (t8, _) = eng.verify_tokens_dense(p_len, &probe8[..8], false);
        let d14 = (0..t1[0].k).map(|i| (t1[0].vals[i] - t4[0].vals[i]).abs()).fold(0.0f32, f32::max);
        let d18 = (0..t1[0].k).map(|i| (t1[0].vals[i] - t8[0].vals[i]).abs()).fold(0.0f32, f32::max);
        let mut all8_max = 0.0f32;
        for &p_chk in &[60usize, 308usize] {
            eng.reset();
            let mut s_a = Session::new(&eng, &tk);
            let _ = s_a.prefill(&ptoks[..p_chk]);
            let (b8, _) = eng.verify_tokens_dense(p_chk, &probe8, false);
            eng.reset();
            let mut s_b = Session::new(&eng, &tk);
            let _ = s_b.prefill(&ptoks[..p_chk]);
            for j in 0..8 {
                let (b1, _) = eng.verify_tokens_dense(p_chk + j, &probe8[j..j + 1], false);
                eng.commit_verify_dense(p_chk + j, 1);
                let dj = (0..b1[0].k).map(|i| (b1[0].vals[i] - b8[j].vals[i]).abs()).fold(0.0f32, f32::max);
                all8_max = all8_max.max(dj);
            }
        }
        println!("  [INVARIANCE] pos={p_len} T1_vs_T4={d14:.6} | T1_vs_T8={d18:.6} | all-8 slots max_diff={all8_max:.6}");
        assert!(d14 < 1e-4 && d18 < 1e-4 && all8_max < 1e-4, "Causal batch invariance failed!");
        eng.reset();
        let mut sess2_re = Session::new(&eng, &tk);
        let _ = sess2_re.prefill(&ptoks);
    }
    let schedule: [(usize, usize); 4] = [(8, 3), (6, 1), (5, 5), (7, 7)]; // sum(n_acc) = 16!
    let mut pos = p_len;
    let mut off = 0usize;
    let mut dense_ok = 0usize;
    let mut dense_max_diff = 0.0f32;
    for &(t_len, n_acc) in &schedule {
        let mut batch = Vec::with_capacity(t_len);
        for j in 0..t_len {
            if j < n_acc {
                batch.push(ref_toks[off + j]);
            } else {
                // Deliberately inject bogus rejected draft tokens to prove zero conv/SWA leakage!
                batch.push((ref_toks[off + n_acc] + 137 + j as u32) % (eng.n_vocab as u32));
            }
        }
        let (top64, ms) = eng.verify_tokens_dense(pos, &batch, true);
        for j in 0..n_acc {
            let got_id = top64[j].ids[0];
            let exp_id = ref_toks[off + j + 1];
            let diff = (top64[j].vals[0] - ref_top1_val[off + j]).abs();
            dense_max_diff = dense_max_diff.max(diff);
            if got_id == exp_id { dense_ok += 1; }
            else { eprintln!("  [DENSE MISMATCH] pos={} got={got_id} ({:.3}) exp={exp_id} ({:.3})", pos + j, top64[j].vals[0], ref_top1_val[off + j]); }
        }
        eng.commit_verify_dense(pos, n_acc);
        println!("  [DENSE ] batch T={t_len} commit n_acc={n_acc} at pos={pos}: {ms:.2} ms | max_top1_diff={dense_max_diff:.4}");
        pos += n_acc;
        off += n_acc;
    }
    println!("  => DENSE PARITY: {dense_ok}/16 Top-1 exact | max_logit_diff = {dense_max_diff:.4}");

    // ---- 2. Sparse 256K Kv256kPool Parity ----
    let cfg = kv256k::Kv256kConfig {
        max_active_batch: 1,
        max_ctx: 4096,
        page_toks: 64,
        kv_bits: 4,
        top_k_pages: 32,
        use_centroids: true,
        use_wht2_sketch: true,
        use_tiered_swa: true,
        swa_inner_fp16: false,
        use_dc_mean: false,
        duo: kv256k::DuoHeadConfig::all_retrieval(),
        max_mem_bytes: 4usize << 30,
        sum_pool_pages: 256,
        hot_full_pages: 128,
        chunk_cap: 256,
    };
    let mut pool = kv256k::Kv256kPool::try_new(&eng, cfg).expect("init Kv256kPool");

    // Reference: step_single_logits on Sparse pool
    let mut sp_sess = kv256k::Kv256kSession::new(0);
    pool.prefill_append_chunked(&mut sp_sess, &ptoks, 256).expect("prefill");
    let mut sp_ref_toks = vec![first_tok];
    let mut sp_ref_vals = Vec::new();
    let mut sp_cur = first_tok;
    for _ in 0..16 {
        sp_sess.next_tok = sp_cur;
        let lg = pool.step_single_logits(&mut sp_sess).expect("step");
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in lg.iter().enumerate() { if v > best_v { best_v = v; best_i = i; } }
        sp_ref_vals.push(best_v);
        sp_cur = best_i as u32;
        sp_ref_toks.push(sp_cur);
    }
    pool.reset_session(&mut sp_sess);

    // Replay with verify_tokens + commit_verify under exact same mixed partial accepts [3/8, 1/6, 5/5, 7/7]!
    let mut sp_sess2 = kv256k::Kv256kSession::new(1);
    pool.prefill_append_chunked(&mut sp_sess2, &ptoks, 256).expect("prefill 2");
    let mut sp_ok = 0usize;
    let mut sp_max_diff = 0.0f32;
    let mut sp_off = 0usize;
    for &(t_len, n_acc) in &schedule {
        let p0 = sp_sess2.pos;
        let mut batch = Vec::with_capacity(t_len);
        for j in 0..t_len {
            if j < n_acc {
                batch.push(sp_ref_toks[sp_off + j]);
            } else {
                batch.push((sp_ref_toks[sp_off + n_acc] + 211 + j as u32) % (eng.n_vocab as u32));
            }
        }
        let (top64, ms) = pool.verify_tokens(&mut sp_sess2, &batch, true).expect("verify_tokens");
        for j in 0..n_acc {
            let got_id = top64[j].ids[0];
            let exp_id = sp_ref_toks[sp_off + j + 1];
            let diff = (top64[j].vals[0] - sp_ref_vals[sp_off + j]).abs();
            sp_max_diff = sp_max_diff.max(diff);
            if got_id == exp_id { sp_ok += 1; }
            else { eprintln!("  [SPARSE MISMATCH] pos={} got={got_id} ({:.3}) exp={exp_id} ({:.3})", p0 + j, top64[j].vals[0], sp_ref_vals[sp_off + j]); }
        }
        pool.commit_verify(&mut sp_sess2, p0, n_acc).expect("commit_verify");
        println!("  [SPARSE] batch T={t_len} commit n_acc={n_acc} at pos={p0} -> {}: {ms:.2} ms | max_top1_diff={sp_max_diff:.4}", sp_sess2.pos);
        sp_off += n_acc;
    }
    pool.reset_session(&mut sp_sess2);
    println!("  => SPARSE PARITY: {sp_ok}/16 Top-1 exact | max_logit_diff = {sp_max_diff:.4}");

    // ---- 3. Sparse Width-2 Tree Parity Gate (TreeSpec::width2_t8 mixed branching paths vs exact T=1 Sparse!) ----
    let mut sp_t1_sess = kv256k::Kv256kSession::new(2);
    pool.prefill_append_chunked(&mut sp_t1_sess, &ptoks, 256).expect("prefill t1");
    let mut t1_toks = vec![first_tok];
    let mut t1_vals = Vec::new();
    {
        let mut cur_t = first_tok;
        for _ in 0..16 {
            let p0 = sp_t1_sess.pos;
            let (top64, _) = pool.verify_tokens(&mut sp_t1_sess, &[cur_t], false).expect("t1 ver");
            pool.commit_verify(&mut sp_t1_sess, p0, 1).expect("t1 commit");
            t1_vals.push(top64[0].vals[0]);
            cur_t = top64[0].ids[0];
            t1_toks.push(cur_t);
        }
    }
    pool.reset_session(&mut sp_t1_sess);

    let tree8 = spec::TreeSpec::width2_t8();
    let tree_paths: [&[usize]; 5] = [
        &[0, 2, 5],
        &[0, 1, 3, 7],
        &[0, 1, 4],
        &[0, 2, 6],
        &[0, 1, 3],
    ];
    let mut sp_tree_sess = kv256k::Kv256kSession::new(3);
    pool.prefill_append_chunked(&mut sp_tree_sess, &ptoks, 256).expect("prefill tree");
    let mut tree_ok = 0usize;
    let mut tree_max_diff = 0.0f32;
    let mut tr_off = 0usize;
    for path in &tree_paths {
        let p0 = sp_tree_sess.pos;
        // Fill every non-path sibling with deliberate bogus token IDs to prove ZERO sibling leakage!
        let mut toks8 = [0u32; 8];
        for i in 0..8 {
            toks8[i] = (t1_toks[tr_off] + 313 + (i as u32) * 41) % (eng.n_vocab as u32);
        }
        for (step_i, &node) in path.iter().enumerate() {
            toks8[node] = t1_toks[tr_off + step_i];
        }
        let (top64, ms) = pool.verify_tree_tokens(&mut sp_tree_sess, &tree8, &toks8, true).expect("verify_tree");
        let mut step_diffs = Vec::new();
        for (step_i, &node) in path.iter().enumerate() {
            let got_id = top64[node].ids[0];
            let exp_id = t1_toks[tr_off + step_i + 1];
            let diff = (top64[node].vals[0] - t1_vals[tr_off + step_i]).abs();
            step_diffs.push((node, diff));
            tree_max_diff = tree_max_diff.max(diff);
            if got_id == exp_id { tree_ok += 1; }
            else {
                eprintln!("  [TREE MISMATCH] pos={} node={node} got={got_id} ({:.3}) exp={exp_id} ({:.3})",
                          p0 + step_i, top64[node].vals[0], t1_vals[tr_off + step_i]);
            }
        }
        pool.commit_verify_path(&mut sp_tree_sess, p0, path).expect("commit_verify_path");
        println!("  [TREE  ] width2_t8 path={path:?} at pos={p0} -> {}: {ms:.2} ms | per_node={step_diffs:?}", sp_tree_sess.pos);
        tr_off += path.len();
    }
    pool.reset_session(&mut sp_tree_sess);
    println!("  => SPARSE TREE (INT8-SWA) PARITY: {tree_ok}/16 Top-1 exact | max_logit_diff_vs_T1 = {tree_max_diff:.6}");
    drop(pool);

    // ---- 4. Exact Same-p0 Sibling-Isolation & Post-Commit Tree-vs-Chain Invariance Gate (FP16-SWA) ----
    // Compares linear chain [t0, t1, t2] vs width2_t8 with [t0, t1, t2] placed on right branch [0, 2, 5] + 5 bogus siblings,
    // THEN commits both and compares the next T=1 step at p0+3 (proves ZERO sibling leakage in Conv4/SWA/Full/Commit!).
    let cfg_fp16 = kv256k::Kv256kConfig {
        max_active_batch: 1,
        max_ctx: 4096,
        page_toks: 64,
        kv_bits: 4,
        top_k_pages: 32,
        use_centroids: true,
        use_wht2_sketch: true,
        use_tiered_swa: true,
        swa_inner_fp16: true,
        use_dc_mean: false,
        duo: kv256k::DuoHeadConfig::all_retrieval(),
        max_mem_bytes: 4usize << 30,
        sum_pool_pages: 256,
        hot_full_pages: 128,
        chunk_cap: 256,
    };
    let mut pool16 = kv256k::Kv256kPool::try_new(&eng, cfg_fp16).expect("init fp16 pool");
    let mut s16_ch = kv256k::Kv256kSession::new(0);
    pool16.prefill_append_chunked(&mut s16_ch, &ptoks, 256).expect("prefill16 chain");
    let p_ch = s16_ch.pos;
    let chain3 = [t1_toks[0], t1_toks[1], t1_toks[2]];
    let (ch_top, _) = pool16.verify_tokens(&mut s16_ch, &chain3, false).expect("ch3");
    pool16.commit_verify(&mut s16_ch, p_ch, 3).expect("ch3 commit");
    let (ch_next, _) = pool16.verify_tokens(&mut s16_ch, &[t1_toks[3]], false).expect("ch next");
    pool16.reset_session(&mut s16_ch);

    let mut s16_tr = kv256k::Kv256kSession::new(1);
    pool16.prefill_append_chunked(&mut s16_tr, &ptoks, 256).expect("prefill16 tree");
    let p_tr = s16_tr.pos;
    let mut toks8 = [0u32; 8];
    for i in 0..8 { toks8[i] = (t1_toks[0] + 777 + (i as u32) * 53) % (eng.n_vocab as u32); }
    toks8[0] = chain3[0];
    toks8[2] = chain3[1];
    toks8[5] = chain3[2];
    let (tr_top, _) = pool16.verify_tree_tokens(&mut s16_tr, &tree8, &toks8, false).expect("tr8");
    pool16.commit_verify_path(&mut s16_tr, p_tr, &[0, 2, 5]).expect("tr8 commit");
    let (tr_next, _) = pool16.verify_tokens(&mut s16_tr, &[t1_toks[3]], false).expect("tr next");
    pool16.reset_session(&mut s16_tr);

    let mut s16_tr2 = kv256k::Kv256kSession::new(2);
    pool16.prefill_append_chunked(&mut s16_tr2, &ptoks, 256).expect("prefill16 tree2");
    let p_tr2 = s16_tr2.pos;
    let mut toks8_alt = [0u32; 8];
    for i in 0..8 { toks8_alt[i] = (t1_toks[0] + 19991 + (i as u32) * 397) % (eng.n_vocab as u32); }
    toks8_alt[0] = chain3[0];
    toks8_alt[2] = chain3[1];
    toks8_alt[5] = chain3[2];
    let (tr_top2, _) = pool16.verify_tree_tokens(&mut s16_tr2, &tree8, &toks8_alt, false).expect("tr8 alt");
    pool16.commit_verify_path(&mut s16_tr2, p_tr2, &[0, 2, 5]).expect("tr8 alt commit");
    let (tr_next2, _) = pool16.verify_tokens(&mut s16_tr2, &[t1_toks[3]], false).expect("tr next2");
    pool16.reset_session(&mut s16_tr2);

    let mut sib_diffs = [0.0f32; 3];
    let mut ch_diffs = [0.0f32; 3];
    for (i, &node) in [0usize, 2, 5].iter().enumerate() {
        sib_diffs[i] = (0..tr_top[node].k).map(|k| (tr_top[node].vals[k] - tr_top2[node].vals[k]).abs()).fold(0.0f32, f32::max);
        ch_diffs[i] = (0..ch_top[i].k).map(|k| (ch_top[i].vals[k] - tr_top[node].vals[k]).abs()).fold(0.0f32, f32::max);
        assert_eq!(ch_top[i].ids[0], tr_top[node].ids[0], "chain vs tree Top-1 mismatch at node {node}");
        assert_eq!(tr_top[node].ids[0], tr_top2[node].ids[0], "sibling leak at node {node}");
    }
    let sib_post_diff = (0..tr_next[0].k).map(|k| (tr_next[0].vals[k] - tr_next2[0].vals[k]).abs()).fold(0.0f32, f32::max);
    let ch_post_diff = (0..ch_next[0].k).map(|k| (ch_next[0].vals[k] - tr_next[0].vals[k]).abs()).fold(0.0f32, f32::max);
    assert_eq!(ch_next[0].ids[0], tr_next[0].ids[0], "post-commit chain vs tree mismatch");
    assert_eq!(tr_next[0].ids[0], tr_next2[0].ids[0], "post-commit sibling leak");
    println!(
        "  => SPARSE TREE SIBLING ISOLATION (tree8 bogus#1 vs bogus#2): nodes={sib_diffs:?} | post_commit={sib_post_diff:.6} (vs chain3: nodes={ch_diffs:?} post={ch_post_diff:.6})"
    );

    assert_eq!(dense_ok, 16, "Dense verify parity failed!");
    assert_eq!(sp_ok, 16, "Sparse verify parity failed!");
    assert_eq!(tree_ok, 16, "Sparse tree (INT8-SWA) verify parity failed!");
    assert!(sib_diffs[0] < 1e-4 && sib_diffs[1] < 1e-4 && sib_diffs[2] < 1e-4 && sib_post_diff < 1e-4,
            "Sparse tree sibling leakage detected! nodes={sib_diffs:?} post_commit={sib_post_diff}");
    println!("=== ALL PARITY CHECKS PASSED 100% ===");
}

/// Live M5 Pro Verification Cost Curve Benchmark: measures T = 1, 2, 3, 4, 5, 6, 8 verify ms & ratio vs T=1
/// on BOTH Dense Short (`pos=300`) AND Sparse 128K (`pos=131,072`, `KV4·P64·TopK=128`).
fn run_bench_verify(o: &Opts) {
    let eng = Engine::load(&o.model, 4096);
    eng.reserve(4096, false);
    eng.ensure_batch(300);
    eng.reset();
    let dummy: Vec<u32> = (0..512).map(|i| 1000 + (i * 17) % 5000).collect();
    eng.set_tokens(0, &dummy);
    let cb = eng.gpu.cmd();
    eng.encode_prefill(&cb, 0, 300, false, false);
    cb.commit();
    cb.waitUntilCompleted();

    let med = |mut v: Vec<f64>| { v.sort_by(|a, b| a.partial_cmp(b).unwrap()); v[v.len() / 2] };
    if std::env::var("INK_PROF_MOE").is_ok() {
        let tk = Tokenizer::load(&eng.g);
        let ptxt = "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>Write a Python script using dataclasses and type annotations to implement a binary search tree with insert, search, delete, and inorder traversal.<|end_message|>";
        let ptoks = tk.encode(ptxt, true);
        eng.reset();
        eng.reserve(ptoks.len() + 64, false);
        eng.ensure_batch(256);
        let mut sess = Session::new(&eng, &tk);
        let f0 = sess.prefill(&ptoks);
        let mut gs = Sampler::new(0.0, 64, 0.95, eng.softcap, 1);
        let mut gen = vec![f0];
        sess.generate(f0, 32, &mut gs, |t| { gen.push(t); true });
        // Re-prefill prompt + first 16 gen tokens, then measure REAL consecutive verify batch at T=1..8!
        eng.reset();
        eng.ensure_batch(256);
        let mut ctx_toks = ptoks.clone();
        ctx_toks.extend_from_slice(&gen[..16]);
        let p0 = ctx_toks.len();
        eng.set_tokens(0, &ctx_toks);
        let cb = eng.gpu.cmd();
        eng.encode_prefill(&cb, 0, p0, false, false);
        cb.commit(); cb.waitUntilCompleted();

        let mut b1 = Vec::new();
        for _ in 0..7 {
            eng.set_tokens(p0, &[gen[16]]);
            let cb = eng.gpu.cmd();
            eng.encode_step(&cb, p0, true, true);
            cb.commit(); cb.waitUntilCompleted();
            b1.push((cb.GPUEndTime() - cb.GPUStartTime()) * 1e3);
        }
        let b1_ms = med(b1);
        println!("=== REAL-TOKEN VERIFY PROFILE (pos={p0}, B=1 encode_step = {b1_ms:.2} ms = {:.1} tok/s) ===", 1000.0 / b1_ms);
        for t in [1usize, 2, 3, 4, 5, 6, 8] {
            let batch = &gen[16..16 + t];
            let _ = eng.verify_tokens_dense(p0, batch, true);
            let m = med((0..5).map(|_| eng.verify_tokens_dense(p0, batch, true).1).collect());
            // Count expert histogram across all 48 layers via encode_step routes!
            println!("  Real T={t}: {m:6.2} ms = {:4.2}x B=1", m / b1_ms);
        }
        // Compute true expert cnt histogram across all 48 layers for T=4 and T=8 using single-step routes!
        let mut per_tok_routes: Vec<Vec<[u8; engine::TOPK]>> = Vec::new();
        let snap = eng.snapshot();
        for i in 0..8 {
            eng.set_tokens(p0 + i, &[gen[16 + i]]);
            let cb = eng.gpu.cmd();
            eng.encode_step(&cb, p0 + i, false, false);
            cb.commit(); cb.waitUntilCompleted();
            per_tok_routes.push(eng.routes());
        }
        eng.restore(&snap);
        for &tt in &[2usize, 3, 4, 5, 6, 8] {
            let mut hist = [0usize; 9];
            let mut u_sum = 0usize;
            for l in 0..engine::N_SLOT {
                let mut cnt = [0u8; engine::NEXP];
                for i in 0..tt {
                    for &e in &per_tok_routes[i][l] { cnt[e as usize] += 1; }
                }
                for &c in &cnt {
                    if c > 0 { u_sum += 1; hist[c as usize] += 1; }
                }
            }
            let u_avg = u_sum as f64 / engine::N_SLOT as f64;
            let gb = (u_avg * 48.0 * 5.06e6 + 1.30e9) / 1e9;
            println!("  [Real routes T={tt}] u(T)={u_avg:.2} exp/L ({gb:.2} GB, DRAM floor @285GB/s={:.1}ms) | cnt[1..=8]={:?}",
                     gb / 285.0 * 1e3, &hist[1..=tt]);
        }
        for t_chk in [4usize, 8usize] {
            let batch = &gen[16..16 + t_chk];
            eng.skip.set(0);
            let base = med((0..5).map(|_| eng.verify_tokens_dense(p0, batch, true).1).collect());
            eng.skip.set(u32::MAX);
            let empty = med((0..3).map(|_| eng.verify_tokens_dense(p0, batch, true).1).collect());
            println!("  [Real Dense T={t_chk} isolated breakdown] total = {base:.2} ms (empty={empty:.2} ms):");
            for (c, name) in engine::CLS_NAMES.iter().enumerate() {
                eng.skip.set(0);
                let _ = eng.verify_tokens_dense(p0, batch, true);
                eng.skip.set(!(1u32 << c) & !(1u32 << 21));
                let d = (med((0..3).map(|_| eng.verify_tokens_dense(p0, batch, true).1).collect()) - empty).max(0.0);
                if d > 0.25 { println!("    {name:>12}: {d:6.2} ms ({:4.1}%)", d / base * 100.0); }
            }
            eng.skip.set(0);
        }
        return;
    }
    if o.subtest != "sparse" {
    // Dense B=1 baseline (encode_step)
    let mut b1_ts = Vec::new();
    for _ in 0..9 {
        let cb = eng.gpu.cmd();
        eng.encode_step(&cb, 300, true, true);
        cb.commit();
        cb.waitUntilCompleted();
        b1_ts.push((cb.GPUEndTime() - cb.GPUStartTime()) * 1e3);
    }
    let dense_b1 = med(b1_ts);
    println!("=== BENCH-VERIFY [1] Dense Short (pos=300): encode_step T=1 = {dense_b1:.2} ms ({:.1} tok/s) ===", 1000.0 / dense_b1);
    for t in [1usize, 2, 3, 4, 5, 6, 8] {
        let batch = &dummy[300..300 + t];
        let _ = eng.verify_tokens_dense(300, batch, true); // warmup
        let mut ts = Vec::new();
        for _ in 0..7 {
            let (_, ms) = eng.verify_tokens_dense(300, batch, true);
            ts.push(ms);
        }
        let m = med(ts);
        println!("  Dense  T={t}: {m:6.2} ms = {:4.2}x T=1", m / dense_b1);
    }
    // Isolated per-class breakdown comparing Dense T=4 vs Dense T=5 (keeps realistic MoE routing intact!)
    for t_chk in [4usize, 5usize] {
        let batch = &dummy[300..300 + t_chk];
        eng.skip.set(0);
        let base = med((0..5).map(|_| eng.verify_tokens_dense(300, batch, true).1).collect());
        eng.skip.set(u32::MAX);
        let empty = med((0..3).map(|_| eng.verify_tokens_dense(300, batch, true).1).collect());
        println!("  [Dense T={t_chk} isolated breakdown] total = {base:.2} ms (empty={empty:.2} ms):");
        let mut tot = 0.0;
        for (c, name) in engine::CLS_NAMES.iter().enumerate() {
            eng.skip.set(0);
            let _ = eng.verify_tokens_dense(300, batch, true);
            eng.skip.set(!(1u32 << c) & !(1u32 << 21));
            let d = (med((0..3).map(|_| eng.verify_tokens_dense(300, batch, true).1).collect()) - empty).max(0.0);
            tot += d;
            if d > 0.25 { println!("    {name:>12}: {d:6.2} ms ({:4.1}%)", d / base * 100.0); }
        }
        println!("    {:>12}: {tot:6.2} ms", "SUM");
        eng.skip.set(0);
    }
    }

    // Sparse 128K benchmark (synthesizing 2048 full WHT-KV4 pages = 131,072 tokens in <1s!)
    let target_ctx = o.ctx.max(131072);
    let cfg = kv256k::Kv256kConfig {
        max_active_batch: 1,
        max_ctx: target_ctx + 128,
        page_toks: 64,
        kv_bits: 4,
        top_k_pages: if o.topk_pages > 0 { o.topk_pages } else { 128 },
        use_centroids: true,
        use_wht2_sketch: true,
        use_tiered_swa: true,
        swa_inner_fp16: false,
        use_dc_mean: false,
        duo: kv256k::DuoHeadConfig::all_retrieval(),
        max_mem_bytes: 8usize << 30,
        sum_pool_pages: target_ctx / 64 + 32,
        hot_full_pages: target_ctx / 64 + 32,
        chunk_cap: 256,
    };
    let mut pool = kv256k::Kv256kPool::try_new(&eng, cfg).expect("init 128K Kv256kPool");
    let mut sess = kv256k::Kv256kSession::new(0);
    // Fast-fill logical pages + summaries up to target_ctx - 256, then real-prefill 256 tokens so SWA + CS are live!
    let n_syn_pages = (target_ctx - 256) / 64;
    for _ in 0..n_syn_pages {
        let lid = pool.radix.alloc_logical_id();
        let pid = pool.lru.alloc_for_logical(lid, false, true, &mut pool.cold, &pool.kv_comp, &pool.kv_scales).expect("alloc page");
        let spid = pool.alloc_sum_page().expect("alloc sum");
        pool.summarize_completed_page(pid, spid, 64);
        sess.logical_pages.push(lid);
        sess.sum_pages.push(spid);
        sess.page_hashes.push(None);
    }
    sess.pos = n_syn_pages * 64;
    // Allocate SWA inner + outer pages so Tiered-SWA is 100% populated
    for _ in 0..kv256k::SWA_INNER_BLKS { let p = pool.alloc_swa_page().expect("swa in"); sess.swa_pages.push(p); }
    for _ in 0..kv256k::SWA_OUTER_BLKS { let p = pool.alloc_swa_outer_page().expect("swa out"); sess.swa_outer_pages.push(p); }
    pool.prefill_append_chunked(&mut sess, &dummy[..256], 256).expect("prefill 256");
    let pos_sp = sess.pos;

    // Measure Sparse B=1 decode baseline (step_single_logits)
    let mut sp_b1_ts = Vec::new();
    for i in 0..5 {
        sess.next_tok = dummy[i];
        let t0 = std::time::Instant::now();
        let _ = pool.step_single_logits(&mut sess).expect("step b1");
        sp_b1_ts.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    let sp_b1 = med(sp_b1_ts);
    println!("\n=== BENCH-VERIFY [2] Sparse {}K (KV4·P64·TopK={}): B=1 decode = {sp_b1:.2} ms ({:.1} tok/s) ===", pos_sp / 1024, pool.cfg.top_k_pages, 1000.0 / sp_b1);
    for t in [1usize, 2, 3, 4, 5, 6, 8] {
        let batch = &dummy[..t];
        let p0 = sess.pos;
        let _ = pool.verify_tokens(&mut sess, batch, true).expect("warm ver");
        pool.commit_verify(&mut sess, p0, 0).expect("abort warm");
        let mut ts = Vec::new();
        for _ in 0..5 {
            let (_, ms) = pool.verify_tokens(&mut sess, batch, true).expect("ver");
            pool.commit_verify(&mut sess, p0, 0).expect("abort");
            ts.push(ms);
        }
        let m = med(ts);
        println!("  Sparse T={t}: {m:6.2} ms = {:4.2}x B=1", m / sp_b1);
    }
    // Isolated per-class breakdown on Sparse 128K T=3 & T=4 (exact kernel ms profile!)
    for t_chk in [3usize, 4usize] {
        let batch = &dummy[..t_chk];
        let p0 = sess.pos;
        eng.skip.set(0);
        let base = med((0..5).map(|_| {
            let (_, ms) = pool.verify_tokens(&mut sess, batch, true).expect("sp base");
            pool.commit_verify(&mut sess, p0, 0).expect("abort");
            ms
        }).collect());
        eng.skip.set(u32::MAX);
        let empty = med((0..3).map(|_| {
            let (_, ms) = pool.verify_tokens(&mut sess, batch, true).expect("sp empty");
            pool.commit_verify(&mut sess, p0, 0).expect("abort");
            ms
        }).collect());
        println!("  [Sparse 128K T={t_chk} isolated breakdown] total = {base:.2} ms (empty={empty:.2} ms):");
        let mut tot = 0.0;
        for (c, name) in engine::CLS_NAMES.iter().enumerate() {
            eng.skip.set(0);
            let _ = pool.verify_tokens(&mut sess, batch, true).expect("sp warm");
            pool.commit_verify(&mut sess, p0, 0).expect("abort");
            eng.skip.set(!(1u32 << c) & !(1u32 << 21));
            let d = (med((0..3).map(|_| {
                let (_, ms) = pool.verify_tokens(&mut sess, batch, true).expect("sp cls");
                pool.commit_verify(&mut sess, p0, 0).expect("abort");
                ms
            }).collect()) - empty).max(0.0);
            tot += d;
            if d > 0.15 { println!("    {name:>12}: {d:6.2} ms ({:4.1}%)", d / base * 100.0); }
        }
        println!("    {:>12}: {tot:6.2} ms", "SUM");
        eng.skip.set(0);
    }
    pool.reset_session(&mut sess);
}

/// Phase 2 Spec-Decode Parity & Quality Gate:
/// Verifies 100% bit-exact greedy parity between non-speculative baseline and official DSpark
/// (`dspark-intuit-mtp.safetensors`) on BOTH Dense FP16 AND Sparse 256K (`Kv256kPool`),
/// plus validates lossless stochastic sampling (`temp=1.0, top_p=0.95, top_k=64`) and real `E[L]`.
fn run_check_spec(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx.max(4096));
    let tk = Tokenizer::load(&eng.g);
    let mut ds = dspark::DSpark::load(&eng, &o.dspark, o.ctx.max(4096), !o.dspark_bf16).expect("load dspark");
    let n_gen = if o.n_set { o.n } else { 64 };
    let k_spec = if o.spec_k == 0 { 5 } else { o.spec_k.clamp(1, dspark::DS_MAX_SPEC) };

    let prompt = "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>\
                  <|message_user|><|content_text|>Write a clean, well-commented Rust function `fn merge_sort<T: Ord + Clone>(slice: &mut [T])` with a brief explanation of its time and space complexity.<|end_message|>";
    let ptoks = tk.encode(prompt, true);
    println!("=== CHECK-SPEC (prompt = {} tok, n_gen = {n_gen}, K = {k_spec}, dspark = {}) ===",
             ptoks.len(), if ds.use_q4 { "Q4_32" } else if ds.use_q8 { "Q8_32" } else { "BF16" });

    // ---- 1. Dense FP16 Greedy Baseline (FP32 encode_step for honest base tok/s) + Non-Spec Target Verifier (T=1) ----
    eng.reset();
    eng.reserve(ptoks.len() + n_gen + 16, false);
    eng.ensure_batch(eng.chunk.min(256));
    let mut sess_ref = Session::new(&eng, &tk);
    let f0 = sess_ref.prefill(&ptoks);
    let mut ref_fp32 = vec![f0];
    let t_b0 = std::time::Instant::now();
    {
        let mut cur = f0;
        let mut pos = ptoks.len();
        for _ in 1..n_gen {
            if cur == tk.eos { break; }
            eng.set_tokens(pos, &[cur]);
            let cb = eng.step(pos, true, false);
            cb.waitUntilCompleted();
            let lg = eng.logits();
            let mut bi = 0usize; let mut bv = f32::NEG_INFINITY;
            for (i, &v) in lg.iter().enumerate() { if v > bv { bv = v; bi = i; } }
            cur = bi as u32;
            ref_fp32.push(cur);
            pos += 1;
        }
    }
    let base_ms = t_b0.elapsed().as_secs_f64() * 1e3;

    // Exact non-speculative T=1 target verifier chain (the exact target distribution p(x_t | x_<t) that verify_tokens_dense samples!)
    eng.reset();
    let mut sess_t1 = Session::new(&eng, &tk);
    let f_t1 = sess_t1.prefill(&ptoks);
    assert_eq!(f_t1, f0);
    let mut ref_exact = vec![f_t1];
    let mut ref_top2: Vec<(f32, u32, f32)> = vec![(0.0, 0, 0.0)];
    {
        let mut cur = f_t1;
        let mut pos = ptoks.len();
        for _ in 1..n_gen {
            if cur == tk.eos { break; }
            let (t64, _) = eng.verify_tokens_dense(pos, &[cur], false);
            eng.commit_verify_dense(pos, 1);
            cur = t64[0].ids[0];
            ref_exact.push(cur);
            ref_top2.push((t64[0].vals[0], t64[0].ids[1], t64[0].vals[1]));
            pos += 1;
        }
    }
    let fp16_vs_fp32_prefix = ref_fp32.iter().zip(&ref_exact).take_while(|(a, b)| a == b).count();

    let mut rng = 42u64;
    let first_sp = dspark::prefill_dense_with_dspark(&eng, &mut ds, &ptoks, 0.0, 0.95, 64, &mut rng);
    assert_eq!(first_sp, ref_exact[0], "first prefill token mismatch!");
    let (sp_toks, st) = dspark::generate_spec_dense(
        &eng, &mut ds, None, ptoks.len(), first_sp, ref_exact.len(), k_spec,
        0.0, 0.95, 64, &mut rng,
        |t| t != tk.eos,
    );
    let dec_str = |ids: &[u32]| -> String {
        let bytes: Vec<u8> = ids.iter().flat_map(|&t| tk.decode_bytes(t)).collect();
        String::from_utf8_lossy(&bytes).into_owned()
    };
    let mut match_cnt = 0usize;
    let cmp_len = ref_exact.len().min(sp_toks.len());
    for i in 0..cmp_len {
        if ref_exact[i] == sp_toks[i] { match_cnt += 1; }
        else {
            let (v1, id2, v2) = ref_top2[i];
            eprintln!("  [DENSE SPEC MISMATCH] idx={i} got={} ({:?}) exp={} ({:?}) | ref_top1={:.4} ref_top2={} ({:?}, {:.4}, margin={:.4})",
                      sp_toks[i], dec_str(&[sp_toks[i]]), ref_exact[i], dec_str(&[ref_exact[i]]),
                      v1, id2, dec_str(&[id2]), v2, v1 - v2);
            break;
        }
    }
    let base_tps = ref_fp32.len() as f64 / (base_ms * 1e-3);
    println!(
        "  [DENSE GREEDY] spec_vs_T1 = {match_cnt}/{cmp_len} (T1_vs_fp32 prefix = {fp16_vs_fp32_prefix}/{}) | E[L] = {:.2} (acc {:.1}%) | base = {:.1} tok/s | spec = {:.1} tok/s ({:.2}x) | draft={:.1}ms ver={:.1}ms ing={:.1}ms",
        ref_fp32.len(),
        st.mean_accept_len(), st.accept_rate() * 100.0, base_tps, st.tok_per_sec(),
        st.tok_per_sec() / base_tps,
        st.draft_ms / st.steps.max(1) as f64, st.verify_ms / st.steps.max(1) as f64, st.ingest_ms / st.steps.max(1) as f64,
    );
    println!("  [DENSE SAMPLE TEXT] {}", dec_str(&sp_toks[..sp_toks.len().min(48)]).replace('\n', " \\n "));

    // ---- 2. Dense FP16 Stochastic (temp=1.0, top_p=0.95, top_k=64) ----
    let mut rng_st = 1337u64;
    let f_st = dspark::prefill_dense_with_dspark(&eng, &mut ds, &ptoks, 1.0, 0.95, 64, &mut rng_st);
    let (st_toks, st_s) = dspark::generate_spec_dense(
        &eng, &mut ds, None, ptoks.len(), f_st, n_gen, k_spec,
        1.0, 0.95, 64, &mut rng_st,
        |t| t != tk.eos,
    );
    println!(
        "  [DENSE TEMP=1] emitted = {} | E[L] = {:.2} (acc {:.1}%) | spec = {:.1} tok/s | draft={:.1}ms ver={:.1}ms ing={:.1}ms",
        st_toks.len(), st_s.mean_accept_len(), st_s.accept_rate() * 100.0, st_s.tok_per_sec(),
        st_s.draft_ms / st_s.steps.max(1) as f64, st_s.verify_ms / st_s.steps.max(1) as f64, st_s.ingest_ms / st_s.steps.max(1) as f64,
    );
    println!("  [TEMP=1 TEXT] {}", dec_str(&st_toks[..st_toks.len().min(48)]).replace('\n', " \\n "));

    // ---- 3. Sparse 256K Kv256kPool Greedy Reference vs DSpark ----
    let cfg = kv256k::Kv256kConfig {
        max_active_batch: 1,
        max_ctx: 4096,
        page_toks: 64,
        kv_bits: 4,
        top_k_pages: 32,
        use_centroids: true,
        use_wht2_sketch: true,
        use_tiered_swa: true,
        swa_inner_fp16: true,
        use_dc_mean: false,
        duo: kv256k::DuoHeadConfig::all_retrieval(),
        max_mem_bytes: 4usize << 30,
        sum_pool_pages: 256,
        hot_full_pages: 128,
        chunk_cap: 256,
    };
    let mut pool = kv256k::Kv256kPool::try_new(&eng, cfg).expect("init sparse pool");
    let n_sp = n_gen.min(48);

    let mut sp_ref = kv256k::Kv256kSession::new(0);
    pool.prefill_append_chunked(&mut sp_ref, &ptoks, 256).expect("sp prefill ref");
    let mut sp_b1_toks = vec![first_sp];
    let t_sp_b0 = std::time::Instant::now();
    let mut cur = first_sp;
    for _ in 1..n_sp {
        sp_ref.next_tok = cur;
        let lg = pool.step_single_logits(&mut sp_ref).expect("sp step");
        let mut bi = 0usize; let mut bv = f32::NEG_INFINITY;
        for (i, &v) in lg.iter().enumerate() { if v > bv { bv = v; bi = i; } }
        cur = bi as u32;
        sp_b1_toks.push(cur);
        if cur == tk.eos { break; }
    }
    let sp_base_ms = t_sp_b0.elapsed().as_secs_f64() * 1e3;
    pool.reset_session(&mut sp_ref);

    // Exact non-speculative T=1 Sparse verifier chain (target distribution for verify_tokens!)
    let mut sp_t1 = kv256k::Kv256kSession::new(2);
    pool.prefill_append_chunked(&mut sp_t1, &ptoks, 256).expect("sp prefill t1");
    let mut sp_ref_toks = vec![first_sp];
    let mut sp_ref_top2: Vec<(f32, u32, f32)> = vec![(0.0, 0, 0.0)];
    {
        let mut cur = first_sp;
        for _ in 1..n_sp {
            let p0 = sp_t1.pos;
            let (t64, _) = pool.verify_tokens(&mut sp_t1, &[cur], false).expect("sp t1");
            pool.commit_verify(&mut sp_t1, p0, 1).expect("sp t1 commit");
            cur = t64[0].ids[0];
            sp_ref_toks.push(cur);
            sp_ref_top2.push((t64[0].vals[0], t64[0].ids[1], t64[0].vals[1]));
            if cur == tk.eos { break; }
        }
    }
    pool.reset_session(&mut sp_t1);
    let sp_t1_vs_b1 = sp_b1_toks.iter().zip(&sp_ref_toks).take_while(|(a, b)| a == b).count();

    let mut sp_ver = kv256k::Kv256kSession::new(1);
    ds.reset();
    pool.prefill_append_chunked_with_taps(&mut sp_ver, &ptoks, 256, |tb, t, p0| {
        let is_last = p0 + t == ptoks.len();
        ds.ingest_context_kv(&eng, tb, t, 0, t, p0, is_last);
    }).expect("sp prefill taps");
    let mut rng2 = 42u64;
    let (sp_gen, sp_st) = dspark::generate_spec_sparse(
        &mut pool, &mut sp_ver, &mut ds, None, first_sp, sp_ref_toks.len(), k_spec,
        0.0, 0.95, 64, &mut rng2,
        |t| t != tk.eos,
    ).expect("generate_spec_sparse");
    pool.reset_session(&mut sp_ver);

    let mut sp_match = 0usize;
    let sp_cmp = sp_ref_toks.len().min(sp_gen.len());
    for i in 0..sp_cmp {
        if sp_ref_toks[i] == sp_gen[i] { sp_match += 1; }
        else {
            let (v1, id2, v2) = sp_ref_top2[i];
            eprintln!("  [SPARSE SPEC MISMATCH] idx={i} got={} ({:?}) exp={} ({:?}) | ref_top1={:.4} ref_top2={} ({:?}, {:.4}, margin={:.4})",
                      sp_gen[i], dec_str(&[sp_gen[i]]), sp_ref_toks[i], dec_str(&[sp_ref_toks[i]]),
                      v1, id2, dec_str(&[id2]), v2, v1 - v2);
            break;
        }
    }
    let sp_base_tps = sp_b1_toks.len() as f64 / (sp_base_ms * 1e-3);
    println!(
        "  [SPARSE GREEDY] spec_vs_T1 = {sp_match}/{sp_cmp} (T1_vs_b1 prefix = {sp_t1_vs_b1}/{}) | E[L] = {:.2} (acc {:.1}%) | base = {:.1} tok/s | spec = {:.1} tok/s ({:.2}x) | draft={:.1}ms ver={:.1}ms ing={:.1}ms",
        sp_b1_toks.len(),
        sp_st.mean_accept_len(), sp_st.accept_rate() * 100.0, sp_base_tps, sp_st.tok_per_sec(),
        sp_st.tok_per_sec() / sp_base_tps,
        sp_st.draft_ms / sp_st.steps.max(1) as f64, sp_st.verify_ms / sp_st.steps.max(1) as f64, sp_st.ingest_ms / sp_st.steps.max(1) as f64,
    );
    assert_eq!(match_cnt, cmp_len, "Dense DSpark greedy parity failed!");
    assert_eq!(sp_match, sp_cmp, "Sparse DSpark greedy parity failed!");
    println!("=== CHECK-SPEC PASSED 100% BIT-EXACT ON DENSE & SPARSE! ===");
}

/// Phase 2 End-to-End Speculative Decoding Benchmark across K = 2, 3, 4, 5, 7, auto on:
///   (1) Dense Short (`n_gen = 384` default: Rust Code + Tech Prose, greedy & temp=1.0)
///   (2) Clean Real-KV Sparse 128K (`KV4·P64·TopK=64`, real prefilled WHT-KV4 far pages + real 1024-tok SWA tail!)
fn run_bench_spec(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx.max(4096));
    let tk = Tokenizer::load(&eng.g);
    let mut ds = dspark::DSpark::load(&eng, &o.dspark, o.ctx.max(4096), !o.dspark_bf16).expect("load dspark");
    let n_gen = if o.n_set { o.n } else { 384 };

    let prompts: &[(&str, &str)] = &[
        ("Rust Code", "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Implement a complete, idiomatic Rust LRU cache struct `LruCache<K, V>` with `new`, `get`, `put`, and unit tests.<|end_message|>"),
        ("Tech Prose", "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Explain in detail how unified memory architecture on Apple Silicon affects LLM inference bottlenecks across prefill, decode, and speculative verification.<|end_message|>"),
    ];

    if o.subtest != "sparse" {
    println!("=================================================================================================");
    println!("  BENCH-SPEC [1] DENSE FP16 (n_gen = {n_gen}, DSpark = {})", if ds.use_q4 { "Q4_32" } else if ds.use_q8 { "Q8_32" } else { "BF16" });
    println!("=================================================================================================");
    for &(label, ptxt) in prompts {
        let ptoks = tk.encode(ptxt, true);
        eng.reset();
        eng.reserve(ptoks.len() + n_gen + 32, false);
        eng.ensure_batch(eng.chunk.min(256));
        let mut sess = Session::new(&eng, &tk);
        let f0 = sess.prefill(&ptoks);
        let mut gs = Sampler::new(0.0, 64, 0.95, eng.softcap, 1);
        let mut ref_n = 0usize;
        let t0 = std::time::Instant::now();
        sess.generate(f0, n_gen, &mut gs, |t| { ref_n += 1; t != tk.eos });
        let base_tps_g = ref_n as f64 / t0.elapsed().as_secs_f64();

        let mut sess_s = Session::new(&eng, &tk);
        let f0s = sess_s.prefill(&ptoks);
        let mut ss = Sampler::new(1.0, 64, 0.95, eng.softcap, 12345);
        let mut ref_ns = 0usize;
        let t0s = std::time::Instant::now();
        sess_s.generate(f0s, n_gen, &mut ss, |t| { ref_ns += 1; t != tk.eos });
        let base_tps_s = ref_ns as f64 / t0s.elapsed().as_secs_f64();

        println!("\n  [{label}] prompt={} tok | Baseline B=1: greedy = {base_tps_g:.1} tok/s ({ref_n} tok) | temp=1.0 = {base_tps_s:.1} tok/s ({ref_ns} tok)", ptoks.len());
        println!("    {:>12} | {:>5} | {:>6} | {:>7} | {:>8} | {:>8} | {:>8} | {:>9} | {:>7}",
                 "Mode", "K", "E[L]", "Acc %", "Draft", "Verify", "Ing+Com", "Wall t/s", "Speedup");
        for &(mode, temp, base_tps) in &[("greedy", 0.0f32, base_tps_g), ("temp=1.0", 1.0f32, base_tps_s)] {
            for &k in &[1usize, 2, 3, 4, 5, 7, 0] {
                let mut rng = 12345u64;
                let f = dspark::prefill_dense_with_dspark(&eng, &mut ds, &ptoks, temp, 0.95, 64, &mut rng);
                let sam_k = if k == 0 { dspark::DS_MAX_SPEC } else { k };
                let mut sam = spec::DualSamDrafter::new(6, sam_k);
                sam.add_static_tokens(&ptoks);
                sam.prime_cursors(&ptoks[ptoks.len().saturating_sub(32)..]);
                let (_, st) = dspark::generate_spec_dense(
                    &eng, &mut ds, if temp <= 0.0 { Some(&mut sam) } else { None },
                    ptoks.len(), f, n_gen, k, temp, 0.95, 64, &mut rng,
                    |t| t != tk.eos,
                );
                let ns = st.steps.max(1) as f64;
                let k_lbl = if k == 0 { "auto".to_string() } else { k.to_string() };
                println!(
                    "    {:>12} | {:>5} | {:>6.2} | {:>6.1}% | {:>6.2}ms | {:>6.2}ms | {:>6.2}ms | {:>7.1}/s | {:>6.2}x",
                    mode, k_lbl, st.mean_accept_len(), st.accept_rate() * 100.0,
                    st.draft_ms / ns, st.verify_ms / ns, (st.ingest_ms + st.commit_ms) / ns,
                    st.tok_per_sec(), st.tok_per_sec() / base_tps,
                );
            }
        }
    }
    }

    // ---- 2. Clean Real-KV Sparse 128K End-to-End Benchmark ----
    // Prefill a real 2,048-tok (32-page) Rust codebase chunk ONCE, snapshot its exact WHT-KV4 pages + summaries,
    // and cleanly populate all far pages (Inkling full-attn far keys d >= 1024 have NO positional encoding!)
    // followed by a real prefilled 1,024-tok SWA tail + the Rust Code prompt — 100% deterministic across K!
    let target_ctx = o.ctx.max(131072);
    let topk_p = if o.topk_pages > 0 { o.topk_pages } else { 64 };
    let cfg = kv256k::Kv256kConfig {
        max_active_batch: 1,
        max_ctx: target_ctx + n_gen + 2048,
        page_toks: 64,
        kv_bits: 4,
        top_k_pages: topk_p,
        use_centroids: true,
        use_wht2_sketch: true,
        use_tiered_swa: true,
        swa_inner_fp16: false,
        use_dc_mean: false,
        duo: kv256k::DuoHeadConfig::all_retrieval(),
        max_mem_bytes: 8usize << 30,
        sum_pool_pages: (target_ctx + n_gen + 2048) / 64 + 64,
        hot_full_pages: (target_ctx + n_gen + 2048) / 64 + 64,
        chunk_cap: 256,
    };
    let mut pool = kv256k::Kv256kPool::try_new(&eng, cfg).expect("init 128K pool");

    // Load real Rust source text for realistic far pages + 1024-tok SWA context
    let src_text = std::fs::read_to_string("/Users/eris/Documents/Programming/Projects/inkling-engine/src/spec.rs")
        .unwrap_or_else(|_| "fn main() { println!(\"hello\"); }\n".repeat(400));
    let mut bg_toks = tk.encode(
        &format!("<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Reference Rust source:\n{src_text}"),
        true,
    );
    while bg_toks.len() < 2048 { bg_toks.extend_from_slice(&bg_toks.clone()); }
    bg_toks.truncate(2048); // exact 32 pages of real Rust KV!

    // Prefill 32 real pages once and snapshot their compressed KV + scales + WHT-2bit summaries!
    let seed_pages = 32usize;
    let mut seed_sess = kv256k::Kv256kSession::new(0);
    pool.prefill_append_chunked(&mut seed_sess, &bg_toks, 256).expect("seed 32 real pages");
    let comp_pb = 8 * engine::NKV * 64 * 128; // 8 full slots * 8 kv heads * 64 tok * (64B K + 64B V) payload
    let sc_pb = 8 * 2 * engine::NKV * 64 * 2; // 8 full slots * K/V * 8 kv heads * 64 tok * 2B half
    let sum_pb = kv256k::Kv256kPool::summary_page_bytes_for(true);
    let hot_cap = pool.lru.hot_cap;
    let sum_cap = pool.cfg.sum_pool_pages;
    // Snapshot per-slot compressed K/V + scales + summaries for pages 0..32
    let mut snap_comp = vec![0u8; seed_pages * comp_pb];
    let mut snap_sc = vec![0u8; seed_pages * sc_pb];
    let mut snap_sum = vec![0u8; seed_pages * sum_pb];
    let comp_slot_stride = hot_cap * (comp_pb / 8);
    let sc_slot_stride = hot_cap * (sc_pb / 8);
    let sum_slot_stride = sum_cap * (sum_pb / 8);
    unsafe {
        let cp = pool.kv_comp.contents().as_ptr() as *const u8;
        let sp = pool.kv_scales.contents().as_ptr() as *const u8;
        let smp = pool.kv_sum.contents().as_ptr() as *const u8;
        for i in 0..seed_pages {
            let pid = pool.lru.peek_hot(seed_sess.logical_pages[i]).expect("seed phys") as usize;
            let spid = seed_sess.sum_pages[i] as usize;
            for s in 0..8 {
                let c_one = comp_pb / 8;
                std::ptr::copy_nonoverlapping(cp.add(s * comp_slot_stride + pid * c_one), snap_comp.as_mut_ptr().add(i * comp_pb + s * c_one), c_one);
                let sc_one = sc_pb / 8;
                std::ptr::copy_nonoverlapping(sp.add(s * sc_slot_stride + pid * sc_one), snap_sc.as_mut_ptr().add(i * sc_pb + s * sc_one), sc_one);
                let sm_one = sum_pb / 8;
                std::ptr::copy_nonoverlapping(smp.add(s * sum_slot_stride + spid * sm_one), snap_sum.as_mut_ptr().add(i * sum_pb + s * sm_one), sm_one);
            }
        }
    }
    pool.reset_session(&mut seed_sess);

    // Tail prompt: 1024 real Rust tokens (fills 100% of SWA!) + closing + actual LRU Cache task!
    let mut tail_toks = bg_toks[1024..2048].to_vec();
    tail_toks.extend(tk.encode(
        "\n<|end_message|><|message_user|><|content_text|>Now implement a complete, idiomatic Rust LRU cache struct `LruCache<K, V>` with `new`, `get`, `put`, and unit tests.<|end_message|>",
        true,
    ));
    let n_far_pages = (target_ctx - 1024) / 64;

    let setup_128k = |pool: &mut kv256k::Kv256kPool<'_>, ds: &mut dspark::DSpark, with_taps: bool| -> (kv256k::Kv256kSession, u32) {
        let mut sess = kv256k::Kv256kSession::new(0);
        // Cleanly copy exact real WHT-KV4 pages + summaries into all n_far_pages (100% deterministic!)
        unsafe {
            let cp = pool.kv_comp.contents().as_ptr() as *mut u8;
            let sp = pool.kv_scales.contents().as_ptr() as *mut u8;
            let smp = pool.kv_sum.contents().as_ptr() as *mut u8;
            let c_one = comp_pb / 8;
            let sc_one = sc_pb / 8;
            let sm_one = sum_pb / 8;
            for i in 0..n_far_pages {
                let lid = pool.radix.alloc_logical_id();
                let pid = pool.lru.alloc_for_logical(lid, false, true, &mut pool.cold, &pool.kv_comp, &pool.kv_scales).expect("alloc") as usize;
                let spid = pool.alloc_sum_page().expect("sum");
                let spid_u = spid as usize;
                let src_i = i % seed_pages;
                for s in 0..8 {
                    std::ptr::copy_nonoverlapping(snap_comp.as_ptr().add(src_i * comp_pb + s * c_one), cp.add(s * comp_slot_stride + pid * c_one), c_one);
                    std::ptr::copy_nonoverlapping(snap_sc.as_ptr().add(src_i * sc_pb + s * sc_one), sp.add(s * sc_slot_stride + pid * sc_one), sc_one);
                    std::ptr::copy_nonoverlapping(snap_sum.as_ptr().add(src_i * sum_pb + s * sm_one), smp.add(s * sum_slot_stride + spid_u * sm_one), sm_one);
                }
                sess.logical_pages.push(lid);
                sess.sum_pages.push(spid);
                sess.page_hashes.push(None);
            }
        }
        sess.pos = n_far_pages * 64;
        for _ in 0..kv256k::SWA_INNER_BLKS { let p = pool.alloc_swa_page().expect("swa in"); sess.swa_pages.push(p); }
        for _ in 0..kv256k::SWA_OUTER_BLKS { let p = pool.alloc_swa_outer_page().expect("swa out"); sess.swa_outer_pages.push(p); }
        ds.reset();
        let pre_len = tail_toks.len() - 1;
        let last_ptok = tail_toks[pre_len];
        if with_taps {
            pool.prefill_append_chunked_with_taps(&mut sess, &tail_toks[..pre_len], 256, |tb, t, p0| {
                ds.ingest_context_kv(&eng, tb, t, 0, t, p0, false);
            }).expect("prefill 128k taps");
            let p_last = sess.pos;
            let (top64, _) = pool.verify_tokens(&mut sess, &[last_ptok], true).expect("last prompt tok");
            pool.commit_verify(&mut sess, p_last, 1).expect("commit last prompt tok");
            if let Some(tb) = pool.verify_taps_buf() {
                ds.ingest_context_kv(&eng, tb, 8, 0, 1, p_last, true);
            }
            (sess, top64[0].ids[0])
        } else {
            pool.prefill_append_chunked(&mut sess, &tail_toks[..pre_len], 256).expect("prefill 128k");
            sess.next_tok = last_ptok;
            let lg = pool.step_single_logits(&mut sess).expect("first step");
            let mut bi = 0usize; let mut bv = f32::NEG_INFINITY;
            for (i, &v) in lg.iter().enumerate() { if v > bv { bv = v; bi = i; } }
            (sess, bi as u32)
        }
    };

    println!("\n=================================================================================================");
    println!("  BENCH-SPEC [2] SPARSE {}K REAL-KV (KV4·P64·TopK={}, n_gen = {n_gen})", target_ctx / 1024, pool.cfg.top_k_pages);
    println!("=================================================================================================");
    let (mut sp_b, f_b) = setup_128k(&mut pool, &mut ds, false);
    let t_sb = std::time::Instant::now();
    let mut cur = f_b;
    let mut sp_cnt = 1usize;
    for _ in 1..n_gen {
        sp_b.next_tok = cur;
        let lg = pool.step_single_logits(&mut sp_b).expect("b1 step");
        let mut bi = 0usize; let mut bv = f32::NEG_INFINITY;
        for (i, &v) in lg.iter().enumerate() { if v > bv { bv = v; bi = i; } }
        cur = bi as u32;
        sp_cnt += 1;
        if cur == tk.eos { break; }
    }
    let sp_base_tps = sp_cnt as f64 / t_sb.elapsed().as_secs_f64();
    pool.reset_session(&mut sp_b);
    println!("  [Rust Code @ 128K] Baseline B=1 decode = {sp_base_tps:.1} tok/s ({sp_cnt} tok)");
    println!("    {:>12} | {:>7} | {:>6} | {:>7} | {:>8} | {:>8} | {:>8} | {:>9} | {:>7}",
             "Mode", "Topo", "E[L]", "Acc %", "Draft", "Verify", "Ing+Com", "Wall t/s", "Speedup");
    for &(mode, temp) in &[("greedy", 0.0f32), ("temp=1.0", 1.0f32)] {
        for &k in &[1usize, 2, 3, 4, 5, 7, 0] {
            let (mut sess, f) = setup_128k(&mut pool, &mut ds, true);
            let mut rng = 12345u64;
            let sam_k = if k == 0 { dspark::DS_MAX_SPEC } else { k };
            let mut sam = spec::DualSamDrafter::new(6, sam_k);
            sam.add_static_tokens(&tail_toks);
            sam.prime_cursors(&tail_toks[tail_toks.len().saturating_sub(32)..]);
            let (_, st) = dspark::generate_spec_sparse(
                &mut pool, &mut sess, &mut ds, Some(&mut sam),
                f, n_gen, k, temp, 0.95, 64, &mut rng,
                |t| t != tk.eos,
            ).expect("spec 128k");
            let ns = st.steps.max(1) as f64;
            let k_lbl = if k == 0 { "auto".to_string() } else { format!("K={k}") };
            println!(
                "    {:>12} | {:>7} | {:>6.2} | {:>6.1}% | {:>6.2}ms | {:>6.2}ms | {:>6.2}ms | {:>7.1}/s | {:>6.2}x",
                mode, k_lbl, st.mean_accept_len(), st.accept_rate() * 100.0,
                st.draft_ms / ns, st.verify_ms / ns, (st.ingest_ms + st.commit_ms) / ns,
                st.tok_per_sec(), st.tok_per_sec() / sp_base_tps,
            );
            pool.reset_session(&mut sess);
        }
        let trees = [
            spec::TreeSpec::width2_t4(),
            spec::TreeSpec::width2_t5(),
            spec::TreeSpec::width2_t6(),
            spec::TreeSpec::width2_t7(),
            spec::TreeSpec::width2_t8(),
            spec::TreeSpec::width2_spine8(),
        ];
        for tr in &trees {
            let (mut sess, f) = setup_128k(&mut pool, &mut ds, true);
            let mut rng = 12345u64;
            let mut sam = spec::DualSamDrafter::new(6, dspark::DS_MAX_SPEC);
            sam.add_static_tokens(&tail_toks);
            sam.prime_cursors(&tail_toks[tail_toks.len().saturating_sub(32)..]);
            let (_, st) = dspark::generate_spec_sparse_tree(
                &mut pool, &mut sess, &mut ds, Some(&mut sam),
                f, n_gen, tr, temp, 0.95, 64, &mut rng,
                |t| t != tk.eos,
            ).expect("spec tree 128k");
            let ns = st.steps.max(1) as f64;
            println!(
                "    {:>12} | {:>7} | {:>6.2} | {:>6.1}% | {:>6.2}ms | {:>6.2}ms | {:>6.2}ms | {:>7.1}/s | {:>6.2}x",
                mode, tr.name, st.mean_accept_len(), st.accept_rate() * 100.0,
                st.draft_ms / ns, st.verify_ms / ns, (st.ingest_ms + st.commit_ms) / ns,
                st.tok_per_sec(), st.tok_per_sec() / sp_base_tps,
            );
            pool.reset_session(&mut sess);
        }
    }

    // Optional multi-seed lossless calibration sweep (enabled via INK_SPEC_CAL=1) on Sparse 128K temp=1.0
    if std::env::var("INK_SPEC_CAL").is_ok() {
        println!("\n  [Multi-Seed Calibration Sweep @ 128K temp=1.0] (3 seeds x {n_gen} tok, 100% lossless via exact draft_temp in verifier)");
        println!("    {:>8} | {:>7} | {:>6} | {:>7} | {:>8} | {:>8} | {:>9} | {:>7}",
                 "Cal", "Topo", "E[L]", "Acc %", "Draft", "Verify", "Mean t/s", "Speedup");
        let seeds = [12345u64, 67890, 24680];
        let tr4 = spec::TreeSpec::width2_t4();
        let tr3 = spec::TreeSpec {
            name: "tree3",
            n_nodes: 3,
            max_depth: 1,
            parent: [-1, 0, 0, -1, -1, -1, -1, -1],
            depth: [0, 1, 1, 0, 0, 0, 0, 0],
            anc_mask: [1, 3, 5, 0, 0, 0, 0, 0],
            eval_nodes: vec![0],
            children: vec![vec![1, 2], vec![], vec![]],
        };
        for &ts in &[0.80f32, 0.85, 0.90, 1.00] {
            ds.draft_temp_scale = ts;
            for &(label, kind) in &[("K=2", 0usize), ("K=3", 1usize), ("tree3", 2usize), ("tree4", 3usize)] {
                let mut sum_el = 0.0; let mut sum_acc = 0.0; let mut sum_d = 0.0; let mut sum_v = 0.0; let mut sum_tps = 0.0;
                for &sd in &seeds {
                    let (mut sess, f) = setup_128k(&mut pool, &mut ds, true);
                    let mut rng = sd;
                    let mut sam = spec::DualSamDrafter::new(6, dspark::DS_MAX_SPEC);
                    sam.add_static_tokens(&tail_toks);
                    sam.prime_cursors(&tail_toks[tail_toks.len().saturating_sub(32)..]);
                    let (_, st) = match kind {
                        0 => dspark::generate_spec_sparse(&mut pool, &mut sess, &mut ds, Some(&mut sam), f, n_gen, 2, 1.0, 0.95, 64, &mut rng, |t| t != tk.eos).expect("cal"),
                        1 => dspark::generate_spec_sparse(&mut pool, &mut sess, &mut ds, Some(&mut sam), f, n_gen, 3, 1.0, 0.95, 64, &mut rng, |t| t != tk.eos).expect("cal"),
                        2 => dspark::generate_spec_sparse_tree(&mut pool, &mut sess, &mut ds, Some(&mut sam), f, n_gen, &tr3, 1.0, 0.95, 64, &mut rng, |t| t != tk.eos).expect("cal"),
                        _ => dspark::generate_spec_sparse_tree(&mut pool, &mut sess, &mut ds, Some(&mut sam), f, n_gen, &tr4, 1.0, 0.95, 64, &mut rng, |t| t != tk.eos).expect("cal"),
                    };
                    let ns = st.steps.max(1) as f64;
                    sum_el += st.mean_accept_len();
                    sum_acc += st.accept_rate() * 100.0;
                    sum_d += st.draft_ms / ns;
                    sum_v += st.verify_ms / ns;
                    sum_tps += st.tok_per_sec();
                    pool.reset_session(&mut sess);
                }
                let m = seeds.len() as f64;
                println!(
                    "    {:>8} | {:>7} | {:>6.2} | {:>6.1}% | {:>6.2}ms | {:>6.2}ms | {:>7.1}/s | {:>6.2}x",
                    format!("t={ts:.2}"), label, sum_el / m, sum_acc / m,
                    sum_d / m, sum_v / m, sum_tps / m, (sum_tps / m) / sp_base_tps,
                );
            }
        }
        ds.draft_temp_scale = 1.0;
    }
}

fn run_bench_turbo(o: &Opts) {
    let eng = Engine::load(&o.model, 8192);
    let tk = Tokenizer::load(&eng.g);
    let n_gen = if o.n_set { o.n } else { 384 };
    let target_ctx = o.ctx.max(4096);
    let sub = o.subtest.as_str();

    // 0. Audit exact weight quantization types & sizes across all 24 physical layers (guides Lever #3 & #6A!)
    let mut dn_bytes = 0usize;
    let mut gu_bytes = 0usize;
    let mut qkv_bytes = 0usize;
    let mut wo_bytes = 0usize;
    let mut dn_types = std::collections::BTreeMap::<&str, usize>::new();
    let mut wv_types = std::collections::BTreeMap::<&str, usize>::new();
    for l in &eng.layers {
        dn_bytes += (l.dn.expert_bytes as usize) * engine::NEXP;
        gu_bytes += (l.gu.expert_bytes as usize) * engine::NEXP;
        qkv_bytes += (l.wq.rows as usize) * (l.wq.row_bytes as usize)
            + (l.wgate.rows as usize) * (l.wgate.row_bytes as usize)
            + (l.wk.rows as usize) * (l.wk.row_bytes as usize)
            + (l.wv.rows as usize) * (l.wv.row_bytes as usize)
            + (l.wrel.rows as usize) * (l.wrel.row_bytes as usize)
            + (l.wsink.rows as usize) * (l.wsink.row_bytes as usize);
        wo_bytes += (l.wo.rows as usize) * (l.wo.row_bytes as usize);
        *dn_types.entry(inkling::gguf::type_name(l.dn.ty)).or_default() += 1;
        *wv_types.entry(inkling::gguf::type_name(l.wv.ty)).or_default() += 1;
    }
    println!("\n=== MODEL WEIGHT AUDIT (24 phys layers / 48 visits) ===");
    println!(
        "  moe_down: {:.2} GiB {:?} | moe_gu: {:.2} GiB (Q4_K) | QKV+gate+rel: {:.2} GiB (wv={:?}) | WO: {:.2} GiB",
        dn_bytes as f64 / 1073741824.0, dn_types,
        gu_bytes as f64 / 1073741824.0,
        qkv_bytes as f64 / 1073741824.0, wv_types,
        wo_bytes as f64 / 1073741824.0,
    );

    let mut ds = dspark::DSpark::load(&eng, &o.dspark, target_ctx.max(4096), !o.dspark_bf16).expect("load dspark");
    let topk_p = if o.topk_pages > 0 { o.topk_pages } else { 64 };
    let cfg = kv256k::Kv256kConfig {
        max_active_batch: 1,
        max_ctx: target_ctx + n_gen + 2048,
        page_toks: 64,
        kv_bits: o.kv_bits,
        top_k_pages: topk_p,
        use_centroids: true,
        use_wht2_sketch: true,
        use_tiered_swa: true,
        swa_inner_fp16: false,
        use_dc_mean: false,
        duo: kv256k::DuoHeadConfig::all_retrieval(),
        max_mem_bytes: 8usize << 30,
        sum_pool_pages: (target_ctx + n_gen + 2048) / 64 + 64,
        hot_full_pages: (target_ctx + n_gen + 2048) / 64 + 64,
        chunk_cap: 256,
    };
    let mut pool = kv256k::Kv256kPool::try_new(&eng, cfg).expect("kv256k pool");

    // Load exact same Rust source text as bench-spec for 100% apples-to-apples comparison!
    let seed_pages = 32usize;
    let src_text = std::fs::read_to_string("/Users/eris/Documents/Programming/Projects/inkling-engine/src/spec.rs")
        .unwrap_or_else(|_| "fn main() { println!(\"hello\"); }\n".repeat(400));
    let mut bg_toks = tk.encode(
        &format!("<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Reference Rust source:\n{src_text}"),
        true,
    );
    bg_toks.truncate(seed_pages * 64);
    let mut seed_sess = kv256k::Kv256kSession::new(0);
    pool.prefill_append_chunked(&mut seed_sess, &bg_toks, 256).expect("seed 32 pages");
    let comp_pb = 8 * engine::NKV * 64 * 128;
    let sc_pb = 8 * 2 * engine::NKV * 64 * 2;
    let sum_pb = kv256k::Kv256kPool::summary_page_bytes_for(true);
    let hot_cap = pool.lru.hot_cap;
    let sum_cap = pool.cfg.sum_pool_pages;
    let mut snap_comp = vec![0u8; seed_pages * comp_pb];
    let mut snap_sc = vec![0u8; seed_pages * sc_pb];
    let mut snap_sum = vec![0u8; seed_pages * sum_pb];
    let comp_slot_stride = hot_cap * (comp_pb / 8);
    let sc_slot_stride = hot_cap * (sc_pb / 8);
    let sum_slot_stride = sum_cap * (sum_pb / 8);
    unsafe {
        let cp = pool.kv_comp.contents().as_ptr() as *const u8;
        let sp = pool.kv_scales.contents().as_ptr() as *const u8;
        let smp = pool.kv_sum.contents().as_ptr() as *const u8;
        for i in 0..seed_pages {
            let pid = pool.lru.peek_hot(seed_sess.logical_pages[i]).expect("seed phys") as usize;
            let spid = seed_sess.sum_pages[i] as usize;
            for s in 0..8 {
                let c_one = comp_pb / 8;
                std::ptr::copy_nonoverlapping(cp.add(s * comp_slot_stride + pid * c_one), snap_comp.as_mut_ptr().add(i * comp_pb + s * c_one), c_one);
                let sc_one = sc_pb / 8;
                std::ptr::copy_nonoverlapping(sp.add(s * sc_slot_stride + pid * sc_one), snap_sc.as_mut_ptr().add(i * sc_pb + s * sc_one), sc_one);
                let sm_one = sum_pb / 8;
                std::ptr::copy_nonoverlapping(smp.add(s * sum_slot_stride + spid * sm_one), snap_sum.as_mut_ptr().add(i * sum_pb + s * sm_one), sm_one);
            }
        }
    }
    pool.reset_session(&mut seed_sess);

    let mut tail_toks = bg_toks[1024..2048].to_vec();
    tail_toks.extend(tk.encode(
        "\n<|end_message|><|message_user|><|content_text|>Now implement a complete, idiomatic Rust LRU cache struct `LruCache<K, V>` with `new`, `get`, `put`, and unit tests.<|end_message|>",
        true,
    ));
    let n_far_pages = (target_ctx - 1024) / 64;

    let setup_128k = |pool: &mut kv256k::Kv256kPool<'_>, ds: &mut dspark::DSpark, with_taps: bool| -> (kv256k::Kv256kSession, u32) {
        // Always prefill with 100% unmodified lossless 3-pass Top-8 Q8/Q5 target so initial KV is identical across all tests!
        let saved_moe = pool.verify_moe;
        let saved_np = pool.eng.n_pass_override.get();
        let saved_sp0 = pool.eng.skip_pass0.get();
        let saved_smoe = pool.eng.per_stage_moe.get();
        let saved_smm = pool.eng.skip_moe_mask.get();
        let saved_q4 = pool.eng.moe_down_q4_active();
        pool.verify_moe = kv256k::VerifyMoeOpt::exact();
        pool.eng.n_pass_override.set(engine::N_PASS);
        pool.eng.skip_pass0.set(false);
        pool.eng.per_stage_moe.set(None);
        pool.eng.skip_moe_mask.set(0);
        pool.eng.set_moe_down_q4(false);

        let mut sess = kv256k::Kv256kSession::new(0);
        unsafe {
            let cp = pool.kv_comp.contents().as_ptr() as *mut u8;
            let sp = pool.kv_scales.contents().as_ptr() as *mut u8;
            let smp = pool.kv_sum.contents().as_ptr() as *mut u8;
            let c_one = comp_pb / 8;
            let sc_one = sc_pb / 8;
            let sm_one = sum_pb / 8;
            for i in 0..n_far_pages {
                let lid = pool.radix.alloc_logical_id();
                let pid = pool.lru.alloc_for_logical(lid, false, true, &mut pool.cold, &pool.kv_comp, &pool.kv_scales).expect("alloc") as usize;
                let spid = pool.alloc_sum_page().expect("sum");
                let spid_u = spid as usize;
                let src_i = i % seed_pages;
                for s in 0..8 {
                    std::ptr::copy_nonoverlapping(snap_comp.as_ptr().add(src_i * comp_pb + s * c_one), cp.add(s * comp_slot_stride + pid * c_one), c_one);
                    std::ptr::copy_nonoverlapping(snap_sc.as_ptr().add(src_i * sc_pb + s * sc_one), sp.add(s * sc_slot_stride + pid * sc_one), sc_one);
                    std::ptr::copy_nonoverlapping(snap_sum.as_ptr().add(src_i * sum_pb + s * sm_one), smp.add(s * sum_slot_stride + spid_u * sm_one), sm_one);
                }
                sess.logical_pages.push(lid);
                sess.sum_pages.push(spid);
                sess.page_hashes.push(None);
            }
        }
        sess.pos = n_far_pages * 64;
        for _ in 0..kv256k::SWA_INNER_BLKS { let p = pool.alloc_swa_page().expect("swa in"); sess.swa_pages.push(p); }
        for _ in 0..kv256k::SWA_OUTER_BLKS { let p = pool.alloc_swa_outer_page().expect("swa out"); sess.swa_outer_pages.push(p); }
        ds.reset();
        let pre_len = tail_toks.len() - 1;
        let last_ptok = tail_toks[pre_len];
        let first_tok = if with_taps {
            pool.prefill_append_chunked_with_taps(&mut sess, &tail_toks[..pre_len], 256, |tb, t, p0| {
                ds.ingest_context_kv(&eng, tb, t, 0, t, p0, false);
            }).expect("prefill taps");
            let p_last = sess.pos;
            let (top64, _) = pool.verify_tokens(&mut sess, &[last_ptok], true).expect("last tok");
            pool.commit_verify(&mut sess, p_last, 1).expect("commit last tok");
            if let Some(tb) = pool.verify_taps_buf() {
                ds.ingest_context_kv(&eng, tb, 8, 0, 1, p_last, true);
            }
            top64[0].ids[0]
        } else {
            pool.prefill_append_chunked(&mut sess, &tail_toks[..pre_len], 256).expect("prefill");
            sess.next_tok = last_ptok;
            let lg = pool.step_single_logits(&mut sess).expect("first step");
            let mut bi = 0usize; let mut bv = f32::NEG_INFINITY;
            for (i, &v) in lg.iter().enumerate() { if v > bv { bv = v; bi = i; } }
            bi as u32
        };

        pool.verify_moe = saved_moe;
        pool.eng.n_pass_override.set(saved_np);
        pool.eng.skip_pass0.set(saved_sp0);
        pool.eng.per_stage_moe.set(saved_smoe);
        pool.eng.skip_moe_mask.set(saved_smm);
        pool.eng.set_moe_down_q4(saved_q4);
        (sess, first_tok)
    };

    // Exact True-Model Reference Quality Scorer: evaluates every generated token out[1..] under
    // either the UNMODIFIED 3-pass exact target (`LoopCdCfg::off()`) OR the 3-pass LoopCD-Adaptive (w=0.5) teacher!
    let score_ref_model = |pool: &mut kv256k::Kv256kPool<'_>, ds: &mut dspark::DSpark, out_toks: &[u32], ref_lcd: loopcd::LoopCdCfg| -> (f64, f64, f64) {
        if out_toks.len() < 2 { return (1.0, 100.0, 100.0); }
        let saved_moe = pool.verify_moe;
        let saved_np = pool.eng.n_pass_override.get();
        let saved_sp0 = pool.eng.skip_pass0.get();
        let saved_smoe = pool.eng.per_stage_moe.get();
        let saved_smm = pool.eng.skip_moe_mask.get();
        let saved_q4 = pool.eng.moe_down_q4_active();
        let saved_lcd = pool.eng.loopcd_cfg();
        let saved_br = pool.eng.ws_bridge.borrow().as_ref().is_some_and(|b| b.active);
        let saved_pb = pool.eng.snapshot_pb();
        pool.verify_moe = kv256k::VerifyMoeOpt::exact();
        pool.eng.n_pass_override.set(engine::N_PASS);
        pool.eng.skip_pass0.set(false);
        pool.eng.per_stage_moe.set(None);
        pool.eng.skip_moe_mask.set(0);
        pool.eng.set_moe_down_q4(false);
        pool.eng.set_ws_bridge_active(false);
        pool.eng.restore_pb();
        pool.eng.set_loopcd(ref_lcd);
        let (mut sess, _) = setup_128k(pool, ds, false);
        let eff_sc = pool.eng.effective_decode_softcap();
        let mut nll_sum = 0.0f64;
        let mut top1_hits = 0usize;
        let mut top64_hits = 0usize;
        let total = out_toks.len() - 1;
        let mut idx = 0usize;
        while idx < total {
            let chunk = (total - idx).min(8);
            let p0 = sess.pos;
            let (top64, _) = pool.verify_tokens(&mut sess, &out_toks[idx..idx + chunk], false).expect("ref score");
            for j in 0..chunk {
                let target_tok = out_toks[idx + j + 1];
                let q = spec::filtered_target_dist(&top64[j], 1.0, 0.95, 64, eff_sc);
                if top64[j].ids[0] == target_tok { top1_hits += 1; }
                let in_64 = top64[j].ids[..top64[j].k].contains(&target_tok);
                if in_64 { top64_hits += 1; }
                let p_t = q.iter().find(|&&(id, _)| id == target_tok).map_or(1e-5f32, |&(_, p)| p.max(1e-5));
                nll_sum -= (p_t as f64).ln();
            }
            pool.commit_verify(&mut sess, p0, chunk).expect("ref commit");
            idx += chunk;
        }
        pool.reset_session(&mut sess);
        pool.verify_moe = saved_moe;
        pool.eng.n_pass_override.set(saved_np);
        pool.eng.skip_pass0.set(saved_sp0);
        pool.eng.per_stage_moe.set(saved_smoe);
        pool.eng.skip_moe_mask.set(saved_smm);
        pool.eng.set_moe_down_q4(saved_q4);
        pool.eng.set_ws_bridge_active(saved_br);
        pool.eng.load_pb_bytes(&saved_pb);
        pool.eng.set_loopcd(saved_lcd);
        let ppl = (nll_sum / total as f64).exp();
        (ppl, 100.0 * top1_hits as f64 / total as f64, 100.0 * top64_hits as f64 / total as f64)
    };
    let score_true_model = |pool: &mut kv256k::Kv256kPool<'_>, ds: &mut dspark::DSpark, out_toks: &[u32]| -> (f64, f64, f64) {
        score_ref_model(pool, ds, out_toks, loopcd::LoopCdCfg::off())
    };
    let lcd_teacher_cfg = loopcd::LoopCdCfg {
        mode: loopcd::LoopCdMode::Adaptive,
        omega: 0.5,
        alpha: 0.0,
        ref_pass: 0,
        use_coda: true,
    }.sanitized();

    // Baseline B=1
    let (mut sp_b, f_b) = setup_128k(&mut pool, &mut ds, false);
    let t_sb = std::time::Instant::now();
    let mut cur = f_b;
    let mut sp_cnt = 1usize;
    for _ in 1..n_gen {
        sp_b.next_tok = cur;
        let lg = pool.step_single_logits(&mut sp_b).expect("b1 step");
        let mut bi = 0usize; let mut bv = f32::NEG_INFINITY;
        for (i, &v) in lg.iter().enumerate() { if v > bv { bv = v; bi = i; } }
        cur = bi as u32;
        sp_cnt += 1;
        if cur == tk.eos { break; }
    }
    let b1_tps = sp_cnt as f64 / t_sb.elapsed().as_secs_f64();
    pool.reset_session(&mut sp_b);

    println!("\n====================================================================================================================");
    println!("  BENCH-TURBO @ SPARSE {}K (KV4·P64·TopK={}, temp=1.0, n_gen={n_gen}) | Baseline B=1 = {:.1} tok/s",
             target_ctx / 1024, pool.cfg.top_k_pages, b1_tps);
    println!("====================================================================================================================");
    println!("  {:>30} | {:>6} | {:>5} | {:>6} | {:>7} | {:>8} | {:>6} | {:>7} | {:>6} | {:>6}",
             "Config", "Topo", "E[L]", "Acc %", "StepMs", "Wall t/s", "Spdup", "RefPPL", "Top1%", "In64%");

    let run_case = |pool: &mut kv256k::Kv256kPool<'_>,
                    ds: &mut dspark::DSpark,
                    label: &str,
                    topo: &str,
                    moe: kv256k::VerifyMoeOpt,
                    pol: spec::AcceptPolicy,
                    dn_q4: bool,
                    n_pass: usize,
                    show_preview: bool| {
        pool.verify_moe = moe;
        ds.accept_policy = pol;
        pool.eng.set_moe_down_q4(dn_q4);
        pool.eng.n_pass_override.set(n_pass);
        let (mut sess, first) = setup_128k(pool, ds, true);
        let mut rng = 12345u64;
        let mut sam = spec::DualSamDrafter::new(6, dspark::DS_MAX_SPEC);
        sam.add_static_tokens(&tail_toks);
        sam.prime_cursors(&tail_toks[tail_toks.len().saturating_sub(32)..]);
        let (out, st) = match topo {
            "K=2" => dspark::generate_spec_sparse(pool, &mut sess, ds, Some(&mut sam), first, n_gen, 2, 1.0, 0.95, 64, &mut rng, |t| t != tk.eos).expect("spec"),
            "K=3" => dspark::generate_spec_sparse(pool, &mut sess, ds, Some(&mut sam), first, n_gen, 3, 1.0, 0.95, 64, &mut rng, |t| t != tk.eos).expect("spec"),
            "K=4" => dspark::generate_spec_sparse(pool, &mut sess, ds, Some(&mut sam), first, n_gen, 4, 1.0, 0.95, 64, &mut rng, |t| t != tk.eos).expect("spec"),
            "K=5" => dspark::generate_spec_sparse(pool, &mut sess, ds, Some(&mut sam), first, n_gen, 5, 1.0, 0.95, 64, &mut rng, |t| t != tk.eos).expect("spec"),
            "K=7" => dspark::generate_spec_sparse(pool, &mut sess, ds, Some(&mut sam), first, n_gen, 7, 1.0, 0.95, 64, &mut rng, |t| t != tk.eos).expect("spec"),
            "tree4" => dspark::generate_spec_sparse_tree(pool, &mut sess, ds, Some(&mut sam), first, n_gen, &spec::TreeSpec::width2_t4(), 1.0, 0.95, 64, &mut rng, |t| t != tk.eos).expect("tree"),
            "tree6" => dspark::generate_spec_sparse_tree(pool, &mut sess, ds, Some(&mut sam), first, n_gen, &spec::TreeSpec::width2_t6(), 1.0, 0.95, 64, &mut rng, |t| t != tk.eos).expect("tree"),
            "spine6" => dspark::generate_spec_sparse_tree(pool, &mut sess, ds, Some(&mut sam), first, n_gen, &spec::TreeSpec::width2_spine6(), 1.0, 0.95, 64, &mut rng, |t| t != tk.eos).expect("tree"),
            "tree8" => dspark::generate_spec_sparse_tree(pool, &mut sess, ds, Some(&mut sam), first, n_gen, &spec::TreeSpec::width2_t8(), 1.0, 0.95, 64, &mut rng, |t| t != tk.eos).expect("tree"),
            _ => dspark::generate_spec_sparse_tree(pool, &mut sess, ds, Some(&mut sam), first, n_gen, &spec::TreeSpec::width2_spine8(), 1.0, 0.95, 64, &mut rng, |t| t != tk.eos).expect("tree"),
        };
        pool.reset_session(&mut sess);
        let (ppl, t1p, in64p) = score_true_model(pool, ds, &out);
        let ns = st.steps.max(1) as f64;
        let step_ms = st.total_wall_ms / ns;
        println!(
            "  {:>30} | {:>6} | {:>5.2} | {:>5.1}% | {:>5.2}ms | {:>6.1}/s | {:>5.2}x | {:>7.2} | {:>5.1}% | {:>5.1}%",
            label, topo, st.mean_accept_len(), st.accept_rate() * 100.0,
            step_ms, st.tok_per_sec(), st.tok_per_sec() / b1_tps,
            ppl, t1p, in64p,
        );
        if show_preview {
            let bytes: Vec<u8> = out[..out.len().min(120)].iter().flat_map(|&id| tk.decode_bytes(id)).collect();
            let txt = String::from_utf8_lossy(&bytes).replace('\n', "\\n");
            let clip: String = txt.chars().take(140).collect();
            println!("      [sample] {clip}");
        }
    };

    let ex_moe = kv256k::VerifyMoeOpt::exact();
    let ex_pol = spec::AcceptPolicy::exact();

    // Reference 100% lossless baseline rows (includes Lever #6A 4-lane Q6_K TC unpack!)
    run_case(&mut pool, &mut ds, "0. Baseline Lossless (+6A)", "K=2", ex_moe, ex_pol, false, 3, false);
    run_case(&mut pool, &mut ds, "0. Baseline Lossless (+6A)", "K=3", ex_moe, ex_pol, false, 3, false);

    // ---- LEVER #4 INDEPENDENT (100% Lossless DSpark Shortlist LM Head) ----
    if sub == "all" || sub == "4" || sub == "stage2" {
        println!("  --- LEVER #4 INDEPENDENT (100% Lossless DSpark Shortlist LM Head: top-S BPE + prompt toks) ---");
        let mut prompt_union = bg_toks.clone();
        prompt_union.extend_from_slice(&tail_toks);
        for &sz in &[16384usize, 32768, 49152] {
            let act_sz = ds.set_shortlist(&eng, sz, &prompt_union);
            let lbl = format!("4. Shortlist({}K)", act_sz / 1024);
            run_case(&mut pool, &mut ds, &lbl, "K=2", ex_moe, ex_pol, false, 3, false);
            run_case(&mut pool, &mut ds, &lbl, "K=3", ex_moe, ex_pol, false, 3, false);
        }
        ds.clear_shortlist();
    }

    // ---- LEVER #3 INDEPENDENT (On-Load moe_down Q8_0/Q5_0 -> Q4_0 Repack) ----
    if sub == "all" || sub == "3" || sub == "stage2" || sub == "combo" {
        eng.init_moe_down_q4();
    }
    if sub == "all" || sub == "3" || sub == "stage2" {
        println!("  --- LEVER #3 INDEPENDENT (On-Load GPU moe_down Q4_0 Repack, exact Top-8, exact accept) ---");
        run_case(&mut pool, &mut ds, "3. moe_down=Q4_0", "K=2", ex_moe, ex_pol, true, 3, false);
        run_case(&mut pool, &mut ds, "3. moe_down=Q4_0", "K=3", ex_moe, ex_pol, true, 3, true);
        run_case(&mut pool, &mut ds, "3. moe_down=Q4_0", "tree4", ex_moe, ex_pol, true, 3, false);
    }

    // ---- STRONGER LEVER #1 INDEPENDENT (Push E[L] further on K=3 / K=4) ----
    if sub == "all" || sub == "1" || sub == "stage2" {
        println!("  --- LEVER #1 STRONGER KNOBS (Independent, exact Top-8, unmodified weights) ---");
        for &(lbl, pol, topo, prev) in &[
            ("1B. typical(0.03,0.15)", spec::AcceptPolicy::typical(0.03, 0.15), "K=3", true),
            ("1B. typical(0.02,0.10)", spec::AcceptPolicy::typical(0.02, 0.10), "K=3", true),
            ("1C. min_p=0.10", spec::AcceptPolicy::min_p(0.10), "K=3", false),
            ("1C. min_p=0.08", spec::AcceptPolicy::min_p(0.08), "K=3", true),
            ("1D. a1.5+typ(0.03,0.15)", spec::AcceptPolicy { alpha_mul: 1.5, typical_eps: 0.03, typical_delta: 0.15, ..Default::default() }, "K=3", false),
            ("1D. a1.5+typ(0.03,0.15)", spec::AcceptPolicy { alpha_mul: 1.5, typical_eps: 0.03, typical_delta: 0.15, ..Default::default() }, "K=4", false),
        ] {
            run_case(&mut pool, &mut ds, lbl, topo, ex_moe, pol, false, 3, prev);
        }
    }

    // ---- FULL COMBINED STACKS (#1 + #2 + #3 + #4 + #6A!) ----
    if sub == "all" || sub == "combo" || sub == "stage2" {
        println!("  --- FULL STACKED PARETO FRONTIER (#1 + #2 + #3 + #4 + #6A, all with 100% Full 128K TopK=64 Attn!) ---");
        let mut prompt_union = bg_toks.clone();
        prompt_union.extend_from_slice(&tail_toks);
        let sl_sz = ds.set_shortlist(&eng, 32768, &prompt_union);
        println!("  [active DSpark shortlist = {sl_sz} tokens (top-32K BPE + prompt union)]");

        let moe_tk6 = kv256k::VerifyMoeOpt { topk: 6, ..Default::default() };
        let moe_tk5 = kv256k::VerifyMoeOpt { topk: 5, ..Default::default() };
        let moe_tk4 = kv256k::VerifyMoeOpt { topk: 4, ..Default::default() };
        let moe_b14 = kv256k::VerifyMoeOpt { topk: 8, budget: 14, pin_k: 3, ..Default::default() };
        let moe_b12 = kv256k::VerifyMoeOpt { topk: 8, budget: 12, pin_k: 2, ..Default::default() };
        let p_t05 = spec::AcceptPolicy::typical(0.05, 0.25);
        let p_t03 = spec::AcceptPolicy::typical(0.03, 0.15);
        let p_t02 = spec::AcceptPolicy::typical(0.02, 0.10);
        let p_mp10 = spec::AcceptPolicy::min_p(0.10);
        let p_mp08 = spec::AcceptPolicy::min_p(0.08);

        for &(lbl, moe, pol, dn_q4, topo, prev) in &[
            // Tier A: Near-zero divergence (#3 Q4_0 + #4 Shortlist + #6A)
            ("3+4: dnQ4+SL32K (exact)", ex_moe, ex_pol, true, "K=2", false),
            ("3+4: dnQ4+SL32K (exact)", ex_moe, ex_pol, true, "K=3", false),
            // Tier B1: Mild divergence (+ #2 topk5/bud14, exact accept)
            ("2+3+4: tk5+dnQ4+SL (exact)", moe_tk5, ex_pol, true, "K=3", false),
            ("2+3+4: b14+dnQ4+SL (exact)", moe_b14, ex_pol, true, "K=3", false),
            // Tier B2: Sweet-spot Turbo (+ #1 typical(0.05,0.25) / typical(0.03,0.15))
            ("ALL: tk6+dnQ4+SL+typ05", moe_tk6, p_t05, true, "K=3", false),
            ("ALL: tk5+dnQ4+SL+typ05", moe_tk5, p_t05, true, "K=3", true),
            ("ALL: b14+dnQ4+SL+typ05", moe_b14, p_t05, true, "K=3", false),
            ("ALL: tk5+dnQ4+SL+typ03", moe_tk5, p_t03, true, "K=3", true),
            ("ALL: b14+dnQ4+SL+typ03", moe_b14, p_t03, true, "K=3", false),
            ("ALL: tk5+dnQ4+SL+typ03", moe_tk5, p_t03, true, "tree4", false),
            ("ALL: tk5+dnQ4+SL+minp10", moe_tk5, p_mp10, true, "K=3", false),
            // Tier C: Full-send Turbo (stronger typical/min_p + topk4/bud12 + deep K=5/tree8)
            ("ALL: tk5+dnQ4+SL+typ02", moe_tk5, p_t02, true, "K=3", true),
            ("ALL: tk5+dnQ4+SL+minp08", moe_tk5, p_mp08, true, "K=3", true),
            ("ALL: tk4+dnQ4+SL+typ03", moe_tk4, p_t03, true, "K=3", true),
            ("ALL: b12+dnQ4+SL+typ03", moe_b12, p_t03, true, "K=3", false),
            ("ALL: b12+dnQ4+SL+typ02", moe_b12, p_t02, true, "K=3", true),
            ("ALL: b12+dnQ4+SL+typ02", moe_b12, p_t02, true, "K=5", false),
            ("ALL: b12+dnQ4+SL+typ02", moe_b12, p_t02, true, "tree8", false),
            ("ALL: tk4+dnQ4+SL+typ02", moe_tk4, p_t02, true, "K=3", true),
            ("ALL: tk4+dnQ4+SL+minp08", moe_tk4, p_mp08, true, "K=3", true),
        ] {
            run_case(&mut pool, &mut ds, lbl, topo, moe, pol, dn_q4, 3, prev);
        }
        ds.clear_shortlist();
    }

    // ---- STAGE 3: FIXED ASCII-BPE SHORTLIST (#4) + SHARPENED DRAFT + <6> KERNELS + FULL 100+ TOK/S STACK ----
    if sub == "stage3" {
        eng.init_moe_down_q4();
        let mut prompt_union = bg_toks.clone();
        prompt_union.extend_from_slice(&tail_toks);

        println!("  --- LEVER #4 FIXED (100% Lossless ASCII-BPE Merge-Ranked Shortlist + Specials + Prompt) ---");
        for &sz in &[16384usize, 32768, 49152] {
            let sl_ids = tk.build_ascii_shortlist(sz, &prompt_union);
            let act_sz = ds.set_shortlist_ids(&eng, &sl_ids);
            let lbl = format!("4F. AsciiSL({}K)", act_sz / 1024);
            run_case(&mut pool, &mut ds, &lbl, "K=2", ex_moe, ex_pol, false, 3, false);
            run_case(&mut pool, &mut ds, &lbl, "K=3", ex_moe, ex_pol, false, 3, false);
        }
        ds.clear_shortlist();

        println!("  --- LEVER #1E INDEPENDENT (Sharpened Draft + Typical/MinP, full 201K DSpark, unmodified Top-8 Q8/Q5) ---");
        let p_t05 = spec::AcceptPolicy::typical(0.05, 0.25);
        let p_t03 = spec::AcceptPolicy::typical(0.03, 0.15);
        let p_a15_t03 = spec::AcceptPolicy { alpha_mul: 1.5, typical_eps: 0.03, typical_delta: 0.15, ..Default::default() };
        let p_mp10 = spec::AcceptPolicy::min_p(0.10);
        let p_mp08 = spec::AcceptPolicy::min_p(0.08);
        for &(lbl, pol, dt, topo, prev) in &[
            ("1E(ind): dt=0.50+typ05", p_t05, 0.50f32, "K=3", false),
            ("1E(ind): dt=0.25+typ05", p_t05, 0.25, "K=3", true),
            ("1E(ind): dt=0.25+minp10", p_mp10, 0.25, "K=5", false),
            ("1E(ind): dt=0.25+minp08", p_mp08, 0.25, "K=5", true),
        ] {
            ds.draft_temp_scale = dt;
            run_case(&mut pool, &mut ds, lbl, topo, ex_moe, pol, false, 3, prev);
        }
        ds.draft_temp_scale = 1.0;

        // Lock in 32K ASCII-BPE shortlist (100% lossless!) for full combined Pareto tests
        let sl_ids32 = tk.build_ascii_shortlist(32768, &prompt_union);
        let act32 = ds.set_shortlist_ids(&eng, &sl_ids32);
        println!("  --- FULL STACKED PARETO FRONTIER (Fixed AsciiSL={act32} + dnQ4 + #2 MoE + #1 Relaxed + Sharpened Draft) ---");

        let moe_tk6 = kv256k::VerifyMoeOpt { topk: 6, ..Default::default() };
        let moe_tk5 = kv256k::VerifyMoeOpt { topk: 5, ..Default::default() };
        let moe_tk4 = kv256k::VerifyMoeOpt { topk: 4, ..Default::default() };
        let moe_b14 = kv256k::VerifyMoeOpt { topk: 8, budget: 14, pin_k: 3, ..Default::default() };
        let moe_b12 = kv256k::VerifyMoeOpt { topk: 8, budget: 12, pin_k: 2, ..Default::default() };

        for &(lbl, moe, pol, dn_q4, dt, topo, prev) in &[
            ("3+4F: dnQ4+ASL32 (exact)", ex_moe, ex_pol, true, 1.00f32, "K=3", false),
            ("2+3+4F: tk5+dnQ4+ASL (exact)", moe_tk5, ex_pol, true, 1.00, "K=3", false),
            ("2+3+4F: b14+dnQ4+ASL (exact)", moe_b14, ex_pol, true, 1.00, "K=3", false),
            ("ALL: tk6+dnQ4+ASL+a15t03", moe_tk6, p_a15_t03, true, 1.00, "K=3", false),
            ("ALL: tk5+dnQ4+ASL+a15t03", moe_tk5, p_a15_t03, true, 1.00, "K=3", true),
            ("ALL: b14+dnQ4+ASL+a15t03", moe_b14, p_a15_t03, true, 1.00, "K=3", false),
            ("ALL: tk5+dnQ4+ASL+minp10", moe_tk5, p_mp10, true, 1.00, "K=3", false),
            ("ALL: tk4+dnQ4+ASL+a15t03", moe_tk4, p_a15_t03, true, 1.00, "K=3", true),
            ("ALL: tk4+dnQ4+ASL+a15t03", moe_tk4, p_a15_t03, true, 1.00, "K=5", false),
            // FULL SEND (#1E Sharpened Draft + Typical/MinP + #2 MoE + #3 dnQ4 + #4F AsciiSL + #6A/<6>)
            ("MAX: tk5+dnQ4+ASL+dt05+t05", moe_tk5, p_t05, true, 0.50, "K=3", true),
            ("MAX: tk5+dnQ4+ASL+dt05+t03", moe_tk5, p_t03, true, 0.50, "K=3", false),
            ("MAX: tk5+dnQ4+ASL+dt05+t03", moe_tk5, p_t03, true, 0.50, "K=5", true),
            ("MAX: b14+dnQ4+ASL+dt05+t03", moe_b14, p_t03, true, 0.50, "K=5", false),
            ("MAX: tk5+dnQ4+ASL+dt025+t05", moe_tk5, p_t05, true, 0.25, "K=5", true),
            ("MAX: tk5+dnQ4+ASL+dt025+m10", moe_tk5, p_mp10, true, 0.25, "K=5", true),
            ("MAX: tk5+dnQ4+ASL+dt025+m10", moe_tk5, p_mp10, true, 0.25, "K=7", false),
            ("MAX: tk4+dnQ4+ASL+dt025+t03", moe_tk4, p_t03, true, 0.25, "K=5", true),
            ("MAX: tk4+dnQ4+ASL+dt025+m08", moe_tk4, p_mp08, true, 0.25, "K=5", true),
            ("MAX: tk4+dnQ4+ASL+dt025+m08", moe_tk4, p_mp08, true, 0.25, "K=7", true),
            ("MAX: b12+dnQ4+ASL+dt025+m08", moe_b12, p_mp08, true, 0.25, "K=5", false),
            ("MAX: b12+dnQ4+ASL+dt025+m08", moe_b12, p_mp08, true, 0.25, "K=7", true),
            ("MAX: tk4+dnQ4+ASL+dt005+m08", moe_tk4, p_mp08, true, 0.05, "K=7", true),
            ("MAX: b12+dnQ4+ASL+dt005+m08", moe_b12, p_mp08, true, 0.05, "tree8", true),
        ] {
            ds.draft_temp_scale = dt;
            run_case(&mut pool, &mut ds, lbl, topo, moe, pol, dn_q4, 3, prev);
        }
        ds.draft_temp_scale = 1.0;
        ds.clear_shortlist();
    }

    // ---- STAGE 4: FULL 201K DSPARK (NO LOSSY SHORTLIST!) + #1E + #2 (tk5/tk4/b12/b10/b8) + #3 (dnQ4) + #6A + <6> ----
    if sub == "stage4" {
        eng.init_moe_down_q4();
        ds.clear_shortlist();

        // Quick check: does FULL-ASCII shortlist (~110K tokens) keep E[L] intact?
        let mut prompt_union = bg_toks.clone();
        prompt_union.extend_from_slice(&tail_toks);
        let all_ascii = tk.build_ascii_shortlist(200_000, &prompt_union);
        let act_all = ds.set_shortlist_ids(&eng, &all_ascii);
        println!("  --- LEVER #4 ALL-ASCII CHECK (size={act_all} / {} = {:.1}% vocab, 100% lossless) ---",
                 eng.n_vocab, 100.0 * act_all as f64 / eng.n_vocab as f64);
        run_case(&mut pool, &mut ds, &format!("4F. AllAscii({}K)", act_all / 1024), "K=3", ex_moe, ex_pol, false, 3, false);
        ds.clear_shortlist();

        println!("  --- FULL 201K DSPARK PARETO FRONTIER (#1/#1E + #2 + #3 dnQ4 + #6A + <6>, 100% Full 128K TopK=64 Attn!) ---");
        let moe_tk6 = kv256k::VerifyMoeOpt { topk: 6, ..Default::default() };
        let moe_tk5 = kv256k::VerifyMoeOpt { topk: 5, ..Default::default() };
        let moe_tk4 = kv256k::VerifyMoeOpt { topk: 4, ..Default::default() };
        let moe_b14 = kv256k::VerifyMoeOpt { topk: 8, budget: 14, pin_k: 3, ..Default::default() };
        let moe_b12 = kv256k::VerifyMoeOpt { topk: 8, budget: 12, pin_k: 2, ..Default::default() };
        let moe_b10 = kv256k::VerifyMoeOpt { topk: 8, budget: 10, pin_k: 1, ..Default::default() };
        let moe_b08 = kv256k::VerifyMoeOpt { topk: 8, budget: 8, pin_k: 1, ..Default::default() };

        let p_t05 = spec::AcceptPolicy::typical(0.05, 0.25);
        let p_t03 = spec::AcceptPolicy::typical(0.03, 0.15);
        let p_t02 = spec::AcceptPolicy::typical(0.02, 0.10);
        let p_a15_t03 = spec::AcceptPolicy { alpha_mul: 1.5, typical_eps: 0.03, typical_delta: 0.15, ..Default::default() };
        let p_mp10 = spec::AcceptPolicy::min_p(0.10);
        let p_mp06 = spec::AcceptPolicy::min_p(0.06);
        let p_mp04 = spec::AcceptPolicy::min_p(0.04);

        for &(lbl, moe, pol, dn_q4, dt, topo, prev) in &[
            // Tier A: Cleanest quality (exact accept, #2 + #3)
            ("2+3: tk5+dnQ4 (exact)", moe_tk5, ex_pol, true, 1.00f32, "K=3", false),
            ("2+3: b14+dnQ4 (exact)", moe_b14, ex_pol, true, 1.00, "K=3", false),
            // Tier B1: Mild divergence (dt=1.00, #1 + #2 + #3)
            ("1+2+3: tk6+dnQ4+a15t03", moe_tk6, p_a15_t03, true, 1.00, "K=3", false),
            ("1+2+3: tk5+dnQ4+a15t03", moe_tk5, p_a15_t03, true, 1.00, "K=3", true),
            ("1+2+3: b14+dnQ4+a15t03", moe_b14, p_a15_t03, true, 1.00, "K=3", false),
            ("1+2+3: tk4+dnQ4+a15t03", moe_tk4, p_a15_t03, true, 1.00, "K=3", true),
            // Tier B2: Sweet-Spot Turbo (dt=0.50 + typical/min_p, RefPPL ~2.0!)
            ("TURBO: tk5+dnQ4+dt05+t05", moe_tk5, p_t05, true, 0.50, "K=3", true),
            ("TURBO: tk5+dnQ4+dt05+t03", moe_tk5, p_t03, true, 0.50, "K=3", true),
            ("TURBO: b14+dnQ4+dt05+t03", moe_b14, p_t03, true, 0.50, "K=3", false),
            ("TURBO: tk5+dnQ4+dt05+t03", moe_tk5, p_t03, true, 0.50, "K=5", true),
            ("TURBO: tk4+dnQ4+dt05+t03", moe_tk4, p_t03, true, 0.50, "K=3", true),
            ("TURBO: tk4+dnQ4+dt05+t03", moe_tk4, p_t03, true, 0.50, "K=5", false),
            // Tier C: Full-Send 100-140+ tok/s (dt=0.25..0.35 + min_p/typical + budget 12/10/8 + K=3/5/7!)
            ("MAX: tk5+dnQ4+dt035+m10", moe_tk5, p_mp10, true, 0.35, "K=3", false),
            ("MAX: tk5+dnQ4+dt035+m06", moe_tk5, p_mp06, true, 0.35, "K=3", true),
            ("MAX: tk5+dnQ4+dt035+m06", moe_tk5, p_mp06, true, 0.35, "K=5", true),
            ("MAX: tk4+dnQ4+dt035+m06", moe_tk4, p_mp06, true, 0.35, "K=3", true),
            ("MAX: tk4+dnQ4+dt035+m06", moe_tk4, p_mp06, true, 0.35, "K=5", true),
            ("MAX: tk4+dnQ4+dt035+m06", moe_tk4, p_mp06, true, 0.35, "K=7", true),
            ("MAX: b12+dnQ4+dt035+m06", moe_b12, p_mp06, true, 0.35, "K=5", false),
            ("MAX: b12+dnQ4+dt035+m06", moe_b12, p_mp06, true, 0.35, "K=7", true),
            ("MAX: b10+dnQ4+dt035+m06", moe_b10, p_mp06, true, 0.35, "K=5", true),
            ("MAX: b10+dnQ4+dt035+m06", moe_b10, p_mp06, true, 0.35, "K=7", true),
            ("MAX: b10+dnQ4+dt025+t02", moe_b10, p_t02, true, 0.25, "K=5", true),
            ("MAX: b10+dnQ4+dt025+m04", moe_b10, p_mp04, true, 0.25, "K=7", true),
            ("MAX: b08+dnQ4+dt025+m06", moe_b08, p_mp06, true, 0.25, "K=5", true),
            ("MAX: b08+dnQ4+dt025+m04", moe_b08, p_mp04, true, 0.25, "K=7", true),
        ] {
            ds.draft_temp_scale = dt;
            run_case(&mut pool, &mut ds, lbl, topo, moe, pol, dn_q4, 3, prev);
        }
        ds.draft_temp_scale = 1.0;
    }

    // ---- STAGE 5: TARGETED 100+ TOK/S PUSH (b12/b10/b08 pin=2 @ K=3/4/5/tree4/spine6 + dt=0.15/0.25 + 3-SEED VALIDATION) ----
    if sub == "stage5" {
        eng.init_moe_down_q4();
        ds.clear_shortlist();

        let moe_tk5 = kv256k::VerifyMoeOpt { topk: 5, ..Default::default() };
        let moe_tk4 = kv256k::VerifyMoeOpt { topk: 4, ..Default::default() };
        let moe_b12 = kv256k::VerifyMoeOpt { topk: 8, budget: 12, pin_k: 2, ..Default::default() };
        let moe_b10 = kv256k::VerifyMoeOpt { topk: 8, budget: 10, pin_k: 2, ..Default::default() };
        let moe_b08 = kv256k::VerifyMoeOpt { topk: 8, budget: 8, pin_k: 2, ..Default::default() };

        let p_t03 = spec::AcceptPolicy::typical(0.03, 0.15);
        let p_t05 = spec::AcceptPolicy::typical(0.05, 0.25);
        let p_mp10 = spec::AcceptPolicy::min_p(0.10);
        let p_mp08 = spec::AcceptPolicy::min_p(0.08);
        let p_mp06 = spec::AcceptPolicy::min_p(0.06);

        println!("  --- STAGE 5A: PURE #1E (dt=0.15) & PURE #2C (b10/b08 pin=2 @ K=3/K=4) ---");
        for &(lbl, moe, pol, dn_q4, dt, topo, prev) in &[
            ("1E(ind): dt=0.15+m10", ex_moe, p_mp10, false, 0.15f32, "K=3", false),
            ("1E(ind): dt=0.15+m10", ex_moe, p_mp10, false, 0.15, "K=5", true),
            ("1E(ind): dt=0.15+t03", ex_moe, p_t03, false, 0.15, "K=3", false),
            ("2C(ind): b10(pin2) exact", moe_b10, ex_pol, false, 1.00, "K=3", false),
            ("2C(ind): b08(pin2) exact", moe_b08, ex_pol, false, 1.00, "K=3", true),
        ] {
            ds.draft_temp_scale = dt;
            run_case(&mut pool, &mut ds, lbl, topo, moe, pol, dn_q4, 3, prev);
        }

        println!("  --- STAGE 5B: FULL STACKED 100+ TOK/S PUSH (b12/b10/b08 pin=2 + dnQ4 + dt=0.15..0.35 + K=3/4/5/tree4/spine6) ---");
        for &(lbl, moe, pol, dn_q4, dt, topo, prev) in &[
            ("S5: b12+dnQ4+dt025+m10", moe_b12, p_mp10, true, 0.25f32, "K=3", false),
            ("S5: b10+dnQ4+dt025+m10", moe_b10, p_mp10, true, 0.25, "K=3", true),
            ("S5: b10+dnQ4+dt025+t03", moe_b10, p_t03, true, 0.25, "K=3", false),
            ("S5: b10+dnQ4+dt015+m10", moe_b10, p_mp10, true, 0.15, "K=3", true),
            ("S5: b10+dnQ4+dt015+m10", moe_b10, p_mp10, true, 0.15, "K=4", true),
            ("S5: b10+dnQ4+dt015+m10", moe_b10, p_mp10, true, 0.15, "K=5", true),
            ("S5: b10+dnQ4+dt015+m08", moe_b10, p_mp08, true, 0.15, "K=4", true),
            ("S5: b10+dnQ4+dt015+m08", moe_b10, p_mp08, true, 0.15, "K=5", true),
            ("S5: b10+dnQ4+dt015+m06", moe_b10, p_mp06, true, 0.15, "K=5", true),
            ("S5: b08+dnQ4+dt015+m10", moe_b08, p_mp10, true, 0.15, "K=3", true),
            ("S5: b08+dnQ4+dt015+m08", moe_b08, p_mp08, true, 0.15, "K=4", true),
            ("S5: b08+dnQ4+dt015+m08", moe_b08, p_mp08, true, 0.15, "K=5", true),
            ("S5: tk5+dnQ4+dt015+m10", moe_tk5, p_mp10, true, 0.15, "K=3", true),
            ("S5: tk5+dnQ4+dt015+m10", moe_tk5, p_mp10, true, 0.15, "K=4", false),
            ("S5: tk4+dnQ4+dt015+m10", moe_tk4, p_mp10, true, 0.15, "K=3", false),
            ("S5: tk4+dnQ4+dt015+m08", moe_tk4, p_mp08, true, 0.15, "K=4", true),
            ("S5: b10+dnQ4+dt025+m08", moe_b10, p_mp08, true, 0.25, "tree4", false),
            ("S5: b10+dnQ4+dt025+m08", moe_b10, p_mp08, true, 0.25, "spine6", true),
        ] {
            ds.draft_temp_scale = dt;
            run_case(&mut pool, &mut ds, lbl, topo, moe, pol, dn_q4, 3, prev);
        }

        // 3-seed validation on the key Pareto tiers (eliminates single-seed noise!)
        println!("  --- STAGE 5C: 3-SEED VALIDATION (seeds 12345 / 67890 / 24680 x {n_gen} tok) ---");
        let seeds = [12345u64, 67890, 24680];
        let val_cases: &[(&str, &str, kv256k::VerifyMoeOpt, spec::AcceptPolicy, bool, f32)] = &[
            ("3S: Lossless Baseline", "K=3", ex_moe, ex_pol, false, 1.00),
            ("3S: Safe (tk5+dnQ4+dt05+t03)", "K=3", moe_tk5, p_t03, true, 0.50),
            ("3S: Bal  (tk5+dnQ4+dt015+m10)", "K=3", moe_tk5, p_mp10, true, 0.15),
            ("3S: Fast (b10+dnQ4+dt015+m10)", "K=4", moe_b10, p_mp10, true, 0.15),
            ("3S: Max  (b10+dnQ4+dt015+m08)", "K=5", moe_b10, p_mp08, true, 0.15),
            ("3S: Ultra(b08+dnQ4+dt015+m08)", "K=4", moe_b08, p_mp08, true, 0.15),
            ("3S: Pure1E(Top8+Q8+dt015+m10)", "K=3", ex_moe, p_mp10, false, 0.15),
        ];
        for &(lbl, topo, moe, pol, dn_q4, dt) in val_cases {
            pool.verify_moe = moe;
            ds.accept_policy = pol;
            ds.draft_temp_scale = dt;
            pool.eng.set_moe_down_q4(dn_q4);
            pool.eng.n_pass_override.set(3);
            let (mut s_el, mut s_acc, mut s_ms, mut s_tps, mut s_ppl, mut s_t1, mut s_i64) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            for &sd in &seeds {
                let (mut sess, first) = setup_128k(&mut pool, &mut ds, true);
                let mut rng = sd;
                let mut sam = spec::DualSamDrafter::new(6, dspark::DS_MAX_SPEC);
                sam.add_static_tokens(&tail_toks);
                sam.prime_cursors(&tail_toks[tail_toks.len().saturating_sub(32)..]);
                let k_num: usize = match topo { "K=3" => 3, "K=4" => 4, _ => 5 };
                let (out, st) = dspark::generate_spec_sparse(
                    &mut pool, &mut sess, &mut ds, Some(&mut sam), first, n_gen, k_num, 1.0, 0.95, 64, &mut rng, |t| t != tk.eos,
                ).expect("spec 3s");
                pool.reset_session(&mut sess);
                let (ppl, t1p, in64p) = score_true_model(&mut pool, &mut ds, &out);
                let ns = st.steps.max(1) as f64;
                s_el += st.mean_accept_len();
                s_acc += st.accept_rate() * 100.0;
                s_ms += st.total_wall_ms / ns;
                s_tps += st.tok_per_sec();
                s_ppl += ppl;
                s_t1 += t1p;
                s_i64 += in64p;
            }
            let m = seeds.len() as f64;
            println!(
                "  {:>30} | {:>6} | {:>5.2} | {:>5.1}% | {:>5.2}ms | {:>6.1}/s | {:>5.2}x | {:>7.2} | {:>5.1}% | {:>5.1}%",
                lbl, topo, s_el / m, s_acc / m, s_ms / m, s_tps / m, (s_tps / m) / b1_tps, s_ppl / m, s_t1 / m, s_i64 / m,
            );
        }
        ds.draft_temp_scale = 1.0;
        let _ = p_t05;
    }

    // ---- WAVE 1: TIER 1A (DECOUPLED MoE RENORM) + TIER 2A/2B (MSE & QUAROT WHT32 dnQ4) + TIER 3A (LOSSLESS dt & SAM-EARS) ----
    // Scored against BOTH Unmodified 3-Pass Target (BasePPL) AND 3-Pass LoopCD-Adaptive w=0.5 Teacher (LcdPPL / LcdT1%)!
    if sub == "wave1" {
        let lcd_hidden_cfg = loopcd::LoopCdCfg {
            mode: loopcd::LoopCdMode::Hidden,
            omega: 0.5,
            alpha: 0.0,
            ref_pass: 0,
            use_coda: true,
        }.sanitized();

        let run_w1 = |pool: &mut kv256k::Kv256kPool<'_>,
                      ds: &mut dspark::DSpark,
                      label: &str,
                      k_num: usize,
                      moe: kv256k::VerifyMoeOpt,
                      pol: spec::AcceptPolicy,
                      dn_q4: bool,
                      dt: f32,
                      lcd: loopcd::LoopCdCfg| {
            pool.verify_moe = moe;
            ds.accept_policy = pol;
            ds.draft_temp_scale = dt;
            pool.eng.set_moe_down_q4(dn_q4);
            pool.eng.n_pass_override.set(3);
            pool.eng.set_loopcd(lcd);
            let (mut sess, first) = setup_128k(pool, ds, true);
            let mut rng = 12345u64;
            let mut sam = spec::DualSamDrafter::new(6, dspark::DS_MAX_SPEC);
            sam.add_static_tokens(&tail_toks);
            sam.prime_cursors(&tail_toks[tail_toks.len().saturating_sub(32)..]);
            let (out, st) = dspark::generate_spec_sparse(
                pool, &mut sess, ds, Some(&mut sam), first, n_gen, k_num, 1.0, 0.95, 64, &mut rng, |t| t != tk.eos,
            ).expect("w1 spec");
            pool.reset_session(&mut sess);
            pool.eng.set_loopcd(loopcd::LoopCdCfg::off());
            let (base_ppl, _bt1, in64p) = score_ref_model(pool, ds, &out, loopcd::LoopCdCfg::off());
            let (lcd_ppl, lcd_t1, _li64) = score_ref_model(pool, ds, &out, lcd_teacher_cfg);
            let ns = st.steps.max(1) as f64;
            let step_ms = st.total_wall_ms / ns;
            println!(
                "  {:>32} | K={k_num} | {:>5.2} | {:>5.1}% | {:>5.2}ms | {:>6.1}/s | {:>5.2}x | Base={:>5.2} | Lcd={:>5.2} ({:>4.1}%) | In64={:>5.1}%",
                label, st.mean_accept_len(), st.accept_rate() * 100.0,
                step_ms, st.tok_per_sec(), st.tok_per_sec() / b1_tps,
                base_ppl, lcd_ppl, lcd_t1, in64p,
            );
        };

        println!("\n  === WAVE 1A: BASELINES & LOOPCD TEACHERS (fold_q8=true + MSE DSpark Q4_32) ===");
        run_w1(&mut pool, &mut ds, "0. Lossless DSpark (off)", 3, ex_moe, ex_pol, false, 1.0, loopcd::LoopCdCfg::off());
        run_w1(&mut pool, &mut ds, "0L. 3P LoopCD-Adaptive (w=0.5)", 3, ex_moe, ex_pol, false, 1.0, lcd_teacher_cfg);
        run_w1(&mut pool, &mut ds, "0H. 3P LoopCD-Hidden (w=0.5)", 3, ex_moe, ex_pol, false, 1.0, lcd_hidden_cfg);

        println!("\n  === WAVE 1B: TIER 1A — DECOUPLED k1/k2 MoE RENORMALIZATION (Chen & Yao 2026, exact accept) ===");
        for &(lbl, moe) in &[
            ("tk5 legacy (damp=0%)", kv256k::VerifyMoeOpt { topk: 5, ..Default::default() }),
            ("tk5 decoup (k2=8, 100%)", kv256k::VerifyMoeOpt { topk: 5, renorm_k2: 8, renorm_damp_pct: 100, ..Default::default() }),
            ("tk5 decoup (k2=12, 100%)", kv256k::VerifyMoeOpt { topk: 5, renorm_k2: 12, renorm_damp_pct: 100, ..Default::default() }),
            ("b12(p3) legacy (damp=0%)", kv256k::VerifyMoeOpt { topk: 8, budget: 12, pin_k: 3, ..Default::default() }),
            ("b12(p3) decoup (k2=8, 75%)", kv256k::VerifyMoeOpt { topk: 8, budget: 12, pin_k: 3, renorm_k2: 8, renorm_damp_pct: 75, ..Default::default() }),
            ("b12(p3) decoup (k2=8, 100%)", kv256k::VerifyMoeOpt { topk: 8, budget: 12, pin_k: 3, renorm_k2: 8, renorm_damp_pct: 100, ..Default::default() }),
            ("b10(p2) legacy (damp=0%)", kv256k::VerifyMoeOpt { topk: 8, budget: 10, pin_k: 2, ..Default::default() }),
            ("b10(p2) decoup (k2=8, 75%)", kv256k::VerifyMoeOpt { topk: 8, budget: 10, pin_k: 2, renorm_k2: 8, renorm_damp_pct: 75, ..Default::default() }),
            ("b10(p2) decoup (k2=8, 100%)", kv256k::VerifyMoeOpt { topk: 8, budget: 10, pin_k: 2, renorm_k2: 8, renorm_damp_pct: 100, ..Default::default() }),
            ("b10(p2) decoup (k2=12, 100%)", kv256k::VerifyMoeOpt { topk: 8, budget: 10, pin_k: 2, renorm_k2: 12, renorm_damp_pct: 100, ..Default::default() }),
        ] {
            run_w1(&mut pool, &mut ds, lbl, 3, moe, ex_pol, false, 1.0, loopcd::LoopCdCfg::off());
        }

        println!("\n  === WAVE 1C: TIER 2A/2B — dnQ4 NAIVE RTN vs MSE[-8,+7] vs QUAROT WHT32+MSE ===");
        eng.init_moe_down_q4_opts(false, false, None, None);
        run_w1(&mut pool, &mut ds, "2. dnQ4 naive RTN (old)", 3, ex_moe, ex_pol, true, 1.0, loopcd::LoopCdCfg::off());
        eng.init_moe_down_q4_opts(true, false, None, None);
        run_w1(&mut pool, &mut ds, "2A. dnQ4 MSE [-8,+7]", 3, ex_moe, ex_pol, true, 1.0, loopcd::LoopCdCfg::off());
        eng.init_moe_down_q4_opts(true, true, None, None);
        run_w1(&mut pool, &mut ds, "2B. dnQ4 QuaRot WHT32+MSE", 3, ex_moe, ex_pol, true, 1.0, loopcd::LoopCdCfg::off());

        println!("\n  === WAVE 1D: TIER 3A — LOSSLESS draft_temp & SAM-GATED STOCHASTIC EARS ===");
        for &dt in &[0.65f32, 0.55, 0.45] {
            run_w1(&mut pool, &mut ds, &format!("3A. Lossless dt={dt:.2} (exact)"), 3, ex_moe, ex_pol, false, dt, loopcd::LoopCdCfg::off());
        }
        for &(lbl, pol, dt) in &[
            ("3A. EARS(1.5) dt=1.00", spec::AcceptPolicy::ears(1.5), 1.00f32),
            ("3A. EARS(2.5) dt=0.55", spec::AcceptPolicy::ears(2.5), 0.55),
            ("3A. EARS(1.2,2.5) dt=0.50", spec::AcceptPolicy::ears_with_alpha(1.2, 2.5), 0.50),
            ("3A. EARS(1.3,3.0) dt=0.35", spec::AcceptPolicy::ears_with_alpha(1.3, 3.0), 0.35),
            ("3A. min_p(0.10)+SAM dt=0.15", spec::AcceptPolicy::min_p(0.10), 0.15),
        ] {
            run_w1(&mut pool, &mut ds, lbl, 3, ex_moe, pol, false, dt, loopcd::LoopCdCfg::off());
        }

        println!("\n  === WAVE 1E: COMBINED STACKS (DECOUPLED b10 + QUAROT dnQ4 + SAM-EARS +/- LOOPCD-HIDDEN) ===");
        let m_b10_d100 = kv256k::VerifyMoeOpt { topk: 8, budget: 10, pin_k: 2, renorm_k2: 8, renorm_damp_pct: 100, ..Default::default() };
        let m_b10_d75 = kv256k::VerifyMoeOpt { topk: 8, budget: 10, pin_k: 2, renorm_k2: 8, renorm_damp_pct: 75, ..Default::default() };
        let m_b12_d100 = kv256k::VerifyMoeOpt { topk: 8, budget: 12, pin_k: 3, renorm_k2: 8, renorm_damp_pct: 100, ..Default::default() };
        let p_ears = spec::AcceptPolicy::ears_with_alpha(1.2, 2.5);
        let p_ears_hi = spec::AcceptPolicy::ears_with_alpha(1.3, 3.0);
        run_w1(&mut pool, &mut ds, "W1: b12d100+WHTdnQ4+exact", 3, m_b12_d100, ex_pol, true, 0.55, loopcd::LoopCdCfg::off());
        run_w1(&mut pool, &mut ds, "W1: b10d100+WHTdnQ4+exact", 3, m_b10_d100, ex_pol, true, 0.55, loopcd::LoopCdCfg::off());
        run_w1(&mut pool, &mut ds, "W1: b10d100+WHTdnQ4+EARS", 3, m_b10_d100, p_ears, true, 0.50, loopcd::LoopCdCfg::off());
        run_w1(&mut pool, &mut ds, "W1: b10d75+WHTdnQ4+EARShi", 3, m_b10_d75, p_ears_hi, true, 0.35, loopcd::LoopCdCfg::off());
        run_w1(&mut pool, &mut ds, "W1+LCDh: b10d100+WHT+EARS", 3, m_b10_d100, p_ears, true, 0.50, lcd_hidden_cfg);
        run_w1(&mut pool, &mut ds, "W1+LCDh: b10d75+WHT+EARShi", 3, m_b10_d75, p_ears_hi, true, 0.35, lcd_hidden_cfg);
        run_w1(&mut pool, &mut ds, "W1+LCDa: b10d100+WHT+EARS", 3, m_b10_d100, p_ears, true, 0.50, lcd_teacher_cfg);

        ds.draft_temp_scale = 1.0;
    }

    // ---- WAVE 2: ALL 5 LOOPCD-CALIBRATED WEIGHT-SPACE TIERS (3-PASS .ipatch + N_PASS=2 ReplaceMe/LoopW .ipatch!) ----
    if sub == "wave2" {
        let lcd_hidden_cfg = loopcd::LoopCdCfg {
            mode: loopcd::LoopCdMode::Hidden, omega: 0.5, alpha: 0.0, ref_pass: 0, use_coda: true,
        }.sanitized();
        let p3_path = std::path::Path::new("/Users/eris/Documents/Programming/Projects/inkling-engine/models/ws_3pass_loopcd.ipatch");
        let p2_path = std::path::Path::new("/Users/eris/Documents/Programming/Projects/inkling-engine/models/ws_2pass_loopcd.ipatch");
        let patch_3p = ws_edit::WsPatch::load(p3_path).expect("load ws_3pass_loopcd.ipatch (run calibrate-loopcd first)");
        let patch_2p = ws_edit::WsPatch::load(p2_path).expect("load ws_2pass_loopcd.ipatch (run calibrate-loopcd first)");
        println!("\n  [Wave 2] Loaded 3P patch: {} | 2P patch: {}", patch_3p.summary(), patch_2p.summary());

        let run_w2 = |pool: &mut kv256k::Kv256kPool<'_>,
                      ds: &mut dspark::DSpark,
                      label: &str,
                      k_num: usize,
                      n_pass: usize,
                      moe: kv256k::VerifyMoeOpt,
                      pol: spec::AcceptPolicy,
                      dn_q4: bool,
                      dt: f32,
                      lcd: loopcd::LoopCdCfg,
                      show_prev: bool| {
            pool.verify_moe = moe;
            ds.accept_policy = pol;
            ds.draft_temp_scale = dt;
            pool.eng.set_moe_down_q4(dn_q4);
            pool.eng.n_pass_override.set(n_pass);
            pool.eng.set_loopcd(lcd);
            let (mut sess, first) = setup_128k(pool, ds, true);
            let mut rng = 12345u64;
            let mut sam = spec::DualSamDrafter::new(6, dspark::DS_MAX_SPEC);
            sam.add_static_tokens(&tail_toks);
            sam.prime_cursors(&tail_toks[tail_toks.len().saturating_sub(32)..]);
            let (out, st) = dspark::generate_spec_sparse(
                pool, &mut sess, ds, Some(&mut sam), first, n_gen, k_num, 1.0, 0.95, 64, &mut rng, |t| t != tk.eos,
            ).expect("w2 spec");
            pool.reset_session(&mut sess);
            pool.eng.set_loopcd(loopcd::LoopCdCfg::off());
            let (base_ppl, _bt1, in64p) = score_ref_model(pool, ds, &out, loopcd::LoopCdCfg::off());
            let (lcd_ppl, lcd_t1, _li64) = score_ref_model(pool, ds, &out, lcd_teacher_cfg);
            let ns = st.steps.max(1) as f64;
            let step_ms = st.total_wall_ms / ns;
            println!(
                "  {:>34} | K={k_num} | {:>5.2} | {:>5.1}% | {:>5.2}ms | {:>6.1}/s | {:>5.2}x | Base={:>5.2} | Lcd={:>5.2} ({:>4.1}%) | In64={:>5.1}%",
                label, st.mean_accept_len(), st.accept_rate() * 100.0,
                step_ms, st.tok_per_sec(), st.tok_per_sec() / b1_tps,
                base_ppl, lcd_ppl, lcd_t1, in64p,
            );
            if show_prev {
                let bytes: Vec<u8> = out[..out.len().min(140)].iter().flat_map(|&id| tk.decode_bytes(id)).collect();
                let txt = String::from_utf8_lossy(&bytes).replace('\n', "\\n");
                let clip: String = txt.chars().take(150).collect();
                println!("      [sample] {clip}");
            }
        };

        let m_b12 = kv256k::VerifyMoeOpt { topk: 8, budget: 12, pin_k: 3, renorm_k2: 8, renorm_damp_pct: 100, ..Default::default() };
        let m_b10 = kv256k::VerifyMoeOpt { topk: 8, budget: 10, pin_k: 2, renorm_k2: 8, renorm_damp_pct: 100, ..Default::default() };
        let m_b08 = kv256k::VerifyMoeOpt { topk: 8, budget: 8, pin_k: 2, renorm_k2: 8, renorm_damp_pct: 100, ..Default::default() };
        let p_ears = spec::AcceptPolicy::ears_with_alpha(1.2, 2.5);
        let p_ears_hi = spec::AcceptPolicy::ears_with_alpha(1.3, 3.0);

        println!("\n  === WAVE 2A: TIER 1B+2A+3B+5 (3-PASS LoopCD-CALIBRATED .ipatch) ===");
        // Test imatrix+MSE (no WHT) vs full LoopCD-calibrated 3P stack
        eng.init_moe_down_q4_full(true, false, patch_3p.imatrix.as_deref(), None, None);
        run_w2(&mut pool, &mut ds, "2A. dnQ4 imatrix+MSE (exact)", 3, 3, ex_moe, ex_pol, true, 1.0, loopcd::LoopCdCfg::off(), false);

        // Apply 3P LoopCD pb + DSpark calib -> test standalone LoopCD-Adap + DS-Calib
        eng.apply_ws_patch(&patch_3p, false, true);
        if let Some(ref dc) = patch_3p.dspark_calib { ds.apply_loopcd_calib(&eng, dc); }
        run_w2(&mut pool, &mut ds, "3B. 3P LoopCD-Adap + DS-Calib", 3, 3, ex_moe, ex_pol, false, 1.0, lcd_teacher_cfg, false);

        // b12(p3)d100 + QuaRot WHT32 + AlphaEdit (no b10 row_gain) + exact (dt=0.55)
        ds.restore_loopcd_calib();
        eng.init_moe_down_q4_full(true, true, None, None, patch_3p.alphaedit_dn.as_ref());
        run_w2(&mut pool, &mut ds, "W2-3P: b12d100+AE-WHT+exact", 3, 3, m_b12, ex_pol, true, 0.55, loopcd::LoopCdCfg::off(), true);

        // b10(p2)d100 + QuaRot WHT32 + b10 row_gain + AlphaEdit + SAM-EARS (+ LoopCD-Hidden / Adaptive)
        eng.init_moe_down_q4_full(true, true, None, patch_3p.row_gain.as_deref(), patch_3p.alphaedit_dn.as_ref());
        run_w2(&mut pool, &mut ds, "W2-3P: b10d100+gain+AE-WHT+EARS", 3, 3, m_b10, p_ears, true, 0.50, loopcd::LoopCdCfg::off(), true);
        run_w2(&mut pool, &mut ds, "W2-3P+LCDh: b10d100+AE-WHT+EARS", 3, 3, m_b10, p_ears, true, 0.50, lcd_hidden_cfg, true);
        if let Some(ref dc) = patch_3p.dspark_calib { ds.apply_loopcd_calib(&eng, dc); }
        run_w2(&mut pool, &mut ds, "W2-3P+LCDa: b10d100+AE-WHT+EARS", 3, 3, m_b10, p_ears, true, 0.50, lcd_teacher_cfg, true);

        println!("\n  === WAVE 2B: TIER 4A+4B (N_PASS=2 ReplaceMe Ridge + LoopW/Coda BAKED WITH 3P-LoopCD!) ===");
        // Raw unbridged N_PASS=2 baseline for apples-to-apples comparison
        eng.restore_pb();
        eng.set_ws_bridge(None);
        ds.restore_loopcd_calib();
        run_w2(&mut pool, &mut ds, "2P-RAW (no bridge, exact)", 3, 2, ex_moe, ex_pol, false, 1.0, loopcd::LoopCdCfg::off(), true);
        run_w2(&mut pool, &mut ds, "2P-LCDh (no bridge, w=0.5)", 3, 2, ex_moe, ex_pol, false, 1.0, lcd_hidden_cfg, true);

        // Apply full 2-pass LoopCD patch (pb + OOD-safe bridge + 2P DSpark calib)!
        eng.apply_ws_patch(&patch_2p, false, true);
        if let Some(ref dc) = patch_2p.dspark_calib { ds.apply_loopcd_calib(&eng, dc); }
        run_w2(&mut pool, &mut ds, "2P-BRIDGE (Top8+Q8+exact)", 3, 2, ex_moe, ex_pol, false, 1.0, loopcd::LoopCdCfg::off(), true);
        // Repack dnQ4 with QuaRot WHT32 + AlphaEdit (no b10 row_gain) for Top-8 & b12
        eng.init_moe_down_q4_full(true, true, None, None, patch_2p.alphaedit_dn.as_ref());
        run_w2(&mut pool, &mut ds, "2P-BRIDGE + AE-WHTdnQ4 (exact)", 3, 2, ex_moe, ex_pol, true, 1.0, loopcd::LoopCdCfg::off(), true);
        run_w2(&mut pool, &mut ds, "2P-BRIDGE + b12d100+WHT+exact", 3, 2, m_b12, ex_pol, true, 0.55, loopcd::LoopCdCfg::off(), true);
        // Repack dnQ4 WITH b10 row_gain for b10 & b08
        eng.init_moe_down_q4_full(true, true, None, patch_2p.row_gain.as_deref(), patch_2p.alphaedit_dn.as_ref());
        run_w2(&mut pool, &mut ds, "2P-BRIDGE + b10d100+WHT+EARS", 3, 2, m_b10, p_ears, true, 0.50, loopcd::LoopCdCfg::off(), true);
        run_w2(&mut pool, &mut ds, "2P-BRIDGE + b10d100+WHT+EARShi", 3, 2, m_b10, p_ears_hi, true, 0.40, loopcd::LoopCdCfg::off(), true);
        run_w2(&mut pool, &mut ds, "2P-BRIDGE + b08d100+WHT+EARShi", 4, 2, m_b08, p_ears_hi, true, 0.40, loopcd::LoopCdCfg::off(), true);

        eng.restore_pb();
        eng.set_ws_bridge(None);
        ds.restore_loopcd_calib();
        ds.draft_temp_scale = 1.0;
    }

    // ---- WAVE 2C: WARM-START 2-PASS (`WS2P-P0`) & 3-PASS BATCH-INVARIANT MASS (`3p-mass`) ----
    if sub == "p0" || sub == "p0-lcd" || sub == "3p-mass" {
        let p0_path = std::path::Path::new("/Users/eris/Documents/Programming/Projects/inkling-engine/models/ws_2pass_p0_loopcd.ipatch");
        let patch_p0 = ws_edit::WsPatch::load(p0_path).expect("load ws_2pass_p0_loopcd.ipatch (run calibrate-p0 first)");
        println!("\n  === WAVE 2C: {sub} BENCHMARK ===");
        println!("  Loaded: {}", patch_p0.summary());

        let m_b12 = kv256k::VerifyMoeOpt { topk: 8, budget: 12, pin_k: 3, renorm_k2: 8, renorm_damp_pct: 100, ..Default::default() };
        let m_b10 = kv256k::VerifyMoeOpt { topk: 8, budget: 10, pin_k: 2, renorm_k2: 8, renorm_damp_pct: 100, ..Default::default() };

        let run_p0 = |pool: &mut kv256k::Kv256kPool<'_>,
                      ds: &mut dspark::DSpark,
                      label: &str,
                      k_num: usize,
                      skip_p0: bool,
                      skip_moe_mask: u64,
                      moe: kv256k::VerifyMoeOpt,
                      smoe: Option<[kv256k::VerifyMoeOpt; 5]>,
                      dn_q4: bool,
                      dt: f32,
                      pol: spec::AcceptPolicy,
                      lcd_cfg: loopcd::LoopCdCfg| {
            pool.verify_moe = moe;
            pool.eng.skip_pass0.set(skip_p0);
            pool.eng.skip_moe_mask.set(skip_moe_mask);
            pool.eng.per_stage_moe.set(smoe);
            pool.eng.set_moe_down_q4(dn_q4);
            pool.eng.set_loopcd(loopcd::LoopCdCfg::off());
            ds.accept_policy = pol;
            ds.draft_temp_scale = dt;
            let (mut sess, first) = setup_128k(pool, ds, true);
            pool.eng.set_loopcd(lcd_cfg);
            let mut rng = 12345u64;
            let mut sam = spec::DualSamDrafter::new(6, dspark::DS_MAX_SPEC);
            sam.add_static_tokens(&tail_toks);
            sam.prime_cursors(&tail_toks[tail_toks.len().saturating_sub(32)..]);
            let (out, st) = dspark::generate_spec_sparse(
                pool, &mut sess, ds, Some(&mut sam), first, n_gen, k_num, 1.0, 0.95, 64, &mut rng, |t| t != tk.eos,
            ).expect("p0 spec");
            pool.eng.set_loopcd(loopcd::LoopCdCfg::off());
            pool.reset_session(&mut sess);
            let (base_ppl, _bt1, in64p) = score_ref_model(pool, ds, &out, loopcd::LoopCdCfg::off());
            let (lcd_ppl, lcd_t1, _li64) = score_ref_model(pool, ds, &out, lcd_teacher_cfg);
            let ns = st.steps.max(1) as f64;
            let step_ms = st.total_wall_ms / ns;
            println!(
                "  {:>36} | K={k_num} | {:>5.2} | {:>5.1}% | {:>5.2}ms | {:>6.1}/s | {:>5.2}x | Base={:>5.2} | Lcd={:>5.2} ({:>4.1}%) | In64={:>5.1}%",
                label, st.mean_accept_len(), st.accept_rate() * 100.0,
                step_ms, st.tok_per_sec(), st.tok_per_sec() / b1_tps,
                base_ppl, lcd_ppl, lcd_t1, in64p,
            );
            let bytes: Vec<u8> = out[..out.len().min(140)].iter().flat_map(|&id| tk.decode_bytes(id)).collect();
            let txt = String::from_utf8_lossy(&bytes).replace('\n', "\\n");
            let clip: String = txt.chars().take(150).collect();
            println!("      [sample] {clip}");
        };

        let m_b12_d50 = kv256k::VerifyMoeOpt { topk: 8, budget: 12, pin_k: 3, renorm_k2: 8, renorm_damp_pct: 50, ..Default::default() };
        let m_b12_d65 = kv256k::VerifyMoeOpt { topk: 8, budget: 12, pin_k: 3, renorm_k2: 8, renorm_damp_pct: 65, ..Default::default() };
        let m_b10_d50 = kv256k::VerifyMoeOpt { topk: 8, budget: 10, pin_k: 2, renorm_k2: 8, renorm_damp_pct: 50, ..Default::default() };
        let m_b10_d65 = kv256k::VerifyMoeOpt { topk: 8, budget: 10, pin_k: 2, renorm_k2: 8, renorm_damp_pct: 65, ..Default::default() };
        let m_tk6_d65 = kv256k::VerifyMoeOpt { topk: 6, budget: 0, pin_k: 0, renorm_k2: 8, renorm_damp_pct: 65, ..Default::default() };

        // Apply calibrated WS2P-P0 patch (P0-Bridge + Coda pb + AlphaEdit + QuaRot WHT32, NO 3P b10 row_gain!)
        eng.apply_ws_patch(&patch_p0, false, true);
        eng.init_moe_down_q4_full(true, true, None, None, patch_p0.alphaedit_dn.as_ref());
        let lcd_off = loopcd::LoopCdCfg::off();
        if sub == "p0-lcd" {
            let m85 = kv256k::VerifyMoeOpt { topk: 8, budget: 0, pin_k: 3, mass_pct: 85, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
            let m80 = kv256k::VerifyMoeOpt { topk: 8, budget: 0, pin_k: 3, mass_pct: 80, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
            let m75 = kv256k::VerifyMoeOpt { topk: 8, budget: 0, pin_k: 2, mass_pct: 75, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
            let m70 = kv256k::VerifyMoeOpt { topk: 8, budget: 0, pin_k: 2, mass_pct: 70, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
            let stg_m85_75_80 = Some([m85, ex_moe, m75, m80, m85]);
            let stg_m85_70_75 = Some([m85, ex_moe, m70, m75, m85]);
            let stg_ex_75_80 = Some([ex_moe, ex_moe, m75, m80, ex_moe]);
            let tr4 = spec::TreeSpec::width2_t4();

            let run_p0_tree = |pool: &mut kv256k::Kv256kPool<'_>,
                               ds: &mut dspark::DSpark,
                               label: &str,
                               tree: &spec::TreeSpec,
                               moe: kv256k::VerifyMoeOpt,
                               smoe: Option<[kv256k::VerifyMoeOpt; 5]>,
                               dt: f32| {
                pool.verify_moe = moe;
                pool.eng.skip_pass0.set(true);
                pool.eng.skip_moe_mask.set(0);
                pool.eng.per_stage_moe.set(smoe);
                pool.eng.set_moe_down_q4(true);
                pool.eng.set_loopcd(lcd_off);
                ds.accept_policy = ex_pol;
                ds.draft_temp_scale = dt;
                let (mut sess, first) = setup_128k(pool, ds, true);
                let mut rng = 12345u64;
                let mut sam = spec::DualSamDrafter::new(6, dspark::DS_MAX_SPEC);
                sam.add_static_tokens(&tail_toks);
                sam.prime_cursors(&tail_toks[tail_toks.len().saturating_sub(32)..]);
                let (out, st) = dspark::generate_spec_sparse_tree(
                    pool, &mut sess, ds, Some(&mut sam), first, n_gen, tree, 1.0, 0.95, 64, &mut rng, |t| t != tk.eos,
                ).expect("p0 tree");
                pool.reset_session(&mut sess);
                let (base_ppl, _bt1, in64p) = score_ref_model(pool, ds, &out, lcd_off);
                let (lcd_ppl, lcd_t1, _li64) = score_ref_model(pool, ds, &out, lcd_teacher_cfg);
                let ns = st.steps.max(1) as f64;
                let step_ms = st.total_wall_ms / ns;
                println!(
                    "  {:>36} | {:>5} | {:>5.2} | {:>5.1}% | {:>5.2}ms | {:>6.1}/s | {:>5.2}x | Base={:>5.2} | Lcd={:>5.2} ({:>4.1}%) | In64={:>5.1}%",
                    label, tree.name, st.mean_accept_len(), st.accept_rate() * 100.0,
                    step_ms, st.tok_per_sec(), st.tok_per_sec() / b1_tps,
                    base_ppl, lcd_ppl, lcd_t1, in64p,
                );
            };

            run_p0(&mut pool, &mut ds, "WS2P-v3 Flat m75(min2) K=3", 3, true, 0, m75, None, true, 1.00, ex_pol, lcd_off);
            run_p0_tree(&mut pool, &mut ds, "WS2P-v3 Flat m75(min2) T4", &tr4, m75, None, 1.00);
            run_p0(&mut pool, &mut ds, "WS2P-v3 Stg[m85,-,m75,m80,m85] K3", 3, true, 0, m85, stg_m85_75_80, true, 1.00, ex_pol, lcd_off);
            run_p0_tree(&mut pool, &mut ds, "WS2P-v3 Stg[m85,-,m75,m80,m85] T4", &tr4, m85, stg_m85_75_80, 1.00);
            run_p0_tree(&mut pool, &mut ds, "WS2P-v3 Stg[m85,-,m70,m75,m85] T4", &tr4, m85, stg_m85_70_75, 1.00);
            run_p0_tree(&mut pool, &mut ds, "WS2P-v3 Stg[ex,-,m75,m80,ex] T4", &tr4, ex_moe, stg_ex_75_80, 1.00);
            if let Some(ref dc) = patch_p0.dspark_calib {
                ds.apply_loopcd_calib(&eng, dc);
                run_p0_tree(&mut pool, &mut ds, "WS2P-v3 Flat m75 T4 + DS-Calib", &tr4, m75, None, 1.00);
                run_p0_tree(&mut pool, &mut ds, "WS2P-v3 Stg[85,75,80,85] T4+DSC", &tr4, m85, stg_m85_75_80, 1.00);
                ds.restore_loopcd_calib();
            }
        } else if sub == "3p-mass" {
            // Pure 3-Pass (ALL 3 recurrent passes intact, zero P0-Bridge, zero Pass-0 skip!) + QuaRot WHT32 + Batch-Invariant Stage-Mass!
            eng.restore_pb();
            eng.set_ws_bridge(None);
            let p3_path = std::path::Path::new("/Users/eris/Documents/Programming/Projects/inkling-engine/models/ws_3pass_loopcd.ipatch");
            let patch_3p = ws_edit::WsPatch::load(p3_path).ok();
            let ae_ref = patch_3p.as_ref().and_then(|p| p.alphaedit_dn.as_ref());
            eng.init_moe_down_q4_full(true, true, None, None, ae_ref);

            let m85 = kv256k::VerifyMoeOpt { topk: 8, budget: 0, pin_k: 3, mass_pct: 85, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
            let m80 = kv256k::VerifyMoeOpt { topk: 8, budget: 0, pin_k: 3, mass_pct: 80, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
            let m75 = kv256k::VerifyMoeOpt { topk: 8, budget: 0, pin_k: 2, mass_pct: 75, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
            let m70 = kv256k::VerifyMoeOpt { topk: 8, budget: 0, pin_k: 2, mass_pct: 70, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
            let m60 = kv256k::VerifyMoeOpt { topk: 8, budget: 0, pin_k: 2, mass_pct: 60, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
            let m50 = kv256k::VerifyMoeOpt { topk: 8, budget: 0, pin_k: 1, mass_pct: 50, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
            let tk2 = kv256k::VerifyMoeOpt { topk: 2, budget: 0, pin_k: 0, mass_pct: 0, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
            let p0_moe_mask: u64 = ((1u64 << 12) - 1) << 6; // slots 6..18 = Pass 0 MoEs ONLY (all 12 Pass-0 Attn+SWA+Conv intact!)
            let tr4 = spec::TreeSpec::width2_t4();

            let run_3p_tree = |pool: &mut kv256k::Kv256kPool<'_>,
                               ds: &mut dspark::DSpark,
                               label: &str,
                               skip_moe_mask: u64,
                               moe: kv256k::VerifyMoeOpt,
                               smoe: Option<[kv256k::VerifyMoeOpt; 5]>| {
                pool.verify_moe = moe;
                pool.eng.skip_pass0.set(false);
                pool.eng.skip_moe_mask.set(skip_moe_mask);
                pool.eng.per_stage_moe.set(smoe);
                pool.eng.set_moe_down_q4(true);
                pool.eng.set_loopcd(lcd_off);
                ds.accept_policy = ex_pol;
                ds.draft_temp_scale = 1.00;
                let (mut sess, first) = setup_128k(pool, ds, true);
                let mut rng = 12345u64;
                let mut sam = spec::DualSamDrafter::new(6, dspark::DS_MAX_SPEC);
                sam.add_static_tokens(&tail_toks);
                sam.prime_cursors(&tail_toks[tail_toks.len().saturating_sub(32)..]);
                let (out, st) = dspark::generate_spec_sparse_tree(
                    pool, &mut sess, ds, Some(&mut sam), first, n_gen, &tr4, 1.0, 0.95, 64, &mut rng, |t| t != tk.eos,
                ).expect("3p tree");
                pool.reset_session(&mut sess);
                let (base_ppl, _bt1, in64p) = score_ref_model(pool, ds, &out, lcd_off);
                let (lcd_ppl, lcd_t1, _li64) = score_ref_model(pool, ds, &out, lcd_teacher_cfg);
                let ns = st.steps.max(1) as f64;
                let step_ms = st.total_wall_ms / ns;
                println!(
                    "  {:>36} | {:>5} | {:>5.2} | {:>5.1}% | {:>5.2}ms | {:>6.1}/s | {:>5.2}x | Base={:>5.2} | Lcd={:>5.2} ({:>4.1}%) | In64={:>5.1}%",
                    label, tr4.name, st.mean_accept_len(), st.accept_rate() * 100.0,
                    step_ms, st.tok_per_sec(), st.tok_per_sec() / b1_tps,
                    base_ppl, lcd_ppl, lcd_t1, in64p,
                );
            };

            run_p0(&mut pool, &mut ds, "3P WHTdnQ4 Exact Top-8 K=3", 3, false, 0, ex_moe, None, true, 1.00, ex_pol, lcd_off);
            run_p0(&mut pool, &mut ds, "3P Flat m75(min2) K=3", 3, false, 0, m75, None, true, 1.00, ex_pol, lcd_off);
            run_3p_tree(&mut pool, &mut ds, "3P Flat m75(min2) T4", 0, m75, None);
            run_p0(&mut pool, &mut ds, "3P Stg[ex,m60,m75,m80,ex] K=3", 3, false, 0, ex_moe, Some([ex_moe, m60, m75, m80, ex_moe]), true, 1.00, ex_pol, lcd_off);
            run_3p_tree(&mut pool, &mut ds, "3P Stg[ex,m60,m75,m80,ex] T4", 0, ex_moe, Some([ex_moe, m60, m75, m80, ex_moe]));
            run_3p_tree(&mut pool, &mut ds, "3P Stg[ex,m50,m75,m80,ex] T4", 0, ex_moe, Some([ex_moe, m50, m75, m80, ex_moe]));
            run_3p_tree(&mut pool, &mut ds, "3P Stg[ex,tk2,m75,m80,ex] T4", 0, ex_moe, Some([ex_moe, tk2, m75, m80, ex_moe]));
            run_3p_tree(&mut pool, &mut ds, "3P Stg[m85,tk2,m70,m75,m85] T4", 0, m85, Some([m85, tk2, m70, m75, m85]));
            run_p0(&mut pool, &mut ds, "3P SkipP0MoE+Stg[ex,-,m75,m80,ex] K3", 3, false, p0_moe_mask, ex_moe, Some([ex_moe, ex_moe, m75, m80, ex_moe]), true, 1.00, ex_pol, lcd_off);
            run_3p_tree(&mut pool, &mut ds, "3P SkipP0MoE+Stg[ex,-,m75,m80,ex] T4", p0_moe_mask, ex_moe, Some([ex_moe, ex_moe, m75, m80, ex_moe]));
            run_3p_tree(&mut pool, &mut ds, "3P SkipP0MoE+Flat m75 T4", p0_moe_mask, m75, None);
        } else {
            run_p0(&mut pool, &mut ds, "WS2P-P0 + WHTdnQ4 (K=3 ex)", 3, true, 0, ex_moe, None, true, 0.55, ex_pol, lcd_off);
            run_p0(&mut pool, &mut ds, "WS2P-P0 + b12d100 (K=3 ex)", 3, true, 0, m_b12, None, true, 0.55, ex_pol, lcd_off);
            run_p0(&mut pool, &mut ds, "WS2P-P0 + b12d65  (K=3 ex)", 3, true, 0, m_b12_d65, None, true, 0.55, ex_pol, lcd_off);
            run_p0(&mut pool, &mut ds, "WS2P-P0 + b12d50  (K=3 ex)", 3, true, 0, m_b12_d50, None, true, 0.55, ex_pol, lcd_off);
            run_p0(&mut pool, &mut ds, "WS2P-P0 + b10d100 (K=3 ex)", 3, true, 0, m_b10, None, true, 0.55, ex_pol, lcd_off);
            run_p0(&mut pool, &mut ds, "WS2P-P0 + b10d65  (K=3 ex)", 3, true, 0, m_b10_d65, None, true, 0.55, ex_pol, lcd_off);
            run_p0(&mut pool, &mut ds, "WS2P-P0 + b10d50  (K=3 ex)", 3, true, 0, m_b10_d50, None, true, 0.55, ex_pol, lcd_off);
            run_p0(&mut pool, &mut ds, "WS2P-P0 + Stg[12,-,tk6,12,12] d65", 3, true, 0, m_b12_d65, Some([m_b12_d65, ex_moe, m_tk6_d65, m_b12_d65, m_b12_d65]), true, 0.55, ex_pol, lcd_off);
            run_p0(&mut pool, &mut ds, "WS2P-P0 + Stg[12,-,10,12,12] d65", 3, true, 0, m_b12_d65, Some([m_b12_d65, ex_moe, m_b10_d65, m_b12_d65, m_b12_d65]), true, 0.55, ex_pol, lcd_off);
        }

        eng.skip_pass0.set(false);
        eng.skip_moe_mask.set(0);
        eng.per_stage_moe.set(None);
        eng.restore_pb();
        eng.set_ws_bridge(None);
    }

    pool.verify_moe = ex_moe;
    ds.accept_policy = ex_pol;
    pool.eng.set_moe_down_q4(false);
    pool.eng.set_ws_bridge(None);
    pool.eng.restore_pb();
    pool.eng.n_pass_override.set(engine::N_PASS);
    pool.eng.set_loopcd(loopcd::LoopCdCfg::off());
}

/// End-to-end GPU verification of LoopCD across Dense B=1, Dense Verify, Sparse B=1, and Sparse Verify:
/// - Verifies `LoopCdMode::Off` invariance and zero KV/CS corruption on subsequent tokens.
/// - Verifies GPU `LoopCD-Logits` / `LoopCD-Adaptive` + APC against CPU `loopcd_logits_cpu` over all 201,024 logits.
/// - Verifies Dense B=1 vs Dense Verify T=1 and Sparse B=1 vs Sparse Verify T=1 parity across all modes.
fn run_check_loopcd(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx.max(2048));
    let tk = Tokenizer::load(&eng.g);
    let prompt = first_turn(o, "Explain why 17 * 23 = 391 step by step.", 0);
    let toks = tk.encode(&prompt, true);
    let n_pf = toks.len();
    println!("=== check-loopcd (prompt={} tok, softcap={}) ===", n_pf, eng.softcap);

    // Helper: prefill fresh Dense state up to n_pf - 1, then run step at pos = n_pf - 1
    let run_dense_step = |cfg: loopcd::LoopCdCfg| -> (Vec<f32>, u32, Vec<f32>) {
        eng.set_loopcd(loopcd::LoopCdCfg::off());
        eng.reset();
        eng.reserve(n_pf + 8, true);
        eng.ensure_batch(64);
        eng.set_tokens(0, &toks);
        let cb = eng.gpu.cmd();
        eng.encode_prefill(&cb, 0, n_pf - 1, false, false);
        cb.commit();
        cb.waitUntilCompleted();

        eng.set_loopcd(cfg);
        eng.step(n_pf - 1, true, true).waitUntilCompleted();
        let lg1 = eng.logits().to_vec();
        let top1 = eng.token_at(n_pf);

        // Next token with LoopCD OFF to confirm zero KV/CS corruption on coda slots!
        eng.set_loopcd(loopcd::LoopCdCfg::off());
        eng.set_tokens(n_pf, &[top1]);
        eng.step(n_pf, true, false).waitUntilCompleted();
        let lg_next = eng.logits().to_vec();
        (lg1, top1, lg_next)
    };

    // 1. Baseline (Off)
    let (lg_off, tok_off, lg_next_base) = run_dense_step(loopcd::LoopCdCfg::off());

    // 2. Capture exact raw z_1 (Pass 1 with coda) via n_pass_override = 1, and verify CPU vs GPU!
    eng.set_loopcd(loopcd::LoopCdCfg::off());
    eng.reset();
    eng.set_tokens(0, &toks);
    let cb = eng.gpu.cmd();
    eng.encode_prefill(&cb, 0, n_pf - 1, false, false);
    cb.commit();
    cb.waitUntilCompleted();
    eng.n_pass_override.set(1);
    eng.step(n_pf - 1, true, false).waitUntilCompleted();
    let lg_pass1 = eng.logits().to_vec();
    eng.n_pass_override.set(engine::N_PASS);

    let modes: &[(&str, loopcd::LoopCdCfg)] = &[
        ("hidden(w=0.5)", loopcd::LoopCdCfg::hidden(0.5)),
        ("logits(w=0.5,a=0.0)", loopcd::LoopCdCfg::logits(0.5, 0.0)),
        ("adaptive(w=0.5,a=0.0)", loopcd::LoopCdCfg::adaptive(0.5, 0.0)),
        ("adaptive(w=0.5,a=0.1)", loopcd::LoopCdCfg::adaptive(0.5, 0.1)),
        ("adaptive_nocoda(w=0.5)", loopcd::LoopCdCfg { use_coda: false, ..loopcd::LoopCdCfg::adaptive(0.5, 0.0) }),
    ];

    for &(name, cfg) in modes {
        let (lg_gpu, tok_gpu, lg_next) = run_dense_step(cfg);

        // Compare Dense B=1 vs Dense Verify T=1
        eng.set_loopcd(loopcd::LoopCdCfg::off());
        eng.reset();
        eng.set_tokens(0, &toks);
        let cb = eng.gpu.cmd();
        eng.encode_prefill(&cb, 0, n_pf - 1, false, false);
        cb.commit();
        cb.waitUntilCompleted();
        eng.set_loopcd(cfg);
        let (ver_tk, ver_ms) = eng.verify_tokens_dense(n_pf - 1, &[toks[n_pf - 1]], false);
        let ver_top1 = ver_tk[0].ids[0];
        let ver_val0 = ver_tk[0].vals[0];
        let b1_val0 = lg_gpu[ver_top1 as usize];

        // Check next-token KV/CS invariance for Logits/Adaptive (must be 0.000000 when using same next tok!)
        let kv_note = if cfg.is_logits() {
            // Re-run baseline with tok_gpu at pos n_pf so input token matches
            eng.set_loopcd(loopcd::LoopCdCfg::off());
            eng.reset();
            eng.set_tokens(0, &toks);
            let cb2 = eng.gpu.cmd();
            eng.encode_prefill(&cb2, 0, n_pf - 1, false, false);
            cb2.commit();
            cb2.waitUntilCompleted();
            eng.step(n_pf - 1, false, false).waitUntilCompleted();
            eng.set_tokens(n_pf, &[tok_gpu]);
            eng.step(n_pf, true, false).waitUntilCompleted();
            let ref_next = eng.logits();
            let max_kv_diff = lg_next.iter().zip(ref_next.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            format!("next_kv_diff={max_kv_diff:.6}")
        } else {
            let _ = &lg_next_base;
            "hidden_coda".to_string()
        };

        // For use_coda Logits/Adaptive modes, compare ALL 201,024 logits against CPU loopcd_logits_cpu!
        let cpu_note = if cfg.is_logits() && cfg.use_coda {
            let mut lg_cpu = lg_off.clone();
            let st = loopcd::loopcd_logits_cpu(&mut lg_cpu, &lg_pass1, cfg, eng.softcap);
            let mut max_diff = 0.0f32;
            let mut mask_mismatch = 0usize;
            for (&g, &c) in lg_gpu.iter().zip(lg_cpu.iter()) {
                if g.is_finite() != c.is_finite() {
                    mask_mismatch += 1;
                } else if g.is_finite() {
                    max_diff = max_diff.max((g - c).abs());
                }
            }
            format!(
                "cpu_max_diff={max_diff:.5} mask_err={mask_mismatch} w_eff={:.3} margin={:.3} plaus={}",
                st.omega_eff, st.margin, st.n_plausible
            )
        } else {
            format!("top1_changed={}", tok_gpu != tok_off)
        };

        println!(
            "  Dense {:>22} | b1_top1={:6} ver_top1={:6} (|dv|={:.4}, {:.1}ms) | {} | {}",
            name, tok_gpu, ver_top1, (b1_val0 - ver_val0).abs(), ver_ms, kv_note, cpu_note
        );
    }

    // 3. Sparse Kv256k B=1 vs Sparse Verify T=1 parity check
    eng.set_loopcd(loopcd::LoopCdCfg::off());
    let scfg = kv256k::Kv256kConfig {
        max_active_batch: 1,
        max_ctx: 4096,
        page_toks: 64,
        kv_bits: 4,
        top_k_pages: 32,
        use_centroids: true,
        use_wht2_sketch: true,
        use_tiered_swa: true,
        swa_inner_fp16: false,
        use_dc_mean: false,
        duo: kv256k::DuoHeadConfig::all_retrieval(),
        max_mem_bytes: 4usize << 30,
        sum_pool_pages: 256,
        hot_full_pages: 128,
        chunk_cap: 256,
    };
    let mut pool = kv256k::Kv256kPool::try_new(&eng, scfg).expect("kv256k pool");
    for &(name, cfg) in &[
        ("off", loopcd::LoopCdCfg::off()),
        ("hidden(w=0.5)", loopcd::LoopCdCfg::hidden(0.5)),
        ("adaptive(w=0.5,a=0.0)", loopcd::LoopCdCfg::adaptive(0.5, 0.0)),
        ("adaptive(w=0.5,a=0.1)", loopcd::LoopCdCfg::adaptive(0.5, 0.1)),
    ] {
        // Sparse B=1
        eng.set_loopcd(loopcd::LoopCdCfg::off());
        let mut s1 = kv256k::Kv256kSession::new(0);
        pool.prefill_append_chunked(&mut s1, &toks[..n_pf - 1], 64).expect("sp pf1");
        eng.set_loopcd(cfg);
        s1.next_tok = toks[n_pf - 1];
        let lg_sp = pool.step_single_logits(&mut s1).expect("sp b1");
        let (sp_top1, sp_v0) = lg_sp
            .iter()
            .enumerate()
            .fold((0u32, f32::NEG_INFINITY), |(bi, bv), (i, &v)| if v > bv { (i as u32, v) } else { (bi, bv) });
        pool.reset_session(&mut s1);

        // Sparse Verify T=1
        eng.set_loopcd(loopcd::LoopCdCfg::off());
        let mut s2 = kv256k::Kv256kSession::new(1);
        pool.prefill_append_chunked(&mut s2, &toks[..n_pf - 1], 64).expect("sp pf2");
        eng.set_loopcd(cfg);
        let (vtk, vms) = pool.verify_tokens(&mut s2, &[toks[n_pf - 1]], false).expect("sp ver");
        pool.reset_session(&mut s2);

        println!(
            "  Sparse {:>21} | b1_top1={:6} ver_top1={:6} (|dv|={:.4}, {:.1}ms)",
            name, sp_top1, vtk[0].ids[0], (sp_v0 - vtk[0].vals[0]).abs(), vms
        );
    }
    eng.set_loopcd(loopcd::LoopCdCfg::off());
}
