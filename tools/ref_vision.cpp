// Reference oracle for image input: run llama.cpp + libmtmd on a prompt with images, dump everything the engine
// needs to check its vision path.
// usage: ref_vision model.gguf mmproj.gguf "prompt with <__media__> markers" n_gen out_prefix image1 [image2 ...]
// env REF_SKIP=N leaves out the logits of the first N positions.
// writes:
//   out.tokens  one line per position: a token id, or -(r+1) for row r of out.embd (image rows, in prompt order)
//   out.logits  f32 logits for every position (prompt and generated), n_vocab each
//   out.embd    f32 image embeddings, all images back to back, n_embd per row
//   out.imgN.rgb   decoded RGB8 pixels of image N (as llama.cpp saw them), out.imgN.meta = "width height n_tokens"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 7) { fprintf(stderr, "usage: %s model mmproj prompt n_gen out_prefix image...\n", argv[0]); return 1; }
    std::string prompt = argv[3]; int n_gen = atoi(argv[4]); std::string out = argv[5];
    llama_backend_init();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 99;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "model load failed\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    auto cp = llama_context_default_params(); cp.n_ctx = 8192; cp.n_batch = 512; cp.n_ubatch = 512;
    llama_context * ctx = llama_init_from_model(model, cp);
    auto mparams = mtmd_context_params_default();
    mparams.use_gpu = getenv("REF_VISION_CPU") == nullptr;    // REF_VISION_CPU=1: encode images on the CPU (f32)
    mtmd_context * mctx = mtmd_init_from_file(argv[2], model, mparams);
    if (!mctx) { fprintf(stderr, "mmproj load failed\n"); return 1; }

    std::vector<mtmd_bitmap *> bitmaps;
    for (int i = 6; i < argc; i++) {
        mtmd_bitmap * bm = mtmd_helper_bitmap_init_from_file(mctx, argv[i], false, mtmd_helper_init_opt_default()).bitmap;
        if (!bm) { fprintf(stderr, "cannot load image %s\n", argv[i]); return 1; }
        bitmaps.push_back(bm);
    }
    mtmd_input_text txt = { prompt.c_str(), prompt.size(), false, true };
    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    if (int r = mtmd_tokenize(mctx, chunks, &txt, (const mtmd_bitmap **) bitmaps.data(), bitmaps.size())) {
        fprintf(stderr, "mtmd_tokenize failed: %d\n", r); return 1;
    }
    const int nv = llama_vocab_n_tokens(vocab);
    const int ne = llama_model_n_embd_inp(model);
    FILE * fl = fopen((out + ".logits").c_str(), "wb");
    FILE * ft = fopen((out + ".tokens").c_str(), "w");
    FILE * fe = fopen((out + ".embd").c_str(), "wb");
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    // REF_SKIP=N: leave the logits of the first N positions out of out.logits (big images); check aligns to the end
    const int skip = getenv("REF_SKIP") ? atoi(getenv("REF_SKIP")) : 0;
    int pos = 0, row = 0, img = 0;
    // one forward pass over cnt entries (tokens, or embedding rows when e != nullptr), logits for every entry
    auto run = [&](const llama_token * t, const float * e, int cnt) {
        llama_batch_ext_clear(batch);
        for (int i = 0; i < cnt; i++) {
            int idx = e ? llama_batch_ext_add_embd(batch, 0, llama_embd{ e + (size_t) i * ne, 1, (size_t) ne })
                        : llama_batch_ext_add_token(batch, 0, t[i]);
            if (idx < 0) { fprintf(stderr, "batch add failed: %d\n", idx); exit(1); }
            llama_pos p = pos + i; llama_batch_ext_set_pos(batch, idx, &p);
            llama_batch_ext_set_output_logits(batch, idx, true);
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) { fprintf(stderr, "decode failed\n"); exit(1); }
        for (int i = 0; i < cnt; i++) {
            if (pos + i >= skip) fwrite(llama_get_logits_ith(ctx, i), 4, nv, fl);
            if (e) fprintf(ft, "%d\n", -(row + i + 1)); else fprintf(ft, "%d\n", t[i]);
        }
        pos += cnt;
    };
    for (size_t c = 0; c < mtmd_input_chunks_size(chunks); c++) {
        const mtmd_input_chunk * ch = mtmd_input_chunks_get(chunks, c);
        if (mtmd_input_chunk_get_type(ch) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t n = 0; const llama_token * t = mtmd_input_chunk_get_tokens_text(ch, &n);
            fprintf(stderr, "[ref] text chunk: %zu tokens\n", n);
            for (size_t i = 0; i < n; i++) run(&t[i], nullptr, 1);       // token by token, like ref_logits
        } else {
            const int n = (int) mtmd_input_chunk_get_n_tokens(ch);
            if (mtmd_encode_chunk(mctx, ch)) { fprintf(stderr, "encode failed\n"); return 1; }
            const float * e = mtmd_get_output_embd(mctx);
            std::vector<float> rows(e, e + (size_t) n * ne);
            fwrite(rows.data(), 4, rows.size(), fe);
            const mtmd_bitmap * bm = bitmaps[img];
            FILE * fr = fopen((out + ".img" + std::to_string(img) + ".rgb").c_str(), "wb");
            fwrite(mtmd_bitmap_get_data(bm), 1, mtmd_bitmap_get_n_bytes(bm), fr); fclose(fr);
            FILE * fm = fopen((out + ".img" + std::to_string(img) + ".meta").c_str(), "w");
            fprintf(fm, "%u %u %d\n", mtmd_bitmap_get_nx(bm), mtmd_bitmap_get_ny(bm), n); fclose(fm);
            fprintf(stderr, "[ref] image %d: %ux%u -> %d rows\n", img, mtmd_bitmap_get_nx(bm), mtmd_bitmap_get_ny(bm), n);
            for (int i = 0; i < n; i += 512) { run(nullptr, rows.data() + (size_t) i * ne, std::min(512, n - i)); row += std::min(512, n - i); }
            img++;
        }
    }
    const int n_prompt = pos;
    for (int g = 0; g < n_gen; g++) {
        const float * lg = llama_get_logits_ith(ctx, -1);
        int best = 0; for (int v = 1; v < nv; v++) if (lg[v] > lg[best]) best = v;
        llama_token cur = best;
        char buf[256]; int k = llama_token_to_piece(vocab, cur, buf, sizeof buf, 0, true); fwrite(buf, 1, k > 0 ? k : 0, stderr);
        run(&cur, nullptr, 1);
    }
    fprintf(stderr, "\n[ref] prompt positions %d (image rows %d), generated %d, vocab %d, n_embd %d\n", n_prompt, row, n_gen, nv, ne);
    fclose(fl); fclose(ft); fclose(fe);
    for (auto * bm : bitmaps) mtmd_bitmap_free(bm);
    mtmd_input_chunks_free(chunks);
    llama_batch_ext_free(batch); mtmd_free(mctx); llama_free(ctx); llama_model_free(model); llama_backend_free();
    return 0;
}
