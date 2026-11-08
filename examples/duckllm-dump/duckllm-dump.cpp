// DuckLLM: greedy generation that dumps, for every decoded token, the per-layer residual stream before the MoE
// (ffn_inp-L), after the layer (l_out-L) and the router logits (ffn_moe_logits-L), for offline expert-predictor
// analysis (pre-gating). Output file: DUCKLLM_DUMP env var.
// format "DKD1": then records of i32 token, i32 layer, i32 kind (0 ffn_inp, 1 l_out, 2 logits), i32 n, f32 data[n]
// kind 3: in-graph next-layer prediction (I32 ids, stored as raw int32 in the f32 slots; needs LLAMA_MOE_PREFETCH)
// token -1: prompt router logits, n = n_prompt_tokens*n_expert (per ubatch)
#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"

#include <clocale>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct dump_state {
    FILE * f = nullptr;
    int32_t token = -1; // -1 while processing the prompt
    std::vector<float> buf;
};

static int kind_of(const char * name, int * il) {
    static const char * kinds[] = { "ffn_inp-", "l_out-", "ffn_moe_logits-", "ffn_moe_pred-" };
    for (int k = 0; k < 4; ++k) {
        const size_t n = strlen(kinds[k]);
        if (strncmp(name, kinds[k], n) == 0) {
            *il = atoi(name + n);
            return k;
        }
    }
    return -1;
}

static bool dump_cb(ggml_tensor * t, bool ask, void * user_data) {
    auto * st = (dump_state *) user_data;
    int il = 0;
    const int kind = kind_of(t->name, &il);
    // decode: all kinds; prompt (token -1): router logits of all prompt tokens only
    const bool want = kind >= 0 && (t->type == GGML_TYPE_F32 || (kind == 3 && t->type == GGML_TYPE_I32)) &&
        (st->token >= 0 ? t->ne[1] == 1 : kind == 2);
    if (!want) {
        return ask ? false : true;
    }
    if (ask) {
        return true;
    }
    const int32_t n = (int32_t) ggml_nelements(t);
    st->buf.resize(n);
    GGML_ASSERT(ggml_is_contiguous(t));
    ggml_backend_tensor_get(t, st->buf.data(), 0, ggml_nbytes(t));
    const int32_t rec[4] = { st->token, il, kind, n };
    fwrite(rec, sizeof(int32_t), 4, st->f);
    fwrite(st->buf.data(), sizeof(float), n, st->f);
    return true;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    const char * path = getenv("DUCKLLM_DUMP");
    if (path == nullptr) {
        LOG_ERR("set DUCKLLM_DUMP=<file>\n");
        return 1;
    }
    dump_state st;
    st.f = fopen(path, "wb");
    if (!st.f) {
        LOG_ERR("cannot open %s\n", path);
        return 1;
    }
    fwrite("DKD1", 1, 4, st.f);

    llama_backend_init();
    llama_numa_init(params.numa);
    params.cb_eval = dump_cb;
    params.cb_eval_user_data = &st;
    params.warmup = false;

    auto llama_init = common_init_from_params(params);
    auto * model = llama_init->model();
    auto * ctx   = llama_init->context();
    if (model == nullptr || ctx == nullptr) {
        LOG_ERR("failed to init\n");
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    std::vector<llama_token> tokens = common_tokenize(ctx, params.prompt, llama_vocab_get_add_bos(vocab), true);
    LOG_INF("prompt tokens: %zu\n", tokens.size());

    common_batch batch = common_batch_get_one(ctx, tokens);
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        LOG_ERR("prompt eval failed\n");
        return 1;
    }
    const int64_t t0 = ggml_time_us();
    int n_gen = 0;
    for (; n_gen < params.n_predict; ++n_gen) {
        const float * logits = llama_get_logits_ith(ctx, -1);
        llama_token best = 0;
        for (int i = 1; i < n_vocab; ++i) {
            if (logits[i] > logits[best]) {
                best = i;
            }
        }
        if (llama_vocab_is_eog(vocab, best)) {
            break;
        }
        printf("%s", common_token_to_piece(ctx, best).c_str());
        fflush(stdout);
        st.token = n_gen;
        common_batch b1 = common_batch_get_one(ctx, &best, 1);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b1.get())) {
            LOG_ERR("decode failed\n");
            return 1;
        }
    }
    printf("\n");
    LOG_INF("generated %d tokens in %.1f s\n", n_gen, (ggml_time_us() - t0)/1e6);
    fclose(st.f);
    llama_perf_context_print(ctx);
    llama_backend_free();
    return 0;
}
