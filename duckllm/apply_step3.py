#!/usr/bin/env python3
# one-shot source edit for DuckLLM step 3 (in-graph next-layer prefetch); kept for the record
import sys

root = "/scratch/pathak.shr/duckllm/"


def edit(path, old, new, count=1):
    p = root + path
    s = open(p).read()
    if s.count(old) != count:
        sys.exit(f"{path}: expected {count} match(es), found {s.count(old)} for:\n{old[:200]}")
    s = s.replace(old, new)
    open(p, "w").write(s)


# ---------------------------------------------------------------- moe cache header
edit("src/llama-moe-cache.h", '''    // DuckLLM: the experts of host weight w selected by a large batch''', '''    // DuckLLM: experts of the next layer predicted per token and prefetched asynchronously, 0 = off (LLAMA_MOE_PREFETCH=k)
    int32_t prefetch_k() const;

    // DuckLLM: the experts of host weight w selected by a large batch''')

# ---------------------------------------------------------------- moe cache: LRU prefetch
edit("src/llama-moe-cache.cpp", '''    // the experts selected by this plan() must not be evicted, nor the slots this plan() filled already
    bool is_selected(int32_t il, int32_t key) const {
        if (key < 0) {
            return false; // unused slot
        }''', '''    // DuckLLM: keys that must not be evicted besides those of the current plan (the experts of the layer in flight)
    std::vector<int32_t> protect;
    // DuckLLM: [n_layer*n_expert] 1 if the expert was prefetched and not used since
    std::vector<uint8_t> prefetched;
    size_t n_pf_used = 0;

    // the experts selected by this plan() must not be evicted, nor the slots this plan() filled already
    bool is_selected(int32_t il, int32_t key) const {
        if (key < 0) {
            return false; // unused slot
        }
        for (int32_t k : protect) {
            if (k == key) {
                return true;
            }
        }''')

edit("src/llama-moe-cache.cpp", '''        crf.assign((size_t) n_layer*n_expert, 0.0f);''', '''        crf.assign((size_t) n_layer*n_expert, 0.0f);
        prefetched.assign((size_t) n_layer*n_expert, 0);''')

edit("src/llama-moe-cache.cpp", '''            use(il, key);
            if (slots[e] < n_slots) {
                move(slots[e], class_of(key));
                n_hit++;''', '''            use(il, key);
            if (slots[e] < n_slots) {
                move(slots[e], class_of(key));
                n_hit++;
                if (prefetched[key]) {
                    prefetched[key] = 0;
                    n_pf_used++;
                }''')

edit("src/llama-moe-cache.cpp", '''        clock[il] += n_tokens;
        return true;
    }
};''', '''        clock[il] += n_tokens;
        return true;
    }

    // DuckLLM: give slots to the experts of layer il predicted for the next lookup, without counting a use
    // the predicted experts and the keys in protect are not evicted; returns the fills to upload
    void prefetch(int32_t il, const int32_t * ids, size_t n_ids, std::vector<fill> & fills) {
        fills.clear();
        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            if (ids[i] >= 0 && ids[i] < n_expert && seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() + protect.size() >= (size_t) n_slots) {
            return;
        }
        std::sort(uniq.begin(), uniq.end());
        int32_t * slots = slot_map[il];
        for (int32_t e : uniq) {
            if (slots[e] < n_slots) {
                continue;
            }
            const int32_t s = victim(il);
            if (key_of[s] >= 0) {
                slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
                prefetched[key_of[s]] = 0;
            } else {
                n_filled++;
            }
            const int32_t key = make_key(il, e);
            key_of[s] = key;
            slots[e]  = s;
            // as recent as a use, but no use is counted: if it is not used, it leaves first among its class
            last_use[key]   = clock[il];
            prefetched[key] = 1;
            move(s, crf[key] >= 1.0f ? class_of(key) : 0);
            fills.push_back({ e, s });
        }
    }
};''')

edit("src/llama-moe-cache.cpp", '''            if (key_of[s] >= 0) {
                slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
            } else {
                n_filled++;
            }
            const int32_t key = make_key(il, e);
            key_of[s] = key;
            slots[e]  = s;
            move(s, class_of(key));''', '''            if (key_of[s] >= 0) {
                slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
                prefetched[key_of[s]] = 0;
            } else {
                n_filled++;
            }
            const int32_t key = make_key(il, e);
            key_of[s] = key;
            slots[e]  = s;
            move(s, class_of(key));''')

# ---------------------------------------------------------------- moe cache impl: devices get a prefetch stream
edit("src/llama-moe-cache.cpp", '''        // banks and their views
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;
    };''', '''        // banks and their views
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;

        // DuckLLM: a second backend (stream) of the same device for the prefetch uploads, and its event
        ggml_backend_t       pf_backend = nullptr;
        ggml_backend_event_t pf_event   = nullptr;
        bool                 pf_pending = false;
    };''')

edit("src/llama-moe-cache.cpp", '''    std::vector<std::vector<uint32_t>> prompt_count;''', '''    std::vector<std::vector<uint32_t>> prompt_count;

    // DuckLLM: next-layer prefetch
    int32_t pf_k = 0;
    std::vector<int32_t> pred_ids;
    std::vector<int32_t> protect_keys;
    std::vector<moe_cache_lru::fill> pf_fills;
    stats stats_pf;''')

# init the prefetch streams at the end of the constructor
edit("src/llama-moe-cache.cpp", '''        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.host_bytes == 0) {
                continue;
            }
            LLAMA_LOG_INFO("%s: %10s MoE cache size''', '''        if (const char * s = getenv("LLAMA_MOE_PREFETCH"); s != nullptr && atoi(s) > 0 && !no_alloc) {
            pf_k = std::min(atoi(s), 64);
            for (device & d : devices) {
                if (!d.buf) {
                    continue;
                }
                ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
                d.pf_backend = ggml_backend_dev_init(dev, nullptr);
                d.pf_event   = d.pf_backend ? ggml_backend_event_new(dev) : nullptr;
                if (d.pf_backend == nullptr || d.pf_event == nullptr) {
                    LLAMA_LOG_WARN("%s: %s has no second stream or events, next-layer prefetch is disabled\\n", __func__, ggml_backend_dev_name(dev));
                    pf_k = 0;
                }
            }
            LLAMA_LOG_INFO("%s: next-layer prefetch of the top %d predicted experts\\n", __func__, pf_k);
        }

        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.host_bytes == 0) {
                continue;
            }
            LLAMA_LOG_INFO("%s: %10s MoE cache size''')

edit("src/llama-moe-cache.cpp", '''    ~impl() {
        log_stats();''', '''    ~impl() {
        log_stats();
        for (device & d : devices) {
            if (d.pf_backend) {
                ggml_backend_synchronize(d.pf_backend);
            }
            if (d.pf_event) {
                ggml_backend_event_free(d.pf_event);
            }
            if (d.pf_backend) {
                ggml_backend_free(d.pf_backend);
            }
        }''')

# copy(): find the prediction lookup, read it with the selected experts, wait for the prefetch, prefetch the next layer
edit("src/llama-moe-cache.cpp", '''        const ggml_tensor * lookup = nullptr;
        for (int i = 0; i < n_nodes && lookup == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                lookup = node;
            }
        }
        GGML_ASSERT(lookup != nullptr);''', '''        const ggml_tensor * lookup = nullptr;
        const ggml_tensor * pred   = nullptr; // DuckLLM: next-layer prediction, see build_moe_cache_slots
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                if (strncmp(node->name, "ffn_moe_pred_slots", 18) == 0) {
                    pred = node->src[1];
                } else if (lookup == nullptr) {
                    lookup = node;
                }
            }
        }
        GGML_ASSERT(lookup != nullptr);''')

edit("src/llama-moe-cache.cpp", '''        ids.resize(ggml_nelements(sel));
        ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));
        ggml_backend_synchronize(backend);
''', '''        ids.resize(ggml_nelements(sel));
        ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));
        if (pred != nullptr) {
            GGML_ASSERT(ggml_is_contiguous(pred) && pred->type == GGML_TYPE_I32);
            pred_ids.resize(ggml_nelements(pred));
            ggml_backend_tensor_get_async(backend, pred, pred_ids.data(), 0, ggml_nbytes(pred));
        }
        ggml_backend_synchronize(backend);

        // the prefetches into this group's banks must land before the uploads below, which may reuse their slots,
        // and before this layer computes with them
        device & dev = devices[g.id];
        if (dev.pf_pending) {
            ggml_backend_event_wait(backend, dev.pf_event);
            dev.pf_pending = false;
        }
''')

edit("src/llama-moe-cache.cpp", '''        // the next copy synchronizes the backend before it changes the slot map again
        ggml_backend_tensor_set_async(backend, dst, l.slot_map->data, 0, ggml_nbytes(l.slot_map));

        return true;
    }''', '''        // the next copy synchronizes the backend before it changes the slot map again
        ggml_backend_tensor_set_async(backend, dst, l.slot_map->data, 0, ggml_nbytes(l.slot_map));

        if (pred != nullptr && pf_k > 0) {
            prefetch_next(il, g);
        }

        return true;
    }

    // DuckLLM: upload the predicted experts of the next cached layer on the prefetch stream, while this layer computes
    // the experts of this layer are protected: the compute stream reads their slots
    void prefetch_next(int32_t il, const group & g) {
        int32_t il2 = il + 1;
        if (il2 >= (int32_t) layers.size() || layers[il2].ig < 0 || layers[il2].slot_map == nullptr) {
            return;
        }
        layer & l2 = layers[il2];
        group & g2 = groups[l2.ig];
        device & d2 = devices[g2.id];
        if (d2.pf_backend == nullptr || g2.lru.slot_map[il2] == nullptr) {
            return;
        }
        g2.lru.protect.clear();
        if (&g2 == &g) {
            for (int32_t e : g.lru.uniq) {
                g2.lru.protect.push_back(g.lru.make_key(il, e));
            }
        }
        g2.lru.prefetch(il2, pred_ids.data(), pred_ids.size(), pf_fills);
        g2.lru.protect.clear();
        if (pf_fills.empty()) {
            return;
        }
        for (size_t ip = 0; ip < l2.experts.size(); ++ip) {
            const ggml_tensor * w = l2.experts[ip];
            const size_t es = w->nb[2];
            for (size_t i = 0; i < pf_fills.size();) {
                size_t n = 1;
                while (i + n < pf_fills.size() && pf_fills[i + n].expert == pf_fills[i].expert + (int32_t) n && pf_fills[i + n].slot == pf_fills[i].slot + (int32_t) n) {
                    n++;
                }
                ggml_backend_tensor_set_async(d2.pf_backend, g2.banks[ip], (const uint8_t *) w->data + pf_fills[i].expert*es, pf_fills[i].slot*es, n*es);
                stats_pf.bytes += n*es;
                i += n;
            }
        }
        stats_pf.misses += pf_fills.size();
        ggml_backend_event_record(d2.pf_event, d2.pf_backend);
        d2.pf_pending = true;
    }''')

edit("src/llama-moe-cache.cpp", '''        if (stats_warm.misses > 0) {''', '''        if (stats_pf.misses > 0) {
            size_t used = 0;
            for (const group & g : groups) {
                used += g.lru.n_pf_used;
            }
            LLAMA_LOG_INFO("llama_moe_cache: prefetch: %zu experts uploaded (%.2f MiB), %zu used (%.1f%%)\\n",
                stats_pf.misses, stats_pf.bytes/1024.0/1024.0, used, 100.0*used/stats_pf.misses);
        }
        if (stats_warm.misses > 0) {''')

edit("src/llama-moe-cache.cpp", '''void llama_moe_cache::note_batch(''', '''int32_t llama_moe_cache::prefetch_k() const {
    return pimpl->pf_k;
}

void llama_moe_cache::note_batch(''')

# ---------------------------------------------------------------- graph: prediction of the next layer's experts
edit("src/llama-graph.h", '''    llm_graph_moe_cache_slots build_moe_cache_slots(''', '''    // DuckLLM: cur is the MoE input, for the next-layer prediction (see llama_moe_cache::prefetch_k)
    llm_graph_moe_cache_slots build_moe_cache_slots(
             ggml_tensor * cur,''')
edit("src/llama-graph.cpp", '''    const llm_graph_moe_cache_slots cache = build_moe_cache_slots(selected_experts, ''', '''    const llm_graph_moe_cache_slots cache = build_moe_cache_slots(cur, selected_experts, ''')
edit("src/llama-graph.cpp", '''llm_graph_moe_cache_slots llm_graph_context::build_moe_cache_slots(
         ggml_tensor * selected_experts,''', '''llm_graph_moe_cache_slots llm_graph_context::build_moe_cache_slots(
         ggml_tensor * cur,
         ggml_tensor * selected_experts,''')
edit("src/llama-graph.cpp", '''    ids = ggml_reshape_1d(ctx0, ids, ggml_nelements(ids));

    // the slot map is a host weight''', '''    ids = ggml_reshape_1d(ctx0, ids, ggml_nelements(ids));

    // DuckLLM: predict the next layer's experts by applying its router to this layer's MoE input (pre-gating),
    // in the split that selects this layer's experts, so the lookup callback reads both and prefetches the next layer
    // valid for models whose MoE input is rms_norm(x)*ffn_norm and whose next layer routes the same way
    ggml_tensor * pred = nullptr;
    if (moe_cache->prefetch_k() > 0 && selected_experts->ne[1] == 1 && il + 1 < (int) model.layers.size() &&
            (model.arch == LLM_ARCH_QWEN3MOE)) {
        const auto & lc = model.layers[il];
        const auto & ln = model.layers[il + 1];
        if (lc.ffn_norm && ln.ffn_norm && ln.ffn_gate_inp) {
            ggml_tensor * x  = ggml_mul(ctx0, cur, ggml_div(ctx0, ln.ffn_norm, lc.ffn_norm));
            ggml_tensor * lg = ggml_mul_mat(ctx0, ln.ffn_gate_inp, x); // [n_expert, 1]
            pred = ggml_cont(ctx0, ggml_argsort_top_k(ctx0, lg, std::min<int64_t>(moe_cache->prefetch_k(), lg->ne[0])));
            cb(pred, "ffn_moe_pred", il);
            ggml_build_forward_expand(gf, pred);
        }
    }

    // the slot map is a host weight''')
edit("src/llama-graph.cpp", '''    // add the lookup now: the transform of a Hadamard-folded expert reads host weights and would start its split first
    ggml_build_forward_expand(gf, slots);
''', '''    // add the lookup now: the transform of a Hadamard-folded expert reads host weights and would start its split first
    ggml_build_forward_expand(gf, slots);

    // DuckLLM: a lookup of the prediction in the same split, so the copy callback finds it; its result is not used
    if (pred != nullptr) {
        ggml_tensor * pslots = ggml_get_rows(ctx0, slot_map, ggml_reshape_1d(ctx0, pred, ggml_nelements(pred)));
        ggml_format_name(pslots, "ffn_moe_pred_slots-%d", il);
        ggml_backend_sched_set_tensor_backend(sched, pslots, moe_cache->backend(il));
        ggml_build_forward_expand(gf, pslots);
    }
''')
print("ok")
