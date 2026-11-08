#include "llama-moe-cache.h"

#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-model.h"

#include "ggml-cpp.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <atomic>
#include <fcntl.h>
#include <fstream>
#include <list>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace {

// ClassLRU: one LRU list per frequency class, over the experts of a group of layers
// slot_map[il][e] is the slot of expert e of layer il, n_slots or later if not cached, the host slot map tensor
// CRF (combined recency and frequency) = uses of an expert, decayed with a half-life of N tokens, retained across evictions
// class = floor(log2(CRF)), at most n_class - 1; each slot is in the LRU list of the class, as of its last use
// victim: an empty slot, or the least recently used slot of each list not in the current plan() with the max age/2^class
struct moe_cache_lru {
    static constexpr int   n_class  = 8; // floor(log2(1/(1 - 2^(-1/crf_half_life)))) = 7, class of CRF_max for half-life of 128
    static constexpr float crf_half_life = 128.0f; // tokens

    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    int32_t empty    = 0; // slot of the experts that are not cached

    // [n_layer] data of the slot maps, the experts at slot n_slots or later are not cached
    // the experts computed on the CPU read zero slots after the cached ones on the device
    std::vector<int32_t *> slot_map;
    std::vector<int32_t>   key_of;   // [n_slots] key of the expert in the slot, -1 if empty

    // one LRU list per class, the head is the least recently used end
    std::vector<int32_t> prev;    // [n_slots] -1 at the ends
    std::vector<int32_t> next;    // [n_slots]
    int32_t head[n_class];
    int32_t tail[n_class];
    std::vector<int8_t>  list_of; // [n_slots] class list of the slot
    int32_t n_filled = 0;         // slots that hold an expert

    std::vector<float>   crf;      // [n_layer*n_expert]
    std::vector<int64_t> last_use; // [n_layer*n_expert] layer clock at the last use, -1 if not used
    std::vector<int64_t> clock;    // [n_layer] tokens seen by the layer (as added by plan() for each ubatch)

    std::vector<uint32_t> seen; // [n_expert] seen[e] == seen_gen if expert e is selected by the current plan()
    uint32_t seen_gen = 0;
    std::vector<int32_t> uniq;  // the distinct selected experts
    std::vector<int32_t> misses;
    std::vector<uint64_t> token_zero; // [n_tokens] zero slots used by each token

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots) {
        GGML_ASSERT(n_class == (int) std::log2(1.0f/(1.0f - std::exp2(-1.0f/crf_half_life))) + 1);
        this->n_expert = n_expert;
        this->n_slots  = n_slots;
        this->empty    = n_slots;
        slot_map.assign(n_layer, nullptr);
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        head[0] = 0;
        tail[0] = n_slots - 1;
        list_of.assign(n_slots, 0);
        crf.assign((size_t) n_layer*n_expert, 0.0f);
        prefetched.assign((size_t) n_layer*n_expert, 0);
        last_use.assign((size_t) n_layer*n_expert, -1);
        clock.assign(n_layer, 0);
        seen.assign(n_expert, 0);
    }

    // move slot s to the most recently used end of list c
    void move(int32_t s, int c) {
        const int from = list_of[s];
        if (from == c && s == tail[from]) {
            return;
        }
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }

        prev[s] = tail[c];
        next[s] = -1;
        if (tail[c] >= 0) {
            next[tail[c]] = s;
        } else {
            head[c] = s;
        }
        tail[c] = s;
        list_of[s] = c;
    }

    // key = index of an expert of a layer in crf and last_use
    int32_t make_key(int32_t il, int32_t e) const { return il*n_expert + e; }
    int32_t key_layer (int32_t key) const { return key / n_expert; }
    int32_t key_expert(int32_t key) const { return key % n_expert; }

    // for a key after use(): its CRF is >= 1, so log2 is >= 0 and the cast is the floor
    int class_of(int32_t key) const {
        return std::min(n_class - 1, (int) std::log2(crf[key]));
    }

    // the CRF of a key, decayed by the time since its last use
    float decayed_crf(int32_t il, int32_t key) const {
        return crf[key]*std::exp2(-(clock[il] - last_use[key])/crf_half_life);
    }

    // an unused key gets 1 because crf[key] is 0 prior to first use
    void use(int32_t il, int32_t key) {
        crf[key]      = decayed_crf(il, key) + 1.0f;
        last_use[key] = clock[il];
    }

    // DuckLLM: keys that must not be evicted besides those of the current plan (the experts of the layer in flight)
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
        }
        if (key_layer(key) != il) {
            return false; // seen is per expert index, an expert of another layer can have the same index
        }
        return seen[key_expert(key)] == seen_gen;
    }

    // the least recently used slot of list c that this plan() does not select, -1 if none
    int32_t candidate(int c, int32_t il) const {
        for (int32_t s = head[c]; s >= 0; s = next[s]) {
            if (!is_selected(il, key_of[s])) {
                return s;
            }
        }
        return -1;
    }

    int32_t victim(int32_t il) const {
        int32_t res = -1;
        double res_score = -1.0;
        for (int c = 0; c < n_class; ++c) {
            const int32_t s = candidate(c, il);
            if (s < 0) {
                continue;
            }
            const int32_t key = key_of[s];
            if (key < 0) {
                return s; // unused slot
            }
            const int64_t age   = clock[key_layer(key)] - last_use[key];
            const double  score = std::ldexp((double) age, -c); // age/2^class
            if (score > res_score) {
                res       = s;
                res_score = score;
            }
        }
        if (res < 0) {
            GGML_ABORT("no MoE cache victim");
        }
        return res;
    }

    struct fill {
        int32_t expert;
        int32_t slot;
    };

    // give a slot to each expert selected by ids (n_tokens tokens) in layer il
    // n_cpu(n) of the n misses are left to the CPU and read a zero slot on the device, they are not cached
    // a zero slot is used at most once per token, a miss that does not get one is cached instead
    // returns false if the ids select more distinct experts than there are slots
    template <typename F>
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens, int32_t n_used, int32_t n_zero, F && n_cpu,
            std::vector<fill> & fills, std::vector<fill> & cpu, size_t & n_hit) {
        fills.clear();
        cpu.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) n_slots) {
            return false;
        }

        int32_t * slots = slot_map[il];

        // update the CRF of all selected experts and promote hits before choosing victims for misses
        misses.clear();
        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
            use(il, key);
            if (slots[e] < n_slots) {
                move(slots[e], class_of(key));
                n_hit++;
                if (prefetched[key]) {
                    prefetched[key] = 0;
                    n_pf_used++;
                }
            } else {
                misses.push_back(e);
            }
        }

        // the misses with the lowest CRF are left to the CPU, a miss that keeps being used gains CRF and enters the cache
        // all misses are used at the same clock, so their CRF compare without decay
        const size_t n_c = std::min(n_cpu(misses.size()), misses.size());
        if (n_c > 0) {
            std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                const float crf_a = crf[make_key(il, a)];
                const float crf_b = crf[make_key(il, b)];
                return crf_a != crf_b ? crf_a < crf_b : a < b;
            });
            GGML_ASSERT((size_t) n_tokens*n_used == n_ids);
            token_zero.assign(n_tokens, 0);
            size_t n_keep = n_c;
            for (size_t i = 0; i < n_keep; ) {
                const int32_t e = misses[i];
                uint64_t used = 0;
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            used |= token_zero[it];
                        }
                    }
                }
                int32_t z = 0;
                while (z < 64 && (used >> z & 1)) {
                    z++;
                }
                if (z >= n_zero) {
                    std::swap(misses[i], misses[--n_keep]);
                    continue;
                }
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            token_zero[it] |= 1ull << z;
                        }
                    }
                }
                slots[e] = n_slots + z;
                cpu.push_back({ e, n_slots + z });
                i++;
            }
            misses.erase(misses.begin(), misses.begin() + n_keep);
        }

        // fill the misses in expert order: victim() takes unused slots, and slots filled by one plan(), in list order,
        // so consecutive experts often get consecutive slots and one upload
        std::sort(misses.begin(), misses.end());
        for (int32_t e : misses) {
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
            move(s, class_of(key));
            fills.push_back({ e, s });
        }
        clock[il] += n_tokens;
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
};

// gate, up, down or gate_up, down
static std::vector<ggml_tensor *> llama_moe_cache_layer_experts(const llama_layer & layer) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
        if (t != nullptr) {
            res.push_back(t);
        }
    }
    return res;
}

static bool llama_moe_cache_same_layout(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i]->type != b[i]->type || !ggml_are_same_shape(a[i], b[i]) || a[i]->nb[2] != b[i]->nb[2]) {
            return false;
        }
    }
    return true;
}

static bool llama_moe_cache_is_host_weight(const ggml_tensor * t) {
    return t->buffer != nullptr &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

}

struct llama_moe_cache::impl {
    // a GPU with its own budget and banks, it caches the layers assigned to it
    struct device {
        ggml_backend_t backend;
        ggml_backend_buffer_type_t buft;
        size_t host_bytes = 0; // host experts of the layers it caches
        double split = 0.0;    // share of the budget

        // banks and their views
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;

        // DuckLLM: a second backend (stream) of the same device for the prefetch uploads, and its event
        ggml_backend_t       pf_backend = nullptr;
        ggml_backend_event_t pf_event   = nullptr;
        bool                 pf_pending = false;
    };

    // layers of the same device with the same expert tensor layout share the banks and the LRU of a group
    struct group {
        int32_t id;                       // device
        std::vector<ggml_tensor *> ref;   // expert tensors of the first layer
        std::vector<int32_t> layers;
        std::vector<ggml_tensor *> banks; // device storage of all slots, one per expert tensor
        size_t host_bytes = 0;
        int32_t n_slots = 0;
        moe_cache_lru lru;
    };

    // DuckLLM: an expert-aware RAM tier over the memory-mapped model file (LLAMA_EXPERT_RAM_MIB).
    // Left to itself, the OS caches the mapped experts in 4 KiB pages with read-ahead: on a machine with much less
    // RAM than the model it reads far more than the experts that are used and evicts pieces of experts that are
    // needed again. Here each selected expert is read as a whole, exactly (MADV_WILLNEED, read-ahead off), whole
    // experts are kept in least-recently-used order within a budget, and the coldest are dropped (MADV_PAGEOUT).
    struct ram_tier {
        size_t budget = 0;
        size_t used   = 0;
        size_t hits = 0, misses = 0, evictions = 0;
        size_t page = 4096;
        std::list<int64_t> lru;   // keys (il << 32 | expert), most recent first
        std::unordered_map<int64_t, std::list<int64_t>::iterator> pos;
        std::unordered_map<int32_t, std::vector<ggml_tensor *>> tensors; // layer -> its host expert tensors

        static int64_t key(int32_t il, int32_t e) { return ((int64_t) il << 32) | (uint32_t) e; }

        // where the mapped experts live in the model files: from /proc/self/maps, address -> (fd, file offset)
        struct mapping { uintptr_t start, end; uint64_t offset; int fd; };
        std::vector<mapping> maps;
        int n_threads = 8;
        std::vector<std::vector<uint8_t>> bufs;

        void load_maps() {
#if defined(__linux__)
            std::ifstream f("/proc/self/maps");
            std::string line;
            std::unordered_map<std::string, int> fds;
            while (std::getline(f, line)) {
                std::istringstream ss(line);
                std::string range, perms, off, dev, inode, path;
                ss >> range >> perms >> off >> dev >> inode >> path;
                if (path.size() < 5 || path.substr(path.size() - 5) != ".gguf") {
                    continue;
                }
                const size_t dash = range.find('-');
                mapping m;
                m.start  = std::stoull(range.substr(0, dash), nullptr, 16);
                m.end    = std::stoull(range.substr(dash + 1), nullptr, 16);
                m.offset = std::stoull(off, nullptr, 16);
                if (fds.find(path) == fds.end()) {
                    fds[path] = open(path.c_str(), O_RDONLY);
                }
                m.fd = fds[path];
                if (m.fd >= 0) {
                    maps.push_back(m);
                }
            }
            bufs.assign(n_threads, std::vector<uint8_t>(4u << 20));
#endif
        }

        // where an address of the mapped model file is in the file: (fd, offset), fd < 0 if not found
        std::pair<int, uint64_t> locate(uintptr_t addr, size_t len) const {
            for (const mapping & m : maps) {
                if (addr >= m.start && addr + len <= m.end) {
                    return { m.fd, m.offset + (addr - m.start) };
                }
            }
            return { -1, 0 };
        }

        // read file ranges straight into destination memory, n_threads in parallel; then drop them from the OS file
        // cache, since the destination already holds them (the RAM pool)
        struct copy_job { int fd; uint64_t off; size_t len; uint8_t * dst; };
        void read_into(const std::vector<copy_job> & jobs) {
#if defined(__linux__)
            std::vector<copy_job> pieces;
            for (const copy_job & j : jobs) {
                for (size_t done = 0; done < j.len; done += (4u << 20)) {
                    pieces.push_back({ j.fd, j.off + done, std::min<size_t>(4u << 20, j.len - done), j.dst + done });
                }
            }
            if (pieces.empty()) {
                return;
            }
            std::atomic<size_t> next{0};
            auto work = [&]() {
                for (size_t i; (i = next.fetch_add(1)) < pieces.size();) {
                    const copy_job & c = pieces[i];
                    size_t got = 0;
                    while (got < c.len) {
                        const ssize_t r = pread(c.fd, c.dst + got, c.len - got, (off_t) (c.off + got));
                        if (r <= 0) {
                            break;
                        }
                        got += (size_t) r;
                    }
                    posix_fadvise(c.fd, (off_t) c.off, (off_t) c.len, POSIX_FADV_DONTNEED);
                }
            };
            const int nt = (int) std::min<size_t>(n_threads, pieces.size());
            std::vector<std::thread> th;
            for (int t = 1; t < nt; ++t) {
                th.emplace_back(work);
            }
            work();
            for (auto & x : th) {
                x.join();
            }
#else
            (void) jobs;
#endif
        }

        // read whole experts into the page cache with large reads, n_threads in parallel, before the layer runs
        void read_now(const std::vector<std::pair<uintptr_t, size_t>> & ranges) {
#if defined(__linux__)
            struct piece { int fd; uint64_t off; size_t len; };
            std::vector<piece> pieces;
            for (auto [addr, len] : ranges) {
                for (const mapping & m : maps) {
                    if (addr >= m.start && addr + len <= m.end) {
                        const uint64_t off = m.offset + (addr - m.start);
                        for (size_t done = 0; done < len; done += (4u << 20)) {
                            pieces.push_back({ m.fd, off + done, std::min<size_t>(4u << 20, len - done) });
                        }
                        break;
                    }
                }
            }
            if (pieces.empty()) {
                return;
            }
            std::atomic<size_t> next{0};
            auto work = [&](int t) {
                for (size_t i; (i = next.fetch_add(1)) < pieces.size();) {
                    ssize_t r = pread(pieces[i].fd, bufs[t].data(), pieces[i].len, (off_t) pieces[i].off);
                    (void) r;
                }
            };
            const int nt = (int) std::min<size_t>(n_threads, pieces.size());
            std::vector<std::thread> th;
            for (int t = 1; t < nt; ++t) {
                th.emplace_back(work, t);
            }
            work(0);
            for (auto & x : th) {
                x.join();
            }
#else
            (void) ranges;
#endif
        }

        size_t expert_bytes(int32_t il) const {
            size_t n = 0;
            for (const ggml_tensor * w : tensors.at(il)) { n += w->nb[2]; }
            return n;
        }

        void advise(int32_t il, int32_t e, int advice, bool inward) const {
#if defined(__linux__)
            for (const ggml_tensor * w : tensors.at(il)) {
                uintptr_t a = (uintptr_t) w->data + (uintptr_t) e*w->nb[2];
                uintptr_t b = a + w->nb[2];
                // to read: whole pages around the expert; to drop: only pages that hold nothing but this expert
                uintptr_t lo = inward ? (a + page - 1) & ~(page - 1) : a & ~(page - 1);
                uintptr_t hi = inward ? b & ~(page - 1) : (b + page - 1) & ~(page - 1);
                if (hi > lo) {
                    madvise((void *) lo, hi - lo, advice);
                }
            }
#else
            (void) il; (void) e; (void) advice; (void) inward;
#endif
        }

        void touch(int32_t il, const int32_t * ids, size_t n_ids) {
            if (budget == 0 || tensors.find(il) == tensors.end()) {
                return;
            }
            std::vector<std::pair<uintptr_t, size_t>> to_read;
            for (size_t i = 0; i < n_ids; ++i) {
                const int64_t k = key(il, ids[i]);
                auto it = pos.find(k);
                if (it != pos.end()) {
                    lru.splice(lru.begin(), lru, it->second);
                    hits++;
                    continue;
                }
                misses++;
                for (const ggml_tensor * w : tensors.at(il)) {
                    to_read.push_back({ (uintptr_t) w->data + (uintptr_t) ids[i]*w->nb[2], w->nb[2] });
                }
                lru.push_front(k);
                pos[k] = lru.begin();
                used += expert_bytes(il);
            }
            read_now(to_read);
            while (used > budget && lru.size() > 1) {
                const int64_t k = lru.back();
                const int32_t kil = (int32_t) (k >> 32), ke = (int32_t) (k & 0xffffffff);
                if (kil == il && std::find(ids, ids + n_ids, ke) != ids + n_ids) {
                    break; // never drop an expert this layer is about to use
                }
#if defined(__linux__) && defined(MADV_PAGEOUT)
                advise(kil, ke, MADV_PAGEOUT, true);
#endif
                used -= expert_bytes(kil);
                pos.erase(k);
                lru.pop_back();
                evictions++;
            }
        }
    };
    ram_tier ram;

    // DuckLLM locked RAM pool (LLAMA_EXPERT_POOL_MIB): the experts the CPU computes are read straight from the model
    // file into slots of pinned, locked memory and computed from there. Unlike the OS file cache, nothing but this
    // LRU decides what stays, so a hit is always in RAM and a miss is always one large parallel read.
    struct host_pool {
        int32_t n_slots = 0;
        size_t  slot_bytes = 0;
        std::vector<ggml_tensor *> banks;       // one per expert tensor of the group, [ne0, ne1, n_slots]
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        std::list<int32_t> lru;                 // slots, most recent first
        std::vector<std::list<int32_t>::iterator> pos;
        std::vector<int64_t> owner;             // slot -> key (il << 32 | expert), -1 if free
        std::unordered_map<int64_t, int32_t> where;
        size_t hits = 0, misses = 0;
    };
    std::vector<host_pool> pools;                                          // per group
    std::unordered_map<const ggml_tensor *, ggml_tensor *> host_bindings; // host experts -> pool bank
    bool pool_on = false;

    struct layer {
        int32_t ig = -1;                    // -1 if the layer is not cached
        ggml_tensor * slot_map = nullptr;   // I32 [1, n_expert] in host memory
        ggml_tensor * slot_map_cpu = nullptr; // looked up in place of slot_map by the graphs with a CPU part, if cpu_share > 0, its data is not used
        ggml_tensor * cpu_map  = nullptr;   // I32 [1, n_expert] in host memory, if cpu_share > 0
        std::vector<int32_t> cpu_experts;   // experts set in cpu_map
        uint32_t cpu_acc = 0;               // fraction of a miss carried over to the next plan, in 1/65536
        std::vector<ggml_tensor *> experts; // host expert tensors, in the order of the banks
    };

    struct binding {
        int32_t il;
        int32_t ip;           // index of the bank
        ggml_tensor * cached; // view of the bank used in place of the host experts
    };

    struct stats {
        size_t hits   = 0;
        size_t misses = 0;
        size_t cpu    = 0; // misses computed on the CPU
        size_t bytes  = 0;
    };

    static constexpr int64_t max_batch = 32;

    int32_t n_expert_used;

    stats stats_small; // up to 8 tokens per ubatch
    stats stats_large;
    stats stats_copy;  // experts copied from the cache for large batches

    std::vector<device> devices;
    std::vector<group> groups;
    std::vector<layer> layers;
    std::unordered_map<const ggml_tensor *, binding> bindings; // host experts -> cached experts
    std::unordered_map<const ggml_tensor *, std::pair<int32_t, bool>> layer_of; // slot map -> layer, and if the graph that looks it up has a CPU part

    std::vector<int32_t> ids;
    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;

    float    cpu_share = 0.0f;
    uint32_t cpu_share_q = 0; // cpu_share in 1/65536, integer so that a simulator can reproduce the rounding
    int32_t  n_zero    = 0; // zero slots per group

    // LLAMA_MOE_CACHE_TRACE: the selected experts of each slot lookup, for a simulator of the cache
    FILE * trace = nullptr;

    // DuckLLM: expert use counts of the large batches since the last decode, [n_layer][n_expert], see note_batch
    std::vector<std::vector<uint32_t>> prompt_count;

    // DuckLLM: next-layer prefetch, pf_max from LLAMA_MOE_PREFETCH (the graph predicts that many), pf_k at runtime
    int32_t pf_max = 0;
    int32_t pf_k = 0;
    std::vector<int32_t> pred_ids;
    std::vector<int32_t> protect_keys;
    std::vector<moe_cache_lru::fill> pf_fills;
    stats stats_pf;
    std::unordered_map<const ggml_tensor *, ggml_tensor *> pred_of; // lookup ids -> prediction, see set_pred
    bool decoded_since_batch = true;
    stats stats_warm;

    // slot maps in host memory
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;

    // views used by copy_experts
    ggml_context_ptr ctx_views;

    impl(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share) :
            n_expert_used(model.hparams.n_expert_used_max()), layers(model.layers.size()), cpu_share(std::clamp(cpu_share, 0.0f, 1.0f)) {
        for (size_t i = 0; i < backends.size(); ++i) {
            const auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backends[i]));
            if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                auto & d = devices.emplace_back();
                d.backend = backends[i];
                d.buft    = bufts[i];
            }
        }
        if (devices.empty()) {
            throw std::runtime_error("MoE cache requires a GPU backend");
        }
        if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
            throw std::runtime_error("MoE cache does not support tensor parallelism");
        }
        if (model.hparams.n_expert == 0 || n_expert_used == 0) {
            throw std::runtime_error("MoE cache requires a MoE model");
        }

        // only cache layers that keep all of their experts in host memory, on the device the layer is assigned to
        for (size_t il = 0; il < model.layers.size(); ++il) {
            auto experts = llama_moe_cache_layer_experts(model.layers[il]);
            if (experts.empty() || !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_host_weight)) {
                continue;
            }
            const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return ggml_backend_get_device(d.backend) == model.dev_layer(il); });
            if (it_dev == devices.end()) {
                continue;
            }
            const int32_t id = (int32_t) (it_dev - devices.begin());
            auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) { return g.id == id && llama_moe_cache_same_layout(g.ref, experts); });
            if (it == groups.end()) {
                groups.emplace_back();
                it = groups.end() - 1;
                it->id  = id;
                it->ref = experts;
            }
            it->layers.push_back(il);
            for (const ggml_tensor * t : experts) {
                it->host_bytes         += ggml_nbytes(t);
                devices[id].host_bytes += ggml_nbytes(t);
            }
        }
        if (groups.empty()) {
            LLAMA_LOG_WARN("%s: no layer has all of its experts in host memory, MoE cache is disabled\n", __func__);
            return;
        }

        // with misses on the CPU, the n_zero slots after the cached ones stay zero: the device computes these misses as zero
        // one extra slot at the end, CUDA MMQ can read past the last expert
        n_zero = cpu_share > 0.0f ? std::min<int32_t>(n_expert_used, 64) : 0;
        auto alloc_size = [&](const group & g, int32_t n_slots) {
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            size_t res = 0;
            for (const ggml_tensor * t : g.ref) {
                res += GGML_PAD(t->nb[2]*(n_slots + n_zero + 1), alignment);
            }
            return res;
        };

        // the budget is split among the devices with host experts like the layers, by the tensor split or by default by free memory
        const float * tensor_split = model.tensor_split();
        const bool split_by_free = tensor_split == nullptr ||
            std::all_of(tensor_split, tensor_split + model.n_devices(), [](float x) { return x == 0.0f; });
        double split_sum = 0.0;
        for (device & d : devices) {
            if (d.host_bytes == 0) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            if (split_by_free) {
                size_t free;
                size_t total;
                ggml_backend_dev_memory(dev, &free, &total);
                d.split = (double) free;
            } else {
                const auto it = std::find_if(model.devices.begin(), model.devices.end(), [&](const llama_device & ld) { return ld.dev == dev; });
                GGML_ASSERT(it != model.devices.end());
                d.split = (double) tensor_split[it - model.devices.begin()];
            }
            split_sum += d.split;
        }
        if (split_sum == 0.0) {
            // the devices do not report their free memory
            for (device & d : devices) {
                d.split    = d.host_bytes > 0 ? 1.0 : 0.0;
                split_sum += d.split;
            }
        }

        // within a device the budget is split by the size of the experts, so each group caches the same fraction of its experts
        cpu_share_q = (uint32_t) std::lround(cpu_share*65536.0f);
        if (const char * path = getenv("LLAMA_MOE_CACHE_TRACE"); path != nullptr && *path != '\0') {
            trace = fopen(path, "wb");
            if (trace == nullptr) {
                throw std::runtime_error(std::string("failed to open the MoE cache trace ") + path);
            }
            write_trace_header(split_sum);
        }
        std::vector<size_t> n_tensors(devices.size(), 0);
        size_t n_tensors_host = 0;
        for (group & g : groups) {
            const device & d = devices[g.id];
            const int32_t n_expert  = g.ref[0]->ne[2];
            const size_t  budget    = (size_t) ((double) size*d.split/split_sum*g.host_bytes/d.host_bytes);
            const int32_t max_slots = g.layers.size()*n_expert;
            while (g.n_slots < max_slots && alloc_size(g, g.n_slots + 1) <= budget) {
                g.n_slots++;
            }
            if (g.n_slots < n_expert_used) {
                LLAMA_LOG_WARN("%s: MoE cache budget is too small for %zu layers, they are not cached\n", __func__, g.layers.size());
                g.n_slots = 0;
                continue;
            }
            g.lru.init(model.layers.size(), n_expert, g.n_slots);
            n_tensors[g.id] += g.ref.size()*(1 + g.layers.size());
            n_tensors_host  += g.layers.size()*(n_zero > 0 ? 3 : 1); // slot maps and CPU map
        }
        if (n_tensors_host == 0) {
            throw std::runtime_error("MoE cache is too small to hold the experts of one token");
        }

        auto init_ctx = [](size_t n_tensors) {
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ggml_context_ptr res(ggml_init(params));
            if (!res) {
                throw std::runtime_error("failed to create the MoE cache context");
            }
            return res;
        };
        for (size_t id = 0; id < devices.size(); ++id) {
            if (n_tensors[id] > 0) {
                devices[id].ctx = init_ctx(n_tensors[id]);
            }
        }
        ctx_host  = init_ctx(n_tensors_host);
        ctx_views = init_ctx(2);

        ggml_backend_buffer_type_t buft_host = ggml_backend_cpu_buffer_type();
        const size_t alignment_host = ggml_backend_buft_get_alignment(buft_host);

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                continue;
            }
            ggml_context * ctx = devices[g.id].ctx.get();
            for (const ggml_tensor * t : g.ref) {
                ggml_tensor * bank = ggml_new_tensor_3d(ctx, t->type, t->ne[0], t->ne[1], g.n_slots + n_zero + 1);
                GGML_ASSERT(bank->nb[2] == t->nb[2]);
                ggml_format_name(bank, "moe_cache.%zu.%s", ig, t->name);
                g.banks.push_back(bank);
            }
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                l.ig      = (int32_t) ig;
                l.experts = llama_moe_cache_layer_experts(model.layers[il]);
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    ggml_tensor * bank   = g.banks[ip];
                    ggml_tensor * cached = ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], g.n_slots + n_zero, bank->nb[1], bank->nb[2], 0);
                    ggml_format_name(cached, "moe_cache.%s", l.experts[ip]->name);
                    bindings[l.experts[ip]] = { il, (int32_t) ip, cached };
                }
                l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.slot_map, "moe_cache.slot_map-%d", il);
                layer_of[l.slot_map] = { il, false };
                buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);
                if (n_zero > 0) {
                    l.slot_map_cpu = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.slot_map_cpu, "moe_cache.slot_map_cpu-%d", il);
                    layer_of[l.slot_map_cpu] = { il, true };
                    buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map_cpu), alignment_host);
                    l.cpu_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.cpu_map, "moe_cache.cpu_map-%d", il);
                    buf_host_size += GGML_PAD(ggml_nbytes(l.cpu_map), alignment_host);
                }
            }
            devices[g.id].buf_size += alloc_size(g, g.n_slots);
        }

        // with no_alloc, dummy buffers are attached so the memory use can still be measured, see llama_context::memory_breakdown
        for (device & d : devices) {
            if (!d.ctx) {
                continue;
            }
            d.buf = llama_memory_bufs::alloc_buf(d.ctx.get(), d.buft, no_alloc, "MoE cache");
            if (!no_alloc) {
                ggml_backend_buffer_clear(d.buf.get(), 0);
                d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
            }
        }
        buf_host = llama_memory_bufs::alloc_buf(ctx_host.get(), buft_host, no_alloc, "MoE cache slot maps");
        if (!no_alloc) {
            ggml_backend_buffer_clear(buf_host.get(), 0xff); // the CPU maps are -1
            buf_host_size = ggml_backend_buffer_get_size(buf_host.get());

            for (group & g : groups) {
                for (int32_t il : g.layers) {
                    if (layers[il].slot_map != nullptr) {
                        int32_t * slots = (int32_t *) layers[il].slot_map->data;
                        std::fill(slots, slots + layers[il].slot_map->ne[1], g.lru.empty);
                        g.lru.slot_map[il] = slots;
                    }
                }
            }
        }

        // DuckLLM locked RAM pool for the experts computed on the CPU
        if (const char * mib = getenv("LLAMA_EXPERT_POOL_MIB"); mib != nullptr && atoll(mib) > 0 && !no_alloc && n_zero > 0) {
            if (const char * nt = getenv("LLAMA_EXPERT_RAM_THREADS"); nt != nullptr && atoi(nt) > 0) {
                ram.n_threads = atoi(nt);
            }
            ram.load_maps();
            const size_t budget = (size_t) atoll(mib) * 1024 * 1024;
            size_t total_host = 0;
            for (const group & g : groups) {
                total_host += g.host_bytes;
            }
            pools.resize(groups.size());
            for (size_t ig = 0; ig < groups.size(); ++ig) {
                const group & g = groups[ig];
                host_pool & hp = pools[ig];
                for (const ggml_tensor * t : g.ref) {
                    hp.slot_bytes += t->nb[2];
                }
                const size_t share = (size_t) ((double) budget * g.host_bytes / std::max<size_t>(total_host, 1));
                hp.n_slots = (int32_t) std::max<size_t>(share / hp.slot_bytes, (size_t) 2*n_expert_used);
                ggml_init_params ip = { ggml_tensor_overhead()*(g.ref.size() + 1), nullptr, true };
                hp.ctx.reset(ggml_init(ip));
                for (const ggml_tensor * t : g.ref) {
                    ggml_tensor * bank = ggml_new_tensor_3d(hp.ctx.get(), t->type, t->ne[0], t->ne[1], hp.n_slots);
                    GGML_ASSERT(bank->nb[2] == t->nb[2]);
                    ggml_format_name(bank, "duckllm_pool.%zu.%s", ig, t->name);
                    hp.banks.push_back(bank);
                }
                hp.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(hp.ctx.get(), ggml_backend_cpu_buffer_type()));
                if (!hp.buf) {
                    throw std::runtime_error("DuckLLM: could not allocate the expert RAM pool");
                }
                ggml_backend_buffer_set_usage(hp.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
#if defined(__linux__)
                void * base = ggml_backend_buffer_get_base(hp.buf.get());
                const size_t size = ggml_backend_buffer_get_size(hp.buf.get());
#if defined(MADV_HUGEPAGE)
                madvise(base, size, MADV_HUGEPAGE);
#endif
                if (mlock(base, size) != 0) {
                    LLAMA_LOG_WARN("%s: DuckLLM: could not lock the expert pool in RAM (raise the memlock limit)\n", __func__);
                }
#endif
                hp.owner.assign(hp.n_slots, -1);
                hp.pos.resize(hp.n_slots);
                for (int32_t sl = 0; sl < hp.n_slots; ++sl) {
                    hp.lru.push_back(sl);
                    hp.pos[sl] = std::prev(hp.lru.end());
                }
                for (int32_t il : g.layers) {
                    for (size_t ipx = 0; ipx < layers[il].experts.size(); ++ipx) {
                        host_bindings[layers[il].experts[ipx]] = hp.banks[ipx];
                    }
                }
                LLAMA_LOG_INFO("%s: DuckLLM locked expert pool: %d slots of %.2f MiB = %.0f MiB for %zu layers, %d read threads\n", __func__,
                    hp.n_slots, hp.slot_bytes/1024.0/1024.0, hp.n_slots*(double) hp.slot_bytes/1024.0/1024.0, g.layers.size(), ram.n_threads);
            }
            pool_on = true;
        }

        // DuckLLM RAM tier: experts are read whole on demand and kept in LRU order within LLAMA_EXPERT_RAM_MIB
        if (const char * mib = getenv("LLAMA_EXPERT_RAM_MIB"); mib != nullptr && atoll(mib) > 0 && !no_alloc) {
            ram.budget = (size_t) atoll(mib) * 1024 * 1024;
            if (const char * nt = getenv("LLAMA_EXPERT_RAM_THREADS"); nt != nullptr && atoi(nt) > 0) {
                ram.n_threads = atoi(nt);
            }
            ram.load_maps();
#if defined(__linux__)
            ram.page = (size_t) sysconf(_SC_PAGESIZE);
#endif
            size_t total = 0;
            for (group & g : groups) {
                for (int32_t il : g.layers) {
                    ram.tensors[il] = layers[il].experts;
                    for (const ggml_tensor * w : layers[il].experts) {
                        total += ggml_nbytes(w);
                        // (read-ahead stays on: large prompt batches read the experts through page faults)
                    }
                }
            }
            LLAMA_LOG_INFO("%s: DuckLLM expert RAM tier: %.0f MiB budget for %.0f MiB of experts in %zu layers, %zu file maps, %d read threads\n", __func__,
                ram.budget/1024.0/1024.0, total/1024.0/1024.0, ram.tensors.size(), ram.maps.size(), ram.n_threads);
        }

        // as weights, the ops that read the banks run on the device and the slot maps are copied with the copy callback
        for (device & d : devices) {
            if (d.buf) {
                ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
        ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        if (const char * s = getenv("LLAMA_MOE_PREFETCH"); s != nullptr && atoi(s) > 0 && !no_alloc) {
            pf_k = std::min(atoi(s), 64);
            for (device & d : devices) {
                if (!d.buf) {
                    continue;
                }
                ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
                d.pf_backend = ggml_backend_dev_init(dev, nullptr);
                d.pf_event   = d.pf_backend ? ggml_backend_event_new(dev) : nullptr;
                if (d.pf_backend == nullptr || d.pf_event == nullptr) {
                    LLAMA_LOG_WARN("%s: %s has no second stream or events, next-layer prefetch is disabled\n", __func__, ggml_backend_dev_name(dev));
                    pf_k = 0;
                }
            }
            pf_max = pf_k;
            LLAMA_LOG_INFO("%s: next-layer prefetch of the top %d predicted experts\n", __func__, pf_k);
        }

        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.host_bytes == 0) {
                continue;
            }
            LLAMA_LOG_INFO("%s: %10s MoE cache size = %8.2f MiB for %.2f MiB of host experts, %.0f%% of the misses on the CPU\n", __func__,
                ggml_backend_buft_name(d.buft), d.buf_size/1024.0/1024.0, d.host_bytes/1024.0/1024.0, 100.0*cpu_share);
            for (const group & g : groups) {
                if (g.id == (int32_t) id) {
                    LLAMA_LOG_INFO("%s: %2zu layers, %s: %5d slots (%.1f%%, %.1f tokens worth)\n", __func__,
                        g.layers.size(), ggml_type_name(g.ref.back()->type), g.n_slots, 100.0*g.n_slots/(g.layers.size()*g.ref[0]->ne[2]),
                        (double) g.n_slots/(g.layers.size()*n_expert_used));
                }
            }
        }
    }

    ggml_backend_t backend(int32_t il) const {
        return devices[groups[layers[il].ig].id].backend;
    }

    // trace format, little endian: "MCT1", then u32 n_layer, n_expert_used, n_group
    // per group: u32 device, n_expert, n_layers, the layers (u32), f64 split, split_sum, u64 group host bytes, device host bytes, alignment,
    //            u32 n_tensors, the bytes of one expert of each tensor (u64)
    // then one record per slot lookup: i32 layer, experts per token, n_ids, the ids (i32)
    void write_trace_header(double split_sum) {
        auto u32 = [&](uint32_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto u64 = [&](uint64_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto f64 = [&](double   v) { fwrite(&v, sizeof(v), 1, trace); };
        fwrite("MCT1", 1, 4, trace);
        u32(layers.size());
        u32(n_expert_used);
        u32(groups.size());
        for (const group & g : groups) {
            const device & d = devices[g.id];
            u32(g.id);
            u32(g.ref[0]->ne[2]);
            u32(g.layers.size());
            for (int32_t il : g.layers) {
                u32(il);
            }
            f64(d.split);
            f64(split_sum);
            u64(g.host_bytes);
            u64(d.host_bytes);
            u64(ggml_backend_buft_get_alignment(d.buft));
            u32(g.ref.size());
            for (const ggml_tensor * t : g.ref) {
                u64(t->nb[2]);
            }
        }
    }

    void write_trace(int32_t il, int32_t n_used) {
        const int32_t rec[3] = { il, n_used, (int32_t) ids.size() };
        fwrite(rec, sizeof(int32_t), 3, trace);
        fwrite(ids.data(), sizeof(int32_t), ids.size(), trace);
    }

    ~impl() {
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
        }
        if (trace != nullptr) {
            fclose(trace);
        }
    }

    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used, bool cpu_part) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        const layer & l = layers[il];

        // large batches use most experts of a layer, so they gain little from the cache and would evict the experts used in generation
        if (n_tokens == 0 || n_tokens > max_batch || std::min(n_tokens*n_expert_used, l.slot_map->ne[1]) > groups[l.ig].n_slots) {
            return nullptr;
        }
        GGML_ASSERT(!cpu_part || l.slot_map_cpu != nullptr);
        return cpu_part ? l.slot_map_cpu : l.slot_map;
    }

    ggml_tensor * get_cpu_map(int32_t il, int64_t n_tokens) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].cpu_map == nullptr) {
            return nullptr;
        }
        // the scheduler would run the CPU part on a device that offloads such batches from host weights
        ggml_tensor probe = {};
        probe.op    = GGML_OP_MUL_MAT_ID;
        probe.type  = GGML_TYPE_F32;
        probe.ne[0] = 1;
        probe.ne[1] = n_expert_used;
        probe.ne[2] = n_tokens;
        probe.ne[3] = 1;
        for (const device & d : devices) {
            if (ggml_backend_offload_op(d.backend, &probe)) {
                return nullptr;
            }
        }
        return layers[il].cpu_map;
    }

    ggml_tensor * get_experts(const ggml_tensor * w) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.cached : nullptr;
    }

    ggml_tensor * get_host_experts(const ggml_tensor * w) const {
        const auto it = host_bindings.find(w);
        return it != host_bindings.end() ? it->second : nullptr;
    }

    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return 0;
        }
        const binding & b = it->second;
        const group & g = groups[layers[b.il].ig];
        if (backend != devices[g.id].backend) {
            return 0;
        }

        // DuckLLM: a prefetch in flight may be writing the slots read below
        device & dev = devices[g.id];
        if (dev.pf_pending) {
            ggml_backend_event_wait(backend, dev.pf_event);
            dev.pf_pending = false;
        }

        // large batches only read the cache, so the experts used in generation stay in it
        const int32_t * slots = g.lru.slot_map[b.il];
        if (slots == nullptr || slots[e] >= g.n_slots) {
            return 0;
        }
        int64_t n = 1;
        while (e + n <= last && slots[e + n] < g.n_slots && slots[e + n] == slots[e] + n) {
            n++;
        }

        ggml_tensor * bank = g.banks[b.ip];
        ggml_reset(ctx_views.get());
        ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], slots[e]*bank->nb[2]);
        ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  n, dst->nb[1],  dst->nb[2],  e*dst->nb[2]);
        ggml_backend_view_init(src_view);
        ggml_backend_view_init(dst_view);
        ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);

        stats_copy.hits  += n;
        stats_copy.bytes += ggml_nbytes(src_view);

        return n;
    }

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
        const auto it = layer_of.find(src);
        if (it == layer_of.end()) {
            return false;
        }
        const int32_t il      = it->second.first;
        const bool    has_cpu = it->second.second;
        layer & l = layers[il];
        group & g = groups[l.ig];

        GGML_ASSERT(backend == devices[g.id].backend);

        // the get_rows that looks up the slots of the selected experts
        const int n_nodes = ggml_graph_n_nodes(graph);
        const ggml_tensor * lookup = nullptr;
        for (int i = 0; i < n_nodes && lookup == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                lookup = node;
            }
        }
        GGML_ASSERT(lookup != nullptr);

        // the selected experts must be computed in an earlier split
        // the scheduler starts a new split at the lookup because it reads a host weight, but only if the split already has inputs
        const ggml_tensor * sel = lookup->src[1];
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node == sel || node == sel->view_src) {
                GGML_ABORT("the experts of layer %d are selected in the same split as their MoE cache lookup", il);
            }
        }
        GGML_ASSERT(ggml_is_contiguous(sel));
        GGML_ASSERT(sel->op == GGML_OP_RESHAPE); // of the [n_expert_used, n_tokens] ids, see build_moe_cache_slots

        // DuckLLM: the next-layer prediction, computed in the same earlier split as the selected experts
        const ggml_tensor * pred = nullptr;
        if (pf_max > 0) {
            const auto it_pred = pred_of.find(sel);
            pred = it_pred != pred_of.end() ? it_pred->second : nullptr;
            if (pred != nullptr && pred->buffer == nullptr) {
                pred = nullptr;
            }
        }

        const int32_t n_used = (int32_t) sel->src[0]->ne[0];
        decoded_since_batch = true;

        ids.resize(ggml_nelements(sel));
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

        if (trace != nullptr) {
            write_trace(il, n_used);
        }

        ram.touch(il, ids.data(), ids.size());

        // part of the misses is computed on the CPU once the cache is full, the carry keeps the share right on average
        const uint32_t share_q = has_cpu && g.lru.n_filled == g.lru.n_slots ? cpu_share_q : 0;
        auto n_cpu = [&](size_t n_miss) {
            const uint64_t acc = (uint64_t) n_miss*share_q + l.cpu_acc;
            l.cpu_acc = acc & 0xffff;
            return (size_t) (acc >> 16);
        };
        size_t n_hit = 0;
        if (!g.lru.plan(il, ids.data(), ids.size(), sel->src[0]->ne[1], n_used, n_zero, n_cpu, fills, cpu, n_hit)) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }
        if (has_cpu) {
            int32_t * cpu_map = (int32_t *) l.cpu_map->data;
            for (int32_t e : l.cpu_experts) {
                cpu_map[e] = -1;
            }
            l.cpu_experts.clear();
            if (pool_on) {
                host_pool & hp = pools[l.ig];
                std::vector<ram_tier::copy_job> jobs;
                std::vector<int32_t> taken;   // slots of this layer, not to be reused for this layer
                for (const auto & f : cpu) {
                    const int64_t k = ram_tier::key(il, f.expert);
                    int32_t sl;
                    auto it = hp.where.find(k);
                    if (it != hp.where.end()) {
                        sl = it->second;
                        hp.hits++;
                    } else {
                        // the least recently used slot that this layer is not using
                        auto victim = std::prev(hp.lru.end());
                        while (std::find(taken.begin(), taken.end(), *victim) != taken.end()) {
                            GGML_ASSERT(victim != hp.lru.begin());
                            victim = std::prev(victim);
                        }
                        sl = *victim;
                        if (hp.owner[sl] >= 0) {
                            hp.where.erase(hp.owner[sl]);
                        }
                        hp.owner[sl] = k;
                        hp.where[k] = sl;
                        hp.misses++;
                        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                            const ggml_tensor * w = l.experts[ip];
                            const size_t eb = w->nb[2];
                            auto [fd, off] = ram.locate((uintptr_t) w->data + (uintptr_t) f.expert*eb, eb);
                            uint8_t * dst = (uint8_t *) hp.banks[ip]->data + (size_t) sl*eb;
                            if (fd >= 0) {
                                jobs.push_back({ fd, off, eb, dst });
                            } else {
                                memcpy(dst, (const uint8_t *) w->data + (size_t) f.expert*eb, eb);
                            }
                        }
                    }
                    hp.lru.splice(hp.lru.begin(), hp.lru, hp.pos[sl]);
                    taken.push_back(sl);
                    cpu_map[f.expert] = sl;
                    l.cpu_experts.push_back(f.expert);
                }
                ram.read_into(jobs);
            } else {
                for (const auto & f : cpu) {
                    cpu_map[f.expert] = f.expert;
                    l.cpu_experts.push_back(f.expert);
                }
            }
        }

        // upload the missing experts, consecutive experts going to consecutive slots are uploaded together
        size_t bytes = 0;
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * w    = l.experts[ip];
            ggml_tensor       * bank = g.banks[ip];
            const size_t expert_size = w->nb[2];
            for (size_t i = 0; i < fills.size();) {
                size_t n = 1;
                while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                    n++;
                }
                ggml_backend_tensor_set_async(backend, bank, (const uint8_t *) w->data + fills[i].expert*expert_size, fills[i].slot*expert_size, n*expert_size);
                bytes += n*expert_size;
                i += n;
            }
        }

        stats & st = ids.size() <= (size_t) 8*n_expert_used ? stats_small : stats_large;
        st.hits   += n_hit;
        st.misses += fills.size() + cpu.size();
        st.cpu    += cpu.size();
        st.bytes  += bytes;

        // the next copy synchronizes the backend before it changes the slot map again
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
        // the prediction is [pf_max, 1], best first: the runtime width takes the first pf_k
        g2.lru.prefetch(il2, pred_ids.data(), std::min<size_t>(pred_ids.size(), (size_t) pf_k), pf_fills);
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
    }

    void note_batch(const ggml_tensor * w, const int32_t * ids_in, size_t n_ids) {
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return;
        }
        const int32_t il = it->second.il;
        if (decoded_since_batch) {
            // a new prompt: forget the previous one
            prompt_count.assign(layers.size(), {});
            decoded_since_batch = false;
        }
        auto & cnt = prompt_count[il];
        const int32_t n_expert = (int32_t) layers[il].slot_map->ne[1];
        cnt.resize(n_expert, 0);
        for (size_t i = 0; i < n_ids; ++i) {
            if (ids_in[i] >= 0 && ids_in[i] < n_expert) {
                cnt[ids_in[i]]++;
            }
        }
    }

    int64_t warm(int32_t source, size_t max_bytes, float max_frac, const int32_t * list, size_t n_list) {
        struct cand {
            int32_t il;
            int32_t e;
            double  score;
        };
        std::vector<cand> cands;
        for (size_t il = 0; il < layers.size(); ++il) {
            const layer & l = layers[il];
            if (l.ig < 0 || l.slot_map == nullptr) {
                continue;
            }
            const group & g = groups[l.ig];
            const int32_t n_expert = (int32_t) l.slot_map->ne[1];
            if (source == 0) { // prompt: share of the prompt tokens that use the expert
                if (il >= prompt_count.size() || prompt_count[il].empty()) {
                    continue;
                }
                uint64_t tot = 0;
                for (uint32_t c : prompt_count[il]) {
                    tot += c;
                }
                for (int32_t e = 0; e < n_expert; ++e) {
                    if (prompt_count[il][e] > 0) {
                        cands.push_back({ (int32_t) il, e, (double) prompt_count[il][e]/tot });
                    }
                }
            } else if (source == 1) { // history: decayed CRF
                for (int32_t e = 0; e < n_expert; ++e) {
                    const int32_t key = g.lru.make_key(il, e);
                    if (g.lru.last_use[key] >= 0) {
                        cands.push_back({ (int32_t) il, e, g.lru.decayed_crf(il, key) });
                    }
                }
            }
        }
        if (source == 2) {
            for (size_t i = 0; i < n_list; ++i) {
                const int32_t il = list[2*i];
                const int32_t e  = list[2*i + 1];
                if (il >= 0 && il < (int32_t) layers.size() && layers[il].ig >= 0 && e >= 0 && e < layers[il].slot_map->ne[1]) {
                    cands.push_back({ il, e, (double) (n_list - i) });
                }
            }
        }
        std::stable_sort(cands.begin(), cands.end(), [](const cand & a, const cand & b) { return a.score > b.score; });

        // pick the uncached candidates within the budgets, then fill them layer by layer like a lookup
        std::vector<std::vector<int32_t>> pick(layers.size());
        std::vector<int32_t> n_pick(groups.size(), 0);
        size_t bytes = 0;
        for (const cand & c : cands) {
            const layer & l = layers[c.il];
            group & g = groups[l.ig];
            if (g.lru.slot_map[c.il] == nullptr || g.lru.slot_map[c.il][c.e] < g.n_slots) {
                continue; // cached
            }
            size_t sz = 0;
            for (const ggml_tensor * w : l.experts) {
                sz += w->nb[2];
            }
            if (bytes + sz > max_bytes || n_pick[l.ig] + 1 > (int32_t) (max_frac*g.n_slots)) {
                continue;
            }
            bytes += sz;
            n_pick[l.ig]++;
            pick[c.il].push_back(c.e);
        }

        for (const device & d : devices) {
            ggml_backend_synchronize(d.backend);
        }
        int64_t n_up = 0;
        auto no_cpu = [](size_t) { return (size_t) 0; };
        for (size_t il = 0; il < layers.size(); ++il) {
            if (pick[il].empty()) {
                continue;
            }
            layer & l = layers[il];
            group & g = groups[l.ig];
            size_t n_hit = 0;
            // zero tokens: the clock does not advance, the experts get one use of CRF
            if (!g.lru.plan((int32_t) il, pick[il].data(), pick[il].size(), 0, 1, 0, no_cpu, fills, cpu, n_hit)) {
                continue;
            }
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const ggml_tensor * w = l.experts[ip];
                const size_t es = w->nb[2];
                for (const auto & f : fills) {
                    ggml_backend_tensor_set(g.banks[ip], (const uint8_t *) w->data + f.expert*es, f.slot*es, es);
                    stats_warm.bytes += es;
                }
            }
            stats_warm.misses += fills.size();
            n_up += (int64_t) fills.size();
        }
        return n_up;
    }

    void log_stats() const {
        auto log = [](const char * name, const stats & st) {
            const size_t n = st.hits + st.misses;
            if (n == 0) {
                return;
            }
            LLAMA_LOG_INFO("llama_moe_cache: %s: hits = %zu, misses = %zu (%zu on the CPU), hit rate = %.2f%%, uploaded = %.2f MiB\n",
                name, st.hits, st.misses, st.cpu, 100.0*st.hits/n, st.bytes/1024.0/1024.0);
        };
        for (const host_pool & hp : pools) {
            const size_t n = hp.hits + hp.misses;
            LLAMA_LOG_INFO("llama_moe_cache: DuckLLM locked pool: hits = %zu, misses = %zu, hit rate = %.2f%%, %d slots\n",
                hp.hits, hp.misses, n ? 100.0*hp.hits/n : 0.0, hp.n_slots);
        }
        if (ram.budget > 0) {
            const size_t n = ram.hits + ram.misses;
            LLAMA_LOG_INFO("llama_moe_cache: DuckLLM RAM tier: hits = %zu, misses = %zu, hit rate = %.2f%%, evictions = %zu, resident = %.0f MiB\n",
                ram.hits, ram.misses, n ? 100.0*ram.hits/n : 0.0, ram.evictions, ram.used/1024.0/1024.0);
        }
        log("ubatch <= 8", stats_small);
        log("ubatch  > 8", stats_large);
        if (stats_pf.misses > 0) {
            size_t used = 0;
            for (const group & g : groups) {
                used += g.lru.n_pf_used;
            }
            LLAMA_LOG_INFO("llama_moe_cache: prefetch: %zu experts uploaded (%.2f MiB), %zu used (%.1f%%)\n",
                stats_pf.misses, stats_pf.bytes/1024.0/1024.0, used, 100.0*used/stats_pf.misses);
        }
        if (stats_warm.misses > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: warm: %zu experts uploaded, %.2f MiB\n", stats_warm.misses, stats_warm.bytes/1024.0/1024.0);
        }
        if (stats_copy.hits > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu experts copied from the cache, %.2f MiB\n", stats_copy.hits, stats_copy.bytes/1024.0/1024.0);
        }
    }
};

llama_moe_cache::llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share) :
    pimpl(new impl(model, no_alloc, backends, bufts, size, cpu_share)) {
}

llama_moe_cache::~llama_moe_cache() = default;

ggml_backend_t llama_moe_cache::backend(int32_t il) const {
    return pimpl->backend(il);
}

ggml_tensor * llama_moe_cache::get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used, bool cpu_part) const {
    return pimpl->get_slot_map(il, n_tokens, n_expert_used, cpu_part);
}

ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * w) const {
    return pimpl->get_experts(w);
}

ggml_tensor * llama_moe_cache::get_host_experts(const ggml_tensor * w) const {
    return pimpl->get_host_experts(w);
}

ggml_tensor * llama_moe_cache::get_cpu_map(int32_t il, int64_t n_tokens) const {
    return pimpl->get_cpu_map(il, n_tokens);
}

bool llama_moe_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    return pimpl->copy(backend, src, dst, graph);
}

int64_t llama_moe_cache::copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
    return pimpl->copy_experts(backend, w, dst, e, last);
}

void llama_moe_cache::set_pred(const ggml_tensor * sel, ggml_tensor * pred) const {
    auto & m = pimpl->pred_of;
    if (m.size() > 65536) {
        m.clear();
    }
    if (pred != nullptr) {
        m[sel] = pred;
    } else {
        m.erase(sel);
    }
}

int32_t llama_moe_cache::prefetch_k() const {
    return pimpl->pf_max;
}

void llama_moe_cache::set_prefetch(int32_t k) {
    pimpl->pf_k = std::clamp(k, 0, pimpl->pf_max);
}

void llama_moe_cache::clear() {
    auto & p = *pimpl;
    for (auto & d : p.devices) {
        if (d.pf_backend) {
            ggml_backend_synchronize(d.pf_backend);
        }
        d.pf_pending = false;
    }
    for (auto & g : p.groups) {
        if (g.n_slots == 0) {
            continue;
        }
        g.lru.init((int32_t) p.layers.size(), (int32_t) g.ref[0]->ne[2], g.n_slots);
        for (int32_t il : g.layers) {
            ggml_tensor * sm = p.layers[il].slot_map;
            if (sm != nullptr && sm->data != nullptr) {
                int32_t * slots = (int32_t *) sm->data;
                std::fill(slots, slots + sm->ne[1], g.lru.empty);
                g.lru.slot_map[il] = slots;
            }
        }
    }
    p.prompt_count.clear();
    p.decoded_since_batch = true;
}

void llama_moe_cache::get_stats(uint64_t out[9], bool reset) {
    auto & p = *pimpl;
    size_t used = 0;
    for (auto & g : p.groups) {
        used += g.lru.n_pf_used;
        if (reset) {
            g.lru.n_pf_used = 0;
        }
    }
    const uint64_t v[9] = { p.stats_small.hits, p.stats_small.misses, p.stats_small.cpu, p.stats_small.bytes,
        p.stats_pf.misses, used, p.stats_pf.bytes, p.stats_warm.misses, p.stats_warm.bytes };
    std::copy(v, v + 9, out);
    if (reset) {
        p.stats_small = {};
        p.stats_pf    = {};
        p.stats_warm  = {};
    }
}

void llama_moe_cache::note_batch(const ggml_tensor * w, const int32_t * ids, size_t n_ids) {
    pimpl->note_batch(w, ids, n_ids);
}

int64_t llama_moe_cache::warm(int32_t source, size_t max_bytes, float max_frac, const int32_t * list, size_t n_list) {
    return pimpl->warm(source, max_bytes, max_frac, list, n_list);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_moe_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    for (const auto & d : pimpl->devices) {
        if (d.buf) {
            res[ggml_backend_buffer_get_type(d.buf.get())] += d.buf_size;
        }
    }
    if (pimpl->buf_host) {
        res[ggml_backend_buffer_get_type(pimpl->buf_host.get())] += pimpl->buf_host_size;
    }
    for (const auto & hp : pimpl->pools) {
        if (hp.buf) {
            res[ggml_backend_buffer_get_type(hp.buf.get())] += ggml_backend_buffer_get_size(hp.buf.get());
        }
    }
    return res;
}
