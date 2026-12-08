// src/core/glm_tp.cu - GLM tensor parallel (MAYA_GLM_TP=N, opt-in): the members, the host all-reduce, the cuts.
//
// The members are Glm5Models on GPUs of one kind.  Each loads EVERY layer with a slice of it: heads [h0, h1) of the
// KDA mixer (q/k/v rows, conv channels, gates, beta, the recurrent state) and of the MLA mixer (q_b rows, k_b/v_b
// heads), the output projections' matching columns, FFN width [f0, f1) of each layer's routed experts, shared expert
// and dense FFN (gate/up rows, down columns), and a copy of the rest (the hyper-connections, the router, the MLA
// latent and the DSA indexer, the norms).  Member 0 drives: a token is queued on every member at once by one thread a
// member, each member's mixer part and FFN part (n_embd floats) go to pinned host memory with a flag, the driver's
// thread adds them IN MEMBER ORDER and releases the sum, which every member reads back into the same buffer - so the
// members' residual copies stay identical bit for bit and every run gives the same tokens.  Member 0 also holds the
// head.  This version: GLM-5.3-Flash GGUF packs, every expert slice in VRAM, the token path only (prompts too).
#include "glm_fast_state.hpp"
#include "glm_residual.hpp"
#include "glm_rows_state.hpp"   // (Maya-P100 TP step 13a: RowSeq, RowsState)
#include "maya/core/glm_model.hpp"
#include "maya/kernels/glm_fast.hpp"

#include "ggml.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <numeric>
#include <sstream>
#include <thread>
#include <vector>

namespace maya::core {

namespace {
constexpr size_t kLine = 16;   // flags 64 bytes apart (unsigned)
inline double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline void cpu_relax() {
#if defined(__x86_64__)
    __builtin_ia32_pause();
#endif
}

// a member's part (n4 float4s) into the host's slot, then its flag = v once every value is out
__global__ void tp_publish_kernel(const float4* __restrict__ src, float4* dst, int n4, unsigned* flag, unsigned v) {
    for (int i = threadIdx.x; i < n4; i += blockDim.x) dst[i] = src[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        *(volatile unsigned*) flag = v;
        __threadfence_system();
    }
}
// once the host's fin flag reaches v (wrapping compare; given up after ~2^37 cycles), the sum into dst
__global__ void tp_pull_kernel(const unsigned* fin, unsigned v, float* __restrict__ dst, const float* src, int n) {
    if (threadIdx.x == 0) {
        const long long t0 = clock64();
        while ((int) (*(const volatile unsigned*) fin - v) < 0)
            if (clock64() - t0 > (1ll << 37)) break;
    }
    __syncthreads();
    const volatile float* s = src;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) dst[i] = s[i];
}
// (Maya-P100 TP step 6a) the prompt path's sum of the members' rows, in member order (the same on every member)
struct TpPfSrc {
    const float* p[8];
};
__global__ void tp_pf_sum_kernel(TpPfSrc src, int n, float* __restrict__ out, size_t n4) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n4; i += (size_t) gridDim.x * blockDim.x) {
        float4 a = ((const float4*) src.p[0])[i];
        for (int k = 1; k < n; ++k) {
            const float4 b = ((const float4*) src.p[k])[i];
            a.x += b.x;
            a.y += b.y;
            a.z += b.z;
            a.w += b.w;
        }
        ((float4*) out)[i] = a;
    }
}
constexpr const char* kPfPeerFailed = "another member failed";
}  // namespace

// The host side of a group: the mapped slots and flags, the members' enqueue threads, the counters.
struct GlmTpGroup {
    int n = 0;
    size_t E = 0, stride = 0, pstride = 0;   // pstride: a member's slot (kWinMax rows of E)
    float* part = nullptr;      // n x stride (mapped, pinned)
    float* sum = nullptr;       // stride
    unsigned* flags = nullptr;  // n x kLine
    unsigned* fin = nullptr;    // kLine
    unsigned seq = 0;
    bool broken = false;
    std::atomic<int> fails{0};
    // the crew: one thread a member, each running job(i) per token
    std::vector<std::thread> th;
    std::mutex mu;
    std::condition_variable cv, done_cv;
    std::function<void(int)> job;
    unsigned gen = 0;
    int left = 0;
    bool quit = false;
    // MAYA_GLM_TP_PROF: per token, the driver's wait for the members' parts and its sums
    bool prof = false;
    double t_tok = 0, t_wait = 0, t_sum = 0, t_last = 0;
    // (Maya-P100 TP step 9a) per member: its imbalance wait (last arrival - its own), times it came last; the spread
    double t_imb[2][8] = {}, t_spread[2] = {};   // (Maya-P100 TP step 9b: [parity of the sync])
    uint64_t n_lastm[2][8] = {};
    uint64_t n_tok = 0, n_ar = 0;
    // (Maya-P100 TP step 6a) the prompt path's all-reduce over the peers.  Per member: its receive blocks (two a
    // source, by parity), one stream and copy events a source ON THE SOURCE (its copy engine pushes), its events
    struct PfPeer {
        float* recv = nullptr;
        cudaStream_t cp[8] = {};
        cudaEvent_t ev_cp[8] = {}, ev_pulled[8] = {};
        cudaEvent_t ev_ready = nullptr, ev_fence = nullptr, ev_sum[2] = {};
    };
    static constexpr int kPfRows = 256;
    std::vector<PfPeer> pf;
    std::vector<int> pf_dev;
    float* pf_buf[8] = {};
    bool pf_ok = false;
    std::atomic<unsigned> bar_n{0}, bar_gen{0};
    // every member's thread here before any goes on (false: a member failed meanwhile)
    bool barrier() {
        const unsigned g0 = bar_gen.load(std::memory_order_acquire);
        if (bar_n.fetch_add(1, std::memory_order_acq_rel) + 1 == (unsigned) n) {
            bar_n.store(0, std::memory_order_relaxed);
            bar_gen.fetch_add(1, std::memory_order_release);
            return true;
        }
        for (long spin = 0; bar_gen.load(std::memory_order_acquire) == g0; ++spin) {
            if (fails.load() > 0) return false;
            if (spin < 4096) cpu_relax();
            else std::this_thread::yield();
        }
        return true;
    }

    bool init(int n_members, size_t n_embd, std::string& err) {
        n = n_members;
        E = n_embd;
        stride = (E + 63) & ~(size_t) 63;
        const unsigned fl = cudaHostAllocMapped | cudaHostAllocPortable;
        pstride = stride * (size_t) Glm5Model::kWinMax;   // (Maya-P100) a window's rows a member
        if (cudaHostAlloc((void**) &part, sizeof(float) * pstride * (size_t) n, fl) != cudaSuccess ||
            cudaHostAlloc((void**) &sum, sizeof(float) * pstride, fl) != cudaSuccess ||
            cudaHostAlloc((void**) &flags, sizeof(unsigned) * kLine * (size_t) n, fl) != cudaSuccess ||
            cudaHostAlloc((void**) &fin, sizeof(unsigned) * kLine, fl) != cudaSuccess) {
            err = "glm tp: the host all-reduce buffers did not allocate";
            return false;
        }
        std::memset(part, 0, sizeof(float) * pstride * (size_t) n);
        std::memset(sum, 0, sizeof(float) * pstride);
        std::memset(flags, 0, sizeof(unsigned) * kLine * (size_t) n);
        std::memset(fin, 0, sizeof(unsigned) * kLine);
        prof = getenv("MAYA_GLM_TP_PROF") != nullptr;
        for (int i = 0; i < n; ++i)
            th.emplace_back([this, i] {
                unsigned seen = 0;
                std::unique_lock<std::mutex> lk(mu);
                for (;;) {
                    cv.wait(lk, [&] { return quit || gen != seen; });
                    if (quit) return;
                    seen = gen;
                    const std::function<void(int)> f = job;
                    lk.unlock();
                    f(i);
                    lk.lock();
                    if (--left == 0) done_cv.notify_all();
                }
            });
        return true;
    }
    void start(const std::function<void(int)>& f) {
        std::lock_guard<std::mutex> lk(mu);
        job = f;
        left = n;
        ++gen;
        cv.notify_all();
    }
    void wait() {
        std::unique_lock<std::mutex> lk(mu);
        done_cv.wait(lk, [&] { return left == 0; });
    }
    // the driver's side of one all-reduce: every member's part (in member order), their sum, fin = v.  false: a member
    // failed or nothing came for a minute - every member's wait is let go (its later kernels then run on garbage, the
    // group is broken and refuses further tokens)
    bool reduce(unsigned v, int rows = 1) {
        const double t0 = prof ? now_s() : 0.0;
        const double give_up = now_s() + 60.0;
        if (prof) {   // (Maya-P100 TP step 9a) every flag at once, each arrival's time noted
            double ta[8] = {};
            int left = n;
            unsigned seen = 0;
            for (long spin = 0; left > 0; ++spin) {
                for (int j = 0; j < n; ++j)
                    if (!((seen >> j) & 1u) && (int) (*(const volatile unsigned*) (flags + (size_t) j * kLine) - v) >= 0) {
                        seen |= 1u << j;
                        ta[j] = now_s();
                        --left;
                    }
                if (left == 0) break;
                cpu_relax();
                if ((spin & 0xfff) == 0xfff && (fails.load() > 0 || now_s() > give_up)) {
                    *(volatile unsigned*) fin = v + 0x40000000u;
                    broken = true;
                    return false;
                }
            }
            double lo = ta[0], hi = ta[0];
            int last = 0;
            for (int j = 1; j < n; ++j) {
                lo = std::min(lo, ta[j]);
                if (ta[j] > hi) hi = ta[j], last = j;
            }
            for (int j = 0; j < n; ++j) t_imb[v & 1u][j] += hi - ta[j];
            t_spread[v & 1u] += hi - lo;
            ++n_lastm[v & 1u][last];
        } else
        for (int j = 0; j < n; ++j) {
            const volatile unsigned* f = flags + (size_t) j * kLine;
            for (long spin = 0; (int) (*f - v) < 0; ++spin) {
                cpu_relax();
                if ((spin & 0xfff) == 0xfff && (fails.load() > 0 || now_s() > give_up)) {
                    *(volatile unsigned*) fin = v + 0x40000000u;
                    broken = true;
                    return false;
                }
            }
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        const double t1 = prof ? now_s() : 0.0;
        const size_t cnt = E * (size_t) rows;   // (Maya-P100) a window's rows: E floats each, back to back
        for (size_t i = 0; i < cnt; ++i) {
            float s = part[i];
            for (int j = 1; j < n; ++j) s += part[(size_t) j * pstride + i];
            sum[i] = s;
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
        *(volatile unsigned*) fin = v;
        if (prof) {
            const double t2 = now_s();
            t_wait += t1 - t0;
            t_sum += t2 - t1;
            ++n_ar;
        }
        return true;
    }
    void destroy() {
        {
            std::lock_guard<std::mutex> lk(mu);
            quit = true;
            cv.notify_all();
        }
        for (auto& t : th) t.join();
        th.clear();
        for (void* p : {(void*) part, (void*) sum, (void*) flags, (void*) fin})
            if (p != nullptr) cudaFreeHost(p);
        part = sum = nullptr;
        flags = fin = nullptr;
    }
};

// ---------------------------------------------------------------- the cuts
Glm5Model::TpCut Glm5Model::tp_cut(const std::string& n) const {
    TpCut c;
    if (!tp_on()) return c;
    if (n == "output.weight") {   // (Maya-P100: output_norm.weight on every member - head_x feeds the NextN block)
        if (!tp_.head) c.mode = 3;
        return c;
    }
    if (n == "output_norm.weight") return c;
    if (n.rfind("blk.", 0) != 0) return c;
    const int il = std::atoi(n.c_str() + 4);
    if (il < 0 || il >= (int) tp_.f0.size()) return c;   // (Maya-P100: the plan covers the NextN layers too)
    const std::string s = n.substr(n.find('.', 4) + 1);
    const int64_t h0 = tp_.h0, h1 = tp_.h1, f0 = tp_.f0[(size_t) il], f1 = tp_.f1[(size_t) il];
    const auto rows = [&](int64_t a, int64_t b) { c.mode = 1, c.a0 = a, c.a1 = b; };
    const auto cols = [&](int64_t a, int64_t b) { c.mode = 2, c.a0 = a, c.a1 = b; };
    if (s == "ffn_gate.weight" || s == "ffn_up.weight" || s == "ffn_gate_shexp.weight" || s == "ffn_up_shexp.weight")
        rows(f0, f1);
    else if (s == "ffn_down.weight" || s == "ffn_down_shexp.weight")
        cols(f0, f1);
    else if (il < g_.n_layers && g_.is_recr(il)) {   // KDA: heads of kda_head_dim channels (Maya-P100 TP step 2j: NextN layers are MLA)
        const int64_t D = g_.kda_head_dim;
        if (s == "attn_q.weight" || s == "attn_k.weight" || s == "attn_v.weight" || s == "ssm_f_b.weight" ||
            s == "ssm_g_b.weight" || s.rfind("ssm_conv1d_", 0) == 0)
            rows(h0 * D, h1 * D);
        else if (s == "ssm_dt.bias")
            cols(h0 * D, h1 * D);
        else if (s == "ssm_beta.weight")
            rows(h0, h1);
        else if (s == "ssm_a")
            cols(h0, h1);
        else if (s == "attn_output.weight")
            cols(h0 * D, h1 * D);
    } else {   // MLA: q_b's heads of qk_nope rows, k_b / v_b one block a head (their last dimension), out's columns
        if (s == "attn_q_b.weight")
            rows(h0 * g_.qk_nope, h1 * g_.qk_nope);
        else if (s == "attn_k_b.weight" || s == "attn_v_b.weight")
            rows(h0, h1);
        else if (s == "attn_output.weight")
            cols(h0 * g_.v_head, h1 * g_.v_head);
    }
    return c;
}

void glmfast::tp_compact(uint8_t* b, const Glm5Model::FastState::Layer& Ly, int n_embd) {
    if (Ly.ff <= 0) return;
    const size_t gu_row = Ly.gu_bytes / (size_t) Ly.ff;
    std::memmove(b, b + (size_t) Ly.f0 * gu_row, Ly.gu_bytes);
    std::memmove(b + Ly.gu_bytes, b + Ly.src_gu + (size_t) Ly.f0 * gu_row, Ly.gu_bytes);
    const size_t o = Ly.f0 > 0 ? gf::row_bytes(Ly.d_type, Ly.f0) : 0;
    for (int r = 0; r < n_embd; ++r)
        std::memmove(b + Ly.down_off + (size_t) r * Ly.d_row, b + 2 * Ly.src_gu + (size_t) r * Ly.src_d_row + o, Ly.d_row);
}

void glmfast::tp_compact_to(uint8_t* dst, const uint8_t* src, const Glm5Model::FastState::Layer& Ly, int n_embd) {
    // (Maya-P100 TP step 5a)
    if (Ly.ff <= 0) return;
    const size_t gu_row = Ly.gu_bytes / (size_t) Ly.ff;
    std::memcpy(dst, src + (size_t) Ly.f0 * gu_row, Ly.gu_bytes);
    std::memcpy(dst + Ly.gu_bytes, src + Ly.src_gu + (size_t) Ly.f0 * gu_row, Ly.gu_bytes);
    const size_t o = Ly.f0 > 0 ? gf::row_bytes(Ly.d_type, Ly.f0) : 0;
    for (int r = 0; r < n_embd; ++r)
        std::memcpy(dst + Ly.down_off + (size_t) r * Ly.d_row, src + 2 * Ly.src_gu + (size_t) r * Ly.src_d_row + o, Ly.d_row);
}

// ---------------------------------------------------------------- the plan
// Heads: equal shares in units an output projection's quant blocks allow (the last members take the odd ones - member 0
// holds the head).  FFN width per layer: equal shares of the down projection's blocks; where they do not divide, the
// short shares go to the members holding the most bytes so far (the head counted), so the experts spread evenly.
bool Glm5Model::tp_plan(const std::string& pack_dir, int n, std::vector<TpSlice>& out, std::string& err) {
    const Glm5Geometry& g = g_;
    if (g.arch == GlmArch::GlmDsa || !g.mhc()) {
        err = "glm tp: tensor parallel covers GLM-5.3-Flash for now (not this architecture)";
        return false;
    }
    if (g.n_shared != 1) {
        err = "glm tp: one shared expert expected, the model has " + std::to_string(g.n_shared);
        return false;
    }
    if (std::ifstream(pack_dir + "/exl3.txt").good()) {
        err = "glm tp: EXL3 packs are not covered yet (GGUF packs only)";
        return false;
    }
    // every tensor's ggml type from the model's shards - the column cuts must fall on its quant blocks (the index's
    // native rows carry a fixed "8 0 32" marker, not the tensor's type: a Q6_K attn_output read as Q8_0 got cut
    // mid-block)
    std::map<std::string, int> qtype;
    {
        Glm5Geometry gtmp;
        std::vector<std::pair<std::string, int>> types;
        if (!glm_pack_geometry_full(pack_dir, gtmp, err, &types)) return false;
        for (const auto& t : types) qtype[t.first] = t.second;
    }
    const auto bw_of = [&](const std::string& name) -> int64_t {
        const auto it = qtype.find(name);
        return it == qtype.end() ? 1 : (int64_t) ggml_blck_size((ggml_type) it->second);
    };
    // the experts' types per layer (native_experts.txt)
    const int NLx = g.n_layers + std::max(0, g.nextn);   // (Maya-P100) the trunk and the NextN layers
    std::vector<int> gu_t((size_t) NLx, -1), d_t((size_t) NLx, -1);
    {
        std::ifstream ne(pack_dir + "/native_experts.txt");
        std::string line;
        while (std::getline(ne, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ss(line);
            int il = -1, gu = -1, dt = -1;
            ss >> il >> gu >> dt;
            if (il >= 0 && il < NLx) gu_t[(size_t) il] = gu, d_t[(size_t) il] = dt;
        }
    }
    // (Maya-P100 TP step 2i) a NextN layer native_experts.txt leaves out (load_mtp reads its experts from the GGUF):
    // its types from the model's tensors
    for (int il = g.n_layers; il < NLx; ++il) {
        if (d_t[(size_t) il] >= 0) continue;
        const std::string P = "blk." + std::to_string(il) + ".";
        const auto gi = qtype.find(P + "ffn_gate_exps.weight"), di = qtype.find(P + "ffn_down_exps.weight");
        if (gi != qtype.end() && di != qtype.end()) gu_t[(size_t) il] = gi->second, d_t[(size_t) il] = di->second;
    }
    // (Maya-P100) the NextN layers join the plan where the pack has their experts (MAYA_GLM_NO_MTP packs: not)
    const int NL = NLx > g.n_layers && d_t[(size_t) g.n_layers] >= 0 ? NLx : g.n_layers;
    // heads
    int64_t uh = 1;
    for (int il = 0; il < NL; ++il) {
        const int64_t hcols = il < g.n_layers && g.is_recr(il) ? g.kda_head_dim : g.v_head;   // (Maya-P100 TP step 2j)
        const int64_t bw = bw_of("blk." + std::to_string(il) + ".attn_output.weight");
        uh = std::lcm(uh, bw / std::gcd(bw, hcols));
    }
    if (g.n_head % uh != 0 || g.n_head / uh < n) {
        err = "glm tp: " + std::to_string(g.n_head) + " heads do not split over " + std::to_string(n) + " GPUs";
        return false;
    }
    out.assign((size_t) n, TpSlice{});
    {
        const int64_t U = g.n_head / uh, base = U / n, extra = U % n;
        int64_t at = 0;
        for (int m = 0; m < n; ++m) {
            const int64_t u = base + (m >= n - extra ? 1 : 0);
            out[(size_t) m].rank = m;
            out[(size_t) m].n = n;
            out[(size_t) m].h0 = (int) (at * uh);
            out[(size_t) m].h1 = (int) ((at + u) * uh);
            out[(size_t) m].head = m == 0;
            out[(size_t) m].f0.assign((size_t) NL, 0);
            out[(size_t) m].f1.assign((size_t) NL, 0);
            at += u;
        }
    }
    // FFN widths, balanced by bytes
    std::vector<double> bytes((size_t) n, 0.0);
    {
        const auto it = qtype.find("output.weight");
        bytes[0] += it == qtype.end() ? 2.0 * g.n_vocab * g.n_embd
                                      : (double) ggml_row_size((ggml_type) it->second, g.n_embd) * g.n_vocab;
    }
    for (int il = 0; il < NL; ++il) {
        const bool moe = il >= g.dense_lead;
        const std::string P = "blk." + std::to_string(il) + ".";
        const int64_t width = moe ? g.n_ff_exp : g.n_ff_dense;
        int64_t uf = moe ? bw_of(P + "ffn_down_shexp.weight") : bw_of(P + "ffn_down.weight");
        double unit_bytes = 0;   // the bytes one unit of width costs over the layer's experts (the planner's weight)
        if (moe) {
            if (d_t[(size_t) il] < 0) {
                err = "glm tp: no native experts for layer " + std::to_string(il);
                return false;
            }
            uf = std::lcm(uf, (int64_t) ggml_blck_size((ggml_type) d_t[(size_t) il]));
            unit_bytes = (double) g.n_expert *
                         ((double) 2 * uf * ggml_row_size((ggml_type) gu_t[(size_t) il], g.n_embd) +
                          (double) g.n_embd * ggml_row_size((ggml_type) d_t[(size_t) il], uf));
        } else {
            unit_bytes = 3.0 * uf * g.n_embd;
        }
        if (width % uf != 0 || width / uf < n) {
            err = "glm tp: layer " + std::to_string(il) + "'s FFN width " + std::to_string(width) +
                  " does not split over " + std::to_string(n) + " GPUs";
            return false;
        }
        const int64_t B = width / uf, base = B / n, extra = B % n;
        std::vector<int> order((size_t) n);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return bytes[(size_t) a] > bytes[(size_t) b]; });
        std::vector<int64_t> units((size_t) n, base);
        for (int k = n - (int) extra; k < n; ++k) units[(size_t) order[(size_t) k]] += 1;
        // (Maya-P100) MAYA_GLM_TP_WEIGHTS=w0,w1,...: each member's share of the width in proportion to its weight (a
        // card on a slower link takes less: its slices are smaller to fetch and more of them fit its VRAM), whole
        // units by the largest remainder, at least one each
        if (const char* wv = getenv("MAYA_GLM_TP_WEIGHTS"); wv != nullptr && wv[0]) {
            std::vector<double> w;
            for (const char* q = wv; *q;) {
                char* e = nullptr;
                const double x = std::strtod(q, &e);
                if (e == q) break;
                w.push_back(x > 0 ? x : 0.0);
                q = *e == 0x2c ? e + 1 : e;
                if (*e == 0) break;
            }
            double ws = 0;
            for (double x : w) ws += x;
            if ((int) w.size() == n && ws > 0 && B >= n) {
                static std::vector<double> carry;   // (Maya-P100) each member's share still owed from earlier layers
                if ((int) carry.size() != n) carry.assign((size_t) n, 0.0);
                std::vector<std::pair<double, int>> rem;
                int64_t left = B;
                for (int m = 0; m < n; ++m) {
                    const double q = (double) B * w[(size_t) m] / ws + carry[(size_t) m];
                    units[(size_t) m] = std::max<int64_t>(1, (int64_t) q);
                    left -= units[(size_t) m];
                    rem.push_back({q - (double) (int64_t) q, m});
                }
                std::sort(rem.rbegin(), rem.rend());
                for (size_t k = 0; left > 0; k = (k + 1) % rem.size(), --left) ++units[(size_t) rem[k].second];
                for (int m = n - 1; left < 0; m = (m + n - 1) % n)   // the floor of 1 overshot: take from the widest
                    if (units[(size_t) m] > 1) ++left, --units[(size_t) m];
                for (int m = 0; m < n; ++m)   // what this layer gave less (or more) than the weight asked, carried on
                    carry[(size_t) m] += (double) B * w[(size_t) m] / ws - (double) units[(size_t) m];
                if (il == g.dense_lead) {
                    std::string u;
                    for (int m = 0; m < n; ++m) u += (m ? "/" : "") + std::to_string(units[(size_t) m]);
                    std::fprintf(stderr, "glm tp: MAYA_GLM_TP_WEIGHTS %s: %lld units of %lld a layer split %s\n", wv,
                                 (long long) B, (long long) uf, u.c_str());
                }
            }
        }
        int64_t at = 0;
        for (int m = 0; m < n; ++m) {
            out[(size_t) m].f0[(size_t) il] = (int) (at * uf);
            out[(size_t) m].f1[(size_t) il] = (int) ((at + units[(size_t) m]) * uf);
            at += units[(size_t) m];
            bytes[(size_t) m] += unit_bytes * (double) units[(size_t) m];
        }
    }
    std::string sh;
    for (int m = 0; m < n; ++m) {
        char b[96];
        std::snprintf(b, sizeof b, "%s%d heads, %.1f GB of experts%s", m ? "; " : "", out[(size_t) m].h1 - out[(size_t) m].h0,
                      bytes[(size_t) m] / 1e9, m == 0 ? " + the head" : "");
        sh += b;
    }
    std::fprintf(stderr, "glm tp: %d members - %s\n", n, sh.c_str());
    return true;
}

// ---------------------------------------------------------------- the load
bool Glm5Model::load_pack_tp(const std::string& pack_dir, int64_t max_ctx, const std::vector<int>& devs,
                             std::string& err) {
    const int n = (int) devs.size();
    if (n < 2 || n > 8) {
        err = "glm tp: 2 to 8 GPUs (MAYA_GLM_TP)";
        return false;
    }
    cudaDeviceProp p0{};
    if (cudaGetDeviceProperties(&p0, devs[0]) != cudaSuccess) {
        err = "glm tp: CUDA" + std::to_string(devs[0]) + " not found";
        return false;
    }
    for (int m = 1; m < n; ++m) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, devs[(size_t) m]) != cudaSuccess || std::strcmp(p.name, p0.name) != 0 ||
            p.major != p0.major || p.minor != p0.minor) {
            err = "glm tp: the members must be GPUs of one kind (CUDA" + std::to_string(devs[0]) + " " + p0.name +
                  ", CUDA" + std::to_string(devs[(size_t) m]) + " " + (p.name[0] ? p.name : "?") + ")";
            return false;
        }
    }
    for (const char* off : {"MAYA_GLM_EXPERT_HELPER", "MAYA_GLM_DFLASH"})
        if (const char* v = getenv(off); v != nullptr && v[0] != '\0') {
            err = std::string("glm tp: ") + off + " is not covered by tensor parallel yet";
            return false;
        }
    // GLM-5.3-Flash's geometry is read by load_pack, after this point: the plan needs it first
    if (!glm_pack_geometry_full(pack_dir, g_, err)) return false;
    std::vector<TpSlice> plan;
    if (!tp_plan(pack_dir, n, plan, err)) return false;
    // (Maya-P100 TP step 14g) MAYA_GLM_TP_PLAN_ONLY=1: print the members' cut (heads, FFN units, expert bytes) and stop
    // before any member loads - a dry check of a TP=N plan, also for more GPUs than this machine has (MAYA_GLM_DEVS
    // may name a device twice for it)
    if (const char* po = getenv("MAYA_GLM_TP_PLAN_ONLY"); po != nullptr && std::atoi(po) != 0) {
        for (int m = 0; m < n; ++m) {
            const TpSlice& s = plan[(size_t) m];
            int64_t ffn = 0;
            for (size_t il = 0; il < s.f0.size(); ++il) ffn += s.f1[il] - s.f0[il];
            std::fprintf(stderr, "glm tp plan: member %d of %d - heads [%d,%d), FFN width %lld over %zu layers%s\n", m,
                         n, s.h0, s.h1, (long long) ffn, s.f0.size(), s.head ? ", the output head" : "");
        }
        err = "glm tp: MAYA_GLM_TP_PLAN_ONLY - the plan above, nothing loaded";
        return false;
    }
    auto* G = new GlmTpGroup();
    if (!G->init(n, (size_t) g_.n_embd, err)) {
        G->destroy();
        delete G;
        return false;
    }
    tpg_ = G;
    const double t0 = now_s();
    for (int m = 0; m < n; ++m) {
        Glm5Model* M = this;
        if (m > 0) {
            tp_peers_.emplace_back(new Glm5Model());
            M = tp_peers_.back().get();
            M->profile_path_ = profile_path_;
        }
        M->tp_ = plan[(size_t) m];
        M->tpg_ = G;
        std::string e;
        if (!M->load_pack(pack_dir, max_ctx, e, devs[(size_t) m], 0, 0)) {
            err = "glm tp: member " + std::to_string(m) + " (CUDA" + std::to_string(devs[(size_t) m]) + "): " + e;
            return false;
        }
        if (M->fast_ == nullptr) {
            err = "glm tp: the fast path is needed (unset MAYA_GLM_SLOW)";
            return false;
        }
    }
    if (!tp_warm_all(err)) return false;   // (Maya-P100 TP step 5a)
    // (Maya-P100 TP step 13a) the state walks' chain: member 0 -> 1 -> ... -> n - 1
    for (int m = 0; m + 1 < n; ++m) (m == 0 ? this : tp_peers_[(size_t) m - 1].get())->tp_next_ = tp_peers_[(size_t) m].get();
    std::fprintf(stderr, "glm tp: %d members loaded in %.0f s (CUDA%d", n, now_s() - t0, devs[0]);
    for (int m = 1; m < n; ++m) std::fprintf(stderr, ", CUDA%d", devs[(size_t) m]);
    std::fprintf(stderr, ") - host all-reduce, the token path for prompts, no drafting yet\n");
    return true;
}

// ---------------------------------------------------------------- several conversations (Maya-P100 TP step 13a)
// MAYA_GLM_TP_ROWS=0: the row path stays refused under TP.  Ready when this is member 0 and every member holds row
// state and the same number of sequences.
bool Glm5Model::tp_rows_ready() const {
    static const bool on = [] {
        const char* v = getenv("MAYA_GLM_TP_ROWS");
        return v == nullptr || std::atoi(v) != 0;
    }();
    if (!on || !tp_.head || tpg_ == nullptr || tp_peers_.empty() || seq_.empty()) return false;
    for (const auto& m : tp_peers_)
        if (m->rows_ == nullptr || m->fast_ == nullptr || m->seq_.size() != seq_.size()) return false;
    return true;
}

// The batched step of several conversations under TP: every member binds the rows' sequences (each holds its own
// share of every sequence), embeds the rows, runs its rows pass - its heads, its FFN slices, its CPU lane - with the
// two sums of each layer over the n rows on the host reduce, and member 0 the head and the picks.  The sums come back
// the same on every member (the host adds the parts in member order), so the routes do too.
bool Glm5Model::multi_rows_tp(const int* seqs, const int32_t* tokens, const maya::kernels::SamplerParams* sps, int n,
                              int* tokens_out, std::string& err) {
    GlmTpGroup* G = tpg_;
    if (G == nullptr || G->broken) {
        err = "glm tp: the group failed earlier - restart the engine";
        return false;
    }
    if (n < 1 || n > rows_max() || n > (int) kWinMax) {
        err = "glm tp rows: 1.." + std::to_string(std::min(rows_max(), (int) kWinMax)) + " rows";
        return false;
    }
    std::vector<Glm5Model*> M{this};
    for (auto& m : tp_peers_) M.push_back(m.get());
    const int nm = (int) M.size();
    // (Maya-P100 TP step 14a) MAYA_GLM_TP_ROWS_PROF=<skip>: the batched steps' GPU marks per member, by row count,
    // after the first <skip> steps (printed at the engine's end, "glm rows prof")
    static const int rprof = [] {
        const char* v = getenv("MAYA_GLM_TP_ROWS_PROF");
        return v != nullptr ? 1 + std::max(0, std::atoi(v)) : 0;
    }();
    const double t_step0 = rprof > 0 ? now_s() : 0.0;
    struct ProfOff {
        std::vector<std::pair<FastState*, bool>> was;
        ~ProfOff() {
            for (auto& w : was) w.first->prof_on = w.second;
        }
    } prof_off;
    for (Glm5Model* m : M) {
        cudaSetDevice(m->dev_);
        if (m->seq_[0].hop_h == nullptr && !m->seq_pipe_ready(err)) return false;   // (each sequence's pinned row)
        if (!m->fast_boundary(err)) return false;
        prof_off.was.push_back({m->fast_, m->fast_->prof_on});
        m->fast_->prof_on = rprof > 0;
        if (rprof > 0) {
            m->fast_->pn = 0;
            m->fast_->pskip = (uint64_t) (rprof - 1);
        }
    }
    std::vector<std::vector<RowSeq>> rw((size_t) nm, std::vector<RowSeq>((size_t) gf::kMaxMvNt));
    for (int i = 0; i < nm; ++i)
        if (!M[(size_t) i]->rows_bind(seqs, n, rw[(size_t) i].data(), err)) return false;
    for (int i = 1; i < nm; ++i)
        for (int r = 0; r < n; ++r)
            if (rw[(size_t) i][(size_t) r].p != rw[0][(size_t) r].p) {
                err = "glm tp rows: sequence " + std::to_string(seqs[r]) + " is at position " +
                      std::to_string(rw[(size_t) i][(size_t) r].p) + " on member " + std::to_string(i) + ", " +
                      std::to_string(rw[0][(size_t) r].p) + " on member 0";
                return false;
            }
    std::vector<std::string> errs((size_t) nm);
    G->fails.store(0);
    G->start([&](int i) {
        Glm5Model* m = M[(size_t) i];
        cudaSetDevice(m->dev_);
        RowSeq* r = rw[(size_t) i].data();
        if (m->fast_->prof_on) m->fast_->mark("r_start");
        bool ok = m->rows_embed(r, tokens, n, errs[(size_t) i]) && m->rows_layers(r, n, errs[(size_t) i]);
        if (ok && m->tp_.head) {
            ok = m->rows_head(r, sps, n, errs[(size_t) i]);
            if (ok && m->fast_->prof_on) m->fast_->mark("r_head");
            if (ok) {
                cudaMemcpyAsync(m->rows_->tok_h, m->rows_->tok, (size_t) n * sizeof(int), cudaMemcpyDeviceToHost,
                                m->fast_->cs);
                cudaEventRecord(m->rows_->ev_done, m->fast_->cs);
            }
        }
        if (!ok) G->fails.fetch_add(1);
    });
    bool ok = true;
    const int n_ar = 2 * (l1_ - l0_);
    for (int k = 0; k < n_ar && ok; ++k) ok = G->reduce(++G->seq, n);
    G->wait();
    for (int i = 0; i < nm; ++i)
        if (!errs[(size_t) i].empty()) {
            err = "glm tp rows: member " + std::to_string(i) + ": " + errs[(size_t) i];
            G->broken = true;
            return false;
        }
    if (!ok) {
        err = "glm tp rows: a member's part did not come within a minute";
        return false;
    }
    cudaSetDevice(dev_);
    if (!glmfast::wait_event(rows_->ev_done, "glm tp rows step", err)) return false;
    for (Glm5Model* m : M) {
        cudaSetDevice(m->dev_);
        cudaStreamSynchronize(m->fast_->cs);
        if (!m->fast_->route_ok(err)) return false;
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("glm tp rows: CUDA") + std::to_string(m->dev_) + ": " + cudaGetErrorString(e);
            return false;
        }
    }
    cudaSetDevice(dev_);
    if (gf::launch_errors() > 0) {
        err = "glm tp rows: " + std::to_string(gf::launch_errors()) + " kernel launch(es) failed (see stderr)";
        return false;
    }
    for (int r = 0; r < n; ++r) tokens_out[r] = rows_->tok_h[r];
    if (rprof > 0) {   // (Maya-P100 TP step 14a)
        const double wall = now_s() - t_step0;
        for (Glm5Model* m : M) {
            const int nr = std::min(n, 16);
            if (m->fast_->pseen >= m->fast_->pskip) m->fast_->pwall_r[nr] += wall;
            m->fast_->collect_rows(nr);
        }
        static uint64_t n_steps = 0;   // a dump every 512 steps (an engine stopped by a signal prints nothing at its end)
        if ((++n_steps & 511u) == 0)
            for (Glm5Model* m : M) m->fast_->print_rows(m->dev_);
    }
    for (Glm5Model* m : M)
        for (int r = 0; r < n; ++r) {
            if (seqs[r] == m->cur_seq_) {
                ++m->pos_;
                m->last_tok_ = tokens_out[r];
            } else {
                SeqCtx& c = m->seq_[(size_t) seqs[r]];
                ++c.pos;
                c.last_tok = tokens_out[r];
            }
        }
    return true;
}

void Glm5Model::tp_destroy() {
    if (tpg_ == nullptr) return;
    if (tp_.rank == 0 && tp_.n > 1) {
        tpg_->destroy();
        tp_peers_.clear();
        delete tpg_;
    }
    tpg_ = nullptr;
}

// ---------------------------------------------------------------- a token
void Glm5Model::tp_all_reduce(float* buf, cudaStream_t s) { tp_all_reduce_rows(buf, 1, s); }

void Glm5Model::tp_all_reduce_rows(float* buf, int rows, cudaStream_t s) {
    GlmTpGroup* G = tpg_;
    const unsigned v = ++tp_seq_;
    const int n = (int) G->E * rows;
    tp_publish_kernel<<<1, 1024, 0, s>>>((const float4*) buf, (float4*) (G->part + (size_t) tp_.rank * G->pstride), n / 4,
                                         G->flags + (size_t) tp_.rank * kLine, v);
    tp_pull_kernel<<<rows > 1 ? 16 : 4, 256, 0, s>>>(G->fin, v, buf, G->sum, n);
}

bool Glm5Model::fast_token_tp(int32_t token, std::string& err) {
    GlmTpGroup* G = tpg_;
    if (G == nullptr || G->broken) {
        err = "glm tp: the group failed earlier - restart the engine";
        return false;
    }
    const Glm5Geometry& g = g_;
    const int64_t p = pos_++;
    std::vector<Glm5Model*> M{this};
    for (auto& m : tp_peers_) M.push_back(m.get());
    const int n = (int) M.size();
    for (Glm5Model* m : M) {
        cudaSetDevice(m->dev_);
        if (!m->fast_boundary(err)) return false;
    }
    cudaSetDevice(dev_);
    // the embedding row (host-dequantized, as one GPU does) -> every member's pinned row
    const ggml_type_traits* tt = ggml_get_type_traits((ggml_type) pack_emb_type_);
    if (tt == nullptr || tt->to_float == nullptr || pack_emb_src_ == nullptr) {
        err = "glm fast: no embedding dequantizer";
        return false;
    }
    tt->to_float(pack_emb_src_ + (size_t) token * ggml_row_size((ggml_type) pack_emb_type_, g.n_embd), fast_->emb_h,
                 g.n_embd);
    if (const float* img = image_row(p)) std::memcpy(fast_->emb_h, img, (size_t) g.n_embd * sizeof(float));
    for (int m = 1; m < n; ++m) {
        std::memcpy(M[(size_t) m]->fast_->emb_h, fast_->emb_h, (size_t) g.n_embd * sizeof(float));
        M[(size_t) m]->pos_ = p;
    }
    if (mtp_dec_) {   // (Maya-P100) the NextN cache's entry p - 1 (h_{p-1}, this token) on every member, as the token path keeps it
        // (Maya-P100 TP step 2e) the head decides (its mtp_dec_ / mtp_hx_pos_); every member writes the entry from its
        // own head_x - mtp_fill_prev alone returned at once on the peers (no mtp_dec_ there)
        const bool fill = p >= 1 && mtp_hx_pos_ == p - 1;
        for (Glm5Model* m : M)
            if (m->mtp_il_ >= 0) {
                cudaSetDevice(m->dev_);
                if (m == this) {
                    if (!m->mtp_fill_prev(token, p, err)) return false;
                } else if (fill && m->fast_->mtpc.cap >= 1) {
                    if (!m->mtp_cache_rows(p - 1, 1, m->fast_->head_x, &token, err)) return false;
                }
            }
        cudaSetDevice(dev_);
        mtp_hx_pos_ = -1;
    }
    const double t0 = G->prof ? now_s() : 0.0;
    std::vector<std::string> errs((size_t) n);
    G->fails.store(0);
    G->start([&](int i) {
        Glm5Model* m = M[(size_t) i];
        FastState* F = m->fast_;
        cudaSetDevice(m->dev_);
        cudaMemcpyAsync(F->emb, F->emb_h, (size_t) g.n_embd * sizeof(float), cudaMemcpyHostToDevice, F->cs);
        glmres::res_embed(m->g_, F->emb, m->state_, F->cs);
        bool ok = m->fast_layers(p, false, errs[(size_t) i]);
        // (Maya-P100 TP step 2d) the NextN carrier of p on every member, after its head_x (res_head below), on its stream
        struct CarryNote {
            Glm5Model* m; FastState* F; int64_t p; const bool* ok;
            ~CarryNote() { if (*ok && m->mtp_il_ >= 0) m->mtp_carry_note(p, F->head_x, F->cs); }
        } carry_note{m, F, p, &ok};
        if (ok && !m->tp_.head && m->mtp_il_ >= 0)   // (Maya-P100) head_x on every member: the NextN block's input
            glmres::res_head(m->g_, m->state_, m->w_.at("output_norm.weight"), F->head_x, F->head_xq, F->cs);
        if (ok && m->tp_.head) {
            glmres::res_head(m->g_, m->state_, m->w_.at("output_norm.weight"), F->head_x, F->head_xq, F->cs);
            const WSlot& ow = m->ws_map_.at("output.weight");
            gf::MvJob o = {ow.q, F->head_xq, F->head_x, m->sc_ + m->sc_logits, nullptr, 1.0f, ow.type, g.n_embd,
                           g.n_vocab};
            if (ow.type == 0) o.w = ow.f32;
            if (!gf::mv(&o, 1, F->cs)) {
                errs[(size_t) i] = "glm fast: output head (type " + std::to_string(ow.type) + ")";
                ok = false;
            } else {
                gf::argmax(m->sc_ + m->sc_logits, g.n_vocab, F->tok, F->cs);
                cudaMemcpyAsync(F->tok_h, F->tok, sizeof(int), cudaMemcpyDeviceToHost, F->cs);
                cudaEventRecord(F->ev_done, F->cs);
            }
        }
        if (!ok) G->fails.fetch_add(1);
    });
    // the all-reduces, in the order every member makes them: the mixer's and the FFN's of each layer
    bool ok = true;
    const int n_ar = 2 * (l1_ - l0_);
    for (int k = 0; k < n_ar && ok; ++k) ok = G->reduce(++G->seq);
    G->wait();
    for (int i = 0; i < n; ++i)
        if (!errs[(size_t) i].empty()) {
            err = "glm tp: member " + std::to_string(i) + ": " + errs[(size_t) i];
            G->broken = true;
            return false;
        }
    if (!ok) {
        err = "glm tp: a member's part did not come within a minute";
        return false;
    }
    FastState* FT = fast_;
    cudaSetDevice(dev_);
    cudaError_t done;
    while ((done = cudaEventQuery(FT->ev_done)) == cudaErrorNotReady) std::this_thread::yield();
    if (!glmfast::cuda_ok(done, "glm tp token completion", err)) return false;
    {   // (Maya-P100 TP step 10a) MAYA_GLM_JOINT_STAT: every member's own VRAM hits and the joint ones (all members)
        static const bool js = getenv("MAYA_GLM_JOINT_STAT") != nullptr;
        static uint64_t own[8] = {}, joint = 0, tot = 0, toks = 0, any1 = 0;
        bool have = js && n <= 8;
        for (int i = 0; have && i < n; ++i) have = M[(size_t) i]->fast_->jm_h != nullptr;
        if (have) {
            for (int il = l0_; il < l1_ && il < 256; ++il) {
                unsigned int v[8], orm = 0u;
                bool all = true;
                for (int i = 0; i < n; ++i) {
                    v[i] = ((volatile unsigned int*) M[(size_t) i]->fast_->jm_h)[il];
                    all = all && (v[i] & 0x100u) != 0u;
                }
                if (!all) continue;
                unsigned int andm = 0xFFu;
                for (int i = 0; i < n; ++i) {
                    own[i] += 8u - (unsigned) __builtin_popcount(v[i] & 0xFFu);
                    orm |= v[i] & 0xFFu;
                    andm &= v[i] & 0xFFu;
                    ((volatile unsigned int*) M[(size_t) i]->fast_->jm_h)[il] = 0u;
                }
                joint += 8u - (unsigned) __builtin_popcount(orm);
                any1 += 8u - (unsigned) __builtin_popcount(andm);
                tot += 8u;
            }
            if (++toks % 256 == 0 && tot > 0) {
                std::string o;
                for (int i = 0; i < n; ++i) {
                    char b[32];
                    std::snprintf(b, sizeof b, "%s%.1f", i ? " / " : "", 100.0 * (double) own[i] / (double) tot);
                    o += b;
                }
                std::fprintf(stderr, "glm tp joint: %llu tokens - VRAM hits a member %s%%, on every member %.1f%%, on "
                                     "any member %.1f%% (%llu routed entries)\n", (unsigned long long) toks, o.c_str(),
                             100.0 * (double) joint / (double) tot, 100.0 * (double) any1 / (double) tot,
                             (unsigned long long) tot);
            }
        }
    }
    for (Glm5Model* m : M) {
        cudaSetDevice(m->dev_);
        if (!m->fast_->route_ok(err)) return false;
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("glm tp: CUDA") + std::to_string(m->dev_) + ": " + cudaGetErrorString(e);
            return false;
        }
    }
    for (Glm5Model* m : M)   // (Maya-P100) MAYA_GLM_PROF under TP: each member's marks of this token, summed
        if (m->fast_->prof_on) {
            cudaSetDevice(m->dev_);
            cudaStreamSynchronize(m->fast_->cs);
            m->fast_->collect();
        }
    cudaSetDevice(dev_);
    if (gf::launch_errors() > 0) {
        err = "glm fast: " + std::to_string(gf::launch_errors()) + " kernel launch(es) failed (see stderr)";
        return false;
    }
    for (int m = 1; m < n; ++m) M[(size_t) m]->pos_ = pos_;
    last_tok_ = FT->tok_h[0];
    if (mtp_dec_) mtp_hx_pos_ = p;   // (Maya-P100) head_x: the trunk's hidden state of p (the MTP decode drafts from it)
    if (G->prof) {
        G->t_tok += now_s() - t0;
        if (++G->n_tok % 64 == 0) {
            std::fprintf(stderr, "glm tp: %llu tokens - %.2f ms a token, %.1f us waited a sync, %.1f us a sum "
                                 "(%d syncs a token)\n", (unsigned long long) G->n_tok, G->t_tok / 64 * 1e3,
                         G->t_wait / std::max<uint64_t>(1, G->n_ar) * 1e6, G->t_sum / std::max<uint64_t>(1, G->n_ar) * 1e6,
                         n_ar);
            for (int par = 0; par < 2; ++par) {   // (Maya-P100 TP step 9a/9b) the members' arrivals, by kind
                std::string imb, lastm;
                char b[64];
                for (int j = 0; j < G->n; ++j) {
                    std::snprintf(b, sizeof b, " %.2f", G->t_imb[par][j] / 64 * 1e3);
                    imb += b;
                    std::snprintf(b, sizeof b, " %llu", (unsigned long long) G->n_lastm[par][j]);
                    lastm += b;
                    G->t_imb[par][j] = 0;
                    G->n_lastm[par][j] = 0;
                }
                std::fprintf(stderr, "glm tp sync (parity %d): spread %.1f us a sync | imbalance wait ms a token by "
                                     "member:%s | last to arrive (syncs):%s\n", par,
                             G->t_spread[par] / std::max<uint64_t>(1, G->n_ar / 2) * 1e6, imb.c_str(), lastm.c_str());
                G->t_spread[par] = 0;
            }
            G->t_tok = G->t_wait = G->t_sum = 0;
            G->n_ar = 0;
        }
    }
    return true;
}

// ---------------------------------------------------------------- a draft step (Maya-P100)
// fast_mtp under TP: every member's slice of the NextN block at once, its mixer and FFN parts summed on the host (two
// all-reduces), the draft head on member 0. The draft token reaches the members as next_tok (no chained steps).
bool Glm5Model::fast_mtp_tp(int64_t p, int32_t next_tok, std::string& err, int step, bool sub, bool read_back,
                            const float* emb_staged, bool head) {
    GlmTpGroup* G = tpg_;
    if (G == nullptr || G->broken) {
        err = "glm tp: the group failed earlier - restart the engine";
        return false;
    }
    if (next_tok < 0) {
        err = "glm tp: a chained draft step is not covered under tensor parallel";
        return false;
    }
    std::vector<Glm5Model*> M{this};
    for (auto& m : tp_peers_) M.push_back(m.get());
    const int n = (int) M.size();
    std::vector<std::string> errs((size_t) n);
    G->fails.store(0);
    G->start([&](int i) {
        Glm5Model* m = M[(size_t) i];
        cudaSetDevice(m->dev_);
        m->tp_in_mtp_ = true;
        const bool ok = m->fast_mtp(p, next_tok, errs[(size_t) i], step, sub, i == 0 && read_back,
                                    i == 0 ? emb_staged : nullptr, i == 0 && head);
        m->tp_in_mtp_ = false;
        if (!ok) G->fails.fetch_add(1);
    });
    bool ok = true;
    for (int k = 0; k < 2 && ok; ++k) ok = G->reduce(++G->seq);
    G->wait();
    for (int i = 0; i < n; ++i)
        if (!errs[(size_t) i].empty()) {
            err = "glm tp draft: member " + std::to_string(i) + ": " + errs[(size_t) i];
            G->broken = true;
            return false;
        }
    if (!ok) {
        err = "glm tp draft: a member's part did not come within a minute";
        return false;
    }
    cudaSetDevice(dev_);
    return true;
}

// ---------------------------------------------------------------- a verify window (Maya-P100)
// window() under TP: the setup of every member, the rows embedded once, every member's window pass at once with the
// members' parts summed over the T rows (2 a layer, as the token path's), the head and picks on member 0 (the head).
bool Glm5Model::window_tp(const int32_t* tokens, int T, int32_t* out, std::string& err,
                          const maya::kernels::SamplerParams* sp) {
    GlmTpGroup* G = tpg_;
    if (G == nullptr || G->broken) {
        err = "glm tp: the group failed earlier - restart the engine";
        return false;
    }
    const Glm5Geometry& g = g_;
    const int E = g.n_embd;
    const size_t hcE = (size_t) g.hc * E;
    const int64_t p0 = pos_;
    if (p0 + T > max_ctx_) {
        err = "glm window: past the context";
        return false;
    }
    std::vector<Glm5Model*> M{this};
    for (auto& m : tp_peers_) M.push_back(m.get());
    const int n = (int) M.size();
    // (Maya-P100 TP step 2f) MAYA_GLM_WIN_PROF: the host phases (setup | layers + reduces | head + picks | after)
    static const bool hprof = getenv("MAYA_GLM_WIN_PROF") != nullptr;
    auto h0 = std::chrono::steady_clock::now();
    const auto hlap = [&](double& acc) {
        if (!hprof) return;
        const auto t = std::chrono::steady_clock::now();
        acc += std::chrono::duration<double, std::milli>(t - h0).count();
        h0 = t;
    };
    for (Glm5Model* m : M) {
        cudaSetDevice(m->dev_);
        cudaStreamSynchronize(m->fast_->cs);
        if (!m->win_alloc(kWinMax, err)) return false;
        if (!m->fast_boundary(err)) return false;
        if (T > 1 && !m->spec_kda_copy(false)) {
            err = "glm window: the recurrent-state backup did not allocate (CUDA" + std::to_string(m->dev_) + ")";
            return false;
        }
        auto& Wm = m->fast_->win;
        Wm.p0 = p0;
        Wm.T = T;
        Wm.piped = false;
        Wm.per_token = false;
        Wm.stagger_now = false;
        if (Wm.scr != nullptr) {
            cudaMemsetAsync(Wm.scr, 0, 4 * sizeof(unsigned int), m->fast_->cs);
            if (Wm.scr_h != nullptr) {
                Wm.scr_h[8] = 0xF0u | (0x0Fu << 8);
                Wm.scr_h[9] = 0x0Fu | (0xF0u << 8);
                cudaMemcpyAsync(Wm.scr + 8, Wm.scr_h + 8, 2 * sizeof(unsigned int), cudaMemcpyHostToDevice, m->fast_->cs);
            }
        }
    }
    // the embedded rows, host-dequantized once, into every member's pinned rows
    {
        auto& W = fast_->win;
        const ggml_type_traits* tt = ggml_get_type_traits((ggml_type) pack_emb_type_);
        if (tt == nullptr || tt->to_float == nullptr || pack_emb_src_ == nullptr) {
            err = "glm window: no embedding dequantizer";
            return false;
        }
        for (int t = 0; t < T; ++t) {
            float* row = W.emb_h + (size_t) t * E;
            tt->to_float(pack_emb_src_ + (size_t) tokens[t] * ggml_row_size((ggml_type) pack_emb_type_, E), row, E);
            if (const float* img = image_row(p0 + t)) std::memcpy(row, img, (size_t) E * sizeof(float));
        }
        for (int i = 1; i < n; ++i) std::memcpy(M[(size_t) i]->fast_->win.emb_h, W.emb_h, (size_t) T * E * sizeof(float));
    }
    FastState* FT = fast_;
    auto& WT = FT->win;
    for (int attempt = 0;; ++attempt) {
        std::vector<std::string> errs((size_t) n);
        G->fails.store(0);
        G->start([&](int i) {
            Glm5Model* m = M[(size_t) i];
            FastState* F = m->fast_;
            auto& W = F->win;
            cudaSetDevice(m->dev_);
            cudaMemcpyAsync(W.emb, W.emb_h, (size_t) T * E * sizeof(float), cudaMemcpyHostToDevice, F->cs);
            for (int t = 0; t < T; ++t) gf::embed_streams(W.emb + (size_t) t * E, W.R[0] + (size_t) t * hcE, E, F->cs);
            if (!m->fast_window_layers(p0, T, errs[(size_t) i])) {
                G->fails.fetch_add(1);
                return;
            }
            if (i > 0 && m->mtp_il_ >= 0)   // (the NextN cache rows of every member read their own head_x rows)
                for (int t = 0; t < T; ++t)
                    gf::head_prep(W.R[W.out] + (size_t) t * hcE, m->w_.at("output_norm.weight"), g.norm_eps, E,
                                  W.head_x + (size_t) t * E, (uint8_t*) W.head_xq + (size_t) t * W.xq_s, F->cs);
        });
        hlap(fast_->win.h_setup);
        bool ok = true;
        const int n_ar = 2 * (l1_ - l0_);
        for (int k = 0; k < n_ar && ok; ++k) ok = G->reduce(++G->seq, T);
        G->wait();
        hlap(fast_->win.h_enqueue);
        for (int i = 0; i < n; ++i)
            if (!errs[(size_t) i].empty()) {
                err = "glm tp window: member " + std::to_string(i) + ": " + errs[(size_t) i];
                G->broken = true;
                return false;
            }
        if (!ok) {
            err = "glm tp window: a member's part did not come within a minute";
            return false;
        }
        // the head on member 0: every row's final hidden state, the output GEMV once for all, each pick
        cudaSetDevice(dev_);
        for (int t = 0; t < T; ++t)
            gf::head_prep(WT.R[WT.out] + (size_t) t * hcE, w_.at("output_norm.weight"), g.norm_eps, E,
                          WT.head_x + (size_t) t * E, (uint8_t*) WT.head_xq + (size_t) t * WT.xq_s, FT->cs);
        const WSlot& ow = ws_map_.at("output.weight");
        gf::MvJob o = {ow.q, WT.head_xq, WT.head_x, WT.logits, nullptr, 1.0f, ow.type, E, g.n_vocab};
        if (ow.type == 0) o.w = ow.f32;
        o.ncol = T;
        o.xq_cstride = (int64_t) WT.xq_s;
        o.xf_cstride = E;
        o.y_cstride = g.n_vocab;
        if (!gf::mv(&o, 1, FT->cs)) {
            err = "glm window: output head (type " + std::to_string(ow.type) + ")";
            return false;
        }
        if (sp != nullptr && (!sp->greedy || sp->penalty_last_n > 0)) {
            pick_tokens(WT.logits, T, *sp, tokens, 0, WT.tok, FT->cs);
        } else {
            for (int t = 0; t < T; ++t) gf::argmax(WT.logits + (size_t) t * g.n_vocab, g.n_vocab, WT.tok + t, FT->cs);
        }
        cudaMemcpyAsync(WT.tok_h, WT.tok, (size_t) T * sizeof(int), cudaMemcpyDeviceToHost, FT->cs);
        bool clash = false;
        for (Glm5Model* m : M) {
            cudaSetDevice(m->dev_);
            auto& Wm = m->fast_->win;
            if (Wm.scr != nullptr && Wm.scr_h != nullptr)
                cudaMemcpyAsync(Wm.scr_h, Wm.scr + 1, 3 * sizeof(unsigned int), cudaMemcpyDeviceToHost, m->fast_->cs);
            cudaStreamSynchronize(m->fast_->cs);
            if (Wm.scr_h != nullptr && ((Wm.scr_h[0] | Wm.scr_h[2]) & 0x80000000u) != 0u) clash = true;
        }
        if (clash && attempt == 0) {   // a window's tokens took more scratch slots than a layer has: token by token
            for (Glm5Model* m : M) {
                cudaSetDevice(m->dev_);
                m->spec_kda_copy(true);
                m->fast_->win.per_token = true;
                if (m->fast_->win.scr != nullptr) cudaMemsetAsync(m->fast_->win.scr, 0, 4 * sizeof(unsigned int), m->fast_->cs);
                m->fast_->win.ev_n = 0;
            }
            cudaSetDevice(dev_);
            continue;
        }
        break;
    }
    cudaSetDevice(dev_);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("glm tp window: ") + cudaGetErrorString(e);
        return false;
    }
    if (gf::launch_errors() > 0) {
        err = "glm window: " + std::to_string(gf::launch_errors()) + " kernel launch(es) failed (see stderr)";
        return false;
    }
    hlap(fast_->win.h_wait);
    for (int t = 0; t < T; ++t) out[t] = WT.tok_h[t];
    for (Glm5Model* m : M) {
        m->pos_ = p0 + T;
        auto& Wm = m->fast_->win;
        if (hprof && Wm.ev_n > 0) {   // (Maya-P100 TP step 2f) the member's marks (its stream synced above)
            for (size_t i = 1; i < Wm.ev_n; ++i) {
                float a = 0.0f;
                if (cudaEventElapsedTime(&a, Wm.ev[i - 1], Wm.ev[i]) == cudaSuccess) Wm.ev_ms[Wm.ev_name[i]] += a;
            }
            ++Wm.n_prof;
        }
        Wm.ev_n = 0;
    }
    hlap(fast_->win.h_after);
    if (hprof) ++fast_->win.h_n;
    last_tok_ = out[T - 1];
    return true;
}

// ---------------------------------------------------------------- the prompt path (Maya-P100 TP step 6a)
bool Glm5Model::tp_pf_setup(std::string& err) {
    GlmTpGroup* G = tpg_;
    if (G == nullptr) {
        err = "no group";
        return false;
    }
    if (G->pf_ok) return true;
    std::vector<Glm5Model*> M{this};
    for (auto& m : tp_peers_) M.push_back(m.get());
    const int n = (int) M.size();
    if (n > 8) {
        err = "more than 8 members";
        return false;
    }
    G->pf.assign((size_t) n, GlmTpGroup::PfPeer{});
    G->pf_dev.assign((size_t) n, 0);
    for (int i = 0; i < n; ++i) G->pf_dev[(size_t) i] = M[(size_t) i]->dev_;
    for (int i = 0; i < n; ++i) {   // peer access both ways (the copies run without it, through the host, slower)
        cudaSetDevice(G->pf_dev[(size_t) i]);
        for (int k = 0; k < n; ++k) {
            if (k == i) continue;
            int ok = 0;
            cudaDeviceCanAccessPeer(&ok, G->pf_dev[(size_t) i], G->pf_dev[(size_t) k]);
            if (ok) {
                const cudaError_t e = cudaDeviceEnablePeerAccess(G->pf_dev[(size_t) k], 0);
                if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled)
                    std::fprintf(stderr, "glm tp: peer access CUDA%d -> CUDA%d: %s\n", G->pf_dev[(size_t) i],
                                 G->pf_dev[(size_t) k], cudaGetErrorString(e));
            }
            cudaGetLastError();
        }
    }
    const size_t blk = (size_t) GlmTpGroup::kPfRows * G->E;
    const unsigned fl = cudaEventDisableTiming;
    for (int j = 0; j < n; ++j) {
        auto& P = G->pf[(size_t) j];
        cudaSetDevice(G->pf_dev[(size_t) j]);
        if (cudaMalloc((void**) &P.recv, sizeof(float) * blk * 2 * (size_t) (n - 1)) != cudaSuccess ||
            cudaEventCreateWithFlags(&P.ev_ready, fl) != cudaSuccess ||
            cudaEventCreateWithFlags(&P.ev_fence, fl) != cudaSuccess ||
            cudaEventCreateWithFlags(&P.ev_sum[0], fl) != cudaSuccess ||
            cudaEventCreateWithFlags(&P.ev_sum[1], fl) != cudaSuccess) {
            err = "the receive blocks did not allocate on CUDA" + std::to_string(G->pf_dev[(size_t) j]);
            cudaGetLastError();
            cudaSetDevice(dev_);
            return false;
        }
        for (int k = 0, q = 0; k < n; ++k) {
            if (k == j) continue;
            cudaSetDevice(G->pf_dev[(size_t) k]);   // (on the source: its copy engine pushes)
            if (cudaStreamCreateWithFlags(&P.cp[q], cudaStreamNonBlocking) != cudaSuccess ||
                cudaEventCreateWithFlags(&P.ev_cp[q], fl) != cudaSuccess ||
                cudaEventCreateWithFlags(&P.ev_pulled[q], fl) != cudaSuccess) {
                err = "the copy streams did not start";
                cudaGetLastError();
                cudaSetDevice(dev_);
                return false;
            }
            ++q;
        }
    }
    cudaSetDevice(dev_);
    G->pf_ok = true;
    std::fprintf(stderr, "glm tp: the prompt path's peer all-reduce - %.0f MB of receive blocks a member, %d-row blocks\n",
                 (double) (sizeof(float) * blk * 2 * (size_t) (n - 1)) / 1048576.0, GlmTpGroup::kPfRows);
    return true;
}

// rows x E floats at buf: every member's, summed in member order into out (not buf: the other members read buf until
// the second barrier, and the compute stream waits for their copies before anything after this overwrites it).
// fence: a stream whose queued work must be done before out is written (null: none)
bool Glm5Model::tp_pf_reduce(float* buf, float* out, int rows, cudaStream_t s, cudaStream_t fence, std::string& err) {
    GlmTpGroup* G = tpg_;
    const int n = G->n, r = tp_.rank;
    auto& P = G->pf[(size_t) r];
    const size_t E = G->E;
    const int BR = GlmTpGroup::kPfRows;
    const auto slot = [](int k, int j) { return k < j ? k : k - 1; };   // source k's place in member j's lists
    if (fence != nullptr) {
        cudaEventRecord(P.ev_fence, fence);
        cudaStreamWaitEvent(s, P.ev_fence, 0);
    }
    cudaEventRecord(P.ev_ready, s);
    G->pf_buf[r] = buf;
    if (!G->barrier()) {
        err = kPfPeerFailed;
        return false;
    }
    for (int k = 0; k < n; ++k) {
        if (k == r) continue;
        cudaSetDevice(G->pf_dev[(size_t) k]);
        cudaStreamWaitEvent(P.cp[slot(k, r)], G->pf[(size_t) k].ev_ready, 0);
    }
    TpPfSrc src{};
    for (int b = 0, r0 = 0; r0 < rows; ++b, r0 += BR) {
        const int nr = std::min(BR, rows - r0), par = b & 1;
        for (int k = 0; k < n; ++k) {
            if (k == r) {
                src.p[k] = buf + (size_t) r0 * E;
                continue;
            }
            const int q = slot(k, r);
            float* dst = P.recv + (size_t) (2 * q + par) * (size_t) BR * E;
            cudaSetDevice(G->pf_dev[(size_t) k]);
            cudaStreamWaitEvent(P.cp[q], P.ev_sum[par], 0);   // (the sum two blocks back has read this receive block)
            cudaMemcpyPeerAsync(dst, dev_, G->pf_buf[k] + (size_t) r0 * E, G->pf_dev[(size_t) k],
                                (size_t) nr * E * sizeof(float), P.cp[q]);
            cudaEventRecord(P.ev_cp[q], P.cp[q]);
            cudaSetDevice(dev_);
            cudaStreamWaitEvent(s, P.ev_cp[q], 0);
            src.p[k] = dst;
        }
        cudaSetDevice(dev_);
        const size_t n4 = (size_t) nr * E / 4;
        tp_pf_sum_kernel<<<(unsigned) std::min<size_t>(1024, (n4 + 255) / 256), 256, 0, s>>>(src, n, out + (size_t) r0 * E,
                                                                                           n4);
        cudaEventRecord(P.ev_sum[par], s);
    }
    for (int k = 0; k < n; ++k) {
        if (k == r) continue;
        const int q = slot(k, r);
        cudaSetDevice(G->pf_dev[(size_t) k]);
        cudaEventRecord(P.ev_pulled[q], P.cp[q]);
    }
    cudaSetDevice(dev_);
    if (!G->barrier()) {
        err = kPfPeerFailed;
        return false;
    }
    for (int k = 0; k < n; ++k)   // (buf stays until every member has its copy)
        if (k != r) cudaStreamWaitEvent(s, G->pf[(size_t) k].ev_pulled[slot(r, k)], 0);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("glm tp prompt all-reduce: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

// f(i, err) on member i's crew thread, all at once; false (the group broken): a member failed
bool Glm5Model::tp_run_members(const std::function<bool(int, std::string&)>& f, std::string& err) {
    GlmTpGroup* G = tpg_;
    if (G == nullptr || G->broken) {
        err = "glm tp: the group failed earlier - restart the engine";
        return false;
    }
    const int n = G->n;
    std::vector<std::string> errs((size_t) n);
    G->fails.store(0);
    G->bar_n.store(0);
    G->start([&](int i) {
        if (!f(i, errs[(size_t) i])) {
            if (errs[(size_t) i].empty()) errs[(size_t) i] = "failed";
            G->fails.fetch_add(1);
        }
    });
    G->wait();
    if (G->fails.load() == 0) return true;
    G->broken = true;
    for (int i = 0; i < n; ++i)
        if (!errs[(size_t) i].empty() && errs[(size_t) i] != kPfPeerFailed) {
            err = "glm tp prompt: member " + std::to_string(i) + ": " + errs[(size_t) i];
            return false;
        }
    err = "glm tp prompt: a member failed";
    return false;
}

}  // namespace maya::core
