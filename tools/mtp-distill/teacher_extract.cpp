// Standalone C++17 teacher data extractor, parity dumper, and speculative-acceptance evaluator
// for distilling Qwen4-35B-A3B's MTP head (blk.40) onto the 2-bit AD-IQ2_XS target.
//
// Links directly against llama.cpp's libllama + libggml + libggml-base (public headers only).
// Works identically on macOS Metal locally and Ubuntu Linux CUDA on AWS SageMaker.
//
// ============================================================================
// INDEXING CONVENTION (shared with mtp_model.py and train_mtp.py)
// ============================================================================
// Given a packed sequence of T = seq_len tokens: tokens[0 .. T-1] at positions 0 .. T-1:
//   - Target model prefills tokens[0 .. T-1] in a single causal forward pass.
//   - h_nextn[t]   (t = 0..T-1): target hidden state AFTER processing tokens[0..t] (width 8192 = 4*2048).
//   - P_teacher[t] (t = 0..T-1): exact full-vocab target distribution AFTER processing tokens[0..t],
//                                predicting tokens[t+1]. Stored sparsely as exact top-K (ids, probs)
//                                WITHOUT renormalizing over top-K, plus top_mass = sum(top_probs).
//
// At inference / training time, for K=4 unrolled MTP steps (k = 0, 1, 2, 3), L = T - K:
//   - MTP KV cache at pos=0 gets (tokens[0], zeros[8192]);
//     at pos=p (p >= 1) gets (tokens[p], h_nextn[p-1])  (matches common_speculative_impl_draft_mtp).
//   - For each base index t in 0 .. L-1:
//       * Step k=0 (pos t+1): takes (tokens[t+1], h_nextn[t])  -> predicts tokens[t+2] -> target is P_teacher[t+1], h_target is h_nextn[t+1]
//       * Step k=1 (pos t+2): takes (tokens[t+2], h_mtp_0[t])  -> predicts tokens[t+3] -> target is P_teacher[t+2], h_target is h_nextn[t+2]
//       * Step k=2 (pos t+3): takes (tokens[t+3], h_mtp_1[t])  -> predicts tokens[t+4] -> target is P_teacher[t+3], h_target is h_nextn[t+3]
//       * Step k=3 (pos t+4): takes (tokens[t+4], h_mtp_2[t])  -> predicts tokens[t+5] -> target is P_teacher[t+4], h_target is h_nextn[t+4]
//   - Therefore step k in {0..K-1} supervises against slice [1 + k : 1 + k + L] of P_teacher and h_nextn!
//
// ============================================================================
// BINARY SHARD FORMAT (--mode extract): shard_<SS>_chunk_<CCCC>.bin
// ============================================================================
// 64-byte fixed little-endian header (ShardHeader), followed by contiguous C-order arrays:
//   1. tokens    : int32_t [n_seqs, seq_len]
//   2. h_nextn   : uint16_t[n_seqs, seq_len, n_embd_nextn]  (IEEE 754 fp16)
//   3. top_ids   : int32_t [n_seqs, seq_len, top_k]
//   4. top_probs : uint16_t[n_seqs, seq_len, top_k]         (IEEE 754 fp16, exact full-vocab probs)
//   5. top_mass  : uint16_t[n_seqs, seq_len]                (IEEE 754 fp16, sum of top_probs)
//
// ============================================================================
// BINARY PARITY FORMAT (--mode parity): parity_dump.bin
// ============================================================================
// 64-byte fixed little-endian header (ParityHeader), followed by contiguous C-order arrays:
//   1. tokens         : int32_t[n_tokens]                    (24)
//   2. h_target       : float32[n_tokens, n_embd_nextn]      (24, 8192)
//   3. mtp_h_out      : float32[n_steps,  n_embd_nextn]      (4,  8192)
//   4. mtp_top_ids    : int32_t[n_steps,  top_k]             (4,  256)
//   5. mtp_top_logits : float32[n_steps,  top_k]             (4,  256)

#include "ggml.h"
#include "llama.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

// ----------------------------------------------------------------------------
// Binary headers (64 bytes, little-endian)
// ----------------------------------------------------------------------------

#pragma pack(push, 1)
struct ShardHeader {
    char     magic[8];      // "Q4MTPD01"
    uint32_t version;       // 1
    uint32_t seq_len;       // e.g. 512
    uint32_t n_seqs;        // sequences in this chunk
    uint32_t top_k;         // e.g. 64
    uint32_t n_embd_nextn;  // e.g. 8192
    uint32_t n_vocab;       // e.g. 248320
    uint32_t reserved[8];   // 0
};
static_assert(sizeof(ShardHeader) == 64, "ShardHeader must be 64 bytes");

struct ParityHeader {
    char     magic[8];      // "Q4PAR001"
    uint32_t version;       // 1
    uint32_t n_tokens;      // 24
    uint32_t prefill_len;   // 20 (MTP prefill positions 0..19; draft starts at pos 20 using h_target[19])
    uint32_t n_steps;       // 4  (draft steps at pos 20, 21, 22, 23)
    uint32_t top_k;         // 256
    uint32_t n_embd_nextn;  // 8192
    uint32_t n_vocab;       // 248320
    uint32_t reserved[7];   // 0
};
static_assert(sizeof(ParityHeader) == 64, "ParityHeader must be 64 bytes");
#pragma pack(pop)

// ----------------------------------------------------------------------------
// Logging helper
// ----------------------------------------------------------------------------

static bool g_verbose = false;

static void llama_log_cb(enum ggml_log_level level, const char * text, void * /*user_data*/) {
    if (g_verbose || level == GGML_LOG_LEVEL_ERROR) {
        std::fputs(text, stderr);
    }
}

// ----------------------------------------------------------------------------
// Minimal dependency-free JSON string field extractor (for {"text": "..."})
// ----------------------------------------------------------------------------

static void append_utf8(std::string & out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | ((cp >> 6) & 0x1Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | ((cp >> 12) & 0x0Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0x10FFFFu) {
        out.push_back(static_cast<char>(0xF0u | ((cp >> 18) & 0x07u)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

static bool parse_hex4(const std::string & s, size_t pos, uint32_t & val) {
    if (pos + 4 > s.size()) return false;
    val = 0;
    for (size_t i = 0; i < 4; ++i) {
        char c = s[pos + i];
        val <<= 4;
        if (c >= '0' && c <= '9')      val |= static_cast<uint32_t>(c - '0');
        else if (c >= 'a' && c <= 'f') val |= static_cast<uint32_t>(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') val |= static_cast<uint32_t>(c - 'A' + 10);
        else return false;
    }
    return true;
}

static bool parse_json_string(const std::string & s, size_t & pos, std::string & out) {
    if (pos >= s.size() || s[pos] != '"') return false;
    ++pos;
    out.clear();
    while (pos < s.size()) {
        char c = s[pos++];
        if (c == '"') {
            return true;
        }
        if (c == '\\') {
            if (pos >= s.size()) return false;
            char esc = s[pos++];
            switch (esc) {
                case '"':  out.push_back('"');  break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/');  break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    uint32_t u1 = 0;
                    if (!parse_hex4(s, pos, u1)) return false;
                    pos += 4;
                    if (u1 >= 0xD800u && u1 <= 0xDBFFu &&
                        pos + 6 <= s.size() && s[pos] == '\\' && s[pos + 1] == 'u') {
                        uint32_t u2 = 0;
                        if (parse_hex4(s, pos + 2, u2) && u2 >= 0xDC00u && u2 <= 0xDFFFu) {
                            pos += 6;
                            uint32_t cp = 0x10000u + (((u1 - 0xD800u) << 10) | (u2 - 0xDC00u));
                            append_utf8(out, cp);
                            break;
                        }
                    }
                    append_utf8(out, u1);
                    break;
                }
                default:
                    out.push_back(esc);
                    break;
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

static void skip_ws(const std::string & s, size_t & pos) {
    while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) {
        ++pos;
    }
}

static bool skip_json_value(const std::string & s, size_t & pos);

static bool skip_json_value(const std::string & s, size_t & pos) {
    skip_ws(s, pos);
    if (pos >= s.size()) return false;
    char c = s[pos];
    if (c == '"') {
        std::string tmp;
        return parse_json_string(s, pos, tmp);
    }
    if (c == '{') {
        ++pos;
        skip_ws(s, pos);
        if (pos < s.size() && s[pos] == '}') { ++pos; return true; }
        while (pos < s.size()) {
            skip_ws(s, pos);
            std::string k;
            if (!parse_json_string(s, pos, k)) return false;
            skip_ws(s, pos);
            if (pos >= s.size() || s[pos] != ':') return false;
            ++pos;
            if (!skip_json_value(s, pos)) return false;
            skip_ws(s, pos);
            if (pos < s.size() && s[pos] == ',') { ++pos; continue; }
            if (pos < s.size() && s[pos] == '}') { ++pos; return true; }
            return false;
        }
        return false;
    }
    if (c == '[') {
        ++pos;
        skip_ws(s, pos);
        if (pos < s.size() && s[pos] == ']') { ++pos; return true; }
        while (pos < s.size()) {
            if (!skip_json_value(s, pos)) return false;
            skip_ws(s, pos);
            if (pos < s.size() && s[pos] == ',') { ++pos; continue; }
            if (pos < s.size() && s[pos] == ']') { ++pos; return true; }
            return false;
        }
        return false;
    }
    // primitive: number, true, false, null
    while (pos < s.size() && s[pos] != ',' && s[pos] != '}' && s[pos] != ']' &&
           s[pos] != ' ' && s[pos] != '\t' && s[pos] != '\r' && s[pos] != '\n') {
        ++pos;
    }
    return true;
}

// Extracts top-level string field `key` (e.g. "text" or "prompt") from a JSON object line.
static bool extract_json_string_field(const std::string & line, const char * key, std::string & out) {
    size_t pos = 0;
    skip_ws(line, pos);
    if (pos >= line.size() || line[pos] != '{') return false;
    ++pos;
    while (pos < line.size()) {
        skip_ws(line, pos);
        if (pos < line.size() && line[pos] == '}') return false;
        std::string cur_key;
        if (!parse_json_string(line, pos, cur_key)) return false;
        skip_ws(line, pos);
        if (pos >= line.size() || line[pos] != ':') return false;
        ++pos;
        skip_ws(line, pos);
        if (cur_key == key) {
            return parse_json_string(line, pos, out);
        }
        if (!skip_json_value(line, pos)) return false;
        skip_ws(line, pos);
        if (pos < line.size() && line[pos] == ',') { ++pos; continue; }
        if (pos < line.size() && line[pos] == '}') return false;
        return false;
    }
    return false;
}

// ----------------------------------------------------------------------------
// Tokenization helper
// ----------------------------------------------------------------------------

static std::vector<llama_token> tokenize_text(
        const llama_vocab * vocab,
        const std::string & text,
        bool add_special,
        bool parse_special) {
    int32_t cap = std::max<int32_t>(64, static_cast<int32_t>(text.size()) + 16);
    std::vector<llama_token> toks(cap);
    int32_t n = llama_tokenize(
            vocab,
            text.data(),
            static_cast<int32_t>(text.size()),
            toks.data(),
            cap,
            add_special,
            parse_special);
    if (n < 0) {
        if (n == INT32_MIN) {
            return {};
        }
        toks.resize(static_cast<size_t>(-n));
        n = llama_tokenize(
                vocab,
                text.data(),
                static_cast<int32_t>(text.size()),
                toks.data(),
                static_cast<int32_t>(toks.size()),
                add_special,
                parse_special);
    }
    if (n < 0) return {};
    toks.resize(static_cast<size_t>(n));
    return toks;
}

// ----------------------------------------------------------------------------
// Fast top-K selection + exact full-vocab log-sum-exp softmax
// ----------------------------------------------------------------------------

struct LogitItem {
    float   val;
    int32_t id;
};

// Min-heap comparator: smallest `val` sits at heap[0] (ties broken by larger id).
struct MinHeapCmp {
    bool operator()(const LogitItem & a, const LogitItem & b) const {
        if (a.val != b.val) return a.val > b.val;
        return a.id < b.id;
    }
};

// Descending sort comparator: largest `val` first (ties broken by smaller id).
struct DescCmp {
    bool operator()(const LogitItem & a, const LogitItem & b) const {
        if (a.val != b.val) return a.val > b.val;
        return a.id < b.id;
    }
};

// Finds top-K items in descending order using an O(V + K log K) min-heap scan.
static void find_top_k_logits(
        const float * logits,
        int32_t n_vocab,
        int32_t top_k,
        std::vector<LogitItem> & heap,
        float & out_max_logit) {
    const int32_t k = std::min(top_k, n_vocab);
    heap.clear();
    heap.reserve(static_cast<size_t>(k));

    float max_l = -std::numeric_limits<float>::infinity();
    MinHeapCmp cmp;

    for (int32_t v = 0; v < k; ++v) {
        float lv = logits[v];
        if (!std::isfinite(lv)) lv = -1e30f;
        if (lv > max_l) max_l = lv;
        heap.push_back({lv, v});
    }
    std::make_heap(heap.begin(), heap.end(), cmp);

    float thresh = heap[0].val;
    for (int32_t v = k; v < n_vocab; ++v) {
        float lv = logits[v];
        if (!std::isfinite(lv)) continue;
        if (lv > max_l) max_l = lv;
        if (lv > thresh) {
            std::pop_heap(heap.begin(), heap.end(), cmp);
            heap.back() = {lv, v};
            std::push_heap(heap.begin(), heap.end(), cmp);
            thresh = heap[0].val;
        }
    }

    std::sort(heap.begin(), heap.end(), DescCmp{});
    out_max_logit = max_l;
}

// Computes exact full-vocab top-K probabilities (NOT renormalized over top-K!).
static float compute_exact_topk_probs(
        const float * logits,
        int32_t n_vocab,
        int32_t top_k,
        std::vector<LogitItem> & scratch,
        int32_t * out_ids,
        ggml_fp16_t * out_probs) {
    float max_l = 0.0f;
    find_top_k_logits(logits, n_vocab, top_k, scratch, max_l);

    const double max_d = static_cast<double>(max_l);
    double sum_exp = 0.0;
    for (int32_t v = 0; v < n_vocab; ++v) {
        const float lv = logits[v];
        if (std::isfinite(lv)) {
            sum_exp += std::exp(static_cast<double>(lv) - max_d);
        }
    }
    const double log_z = std::log(sum_exp);

    double mass = 0.0;
    const int32_t k = static_cast<int32_t>(scratch.size());
    for (int32_t j = 0; j < k; ++j) {
        const double p = std::exp((static_cast<double>(scratch[j].val) - max_d) - log_z);
        out_ids[j]   = scratch[j].id;
        out_probs[j] = ggml_fp32_to_fp16(static_cast<float>(p));
        mass += p;
    }
    return static_cast<float>(mass);
}

// ----------------------------------------------------------------------------
// CLI configuration
// ----------------------------------------------------------------------------

struct Config {
    std::string mode         = "extract"; // extract | parity | eval
    std::string model_path;
    std::string mtp_path;
    std::string input_jsonl;
    std::string out_dir      = "./shards";
    std::string out_file;
    int32_t     seq_len      = 512;
    int32_t     top_k        = 64;
    int32_t     chunk_seqs   = 256;
    int32_t     batch_seqs   = 1;
    int32_t     max_seqs     = 0;         // 0 = unlimited
    int32_t     shard_idx    = 0;
    int32_t     num_shards   = 1;
    int32_t     n_gpu_layers = 999;
    int32_t     n_ctx        = 2048;
    int32_t     n_threads    = 8;
    int32_t     n_prompts    = 40;
    int32_t     max_tokens   = 128;
    int32_t     n_draft      = 4;
    float       p_min        = 0.6f;
    uint32_t    seed         = 42;
    bool        verbose      = false;
};

static void print_usage(const char * prog) {
    std::fprintf(stderr,
        "Usage: %s --mode <extract|parity|eval> [options]\n"
        "\n"
        "Common options:\n"
        "  -m, --model <path>         Target GGUF model (AD-IQ2_XS)\n"
        "  -md, --mtp-model <path>    MTP draft GGUF model (parity & eval modes)\n"
        "  --n-gpu-layers <N>         GPU layers to offload (default: 999)\n"
        "  --threads <N>              CPU threads (default: 8)\n"
        "  --verbose                  Show llama.cpp info logs\n"
        "\n"
        "Mode extract:\n"
        "  --input-jsonl <file>       JSONL file with {\"text\": \"...\"}\n"
        "  --out-dir <dir>            Output directory for binary shards (default: ./shards)\n"
        "  --seq-len <N>              Packed sequence length (default: 512)\n"
        "  --top-k <N>                Exact top-K teacher probabilities (default: 64)\n"
        "  --chunk-seqs <N>           Sequences per shard chunk file (default: 256)\n"
        "  --batch-seqs <N>           Sequences decoded in parallel per batch (default: 1)\n"
        "  --max-seqs <N>             Max sequences for this shard (0 = all, default: 0)\n"
        "  --shard-idx <i>            Shard index 0..S-1 (default: 0)\n"
        "  --num-shards <S>           Total number of shards (default: 1)\n"
        "  --n-ctx <N>                Context length (default: 2048)\n"
        "\n"
        "Mode parity:\n"
        "  --out <file>               Output parity dump binary file\n"
        "\n"
        "Mode eval:\n"
        "  --input-jsonl <file>       Optional JSONL eval prompts ({\"text\": ...} or {\"prompt\": ...})\n"
        "  --n-prompts <N>            Number of eval prompts (default: 40)\n"
        "  --max-tokens <N>           Max generated tokens per prompt (default: 128)\n"
        "  --n-draft <N>              Max draft tokens per step (default: 4)\n"
        "  --p-min <f>                Draft confidence stop threshold (default: 0.6)\n"
        "  --seed <N>                 RNG seed for probabilistic eval (default: 42)\n"
        "  --out <file>               Optional JSON output file path\n",
        prog);
}

static bool parse_args(int argc, char ** argv, Config & cfg) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char * name) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", name);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--mode")                       cfg.mode = need("--mode");
        else if (a == "-m" || a == "--model")    cfg.model_path = need("-m");
        else if (a == "-md" || a == "--mtp-model") cfg.mtp_path = need("-md");
        else if (a == "--input-jsonl")           cfg.input_jsonl = need("--input-jsonl");
        else if (a == "--out-dir")               cfg.out_dir = need("--out-dir");
        else if (a == "--out")                   cfg.out_file = need("--out");
        else if (a == "--seq-len")               cfg.seq_len = std::stoi(need("--seq-len"));
        else if (a == "--top-k")                 cfg.top_k = std::stoi(need("--top-k"));
        else if (a == "--chunk-seqs")            cfg.chunk_seqs = std::stoi(need("--chunk-seqs"));
        else if (a == "--batch-seqs")            cfg.batch_seqs = std::stoi(need("--batch-seqs"));
        else if (a == "--max-seqs")              cfg.max_seqs = std::stoi(need("--max-seqs"));
        else if (a == "--shard-idx")             cfg.shard_idx = std::stoi(need("--shard-idx"));
        else if (a == "--num-shards")            cfg.num_shards = std::stoi(need("--num-shards"));
        else if (a == "--n-gpu-layers" || a == "-ngl") cfg.n_gpu_layers = std::stoi(need("--n-gpu-layers"));
        else if (a == "--n-ctx")                 cfg.n_ctx = std::stoi(need("--n-ctx"));
        else if (a == "--threads")               cfg.n_threads = std::stoi(need("--threads"));
        else if (a == "--n-prompts")             cfg.n_prompts = std::stoi(need("--n-prompts"));
        else if (a == "--max-tokens")            cfg.max_tokens = std::stoi(need("--max-tokens"));
        else if (a == "--n-draft")               cfg.n_draft = std::stoi(need("--n-draft"));
        else if (a == "--p-min")                 cfg.p_min = std::stof(need("--p-min"));
        else if (a == "--seed")                  cfg.seed = static_cast<uint32_t>(std::stoul(need("--seed")));
        else if (a == "--verbose")               cfg.verbose = true;
        else if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            std::exit(0);
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", a.c_str());
            return false;
        }
    }
    return true;
}

// ----------------------------------------------------------------------------
// Mode A: Teacher Data Extraction (--mode extract)
// ----------------------------------------------------------------------------

static bool flush_shard_chunk(
        const fs::path & out_dir,
        int32_t shard_idx,
        int32_t chunk_idx,
        int32_t n_seqs,
        int32_t seq_len,
        int32_t top_k,
        int32_t n_embd_nextn,
        int32_t n_vocab,
        const std::vector<int32_t>     & buf_tokens,
        const std::vector<ggml_fp16_t> & buf_h,
        const std::vector<int32_t>     & buf_top_ids,
        const std::vector<ggml_fp16_t> & buf_top_probs,
        const std::vector<ggml_fp16_t> & buf_top_mass) {
    if (n_seqs <= 0) return true;

    char fname[128];
    std::snprintf(fname, sizeof(fname), "shard_%02d_chunk_%04d.bin", shard_idx, chunk_idx);
    fs::path final_path = out_dir / fname;
    fs::path tmp_path   = out_dir / (std::string(fname) + ".tmp");

    ShardHeader hdr{};
    std::memcpy(hdr.magic, "Q4MTPD01", 8);
    hdr.version      = 1;
    hdr.seq_len      = static_cast<uint32_t>(seq_len);
    hdr.n_seqs       = static_cast<uint32_t>(n_seqs);
    hdr.top_k        = static_cast<uint32_t>(top_k);
    hdr.n_embd_nextn = static_cast<uint32_t>(n_embd_nextn);
    hdr.n_vocab      = static_cast<uint32_t>(n_vocab);

    std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        std::fprintf(stderr, "[extract] ERROR: cannot open %s for writing\n", tmp_path.c_str());
        return false;
    }

    const size_t n_pos = static_cast<size_t>(n_seqs) * static_cast<size_t>(seq_len);
    ofs.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
    ofs.write(reinterpret_cast<const char *>(buf_tokens.data()),    static_cast<std::streamsize>(n_pos * sizeof(int32_t)));
    ofs.write(reinterpret_cast<const char *>(buf_h.data()),         static_cast<std::streamsize>(n_pos * static_cast<size_t>(n_embd_nextn) * sizeof(ggml_fp16_t)));
    ofs.write(reinterpret_cast<const char *>(buf_top_ids.data()),   static_cast<std::streamsize>(n_pos * static_cast<size_t>(top_k) * sizeof(int32_t)));
    ofs.write(reinterpret_cast<const char *>(buf_top_probs.data()), static_cast<std::streamsize>(n_pos * static_cast<size_t>(top_k) * sizeof(ggml_fp16_t)));
    ofs.write(reinterpret_cast<const char *>(buf_top_mass.data()),  static_cast<std::streamsize>(n_pos * sizeof(ggml_fp16_t)));
    ofs.flush();
    if (!ofs.good()) {
        std::fprintf(stderr, "[extract] ERROR: write failure on %s\n", tmp_path.c_str());
        return false;
    }
    ofs.close();

    std::error_code ec;
    fs::rename(tmp_path, final_path, ec);
    if (ec) {
        std::fprintf(stderr, "[extract] ERROR: rename %s -> %s failed: %s\n",
                tmp_path.c_str(), final_path.c_str(), ec.message().c_str());
        return false;
    }

    const double gib = static_cast<double>(fs::file_size(final_path)) / (1024.0 * 1024.0 * 1024.0);
    std::fprintf(stderr, "[extract shard %d] wrote %s (%d seqs, %.2f GiB)\n",
            shard_idx, final_path.filename().c_str(), n_seqs, gib);
    return true;
}

static int run_extract(const Config & cfg) {
    if (cfg.model_path.empty() || cfg.input_jsonl.empty()) {
        std::fprintf(stderr, "[extract] ERROR: -m and --input-jsonl are required\n");
        return 1;
    }
    if (cfg.shard_idx < 0 || cfg.shard_idx >= cfg.num_shards || cfg.num_shards <= 0) {
        std::fprintf(stderr, "[extract] ERROR: invalid shard-idx=%d / num-shards=%d\n",
                cfg.shard_idx, cfg.num_shards);
        return 1;
    }
    if (cfg.batch_seqs < 1) {
        std::fprintf(stderr, "[extract] ERROR: --batch-seqs must be >= 1 (got %d)\n", cfg.batch_seqs);
        return 1;
    }

    fs::create_directories(cfg.out_dir);

    auto mparams = llama_model_default_params();
    mparams.n_gpu_layers = cfg.n_gpu_layers;
    mparams.load_mtp     = false;
    mparams.lazy_mode    = LLAMA_LAZY_MODE_OFF;

    std::fprintf(stderr, "[extract shard %d] loading target model %s ...\n",
            cfg.shard_idx, cfg.model_path.c_str());
    llama_model * model = llama_model_load_from_file(cfg.model_path.c_str(), mparams);
    if (!model) {
        std::fprintf(stderr, "[extract] ERROR: failed to load model %s\n", cfg.model_path.c_str());
        return 1;
    }

    const llama_vocab * vocab        = llama_model_get_vocab(model);
    const int32_t       n_vocab      = llama_vocab_n_tokens(vocab);
    const int32_t       n_embd_nextn = llama_model_n_embd_nextn(model);
    const int32_t       top_k        = std::min(cfg.top_k, n_vocab);
    const llama_token   eos_tok      = llama_vocab_eos(vocab);

    if (n_embd_nextn <= 0) {
        std::fprintf(stderr, "[extract] ERROR: model reports n_embd_nextn=%d\n", n_embd_nextn);
        llama_model_free(model);
        return 1;
    }

    const int32_t max_batch_tokens = cfg.batch_seqs * cfg.seq_len;

    auto cparams = llama_context_default_params();
    cparams.n_ctx                 = static_cast<uint32_t>(std::max(cfg.n_ctx, max_batch_tokens));
    cparams.n_batch               = static_cast<uint32_t>(max_batch_tokens);
    cparams.n_ubatch              = static_cast<uint32_t>(std::min(2048, max_batch_tokens));
    cparams.n_seq_max             = static_cast<uint32_t>(cfg.batch_seqs);
    cparams.n_rs_seq              = 0;
    cparams.n_outputs_max         = static_cast<uint32_t>(max_batch_tokens);
    cparams.n_outputs_max_per_seq = static_cast<uint32_t>(cfg.seq_len);
    cparams.n_threads             = cfg.n_threads;
    cparams.n_threads_batch       = cfg.n_threads;
    cparams.flash_attn_type       = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.type_k                = GGML_TYPE_F16;
    cparams.type_v                = GGML_TYPE_F16;
    cparams.offload_kqv           = true;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "[extract] ERROR: failed to create llama_context\n");
        llama_model_free(model);
        return 1;
    }

    // Extract target h_nextn for ALL output tokens (masked=true guarantees output_reorder()
    // keeps embd_nextn aligned 1-to-1 with logits across multi-seq / multi-ubatch runs).
    llama_set_embeddings_nextn(ctx, /*value=*/true, /*masked=*/true);
    llama_batch_ext * batch = llama_batch_ext_init(ctx);

    std::fprintf(stderr,
            "[extract shard %d/%d] ready: n_vocab=%d n_embd_nextn=%d seq_len=%d batch_seqs=%d n_ubatch=%u top_k=%d chunk_seqs=%d max_seqs=%d\n",
            cfg.shard_idx, cfg.num_shards, n_vocab, n_embd_nextn, cfg.seq_len, cfg.batch_seqs,
            cparams.n_ubatch, top_k, cfg.chunk_seqs, cfg.max_seqs);

    // Pre-allocate chunk buffers
    const size_t chunk_pos = static_cast<size_t>(cfg.chunk_seqs) * static_cast<size_t>(cfg.seq_len);
    std::vector<int32_t>     buf_tokens(chunk_pos);
    std::vector<ggml_fp16_t> buf_h(chunk_pos * static_cast<size_t>(n_embd_nextn));
    std::vector<int32_t>     buf_top_ids(chunk_pos * static_cast<size_t>(top_k));
    std::vector<ggml_fp16_t> buf_top_probs(chunk_pos * static_cast<size_t>(top_k));
    std::vector<ggml_fp16_t> buf_top_mass(chunk_pos);

    const int32_t post_threads = std::max(1, std::min(cfg.n_threads, max_batch_tokens));

    int32_t seqs_done  = 0;
    int32_t in_chunk   = 0;
    int32_t chunk_idx  = 0;
    double  mass_accum = 0.0;
    int64_t mass_count = 0;

    auto t_start = std::chrono::steady_clock::now();

    std::vector<std::vector<llama_token>> pending_seqs;
    pending_seqs.reserve(static_cast<size_t>(cfg.batch_seqs));

    auto flush_pending_batch = [&]() -> bool {
        if (pending_seqs.empty()) return true;
        const int32_t B = static_cast<int32_t>(pending_seqs.size());
        const int32_t total_toks = B * cfg.seq_len;

        llama_memory_clear(llama_get_memory(ctx), true);
        llama_batch_ext_clear(batch);

        for (int32_t s = 0; s < B; ++s) {
            const llama_token * seq_toks = pending_seqs[static_cast<size_t>(s)].data();
            for (int32_t t = 0; t < cfg.seq_len; ++t) {
                int32_t idx = llama_batch_ext_add_token(batch, s, seq_toks[t]);
                if (idx < 0) {
                    std::fprintf(stderr, "[extract] ERROR: llama_batch_ext_add_token failed (%d)\n", idx);
                    return false;
                }
                llama_pos pos = t;
                llama_batch_ext_set_pos(batch, idx, &pos);
                llama_batch_ext_set_output_logits(batch, idx, true);
            }
        }

        const int32_t rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
        if (rc != 0) {
            std::fprintf(stderr, "[extract] ERROR: llama_process failed rc=%d (B=%d)\n", rc, B);
            return false;
        }

        // Trigger deferred-logit materialization and output_reorder() single-threaded
        // BEFORE spawning worker threads so parallel ith lookups are strictly read-only.
        if (!llama_get_logits_ith(ctx, 0) || !llama_get_embeddings_nextn_ith(ctx, 0)) {
            std::fprintf(stderr, "[extract] ERROR: null h_nextn or logits pointer at idx 0\n");
            return false;
        }

        const size_t base_pos = static_cast<size_t>(in_chunk) * static_cast<size_t>(cfg.seq_len);
        for (int32_t s = 0; s < B; ++s) {
            const llama_token * seq_toks = pending_seqs[static_cast<size_t>(s)].data();
            const size_t seq_off = base_pos + static_cast<size_t>(s) * static_cast<size_t>(cfg.seq_len);
            for (int32_t t = 0; t < cfg.seq_len; ++t) {
                buf_tokens[seq_off + static_cast<size_t>(t)] = static_cast<int32_t>(seq_toks[t]);
            }
        }

        // Parallelize per-position fp16 conversion + exact full-vocab top-K probability extraction
        const int32_t n_workers = std::max(1, std::min(post_threads, total_toks));
        std::vector<double> thread_mass(static_cast<size_t>(n_workers), 0.0);
        std::atomic<bool> ok{true};

        auto worker = [&](int32_t tid) {
            const int32_t p_beg = (total_toks * tid) / n_workers;
            const int32_t p_end = (total_toks * (tid + 1)) / n_workers;
            std::vector<LogitItem> scratch;
            double local_mass = 0.0;

            for (int32_t pos_i = p_beg; pos_i < p_end; ++pos_i) {
                const float * h_row  = llama_get_embeddings_nextn_ith(ctx, pos_i);
                const float * logits = llama_get_logits_ith(ctx, pos_i);
                if (!h_row || !logits) {
                    ok.store(false);
                    return;
                }
                const size_t dst_idx = base_pos + static_cast<size_t>(pos_i);
                ggml_fp32_to_fp16_row(
                        h_row,
                        buf_h.data() + dst_idx * static_cast<size_t>(n_embd_nextn),
                        n_embd_nextn);

                const float mass = compute_exact_topk_probs(
                        logits,
                        n_vocab,
                        top_k,
                        scratch,
                        buf_top_ids.data()   + dst_idx * static_cast<size_t>(top_k),
                        buf_top_probs.data() + dst_idx * static_cast<size_t>(top_k));

                buf_top_mass[dst_idx] = ggml_fp32_to_fp16(mass);
                local_mass += static_cast<double>(mass);
            }
            thread_mass[static_cast<size_t>(tid)] = local_mass;
        };

        if (n_workers == 1) {
            worker(0);
        } else {
            std::vector<std::thread> pool;
            pool.reserve(static_cast<size_t>(n_workers));
            for (int32_t tid = 0; tid < n_workers; ++tid) {
                pool.emplace_back(worker, tid);
            }
            for (auto & th : pool) th.join();
        }

        if (!ok.load()) {
            std::fprintf(stderr, "[extract] ERROR: null h_nextn or logits pointer from context\n");
            return false;
        }

        for (double m : thread_mass) mass_accum += m;
        mass_count += total_toks;

        const int32_t prev_seqs_done = seqs_done;
        in_chunk  += B;
        seqs_done += B;
        pending_seqs.clear();

        if ((seqs_done / 16) != (prev_seqs_done / 16)) {
            auto now = std::chrono::steady_clock::now();
            double dt = std::chrono::duration<double>(now - t_start).count();
            double tps = (dt > 0.0) ? (static_cast<double>(seqs_done) * cfg.seq_len / dt) : 0.0;
            double mean_mass = (mass_count > 0) ? (mass_accum / static_cast<double>(mass_count)) : 0.0;
            std::fprintf(stderr,
                    "[extract shard %d] seqs=%d%s | %.1f tok/s | mean_top%d_mass=%.4f | elapsed=%.1fs\n",
                    cfg.shard_idx,
                    seqs_done,
                    cfg.max_seqs > 0 ? ("/" + std::to_string(cfg.max_seqs)).c_str() : "",
                    tps,
                    top_k,
                    mean_mass,
                    dt);
        }

        if (in_chunk == cfg.chunk_seqs) {
            if (!flush_shard_chunk(
                        cfg.out_dir, cfg.shard_idx, chunk_idx, in_chunk,
                        cfg.seq_len, top_k, n_embd_nextn, n_vocab,
                        buf_tokens, buf_h, buf_top_ids, buf_top_probs, buf_top_mass)) {
                return false;
            }
            in_chunk = 0;
            ++chunk_idx;
        }
        return true;
    };

    auto process_sequence = [&](const llama_token * seq_toks) -> bool {
        pending_seqs.emplace_back(seq_toks, seq_toks + cfg.seq_len);
        int32_t want = std::min(cfg.batch_seqs, cfg.chunk_seqs - in_chunk);
        if (cfg.max_seqs > 0) {
            want = std::min(want, cfg.max_seqs - seqs_done);
        }
        if (static_cast<int32_t>(pending_seqs.size()) >= want) {
            return flush_pending_batch();
        }
        return true;
    };

    std::ifstream ifs(cfg.input_jsonl);
    if (!ifs) {
        std::fprintf(stderr, "[extract] ERROR: cannot open %s\n", cfg.input_jsonl.c_str());
        llama_batch_ext_free(batch);
        llama_free(ctx);
        llama_model_free(model);
        return 1;
    }

    std::vector<llama_token> pack_buf;
    pack_buf.reserve(static_cast<size_t>(cfg.seq_len) * 4);

    std::string line;
    std::string text;
    int64_t line_idx = 0;
    bool failed = false;

    while (std::getline(ifs, line)) {
        const int64_t cur_line = line_idx++;
        if (static_cast<int32_t>(cur_line % cfg.num_shards) != cfg.shard_idx) {
            continue;
        }
        if (line.empty()) continue;

        if (!extract_json_string_field(line, "text", text)) {
            continue;
        }
        if (text.size() < 16) continue;

        auto toks = tokenize_text(vocab, text, /*add_special=*/true, /*parse_special=*/true);
        if (toks.size() < 8) continue;

        // Long documents (>= seq_len): emit clean non-overlapping windows starting at doc pos 0,
        // preserving Qwen4 chat headers (<|im_start|>) at position 0.
        size_t off = 0;
        while (toks.size() - off >= static_cast<size_t>(cfg.seq_len)) {
            if (!process_sequence(toks.data() + off)) {
                failed = true;
                break;
            }
            off += static_cast<size_t>(cfg.seq_len);
            if (cfg.max_seqs > 0 && seqs_done + static_cast<int32_t>(pending_seqs.size()) >= cfg.max_seqs) break;
        }
        if (failed || (cfg.max_seqs > 0 && seqs_done + static_cast<int32_t>(pending_seqs.size()) >= cfg.max_seqs)) break;

        // Pack remaining / shorter documents separated by EOS into pack_buf
        const size_t rem = toks.size() - off;
        if (rem >= 32) {
            pack_buf.insert(pack_buf.end(), toks.begin() + static_cast<ptrdiff_t>(off), toks.end());
            if (eos_tok != LLAMA_TOKEN_NULL && (pack_buf.empty() || pack_buf.back() != eos_tok)) {
                pack_buf.push_back(eos_tok);
            }
            while (pack_buf.size() >= static_cast<size_t>(cfg.seq_len)) {
                if (!process_sequence(pack_buf.data())) {
                    failed = true;
                    break;
                }
                pack_buf.erase(pack_buf.begin(), pack_buf.begin() + cfg.seq_len);
                if (cfg.max_seqs > 0 && seqs_done + static_cast<int32_t>(pending_seqs.size()) >= cfg.max_seqs) break;
            }
            if (failed || (cfg.max_seqs > 0 && seqs_done + static_cast<int32_t>(pending_seqs.size()) >= cfg.max_seqs)) break;
        }
    }

    if (!failed && !pending_seqs.empty()) {
        if (!flush_pending_batch()) {
            failed = true;
        }
    }

    if (!failed && in_chunk > 0) {
        if (!flush_shard_chunk(
                    cfg.out_dir, cfg.shard_idx, chunk_idx, in_chunk,
                    cfg.seq_len, top_k, n_embd_nextn, n_vocab,
                    buf_tokens, buf_h, buf_top_ids, buf_top_probs, buf_top_mass)) {
            failed = true;
        } else {
            ++chunk_idx;
        }
    }

    auto t_end = std::chrono::steady_clock::now();
    double dt = std::chrono::duration<double>(t_end - t_start).count();
    double tps = (dt > 0.0) ? (static_cast<double>(seqs_done) * cfg.seq_len / dt) : 0.0;
    double mean_mass = (mass_count > 0) ? (mass_accum / static_cast<double>(mass_count)) : 0.0;
    std::fprintf(stderr,
            "[extract shard %d] DONE: seqs=%d tokens=%lld chunks=%d | %.1f tok/s | mean_top%d_mass=%.4f | %.1fs\n",
            cfg.shard_idx, seqs_done, static_cast<long long>(seqs_done) * cfg.seq_len,
            chunk_idx, tps, top_k, mean_mass, dt);

    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    return failed ? 1 : 0;
}

// ----------------------------------------------------------------------------
// Mode B: Bit-level Parity Dump (--mode parity)
// ----------------------------------------------------------------------------

static int run_parity(const Config & cfg) {
    if (cfg.model_path.empty() || cfg.mtp_path.empty() || cfg.out_file.empty()) {
        std::fprintf(stderr, "[parity] ERROR: -m, -md, and --out are required\n");
        return 1;
    }

    auto mparams_tgt = llama_model_default_params();
    mparams_tgt.n_gpu_layers = cfg.n_gpu_layers;
    mparams_tgt.load_mtp     = false;
    mparams_tgt.lazy_mode    = LLAMA_LAZY_MODE_OFF;

    auto mparams_dft = llama_model_default_params();
    mparams_dft.n_gpu_layers = cfg.n_gpu_layers;
    mparams_dft.load_mtp     = true;
    mparams_dft.lazy_mode    = LLAMA_LAZY_MODE_OFF;

    std::fprintf(stderr, "[parity] loading target model %s ...\n", cfg.model_path.c_str());
    llama_model * model_tgt = llama_model_load_from_file(cfg.model_path.c_str(), mparams_tgt);
    if (!model_tgt) {
        std::fprintf(stderr, "[parity] ERROR: failed to load target model\n");
        return 1;
    }

    std::fprintf(stderr, "[parity] loading MTP model %s ...\n", cfg.mtp_path.c_str());
    llama_model * model_dft = llama_model_load_from_file(cfg.mtp_path.c_str(), mparams_dft);
    if (!model_dft) {
        std::fprintf(stderr, "[parity] ERROR: failed to load MTP model\n");
        llama_model_free(model_tgt);
        return 1;
    }

    const llama_vocab * vocab        = llama_model_get_vocab(model_tgt);
    const int32_t       n_vocab      = llama_vocab_n_tokens(vocab);
    const int32_t       n_embd_nextn = llama_model_n_embd_nextn(model_tgt);
    const int32_t       n_embd_dft   = llama_model_n_embd_nextn(model_dft);
    if (n_embd_nextn != n_embd_dft || n_embd_nextn <= 0) {
        std::fprintf(stderr, "[parity] ERROR: n_embd_nextn mismatch tgt=%d dft=%d\n",
                n_embd_nextn, n_embd_dft);
        llama_model_free(model_dft);
        llama_model_free(model_tgt);
        return 1;
    }

    constexpr int32_t N_TOKENS    = 24;
    constexpr int32_t PREFILL_LEN = 20; // pos 0..19 in MTP KV; draft starts at pos 20 with h_target[19]
    constexpr int32_t N_STEPS     = 4;  // pos 20, 21, 22, 23
    constexpr int32_t TOP_K       = 256;

    // Fixed deterministic Qwen4 chat prompt (>= 24 tokens)
    const std::string fixed_prompt =
        "<|im_start|>user\n"
        "Explain how speculative decoding with a multi-token prediction head accelerates "
        "large language model inference without changing the output distribution.\n"
        "<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n";

    auto all_toks = tokenize_text(vocab, fixed_prompt, /*add_special=*/true, /*parse_special=*/true);
    if (static_cast<int32_t>(all_toks.size()) < N_TOKENS) {
        std::fprintf(stderr, "[parity] ERROR: fixed prompt produced only %zu tokens (< %d)\n",
                all_toks.size(), N_TOKENS);
        llama_model_free(model_dft);
        llama_model_free(model_tgt);
        return 1;
    }
    std::vector<int32_t> tokens(N_TOKENS);
    for (int32_t i = 0; i < N_TOKENS; ++i) {
        tokens[static_cast<size_t>(i)] = static_cast<int32_t>(all_toks[static_cast<size_t>(i)]);
    }

    // Target context
    auto cparams_tgt = llama_context_default_params();
    cparams_tgt.n_ctx                 = 512;
    cparams_tgt.n_batch               = 64;
    cparams_tgt.n_ubatch              = 64;
    cparams_tgt.n_seq_max             = 1;
    cparams_tgt.n_outputs_max         = 64;
    cparams_tgt.n_outputs_max_per_seq = 64;
    cparams_tgt.n_threads             = cfg.n_threads;
    cparams_tgt.n_threads_batch       = cfg.n_threads;
    cparams_tgt.flash_attn_type       = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams_tgt.type_k                = GGML_TYPE_F16;
    cparams_tgt.type_v                = GGML_TYPE_F16;
    cparams_tgt.offload_kqv           = true;

    llama_context * ctx_tgt = llama_init_from_model(model_tgt, cparams_tgt);
    if (!ctx_tgt) {
        std::fprintf(stderr, "[parity] ERROR: failed to create target context\n");
        llama_model_free(model_dft);
        llama_model_free(model_tgt);
        return 1;
    }
    llama_set_embeddings_nextn(ctx_tgt, /*value=*/true, /*masked=*/false);

    // MTP context
    auto cparams_dft = llama_context_default_params();
    cparams_dft.ctx_type              = LLAMA_CONTEXT_TYPE_MTP;
    cparams_dft.n_ctx                 = 512;
    cparams_dft.n_batch               = 64;
    cparams_dft.n_ubatch              = 64;
    cparams_dft.n_seq_max             = 1;
    cparams_dft.n_outputs_max         = 64;
    cparams_dft.n_outputs_max_per_seq = 64;
    cparams_dft.n_threads             = cfg.n_threads;
    cparams_dft.n_threads_batch       = cfg.n_threads;
    cparams_dft.flash_attn_type       = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams_dft.type_k                = GGML_TYPE_F16;
    cparams_dft.type_v                = GGML_TYPE_F16;
    cparams_dft.offload_kqv           = true;

    llama_context * ctx_dft = llama_init_from_model(model_dft, cparams_dft);
    if (!ctx_dft) {
        std::fprintf(stderr, "[parity] ERROR: failed to create MTP context\n");
        llama_free(ctx_tgt);
        llama_model_free(model_dft);
        llama_model_free(model_tgt);
        return 1;
    }
    llama_set_embeddings_nextn(ctx_dft, /*value=*/true, /*masked=*/true);

    // 1. Run target prefill on tokens[0..23] -> extract h_target[24, 8192]
    llama_batch_ext * batch_tgt = llama_batch_ext_init(ctx_tgt);
    for (int32_t t = 0; t < N_TOKENS; ++t) {
        int32_t idx = llama_batch_ext_add_token(batch_tgt, 0, tokens[static_cast<size_t>(t)]);
        llama_pos pos = t;
        llama_batch_ext_set_pos(batch_tgt, idx, &pos);
        llama_batch_ext_set_output_logits(batch_tgt, idx, true);
    }
    if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch_tgt) != 0) {
        std::fprintf(stderr, "[parity] ERROR: target prefill failed\n");
        llama_batch_ext_free(batch_tgt);
        llama_free(ctx_dft);
        llama_free(ctx_tgt);
        llama_model_free(model_dft);
        llama_model_free(model_tgt);
        return 1;
    }

    std::vector<float> h_target(static_cast<size_t>(N_TOKENS) * static_cast<size_t>(n_embd_nextn));
    for (int32_t t = 0; t < N_TOKENS; ++t) {
        const float * h_row = llama_get_embeddings_nextn_ith(ctx_tgt, t);
        if (!h_row) {
            std::fprintf(stderr, "[parity] ERROR: null h_nextn at t=%d\n", t);
            return 1;
        }
        std::memcpy(
                h_target.data() + static_cast<size_t>(t) * static_cast<size_t>(n_embd_nextn),
                h_row,
                static_cast<size_t>(n_embd_nextn) * sizeof(float));
    }

    // 2. Catch-up prefill MTP KV cache for positions 0..19 (matching common_speculative_impl_draft_mtp::process):
    //    pos 0: (tokens[0], zeros)
    //    pos t: (tokens[t], h_target[t-1]) for t = 1..19
    std::vector<float> zeros(static_cast<size_t>(n_embd_nextn), 0.0f);
    llama_batch_ext * batch_dft = llama_batch_ext_init(ctx_dft);
    for (int32_t t = 0; t < PREFILL_LEN; ++t) {
        int32_t idx = llama_batch_ext_add_token(batch_dft, 0, tokens[static_cast<size_t>(t)]);
        llama_pos pos = t;
        llama_batch_ext_set_pos(batch_dft, idx, &pos);
        llama_batch_ext_set_output_logits(batch_dft, idx, false);
        const float * h_in = (t == 0)
            ? zeros.data()
            : h_target.data() + static_cast<size_t>(t - 1) * static_cast<size_t>(n_embd_nextn);
        llama_batch_ext_set_embd_state(batch_dft, idx, { h_in, 1, static_cast<size_t>(n_embd_nextn) });
    }
    if (llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_dft) != 0) {
        std::fprintf(stderr, "[parity] ERROR: MTP prefill failed\n");
        return 1;
    }

    // 3. Run 4 sequential MTP draft steps starting from pos=20:
    //    k=0 (pos 20): input (tokens[20], h_target[19]) -> mtp_h_out[0], logits[0]
    //    k=1 (pos 21): input (tokens[21], mtp_h_out[0]) -> mtp_h_out[1], logits[1]
    //    k=2 (pos 22): input (tokens[22], mtp_h_out[1]) -> mtp_h_out[2], logits[2]
    //    k=3 (pos 23): input (tokens[23], mtp_h_out[2]) -> mtp_h_out[3], logits[3]
    std::vector<float>   mtp_h_out(static_cast<size_t>(N_STEPS) * static_cast<size_t>(n_embd_nextn));
    std::vector<int32_t> mtp_top_ids(static_cast<size_t>(N_STEPS) * static_cast<size_t>(TOP_K));
    std::vector<float>   mtp_top_logits(static_cast<size_t>(N_STEPS) * static_cast<size_t>(TOP_K));
    std::vector<LogitItem> scratch;

    for (int32_t k = 0; k < N_STEPS; ++k) {
        llama_batch_ext_clear(batch_dft);
        const int32_t pos_cur = PREFILL_LEN + k; // 20, 21, 22, 23
        const int32_t idx = llama_batch_ext_add_token(batch_dft, 0, tokens[static_cast<size_t>(pos_cur)]);
        llama_pos pos = pos_cur;
        llama_batch_ext_set_pos(batch_dft, idx, &pos);
        llama_batch_ext_set_output_logits(batch_dft, idx, true);

        const float * h_in = (k == 0)
            ? (h_target.data() + static_cast<size_t>(PREFILL_LEN - 1) * static_cast<size_t>(n_embd_nextn))
            : (mtp_h_out.data() + static_cast<size_t>(k - 1) * static_cast<size_t>(n_embd_nextn));
        llama_batch_ext_set_embd_state(batch_dft, idx, { h_in, 1, static_cast<size_t>(n_embd_nextn) });

        if (llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_dft) != 0) {
            std::fprintf(stderr, "[parity] ERROR: MTP draft step k=%d failed\n", k);
            return 1;
        }

        const float * h_out  = llama_get_embeddings_nextn_ith(ctx_dft, 0);
        const float * logits = llama_get_logits_ith(ctx_dft, 0);
        if (!h_out || !logits) {
            std::fprintf(stderr, "[parity] ERROR: null MTP output at k=%d\n", k);
            return 1;
        }

        std::memcpy(
                mtp_h_out.data() + static_cast<size_t>(k) * static_cast<size_t>(n_embd_nextn),
                h_out,
                static_cast<size_t>(n_embd_nextn) * sizeof(float));

        float max_l = 0.0f;
        find_top_k_logits(logits, n_vocab, TOP_K, scratch, max_l);
        for (int32_t j = 0; j < TOP_K; ++j) {
            mtp_top_ids[static_cast<size_t>(k) * TOP_K + static_cast<size_t>(j)]    = scratch[static_cast<size_t>(j)].id;
            mtp_top_logits[static_cast<size_t>(k) * TOP_K + static_cast<size_t>(j)] = scratch[static_cast<size_t>(j)].val;
        }

        std::fprintf(stderr, "[parity] step k=%d (pos=%d tok=%d): top3=(%d: %.3f, %d: %.3f, %d: %.3f)\n",
                k, pos_cur, tokens[static_cast<size_t>(pos_cur)],
                scratch[0].id, scratch[0].val,
                scratch[1].id, scratch[1].val,
                scratch[2].id, scratch[2].val);
    }

    // Write packed binary parity dump
    fs::path out_p(cfg.out_file);
    if (out_p.has_parent_path()) {
        fs::create_directories(out_p.parent_path());
    }
    fs::path bin_path = out_p;
    fs::path json_path = out_p;
    if (out_p.extension() == ".json") {
        bin_path.replace_extension(".bin");
    } else {
        json_path.replace_extension(".json");
    }

    ParityHeader hdr{};
    std::memcpy(hdr.magic, "Q4PAR001", 8);
    hdr.version      = 1;
    hdr.n_tokens     = N_TOKENS;
    hdr.prefill_len  = PREFILL_LEN;
    hdr.n_steps      = N_STEPS;
    hdr.top_k        = TOP_K;
    hdr.n_embd_nextn = static_cast<uint32_t>(n_embd_nextn);
    hdr.n_vocab      = static_cast<uint32_t>(n_vocab);

    std::ofstream ofs(bin_path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        std::fprintf(stderr, "[parity] ERROR: cannot open %s for writing\n", bin_path.c_str());
        return 1;
    }
    ofs.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
    ofs.write(reinterpret_cast<const char *>(tokens.data()),         static_cast<std::streamsize>(tokens.size() * sizeof(int32_t)));
    ofs.write(reinterpret_cast<const char *>(h_target.data()),       static_cast<std::streamsize>(h_target.size() * sizeof(float)));
    ofs.write(reinterpret_cast<const char *>(mtp_h_out.data()),      static_cast<std::streamsize>(mtp_h_out.size() * sizeof(float)));
    ofs.write(reinterpret_cast<const char *>(mtp_top_ids.data()),    static_cast<std::streamsize>(mtp_top_ids.size() * sizeof(int32_t)));
    ofs.write(reinterpret_cast<const char *>(mtp_top_logits.data()), static_cast<std::streamsize>(mtp_top_logits.size() * sizeof(float)));
    ofs.close();

    // Also emit a Schema-1 JSON manifest + sibling raw float32 .bin files directly readable by test_parity.py
    const fs::path base_dir = json_path.parent_path().empty() ? fs::path(".") : json_path.parent_path();
    const std::string stem  = json_path.stem().string();
    auto write_raw_f32 = [&](const std::string & rel_name, const float * ptr, size_t count) {
        std::ofstream f(base_dir / rel_name, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char *>(ptr), static_cast<std::streamsize>(count * sizeof(float)));
    };

    // Prefill h_in: [20, 8192] = [zeros, h_target[0], ..., h_target[18]]
    std::vector<float> prefill_h_in(static_cast<size_t>(PREFILL_LEN) * static_cast<size_t>(n_embd_nextn), 0.0f);
    std::memcpy(
            prefill_h_in.data() + static_cast<size_t>(n_embd_nextn),
            h_target.data(),
            static_cast<size_t>(PREFILL_LEN - 1) * static_cast<size_t>(n_embd_nextn) * sizeof(float));
    const std::string f_prefill_h = stem + "_prefill_h_in.bin";
    write_raw_f32(f_prefill_h, prefill_h_in.data(), prefill_h_in.size());

    const std::string f_step0_h_in = stem + "_step0_h_in.bin";
    write_raw_f32(
            f_step0_h_in,
            h_target.data() + static_cast<size_t>(PREFILL_LEN - 1) * static_cast<size_t>(n_embd_nextn),
            static_cast<size_t>(n_embd_nextn));

    std::ofstream jfs(json_path, std::ios::trunc);
    jfs << std::setprecision(9);
    jfs << "{\n  \"steps\": [\n";
    // Step 0: MTP catch-up prefill (pos 0..19)
    jfs << "    {\n      \"tokens\": [";
    for (int32_t t = 0; t < PREFILL_LEN; ++t) {
        if (t > 0) jfs << ", ";
        jfs << tokens[static_cast<size_t>(t)];
    }
    jfs << "],\n      \"pos\": [";
    for (int32_t t = 0; t < PREFILL_LEN; ++t) {
        if (t > 0) jfs << ", ";
        jfs << t;
    }
    jfs << "],\n      \"h_in\": {\"path\": \"" << f_prefill_h << "\", \"shape\": [" << PREFILL_LEN << ", " << n_embd_nextn << "], \"dtype\": \"float32\"}\n    }";

    // Steps 1..4: sequential draft steps k=0..3 at pos 20..23
    for (int32_t k = 0; k < N_STEPS; ++k) {
        const std::string f_h_out = stem + "_step" + std::to_string(k) + "_h_out.bin";
        write_raw_f32(
                f_h_out,
                mtp_h_out.data() + static_cast<size_t>(k) * static_cast<size_t>(n_embd_nextn),
                static_cast<size_t>(n_embd_nextn));

        const int32_t pos_cur = PREFILL_LEN + k;
        jfs << ",\n    {\n"
            << "      \"tokens\": [" << tokens[static_cast<size_t>(pos_cur)] << "],\n"
            << "      \"pos\": [" << pos_cur << "],\n";
        if (k == 0) {
            jfs << "      \"h_in\": {\"path\": \"" << f_step0_h_in << "\", \"shape\": [1, " << n_embd_nextn << "], \"dtype\": \"float32\"},\n";
        }
        jfs << "      \"h_out\": {\"path\": \"" << f_h_out << "\", \"shape\": [1, " << n_embd_nextn << "], \"dtype\": \"float32\"},\n"
            << "      \"top_ids\": [";
        for (int32_t j = 0; j < TOP_K; ++j) {
            if (j > 0) jfs << ", ";
            jfs << mtp_top_ids[static_cast<size_t>(k) * TOP_K + static_cast<size_t>(j)];
        }
        jfs << "],\n      \"top_logits\": [";
        for (int32_t j = 0; j < TOP_K; ++j) {
            if (j > 0) jfs << ", ";
            jfs << mtp_top_logits[static_cast<size_t>(k) * TOP_K + static_cast<size_t>(j)];
        }
        jfs << "]\n    }";
    }
    jfs << "\n  ]\n}\n";
    jfs.close();

    std::fprintf(stderr, "[parity] wrote %s (%zu bytes) and %s\n",
            bin_path.c_str(), static_cast<size_t>(fs::file_size(bin_path)), json_path.c_str());

    llama_batch_ext_free(batch_dft);
    llama_batch_ext_free(batch_tgt);
    llama_free(ctx_dft);
    llama_free(ctx_tgt);
    llama_model_free(model_dft);
    llama_model_free(model_tgt);
    return 0;
}

// ----------------------------------------------------------------------------
// Mode C: Speculative Acceptance Evaluator (--mode eval)
// ----------------------------------------------------------------------------

struct EvalStats {
    int32_t prompts        = 0;
    int64_t verify_steps   = 0;
    int64_t total_gen      = 0;
    int64_t total_drafted  = 0;
    int64_t total_accepted = 0;
    std::vector<int64_t> pos_drafted;
    std::vector<int64_t> pos_accepted;
};

struct SparseDist {
    std::vector<int32_t> ids;
    std::vector<float>   probs; // normalized over kept support
    float                max_p = 0.0f;
};

// Build a normalized top-k (+ optional top-p) probability distribution at temperature T.
static SparseDist build_sparse_dist(
        const float * logits,
        int32_t n_vocab,
        int32_t top_k,
        float top_p,
        float temp,
        std::vector<LogitItem> & scratch) {
    SparseDist d;
    float max_l = 0.0f;
    find_top_k_logits(logits, n_vocab, top_k, scratch, max_l);

    const double inv_t = 1.0 / std::max(1e-5, static_cast<double>(temp));
    std::vector<double> w(scratch.size());
    double sum = 0.0;
    for (size_t i = 0; i < scratch.size(); ++i) {
        w[i] = std::exp((static_cast<double>(scratch[i].val) - static_cast<double>(max_l)) * inv_t);
        sum += w[i];
    }
    double cum = 0.0;
    double kept_sum = 0.0;
    for (size_t i = 0; i < scratch.size(); ++i) {
        double p = w[i] / sum;
        d.ids.push_back(scratch[i].id);
        d.probs.push_back(static_cast<float>(p));
        kept_sum += p;
        cum += p;
        if (top_p < 0.9999f && cum >= static_cast<double>(top_p)) {
            break;
        }
    }
    if (kept_sum > 0.0) {
        for (float & p : d.probs) p = static_cast<float>(static_cast<double>(p) / kept_sum);
    }
    d.max_p = d.probs.empty() ? 0.0f : d.probs[0];
    return d;
}

static float sparse_prob(const SparseDist & d, int32_t tok_id) {
    for (size_t i = 0; i < d.ids.size(); ++i) {
        if (d.ids[i] == tok_id) return d.probs[i];
    }
    return 0.0f;
}

static int32_t sample_sparse(const SparseDist & d, std::mt19937 & rng) {
    std::uniform_real_distribution<double> u(0.0, 1.0);
    double r = u(rng);
    double acc = 0.0;
    for (size_t i = 0; i < d.ids.size(); ++i) {
        acc += static_cast<double>(d.probs[i]);
        if (r <= acc) return d.ids[i];
    }
    return d.ids.back();
}

static int32_t sample_residual(const SparseDist & p, const SparseDist & q, std::mt19937 & rng) {
    std::vector<double> res(p.ids.size(), 0.0);
    double sum = 0.0;
    for (size_t i = 0; i < p.ids.size(); ++i) {
        double diff = static_cast<double>(p.probs[i]) - static_cast<double>(sparse_prob(q, p.ids[i]));
        if (diff > 0.0) {
            res[i] = diff;
            sum += diff;
        }
    }
    if (sum <= 1e-12) {
        return sample_sparse(p, rng);
    }
    std::uniform_real_distribution<double> u(0.0, sum);
    double r = u(rng);
    double acc = 0.0;
    for (size_t i = 0; i < p.ids.size(); ++i) {
        acc += res[i];
        if (r <= acc) return p.ids[i];
    }
    return p.ids.back();
}

static int32_t argmax_logits(const float * logits, int32_t n_vocab) {
    int32_t best_id = 0;
    float best_v = logits[0];
    for (int32_t v = 1; v < n_vocab; ++v) {
        if (logits[v] > best_v) {
            best_v = logits[v];
            best_id = v;
        }
    }
    return best_id;
}

static std::vector<std::string> default_eval_prompts() {
    return {
        "<|im_start|>user\nWrite a complete Python implementation of a red-black tree with insert and search.\n<|im_end|>\n<|im_start|>assistant\n<think>\n",
        "<|im_start|>user\nExplain in detail how TCP congestion control works, comparing CUBIC and BBR.\n<|im_end|>\n<|im_start|>assistant\n<think>\n",
        "<|im_start|>user\nA Python web service's p99 latency doubled after upgrading from Python 3.11 to 3.12 while p50 stayed flat. List the most likely causes.\n<|im_end|>\n<|im_start|>assistant\n<think>\n",
        "<|im_start|>user\nImplement a thread-safe LRU cache in C++17 with O(1) get and put.\n<|im_end|>\n<|im_start|>assistant\n",
        "<|im_start|>user\nDerive the backpropagation equations for RMSNorm and explain why it stabilizes deep transformers.\n<|im_end|>\n<|im_start|>assistant\n",
        "<|im_start|>user\nSummarize the key differences between speculative decoding with draft models vs multi-token prediction heads.\n<|im_end|>\n<|im_start|>assistant\n",
    };
}

static EvalStats evaluate_mode(
        llama_context * ctx_tgt,
        llama_context * ctx_dft,
        const llama_vocab * vocab,
        int32_t n_vocab,
        int32_t n_embd_nextn,
        const std::vector<std::vector<llama_token>> & prompt_toks_list,
        const Config & cfg,
        bool probabilistic) {
    EvalStats st;
    st.pos_drafted.assign(static_cast<size_t>(cfg.n_draft), 0);
    st.pos_accepted.assign(static_cast<size_t>(cfg.n_draft), 0);

    llama_batch_ext * batch_tgt = llama_batch_ext_init(ctx_tgt);
    llama_batch_ext * batch_dft = llama_batch_ext_init(ctx_dft);

    std::vector<float> zeros(static_cast<size_t>(n_embd_nextn), 0.0f);
    std::vector<float> pending_h(static_cast<size_t>(n_embd_nextn), 0.0f);
    std::vector<float> old_pending_h(static_cast<size_t>(n_embd_nextn), 0.0f);
    std::vector<float> draft_h_cur(static_cast<size_t>(n_embd_nextn), 0.0f);
    std::vector<float> verify_h;
    std::vector<LogitItem> scratch;

    std::mt19937 rng_tgt(cfg.seed);
    std::mt19937 rng_dft(cfg.seed ^ 0x85ebca6bu);
    std::uniform_real_distribution<double> uni(0.0, 1.0);

    for (size_t pi = 0; pi < prompt_toks_list.size(); ++pi) {
        const auto & prompt = prompt_toks_list[pi];
        if (prompt.size() < 4) continue;
        const int32_t P = static_cast<int32_t>(prompt.size());

        llama_memory_clear(llama_get_memory(ctx_tgt), true);
        llama_memory_clear(llama_get_memory(ctx_dft), true);

        // 1. Target prefill on prompt[0..P-1]
        llama_batch_ext_clear(batch_tgt);
        for (int32_t t = 0; t < P; ++t) {
            int32_t idx = llama_batch_ext_add_token(batch_tgt, 0, prompt[static_cast<size_t>(t)]);
            llama_pos pos = t;
            llama_batch_ext_set_pos(batch_tgt, idx, &pos);
            llama_batch_ext_set_output_logits(batch_tgt, idx, t == P - 1);
        }
        if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch_tgt) != 0) {
            std::fprintf(stderr, "[eval] WARN: target prefill failed on prompt %zu\n", pi);
            continue;
        }

        // Copy prompt h_target[0..P-1]
        std::vector<float> h_prompt(static_cast<size_t>(P) * static_cast<size_t>(n_embd_nextn));
        for (int32_t t = 0; t < P; ++t) {
            const float * hr = llama_get_embeddings_nextn_ith(ctx_tgt, t);
            std::memcpy(
                    h_prompt.data() + static_cast<size_t>(t) * static_cast<size_t>(n_embd_nextn),
                    hr,
                    static_cast<size_t>(n_embd_nextn) * sizeof(float));
        }
        std::memcpy(
                pending_h.data(),
                h_prompt.data() + static_cast<size_t>(P - 1) * static_cast<size_t>(n_embd_nextn),
                static_cast<size_t>(n_embd_nextn) * sizeof(float));

        // Sample first generated token id_last from target logits at P-1
        const float * init_logits = llama_get_logits_ith(ctx_tgt, P - 1);
        llama_token id_last = probabilistic
            ? sample_sparse(build_sparse_dist(init_logits, n_vocab, 20, 0.95f, 1.0f, scratch), rng_tgt)
            : argmax_logits(init_logits, n_vocab);

        // 2. MTP catch-up prefill on prompt[0..P-1]
        llama_batch_ext_clear(batch_dft);
        for (int32_t t = 0; t < P; ++t) {
            int32_t idx = llama_batch_ext_add_token(batch_dft, 0, prompt[static_cast<size_t>(t)]);
            llama_pos pos = t;
            llama_batch_ext_set_pos(batch_dft, idx, &pos);
            llama_batch_ext_set_output_logits(batch_dft, idx, false);
            const float * h_in = (t == 0)
                ? zeros.data()
                : (h_prompt.data() + static_cast<size_t>(t - 1) * static_cast<size_t>(n_embd_nextn));
            llama_batch_ext_set_embd_state(batch_dft, idx, { h_in, 1, static_cast<size_t>(n_embd_nextn) });
        }
        if (llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_dft) != 0) {
            std::fprintf(stderr, "[eval] WARN: MTP prefill failed on prompt %zu\n", pi);
            continue;
        }

        int32_t cur_pos = P;
        int32_t gen = 1;
        ++st.prompts;

        while (gen < cfg.max_tokens && !llama_vocab_is_eog(vocab, id_last)) {
            const int32_t pos0 = cur_pos;
            old_pending_h = pending_h;

            // 3. Draft up to cfg.n_draft tokens on MTP
            std::vector<llama_token> draft_toks;
            std::vector<SparseDist>  draft_qs;
            draft_toks.reserve(static_cast<size_t>(cfg.n_draft));
            draft_qs.reserve(static_cast<size_t>(cfg.n_draft));

            llama_token cur_tok = id_last;
            draft_h_cur = pending_h;

            for (int32_t i = 0; i < cfg.n_draft; ++i) {
                llama_batch_ext_clear(batch_dft);
                int32_t idx = llama_batch_ext_add_token(batch_dft, 0, cur_tok);
                llama_pos pos = pos0 + i;
                llama_batch_ext_set_pos(batch_dft, idx, &pos);
                llama_batch_ext_set_output_logits(batch_dft, idx, true);
                llama_batch_ext_set_embd_state(batch_dft, idx, { draft_h_cur.data(), 1, static_cast<size_t>(n_embd_nextn) });

                if (llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_dft) != 0) {
                    break;
                }

                const float * d_logits = llama_get_logits_ith(ctx_dft, 0);
                // Matches spec_retune / common_speculative_impl_draft_mtp: top_k=10, temp=1.0, p_min check on max_p
                SparseDist q = build_sparse_dist(d_logits, n_vocab, 10, 1.0f, 1.0f, scratch);
                if (q.max_p < cfg.p_min) {
                    break;
                }
                llama_token d_id = probabilistic ? sample_sparse(q, rng_dft) : q.ids[0];
                draft_toks.push_back(d_id);
                draft_qs.push_back(std::move(q));

                if (i + 1 < cfg.n_draft) {
                    const float * h_row = llama_get_embeddings_nextn_ith(ctx_dft, 0);
                    std::memcpy(draft_h_cur.data(), h_row, static_cast<size_t>(n_embd_nextn) * sizeof(float));
                    cur_tok = d_id;
                }
            }

            // 4. Target verify batch: [id_last, draft_toks[0..d-1]] at pos0 .. pos0+d
            const int32_t d = static_cast<int32_t>(draft_toks.size());
            llama_batch_ext_clear(batch_tgt);
            for (int32_t i = 0; i <= d; ++i) {
                llama_token tok = (i == 0) ? id_last : draft_toks[static_cast<size_t>(i - 1)];
                int32_t idx = llama_batch_ext_add_token(batch_tgt, 0, tok);
                llama_pos pos = pos0 + i;
                llama_batch_ext_set_pos(batch_tgt, idx, &pos);
                llama_batch_ext_set_output_logits(batch_tgt, idx, true);
            }
            if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch_tgt) != 0) {
                std::fprintf(stderr, "[eval] WARN: target verify failed\n");
                break;
            }

            // Save target verify h rows [0..d]
            verify_h.resize(static_cast<size_t>(d + 1) * static_cast<size_t>(n_embd_nextn));
            for (int32_t i = 0; i <= d; ++i) {
                const float * hr = llama_get_embeddings_nextn_ith(ctx_tgt, i);
                std::memcpy(
                        verify_h.data() + static_cast<size_t>(i) * static_cast<size_t>(n_embd_nextn),
                        hr,
                        static_cast<size_t>(n_embd_nextn) * sizeof(float));
            }

            // 5. Exact acceptance check (greedy or Leviathan et al. rejection sampling)
            int32_t n_accepted = 0;
            llama_token next_tok = LLAMA_TOKEN_NULL;
            bool rejected = false;

            for (int32_t i = 0; i < d; ++i) {
                ++st.pos_drafted[static_cast<size_t>(i)];
                const float * t_logits = llama_get_logits_ith(ctx_tgt, i);
                if (!probabilistic) {
                    const llama_token t_best = argmax_logits(t_logits, n_vocab);
                    if (t_best == draft_toks[static_cast<size_t>(i)]) {
                        ++n_accepted;
                        ++st.pos_accepted[static_cast<size_t>(i)];
                    } else {
                        next_tok = t_best;
                        rejected = true;
                        break;
                    }
                } else {
                    SparseDist p = build_sparse_dist(t_logits, n_vocab, 20, 0.95f, 1.0f, scratch);
                    const llama_token cand = draft_toks[static_cast<size_t>(i)];
                    const float p_c = sparse_prob(p, cand);
                    const float q_c = sparse_prob(draft_qs[static_cast<size_t>(i)], cand);
                    const double alpha = (q_c > 0.0f) ? std::min(1.0, static_cast<double>(p_c) / static_cast<double>(q_c)) : 0.0;
                    if (uni(rng_tgt) < alpha) {
                        ++n_accepted;
                        ++st.pos_accepted[static_cast<size_t>(i)];
                    } else {
                        next_tok = sample_residual(p, draft_qs[static_cast<size_t>(i)], rng_tgt);
                        rejected = true;
                        break;
                    }
                }
            }

            if (!rejected) {
                const float * bonus_logits = llama_get_logits_ith(ctx_tgt, d);
                next_tok = probabilistic
                    ? sample_sparse(build_sparse_dist(bonus_logits, n_vocab, 20, 0.95f, 1.0f, scratch), rng_tgt)
                    : argmax_logits(bonus_logits, n_vocab);
            }

            ++st.verify_steps;
            st.total_drafted  += d;
            st.total_accepted += n_accepted;
            st.total_gen      += (n_accepted + 1);
            gen               += (n_accepted + 1);

            // Roll back rejected tokens on target (uses recurrent-state snapshot via n_rs_seq)
            if (n_accepted < d) {
                if (!llama_memory_seq_rm(llama_get_memory(ctx_tgt), 0, pos0 + n_accepted + 1, -1)) {
                    std::fprintf(stderr, "[eval] WARN: target seq_rm failed at pos=%d\n", pos0 + n_accepted + 1);
                    break;
                }
            }

            // Re-sync MTP KV cache on [pos0 .. pos0 + n_accepted] with true target hidden states
            llama_memory_seq_rm(llama_get_memory(ctx_dft), 0, pos0, -1);
            llama_batch_ext_clear(batch_dft);
            for (int32_t i = 0; i <= n_accepted; ++i) {
                llama_token tok = (i == 0) ? id_last : draft_toks[static_cast<size_t>(i - 1)];
                int32_t idx = llama_batch_ext_add_token(batch_dft, 0, tok);
                llama_pos pos = pos0 + i;
                llama_batch_ext_set_pos(batch_dft, idx, &pos);
                llama_batch_ext_set_output_logits(batch_dft, idx, false);
                const float * h_in = (i == 0)
                    ? old_pending_h.data()
                    : (verify_h.data() + static_cast<size_t>(i - 1) * static_cast<size_t>(n_embd_nextn));
                llama_batch_ext_set_embd_state(batch_dft, idx, { h_in, 1, static_cast<size_t>(n_embd_nextn) });
            }
            if (llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_dft) != 0) {
                break;
            }

            // Next pending_h is verify_h[n_accepted]
            std::memcpy(
                    pending_h.data(),
                    verify_h.data() + static_cast<size_t>(n_accepted) * static_cast<size_t>(n_embd_nextn),
                    static_cast<size_t>(n_embd_nextn) * sizeof(float));

            cur_pos = pos0 + n_accepted + 1;
            id_last = next_tok;

            // Stop if any accepted draft token was EOG
            bool hit_eog = false;
            for (int32_t i = 0; i < n_accepted; ++i) {
                if (llama_vocab_is_eog(vocab, draft_toks[static_cast<size_t>(i)])) {
                    hit_eog = true;
                    break;
                }
            }
            if (hit_eog) break;
        }
    }

    llama_batch_ext_free(batch_dft);
    llama_batch_ext_free(batch_tgt);
    return st;
}

static std::string eval_stats_to_json(const EvalStats & s) {
    auto safe_div = [](double a, double b) -> double { return (b > 0.0) ? (a / b) : 0.0; };
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4);
    oss << "{"
        << "\"prompts\":" << s.prompts << ","
        << "\"verify_steps\":" << s.verify_steps << ","
        << "\"total_generated\":" << s.total_gen << ","
        << "\"total_drafted\":" << s.total_drafted << ","
        << "\"total_accepted\":" << s.total_accepted << ","
        << "\"accept_rate\":" << safe_div(static_cast<double>(s.total_accepted), static_cast<double>(s.total_drafted)) << ","
        << "\"mean_drafted_per_step\":" << safe_div(static_cast<double>(s.total_drafted), static_cast<double>(s.verify_steps)) << ","
        << "\"mean_accepted_per_step\":" << safe_div(static_cast<double>(s.total_accepted), static_cast<double>(s.verify_steps)) << ","
        << "\"mean_tokens_per_step\":" << safe_div(static_cast<double>(s.total_gen), static_cast<double>(s.verify_steps)) << ","
        << "\"pos_accept_rate\":[";
    for (size_t i = 0; i < s.pos_drafted.size(); ++i) {
        if (i > 0) oss << ",";
        oss << safe_div(static_cast<double>(s.pos_accepted[i]), static_cast<double>(s.pos_drafted[i]));
    }
    oss << "]}";
    return oss.str();
}

static int run_eval(const Config & cfg) {
    if (cfg.model_path.empty() || cfg.mtp_path.empty()) {
        std::fprintf(stderr, "[eval] ERROR: -m and -md are required\n");
        return 1;
    }

    auto mparams_tgt = llama_model_default_params();
    mparams_tgt.n_gpu_layers = cfg.n_gpu_layers;
    mparams_tgt.load_mtp     = false;
    mparams_tgt.lazy_mode    = LLAMA_LAZY_MODE_OFF;

    auto mparams_dft = llama_model_default_params();
    mparams_dft.n_gpu_layers = cfg.n_gpu_layers;
    mparams_dft.load_mtp     = true;
    mparams_dft.lazy_mode    = LLAMA_LAZY_MODE_OFF;

    llama_model * model_tgt = llama_model_load_from_file(cfg.model_path.c_str(), mparams_tgt);
    if (!model_tgt) {
        std::fprintf(stderr, "[eval] ERROR: failed to load target model\n");
        return 1;
    }
    llama_model * model_dft = llama_model_load_from_file(cfg.mtp_path.c_str(), mparams_dft);
    if (!model_dft) {
        std::fprintf(stderr, "[eval] ERROR: failed to load MTP model\n");
        llama_model_free(model_tgt);
        return 1;
    }

    const llama_vocab * vocab        = llama_model_get_vocab(model_tgt);
    const int32_t       n_vocab      = llama_vocab_n_tokens(vocab);
    const int32_t       n_embd_nextn = llama_model_n_embd_nextn(model_tgt);

    // Load prompts
    std::vector<std::string> raw_prompts;
    if (!cfg.input_jsonl.empty()) {
        std::ifstream ifs(cfg.input_jsonl);
        std::string line, txt;
        while (std::getline(ifs, line) && static_cast<int32_t>(raw_prompts.size()) < cfg.n_prompts) {
            if (extract_json_string_field(line, "prompt", txt) ||
                extract_json_string_field(line, "text", txt)) {
                if (txt.size() >= 16) raw_prompts.push_back(txt);
            }
        }
    } else {
        raw_prompts = default_eval_prompts();
    }

    // Tokenize prompts and cap prompt length to 256 tokens (leaving plenty of room for generation)
    std::vector<std::vector<llama_token>> prompt_toks;
    for (const auto & s : raw_prompts) {
        auto toks = tokenize_text(vocab, s, /*add_special=*/true, /*parse_special=*/true);
        if (toks.size() > 256) toks.resize(256);
        if (toks.size() >= 8) prompt_toks.push_back(std::move(toks));
    }

    const uint32_t ctx_len = static_cast<uint32_t>(std::max(1024, 256 + cfg.max_tokens + 64));

    auto cparams_tgt = llama_context_default_params();
    cparams_tgt.n_ctx                 = ctx_len;
    cparams_tgt.n_batch               = 512;
    cparams_tgt.n_ubatch              = 512;
    cparams_tgt.n_seq_max             = 1;
    cparams_tgt.n_rs_seq              = static_cast<uint32_t>(std::max(8, cfg.n_draft + 2)); // hybrid recurrent rollback!
    cparams_tgt.n_outputs_max         = static_cast<uint32_t>(cfg.n_draft + 2);
    cparams_tgt.n_outputs_max_per_seq = static_cast<uint32_t>(cfg.n_draft + 2);
    cparams_tgt.n_threads             = cfg.n_threads;
    cparams_tgt.n_threads_batch       = cfg.n_threads;
    cparams_tgt.flash_attn_type       = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams_tgt.type_k                = GGML_TYPE_F16;
    cparams_tgt.type_v                = GGML_TYPE_F16;
    cparams_tgt.offload_kqv           = true;

    llama_context * ctx_tgt = llama_init_from_model(model_tgt, cparams_tgt);
    if (!ctx_tgt) {
        std::fprintf(stderr, "[eval] ERROR: failed to init target context\n");
        llama_model_free(model_dft);
        llama_model_free(model_tgt);
        return 1;
    }
    llama_set_embeddings_nextn(ctx_tgt, /*value=*/true, /*masked=*/false);

    auto cparams_dft = llama_context_default_params();
    cparams_dft.ctx_type              = LLAMA_CONTEXT_TYPE_MTP;
    cparams_dft.n_ctx                 = ctx_len;
    cparams_dft.n_batch               = 512;
    cparams_dft.n_ubatch              = 512;
    cparams_dft.n_seq_max             = 1;
    cparams_dft.n_rs_seq              = 0;
    cparams_dft.n_outputs_max         = static_cast<uint32_t>(cfg.n_draft + 2);
    cparams_dft.n_outputs_max_per_seq = static_cast<uint32_t>(cfg.n_draft + 2);
    cparams_dft.n_threads             = cfg.n_threads;
    cparams_dft.n_threads_batch       = cfg.n_threads;
    cparams_dft.flash_attn_type       = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams_dft.type_k                = GGML_TYPE_F16;
    cparams_dft.type_v                = GGML_TYPE_F16;
    cparams_dft.offload_kqv           = true;

    llama_context * ctx_dft = llama_init_from_model(model_dft, cparams_dft);
    if (!ctx_dft) {
        std::fprintf(stderr, "[eval] ERROR: failed to init MTP context\n");
        llama_free(ctx_tgt);
        llama_model_free(model_dft);
        llama_model_free(model_tgt);
        return 1;
    }
    llama_set_embeddings_nextn(ctx_dft, /*value=*/true, /*masked=*/true);

    std::fprintf(stderr, "[eval] evaluating %zu prompts (max_tokens=%d, n_draft=%d, p_min=%.2f)...\n",
            prompt_toks.size(), cfg.max_tokens, cfg.n_draft, cfg.p_min);

    EvalStats greedy = evaluate_mode(ctx_tgt, ctx_dft, vocab, n_vocab, n_embd_nextn, prompt_toks, cfg, /*probabilistic=*/false);
    EvalStats prob   = evaluate_mode(ctx_tgt, ctx_dft, vocab, n_vocab, n_embd_nextn, prompt_toks, cfg, /*probabilistic=*/true);

    std::ostringstream out_json;
    out_json << "{"
             << "\"mtp_model\":\"" << cfg.mtp_path << "\","
             << "\"n_draft\":" << cfg.n_draft << ","
             << "\"p_min\":" << cfg.p_min << ","
             << "\"max_tokens\":" << cfg.max_tokens << ","
             << "\"greedy\":" << eval_stats_to_json(greedy) << ","
             << "\"probabilistic\":" << eval_stats_to_json(prob)
             << "}\n";

    const std::string json_str = out_json.str();
    std::fputs(json_str.c_str(), stdout);
    std::fflush(stdout);

    if (!cfg.out_file.empty()) {
        std::ofstream ofs(cfg.out_file, std::ios::trunc);
        ofs << json_str;
    }

    llama_free(ctx_dft);
    llama_free(ctx_tgt);
    llama_model_free(model_dft);
    llama_model_free(model_tgt);
    return 0;
}

// ----------------------------------------------------------------------------
// Entry point
// ----------------------------------------------------------------------------

int main(int argc, char ** argv) {
    // Always disable approximate 1-bit LM-head shortlist during teacher extraction / parity / eval
    // so llama_get_logits_ith() returns exact full-vocab logits.
    unsetenv("LLAMA_OUTPUT_SHORTLIST_K");

    Config cfg;
    if (!parse_args(argc, argv, cfg)) {
        print_usage(argv[0]);
        return 2;
    }
    g_verbose = cfg.verbose;

    llama_log_set(llama_log_cb, nullptr);
    llama_backend_init();

    int rc = 0;
    if (cfg.mode == "extract") {
        rc = run_extract(cfg);
    } else if (cfg.mode == "parity") {
        rc = run_parity(cfg);
    } else if (cfg.mode == "eval") {
        rc = run_eval(cfg);
    } else {
        std::fprintf(stderr, "Unknown --mode: %s (expected extract | parity | eval)\n", cfg.mode.c_str());
        rc = 2;
    }

    llama_backend_free();
    return rc;
}
