// Native N1X entry points for the pinned GGUF backend.
#include "working_set.hpp"
#include <ggml-backend.h>
#include <llama.h>
#include <algorithm>
#include <charconv>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

int llama_server(int argc, char **argv);
int llama_cli(int argc, char **argv);

static bool positive_int(const char *text, int &value) {
    const char *end = text + std::strlen(text);
    auto parsed = std::from_chars(text, end, value);
    return parsed.ec == std::errc{} && parsed.ptr == end && value > 0;
}

static int serve(std::vector<std::string> &options, bool one_shot = false) {
    for (const char *setting : {"LLAMA_ARG_TOOLS", "LLAMA_ARG_AGENT", "LLAMA_ARG_UI_MCP_PROXY",
                                "LLAMA_ARG_MCP_SERVERS_CONFIG", "LLAMA_ARG_MCP_SERVERS_JSON"})
        _putenv_s(setting, "");
    std::vector<char *> args;
    for (auto &option : options) args.push_back(option.data());
    args.push_back(nullptr);
    // Windows may charge driver allocations outside the process working set.
    std::thread([] {
        for (;;) {
            MEMORYSTATUSEX mem{sizeof(mem)};
            if (GlobalMemoryStatusEx(&mem) && (mem.ullAvailPhys < (2ULL << 30) || mem.ullAvailPageFile < (2ULL << 30))) {
                fprintf(stderr, "ds4: stopping resident model at the 2 GiB Windows memory floor\n");
                fflush(stderr);
                TerminateProcess(GetCurrentProcess(), 2);
            }
            Sleep(100);
        }
    }).detach();
    return (one_shot ? llama_cli : llama_server)(static_cast<int>(options.size()), args.data());
}

// The Rust profile parser supplies the checked paths and native arguments.
// Terminate with the owning Rust process even if it is stopped during load.
static bool watch_owner(const char *pid) {
    int parent;
    if (!positive_int(pid, parent)) return false;
    HANDLE owner = OpenProcess(SYNCHRONIZE, FALSE, static_cast<DWORD>(parent));
    if (!owner) return false;
    std::thread([owner] {
        if (WaitForSingleObject(owner, INFINITE) == WAIT_OBJECT_0)
            TerminateProcess(GetCurrentProcess(), 0);
        CloseHandle(owner);
    }).detach();
    return true;
}

static int serve_profile(int argc, char **argv) {
    if (argc < 4 || !watch_owner(argv[2])) return 2;
    n1x_working_set working_set;
    if (!working_set.apply()) return 1;
    std::vector<std::string> options = {argv[0]};
    // Only expose the options the Rust hosts emit. Operator paths and prompt
    // text are values, including when their first character is a dash.
    static const std::vector<std::string> value_flags = {
        "-m", "-md", "--spec-type", "--spec-draft-n-max", "-ngl", "-ot", "-fa", "-ctk", "-ctv",
        "--device", "--spec-draft-ngl", "--alias", "--host", "--port", "-c", "-np",
        "--kv-unified-per-slot", "-t", "-b", "-ub", "--fit", "--load-mode", "--cors-origins",
        "--timeout", "-n", "--temp", "--top-p", "--min-p", "--seed", "--reasoning", "--system-prompt", "-p", "--chat-template-kwargs",
    };
    static const std::vector<std::string> switches = {
        "--kv-unified", "--no-repack", "--cache-prompt", "--jinja", "--offline", "--no-warmup",
        "--no-ui", "--simple-io", "--no-display-prompt", "--single-turn", "--no-reasoning-preserve",
    };
    for (int i = 3; i < argc; ++i) {
        const std::string flag = argv[i];
        options.push_back(flag);
        if (std::find(switches.begin(), switches.end(), flag) != switches.end()) continue;
        if (std::find(value_flags.begin(), value_flags.end(), flag) == value_flags.end() || i + 1 == argc) {
            fprintf(stderr, "invalid native profile argument %s\n", flag.c_str());
            return 2;
        }
        options.emplace_back(argv[++i]);
    }
    return serve(options, std::string(argv[1]) == "--native-one-shot");
}

int main(int argc, char **argv) {
    if (argc > 1 && (std::string(argv[1]) == "--native-profile" || std::string(argv[1]) == "--native-one-shot")) return serve_profile(argc, argv);
    if (argc > 2 && std::string(argv[1]) == "--ds41f") {
        if (!watch_owner(argv[2])) return 2;
        argc -= 2;
        argv += 2;
    }
    if ((argc != 5 && argc != 6) || (std::string(argv[2]) != "cuda" && std::string(argv[2]) != "cpu")) {
        fprintf(stderr, "usage: ds4-gguf-server MODEL cuda|cpu CONTEXT_PER_SLOT PORT [MAX_SEQS]\n");
        return 2;
    }
    // The fourth 250K slot costs about 2 GiB even when idle.
    int context = 0, slots = 3;
    if (!positive_int(argv[3], context) || (argc == 6 && !positive_int(argv[5], slots)) ||
        static_cast<size_t>(slots) > llama_max_parallel_sequences() || context > INT_MAX / slots) {
        fprintf(stderr, "invalid context per slot or number of slots\n");
        return 2;
    }
    if (const char *policy = std::getenv("DS4_N1X_SEED_EXPERTS")) {
        if (std::strcmp(policy, "0") && std::strcmp(policy, "1") && std::strcmp(policy, "equal") &&
            std::strcmp(policy, "learned") && std::strcmp(policy, "two-stage")) {
            fprintf(stderr, "DS4_N1X_SEED_EXPERTS accepts 0, 1, equal, learned or two-stage\n");
            return 2;
        }
    }
    if (const char *policy = std::getenv("DS4_N1X_KV_POLICY")) {
        if (std::strcmp(policy, "oldest") && std::strcmp(policy, "adaptive")) {
            fprintf(stderr, "DS4_N1X_KV_POLICY accepts oldest or adaptive\n");
            return 2;
        }
    }
    if (const char *inspect = std::getenv("DS4_N1X_INSPECT_PROMPT")) {
        if (std::strcmp(inspect, "0") && std::strcmp(inspect, "1")) {
            fprintf(stderr, "DS4_N1X_INSPECT_PROMPT accepts 0 or 1\n");
            return 2;
        }
    }
    const bool cuda = std::string(argv[2]) == "cuda";
    int batch_rows = cuda ? 2048 : 1024;
    if (const char *rows = std::getenv("DS4_N1X_PREFILL_ROWS")) {
        if (!cuda || !positive_int(rows, batch_rows) ||
            (batch_rows != 1024 && batch_rows != 2048 && batch_rows != 4096 && batch_rows != 8192 && batch_rows != 16384)) {
            fprintf(stderr, "DS4_N1X_PREFILL_ROWS requires CUDA and 1024, 2048, 4096, 8192 or 16384 rows\n");
            return 2;
        }
    }
    if (const char *target = std::getenv("DS4_N1X_PREFILL_TARGET_MS")) {
        int ms;
        if (!cuda || !positive_int(target, ms)) {
            fprintf(stderr, "DS4_N1X_PREFILL_TARGET_MS requires CUDA and a positive millisecond budget\n");
            return 2;
        }
    }
    n1x_working_set working_set;
    if (!working_set.apply()) return 1;
    // The long-context prefill graph reserves scratch for every sequence.
    // Keep its row budget bounded as aggregate context grows beyond 1M.
    const int total_ctx = context * slots;
    // A 16K graph at 1M aggregate context exceeded the N1X device budget.
    // Bound its rows x context to the tested 8K-at-1M envelope.
    const int ubatch_limit = cuda ? std::min<int>(batch_rows, total_ctx > (1 << 19) ? 8192 : 16384) : 512;
    const int ubatch = std::min<int64_t>(ubatch_limit,
            std::max<int64_t>(slots, (int64_t(ubatch_limit) << 20) / total_ctx));
    // Pair two target tiles without widening either model's arithmetic.
    const char * sweep = std::getenv("DS4_N1X_LAYER_SWEEP");
    const char * draft = std::getenv("LLAMA_ARG_SPEC_TYPE");
    const bool eligible = cuda && ubatch_limit == 2048 && ubatch == ubatch_limit && draft && !std::strcmp(draft, "draft-dspark") &&
        !std::getenv("DS4_N1X_TRACE_ROUTES") && !std::getenv("LLAMA_MOE_CACHE_TRACE") &&
        !std::getenv("LLAMA_ARG_N_CPU_MOE") && !std::getenv("DS4_N1X_PREFILL_TARGET_MS");
    if (sweep && std::strcmp(sweep, "0") && std::strcmp(sweep, "1")) {
        fprintf(stderr, "DS4_N1X_LAYER_SWEEP accepts 0 or 1\n");
        return 2;
    }
    const bool pair = eligible && (sweep ? *sweep == '1' : slots == 3 && context == 250000);
    _putenv_s("DS4_N1X_LAYER_SWEEP", pair ? "1" : "0");
    // Only this sidecar's 128-row history and anchor were qualified.
    const char * model = std::getenv("LLAMA_ARG_SPEC_DRAFT_MODEL");
    const char * rows = std::getenv("DS4_N1X_DECODER_ROWS");
    if (rows && std::strcmp(rows, "0") && std::strcmp(rows, "1")) {
        fprintf(stderr, "DS4_N1X_DECODER_ROWS accepts 0 or 1\n");
        return 2;
    }
    const std::string path = model ? model : "";
    const bool dspark1017 = pair && path.substr(path.find_last_of("/\\") + 1) == "dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf";
    if (!dspark1017) {
        _putenv_s("DS4_N1X_DECODER_ROWS", "0");
    }
    const char *predict = std::getenv("DS4_N1X_PREDICT_EXPERTS");
    if (predict && std::strcmp(predict, "0") && std::strcmp(predict, "1")) {
        fprintf(stderr, "DS4_N1X_PREDICT_EXPERTS accepts 0 or 1\n");
        return 2;
    }
    const bool tuned = dspark1017 && slots == 3 && context == 250000;
    const char * adaptive = std::getenv("DS4_N1X_ADAPTIVE_CACHE");
    if (adaptive && std::strcmp(adaptive, "0") && std::strcmp(adaptive, "1")) {
        fprintf(stderr, "DS4_N1X_ADAPTIVE_CACHE accepts 0 or 1\n");
        return 2;
    }
    if (const char *balance = std::getenv("DS4_N1X_BANK_BALANCE")) {
        if (std::strcmp(balance, "0") && std::strcmp(balance, "1")) {
            fprintf(stderr, "DS4_N1X_BANK_BALANCE accepts 0 or 1\n");
            return 2;
        }
    }
    // Explicit cache budgets stay fixed, including benchmark controls.
    const bool auto_banks = tuned && (!adaptive || *adaptive == '1') &&
        !std::getenv("LLAMA_ARG_MOE_CACHE_MIB") && !std::getenv("CUDA_VISIBLE_DEVICES");
    _putenv_s("DS4_N1X_AUTO_BANKS", auto_banks ? "1" : "0");
    const bool ahead = tuned && (!predict || *predict == '1');
    _putenv_s("DS4_N1X_PREDICT_EXPERTS", ahead ? "1" : "0");
    const char * width = std::getenv("DS4_N1X_SWEEP_TILES");
    if (width && std::strcmp(width, "2") && std::strcmp(width, "4")) {
        fprintf(stderr, "DS4_N1X_SWEEP_TILES accepts 2 or 4\n");
        return 2;
    }
    // Only widen the scheduling budget. Keep attention and FFN tiles at 2048.
    const int tiles = tuned && (!width || *width == '4') ? 4 : 2;
    const char * join = std::getenv("DS4_N1X_CHECKPOINT_SWEEP");
    if (join && std::strcmp(join, "0") && std::strcmp(join, "1")) {
        fprintf(stderr, "DS4_N1X_CHECKPOINT_SWEEP accepts 0 or 1\n");
        return 2;
    }
    // Reserve the extra tile only for the qualified adaptive profile.
    const bool checkpoint = auto_banks && tiles == 4 && (!join || *join == '1');
    _putenv_s("DS4_N1X_CHECKPOINT_SWEEP", checkpoint ? "1" : "0");
    const char * gate = std::getenv("DS4_N1X_EARLY_GATE");
    if (gate && std::strcmp(gate, "0") && std::strcmp(gate, "1")) {
        fprintf(stderr, "DS4_N1X_EARLY_GATE accepts 0 or 1\n");
        return 2;
    }
    const bool early_gate = auto_banks && ahead && (!gate || *gate == '1');
    _putenv_s("DS4_N1X_EARLY_GATE", early_gate ? "1" : "0");
    const int logical = pair ? (tiles + checkpoint) * ubatch : (cuda ? ubatch_limit : batch_rows);
    std::vector<std::string> options = {
        argv[0], "-m", argv[1], "--host", "127.0.0.1", "--port", argv[4],
        "--alias", "DeepSeek-V4.1-Flash-1017-unsloth-UD-IQ2_XXS",
        "-c", std::to_string(total_ctx), "-np", std::to_string(slots), "--no-kv-unified",
        "-t", "12", "-b", std::to_string(logical), "-ub", std::to_string(ubatch),
        "--fit", "off", "--no-host", "--no-repack", "--load-mode", "mmap", "--lazy-mode", "on",
        "--cache-prompt", "--no-cache-idle-slots", "--ctx-checkpoints", "4", "--checkpoint-min-step", "512",
        "--jinja", "--reasoning", "off", "--no-warmup", "--offline", "--no-ui",
        "--cors-origins", "localhost", "--timeout", "3600",
    };
    if (cuda) {
        // Both ds41f launchers use this path. An explicit zero keeps every proposal.
        const char * spec = std::getenv("LLAMA_ARG_SPEC_TYPE");
        if (spec && std::strcmp(spec, "draft-dspark") == 0 &&
                !GetEnvironmentVariableA("LLAMA_ARG_SPEC_DRAFT_P_MIN", nullptr, 0)) {
            options.insert(options.end(), {"--spec-draft-p-min", "0.55"});
        }
        fprintf(stderr, "ds41: requested prefill cap %d, logical batch %d, microbatch %d rows\n",
                batch_rows, logical, ubatch);
    }
    if (!GetEnvironmentVariableA("LLAMA_ARG_CACHE_RAM", nullptr, 0)) {
        options.insert(options.end(), {"--cache-ram", "0"});
    }
    if (cuda) {
        char io[2]{};
        const DWORD length = GetEnvironmentVariableA("DS4_N1X_DIRECT_EXPERT_IO", io, sizeof(io));
        const bool direct = length != 1 || io[0] != '0';
        if (length == 0) _putenv_s("DS4_N1X_DIRECT_EXPERT_IO", "1");
        // Retain frequently routed experts across prompt microbatches in the existing GPU cache.
        if (direct && !std::getenv("DS4_N1X_SEED_EXPERTS")) {
            _putenv_s("DS4_N1X_SEED_EXPERTS", "equal");
        }
        if (!GetEnvironmentVariableA("DS4_N1X_PREFETCH_EXPERTS", nullptr, 0))
            _putenv_s("DS4_N1X_PREFETCH_EXPERTS", direct ? "0" : "1");
        llama_backend_init();
        auto dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        if (!dev) dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
        if (!dev) { fprintf(stderr, "CUDA device unavailable\n"); return 1; }
        size_t avail, total;
        ggml_backend_dev_memory(dev, &avail, &total);
        constexpr size_t GiB = size_t(1) << 30;
        // Leave room for the dense weights and CUDA workspaces before sizing the expert cache.
        if (avail <= 10 * GiB) { fprintf(stderr, "Insufficient free CUDA memory\n"); return 1; }
        const char * placement = GetEnvironmentVariableA("LLAMA_ARG_N_CPU_MOE", nullptr, 0)
            ? "per_layer_token_embd\\.weight=CPU"
            : "ffn_.*_exps\\.weight=CPU,per_layer_token_embd\\.weight=CPU";
        options.insert(options.end(), {"-ngl", "all", "-ot", placement});
        if (!GetEnvironmentVariableA("LLAMA_ARG_MOE_CACHE_MIB", nullptr, 0)) {
            auto mib = (avail - 8 * GiB) / (2 << 20);
            options.insert(options.end(), {"--moe-cache-mib", std::to_string(mib)});
        }
    } else {
        options.insert(options.end(), {"--device", "none", "-ngl", "0"});
    }
    return serve(options);
}
