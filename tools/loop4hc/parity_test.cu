// tools/loop4hc/parity_test.cu - Loop4-HC v3.0 bridge parity against the reference (make_parity_case.py's cases).
//
// Loads the random sidecar through the engine's loader (loop_adapter_load: the format checks, the per-pass folds,
// the k_proj transpose), runs every case through loop4hc_bridge (the depth attention of loop4hc_bridge.cuh, the
// low-rank product - BLAS from 64 rows, the fixed kernels below - and the combine) and compares with the reference
// output: err = max |out - ref| / max |ref - base| (the bridge's own effect).  Also checks that Prompt-Split's flag
// gives back `base` bit for bit.  Exit 0 when every case is within --tol (default 1e-3), 1 otherwise.
//
//   run_parity.sh builds it twice: as is (must pass) and with -DLOOP4HC_BREAK_FOR_TEST (a wrong slot bias in the
//   depth attention; must fail).
#include "strata/core/model_desc.hpp"
#include "strata/kernels/loop_adapter.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace {
std::vector<float> read_f32(const std::string& path, size_t n) {
    std::vector<float> v(n);
    std::ifstream f(path, std::ios::binary);
    f.read(reinterpret_cast<char*>(v.data()), (std::streamsize) (n * 4));
    if (!f) { std::fprintf(stderr, "parity: cannot read %zu floats from %s\n", n, path.c_str()); std::exit(2); }
    return v;
}
float* up(const std::vector<float>& v) {
    float* d = nullptr;
    cudaMalloc(&d, v.size() * 4);
    cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice);
    return d;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: parity_test CASE_DIR [--tol 1e-3]\n"); return 2; }
    const std::string dir = argv[1];
    double tol = 1e-3;
    for (int i = 2; i + 1 < argc; ++i) if (std::string(argv[i]) == "--tol") tol = std::atof(argv[i + 1]);
    strata::core::ModelGeometry g;
    g.arch = "qwen4exp";
    g.n_embd = 2048;
    g.n_layers = 40;
    g.hc = 4;
    g.n_expert = 256;
    for (int l = 0; l < 40; ++l)
        g.layer_kind.push_back(l % 4 == 3 ? strata::core::LayerKind::Qsa : strata::core::LayerKind::Gdn);
    const int HD = 4 * 2048;
    std::ifstream cf(dir + "/cases.txt");
    std::string line;
    std::map<int, std::vector<std::string>> by_T;
    while (std::getline(cf, line)) if (!line.empty()) by_T[std::atoi(line.c_str())].push_back(line);
    if (by_T.empty()) { std::fprintf(stderr, "parity: no cases in %s/cases.txt\n", dir.c_str()); return 2; }
    int* d_flag = nullptr;   // Prompt-Split's per-row flags
    cudaMalloc(&d_flag, 1024 * sizeof(int));
    int fails = 0, n_cases = 0;
    {   // the loader refuses a missing, an unexpected and a wrong-shaped tensor, naming it
        std::ifstream lf(dir + "/loader_cases.txt");
        std::string file, name;
        while (lf >> file >> name) {
            std::string sum, err;
            const bool loaded = strata::kernels::loop_adapter_load(dir + "/" + file, 3, -1.0f, g, sum, err);
            const bool ok = !loaded && err.find(name) != std::string::npos;
            std::printf("  loader %-32s: %s  %s\n", file.c_str(), loaded ? "LOADED" : err.c_str(), ok ? "ok" : "FAIL");
            strata::kernels::loop_adapter_free();
            fails += ok ? 0 : 1;
            ++n_cases;
        }
    }
    double worst = 0.0;
    for (const auto& [T, lines] : by_T) {
        std::string sum, err;
        if (!strata::kernels::loop_adapter_load(dir + "/l4_random.safetensors", T, -1.0f, g, sum, err)) {
            std::fprintf(stderr, "parity: load at T=%d failed: %s\n", T, err.c_str());
            return 2;
        }
        std::printf("T=%d: %s\n", T, sum.c_str());
        for (const std::string& ln : lines) {
            std::istringstream is(ln);
            int t_, pass, layer, n;
            std::string kind, fbase, fref;
            is >> t_ >> kind >> pass >> layer >> n >> fbase >> fref;
            const size_t cnt = (size_t) n * HD;
            const std::vector<float> base = read_f32(dir + "/" + fbase, cnt), ref = read_f32(dir + "/" + fref, cnt);
            std::vector<float*> prev;
            std::string fp;
            while (is >> fp) prev.push_back(up(read_f32(dir + "/" + fp, cnt)));
            float* d_base = up(base);
            float* d_out = nullptr;
            cudaMalloc(&d_out, cnt * 4);
            const int core_step = kind == "entry" ? -1 : layer - 12;
            const int k = kind == "entry" ? 0 : 1;
            std::vector<int> flags((size_t) n, 0);
            cudaMemcpy(d_flag, flags.data(), (size_t) n * sizeof(int), cudaMemcpyHostToDevice);
            strata::kernels::loop4hc_bridge(k, pass, core_step, d_base, prev.data(), d_out, n, d_flag, nullptr);
            cudaDeviceSynchronize();
            const cudaError_t e1 = cudaGetLastError();
            if (e1 != cudaSuccess) std::printf("  (bridge: %s)\n", cudaGetErrorString(e1));
            std::vector<float> out(cnt);
            cudaMemcpy(out.data(), d_out, cnt * 4, cudaMemcpyDeviceToHost);
            double emax = 0.0, eff = 0.0, rmax = 0.0;
            bool finite = true;
            for (size_t i = 0; i < cnt; ++i) {
                finite = finite && std::isfinite(out[i]);
                emax = std::fmax(emax, std::fabs((double) out[i] - ref[i]));
                eff = std::fmax(eff, std::fabs((double) ref[i] - base[i]));
                rmax = std::fmax(rmax, std::fabs((double) ref[i]));
            }
            const double rel = eff > 0 ? emax / eff : emax;
            // Prompt-Split: rows flagged as prompt rows (every other row here) give back base exactly, the others the
            // same bits as above
            for (int r = 0; r < n; ++r) flags[(size_t) r] = r % 2;
            cudaMemcpy(d_flag, flags.data(), (size_t) n * sizeof(int), cudaMemcpyHostToDevice);
            std::vector<float> out2(cnt);
            strata::kernels::loop4hc_bridge(k, pass, core_step, d_base, prev.data(), d_out, n, d_flag, nullptr);
            cudaMemcpy(out2.data(), d_out, cnt * 4, cudaMemcpyDeviceToHost);
            bool ps_ok = true;
            for (size_t i = 0; i < cnt; ++i) ps_ok = ps_ok && out2[i] == ((i / HD) % 2 ? base[i] : out[i]);
            cudaDeviceSynchronize();
            const cudaError_t e2 = cudaGetLastError();
            if (e2 != cudaSuccess) std::printf("  (prompt-flag run: %s)\n", cudaGetErrorString(e2));
            const bool ok = finite && rel <= tol && ps_ok && e1 == cudaSuccess && e2 == cudaSuccess;
            std::printf("  %-5s T=%d pass=%d layer=%3d n=%3d: max|out-ref| %.3e, effect %.3e (|ref| %.2f) -> rel %.3e, "
                        "prompt rows %s  %s\n", kind.c_str(), T, pass, layer, n, emax, eff, rmax, rel,
                        ps_ok ? "= base, others unchanged" : "DIFFER", ok ? "ok" : "FAIL");
            worst = std::fmax(worst, rel);
            fails += ok ? 0 : 1;
            ++n_cases;
            cudaFree(d_base); cudaFree(d_out);
            for (float* p : prev) cudaFree(p);
        }
        strata::kernels::loop_adapter_free();
    }
    std::printf("parity: %d of %d cases within %.1e (worst rel %.3e)%s\n", n_cases - fails, n_cases, tol, worst,
                fails ? " - FAILED" : "");
    return fails ? 1 : 0;
}
