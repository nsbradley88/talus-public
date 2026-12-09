// q4_cuts_test: the Qwen4 served cut plan (message_boundary.hpp qwen4_finalize_cuts; q4-prefill, lead 2026-12-05 19:04Z).
// Host only, Qwen4 builds (STRATA_GEOMETRY=qwen4_35b).
//   q4_cuts_test                   the fixed cases below
//   q4_cuts_test CASES OUT         every case line of CASES ("id from n m root turn message pin reread reference"), the plan
//                                  written to OUT ("id cut,cut,... root turn message"), each checked for the property:
//   - every served chunk under 128 tokens is one of the cold read's chunks (same start and end), unless both ends of its
//     part are positions the planner may not move (the read start, a pin, a reread, n - 1);
//   - every template cut (root / turn / message) on the 4-grid and inside (from, n - 1 - 128];
//   - the plan is idempotent (finalizing it again changes nothing).
// The Rust planner runs the same file (state.rs q4_cuts_file, `cargo test -- --ignored`); the outputs must be identical.
#include "strata/program/message_boundary.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using strata::program::qwen4_finalize_cuts;

namespace {

struct Chunk { int64_t a, b; };

// generate.cpp lend + read_part: a part [a, b) reads in chunks of min(m, (b - a) rounded up to 256) from a
void chunks_of(int64_t a, int64_t b, int64_t m, std::vector<Chunk>& out) {
    const int64_t len = b - a;
    if (len <= 0) return;
    const int64_t r256 = (len + 255) / 256 * 256;
    const int64_t c = m > 0 ? std::min(m, r256) : r256;
    for (int64_t x = a; x < b; x += c) out.push_back({x, std::min(b, x + c)});
}

// "" = ok, else what failed
std::string check(int64_t from, int64_t n, int64_t m, int64_t pin, int64_t reread, bool reference,
                  const strata::program::Qwen4Cuts& p, int64_t* exempt) {
    const int64_t end = n - 1;
    std::vector<Chunk> cold, served;
    chunks_of(from, end, m, cold);
    auto fixed = [&](int64_t x) { return x == from || x == end || (x == pin && pin > from) || (x == reread && reread > from); };
    int64_t at = from;
    for (const int64_t to : p.cuts) {
        if (to <= at) return "cuts not ascending";
        std::vector<Chunk> part;
        chunks_of(at, to, m, part);
        for (const Chunk& c : part) {
            if (c.b - c.a >= strata::program::kQwen4MinPart) continue;
            bool in_cold = false;
            for (const Chunk& k : cold) in_cold = in_cold || (k.a == c.a && k.b == c.b);
            if (in_cold) continue;
            if (fixed(at) && fixed(to)) { ++*exempt; continue; }
            return "short chunk [" + std::to_string(c.a) + "," + std::to_string(c.b) + ") not in the cold read";
        }
        at = to;
    }
    if (end > from && (p.cuts.empty() || p.cuts.back() != end)) return "plan does not end at n - 1";
    if (end <= from && !p.cuts.empty()) return "a plan with nothing to read";
    for (const int64_t t : {p.root_at, p.turn_at, p.message_at}) {
        if (t < 0 || t == end || t == pin || t == reread) continue;   // on a fixed position: the cut is the pin's / reread's
        if (reference) return "a template cut on the reference path";
        if (t % strata::program::kQwen4CutGrain != 0) return "template cut " + std::to_string(t) + " off the 4-grid";
        if (t <= from || t > end - strata::program::kQwen4MinPart) return "template cut " + std::to_string(t) + " out of range";
    }
    const auto again = qwen4_finalize_cuts(p.root_at, p.turn_at, p.message_at, pin, reread, from, n, m, reference);
    if (again.cuts != p.cuts || again.root_at != p.root_at || again.turn_at != p.turn_at || again.message_at != p.message_at)
        return "not idempotent";
    return "";
}

std::string join(const std::vector<int64_t>& v) {
    std::string s;
    for (size_t i = 0; i < v.size(); ++i) s += (i ? "," : "") + std::to_string(v[i]);
    return s;
}

int fails = 0;
void expect(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL %s\n", what); ++fails; }
}

void fixed_cases() {
    const int64_t M = 16384;
    int64_t ex = 0;
    // ids-200 p183: 32000 tokens, root at 15572 -> [15572, 31999) = 16384 + 43 (the (e) miss); now 15484 (rest 131)
    auto p = qwen4_finalize_cuts(15572, -1, -1, -1, -1, 0, 32000, M, false);
    expect(p.root_at == 15484 && p.cuts == std::vector<int64_t>({15484, 31999}), "p183 root moves to 15484");
    expect(check(0, 32000, M, -1, -1, false, p, &ex).empty(), "p183 plan checks");
    // the A' case (p100 shape): root 3227 -> 3224, last turn 11999 -> 11868 (n - 1 - 128, on the grid)
    p = qwen4_finalize_cuts(3227, 11996, -1, -1, -1, 0, 12000, M, false);
    expect(p.root_at == 3224 && p.turn_at == 11868, "p100 root 3224, turn 11868");
    // a template position at n - 1 stays there (no new part; the checkpoint at the end keeps its kind)
    p = qwen4_finalize_cuts(-1, 11999, -1, -1, -1, 0, 12000, M, false);
    expect(p.turn_at == 11999 && p.cuts == std::vector<int64_t>({11999}), "turn at n - 1 kept");
    // a short cold tail: n - 1 = 2 * 16384 + 40, the cold read ends in [32768, 32808); the last cut lands on 16384
    p = qwen4_finalize_cuts(-1, 30000, -1, -1, -1, 0, 32809, M, false);
    expect(p.turn_at == 16384, "short cold tail: last cut on the chunk grid");
    expect(check(0, 32809, M, -1, -1, false, p, &ex).empty(), "short cold tail checks");
    // ... and with no grid point left, the cut goes
    p = qwen4_finalize_cuts(-1, 10000, -1, -1, -1, 0, 16384 + 41, M, false);
    expect(p.turn_at == -1 && p.cuts == std::vector<int64_t>({16384 + 40}), "short cold tail, cut before the grid: dropped");
    // two template cuts: the later one fixes the tail, the earlier one stays
    p = qwen4_finalize_cuts(15572, 20000, -1, -1, -1, 0, 32000, M, false);
    expect(p.root_at == 15572 && p.turn_at == 20000, "root kept when a later cut fixes the tail");
    expect(check(0, 32000, M, -1, -1, false, p, &ex).empty(), "two cuts check");
    // a pin stays where the client put it (here its own tail is short: exempt); a template cut before it moves clear of it
    p = qwen4_finalize_cuts(15572, -1, -1, 15600, -1, 0, 32000, M, false);
    expect(p.cuts == std::vector<int64_t>({15472, 15600, 31999}) && p.root_at == 15472, "pin kept, root 128 before it");
    // the reference path: no template cut, a pin kept
    p = qwen4_finalize_cuts(3227, 11996, -1, 4096, -1, 0, 12000, M, true);
    expect(p.root_at == -1 && p.turn_at == -1 && p.cuts == std::vector<int64_t>({4096, 11999}), "reference: pin only");
    // nothing left to read (resumed at n - 1): no part
    p = qwen4_finalize_cuts(-1, -1, -1, -1, -1, 2762, 2763, M, false);
    expect(p.cuts.empty(), "nothing to read: empty plan");
    // tiny prompt: no cut at all
    p = qwen4_finalize_cuts(-1, 200, -1, -1, -1, 0, 255, M, false);
    expect(p.cuts == std::vector<int64_t>({254}), "short prompt: no cut");
}

}  // namespace

int main(int argc, char** argv) {
    fixed_cases();
    if (argc >= 3) {
        std::ifstream in(argv[1]);
        std::ofstream out(argv[2]);
        std::string line;
        long long cases = 0, bad = 0;
        int64_t exempt = 0;
        while (std::getline(in, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ss(line);
            std::string id;
            int64_t from, n, m, root, turn, message, pin, reread, reference;
            if (!(ss >> id >> from >> n >> m >> root >> turn >> message >> pin >> reread >> reference)) {
                std::fprintf(stderr, "bad case line: %s\n", line.c_str());
                return 2;
            }
            const auto p = qwen4_finalize_cuts(root, turn, message, pin, reread, from, n, m, reference != 0);
            out << id << ' ' << join(p.cuts) << ' ' << p.root_at << ' ' << p.turn_at << ' ' << p.message_at << '\n';
            const std::string e = check(from, n, m, pin, reread, reference != 0, p, &exempt);
            if (!e.empty() && bad++ < 20) std::fprintf(stderr, "FAIL %s: %s (plan %s)\n", id.c_str(), e.c_str(), join(p.cuts).c_str());
            ++cases;
        }
        std::printf("q4_cuts_test: %lld cases, %lld failed, %lld short chunks between two fixed positions (pin / read start / end)\n",
                    cases, bad, (long long) exempt);
        fails += (int) std::min<long long>(bad, 1);
    }
    std::printf("q4_cuts_test: %s\n", fails ? "FAILED" : "ok");
    return fails ? 1 : 0;
}
