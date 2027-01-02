// Offline only. Build with -I pointing at the candidate's csrc, not a copied selector.
#define MEGA_KV_HOST
#include "target40/kv_core.hpp"
#include <algorithm>
#include <array>
#include <charconv>
#include <cstdio>
#include <numeric>
#include <random>
#include <string_view>
#include <vector>

using namespace mega::v41::kv;
using online::Word;

static bool check_selector() {
    static_assert(online::Scratch % sizeof(Word) == 0);
    constexpr Word guard = 0xf00d1234abcddcbaull;
    constexpr unsigned words = online::Scratch / sizeof(Word);
    alignas(256) std::array<Word, words + 64> arena;
    arena.fill(guard);
    auto* w = arena.data() + 32;
    auto bounded = [&]() {
        for (unsigned i = 0; i < 32; ++i)
            if (arena[i] != guard || w[words + i] != guard)
                return false;
        return true;
    };
    std::array<Word, online::Pitch> out{};
    std::mt19937 random(951);
    // Reuse scratch without clearing it. Start high enough to catch truncated IDs.
    constexpr unsigned base = 65536;
    for (unsigned trial = 0; trial < 72; ++trial) {
        unsigned size = trial < 5 ? 1536 : 1 + random() % 8192;
        if (trial == 5 || trial == 6 || trial == 7)
            size = 511 + trial - 5;
        std::vector<uint16_t> scores(size);
        for (unsigned i = 0; i < size; ++i) {
            if (trial < 5) {
                // Append 511..507 winners, then 512 more. Exercise a spill
                // across every position in a four-score lane, up to 1535.
                scores[i] = i < 512 ? 0u : i >= 1024 ? 0x4000u : i < 1023 - trial ? 0x3f80u : 0x8000u;
            } else if (trial % 3 == 0) {
                scores[i] = (i & 1) ? 0x8000u : 0u;
            } else {
                scores[i] = uint16_t(0x3f00u + random() % 19 + (random() % 2) * 0x8000u);
            }
        }
        for (unsigned off = 0; off < size; off += 512) {
            online::feed(w, scores.data() + off, base + off, std::min(512u, size - off), off == 0, nullptr);
            if (!bounded())
                return false;
        }
        online::flush(w, out.data(), 0, 0, 0);
        if (!bounded() || out[0] != 1)
            return false;
        std::vector<unsigned> ids(size);
        std::iota(ids.begin(), ids.end(), 0);
        std::stable_sort(ids.begin(), ids.end(), [&](unsigned a, unsigned b) {
            return bf16(scores[a]) > bf16(scores[b]);
        });
        for (unsigned i = 0; i < 512; ++i) {
            if (i < size ? ~unsigned(out[8 + i]) != base + ids[i] : out[8 + i] != 0)
                return false;
        }
    }
    return true;
}

static bool number(std::string_view arg, unsigned& value) {
    auto end = arg.data() + arg.size();
    auto result = std::from_chars(arg.data(), end, value);
    return result.ec == std::errc{} && result.ptr == end;
}

int main(int argc, char** argv) {
    unsigned tail = 0, available = 0;
    if (argc != 3 || !number(argv[1], tail) || !number(argv[2], available) || !available || tail % 256) {
        std::fprintf(stderr, "usage: online_ub ALIGNED_TAIL_BYTES AVAILABLE_DYNAMIC_UB_BYTES\n");
        return 2;
    }
    if (!check_selector()) {
        std::fprintf(stderr, "host selector or scratch guard mismatch\n");
        return 3;
    }
    long long end = static_cast<long long>(tail) + online::Scratch;
    long long margin = available - end;
    std::printf("HOST_ONLY scratch=%u end=%lld margin=%lld\n", online::Scratch, end, margin);
    return margin < 0 ? 1 : 0;
}
