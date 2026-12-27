// src/models/mistral5/sizing_test.cpp - host checks for the start's KV-tail lending and tier reserve sizing.
#include "models/mistral5/model.hpp"

#include <cstdio>

namespace {
using namespace basalt::models::mistral5;

int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

Geometry test_geometry() {
    Geometry g;
    g.blocks.push_back({0, Kind::Sdsa, -1});
    g.n_embd = 256;
    g.n_ff = 256;
    g.n_vocab = 3072;
    g.n_head = 16;
    g.head_dim = 256;
    g.idx_heads = 4;
    g.idx_dim = 128;
    g.top_k = 2048;
    g.n_expert = 8;
    g.n_used = 1;
    g.n_ff_exp = 256;
    g.n_latent = 128;
    g.n_moe = 1;
    g.gdp.heads = 1;
    g.gdp.n = 1;
    g.gdp.conv = 2;
    return g;
}

basalt::model::LoadRequest request(int slots) {
    basalt::model::LoadRequest req;
    req.sessions = slots;
    req.gpus.mode = basalt::program::GpuMode::One;
    return req;
}

void check_reserve(const Geometry& g, const Sizing& sizing, int64_t context) {
    Sizing full = sizing;
    full.lendable = 0;
    const auto reserve = tier_reserve(g, sizing, context, 256);
    const auto full_reserve = tier_reserve(g, full, context, 256);
    CHECK(reserve.copies == sizing.need - sizing.lendable);
    CHECK(full_reserve.copies == sizing.need);
    CHECK(reserve.homes == full_reserve.homes);
}

void check_no_lendable(const Geometry& g, const basalt::model::LoadRequest& req, int64_t context) {
    const Sizing sizing = size_start(g, KvFmt::Fp8, false, 0, context, req);
    CHECK(sizing.lendable == 0);
    const auto reserve = tier_reserve(g, sizing, context, 256);
    CHECK(reserve.copies == sizing.need);
}
}  // namespace

int main() {
    const Geometry g = test_geometry();
    constexpr int64_t context = 262144;
    const uint64_t cell = cell_bytes(g, KvFmt::Fp8, false);
    const uint64_t tail = cell * (uint64_t) (context - kDefaultContext);

    // The shared pool lends its unbacked tail with either one or two slots on one card.
    const Sizing two = size_start(g, KvFmt::Fp8, false, 0, context, request(2));
    CHECK(two.slots == 2);
    CHECK(two.lendable == tail);
    check_reserve(g, two, context);

    const Sizing one = size_start(g, KvFmt::Fp8, false, 0, context, request(1));
    CHECK(one.slots == 1);
    CHECK(one.lendable == tail);
    CHECK(one.lendable == two.lendable);
    check_reserve(g, one, context);

    // Fixed placement and diagnostic overrides still reserve the whole need.
    basalt::model::LoadRequest req = request(2);
    req.expert_cache = 1;
    check_no_lendable(g, req, context);
    req = request(2);
    req.diag_tier_frozen = true;
    check_no_lendable(g, req, context);
    req = request(2);
    req.resident_budget = 1ull << 20;
    check_no_lendable(g, req, context);
    req = request(2);
    req.diag_tier_vram = 0;
    check_no_lendable(g, req, context);
    req = request(2);
    req.diag_tier_ram = 0;
    check_no_lendable(g, req, context);

    // The tail starts only beyond the default context.
    check_no_lendable(g, request(2), kDefaultContext);
    check_no_lendable(g, request(2), kDefaultContext - 1);

    if (g_fail == 0) std::printf("mistral5_sizing_test: all passed\n");
    return g_fail == 0 ? 0 : 1;
}
