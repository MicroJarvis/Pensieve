// Offline observer: original raster bwd accum_weight_map → per-splat scores.
// Pin 9a24f099… — no rewritten densify formula.
#include <backend/tests/DistortionFixture.h>
#include <kernels/tile/IntersectTile.cuh>
#include <kernels/projection/ProjectionFwd.cuh>
#include <kernels/raster/RasterizationFwd.cuh>
#include <kernels/raster/RasterizationBwd.cuh>
#include <kernels/densify/Densify.cuh>
#include <cstdio>
#include <cstring>
#include <vector>
#include "backend/tests/ScreenRows.h"

using backend::MemcpyKind;

namespace {
constexpr int64_t N = 3;
constexpr uint32_t C = 1, W = 16, H = 12;
constexpr int NUM_SH = 15;

template <typename T>
T* upload(const std::vector<T>& h) {
    T* d = (T*)backend::device_malloc(h.size() * sizeof(T));
    if (!h.empty())
        backend::memcpy_sync(d, h.data(), h.size() * sizeof(T),
                             MemcpyKind::HostToDevice);
    return d;
}
TorchTensorView ttv(const void* p, std::vector<int64_t> s) {
    return std::make_tuple((uint64_t)p, (uint32_t)4, std::move(s));
}
void bits(const std::vector<float>& v) {
    std::printf("[");
    for (size_t i = 0; i < v.size(); i++) {
        if (i) std::printf(",");
        uint32_t u;
        std::memcpy(&u, &v[i], 4);
        std::printf("%u", u);
    }
    std::printf("]");
}
const char* mode_name(DensifyAccumMode m) {
    switch (m) {
        case DensifyAccumMode::Max: return "max";
        case DensifyAccumMode::Sum: return "sum";
        default: return "avg";
    }
}
}  // namespace

int main() {
    // Three overlapping screen-centred Gaussians, fixed seeds (no RNG).
    std::vector<float> means = {
        -0.05f, 0.f, -1.f, 0.05f, 0.f, -1.2f, 0.f, 0.02f, -0.9f,
    };
    std::vector<float> quats(N * 4, 0.f);
    for (int i = 0; i < N; i++) quats[4 * i] = 1.f;
    std::vector<float> scales(N * 3, -1.9f);
    std::vector<float> opac = {2.2f, 1.8f, 1.5f};
    std::vector<float> dc = {0.2f, 0.1f, 0.f, 0.f, 0.2f, 0.1f, 0.1f, 0.f, 0.2f};
    std::vector<float> sh(N * NUM_SH * 3, 0.f);
    std::vector<float> vm = {1, 0, 0, 0, 0, -1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1};
    std::vector<float> intr = {20, 20, 8, 6};
    std::vector<float> dist = dist_fixture::distortion_rows(C);

    float* d_radii = (float*)backend::device_malloc(N * sizeof(float));
    backend::memset_sync(d_radii, 0, N * sizeof(float));
    std::vector<DeviceTensorFloatND> in_splats = {
        DeviceTensorFloatND(ttv(upload(means), {N, 3, 1})),
        DeviceTensorFloatND(ttv(upload(quats), {N, 4, 1})),
        DeviceTensorFloatND(ttv(upload(scales), {N, 3, 1})),
        DeviceTensorFloatND(ttv(upload(opac), {N, 1, 1})),
        DeviceTensorFloatND(ttv(upload(dc), {N, 3, 1})),
        DeviceTensorFloatND(ttv(upload(sh), {N, NUM_SH * 3, 1}))};
    DeviceVector<float> radii(ttv(d_radii, {N, 1}));
    float* d_vm = upload(vm);
    float* d_intr = upload(intr);
    float* d_dist = upload(dist);
    auto dist_tv = ttv(d_dist + dist_fixture::row_offset(0, C),
                       {(int64_t)C, kCameraDistortionParams});

    auto pout = projection_3dgs_forward(
        N, ColorBasis{3, 0}, in_splats, ttv(d_vm, {(int64_t)C, 16}),
        ttv(d_intr, {(int64_t)C, 4}), W, H, "PINHOLE",
        dist_fixture::kTierNames[0], dist_tv, radii, std::nullopt, std::nullopt,
        0, 32, 0);
    auto aabb_2d = std::get<0>(pout);
    auto splats_s = std::get<2>(pout);
    auto depths_nd = DeviceTensorFloatND(std::get<1>(pout));
    int macro_log2 = kMacroLog2Default;
    auto [isect_ids, flatten_ids, tile_offsets] = do_intersect_tile_generic(
        aabb_2d, depths_nd, ellipse_view(splats_s, false), C,
        ttv(d_intr, {(int64_t)C, 4}), W, H, nullptr, nullptr, macro_log2);
    DeviceVector<int32_t> gauss_ids;
    auto rout = rasterize_to_pixels_3dgs_fwd(
        N, in_splats, splats_s, gauss_ids, W, H, tile_offsets, flatten_ids,
        macro_log2, DistortionType::None, false, true, SplatScoreRender{});
    backend::device_synchronize();
    auto& renders = std::get<0>(rout);
    auto& render_Ts = std::get<1>(rout);
    auto& last_ids = std::get<2>(rout);

    const int64_t n_pix = (int64_t)C * H * W;
    float* d_v_rgb = upload(std::vector<float>(n_pix * 3, 0.0f));
    float* d_v_depth = upload(std::vector<float>(n_pix, 0.0f));
    float* d_v_T = upload(std::vector<float>(n_pix, 0.0f));
    float* d_awmap = upload(std::vector<float>(n_pix, 0.0f));
    auto t3f1 = [&](float* p) {
        return DeviceTensor3D<float>(ttv(p, {(int64_t)C, H, W, 1}));
    };
    RenderOutput::TensorTuple v_renders{
        DeviceTensor3D<float3>(ttv(d_v_rgb, {(int64_t)C, H, W, 3})),
        t3f1(d_v_depth), DeviceTensor3D<float3>{}};

    auto run = [&](DensifyAccumMode mode, const std::vector<float>& map) {
        backend::memcpy_sync(d_awmap, map.data(), map.size() * 4,
                             MemcpyKind::HostToDevice);
        auto [vw, vs, aw] = rasterize_to_pixels_3dgs_bwd(
            N, in_splats, splats_s, gauss_ids, W, H, tile_offsets, flatten_ids,
            macro_log2, render_Ts, last_ids, renders, std::nullopt,
            DistortionType::None, t3f1(d_awmap), mode, {}, 1.0f, v_renders,
            t3f1(d_v_T), DeviceTensor3D<float>{}, std::nullopt, 0.0f,
            std::nullopt, std::nullopt);
        backend::device_synchronize();
        if (mode == DensifyAccumMode::Avg)
            densify_accum_finalize_tensor(N, aw);
        std::vector<float> host(N);
        backend::memcpy_sync(host.data(), aw.data_ptr(), N * 4,
                             MemcpyKind::DeviceToHost);
        return host;
    };

    std::vector<float> ones(n_pix, 1.f), cnst(n_pix, 0.7f), rect(n_pix, 0.f);
    for (uint32_t y = 2; y < 8; y++)
        for (uint32_t x = 3; x < 11; x++) rect[y * W + x] = 1.f;

    std::printf("{\"schema\":\"spirula-native-raster-score-oracle-v1\",");
    std::printf("\"width\":%u,\"height\":%u,\"sources\":%lld,\"cases\":[", W, H,
                (long long)N);
    bool first = true;
    for (DensifyAccumMode m :
         {DensifyAccumMode::Max, DensifyAccumMode::Sum, DensifyAccumMode::Avg}) {
        for (auto& named : {std::pair{"ones", ones}, {"const07", cnst},
                            {"rect", rect}}) {
            if (!first) std::printf(",");
            first = false;
            auto score = run(m, named.second);
            std::printf("{\"mode\":\"%s\",\"map\":\"%s\",\"accum_weight\":",
                        mode_name(m), named.first);
            bits(score);
            std::printf("}");
        }
    }
    std::printf("],\"screen\":");
    std::vector<float> screen(splats_s[0].numel());
    backend::memcpy_sync(screen.data(), splats_s[0].data_ptr(), screen.size()*4, MemcpyKind::DeviceToHost);
    bits(screen);
    std::printf(",\"transmittance\":");
    std::vector<float> trans(n_pix);
    backend::memcpy_sync(trans.data(), render_Ts.data_ptr(), trans.size()*4, MemcpyKind::DeviceToHost);
    bits(trans);
    std::printf(",\"pixel_weights\":[");
    for (int64_t p=0;p<n_pix;++p) {
        std::vector<float> basis(n_pix,0.f); basis[p]=1.f;
        if(p) std::printf(",");
        bits(run(DensifyAccumMode::Sum,basis));
    }
    std::printf("]}\n");
    return 0;
}
