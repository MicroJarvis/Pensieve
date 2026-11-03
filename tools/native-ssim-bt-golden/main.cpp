// Offline observer of the unmodified isolated fused_ssim_inplace_vk entry and,
// separately, the full multi-scale composition (for evidence only).
// Isolated path includes archived PerPixelLoss.cpp so the anonymous-namespace
// original launch is callable without editing the reference tree.
#include <kernels/loss/PerPixelLoss.cuh>
#include <kernels/loss/FusedSSIM.cuh>
#include "PERPIXEL_LOSS_CPP_INCLUDE"
#include <array>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>
#ifndef BLUR_TOL
#define BLUR_TOL 1.5
#endif
using backend::MemcpyKind;
void bits(const std::vector<float>& v) {
  std::vector<uint32_t> u(v.size());
  std::memcpy(u.data(), v.data(), v.size() * 4);
  std::cout << '[';
  for (size_t i = 0; i < u.size(); i++) std::cout << (i ? "," : "") << u[i];
  std::cout << ']';
}
template <class T>
T* upload(const std::vector<T>& v) {
  auto p = (T*)backend::device_malloc(
      std::max<size_t>(4, (v.size() * sizeof(T) + 3) / 4 * 4));
  if (v.size())
    backend::memcpy_sync(p, v.data(), v.size() * sizeof(T),
                         MemcpyKind::HostToDevice);
  return p;
}
std::vector<float> readf(void* p, size_t n) {
  std::vector<float> v(n);
  backend::memcpy_sync(v.data(), p, n * 4, MemcpyKind::DeviceToHost);
  return v;
}
TorchTensorView tv(void* p, std::vector<int64_t> dims) {
  return {(uint64_t)p, 4u, dims};
}
TorchTensorView nil() { return tv(nullptr, {0}); }
struct Case {
  const char* name;
  int H, W;
  std::vector<float> render, target;
  std::vector<uint8_t> mask;
  bool has_mask;
  float sat;
  float w_ssim;
};
static std::vector<Case> make_cases() {
  std::vector<Case> cases;
  {
    Case c{"2x3_basic", 2, 3, {}, {}, {}, false, -1.f, 1.f};
    c.render = {.1f, .3f, .8f, .2f, .4f, .6f, .5f, .5f, .5f,
                .9f, .1f, .4f, 1.2f, 1.3f, 1.4f, 0.f, 0.f, 0.f};
    c.target = {.2f, .1f, .7f, .2f, .4f, .6f, .8f, .2f, .4f,
                .1f, .7f, .3f, 1.1f, 1.2f, 1.3f, .1f, .2f, .3f};
    cases.push_back(c);
  }
  {
    Case c = cases[0];
    c.name = "2x3_mask_holes";
    c.has_mask = true;
    c.mask = {1, 0, 1, 0, 0, 1};
    cases.push_back(c);
  }
  {
    Case c = cases[0];
    c.name = "2x3_mask_all_false";
    c.has_mask = true;
    c.mask.assign(6, 0);
    cases.push_back(c);
  }
  {
    Case c = cases[0];
    c.name = "2x3_exact_match";
    c.target = c.render;
    cases.push_back(c);
  }
  {
    Case c = cases[0];
    c.name = "2x3_black";
    c.render.assign(18, 0.f);
    c.target.assign(18, 0.f);
    cases.push_back(c);
  }
  {
    Case c = cases[0];
    c.name = "2x3_constant";
    c.render.assign(18, .4f);
    c.target.assign(18, .6f);
    cases.push_back(c);
  }
  {
    Case c = cases[0];
    c.name = "2x3_sat_pos";
    c.sat = .5f;
    for (int j = 0; j < 3; j++) {
      c.render[j] = .7f;
      c.target[j] = .8f;
    }
    cases.push_back(c);
  }
  {
    Case c = cases[0];
    c.name = "2x3_sat_eq_keep";
    c.sat = .5f;
    for (int j = 0; j < 3; j++) {
      c.render[j] = .5f;
      c.target[j] = .7f;
    }
    cases.push_back(c);
  }
  {
    Case c = cases[0];
    c.name = "2x3_hdr_signed";
    for (auto& x : c.render) x = x * 4 - 2;
    for (auto& x : c.target) x = x * 3 - 1;
    cases.push_back(c);
  }
  {
    Case c = cases[0];
    c.name = "2x3_weight_half";
    c.w_ssim = .5f;
    cases.push_back(c);
  }
  {
    Case c{"1x1", 1, 1, {.2f, .4f, .6f}, {.3f, .1f, .5f}, {}, false, -1.f, 1.f};
    cases.push_back(c);
  }
  {
    Case c{"2x3_nongroup", 2, 3, {}, {}, {}, false, -1.f, 1.f};
    c.render = cases[0].render;
    c.target = cases[0].target;
    cases.push_back(c);
  }
  {
    Case c{"17x13_irregular", 13, 17, {}, {}, {}, false, -1.f, 1.f};
    c.render.resize(13 * 17 * 3);
    c.target.resize(13 * 17 * 3);
    for (int i = 0; i < 13 * 17; i++) {
      c.render[3 * i] = (i % 97) / 80.f;
      c.render[3 * i + 1] = (i % 37) / 30.f;
      c.render[3 * i + 2] = (i % 13) / 10.f;
      c.target[3 * i] = (i % 89) / 75.f;
      c.target[3 * i + 1] = (i % 31) / 30.f;
      c.target[3 * i + 2] = (i % 19) / 15.f;
    }
    cases.push_back(c);
  }
  {
    Case c = cases.back();
    c.name = "17x13_mask";
    c.has_mask = true;
    c.mask.resize(13 * 17);
    for (int i = 0; i < 13 * 17; i++) c.mask[i] = (i % 7) != 0;
    cases.push_back(c);
  }
  {
    // Skinny rows/cols used by the independent expanded harness (1×97 / 97×1).
    Case c{"1x97_skinny", 1, 97, {}, {}, {}, false, -1.f, 1.f};
    c.render.resize(97 * 3);
    c.target.resize(97 * 3);
    for (int i = 0; i < 97; i++) {
      c.render[3 * i] = (i % 97) / 80.f;
      c.render[3 * i + 1] = (i % 37) / 30.f;
      c.render[3 * i + 2] = (i % 13) / 10.f;
      c.target[3 * i] = (i % 89) / 75.f;
      c.target[3 * i + 1] = (i % 31) / 30.f;
      c.target[3 * i + 2] = (i % 19) / 15.f;
    }
    cases.push_back(c);
  }
  {
    Case c{"97x1_skinny", 97, 1, {}, {}, {}, false, -1.f, 1.f};
    c.render.resize(97 * 3);
    c.target.resize(97 * 3);
    for (int i = 0; i < 97; i++) {
      c.render[3 * i] = (i % 89) / 75.f;
      c.render[3 * i + 1] = (i % 31) / 30.f;
      c.render[3 * i + 2] = (i % 19) / 15.f;
      c.target[3 * i] = (i % 97) / 80.f;
      c.target[3 * i + 1] = (i % 37) / 30.f;
      c.target[3 * i + 2] = (i % 13) / 10.f;
    }
    cases.push_back(c);
  }
  {
    // Cross-tile irregular (49×25) covering multi-workgroup + 11×11 windows.
    Case c{"49x25_cross_tile", 25, 49, {}, {}, {}, false, -1.f, 1.f};
    c.render.resize(25 * 49 * 3);
    c.target.resize(25 * 49 * 3);
    for (int i = 0; i < 25 * 49; i++) {
      c.render[3 * i] = (i % 97) / 80.f;
      c.render[3 * i + 1] = (i % 37) / 30.f;
      c.render[3 * i + 2] = (i % 13) / 10.f;
      c.target[3 * i] = (i % 89) / 75.f;
      c.target[3 * i + 1] = (i % 31) / 30.f;
      c.target[3 * i + 2] = (i % 19) / 15.f;
    }
    cases.push_back(c);
  }
  for (float eps : {1e-2f, 1e-3f, 1e-4f, 1e-5f}) {
    Case c = cases[0];
    c.name = "near_match";
    c.target = c.render;
    for (auto& v : c.target) v += eps;
    cases.push_back(c);
  }
  return cases;
}
static void emit_case_prefix(size_t k, const Case& c) {
  const int N = c.H * c.W;
  std::cout << (k ? "," : "") << "{\"case\":" << k << ",\"name\":\"" << c.name
            << "\",\"width\":" << c.W << ",\"height\":" << c.H
            << ",\"has_mask\":" << (c.has_mask ? "true" : "false") << ",\"mask\":[";
  if (c.has_mask)
    for (int i = 0; i < N; i++) std::cout << (i ? "," : "") << +c.mask[i];
  std::cout << "],\"w_ssim\":";
  bits({c.w_ssim});
  std::cout << ",\"saturation\":";
  bits({c.sat});
  std::cout << ",\"render\":";
  bits(c.render);
  std::cout << ",\"target\":";
  bits(c.target);
}
int main(int argc, char** argv) {
#ifdef SPIRULA_SSIM_COMPOSITION
  const bool composition = true;
  (void)argc;
  (void)argv;
#else
  const bool composition = false;
  (void)argc;
  (void)argv;
#endif
  auto cases = make_cases();
  std::cout << "{\"scope\":\"" << (composition ? "full_composition" : "isolated")
            << "\",\"cases\":[";
  for (size_t k = 0; k < cases.size(); k++) {
    auto& c = cases[k];
    const int H = c.H, W = c.W, N = H * W;
    auto r = upload(c.render), g = upload(c.target);
    auto m = upload(c.mask);
    auto grad = upload(std::vector<float>(3 * N, 0.f));
    auto map = upload(std::vector<float>(N, 0.f));
    float ssim = 0.f;
#ifdef SPIRULA_SSIM_COMPOSITION
    {
      auto ts = upload(std::vector<float>(N, .5f));
      auto v = std::vector<float>((int)LossIndex::length, 0.f);
      auto vp = upload(v);
      std::array<float, (int)LossWeightIndex::length> weights{};
      PerPixelGrads out{};
      out.v_render_rgb = tv(grad, {1, H, W, 3});
      std::vector<bool> needs(13, false);
      needs[0] = true;
      auto once = [&]() {
        backend::memset_async(grad, 0, 3 * N * sizeof(float),
                              backend::kDefaultStream);
        backend::memset_async(map, 0, N * sizeof(float), backend::kDefaultStream);
        return compute_multi_scale_per_pixel_losses(
            1, tv(r, {1, H, W, 3}), tv(g, {1, H, W, 3}), nil(), nil(), nil(),
            nil(), nil(), tv(ts, {1, H, W, 1}), nil(), nil(), nil(), nil(), nil(),
            c.has_mask ? TorchTensorView{(uint64_t)m, 1u, {1, H, W, 1}} : nil(),
            c.has_mask, weights, c.w_ssim, (int)PerceptualLoss::Ssim, c.sat,
            tv(vp, {(int)LossIndex::length}), needs, 1, nil(),
            tv(map, {1, H, W, 1}), (int)DensifyLossMapMode::SsimFull, .75f, 0.f,
            out);
      };
      once();
      backend::device_synchronize();
      auto loss = once();
      backend::device_synchronize();
      ssim = loss.ssim;
      for (void* p : {(void*)ts, (void*)vp}) backend::device_free(p);
    }
#else
    {
      auto once = [&]() {
        backend::memset_async(grad, 0, 3 * N * sizeof(float),
                              backend::kDefaultStream);
        backend::memset_async(map, 0, N * sizeof(float), backend::kDefaultStream);
        return fused_ssim_inplace_vk(
            tv(r, {1, H, W, 3}), tv(g, {1, H, W, 3}),
            c.has_mask ? TorchTensorView{(uint64_t)m, 1u, {1, H, W, 1}} : nil(),
            -c.w_ssim, tv(grad, {1, H, W, 3}), true, tv(map, {1, H, W, 1}),
            c.w_ssim, (int)SsimLossMapMode::SsimFull, c.sat, BLUR_TOL);
      };
      once();
      backend::device_synchronize();
      ssim = once();
      backend::device_synchronize();
    }
#endif
    emit_case_prefix(k, c);
    std::cout << ",\"ssim\":";
    bits({ssim});
    std::cout << ",\"gradient\":";
    bits(readf(grad, 3 * N));
    std::cout << ",\"map\":";
    bits(readf(map, N));
    std::cout << "}";
    for (void* p : {(void*)r, (void*)g, (void*)m, (void*)grad, (void*)map})
      backend::device_free(p);
  }
  std::cout << "]}\n";
}
