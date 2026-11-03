// Offline observer of unmodified compute_multi_scale_per_pixel_losses.
// Includes archived PerPixelLoss.cpp so the original unit is compiled here;
// no cloned C++ algorithm. Modes: rgbl2 | default | allmask.
#include <kernels/loss/PerPixelLoss.cuh>
#include <core/Tensor.h>
#include "PERPIXEL_LOSS_CPP_INCLUDE"
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using backend::MemcpyKind;

template <class T>
T* upload(const std::vector<T>& v) {
  auto p = (T*)backend::device_malloc(
      std::max<size_t>(4, (v.size() * sizeof(T) + 3) / 4 * 4));
  if (!v.empty())
    backend::memcpy_sync(p, v.data(), v.size() * sizeof(T),
                         MemcpyKind::HostToDevice);
  return p;
}
TorchTensorView tv(void* p, std::vector<int64_t> dims) {
  return {(uint64_t)p, 4u, dims};
}
TorchTensorView nil() { return tv(nullptr, {0}); }
std::vector<float> readf(void* p, size_t n) {
  std::vector<float> v(n);
  backend::memcpy_sync(v.data(), p, n * 4, MemcpyKind::DeviceToHost);
  return v;
}
void bits(const std::vector<float>& v) {
  std::cout << '[';
  for (size_t i = 0; i < v.size(); i++) {
    uint32_t u;
    std::memcpy(&u, &v[i], 4);
    std::cout << (i ? "," : "") << u;
  }
  std::cout << ']';
}

struct Input {
  std::string name;
  int w, h, levels;
  std::vector<float> render, target;
  std::vector<uint8_t> mask;
  float w_ssim = 0.f;
  int perceptual = (int)PerceptualLoss::Ssim;
  int densify_map = (int)DensifyLossMapMode::LossFull;
  bool pass_map_buffer = true;
  float saturation = -1.f;
};
struct Output {
  float rgb_loss;
  float raw_rgb_l2;
  std::vector<float> grad, map;
};

enum class Mode {
  Rgbl2,
  Default,
  Allmask,
  Underflow,
  SparseUnderflow,
  ScoreMap
};

Output evaluate(const Input& c, Mode mode, bool with_fd) {
  int n = c.w * c.h;
  auto r = upload(c.render), g = upload(c.target);
  auto m = upload(c.mask);
  auto ts = upload(std::vector<float>(n, .5f));
  auto grad = upload(std::vector<float>(n * 3, 0.f));
  auto map = upload(std::vector<float>(n, 0.f));
  std::vector<float> up((int)LossIndex::length, 0.f);
  up[(int)LossIndex::RgbLoss] = 1.f;
  auto u = upload(up);
  PerPixelGrads out{};
  out.v_render_rgb = tv(grad, {1, c.h, c.w, 3});
  std::vector<bool> needs(13, false);
  needs[0] = true;
  std::array<float, (int)LossWeightIndex::length> weights{};
  float w_ssim = c.w_ssim;
  int perceptual = c.perceptual;
  int densify_map = c.densify_map;
  if (mode == Mode::Rgbl2) {
    weights[(int)LossWeightIndex::RgbSupL2] = 1.f;
    w_ssim = 0.f;
    perceptual = (int)PerceptualLoss::Ssim;
    densify_map = (int)DensifyLossMapMode::LossFull;
  } else if (mode != Mode::ScoreMap) {
    weights[(int)LossWeightIndex::RgbSupL1] = .8f;
    w_ssim = .2f;
    perceptual = (int)PerceptualLoss::SsimBlurTolerant;
    densify_map = (int)DensifyLossMapMode::LossFull;
  } else {
    weights[(int)LossWeightIndex::RgbSupL1] = .8f;
  }
  TorchTensorView map_view =
      c.pass_map_buffer ? tv(map, {1, c.h, c.w, 1}) : nil();
  compute_multi_scale_per_pixel_losses(
      c.levels, tv(r, {1, c.h, c.w, 3}), tv(g, {1, c.h, c.w, 3}), nil(), nil(),
      nil(), nil(), nil(), tv(ts, {1, c.h, c.w, 1}), nil(), nil(), nil(), nil(),
      nil(),
      c.mask.empty()
          ? nil()
          : TorchTensorView{(uint64_t)m, 1u, {1, c.h, c.w, 1}},
      !c.mask.empty(), weights, w_ssim, perceptual, c.saturation,
      tv(u, {(int)LossIndex::length}), needs, 1, nil(), map_view, densify_map,
      .75f, 0.f, out);
  backend::device_synchronize();
  void* total = nullptr;
  size_t bytes = 0;
  if (!DevicePool::global().lookup(PoolSlot::PplTotalLosses, kSubMain, total,
                                   bytes) ||
      bytes < (int)LossIndex::length * 4)
    throw std::runtime_error("current native total missing");
  auto values = readf(total, (int)LossIndex::length);
  float raw_l2 = 0.f;
  void* raw = nullptr;
  size_t raw_bytes = 0;
  if (DevicePool::global().lookup(PoolSlot::PplRawLosses, kSubMain, raw,
                                  raw_bytes) &&
      raw_bytes >= (int)RawLossIndex::length * 4) {
    auto raw_values = readf(raw, (int)RawLossIndex::length);
    raw_l2 = raw_values[(int)RawLossIndex::RgbL2];
  }
  Output o{values[(int)LossIndex::RgbLoss], raw_l2, readf(grad, n * 3),
           c.pass_map_buffer ? readf(map, n) : std::vector<float>{}};
  (void)with_fd;
  for (void* p : {(void*)r, (void*)g, (void*)m, (void*)ts, (void*)grad,
                  (void*)map, (void*)u})
    backend::device_free(p);
  return o;
}

Input make(const char* name, int w, int h, int levels, int valid) {
  Input c{name, w, h, levels, {}, {}, {}};
  for (int i = 0; i < w * h; i++) {
    c.render.insert(c.render.end(),
                    {.1f + .017f * (i % 7), .3f + .013f * (i % 5),
                     .6f - .011f * (i % 3)});
    c.target.insert(c.target.end(),
                    {.25f + .007f * (i % 3), .18f + .009f * (i % 7),
                     .4f + .021f * (i % 5)});
  }
  if (valid >= 0) {
    c.mask.resize(w * h);
    for (int i = 0; i < w * h; i++) c.mask[i] = (i % 4) < valid;
  }
  return c;
}

std::vector<Input> make_cases(Mode mode) {
  std::vector<Input> cases;
  if (mode == Mode::Rgbl2) {
    for (auto c : {make("2x2_unmasked_1", 2, 2, 1, -1),
                   make("2x2_unmasked_2", 2, 2, 2, -1),
                   make("2x2_mask2_1", 2, 2, 1, 2),
                   make("2x2_mask2_2", 2, 2, 2, 2),
                   make("2x2_mask3_2", 2, 2, 2, 3),
                   make("3x3_odd_2", 3, 3, 2, -1),
                   make("8x1_skinny_1", 8, 1, 1, -1),
                   make("8x1_skinny_2", 8, 1, 2, -1),
                   make("1x8_skinny_2", 1, 8, 2, -1),
                   make("8x1_skinny_4", 8, 1, 4, -1)})
      cases.push_back(c);
    return cases;
  }
  if (mode == Mode::Underflow) {
    // 2x2 unmasked, render=0, target=delta; exposes FP32 raw RGBL2 FTZ.
    for (float delta : {1.e-15f, 1.e-20f, 1.e-23f, 1.e-25f})
      for (int levels : {1, 2, 3, 4}) {
        uint32_t u;
        std::memcpy(&u, &delta, 4);
        Input c;
        c.name = "delta_" + std::to_string(delta) + "_bits" +
                 std::to_string(u) + "_s" + std::to_string(levels);
        c.w = 2;
        c.h = 2;
        c.levels = levels;
        c.render.assign(12, 0.f);
        c.target.assign(12, delta);
        cases.push_back(c);
      }
    return cases;
  }
  if (mode == Mode::SparseUnderflow) {
    // 2x2 unmasked, render=0, only target[0] (pixel0 R) = delta.
    // Dense underflow keeps full RGB; this exposes whole-reduce /N FTZ:
    // positive normal raw RGBL2 can still yield nonfinite grads after /mask_count.
    for (float delta : {2.e-18f, 2.e-19f, 3.e-19f, 1.e-19f})
      for (int levels : {1, 2, 3, 4}) {
        uint32_t u;
        std::memcpy(&u, &delta, 4);
        Input c;
        c.name = "sparse_bits" + std::to_string(u) + "_s" +
                 std::to_string(levels);
        c.w = 2;
        c.h = 2;
        c.levels = levels;
        c.render.assign(12, 0.f);
        c.target.assign(12, 0.f);
        c.target[0] = delta;
        cases.push_back(c);
      }
    return cases;
  }
  if (mode == Mode::ScoreMap) {
    // Plain+BT × admitted map modes × small shapes/levels; includes λ=0.
    struct MapSpec {
      const char* tag;
      int mode;
      bool pass_buf;
    };
    const MapSpec maps[] = {
        {"none", (int)DensifyLossMapMode::None, false},
        {"loss_full", (int)DensifyLossMapMode::LossFull, true},
        {"ssim_full", (int)DensifyLossMapMode::SsimFull, true},
        {"ssim_cs", (int)DensifyLossMapMode::SsimContrastStruct, true},
        {"ssim_structure", (int)DensifyLossMapMode::SsimStructure, true},
    };
    struct PercSpec {
      const char* tag;
      int id;
    };
    const PercSpec percs[] = {
        {"ssim", (int)PerceptualLoss::Ssim},
        {"ssim_blur_tolerant", (int)PerceptualLoss::SsimBlurTolerant},
    };
    for (auto perc : percs)
      for (auto map : maps)
        for (float lambda : {0.2f, 0.0f})
          for (auto shape : {std::pair<int, int>{3, 3}, {8, 1}, {2, 2}})
            for (int levels : {1, 2})
              for (int valid : {-1, 2}) {
                auto c = make("", shape.first, shape.second, levels, valid);
                c.w_ssim = lambda;
                c.perceptual = perc.id;
                c.densify_map = map.mode;
                c.pass_map_buffer = map.pass_buf;
                c.name = std::string(perc.tag) + "_" + map.tag + "_l" +
                         std::to_string(lambda) + "_" +
                         std::to_string(shape.first) + "x" +
                         std::to_string(shape.second) + "_s" +
                         std::to_string(levels) + "_mask" +
                         std::to_string(valid);
                cases.push_back(c);
              }
    // Interior low-variance windows expose contraction/normalizer regressions.
    for (auto perc : percs)
      for (int map : {3, 4})
        for (float lambda : {0.f, .2f})
          for (int valid : {-1, 1, 2, 3})
            for (int saturated : {0, 1}) {
              auto c = make("", 17, 13, 1, valid);
              c.w_ssim = lambda; c.perceptual = perc.id; c.densify_map = map;
              if (saturated) {
                c.saturation = .9f;
                c.render[0]=c.render[1]=c.render[2]=.99f;
                c.target[0]=c.target[1]=c.target[2]=.98f;
              }
              c.name=std::string(perc.tag)+"_interior_map"+std::to_string(map)+"_lambda"+std::to_string(lambda)+"_mask"+std::to_string(valid)+"_sat"+std::to_string(saturated);
              cases.push_back(c);
            }
    return cases;
  }
  std::vector<int> valids =
      (mode == Mode::Allmask) ? std::vector<int>{0}
                              : std::vector<int>{-1, 1, 2, 3};
  for (auto shape : {std::pair<int, int>{2, 2},
                     {3, 3},
                     {8, 1},
                     {1, 8},
                     {17, 13},
                     {49, 25},
                     {64, 48},
                     {1, 1}})
    for (int levels : {1, 2, 3, 4})
      for (int valid : valids) {
        auto c = make("", shape.first, shape.second, levels, valid);
        c.name = std::to_string(shape.first) + "x" +
                 std::to_string(shape.second) + "_s" +
                 std::to_string(levels) + "_mask" + std::to_string(valid);
        cases.push_back(c);
      }
  return cases;
}

int main(int argc, char** argv) {
  Mode mode = Mode::Default;
  bool with_fd = false;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (a == "--mode" && i + 1 < argc) {
      std::string m = argv[++i];
      if (m == "rgbl2")
        mode = Mode::Rgbl2;
      else if (m == "default")
        mode = Mode::Default;
      else if (m == "allmask")
        mode = Mode::Allmask;
      else if (m == "underflow")
        mode = Mode::Underflow;
      else if (m == "sparse-underflow")
        mode = Mode::SparseUnderflow;
      else if (m == "score-map")
        mode = Mode::ScoreMap;
      else {
        std::cerr << "unknown mode " << m << "\n";
        return 2;
      }
    } else if (a == "--fd") {
      with_fd = true;
    } else {
      std::cerr << "usage: observe --mode "
                   "rgbl2|default|allmask|underflow|sparse-underflow|"
                   "score-map [--fd]\n";
      return 2;
    }
  }
  auto cases = make_cases(mode);
  const char* scope = mode == Mode::Rgbl2
                          ? "original_multiscale_RGBL2_current_total_vs_original_backward"
                      : mode == Mode::ScoreMap
                          ? "original_score_map_plain_bt_raw_modes"
                          : "original_full_default_L1_0.8_BTSSIM_0.2_multiscale";
  std::cout << "{\"scope\":\"" << scope << "\",\"cases\":[";
  bool first = true;
  for (auto c : cases) {
    auto base = evaluate(c, mode, with_fd);
    std::cout << (first ? "" : ",");
    first = false;
    std::cout << "{\"name\":\"" << c.name << "\",\"width\":" << c.w
              << ",\"height\":" << c.h << ",\"levels\":" << c.levels
              << ",\"render\":";
    bits(c.render);
    std::cout << ",\"target\":";
    bits(c.target);
    std::cout << ",\"mask\":[";
    for (size_t i = 0; i < c.mask.size(); i++)
      std::cout << (i ? "," : "") << int(c.mask[i]);
    std::cout << "],\"rgb_loss\":";
    bits({base.rgb_loss});
    if (mode == Mode::Underflow || mode == Mode::SparseUnderflow) {
      std::cout << ",\"current_raw_rgb_l2\":";
      bits({base.raw_rgb_l2});
    }
    if (mode == Mode::ScoreMap) {
      std::cout << ",\"saturation\":";
      bits({c.saturation});
      std::cout << ",\"w_ssim\":";
      bits({c.w_ssim});
      std::cout << ",\"perceptual_loss\":" << c.perceptual
                << ",\"densify_loss_map_mode\":" << c.densify_map
                << ",\"pass_map_buffer\":" << (c.pass_map_buffer ? "true" : "false");
    }
    std::cout << ",\"gradient\":";
    bits(base.grad);
    std::cout << ",\"map\":";
    bits(base.map);
    if (with_fd && mode == Mode::Rgbl2) {
      std::vector<float> fd(c.render.size()), delta(c.render.size());
      for (size_t i = 0; i < c.render.size(); i++) {
        auto up = c, dn = c;
        up.render[i] += .01f;
        dn.render[i] -= .01f;
        auto a = evaluate(up, mode, false), b = evaluate(dn, mode, false);
        double step = double(up.render[i]) - double(dn.render[i]);
        fd[i] = float((double(a.rgb_loss) - double(b.rgb_loss)) / step);
        delta[i] = float(step);
      }
      std::cout << ",\"finite_difference\":";
      bits(fd);
      std::cout << ",\"actual_delta\":";
      bits(delta);
    }
    std::cout << "}";
  }
  std::cout << "]}\n";
  return 0;
}
