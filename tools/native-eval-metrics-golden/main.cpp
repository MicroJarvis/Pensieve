// Offline observer of unmodified spirula::image_psnr (EvalMetrics.cpp) plus the
// TrainerCore.cpp aggregation seam: sum vector<float> in double, cast to float.
// Includes the archived EvalMetrics.cpp; does not edit the reference tree.
#include "EVAL_METRICS_CPP_INCLUDE"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

static uint32_t fbits(float v) {
  uint32_t u = 0;
  std::memcpy(&u, &v, 4);
  return u;
}

static void emit_f32(float v) {
  if (std::isinf(v) && v > 0) {
    std::cout << "\"+Infinity\"";
  } else {
    std::cout << fbits(v);
  }
}

static void emit_f32_array(const std::vector<float>& v) {
  std::cout << '[';
  for (size_t i = 0; i < v.size(); ++i) {
    if (i) std::cout << ',';
    emit_f32(v[i]);
  }
  std::cout << ']';
}

struct Case {
  const char* id;
  std::vector<std::vector<float>> preds;
  std::vector<std::vector<float>> gts;
  std::vector<uint32_t> widths;
  std::vector<uint32_t> heights;
  std::vector<uint32_t> frame_indices;
  std::vector<std::string> frame_ids;
};

static std::vector<float> flat_rgb(uint32_t w, uint32_t h, float fill) {
  return std::vector<float>(size_t(w) * size_t(h) * 3u, fill);
}

int main() {
  std::vector<Case> cases;

  {
    Case c;
    c.id = "asymmetric_sizes";
    c.frame_indices = {7, 3};
    c.frame_ids = {"heldout-a", "heldout-b"};
    c.widths = {1, 2};
    c.heights = {1, 1};
    c.preds = {flat_rgb(1, 1, 1.0f), flat_rgb(2, 1, 0.1f)};
    c.gts = {flat_rgb(1, 1, 0.0f), flat_rgb(2, 1, 0.0f)};
    cases.push_back(c);
  }
  {
    Case c;
    c.id = "zero_mse_and_finite_scene";
    c.frame_indices = {10, 20};
    c.frame_ids = {"exact", "offset"};
    c.widths = {2, 2};
    c.heights = {2, 1};
    c.preds = {flat_rgb(2, 2, 0.25f), flat_rgb(2, 1, 0.5f)};
    c.gts = {flat_rgb(2, 2, 0.25f), flat_rgb(2, 1, 0.0f)};
    cases.push_back(c);
  }
  {
    Case c;
    c.id = "signed_zero";
    c.frame_indices = {0};
    c.frame_ids = {"signed-zero"};
    c.widths = {1};
    c.heights = {1};
    float nz = 0.0f;
    float pz = -0.0f;
    c.preds = {{nz, nz, nz}};
    c.gts = {{pz, pz, pz}};
    cases.push_back(c);
  }
  {
    Case c;
    c.id = "nontrivial_point_one";
    c.frame_indices = {42};
    c.frame_ids = {"point-one"};
    c.widths = {1};
    c.heights = {1};
    c.preds = {{0.1f, 0.1f, 0.1f}};
    c.gts = {{0.0f, 0.0f, 0.0f}};
    cases.push_back(c);
  }
  {
    Case c;
    c.id = "outside_unit_interval";
    c.frame_indices = {5};
    c.frame_ids = {"hdr-neg"};
    c.widths = {1};
    c.heights = {1};
    c.preds = {{-0.5f, 1.5f, 2.0f}};
    c.gts = {{0.25f, -1.0f, 0.0f}};
    cases.push_back(c);
  }
  {
    Case c;
    c.id = "large_finite";
    c.frame_indices = {9};
    c.frame_ids = {"large"};
    c.widths = {1};
    c.heights = {1};
    c.preds = {{1.0e6f, -1.0e6f, 3.0f}};
    c.gts = {{0.0f, 0.0f, 0.0f}};
    cases.push_back(c);
  }
  {
    Case c;
    c.id = "near_identical";
    c.frame_indices = {100};
    c.frame_ids = {"near"};
    c.widths = {2};
    c.heights = {2};
    c.preds = {flat_rgb(2, 2, 0.5f)};
    c.gts = {flat_rgb(2, 2, 0.5f)};
    // Flip one channel by 1 ULP above 0.5.
    uint32_t bits = fbits(0.5f) + 1u;
    float ulp;
    std::memcpy(&ulp, &bits, 4);
    c.preds[0][3] = ulp;
    cases.push_back(c);
  }

  {
    // Exact f32 inputs chosen to distinguish both image rounding and double
    // aggregation from keeping image doubles or summing in float. Expected
    // results below are still captured from the original image_psnr function.
    Case c; c.id = "both_rounding_boundaries";
    c.frame_indices = {5, 77, 900}; c.frame_ids = {"round-a", "round-b", "round-c"};
    c.widths = {1, 1, 1}; c.heights = {1, 1, 1};
    for (uint32_t raw : {1062410787u, 1059641707u, 1062890243u}) {
      float value; std::memcpy(&value, &raw, 4);
      c.preds.push_back({value, value, value}); c.gts.push_back({0.f, 0.f, 0.f});
    }
    cases.push_back(c);
  }

  std::cout << std::setprecision(17);
  std::cout << "{\n  \"schema\": \"spirula-native-eval-metrics-oracle-v1\",\n";
  std::cout << "  \"reference_commit\": \"9a24f09927944a795e7ba1bd8243a625bf419479\",\n";
  std::cout << "  \"image_psnr\": \"EvalMetrics.cpp:68 float return\",\n";
  std::cout << "  \"scene_avg\": \"TrainerCore.cpp:2320 sum float in double then cast float\",\n";
  std::cout << "  \"cases\": [\n";
  for (size_t ci = 0; ci < cases.size(); ++ci) {
    const Case& c = cases[ci];
    std::vector<float> per_psnr;
    std::vector<double> per_mse;
    for (size_t i = 0; i < c.preds.size(); ++i) {
      const auto& p = c.preds[i];
      const auto& g = c.gts[i];
      int64_t n = (int64_t)p.size();
      // Diagnostic MSE matches image_psnr's double accumulation, before float cast.
      double sse = 0.0;
      for (size_t k = 0; k < p.size(); ++k) {
        double d = (double)p[k] - (double)g[k];
        sse += d * d;
      }
      double mse = sse / (double)std::max<int64_t>(n, 1);
      per_mse.push_back(mse);
      per_psnr.push_back(spirula::image_psnr(p.data(), g.data(), n));
    }
    // TrainerCore aggregation seam.
    double sum = 0.0;
    for (float x : per_psnr) sum += (double)x;
    float scene = (float)(sum / (double)per_psnr.size());

    std::cout << "    {\n";
    std::cout << "      \"id\": \"" << c.id << "\",\n";
    std::cout << "      \"frame_index\": [";
    for (size_t i = 0; i < c.frame_indices.size(); ++i)
      std::cout << (i ? "," : "") << c.frame_indices[i];
    std::cout << "],\n";
    std::cout << "      \"frame_id\": [";
    for (size_t i = 0; i < c.frame_ids.size(); ++i)
      std::cout << (i ? "," : "") << "\"" << c.frame_ids[i] << "\"";
    std::cout << "],\n";
    std::cout << "      \"width\": [";
    for (size_t i = 0; i < c.widths.size(); ++i)
      std::cout << (i ? "," : "") << c.widths[i];
    std::cout << "],\n";
    std::cout << "      \"height\": [";
    for (size_t i = 0; i < c.heights.size(); ++i)
      std::cout << (i ? "," : "") << c.heights[i];
    std::cout << "],\n";
    std::cout << "      \"pred_f32_bits\": [";
    for (size_t i = 0; i < c.preds.size(); ++i) {
      if (i) std::cout << ',';
      emit_f32_array(c.preds[i]);
    }
    std::cout << "],\n";
    std::cout << "      \"gt_f32_bits\": [";
    for (size_t i = 0; i < c.gts.size(); ++i) {
      if (i) std::cout << ',';
      emit_f32_array(c.gts[i]);
    }
    std::cout << "],\n";
    std::cout << "      \"mse_f64_bits\": [";
    for (size_t i = 0; i < per_mse.size(); ++i) {
      if (i) std::cout << ',';
      uint64_t u = 0;
      std::memcpy(&u, &per_mse[i], 8);
      std::cout << u;
    }
    std::cout << "],\n";
    std::cout << "      \"psnr_f32_bits\": ";
    emit_f32_array(per_psnr);
    std::cout << ",\n";
    std::cout << "      \"scene_psnr_f32_bits\": ";
    emit_f32(scene);
    std::cout << "\n    }" << (ci + 1 < cases.size() ? "," : "") << "\n";
  }
  std::cout << "  ]\n}\n";
  return 0;
}
