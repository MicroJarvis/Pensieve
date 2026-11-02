// Offline observer: original increment_int32_inplace then fused update APIs
// in EngineOptim order. No host-side age rewrite as the oracle.
#include <kernels/optim/Optimizer.cuh>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>
#include <array>
#include <cmath>
#include <string>

using backend::MemcpyKind;
template <class T>
void integers(const std::vector<T>& v) {
  std::cout << '[';
  for (size_t i = 0; i < v.size(); i++) std::cout << (i ? "," : "") << +v[i];
  std::cout << ']';
}
void bits(const std::vector<float>& v) {
  std::vector<uint32_t> u(v.size());
  std::memcpy(u.data(), v.data(), v.size() * 4);
  integers(u);
}
template <class T>
T* upload(const std::vector<T>& h) {
  T* d = (T*)backend::device_malloc(std::max<size_t>(h.size(), 1) * sizeof(T));
  if (!h.empty())
    backend::memcpy_sync(d, h.data(), h.size() * sizeof(T), MemcpyKind::HostToDevice);
  return d;
}
template <class T>
std::vector<T> read(T* d, size_t n) {
  std::vector<T> h(n);
  if (n) backend::memcpy_sync(h.data(), d, n * sizeof(T), MemcpyKind::DeviceToHost);
  return h;
}
TorchTensorView ttv(void* p, std::vector<int64_t> shape) {
  return std::make_tuple((uint64_t)p, 4u, std::move(shape));
}
DeviceTensorFloatND dt(void* p, std::vector<int64_t> shape) {
  shape.push_back(1);
  return DeviceTensorFloatND(ttv(p, std::move(shape)));
}
template <class T>
DeviceVector<T> dv(void* p, int64_t n) {
  return DeviceVector<T>(
      std::make_tuple((uint64_t)p, (uint32_t)sizeof(T), std::vector<int64_t>{n, 1}));
}
void emit_tensors(const std::array<std::vector<float>, 6>& values, const char* names[6]) {
  std::cout << '{';
  for (int a = 0; a < 6; a++) {
    std::cout << (a ? "," : "") << '"' << names[a] << "\":";
    bits(values[a]);
  }
  std::cout << '}';
}

int main() {
  const int n = 3, cap = 5, sh = 2, sb = 0;
  const int stride = 3 * (sh * (sh + 2) + 2 * sb);
  const int widths[6] = {3, 4, 3, 1, 3, stride};
  const char* names[6] = {"means", "quats_wxyz", "scales_log", "opacities_logit",
                          "features_dc", "features_sh"};
  std::array<std::vector<float>, 6> params, grads, m1, m2;
  for (int a = 0; a < 6; a++) {
    for (auto* v : {&params[a], &grads[a], &m1[a], &m2[a]})
      v->assign(size_t(cap) * widths[a], 0.f);
    for (int i = 0; i < n; i++)
      for (int j = 0; j < widths[a]; j++) {
        const int at = i * widths[a] + j;
        params[a][at] = float((i * 13 + j * 7) % 23 - 11) * 0.0625f;
        grads[a][at] = float((i * 11 + j * 3 + a * 5) % 17 - 8) * 0.00390625f;
        m1[a][at] = float((i * 7 + j * 3) % 11 - 5) * 0.00048828125f;
        m2[a][at] = float(1 + (i + j) % 7) * 0.0000152587890625f;
      }
  }
  for (int i = 0; i < n; i++) {
    params[0][3 * i + 2] = -2.f - i * 0.1f;
    const float q[4] = {0.8f, 0.3f, -0.2f, 0.5f};
    for (int j = 0; j < 4; j++) params[1][4 * i + j] = q[j];
    for (int j = 0; j < 3; j++) params[2][3 * i + j] = -2.f + float((i + j * 3) % 11) * 0.25f;
    params[3][i] = i % 3 == 0 ? 0.0f : (i % 3 == 1 ? 2.f : -3.f);
  }
  // Mixed imported ages: active zero/nonzero mix; inactive capacity also aged.
  std::vector<int32_t> steps = {0, 4, 0, 7, 2};
  std::vector<float> radii(cap, 0.f), scores(cap, 0.f);
  std::vector<uint32_t> visits(cap, 0);
  for (int i = 0; i < n; i++) {
    radii[i] = float(1 + i % 5) * 0.125f;
    visits[i] = uint32_t((i + 1) | ((i + 2) << 16));
  }
  // Second active has zero opacity grad => unrendered for reg gate.
  grads[3][1] = 0.f;

  const float lr_mean = .00016f, lr_quat = .001f, lr_scale = .005f, lr_opac = .05f,
              lr_dc = .0025f, lr_sh = .000125f, lr_sb = .0007f, gs = .5f, eps_tr = .0001f;
  const float ratio = 4.f, scale_reg = .1f, mcmc_op = .05f, mcmc_scale = .02f, erank = .1f,
              erank_s3 = .05f, quat_reg = .1f, dc_reg = .01f, sh_reg = .01f, screen_limit = .3f,
              screen_penalty = 1.5f;

  std::array<float*, 6> p{}, g{}, a{}, b{};
  for (int j = 0; j < 6; j++) {
    p[j] = upload(params[j]);
    g[j] = upload(grads[j]);
    a[j] = upload(m1[j]);
    b[j] = upload(m2[j]);
  }
  float* r = upload(radii);
  float* score = upload(scores);
  int32_t* st = upload(steps);
  uint32_t* vis = upload(visits);

  std::cout << "{\"schema\":\"spirula.native_step_counters.v1\",\"count\":" << n
            << ",\"capacity\":" << cap << ",\"sh\":" << sh << ",\"sb\":" << sb
            << ",\"config\":{\"scale_agnostic\":true,\"color_trust\":false,\"linear\":false,"
               "\"per_splat_steps\":true,\"zero_grad\":true,\"reg_rendered_only\":true,"
               "\"lr_means\":"
            << lr_mean << ",\"lr_quats\":" << lr_quat << ",\"lr_scales\":" << lr_scale
            << ",\"lr_opacities\":" << lr_opac << ",\"lr_dc\":" << lr_dc << ",\"lr_sh\":" << lr_sh
            << ",\"lr_sb\":" << lr_sb << ",\"grad_scale\":" << gs << ",\"eps_tr\":" << eps_tr
            << ",\"max_gauss_ratio\":" << ratio << ",\"scale_reg\":" << scale_reg
            << ",\"mcmc_opacity_reg\":" << mcmc_op << ",\"mcmc_scale_reg\":" << mcmc_scale
            << ",\"erank_reg\":" << erank << ",\"erank_s3\":" << erank_s3
            << ",\"quat_norm_reg\":" << quat_reg << ",\"dc_reg\":" << dc_reg << ",\"sh_reg\":"
            << sh_reg << ",\"max_screen_size\":" << screen_limit
            << ",\"screen_penalty\":" << screen_penalty << "},\"input\":";
  emit_tensors(params, names);
  std::cout << ",\"grad\":";
  emit_tensors(grads, names);
  std::cout << ",\"m1\":";
  emit_tensors(m1, names);
  std::cout << ",\"m2\":";
  emit_tensors(m2, names);
  std::cout << ",\"radii\":";
  bits(radii);
  std::cout << ",\"steps_initial\":";
  integers(steps);
  std::cout << ",\"visits\":";
  integers(visits);
  std::cout << ",\"prefixes\":[";

  for (int round = 0; round < 3; round++) {
    auto initial = read(st, cap);
    // Engine order: increment full allocated capacity, then launch with those ages.
    increment_int32_inplace(dv<int32_t>(st, cap), cap);
    backend::device_synchronize();
    auto after_inc = read(st, cap);
    ColorTrustState ct{};
    NonShQuantState nq{};
    GradQuantBuffers gq{};
    SplatVisitState visit{};
    visit.counters = vis;
    visit.skip_unrendered_reg = true;
    // Kernel consumes the live-N view of the capacity buffer (engine pattern).
    auto step_view = dv<int32_t>(st, n);
    fused_optim_3dgs_geometry(
        n, dv<float3>(p[0], n), dv<float3>(g[0], n), dv<float3>(a[0], n), dv<float3>(b[0], n),
        dv<float4>(p[1], n), dv<float4>(g[1], n), dv<float4>(a[1], n), dv<float4>(b[1], n),
        dv<float3>(p[2], n), dv<float3>(g[2], n), dv<float3>(a[2], n), dv<float3>(b[2], n),
        dv<float>(p[3], n), dv<float>(g[3], n), dv<float>(a[3], n), dv<float>(b[3], n),
        dv<float3>(p[4], n), dv<float3>(g[4], n), dv<float>(r, n), dv<float>(score, n), lr_mean,
        lr_quat, lr_scale, lr_opac, lr_dc, ratio, scale_reg, mcmc_op, mcmc_scale, erank, erank_s3,
        quat_reg, dc_reg, sh_reg, screen_limit, screen_penalty, true, ct, nq, visit, gq,
        /*scalar unused when per-splat*/ 1, step_view, gs, true);
    backend::device_synchronize();
    fused_adam_step(n, dt(p[4], {n, 3}), dt(g[4], {n, 3}), dt(a[4], {n, 3}), dt(b[4], {n, 3}),
                    lr_dc, 1, step_view, dc_reg * float(n), .5f / .28209479177387814f,
                    SbOptimCells{}, gs, true);
    backend::device_synchronize();
    if (stride > 0) {
      fused_adam_step(n, dt(p[5], {n, stride / 3, 3}), dt(g[5], {n, stride / 3, 3}),
                      dt(a[5], {n, stride / 3, 3}), dt(b[5], {n, stride / 3, 3}), lr_sh, 1,
                      step_view, sh_reg, 0.f, SbOptimCells{}, gs, true);
      backend::device_synchronize();
    }
    for (int j = 0; j < 6; j++) {
      params[j] = read(p[j], params[j].size());
      grads[j] = read(g[j], grads[j].size());
      m1[j] = read(a[j], m1[j].size());
      m2[j] = read(b[j], m2[j].size());
    }
    auto after = read(st, cap);
    std::cout << (round ? "," : "") << "{\"logical\":" << round << ",\"steps_initial\":";
    integers(initial);
    std::cout << ",\"steps_after_increment\":";
    integers(after_inc);
    std::cout << ",\"steps_kernel_input\":";
    integers(std::vector<int32_t>(after_inc.begin(), after_inc.begin() + n));
    std::cout << ",\"steps_after_update\":";
    integers(after);
    std::cout << ",\"output\":";
    emit_tensors(params, names);
    std::cout << ",\"output_m1\":";
    emit_tensors(m1, names);
    std::cout << ",\"output_m2\":";
    emit_tensors(m2, names);
    std::cout << ",\"output_visits\":";
    integers(read(vis, cap));
    std::cout << ",\"output_score\":";
    bits(read(score, cap));
    std::cout << "}";
  }
  std::cout << "]}\n";
  for (int j = 0; j < 6; j++) {
    backend::device_free(p[j]);
    backend::device_free(g[j]);
    backend::device_free(a[j]);
    backend::device_free(b[j]);
  }
  backend::device_free(r);
  backend::device_free(score);
  backend::device_free(st);
  backend::device_free(vis);
  return 0;
}
