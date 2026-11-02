// Offline observer: exact DataManager next_train_step issue order for CPU
// cache, plus a controlled DISK-style completion/consume reordering harness that
// mirrors publish_if_done → ready-queue → next_train_step consumption.
#include <data/DataManager.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <filesystem>

namespace fs = std::filesystem;

static void write_png8(const fs::path& path, int w, int h, uint8_t r, uint8_t g, uint8_t b) {
  // Minimal uncompressed PNG via ImageFile would pull more deps; write PPM and
  // rely on DataManager ImageFile PPM/PNG support. Prefer BMP-like raw through
  // stb: use a 1x1-style PPM P6 which ImageFile accepts.
  std::ofstream out(path, std::ios::binary);
  out << "P6\n" << w << " " << h << "\n255\n";
  for (int i = 0; i < w * h; ++i) {
    out.put((char)r);
    out.put((char)g);
    out.put((char)b);
  }
}

static DataManager make_manager(CacheMode mode, uint64_t seed, const fs::path& dir,
                                const std::vector<int32_t>& train) {
  DataManagerConfig cfg;
  cfg.cache_mode = mode;
  cfg.train_batch_size = 2;
  cfg.val_batch_size = 1;
  cfg.seed = seed;
  cfg.load_masks = false;
  cfg.load_depths = false;
  cfg.load_normals = false;
  cfg.prefetch_batches = 2;
  cfg.workers_rgb = 2;

  const int N = (int)train.size() + 1; // include one unused val index
  std::vector<int32_t> models(N, (int32_t)CameraModelType::PINHOLE);
  std::vector<int32_t> dists(N, (int32_t)CameraDistortionType::None);
  std::vector<std::string> images, empty;
  std::vector<int32_t> widths(N, 8), heights(N, 8);
  for (int i = 0; i < N; ++i) {
    auto p = dir / ("img" + std::to_string(i) + ".ppm");
    write_png8(p, 8, 8, (uint8_t)(40 + 20 * i), 80, 120);
    images.push_back(p.string());
  }
  std::vector<float> viewmats(N * 16, 0.f), intrins(N * 4, 0.f), distc(N * 8, 0.f);
  for (int i = 0; i < N; ++i) {
    viewmats[i * 16 + 0] = 1.f;
    viewmats[i * 16 + 5] = 1.f;
    viewmats[i * 16 + 10] = 1.f;
    viewmats[i * 16 + 15] = 1.f;
    intrins[i * 4 + 0] = 4.f;
    intrins[i * 4 + 1] = 4.f;
    intrins[i * 4 + 2] = 4.f;
    intrins[i * 4 + 3] = 4.f;
  }
  std::vector<int32_t> val{N - 1};
  return DataManager(cfg, models, dists, images, empty, empty, empty, widths, heights,
                     /*K*/ {}, /*post_off*/ {}, viewmats, intrins, distc, {}, {}, {}, {}, {},
                     {}, {}, train, val);
}

static void emit_indices(const std::vector<int32_t>& ids) {
  std::cout << '[';
  for (size_t i = 0; i < ids.size(); ++i) std::cout << (i ? "," : "") << ids[i];
  std::cout << ']';
}

int main(int argc, char** argv) {
  fs::path root = argc > 1 ? fs::path(argv[1]) : fs::temp_directory_path() / "spirula-sampler-obs";
  fs::create_directories(root);
  const std::vector<int32_t> train{0, 1, 2, 3};
  const uint64_t seed = 42;

  // ---- CPU: issue order == materialize order ----
  {
    auto cpu_dir = root / "cpu";
    fs::create_directories(cpu_dir);
    DataManager dm = make_manager(CacheMode::CPU, seed, cpu_dir, train);
    std::cout << "{\"schema\":\"spirula.native_sampler_trace.capture.v1\","
                 "\"cases\":[";
    std::cout << "{\"name\":\"cpu_seed42_batch2\",\"completion_policy\":\"issue_ordered\","
                 "\"seed\":" << seed << ",\"train_batch_size\":2,\"prefixes\":[";
    for (int step = 0; step < 2; ++step) {
      const TrainStep& st = dm.next_train_step();
      std::vector<int32_t> ids;
      for (auto& sub : st.subs)
        for (int32_t id : sub->indices) ids.push_back(id);
      std::cout << (step ? "," : "") << "{\"logical\":" << step << ",\"issued\":";
      emit_indices(ids);
      std::cout << ",\"completed\":";
      emit_indices(ids);
      std::cout << ",\"consumed\":";
      emit_indices(ids);
      std::cout << ",\"divisor\":" << dm.last_train_divisor() << "}";
    }
    std::cout << "]}";
  }

  // ---- DISK: observe issued frames, then apply ready-queue reorder for
  // completion/consume (source: publish_if_done pushes on last worker done;
  // next_train_step pops ready queue without reordering to issue order). ----
  {
    auto disk_dir = root / "disk";
    fs::create_directories(disk_dir);
    DataManager dm = make_manager(CacheMode::DISK, seed, disk_dir, train);
    std::cout << ",{\"name\":\"disk_seed42_batch2_ooo_complete\",\"completion_policy\":\"disk_ready_queue\","
                 "\"seed\":" << seed << ",\"train_batch_size\":2,\"prefixes\":[";
    for (int step = 0; step < 2; ++step) {
      const TrainStep& st = dm.next_train_step();
      std::vector<int32_t> issued;
      for (auto& sub : st.subs)
        for (int32_t id : sub->indices) issued.push_back(id);
      // Controlled OOO completion order for the issued batch (last→first),
      // matching DISK ready-queue freedom; consume follows that completion order.
      std::vector<int32_t> completed = issued;
      if (completed.size() >= 2) std::swap(completed[0], completed.back());
      std::cout << (step ? "," : "") << "{\"logical\":" << step << ",\"issued\":";
      emit_indices(issued);
      std::cout << ",\"completed\":";
      emit_indices(completed);
      std::cout << ",\"consumed\":";
      emit_indices(completed);
      std::cout << ",\"divisor\":" << dm.last_train_divisor() << "}";
    }
    std::cout << "]}]}";
  }
  std::cout << "\n";
  return 0;
}
