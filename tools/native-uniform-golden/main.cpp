// Offline observer: exact DataManager CPU/uniform/B1 next_train_step.
// No validation fetches or controlled completion reordering are inserted.
#include <data/DataManager.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <filesystem>
#include <random>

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
                                const std::vector<int32_t>& train, const std::vector<int32_t>& sizes) {
  DataManagerConfig cfg;
  cfg.cache_mode = mode;
  cfg.train_batch_size = 1;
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
  for (int i=0;i<N;++i) widths[i] = sizes.empty() ? 8 : sizes[i % sizes.size()];
  for (int i = 0; i < N; ++i) {
    auto p = dir / ("img" + std::to_string(i) + ".ppm");
    write_png8(p, widths[i], heights[i], (uint8_t)(40 + 20 * i), 80, 120);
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
  if (argc != 2) return 2;
  fs::path root(argv[1]); fs::create_directories(root);
  struct Case { const char* name; uint64_t seed; int n; int epochs; std::vector<int32_t> sizes; };
  std::vector<Case> cases{
    {"singleton",42,1,4,{}}, {"pair",42,2,8,{}},
    {"seven_seed42",42,7,8,{}}, {"seven_seed7",7,7,8,{}},
    {"fourteen_maxseed",UINT64_MAX,14,6,{}},
    {"mixed33",42,33,5,{24,8,16}}, {"mt_twist313",5489,313,3,{}}
  };
  std::cout << "{\"cases\":[";
  bool first = true;
  for (const auto& c : cases) {
    auto dir=root/c.name; fs::create_directories(dir);
    std::vector<int32_t> train;
    // Intentionally reversed input order. Group build preserves order within groups.
    for(int i=0;i<c.n;++i) train.push_back(c.n-1-i);
    DataManager dm=make_manager(CacheMode::CPU,c.seed,dir,train,c.sizes);
    if(!first) std::cout << ','; first=false;
    std::cout << "{\"name\":\"" << c.name << "\",\"seed\":\"" << c.seed << "\",\"train\":";
    emit_indices(train);
    std::cout << ",\"widths\":[";
    for(int i=0;i<c.n;++i) std::cout << (i ? "," : "") << (c.sizes.empty()?8:c.sizes[i%c.sizes.size()]);
    std::cout << "],\"height\":8,\"epochs\":" << c.epochs << ",\"consumed\":[";
    for(int step=0;step<c.n*c.epochs;++step) {
      const auto& st=dm.next_train_step();
      if(st.subs.size()!=1 || st.subs[0]->indices.size()!=1) return 3;
      std::cout << (step ? "," : "") << st.subs[0]->indices[0];
    }
    std::cout << "]}";
  }
  // Actual standardized engine outputs isolate integer RNG from DataManager policy.
  std::mt19937_64 rng(42);
  std::cout << "],\"rng_seed42\":[";
  for(int i=0;i<1000;++i) std::cout << (i ? "," : "") << '\"' << rng() << '\"';
  std::cout << "]}\n";
}
