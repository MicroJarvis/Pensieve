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
                                const std::vector<int32_t>& train, const std::vector<int32_t>& sizes, int batch) {
  DataManagerConfig cfg;
  cfg.cache_mode = mode;
  cfg.train_batch_size = batch;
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
  if(argc!=2) return 2;
  fs::path root(argv[1]); fs::create_directories(root);
  std::cout << "{\"cases\":[";
  bool first=true;
  for(int n: {1,2,5,7,14,313}) for(int batch: {2,3}) {
    auto dir=root/(std::to_string(n)+"-"+std::to_string(batch));fs::create_directories(dir);
    std::vector<int32_t> train;for(int i=0;i<n;++i)train.push_back(n-1-i);
    auto dm=make_manager(CacheMode::CPU,42,dir,train,{},batch);
    if(!first)std::cout<<',';first=false;
    std::cout<<"{\"n\":"<<n<<",\"batch\":"<<batch<<",\"seed\":42,\"steps\":[";
    for(int i=0;i<3*((n+batch-1)/batch);++i){
      auto& st=dm.next_train_step();if(st.subs.size()!=1)return 3;
      if(i)std::cout<<',';emit_indices(st.subs[0]->indices);
    }
    std::cout<<"]}";
  }
  std::cout<<"]}\n";
}
