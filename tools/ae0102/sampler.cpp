// Standalone DISK first fetch. Compile with -fno-access-control to read the
// actual issued order and MT state under the manager's sampling lock.
#include "app/TrainerCore.h"
#include "config/TrainConfigJson.h"
#include "data/DataManager.cpp"
#include <fstream>
#include <filesystem>
#include <iomanip>
#include <charconv>

template<class T>
static void array(std::ostream& out, const T* p, size_t n) {
    out << '[';
    for (size_t i = 0; i < n; ++i) out << (i ? "," : "") << p[i];
    out << ']';
}

int main(int argc, char** argv) {
    if (argc != 3 && argc != 4) return 2;
    spirula::TrainerSession session;
    std::ifstream config(argv[1]);
    std::string text(std::istreambuf_iterator<char>{config}, {});
    auto& cfg = session.cfg;
    train_config_from_json(json_parse(text), cfg);
    if (cfg.data != argv[2] || cfg.cache_images != "disk" || cfg.view_sampling != "uniform" ||
        cfg.progressive_resolution || cfg.min_renders_per_refine != 0 || cfg.max_batch_per_epoch != 800)
        return 3;
    session.load_dataset();
    const auto& ds = session.ds;
    const auto& post = session.post;
    if (ds.train_indices.size() != 219 || !ds.val_indices.empty() || post.any_warp ||
        session.has_mask || session.has_depth || session.has_normal || post.any_fov_mask) return 4;
    DataManagerConfig dm;
    uint64_t requested_seed = 0;
    if (argc == 4) {
        const std::string value = argv[3];
        const auto parsed = std::from_chars(value.data(), value.data() + value.size(), requested_seed);
        if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() || requested_seed == 0)
            return 2;
        dm.seed = requested_seed;
    }
    dm.cache_mode = CacheMode::DISK;
    dm.train_batch_size = std::max(1, int(double(ds.train_indices.size()) / cfg.max_batch_per_epoch + 0.5));
    dm.val_batch_size = 1;
    dm.load_masks = dm.load_depths = dm.load_normals = false;
    dm.flip_mask = cfg.flip_mask;
    session.set_alpha_config(dm, session.alpha_images);
    dm.mask_boundary_offset = cfg.mask_boundary_offset;
    dm.exif_quarter_turns = ds.exif_quarter_turns;
    dm.deficit_sampling = cfg.view_sampling == "deficit";
    dm.deficit_power = cfg.view_deficit_power;
    dm.deficit_max_ratio = cfg.view_deficit_max_ratio;
    DataManager loader(dm, ds.camera_models, ds.camera_distortions, ds.image_filenames,
        {}, {}, {}, ds.widths, ds.heights, {}, {}, post.viewmats, post.intrins, post.dist_coeffs,
        {}, {}, {}, post.input_intrins, post.input_dist_coeffs, post.redistort_models,
        post.redistort_params, ds.train_indices, ds.val_indices);
    const auto& step = loader.next_train_step();
    const auto& batch = *step.subs.at(0);
    if (step.subs.size() != 1 || batch.indices.size() != 1 || batch.rgb_buffer.size() != 979*546*3) return 5;
    std::ofstream pixels("cpp.rgb", std::ios::binary);
    pixels.write(reinterpret_cast<const char*>(batch.rgb_buffer.data()), batch.rgb_buffer.size());
    pixels.close();
    auto& impl = *loader._impl;
    std::lock_guard<std::mutex> lock(impl._sampling_mu);
    if (impl._train_groups.size() != 1 || impl._issued >= 219 || impl._train_schedule.size() != 219) return 6;
    std::ofstream out("cpp-sampler.json");
    out << std::setprecision(17) << "{\"configured_seed\":" << impl._cfg.seed
        << ",\"seed_source\":\"" << (impl._cfg.seed == 0 ? "steady_clock" : "explicit")
        << "\",\"consumed\":" << batch.indices[0]
        << ",\"workers\":" << impl._cfg.workers_rgb << ",\"prefetch\":" << impl._cfg.prefetch_batches
        << ",\"mt64\":\"" << impl._rng << "\",\"order\":[";
    for (size_t i=0; i<219; ++i) out << (i ? "," : "") << impl._train_schedule[i].at(0).picks.at(0);
    out << "],\"grouped\":";
    array(out, impl._train_groups[0].indices.data(),impl._train_groups[0].indices.size());
    out << ",\"frames\":[";
    for (int i : impl._train_indices) {
        out << (i == impl._train_indices.front() ? "" : ",") << "{\"index\":" << i
            << ",\"name\":" << std::filesystem::path(ds.image_filenames[i]).filename()
            << ",\"size\":[" << ds.widths[i] << ',' << ds.heights[i] << "],\"K\":";
        array(out, &ds.intrins[4*i], 4);
        out << ",\"c2w\":";
        array(out, &ds.c2w[12*i], 12);
        out << '}';
    }
    out << "]}\n";
    out.close();
    return out && pixels ? 0 : 7;
}
