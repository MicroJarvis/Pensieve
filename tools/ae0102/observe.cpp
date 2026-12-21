// Host-only observer at TrainerCore.cpp's seed_world boundary. No engine setup.
#include "app/TrainerCore.cpp"
#include "config/TrainConfigJson.h"
#include <fstream>
#include <iomanip>

static uint64_t read_id(std::istream& file) {
    uint64_t n;
    file.read(reinterpret_cast<char*>(&n), sizeof n);
    return n;
}

template<class T>
static void array(std::ostream& out, const T* p, size_t n) {
    out << '[';
    for (size_t i = 0; i < n; ++i) out << (i ? "," : "") << p[i];
    out << ']';
}

int main(int argc, char** argv) {
    using namespace spirula;
    if (argc != 3) return 2;
    TrainerSession session;
    std::ifstream config(argv[1]);
    std::string text(std::istreambuf_iterator<char>{config}, {});
    train_config_from_json(json_parse(text), session.cfg);
    if (session.cfg.data != argv[2] || session.cfg.relative_scale || session.cfg.sh_degree != 3 ||
        session.cfg.sb_lobes || !session.cfg.init_ply.empty()) return 3;
    session.load_dataset();
    const auto& ds = session.ds;
    const auto seeds = session.seed_world(resolve_color(session.cfg));
    if (seeds.num != 136029 || ds.points.num() != seeds.num || ds.num_cameras != 219 ||
        seeds.features_sh.size() != seeds.opacities.size() * 45) return 4;

    // The C++ reader discards IDs. Verify the one-to-one source order against
    // the centered double coordinates and RGB before restoring each file ID.
    std::ifstream points(session.cfg.data + "/sparse/0/points3D.bin", std::ios::binary);
    points.exceptions(std::ios::badbit | std::ios::failbit);
    if (read_id(points) != uint64_t(seeds.num)) return 5;
    std::ofstream raw("cpp.bin", std::ios::binary);
    raw.exceptions(std::ios::badbit | std::ios::failbit);
    for (int64_t i = 0; i < seeds.num; ++i) {
        const auto id = read_id(points);
        raw.write(reinterpret_cast<const char*>(&id), sizeof id);
        double xyz[3];
        uint8_t rgb[3];
        points.read(reinterpret_cast<char*>(xyz), sizeof xyz);
        points.read(reinterpret_cast<char*>(rgb), sizeof rgb);
        for (int k = 0; k < 3; ++k) {
            if (xyz[k] - ds.center[k] != ds.points.xyz[3*i+k] || rgb[k] != ds.points.rgb[3*i+k] ||
                float(ds.points.xyz[3*i+k]) != seeds.means[3*i+k]) return 6;
        }
        points.ignore(8);
        points.ignore(8 * read_id(points));
        auto put = [&](const std::vector<float>& v, size_t width) {
            raw.write(reinterpret_cast<const char*>(&v.at(i*width)), width * sizeof(float));
        };
        put(seeds.means, 3);
        put(seeds.quats, 4);
        put(seeds.scales, 3);
        put(seeds.opacities, 1);
        put(seeds.features_dc, 3);
        put(seeds.features_sh, 45);
    }
    raw.close();
    std::ofstream out("cpp.json");
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out << std::setprecision(17) << "{\"count\":" << seeds.num << ",\"capacity\":" << seeds.opacities.size()
        << ",\"center_mode\":\"" << ds.center_mode << "\",\"center\":";
    array(out, ds.center.data(), 3);
    out << ",\"raw_to_file\":";
    array(out, ds.raw_to_file.data(), 16);
    out << ",\"scale\":" << ds.train_frame_scale << ",\"train_to_normalized\":";
    array(out, ds.train_to_normalized.data(), 16);
    out << ",\"rotation\":";
    array(out, ds.normalized_rotation.data(), 9);
    out << ",\"frames\":[";
    for (int i : {0, 218}) {
        out << (i ? "," : "") << "{\"name\":" << fs::path(ds.image_filenames[i]).filename()
            << ",\"size\":[" << ds.widths[i] << ',' << ds.heights[i] << "],\"K\":";
        array(out, &ds.intrins[4*i], 4);
        out << ",\"c2w\":";
        array(out, &ds.c2w[12*i], 12);
        out << '}';
    }
    out << "]}\n";
    out.close();
}
