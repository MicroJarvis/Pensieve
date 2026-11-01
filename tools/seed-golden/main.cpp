// Offline observer: calls the pinned production implementation, not a copy.
#include "app/TrainerCore.h"
#include "config/TrainConfig.h"
#include "core/ColorBasis.h"
#include "data/DatasetParser.h"
#include "data/Knn.h"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include "color_spec_observer.h"

#ifndef _LIBCPP_VERSION
#error This fixture profile requires libc++; another standard library is a separate RNG oracle.
#endif

template<class T> void integers(const std::vector<T>& v) {
    std::cout << '[';
    for (size_t i=0;i<v.size();++i) std::cout << (i ? "," : "") << +v[i];
    std::cout << ']';
}
void f32_bits(const std::vector<float>& v) {
    std::vector<uint32_t> bits(v.size());
    if (!v.empty()) std::memcpy(bits.data(),v.data(),v.size()*sizeof(float));
    integers(bits);
}
struct Case {
    const char* name;
    std::vector<double> xyz;
    std::vector<uint8_t> rgb;
    int cap=16;
    float minimum=0.25f;
    bool preallocate=false;
    int sh=0;
    int lobes=0;
    bool fallback=false;
};
void emit(const Case& c) {
    ColmapPoints3D points;
    points.xyz=c.xyz;points.rgb=c.rgb;
    TrainConfig config;
    config.cap_max=c.cap;config.min_init_fraction=c.minimum;
    config.preallocate_splat_tensors=c.preallocate;
    config.sh_degree=c.sh;config.sb_lobes=c.lobes;
    config.scale_init=0.35f;config.opacity_init=0.1f;
    if(c.fallback) {config.scale_init.reset();config.opacity_init.reset();}
    const auto color=spirula::resolve_color(config);
    std::cout << "{\"name\":\"" << c.name << "\",\"xyz\":";
    integers(c.xyz);
    std::cout << ",\"rgb\":";integers(c.rgb);
    std::cout << ",\"config\":{\"cap_max\":" << c.cap
        << ",\"min_init_fraction\":" << config.min_init_fraction
        << ",\"preallocate_splat_tensors\":" << (c.preallocate?"true":"false")
        << ",\"sh_degree\":" << c.sh << ",\"sb_lobes\":" << c.lobes
        << ",\"scale_init\":";
    if(config.scale_init) std::cout << *config.scale_init; else std::cout << "null";
    std::cout << ",\"opacity_init\":";
    if(config.opacity_init) std::cout << *config.opacity_init; else std::cout << "null";
    const ColorBasis basis{c.sh, c.lobes};
    std::cout << "},\"stored_basis\":{\"sh_cells\":" << basis.sh_coeffs()
        << ",\"sb_cells\":" << basis.sb_coeffs() << ",\"launches\":[";
    bool first = true;
    for (int requested : {-1, 0, 1, 2, 3, 4, 99}) {
        const auto spec = vkk::color_spec(ColorBasis{requested, c.lobes}, basis.coeffs());
        std::cout << (first ? "" : ",") << "{\"requested\":" << requested
            << ",\"sh_degree\":" << spec.sh_degree << ",\"sb_lobes\":" << spec.sb_lobes
            << ",\"sb_base\":" << spec.sb_base << '}';
        first = false;
    }
    std::cout << "]}"
        << ",\"color\":{\"point_is_splat\":" << (color.point_is_splat()?"true":"false")
        << ",\"point_linear\":" << (color.point_linear?"true":"false")
        << ",\"splat_linear\":" << (color.splat_linear?"true":"false") << "}";
    try {
        const auto seed=spirula::seed_splats(points,config,color);
        const auto cap=seed.means.size()/3;
        const auto distinct=std::min<int64_t>(seed.num,points.num());
        std::cout << ",\"num\":" << seed.num << ",\"cap\":" << cap
            << ",\"K\":" << ColorBasis{c.sh,c.lobes}.coeffs()
            << ",\"distinct_knn_f32_bits\":";
        f32_bits(knn::mean_knn_dist(seed.means,distinct,4));
        std::cout << ",\"tensors_f32_bits\":{\"means\":";f32_bits(seed.means);
        std::cout << ",\"quats_wxyz\":";f32_bits(seed.quats);
        std::cout << ",\"scales_log\":";f32_bits(seed.scales);
        std::cout << ",\"opacities_logit\":";f32_bits(seed.opacities);
        std::cout << ",\"features_dc\":";f32_bits(seed.features_dc);
        std::cout << ",\"features_sh\":";f32_bits(seed.features_sh);
        std::cout << '}';
    } catch(const std::exception& error) {
        if (std::string(error.what())!="seed_splats: empty point cloud") throw;
        std::cout << ",\"error\":\"seed_splats: empty point cloud\"";
    }
    std::cout << '}';
}
int main() {
    static_assert(sizeof(float)==4 && sizeof(uint32_t)==4,"f32 required");
    std::cout << std::setprecision(17);
    const std::vector<double> xyz={0,0,0,0.5,0,0,0,0.5,0,-0.5,-0.5,0.5};
    const std::vector<uint8_t> rgb={255,0,0,0,255,0,0,0,255,255,255,0};
    std::vector<Case> cases={
        {"distinct-four",xyz,rgb},
        {"single",{0,0,0},{128,64,32},1,0.1f},
        {"repeat-one-to-four",{0,0,0},{128,64,32}},
        {"over-cap-shuffle",{0,0,0,1,0,0,0,2,0,0,0,3,-4,0,0,0,-5,0,0,0,-6},
            {255,0,0,0,255,0,0,0,255,255,255,0,64,32,16,16,32,64,96,128,160},3,0.1f},
        {"duplicates",{0,0,0,0,0,0,1,0,0,1,0,0},rgb},
        {"far-outlier",{0,0,0,1,0,0,0,1,0,0,0,1,1,1,1,1e9,1e9,1e9},
            {255,0,0,0,255,0,0,0,255,255,255,0,64,32,16,16,32,64}},
        {"uniform-gray",xyz,{128,128,128,128,128,128,128,128,128,128,128,128}},
        {"uniform-red",xyz,{255,0,0,255,0,0,255,0,0,255,0,0}},
        {"preallocated",xyz,rgb,16,0.25f,true},
        {"higher-sh",xyz,rgb,16,0.25f,false,3},
        {"spherical-beta",xyz,rgb,16,0.25f,false,0,2},
        {"empty",{},{}},
    };
    Case precision{"precision-cloud",{}, {},64,0.25f};
    for (int i=0;i<37;++i) {
        precision.xyz.push_back(0.173*i-2.345);
        precision.xyz.push_back(0.037*(i*i%53)-1.234);
        precision.xyz.push_back(0.023*(i*i*i%41)-0.432);
        precision.rgb.push_back((i*37)%256);
        precision.rgb.push_back((i*53)%256);
        precision.rgb.push_back((i*71)%256);
    }
    cases.push_back(precision);
    cases.push_back({"mixed-repeat",{0.125,-0.375,1.125,-0.675,0.735,1.815},{64,128,196,196,128,64},32,0.25f});
    cases.push_back({"degree-four",xyz,rgb,16,0.25f,false,4});
    cases.push_back({"fallback-scale-opacity",xyz,rgb,16,0.25f,false,0,0,true});
    cases.push_back({"degree-one",xyz,rgb,16,0.25f,false,1});
    cases.push_back({"degree-two",xyz,rgb,16,0.25f,false,2});
    cases.push_back({"eight-lobes",xyz,rgb,16,0.25f,false,0,8});
    cases.push_back({"mixed-sh4-eight-lobes-preallocated",xyz,rgb,8,0.25f,true,4,8});
    std::cout << "{\"libcpp_version\":" << _LIBCPP_VERSION << ",\"cases\":[";
    for (size_t i=0;i<cases.size();++i) { if(i) std::cout << ',';emit(cases[i]); }
    std::cout << "],\"rng\":{\"seed\":42,\"mt19937_u32\":";
    std::mt19937 raw(42);std::vector<uint32_t> words;
    for (int i=0;i<1024;++i) words.push_back(raw());integers(words);
    std::mt19937 normal_rng(42);std::normal_distribution<float> normal(0,1);
    std::vector<float> normals;for(int i=0;i<1024;++i) normals.push_back(normal(normal_rng));
    std::cout << ",\"normal_f32_bits\":";f32_bits(normals);
    std::mt19937 uni_rng(42);std::uniform_real_distribution<float> uniform(0,1);
    std::vector<float> uniforms;for(int i=0;i<1024;++i) uniforms.push_back(uniform(uni_rng));
    std::cout << ",\"uniform_f32_bits\":";f32_bits(uniforms);
    std::mt19937 shuffle_rng(42);std::vector<int64_t> picks(7);std::iota(picks.begin(),picks.end(),0);
    std::shuffle(picks.begin(),picks.end(),shuffle_rng);
    std::cout << ",\"shuffle_seven\":";integers(picks);
    std::mt19937 long_rng(42);std::vector<int64_t> long_picks(1000);std::iota(long_picks.begin(),long_picks.end(),0);
    std::shuffle(long_picks.begin(),long_picks.end(),long_rng);
    std::cout << ",\"shuffle_thousand\":";integers(long_picks);
    std::cout << "}}\n";
}
