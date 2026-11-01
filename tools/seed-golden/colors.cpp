// Offline observer: actual archived resolve_color/seed_splats and exact
// PointToSplat class, with no replacement color or seeding algorithm.
#include "app/TrainerCore.h"
#include "config/TrainConfig.h"
#include "data/DatasetParser.h"
#include <cstring>
#include <limits>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>
#include "point_color_observer.h"

#ifndef _LIBCPP_VERSION
#error This fixture profile requires libc++; another standard library is a separate RNG oracle.
#endif

void bits(const std::vector<float>& v) {
    std::cout << '[';
    for (size_t i=0;i<v.size();++i) {
        uint32_t b;std::memcpy(&b,&v[i],sizeof(b));
        std::cout << (i ? "," : "") << b;
    }
    std::cout << ']';
}
struct Profile { const char* gamut; bool linear; const char* transfer; };
void profile(const Profile& p) {
    std::cout << "{\"gamut\":\"" << p.gamut << "\",\"linear\":"
        << (p.linear?"true":"false") << ",\"transfer\":\"" << p.transfer << "\"}";
}
TrainConfig config(const Profile& point, const Profile& splat) {
    TrainConfig c;c.cap_max=1;c.min_init_fraction=0;c.preallocate_splat_tensors=false;
    c.sh_degree=0;c.sb_lobes=0;c.scale_init=0.35f;c.opacity_init=0.1f;
    c.point_color_gamut=point.gamut;c.point_color_is_linear=point.linear;
    c.point_color_transfer=point.transfer;
    c.splat_color_gamut=splat.gamut;c.splat_color_is_linear=splat.linear;
    c.splat_color_transfer=splat.transfer;
    return c;
}
std::vector<float> geometry(const spirula::SeedSplats& s) {
    std::vector<float> v;
    for(const auto* a : {&s.means,&s.quats,&s.scales,&s.opacities}) v.insert(v.end(),a->begin(),a->end());
    return v;
}
void tensor(const spirula::SeedSplats& s) {
    std::cout << "{\"means\":";bits(s.means);
    std::cout << ",\"quats_wxyz\":";bits(s.quats);
    std::cout << ",\"scales_log\":";bits(s.scales);
    std::cout << ",\"opacities_logit\":";bits(s.opacities);
    std::cout << ",\"features_dc\":";bits(s.features_dc);
    std::cout << ",\"features_sh\":";bits(s.features_sh);std::cout << '}';
}
void declarations(const TrainConfig& c) {
    std::cout << '{';bool first=true;
    const char* prefixes[]={"image","point","splat"};
    const std::string* gamuts[]={&c.image_color_gamut,&c.point_color_gamut,&c.splat_color_gamut};
    const std::string* transfers[]={&c.image_color_transfer,&c.point_color_transfer,&c.splat_color_transfer};
    const std::optional<bool>* linears[]={&c.image_color_is_linear,&c.point_color_is_linear,&c.splat_color_is_linear};
    for(int i=0;i<3;++i) {
        std::cout << (first ? "" : ",") << '"' << prefixes[i] << "_color_gamut\":\"" << *gamuts[i]
            << "\",\"" << prefixes[i] << "_color_transfer\":\"" << *transfers[i] << "\",\""
            << prefixes[i] << "_color_is_linear\":";
        if(linears[i]->has_value()) std::cout << (**linears[i]?"true":"false"); else std::cout << "null";
        first=false;
    }
    std::cout << '}';
}
void resolved(const spirula::ColorResolution& r) {
    std::cout << "{\"image\":";profile({r.image_gamut.c_str(),r.image_linear,colorspace::transfer_name(r.image_transfer)});
    std::cout << ",\"point\":";profile({r.point_gamut.c_str(),r.point_linear,colorspace::transfer_name(r.point_transfer)});
    std::cout << ",\"splat\":";profile({r.splat_gamut.c_str(),r.splat_linear,colorspace::transfer_name(r.splat_transfer)});
    std::cout << '}';
}
int main() {
    static_assert(sizeof(float)==4 && sizeof(uint32_t)==4,"f32 required");
    std::vector<Profile> profiles;
    for(auto gamut: colorspace::kGamuts) for(bool linear : {false,true})
        for(auto transfer: colorspace::kTransfers) profiles.push_back({gamut,linear,transfer});
    const std::vector<float> probes={
        -0.25f,0,0.5f, 0.0031307f,0.0031308f,0.0031309f,
        0.0404499f,0.04045f,0.0404501f, 0.1f,0.5f,0.9f,
        1,1,1, 2,4,16, 16,0.25f,-0.125f, 0.003f,0.75f,0.00001f};
    ColmapPoints3D points;points.xyz={0,0,0};points.rgb={64,128,192};
    auto baseline=spirula::seed_splats(points,config(profiles[0],profiles[0]),
        spirula::resolve_color(config(profiles[0],profiles[0])));
    const auto baseline_geometry=geometry(baseline);
    std::cout << "{\"libcpp_version\":" << _LIBCPP_VERSION << ",\"profiles\":[";
    for(size_t i=0;i<profiles.size();++i) {if(i) std::cout << ',';profile(profiles[i]);}
    std::cout << "],\"probes_f32_bits\":";bits(probes);
    std::cout << ",\"seed_rgb\":[64,128,192],\"seed_geometry_f32_bits\":";bits(baseline_geometry);
    std::cout << ",\"pairs\":[";bool first=true;
    for(size_t a=0;a<profiles.size();++a) for(size_t b=0;b<profiles.size();++b) {
        const auto c=config(profiles[a],profiles[b]);const auto r=spirula::resolve_color(c);
        const spirula::PointToSplat transform(r);
        auto out=probes;
        for(size_t at=0;at<out.size();at+=3) transform(out.data()+at);
        const auto seed=spirula::seed_splats(points,c,r);
        if(geometry(seed)!=baseline_geometry) throw std::runtime_error("color changed geometry/RNG");
        std::cout << (first?"":",") << "{\"source\":" << a << ",\"target\":" << b
            << ",\"rgb_f32_bits\":";bits(out);
        std::cout << ",\"seed_dc_f32_bits\":";bits(seed.features_dc);std::cout << '}';first=false;
    }
    std::cout << "],\"gray_seeds\":[";first=true;points.rgb={128,128,128};
    for(size_t b=0;b<profiles.size();++b) {
        if(std::string(profiles[b].gamut)!="Rec.709" && std::string(profiles[b].gamut)!="ACEScg") continue;
        auto c=config(profiles[0],profiles[b]);
        c.cap_max=8;c.min_init_fraction=0.5f;c.preallocate_splat_tensors=true;c.sh_degree=2;c.sb_lobes=2;
        const auto seed=spirula::seed_splats(points,c,spirula::resolve_color(c));
        std::cout << (first?"":",") << "{\"target\":" << b << ",\"tensors_f32_bits\":";
        tensor(seed);std::cout << '}';first=false;
    }
    std::vector<TrainConfig> resolutions;
    for(const auto& p:profiles) {
        TrainConfig c;c.image_color_gamut=p.gamut;c.image_color_is_linear=p.linear;c.image_color_transfer=p.transfer;
        resolutions.push_back(c);
    }
    resolutions.push_back(TrainConfig{});
    { TrainConfig c;c.image_color_gamut="none";c.point_color_gamut="none";c.splat_color_gamut="none";
      c.image_color_transfer="none";c.point_color_transfer="none";c.splat_color_transfer="none";resolutions.push_back(c); }
    { TrainConfig c;c.image_color_gamut="ACEScg";c.image_color_is_linear=true;c.image_color_transfer="filmic";
      c.point_color_gamut="Rec.709";c.point_color_is_linear=false;c.point_color_transfer="srgb";resolutions.push_back(c); }
    { TrainConfig c;c.image_color_gamut="Rec.2020";c.image_color_transfer="uncharted2";
      c.splat_color_gamut="ACES2065-1";c.splat_color_is_linear=true;c.splat_color_transfer="aces";resolutions.push_back(c); }
    std::cout << "],\"resolutions\":[";first=true;
    for(const auto& c:resolutions) {
        std::cout << (first?"":",") << "{\"config\":";declarations(c);
        std::cout << ",\"resolved\":";resolved(spirula::resolve_color(c));std::cout << '}';first=false;
    }
    std::cout << "],\"overflow_pairs\":[";first=true;
    for (const auto ab : {std::pair<size_t,size_t>{7,5},{8,5},{9,5},{5,7}}) {
        const auto c=config(profiles[ab.first],profiles[ab.second]);
        const auto r=spirula::resolve_color(c);const spirula::PointToSplat transform(r);
        std::vector<float> v(3,std::numeric_limits<float>::max());transform(v.data());
        std::cout << (first?"":",") << "{\"source\":" << ab.first << ",\"target\":" << ab.second
            << ",\"output_f32_bits\":";bits(v);std::cout << '}';first=false;
    }
    std::cout << "]}\n";
}
