// Read-only stage observer. Orchestration and all math stay in production objects.
#define engine_setup_data_manager s00_real_setup
#define engine_train_step_managed s00_real_managed
#define engine_compute_loss_backward s00_real_loss
#define engine_optim_step s00_real_optim
#define engine_densify_step s00_real_densify
#include "engine/Engine.h"
#undef engine_setup_data_manager
#undef engine_train_step_managed
#undef engine_compute_loss_backward
#undef engine_optim_step
#undef engine_densify_step
#include "engine/EngineState.h"
#include "app/TrainerCore.h"
#include "config/TrainConfigJson.h"
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace fs = std::filesystem;
static fs::path output;
static uint64_t sampler_seed;
static int logical_step = -1, ordinal = 0;
static size_t total_bytes = 0;
static std::ostringstream records;
static bool first_record = true;
static void text_file(const fs::path& path, const std::string& text) {
    FILE* f = std::fopen(path.string().c_str(), "wx");
    if (!f) throw std::runtime_error("exclusive output creation failed");
    bool ok = std::fwrite(text.data(), 1, text.size(), f) == text.size();
    if (std::fclose(f) != 0 || !ok) throw std::runtime_error("output write failed");
}
static void begin_record(const char* stage) {
    if (++ordinal > 128) throw std::runtime_error("stage budget exceeded");
    records << (first_record ? "" : ",") << "{\"ordinal\":" << ordinal-1
        << ",\"step\":" << logical_step << ",\"stage\":" << json_quote(stage)
        << ",\"valid_count\":" << engine().cur_num_splats
        << ",\"capacity\":" << engine().max_num_splats
        << ",\"num_sh\":" << engine().num_sh << ",\"tensors\":[";
    first_record = false;
}
static bool first_tensor;
static void tensor(const char* name, const char* dtype, const char* units,
                   const void* data, std::vector<int64_t> shape, bool device=true) {
    int64_t count = 1;
    for (auto d: shape) {
        if (d <= 0 || d > 65536 || count > 65536/d) throw std::runtime_error("tensor shape budget exceeded");
        count *= d;
    }
    const size_t bytes = size_t(count)*4;
    if (!data || total_bytes + bytes > (8<<20)) throw std::runtime_error("tensor byte budget exceeded");
    std::vector<uint32_t> host(size_t(count), 0);
    if (device) backend::memcpy_sync(host.data(), data, bytes, backend::MemcpyKind::DeviceToHost);
    else std::memcpy(host.data(), data, bytes);
    const std::string filename = "t"+std::to_string(ordinal-1)+"-"+name+".bin";
    FILE* f = std::fopen((output/filename).string().c_str(), "wx");
    if (!f) throw std::runtime_error("tensor output already exists");
    const bool ok = std::fwrite(host.data(), 1, bytes, f) == bytes;
    if (std::fclose(f) != 0 || !ok) throw std::runtime_error("tensor output write failed");
    total_bytes += bytes;
    records << (first_tensor ? "" : ",") << "{\"name\":" << json_quote(name)
        << ",\"path\":" << json_quote(filename) << ",\"dtype\":" << json_quote(dtype)
        << ",\"units\":" << json_quote(units) << ",\"shape\":[";
    for (size_t i=0;i<shape.size();++i) records << (i ? "," : "") << shape[i];
    records << "],\"bytes\":" << bytes << "}";
    first_tensor = false;
}
static void slot(const char* name, PoolSlot key, int width, const char* dtype, const char* units) {
    void* ptr = nullptr; size_t bytes=0;
    if (!DevicePool::global().lookup(key, kSubMain, ptr, bytes)) return;
    // Pool bytes can retain a previous larger logical generation. Capture the
    // full *current capacity* prefix, never the unused tail or allocation cap.
    const int64_t cap = engine().max_num_splats;
    if (cap <= 0 || cap > 64 || bytes < size_t(cap*width*4)) throw std::runtime_error("splat slot layout mismatch");
    tensor(name, dtype, units, ptr, {cap,width});
}
static void model() {
    slot("means",PoolSlot::WorldMeans,3,"f32","scene");
    slot("quats_wxyz",PoolSlot::WorldQuats,4,"f32","raw-wxyz");
    slot("scales_log",PoolSlot::WorldScales,3,"f32","log-scene");
    slot("opacities_logit",PoolSlot::WorldOpacities,1,"f32","logit");
    slot("features_dc",PoolSlot::WorldFeaturesDc,3,"f32","sh-dc");
    slot("features_sh",PoolSlot::WorldFeaturesSh,3*engine().num_sh,"f32","sh-sb");
}
static void moments() {
#define MOMENT(attr, width) \
    slot("m1_" #attr, PoolSlot::EngG1##attr, width, "f32", "first-moment"); \
    slot("m2_" #attr, PoolSlot::EngG2##attr, width, "f32", "second-moment");
    MOMENT(Means,3) MOMENT(Quats,4) MOMENT(Scales,3) MOMENT(Opacities,1)
    MOMENT(FeaturesDc,3) MOMENT(FeaturesSh,3*engine().num_sh)
#undef MOMENT
    slot("radii",PoolSlot::EngRadii,1,"f32","dimensionless");
    slot("scores",PoolSlot::EngAccumBuffer,2,"f32","score-weight");
    slot("ages",PoolSlot::EngBiasCorrectionSteps,1,"i32","steps");
    slot("visits",PoolSlot::EngVisitCounters,1,"u32","packed-render-unseen");
}
static void snapshot(const char* stage) {begin_record(stage);first_tensor=true;model();moments();records << "]}";}
static void image_slot(const char* name, PoolSlot key, int channels, const char* units) {
    void* ptr=nullptr;size_t bytes=0;
    if (!DevicePool::global().lookup(key,kSubMain,ptr,bytes)) throw std::runtime_error("required image slot absent");
    auto& c=engine().camera;
    if (bytes < size_t(c.num*c.height*c.width*channels*4)) throw std::runtime_error("image slot layout mismatch");
    tensor(name,"f32",units,ptr,{c.num,c.height,c.width,channels});
}

void engine_setup_data_manager(
    DataManagerConfig         cfg,
    std::vector<int32_t>      camera_models,
    std::vector<int32_t>      camera_distortions,
    std::vector<std::string>  image_filenames,
    std::vector<std::string>  mask_filenames,
    std::vector<std::string>  depth_filenames,
    std::vector<std::string>  normal_filenames,
    std::vector<int32_t>      widths,
    std::vector<int32_t>      heights,
    std::vector<int32_t>      K_per_camera,
    std::vector<int32_t>      post_offsets,
    std::vector<float>        viewmats,
    std::vector<float>        intrins,
    std::vector<float>        dist_coeffs,
    std::vector<int32_t>      post_widths,
    std::vector<int32_t>      post_heights,
    std::vector<float>        face_axes,
    std::vector<float>        input_intrins,
    std::vector<float>        input_dist_coeffs,
    std::vector<int32_t>      redistort_models,
    std::vector<float>        redistort_params,
    std::vector<int32_t>      train_indices,
    std::vector<int32_t>      val_indices) {
    const uint64_t before = cfg.seed;
    cfg.seed = sampler_seed;
    text_file(output/"sampler-setup.json", "{\"seed_before\":"+std::to_string(before)+",\"seed_after\":"+std::to_string(cfg.seed)+",\"cache_mode\":"+std::to_string(int(cfg.cache_mode))+",\"train_batch_size\":"+std::to_string(cfg.train_batch_size)+"}\n");
    s00_real_setup(
        std::move(cfg),
        std::move(camera_models),
        std::move(camera_distortions),
        std::move(image_filenames),
        std::move(mask_filenames),
        std::move(depth_filenames),
        std::move(normal_filenames),
        std::move(widths),
        std::move(heights),
        std::move(K_per_camera),
        std::move(post_offsets),
        std::move(viewmats),
        std::move(intrins),
        std::move(dist_coeffs),
        std::move(post_widths),
        std::move(post_heights),
        std::move(face_axes),
        std::move(input_intrins),
        std::move(input_dist_coeffs),
        std::move(redistort_models),
        std::move(redistort_params),
        std::move(train_indices),
        std::move(val_indices));
}
std::map<std::string,float> engine_train_step_managed(int step,int max_steps,
    std::string primitive,int sh,bool packed,const EngineStepConfig& cfg) {
    logical_step=step;
    auto losses=s00_real_managed(step,max_steps,std::move(primitive),sh,packed,cfg);
    begin_record("committed");first_tensor=true;
    auto& ids=engine().bilagrid_cur_cam_indices;
    tensor("frame_slots","i32","post-camera-index",ids.data_ptr(),{ids.size()});
    records << "],\"losses\":{";
    bool first=true;
    for (const auto& [name,value]:losses) {records << (first?"":",") << json_quote(name) << ":" << json_field::emit(double(value)); first=false;}
    records << "}}";
    return losses;
}
std::map<std::string,float> engine_compute_loss_backward(int step,
    std::array<float,(int)LossWeightIndex::length> weights,float ssim,int perceptual,
    int scales,int min_pixels,bool map,int mode,float quantile,float nms,bool normalize,
    float clip,float power,int accum,float saturation,float overexposure,float shift,float beta) {
    begin_record("forward");first_tensor=true;
    auto& c=engine().camera;
    const std::vector<int64_t> rgb_shape{c.num,c.height,c.width,3};
    std::vector<float> rgb(size_t(c.num)*c.height*c.width*3),gt(rgb.size());
    auto view=[&](std::vector<float>& v){return TorchTensorView{(uint64_t)v.data(),4,rgb_shape};};
    const TorchTensorView null{0,0,{}};
    engine_copy_render_to_host(view(rgb),null,null,null,null);
    engine_copy_gt_rgb_to_host(view(gt));
    tensor("render_rgb","f32","render-color",rgb.data(),rgb_shape,false);
    tensor("gt_rgb","f32","training-color",gt.data(),rgb_shape,false);
    tensor("render_Ts","f32","transmittance",engine().fwd.render_Ts.data_ptr(),{c.num,c.height,c.width,1});
    tensor("viewmats","f32","world-to-camera-row-major",c.viewmats.data_ptr(),{c.num,4,4});
    tensor("intrins","f32","fx-fy-cx-cy",c.intrins.data_ptr(),{c.num,4});
    tensor("dist_coeffs","f32","distortion",c.dist_coeffs.data_ptr(),{c.num,8});
    records << "]}";
    auto losses=s00_real_loss(step,weights,ssim,perceptual,scales,min_pixels,map,mode,quantile,nms,normalize,clip,power,accum,saturation,overexposure,shift,beta);
    begin_record("backward");first_tensor=true;
    slot("grad_means",PoolSlot::EngVMeans,3,"f32","d-loss-d-scene");
    slot("grad_quats",PoolSlot::EngVQuats,4,"f32","d-loss-d-raw-wxyz");
    slot("grad_scales",PoolSlot::EngVScales,3,"f32","d-loss-d-log-scene");
    slot("grad_opacities",PoolSlot::EngVOpacities,1,"f32","d-loss-d-logit");
    slot("grad_dc",PoolSlot::EngVFeaturesDc,3,"f32","d-loss-d-sh-dc");
    slot("grad_sh",PoolSlot::EngVFeaturesSh,3*engine().num_sh,"f32","d-loss-d-sh-sb");
    image_slot("loss_map",PoolSlot::EngLossMap,1,"conditioned-loss-map");
    image_slot("grad_rgb",PoolSlot::EngVRgb,3,"raster-color-cotangent");
    image_slot("grad_Ts",PoolSlot::EngVTs,1,"transmittance-cotangent");
    records << "]}";return losses;
}
void engine_optim_step(int step,const OptimConfig& cfg) {s00_real_optim(step,cfg);snapshot("optimized");}
int engine_densify_step(int step,int max_steps,const DensifyConfig& cfg) {
    int n=s00_real_densify(step,max_steps,cfg);snapshot("densified");return n;
}
int main(int argc,char** argv) {
    try {
        if (argc!=4) throw std::runtime_error("expected dataset output nonzero-seed");
        output=fs::canonical(argv[2]);
        size_t used=0;sampler_seed=std::stoull(argv[3],&used);
        if (!sampler_seed || used!=std::strlen(argv[3])) throw std::runtime_error("invalid seed");
        spirula::TrainerSession session;
        const std::string recipe=R"({"data_format":"colmap","colmap_recon_dir":".","num_iterations":6,"cap_max":16,"preallocate_splat_tensors":true,"train_split_fraction":1,"eval_mode":"all","eval_lpips":false,"train_resolution_divisor":1,"cache_images":"cpu","max_train_batch_size":1,"bin_tile_size":16,"quantization_level":0,"use_fused_proj_bwd_optim":false,"steps_per_save":0,"disable_viewer":true,"log_performance":false,"refine_every":2,"refine_start_iter":0,"refine_stop_num_iter":0,"refine_stop_iter":6,"growth_factor":1.5})";
        train_apply_preset(session.cfg,"3dgs");
        const auto overrides = json_parse(recipe);
        train_config_from_json(overrides,session.cfg);
        std::set<std::string> explicit_fields;
        for (const auto& pair: overrides.obj) explicit_fields.insert(pair.first);
        train_resolve_macros(session.cfg,explicit_fields);
        TrainConfig portable = session.cfg;
        portable.data="input";
        std::string effective="{";
        for (const auto& pair: train_config_json_pairs(portable)) {
            if (effective.size()>1) effective+=",";
            effective+=json_quote(pair.first)+":"+pair.second;
        }
        text_file(output/"effective-config.json",effective+"}\n");
        session.cfg.data=fs::canonical(argv[1]).string();
        session.out_dir_override=(output/"session").string();
        session.log_fn=[](const std::string& text){std::fprintf(stderr,"%s\n",text.c_str());};
        text_file(output/"recipe.json",recipe+"\n");
        session.check_config();session.load_dataset();session.setup_engine();
        text_file(output/"source-count.json","{\"points\":"+std::to_string(session.ds.points.num())+"}\n");
        snapshot("initialized");
        for (int step=0;step<session.cfg.num_iterations;++step) session.train_step(step);
        snapshot("final");
        session.save_checkpoint(session.cfg.num_iterations,true);
        if (const char* error=backend::last_error()) throw std::runtime_error(error);
        text_file(output/"capture.json","{\"schema\":\"spirula.production-stage.raw.v1\",\"seed\":"+std::to_string(sampler_seed)+",\"records\":["+records.str()+"]}\n");
        engine_reset();return 0;
    } catch (const std::exception& e) {std::fprintf(stderr,"capture failed: %s\n",e.what());return 1;}
}
