// Offline observation of exact EngineTrainStep split/heterogeneous dispatch.
#include <engine/Engine.h>
#include <engine/EngineState.h>
#include <iostream>
#include <vector>
#include <cstring>
#include <cmath>
#include <iomanip>
#include <tuple>
using backend::MemcpyKind;
static constexpr int N=3,K=3;
static bool observe=false;
TorchTensorView tv(const void* p,std::vector<int64_t> s,uint32_t elem=4){return {(uint64_t)p,elem,std::move(s)};}
TorchTensorView nulltv(){return {0,4,{0}};}
void bits(const std::vector<float>& x){std::cout<<'[';for(size_t i=0;i<x.size();++i){uint32_t b;std::memcpy(&b,&x[i],4);std::cout<<(i?",":"")<<b;}std::cout<<']';}
template<class T> void ints(const std::vector<T>& x){std::cout<<'[';for(size_t i=0;i<x.size();++i)std::cout<<(i?",":"")<<+x[i];std::cout<<']';}
template<class T> std::vector<T> read(const void* p,size_t n){std::vector<T> x(n);if(n)backend::memcpy_sync(x.data(),p,n*sizeof(T),MemcpyKind::DeviceToHost);return x;}
void params(bool grad=false,bool first=false,bool second=false){
 auto& e=engine();const void* p[6];
 if(grad){p[0]=e.grad.means.data_ptr();p[1]=e.grad.quats.data_ptr();p[2]=e.grad.scales.data_ptr();p[3]=e.grad.opacities.data_ptr();p[4]=e.grad.features_dc.data_ptr();p[5]=e.grad.features_sh.data_ptr();}
 else if(first){p[0]=e.optim.g1_means.data_ptr();p[1]=e.optim.g1_quats.data_ptr();p[2]=e.optim.g1_scales.data_ptr();p[3]=e.optim.g1_opacities.data_ptr();p[4]=e.optim.g1_features_dc.data_ptr();p[5]=e.optim.g1_features_sh.data_ptr();}
 else if(second){p[0]=e.optim.g2_means.data_ptr();p[1]=e.optim.g2_quats.data_ptr();p[2]=e.optim.g2_scales.data_ptr();p[3]=e.optim.g2_opacities.data_ptr();p[4]=e.optim.g2_features_dc.data_ptr();p[5]=e.optim.g2_features_sh.data_ptr();}
 else {p[0]=e.world.means.data_ptr();p[1]=e.world.quats.data_ptr();p[2]=e.world.scales.data_ptr();p[3]=e.world.opacities.data_ptr();p[4]=e.world.features_dc.data_ptr();p[5]=e.world.features_sh.data_ptr();}
 const int widths[]={3,4,3,1,3,K*3};const char* names[]={"means","quats_wxyz","scales_log","opacities_logit","features_dc","features_sh"};
 std::cout<<'{';for(int a=0;a<6;++a){std::cout<<(a?",":"")<<'"'<<names[a]<<"\":";bits(read<float>(p[a],N*widths[a]));}std::cout<<'}';
}
// Only the call symbol in the exact EngineTrainStep.cpp object is redirected.
// This wrapper observes then forwards the unmodified production optimizer.
void batch_observe_optim(int step,const OptimConfig& cfg){
 backend::device_synchronize();
 if(observe){std::cout<<",\"accum_mode\":"<<(int)engine().fwd.accum_mode<<",\"accum_weight_raw\":";bits(read<float>(engine().fwd.accum_weight.data_ptr(),N*accum_lanes(engine().fwd.accum_mode)));std::cout<<",\"grad_scale_bits\":";bits(std::vector<float>{engine().optim.grad_scale});std::cout<<",\"grad_scale\":"<<engine().optim.grad_scale<<",\"zero_grad\":"<<engine().optim.zero_grad_in_optim<<",\"gradient\":";params(true);std::cout<<",\"radii\":";bits(read<float>(engine().optim.radii.data_ptr(),N));}
 engine_optim_step(step,cfg);backend::device_synchronize();
 if(observe){std::cout<<",\"output\":";params();std::cout<<",\"m1\":";params(false,true);std::cout<<",\"m2\":";params(false,false,true);std::cout<<",\"steps\":";ints(read<int32_t>(engine().optim.bias_correction_steps.data_ptr(),N));std::cout<<",\"visits\":";ints(read<uint32_t>(engine().optim.visit_counters.data_ptr(),N));std::cout<<",\"gradient_after\":";params(true);}
}
struct Frame {int w,h;std::vector<float> vm,intr,dist;std::vector<uint8_t> rgb;};
Frame frame(int index,bool hetero){Frame f{};f.w=hetero&&index==1?12:16;f.h=hetero&&index==1?10:12;f.vm={1,0,0,float(index)*.07f,0,-1,0,float(index)*.025f,0,0,-1,0,0,0,0,1};f.intr={20,19,f.w*.5f,f.h*.5f};f.dist.resize(8,0);f.rgb.resize(f.w*f.h*3);for(size_t i=0;i<f.rgb.size();++i)f.rgb[i]=(i*13+index*41+77)%251;return f;}
int main(){
 std::cout << std::setprecision(9);
 std::vector<float> means={-.05f,0,-1,.05f,0,-1.2f,0,.02f,-.9f};
 std::vector<float> quats;for(int i=0;i<N;++i)quats.insert(quats.end(),{.8f,.3f,-.2f,.5f});
 std::vector<float> scales={-1.9f,-2.2f,-1.6f,-1.7f,-2.1f,-2.4f,-2.3f,-1.8f,-2.0f};
 std::vector<float> opac={1.2f,.8f,1.5f},dc={.2f,.1f,0,0,.2f,.1f,.1f,0,.2f},sh(N*K*3,0);
 for(size_t i=0;i<sh.size();++i)sh[i]=float(int(i%7)-3)*.0125f;
 std::cout<<"{\"cases\":[";
 int ci=0;
 for(int mode: {1,2,3}) for(auto spec: {std::tuple<int,bool,int>{1,false,0},{1,false,1},{1,false,2},{1,false,40},{2,false,0},{3,false,0},{2,true,0},{2,false,100}}){
  const int batch=std::get<0>(spec),start=std::get<2>(spec);const bool hetero=std::get<1>(spec);
  engine_reset();engine_set_bin_tile_size(8);
  set_data_3dgs(N,tv(means.data(),{N,3}),tv(quats.data(),{N,4}),tv(scales.data(),{N,3}),tv(opac.data(),{N,1}),tv(dc.data(),{N,3}),tv(sh.data(),{N,K,3}),0);
  EngineStepConfig cfg{};cfg.loss.weights[(int)LossWeightIndex::RgbSupL2]=1.f;cfg.loss.num_loss_scales=1;cfg.loss.compute_loss_map=true;cfg.loss.loss_map_mode=1;cfg.loss.loss_map_accum_mode=mode;cfg.loss.loss_map_normalize=false;cfg.loss.loss_map_power=1.f;cfg.loss.loss_map_clip_quantile=1.f;
  cfg.optim.split_batch=true;cfg.optim.lr_means=.00016f;cfg.optim.lr_quats=.001f;cfg.optim.lr_scales=.005f;cfg.optim.lr_opacities=.05f;cfg.optim.lr_features_dc=.0025f;cfg.optim.lr_features_sh=.000125f;
  cfg.optim.sh_optim_bits=32;cfg.optim.sh_value_bits=32;cfg.optim.non_sh_optim_bits=32;cfg.optim.quantization_level=0;cfg.optim.use_per_splat_bias_correction=true;
  cfg.densify.refine_start_iter=10000;cfg.densify.refine_every=10000;cfg.densify.max_world_size=10.f;cfg.densify.min_opacity=0.f;
  std::vector<Frame> frames;for(int i=0;i<batch;++i)frames.push_back(frame(start==100?(i==0?0:40):start+i,hetero));
  std::cout<<(ci++?",":"")<<"{\"mode\":"<<mode<<",\"start\":"<<start<<",\"batch\":"<<batch<<",\"heterogeneous\":"<<hetero<<",\"input\":";params();
  std::cout<<",\"frames\":[";for(size_t i=0;i<frames.size();++i){auto& f=frames[i];std::cout<<(i?",":"")<<"{\"width\":"<<f.w<<",\"height\":"<<f.h<<",\"viewmat\":";bits(f.vm);std::cout<<",\"intrinsics\":";bits(f.intr);std::cout<<",\"rgb\":";ints(f.rgb);std::cout<<'}';}std::cout<<']';
  std::map<std::string,float> metrics;
  observe=true;
  if(hetero){std::vector<HeteroSubBatch> subs;for(auto& f:frames){HeteroSubBatch sub{};sub.width=f.w;sub.height=f.h;sub.camera_model="PINHOLE";sub.distortion="NONE";sub.viewmats=tv(f.vm.data(),{1,4,4});sub.intrins=tv(f.intr.data(),{1,4});sub.dist_coeffs=tv(f.dist.data(),{1,8});sub.gt_rgb=tv(f.rgb.data(),{1,f.h,f.w,3},1);sub.gt_depth=nulltv();sub.gt_normal=nulltv();sub.gt_alpha=nulltv();sub.bilagrid_cam_indices=nulltv();subs.push_back(sub);}metrics=engine_train_step_hetero(0,100,"3dgs",1,false,subs,cfg);}
  else {std::vector<float> vm,intr,dist;std::vector<uint8_t> rgb;for(auto& f:frames){vm.insert(vm.end(),f.vm.begin(),f.vm.end());intr.insert(intr.end(),f.intr.begin(),f.intr.end());dist.insert(dist.end(),f.dist.begin(),f.dist.end());rgb.insert(rgb.end(),f.rgb.begin(),f.rgb.end());}metrics=engine_train_step(0,100,"3dgs",1,false,16,12,"PINHOLE","NONE",tv(vm.data(),{batch,4,4}),tv(intr.data(),{batch,4}),tv(dist.data(),{batch,8}),tv(rgb.data(),{batch,12,16,3},1),nulltv(),nulltv(),nulltv(),nulltv(),cfg);}
  observe=false;std::cout<<",\"async_display_rgb_loss_bits\":";bits(std::vector<float>{metrics.at("rgb_loss")});std::cout<<",\"restored_grad_scale\":"<<engine().optim.grad_scale<<",\"restored_skip_zero\":"<<engine().optim.skip_grad_zero<<"}";
 }
 std::cout<<"]}\n";engine_reset();
}
