// Offline observer of the unmodified pinned multi-scale loss entry.
#include <kernels/loss/PerPixelLoss.cuh>
#include <array>
#include <cstring>
#include <iostream>
#include <vector>
using backend::MemcpyKind;
void bits(const std::vector<float>& v){std::vector<uint32_t> u(v.size());std::memcpy(u.data(),v.data(),v.size()*4);std::cout<<'[';for(size_t i=0;i<u.size();i++)std::cout<<(i?",":"")<<u[i];std::cout<<']';}
template<class T> T* upload(const std::vector<T>& v){auto p=(T*)backend::device_malloc(std::max<size_t>(4,(v.size()*sizeof(T)+3)/4*4));if(v.size())backend::memcpy_sync(p,v.data(),v.size()*sizeof(T),MemcpyKind::HostToDevice);return p;}
std::vector<float> read(void* p,size_t n){std::vector<float> v(n);backend::memcpy_sync(v.data(),p,n*4,MemcpyKind::DeviceToHost);return v;}
TorchTensorView tv(void* p,std::vector<int64_t> dims){return {(uint64_t)p,4u,dims};}
TorchTensorView nil(){return tv(nullptr,{0});}
int main(){
 constexpr int H=2,W=3,N=H*W;
 const std::vector<float> input={.1f,.3f,.8f, .2f,.4f,.6f, .5f,.5f,.5f, .9f,.1f,.4f, 1.2f,1.3f,1.4f, 0.f,0.f,0.f};
 const std::vector<float> target={.2f,.1f,.7f, .2f,.4f,.6f, .8f,.2f,.4f, .1f,.7f,.3f, 1.1f,1.2f,1.3f, .1f,.2f,.3f};
 std::cout<<"{\"width\":"<<W<<",\"height\":"<<H<<",\"cases\":[";
 for(int k=0;k<16;k++){
  auto rgb=input, ref=target;std::vector<uint8_t> mask(N,1);bool has_mask=k==7||k==8;float sat=k==9?1.f:(k==10||k==13||k==14)?.5f:-1.f;
  if(k==7)mask={1,0,1,0,0,1};if(k==8)mask.assign(N,0);if(k==11){rgb.assign(3*N,0);ref=rgb;}if(k==12){for(auto& x:rgb)x=x*4-2;for(auto& x:ref)x=x*3-1;}
  if(k==13)for(int j=0;j<3;j++){rgb[j]=.5f;ref[j]=.7f;}if(k==14)for(int j=0;j<3;j++){rgb[j]=.7f;ref[j]=.5f;}
  std::array<float,(int)LossWeightIndex::length> weights{};
  if(k<6)weights[k]=1.f;else if(k!=15)for(int j=0;j<6;j++)weights[j]=.1f*(j+1);
  auto r=upload(rgb), g=upload(ref), ts=upload(std::vector<float>(N,.5f));auto m=upload(mask);
  auto v=std::vector<float>((int)LossIndex::length,0);v[(int)LossIndex::RgbLoss]=1;auto vp=upload(v);
  auto grad=upload(std::vector<float>(3*N,0)),map=upload(std::vector<float>(N,0));
  PerPixelGrads out{};out.v_render_rgb=tv(grad,{1,H,W,3});std::vector<bool> needs(13,false);needs[0]=true;
  auto once=[&](){return compute_multi_scale_per_pixel_losses(1,tv(r,{1,H,W,3}),tv(g,{1,H,W,3}),nil(),nil(),nil(),nil(),nil(),tv(ts,{1,H,W,1}),nil(),nil(),nil(),nil(),nil(),has_mask?TorchTensorView{(uint64_t)m,1u,{1,H,W,1}}:nil(),has_mask,weights,0.f,0,sat,tv(vp,{(int)LossIndex::length}),needs,1,nil(),tv(map,{1,H,W,1}),(int)DensifyLossMapMode::LossFull,.75f,0.f,out);};
  once();backend::device_synchronize();auto loss=once();backend::device_synchronize();
  std::cout<<(k?",":"")<<"{\"case\":"<<k<<",\"has_mask\":"<<(has_mask?"true":"false")<<",\"mask\":[";
  for(int i=0;i<N;i++)std::cout<<(i?",":"")<<+mask[i];std::cout<<"],\"weights\":";bits(std::vector<float>(weights.begin(),weights.begin()+6));std::cout<<",\"saturation\":";bits({sat});std::cout<<",\"render\":";bits(rgb);std::cout<<",\"target\":";bits(ref);std::cout<<",\"loss_psnr\":";bits({loss.rgb_loss,loss.rgb_psnr});std::cout<<",\"gradient\":";bits(read(grad,3*N));std::cout<<",\"map\":";bits(read(map,N));std::cout<<"}";
  for(void* p:{(void*)r,(void*)g,(void*)ts,(void*)m,(void*)vp,(void*)grad,(void*)map})backend::device_free(p);
 }
 std::cout<<"]}\n";
}
