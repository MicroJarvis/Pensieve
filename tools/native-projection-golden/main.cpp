// Offline observer: calls pinned, unmodified production projection launch APIs.
#include <kernels/projection/ProjectionFwd.cuh>
#include <kernels/projection/ProjectionBwd.cuh>
#include <array>
#include <cstring>
#include <iostream>
#include <vector>
using backend::MemcpyKind;
template<class T> void integers(const std::vector<T>& v){std::cout<<'[';for(size_t i=0;i<v.size();i++)std::cout<<(i?",":"")<<+v[i];std::cout<<']';}
void bits(const std::vector<float>& v){std::vector<uint32_t> u(v.size());std::memcpy(u.data(),v.data(),v.size()*4);integers(u);}
float* upload(const std::vector<float>& v){float* p=(float*)backend::device_malloc(std::max<size_t>(v.size(),1)*4);if(!v.empty())backend::memcpy_sync(p,v.data(),v.size()*4,MemcpyKind::HostToDevice);return p;}
std::vector<float> read(float* p,size_t n){std::vector<float> v(n);if(n)backend::memcpy_sync(v.data(),p,n*4,MemcpyKind::DeviceToHost);return v;}
TorchTensorView tv(float* p,std::vector<int64_t> shape){return std::make_tuple((uint64_t)p,4u,std::move(shape));}
DeviceTensorFloatND dt(float* p,std::vector<int64_t> shape){shape.push_back(1);return DeviceTensorFloatND(tv(p,std::move(shape)));}
int main(int argc,char** argv){
 const bool radius_cases=argc==2&&std::string(argv[1])=="--radius-cases";
 if(argc!=1&&!radius_cases)return 3;
 const int N=radius_cases?14:5, C=radius_cases?2:1;std::array<std::vector<float>,6> params,grad;
 const float factors[5]={0.5f,1.f,2.f,-2.f,3.f};const float q[4]={.8f,.3f,-.2f,.5f};const int widths[6]={3,4,3,1,3,0};
 for(int a=0;a<6;a++){params[a].resize(N*widths[a]);grad[a].resize(N*widths[a],0.f);}
 for(int i=0;i<N;i++){params[0][3*i]=.13f;params[0][3*i+1]=-.17f;params[0][3*i+2]=-2.f;for(int j=0;j<4;j++)params[1][4*i+j]=q[j]*(i<5?factors[i]:1.f);params[2][3*i]=-2.f;params[2][3*i+1]=-1.3f;params[2][3*i+2]=-.6f;params[3][i]=.5f;params[4][3*i]=.1f;params[4][3*i+1]=-.2f;params[4][3*i+2]=.3f;}
 std::vector<float> vm={1,0,0,0,0,-1,0,0,0,0,-1,0,0,0,0,1}, intr={60,55,32,24}, radii(N,0.f), gs(C*N*10,0.f);
 if(radius_cases){
  params[0][3*5+2]=2.f; // behind both cameras
  params[0][3*6]=100.f; // off screen
  params[3][7]=-10.f; // native alpha cull
  for(int j=0;j<3;j++)params[2][3*8+j]=-8.f;
  params[0][3*9+2]=-.2f; // inside world support sphere, but center remains in front
  params[3][10]=-5.53f; // near native cutoff, positive radius
  params[0][3*11]=(63.9f-32.f)/60.f*2.f;params[0][3*11+1]=0.f;params[3][11]=-5.53f;
  for(int j=0;j<3;j++)params[2][3*11+j]=-8.f; // launch epilogue clips AABB to [0,w-1]
  params[3][12]=80.f;
  params[2][3*13]=-4.f;params[2][3*13+1]=-3.f;params[2][3*13+2]=-1.f;
  vm.insert(vm.end(),{1,0,0,-.5f,0,-1,0,0,0,0,-1,-1.f,0,0,0,1});
  intr.insert(intr.end(),{90,80,32,24});
  radii[4]=1.f;radii[6]=.25f; // accumulation preserves larger and culled prior values
 }
 for(int i=0;i<C*N;i++){gs[10*i]=.004f;gs[10*i+1]=-.003f;gs[10*i+2]=.03f;gs[10*i+3]=-.02f;gs[10*i+4]=.05f;gs[10*i+5]=.07f;gs[10*i+6]=.01f;}
 std::array<float*,6> p,g;std::vector<DeviceTensorFloatND> world,gw;
 for(int a=0;a<6;a++){p[a]=upload(params[a]);g[a]=upload(grad[a]);const std::vector<int64_t> shape=a==5?std::vector<int64_t>{N,0,3}:std::vector<int64_t>{N,widths[a]};world.push_back(dt(p[a],shape));gw.push_back(dt(g[a],shape));}
 float *v=upload(vm),*in=upload(intr),*r=upload(radii),*sg=upload(gs);
 auto outputs=projection_3dgs_forward(N,ColorBasis{0,0},world,tv(v,{C,4,4}),tv(in,{C,4}),64,48,"PINHOLE","NONE",tv(nullptr,{1,1}),DeviceVector<float>(tv(r,{N})),std::nullopt,std::nullopt,0,32,0);
 backend::device_synchronize();auto screen=std::get<2>(outputs);if(screen.size()!=1||screen[0].numel()!=C*N*10)return 2;
 std::vector<DeviceTensorFloatND> upstream;upstream.push_back(dt(sg,{N,10}));
 if(!radius_cases)projection_3dgs_backward(N,ColorBasis{0,0},world,tv(v,{C,4,4}),tv(in,{C,4}),64,48,"PINHOLE","NONE",tv(nullptr,{1,1}),DeviceVector<int32_t>(),DeviceVector<int32_t>(),std::get<0>(outputs),upstream,gw,nullptr,std::nullopt,std::nullopt,0,32,0);
 backend::device_synchronize();
 std::vector<uint32_t> aabb(C*N*2);backend::memcpy_sync(aabb.data(),std::get<0>(outputs).data_ptr(),aabb.size()*4,MemcpyKind::DeviceToHost);
 std::vector<uint32_t> defined(C*N);auto screen_values=read(screen[0].data_ptr(),C*N*10);
 for(int i=0;i<C*N;i++){defined[i]=aabb[2*i]!=0u||aabb[2*i+1]!=0u;if(!defined[i])for(int j=0;j<10;j++)screen_values[10*i+j]=0.f;}
 std::vector<float> per_camera;
 if(radius_cases)for(int camera=0;camera<C;camera++){
  float* rr=upload(std::vector<float>(N,0.f));
  auto one=projection_3dgs_forward(N,ColorBasis{0,0},world,tv(v+16*camera,{1,4,4}),tv(in+4*camera,{1,4}),64,48,"PINHOLE","NONE",tv(nullptr,{1,1}),DeviceVector<float>(tv(rr,{N})),std::nullopt,std::nullopt,0,32,0);
  backend::device_synchronize();auto observed=read(rr,N);per_camera.insert(per_camera.end(),observed.begin(),observed.end());backend::device_free(rr);
 }
 std::cout<<"{\"radii_per_camera\":";bits(per_camera);std::cout<<",\"camera_count\":"<<C<<",\"radii_initial\":";bits(radii);std::cout<<",\"screen_defined\":";integers(defined);
 std::cout<<",\"count\":"<<N<<",\"width\":64,\"height\":48,\"input\":[";for(int a=0;a<6;a++){if(a)std::cout<<',';bits(params[a]);}std::cout<<"],\"intrinsics\":";bits(intr);std::cout<<",\"viewmat\":";bits(vm);std::cout<<",\"screen\":";bits(screen_values);std::cout<<",\"radii\":";bits(read(r,N));std::cout<<",\"screen_gradient\":";bits(gs);std::cout<<",\"world_gradient\":[";for(int a=0;a<6;a++){if(a)std::cout<<',';bits(read(g[a],N*widths[a]));}std::cout<<"]}\n";
 for(int a=0;a<6;a++){backend::device_free(p[a]);backend::device_free(g[a]);}for(float* ptr:{v,in,r,sg})backend::device_free(ptr);
}
