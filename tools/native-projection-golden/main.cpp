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
int main(){
 constexpr int N=5;std::array<std::vector<float>,6> params,grad;
 const float factors[N]={0.5f,1.f,2.f,-2.f,3.f};const float q[4]={.8f,.3f,-.2f,.5f};const int widths[6]={3,4,3,1,3,0};
 for(int a=0;a<6;a++){params[a].resize(N*widths[a]);grad[a].resize(N*widths[a],0.f);}
 for(int i=0;i<N;i++){params[0][3*i]=.13f;params[0][3*i+1]=-.17f;params[0][3*i+2]=-2.f;for(int j=0;j<4;j++)params[1][4*i+j]=q[j]*factors[i];params[2][3*i]=-2.f;params[2][3*i+1]=-1.3f;params[2][3*i+2]=-.6f;params[3][i]=.5f;params[4][3*i]=.1f;params[4][3*i+1]=-.2f;params[4][3*i+2]=.3f;}
 std::vector<float> vm={1,0,0,0,0,-1,0,0,0,0,-1,0,0,0,0,1}, intr={60,55,32,24}, radii(N,0.f), gs(N*10,0.f);
 for(int i=0;i<N;i++){gs[10*i]=.004f;gs[10*i+1]=-.003f;gs[10*i+2]=.03f;gs[10*i+3]=-.02f;gs[10*i+4]=.05f;gs[10*i+5]=.07f;gs[10*i+6]=.01f;}
 std::array<float*,6> p,g;std::vector<DeviceTensorFloatND> world,gw;
 for(int a=0;a<6;a++){p[a]=upload(params[a]);g[a]=upload(grad[a]);const std::vector<int64_t> shape=a==5?std::vector<int64_t>{N,0,3}:std::vector<int64_t>{N,widths[a]};world.push_back(dt(p[a],shape));gw.push_back(dt(g[a],shape));}
 float *v=upload(vm),*in=upload(intr),*r=upload(radii),*sg=upload(gs);
 auto outputs=projection_3dgs_forward(N,ColorBasis{0,0},world,tv(v,{1,4,4}),tv(in,{1,4}),64,48,"PINHOLE","NONE",tv(nullptr,{1,1}),DeviceVector<float>(tv(r,{N})),std::nullopt,std::nullopt,0,32,0);
 backend::device_synchronize();auto screen=std::get<2>(outputs);if(screen.size()!=1||screen[0].numel()!=N*10)return 2;
 std::vector<DeviceTensorFloatND> upstream;upstream.push_back(dt(sg,{N,10}));
 projection_3dgs_backward(N,ColorBasis{0,0},world,tv(v,{1,4,4}),tv(in,{1,4}),64,48,"PINHOLE","NONE",tv(nullptr,{1,1}),DeviceVector<int32_t>(),DeviceVector<int32_t>(),std::get<0>(outputs),upstream,gw,nullptr,std::nullopt,std::nullopt,0,32,0);
 backend::device_synchronize();
 std::cout<<"{\"count\":"<<N<<",\"width\":64,\"height\":48,\"input\":[";for(int a=0;a<6;a++){if(a)std::cout<<',';bits(params[a]);}std::cout<<"],\"intrinsics\":";bits(intr);std::cout<<",\"viewmat\":";bits(vm);std::cout<<",\"screen\":";bits(read(screen[0].data_ptr(),N*10));std::cout<<",\"radii\":";bits(read(r,N));std::cout<<",\"screen_gradient\":";bits(gs);std::cout<<",\"world_gradient\":[";for(int a=0;a<6;a++){if(a)std::cout<<',';bits(read(g[a],N*widths[a]));}std::cout<<"]}\n";
 for(int a=0;a<6;a++){backend::device_free(p[a]);backend::device_free(g[a]);}for(float* ptr:{v,in,r,sg})backend::device_free(ptr);
}
