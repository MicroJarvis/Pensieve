// Offline observer of unmodified compute_multi_scale_per_pixel_losses.
// Includes archived PerPixelLoss.cpp so the original unit is compiled here;
// no cloned C++ algorithm. Modes: rgbl2 | default | allmask.
#include <kernels/loss/PerPixelLoss.cuh>
#include <core/Tensor.h>
#include <kernels/densify/Densify.cuh>
#include <array>
#include <cmath>
#include <limits>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using backend::MemcpyKind;

template <class T>
T* upload(const std::vector<T>& v) {
  auto p = (T*)backend::device_malloc(
      std::max<size_t>(4, (v.size() * sizeof(T) + 3) / 4 * 4));
  if (!v.empty())
    backend::memcpy_sync(p, v.data(), v.size() * sizeof(T),
                         MemcpyKind::HostToDevice);
  return p;
}
TorchTensorView tv(void* p, std::vector<int64_t> dims) {
  return {(uint64_t)p, 4u, dims};
}
TorchTensorView nil() { return tv(nullptr, {0}); }
std::vector<float> readf(void* p, size_t n) {
  std::vector<float> v(n);
  backend::memcpy_sync(v.data(), p, n * 4, MemcpyKind::DeviceToHost);
  return v;
}
void bits(const std::vector<float>& v) {
  std::cout << '[';
  for (size_t i = 0; i < v.size(); i++) {
    uint32_t u;
    std::memcpy(&u, &v[i], 4);
    std::cout << (i ? "," : "") << u;
  }
  std::cout << ']';
}





// Actual LCG initializer. Emit this variable's value (1374607890), never a
// duplicate decimal literal that can drift from the initializer bits.
uint32_t seed = 0x51eeda12u;
uint32_t next() {
  seed = 1664525u * seed + 1013904223u;
  return seed;
}
float fb(uint32_t u) {
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
int main() {
  const uint32_t seed_init = 0x51eeda12u;
  seed = seed_init;
  std::cout << "{\"scope\":\"new_independent_primitive_holdout\",\"seed\":"
            << seed_init << ",\"cases\":[";
  bool first = true;
for(float power:{-3.f,-2.f,-.5f,0.f,.1f,.25f,.5f,.75f,1.f,1.5f,2.f,2.5f,3.f,4.f,8.f,16.f}){
 std::vector<float> input;for(int i=0;i<128;i++){uint32_t a=next(),b=next();input.push_back(fb(((121u+a%13u)<<23u)|(b&0x7fffffu)));}
 auto data=upload(input);normalize_clip_map_inplace_tensor(tv(data,{1,1,128,1}),false,1.f,power,nil());backend::device_synchronize();auto output=readf(data,128);std::cout<<(first?"":",");first=false;std::cout<<"{\"mode\":\"power\",\"power\":"<<power<<",\"input\":";bits(input);std::cout<<",\"output\":";bits(output);std::cout<<"}";backend::device_free(data);
}
for(int batch=0;batch<4;batch++){
 std::vector<float> input,fit;for(int i=0;i<128;i++){uint32_t a=next(),b=next(),c=next(),d=next();input.push_back(fb(((67u+a%121u)<<23u)|(b&0x7fffffu)));fit.push_back(i%3==0?0.f:fb(((67u+c%121u)<<23u)|(d&0x7fffffu)));}
 auto data=upload(input),f=upload(fit);normalize_clip_map_inplace_tensor(tv(data,{1,1,128,1}),false,1.f,2.f,tv(f,{1,1,128,1}));backend::device_synchronize();auto output=readf(data,128);std::cout<<",{\"mode\":\"fit\",\"input\":";bits(input);std::cout<<",\"fit\":";bits(fit);std::cout<<",\"output\":";bits(output);std::cout<<"}";backend::device_free(data);backend::device_free(f);
}
  std::cout << "]}\n";
  return 0;
}
