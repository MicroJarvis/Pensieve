#include <cstring>
// Original algorithms are included without source/header edits. Only calls to
// sort_pairs and the exported LAS-add symbol are forwarded through observers.
#include "backend/common/SortScan.h"
#include <type_traits>
void s00_sort_before(const int32_t*, const int32_t*, int64_t, int, int);
void s00_sort_after(const int32_t*, const int32_t*, int64_t);
namespace backend {
template<typename K, typename V>
void s00_sort(DoubleBuffer<K>& keys, DoubleBuffer<V>& values, int64_t n,
              int begin, int end, Stream stream = kDefaultStream) {
    static_assert(std::is_same_v<K,int32_t> && std::is_same_v<V,int32_t>);
    s00_sort_before(keys.current(),values.current(),n,begin,end);
    sort_pairs(keys,values,n,begin,end,stream);
    s00_sort_after(keys.current(),values.current(),n);
}
}
#define sort_pairs s00_sort
#define add_splats_with_long_axis_split_tensor s00_real_las_add
#include "backend/vulkan/kernels/Densify.cpp"
#undef add_splats_with_long_axis_split_tensor
#undef sort_pairs

void s00_sample_begin(const char*,const char*,int64_t,int64_t,uint32_t,
                      bool,const float2*,const int32_t*,uint32_t);
void s00_sample_end(const int32_t*);
void add_splats_with_long_axis_split_tensor(
    int64_t cur_num_splats,
    int64_t num_new_splats,
    float split_opacity_k,
    DeviceVector<float3> means, DeviceVector<float4> quats, DeviceVector<float3> scales, DeviceVector<float> opacs, DeviceVector<float3> features_dc, DeviceVector<float3> features_sh,
    DeviceVector<float3> g1_means, DeviceVector<float4> g1_quats, DeviceVector<float3> g1_scales, DeviceVector<float> g1_opacs, DeviceVector<float3> g1_features_dc, DeviceVector<float3> g1_features_sh,
    DeviceVector<float3> g2_means, DeviceVector<float4> g2_quats, DeviceVector<float3> g2_scales, DeviceVector<float> g2_opacs, DeviceVector<float3> g2_features_dc, DeviceVector<float3> g2_features_sh,
    DeviceVector<float2> densify_accum_buffer,



    DeviceVector<float2> sample_weights,
    DeviceVector<int32_t> bias_correction_steps,
    DeviceVector<uint32_t> visit_counters,
    DeviceVector<float> max_weight,
    int sh_optim_bits,
    int num_sh,
    DeviceVector<float4> sh_quant_bounds,
    bool sh_bounds_per_splat,
    DeviceVector<uint8_t> sh_value_packed,
    DeviceVector<float2>  sh_value_bounds,
    int  sh_value_bits,
    bool sh_value_bounds_per_splat,
    int  num_sh_buffer,
    NonShQuantState non_sh,
    uint32_t seed
) {
    if (num_new_splats <= 0 || cur_num_splats <= 0) throw std::runtime_error("non-growth LAS call");
    uint32_t split_bits=0;std::memcpy(&split_bits,&split_opacity_k,4);
    s00_sample_begin("growth","las-add",cur_num_splats,num_new_splats,seed,
        sample_weights.data_ptr()!=nullptr,
        sample_weights.data_ptr() ? sample_weights.data_ptr() : densify_accum_buffer.data_ptr(),
        nullptr, split_bits);
    s00_real_las_add(cur_num_splats,num_new_splats,split_opacity_k,means,quats,scales,opacs,features_dc,features_sh,g1_means,g1_quats,g1_scales,g1_opacs,g1_features_dc,g1_features_sh,g2_means,g2_quats,g2_scales,g2_opacs,g2_features_dc,g2_features_sh,densify_accum_buffer,sample_weights,bias_correction_steps,visit_counters,max_weight,sh_optim_bits,num_sh,sh_quant_bounds,sh_bounds_per_splat,sh_value_packed,sh_value_bounds,sh_value_bits,sh_value_bounds_per_splat,num_sh_buffer,non_sh,seed);
    void* selected=nullptr;size_t bytes=0;
    if (!DevicePool::global().lookup(PoolSlot::DensifyWswrOutIdx,kSubMain,selected,bytes)
        || bytes<size_t(num_new_splats)*4) throw std::runtime_error("selected slot absent");
    s00_sample_end(static_cast<const int32_t*>(selected));
}

// Operator probes run after the production checkpoint and final capture. They
// call the original internal sampler, never a copied shader/sort algorithm.
void s00_sampling_probes() {
    for (int kind=0;kind<5;++kind) {
        const int n=kind==3?257:kind==4?513:kind==1?8:4;
        const int take=kind==3?13:kind==4?17:kind==1?5:kind==2?2:4;
        const uint32_t seed=kind==2?0u:kind==3?0x80000001u:kind==4?0xffffffffu:5u;
        const char* names[]={"zeros","mask-short-eligible","seed-zero","block-257","block-513"};
        std::vector<float2> host(n);
        std::vector<int32_t> flags(n);
        for(int i=0;i<n;++i) {
            host[i]=float2{kind==0?0.f:float(1+i%7)*.125f,float(i+1)*.25f};
            flags[i]=i%2;
        }
        DeviceVector<float2> weights;
        weights.resize(PoolSlot::EngDensifyOversizeWeight,n);
        backend::memcpy_sync(weights.data_ptr(),host.data(),size_t(n)*sizeof(float2),backend::MemcpyKind::HostToDevice);
        DeviceVector<int32_t> mask;
        if(kind==1 || kind==4) {
            mask.resize(PoolSlot::DensifyRelocMask,n);
            backend::memcpy_sync(mask.data_ptr(),flags.data(),size_t(n)*4,backend::MemcpyKind::HostToDevice);
        }
        s00_sample_begin("operator",names[kind],n,take,seed,false,weights.data_ptr(),mask.data_ptr(),0u);
        const auto* selected=wswr_sample(n,reinterpret_cast<const float*>(weights.data_ptr()),mask.data_ptr(),take,seed);
        s00_sample_end(selected);
    }
}
