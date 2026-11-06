// Reuse the production session/seed/stage observer. Append probes after its
// checkpoint and before reset; production execution is not reordered.
#define engine_reset s00_finish
#include "../native-production-stage-golden/observer.cpp"
#undef engine_reset
void engine_reset();
void s00_sampling_probes();

static std::ostringstream samples, current;
static int sample_count=0, source_count=0, draw_count=0, sorts=0;
static bool active=false;
static void words(const char* name,const void* ptr,size_t n,bool signed_values=false) {
    if (!ptr || n>2048) throw std::runtime_error("sampling word budget");
    std::vector<uint32_t> host(n);
    backend::memcpy_sync(host.data(),ptr,n*4,backend::MemcpyKind::DeviceToHost);
    current << "," << json_quote(name) << ":[";
    for(size_t i=0;i<n;++i) {
        current << (i?",":"");
        if(signed_values) current << static_cast<int32_t>(host[i]);
        else current << host[i];
    }
    current << ']';
}
void s00_sample_begin(const char* kind,const char* name,int64_t n,int64_t take,
                      uint32_t seed,bool transformed,const float2* weights,
                      const int32_t* mask,uint32_t split_bits) {
    if(active || n<=0 || n>1024 || take<=0 || take>n || sample_count>=16)
        throw std::runtime_error("sampling context/shape budget");
    active=true;source_count=int(n);draw_count=int(take);sorts=0;
    current.str("");current.clear();
    current << "{\"kind\":" << json_quote(kind) << ",\"name\":" << json_quote(name)
        << ",\"step\":" << (std::string(kind)=="growth"?logical_step:-1)
        << ",\"source_count\":" << n << ",\"sample_count\":" << take
        << ",\"seed\":" << seed << ",\"transformed_weights\":" << (transformed?"true":"false")
        << ",\"split_opacity_k_bits\":" << split_bits;
    words("weights_bits",weights,size_t(n)*2);
    if(mask) words("mask",mask,size_t(n),true);
    else current << ",\"mask\":null";
}
void s00_sort_before(const int32_t* keys,const int32_t* ids,int64_t n,int begin,int end) {
    if(!active || n!=source_count || begin!=0 || end!=32 || ++sorts!=1)
        throw std::runtime_error("unexpected original sampler sort");
    words("keys_before",keys,size_t(n));words("indices_before",ids,size_t(n),true);
}
void s00_sort_after(const int32_t* keys,const int32_t* ids,int64_t n) {
    if(!active || n!=source_count || sorts!=1) throw std::runtime_error("unexpected sort result");
    words("keys_after",keys,size_t(n));words("indices_after",ids,size_t(n),true);
}
void s00_sample_end(const int32_t* selected) {
    if(!active || sorts!=1) throw std::runtime_error("missing sampling sort");
    words("selected",selected,size_t(draw_count),true);
    void* eligible=nullptr;size_t bytes=0;
    if(!DevicePool::global().lookup(PoolSlot::DensifyWswrEligible,kSubMain,eligible,bytes) || bytes<4)
        throw std::runtime_error("eligibility slot absent");
    words("eligible",eligible,1,true);
    current << '}';samples << (sample_count++?",":"") << current.str();active=false;
}
void s00_finish() {
    if(sample_count!=2) throw std::runtime_error("expected two production growth draws");
    s00_sampling_probes();
    if(active || sample_count!=7 || samples.str().size()>(256<<10))
        throw std::runtime_error("sampling capture incomplete/oversized");
    text_file(output/"sampling.json","{\"schema\":\"spirula.refinement-sampling.raw.v1\",\"sampler_seed\":"+
        std::to_string(sampler_seed)+",\"records\":["+samples.str()+"]}\n");
    engine_reset();
}
