// Offline observer calling the exact pinned native Vulkan launch APIs.
// No optimizer algorithm is implemented in this adapter.
#include <kernels/optim/Optimizer.cuh>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <iomanip>
#include <vector>
#include <string>
#include <array>
#include <cmath>

using backend::MemcpyKind;
template<class T> void integers(const std::vector<T>& v) {std::cout<<'[';for(size_t i=0;i<v.size();i++)std::cout<<(i?",":"")<<+v[i];std::cout<<']';}
void bits(const std::vector<float>& v){std::vector<uint32_t> u(v.size());std::memcpy(u.data(),v.data(),v.size()*4);integers(u);}
template<class T> T* upload(const std::vector<T>& h) {T* d=(T*)backend::device_malloc(std::max<size_t>(h.size(),1)*sizeof(T));if(!h.empty())backend::memcpy_sync(d,h.data(),h.size()*sizeof(T),MemcpyKind::HostToDevice);return d;}
template<class T> std::vector<T> read(T* d,size_t n){std::vector<T> h(n);if(n)backend::memcpy_sync(h.data(),d,n*sizeof(T),MemcpyKind::DeviceToHost);return h;}
TorchTensorView ttv(void* p,std::vector<int64_t> shape){return std::make_tuple((uint64_t)p,4u,std::move(shape));}
DeviceTensorFloatND dt(void* p,std::vector<int64_t> shape){shape.push_back(1);return DeviceTensorFloatND(ttv(p,std::move(shape)));}
template<class T> DeviceVector<T> dv(void* p,int64_t n){return DeviceVector<T>(std::make_tuple((uint64_t)p,(uint32_t)sizeof(T),std::vector<int64_t>{n,1}));}
struct Config {
    const char* name;int sh=4,sb=2,n=3,repeats=1,step=7;
    bool sam=false,trust=false,linear=false,per_steps=false,zero=false,regularize=true,gate=false,warm=false,isotropic=false;
    float scale_lr=0.005f;
};
void emit(const Config& c){
    const int cap=c.n+2, stride=3*(c.sh*(c.sh+2)+2*c.sb);
    const int widths[6]={3,4,3,1,3,stride};const char* names[6]={"means","quats_wxyz","scales_log","opacities_logit","features_dc","features_sh"};
    std::array<std::vector<float>,6> params,grads,m1,m2;
    for(int a=0;a<6;a++){
        for(auto* v:{&params[a],&grads[a],&m1[a],&m2[a]})v->resize(size_t(cap)*widths[a],0.f);
        for(int i=0;i<c.n;i++)for(int j=0;j<widths[a];j++){
            const int at=i*widths[a]+j;
            params[a][at]=float((i*13+j*7)%23-11)*0.0625f;
            grads[a][at]=float((i*11+j*3+a*5)%17-8)*0.00390625f;
            if(c.warm){m1[a][at]=float((i*7+j*3)%11-5)*0.00048828125f;m2[a][at]=float(1+(i+j)%7)*0.0000152587890625f;}
        }
    }
    for(int i=0;i<c.n;i++){
        params[0][3*i+2]=-2.f-i*0.1f;
        const float q[4]={0.8f,0.3f,-0.2f,0.5f};for(int j=0;j<4;j++)params[1][4*i+j]=q[j];
        for(int j=0;j<3;j++)params[2][3*i+j]=c.isotropic?-1.f:-2.f+float((i+j*3)%11)*0.25f;
        params[3][i]=i%3==0?0.0f:(i%3==1?2.f:-3.f);
        if(c.gate&&i%2==0)grads[3][i]=0.f;
    }
    std::vector<float> radii(cap,0.f),scores(cap,0.f);std::vector<int32_t> steps(cap,0);std::vector<uint32_t> visits(cap,0);
    for(int i=0;i<c.n;i++){radii[i]=float(1+i%5)*0.125f;steps[i]=1+i%23;visits[i]=uint32_t((i+1)|((i+2)<<16));}
    auto emit_tensors=[&](const std::array<std::vector<float>,6>& values){std::cout<<'{';for(int a=0;a<6;a++){std::cout<<(a?",":"")<<'"'<<names[a]<<"\":";bits(values[a]);}std::cout<<'}';};
    const float lr_mean=.00016f,lr_quat=.001f,lr_opac=.05f,lr_dc=.0025f,lr_sh=.000125f,lr_sb=.0007f,gs=.5f,eps_tr=.0001f;
    const float ratio=4.f,scale_reg=c.regularize?.1f:0.f,mcmc_op=c.regularize?.05f:0.f,mcmc_scale=c.regularize?.02f:0.f,erank=c.regularize?.1f:0.f,erank_s3=c.regularize?.05f:0.f,quat_reg=c.regularize?.1f:0.f,dc_reg=c.regularize?.01f:0.f,sh_reg=c.regularize?.01f:0.f,screen_limit=.3f,screen_penalty=c.regularize?1.5f:0.f;
    std::cout<<"{\"name\":\""<<c.name<<"\",\"count\":"<<c.n<<",\"capacity\":"<<cap<<",\"sh\":"<<c.sh<<",\"sb\":"<<c.sb<<",\"repeats\":"<<c.repeats<<",\"step\":"<<c.step<<",\"config\":{\"scale_agnostic\":"<<c.sam<<",\"color_trust\":"<<c.trust<<",\"linear\":"<<c.linear<<",\"per_splat_steps\":"<<c.per_steps<<",\"zero_grad\":"<<c.zero<<",\"reg_rendered_only\":"<<c.gate<<",\"lr_means\":"<<lr_mean<<",\"lr_quats\":"<<lr_quat<<",\"lr_scales\":"<<c.scale_lr<<",\"lr_opacities\":"<<lr_opac<<",\"lr_dc\":"<<lr_dc<<",\"lr_sh\":"<<lr_sh<<",\"lr_sb\":"<<lr_sb<<",\"grad_scale\":"<<gs<<",\"eps_tr\":"<<eps_tr<<",\"max_gauss_ratio\":"<<ratio<<",\"scale_reg\":"<<scale_reg<<",\"mcmc_opacity_reg\":"<<mcmc_op<<",\"mcmc_scale_reg\":"<<mcmc_scale<<",\"erank_reg\":"<<erank<<",\"erank_s3\":"<<erank_s3<<",\"quat_norm_reg\":"<<quat_reg<<",\"dc_reg\":"<<dc_reg<<",\"sh_reg\":"<<sh_reg<<",\"max_screen_size\":"<<screen_limit<<",\"screen_penalty\":"<<screen_penalty<<"},\"input\":";
    emit_tensors(params);std::cout<<",\"grad\":";emit_tensors(grads);std::cout<<",\"m1\":";emit_tensors(m1);std::cout<<",\"m2\":";emit_tensors(m2);std::cout<<",\"radii\":";bits(radii);std::cout<<",\"steps\":";integers(steps);std::cout<<",\"visits\":";integers(visits);
    std::array<float*,6> p,g,a,b;
    for(int j=0;j<6;j++){p[j]=upload(params[j]);g[j]=upload(grads[j]);a[j]=upload(m1[j]);b[j]=upload(m2[j]);}
    float* r=upload(radii);float* score=upload(scores);int32_t* st=upload(steps);uint32_t* vis=upload(visits);
    const auto step_view=c.per_steps?dv<int32_t>(st,c.n):DeviceVector<int32_t>();
    for(int round=0;round<c.repeats;round++){
        ColorTrustState ct{};NonShQuantState nq{};GradQuantBuffers gq{};SplatVisitState visit{};visit.counters=vis;visit.skip_unrendered_reg=c.gate;
        fused_optim_3dgs_geometry(c.n,dv<float3>(p[0],c.n),dv<float3>(g[0],c.n),dv<float3>(a[0],c.n),dv<float3>(b[0],c.n),dv<float4>(p[1],c.n),dv<float4>(g[1],c.n),dv<float4>(a[1],c.n),dv<float4>(b[1],c.n),dv<float3>(p[2],c.n),dv<float3>(g[2],c.n),dv<float3>(a[2],c.n),dv<float3>(b[2],c.n),dv<float>(p[3],c.n),dv<float>(g[3],c.n),dv<float>(a[3],c.n),dv<float>(b[3],c.n),dv<float3>(p[4],c.n),dv<float3>(g[4],c.n),dv<float>(r,c.n),dv<float>(score,c.n),lr_mean,lr_quat,c.scale_lr,lr_opac,lr_dc,ratio,scale_reg,mcmc_op,mcmc_scale,erank,erank_s3,quat_reg,dc_reg,sh_reg,screen_limit,screen_penalty,c.sam,ct,nq,visit,gq,c.step+round,step_view,gs,c.zero);
        backend::device_synchronize();
        if(c.trust){
            auto dc_fn=c.linear?fused_adamtr_linear_rgb_optim:fused_adamtr_rgb_optim;
            dc_fn(ttv(p[4],{c.n,3}),ttv(g[4],{c.n,3}),ttv(a[4],{c.n,3}),ttv(b[4],{c.n,3}),ttv(p[3],{c.n,1}),lr_dc,.9f,.999f,1e-15f,eps_tr,dc_reg,sh_reg,c.step+round,gs,c.zero);
        }else{
            fused_adam_step(c.n,dt(p[4],{c.n,3}),dt(g[4],{c.n,3}),dt(a[4],{c.n,3}),dt(b[4],{c.n,3}),lr_dc,c.step+round,step_view,dc_reg*float(c.n),.5f/.28209479177387814f,SbOptimCells{},gs,c.zero);
        }
        backend::device_synchronize();
        SbOptimCells sb{};if(c.sb){sb.first_cell=3*c.sh*(c.sh+2);sb.lr=lr_sb;}
        if(stride>0){
            if(c.trust){auto sh_fn=c.linear?fused_adamtr_linear_rgb_sh_optim:fused_adamtr_rgb_sh_optim;sh_fn(ttv(p[5],{c.n,stride/3,3}),ttv(g[5],{c.n,stride/3,3}),ttv(a[5],{c.n,stride/3,3}),ttv(b[5],{c.n,stride/3,3}),ttv(p[4],{c.n,3}),ttv(p[3],{c.n,1}),lr_sh,.9f,.999f,1e-15f,eps_tr,sh_reg,c.step+round,sb,gs,c.zero);}
            else{fused_adam_step(c.n,dt(p[5],{c.n,stride/3,3}),dt(g[5],{c.n,stride/3,3}),dt(a[5],{c.n,stride/3,3}),dt(b[5],{c.n,stride/3,3}),lr_sh,c.step+round,step_view,sh_reg,0.f,sb,gs,c.zero);}
        }
        backend::device_synchronize();
    }
    for(int j=0;j<6;j++){params[j]=read(p[j],params[j].size());grads[j]=read(g[j],grads[j].size());m1[j]=read(a[j],m1[j].size());m2[j]=read(b[j],m2[j].size());}
    std::cout<<",\"output\":";emit_tensors(params);std::cout<<",\"output_grad\":";emit_tensors(grads);std::cout<<",\"output_m1\":";emit_tensors(m1);std::cout<<",\"output_m2\":";emit_tensors(m2);std::cout<<",\"output_score\":";bits(read(score,cap));std::cout<<",\"output_visits\":";integers(read(vis,cap));std::cout<<'}';
    for(int j=0;j<6;j++){backend::device_free(p[j]);backend::device_free(g[j]);backend::device_free(a[j]);backend::device_free(b[j]);}backend::device_free(r);backend::device_free(score);backend::device_free(st);backend::device_free(vis);
}
int main(int argc,char** argv){
    const bool trajectory100=argc==2&&std::string(argv[1])=="--trajectory-100";
    int trajectorySteps=trajectory100?100:0;
    if(argc==3&&std::string(argv[1])=="--trajectory-steps"){
        std::string value=argv[2];
        if(value.empty()||value.size()>4||value.find_first_not_of("0123456789")!=std::string::npos){std::cerr<<"trajectory steps must be 1..1000\n";return 2;}
        trajectorySteps=std::stoi(value);
        if(trajectorySteps<1||trajectorySteps>1000){std::cerr<<"trajectory steps must be 1..1000\n";return 2;}
    }else if(argc!=1&&!trajectory100){std::cerr<<"expected no arguments, --trajectory-100 or --trajectory-steps N\n";return 2;}
    std::cout<<std::setprecision(9)<<"{\"cases\":[";
    std::vector<Config> cases;
    for(int kind=0;kind<8;kind++){Config c{};c.name="config_matrix";c.sam=kind&1;c.trust=kind&2;c.linear=kind&4;c.per_steps=kind&1;c.zero=kind&4;c.warm=kind&2;c.gate=kind&4;cases.push_back(c);}
    Config zero{};zero.name="sam_lr_scale_zero";zero.sam=true;zero.scale_lr=0.f;cases.push_back(zero);Config large=zero;large.name="sam_lr_scale_large";large.scale_lr=.5f;cases.push_back(large);
    for(int sh=0;sh<=4;sh++){Config c{};c.name="layout_and_trajectory";c.sh=sh;c.sb=sh==0?0:8;c.repeats=3;c.trust=sh%2;c.linear=sh>1;c.warm=true;c.gate=true;cases.push_back(c);}
    Config iso{};iso.name="isotropic";iso.isotropic=true;cases.push_back(iso);
    Config tail{};tail.name="nonmultiple256";tail.n=257;tail.sh=1;tail.sb=1;tail.warm=true;tail.sam=true;tail.trust=true;tail.linear=true;cases.push_back(tail);
    for(size_t i=0;i<cases.size();i++){if(i)std::cout<<',';if(trajectorySteps&&i!=8&&i!=9)cases[i].repeats=trajectorySteps;emit(cases[i]);}
    std::cout<<"]}\n";
}
