// Offline observer around exact pinned production SH/SB components.
StructuredBuffer<float> input;
RWStructuredBuffer<float> output;
[numthreads(1,1,1)]
void observe(uint3 tid : SV_DispatchThreadID) {
    uint at=tid.x*132, o=tid.x*129;
    int degree=int(input[at]), lobes=int(input[at+1]), sb_base=int(input[at+2]);
    float3 dir=float3(input[at+3],input[at+4],input[at+5]);
    float3 dc=float3(input[at+6],input[at+7],input[at+8]);
    float3 g=float3(input[at+9],input[at+10],input[at+11]);
    float3 C[24], gs[24], gb[16];
    for(int j=0;j<24;j++) { C[j]=float3(input[at+12+3*j],input[at+13+3*j],input[at+14+3*j]); gs[j]=float3(0); }
    for(int j=0;j<16;j++) gb[j]=float3(0);
    float3 raw=_shv_forward(degree,dir,dc,C);
    float3 color=max(raw+0.5f,float3(0));
    float3 gdc=float3(0), gdir=float3(0);
    _shv_dir_vjp(degree,dir,C,g*float3(float(raw.x>=-0.5f),float(raw.y>=-0.5f),float(raw.z>=-0.5f)),gdc,gs,gdir);
    if(lobes>0) {
        float inorm=rsqrt(dot(dir,dir)); float3 unit=dir*inorm, gu=float3(0);
        for(int l=0;l<lobes;l++) {
            uint off=at+12+3*(sb_base+2*l);
            float3 rgb=float3(input[off],input[off+1],input[off+2]);
            float3 tpb=float3(input[off+3],input[off+4],input[off+5]);
            color+=sb_lobe_color(unit,rgb,tpb);
            sb_lobe_vjp(unit,rgb,tpb,g,gb[2*l],gb[2*l+1],gu);
        }
        gdir+=(gu-dot(gu,unit)*unit)*inorm;
    }
    for(int a=0;a<3;a++) { output[o+a]=color[a]; output[o+3+a]=gdc[a]; output[o+6+a]=gdir[a]; }
    for(int j=0;j<40;j++) for(int a=0;a<3;a++) output[o+9+3*j+a]=0;
    for(int j=0;j<degree*(degree+2);j++) for(int a=0;a<3;a++) output[o+9+3*j+a]=gs[j][a];
    for(int j=0;j<2*lobes;j++) for(int a=0;a<3;a++) output[o+9+3*(sb_base+j)+a]=gb[j][a];
}
