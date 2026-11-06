// Offline observer: include the exact production TU to call its private frustum
// estimator. policy-body.h is a byte-exact source slice; only log is suppressed.
#include "app/TrainerCore.cpp"
#include <iomanip>
#include <iostream>

struct PolicyProbe {
    TrainConfig cfg;
    ParsedDataset ds;
    void emit() {
        using spirula::estimate_views_per_point;
#define log(...) ((void)0)
#include "policy-body.h"
#undef log
        std::cout << "{\"batch\":" << train_bs << ",\"steps_per_epoch\":" << _batches_per_epoch
                  << ",\"val_batch\":" << val_bs << ",\"n_batch\":" << n_batch << '}';
    }
    int _batches_per_epoch = 0;
};

template<class T> static void array(const std::vector<T>& xs) {
    std::cout << '[';
    for(size_t i=0;i<xs.size();++i) std::cout << (i?",":"") << +xs[i];
    std::cout << ']';
}
int main() {
    std::cout << std::setprecision(17) << "{\"datasets\":[";
    for (int kind=0;kind<9;++kind) {
        PolicyProbe p;
        auto& ds=p.ds;
        const int n=(kind==0 || kind==8)?1:7;
        ds.num_cameras=n+1;
        for(int i=0;i<=n;++i) {
            ds.camera_models.push_back((int)CameraModelType::PINHOLE);
            ds.widths.push_back(8+2*(i%3)); ds.heights.push_back(6+2*(i%2));
            const float tx=kind==2?float(i-3):float(i%3)*0.3f;
            const float rot=kind==3 && i%2?-1.f:1.f;
            ds.c2w.insert(ds.c2w.end(),{rot,0,0,tx, 0,1,0,0, 0,0,rot,0});
            ds.intrins.insert(ds.intrins.end(),{float(4+i),float(5+i),1.f,2.f});
            if(i<n)ds.train_indices.push_back(n-1-i);
        }
        ds.val_indices={n};
        const int points = kind==0?1:kind==4?0:kind==5?39999:kind==6?40000:kind==7?60001:23;
        for(int j=0;j<points;++j) {
            if(kind==8) {
                const float hx=0.5f*ds.widths[0]/ds.intrins[0],hy=0.5f*ds.heights[0]/ds.intrins[1];
                const float diag=std::sqrt(hx*hx+hy*hy);
                float x=diag;
                for(int k=0;k<std::abs(j-11);++k) x=std::nextafter(x,j<11?0.f:INFINITY);
                ds.points.xyz.insert(ds.points.xyz.end(),{double(x),0.0,-1.0});
            }
            else if(kind>=5) ds.points.xyz.insert(ds.points.xyz.end(),{0.0,0.0,j%2?4.0:-4.0});
            else ds.points.xyz.insert(ds.points.xyz.end(),{double(j%7-3)*0.25,double(j%3-1)*0.25,kind==3?double(j%5-2):double(-1-j%4)});
            ds.points.rgb.insert(ds.points.rgb.end(),{50,100,150});
        }
        if(kind)std::cout<<',';
        std::cout<<"{\"point_count\":"<<points<<",\"alternating_visibility\":"<<(kind>=5 && kind<8?"true":"false")<<",\"xyz\":";
        if(kind>=5 && kind<8) std::cout<<"[]"; else array(ds.points.xyz); std::cout<<",\"c2w\":";array(ds.c2w);
        std::cout<<",\"intrins\":";array(ds.intrins);std::cout<<",\"widths\":";array(ds.widths);
        std::cout<<",\"heights\":";array(ds.heights);std::cout<<",\"train\":";array(ds.train_indices);
        std::cout<<",\"point_views\":[";
        if(points<=256) for(int j=0;j<points;++j) {
            auto one=ds;one.points.xyz={ds.points.xyz[j*3],ds.points.xyz[j*3+1],ds.points.xyz[j*3+2]};one.points.rgb={50,100,150};
            if(j) std::cout<<',';std::cout<<spirula::estimate_views_per_point(one,0.f);
        }
        std::cout<<"],\"cases\":[";
        for(int c=0;c<12;++c) {
            p.cfg.max_batch_per_epoch=(int[]){1,2,3,5,1000,1,2,3,5,1000,2,2}[c];
            p.cfg.min_renders_per_refine=(float[]){0,0,0,0,0,20,20,20,20,20,0.25f,1}[c];
            p.cfg.max_train_batch_size=(int[]){1,1,1,1,1,-1,4,7,1,3,2,4}[c];
            p.cfg.render_quantile=(float[]){0,.1f,.5f,1,-1,2,.1f,.5f,1,0,.5f,.1f}[c];
            p.cfg.refine_every=(int[]){100,100,100,100,100,1,1,3,0,2,0,-1}[c];
            if(c)std::cout<<',';
            std::cout<<"{\"max_batch_per_epoch\":"<<p.cfg.max_batch_per_epoch
                     <<",\"min_renders_per_refine\":"<<p.cfg.min_renders_per_refine
                     <<",\"max_train_batch_size\":"<<p.cfg.max_train_batch_size
                     <<",\"render_quantile\":"<<p.cfg.render_quantile
                     <<",\"refine_every\":"<<p.cfg.refine_every
                     <<",\"views\":"<<spirula::estimate_views_per_point(ds,p.cfg.render_quantile)<<",\"policy\":";
            p.emit(); std::cout<<'}';
        }
        std::cout<<"]}";
    }
    std::cout<<"]}\n";
}
