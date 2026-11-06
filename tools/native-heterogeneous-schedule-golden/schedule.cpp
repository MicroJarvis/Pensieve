// Calls the exact pinned DataManager, sharing only media/config observer setup.
#define main homogeneous_observer_main
#include "../native-batch-golden/schedule.cpp"
#undef main
#include <algorithm>
#include <numeric>

// Same non-arithmetic comparator profile as DataManager's SubBatchSpec.
struct Fragment { int id; std::vector<int> picks; };
static bool bigger(const Fragment& a, const Fragment& b) { return a.picks.size() > b.picks.size(); }
static void fragment_ids(const std::vector<Fragment>& f) {
  std::vector<int32_t> ids; for (const auto& v:f) ids.push_back(v.id); emit_indices(ids);
}
static void sort_cases() {
  bool first=true;
  for (int n:{0,1,2,3,4,5,8,23,24,25,63,127,128,129,257,1025}) for(int pattern=0;pattern<5;++pattern) {
    std::vector<Fragment> a;
    std::vector<int32_t> weights;
    uint64_t x=123456789;
    for(int i=0;i<n;++i) {
      x=x*6364136223846793005ULL+1;
      int k=pattern==0?1:pattern==1?(i%31+1):pattern==2?((n-i)%31+1):pattern==3?((i%2?i:n-i)%31+1):int((x>>32)%61+1);
      weights.push_back(k);a.push_back(Fragment{i,std::vector<int>(k)});
    }
    auto h=a;
    std::sort(a.begin(),a.end(),bigger);
    std::make_heap(h.begin(),h.end(),bigger);std::sort_heap(h.begin(),h.end(),bigger);
    std::cout<<(first?"":",")<<"{\"weights\":";first=false;emit_indices(weights);
    std::cout<<",\"order\":";fragment_ids(a);std::cout<<",\"heap_order\":";fragment_ids(h);std::cout<<'}';
  }
}
int main(int argc,char** argv) {
  if(argc!=2)return 2;
  fs::path root(argv[1]);fs::create_directories(root);
  std::cout<<"{\"cases\":[";
  int ci=0;
  const std::vector<std::vector<int>> specs={{1,1},{3,1,2,5},{6,7,8,9,10},{1,2,3,4,1,2,3},std::vector<int>(33,1),std::vector<int>(129,1),std::vector<int>(257,1)};
  for(auto counts:specs) for(int batch:{2,4,7}) {
    int groups=(int)counts.size();
    if(groups>32)for(int g=0;g<groups;++g)counts[g]=1+(g*17)%6;
    std::vector<int32_t> widths;
    for(int g=0;g<groups;++g)for(int i=0;i<counts[g];++i)widths.push_back(8+g);
    const int n=(int)widths.size();std::vector<int32_t> train(n);std::iota(train.rbegin(),train.rend(),0);
    const uint64_t seed=ci%2?123456789:42;
    auto dir=root/std::to_string(ci);fs::create_directories(dir);
    auto dm=make_manager(CacheMode::CPU,seed,dir,train,widths,batch);
    std::cout<<(ci++?",":"")<<"{\"seed\":\""<<seed<<"\",\"batch\":"<<batch<<",\"widths\":";emit_indices(widths);
    std::cout<<",\"train\":";emit_indices(train);std::cout<<",\"epochs\":[";
    for(int epoch=0;epoch<3;++epoch) {
      if(epoch)std::cout<<',';std::cout<<'[';
      int consumed=0,steps=0;
      while(consumed<n) {
        auto& st=dm.next_train_step();
        if(steps++)std::cout<<',';std::cout<<'[';
        for(size_t j=0;j<st.subs.size();++j) {
          if(j)std::cout<<',';
          emit_indices(st.subs[j]->indices);consumed+=(int)st.subs[j]->indices.size();
        }
        std::cout<<']';
      }
      if(consumed!=n)return 3;
      std::cout<<']';
    }
    std::cout<<"]}";
  }
  std::cout<<"],\"sort_cases\":[";sort_cases();std::cout<<"]}\n";
}
