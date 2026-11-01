// Compiled together with fresh Slang-generated host code, offline only.
#include "generated.cpp"
#include <cstdio>
#include <vector>
int main() {
    uint32_t count;
    if(fread(&count,4,1,stdin)!=1) return 2;
    std::vector<float> input(size_t(count)*132), output(size_t(count)*129);
    if(fread(input.data(),4,input.size(),stdin)!=input.size()) return 3;
    GlobalParams_0 params={};
    params.input_0.data=input.data(); params.input_0.count=input.size();
    params.output_0.data=output.data(); params.output_0.count=output.size();
    ComputeVaryingInput varying={}; varying.endGroupID={count,1,1};
    observe(&varying,nullptr,&params);
    return fwrite(output.data(),4,output.size(),stdout)==output.size()?0:4;
}
