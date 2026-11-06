// Reuse the admitted production-stage entry, seed seam and all stage observers.
// Interpose its forwarding call only to read DataManager before/after each step.
#define s00_real_managed s00_rng_managed
#include "../native-production-stage-golden/observer.cpp"
#undef s00_real_managed

decltype(s00_rng_managed) s00_real_managed;
void s00_observe_data_manager(DataManager&, std::ostream&);
static void sampler_snapshot(const char* boundary, int step) {
    if (!engine().dm) throw std::runtime_error("production DataManager absent");
    std::ostringstream state;
    state << "{\"boundary\":" << json_quote(boundary) << ",\"step\":" << step << ",\"state\":";
    s00_observe_data_manager(*engine().dm,state);
    state << "}\n";
    text_file(output/(std::string(boundary)+"-"+std::to_string(step)+"-rng.json"),state.str());
}
std::map<std::string,float> s00_rng_managed(int step,int max_steps,
    std::string primitive,int sh,bool packed,const EngineStepConfig& cfg) {
    sampler_snapshot("before",step);
    auto losses=s00_real_managed(step,max_steps,std::move(primitive),sh,packed,cfg);
    sampler_snapshot("after",step);
    return losses;
}
