#include <algorithm>
#include <cmath>
#include <limits>

extern "C" float column_logp(float probability) {
    return std::log(std::clamp(probability, 1.e-6f, 1.f));
}
extern "C" float temperature_scale_one(float score, float temperature) {
    return score / temperature;
}
extern "C" float correct_one(float score, float logp) { return score - logp; }
extern "C" float mask_one(float score, int row, int col, int positive_id, int id) {
    bool duplicate = row != col && positive_id == id;
    return score + (duplicate ? -std::numeric_limits<float>::max()/100.f : 0.f);
}
