
#include <cstdlib>
extern "C" float column_logp(float);
extern "C" float temperature_scale_one(float,float);
extern "C" float correct_one(float,float);
extern "C" float mask_one(float,int,int,int,int);
extern "C" void program(const float* scores, const float* probabilities,
                        const int* ids, float* output, int rows, int cols,
                        float temperature) {
    auto* logp = static_cast<float*>(std::malloc(sizeof(float)*cols));
    for (int col=0; col<cols; ++col)
        logp[col] = column_logp(probabilities[col]);
    for (int row=0; row<rows; ++row)
        for (int col=0; col<cols; ++col) {
            int i = row*cols+col;
            float value = scores[i];
            value = temperature_scale_one(value, temperature);
            value = correct_one(value, logp[col]);
            value = mask_one(value, row, col, ids[row], ids[col]);
            output[i] = value;
        }
    std::free(logp);
}
