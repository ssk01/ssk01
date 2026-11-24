#include <cmath>
#include <cstddef>
extern "C" void fused(const float* const* in, float* out, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    const float a0 = in[0][i];
    const float a1 = in[1][i];
    const float v0 = 1.0f / (1.0f + std::exp(-a0));
    const float v1 = a0 * v0;
    const float v2 = v1 * a1;
    out[i] = v2;
  }
}
