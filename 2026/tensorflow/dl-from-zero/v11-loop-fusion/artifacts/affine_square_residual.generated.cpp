#include <cmath>
#include <cstddef>
extern "C" void fused(const float* const* in, float* out, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    const float a0 = in[0][i];
    const float a1 = in[1][i];
    const float a2 = in[2][0];
    const float a3 = in[3][i];
    const float v0 = a0 + a1;
    const float v1 = v0 * a2;
    const float v2 = v1 * v1;
    const float v3 = v2 + a3;
    out[i] = v3;
  }
}
