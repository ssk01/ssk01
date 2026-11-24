#include <algorithm>
#include <cmath>
#include <limits>

// One ABI for the interpreter and the two JIT wrappers.
// ids[row] is the positive candidate for that query; columns >= rows.
#define ARGS                                                                   \
  const float *input, float *output, const float *aux, const int *ids,         \
      int rows, int cols, float temperature
extern "C" {
void correction(ARGS) {
  for (int c = 0; c < cols; ++c)
    output[c] = std::log(std::clamp(input[c], 1.e-6f, 1.f));
}
void temperature_scale(ARGS) {
  for (int i = 0; i < rows * cols; ++i)
    output[i] = input[i] / temperature;
}
void subtract_correction(ARGS) {
  for (int r = 0; r < rows; r++)
    for (int c = 0; c < cols; c++)
      output[r * cols + c] = input[r * cols + c] - aux[c];
}
void mask_duplicates(ARGS) {
  for (int r = 0; r < rows; r++)
    for (int c = 0; c < cols; c++) {
      bool duplicate = c != r && ids[c] == ids[r];
      output[r * cols + c] =
          input[r * cols + c] +
          (duplicate ? -std::numeric_limits<float>::max() / 100.f : 0.f);
    }
}
}
