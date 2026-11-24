#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
using Step = void (*)(const float *, float *, const float *, const int *, int,
                      int, float);
extern "C" {
// Step symbols are resolved by the caller. Each slot is a tensor buffer.
void interpreted(const float *scores, const float *prob, const int *ids,
                 float *out, int rows, int cols, float t, Step *ops,
                 const int *edges) {
  float *logp = (float *)malloc(cols * sizeof(float));
  float *a = (float *)malloc(rows * cols * sizeof(float));
  float *b = (float *)malloc(rows * cols * sizeof(float));
  const float *inputs[] = {scores, prob, logp, a, b};
  float *outputs[] = {logp, a, b, out};
  for (int op = 0; op < 4; op++)
    ops[op](inputs[edges[op * 2]], outputs[edges[op * 2 + 1]], logp, ids, rows,
            cols, t);
  free(b);
  free(a);
  free(logp);
}
void manual(const float *scores, const float *prob, const int *ids, float *out,
            int rows, int cols, float t) {
  float *logp = (float *)malloc(cols * sizeof(float));
  for (int c = 0; c < cols; c++)
    logp[c] = std::log(std::clamp(prob[c], 1.e-6f, 1.f));
  for (int r = 0; r < rows; r++)
    for (int c = 0; c < cols; c++) {
      auto i = r * cols + c;
      float mask = c != r && ids[c] == ids[r]
                       ? -std::numeric_limits<float>::max() / 100.f
                       : 0.f;
      out[i] = scores[i] / t - logp[c] + mask;
    }
  free(logp);
}
}
