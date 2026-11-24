#include "pooling.h"
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>

using namespace pooling;
using Clock = std::chrono::steady_clock;

std::vector<double> reference(const Table &t, const Bags &b, Combiner combine) {
  std::vector<double> result((b.offsets.size() - 1) * t.dim);
  for (size_t i = 0; i + 1 < b.offsets.size(); ++i) {
    double mass = 0;
    for (size_t j = b.offsets[i]; j < b.offsets[i + 1]; ++j) {
      mass += b.weights[j];
      for (size_t d = 0; d < t.dim; ++d)
        result[i * t.dim + d] +=
            double(b.weights[j]) * t.values[b.ids[j] * t.dim + d];
    }
    if (combine == Combiner::mean && mass > 0)
      for (size_t d = 0; d < t.dim; ++d)
        result[i * t.dim + d] /= mass;
  }
  return result;
}

void verify(const std::vector<float> &out,
            const std::vector<double> &expected) {
  if (out.size() != expected.size())
    throw std::runtime_error("incorrect output shape");
  for (size_t i = 0; i < out.size(); ++i)
    if (!(std::abs(out[i] - expected[i]) <= 2e-5 * (1 + std::abs(expected[i]))))
      throw std::runtime_error("incorrect pooled element");
}

void examples() {
  Table t{2, {1, 3, 4, 6, -2, 8}};
  // [0,1,0] with weights [2,1,1], empty, all-zero mask, and a single ID.
  Bags b{{0, 3, 3, 5, 6}, {0, 1, 0, 2, 1, 2}, {2, 1, 1, 0, 0, 1}};
  validate(t, b);
  std::vector<float> tmp, a, z;
  for (auto c : {Combiner::sum, Combiner::mean}) {
    materialized(t, b, c, tmp, a);
    fused(t, b, c, z);
    verify(a, reference(t, b, c));
    if (z != a)
      throw std::runtime_error("paths differ on edge case");
    verify(z, c == Combiner::sum
                  ? std::vector<double>{7, 15, 0, 0, 0, 0, -2, 8}
                  : std::vector<double>{1.75, 3.75, 0, 0, 0, 0, -2, 8});
  }
}

Bags layout() {
  std::mt19937 gen(25);
  std::uniform_int_distribution<int> length(1, 64);
  std::uniform_real_distribution<float> weight(0.f, 1.f);
  Bags b{{0}, {}, {}};
  for (int i = 0; i < 1024; ++i) {
    int n = i % 23 == 0 ? 0 : length(gen);
    for (int j = 0; j < n; ++j) {
      b.ids.push_back(0);
      b.weights.push_back(j % 11 == 0 ? 0.f : weight(gen));
    }
    b.offsets.push_back(b.ids.size());
  }
  return b;
}

std::vector<Bags> inputs(const Table &table, const Bags &shape, bool hot,
                         int count) {
  std::mt19937 gen(35);
  std::uniform_int_distribution<int> full(
      0, static_cast<int>(table.values.size() / table.dim) - 1);
  std::uniform_int_distribution<int> frequent(0, 1023);
  std::bernoulli_distribution use_frequent(.9);
  std::vector<Bags> batches(count, shape);
  for (auto &batch : batches) {
    for (int &id : batch.ids) {
      int anywhere = full(gen), common = frequent(gen);
      bool use = use_frequent(gen);
      id = hot && use ? common : anywhere;
    }
    validate(table, batch);
  }
  return batches;
}

double median_ms(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return .5 * (v[(v.size() - 1) / 2] + v[v.size() / 2]);
}

void experiment(const Table &table, const Bags &shape, bool hot, int count) {
  auto batches = inputs(table, shape, hot, count);
  std::vector<float> scratch(shape.ids.size() * table.dim);
  std::vector<float> out;
  std::mt19937 gen(25);
  std::vector<int> sequence(count);
  std::iota(sequence.begin(), sequence.end(), 0);
  for (auto c : {Combiner::sum, Combiner::mean}) {
    std::vector<std::vector<double>> wanted;
    std::vector<float> other;
    for (const auto &batch : batches) {
      wanted.push_back(reference(table, batch, c));
      materialized(table, batch, c, scratch, other);
      fused(table, batch, c, out);
      if (other != out)
        throw std::runtime_error("paths differ");
    }
    std::vector<double> times[2];
    for (int lap = 0; lap < 26; ++lap) {
      std::shuffle(sequence.begin(), sequence.end(), gen);
      for (int pass = 0; pass < 2; ++pass) {
        int mode = (lap + pass) % 2;
        for (int i : sequence) {
          auto t = Clock::now();
          if (mode == 0)
            materialized(table, batches[i], c, scratch, out);
          else
            fused(table, batches[i], c, out);
          auto elapsed =
              std::chrono::duration<double, std::milli>(Clock::now() - t)
                  .count();
          if (lap >= 4)
            times[mode].push_back(elapsed);
          verify(out, wanted[i]);
        }
      }
    }
    double a = median_ms(times[0]), z = median_ms(times[1]);
    std::cout << count << " " << (hot ? "hot90" : "uniform") << " "
              << (c == Combiner::sum ? "sum" : "mean") << " "
              << shape.ids.size() << " "
              << scratch.size() * sizeof(float) / 1048576. << " 0 " << a << " "
              << z << " " << a / z << "\n";
  }
}

int main() {
  examples();
  std::mt19937 gen(15);
  std::uniform_real_distribution<float> value(-1.f, 1.f);
  Table t{64, std::vector<float>(262144 * 64)};
  for (auto &v : t.values)
    v = value(gen);
  auto b = layout();
  std::cout << std::fixed << std::setprecision(3)
            << "262144 rows x 64 FP32 values; 1024 variable-length bags\n"
            << "batches ids combiner lookups gathered_MiB fused_scratch_MiB "
               "separate_ms fused_ms speedup\n";
  for (int count : {1, 8}) {
    experiment(t, b, false, count);
    experiment(t, b, true, count);
  }
}
