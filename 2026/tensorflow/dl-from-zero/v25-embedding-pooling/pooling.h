#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace pooling {

struct Table {
  std::size_t dim;
  std::vector<float> values;

  const float *row(int id) const {
    return values.data() + static_cast<std::size_t>(id) * dim;
  }
};

// Bag i occupies [offsets[i], offsets[i+1]); repeated row IDs are meaningful.
struct Bags {
  std::vector<std::size_t> offsets;
  std::vector<int> ids;
  std::vector<float> weights;
};

enum class Combiner { sum, mean };

inline void validate(const Table &table, const Bags &bags) {
  if (table.dim == 0 || table.values.size() % table.dim ||
      bags.offsets.empty() || bags.offsets.front() != 0 ||
      bags.offsets.back() != bags.ids.size() ||
      bags.weights.size() != bags.ids.size() ||
      !std::is_sorted(bags.offsets.begin(), bags.offsets.end()))
    throw std::invalid_argument("invalid table or bag layout");
  for (float w : bags.weights)
    if (!std::isfinite(w) || w < 0)
      throw std::invalid_argument("expected finite nonnegative weight");
  for (int id : bags.ids)
    if (id < 0 ||
        static_cast<std::size_t>(id) >= table.values.size() / table.dim)
      throw std::out_of_range("embedding row ID");
}

// Both paths use exactly the same accumulation order and normalization.
template <class RowAt>
void pool(const Bags &bags, std::size_t dim, Combiner combine, RowAt row_at,
          std::vector<float> &out) {
  out.resize((bags.offsets.size() - 1) * dim);
  std::fill(out.begin(), out.end(), 0.f);
  for (std::size_t i = 0; i + 1 < bags.offsets.size(); ++i) {
    float *dest = out.data() + i * dim;
    float mass = 0.f;
    for (std::size_t j = bags.offsets[i]; j < bags.offsets[i + 1]; ++j) {
      const float *src = row_at(j);
      float weight = bags.weights[j];
      for (std::size_t d = 0; d < dim; ++d)
        dest[d] += weight * src[d];
      if (combine == Combiner::mean)
        mass += weight;
    }
    if (combine == Combiner::mean && mass > 0.f)
      for (std::size_t d = 0; d < dim; ++d)
        dest[d] /= mass;
  }
}

inline void materialized(const Table &table, const Bags &bags, Combiner combine,
                         std::vector<float> &gathered,
                         std::vector<float> &out) {
  gathered.resize(bags.ids.size() * table.dim);
  for (std::size_t j = 0; j < bags.ids.size(); ++j)
    std::copy_n(table.row(bags.ids[j]), table.dim,
                gathered.data() + j * table.dim);
  pool(
      bags, table.dim, combine,
      [&](std::size_t j) { return gathered.data() + j * table.dim; }, out);
}

inline void fused(const Table &table, const Bags &bags, Combiner combine,
                  std::vector<float> &out) {
  pool(
      bags, table.dim, combine,
      [&](std::size_t j) { return table.row(bags.ids[j]); }, out);
}
} // namespace pooling
