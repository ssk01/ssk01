#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

using Plan = std::vector<int>; // 0 = CPU, 1 = GPU
struct Costs {
  std::vector<std::array<double, 2>> op, copy;
  double submit;
  double crossing(size_t edge, int from, int to) const {
    return from == to ? 0.0 : copy.at(edge)[to] + (to ? submit : 0.0);
  }
  double total(const Plan &p) const {
    int last = 0;
    double time = 0;
    for (size_t i = 0; i < p.size(); ++i) {
      time += crossing(i, last, p[i]) + op[i][p[i]];
      last = p[i];
    }
    return time + crossing(p.size(), last, 0);
  }
};

inline Plan choose(const Costs &c) {
  const size_t n = c.op.size();
  std::array<double, 2> prev{0, std::numeric_limits<double>::infinity()};
  std::vector<std::array<int, 2>> parent(n);
  for (size_t i = 0; i < n; ++i) {
    std::array<double, 2> next{};
    for (int device : {0, 1}) {
      double from_cpu = prev[0] + c.crossing(i, 0, device);
      double from_gpu = prev[1] + c.crossing(i, 1, device);
      parent[i][device] = from_gpu < from_cpu;
      next[device] = std::min(from_cpu, from_gpu) + c.op[i][device];
    }
    prev = next;
  }
  int last = prev[1] + c.crossing(n, 1, 0) < prev[0];
  Plan plan(n);
  for (size_t i = n; i > 0; --i) {
    plan[i - 1] = last;
    last = parent[i - 1][last];
  }
  return plan;
}

inline Plan decode(unsigned mask, size_t n) {
  Plan p(n);
  for (size_t i = 0; i < n; ++i)
    p[i] = (mask >> i) & 1u;
  return p;
}
