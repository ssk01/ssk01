#include "../v9-op-registry/graph/graph.h"
#include "planner.h"
#include <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <chrono>
#include <iomanip>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
using namespace std;
using Clock = chrono::steady_clock;

template <class F> double time_us(F fn) {
  auto start = Clock::now();
  fn();
  return chrono::duration<double, micro>(Clock::now() - start).count();
}
double median(vector<double> v) {
  sort(v.begin(), v.end());
  return v[v.size() / 2];
}
template <class F> double sample(F fn) {
  vector<double> times;
  for (int i = 0; i < 13; i++) {
    @autoreleasepool {
      auto t = time_us(fn);
      if (i >= 2)
        times.push_back(t);
    }
  }
  return median(times);
}
string name(Plan p) {
  string s;
  for (bool gpu : p)
    s += gpu ? 'G' : 'C';
  return s;
}
struct Slot {
  vector<float> host;
  id<MTLBuffer> buffer;
  Slot(id<MTLDevice> d, size_t n)
      : host(n), buffer([d newBufferWithLength:n * sizeof(float)
                                       options:MTLResourceStorageModeShared]) {
    if (!buffer)
      throw runtime_error("buffer allocation failed");
  }
  void copy(bool to_gpu) {
    if (to_gpu)
      memcpy(buffer.contents, host.data(), host.size() * sizeof(float));
    else
      memcpy(host.data(), buffer.contents, host.size() * sizeof(float));
  }
};
void wait_for(id<MTLCommandBuffer> cb) {
  [cb commit];
  [cb waitUntilCompleted];
  if (cb.status != MTLCommandBufferStatusCompleted)
    throw runtime_error("GPU command failed");
}
struct Bench {
  int n;
  id<MTLDevice> dev;
  id<MTLCommandQueue> queue;
  id<MTLComputePipelineState> add, reduce;
  MPSMatrixMultiplication *gemm;
  std::vector<MPSMatrix *> matrices;
  MPSMatrix *rhs;
  vector<Slot> slots;
  Slot weights;
  lf::Graph graph;
  vector<lf::Node *> chain;
  Bench(int size, int length, id<MTLDevice> d)
      : n(size), dev(d), queue([d newCommandQueue]), weights(d, n * n) {
    auto x = graph.placeholder("x", {n, n});
    auto w = graph.placeholder("weights", {n, n});
    auto bias = graph.constant("bias", lf::Tensor(.125f));
    for (int i = 0; i < length - 1; ++i) {
      x = i % 3 == 1 ? graph.on(graph.matmul2d(x, w), lf::Device::AUTO)
                     : graph.add(x, bias);
      chain.push_back(x);
    }
    chain.push_back(graph.reduce_sum(x));
    for (int i = 0; i <= length; ++i)
      slots.emplace_back(d, i == length ? 1 : n * n);
    mt19937 rng(321);
    uniform_real_distribution<float> random(-.4, .6);
    for (auto &v : slots[0].host)
      v = random(rng);
    for (auto &v : weights.host)
      v = (1.f + random(rng)) / (1.1f * n);
    weights.copy(true); // immutable parameter, resident on both devices
    NSString *src = [NSString stringWithUTF8String:R"metal(
#include <metal_stdlib>
using namespace metal;

kernel void bias(device const float* x [[buffer(0)]],
                 device float* y [[buffer(1)]],
                 constant float& value [[buffer(2)]],
                 uint i [[thread_position_in_grid]]) {
  y[i] = x[i] + value;
}

kernel void sumall(device const float* x [[buffer(0)]],
                   device float* y [[buffer(1)]],
                   constant uint& count [[buffer(2)]],
                   uint lane [[thread_index_in_threadgroup]]) {
  threadgroup float partial[256];
  float sum = 0;
  for (uint i = lane; i < count; i += 256)
    sum += x[i];
  partial[lane] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint stride = 128; stride > 0; stride /= 2) {
    if (lane < stride)
      partial[lane] += partial[lane + stride];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (lane == 0)
    y[0] = partial[0];
}
)metal"];
    NSError *err = nil;
    id<MTLLibrary> lib = [d newLibraryWithSource:src options:nil error:&err];
    if (!lib)
      throw runtime_error(err.localizedDescription.UTF8String);
    add =
        [d newComputePipelineStateWithFunction:[lib newFunctionWithName:@"bias"]
                                         error:&err];
    reduce = [d
        newComputePipelineStateWithFunction:[lib newFunctionWithName:@"sumall"]
                                      error:&err];
    if (!queue || !add || !reduce || reduce.maxTotalThreadsPerThreadgroup < 256)
      throw runtime_error("unsupported compute device");
    auto desc =
        [MPSMatrixDescriptor matrixDescriptorWithRows:n
                                              columns:n
                                             rowBytes:n * sizeof(float)
                                             dataType:MPSDataTypeFloat32];
    for (size_t i = 0; i < chain.size(); ++i)
      matrices.push_back([[MPSMatrix alloc] initWithBuffer:slots[i].buffer
                                                descriptor:desc]);
    rhs = [[MPSMatrix alloc] initWithBuffer:weights.buffer descriptor:desc];
    gemm = [[MPSMatrixMultiplication alloc] initWithDevice:d
                                                resultRows:n
                                             resultColumns:n
                                           interiorColumns:n];
  }
  void cpu(int k) {
    auto x = slots[k].host.data(), y = slots[k + 1].host.data();
    switch (chain[k]->type) {
    case lf::ADD: {
      float bias = chain[k]->inputs[1]->init.data[0];
      vDSP_vsadd(x, 1, &bias, y, 1, n * n);
      break;
    }
    case lf::MATMUL2D:
      cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1, x, n,
                  weights.host.data(), n, 0, y, n);
      break;
    case lf::REDUCE_SUM:
      vDSP_sve(x, 1, y, n * n);
      break;
    default:
      throw runtime_error("unknown CPU op");
    }
  }
  void encode(int k, id<MTLCommandBuffer> cb) {
    if (chain[k]->type == lf::MATMUL2D) {
      [gemm encodeToCommandBuffer:cb
                       leftMatrix:matrices[k]
                      rightMatrix:rhs
                     resultMatrix:matrices[k + 1]];
      return;
    }
    bool is_add = chain[k]->type == lf::ADD;
    auto enc = [cb computeCommandEncoder];
    auto pipeline = is_add ? add : reduce;
    [enc setComputePipelineState:pipeline];
    [enc setBuffer:slots[k].buffer offset:0 atIndex:0];
    [enc setBuffer:slots[k + 1].buffer offset:0 atIndex:1];
    uint count = n * n;
    if (is_add) {
      float value = chain[k]->inputs[1]->init.data[0];
      [enc setBytes:&value length:sizeof(value) atIndex:2];
    } else
      [enc setBytes:&count length:sizeof(count) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(is_add ? count : 256, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
  }
  float execute(const Plan &plan) {
    id<MTLCommandBuffer> pending = nil;
    for (int k = 0; k < chain.size(); ++k) {
      if (plan[k]) {
        if (!pending) {
          slots[k].copy(true);
          pending = [queue commandBuffer];
        }
        encode(k, pending);
      } else {
        if (pending) {
          wait_for(pending);
          slots[k].copy(false);
          pending = nil;
        }
        cpu(k);
      }
    }
    if (pending) {
      wait_for(pending);
      slots.back().copy(false);
    }
    return slots.back().host[0];
  }
};

Costs calibrate(Bench &b) {
  Costs c;
  int n = b.chain.size();
  c.op.resize(n);
  c.copy.resize(n + 1);
  c.submit = sample([&] { wait_for([b.queue commandBuffer]); });
  for (auto &s : b.slots)
    s.copy(true);
  for (int k = 0; k < n; ++k) {
    c.op[k][0] = sample([&] { b.cpu(k); });
    double bulk = sample([&] {
      auto cb = [b.queue commandBuffer];
      for (int j = 0; j < 8; ++j)
        b.encode(k, cb);
      wait_for(cb);
    });
    c.op[k][1] = max(0., bulk - c.submit) / 8;
  }
  for (int k = 0; k <= n; ++k)
    for (int gpu : {0, 1})
      c.copy[k][gpu] = sample([&] { b.slots[k].copy(gpu); });
  return c;
}

void experiment(int length, int size, id<MTLDevice> device) {
  Bench b(size, length, device);
  Plan cpu(length, 0), gpu(length, 1);
  float reference = b.execute(cpu);
  auto costs = calibrate(b);
  Plan chosen;
  double planning = sample([&] { chosen = choose(costs); });
  unsigned count = 1u << length;
  set<Plan> candidates{cpu, gpu, chosen};
  double minimum = numeric_limits<double>::infinity();
  double brute_us = time_us([&] {
    for (unsigned mask = 0; mask < count; ++mask) {
      Plan p = decode(mask, length);
      minimum = min(minimum, costs.total(p));
      if (length <= 8)
        candidates.insert(p);
    }
  });
  if (abs(minimum - costs.total(chosen)) > 1.e-6)
    throw runtime_error("DP disagrees with exhaustive model search");
  // For the long chain, also benchmark one-flip neighbours and a MatMul-only
  // policy.
  Plan gemms(length, 0);
  for (int k = 0; k < length; ++k) {
    gemms[k] = b.chain[k]->type == lf::MATMUL2D;
    auto neighbour = chosen;
    neighbour[k] = 1 - neighbour[k];
    candidates.insert(neighbour);
  }
  candidates.insert(gemms);
  vector<Plan> order(candidates.begin(), candidates.end());
  map<Plan, vector<double>> times;
  mt19937 rng(20);
  for (int round = 0; round < 11; ++round) {
    shuffle(order.begin(), order.end(), rng);
    for (const auto &p : order) {
      @autoreleasepool {
        float result;
        double t = time_us([&] { result = b.execute(p); });
        if (!isfinite(result) ||
            abs(result - reference) > 1.e-4f * max(1.f, abs(reference)))
          throw runtime_error("output differs from CPU");
        if (round >= 2)
          times[p].push_back(t);
      }
    }
  }
  map<Plan, double> medians;
  for (auto &[p, samples] : times)
    medians[p] = median(samples);
  auto best = min_element(
      medians.begin(), medians.end(),
      [](const auto &a, const auto &b) { return a.second < b.second; });
  cout << "nodes " << length << " matrix " << size << " modeled " << count
       << " measured " << order.size() << "\n"
       << "dp_us " << planning << " exhaustive_search_us " << brute_us
       << " predicted_min_us " << minimum << "\n"
       << "selected " << name(chosen) << " us " << medians.at(chosen)
       << " fastest_measured " << name(best->first) << " us " << best->second
       << " gap_percent " << 100 * (medians.at(chosen) / best->second - 1)
       << "\n"
       << "all_cpu_us " << medians.at(cpu) << " all_gpu_us " << medians.at(gpu)
       << "\n"
       << "plan predicted_us measured_median_us\n";
  for (const auto &[p, observed] : medians)
    cout << name(p) << " " << costs.total(p) << " " << observed << "\n";
}

int main() {
  @autoreleasepool {
    auto device = MTLCreateSystemDefaultDevice();
    if (!device) {
      cerr << "Metal device required\n";
      return 1;
    }
    cout << fixed << setprecision(3) << "GPU " << device.name.UTF8String
         << "\n";
    experiment(8, 384, device);
    experiment(20, 1024, device);
  }
}
