#include "../v9-op-registry/graph/graph.h"
#include <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <array>
#include <chrono>
#include <iomanip>
#include <random>
#include <stdexcept>
using namespace std;
using Clock = chrono::steady_clock;
using Plan = array<bool, 3>; // false: CPU, true: GPU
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
  MPSMatrix *lhs, *rhs, *dst;
  vector<Slot> slots;
  Slot weights;
  lf::Graph graph;
  vector<lf::Node *> chain;
  Bench(int size, id<MTLDevice> d)
      : n(size), dev(d), queue([d newCommandQueue]), weights(d, n * n) {
    auto x = graph.placeholder("x", {n, n});
    auto a = graph.add(x, graph.constant("bias", lf::Tensor(.125f)));
    auto b = graph.matmul2d(a, graph.placeholder("weights", {n, n}));
    graph.on(b, lf::Device::AUTO); // either backend implements this product
    chain = {a, b, graph.reduce_sum(b)};
    for (int len : {n * n, n * n, n * n, 1})
      slots.emplace_back(d, len);
    mt19937 rng(321);
    uniform_real_distribution<float> random(-.4, .6);
    for (auto &v : slots[0].host)
      v = random(rng);
    for (auto &v : weights.host)
      v = random(rng);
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
    lhs = [[MPSMatrix alloc] initWithBuffer:slots[1].buffer descriptor:desc];
    rhs = [[MPSMatrix alloc] initWithBuffer:weights.buffer descriptor:desc];
    dst = [[MPSMatrix alloc] initWithBuffer:slots[2].buffer descriptor:desc];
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
                       leftMatrix:lhs
                      rightMatrix:rhs
                     resultMatrix:dst];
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
  float execute(Plan plan) {
    id<MTLCommandBuffer> pending = nil;
    for (int k = 0; k < 3; ++k) {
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
      slots[3].copy(false);
    }
    return slots[3].host[0];
  }
};
void experiment(int n, id<MTLDevice> d) {
  Bench b(n, d);
  auto reference = b.execute({false, false, false});
  for (auto &slot : b.slots)
    slot.copy(true);
  double submit = sample([&] { wait_for([b.queue commandBuffer]); });
  double cost[3][2], copy[4][2];
  for (int k = 0; k < 3; k++) {
    cost[k][0] = sample([&] { b.cpu(k); });
    // Batch repetitions to amortize a single host wait, including encoding.
    cost[k][1] = sample([&] {
      auto cb = [b.queue commandBuffer];
      for (int j = 0; j < 8; j++)
        b.encode(k, cb);
      wait_for(cb);
    });
    cost[k][1] = max(0., cost[k][1] - submit) / 8;
  }
  for (int k = 0; k < 4; k++)
    for (int gpu = 0; gpu < 2; gpu++)
      copy[k][gpu] = sample([&] { b.slots[k].copy(gpu); });
  array<Plan, 8> plans;
  array<double, 8> predicted;
  for (int i = 0; i < 8; i++) {
    auto p = plans[i] = {bool(i & 4), bool(i & 2), bool(i & 1)};
    double t = 0;
    bool previous = false;
    for (int k = 0; k < 3; k++) {
      t += cost[k][p[k]];
      if (p[k] != previous)
        t += copy[k][p[k]] + (p[k] ? submit : 0);
      previous = p[k];
    }
    predicted[i] = t + (previous ? copy[3][0] : 0);
  }
  auto pick =
      min_element(predicted.begin(), predicted.end()) - predicted.begin();
  cout << "n=" << n << " predicted_choice=" << name(plans[pick])
       << " submit_us=" << submit << "\n";
  vector<int> order = {0, 1, 2, 3, 4, 5, 6, 7};
  mt19937 rng(123);
  array<vector<double>, 8> samples;
  for (int round = 0; round < 25; round++) {
    shuffle(order.begin(), order.end(), rng);
    for (int i : order) {
      @autoreleasepool {
        float answer;
        double duration = time_us([&] { answer = b.execute(plans[i]); });
        if (!isfinite(answer) ||
            abs(answer - reference) > 1e-4f * max(1.f, abs(reference)))
          throw runtime_error("incorrect output");
        if (round >= 4)
          samples[i].push_back(duration);
      }
    }
  }
  array<double, 8> measured;
  cout << "plan predicted_us observed_us\n";
  for (int i = 0; i < 8; i++) {
    measured[i] = median(samples[i]);
    cout << name(plans[i]) << " " << predicted[i] << " " << measured[i] << "\n";
  }
  int best = min_element(measured.begin(), measured.end()) - measured.begin();
  cout << "fastest=" << name(plans[best])
       << " gap_us=" << measured[pick] - measured[best]
       << " gap_percent=" << (measured[pick] / measured[best] - 1) * 100
       << "\n";
}
int main() {
  @autoreleasepool {
    auto d = MTLCreateSystemDefaultDevice();
    if (!d) {
      fprintf(stderr, "Metal device unavailable\n");
      return 1;
    }
    cout << fixed << setprecision(3) << "GPU " << d.name.UTF8String << "\n";
    for (int n : {64, 256, 512, 1024})
      experiment(n, d);
  }
}
