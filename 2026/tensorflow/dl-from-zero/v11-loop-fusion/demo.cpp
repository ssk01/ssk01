#include "fusion.h"
#include <chrono>
#include <iomanip>
#include <limits>
#include <random>
using namespace lf11;
using Clock = std::chrono::steady_clock;
double ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
void equal(const Tensor& a, const Tensor& b) {
    require(a.shape == b.shape && a.data.size() == b.data.size(), "output shape mismatch");
    for (size_t i = 0; i < a.data.size(); ++i) {
        float x = a.data[i], y = b.data[i];
        require((std::isnan(x) && std::isnan(y)) || x == y ||
                (std::isfinite(x) && std::isfinite(y) &&
                 std::abs(x - y) <= 2e-6f * (1 + std::abs(x))), "numerical mismatch");
    }
}
template<class F> void rejects(F f) {
    bool failed = false;
    try { f(); } catch (const std::runtime_error&) { failed = true; }
    require(failed, "expected rejection");
}
Tensor random_tensor(int n, int seed) {
    Tensor t(std::vector<int>{n});
    std::mt19937 random(seed);
    std::uniform_real_distribution<float> distribution(-2, 2);
    for (float& v : t.data) v = distribution(random);
    return t;
}
struct Example {
    Graph graph;
    Node *a, *b, *scale, *residual, *middle, *out;
    Example(int n, bool swiglu) {
        a = graph.placeholder("a", {n});
        b = graph.placeholder("b", {n});
        scale = graph.constant("scale", Tensor(0.7f));
        residual = graph.placeholder("residual", {n});
        if (swiglu) {
            middle = graph.mul(a, graph.sigmoid(a));
            out = graph.mul(middle, b);
        } else {
            middle = graph.mul(graph.add(a, b), scale);
            out = graph.add(graph.square(middle), residual);
        }
    }
    Feeds feeds(int n) {
        return {{a, random_tensor(n, 1)}, {b, random_tensor(n, 2)},
                {residual, random_tensor(n, 3)}};
    }
};
void tests() {
    for (int n : {0, 1, 7, 257, 65536}) for (bool swiglu : {false, true}) {
        Example e(n, swiglu);
        FusionSession plain(e.graph, {e.out}, false), fused(e.graph, {e.out}, true);
        auto feeds = e.feeds(n);
        Stats p, f;
        equal(plain.run(feeds, &p)[0], fused.run(feeds, &f)[0]);
        require(p.dispatches == (swiglu ? 3u : 4u) && f.dispatches == 1,
                "region was not fused");
        require(f.allocated_elements == size_t(n), "intermediates allocated");
        if (n) feeds.at(e.a).data[0] += 1;
        equal(plain.run(feeds)[0], fused.run(feeds)[0]); // code cache isn't a value cache
        require(fused.compiled_kernels() == 1, "kernel cache mismatch");
        rejects([&] { fused.run({}); });
        feeds[e.a] = Tensor(std::vector<int>{n + 1});
        rejects([&] { fused.run(feeds); });
    }
    {
        Example e(31, false);
        auto sum = e.graph.reduce_sum(e.out);
        auto loss = e.graph.mean(e.out);
        FusionSession plain(e.graph, {e.middle, sum, loss}, false);
        FusionSession fused(e.graph, {e.middle, sum, loss}, true);
        auto p = plain.run(e.feeds(31)), f = fused.run(e.feeds(31));
        for (size_t i = 0; i < p.size(); ++i) equal(p[i], f[i]);
        require(fused.steps().size() == 4, "fetch/reduction boundaries broken");
    }
    {
        Graph g;
        auto x = g.placeholder("x", {17});
        auto shared = g.square(x);
        auto a = g.add(shared, x);
        auto b = g.sub(shared, x);
        auto out = g.mul(a, b);
        FusionSession plain(g, {out}, false), fused(g, {out}, true);
        Feeds feeds{{x, random_tensor(17, 1)}};
        equal(plain.run(feeds)[0], fused.run(feeds)[0]);
        require(fused.steps().size() == 2, "shared producer must materialize once");
    }
    {
        Graph g;
        auto x = g.placeholder("x", {});
        auto c = g.constant("c", Tensor(2.0f));
        auto out = g.square(g.sub(c, x));
        FusionSession plain(g, {out}, false), fused(g, {out}, true);
        Feeds feeds{{x, Tensor(3.0f)}};
        equal(plain.run(feeds)[0], fused.run(feeds)[0]);
    }
    {
        Graph g;
        auto x = g.placeholder("x", {13});
        auto y = g.placeholder("y", {13});
        auto a = g.square(g.add(x, y));
        auto b = g.square(g.add(y, x));
        FusionSession plain(g, {a, b}, false), fused(g, {a, b}, true);
        Feeds feeds{{x, random_tensor(13, 5)}, {y, random_tensor(13, 6)}};
        auto p = plain.run(feeds), f = fused.run(feeds);
        equal(p[0], f[0]); equal(p[1], f[1]);
        require(fused.steps().size() == 2 && fused.compiled_kernels() == 1,
                "identical regions should share native code");
    }
    {
        Example e(7, true);
        auto feeds = e.feeds(7);
        feeds.at(e.a).data = {-1000, 1000, -0.0f, 0.0f,
            std::numeric_limits<float>::infinity(),
            -std::numeric_limits<float>::infinity(),
            std::numeric_limits<float>::quiet_NaN()};
        FusionSession plain(e.graph, {e.out}, false), fused(e.graph, {e.out}, true);
        equal(plain.run(feeds)[0], fused.run(feeds)[0]);
    }
    {
        Graph g;
        auto x = g.placeholder("x", {2, 3});
        auto y = g.placeholder("y", {6});
        auto bad = g.add(x, y);
        rejects([&] { FusionSession s(g, {bad}, true); });
        auto unsupported = g.log(x);
        rejects([&] { FusionSession s(g, {unsupported}, true); });
        g.on(x, Device::GPU);
        rejects([&] { FusionSession s(g, {x}, true); });
    }
    std::cout << "PASS: sizes, empty, scalar broadcast, changed feeds, missing/bad feeds,\n"
                 "      multi-fetch, reduction boundaries, fan-out, scalar-only,\n"
                 "      native-code reuse, NaN/Inf, incompatible shapes, unsupported op/device.\n";
}
double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}
void bench(const std::filesystem::path& artifacts) {
    std::filesystem::create_directories(artifacts);
    std::ofstream csv(artifacts / "results.csv");
    csv << "case,elements,prepare_ms,plain_median_ms,fused_median_ms,speedup,"
           "plain_dispatches,fused_dispatches,plain_output_bytes,fused_output_bytes\n";
    std::cout << "Single-thread CPU; end-to-end run includes allocation and fetch copy.\n";
    for (bool swiglu : {false, true}) for (int n : {4096, 262144, 4194304}) {
        Example e(n, swiglu);
        auto feeds = e.feeds(n);
        FusionSession plain(e.graph, {e.out}, false);
        auto start = Clock::now();
        FusionSession fused(e.graph, {e.out}, true);
        double prepare = ms(start);
        Stats p, f;
        equal(plain.run(feeds, &p)[0], fused.run(feeds, &f)[0]);
        for (int i = 0; i < 5; ++i) { plain.run(feeds); fused.run(feeds); }
        std::vector<double> pt, ft;
        double checksum = 0;
        auto measure = [&](const FusionSession& session, std::vector<double>& times) {
            auto begin = Clock::now();
            auto result = session.run(feeds);
            times.push_back(ms(begin));
            checksum += result[0].data[n / 2];
        };
        // Alternate order to reduce systematic thermal/cache-order bias.
        for (int i = 0; i < 21; ++i) {
            if (i % 2) { measure(fused, ft); measure(plain, pt); }
            else { measure(plain, pt); measure(fused, ft); }
        }
        auto name = swiglu ? "swiglu" : "affine_square_residual";
        double pm = median(pt), fm = median(ft);
        csv << std::setprecision(9) << name << ',' << n << ',' << prepare << ','
            << pm << ',' << fm << ',' << pm / fm << ',' << p.dispatches << ','
            << f.dispatches << ',' << p.allocated_elements * sizeof(float) << ','
            << f.allocated_elements * sizeof(float) << '\n';
        std::cout << name << " n=" << n << " prepare=" << prepare << " ms"
                  << " plain=" << pm << " fused=" << fm << " ms speedup="
                  << pm / fm << "x dispatch=" << p.dispatches << "->" << f.dispatches
                  << " checksum=" << checksum << '\n';
        std::ofstream source(artifacts / (std::string(name) + ".generated.cpp"));
        source << fused.steps().back().kernel->source;
    }
    require(bool(csv), "cannot write results");
}
int main(int argc, char** argv) {
    try {
        if (argc > 1 && std::string(argv[1]) == "test") tests();
        else if (argc > 1 && std::string(argv[1]) == "bench")
            bench(argc > 2 ? argv[2] : "artifacts");
        else { std::cerr << "usage: fusion_demo test | bench [artifact-directory]\n"; return 2; }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
