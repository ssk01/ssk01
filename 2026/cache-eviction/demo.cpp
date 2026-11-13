#include "cache.h"
#include <chrono>
#include <cmath>
#include <functional>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

void check(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}

template<class Cache> void exercise(Cache &cache, size_t capacity) {
    std::mt19937 rng(42);
    for (int i = 0; i < 10000; ++i) {
        Key key = rng() % (capacity * 5);
        bool expected = cache.contains(key);
        check(cache.access(key) == expected, "hit must match pre-access membership");
        check(cache.contains(key) && cache.size() <= capacity, "admission/capacity");
        check(cache.stats.hits + cache.stats.misses == uint64_t(i + 1), "request accounting");
        check(cache.stats.misses - cache.stats.evictions == cache.size(), "resident accounting");
    }
}

template<class Cache> void basic(Cache cache) {
    for (Key key = 0; key < 8; ++key) check(!cache.access(key), "first access miss");
    for (int round = 0; round < 50; ++round)
        for (Key key = 0; key < 8; ++key) check(cache.access(key), "fitting working set must hit");
    for (Key key = 100; key < 500; ++key) check(!cache.access(key), "unique scan must miss");
    for (Key key = 0; key < 8; ++key) check(!cache.contains(key), "old heat must eventually expire");
}

void workload_tests();

void tests() {
    LRU lru(3);
    std::vector<bool> expected{false, false, false, true, false, true, false};
    std::vector<Key> keys{1, 2, 3, 1, 4, 1, 2};
    for (size_t i = 0; i < keys.size(); ++i) check(lru.access(keys[i]) == expected[i], "LRU hand trace");
    // Independent vector model checks exact LRU ordering over random evictions.
    LRU actual(13); std::vector<Key> reference; std::mt19937 rng(13);
    for (int i = 0; i < 20000; ++i) {
        Key key = rng() % 91; auto pos = std::find(reference.begin(), reference.end(), key);
        bool hit = pos != reference.end(); check(actual.access(key) == hit, "LRU reference mismatch");
        if (hit) reference.erase(pos);
        else if (reference.size() == 13) reference.erase(reference.begin());
        reference.push_back(key);
    }
    ActiveInactive ai(4);
    for (Key key : {1u, 1u, 2u, 3u, 4u, 5u, 6u}) ai.access(key);
    check(ai.contains(1) && !ai.contains(2), "active should resist a one-pass scan");
    for (Key key = 10; key < 30; ++key) { ai.access(key); ai.access(key); }
    check(!ai.contains(1), "new reused items must displace stale active items");
    ActiveInactive once(4), twice(4);
    for (Key key : {0u, 0u, 1u, 1u}) { once.access(key); twice.access(key); }
    for (Key key = 2; key < 10; ++key) {
        once.access(key); twice.access(key); twice.access(key);
    }
    check(once.contains(0) && once.contains(1), "one-hit noise stays inactive");
    check(!twice.contains(0) && !twice.contains(1), "two-hit noise pollutes active");
    MultiGen fg(8, true), baseline(8);
    std::vector<uint64_t> gen{0, 1, 2, 2, 2, 2, 2, 3};
    std::vector<unsigned> refs{1, 2, 3, 4, 5, 6, 7, 3};
    for (size_t i = 0; i < gen.size(); ++i) {
        fg.access(1); baseline.access(1);
        check(fg.generation(1) == gen[i] && fg.refs(1) == refs[i], "FG promotion trace");
        check(fg.newest() == 3 && baseline.generation(1) == 0, "hits cannot create generations");
    }
    // Pressure must advance generations; even saturated old heat must be reclaimed.
    for (Key key = 2; key < 80; ++key) { fg.access(key); check(fg.valid(), "generation invariant"); }
    check(fg.newest() > 3 && !fg.contains(1), "aging and old heat expiration");
    basic(LRU(8)); basic(MultiGen(8)); basic(MultiGen(8, true));
    // Active/inactive deliberately retains a protected half during pure scans.
    ActiveInactive fitting(8);
    for (Key key = 0; key < 8; ++key) fitting.access(key);
    for (Key key = 0; key < 8; ++key) check(fitting.access(key), "active/inactive fitting set");
    for (size_t cap : {1u, 2u, 3u, 8u, 64u}) {
        LRU a(cap); ActiveInactive b(cap); MultiGen c(cap), d(cap, true);
        exercise(a, cap); exercise(b, cap); exercise(c, cap); exercise(d, cap);
        std::mt19937 random(99);
        for (int i = 0; i < 10000; ++i) {
            Key key = random() % (cap * 7);
            c.access(key); d.access(key);
            check(c.valid() && d.valid(), "ring/list/index invariant");
        }
    }
    workload_tests();
    std::cout << "PASS: LRU oracle, active protection/demotion, FG exact trace, capacity 1/2/3/8/64,\n"
                 "      fitting working set, unique scans, stale heat expiry, pressure aging, ring invariants, workload controls.\n";
}

template<class Cache> void show(const char *name, Cache cache, const std::vector<Key> &keys) {
    std::cout << "\n=== " << name << " (capacity=4) ===\n";
    for (Key key : keys) {
        auto before = cache.stats;
        bool hit = cache.access(key);
        std::cout << "key=" << std::setw(2) << key << (hit ? " HIT  " : " MISS ")
                  << "evict+" << cache.stats.evictions - before.evictions
                  << " age+" << cache.stats.ages - before.ages
                  << " promote+" << cache.stats.promotions - before.promotions
                  << " | " << cache.state() << '\n';
    }
}

struct Request { Key key; bool hot; };
struct Workload {
    std::string name; std::vector<Request> requests;
    uint64_t fingerprint = 14695981039346656037ull;
};

Workload generate(const std::string &name, size_t count, size_t capacity, uint32_t seed) {
    Workload trace{name, {}}; trace.requests.reserve(count);
    std::mt19937 rng(seed);
    size_t universe = capacity * 8;
    std::uniform_int_distribution<Key> uniform(0, Key(universe - 1));
    size_t hot_size = std::max<size_t>(1, capacity / 4);
    std::uniform_int_distribution<Key> hot(0, Key(hot_size - 1));
    std::vector<double> weights(universe);
    double theta = name == "zipf_0.9" ? 0.9 : 1.2;
    for (size_t i = 0; i < universe; ++i) weights[i] = 1.0 / std::pow(double(i + 1), theta);
    std::discrete_distribution<Key> zipf(weights.begin(), weights.end());
    const size_t hot_length = 12 * capacity, scan_length = universe;
    Key burst_key = 0;
    size_t phase_set = std::max<size_t>(1, 3 * capacity / 4);
    std::uniform_int_distribution<Key> phase_hot(0, Key(phase_set - 1));
    for (size_t i = 0; i < count; ++i) {
        Key key; bool is_hot = false;
        if (name == "uniform") key = uniform(rng);
        else if (name == "zipf_0.9" || name == "zipf_1.2") key = zipf(rng);
        else if (name == "scan") key = Key(i % universe);
        else if (name == "hot_scan") {
            size_t pos = i % (hot_length + scan_length);
            is_hot = pos < hot_length;
            key = is_hot ? hot(rng) : Key(universe + pos - hot_length);
        } else if (name == "hot_shift") {
            // Disjoint hot sets rotate every 8C requests; 10% uniform noise.
            is_hot = (rng() % 10) != 0;
            Key base = Key(((i / (8 * capacity)) % 4) * (2 * capacity));
            key = is_hot ? base + hot(rng) : uniform(rng);
        } else if (name == "loop_fit" || name == "loop_over") {
            key = Key(i % (capacity + (name == "loop_over" ? 1 : 0)));
        } else if (name == "burst8" || name == "burst8_shuffled") {
            if (i % 8 == 0) burst_key = uniform(rng);
            key = burst_key;
        } else if (name == "one_hit" || name == "two_hit") {
            // Same 10% durable-hot requests, same 90% cold traffic.
            // Cold objects occur once, or twice consecutively then never again.
            size_t pos = i % 20;
            is_hot = pos < 2;
            size_t repeat = name == "two_hit" ? 2 : 1;
            key = is_hot ? hot(rng) : Key(universe + (i / 20) * (18 / repeat) + (pos - 2) / repeat);
        } else if (name == "phase_fast" || name == "phase_slow") {
            // Two disjoint sets of size 3C/4: their union cannot fit in C.
            size_t period = name == "phase_fast" ? std::max<size_t>(1, capacity / 2) : 16 * capacity;
            key = Key(((i / period) % 2) * phase_set) + phase_hot(rng);
            is_hot = true;
        } else throw std::invalid_argument("unknown workload");
        trace.requests.push_back({key, is_hot});
    }
    if (name == "burst8_shuffled") std::shuffle(trace.requests.begin(), trace.requests.end(), rng);
    for (const auto &r : trace.requests) {
        trace.fingerprint ^= (uint64_t(r.key) << 1) | uint64_t(r.hot);
        trace.fingerprint *= 1099511628211ull;
    }
    return trace;
}

void workload_tests() {
    auto burst = generate("burst8", 4096, 64, 7);
    auto shuffled = generate("burst8_shuffled", 4096, 64, 7);
    std::unordered_map<Key, int> counts;
    for (size_t i = 0; i < burst.requests.size(); ++i) {
        check(burst.requests[i].key == burst.requests[i - i % 8].key, "eight-request burst");
        ++counts[burst.requests[i].key]; --counts[shuffled.requests[i].key];
    }
    for (const auto &pair : counts) check(pair.second == 0, "shuffle must preserve histogram exactly");
    for (const std::string name : {"one_hit", "two_hit"}) {
        auto trace = generate(name, 4000, 64, 7);
        counts.clear(); size_t hot = 0;
        for (auto request : trace.requests) {
            hot += request.hot;
            if (!request.hot) ++counts[request.key];
        }
        check(hot == 400, "one/two hit both have 10% hot traffic");
        for (const auto &pair : counts) check(pair.second == (name == "one_hit" ? 1 : 2), "cold frequency");
    }
    for (const std::string name : {"loop_fit", "loop_over"}) {
        auto trace = generate(name, 4096, 64, 7); LRU cache(64);
        for (size_t i = 0; i < trace.requests.size(); ++i) {
            bool hit = cache.access(trace.requests[i].key);
            if (i >= 128) check(hit == (name == "loop_fit"), "capacity cliff");
        }
    }
    for (const std::string name : {"phase_fast", "phase_slow"}) {
        auto trace = generate(name, 4096, 64, 7);
        size_t period = name == "phase_fast" ? 32 : 1024;
        for (size_t i = 0; i < trace.requests.size(); ++i)
            check(trace.requests[i].key / 48 == (i / period) % 2, "phase sets must be disjoint");
    }
}

template<class Cache>
void measure(const std::string &policy, Cache cache, const Workload &trace,
             size_t warmup, size_t capacity, uint32_t seed) {
    for (size_t i = 0; i < warmup; ++i) cache.access(trace.requests[i].key);
    auto before = cache.stats;
    uint64_t hot_requests = 0, hot_hits = 0;
    auto start = std::chrono::steady_clock::now();
    for (size_t i = warmup; i < trace.requests.size(); ++i) {
        const auto &request = trace.requests[i];
        bool hit = cache.access(request.key);
        if (request.hot) { ++hot_requests; hot_hits += hit; }
    }
    auto stop = std::chrono::steady_clock::now();
    double ns = std::chrono::duration<double, std::nano>(stop - start).count();
    const auto &s = cache.stats; size_t n = trace.requests.size() - warmup;
    std::cout << trace.name << ',' << policy << ',' << seed << ',' << capacity << ',' << warmup << ','
              << n << ',' << s.hits - before.hits << ',' << s.misses - before.misses << ','
              << 100.0 * (s.hits - before.hits) / n << ',' << ns / n << ','
              << hot_requests << ',' << hot_hits << ',' << s.evictions - before.evictions << ','
              << s.ages - before.ages << ',' << s.promotions - before.promotions << ','
              << s.scanned - before.scanned << ',' << trace.fingerprint << '\n';
}

// Untimed mechanism probe: follow resident old/new sets after a phase switch.
template<class Cache>
void phase_probe(const std::string &name, const char *policy, Cache cache) {
    constexpr size_t capacity = 1024, set_size = 768;
    size_t period = name == "phase_fast" ? capacity / 2 : 16 * capacity;
    size_t warmup = 2 * period * std::max<size_t>(2, (50000 + 2 * period - 1) / (2 * period));
    auto trace = generate(name, warmup + 2 * period, capacity, 1);
    for (size_t i = 0; i < warmup; ++i) cache.access(trace.requests[i].key);
    for (size_t phase = 0; phase < 2; ++phase) {
        auto previous = cache.stats;
        for (size_t offset = 0; offset <= period; ++offset) {
            if (offset) cache.access(trace.requests[warmup + phase * period + offset - 1].key);
            if (offset % 256) continue;
            size_t current = 0, old = 0;
            for (Key key = 0; key < 2 * set_size; ++key) {
                if (!cache.contains(key)) continue;
                if (key / set_size == phase) ++current; else ++old;
            }
            auto now = cache.stats;
            std::cout << name << ',' << policy << ',' << phase << ',' << offset << ','
                      << now.hits + now.misses - previous.hits - previous.misses << ','
                      << now.hits - previous.hits << ',' << current << ',' << old << ','
                      << now.ages - previous.ages << ',' << now.promotions - previous.promotions << '\n';
            check(current + old == cache.size(), "phase resident accounting");
            previous = now;
        }
    }
}

size_t number(const char *value, size_t maximum) {
    std::string text(value); size_t used = 0;
    if (text.empty() || text[0] == '-') throw std::invalid_argument("positive integer required");
    auto n = std::stoull(text, &used);
    if (used != text.size() || n == 0 || n > maximum) throw std::invalid_argument("argument out of range");
    return size_t(n);
}

int main(int argc, char **argv) {
    try {
        std::string mode = argc > 1 ? argv[1] : "trace";
        if (mode == "test") tests();
        else if (mode == "trace") {
            std::vector<Key> keys{1, 2, 3, 4, 1, 1, 1, 1, 1, 1, 1, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 1};
            show("LRU", LRU(4), keys);
            show("inactive-active", ActiveInactive(4), keys);
            show("MGLRU-sim", MultiGen(4), keys);
            show("MGLRU-FG-sim", MultiGen(4, true), keys);
        } else if (mode == "diagnose") {
            std::cout << "workload,policy,phase,requests_into_phase,window_requests,window_hits,"
                         "current_resident,previous_resident,ages,promotions\n";
            for (const std::string name : {"phase_fast", "phase_slow"}) {
                phase_probe(name, "lru", LRU(1024));
                phase_probe(name, "inactive_active", ActiveInactive(1024));
                phase_probe(name, "mglru_sim", MultiGen(1024));
                phase_probe(name, "mglru_fg_sim", MultiGen(1024, true));
            }
        } else if (mode == "bench" || mode == "sweep") {
            size_t scale = argc > 2 ? number(argv[2], 1000000) : 1024;
            size_t count = argc > 3 ? number(argv[3], 100000000) : 400000;
            size_t seeds = argc > 4 ? number(argv[4], 100) : 5;
            std::vector<size_t> capacities{scale};
            if (mode == "sweep") capacities = {std::max<size_t>(1, scale / 4),
                std::max<size_t>(1, scale / 2), scale, scale * 2};
            capacities.erase(std::unique(capacities.begin(), capacities.end()), capacities.end());
            size_t warmup = std::max(capacities.back() * 4, count / 8);
            std::cout << "workload,policy,seed,capacity,warmup,requests,hits,misses,hit_pct,ns_per_op,"
                         "hot_requests,hot_hits,evictions,ages,promotions,scanned,trace_fingerprint\n" << std::fixed << std::setprecision(4);
            std::vector<std::string> names{"uniform", "zipf_0.9", "zipf_1.2", "scan", "hot_scan", "hot_shift",
                "loop_fit", "loop_over", "burst8", "burst8_shuffled", "one_hit", "two_hit", "phase_fast", "phase_slow"};
            if (mode == "sweep") names = {"uniform", "zipf_0.9", "one_hit", "two_hit", "phase_slow"};
            for (const auto &name : names) {
                for (uint32_t seed = 1; seed <= seeds; ++seed) {
                    // Same trace object across capacities: only the cache size changes.
                    auto trace = generate(name, warmup + count, scale, seed);
                    for (size_t cap : capacities) {
                    // Rotate execution order across seeds to reduce fixed-order timing bias.
                    std::array<std::function<void()>, 4> run{
                        [&] { measure("lru", LRU(cap), trace, warmup, cap, seed); },
                        [&] { measure("inactive_active", ActiveInactive(cap), trace, warmup, cap, seed); },
                        [&] { measure("mglru_sim", MultiGen(cap), trace, warmup, cap, seed); },
                        [&] { measure("mglru_fg_sim", MultiGen(cap, true), trace, warmup, cap, seed); }
                    };
                    for (size_t i = 0; i < run.size(); ++i) run[(i + seed - 1) % run.size()]();
                    }
                }
            }
        } else {
            std::cerr << "Usage: demo trace | test | diagnose | bench [capacity=1024] [requests=400000] [seeds=5]\n       demo sweep [fixed_trace_scale=1024] [requests=400000] [seeds=5]\n";
            return 2;
        }
    } catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}
