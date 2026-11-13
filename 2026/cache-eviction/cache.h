#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <list>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>

using Key = uint32_t;
struct Stats {
    uint64_t hits = 0, misses = 0, evictions = 0;
    uint64_t promotions = 0, ages = 0, scanned = 0;
};

// 1. Exact LRU: list front is MRU, back is the eviction candidate.
class LRU {
    size_t capacity;
    std::list<Key> order;
    std::unordered_map<Key, std::list<Key>::iterator> entries;
public:
    Stats stats;
    LRU(const LRU &) = delete;
    explicit LRU(size_t n) : capacity(n) {
        if (!n) throw std::invalid_argument("capacity must be positive");
        entries.reserve(n + 1);
    }
    bool access(Key key) {
        auto it = entries.find(key);
        if (it != entries.end()) {
            ++stats.hits;
            order.splice(order.begin(), order, it->second);
            return true;
        }
        ++stats.misses;
        if (entries.size() == capacity) {
            entries.erase(order.back()); order.pop_back(); ++stats.evictions;
        }
        order.push_front(key); entries.emplace(key, order.begin());
        return false;
    }
    size_t size() const { return entries.size(); }
    bool contains(Key key) const { return entries.count(key); }
    std::string state() const {
        std::ostringstream out; out << "MRU [";
        for (auto key : order) out << key << ' ';
        return out.str() + "] LRU";
    }
};

// 2. Two lists: new items enter inactive; reuse earns active protection.
// Active is capped at half capacity. Its LRU is demoted when it overflows.
class ActiveInactive {
    struct Entry { bool active; std::list<Key>::iterator pos; };
    size_t capacity, active_limit;
    std::list<Key> inactive, active;
    std::unordered_map<Key, Entry> entries;
public:
    Stats stats;
    ActiveInactive(const ActiveInactive &) = delete;
    explicit ActiveInactive(size_t n) : capacity(n), active_limit(n / 2) {
        if (!n) throw std::invalid_argument("capacity must be positive");
        entries.reserve(n + 1);
    }
    bool access(Key key) {
        auto it = entries.find(key);
        if (it != entries.end()) {
            ++stats.hits;
            auto &e = it->second;
            if (e.active) active.splice(active.begin(), active, e.pos);
            else {
                active.splice(active.begin(), inactive, e.pos);
                e.active = true; ++stats.promotions;
            }
            if (active.size() > active_limit) {
                auto &old = entries.at(active.back());
                inactive.splice(inactive.begin(), active, old.pos);
                old.active = false;
            }
            return true;
        }
        ++stats.misses;
        if (entries.size() == capacity) {
            entries.erase(inactive.back()); inactive.pop_back(); ++stats.evictions;
        }
        inactive.push_front(key); entries.emplace(key, Entry{false, inactive.begin()});
        return false;
    }
    size_t size() const { return entries.size(); }
    bool contains(Key key) const { return entries.count(key); }
    std::string state() const {
        std::ostringstream out; out << "inactive(MRU->LRU) [";
        for (auto key : inactive) out << key << ' ';
        out << "] active(MRU->LRU) [";
        for (auto key : active) out << key << ' ';
        return out.str() + "]";
    }
};

// 3/4. Buffered-file-cache teaching model, NOT a Linux port.
// Four generation lists; admission to oldest, capped reference count.
// Fixed tier threshold replaces refault/PID feedback in BOTH variants.
// FG changes only access-time promotion. See README for kernel differences.
class MultiGen {
    struct Entry { uint64_t gen; unsigned refs; std::list<Key>::iterator pos; };
    size_t capacity, age_interval, evictions_since_age = 0;
    bool fg;
    uint64_t min_seq = 0, max_seq = 3;
    std::array<std::list<Key>, 4> generations;
    std::unordered_map<Key, Entry> entries;

    void move(Entry &e, uint64_t gen, unsigned refs) {
        if (e.gen != gen) {
            auto &dst = generations[gen % 4];
            dst.splice(dst.end(), generations[e.gen % 4], e.pos);
            e.gen = gen; ++stats.promotions;
        }
        e.refs = refs;
    }
    void skip_empty() {
        // Keep at least two generations, even when both are empty.
        while (min_seq + 2 <= max_seq && generations[min_seq % 4].empty()) ++min_seq;
    }
    void age() {
        // Reusing a full ring slot must NOT discard resident entries.
        // Merge remaining oldest items into its successor before reusing it.
        if (max_seq - min_seq == 3) {
            auto &old = generations[min_seq % 4];
            auto &next = generations[(min_seq + 1) % 4];
            for (Key key : old) entries.at(key).gen = min_seq + 1;
            next.splice(next.begin(), old);
            ++min_seq;
        }
        ++max_seq; ++stats.ages; evictions_since_age = 0;
    }
    void evict() {
        // Pressure-based cadence is intentionally simpler than kernel priorities.
        if (evictions_since_age >= age_interval) age();
        for (;;) {
            skip_empty();
            if (max_seq - min_seq + 1 == 2) age();
            auto &old = generations[min_seq % 4];
            if (old.empty()) continue;
            Key key = old.front(); auto &e = entries.at(key);
            ++stats.scanned;
            // tiers: refs 0/1 -> 0; 2 -> 1; 3/4 -> 2; 5..7 -> 3.
            // Fixed tier_idx=1: protect tiers 2/3, consume their old credit.
            if (e.refs >= 3) { move(e, e.gen + 1, 2); continue; }
            old.pop_front(); entries.erase(key);
            ++stats.evictions; ++evictions_since_age; skip_empty(); return;
        }
    }
public:
    Stats stats;
    MultiGen(const MultiGen &) = delete;
    explicit MultiGen(size_t n, bool frequency_guided = false)
        : capacity(n), age_interval(std::max<size_t>(1, n / 2)), fg(frequency_guided) {
        if (!n) throw std::invalid_argument("capacity must be positive");
        entries.reserve(n + 1);
    }
    bool access(Key key) {
        auto it = entries.find(key);
        if (it != entries.end()) {
            ++stats.hits; auto &e = it->second;
            unsigned refs = e.refs + 1;
            if (fg && e.gen != max_seq &&
                (refs > 7 || (e.gen < min_seq + 2 && refs >= 2)))
                move(e, e.gen + 1, std::min(refs, 3u));
            else e.refs = std::min(refs, 7u);
            return true;
        }
        ++stats.misses;
        if (entries.size() == capacity) evict();
        // First demand access contributes one ref; no refault restoration.
        auto &list = generations[min_seq % 4];
        list.push_back(key);
        entries.emplace(key, Entry{min_seq, 1, std::prev(list.end())});
        return false;
    }
    size_t size() const { return entries.size(); }
    bool contains(Key key) const { return entries.count(key); }
    uint64_t newest() const { return max_seq; }
    uint64_t generation(Key key) const { return entries.at(key).gen; }
    unsigned refs(Key key) const { return entries.at(key).refs; }
    // Used by tests, never on the timed benchmark path.
    bool valid() const {
        size_t count = 0;
        if (size() > capacity || max_seq < min_seq + 1 || max_seq > min_seq + 3) return false;
        for (uint64_t gen = min_seq; gen <= max_seq; ++gen)
            for (auto it = generations[gen % 4].begin(); it != generations[gen % 4].end(); ++it) {
                auto entry = entries.find(*it);
                if (entry == entries.end() || entry->second.gen != gen ||
                    entry->second.pos != it || entry->second.refs > 7) return false;
                ++count;
            }
        return count == size();
    }
    std::string state() const {
        std::ostringstream out; out << "min=" << min_seq << " max=" << max_seq;
        for (uint64_t gen = min_seq; gen <= max_seq; ++gen) {
            out << " G" << gen << "[";
            for (Key key : generations[gen % 4]) out << key << ':' << entries.at(key).refs << ' ';
            out << ']';
        }
        return out.str();
    }
};
