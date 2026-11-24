#pragma once
// v11: Graph -> fusion regions -> scalar SSA -> native CPU loop.
// Reuse the teaching framework's graph/tensor, without mutating historical graphs.
#include "../v9-op-registry/graph/graph.h"
#include <dlfcn.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
#include <cerrno>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
extern char **environ;

namespace lf11 {
using namespace lf;
using Feeds = std::unordered_map<const Node*, Tensor>;
inline bool elementwise(NodeType t) {
    return t == ADD || t == SUB || t == MUL || t == SQUARE || t == SIGMOID;
}
inline void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}
inline size_t elements(const std::vector<int>& shape) {
    size_t n = 1;
    for (int d : shape) {
        require(d >= 0, "negative dimension");
        require(d == 0 || n <= size_t(INT32_MAX) / size_t(d), "tensor too large");
        n *= size_t(d);
    }
    return n;
}

struct NativeKernel {
    using Fn = void (*)(const float* const*, float*, size_t);
    std::filesystem::path directory;
    void* library = nullptr;
    Fn execute = nullptr;
    std::string source;
    explicit NativeKernel(std::string code) : source(std::move(code)) {
        char path[] = "/tmp/lf-fusion-XXXXXX";
        auto p = mkdtemp(path);
        require(p != nullptr, "mkdtemp failed");
        directory = p;
        try {
            auto src = (directory / "kernel.cpp").string();
            auto lib = (directory / "kernel.so").string();
            std::ofstream file(src);
            file << source;
            file.close();
            require(bool(file), "cannot write kernel source");
            // No shell interpolation. Node names and user text are never code.
            std::vector<std::string> args = {
                LF_CXX, "-std=c++17", "-O3", "-ffp-contract=off",
                "-shared", "-fPIC", src, "-o", lib};
            std::vector<char*> argv;
            for (auto& s : args) argv.push_back(s.data());
            argv.push_back(nullptr);
            pid_t child;
            require(posix_spawn(&child, LF_CXX, nullptr, nullptr, argv.data(),
                                environ) == 0, "cannot start C++ compiler");
            int status = 0;
            pid_t waited;
            do { waited = waitpid(child, &status, 0); } while (waited < 0 && errno == EINTR);
            require(waited == child && WIFEXITED(status) && WEXITSTATUS(status) == 0,
                    "native compilation failed (no silent fallback)");
            library = dlopen(lib.c_str(), RTLD_NOW | RTLD_LOCAL);
            if (!library) throw std::runtime_error(dlerror());
            execute = reinterpret_cast<Fn>(dlsym(library, "fused"));
            require(execute != nullptr, "missing fused entry point");
        } catch (...) {
            if (library) dlclose(library);
            std::filesystem::remove_all(directory);
            throw;
        }
    }
    ~NativeKernel() {
        if (library) dlclose(library);
        std::error_code error;
        std::filesystem::remove_all(directory, error);
    }
    NativeKernel(const NativeKernel&) = delete;
    NativeKernel& operator=(const NativeKernel&) = delete;
};

struct Step {
    Node* output;
    std::vector<Node*> region, inputs;
    std::shared_ptr<NativeKernel> kernel;
};
struct Stats {
    size_t dispatches = 0, allocated_tensors = 0, allocated_elements = 0;
};

// Compile once, run many times; graph and static shapes must outlive this object
// and stay unchanged. Forward-only CPU subset, no training or concurrent mutation.
class FusionSession {
    std::vector<Node*> order_, fetches_;
    std::unordered_map<Node*, std::vector<int>> shapes_;
    std::unordered_map<Node*, size_t> uses_;
    std::unordered_set<Node*> fetched_, planned_;
    std::vector<Step> steps_;
    std::unordered_map<std::string, std::shared_ptr<NativeKernel>> cache_;

    std::string emit(const Step& step) {
        std::unordered_map<Node*, std::string> values;
        std::ostringstream s;
        s << "#include <cmath>\n#include <cstddef>\n"
             "extern \"C\" void fused(const float* const* in, float* out, size_t n) {\n"
             "  for (size_t i = 0; i < n; ++i) {\n";
        for (size_t j = 0; j < step.inputs.size(); ++j) {
            Node* input = step.inputs[j];
            values[input] = "a" + std::to_string(j);
            s << "    const float " << values[input] << " = in[" << j << "]["
              << (shapes_.at(input).empty() ? "0" : "i") << "];\n";
        }
        for (size_t j = 0; j < step.region.size(); ++j) {
            Node* node = step.region[j];
            auto a = values.at(node->inputs[0]);
            std::string expression;
            if (node->type == SQUARE) expression = a + " * " + a;
            else if (node->type == SIGMOID)
                expression = "1.0f / (1.0f + std::exp(-" + a + "))";
            else {
                auto b = values.at(node->inputs[1]);
                expression = a + (node->type == ADD ? " + " :
                                  node->type == SUB ? " - " : " * ") + b;
            }
            values[node] = "v" + std::to_string(j);
            s << "    const float " << values[node] << " = " << expression << ";\n";
        }
        s << "    out[i] = " << values.at(step.output) << ";\n  }\n}\n";
        return s.str();
    }

    void plan(Node* root, bool fuse) {
        if (!planned_.insert(root).second) return;
        if (root->type == PLACEHOLDER || root->type == CONST || root->type == VARIABLE)
            return;
        Step step{root, {}, {}, nullptr};
        std::unordered_set<Node*> members, leaves;
        std::function<void(Node*)> collect = [&](Node* n) {
            if (!members.insert(n).second) return;
            for (Node* input : n->inputs) {
                // Fan-out and requested intermediate values are materialization
                // boundaries. Reduction/device boundaries never enter a region.
                if (fuse && elementwise(root->type) && elementwise(input->type)
                    && uses_[input] == 1 && !fetched_.count(input))
                    collect(input);
                else if (leaves.insert(input).second) step.inputs.push_back(input);
            }
            step.region.push_back(n);
        };
        collect(root);
        for (Node* input : step.inputs) plan(input, fuse);
        if (fuse && step.region.size() >= 2) {
            auto source = emit(step);
            auto it = cache_.find(source);
            if (it == cache_.end())
                it = cache_.emplace(source, std::make_shared<NativeKernel>(source)).first;
            step.kernel = it->second;
        }
        steps_.push_back(std::move(step));
    }

public:
    FusionSession(Graph& graph, std::vector<Node*> fetches, bool fuse)
        : fetches_(std::move(fetches)) {
        require(!fetches_.empty(), "empty fetch list");
        std::unordered_set<Node*> owned;
        for (auto& node : graph.nodes()) owned.insert(node.get());
        std::unordered_map<Node*, int> state;
        std::function<void(Node*)> visit = [&](Node* n) {
            require(owned.count(n), "node outside graph");
            require(state[n] != 1, "cycle detected");
            if (state[n] == 2) return;
            state[n] = 1;
            require(n->device != Device::GPU, "v11 supports CPU only");
            bool leaf = n->type == PLACEHOLDER || n->type == CONST || n->type == VARIABLE;
            require(leaf || elementwise(n->type) || n->type == MEAN ||
                    n->type == REDUCE_SUM, "unsupported op in v11 CPU subset");
            size_t arity = leaf ? 0 : (n->type == ADD || n->type == SUB ||
                                         n->type == MUL ? 2 : 1);
            require(n->inputs.size() == arity, "invalid op arity");
            for (Node* input : n->inputs) { visit(input); ++uses_[input]; }
            if (leaf) {
                shapes_[n] = n->init.shape;
                require(elements(n->init.shape) == n->init.data.size(), "invalid initial tensor");
            } else if (n->type == MEAN || n->type == REDUCE_SUM) {
                require(n->type != MEAN || elements(shapes_.at(n->inputs[0])) > 0,
                        "mean of empty tensor unsupported");
                shapes_[n] = {};
            } else {
                auto shape = shapes_.at(n->inputs[0]);
                for (Node* input : n->inputs) {
                    auto other = shapes_.at(input);
                    if (shape.empty()) shape = other;
                    require(other.empty() || shape == other,
                            "only equal shapes or rank-zero scalar broadcasting supported");
                }
                shapes_[n] = shape;
            }
            state[n] = 2;
            order_.push_back(n);
        };
        for (Node* n : fetches_) { fetched_.insert(n); visit(n); }
        for (Node* n : fetches_) plan(n, fuse);
    }
    const std::vector<Step>& steps() const { return steps_; }
    size_t compiled_kernels() const { return cache_.size(); }
    std::vector<Tensor> run(const Feeds& feeds, Stats* stats = nullptr) const {
        Stats measured;
        // Input buffers are borrowed; only op outputs allocate tensors.
        std::unordered_map<Node*, const Tensor*> values;
        std::unordered_map<Node*, Tensor> outputs;
        for (Node* n : order_) {
            if (n->type == PLACEHOLDER) {
                auto it = feeds.find(n);
                require(it != feeds.end(), "missing placeholder feed");
                require(it->second.shape == shapes_.at(n) &&
                        it->second.data.size() == elements(shapes_.at(n)),
                        "feed shape/storage mismatch");
                values[n] = &it->second;
            } else if (n->type == CONST || n->type == VARIABLE) values[n] = &n->init;
        }
        for (const Step& step : steps_) {
            Tensor result;
            if (step.kernel) {
                result = Tensor(shapes_.at(step.output));
                std::vector<const float*> inputs;
                for (Node* input : step.inputs) inputs.push_back(values.at(input)->data.data());
                step.kernel->execute(inputs.data(), result.data.data(), result.data.size());
            } else {
                Node* n = step.output;
                const auto& a = *values.at(n->inputs[0]);
                switch (n->type) {
                case ADD: result = tensor_add(a, *values.at(n->inputs[1])); break;
                case SUB: result = tensor_sub(a, *values.at(n->inputs[1])); break;
                case MUL: result = tensor_mul(a, *values.at(n->inputs[1])); break;
                case SQUARE: result = tensor_square(a); break;
                case SIGMOID: result = tensor_sigmoid(a); break;
                case MEAN: result = tensor_mean(a); break;
                case REDUCE_SUM: result = Tensor(tensor_sum(a)); break;
                default: throw std::runtime_error("invalid execution plan");
                }
            }
            ++measured.dispatches;
            ++measured.allocated_tensors;
            measured.allocated_elements += result.data.size();
            outputs.emplace(step.output, std::move(result));
            values[step.output] = &outputs.at(step.output);
        }
        std::vector<Tensor> results;
        for (Node* fetch : fetches_) results.push_back(*values.at(fetch));
        if (stats) *stats = measured;
        return results;
    }
};
} // namespace lf11
