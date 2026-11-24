#pragma once
#include "../v11-loop-fusion/fusion.h"

// Variant of the v11 planner with independently owned code and trace caches.
namespace lf19 {
using namespace lf11;
struct CodeCache {
    std::unordered_map<std::string, std::shared_ptr<NativeKernel>> entries;
};
class FusionSession {
    std::vector<Node*> order_, fetches_;
    std::unordered_map<Node*, std::vector<int>> shapes_;
    std::unordered_map<Node*, size_t> uses_;
    std::unordered_set<Node*> fetched_, planned_;
    std::vector<Step> steps_;
    std::shared_ptr<CodeCache> code_;
    bool dynamic_;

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
            auto it = code_->entries.find(source);
            if (it == code_->entries.end())
                it = code_->entries.emplace(source, std::make_shared<NativeKernel>(source)).first;
            step.kernel = it->second;
        }
        steps_.push_back(std::move(step));
    }

public:
    FusionSession(Graph& graph, std::vector<Node*> fetches, bool fuse,
                  std::shared_ptr<CodeCache> code, bool dynamic)
        : fetches_(std::move(fetches)), code_(std::move(code)), dynamic_(dynamic) {
        require(bool(code_), "missing code cache");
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
                require(!dynamic_ || n->type == PLACEHOLDER || n->init.shape.empty(),
                        "dynamic signature supports scalar captures only");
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
    size_t compiled_kernels() const { return code_->entries.size(); }
    std::vector<Tensor> run(const Feeds& feeds, Stats* stats = nullptr) const {
        Stats measured;
        int batch = -1;
        auto runtime_shape = [&](Node* node) {
            auto shape = shapes_.at(node);
            if (dynamic_ && !shape.empty()) shape.front() = batch;
            return shape;
        };
        // Input buffers are borrowed; only op outputs allocate tensors.
        std::unordered_map<Node*, const Tensor*> values;
        std::unordered_map<Node*, Tensor> outputs;
        for (Node* n : order_) {
            if (n->type == PLACEHOLDER) {
                auto it = feeds.find(n);
                require(it != feeds.end(), "missing placeholder feed");
                if (dynamic_ && !it->second.shape.empty() && batch < 0)
                    batch = it->second.shape.front();
                require(it->second.shape == runtime_shape(n) &&
                        it->second.data.size() == elements(it->second.shape),
                        "feed shape/storage mismatch");
                values[n] = &it->second;
            } else if (n->type == CONST || n->type == VARIABLE) values[n] = &n->init;
        }
        for (const Step& step : steps_) {
            Tensor result;
            if (step.kernel) {
                result = Tensor(runtime_shape(step.output));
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
                case MEAN: require(!a.data.empty(), "mean of empty tensor"); result = tensor_mean(a); break;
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
} // namespace lf19
