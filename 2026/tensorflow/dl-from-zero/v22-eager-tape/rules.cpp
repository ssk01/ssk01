#include "../v9-op-registry/graph/gradients.h"
#include <optional>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace lf;

// Build v9's local gradient formula once. Input values, forward result and
// incoming derivative are supplied by the eager tape on each invocation.
class Rule {
  Graph graph;
  std::vector<Node *> inputs, fetches;
  Node *output = nullptr, *seed = nullptr;
  bool sum;

public:
  Rule(const std::string &name, const std::vector<bool> &scalars)
      : sum(name == "sum") {
    const bool binary = name == "add" || name == "sub" || name == "mul";
    if (scalars.size() != (binary ? 2 : 1))
      throw py::value_error("wrong arity");
    for (bool scalar : scalars)
      inputs.push_back(graph.placeholder("arg", scalar ? std::vector<int>{}
                                                       : std::vector<int>{1}));
    Node *a = inputs[0];
    if (name == "add")
      output = graph.add(a, inputs[1]);
    else if (name == "sub")
      output = graph.sub(a, inputs[1]);
    else if (name == "mul")
      output = graph.mul(a, inputs[1]);
    else if (name == "square")
      output = graph.square(a);
    else if (name == "sigmoid")
      output = graph.sigmoid(a);
    else if (name == "mean")
      output = graph.mean(a);
    else if (sum) {
      output = graph.reduce_sum(a);
      return;
    } else
      throw py::value_error("unknown gradient rule");
    GradientBuilder builder(graph, output);
    builder.build();
    seed = builder.grad_of(output);
    for (auto *arg : inputs)
      fetches.push_back(builder.grad_of(arg));
  }

  std::vector<Tensor> apply(const std::vector<const Tensor *> &args,
                            const Tensor &y, const Tensor &dy) const {
    if (args.size() != inputs.size() || dy.shape != y.shape)
      throw py::value_error("invalid incoming derivative");
    std::vector<int> shape;
    for (size_t i = 0; i < args.size(); ++i) {
      if (!args[i] || args[i]->shape.empty() != inputs[i]->init.shape.empty())
        throw py::value_error("argument disagrees with rule signature");
      if (!args[i]->shape.empty()) {
        if (!shape.empty() && shape != args[i]->shape)
          throw py::value_error("shape mismatch");
        shape = args[i]->shape;
      }
    }
    if (output->type == MEAN || sum)
      shape.clear();
    if (y.shape != shape)
      throw py::value_error("invalid saved output shape");
    if (sum) { // v9 has the sum kernel; v22 adds its local derivative.
      Tensor dx(args[0]->shape);
      std::fill(dx.data.begin(), dx.data.end(), dy.data[0]);
      return {std::move(dx)};
    }
    std::vector<const Tensor *> values(graph.id_count());
    std::vector<std::optional<Tensor>> temp(graph.id_count());
    for (size_t i = 0; i < args.size(); ++i)
      values[inputs[i]->id] = args[i];
    values[output->id] = &y;
    values[seed->id] = &dy;
    for (const auto &node : graph.nodes()) {
      int id = node->id;
      if (values[id])
        continue;
      if (node->type == CONST) {
        values[id] = &node->init;
        continue;
      }
      const Tensor &a = *values.at(node->inputs.at(0)->id);
      switch (node->type) {
      case MUL:
        temp[id] = tensor_mul(a, *values.at(node->inputs[1]->id));
        break;
      case SUB:
        temp[id] = tensor_sub(a, *values.at(node->inputs[1]->id));
        break;
      case ADD:
        temp[id] = tensor_add(a, *values.at(node->inputs[1]->id));
        break;
      case REDUCE_SUM:
        temp[id] = Tensor(tensor_sum(a));
        break;
      case MEAN_GRAD:
        temp[id] = tensor_mean_grad(a, *values.at(node->inputs[1]->id));
        break;
      default:
        throw py::value_error("unsupported backward instruction");
      }
      values[id] = &*temp[id];
    }
    std::vector<Tensor> result;
    for (auto *f : fetches)
      result.push_back(*values.at(f->id));
    return result;
  }
};

PYBIND11_MODULE(_rules, m) {
  py::class_<Rule>(m, "Rule")
      .def(py::init<const std::string &, const std::vector<bool> &>())
      .def("apply", &Rule::apply);
}
