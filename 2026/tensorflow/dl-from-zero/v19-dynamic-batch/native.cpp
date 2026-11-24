#include "session.h"
#include <limits>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using lf::Node;
using lf::Tensor;
using lf11::require;

Tensor from_array(const py::array &array) {
  if (!array.dtype().is(py::dtype::of<float>()))
    throw py::type_error("expected a float32 tensor");
  std::vector<int> shape;
  for (py::ssize_t i = 0; i < array.ndim(); ++i) {
    require(array.shape(i) <= INT32_MAX, "dimension too large");
    shape.push_back(static_cast<int>(array.shape(i)));
  }
  lf11::elements(shape);
  auto contiguous = py::array_t<float, py::array::c_style>::ensure(array);
  if (!contiguous)
    throw py::value_error("cannot read float32 array");
  Tensor tensor(shape);
  std::copy_n(contiguous.data(), tensor.data.size(), tensor.data.begin());
  return tensor;
}

py::array_t<float> to_array(const Tensor &t) {
  py::array_t<float> out(
      std::vector<py::ssize_t>(t.shape.begin(), t.shape.end()));
  std::copy(t.data.begin(), t.data.end(), out.mutable_data());
  return out;
}

// Bind the original arithmetic. Shape checks guard v9's assertion-based ABI.
Tensor eager(const std::string &op, const Tensor &a, const Tensor *b) {
  if (op == "add" || op == "sub" || op == "mul") {
    require(b && (a.shape.empty() || b->shape.empty() || a.shape == b->shape),
            "expected equal shapes or rank-zero scalar");
    if (op == "add")
      return lf::tensor_add(a, *b);
    if (op == "sub")
      return lf::tensor_sub(a, *b);
    return lf::tensor_mul(a, *b);
  }
  require(b == nullptr, "expected one input");
  if (op == "square")
    return lf::tensor_square(a);
  if (op == "sigmoid")
    return lf::tensor_sigmoid(a);
  if (op == "sum")
    return Tensor(lf::tensor_sum(a));
  if (op == "mean") {
    require(!a.data.empty(), "mean of empty tensor");
    return lf::tensor_mean(a);
  }
  throw py::value_error("unknown op: " + op);
}

struct TraceGraph {
  lf::Graph graph;
  std::vector<Node *> placeholders;
  Node *get(int id) const { return graph.nodes().at(id).get(); }
  int input(const std::vector<int> &shape) {
    lf11::elements(shape);
    Node *n =
        graph.placeholder("arg" + std::to_string(placeholders.size()), shape);
    placeholders.push_back(n);
    return n->id;
  }
  int constant(const Tensor &t) { return graph.constant("constant", t)->id; }
  int op(const std::string &op, const std::vector<int> &ids) {
    Node *a = get(ids.at(0));
    if (ids.size() == 2) {
      Node *b = get(ids[1]);
      if (op == "add")
        return graph.add(a, b)->id;
      if (op == "sub")
        return graph.sub(a, b)->id;
      if (op == "mul")
        return graph.mul(a, b)->id;
    } else if (ids.size() == 1) {
      if (op == "square")
        return graph.square(a)->id;
      if (op == "sigmoid")
        return graph.sigmoid(a)->id;
      if (op == "mean")
        return graph.mean(a)->id;
      if (op == "sum")
        return graph.reduce_sum(a)->id;
    }
    throw py::value_error("invalid op or input count: " + op);
  }
  std::string describe() const {
    std::ostringstream out;
    for (const auto &n : graph.nodes()) {
      out << n->id << " " << n->name << " (";
      for (auto *dep : n->inputs)
        out << " " << dep->id;
      out << " )\n";
    }
    return out.str();
  }
};

struct Executable {
  std::shared_ptr<TraceGraph> owner;
  lf19::FusionSession session;
  size_t last_dispatches = 0;
  Executable(std::shared_ptr<TraceGraph> g, const std::vector<int> &ids,
             bool fuse, std::shared_ptr<lf19::CodeCache> code, bool dynamic)
      : owner(std::move(g)), session(owner->graph, fetches(ids), fuse, std::move(code), dynamic) {}
  std::vector<Node *> fetches(const std::vector<int> &ids) const {
    std::vector<Node *> out;
    for (int id : ids)
      out.push_back(owner->get(id));
    return out;
  }
  std::vector<Tensor> run(py::list args) {
    require(args.size() == owner->placeholders.size(), "wrong feed count");
    lf11::Feeds feeds;
    for (size_t i = 0; i < args.size(); ++i)
      feeds.emplace(owner->placeholders[i], args[i].cast<const Tensor &>());
    lf11::Stats stats;
    auto result = session.run(feeds, &stats);
    last_dispatches = stats.dispatches;
    return result;
  }
  std::string describe() const {
    std::ostringstream out;
    for (const auto &step : session.steps()) {
      out << (step.kernel ? "fused" : "kernel") << " [";
      for (Node *n : step.region)
        out << " " << n->id << "/" << n->name;
      out << " ] -> " << step.output->id << "\n";
    }
    return out.str();
  }
};

PYBIND11_MODULE(_native, m) {
  py::class_<Tensor>(m, "Tensor")
      .def(py::init(&from_array))
      .def_readonly("shape", &Tensor::shape)
      .def("numpy", &to_array);
  m.def("eager", &eager);
  py::class_<TraceGraph, std::shared_ptr<TraceGraph>>(m, "TraceGraph")
      .def(py::init<>())
      .def("input", &TraceGraph::input)
      .def("constant", &TraceGraph::constant)
      .def("op", &TraceGraph::op)
      .def("describe", &TraceGraph::describe);
  py::class_<lf19::CodeCache, std::shared_ptr<lf19::CodeCache>>(m, "CodeCache")
      .def(py::init<>()).def_property_readonly("size", [](const lf19::CodeCache& c) {return c.entries.size();});
  py::class_<Executable>(m, "Executable")
      .def(py::init<std::shared_ptr<TraceGraph>, const std::vector<int> &,
                    bool, std::shared_ptr<lf19::CodeCache>, bool>())
      .def("run", &Executable::run)
      .def("describe", &Executable::describe)
      .def_readonly("dispatches", &Executable::last_dispatches)
      .def_property_readonly("compiled", [](const Executable &e) {
        return e.session.compiled_kernels();
      });
}
