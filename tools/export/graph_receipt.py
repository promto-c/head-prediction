"""Canonicalize GLR Large converter labels against a qualified graph receipt."""
import hashlib
import json
from pathlib import Path

from onnx import numpy_helper


def graph_sha256(graph):
    """Hash execution topology and exact tensor bytes, excluding ONNX serialization metadata."""
    nodes = [
        [n.name, n.op_type, n.domain, list(n.input), list(n.output),
         [a.SerializeToString(deterministic=True).hex() for a in n.attribute]]
        for n in graph.node
    ]
    tensors = [
        [t.name, t.data_type, list(t.dims),
         hashlib.sha256(numpy_helper.to_array(t).tobytes()).hexdigest()]
        for t in sorted(graph.initializer, key=lambda t: t.name)
    ]
    data = json.dumps({"nodes": nodes, "tensors": tensors,
                       "inputs": [x.name for x in graph.input],
                       "outputs": [x.name for x in graph.output]},
                      separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def canonicalize(graph, receipt_path):
    receipt = json.loads(Path(receipt_path).read_text())
    names = {t.name for t in graph.initializer}
    mapping = {}
    for node_index, input_index, qualified_name in receipt["initializer_slots"]:
        name = graph.node[node_index].input[input_index]
        if name not in names or name in mapping:
            raise ValueError("GLR graph initializer layout differs from release")
        mapping[name] = qualified_name
    if set(mapping) != names or len(set(mapping.values())) != len(names):
        raise ValueError("GLR graph initializer inventory differs from release")
    for node in graph.node:
        for i, name in enumerate(node.input):
            if name in mapping:
                node.input[i] = mapping[name]
    for t in graph.initializer:
        t.name = mapping[t.name]
    if graph_sha256(graph) != receipt["graph_sha256"]:
        raise ValueError("GLR graph or weights differ from the qualified release")
