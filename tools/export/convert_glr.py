"""Convert official GLR Edge or Large LiteRT to the qualified ONNX graph.

Use the pinned exporter dependencies. The float32 RGB input preserves the
original network's internal normalization and avoids WebGPU uint8 casts.
"""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto


def portable_graph(model):
    """Lower tf2onnx's unsupported approximate TFLite GELU into ONNX primitives."""
    graph = model.graph
    nodes = []
    constants = {"half": 0.5, "one": 1.0, "sqrt_2_pi": np.sqrt(2.0 / np.pi),
                 "cubic": 0.044715}
    for name, value in constants.items():
        graph.initializer.append(numpy_helper.from_array(np.array(value, np.float32), "gnm_gelu_" + name))
    for node in graph.node:
        if node.op_type != "TFL_GELU":
            nodes.append(node)
            continue
        assert any(a.name == "approximate" and a.i == 1 for a in node.attribute)
        x = node.input[0]
        names = [node.name + "_gelu_" + str(i) for i in range(8)]
        ops = [
            ("Mul", [x, x]), ("Mul", [names[0], x]),
            ("Mul", [names[1], "gnm_gelu_cubic"]),
            ("Add", [x, names[2]]),
            ("Mul", [names[3], "gnm_gelu_sqrt_2_pi"]),
            ("Tanh", [names[4]]), ("Add", [names[5], "gnm_gelu_one"]),
            ("Mul", [x, "gnm_gelu_half"]),
        ]
        for output, (kind, inputs) in zip(names, ops):
            nodes.append(helper.make_node(kind, inputs, [output], name=output))
        nodes.append(helper.make_node("Mul", [names[6], names[7]], list(node.output), name=node.name))
    # Keep internal normalization exactly as exported; eliminate only the input uint8 cast.
    assert graph.input[0].name == "image" and graph.input[0].type.tensor_type.elem_type == TensorProto.UINT8
    first = nodes[0]
    assert first.op_type == "Cast" and list(first.input) == ["image"]
    graph.input[0].type.tensor_type.elem_type = TensorProto.FLOAT
    for node in nodes[1:]:
        for index, name in enumerate(node.input):
            if name == first.output[0]:
                node.input[index] = "image"
    del graph.node[:]
    graph.node.extend(nodes[1:])
    onnx.checker.check_model(model)
    return model


def convert(source: Path, output: Path):
    """Convert official LiteRT GLR graph without running inference fixtures."""
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        raw = Path(tmp) / "raw.onnx"
        subprocess.run([sys.executable, "-m", "tf2onnx.convert", "--tflite", str(source),
                        "--opset", "18", "--output", str(raw)], check=True)
        model = portable_graph(onnx.load(raw))
    onnx.save(model, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    convert(args.source, args.output)
