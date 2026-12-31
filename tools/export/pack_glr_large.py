"""Pack the qualified GLR Large ONNX graph into runtime tensor shards.

This exporter does not run prediction or require image/reference fixtures.
The converter's graph order and initializer names are part of the qualified
source ABI. Unexpected graphs fail closed.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

from graph_receipt import canonicalize


def pack(source: Path, output: Path):
    model = onnx.load(source)
    canonicalize(model.graph, Path(__file__).with_name("large_release.json"))
    tensors = {t.name: t for t in model.graph.initializer}
    nodes = list(model.graph.node)

    def array(name, dtype="<f4"):
        return numpy_helper.to_array(tensors[name]).astype(dtype, copy=False)

    def directory(name):
        d = output / name
        d.mkdir(parents=True, exist_ok=True)
        return d

    def write_json(path, data):
        path.write_text(json.dumps(data), encoding="utf-8")

    # Patch embedding: channel-last input-major matrix and token order.
    embedding = directory("glr-embedding")
    array("const_fold_opt__1967").transpose(2, 3, 1, 0).copy().tofile(embedding / "weight.bin")
    array("t_648").tofile(embedding / "bias.bin")
    array("const_fold_opt__1281").transpose(0, 2, 3, 1).copy().tofile(embedding / "position.bin")
    array("t_638").tofile(embedding / "prefix.bin")

    def block_shard(start, filename, folder, encoder):
        block = nodes[start:start + 71]
        if len(block) != 71 or block[0].op_type != "ReduceMean" or block[-1].op_type != "Add":
            raise ValueError("Unexpected GLR transformer block")
        producers = {o: n for n in block for o in n.output}

        def trace(name):
            while producers[name].op_type in ("Reshape", "Transpose", "Add"):
                name = next(k for k in producers[name].input if k not in tensors)
            return producers[name]

        def linear(node):
            bias = next(a for a in block if a.op_type == "Add" and node.output[0] in a.input
                        and any(k in tensors for k in a.input))
            return [node.input[1], next(k for k in bias.input if k in tensors)]

        mm = [n for n in block if n.op_type == "MatMul"]
        if len(mm) != 8:
            raise ValueError("Unexpected GLR transformer projections")
        q, k = map(trace, mm[3].input)
        v = trace(mm[4].input[0])
        norms = [next(k for k in n.input if k in tensors) for n in block
                 if n.op_type in ("Mul", "Add") and any(k in tensors and
                     list(tensors[k].dims) == [1, 1, 1024] for k in n.input)]
        if len(norms) != 4:
            raise ValueError("Unexpected GLR normalization tensors")
        groups = dict(q=linear(q), k=linear(k), v=linear(v), projection=linear(mm[5]),
                      up=linear(mm[6]), down=linear(mm[7]), norm1=norms[:2], norm2=norms[2:])
        entries = {}
        with (folder / filename).open("wb") as stream:
            for group, names in groups.items():
                entries[group] = []
                for j, name in enumerate(names):
                    a = array(name)
                    fmt = "fp16" if j == 0 and a.ndim == 2 else "fp32"
                    a = a.astype("<f2" if fmt == "fp16" else "<f4", copy=False)
                    # Preserve original release's manifest field order.
                    entry = (dict(name=name, shape=list(a.shape), offset=stream.tell(),
                                  bytes=a.nbytes, format=fmt) if encoder else
                             dict(shape=list(a.shape), offset=stream.tell(), bytes=a.nbytes,
                                  format=fmt, name=name))
                    entries[group].append(entry)
                    stream.write(a.tobytes())
        return (dict(file=filename, input=block[0].input[0], output=block[-1].output[0],
                     weights=entries) if encoder else dict(file=filename, weights=entries))

    encoder = directory("glr-encoder")
    write_json(encoder / "manifest.json",
               [block_shard(6+i*71, f"block-{i:02}.bin", encoder, True) for i in range(24)])

    latent = directory("glr-latent")
    landmark = directory("glr-landmark")
    latent_names = dict(gamma="t_541", beta="t_540", project="const_fold_opt__1561",
        projectBias="t_148", contextGamma="t_539", contextBeta="t_538",
        v="const_fold_opt__1600", vBias="t_146", k="const_fold_opt__1633",
        kBias="t_147", q="const_fold_opt__1917", out="const_fold_opt__1534",
        residual="t_456", gamma2="t_537", beta2="t_536", up="const_fold_opt__1294",
        upBias="t_145", down="const_fold_opt__1304", downBias="t_144")
    landmark_names = dict(contextGamma="t_527", contextBeta="t_526",
        v="const_fold_opt__1583", vBias="t_132", k="const_fold_opt__1624",
        kBias="t_133", q="const_fold_opt__2056", out="const_fold_opt__1299",
        residual="t_455", gamma2="t_525", beta2="t_524", up="const_fold_opt__2126",
        upBias="t_131", down="const_fold_opt__1642", downBias="t_130")

    def standalone(folder, names, half):
        for key, name in names.items():
            a = array(name)
            if key == "q":
                a = a.transpose(2, 0, 1).copy()
            if key in half:
                a.astype("<f2").tofile(folder / (key + "-fp16.bin"))
            else:
                a.tofile(folder / (key + ".bin"))

    standalone(latent, latent_names, {"project", "k", "v", "out", "up", "down"})
    standalone(landmark, landmark_names, {"k", "v", "out", "up", "down"})
    write_json(latent / "manifest.json",
               [block_shard(start, f"block-{start}.bin", latent, False)
                for start in (1803, 1874)])

    producers = {o: n for n in nodes for o in n.output}

    def ancestors(outputs, inputs):
        seen = set()

        def visit(key):
            if key in inputs or key in tensors:
                return
            node = producers[key]
            if node.output[0] in seen:
                return
            seen.add(node.output[0])
            for inp in node.input:
                visit(inp)

        for key in outputs:
            visit(key)
        return [n for n in nodes if n.output[0] in seen]

    refine = []
    for i in range(7):
        previous = f"t_{2123+60*i}" if i == 0 else f"t_{2122+60*i}"
        stage = ancestors([f"t_{2182+60*i}"], {"t_2075", previous})
        mm = [n for n in stage if n.op_type == "MatMul" and n.input[1] in tensors]
        if len(mm) != 6:
            raise ValueError("Unexpected GLR refinement projections")
        groups = {}
        for key, n in zip(("v", "k", "q", "out", "up", "down"), mm):
            bias = next(a for a in stage if a.op_type == "Add" and n.output[0] in a.input
                        and any(k in tensors for k in a.input))
            groups[key] = n.input[1]
            groups[key + "Bias"] = next(k for k in bias.input if k in tensors)
        norms = [next(k for k in n.input if k in tensors) for n in stage
                 if n.op_type in ("Mul", "Add") and any(k in tensors and
                    list(tensors[k].dims) == [1, 1, 1024] for k in n.input)]
        if len(norms) != 6:
            raise ValueError("Unexpected GLR refinement normalization")
        groups.update(zip(("contextGamma", "contextBeta", "queryGamma",
                           "queryBeta", "gamma2", "beta2"), norms))
        filename = f"refine-{i}-fp16.bin"
        entries = {}
        with (landmark / filename).open("wb") as stream:
            for key, name in groups.items():
                a = array(name, "<f2" if key in ("q", "k", "v", "out", "up", "down") else "<f4")
                entries[key] = dict(offset=stream.tell(), bytes=a.nbytes)
                stream.write(a.tobytes())
        refine.append(dict(file=filename, weights=entries))
    write_json(landmark / "refine-fp16.json", refine)

    heads = []
    for i in range(8):
        idx = 2582-5*i if i < 7 else 2543
        gamma, beta = nodes[idx].input[1], nodes[idx+2].input[1]
        mm = nodes[idx+3] if i < 7 else nodes[2550]
        bias = nodes[idx+4] if i < 7 else nodes[2551]
        groups = dict(gamma=gamma, beta=beta, coord=mm.input[1], coordBias=bias.input[1])
        if i == 7:
            groups.update(variance=nodes[2546].input[1], varianceBias=nodes[2547].input[1])
        filename = f"head-{i}.bin"
        entries = {}
        with (landmark / filename).open("wb") as stream:
            for key, name in groups.items():
                a = array(name)
                entries[key] = dict(offset=stream.tell(), bytes=a.nbytes)
                stream.write(a.tobytes())
        heads.append(dict(file=filename, weights=entries))
    write_json(landmark / "heads.json", heads)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pack(args.source, args.output)
