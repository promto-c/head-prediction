"""Reproduce the qualified GNM v4 WebGPU checkpoints from official TFLite files."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_output(root, release):
    expected = {r["file"]: r for r in release["assets"]}
    actual = {p.relative_to(root).as_posix(): p for p in root.rglob("*") if p.is_file()}
    if actual.keys() != expected.keys():
        raise ValueError("Checkpoint inventory differs from qualified release")
    for name, path in actual.items():
        row = expected[name]
        if path.stat().st_size != row["bytes"] or digest(path) != row["sha256"]:
            raise ValueError("Checkpoint integrity mismatch: " + name)


def export(sources, output, work_dir):
    release = json.loads((HERE / "release.json").read_text())
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    for model, path in sources.items():
        if digest(path) != release["sources"][model]["sha256"]:
            raise ValueError("Official model SHA-256 mismatch: " + model)
    output.parent.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}

    def run(script, *args):
        subprocess.run([sys.executable, str(HERE / script), *map(str, args)],
                       check=True, env=env)

    # Work files may be large; isolate them from final output. Only a fully
    # verified release is moved into place, and nothing existing is replaced.
    with tempfile.TemporaryDirectory(dir=work_dir) as temp, \
         tempfile.TemporaryDirectory(dir=output.parent) as stage:
        root, staging = Path(temp), Path(stage) / "checkpoint"
        payloads = root / "payloads"
        payloads.mkdir()
        edge, large = root / "edge.onnx", root / "large.onnx"
        run("convert_glr.py", "--source", sources["glr-edge"], "--output", edge)
        run("pack_glr_edge.py", "--source", edge, "--output", payloads / "edge")
        run("convert_glr.py", "--source", sources["glr-large"], "--output", large)
        run("pack_glr_large.py", "--source", large, "--output", payloads)
        run("pack_gmr.py", "--source", sources["gmr-large"], "--output", payloads / "gmr")
        run("write_safetensors.py", "--source", payloads, "--target", staging)
        verify_output(staging, release)
        if output.exists():
            raise FileExistsError(output)
        staging.rename(output)
    print(f"Verified {len(release['assets'])} files against the qualified release: {output}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--glr-edge", required=True, type=Path, help="Official GLR small TFLite")
    cli.add_argument("--glr-large", required=True, type=Path, help="Official GLR large TFLite")
    cli.add_argument("--gmr-large", required=True, type=Path, help="Official GMR head TFLite")
    cli.add_argument("--output", required=True, type=Path, help="New gnm-v4 model directory")
    cli.add_argument("--work-dir", type=Path, help="Parent for temporary conversion files (default: output parent)")
    args = cli.parse_args()
    export({"glr-edge": args.glr_edge, "glr-large": args.glr_large, "gmr-large": args.gmr_large},
           args.output, args.work_dir or args.output.parent)
