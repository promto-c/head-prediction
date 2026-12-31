# Reproduce GNM v4 WebGPU checkpoints

The exporter converts the official Google GLR small/Large and GMR Large
LiteRT models into the exact packed SafeTensors and execution manifests used
by Head Prediction. It runs on CPU; no training, image fixtures, GPU or
GNM Studio checkout is required.

## Environment

Use Python 3.12. The pinned conversion environment was qualified on Linux
(ARM64); other systems need wheels for these versions. Allow sufficient RAM
for the 1.6 GB GLR graph conversion and about 10 GB of free disk space beyond
the downloaded TFLite files.

```sh
python -m venv .venv
# Activate the virtual environment for your shell.
python -m pip install -r tools/export/requirements.txt
```

The optional exporter is source-only; neither Python dependencies nor scripts
are part of the npm package.

## Official inputs

Download the three files at the pinned upstream revisions with the Hugging
Face CLI, or provide already-downloaded files with the exact SHA-256 values
in [release.json](release.json).

```sh
hf download google/glr-v4 v4_0/tflite/glr_head_small/model.tflite v4_0/tflite/glr_head_large/model.tflite --revision e7139c988ea7c1c6f0fc481fc0a5d7198f0f217a --local-dir exports/glr
hf download google/gmr-v4 v4_0/tflite/gmr_head/model.tflite --revision d035e2875e132e7b82924862c5e05974b041364c --local-dir exports/gmr
```

From the checkout root, run:

```sh
python tools/export/export_checkpoint.py \
  --glr-edge exports/glr/v4_0/tflite/glr_head_small/model.tflite \
  --glr-large exports/glr/v4_0/tflite/glr_head_large/model.tflite \
  --gmr-large exports/gmr/v4_0/tflite/gmr_head/model.tflite \
  --output exports/models/gnm-v4
```

The exporter checks the input model digests before conversion, stages temporary
files, checks every output file against the release receipt, and creates the
new output directory only after all checks pass. Existing output is refused.
Use `--work-dir` to locate temporary conversion files on another disk.

The resulting tree contains 124 files: 117 SafeTensors, 1,571 stored tensors,
execution manifests and the GLR Large integrity inventory. Its file paths,
sizes and SHA-256 digests match the model release.

## Conversion details

- GLR: tf2onnx converts the official TFLite graph to opset 18. Approximate GELU
  is expressed with standard ONNX primitives and the input uint8 cast is
  replaced by float32 input; internal normalization is unchanged.
- Edge: build the 442-step execution plan and FP32 weights.
- Large: extract 24 encoder blocks, latent and landmark stages, refinements
  and heads; selected matrices use FP16 storage and other tensors FP32.
- GMR: extract directly from the official TFLite graph and external tensor
  buffers, preserving the qualified layout and mixed-precision weights.
- Wrap the packed bytes in SafeTensors with physical filenames and preserve
  the expected tensor order, offsets and shader execution ABI.

tf2onnx can assign different names to equivalent folded constants and emit
different ONNX serialization bytes. The release receipts canonicalize only
those generated labels. Edge verifies the entire execution plan and payload
against pinned digests; its `sourceSha256` is the original qualified ONNX
serialization digest. Large verifies the canonical execution graph and every
initializer byte before packing. All 124 final file hashes must match.
Intermediate ONNX files are not distributed or used at inference time.

Run the lightweight exporter contract tests with
`python -m unittest discover -s tools/export -p "test_*.py"`.

The upstream model weights and metadata are Google Apache-2.0. This is an
independent conversion; see the project [LICENSE](../../LICENSE) and
[NOTICE](../../NOTICE), and upstream [GLR](https://huggingface.co/google/glr-v4)
and [GMR](https://huggingface.co/google/gmr-v4) model cards for attribution and
model limitations.
