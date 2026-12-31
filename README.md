# Head Prediction

[![npm version](https://img.shields.io/npm/v/@bb-studio/head-prediction)](https://www.npmjs.com/package/@bb-studio/head-prediction)
[![CI](https://github.com/promto-c/head-prediction/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/promto-c/head-prediction/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](https://github.com/promto-c/head-prediction/blob/main/LICENSE)

WebGPU inference for Google GNM v4 face landmark and geometry prediction in
the browser. Supports GLR Edge XXS and Large for landmarks, and GMR Large
for camera-conditioned geometry parameters. Model checkpoints are distributed
separately.

The caller selects the model, requests a WebGPU device, supplies the
versioned SafeTensors assets, and disposes the session. Crop preparation,
tracking and fitting are caller responsibilities.

## Install

```sh
npm install @bb-studio/head-prediction@0.1.0
```

## Model assets

[GNM v4 Prediction — WebGPU](https://huggingface.co/promc/gnm-v4-prediction-webgpu)
is the matching checkpoint repository. Set the asset root to its
`resolve/main/models/` URL or a self-hosted `models/` directory.

## Reproduce checkpoints

The [model exporter](https://github.com/promto-c/head-prediction/tree/main/tools/export) reproduces the qualified
SafeTensors checkpoints from the official Google TFLite models. It is included
in the source repository and is not part of the npm runtime.

## Predict landmarks

```ts
import {
  GLR_EDGE, createFetchAssetLoader,
  getPredictionDeviceRequirements, createGLRSession,
} from '@bb-studio/head-prediction';

const modelsRoot = new URL('https://huggingface.co/promc/gnm-v4-prediction-webgpu/resolve/main/models/');
// Self-hosted assets: new URL('/models/', location.href).
const adapter = await navigator.gpu.requestAdapter();
if (!adapter) throw new Error('WebGPU unavailable');
const selection = {model: GLR_EDGE.id} as const;
const {descriptor} = getPredictionDeviceRequirements(adapter, selection);
const device = await adapter.requestDevice(descriptor);
try {
  const model = await createGLRSession({
    ...selection, device,
    loadAsset: createFetchAssetLoader(new URL(GLR_EDGE.assetDirectory, modelsRoot)),
  });
  try {
    // rgb448 is a 448×448 RGB Float32Array with values in [0,255].
    const {coordinates, variances} = await model.predict(rgb448);
  } finally {
    model.dispose();
  }
} finally {
  device.destroy();
}
```

See [API](docs/api.md) for Large resident/streamed GLR, GMR, asset layout,
validation and lifecycle. The [API catalog](API-CATALOG.json) is the
machine-readable export list. Licensed under [Apache-2.0](LICENSE). See [NOTICE](NOTICE) for attribution.
