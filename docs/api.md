# API contract

Import from one entry point: `@bb-studio/head-prediction`. This is a browser
ESM package, also usable in Module Workers. No bundler-specific WGSL imports
are required. TypeScript 6+ includes standard WebGPU declarations in its DOM lib. Older TypeScript versions may require `@webgpu/types` in their application.

## Models and physical assets

| Descriptor | Crop | Weight policy | Model asset directory |
| --- | --- | --- | --- |
| `GLR_EDGE` | 448×448 | FP32, fixed plan | `gnm-v4/glr-edge/` |
| `GLR_LARGE` | 448×448 | Mixed FP16/FP32; resident or streamed | `gnm-v4/glr-large/` |
| `GMR_LARGE` | 252×252 | Mixed FP16/FP32; resident | `gnm-v4/gmr-large/` |

Asset directories above are relative to the models root (for example, `/models/`).
These checkpoint files use the packed GNM v4 WebGPU execution ABI. Preserve manifest names, relative shard paths and the
physical .safetensors extension. Model descriptors expose the required
manifest paths. The Edge plan and checkpoint digest, GMR manifest ABI and
shard digest, and SafeTensors container layout checks are unchanged. GLR
Large authenticates its pinned inventory, checks manifest shapes and byte
ranges, and verifies each fetched asset hash before upload. Resident weights
are retained after verification; streamed weights are reverified when loaded.
The loader must not mutate supplied buffers during use. The execution plan and weights are separate
from the runtime. Use the matching GNM v4 WebGPU checkpoints.

The loader callback accepts a physical relative path and returns its
`ArrayBuffer`. It is responsible for trusted assets, transport,
cancellation and persistent caching. The helper `createFetchAssetLoader`
fetches from one directory URL; the package never chooses an asset host or
writes to Cache Storage.

For an application-owned content-addressed cache, GLR Large accepts optional
`loadVerifiedAsset(path, receipt)`. This is an explicit trust contract: verify
SHA-256 and size before admitting bytes, cache only under the expected digest,
and return only immutable admitted bytes. On every miss verify the fetched
bytes again. The runtime checks length and container/manifest bounds, but does
not duplicate SHA-256 of bytes from this trusted reader. An arbitrary
`loadAsset` callback remains strict and hashes every newly returned streamed
asset. The verified reader does not protect against hostile same-origin code
or a caller that violates its contract.

## GLR and GMR sessions

`getPredictionDeviceRequirements(adapter, selection)` returns the
GPUDeviceDescriptor for the selected model and negotiated tier.
Use it with `adapter.requestDevice(descriptor)`. This is a capability
calculation, not a guarantee of memory capacity or device stability.
The library accepts explicitly supplied GPUDevices and never creates or
destroys them. The device's enabled features determine the available tier.

```ts
const selection = {model: GLR_LARGE.id, weightPolicy: 'resident'} as const;
const {descriptor} = getPredictionDeviceRequirements(adapter, selection);
const device = await adapter.requestDevice(descriptor);
try {
  const glr = await createGLRSession({
    ...selection, device,
    loadAsset: createFetchAssetLoader('/models/' + GLR_LARGE.assetDirectory),
  });
  try {
    const result = await glr.predict(rgb448);
    // result.coordinates: 1458 floats, crop-pixel XY pairs
    // result.variances: 729 floats
  } finally { glr.dispose(); }
} finally { device.destroy(); }
```

For constrained memory choose `weightPolicy: 'streamed'`. It uses the same
checkpoint but uploads weights as needed. The resident default retains weights
on GPU and negotiates the qualified subgroup or portable matrix kernels.
Edge always uses its fixed FP32 plan. FP16 weights do not imply FP16 arithmetic
at every operation.

```ts
const {descriptor} = getPredictionDeviceRequirements(adapter, {model: GMR_LARGE.id});
const device = await adapter.requestDevice(descriptor);
try {
  const gmr = await createGMRSession({
    device, loadAsset: createFetchAssetLoader('/models/' + GMR_LARGE.assetDirectory),
  });
  try {
    const result = await gmr.predict(rgb252, camera);
    // identity: 253, expression: 383, rotations: 36, translation: 3 floats
  } finally { gmr.dispose(); }
} finally { device.destroy(); }
```

GMR's camera accepts a finite row-major 3×3 crop-space intrinsic matrix with
positive focal lengths fx and fy. Rotations are four row-major 3×3 matrices.
Both image inputs are one contiguous Float32Array (RGB HWC, 0–255 inclusive)
without batch dimensions or app normalization. `validateGLRInput` and
`validateGMRInput` can reject invalid input before initialization; predict
performs the same validation. Results are finite Float32 arrays; no tracking
confidence policy or coordinate transform is applied.

Session methods are single-flight: await each prediction before the next
prediction or dispose. Dispose releases the session's resources, not the
GPUDevice; dispose again is a no-op. A session after disposal rejects predict.
On initialization failure the library frees its partial resources, and the
caller remains responsible for its GPUDevice. Model loads are asynchronous;
GLR Large requests most weights during its first prediction, GMR at creation.
Successful calls return CPU-visible arrays. Optional progress reports model
stages/element counts, not a progress UI; not supported by the fixed Edge plan.

No app camera/ROI calculation, landmark smoothing, temporal fitting, worker
protocol, or viewport presentation is part of the package.

## Model scope

Use the upstream [GLR](https://huggingface.co/google/glr-v4) and
[GMR](https://huggingface.co/google/gmr-v4) model cards for intended uses and
limitations, including biometric surveillance or identification and medical
diagnostics as out-of-scope uses. These are upstream model limitations, not
additional Apache-2.0 license conditions.
