# API catalog

Generated from API-CATALOG.json. Import from the package root.

| Export | Category | Description |
| --- | --- | --- |
| `GLR_EDGE` | model | GLR Edge XXS static FP32 plan descriptor |
| `GLR_LARGE` | model | GLR Large qualified mixed-weight descriptor |
| `GMR_LARGE` | model | GMR Large camera-conditioned descriptor |
| `GLR_SIDE` | contract | GLR input crop width and height (448) |
| `GLR_LANDMARK_COUNT` | contract | GLR output landmark count (729) |
| `GMR_SIDE` | contract | GMR input crop width and height (252) |
| `validateGLRInput` | contract | Reject incompatible RGB crop |
| `validateGMRInput` | contract | Reject incompatible RGB crop and camera intrinsics |
| `createFetchAssetLoader` | assets | Read physical assets from an explicit directory |
| `getPredictionDeviceRequirements` | device | Negotiate WebGPU descriptor before device creation |
| `createGLRSession` | inference | Create a landmark prediction session on supplied device |
| `createGMRSession` | inference | Create geometry prediction session on supplied device |

Types: `AssetLoader`, `VerifiedAssetLoader`, `GLRModel`, `GLRWeightPolicy`, `GLRResult`, `GMRResult`, `PredictionSelection`, `PredictionProgress`, `PredictionDeviceRequirements`, `GLRSession`, `GLRSessionOptions`, `GMRSession`, `GMRSessionOptions`.
