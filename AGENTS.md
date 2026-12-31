# Head Prediction

- Public API is the package root (`src/index.ts`); use API-CATALOG.json first,
  then docs/api.md. Do not add exports for internal kernels, duplicate aliases,
  app workflows, or historical model IDs.
- Reuse `@bb-studio/gpu-inference@0.1.0` for shared GPU primitives. Keep
  GNM-specific graph execution, model validation and shaders in this package.
- Borrow the caller's GPUDevice and asset reader. Never choose a server,
  persist assets implicitly, destroy the caller's device, or include model weights.
- Keep the existing GLR and GMR precision policies and physical GNM v4 packed
  manifests intact. Compare fixed inputs and result hashes on hardware for
  changes to shaders, math or allocation; distinguish matmul tiers.
- Run npm ci, npm run typecheck, npm run build, npm test, npm run test:package.
  An optional hardware benchmark needs external checkpoint fixtures and GPU time.
- Keep model conversion tools in tools/export; they are source-only and must
  reproduce the pinned model release without a Studio checkout.
- Apache-2.0 source. Publishing, license changes and checkpoint redistribution
  require explicit maintainer approval.
