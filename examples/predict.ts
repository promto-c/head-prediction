import {
  GLR_EDGE, GLR_LARGE, GMR_LARGE, createFetchAssetLoader, createGLRSession,
  createGMRSession, getPredictionDeviceRequirements,
  type GLRSessionOptions, type GLRModel, type PredictionSelection,
} from '@bb-studio/head-prediction';

type LandmarkSelection = Extract<PredictionSelection, {model: GLRModel}>;

function modelURL(modelsRoot: URL, directory: string): URL {
  return new URL(directory, modelsRoot);
}

export async function predictLandmarks(
  rgb: Float32Array, modelsRoot: URL,
  selection: LandmarkSelection = {model: GLR_EDGE.id},
) {
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw Error('WebGPU unavailable');
  const {descriptor} = getPredictionDeviceRequirements(adapter, selection);
  const device = await adapter.requestDevice(descriptor);
  const model = selection.model === GLR_EDGE.id ? GLR_EDGE : GLR_LARGE;
  try {
    const options: GLRSessionOptions = {
      ...selection, device,
      loadAsset: createFetchAssetLoader(modelURL(modelsRoot, model.assetDirectory)),
    };
    const session = await createGLRSession(options);
    try { return await session.predict(rgb); }
    finally { session.dispose(); }
  } finally { device.destroy(); }
}

export async function predictGeometry(
  rgb: Float32Array, camera: Float32Array, modelsRoot: URL,
) {
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw Error('WebGPU unavailable');
  const {descriptor} = getPredictionDeviceRequirements(adapter, {model: GMR_LARGE.id});
  const device = await adapter.requestDevice(descriptor);
  try {
    const session = await createGMRSession({
      device,
      loadAsset: createFetchAssetLoader(modelURL(modelsRoot, GMR_LARGE.assetDirectory)),
    });
    try { return await session.predict(rgb, camera); }
    finally { session.dispose(); }
  } finally { device.destroy(); }
}
