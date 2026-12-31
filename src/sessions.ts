import {selectMatrixKernel, type MatrixKernelTier} from '@bb-studio/gpu-inference/matrix-kernels';
import {verifiedGLRAssets} from './engine/glr-assets.js';
import {packedAssets} from './assets.js';
import type {AssetLoader, GLRResult, GLRWeightPolicy, VerifiedAssetLoader, GMRResult, PredictionProgress} from './contracts.js';
import {checkedGLRResult} from './input.js';

type Options = {device: GPUDevice; loadAsset: AssetLoader};
export type GLRSessionOptions = Options & (
  {model: 'glr-edge-xxs'} | {model: 'glr-large'; weightPolicy?: GLRWeightPolicy; loadVerifiedAsset?: VerifiedAssetLoader}
);
export interface GLRSession {
  readonly model: 'glr-edge-xxs' | 'glr-large';
  readonly weightPolicy?: GLRWeightPolicy;
  readonly kernelTier: MatrixKernelTier | 'edge-fp32';
  readonly matrixAttention: boolean;
  readonly fusedEncoder: boolean;
  predict(rgb: Float32Array, progress?: PredictionProgress): Promise<GLRResult>;
  dispose(): void;
}

export type GMRSessionOptions = Options & {progress?: PredictionProgress};
export interface GMRSession {
  readonly model: 'gmr-large';
  readonly kernelTier: MatrixKernelTier;
  predict(rgb: Float32Array, camera: Float32Array, progress?: PredictionProgress): Promise<GMRResult>;
  dispose(): void;
}

/** The device is borrowed. The session owns only its model buffers, pipelines
 * and scratch storage. Dispose when idle; the caller destroys the GPUDevice.
 */
export async function createGLRSession(options: GLRSessionOptions): Promise<GLRSession> {
  const {device, model, loadAsset} = options;
  if (model === 'glr-edge-xxs') {
    const {NativeGLREdge} = await import('./engine/glr-edge.js');
    const engine = await NativeGLREdge.create(device, packedAssets(loadAsset));
    let disposed = false;
    return {
      model, kernelTier:'edge-fp32', matrixAttention:false, fusedEncoder:false,
      async predict(rgb) {
        if (disposed) throw Error('GLR session disposed');
        const r = await engine.predict(rgb);
        return checkedGLRResult(r.landmarks, r.variances);
      },
      dispose() { if (!disposed) {engine.destroy();disposed=true;} },
    };
  }
  if (model !== 'glr-large') throw Error('Unsupported GLR model');
  const weightPolicy = options.weightPolicy ?? 'resident';
  if (weightPolicy !== 'resident' && weightPolicy !== 'streamed') throw Error('Unsupported GLR weight policy');
  const resident = weightPolicy === 'resident';
  const tier = resident ? selectMatrixKernel(device.features, device.adapterInfo).tier : 'portable-f32';
  const matrix = tier === 'subgroup-matrix';
  const matrixAttention = matrix && device.limits.maxComputeWorkgroupStorageSize >= 6144 &&
    device.limits.maxStorageBuffersPerShaderStage >= 6;
  const fusionTile = matrix && device.limits.maxComputeWorkgroupStorageSize >= 4096 &&
    device.limits.maxStorageBuffersPerShaderStage >= 5 ? 64 : 0;
  const {NativeGLR} = await import('./engine/glr.js');
  const engine = await NativeGLR.create(device, packedAssets(await verifiedGLRAssets(loadAsset,options.loadVerifiedAsset)), (resident ? 1280 : 256)*1024*1024,
    resident ? 640*1024*1024 : 0, resident, matrix, matrixAttention, fusionTile);
  const capabilities = engine.kernelCapabilities;
  let disposed = false;
  return {
    model, weightPolicy,
    kernelTier: capabilities.sharedMatrix ? 'subgroup-matrix' : capabilities.half ? 'portable-f16' : 'portable-f32',
    matrixAttention: capabilities.matrixAttention,
    fusedEncoder: !!fusionTile && capabilities.sharedMatrix,
    async predict(rgb, progress) {
      if (disposed) throw Error('GLR session disposed');
      const r = await engine.predict(rgb, progress);
      return checkedGLRResult(r.landmarks, r.variances);
    },
    dispose() { if (!disposed) {engine.destroy();disposed=true;} },
  };
}

/** Create the qualified camera-conditioned Large model on a caller-owned device. */
export async function createGMRSession({device, loadAsset, progress}: GMRSessionOptions): Promise<GMRSession> {
  const {NativeGMR} = await import('./engine/gmr.js');
  const {tier} = selectMatrixKernel(device.features, device.adapterInfo);
  const engine = await NativeGMR.create(device, packedAssets(loadAsset), {
    matrix:tier === 'subgroup-matrix', progress,
  });
  let disposed = false;
  return {
    model:'gmr-large', kernelTier:tier,
    async predict(rgb, camera, progress) {
      if (disposed) throw Error('GMR session disposed');
      return engine.predict(rgb, camera, progress);
    },
    dispose() { if (!disposed) {engine.dispose();disposed=true;} },
  };
}
