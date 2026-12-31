import {selectMatrixKernel, type MatrixKernelTier} from '@bb-studio/gpu-inference/matrix-kernels';
import type {PredictionSelection} from './contracts.js';
import {residentNativeFeatures} from './engine/device-tier.js';

export interface PredictionDeviceRequirements {
  descriptor: GPUDeviceDescriptor;
  kernelTier: MatrixKernelTier | 'edge-fp32';
  matrixAttention: boolean;
}

/** Request the returned descriptor on the adapter before creating a session.
 * This is capability negotiation only; no model files or GPU allocations.
 */
export function getPredictionDeviceRequirements(
  adapter: Pick<GPUAdapter, 'features' | 'info' | 'limits'>,
  selection: PredictionSelection,
): PredictionDeviceRequirements {
  switch (selection.model) {
    case 'glr-edge-xxs':
      return {descriptor: {}, kernelTier: 'edge-fp32', matrixAttention: false};
    case 'glr-large':
      if (selection.weightPolicy === 'streamed')
        return {descriptor: {}, kernelTier: 'portable-f32', matrixAttention: false};
      if (selection.weightPolicy !== undefined && selection.weightPolicy !== 'resident')
        throw Error('Unsupported GLR weight policy');
      {
        const featurePlan = residentNativeFeatures(adapter);
        return {
          descriptor: {
            requiredFeatures: featurePlan.features,
            requiredLimits: featurePlan.matrixAttention ? {maxComputeWorkgroupStorageSize: 6144} : {},
          },
          kernelTier: featurePlan.tier,
          matrixAttention: featurePlan.matrixAttention,
        };
      }
    case 'gmr-large': {
      const {tier, requiredFeatures} = selectMatrixKernel(adapter.features, adapter.info);
      return {descriptor: {requiredFeatures}, kernelTier: tier, matrixAttention: false};
    }
    default:
      throw Error('Unsupported GNM prediction model');
  }
}
