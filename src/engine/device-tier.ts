import {selectMatrixKernel} from '@bb-studio/gpu-inference/matrix-kernels';

/** Features are negotiated only for the explicit resident/native route.
 * Other existing native modes preserve their original default device.
 */
export function residentNativeFeatures(adapter:Pick<GPUAdapter,'features'|'info'|'limits'>){
 const {tier,requiredFeatures:features}=selectMatrixKernel(adapter.features,adapter.info);
 const matrix=tier==='subgroup-matrix';
 // Preserve the existing portable GLR attention feature negotiation.
 if(!matrix&&adapter.features.has('subgroups'))features.push('subgroups');
 const matrixAttention=matrix&&adapter.limits.maxComputeWorkgroupStorageSize>=6144&&adapter.limits.maxStorageBuffersPerShaderStage>=6;
 return {features,matrix,matrixAttention,tier};
}
