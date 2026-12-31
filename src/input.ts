import {GLR_SIDE, GLR_LANDMARK_COUNT, GMR_SIDE, type GLRResult} from './contracts.js';

function validRGB(rgb: Float32Array): boolean {
  if (!(rgb instanceof Float32Array)) return false;
  // The interval excludes NaN and infinities, allowing fractional intensities.
  for (let i = 0; i < rgb.length; i++) {
    const x = rgb[i];
    if (!(x >= 0 && x <= 255)) return false;
  }
  return true;
}

/** RGB, interleaved row-major 448×448, raw [0, 255] Float32. */
export function validateGLRInput(rgb: Float32Array): void {
  if (!(rgb instanceof Float32Array) || rgb.length !== GLR_SIDE * GLR_SIDE * 3)
    throw Error('Expected 448x448 RGB float32 image');
  if (!validRGB(rgb)) throw Error('Invalid GLR RGB intensity');
}

/** RGB, interleaved row-major 252×252, raw [0, 255] Float32.
 * Camera intrinsics are a row-major crop-space 3×3 Float32 matrix.
 */
export function validateGMRInput(rgb: Float32Array, camera: Float32Array): void {
  if (!(rgb instanceof Float32Array) || rgb.length !== GMR_SIDE * GMR_SIDE * 3 ||
      !(camera instanceof Float32Array) || camera.length !== 9 ||
      !camera.every(Number.isFinite) || camera[0] <= 0 || camera[4] <= 0 ||
      !validRGB(rgb))
    throw Error('Invalid camera-conditioned GMR input');
}

/** @internal */
export function checkedGLRResult(landmarks: Float32Array, variances: Float32Array): GLRResult {
  if (landmarks.length !== GLR_LANDMARK_COUNT * 2 || variances.length !== GLR_LANDMARK_COUNT ||
      !landmarks.every(Number.isFinite) || !variances.every(Number.isFinite))
    throw Error('Invalid GLR prediction output');
  return {coordinates: landmarks, variances};
}
