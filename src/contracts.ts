/** Fixed GNM v4 model ABI. Array shapes are per prediction, batch size one.
 * Model asset directories are relative to the caller’s models root.
 */
export const GLR_SIDE = 448;
export const GLR_LANDMARK_COUNT = 729;
export const GMR_SIDE = 252;

export const GLR_EDGE = Object.freeze({
  id: 'glr-edge-xxs',
  cropSize: GLR_SIDE,
  storage: 'fp32',
  assetDirectory: 'gnm-v4/glr-edge/',
  manifests: ['plan.json'] as const,
} as const);
export const GLR_LARGE = Object.freeze({
  id: 'glr-large',
  cropSize: GLR_SIDE,
  storage: 'mixed-fp16-fp32',
  assetDirectory: 'gnm-v4/glr-large/',
  manifests: ['assets.json','glr-encoder/manifest.json', 'glr-latent/manifest.json',
    'glr-landmark/refine-fp16.json', 'glr-landmark/heads.json'] as const,
} as const);
export const GMR_LARGE = Object.freeze({
  id: 'gmr-large',
  cropSize: GMR_SIDE,
  storage: 'mixed-fp16-fp32',
  assetDirectory: 'gnm-v4/gmr-large/',
  manifests: ['manifest.json'] as const,
} as const);

export type GLRModel = typeof GLR_EDGE.id | typeof GLR_LARGE.id;
export type GLRWeightPolicy = 'resident' | 'streamed';
export type PredictionSelection =
  | {model: typeof GLR_EDGE.id}
  | {model: typeof GLR_LARGE.id; weightPolicy?: GLRWeightPolicy}
  | {model: typeof GMR_LARGE.id};

/** Pixel coordinates in the 448×448 crop, 729 interleaved (x,y) pairs. */
export interface GLRResult {
  coordinates: Float32Array;
  /** Variance for each landmark in crop pixel units squared. */
  variances: Float32Array;
}

/** Official camera-conditioned GMR output. All values are Float32. */
export interface GMRResult {
  identity: Float32Array;
  expression: Float32Array;
  /** Four row-major 3×3 rotation matrices. */
  rotations: Float32Array;
  translation: Float32Array;
}

export type PredictionProgress = (stage: string, done: number, total: number) => void;

/** Read a physical asset relative to the model directory, including .safetensors.
 * The caller controls transport, persistence, retry and cancellation.
 */
export type AssetLoader = (path: string) => Promise<ArrayBuffer>;

/** Optional trusted storage reader. The caller guarantees hash-verified,
 * immutable content-addressed bytes for the supplied receipt; on a cache
 * miss it must fetch and verify SHA-256 and size before returning.
 */
export type VerifiedAssetLoader = (path: string, receipt: Readonly<{bytes:number;sha256:string}>) => Promise<ArrayBuffer>;
