import type {AssetLoader} from './contracts.js';
import {safeTensorPayload} from './engine/safetensors.js';
import type {AssetLoader as PackedLoader} from './engine/glr.js';

/** Fetch physical model files relative to an explicit directory URL. */
export function createFetchAssetLoader(base: string | URL): AssetLoader {
  const root = new URL(base, typeof location === 'undefined' ? undefined : location.href);
  if (!root.pathname.endsWith('/')) root.pathname += '/';
  return async path => {
    const url = new URL(path, root);
    if (url.origin !== root.origin || !url.pathname.startsWith(root.pathname))
      throw Error('Model asset path escapes its directory');
    const response = await fetch(url);
    if (!response.ok) throw Error('Model asset unavailable: ' + path + ' (' + response.status + ')');
    return response.arrayBuffer();
  };
}

/** @internal
 * Read the physical SafeTensors payload after validating its container.
 */
export function packedAssets(load: AssetLoader): PackedLoader {
  return async path => path.endsWith('.safetensors')
    ? safeTensorPayload(await load(path))
    : load(path);
}
