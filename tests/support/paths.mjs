import {resolve} from 'node:path';
import {fileURLToPath} from 'node:url';

// Optional hardware fixtures remain in their owner project. Unit tests
// require no Studio checkout or model assets.
export const studioRoot = resolve(process.env.GNM_STUDIO_ROOT ??
  fileURLToPath(new URL('../../../gnm-studio/', import.meta.url)));
export const experiment = (...parts) => resolve(studioRoot, 'experiments', ...parts);
export const studioFixture = name => resolve(studioRoot, 'frontend/tests/fixtures', name);
export const studioModel = (...parts) => resolve(studioRoot, 'frontend/models', ...parts);
