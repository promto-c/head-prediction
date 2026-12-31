import {readFile, readdir, rm} from 'node:fs/promises';
import assert from 'node:assert/strict';

const dir = new URL('../dist/types/', import.meta.url);
for (const file of await readdir(dir)) {
  if (!file.endsWith('.d.ts')) continue;
  const declaration = await readFile(new URL(file, dir), 'utf8');
  assert(!/['"]\.\/engine\//.test(declaration), `Internal engine type leaked into ${file}`);
}
await rm(new URL('engine/', dir), {recursive: true, force: true});
