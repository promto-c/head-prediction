import assert from 'node:assert/strict';
import {readFile,writeFile} from 'node:fs/promises';

const catalog=JSON.parse(await readFile('API-CATALOG.json','utf8'));
const text='# API catalog\n\nGenerated from API-CATALOG.json. Import from the package root.\n\n| Export | Category | Description |\n| --- | --- | --- |\n'+catalog.exports.map(x=>'| `'+x.name+'` | '+x.category+' | '+x.description+' |').join('\n')+'\n\nTypes: '+catalog.types.map(x=>'`'+x+'`').join(', ')+'.\n';
if(process.argv.includes('--check')){
  assert.equal(await readFile('API-CATALOG.md','utf8'),text,'Run npm run catalog:generate');
  const source=await readFile('src/index.ts','utf8');
  // Public types must be explicitly named at the root.
  const types=Array.from(source.matchAll(/\btype\s+(\w+)/g),m=>m[1]).sort();
  assert.deepEqual(types,catalog.types.slice().sort());
}else await writeFile('API-CATALOG.md',text);
