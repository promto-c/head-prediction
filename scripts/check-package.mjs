import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {mkdtemp,readFile,writeFile,cp,rm,readdir} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {resolve,join} from 'node:path';
const dir=await mkdtemp(join(tmpdir(),'head-prediction-consumer-'));
try {
  const [pack]=JSON.parse(execFileSync('npm',['pack','--json','--pack-destination',dir],{encoding:'utf8'}));
  assert(pack.files.some(f=>f.path==='dist/index.js'));
  assert(pack.files.some(f=>f.path==='dist/types/index.d.ts'));
  assert(!pack.files.some(f=>/^(src|tests|tools|dist\/types\/engine)\/|\.(safetensors|onnx|bin|tflite|wgsl)$/.test(f.path)));
  assert(pack.files.some(f=>f.path==='LICENSE'));
  assert(pack.files.some(f=>f.path==='NOTICE'));
  const tgz=join(dir,pack.filename);
  const consumer=join(dir,'consumer');
  await cp('examples',consumer,{recursive:true});
  await writeFile(join(consumer,'package.json'),JSON.stringify({name:'head-prediction-consumer',private:true,type:'module',dependencies:{'@bb-studio/head-prediction':'file:'+tgz}}));
  execFileSync('npm',['install','--ignore-scripts','--registry=https://registry.npmjs.org'],{cwd:consumer,stdio:'inherit'});
  const installed=join(consumer,'node_modules','@bb-studio','head-prediction','dist');
  const metadata=JSON.parse(await readFile(join(installed,'..','package.json'),'utf8'));
  assert.equal(metadata.license,'Apache-2.0');
  assert.notEqual(metadata.private,true);
  assert.equal(metadata.publishConfig.access,'public');
  for(const path of await readdir(installed,{recursive:true})){
    if(!path.endsWith('.js'))continue;
    const code=await readFile(join(installed,path),'utf8');
    assert(!/wgsl-text:(?:\/|[A-Za-z]:)/.test(code),'Absolute WGSL source path in '+path);
    assert(!/\/home\/[^/]+\/|\/Users\/[^/]+\/|hf_[A-Za-z0-9]{25,}/.test(code),'Private path or credential in '+path);
  }
  const catalog=JSON.parse(await readFile('API-CATALOG.json','utf8'));
  await writeFile(join(consumer,'check.mjs'),`
import assert from 'node:assert/strict';
import * as api from '@bb-studio/head-prediction';
assert.deepEqual(Object.keys(api).sort(),${JSON.stringify(catalog.exports.map(x=>x.name).sort())});
assert.equal(api.GLR_EDGE.id,'glr-edge-xxs');
await assert.rejects(import('@bb-studio/head-prediction/engine'), e=>e.code==='ERR_PACKAGE_PATH_NOT_EXPORTED');
console.log('Clean consumer imports exact public root without GPU access');
`);
  execFileSync(process.execPath,['check.mjs'],{cwd:consumer,stdio:'inherit'});
  const tsc=resolve('node_modules/typescript/bin/tsc');
  for(const mode of ['Bundler','NodeNext']){
    await writeFile(join(consumer,'tsconfig.json'),JSON.stringify({compilerOptions:{target:'ES2022',module:mode==='Bundler'?'ESNext':'NodeNext',moduleResolution:mode,strict:true,lib:['ES2022','DOM'],noEmit:true},include:['predict.ts']}));
    execFileSync(process.execPath,[tsc,'-p','tsconfig.json'],{cwd:consumer,stdio:'inherit'});
  }
  console.log('Packed consumer examples typecheck (Bundler and NodeNext); root only, no models or raw imports; compressed bytes:',pack.size);
}finally{await rm(dir,{recursive:true,force:true});}
