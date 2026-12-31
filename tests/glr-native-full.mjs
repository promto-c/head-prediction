import {experiment,studioFixture,studioModel} from './support/paths.mjs';
import {build} from 'vite';
import assert from 'node:assert/strict';
import {chromium} from 'playwright-core';
import {readFile,mkdtemp,rm,writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
const dir=await mkdtemp(join(tmpdir(),'gnm-glr-'));
const browser=await chromium.launch({executablePath:process.env.CHROME??'/usr/bin/google-chrome',headless:process.env.GNM_HEADED!=="1",args:process.env.GNM_TEST_SOFTWARE==='0'?['--enable-unsafe-webgpu','--enable-features=Vulkan','--enable-dawn-features=vulkan_enable_f16_on_nvidia,allow_unsafe_apis','--use-gl=angle','--use-angle=vulkan','--disable-vulkan-surface','--disable-software-rasterizer']:['--enable-unsafe-webgpu','--enable-unsafe-swiftshader','--use-angle=swiftshader']});
try{
 await build({configFile:false,build:{outDir:dir,emptyOutDir:true,lib:{entry:'tests/smoke/glr-smoke.ts',formats:['es'],fileName:()=> 'smoke.js'}}});
 const page=await browser.newPage();
 await page.route('**/native-smoke.js',async r=>r.fulfill({contentType:'text/javascript',body:await readFile(join(dir,'smoke.js'),'utf8')}));
 await page.route('**/native-fixture/**',async r=>r.fulfill({path:r.request().url().endsWith('/glr-large-reference.json')?(process.env.GNM_REFERENCE??studioFixture('glr-large-reference.json')):r.request().url().endsWith('/glr-embedding/image.bin')&&process.env.GNM_INPUT?process.env.GNM_INPUT:experiment(r.request().url().split('/native-fixture/')[1])}));
 page.on('console',m=>console.log(m.text()));
 if(process.env.GNM_MODEL_ROOT)await page.route('**/models/gnm-v4/**',r=>r.fulfill({path:join(process.env.GNM_MODEL_ROOT,r.request().url().split('/models/')[1])}));
 await page.goto('http://127.0.0.1:7865/');
 const result=await page.evaluate(async ({full,policy,requireHardware,experimentalMatrix,inputU8,repeatCount,matrixAttention,fusionTile})=> (await import('/native-smoke.js')).smoke(full,policy,requireHardware,experimentalMatrix,inputU8,repeatCount,matrixAttention,fusionTile),{full:process.env.GNM_FULL==='1',policy:process.env.GNM_POLICY??'stream',requireHardware:process.env.GNM_TEST_SOFTWARE==='0',experimentalMatrix:process.env.GNM_MATRIX==='1',inputU8:process.env.GNM_INPUT_U8==='1',repeatCount:Number(process.env.GNM_REPEATS??3),matrixAttention:process.env.GNM_MATRIX_ATTENTION==='1',fusionTile:Number(process.env.GNM_FUSION_TILE??0)});
 if(result.gpuProfile&&result.fusionTile===64&&result.adapter.matrixAttention){
  assert.equal(result.gpuProfile['attention-matrix:1026x1026x16x64']?.count,24);
  assert.equal(result.gpuProfile['attention-pack:1026x1026x16x64'],undefined,'Encoder QKV should be packed during projection');
  assert.equal(result.gpuProfile['attention-pack:729x1030x16x64']?.count,8,'Cross-attention still needs its packer');
 }
 if(process.env.GLR_BASELINE){
  const baseline=JSON.parse(await readFile(process.env.GLR_BASELINE,'utf8'));
  assert(baseline.outputHash?.pixels&&baseline.outputHash?.variances,'Missing GLR baseline hashes');
  assert.deepEqual(result.outputHash,baseline.outputHash,'GLR landmarks or variances changed');
 }
 await writeFile(process.env.GNM_RESULT??'/tmp/gnm-native-result.json',JSON.stringify(result));
 console.log(JSON.stringify(result));
 if(!result.pixels.passed||!result.variances.passed)throw Error("Full model parity failed");
}finally{await browser.close();await rm(dir,{recursive:true,force:true});}
