import {studioFixture,studioModel} from './support/paths.mjs';
import {build} from 'vite';
import {chromium} from 'playwright-core';
import {mkdtemp,readFile,rm,writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join,resolve} from 'node:path';
import assert from 'node:assert/strict';
const dir=await mkdtemp(join(tmpdir(),'gnm-edge-'));
let browser;
try{
 await build({configFile:false,build:{outDir:dir,lib:{entry:'src/index.ts',formats:['es'],fileName:()=> 'edge.js'}}});
 browser=await chromium.launch({executablePath:'/usr/bin/google-chrome',headless:true,args:['--enable-unsafe-webgpu','--enable-features=Vulkan','--enable-dawn-features=vulkan_enable_f16_on_nvidia,allow_unsafe_apis','--use-gl=angle','--use-angle=vulkan','--disable-vulkan-surface','--disable-software-rasterizer']});
 const page=await browser.newPage();
 await page.route('**/edge-native.js',r=>r.fulfill({path:join(dir,'edge.js'),contentType:'text/javascript'}));
 await page.route('**/edge-assets/*',r=>r.fulfill({path:resolve((process.env.GNM_EDGE_ASSETS??studioModel('gnm-v4','glr-edge'))+'/'+r.request().url().split('/').at(-1))}));
 if(process.env.GNM_EDGE_INPUT)await page.route('**/edge-input.bin',r=>r.fulfill({path:process.env.GNM_EDGE_INPUT}));
 await page.route('http://127.0.0.1:7865/',r=>r.fulfill({body:'<!doctype html><title>Edge qualification</title>',contentType:'text/html'}));
 await page.goto('http://127.0.0.1:7865/');
 page.on('console',m=>console.log(m.text()));
 const result=await page.evaluate(async({real})=>{
  let a;for(let i=0;i<4&&!a;i++){a=await navigator.gpu.requestAdapter();if(!a)await new Promise(r=>setTimeout(r,500));}
  if(!a||a.info.isFallbackAdapter)throw Error('Hardware GPU required');
  const d=await a.requestDevice();d.pushErrorScope('validation');
  const {createGLRSession}=await import('/edge-native.js');
  const start=performance.now();const engine=await createGLRSession({device:d,model:'glr-edge-xxs',loadAsset:async path=>(await fetch('/edge-assets/'+path)).arrayBuffer()});
  const loadMs=performance.now()-start;
  const image=real?Float32Array.from(new Uint8Array(await(await fetch('/edge-input.bin')).arrayBuffer())):Float32Array.from({length:448*448*3},(_,i)=>(i*13+Math.floor(i/3)*7)%256);
  const times=[];let output;
  for(let i=0;i<9;i++){const t=performance.now();output=await engine.predict(image);times.push(performance.now()-t);}
  const error=await d.popErrorScope();if(error)throw Error(error.message);
  const result={adapter:a.info.vendor,loadMs,times,landmarks:Array.from(output.coordinates),variances:Array.from(output.variances)};
  engine.dispose();d.destroy();return result;
 },{real:!!process.env.GNM_EDGE_INPUT});
 const expected=JSON.parse(await readFile(process.env.GNM_EDGE_REFERENCE??studioFixture('glr-edge-reference.json'),'utf8'));
 for(const [a,b] of [['landmarks','landmarks_pixel'],['variances','landmarks_variances']]){
  const ref=expected[b].flat(Infinity);assert.equal(ref.length,result[a].length);
  let max=0,sq=0,passed=true;for(let i=0;i<ref.length;i++){const e=Math.abs(ref[i]-result[a][i]);max=Math.max(max,e);sq+=e*e;passed&&=Number.isFinite(e)&&e<=.2+.004*Math.abs(ref[i]);}
  result[a+'Error']={max,rms:Math.sqrt(sq/ref.length),passed};
 }
 await writeFile(process.env.GNM_EDGE_RESULT??'/tmp/gnm-edge-native-result.json',JSON.stringify(result));
 console.log(JSON.stringify({...result,landmarks:undefined,variances:undefined}));
 assert(result.landmarksError.passed&&result.variancesError.passed);
} finally{await browser?.close();await rm(dir,{recursive:true,force:true});}
