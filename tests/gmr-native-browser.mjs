import {studioFixture,studioModel} from './support/paths.mjs';
// Runs the native GMR model using the same official 12-case fixture as gmr-browser.mjs.
// Isolated Vite + HTTP streaming; no production app/server changes.
import assert from 'node:assert/strict';
import {readFile,writeFile,stat} from 'node:fs/promises';
import {createReadStream} from 'node:fs';
import {resolve,basename} from 'node:path';
import {createServer} from 'vite';
import {chromium} from 'playwright-core';

const assets=resolve(process.env.GMR_NATIVE_ASSETS??(studioModel('gnm-v4','gmr-large')));
const fixture=JSON.parse(await readFile(studioFixture('gmr-camera-reference.json'),'utf8'));
const server=await createServer({configFile:false,server:{host:'127.0.0.1',port:0},plugins:[{name:'native-gmr-fixture',configureServer(server){
server.middlewares.use('/native-gmr/',async(req,res,next)=>{
 try{
  const name=req.url.split('?')[0].replace(/^\//,'');
  if(basename(name)!==name||!(/^[a-z0-9-]+\.safetensors$/.test(name)||name==='manifest.json'))return next();
  const path=resolve(assets,name);
  res.writeHead(200,{'Content-Type':name.endsWith('.json')?'application/json':'application/octet-stream','Content-Length':(await stat(path)).size});
  createReadStream(path).pipe(res);
 }catch(error){res.statusCode=404;res.end(String(error));}
});
}}]});
await server.listen();
const url='http://127.0.0.1:'+server.httpServer.address().port;
let browser;
try{
 browser=await chromium.launch({executablePath:process.env.CHROME??'/usr/bin/google-chrome',headless:process.env.GNM_HEADED!=='1',
  args:['--enable-unsafe-webgpu','--enable-features=Vulkan','--enable-dawn-features=vulkan_enable_f16_on_nvidia,allow_unsafe_apis','--use-gl=angle','--use-angle=vulkan','--disable-vulkan-surface','--disable-software-rasterizer']});
 const page=await browser.newPage();
 page.on('console',m=>console.log(m.type(),m.text()));
 page.on('pageerror',e=>console.error(e));
 const predictionRequests=[];page.on('request',r=>predictionRequests.push(r.url()));
 await page.route('**/gmr-native-probe.html',r=>r.fulfill({contentType:'text/html',body:'<!doctype html><title>Native GMR parity probe</title>'}));
 await page.goto(url+'/gmr-native-probe.html');
 const matrix=process.env.GMR_MATRIX!=='0';
 const adapterTier=process.env.GMR_ADAPTER_TIER;
 const count=Number(process.env.GMR_CASES??fixture.cases.length);
 const repeats=Number(process.env.GMR_REPEATS??0);
 const profile=process.env.GMR_PROFILE==="1";
 const publicRoute=!profile;
 const records=await page.evaluate(async({fixture,matrix,count,repeats,profile,publicRoute,adapterTier})=>{
  const {createNativeGMRSession}=await import('/tests/support/gmr-session.ts');
  const {safeTensorPayload}=await import('/src/engine/safetensors.ts');
  const load=async path=>{const response=await fetch('/native-gmr/'+path);if(!response.ok)throw Error(path);const bytes=await response.arrayBuffer();return path.endsWith('.safetensors')?safeTensorPayload(bytes):bytes;};
  // Restrict feature exposure on the real GPU, without emulating inference.
  // Simulate the Android 64–128 capability report while using lane-independent code.
  if(adapterTier){
   const gpu=navigator.gpu,requestAdapter=gpu.requestAdapter.bind(gpu);
   gpu.requestAdapter=async options=>{
    const adapter=await requestAdapter(options);if(!adapter)return null;
    const features=new Set([...adapter.features].filter(f=>f!=='chromium-experimental-subgroup-matrix'&&(adapterTier!=='portable-f32'||f!=='shader-f16')));
    return new Proxy(adapter,{get(target,key){if(key==='features')return features;if(key==='info')return new Proxy(target.info,{get(info,field){return field==='subgroupMinSize'?64:field==='subgroupMaxSize'?128:field==='subgroupMatrixConfigs'?[]:Reflect.get(info,field,info)}});const value=Reflect.get(target,key,target);return typeof value==='function'?value.bind(target):value;}});
   };
  }
  let s;
  if(publicRoute){
   const {createGMRSession,getPredictionDeviceRequirements}=await import('/dist/index.js');
   const adapter=await navigator.gpu.requestAdapter({powerPreference:'high-performance'});
   if(!adapter||adapter.info.isFallbackAdapter)throw Error('Hardware WebGPU required');
   const {descriptor}=getPredictionDeviceRequirements(adapter,{model:'gmr-large'});
   const device=await adapter.requestDevice(descriptor);
   const start=performance.now();
   try {
    const local=await createGMRSession({device,loadAsset:async path=>{
     const response=await fetch('/native-gmr/'+path);
     if(!response.ok)throw Error(path);
     return response.arrayBuffer();
    }});
    const label=local.kernelTier==='subgroup-matrix'?'subgroup matrix':local.kernelTier==='portable-f16'?'portable FP16 weights':'portable packed FP16 weights';
    s={loadMs:performance.now()-start,adapter:{name:(adapter.info.description||adapter.info.vendor)+' · '+label,software:false},predict:local.predict,dispose:()=>{local.dispose();device.destroy();}};
   }catch(error){device.destroy();throw error;}
  }else s=await createNativeGMRSession(load,{matrix,requireHardware:true,progress:(stage,done,total)=>{if(done===total)console.log('GMR native',stage,done,total);}});
  const metrics=(r,ref)=>{const mapping={'identity.coefficients':'identity','expression.coefficients':'expression','rotations.rotmats':'rotations','translation.camera':'translation'};const result={};
   for(const [refKey,key] of Object.entries(mapping)){const a=r[key],b=ref[refKey];
    if(a.length!==b.length||!a.every(Number.isFinite))throw Error('Invalid '+key);
    const err=Array.from(a,(v,i)=>Math.abs(v-b[i]));result[refKey]={max_abs:Math.max(...err),mean_abs:err.reduce((a,b)=>a+b,0)/a.length,rms:Math.hypot(...err)/Math.sqrt(a.length)};}
   return result;};
  const outputs=r=>Object.fromEntries([['identity.coefficients','identity'],['expression.coefficients','expression'],['rotations.rotmats','rotations'],['translation.camera','translation']].map(([a,b])=>[a,Array.from(r[b])]));
  const rgb=row=>fixture.images[row.image]?Float32Array.from(atob(fixture.images[row.image]),ch=>ch.charCodeAt(0)):Float32Array.from({length:252*252*3},(_,i)=>(i*13+Math.floor(i/3)*7)%256);
  try{
   const cases=[];
   for(const row of fixture.cases.slice(0,count)){
    const image=rgb(row),camera=Float32Array.from(row.camera);
    const t=performance.now(),r=await s.predict(image,camera),ms=performance.now()-t;
    const record={name:row.name,fov:row.fov,ms,metrics:metrics(r,row.outputs),outputs:outputs(r)};
    cases.push(record);console.log('GMR native row',JSON.stringify({...record,outputs:undefined}));
   }
   const timings=[],row=fixture.cases[0],image=rgb(row),camera=Float32Array.from(row.camera);
   for(let i=0;i<repeats;i++){const t=performance.now(),r=await s.predict(image,camera);timings.push({ms:performance.now()-t,metrics:metrics(r,row.outputs)});}
   let gpuProfile;
   if(profile){s.profiling=true;await s.predict(image,camera);s.profiling=false;gpuProfile=await s.collectTimings();}
   return [{publicRoute,adapterTier,gpuProfile,id:'large-weight-fp16',backend:s.adapter.name.includes('subgroup matrix')?'native-shared-matrix':'native-portable',adapter:s.adapter,loadMs:s.loadMs,cases,timings,memory:s.memoryStats}];
  }finally{s.dispose();}
 },{fixture,matrix,count,repeats,profile,publicRoute,adapterTier});
 const record=records[0];
 assert(!predictionRequests.some(url=>/\.onnx(?:$|[?])/.test(url)),'Native GMR must not load ONNX');
 if(adapterTier)assert(record.adapter.name.includes(adapterTier==='portable-f32'?'portable packed FP16':'portable FP16 weights'),JSON.stringify(record.adapter));
 console.log('RESULT',JSON.stringify({...record,cases:record.cases.map(r=>({...r,outputs:undefined}))}));
 if(process.env.GMR_REPORT)await writeFile(process.env.GMR_REPORT,JSON.stringify(records,null,2));
 // Optional same-device regression check, in addition to the LiteRT tolerances.
 if(process.env.GMR_BASELINE){
  const [baseline]=JSON.parse(await readFile(process.env.GMR_BASELINE,'utf8'));
  assert.equal(record.backend,baseline.backend);
  assert(record.cases.length>0&&record.cases.length===baseline.cases.length);
  for(const [i,row] of record.cases.entries()){
   const ref=baseline.cases[i];
   assert.equal(row.name,ref.name);assert.equal(row.fov,ref.fov);
   assert.deepEqual(row.outputs,ref.outputs,row.name+' FOV '+row.fov);
  }
  console.log('Exact GMR outputs matched',record.cases.length);
 }
 // Report the raw outputs even on a failed gate; never silently qualify.
 const limits=[0.06,0.005,0.001,0.0002];
 if(process.env.GMR_REQUIRE_PARITY!=='0')for(const row of record.cases)Object.values(row.metrics).forEach((v,i)=>assert(v.max_abs<=limits[i],JSON.stringify({name:row.name,metrics:row.metrics})));
}finally{if(browser)await browser.close();await server.close();}
