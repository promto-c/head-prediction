import {test} from 'node:test';
import assert from 'node:assert/strict';
import {build} from 'vite';
import {mkdtemp,rm,readFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {pathToFileURL} from 'node:url';

const dir=await mkdtemp(join(tmpdir(),'gnm-native-allocator-'));
await build({configFile:false,build:{outDir:dir,emptyOutDir:true,lib:{
 entry:{allocator:'src/engine/allocator.ts',tier:'src/engine/device-tier.ts',attention:'src/engine/attention-matrix.ts',glrProjection:'src/engine/glr-encoder-projection.ts',cache:'src/engine/cache.ts',matmul:'src/engine/matmul.ts',safetensors:'src/engine/safetensors.ts',glrAssets:'src/engine/glr-assets.ts'},formats:['es'],fileName:(_format,name)=>name+'.mjs'
}}});
const {TensorAllocator}=await import(pathToFileURL(join(dir,'allocator.mjs')));
const {residentNativeFeatures}=await import(pathToFileURL(join(dir,'tier.mjs')));
const {matrixAttentionLayout}=await import(pathToFileURL(join(dir,'attention.mjs')));
const {GLREncoderProjection}=await import(pathToFileURL(join(dir,'glrProjection.mjs')));
const {pipelinedLoader}=await import(pathToFileURL(join(dir,'cache.mjs')));
const {MatrixMultiply}=await import(pathToFileURL(join(dir,'matmul.mjs')));
const {safeTensorPayload}=await import(pathToFileURL(join(dir,'safetensors.mjs')));
const {verifiedGLRAssets,validateGLRManifest,validateShardPayload}=await import(pathToFileURL(join(dir,'glrAssets.mjs')));
await rm(dir,{recursive:true,force:true});

globalThis.GPUBufferUsage={STORAGE:1,COPY_SRC:2,COPY_DST:4,QUERY_RESOLVE:8,MAP_READ:16,UNIFORM:32};
globalThis.GPUMapMode={READ:1};

test('read-ahead is bounded, handles skipped resident shards and propagates early failures',async()=>{
 const calls=[],shards=[0,1,2,3,4,5,6];
 const read=pipelinedLoader(shards,async i=>{
  calls.push(i);
  if(i===3)throw Error('bad shard');
  return i;
 },4);
 assert.equal(await read(0),0);
 assert.deepEqual(calls,[0,1,2,3]);
 assert.equal(await read(2),2);
 assert.deepEqual(calls,[0,1,2,3,4,5]);
 await assert.rejects(read(3),/bad shard/);
 assert.deepEqual(calls,shards);
 const serial=pipelinedLoader(shards,async i=>calls.push(i),1);
 await serial(0);
 assert.deepEqual(calls,[...shards,0]);
});

function fakeDevice({matrix=false,storage=16384}={}){
 let compiled=0,syncCompiled=0,fail=false,failBuffer=false;
 const buffers=[],queries=[];
 const features=new Set(matrix?['shader-f16','subgroups','chromium-experimental-subgroup-matrix']:[]);
 const adapterInfo=matrix?{subgroupMinSize:32,subgroupMaxSize:32,subgroupMatrixConfigs:[
  {M:16,N:16,K:16,componentType:'f16',resultComponentType:'f32'}
 ]}:{};
 return {
  features,adapterInfo,info:adapterInfo,
  limits:{maxBufferSize:1<<20,maxStorageBufferBindingSize:1<<20,maxComputeWorkgroupStorageSize:storage,maxStorageBuffersPerShaderStage:8,maxComputeWorkgroupsPerDimension:65535},
  stats:()=>({compiled,syncCompiled,buffers,queries}),setFail:()=>{fail=true;},setFailBuffer:()=>{failBuffer=true;},
  createShaderModule:({code})=>({code}),
  createComputePipelineAsync:async({compute})=>{
   compiled++;if(fail){fail=false;throw Error('compile failed');}
   return {code:compute.module.code,id:compiled};
  },
  createComputePipeline:({compute})=>({code:compute.module.code,id:++syncCompiled}),
  createQuerySet:()=>{const q={destroyed:0,destroy(){this.destroyed++;}};queries.push(q);return q;},
  createBuffer:({size,usage})=>{
   if(failBuffer){failBuffer=false;throw Error('allocation failed');}
   const bytes=new ArrayBuffer(size);
   const b={size,usage,destroyed:0,destroy(){this.destroyed++;},getMappedRange:()=>bytes,unmap(){},async mapAsync(){}};
   buffers.push(b);return b;
  },
 };
}

test('layer commands stay in order and failed batches leave no pending work',()=>{
 const device=fakeDevice(),a=new TensorAllocator(device,64);
 const calls=[];
 device.queue={submit:commands=>calls.push([...commands])};
 a.submit('input');
 const output=a.batch(()=>{
  a.submit('norm');
  a.submit('projection');
  assert.equal(calls.length,1);
  return 'result';
 });
 assert.equal(output,'result');
 assert.throws(()=>a.batch(()=>{
  a.submit('abandoned');
  throw Error('bad layer');
 }),/bad layer/);
 a.submit('readback');
 assert.deepEqual(calls,[['input'],['norm','projection'],['readback']]);
 a.destroy();
});

test('a layer shares a compute pass until a copy, trim or profiling boundary',()=>{
 const device=fakeDevice({matrix:true}),a=new TensorAllocator(device,64,true);
 const calls=[];
 device.queue={submit:commands=>calls.push([...commands])};
 device.createCommandEncoder=()=>{
  const work=[];
  let ended=false;
  return {
   beginComputePass:()=>({dispatchWorkgroups:n=>work.push(n),end(){ended=true;}}),
   finish(){assert(ended);return work;},
  };
 };
 const dispatch=n=>a.compute('kernel',pass=>pass.dispatchWorkgroups(n));
 a.batch(()=>{
  dispatch(1);dispatch(2);
  a.submit('copy');
  dispatch(3);
  a.trim();
  assert.deepEqual(calls,[[[1,2],'copy',[3]]]);
  dispatch(4);
 });
 assert.throws(()=>a.batch(()=>{
  dispatch(5);
  throw Error('cancelled');
 }),/cancelled/);
 dispatch(6);
 a.profiling=true;
 a.batch(()=>{dispatch(7);dispatch(8);});
 assert.deepEqual(calls,[[[1,2],'copy',[3]],[[4]],[[6]],[[7],[8]]]);
 assert.equal(device.stats().queries.length,2);
 a.destroy();
 const portable=new TensorAllocator(device,64);
 portable.batch(()=>{
  portable.compute('first',pass=>pass.dispatchWorkgroups(9));
  portable.compute('second',pass=>pass.dispatchWorkgroups(10));
 });
 assert.deepEqual(calls.at(-1),[[9],[10]]);
 portable.destroy();
});

test('GLR reuses projections and layouts by shape, offset and epilogue, rebinding weights each time',()=>{
 const device=fakeDevice({matrix:true}),a=new TensorAllocator(device,1<<20,true);
 const encoder=new GLREncoderProjection(a,64);
 const weights=[],shaders=[];
 let layouts=0;
 a.pipelineSync=code=>{
  shaders.push(code);
  return {getBindGroupLayout(){return ++layouts;}};
 };
 device.createBindGroup=({entries})=>weights.push(entries[1].resource.buffer);
 a.compute=(_label,record)=>record({setPipeline(){},setBindGroup(){},dispatchWorkgroups(){}});
 const input={size:128*64*2};
 const run=(rows,offset=0,extra={})=>{
  const buffer={size:64*64*2+offset},bias={size:64*4};
  const weight={format:'fp16',rows:64,columns:64,offset,buffer};
  const [out]=encoder.runMany(input,rows,[{weight,bias,...extra}]);
  assert.equal(weights.at(-1),buffer);
  a.release(out);
 };
 run(64);run(64);run(65);run(64,4);run(64,0,{gelu:true});run(64,0,{residual:{size:64*64*4}});
 assert.equal(shaders.length,5);
 assert.equal(new Set(shaders).size,5);
 assert.equal(layouts,5);
 a.destroy();
});

test('packed GLR projections require three matching heads and allocate padded FP16 rows',()=>{
 const device=fakeDevice({matrix:true}),a=new TensorAllocator(device,1<<20,true,true);
 const encoder=new GLREncoderProjection(a,64);
 const input={size:192*64*2},weight={format:'fp16',rows:64,columns:128,offset:0,buffer:{size:64*128*2}};
 const q={weight,bias:{size:128*4}};
 let dispatches=0;
 a.bind=()=>({});
 a.compute=(_label,record)=>record({setPipeline(){},setBindGroup(){},dispatchWorkgroups(x,y){
  assert.deepEqual([x,y],[2,3]);dispatches++;
 }});
 assert.throws(()=>encoder.runMany(input,130,[q,q],true),/Invalid GLR attention/);
 assert.throws(()=>encoder.runMany(input,130,[q,q,{...q,gelu:true}],true),/Invalid GLR attention/);
 assert.throws(()=>encoder.runMany(input,130,[q,q,{...q,weight:{...weight,columns:64}}],true),/Invalid GLR attention/);
 const outputs=encoder.runMany(input,130,[q,q,q],true);
 assert.equal(dispatches,3);
 assert.equal(device.stats().syncCompiled,1);
 assert.deepEqual(outputs.map(b=>b.size),Array(3).fill(192*128*2));
 a.destroy();
});

test('trimming buffers or evicting uniforms submits pending users before destruction',()=>{
 const device=fakeDevice(),a=new TensorAllocator(device,64);
 const calls=[];
 device.queue={submit:commands=>{
  for(const b of commands)assert.equal(b.destroyed,0);
  calls.push([...commands]);
 }};
 const first=a.acquire(16),uniform=a.uniform(Uint32Array.of(0));
 a.batch(()=>{
  a.submit(first);
  a.release(first);
  const large=a.acquire(64);
  assert.equal(first.destroyed,1);
  a.submit(uniform);
  for(let i=1;i<=128;i++)a.uniform(Uint32Array.of(i));
  assert.equal(uniform.destroyed,1);
  a.submit(large);
 });
 assert.equal(calls.length,3);
 assert.equal(calls[0][0],first);
 assert.equal(calls[1][0],uniform);
 a.destroy();
});

test('operator uniforms retain exact bits, reuse identical values and evict old shapes',()=>{
 const device=fakeDevice(),a=new TensorAllocator(device,1024);
 const words=Uint32Array.of(326,1024,0,0x358637bd);
 const first=a.uniform(words);
 assert.equal(a.uniform(words.slice()),first);
 words[3]++;
 assert.notEqual(a.uniform(words),first);
 assert.equal(new Uint32Array(first.getMappedRange())[3],0x358637bd);
 for(let i=0;i<127;i++)a.uniform(Uint32Array.of(i,1024,0,0));
 assert.equal(first.destroyed,1);
 a.destroy();
 assert(device.stats().buffers.every(b=>b.destroyed===1));
});

test('output heads share one readback and transfer independently, including odd lengths',async()=>{
 const device=fakeDevice(),a=new TensorAllocator(device,1024);
 let submits=0;
 device.createCommandEncoder=()=>({
  copyBufferToBuffer(src,from,dst,to,size){
   new Uint8Array(dst.getMappedRange(),to,size).set(new Uint8Array(src.getMappedRange(),from,size));
  },
  finish(){return {};}
 });
 device.queue={submit(){submits++;}};
 const expected=[Float32Array.of(1,2,3),Float32Array.of(4),Float32Array.of(5,6)];
 const inputs=expected.map(v=>({size:v.byteLength,getMappedRange:()=>v.buffer}));
 const actual=await a.readOutputs(inputs);
 assert.deepEqual(actual,expected);
 assert.equal(submits,1);
 structuredClone(actual[0],{transfer:[actual[0].buffer]});
 assert.deepEqual(actual.slice(1),expected.slice(1));
 assert.equal(device.stats().buffers[0].destroyed,1);
 const create=device.createBuffer;
 device.createBuffer=options=>{
  const read=create(options);
  read.mapAsync=async()=>{throw Error('readback failed');};
  return read;
 };
 await assert.rejects(a.readOutputs(inputs),/readback failed/);
 assert.equal(device.stats().buffers[1].destroyed,1);
 a.destroy();
});

test('native sessions reuse in-flight pipelines; failed compilations are retryable',async()=>{
 const device=fakeDevice();
 const a=new TensorAllocator(device,1024);
 const [x,y]=await Promise.all([a.pipeline('same'),a.pipeline('same')]);
 assert.equal(x,y);assert.equal(device.stats().compiled,1);
 device.setFail();await assert.rejects(a.pipeline('retry'),/compile failed/);
 assert.equal((await a.pipeline('retry')).code,'retry');
 const c=a.pipelineSync('static'),d=a.pipelineSync('static');assert.equal(c,d);
 assert.equal(device.stats().syncCompiled,1);
 assert.equal(device.stats().compiled,3);
 a.destroy();
});

test('resource pool preserves buffer size/reuse and owns only its buffers',()=>{
 const device=fakeDevice();const a=new TensorAllocator(device,64);
 const first=a.acquire(7);assert.equal(first.size,8);
 a.release(first);assert.equal(a.acquire(8),first);
 a.release(first);assert.throws(()=>a.release(first),/already released/);
 assert.deepEqual(a.stats,{peakReservedBytes:8,reservedBytes:8,liveBytes:0});
 const large=a.acquire(64);assert.equal(first.destroyed,1);
 assert.throws(()=>a.acquire(4),/budget exceeded/);
 a.destroy();assert.equal(large.destroyed,1);
 assert.equal(a.stats.reservedBytes,0);
});

test('matrix is opt-in, capability checked, and attention obeys workgroup storage limit',()=>{
 const unsupported=new TensorAllocator(fakeDevice(),64,true,true);
 assert.equal(unsupported.sharedMatrix,false);assert.equal(unsupported.matrixAttention,false);
 const device=fakeDevice({matrix:true});
 const disabled=new TensorAllocator(device,64);
 assert.equal(disabled.sharedMatrix,false);assert.equal(disabled.matrixAttention,false);
 const enabled=new TensorAllocator(device,64,true,true);
 assert.equal(enabled.sharedMatrix,true);assert.equal(enabled.matrixAttention,true);
 const limited=new TensorAllocator(fakeDevice({matrix:true,storage:4096}),64,true,true);
 assert.equal(limited.sharedMatrix,true);assert.equal(limited.matrixAttention,false);
 for(const a of [unsupported,disabled,enabled,limited])a.destroy();
});

test('resident feature negotiation and padded attention enforce resource limits',()=>{
 const no=fakeDevice(), yes=fakeDevice({matrix:true});
 assert.deepEqual(residentNativeFeatures(no),{features:[],matrix:false,matrixAttention:false,tier:'portable-f32'});
 const tier=residentNativeFeatures(yes);assert.equal(tier.matrix,true);assert.equal(tier.matrixAttention,true);
 assert(tier.features.includes('chromium-experimental-subgroup-matrix'));
 const limits={maxBufferSize:1<<25,maxStorageBufferBindingSize:1<<25,maxComputeWorkgroupsPerDimension:65535};
 const shape=matrixAttentionLayout(1026,1030,16,limits);
 assert.deepEqual(shape,{qBytes:1040*16*128,kvBytes:1088*16*128,dispatch:1088*4});
 assert.deepEqual(matrixAttentionLayout(1026,1026,16,limits),{qBytes:1088*16*128,kvBytes:1088*16*128,dispatch:1088*4});
 assert.equal(matrixAttentionLayout(1026,1030,16,{...limits,maxComputeWorkgroupsPerDimension:4000}),null);
 assert.equal(matrixAttentionLayout(1026,1030,16,{...limits,maxStorageBufferBindingSize:1<<20}),null);
});

test('profiling releases timing resources when pass or readback allocation fails',async()=>{
 const device=fakeDevice(),a=new TensorAllocator(device,1024);a.profiling=true;
 device.setFailBuffer();assert.throws(()=>a.beginPass({beginComputePass(){throw Error('unreachable');}},'first'),/allocation failed/);
 assert.equal(device.stats().queries[0].destroyed,1);
 a.beginPass({beginComputePass(){return {}; }},'second');
 device.setFailBuffer();await assert.rejects(a.collectTimings(),/allocation failed/);
 assert.equal(device.stats().queries[1].destroyed,1);
 assert.equal(device.stats().buffers[0].destroyed,1);a.destroy();
});

test('GLR fused projections require shared FP16 matrix, padded activations, and valid binding sizes',()=>{
 const make=(matrix=true,storage=4096)=>new GLREncoderProjection({sharedMatrix:matrix,device:fakeDevice({matrix,storage})},64);
 const rows=33,k=64,n=64,input={size:64*k*2};
 const weight={format:'fp16',rows:k,columns:n,offset:0,buffer:{size:k*n*2}};
 const request={weight,bias:{size:n*4},residual:{size:rows*n*4}};
 const fusion=make();
 assert(fusion.eligible(rows,input,[request]));
 const partial={weight,bias:request.bias};
 assert(!fusion.eligible(65,{size:96*k*2},[partial]));
 assert(fusion.eligible(65,{size:128*k*2},[partial]));
 assert(!make(false).eligible(rows,input,[request]));
 assert(!make(true,2048).eligible(rows,input,[request]));
 assert(!fusion.eligible(rows,{size:rows*k*2},[request]));
 assert(!fusion.eligible(rows,input,[{...request,weight:{...weight,format:'fp32'}}]));
 assert(!fusion.eligible(rows,input,[{...request,weight:{...weight,offset:4}}]));
 assert(!fusion.eligible(rows,input,[{...request,bias:{size:n*4-4}}]));
 assert(!fusion.eligible(rows,input,[{...request,residual:{size:rows*n*4-4}}]));
 assert(!fusion.eligible(rows,input,[{...request,gelu:true}]));
 assert(!fusion.eligible(rows,input,[{...request,weight:{...weight,columns:32}}]));
});

test('matrix creation compiles only the supported portable floating-point kernels',async()=>{
 const device=fakeDevice(),a=new TensorAllocator(device,1024);
 const mm=await MatrixMultiply.create(a);
 assert.equal(device.stats().compiled,3);
 await MatrixMultiply.create(a);
 assert.equal(device.stats().compiled,3,'pipeline cache reused');
 const input={size:16},buffer={size:16};
 for(const format of ['nf4','int8','unknown'])assert.throws(
  ()=>mm.run(input,1,{buffer,rows:1,columns:1,offset:0,format}),
  /Unsupported matrix weight format/);
 assert.equal(device.stats().buffers.length,0);
 a.destroy();
});

test('packed checkpoint reader accepts F16/F32 only',()=>{
 const make=(dtype,width)=>{
  const header=JSON.stringify({__metadata__:{layout:'gnm-native-webgpu-v1'},
    weights:{dtype,shape:[2],data_offsets:[0,2*width]}});
  const bytes=new TextEncoder().encode(header.padEnd(Math.ceil(header.length/8)*8,' '));
  const buffer=new ArrayBuffer(8+bytes.length+2*width);
  new DataView(buffer).setBigUint64(0,BigInt(bytes.length),true);
  new Uint8Array(buffer,8,bytes.length).set(bytes);
  return buffer;
 };
 assert.equal(safeTensorPayload(make('F16',2)).byteLength,4);
 assert.equal(safeTensorPayload(make('F32',4)).byteLength,8);
 assert.throws(()=>safeTensorPayload(make('U8',1)),/Invalid Native SafeTensors tensor/);
});


test('trusted GLR inventory rejects replaced streamed bytes even after prior success',async()=>{
 const fixture=async file=>Uint8Array.from(await readFile(new URL('./fixtures/'+file,import.meta.url))).buffer;
 const inventory=await fixture('glr-assets.json'),heads=await fixture('glr-heads.json');
 let replace=false;
 const load=await verifiedGLRAssets(async path=>{
  if(path==='assets.json')return inventory.slice(0);
  const data=heads.slice(0);if(replace)new Uint8Array(data)[0]^=1;
  return data;
 });
 assert.deepEqual(await load('glr-landmark/heads.json'),heads);
 replace=true;
 await assert.rejects(load('glr-landmark/heads.json'),/integrity failure/);
 await assert.rejects(load('../unknown'),/Unknown GLR Large asset/);
 const bad=inventory.slice(0);new Uint8Array(bad)[0]^=1;
 await assert.rejects(verifiedGLRAssets(async()=>bad),/inventory integrity failure/);
});
test('GLR manifest shape, precision, names, offsets and payload bounds are checked',async()=>{
 const heads=JSON.parse(await readFile(new URL('./fixtures/glr-heads.json',import.meta.url),'utf8'));
 const blocks=JSON.parse(await readFile(new URL('./fixtures/glr-encoder.json',import.meta.url),'utf8'));
 validateGLRManifest('glr-landmark/heads.json',heads);
 validateGLRManifest('glr-encoder/manifest.json',blocks);
 for(const corrupt of [m=>m.pop(),m=>m[0].file='other.safetensors',m=>m[0].weights.q[0].shape=[1024,1000],m=>m[0].weights.q[0].format='fp32',m=>m[0].weights.k[0].offset=0]){
  const bad=structuredClone(blocks);corrupt(bad);
  assert.throws(()=>validateGLRManifest('glr-encoder/manifest.json',bad),/Invalid GLR Large/);
 }
 assert.throws(()=>validateShardPayload([{offset:0,bytes:4}],8),/payload size/);
});

test('verified asset reader receives immutable expected receipt and enforces returned size',async()=>{
 const inventory=Uint8Array.from(await readFile(new URL('./fixtures/glr-assets.json',import.meta.url))).buffer;
 const heads=Uint8Array.from(await readFile(new URL('./fixtures/glr-heads.json',import.meta.url))).buffer;
 const expected=JSON.parse(new TextDecoder().decode(inventory)).files['glr-landmark/heads.json'];
 let badSize=false;
 const load=await verifiedGLRAssets(async path=>{assert.equal(path,'assets.json');return inventory;},async(path,receipt)=>{
  assert.equal(path,'glr-landmark/heads.json');assert.deepEqual(receipt,expected);assert(Object.isFrozen(receipt));
  return badSize?heads.slice(1):heads.slice(0);
 });
 assert.deepEqual(await load('glr-landmark/heads.json'),heads);
 badSize=true;await assert.rejects(load('glr-landmark/heads.json'),/integrity failure/);
});
