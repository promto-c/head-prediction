/** Real-hardware regression of the FP16 weight / FP32 output matrix kernel.
 * Run: DISPLAY=:1 node tests/matmul-f16-matrix.mjs
 */
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {chromium} from 'playwright-core';

const code=await readFile(new URL('../src/kernels/matmul-f16-matrix.wgsl',import.meta.url),'utf8');
const browser=await chromium.launch({executablePath:process.env.CHROME??'/usr/bin/google-chrome',headless:false,args:[
 '--window-position=-10000,-10000','--enable-unsafe-webgpu','--enable-features=Vulkan','--enable-dawn-features=vulkan_enable_f16_on_nvidia'
]});
try{
 const page=await browser.newPage();
 await page.goto(new URL('/openapi.json',process.env.GNM_TEST_URL??'http://127.0.0.1:7865/').href);
 const result=await page.evaluate(async code=>{
  const adapter=await navigator.gpu.requestAdapter();
  if(!adapter||adapter.info.isFallbackAdapter)throw Error('Hardware WebGPU required');
  const device=await adapter.requestDevice({requiredFeatures:['shader-f16','chromium-experimental-subgroup-matrix']});
  try{
   const module=device.createShaderModule({code,label:'matmul-f16-matrix'});
   const messages=(await module.getCompilationInfo()).messages.map(m=>({type:m.type,message:m.message}));
   const pipeline=await device.createComputePipelineAsync({layout:'auto',compute:{module,entryPoint:'main'}});
   async function run(m,n,k,offset){
    const a=Float32Array.from({length:m*k},(_,i)=>((i*17)%31-15)/8);
    // Small dyadic values exactly representable in FP16; their accumulated
    // products also fit exactly in FP32, so CPU reference is unambiguous.
    const weights=new Float16Array(offset/2+k*n);
    for(let i=0;i<offset/2;i++)weights[i]=99;
    for(let i=0;i<k*n;i++)weights[offset/2+i]=((i*13)%23-11)/8;
    const alloc=(size,usage,data)=>{const b=device.createBuffer({size,usage:usage|GPUBufferUsage.COPY_DST});if(data)device.queue.writeBuffer(b,0,data);return b;};
    const buffers=[alloc(a.byteLength,GPUBufferUsage.STORAGE,a),alloc(weights.byteLength,GPUBufferUsage.STORAGE,weights),
      alloc(m*n*4,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC),alloc(20,GPUBufferUsage.UNIFORM,new Uint32Array([m,n,k,offset,0]))];
    const read=device.createBuffer({size:m*n*4,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
    try{
     const group=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:buffers.map((buffer,binding)=>({binding,resource:{buffer}}))});
     const enc=device.createCommandEncoder(),pass=enc.beginComputePass();
     pass.setPipeline(pipeline);pass.setBindGroup(0,group);pass.dispatchWorkgroups(Math.ceil(n/32),Math.ceil(m/16));pass.end();
     enc.copyBufferToBuffer(buffers[2],0,read,0,m*n*4);device.queue.submit([enc.finish()]);
     await read.mapAsync(GPUMapMode.READ);const out=new Float32Array(read.getMappedRange());
     let maxAbs=0,exact=true;
     for(let r=0;r<m;r++)for(let c=0;c<n;c++){
      let expected=0;for(let z=0;z<k;z++)expected+=a[r*k+z]*weights[offset/2+z*n+c];
      const actual=out[r*n+c];if(!Number.isFinite(actual))throw Error('Nonfinite matrix output');
      maxAbs=Math.max(maxAbs,Math.abs(actual-expected));exact&&=actual===expected;
     }
     read.unmap();return {shape:[m,n,k],weightOffsetBytes:offset,maxAbs,exact};
    }finally{[...buffers,read].forEach(b=>b.destroy());}
   }
   const cases=[];
   for(const shape of [[32,64,64,0],[35,34,33,0],[33,66,17,8]])cases.push(await run(...shape));
   return {adapter:adapter.info.vendor,messages,cases};
  }finally{device.destroy();}
 },code);
 console.log(JSON.stringify(result,null,2));
 assert.deepEqual(result.messages,[],'No shader compilation warnings/errors expected');
 assert(result.cases.every(c=>c.exact&&c.maxAbs===0),'Matrix output must match the exact CPU fixture');
}finally{await browser.close()}
