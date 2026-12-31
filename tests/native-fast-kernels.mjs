/** Hardware check for the 32-lane native route. Compare every output to
 * the original projection, attention and normalization shaders. */
import {readFile} from 'node:fs/promises';
import {chromium} from 'playwright-core';
import {inputMajorFp16RegisterShader} from '@bb-studio/gpu-inference/matrix-kernels';

const shader=name=>readFile('src/kernels/'+name+'.wgsl','utf8');
const norm=await shader('layer-norm-subgroup32');
const vec4Input=await shader('matmul-f16-input-vec4');
const sources=[
 inputMajorFp16RegisterShader({nativeHalf:true,halfActivations:true}),
 await shader('matmul-fp16-register64'),
 await shader('attention-query4-subgroup'),
 await shader('attention-subgroup32'),
 await shader('transformer-ops'),
 await shader('transformer-ops-f16'),
 'enable subgroups; alias Scalar=f32;\n'+norm,
 'enable subgroups, f16; alias Scalar=f16;\n'+norm,
 await shader('matmul-f16-input'),vec4Input,vec4Input.replace('alias Input=vec4h;','alias Input=vec4f;'),
 await shader('attention-query32-subgroup'),
];
const browser=await chromium.launch({
 executablePath:process.env.CHROME??'/usr/bin/google-chrome',headless:false,
 args:['--window-position=-10000,-10000','--enable-unsafe-webgpu','--enable-features=Vulkan',
  ...(process.env.GNM_ANGLE_VULKAN==='1'?['--use-gl=angle','--use-angle=vulkan','--disable-vulkan-surface','--disable-software-rasterizer']:[]),
  '--enable-dawn-features=vulkan_enable_f16_on_nvidia,allow_unsafe_apis'],
});
try{
 const page=await browser.newPage();
 await page.route('**/*',route=>route.fulfill({contentType:'text/html',body:'<!doctype html>'}));
 await page.goto('http://127.0.0.1/');
 const report=await page.evaluate(async sources=>{
  const adapter=await navigator.gpu.requestAdapter({powerPreference:'high-performance'});
  if(!adapter||adapter.info.isFallbackAdapter||adapter.info.subgroupMinSize!==32||adapter.info.subgroupMaxSize!==32)
   throw Error('Hardware with fixed 32-lane subgroups required');
  const device=await adapter.requestDevice({requiredFeatures:['shader-f16','subgroups']});
  device.pushErrorScope('validation');
  const pipelines=await Promise.all(sources.map(code=>device.createComputePipelineAsync({
   layout:'auto',compute:{module:device.createShaderModule({code}),entryPoint:'main'},
  })));
  const data=(n,phase)=>Float32Array.from({length:n},(_,i)=>Math.sin(i*1.731+phase)*.45+Math.cos(i*.037-phase));
  let compared=0;
  async function compare(label,inputs,words,length,groups,flags=0,Type=Float32Array){
   const buffers=[];
   const make=(size,usage)=>{
    const b=device.createBuffer({size,usage});buffers.push(b);return b;
   };
   const upload=(values,usage)=>{
    const b=make(values.byteLength,usage|GPUBufferUsage.COPY_DST);
    device.queue.writeBuffer(b,0,values);return b;
   };
   const args=inputs.map(x=>upload(x,GPUBufferUsage.STORAGE));
   const bytes=length*Type.BYTES_PER_ELEMENT;
   const read=make(2*bytes,GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST);
   const enc=device.createCommandEncoder();
   const bias=flags&1?upload(data(words[1],3),GPUBufferUsage.STORAGE):args[0];
   const residual=flags&2?upload(data(length,4),GPUBufferUsage.STORAGE):args[0];
   function dispatch(id,bindings,x,y=1,z=1){
    const pipeline=pipelines[id];
    const entries=bindings.map((buffer,binding)=>({binding,resource:{buffer}}));
    const pass=enc.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0,device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries}));
    pass.dispatchWorkgroups(x,y,z);pass.end();
   }
   for(const [i,[id,x,y,z]] of groups.entries()){
    let out=make(bytes,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC);
    const params=words.slice();
    if(id===1)params[4]=flags;
    const bindings=[...args,out,upload(params,GPUBufferUsage.UNIFORM)];
    if(id===1)bindings.push(bias,residual);
    dispatch(id,bindings,x,y,z);
    if(id===0&&flags){
     // Compare the wide shader against standalone transformer operations.
     const op=({1:5,2:3,3:7,4:2,5:6})[flags];
     const post=upload(Uint32Array.of(words[0],words[1],op,0),GPUBufferUsage.UNIFORM);
     const result=make(bytes,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC);
     dispatch(4,[out,residual,bias,result,post],words[0]);
     out=result;
    }
    enc.copyBufferToBuffer(out,0,read,i*bytes,bytes);
   }
   device.queue.submit([enc.finish()]);await read.mapAsync(GPUMapMode.READ);
   const values=new Type(read.getMappedRange());
   for(let i=0;i<length;i++){
    if(!Number.isFinite(values[i])||values[i]!==values[length+i])throw Error(label+' mismatch at '+i);
   }
   compared+=length;
   for(const b of buffers)b.destroy();
  }
  try{
   for(const [rows,epsilon] of [[4,1e-5],[729,1e-6],[1026,1e-6]]){
    const cols=1024,words=Uint32Array.of(rows,cols,0,0);
    new Float32Array(words.buffer)[3]=epsilon;
    const x=data(rows*cols,1);
    x.fill(.25,0,cols); // Zero variance.
    const inputs=[x,data(cols,2),data(cols,3)];
    await compare('FP32 norm '+rows,inputs,words,x.length,[[4,rows],[6,rows]]);
    await compare('FP16 norm '+rows,inputs,words,x.length,[[5,rows],[7,rows]],0,Float16Array);
   }
   for(const [m,k,n,offset] of [[64,32,64,0],[65,96,128,8],[729,1024,64,16]]){
    const weights=new Float16Array(data(k*n+offset/2,2));
    const input=data(m*k,1),words=Uint32Array.of(m,n,k,offset,32);
    await compare('Portable FP16 input '+m,[new Float16Array(input),weights],words,m*n,[[8,n/32,Math.ceil(m/32),1],[9,n/64,Math.ceil(m/32),1]]);
    await compare('Portable FP32 input '+m,[input,weights],words,m*n,[[0,n/32,Math.ceil(m/32),1],[10,n/64,Math.ceil(m/32),1]]);
    for(const flags of [0,1,2,3,4,5]){
     await compare('GLR '+m+' flags '+flags,[data(m*k,1),weights],Uint32Array.of(m,n,k,offset,32),m*n,
      [[0,n/32,Math.ceil(m/32),1],[1,n/64,Math.ceil(m/64),1]],flags);
    }
   }
   for(const [tokens,context,scale] of [[9,128,.125],[9,327,1],[326,326,1],[4,1030,1]]){
    const heads=3,width=heads*64,words=Uint32Array.of(tokens,heads,64,0,context);
    new Float32Array(words.buffer)[3]=scale;
    await compare('Attention '+tokens+'x'+context,[data(tokens*width,1),data(context*width,2),data(context*width,3)],
     words,tokens*width,[[2,1,Math.ceil(tokens/4),heads],[3,1,tokens,heads]]);
    await compare('Portable Attention '+tokens+'x'+context,[data(tokens*width,1),data(context*width,2),data(context*width,3)],
     words,tokens*width,[[2,1,Math.ceil(tokens/4),heads],[11,1,Math.ceil(tokens/32),heads]]);
   }
   const error=await device.popErrorScope();if(error)throw Error(error.message);
   return {compared,adapter:adapter.info.vendor};
  }finally{device.destroy();}
 },sources);
 console.log('PASS exact GLR projection, attention and normalization outputs',report);
}finally{await browser.close();}
