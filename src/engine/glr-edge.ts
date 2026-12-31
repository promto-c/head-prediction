import {validateGLRInput} from '../input.js';
import {ComputeContext} from '@bb-studio/gpu-inference';
import {bytesView,nativeDigest} from './safetensors.js';
import {readMappedBufferCopy} from '@bb-studio/gpu-inference/compute-support';
import type {AssetLoader} from './glr.js';

const PLAN_SHA256='963e8bcd26db245908419d54aa1124c942afe4b19fb7f8fe70c7e1a914ebbcd8';

type Step={name:string;inputs:string[];output:string;bytes:number;shader:string;groups:[number,number,number]};
type Plan={sourceSha256:string;weightsSha256:string;weights:Record<string,[number,number]>;steps:Step[];outputs:string[]};

/** Fixed Edge XXS model plan. No ONNX or CPU inference; caller owns device. */
export class NativeGLREdge{
 private busy=false;
 private constructor(private ctx:ComputeContext,private input:GPUBuffer,private commands:{pipeline:GPUComputePipeline;group:GPUBindGroup;groups:[number,number,number]}[],private outputs:GPUBuffer[],private readback:GPUBuffer,readonly steps:number){}
 static async create(device:GPUDevice,load:AssetLoader){
  const ctx=new ComputeContext(device);device.pushErrorScope('validation');
  let scopeOpen=true;
  try{
   const [json,raw]=await Promise.all([load('plan.json'),load('weights.safetensors')]);
   if(await nativeDigest(json)!==PLAN_SHA256)throw Error('Invalid Edge plan digest');
   const plan:Plan=JSON.parse(new TextDecoder().decode(json));
   if(plan.sourceSha256!=='dd62b724ccf51e3f727102ac91d2b40639404955c143881c1e8535d289112b08'||plan.steps.length!==442||
      plan.outputs.join(',')!=='landmarks_pixel,landmarks_variances')throw Error('Unexpected Edge model plan');
   if(await nativeDigest(raw)!==plan.weightsSha256)throw Error('Invalid Edge checkpoint digest');
   const buffers=new Map<string,GPUBuffer>(),uses=new Map<string,number>(),free:GPUBuffer[]=[];
   const input=ctx.upload(new ArrayBuffer(448*448*3*4));buffers.set('image',input);
   for(const [name,[offset,size]] of Object.entries(plan.weights)){
    if(!Number.isSafeInteger(offset)||!Number.isSafeInteger(size)||offset%4||size%4||offset<0||size<=0||offset+size>raw.byteLength||buffers.has(name))throw Error('Invalid weight range');
    const buffer=ctx.allocate(size,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST);
    device.queue.writeBuffer(buffer,0,bytesView(raw),offset,size);
    buffers.set(name,buffer);
   }
   for(const step of plan.steps)for(const name of step.inputs)uses.set(name,(uses.get(name)??0)+1);
   for(const name of plan.outputs)uses.set(name,(uses.get(name)??0)+1);
   const defined=new Map<string,number>([['image',448*448*3*4]]);
   for(const [name,[,size]] of Object.entries(plan.weights))defined.set(name,size);
   for(const step of plan.steps){
    if(!step.output||defined.has(step.output)||step.inputs.some(n=>!defined.has(n))||
       !Number.isSafeInteger(step.bytes)||step.bytes<=0||step.bytes%4||
       step.bytes>Math.min(device.limits.maxBufferSize,device.limits.maxStorageBufferBindingSize)||
       step.inputs.length+1>device.limits.maxStorageBuffersPerShaderStage||
       step.groups.length!==3||step.groups.some(n=>!Number.isSafeInteger(n)||n<1||n>device.limits.maxComputeWorkgroupsPerDimension))throw Error('Invalid Edge step '+step.name);
    defined.set(step.output,step.bytes);
   }
   if(defined.get(plan.outputs[0])!==1458*4||defined.get(plan.outputs[1])!==729*4)throw Error('Invalid Edge output sizes');
   const pipelines=await Promise.all(plan.steps.map(s=>ctx.pipeline(s.shader)));
   const commands=[];
   for(const [i,step] of plan.steps.entries()){
    const at=free.findIndex(b=>b.size>=step.bytes);
    const output=at>=0?free.splice(at,1)[0]:ctx.allocate(step.bytes,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC);
    const inputs=step.inputs.map(n=>{const b=buffers.get(n);if(!b)throw Error('Missing Edge tensor '+n);return b;});
    const pipeline=pipelines[i],group=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[...inputs,output].map((buffer,binding)=>({binding,resource:{buffer}}))});
    commands.push({pipeline,group,groups:step.groups});buffers.set(step.output,output);
    for(const n of step.inputs){
     const left=uses.get(n)!-1;uses.set(n,left);
     if(!left&&n!=='image'&&!(n in plan.weights)){free.push(buffers.get(n)!);buffers.delete(n);}
    }
   }
   const outputs=plan.outputs.map(n=>buffers.get(n)!);if(outputs.length!==2||outputs.some(b=>!b))throw Error('Missing Edge outputs');
   const readback=ctx.allocate((1458+729)*4,GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ);
   const error=await device.popErrorScope();scopeOpen=false;if(error)throw Error(error.message);
   return new NativeGLREdge(ctx,input,commands,outputs,readback,commands.length);
  }catch(error){ctx.dispose();if(scopeOpen)await device.popErrorScope().catch(()=>null);throw error;}
 }
 async predict(image:Float32Array){
  validateGLRInput(image);
  if(this.busy)throw Error('Inference already running');
  this.busy=true;
  const d=this.ctx.device;d.pushErrorScope('validation');
  try{
   d.queue.writeBuffer(this.input,0,image as Float32Array<ArrayBuffer>);
   const enc=d.createCommandEncoder();const pass=enc.beginComputePass();
   for(const {pipeline,group,groups} of this.commands){pass.setPipeline(pipeline);pass.setBindGroup(0,group);pass.dispatchWorkgroups(...groups);}
   pass.end();enc.copyBufferToBuffer(this.outputs[0],0,this.readback,0,1458*4);enc.copyBufferToBuffer(this.outputs[1],0,this.readback,1458*4,729*4);d.queue.submit([enc.finish()]);
   const raw=await readMappedBufferCopy(this.readback);
   const values=new Float32Array(raw);for(const x of values)if(!Number.isFinite(x))throw Error('Nonfinite Edge output');
   return {landmarks:values.slice(0,1458),variances:values.slice(1458)};
  }finally{this.busy=false;const error=await d.popErrorScope();if(error)throw Error(error.message);}
 }
 get allocatedBytes(){return this.ctx.allocatedBytes;}
 destroy(){if(this.busy)throw Error('Inference running');this.ctx.dispose();}
}
