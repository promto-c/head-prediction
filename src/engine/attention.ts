import singleQueryShader from '../kernels/attention-subgroup32.wgsl?raw';
import query32SubgroupShader from '../kernels/attention-query32-subgroup.wgsl?raw';
import query4SubgroupShader from '../kernels/attention-query4-subgroup.wgsl?raw';
import query4Shader from '../kernels/attention-query4.wgsl?raw';
import subgroupShader from '../kernels/attention-subgroup.wgsl?raw';
import block16Shader from '../kernels/attention-block16.wgsl?raw';
import blockShader from '../kernels/attention-block.wgsl?raw';
import shader from '../kernels/attention.wgsl?raw';
import {matrixAttentionShader,packAttentionShader,matrixAttentionLayout} from './attention-matrix.js';
import {TensorAllocator} from './allocator.js';
export class Attention {
 private constructor(private allocator:TensorAllocator,private pipeline:GPUComputePipeline,private block:GPUComputePipeline,private block16:GPUComputePipeline,private subgroup?:GPUComputePipeline,private tiled?:{pipeline:GPUComputePipeline;queries:1|4|32},private matrix?:GPUComputePipeline,private pack?:GPUComputePipeline){}
 static async create(allocator:TensorAllocator){
  const device=allocator.device;
  const subgroups=device.features.has('subgroups');
  const fixed32=subgroups&&device.adapterInfo?.subgroupMinSize===32&&device.adapterInfo.subgroupMaxSize===32;
  const widePortable=subgroups&&!allocator.sharedMatrix&&device.adapterInfo.subgroupMinSize>=64&&device.limits.maxComputeInvocationsPerWorkgroup>=256&&device.limits.maxComputeWorkgroupStorageSize>=10496;
  const tiled=fixed32?{pipeline:await allocator.pipeline(singleQueryShader),queries:1 as const}
   :widePortable?{pipeline:await allocator.pipeline(query32SubgroupShader),queries:32 as const}
   :device.limits.maxComputeInvocationsPerWorkgroup>=256
    ?{pipeline:await allocator.pipeline(subgroups?query4SubgroupShader:query4Shader),queries:4 as const}
    :undefined;
  return new Attention(allocator,await allocator.pipeline(shader),await allocator.pipeline(blockShader),
   await allocator.pipeline(block16Shader),subgroups?await allocator.pipeline(subgroupShader):undefined,tiled,
   allocator.matrixAttention?await allocator.pipeline(matrixAttentionShader):undefined,
   allocator.matrixAttention?await allocator.pipeline(packAttentionShader):undefined);
 }
 private layout(tokens:number,context:number,heads:number,width:number){
  return width===64&&tokens>=16&&context>=128&&this.matrix
   ?matrixAttentionLayout(tokens,context,heads,this.allocator.device.limits):null;
 }
 acceptsPackedQKV(tokens:number,heads:number,width:number){
  return this.layout(tokens,tokens,heads,width)!==null;
 }
 run(q:GPUBuffer,k:GPUBuffer,v:GPUBuffer,tokens:number,heads:number,width:number,factor=1/Math.sqrt(width),context=tokens,preferMatrix:boolean|'packed-qkv'=true){
  const device=this.allocator.device;
  const groups=[Math.ceil(width/64),tokens,heads];
  const bytes=tokens*heads*width*4;
  if(![tokens,context,heads,width].every(n=>Number.isSafeInteger(n)&&n>0)||groups.some(n=>n>device.limits.maxComputeWorkgroupsPerDimension))throw Error('Invalid attention shape');
  const matrixLayout=preferMatrix?this.layout(tokens,context,heads,width):null;
  const prepacked=preferMatrix==='packed-qkv';
  if(prepacked){
   if(!matrixLayout||context!==tokens||[q,k,v].some(b=>b.size<matrixLayout.kvBytes))throw Error('Invalid packed attention shape');
  }else if(q.size<bytes||[k,v].some(b=>b.size<context*heads*width*4))throw Error('Invalid attention shape');
  const useMatrix=matrixLayout!==null;
  const tiled=!useMatrix&&width===64&&context>=128?this.tiled:undefined;
  const queries=useMatrix?16:tiled?.queries??1;
  const pipeline=useMatrix?this.matrix!:tiled?tiled.pipeline:width===64?(context>=128?(this.subgroup??this.block16):this.block):this.pipeline;
  const out=this.allocator.acquire(bytes);
  const packed:GPUBuffer[]=[];
  try{
   const data=new ArrayBuffer(20);new Uint32Array(data).set([tokens,heads,width]);new Float32Array(data)[3]=factor;new Uint32Array(data)[4]=context;
   const params=this.allocator.uniform(new Uint32Array(data));
   const shape=tokens+"x"+context+"x"+heads+"x"+width;
   if(matrixLayout&&!prepacked){
     for(const size of [matrixLayout.qBytes,matrixLayout.kvBytes,matrixLayout.kvBytes])packed.push(this.allocator.acquire(size));
     const binds=this.allocator.bind(this.pack!,[q,k,v,...packed,params]);
     this.allocator.compute("attention-pack:"+shape,pass=>{
       pass.setPipeline(this.pack!);pass.setBindGroup(0,binds);pass.dispatchWorkgroups(matrixLayout.dispatch);
     });
   }
   const bind=this.allocator.bind(pipeline,[...(packed.length?packed:[q,k,v]),out,params]);
   this.allocator.compute((useMatrix?"attention-matrix:":tiled?"attention-query"+queries+":":"attention:")+shape,pass=>{
     pass.setPipeline(pipeline);pass.setBindGroup(0,bind);pass.dispatchWorkgroups(groups[0],Math.ceil(tokens/queries),groups[2]);
   });
   return out;
  }catch(e){this.allocator.release(out);throw e;}finally{for(const b of packed)this.allocator.release(b);}
 }
}
