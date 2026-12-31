import patchify from '../kernels/patchify.wgsl?raw';
import {TensorAllocator} from './allocator.js';
import {MatrixMultiply,type PackedMatrix} from './matmul.js';
import {TransformerOps} from './ops.js';

export class PatchEmbedding {
 private constructor(private alloc:TensorAllocator,private pipeline:GPUComputePipeline,private mm:MatrixMultiply,private ops:TransformerOps){}
 static async create(alloc:TensorAllocator){
  const [pipeline,mm,ops]=await Promise.all([alloc.pipeline(patchify),MatrixMultiply.create(alloc),TransformerOps.create(alloc)]);
  return new PatchEmbedding(alloc,pipeline,mm,ops);
 }
 run(image:GPUBuffer,weight:PackedMatrix,bias:GPUBuffer,position:GPUBuffer,prefix:GPUBuffer){
  if(image.size<448*448*3*4||weight.rows!==588||weight.columns!==1024||prefix.size<8192)throw Error('Invalid GLR embedding shape');
  const a=this.alloc,d=a.device;const temps:GPUBuffer[]=[];
  const keep=(b:GPUBuffer)=>{temps.push(b);return b;};
  try{
   const patches=keep(a.acquire(1024*588*4));
   const enc=d.createCommandEncoder();const pass=enc.beginComputePass();
   pass.setPipeline(this.pipeline);pass.setBindGroup(0,d.createBindGroup({layout:this.pipeline.getBindGroupLayout(0),entries:[image,patches].map((buffer,binding)=>({binding,resource:{buffer}}))}));pass.dispatchWorkgroups(2352);pass.end();a.submit(enc.finish());
   const projected=keep(this.mm.run(patches,1024,weight));
   const biased=keep(this.ops.run('bias',projected,1024,1024,undefined,bias));
   const positioned=keep(this.ops.run('add',biased,1024,1024,position));
   const out=keep(a.acquire(1026*1024*4));const copy=d.createCommandEncoder();copy.copyBufferToBuffer(prefix,0,out,0,8192);copy.copyBufferToBuffer(positioned,0,out,8192,1024*1024*4);a.submit(copy.finish());temps.pop();return out;
  }finally{for(const b of temps)a.release(b);}
 }
}
