import {TensorAllocator} from './allocator.js';
import {MatrixMultiply} from './matmul.js';
import {TransformerOps} from './ops.js';
export class Heads {
 private constructor(private a:TensorAllocator,private mm:MatrixMultiply,private ops:TransformerOps,private pipeline:GPUComputePipeline){}
 static async create(a:TensorAllocator){
  const code=`
@group(0) @binding(0) var<storage,read> coords:array<f32>;
@group(0) @binding(1) var<storage,read> variance:array<f32>;
@group(0) @binding(2) var<storage,read_write> pixels:array<f32>;
@group(0) @binding(3) var<storage,read_write> uncertainty:array<f32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3<u32>){
 let i=id.x;if(i<1458u){let x=coords[i];var y=x;if(abs(x)>1.0){y=sign(x)/(2.0-min(abs(x),1.9999999));}pixels[i]=(y+1.0)*0.5*447.0;}
 if(i<729u){uncertainty[i]=exp(variance[i])*50176.0;}
}`;
  return new Heads(a,await MatrixMultiply.create(a),await TransformerOps.create(a),await a.pipeline(code));
 }
 predict(x:GPUBuffer,w:Record<string,GPUBuffer>,previous?:GPUBuffer){
  const live:GPUBuffer[]=[];const own=(b:GPUBuffer)=>{live.push(b);return b;};
  const norm=own(this.ops.run('layerNorm',x,729,1024,w.gamma,w.beta,1e-6));
  const linear=(key:string,n:number)=>own(this.ops.run('bias',own(this.mm.run(norm,729,{buffer:w[key],rows:1024,columns:n,format:'fp32',offset:0})),729,n,undefined,w[key+'Bias']));
  try{
   const delta=linear('coord',2),coords=previous?own(this.ops.run('add',previous,729,2,delta)):delta;
   if(!w.variance){live.splice(live.indexOf(coords),1);return {coords};}
   const v=linear('variance',1),pixels=this.a.acquire(1458*4),uncertainty=this.a.acquire(729*4),d=this.a.device;
   const bind=d.createBindGroup({layout:this.pipeline.getBindGroupLayout(0),entries:[coords,v,pixels,uncertainty].map((buffer,binding)=>({binding,resource:{buffer}}))});
   const enc=d.createCommandEncoder(),pass=enc.beginComputePass();pass.setPipeline(this.pipeline);pass.setBindGroup(0,bind);pass.dispatchWorkgroups(23);pass.end();this.a.submit(enc.finish());
   live.splice(live.indexOf(coords),1);return {coords,pixels,uncertainty};
  }finally{for(const b of live)this.a.release(b);}
 }
}
