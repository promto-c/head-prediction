import {TensorAllocator} from './allocator.js';
import type {NativeBytes} from './safetensors.js';
import {Latent} from './latent.js';
import {Encoder,type EncoderShard} from './encoder.js';
export class LatentStack {
 private constructor(private a:TensorAllocator,private latent:Latent,private encoder:Encoder){}
 static async create(a:TensorAllocator){return new LatentStack(a,await Latent.create(a),await Encoder.create(a));}
 set residentBudget(bytes:number){this.encoder.residentBudget=bytes;}
 async run(input:GPUBuffer,tokens:number,w:Record<string,GPUBuffer>,shards:EncoderShard[],load:(file:string)=>Promise<NativeBytes>){
  const {out,context}=this.a.batch(()=>this.latent.run(input,tokens,w));
  let final:GPUBuffer|undefined;
  try{
   final=await this.encoder.run(out,4,shards,load);
   const result=this.a.acquire((tokens+4)*4096);
   const d=this.a.device,enc=d.createCommandEncoder();
   enc.copyBufferToBuffer(final,0,result,0,4*4096);
   enc.copyBufferToBuffer(context,0,result,4*4096,tokens*4096);
   d.queue.submit([enc.finish()]);return result;
  }finally{if(final&&final!==out)this.a.release(final);this.a.release(out);this.a.release(context);}
 }
}
