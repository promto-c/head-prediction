import {decoderLinear} from './glr-decoder-projection.js';
import {TensorAllocator} from './allocator.js';
import {MatrixMultiply} from './matmul.js';
import {TransformerOps} from './ops.js';
import {Attention} from './attention.js';
export class Latent {
 private constructor(private a:TensorAllocator,private mm:MatrixMultiply,private ops:TransformerOps,private att:Attention){}
 static async create(a:TensorAllocator){return new Latent(a,await MatrixMultiply.create(a),await TransformerOps.create(a),await Attention.create(a));}
 run(input:GPUBuffer,tokens:number,w:Record<string,GPUBuffer>){
  const live=new Set<GPUBuffer>();const own=(b:GPUBuffer)=>{live.add(b);return b;};
  const norm=(x:GPUBuffer,n:number,g:string,b:string)=>own(this.ops.run('layerNorm',x,n,1024,w[g],w[b],1e-6));
  const linear=decoderLinear(this.mm,this.ops,w,own);
  try{
   const x=norm(input,tokens,'gamma','beta');
   const context=linear(x,tokens,1024,1024,'project','gelu');
   const z=norm(context,tokens,'contextGamma','contextBeta');
   const k=linear(z,tokens,1024,1024,'k'),v=linear(z,tokens,1024,1024,'v');
   const att=own(this.att.run(w.q,k,v,4,16,64,1,tokens));
   const residual=linear(att,4,1024,1024,'out',w.residual);
   const b=norm(residual,4,'gamma2','beta2');
   const hidden=linear(b,4,1024,2048,'up','gelu');
   const out=linear(hidden,4,2048,1024,'down',b);
   live.delete(out);live.delete(context);return {out,context};
  }finally{for(const b of live)this.a.release(b);}
 }
}
