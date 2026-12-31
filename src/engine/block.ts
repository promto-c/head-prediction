import {TensorAllocator} from './allocator.js';
import {MatrixMultiply,type PackedMatrix} from './matmul.js';
import {TransformerOps} from './ops.js';
import {Attention} from './attention.js';
import {GLREncoderProjection} from './glr-encoder-projection.js';

export interface Linear {weight:PackedMatrix;bias?:GPUBuffer}
export interface Norm {gamma:GPUBuffer;beta:GPUBuffer;epsilon?:number}
interface BlockWeights {
 norm1:Norm;norm2:Norm;q:Linear;k:Linear;v:Linear;projection:Linear;up:Linear;down:Linear;
}
export class TransformerBlock {
 private constructor(private allocator:TensorAllocator,private matmul:MatrixMultiply,private ops:TransformerOps,private attention:Attention,private fused?:GLREncoderProjection){}
 static async create(allocator:TensorAllocator,fusionTile:0|64=0){
  const [matmul,ops,attention]=await Promise.all([MatrixMultiply.create(allocator),TransformerOps.create(allocator),Attention.create(allocator)]);
  return new TransformerBlock(allocator,matmul,ops,attention,fusionTile?new GLREncoderProjection(allocator,fusionTile):undefined);
 }
 run(input:GPUBuffer,tokens:number,heads:number,width:number,w:BlockWeights,attentionScale=1/Math.sqrt(width)){
  const dim=heads*width;
  const live=new Set<GPUBuffer>();
  const own=(b:GPUBuffer)=>{live.add(b);return b;};
  const drop=(b:GPUBuffer)=>{this.allocator.release(b);live.delete(b);};
  const half=this.allocator.device.features.has("shader-f16")&&tokens>=32&&[w.q,w.k,w.v].every(l=>l.weight.format==="fp16");
  const linear=(x:GPUBuffer,l:Linear,cols:number)=>{
   if(l.weight.rows!==cols)throw Error('Linear input dimension mismatch');
   const b=own(this.matmul.run(x,tokens,l.weight,half));
   if(!l.bias)return b;
   const out=own(this.ops.run('bias',b,tokens,l.weight.columns,undefined,l.bias));drop(b);return out;
  };
  try{
   if([w.q,w.k,w.v,w.projection,w.down].some(l=>l.weight.columns!==dim)||[w.q,w.k,w.v,w.projection,w.up].some(l=>l.weight.rows!==dim)||w.down.weight.rows!==w.up.weight.columns)throw Error('Block output dimension mismatch');
   const a=own(this.ops.run("layerNorm",input,tokens,dim,w.norm1.gamma,w.norm1.beta,w.norm1.epsilon,half));
   const requests=[w.q,w.k,w.v].flatMap(l=>l.bias?[{weight:l.weight,bias:l.bias}]:[]);
   const fused=half&&requests.length===3&&this.fused?.eligible(tokens,a,requests);
   const packed=fused&&this.attention.acceptsPackedQKV(tokens,heads,width);
   const [q,k,v]=fused?this.fused!.runMany(a,tokens,requests,packed).map(own)
    :[linear(a,w.q,dim),linear(a,w.k,dim),linear(a,w.v,dim)];
   drop(a);
   const att=own(this.attention.run(q,k,v,tokens,heads,width,attentionScale,tokens,packed?'packed-qkv':true));drop(q);drop(k);drop(v);
   const residual=own(this.matmul.project(this.ops,att,tokens,w.projection.weight,{bias:w.projection.bias,residual:input}));drop(att);
   const halfUp=this.allocator.device.features.has("shader-f16")&&tokens>=32&&w.up.weight.format==="fp16";
   const halfDown=this.allocator.device.features.has("shader-f16")&&tokens>=32&&w.down.weight.format==="fp16";
   const b=own(this.ops.run("layerNorm",residual,tokens,dim,w.norm2.gamma,w.norm2.beta,w.norm2.epsilon,halfUp));
   const upRequest=w.up.bias?[{weight:w.up.weight,bias:w.up.bias,gelu:true}]:[];
   let hidden:GPUBuffer;
   if(halfUp&&halfDown&&upRequest.length&&this.fused?.eligible(tokens,b,upRequest)){hidden=own(this.fused.runMany(b,tokens,upRequest)[0]);drop(b);}
   else{
    const up=own(this.matmul.run(b,tokens,w.up.weight,halfUp));drop(b);
    hidden=own(w.up.bias?this.ops.run('biasGelu',up,tokens,w.up.weight.columns,undefined,w.up.bias,1e-5,halfDown):this.ops.run('gelu',up,tokens,w.up.weight.columns,undefined,undefined,1e-5,halfDown));drop(up);
   }
   const downRequest=w.down.bias?[{weight:w.down.weight,bias:w.down.bias,residual}]:[];
   let out:GPUBuffer;
   if(halfDown&&downRequest.length&&this.fused?.eligible(tokens,hidden,downRequest)){out=own(this.fused.runMany(hidden,tokens,downRequest)[0]);}
   else{
    const down=own(this.matmul.run(hidden,tokens,w.down.weight,halfDown));
    out=own(w.down.bias?this.ops.run('biasAdd',down,tokens,dim,residual,w.down.bias):this.ops.run('add',residual,tokens,dim,down));drop(down);
   }
   drop(hidden);drop(residual);
   live.delete(out);return out;
  }finally{for(const b of live)this.allocator.release(b);}
 }
}
