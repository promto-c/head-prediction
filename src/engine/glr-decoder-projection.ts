import type {MatrixMultiply} from './matmul.js';
import type {TransformerOps} from './ops.js';

type Projection='project'|'k'|'v'|'q'|'out'|'up'|'down';

/** Biases follow the weight name. Only the refinement block supplies outBias. */
export function decoderLinear(mm:MatrixMultiply,ops:TransformerOps,weights:Record<string,GPUBuffer>,own:(buffer:GPUBuffer)=>GPUBuffer){
 return (input:GPUBuffer,rows:number,k:number,n:number,key:Projection,post?:GPUBuffer|'gelu')=>{
  const buffer=weights[key];
  const format=buffer.size===k*n*2?'fp16':'fp32';
  return own(mm.project(ops,input,rows,{buffer,rows:k,columns:n,format,offset:0},{
   bias:weights[key+'Bias'],residual:post==='gelu'?undefined:post,gelu:post==='gelu',
  }));
 };
}
