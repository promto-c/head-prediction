import {createAsyncPipelineCache} from '@bb-studio/gpu-inference/compute-support';
import {preamble, product} from '@bb-studio/gpu-inference/subgroup-matrix';
import {TensorAllocator} from './allocator.js';
import {MatrixMultiply, type PackedMatrix} from './matmul.js';

type Epilogue='none'|'bias'|'gelu'|'bias-gelu'|'residual'|'bias-residual';
type MatrixRequest={weight:PackedMatrix;bias?:GPUBuffer;residual?:GPUBuffer;gelu?:boolean};
const epilogueOf=(options:MatrixRequest):Epilogue=>options.residual?(options.bias?'bias-residual':'residual'):
 options.gelu?(options.bias?'bias-gelu':'gelu'):(options.bias?'bias':'none');

const half = /* wgsl */`
enable f16;
struct Shape { length:u32, padded:u32, compensation:u32, padding:u32 }
@group(0) @binding(0) var<storage,read> x:array<f32>;
@group(0) @binding(1) var<storage,read_write> a:array<f16>;
@group(0) @binding(2) var<uniform> s:Shape;
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id:vec3u){
 let i=id.x*2u;
 if(i>=s.padded){return;}
 var v=vec2h(0.0h);
 if(i<s.length){v=vec2h(vec2f(x[i],x[i+1u]));}
 a[i]=v.x;a[i+1u]=v.y;
 if(s.compensation!=0u){
 let low=i+s.padded;var residual=vec2h(0.0h);
 if(i<s.length){residual=vec2h(vec2f(x[i],x[i+1u])-vec2f(v));}
 a[low]=residual.x;a[low+1u]=residual.y;
 }
}`;

/** GMR uses a shared matrix microkernel for resident dense, K×N FP16 weights.
 * Shape-specific code compiles once; input tails are explicitly zero-padded.
 * The portable path keeps the existing generic GNM matmul, not ONNX.
 */
export class GMRProjection {
 private readonly cache;
 private readonly pipelines=new Map<string,GPUComputePipeline>();
 private constructor(private readonly allocator:TensorAllocator,
                     private readonly portable:MatrixMultiply,
                     private readonly matrix:boolean,
                     private readonly convert?:GPUComputePipeline){
  this.cache=createAsyncPipelineCache(allocator.device);
 }
 static async create(allocator:TensorAllocator,matrix:boolean){
  // The portable GMR tier keeps activation and accumulator precision at FP32.
  // The qualified matrix route retains its original auxiliary projection policy.
  const portable=await MatrixMultiply.create(allocator,matrix);
  const cache=createAsyncPipelineCache(allocator.device);
  const convert=matrix?await cache.get(half):undefined;
  cache.clear();
  return new GMRProjection(allocator,portable,matrix,convert);
 }
 private eligible(weight:PackedMatrix,rows:number){
  return this.matrix&&weight.format==='fp16'&&weight.offset===0&&weight.rows%16===0&&weight.columns%16===0&&rows>1;
 }
 private key(rows:number,k:number,n:number,epilogue:string,compensate:boolean){return `${rows}:${k}:${n}:${epilogue}:${compensate}`;}
 // The nine decoder queries need more parallel workgroups across columns.
 private tile(n:number,rows:number){return rows<=16||n%64?16:64;}
 private groupRows(rows:number,compensate:boolean){return compensate||rows<=16?16:32;}
 private async preparePipeline(rows:number,k:number,n:number,epilogue:Epilogue,compensate:boolean){
  const m=this.groupRows(rows,compensate),tile=this.tile(n,rows);
  const key=this.key(rows,k,n,epilogue,compensate);
  if(this.pipelines.has(key))return;
  const bias=epilogue.includes('bias'),residual=epilogue.includes('residual'),gelu=epilogue.includes('gelu');
  // A compensated tile pairs 16 high rows with the same 16 low rows.
  // Both products share the weight loads but retain independent FP32 sums.
  // The shared kernel visits the two bands in the same lane order (32
  // lanes × 4 values). Keep each lane's high results until its low band.
  const lowOffset=Math.ceil(rows/m)*m*k,band=16*tile;
  const saveHigh=compensate?`
    let slot=(off%${band}u)/128u;
    if(off<${band}u){high[slot]=acc;}else `:'';
  const code=preamble+`
const STRIDE_A:u32=${k}u;
const STRIDE_B:u32=${n}u;
@group(0) @binding(0) var<storage,read> a:array<f16>;
@group(0) @binding(1) var<storage,read> b:array<f16>;
@group(0) @binding(2) var<storage,read_write> y:array<vec4f>;
${bias?'@group(0) @binding(3) var<storage,read> bias:array<vec4f>;':''}
${residual?`@group(0) @binding(${bias?4:3}) var<storage,read> residual:array<vec4f>;`:''}
`+product({
   m:compensate?32:m,n:tile,k,transpose:false,storeRows:16,
   setup:compensate?`var high:array<vec4f,${band/128}>;`:'',
   rowIndex:compensate?`g.y*16u+(off/${tile}u)%16u`:undefined,
   left:i=>compensate?`${i?lowOffset:0}u+g.y*16u*STRIDE_A+t`:`(r+${i}u)*STRIDE_A+t`,
   right:j=>`t*STRIDE_B+c+${j}u`,
   store:`${saveHigh}if(row<${rows}u){
     let i=(row*STRIDE_B+col)/4u;
     let value=acc${compensate?'+high[slot]':''}${bias?'+bias[col/4u]':''};
     y[i]=${gelu?'0.5*value*(vec4f(1.0)+tanh(clamp(0.7978845608*(value+0.044715*value*value*value),vec4f(-10.0),vec4f(10.0))))':residual?'value+residual[i]':'value'};
   }`,
  });
  this.pipelines.set(key,await this.cache.get(code));
 }
 async prepare(rows:number,k:number,n:number,epilogues:readonly Epilogue[]=['none','bias'],precisions?:readonly boolean[]){
  if(!this.matrix||rows<=1||k%16||n%16)return;
  const modes=precisions??[true];
  await Promise.all(modes.flatMap(compensate=>epilogues.map(e=>this.preparePipeline(rows,k,n,e,compensate))));
 }
 // Returns true only for fused matrix cases; callers preserve portable epilogues.
 fused(weight:PackedMatrix,rows:number){return this.eligible(weight,rows);}
 run(input:GPUBuffer,rows:number,request:MatrixRequest,compensate?:boolean):GPUBuffer{
  if(!this.eligible(request.weight,rows))return this.portable.run(input,rows,request.weight,false);
  return this.runMany(input,rows,[request],compensate)[0];
 }
 /** Project several matrices sharing the identical activation. Pack it once,
  * submit one compute pass, keep exact per-projection FP32 outputs.
  */
 runMany(input:GPUBuffer,rows:number,requests:readonly MatrixRequest[],precision?:boolean):GPUBuffer[]{
  if(requests.length===0)return [];
  const k=requests[0].weight.rows;
  if(requests.some(r=>r.weight.rows!==k||!this.eligible(r.weight,rows)))throw Error('Incompatible GMR matrix batch');
  const compensate=precision??true,m=this.groupRows(rows,compensate);
  const padded=Math.ceil(rows/m)*m*k;
  const a=this.allocator,d=a.device;
  const packed=a.acquire(padded*2*(compensate?2:1)),outputs:GPUBuffer[]=[];
  try{
   const params=a.uniform(new Uint32Array([rows*k,padded,compensate?1:0,0]));
   const enc=d.createCommandEncoder(),pass=a.beginPass(enc,`gmr-matrix-${rows}x${k}x${requests.map(r=>r.weight.columns).join('+')}`);
   pass.setPipeline(this.convert!);
   pass.setBindGroup(0,d.createBindGroup({layout:this.convert!.getBindGroupLayout(0),entries:[input,packed,params].map((buffer,binding)=>({binding,resource:{buffer}}))}));
   pass.dispatchWorkgroups(Math.ceil(padded/256));
   for(const request of requests){
    const {weight,bias,residual}=request,n=weight.columns,tile=this.tile(n,rows);
    const output=a.acquire(rows*n*4);outputs.push(output);
    const key=this.key(rows,k,n,epilogueOf(request),compensate),pipeline=this.pipelines.get(key);
    if(!pipeline)throw Error('GMR projection not prepared '+key);
    pass.setPipeline(pipeline);
    const buffers=[packed,weight.buffer,output,...(bias?[bias]:[]),...(residual?[residual]:[])];
    pass.setBindGroup(0,d.createBindGroup({layout:pipeline.getBindGroupLayout(0),
      entries:buffers.map((buffer,binding)=>({binding,resource:{buffer}}))}));
    pass.dispatchWorkgroups(n/tile,Math.ceil(rows/m));
   }
   pass.end();a.submit(enc.finish());
   return outputs;
  }catch(error){for(const output of outputs)a.release(output);throw error;}
  finally{a.release(packed);}
 }
 dispose(){this.cache.clear();this.pipelines.clear();}
}
