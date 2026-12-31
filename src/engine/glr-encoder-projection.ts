// GLR encoder only: activation already stored in FP16 by LayerNorm/GELU.
// Keep FP32 matrix accumulation and fuse the same bias/residual/GELU operations.
import {preamble,product} from '@bb-studio/gpu-inference/subgroup-matrix';
import type {PackedMatrix} from './matmul.js';
import type {TensorAllocator} from './allocator.js';

type ProjectionRequest={weight:PackedMatrix;bias:GPUBuffer;residual?:GPUBuffer;gelu?:boolean};
function glrProjectionShader(rows:number,k:number,n:number,offset:number,tile:64,epilogue:'bias'|'gelu'|'residual'|'packed-qkv'){
 const packed=epilogue==='packed-qkv',half=packed||epilogue==='gelu',residual=epilogue==='residual';
 // One 64-column tile is one attention head. Round after the FP32 bias
 // addition, just as the standalone packer does. Zero the padded V rows
 // so even unused activations containing NaN cannot enter the weighted sum.
 const pack=`let i=(g.x*${Math.ceil(rows/64)*64}u+row)*16u+(col%64u)/4u;
   output[i]=select(vec4h(0.0h),vec4h(acc+bias[col/4u]),row<${rows}u);`;
 return preamble+`
const STRIDE_A:u32=${k}u;
const STRIDE_B:u32=${n}u;
@group(0) @binding(0) var<storage,read> a:array<f16>;
@group(0) @binding(1) var<storage,read> b:array<f16>;
@group(0) @binding(2) var<storage,read_write> output:array<${half?'vec4h':'vec4f'}>;
@group(0) @binding(3) var<storage,read> bias:array<vec4f>;
${residual?'@group(0) @binding(4) var<storage,read> residual:array<vec4f>;':''}
`+product({m:64,n:tile,k,transpose:false,storeRows:16,
 left:r=>`(r+${r}u)*STRIDE_A+t`,
 right:c=>`${offset/2}u+t*STRIDE_B+c+${c}u`,
 store:packed?pack:`if(row<${rows}u){let i=(row*STRIDE_B+col)/4u;let z=acc+bias[col/4u];output[i]=${half?'vec4h(0.5*z*(vec4f(1.0)+tanh(clamp(0.7978845608*(z+0.044715*z*z*z),vec4f(-10.0),vec4f(10.0)))))':residual?'z+residual[i]':'z'};}`});
}
export class GLREncoderProjection {
 // The same three shader specializations repeat across all 24 layers.
 // Look up the shape before building and hashing the generated WGSL.
 private readonly pipelines=new Map<string,GPUComputePipeline>();
 constructor(private readonly a:TensorAllocator,private readonly tile:64){}
 eligible(rows:number,input:GPUBuffer,requests:readonly ProjectionRequest[]){
  const d=this.a.device;
  return this.a.sharedMatrix&&d.limits.maxStorageBuffersPerShaderStage>=5&&d.limits.maxComputeWorkgroupStorageSize>=16*this.tile*4&&Number.isSafeInteger(rows)&&rows>=32&&requests.length>0&&
   requests.every(({weight:w,bias,residual,gelu})=>w.format==='fp16'&&Number.isSafeInteger(w.rows)&&w.rows>0&&Number.isSafeInteger(w.columns)&&w.columns>0&&w.rows%32===0&&w.columns%this.tile===0&&Number.isSafeInteger(w.offset)&&w.offset>=0&&w.offset%4===0&&w.offset+w.rows*w.columns*2<=w.buffer.size&&bias.size>=w.columns*4&&input.size>=Math.ceil(rows/64)*64*w.rows*2&&(!residual||residual.size>=rows*w.columns*4)&&!(residual&&gelu)&&w.columns/this.tile<=d.limits.maxComputeWorkgroupsPerDimension&&Math.ceil(rows/64)<=d.limits.maxComputeWorkgroupsPerDimension);
 }
 runMany(input:GPUBuffer,rows:number,requests:readonly ProjectionRequest[],packQKV=false){
  if(!this.eligible(rows,input,requests))throw Error('Unsupported GLR encoder projection');
  if(packQKV&&(!this.a.matrixAttention||requests.length!==3||requests.some(r=>r.gelu||r.residual||r.weight.columns!==requests[0].weight.columns)))throw Error('Invalid GLR attention projections');
  const a=this.a,outputs:GPUBuffer[]=[];
  try{
   const projections=requests.map(({weight:w,bias,residual,gelu})=>{
    const half=gelu||packQKV;
    const output=a.acquire((half?Math.ceil(rows/64)*64:rows)*w.columns*(half?2:4));outputs.push(output);
    const op=packQKV?'packed-qkv':gelu?'gelu':residual?'residual':'bias';
    const key=`${rows}:${w.rows}:${w.columns}:${w.offset}:${op}`;
    let pipeline=this.pipelines.get(key);
    if(!pipeline){
     pipeline=a.pipelineSync(glrProjectionShader(rows,w.rows,w.columns,w.offset,this.tile,op));
     this.pipelines.set(key,pipeline);
    }
    const buffers=[input,w.buffer,output,bias,...(residual?[residual]:[])];
    return {pipeline,bind:a.bind(pipeline,buffers),groups:w.columns/this.tile};
   });
   const label=`glr-encoder-fused-${this.tile}:${rows}x${requests[0].weight.rows}x${requests.map(r=>r.weight.columns).join('+')}`;
   a.compute(label,pass=>{
    for(const {pipeline,bind,groups} of projections){
     pass.setPipeline(pipeline);pass.setBindGroup(0,bind);
     pass.dispatchWorkgroups(groups,Math.ceil(rows/64));
    }
   });
   return outputs;
  }catch(error){for(const b of outputs)a.release(b);throw error;}
 }
}
