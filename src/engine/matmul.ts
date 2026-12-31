import halfInput from '../kernels/matmul-f16-input.wgsl?raw';
import halfInputVec4 from '../kernels/matmul-f16-input-vec4.wgsl?raw';
import matrixShader from '../kernels/matmul-f16-matrix.wgsl?raw';
import {preamble,product} from '@bb-studio/gpu-inference/subgroup-matrix';
import {inputMajorFp16RegisterShader} from '@bb-studio/gpu-inference/matrix-kernels';
import register64Shader from '../kernels/matmul-fp16-register64.wgsl?raw';
import fp32 from '../kernels/matmul-fp32-tiled.wgsl?raw';
import fp16 from '../kernels/matmul-fp16-tiled.wgsl?raw';
import type {TransformerOps} from './ops.js';
import {TensorAllocator} from './allocator.js';

type WeightFormat = 'fp32' | 'fp16';
export interface PackedMatrix {
  buffer: GPUBuffer;
  rows: number;
  columns: number;
  format: WeightFormat;
  offset: number;
}

/** Direct storage tile with the shared 32-lane FP16/FP32 matrix microkernel.
 * Rows are padded by the producer; tail rows are never written to the result.
 * The model's packed matrix is input-major [K,N], not transposed OI.
 */
function sharedHalfMatrixShader(rows:number,k:number,n:number,offset:number){
  return preamble+`
const STRIDE_A:u32=${k}u;
const STRIDE_B:u32=${n}u;
@group(0) @binding(0) var<storage,read> a:array<f16>;
@group(0) @binding(1) var<storage,read> b:array<f16>;
@group(0) @binding(2) var<storage,read_write> output:array<vec4f>;
`+product({m:32,n:32,k,transpose:false,
    left:r=>`(r+${r}u)*STRIDE_A+t`,
    right:c=>`${offset/2}u+t*STRIDE_B+c+${c}u`,
    store:`if(row<${rows}u){output[(row*STRIDE_B+col)/4u]=acc;}`});
}
type Epilogue={bias?:GPUBuffer;residual?:GPUBuffer;gelu?:boolean};

export class MatrixMultiply {
  private constructor(private readonly allocator: TensorAllocator,
    private readonly pipelines: Record<WeightFormat, GPUComputePipeline>,private readonly register:GPUComputePipeline,private readonly legacyMatrix?:GPUComputePipeline,private readonly half?:GPUComputePipeline,
    private readonly register64?:GPUComputePipeline,private readonly portableVec4?:{half:GPUComputePipeline;float:GPUComputePipeline}) {}
  static async create(allocator: TensorAllocator,halfActivations=true) {
    const device = allocator.device;
    const compile = (code: string) => allocator.pipeline(code);
    const [f, h, r] = await Promise.all([compile(fp32), compile(fp16),compile(inputMajorFp16RegisterShader({nativeHalf:device.features.has("shader-f16"),halfActivations}))]);
    const legacyMatrix=!allocator.sharedMatrix&&device.features.has("chromium-experimental-subgroup-matrix" as GPUFeatureName)?await compile(matrixShader):undefined;
    // Use the wider register tile only on the qualified GLR resident tier.
    // Portable GMR retains full-precision activations.
    const register64=allocator.sharedMatrix&&halfActivations&&device.limits.maxStorageBuffersPerShaderStage>=5&&device.limits.maxComputeWorkgroupStorageSize>=8192
      ?await compile(register64Shader):undefined;
    // The 64-lane portable tier benefits from contiguous vector loads and larger N tiles.
    const portableVec4=!allocator.sharedMatrix&&halfActivations&&device.features.has('shader-f16')&&device.adapterInfo.subgroupMinSize>=64&&device.limits.maxComputeWorkgroupStorageSize>=6144?{half:await compile(halfInputVec4),float:await compile(halfInputVec4.replace('alias Input=vec4h;','alias Input=vec4f;'))}:undefined;
    return new MatrixMultiply(allocator, {fp32:f, fp16:h},r,legacyMatrix,device.features.has("shader-f16")?await compile(halfInput):undefined,register64,portableVec4);
  }
  private useWide(rows:number,w:PackedMatrix){
    return !!this.register64&&w.format==='fp16'&&rows>=64&&w.rows%32===0&&w.columns%64===0&&w.offset%8===0;
  }
  /** GLR projections with FP32 activations. Apply bias before the residual or GELU. */
  project(ops:TransformerOps,input:GPUBuffer,rows:number,weight:PackedMatrix,post:Epilogue){
    const {bias,residual,gelu}=post;
    if((bias&&bias.size<weight.columns*4)||(residual&&residual.size<rows*weight.columns*4)||(residual&&gelu))
      throw Error('Invalid projection operands');
    if(this.useWide(rows,weight))return this.multiply(input,rows,weight,false,post);
    const y=this.run(input,rows,weight);
    if(!bias&&!residual&&!gelu)return y;
    try{
      const op=gelu?(bias?'biasGelu':'gelu'):residual?(bias?'biasAdd':'add'):'bias';
      return ops.run(op,y,rows,weight.columns,residual,bias);
    }finally{this.allocator.release(y);}
  }
  run(input:GPUBuffer,rows:number,weight:PackedMatrix,half=false){
    return this.multiply(input,rows,weight,half);
  }
  private multiply(input:GPUBuffer,rows:number,weight:PackedMatrix,half:boolean,post?:Epilogue):GPUBuffer {
    const {rows:k, columns:n, offset, format} = weight;
    if (![rows,k,n].every(v=>Number.isSafeInteger(v)&&v>0)) throw Error('Invalid matrix dimensions');
    if (input.size < rows*k*(half?2:4)) throw Error('Input buffer too small');
    if (format!=='fp32'&&format!=='fp16') throw Error('Unsupported matrix weight format');
    const bytes = k*n*(format==='fp32'?4:2);
    if (!Number.isSafeInteger(offset)||offset<0||(format==='fp32'&&offset%4!==0)||(format==='fp16'&&offset%2!==0)||offset+bytes>weight.buffer.size) throw Error('Invalid packed weights');
    const tiled=format==="fp16"&&rows>=32;
    if(half&&(!this.half||format!=="fp16"||!tiled))throw Error("Unsupported FP16 activation matrix");
    const useMatrix=half&&this.allocator.sharedMatrix&&rows>=32&&n%32===0&&k%32===0&&
      offset%4===0&&input.size>=Math.ceil(rows/32)*32*k*2;
    const usePortableVec4=!!this.portableVec4&&format==='fp16'&&rows>=32&&n%64===0&&k%32===0&&offset%8===0;
    const useLegacy=!half&&format==="fp16"&&rows>=32&&n%2===0&&offset%4===0&&!!this.legacyMatrix;
    const wide=!half&&this.useWide(rows,weight);
    const bits=(post?.bias?1:0)+(post?.residual?2:0)+(post?.gelu?4:0);
    const pipeline = wide?this.register64!:useMatrix?this.allocator.pipelineSync(sharedHalfMatrixShader(rows,k,n,offset)):usePortableVec4?this.portableVec4![half?'half':'float']:half?this.half!:useLegacy?this.legacyMatrix!:tiled?this.register:this.pipelines[format];
    const output = this.allocator.acquire(rows*n*4);
    try {
      const params=useMatrix?undefined:this.allocator.uniform(new Uint32Array([rows,n,k,offset,wide?bits:0]));
      const buffers=[input,weight.buffer,output];
      if(params)buffers.push(params);
      // Disabled read-only operands share the input binding and are never read.
      if(wide)buffers.push(post?.bias??input,post?.residual??input);
      const group=this.allocator.bind(pipeline,buffers);
      const label=(wide?"register64-":useMatrix?"matrix-":useLegacy?"legacy-matrix-":usePortableVec4?(half?"matmul-half-input-vec4-":"matmul-vec4-"):half?"matmul-half-input-":"matmul-")+format+":"+rows+"x"+k+"x"+n;
      const colsPerGroup=wide||usePortableVec4?64:tiled?32:8;
      const rowsPerGroup=wide?64:useLegacy?16:tiled?32:8;
      this.allocator.compute(label,pass=>{
        pass.setPipeline(pipeline);pass.setBindGroup(0,group);
        pass.dispatchWorkgroups(Math.ceil(n/colsPerGroup),Math.ceil(rows/rowsPerGroup));
      });
      return output;
    } catch(error) {
      this.allocator.release(output);
      throw error;
    }
  }
}
