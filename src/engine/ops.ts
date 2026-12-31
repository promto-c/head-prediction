import halfShader from '../kernels/transformer-ops-f16.wgsl?raw';
import normShader from '../kernels/layer-norm-subgroup32.wgsl?raw';
import shader from '../kernels/transformer-ops.wgsl?raw';
import {TensorAllocator} from './allocator.js';

export type Operator = 'layerNorm'|'softmax'|'gelu'|'add'|'mul'|'bias'|'biasGelu'|'biasAdd';
const codes: Record<Operator,number>={layerNorm:0,softmax:1,gelu:2,add:3,mul:4,bias:5,biasGelu:6,biasAdd:7};

export class TransformerOps {
  private constructor(private allocator:TensorAllocator,private pipeline:GPUComputePipeline,private half?:GPUComputePipeline,
    private norm?:GPUComputePipeline,private halfNorm?:GPUComputePipeline){}
  static async create(allocator:TensorAllocator){
    const device=allocator.device;
    const [pipeline,half,norm,halfNorm]=await Promise.all([
      allocator.pipeline(shader),
      device.features.has('shader-f16')?allocator.pipeline(halfShader):undefined,
      allocator.sharedMatrix?allocator.pipeline('enable subgroups; alias Scalar=f32;\n'+normShader):undefined,
      allocator.sharedMatrix?allocator.pipeline('enable subgroups, f16; alias Scalar=f16;\n'+normShader):undefined,
    ]);
    return new TransformerOps(allocator,pipeline,half,norm,halfNorm);
  }
  run(op:Operator,x:GPUBuffer,rows:number,cols:number,y?:GPUBuffer,bias?:GPUBuffer,epsilon=1e-5,half=false){
    const device=this.allocator.device;
    if(![rows,cols].every(v=>Number.isSafeInteger(v)&&v>0)||rows>device.limits.maxComputeWorkgroupsPerDimension||x.size<rows*cols*4)throw Error('Invalid operator shape');
    if(op==='layerNorm'&&(!y||!bias||y.size<cols*4||bias.size<cols*4||!(epsilon>0)))throw Error('Invalid normalization parameters');
    if((op==='add'||op==='mul'||op==='biasAdd')&&(!y||y.size<rows*cols*4))throw Error('Invalid binary operand');
    if((op==='bias'||op==='biasGelu'||op==='biasAdd')&&(!bias||bias.size<cols*4))throw Error('Invalid bias');
    if(half&&!this.half)throw Error("FP16 operator unavailable");
    const norm=op==='layerNorm'&&cols===1024?(half?this.halfNorm:this.norm):undefined;
    const pipeline=norm??(half?this.half!:this.pipeline);
    // GLREncoderProjection loads a complete 64-row tile even at the tail.
    const storageRows=half&&this.allocator.sharedMatrix&&cols%32===0?Math.ceil(rows/64)*64:rows;
    const out=this.allocator.acquire(storageRows*cols*(half?2:4));
    try{
      const data=new ArrayBuffer(16);new Uint32Array(data).set([rows,cols,codes[op]]);new Float32Array(data)[3]=epsilon;
      const params=this.allocator.uniform(new Uint32Array(data));
      const bind=this.allocator.bind(pipeline,[x,y??x,bias??x,out,params]);
      this.allocator.compute("ops-"+op,pass=>{
        pass.setPipeline(pipeline);pass.setBindGroup(0,bind);pass.dispatchWorkgroups(rows);
      });
      return out;
    }catch(e){this.allocator.release(out);throw e;}
  }
}
