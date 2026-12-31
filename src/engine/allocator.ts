/// <reference types="@webgpu/types" />
import {createAsyncPipelineCache,createSyncPipelineCache,readMappedBufferCopy,timestampMilliseconds} from "@bb-studio/gpu-inference/compute-support";
import {supportsSubgroupMatrix} from "@bb-studio/gpu-inference/subgroup-matrix";

/** Owns reusable GPU storage; queue order protects reuse after submission. */
export class TensorAllocator {
  private readonly free = new Map<number, GPUBuffer[]>();
  private readonly live = new Map<GPUBuffer, number>();
  private readonly uniforms = new Map<string,GPUBuffer>();
  private readonly layouts = new WeakMap<GPUComputePipeline,GPUBindGroupLayout>();
  private pending?:GPUCommandBuffer[];
  private active?:{encoder:GPUCommandEncoder;pass:GPUComputePassEncoder};
  private reserved = 0;
  private peakReserved = 0;
  private timings: {label:string;query:GPUQuerySet;buffer:GPUBuffer}[]=[];
  profiling=false;
  private readonly pipelines:ReturnType<typeof createAsyncPipelineCache>;
  private readonly dynamicPipelines:ReturnType<typeof createSyncPipelineCache>;
  readonly sharedMatrix:boolean;
  readonly matrixAttention:boolean;
  pipeline(code:string){return this.pipelines.get(code);}
  pipelineSync(code:string){return this.dynamicPipelines.get(code);}
  bind(pipeline:GPUComputePipeline,buffers:GPUBuffer[]){
    let layout=this.layouts.get(pipeline);
    if(!layout){
      layout=pipeline.getBindGroupLayout(0);
      this.layouts.set(pipeline,layout);
    }
    return this.device.createBindGroup({layout,entries:buffers.map((buffer,binding)=>({binding,resource:{buffer}}))});
  }
  /** Record one synchronous layer. All operators must use compute() or submit()
   * so a recycled activation is read before the next operator overwrites it.
   * Keep queue writes, readbacks and progress callbacks outside the layer. */
  batch<T>(record:()=>T){
    if(this.pending)throw Error('Nested GPU batch');
    this.pending=[];
    try{
      const result=record();
      this.flush();
      return result;
    }finally{
      this.active=undefined;
      this.pending=undefined;
    }
  }
  /** Consecutive dispatches on the shared matrix tier can share a compute
   * pass. Allocate tensors and uniforms first, since memory pressure can
   * flush the current pass. Other tiers keep per-operator passes.
   * Profiling keeps separate timestamp boundaries for each operator. */
  compute(label:string,record:(pass:GPUComputePassEncoder)=>void){
    if(this.pending&&this.sharedMatrix&&!this.profiling){
      if(!this.active){
        const encoder=this.device.createCommandEncoder();
        this.active={encoder,pass:encoder.beginComputePass()};
      }
      record(this.active.pass);
      return;
    }
    const encoder=this.device.createCommandEncoder();
    const pass=this.beginPass(encoder,label);
    record(pass);
    pass.end();
    this.submit(encoder.finish());
  }
  private finishPass(){
    if(!this.active)return;
    const {encoder,pass}=this.active;
    this.active=undefined;
    pass.end();
    this.pending!.push(encoder.finish());
  }
  submit(command:GPUCommandBuffer){
    this.finishPass();
    if(this.pending)this.pending.push(command);
    else this.device.queue.submit([command]);
  }
  private flush(){
    this.finishPass();
    if(!this.pending?.length)return;
    this.device.queue.submit(this.pending);
    this.pending=[];
  }
  /** Shape and operator parameters repeat across layers and frames. Store
   * their exact bit patterns once, independently of reusable activations. */
  uniform(words:Uint32Array){
    const key=words.join(',');
    const cached=this.uniforms.get(key);
    if(cached)return cached;
    const buffer=this.device.createBuffer({size:words.byteLength,usage:GPUBufferUsage.UNIFORM,mappedAtCreation:true});
    new Uint32Array(buffer.getMappedRange()).set(words);
    buffer.unmap();
    // The native models have a small fixed set of shapes. Bound the cache
    // for callers that vary the row count between predictions.
    if(this.uniforms.size>=128){
      this.flush();
      const first=this.uniforms.keys().next().value!;
      this.uniforms.get(first)!.destroy();
      this.uniforms.delete(first);
    }
    this.uniforms.set(key,buffer);
    return buffer;
  }
  /** One GPU round trip for all output heads. Give each result its own
   * ArrayBuffer so callers can transfer them independently to a worker. */
  async readOutputs(outputs:GPUBuffer[]){
    const size=outputs.reduce((sum,b)=>sum+b.size,0);
    const read=this.device.createBuffer({size,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
    try{
      const enc=this.device.createCommandEncoder();
      let offset=0;
      for(const b of outputs){
        enc.copyBufferToBuffer(b,0,read,offset,b.size);
        offset+=b.size;
      }
      this.device.queue.submit([enc.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const data=new Float32Array(read.getMappedRange());
      offset=0;
      return outputs.map(b=>{
        const start=offset;
        offset+=b.size/4;
        return data.slice(start,offset);
      });
    }finally{read.destroy();}
  }
  beginPass(enc:GPUCommandEncoder,label:string){
    if(!this.profiling)return enc.beginComputePass();
    const query=this.device.createQuerySet({type:"timestamp",count:2});
    let buffer:GPUBuffer|undefined;
    try{
      buffer=this.device.createBuffer({size:16,usage:GPUBufferUsage.QUERY_RESOLVE|GPUBufferUsage.COPY_SRC});
      const pass=enc.beginComputePass({timestampWrites:{querySet:query,beginningOfPassWriteIndex:0,endOfPassWriteIndex:1}});
      this.timings.push({label,query,buffer});return pass;
    }catch(error){query.destroy();buffer?.destroy();throw error;}
  }
  async collectTimings(){
    const entries=this.timings.splice(0);if(!entries.length)return {};
    let read:GPUBuffer|undefined;
    try{const staging=read=this.device.createBuffer({size:entries.length*16,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});const enc=this.device.createCommandEncoder();entries.forEach((e,i)=>{enc.resolveQuerySet(e.query,0,2,e.buffer,0);enc.copyBufferToBuffer(e.buffer,0,staging,i*16,16);});this.device.queue.submit([enc.finish()]);const values=new BigUint64Array(await readMappedBufferCopy(read));const totals:Record<string,{ms:number,count:number}>={};entries.forEach((e,i)=>{const t=totals[e.label]??={ms:0,count:0};t.ms+=timestampMilliseconds(values,i*2,i*2+1);t.count++;});return totals;}finally{read?.destroy();for(const e of entries){e.query.destroy();e.buffer.destroy();}}
  }
  constructor(readonly device: GPUDevice, readonly budget: number, useSharedMatrix=false,useMatrixAttention=false) {
    this.pipelines=createAsyncPipelineCache(device);
    this.dynamicPipelines=createSyncPipelineCache(device);
    this.sharedMatrix=useSharedMatrix&&supportsSubgroupMatrix(device.features,device.adapterInfo);
    this.matrixAttention=useMatrixAttention&&this.sharedMatrix&&device.limits.maxComputeWorkgroupStorageSize>=6144&&device.limits.maxStorageBuffersPerShaderStage>=6;
  }
  acquire(bytes: number): GPUBuffer {
    if (!Number.isSafeInteger(bytes) || bytes <= 0) throw Error('Invalid tensor size');
    const size = Math.ceil(bytes / 4) * 4;
    if (size > this.device.limits.maxBufferSize || size > this.device.limits.maxStorageBufferBindingSize) throw Error('Tensor exceeds GPU limits');
    const pool = this.free.get(size);
    let buffer = pool?.pop();
    if (!buffer) {
      if (this.reserved + size > this.budget) this.trim();
      if (this.reserved + size > this.budget) throw Error('GPU tensor budget exceeded');
      buffer = this.device.createBuffer({size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST});
      this.reserved += size;
      this.peakReserved = Math.max(this.peakReserved,this.reserved);
    }
    this.live.set(buffer, size);
    return buffer;
  }
  /** Call after recording the last use in queue order, including batched commands. */
  release(buffer: GPUBuffer): void {
    const size = this.live.get(buffer);
    if (size === undefined) throw Error('Unknown or already released tensor');
    this.live.delete(buffer);
    const pool = this.free.get(size) ?? [];
    pool.push(buffer);
    this.free.set(size, pool);
  }
  trim(): void {
    // A returned buffer can still be referenced by the current layer.
    this.flush();
    for (const [size, buffers] of this.free) for (const buffer of buffers) {
      buffer.destroy();
      this.reserved -= size;
    }
    this.free.clear();
  }
  get stats() { return {peakReservedBytes:this.peakReserved,reservedBytes: this.reserved, liveBytes: [...this.live.values()].reduce((a,b)=>a+b,0)}; }
  destroy(): void {
    this.trim();
    for (const buffer of this.live.keys()) buffer.destroy();
    this.live.clear();
    this.reserved = 0;
    for(const buffer of this.uniforms.values())buffer.destroy();
    this.uniforms.clear();
    this.pipelines.clear();this.dynamicPipelines.clear();
    for(const e of this.timings){e.query.destroy();e.buffer.destroy();}this.timings.length=0;
  }
}
