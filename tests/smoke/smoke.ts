import {TensorAllocator} from '../../src/engine/allocator';
import {MatrixMultiply} from '../../src/engine/matmul';

export async function smoke() {
  const adapter=await navigator.gpu.requestAdapter();
  if (!adapter) throw Error('No GPU adapter');
  const device=await adapter.requestDevice();
  const allocator=new TensorAllocator(device,4096);
  const op=await MatrixMultiply.create(allocator);
  const a=allocator.acquire(24);
  const w=allocator.acquire(24);
  const read=device.createBuffer({size:16,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
  try {
    device.queue.writeBuffer(a,0,new Float32Array([1,2,3,4,5,6]));
    const results: Record<string,number[]>={};
    for(const format of ['fp32','fp16'] as const) {
      const weight=format==='fp32'?new Float32Array([1,0,0,1,1,1]):new Uint16Array([0x3c00,0,0,0x3c00,0x3c00,0x3c00]);
      device.queue.writeBuffer(w,0,weight);
      const out=op.run(a,2,{buffer:w,rows:3,columns:2,format,offset:0});
      const encoder=device.createCommandEncoder();encoder.copyBufferToBuffer(out,0,read,0,16);device.queue.submit([encoder.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      results[format]=Array.from(new Float32Array(read.getMappedRange()));read.unmap();
      allocator.release(out);
      if(results[format].some((v,i)=>Math.abs(v-[4,5,10,11][i])>1e-6))throw Error(format+' mismatch '+results[format]);
    }
    return {results,stats:allocator.stats};
  } finally {read.destroy();allocator.destroy();device.destroy();}
}
