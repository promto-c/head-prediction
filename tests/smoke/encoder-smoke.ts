import {TensorAllocator} from '../../src/engine/allocator';
import {Encoder,type EncoderShard} from '../../src/engine/encoder';
export async function smoke(){
 const adapter=await navigator.gpu.requestAdapter();if(!adapter)throw Error('No adapter');
 const d=await adapter.requestDevice(),a=new TensorAllocator(d,128*1024*1024);
 const load=async(n:string)=>{const r=await fetch('/native-fixture/'+n);if(!r.ok)throw Error(n);return r.arrayBuffer();};
 const [input,expected,manifest]=await Promise.all([load('input.bin'),load('output.bin'),fetch('/native-fixture/manifest.json').then(r=>r.json()) as Promise<EncoderShard[]>]);
 const x=a.acquire(input.byteLength);d.queue.writeBuffer(x,0,input);
 const op=await Encoder.create(a);d.pushErrorScope('validation');const start=performance.now();
 const out=await op.run(x,17,manifest,load);
 const read=d.createBuffer({size:expected.byteLength,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
 const enc=d.createCommandEncoder();enc.copyBufferToBuffer(out,0,read,0,read.size);d.queue.submit([enc.finish()]);await read.mapAsync(GPUMapMode.READ);
 const err=await d.popErrorScope();if(err)throw Error(err.message);
 const actual=new Float32Array(read.getMappedRange()),ref=new Float32Array(expected);let max=0,sum=0;
 for(let i=0;i<ref.length;i++){const e=Math.abs(actual[i]-ref[i]);max=Math.max(max,e);sum+=e;}
 const result={max,mean:sum/ref.length,blocks:manifest.length,ms:performance.now()-start,stats:a.stats};read.unmap();read.destroy();a.destroy();d.destroy();
 if(!Number.isFinite(max)||max>.002)throw Error(JSON.stringify(result));return result;
}
