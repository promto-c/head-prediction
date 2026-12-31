import {TensorAllocator} from '../../src/engine/allocator';
import {Refinement} from '../../src/engine/refinement';
export async function smoke(){
 const adapter=await navigator.gpu.requestAdapter();if(!adapter)throw Error('No adapter');
 const d=await adapter.requestDevice(),a=new TensorAllocator(d,128*1024*1024);
 const load=(n:string)=>fetch('/native-fixture/'+n).then(r=>r.arrayBuffer());
 const upload=(x:ArrayBuffer)=>{const b=a.acquire(x.byteLength);d.queue.writeBuffer(b,0,x);return b;};
 const input=upload(await load('input.bin')),expected=await load('refined.bin');
 let out=upload(await load('output.bin'));
 const op=await Refinement.create(a);d.pushErrorScope('validation');
 const manifest=await fetch('/native-fixture/refine.json').then(r=>r.json()) as {file:string;weights:Record<string,{offset:number;bytes:number}>}[];
 for(const shard of manifest){
  const raw=await load(shard.file);
  const w=Object.fromEntries(Object.entries(shard.weights).map(([k,e])=>[k,upload(raw.slice(e.offset,e.offset+e.bytes))]));
  const next=op.run(input,21,out,w);
  await d.queue.onSubmittedWorkDone();
  a.release(out);for(const b of Object.values(w))a.release(b);out=next;
 }
 const read=d.createBuffer({size:expected.byteLength,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
 const enc=d.createCommandEncoder();enc.copyBufferToBuffer(out,0,read,0,read.size);d.queue.submit([enc.finish()]);await read.mapAsync(GPUMapMode.READ);
 const err=await d.popErrorScope();if(err)throw Error(err.message);
 const actual=new Float32Array(read.getMappedRange()),ref=new Float32Array(expected);let max=0,sum=0;
 for(let i=0;i<ref.length;i++){const e=Math.abs(actual[i]-ref[i]);max=Math.max(max,e);sum+=e;}
 const result={max,mean:sum/ref.length,values:ref.length};read.unmap();read.destroy();a.destroy();d.destroy();
 if(!Number.isFinite(max)||max>.002)throw Error(JSON.stringify(result));return result;
}
