import {TensorAllocator} from '../../src/engine/allocator';
import {Refinement} from '../../src/engine/refinement';
import {Heads} from '../../src/engine/heads';
export async function smoke(){
 const adapter=await navigator.gpu.requestAdapter();if(!adapter)throw Error('No adapter');
 const d=await adapter.requestDevice(),a=new TensorAllocator(d,128*1024*1024);
 const load=(n:string)=>fetch('/native-fixture/'+n).then(r=>r.arrayBuffer());
 const upload=(x:ArrayBuffer)=>{const b=a.acquire(x.byteLength);d.queue.writeBuffer(b,0,x);return b;};
 const input=upload(await load('input.bin')),expected=await load('refined.bin');
 let out=upload(await load('output.bin'));
 const op=await Refinement.create(a);d.pushErrorScope('validation');
 const manifest=await fetch('/native-fixture/refine.json').then(r=>r.json()) as {file:string;weights:Record<string,{offset:number;bytes:number}>}[];
 const heads=await Heads.create(a);
 const hm=await fetch('/native-fixture/heads.json').then(r=>r.json()) as typeof manifest;
 const weights=async(shard:typeof manifest[number])=>{const raw=await load(shard.file);return Object.fromEntries(Object.entries(shard.weights).map(([k,e])=>[k,upload(raw.slice(e.offset,e.offset+e.bytes))]));};
 let coords:GPUBuffer|undefined,pixels:GPUBuffer|undefined,uncertainty:GPUBuffer|undefined;
 for(let i=0;i<8;i++){
  if(i){const w=await weights(manifest[i-1]);const next=op.run(input,21,out,w);a.release(out);for(const b of Object.values(w))a.release(b);out=next;}
  const w=await weights(hm[i]);const result=heads.predict(out,w,coords);if(coords)a.release(coords);coords=result.coords;pixels=result.pixels;uncertainty=result.uncertainty;for(const b of Object.values(w))a.release(b);
  await d.queue.onSubmittedWorkDone();
 }
 const compare=async(b:GPUBuffer,name:string)=>{
  const ref=new Float32Array(await load(name+'.bin'));
  const read=d.createBuffer({size:ref.byteLength,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
  const enc=d.createCommandEncoder();enc.copyBufferToBuffer(b,0,read,0,read.size);d.queue.submit([enc.finish()]);await read.mapAsync(GPUMapMode.READ);
  const actual=new Float32Array(read.getMappedRange());let max=0,sum=0;
  for(let i=0;i<ref.length;i++){const e=Math.abs(actual[i]-ref[i]);max=Math.max(max,e);sum+=e;}
  read.unmap();read.destroy();return {max,mean:sum/ref.length,values:ref.length};
 };
 const result={pixels:await compare(pixels!,'pixels'),variances:await compare(uncertainty!,'variances')};
 const err=await d.popErrorScope();if(err)throw Error(err.message);
 a.destroy();d.destroy();if(!Number.isFinite(result.pixels.max)||result.pixels.max>.002||!Number.isFinite(result.variances.max)||result.variances.max>.2)throw Error(JSON.stringify(result));return result;
}
