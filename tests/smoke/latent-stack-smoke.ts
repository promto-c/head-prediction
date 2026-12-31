import {TensorAllocator} from '../../src/engine/allocator';
import {LatentStack} from '../../src/engine/latent-stack';
export async function smoke(){
 const adapter=await navigator.gpu.requestAdapter();if(!adapter)throw Error('No adapter');
 const d=await adapter.requestDevice(),a=new TensorAllocator(d,128*1024*1024);
 const names='gamma beta project projectBias contextGamma contextBeta v vBias k kBias q out residual gamma2 beta2 up upBias down downBias'.split(' ');
 const load=(n:string)=>fetch('/native-fixture/'+n+'.bin').then(r=>r.arrayBuffer());
 const upload=(x:ArrayBuffer)=>{const b=a.acquire(x.byteLength);d.queue.writeBuffer(b,0,x);return b;};
 const w=Object.fromEntries(await Promise.all(names.map(async n=>[n,upload(await load(n))])));
 const input=upload(await load('input')),expected=await load('context');
 const op=await LatentStack.create(a);d.pushErrorScope('validation');
 const manifest=await fetch('/native-fixture/manifest.json').then(r=>r.json());
 const out=await op.run(input,17,w,manifest,n=>fetch('/native-fixture/'+n).then(r=>r.arrayBuffer()));
 const read=d.createBuffer({size:expected.byteLength,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
 const enc=d.createCommandEncoder();enc.copyBufferToBuffer(out,0,read,0,read.size);d.queue.submit([enc.finish()]);await read.mapAsync(GPUMapMode.READ);
 const err=await d.popErrorScope();if(err)throw Error(err.message);
 const actual=new Float32Array(read.getMappedRange()),ref=new Float32Array(expected);let max=0,sum=0;
 for(let i=0;i<ref.length;i++){const e=Math.abs(actual[i]-ref[i]);max=Math.max(max,e);sum+=e;}
 const result={max,mean:sum/ref.length,values:ref.length};read.unmap();read.destroy();a.destroy();d.destroy();
 if(!Number.isFinite(max)||max>.002)throw Error(JSON.stringify(result));return result;
}
