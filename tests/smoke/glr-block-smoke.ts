import {TensorAllocator} from '../../src/engine/allocator';
import {TransformerBlock,type Linear,type Norm} from '../../src/engine/block';
type Entry={shape:number[];offset:number;bytes:number;format?:"fp32"|"fp16"};
export async function smoke(full=false,policy="fp32"){
 const adapter=await navigator.gpu.requestAdapter();if(!adapter)throw Error('No adapter');
 const device=await adapter.requestDevice();const alloc=new TensorAllocator(device,256*1024*1024);
 const base='/native-fixture/';const suffix=policy==='fp32'?'':'-'+policy;
 const [manifest,weights,input,expected]=await Promise.all([fetch(base+'manifest'+suffix+'.json').then(r=>r.json()) as Promise<Record<string,Entry[]>>, ...['weights'+suffix+'.bin',full?'input.bin':'input-small.bin',full?'output'+suffix+'.bin':'output-small'+suffix+'.bin'].map(n=>fetch(base+n).then(r=>r.arrayBuffer()))] as const);
 const upload=(a:ArrayBuffer,offset=0,bytes=a.byteLength)=>{const b=alloc.acquire(bytes);device.queue.writeBuffer(b,0,a,offset,bytes);return b;};
 const load=(e:Entry)=>upload(weights,e.offset,e.bytes);
 const linear=(name:string):Linear=>{const [w,b]=manifest[name];return {weight:{buffer:load(w),rows:w.shape[0],columns:w.shape[1],format:w.format??'fp32',offset:0},bias:load(b)};};
 const norm=(name:string):Norm=>{const [g,b]=manifest[name];return {gamma:load(g),beta:load(b),epsilon:1e-6};};
 const read=device.createBuffer({size:expected.byteLength,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
 try{
 device.pushErrorScope('validation');
 const block=await TransformerBlock.create(alloc);
 const w={norm1:norm('norm1'),norm2:norm('norm2'),q:linear('q'),k:linear('k'),v:linear('v'),projection:linear('projection'),up:linear('up'),down:linear('down')};
 const start=performance.now();const out=block.run(upload(input),full?1026:17,16,64,w,1);
 const enc=device.createCommandEncoder();enc.copyBufferToBuffer(out,0,read,0,expected.byteLength);device.queue.submit([enc.finish()]);await read.mapAsync(GPUMapMode.READ);
 const error=await device.popErrorScope();if(error)throw Error(error.message);
 const actual=new Float32Array(read.getMappedRange()),ref=new Float32Array(expected);let max=0,sum=0;
 for(let i=0;i<ref.length;i++){const e=Math.abs(actual[i]-ref[i]);max=Math.max(max,e);sum+=e;}
 read.unmap();const result={max,mean:sum/ref.length,ms:performance.now()-start,stats:alloc.stats};if(!Number.isFinite(max)||max>0.002)throw Error(JSON.stringify(result));return result;
 }finally{read.destroy();alloc.destroy();device.destroy();}
}
