import {TensorAllocator} from '../../src/engine/allocator';
import {PatchEmbedding} from '../../src/engine/embedding';
export async function smoke(){
 const adapter=await navigator.gpu.requestAdapter();if(!adapter)throw Error('No adapter');
 const d=await adapter.requestDevice(),a=new TensorAllocator(d,128*1024*1024);
 const files=await Promise.all(['image','weight','bias','position','prefix','output'].map(n=>fetch('/native-fixture/'+n+'.bin').then(r=>r.arrayBuffer())));
 const upload=(x:ArrayBuffer)=>{const b=a.acquire(x.byteLength);d.queue.writeBuffer(b,0,x);return b;};
 const [image,w,bias,pos,prefix]=files.slice(0,5).map(upload);
 const op=await PatchEmbedding.create(a);d.pushErrorScope('validation');
 const out=op.run(image,{buffer:w,rows:588,columns:1024,format:'fp32',offset:0},bias,pos,prefix);
 const read=d.createBuffer({size:files[5].byteLength,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
 const enc=d.createCommandEncoder();enc.copyBufferToBuffer(out,0,read,0,read.size);d.queue.submit([enc.finish()]);await read.mapAsync(GPUMapMode.READ);
 const err=await d.popErrorScope();if(err)throw Error(err.message);
 const actual=new Float32Array(read.getMappedRange()),ref=new Float32Array(files[5]);let max=0,sum=0;
 for(let i=0;i<ref.length;i++){const e=Math.abs(actual[i]-ref[i]);max=Math.max(max,e);sum+=e;}
 const result={max,mean:sum/ref.length,values:ref.length};read.unmap();read.destroy();a.destroy();d.destroy();
 if(!Number.isFinite(max)||max>.002)throw Error(JSON.stringify(result));return result;
}
