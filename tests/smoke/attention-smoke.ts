import {TensorAllocator} from '../../src/engine/allocator';
import {Attention} from '../../src/engine/attention';
export async function smoke(context=9){
 const adapter=await navigator.gpu.requestAdapter();if(!adapter)throw Error('No adapter');
 const device=await adapter.requestDevice();const alloc=new TensorAllocator(device,65536);
 const t=5,h=3,d=7,n=t*h*d;
 const arrays=[0,1,2].map(s=>Float32Array.from({length:s===0?n:context*h*d},(_,i)=>Math.sin(i*1.3+s)*3));
 const buffers=arrays.map(a=>{const b=alloc.acquire(a.byteLength);device.queue.writeBuffer(b,0,a);return b;});
 const read=device.createBuffer({size:n*4,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
 try{
 const op=await Attention.create(alloc);const out=op.run(buffers[0],buffers[1],buffers[2],t,h,d,1/Math.sqrt(d),context);
 const enc=device.createCommandEncoder();enc.copyBufferToBuffer(out,0,read,0,n*4);device.queue.submit([enc.finish()]);await read.mapAsync(GPUMapMode.READ);
 const actual=new Float32Array(read.getMappedRange());let max=0;
 const ix=(i:number,j:number,l:number)=>(i*h+j)*d+l;
 for(let i=0;i<t;i++)for(let j=0;j<h;j++){
 const scores=Array.from({length:context},(_,s)=>Array.from({length:d},(_,l)=>arrays[0][ix(i,j,l)]*arrays[1][ix(s,j,l)]).reduce((a,b)=>a+b,0)/Math.sqrt(d));
 const weights=scores.map(s=>Math.exp(s-Math.max(...scores)));const sum=weights.reduce((a,b)=>a+b,0);
 for(let l=0;l<d;l++){const expected=weights.reduce((a,w,s)=>a+w*arrays[2][ix(s,j,l)],0)/sum;max=Math.max(max,Math.abs(expected-actual[ix(i,j,l)]));}
 }
 read.unmap();alloc.release(out);if(!Number.isFinite(max)||max>1e-5)throw Error('Attention mismatch '+max);return {max,tokens:t,context,heads:h,width:d};
 }finally{read.destroy();alloc.destroy();device.destroy();}
}
