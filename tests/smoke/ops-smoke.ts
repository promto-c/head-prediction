import {TensorAllocator} from '../../src/engine/allocator';
import {TransformerOps,type Operator} from '../../src/engine/ops';
export async function smoke(){
 const adapter=await navigator.gpu.requestAdapter();if(!adapter)throw Error('No adapter');
 const device=await adapter.requestDevice();const alloc=new TensorAllocator(device,65536);
 try{
 const ops=await TransformerOps.create(alloc);
 const rows=2,cols=129;const values=Float32Array.from({length:rows*cols},(_,i)=>Math.sin(i)*3+(i>=cols?100:0));
 const upload=(v:Float32Array)=>{const b=alloc.acquire(v.byteLength);device.queue.writeBuffer(b,0,v);return b;};
 const x=upload(values),gamma=upload(new Float32Array(cols).fill(1.2)),bias=upload(new Float32Array(cols).fill(.2));
 const read=device.createBuffer({size:values.byteLength,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
 const results:Record<string,number>={};
 try{
 for(const op of ['layerNorm','softmax','gelu','add','mul','bias'] as Operator[]){
 const out=ops.run(op,x,rows,cols,op==='layerNorm'?gamma:x,bias);
 const enc=device.createCommandEncoder();enc.copyBufferToBuffer(out,0,read,0,values.byteLength);device.queue.submit([enc.finish()]);await read.mapAsync(GPUMapMode.READ);
 const actual=new Float32Array(read.getMappedRange());let max=0;
 for(let r=0;r<rows;r++){
 const row=Array.from(values.slice(r*cols,(r+1)*cols));const mean=row.reduce((a,b)=>a+b,0)/cols;const variance=row.reduce((a,b)=>a+(b-mean)**2,0)/cols;const peak=Math.max(...row);const sum=row.reduce((a,b)=>a+Math.exp(b-peak),0);
 for(let j=0;j<cols;j++){const v=row[j];const ref=op==='layerNorm'?(v-mean)/Math.sqrt(variance+1e-5)*1.2+.2:op==='softmax'?Math.exp(v-peak)/sum:op==='gelu'?.5*v*(1+Math.tanh(.7978845608*(v+.044715*v**3))):op==='add'?v+v:op==='mul'?v*v:v+.2;max=Math.max(max,Math.abs(actual[r*cols+j]-ref));}
 }
 read.unmap();alloc.release(out);results[op]=max;if(!Number.isFinite(max)||max>0.002)throw Error(op+' error '+max);
 }
 return results;
 }finally{read.destroy();}
 }finally{alloc.destroy();device.destroy();}
}
