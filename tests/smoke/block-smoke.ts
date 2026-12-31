import {TensorAllocator} from '../../src/engine/allocator';
import {TransformerBlock,type Linear} from '../../src/engine/block';
export async function smoke(){
 const adapter=await navigator.gpu.requestAdapter();if(!adapter)throw Error('No adapter');
 const device=await adapter.requestDevice();const alloc=new TensorAllocator(device,1<<20);
 const t=5,h=2,d=3,c=h*d,f=11;
 const upload=(a:number[])=>{const b=alloc.acquire(a.length*4);device.queue.writeBuffer(b,0,new Float32Array(a));return b;};
 const vals=(n:number,s:number)=>Array.from(Float32Array.from({length:n},(_,i)=>Math.sin(i*1.7+s)*.3));
 const x=vals(t*c,1),input=upload(x);
 const gamma=Array(c).fill(1),beta=vals(c,2),norm={gamma:upload(gamma),beta:upload(beta)};
 const make=(r:number,n:number,s:number)=>{const a=vals(r*n,s),b=vals(n,s+1);const gpu:Linear={weight:{buffer:upload(a),rows:r,columns:n,format:'fp32',offset:0},bias:upload(b)};return {gpu,a,b,r,n};};
 const q=make(c,c,3),k=make(c,c,4),v=make(c,c,5),p=make(c,c,6),up=make(c,f,7),down=make(f,c,8);
 const linear=(a:number[],l:ReturnType<typeof make>)=>Array.from({length:t*l.n},(_,i)=>{const row=Math.floor(i/l.n),col=i%l.n;let z=l.b[col];for(let j=0;j<l.r;j++)z+=a[row*l.r+j]*l.a[j*l.n+col];return z;});
 const normalize=(a:number[])=>a.map((z,i)=>{const row=a.slice(Math.floor(i/c)*c,Math.floor(i/c)*c+c);const m=row.reduce((a,b)=>a+b,0)/c;return (z-m)/Math.sqrt(row.reduce((a,b)=>a+(b-m)**2,0)/c+1e-5)+beta[i%c];});
 const a=normalize(x),qq=linear(a,q),kk=linear(a,k),vv=linear(a,v);
 const att=qq.map((_,i)=>{const row=Math.floor(i/c),head=Math.floor(i%c/d),col=i%c;const scores=Array.from({length:t},(_,j)=>{let s=0;for(let z=0;z<d;z++)s+=qq[row*c+head*d+z]*kk[j*c+head*d+z];return s/Math.sqrt(d);});const weights=scores.map(s=>Math.exp(s-Math.max(...scores)));return weights.reduce((a,w,j)=>a+w*vv[j*c+col],0)/weights.reduce((a,b)=>a+b,0);});
 const residual=linear(att,p).map((z,i)=>z+x[i]);
 const hidden=linear(normalize(residual),up).map(z=>.5*z*(1+Math.tanh(.7978845608*(z+.044715*z**3))));
 const expected=linear(hidden,down).map((z,i)=>z+residual[i]);
 const read=device.createBuffer({size:t*c*4,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
 try{
 const block=await TransformerBlock.create(alloc);
 const weights={norm1:norm,norm2:norm,q:q.gpu,k:k.gpu,v:v.gpu,projection:p.gpu,up:up.gpu,down:down.gpu};
 let max=0;const stats=[];
 for(let i=0;i<3;i++){
 const out=block.run(input,t,h,d,weights);const enc=device.createCommandEncoder();enc.copyBufferToBuffer(out,0,read,0,t*c*4);device.queue.submit([enc.finish()]);await read.mapAsync(GPUMapMode.READ);
 const actual=new Float32Array(read.getMappedRange());max=Math.max(max,...expected.map((z,j)=>Math.abs(z-actual[j])));read.unmap();alloc.release(out);stats.push(alloc.stats);
 }
 if(!Number.isFinite(max)||max>1e-5||stats[0].reservedBytes!==stats[2].reservedBytes||stats[0].liveBytes!==stats[2].liveBytes)throw Error('Block validation failed '+JSON.stringify({max,stats}));
 return {max,stats};
 }finally{read.destroy();alloc.destroy();device.destroy();}
}
