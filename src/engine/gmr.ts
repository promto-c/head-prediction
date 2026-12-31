import {createAsyncPipelineCache} from '@bb-studio/gpu-inference/compute-support';
import {bytesView,nativeDigest,type NativeBytes} from './safetensors.js';
import {pipelinedLoader} from './cache.js';
import type {GMRResult,PredictionProgress} from '../contracts.js';
import {validateGMRInput} from '../input.js';
import {TensorAllocator} from './allocator.js';
import {GMRProjection} from './gmr-projection.js';
import {TransformerOps} from './ops.js';
import {Attention} from './attention.js';
import type {PackedMatrix} from './matmul.js';

const DIM=1024, PATCHES=324, TOKENS=326, CONTEXT=327, QUERIES=9;
type Entry={offset:number;bytes:number;shape:number[];format:'fp32'|'fp16'};
type Shard={file:string;bytes:number;sha256:string;weights:Record<string,Entry>};
type Manifest={version:1;sourceSha256:string;identity:'gnm-v4-gmr-head-vit-large-camera';weightBytes:number;embedding:Shard;encoder:Shard[];camera:Shard;decoder:Shard[];heads:Shard;headRows:number[]};
type Weight={buffer:GPUBuffer;entry:Entry};
type Loaded=Record<string,Weight>;
export type NativeGMRLoader=(file:string)=>Promise<NativeBytes>;
// Qualified matrix precision: single-half encoder attention, compensated
// first 12 encoder MLPs and decoder. Portable GMR retains FP32 activations.
const patchify=/* wgsl */`
@group(0) @binding(0) var<storage,read> image:array<f32>;
@group(0) @binding(1) var<storage,read_write> patches:array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;if(i>=324u*588u){return;}
 let t=i/588u;let k=i%588u;
 let y=(t/18u)*14u+k/42u;
 let x=(t%18u)*14u+(k/3u)%14u;
 patches[i]=image[(y*252u+x)*3u+k%3u];
}`;

function validateManifest(m:Manifest):void{
 if(m.version!==1||m.identity!=='gnm-v4-gmr-head-vit-large-camera'||m.encoder?.length!==24||
    m.decoder?.length!==10||m.headRows?.join(',')!=='4,5,6,7'||!m.sourceSha256?.match(/^[a-f0-9]{64}$/))
  throw Error('Invalid Native GMR manifest');
 const shards=[m.embedding,...m.encoder,m.camera,...m.decoder,m.heads];
 const names=new Set<string>();
 let total=0;
 for(const s of shards){
  if(!s.file?.match(/^[a-z0-9-]+\.safetensors$/)||names.has(s.file)||!s.sha256?.match(/^[a-f0-9]{64}$/)||
     !Number.isSafeInteger(s.bytes)||s.bytes<=0||s.bytes%4)throw Error('Invalid Native GMR shard');
  names.add(s.file);total+=s.bytes;
  let end=0;
  for(const e of Object.values(s.weights).sort((a,b)=>a.offset-b.offset)){
   if(!['fp16','fp32'].includes(e.format)||!e.shape.every(n=>Number.isSafeInteger(n)&&n>0)||
      !Number.isSafeInteger(e.offset)||e.offset%4||e.offset<end||
      e.bytes!==e.shape.reduce((a,b)=>a*b,1)*(e.format==='fp16'?2:4)||e.offset+e.bytes>s.bytes)
    throw Error('Invalid Native GMR weight range');
   end=e.offset+e.bytes;
  }
 }
 if(total!==m.weightBytes)throw Error('Native GMR weight byte count mismatch');
 const verify=(shard:Shard,expected:Record<string,number[]>)=>{
  if(Object.keys(shard.weights).length!==Object.keys(expected).length)throw Error('Native GMR weight count mismatch: '+shard.file);
  for(const [key,shape] of Object.entries(expected)){
   const a=shard.weights[key];
   // Linear matrices have exact K×N layout; vector-like constants are contiguous.
   const shapeOK=shape.length===2?a?.shape.join(',')===shape.join(','):a?.shape.reduce((x,y)=>x*y,1)===shape[0];
   const format=shape.length===2&&shape[0]*shape[1]>=65536&&!['cameraDown','position'].includes(key)?'fp16':'fp32';
   if(!shapeOK||a.format!==format)throw Error('Native GMR weight ABI mismatch: '+shard.file+'/'+key);
  }
 };
 const lin=(key:string,k:number,n:number,bias=true)=>({...{[key]:[k,n]},...(bias?{[key+'Bias']:[n]}:{})});
 const norm=(key:string,width=DIM)=>({[key+'Gamma']:[width],[key+'Beta']:[width]});
 verify(m.embedding,{...lin('patch',588,DIM),position:[PATCHES,DIM],prefix:[2*DIM]});
 for(const s of m.encoder)verify(s,{...norm('norm1'),...norm('norm2'),...lin('q',DIM,DIM),...lin('k',DIM,DIM),...lin('v',DIM,DIM),...lin('projection',DIM,DIM),...lin('up',DIM,4096),...lin('down',4096,DIM)});
 verify(m.camera,{...norm('encoderNorm'),...lin('cameraUp',48,256),...norm('cameraNorm',256),...lin('cameraDown',256,DIM),
  initialQuery:[QUERIES*DIM],initialResidual:[QUERIES*DIM],frequencies:[8]});
 for(const [i,s] of m.decoder.entries())verify(s,{...norm('contextNorm'),...norm('mlpNorm'),
  ...lin('q',DIM,DIM),...lin('k',DIM,DIM),...lin('v',DIM,DIM),...lin('out',DIM,DIM,i!==0),...lin('up',DIM,4096),...lin('down',4096,DIM),
  ...(i===0?{}:{...norm('queryNorm'),...norm('selfNorm'),...lin('selfQ',DIM,DIM),...lin('selfK',DIM,DIM),...lin('selfV',DIM,DIM),...lin('selfOut',DIM,DIM)})});
 verify(m.heads,{...norm('finalNorm'),...lin('rot',DIM,24),...lin('trans',DIM,3),...lin('identity',DIM,253),...lin('expression',DIM,383)});

}

function gmrCameraFeatures(camera:Float32Array,frequencies:Float32Array):Float32Array{
 const clamp=(v:number)=>Math.abs(v)<1e-6?(v>=0?1e-6:-1e-6):v;
 const values=[(126-camera[2])/clamp(camera[0]),(126-camera[5])/clamp(camera[4]),252/clamp(camera[0])];
 const result=new Float32Array(48);
 for(let i=0;i<8;i++)for(let j=0;j<3;j++){
  const phase=Math.fround(values[j]*frequencies[i]);const k=(i*3+j)*2;
  result[k]=Math.sin(phase);result[k+1]=Math.cos(phase);
 }
 return result;
}
/** Official packed 6D rotation and camera-conditioned translation output ABI. */
function gmrDecodeHeads(identity:Float32Array,expression:Float32Array,rot:Float32Array,
 trans:Float32Array,camera:Float32Array):GMRResult{
 if(identity.length!==253||expression.length!==383||rot.length!==24||trans.length!==3||camera.length!==9||
    ![identity,expression,rot,trans,camera].every(x=>x.every(Number.isFinite))||camera[0]<=0||camera[4]<=0)
  throw Error('Invalid Native GMR head inputs');
 const unit=(v:number[])=>{const d=Math.sqrt(Math.max(1e-7,v.reduce((a,b)=>a+b*b,0)));return v.map(x=>x/d);};
 const cross=(a:number[],b:number[])=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
 const rotations=new Float32Array(36);
 for(let i=0;i<4;i++){
  const a=unit(Array.from(rot.subarray(i*6,i*6+3))),c=unit(cross(a,Array.from(rot.subarray(i*6+3,i*6+6)))),b=cross(c,a);
  // TFLite PACK axis=-1: stack basis vectors as columns in row-major matrix.
  for(let j=0;j<3;j++)rotations.set([a[j],b[j],c[j]],i*9+j*3);
 }
 const z=camera[0]*.002/Math.max(1.1920928955078125e-7,Math.max(0,trans[2])+Math.log1p(Math.exp(-Math.abs(trans[2]))));
 const translation=new Float32Array([(trans[0]+126-camera[2])/camera[0]*z,(trans[1]+126-camera[5])/camera[4]*z,z]);
 if(![identity,expression,rotations,translation].every(x=>x.every(Number.isFinite)))throw Error('Nonfinite Native GMR prediction');
 return {identity,expression,rotations,translation};
}

/** Explicit native model. Device is borrowed, immutable checkpoint is verified
 * and uploaded once. All transformer activations remain on GPU. */
export class NativeGMR {
 private busy=false;
 private closed=false;
 private readonly weights=new Map<string,Loaded>();
 private constructor(private readonly a:TensorAllocator,
  private readonly manifest:Manifest, private readonly projection:GMRProjection,
  private readonly ops:TransformerOps,private readonly attention:Attention,private readonly patch:GPUComputePipeline,
  private readonly frequencies:Float32Array){}
 static async create(device:GPUDevice,load:NativeGMRLoader,options:{matrix?:boolean;budget?:number;progress?:PredictionProgress}={}){
  const m:Manifest=JSON.parse(new TextDecoder().decode(await load('manifest.json')));
  validateManifest(m);
  const budget=options.budget??m.weightBytes+128*1024*1024;
  if(budget<m.weightBytes+32*1024*1024)throw Error('Native GMR memory budget too small');
  const a=new TensorAllocator(device,budget,false,false);
  let engine:NativeGMR|undefined;
  const cache=createAsyncPipelineCache(device);
  try{
   const [projection,ops,attention,patch]=await Promise.all([GMRProjection.create(a,options.matrix===true),
     TransformerOps.create(a),Attention.create(a),cache.get(patchify)]);
   const frequencies=new Float32Array(8);
   engine=new NativeGMR(a,m,projection,ops,attention,patch,frequencies);
   const shards=[m.embedding,...m.encoder,m.camera,...m.decoder,m.heads];
   const read=pipelinedLoader(shards,s=>load(s.file),4);
   for(let i=0;i<shards.length;i++){
    const s=shards[i],raw=await read(i);
    if(raw.byteLength!==s.bytes||await nativeDigest(raw)!==s.sha256)throw Error('Native GMR integrity failure: '+s.file);
    const values:Loaded={};
    for(const [name,entry] of Object.entries(s.weights)){
     if(name==='frequencies'){
      frequencies.set(new Float32Array(bytesView(raw).buffer,bytesView(raw).byteOffset+entry.offset,8));
      continue;
     }
     const buffer=a.acquire(entry.bytes);
     device.queue.writeBuffer(buffer,0,bytesView(raw),entry.offset,entry.bytes);
     values[name]={buffer,entry};
    }
    engine.weights.set(s.file,values);
    // Drain each shard upload before releasing its CPU copy; avoid a large queued staging peak.
    await device.queue.onSubmittedWorkDone();
    options.progress?.('weights',i+1,shards.length);
   }
   await Promise.all([
    ...[TOKENS,CONTEXT,QUERIES].map(rows=>projection.prepare(rows,DIM,DIM,["none","bias","residual","bias-residual"],rows===TOKENS?[false]:undefined)),
    ...[TOKENS,QUERIES].flatMap(rows=>[projection.prepare(rows,DIM,4096,["bias-gelu"],rows===TOKENS?[false,true]:undefined),projection.prepare(rows,4096,DIM,["bias-residual"],rows===TOKENS?[false,true]:undefined)])
   ]);
   return engine;
  }catch(error){engine?.projection.dispose();a.destroy();throw error;}
  finally{cache.clear();}
 }
 get memoryStats(){return this.a.stats;}
 set profiling(enabled:boolean){this.a.profiling=enabled;}
 collectTimings(){return this.a.collectTimings();}
 async predict(rgb:Float32Array,camera:Float32Array,progress?:PredictionProgress):Promise<GMRResult>{
  if(this.closed||this.busy)throw Error('Native GMR closed or busy');
  validateGMRInput(rgb,camera);
  this.busy=true;
  const a=this.a,d=a.device,live=new Set<GPUBuffer>();
  const own=(b:GPUBuffer)=>{live.add(b);return b;};
  const drop=(b:GPUBuffer)=>{if(live.delete(b))a.release(b);};
  const alloc=(n:number)=>own(a.acquire(n*4));
  const upload=(x:Float32Array)=>{const b=alloc(x.length);d.queue.writeBuffer(b,0,x);return b;};
  const w=(s:Shard)=>this.weights.get(s.file)!;
  const buf=(weights:Loaded,key:string)=>weights[key].buffer;
  const matrix=(weights:Loaded,key:string):PackedMatrix=>{
   const {buffer,entry}=weights[key];
   if(entry.shape.length!==2)throw Error('Invalid GMR matrix '+key);
   return {buffer,rows:entry.shape[0],columns:entry.shape[1],format:entry.format,offset:0};
  };
  const linear=(x:GPUBuffer,rows:number,weights:Loaded,key:string,bias=true,residual?:GPUBuffer,activate=false,precision?:boolean):GPUBuffer=>{
   const packed=matrix(weights,key);
   const b=bias?buf(weights,key+'Bias'):undefined;
   const fused=this.projection.fused(packed,rows);
   const result=own(this.projection.run(x,rows,{weight:packed,bias:fused?b:undefined,residual:fused?residual:undefined,gelu:fused&&activate},precision));
   if(fused||(!b&&!residual&&!activate))return result;
   const code=activate?(b?'biasGelu':'gelu'):residual?(b?'biasAdd':'add'):'bias';
   const out=own(this.ops.run(code,result,rows,packed.columns,residual,b));
   drop(result);return out;
  };
  const linearMany=(x:GPUBuffer,rows:number,weights:Loaded,keys:string[],precision?:boolean):GPUBuffer[]=>{
   const mats=keys.map(key=>matrix(weights,key));
   if(mats.every(m=>this.projection.fused(m,rows))){
    return this.projection.runMany(x,rows,mats.map((weight,i)=>({weight,bias:buf(weights,keys[i]+'Bias')})),precision).map(own);
   }
   return keys.map(key=>linear(x,rows,weights,key,true,undefined,false,precision));
  };
  const norm=(x:GPUBuffer,rows:number,weights:Loaded,key:string,width=DIM)=>own(this.ops.run('layerNorm',x,rows,width,
    buf(weights,key+'Gamma'),buf(weights,key+'Beta'),1e-6));
  const add=(x:GPUBuffer,y:GPUBuffer,rows:number,width=DIM)=>own(this.ops.run('add',x,rows,width,y));
  const gelu=(x:GPUBuffer,rows:number,width:number)=>own(this.ops.run('gelu',x,rows,width));
  const copy=(x:GPUBuffer,y:GPUBuffer,from:number,to:number,n:number)=>{
   const enc=d.createCommandEncoder();enc.copyBufferToBuffer(x,from*4,y,to*4,n*4);d.queue.submit([enc.finish()]);
  };
  const attend=(queries:GPUBuffer,queryRows:number,context:GPUBuffer,contextRows:number,weights:Loaded,prefix='',outBias=true,residual?:GPUBuffer)=>{
   const key=(name:string)=>prefix?prefix+name[0].toUpperCase()+name.slice(1):name;
   const [q,k,v]=queries===context&&queryRows===contextRows?linearMany(context,contextRows,weights,[key('q'),key('k'),key('v')]):[linear(queries,queryRows,weights,key('q')),...linearMany(context,contextRows,weights,[key('k'),key('v')])];
   const att=own(this.attention.run(q,k,v,queryRows,16,64,1,contextRows));drop(q);drop(k);drop(v);
   const out=linear(att,queryRows,weights,prefix?key('out'):'out',outBias,residual);drop(att);return out;
  };
  const mlp=(input:GPUBuffer,rows:number,weights:Loaded,normName:string,precision?:boolean)=>{
   const n=norm(input,rows,weights,normName),hidden=linear(n,rows,weights,'up',true,undefined,true,precision);drop(n);
   const result=linear(hidden,rows,weights,'down',true,input,false,precision);drop(hidden);return result;
  };
  let complete=false;
  d.pushErrorScope('validation');
  try{
   const em=w(this.manifest.embedding), src=upload(rgb), patches=alloc(PATCHES*588);
   const enc=d.createCommandEncoder(),pass=a.beginPass(enc,'gmr-patchify');
   pass.setPipeline(this.patch);pass.setBindGroup(0,d.createBindGroup({layout:this.patch.getBindGroupLayout(0),entries:[src,patches].map((buffer,binding)=>({binding,resource:{buffer}}))}));
   pass.dispatchWorkgroups(Math.ceil(PATCHES*588/256));pass.end();d.queue.submit([enc.finish()]);drop(src);
   const projected=linear(patches,PATCHES,em,'patch');drop(patches);
   const positioned=add(projected,buf(em,'position'),PATCHES);drop(projected);
   let tokens=alloc(TOKENS*DIM);copy(buf(em,'prefix'),tokens,0,0,2*DIM);copy(positioned,tokens,0,2*DIM,PATCHES*DIM);drop(positioned);
   for(const [i,s] of this.manifest.encoder.entries()){
    a.batch(()=>{
     const weights=w(s),n=norm(tokens,TOKENS,weights,'norm1');
     const [q,k,v]=linearMany(n,TOKENS,weights,['q','k','v'],false);drop(n);
     const att=own(this.attention.run(q,k,v,TOKENS,16,64,1,TOKENS,false));drop(q);drop(k);drop(v);
     const residual=linear(att,TOKENS,weights,'projection',true,tokens,false,false);drop(att);drop(tokens);
     tokens=mlp(residual,TOKENS,weights,'norm2',i<12);drop(residual);
    });
    progress?.('encoder',i+1,24);
   }
   const cw=w(this.manifest.camera),encoded=norm(tokens,TOKENS,cw,'encoderNorm');drop(tokens);
   const fc=upload(gmrCameraFeatures(camera,this.frequencies)),cu=linear(fc,1,cw,'cameraUp');drop(fc);
   const cn=norm(cu,1,cw,'cameraNorm',256);drop(cu);
   const ca=gelu(cn,1,256);drop(cn);
   const ct=linear(ca,1,cw,'cameraDown');drop(ca);
   const context=alloc(CONTEXT*DIM);copy(ct,context,0,0,DIM);copy(encoded,context,0,DIM,TOKENS*DIM);drop(ct);drop(encoded);
   let query:GPUBuffer|undefined;
   for(const [i,s] of this.manifest.decoder.entries()){
    a.batch(()=>{
     const weights=w(s);
     if(query){
      const n=norm(query,QUERIES,weights,'selfNorm');
      const self=attend(n,QUERIES,n,QUERIES,weights,'self',true,query);drop(n);drop(query);query=self;
     }
     const qn=query?norm(query,QUERIES,weights,'queryNorm'):buf(cw,'initialQuery');
     const kn=norm(context,CONTEXT,weights,'contextNorm');
     const residual=attend(qn,QUERIES,kn,CONTEXT,weights,'',i!==0,query??buf(cw,'initialResidual'));drop(qn);drop(kn);
     if(query)drop(query);
     query=mlp(residual,QUERIES,weights,'mlpNorm');drop(residual);
    });
    progress?.('decoder',i+1,10);
   }
   drop(context);
   const hw=w(this.manifest.heads),final=norm(query!,QUERIES,hw,'finalNorm');drop(query!);
   const outputs=[];
   for(const [i,key] of ['rot','trans','identity','expression'].entries()){
    const row=alloc(DIM);copy(final,row,this.manifest.headRows[i]*DIM,0,DIM);
    outputs.push(linear(row,1,hw,key));drop(row);
   }
   drop(final);
   const [rot,trans,identity,expression]=await a.readOutputs(outputs);
   complete=true;
   progress?.('heads',1,1);
   return gmrDecodeHeads(identity,expression,rot,trans,camera);
  }finally{
   try{if(!complete)await d.queue.onSubmittedWorkDone();}
   finally{for(const b of live)a.release(b);this.busy=false;const error=await d.popErrorScope();if(error)throw Error(error.message);}
  }
 }
 dispose(){if(this.busy)throw Error('Native GMR busy');if(this.closed)return;this.closed=true;this.weights.clear();this.projection.dispose();this.a.destroy();}
}
