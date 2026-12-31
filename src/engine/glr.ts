import {validateGLRManifest,validateShardPayload} from './glr-assets.js';
import type {PredictionProgress} from "../contracts.js";
import {validateGLRInput} from '../input.js';
import {TensorAllocator} from './allocator.js';
import {PatchEmbedding} from './embedding.js';
import {Encoder,type EncoderShard} from './encoder.js';
import {LatentStack} from './latent-stack.js';
import {Landmark} from './landmark.js';
import {Refinement} from './refinement.js';
import {Heads} from './heads.js';
import {bytesView,type NativeBytes} from './safetensors.js';
import {pipelinedLoader} from './cache.js';

type Shard={file:string;weights:Record<string,{offset:number;bytes:number}>};
export type AssetLoader=(path:string)=>Promise<NativeBytes>;

export class NativeGLR {
 private busy=false;
 private resident=new Map<string,Record<string,GPUBuffer>>();
 private decoderResident=false;
 private manifests=new Map<string,unknown>();
 private constructor(private a:TensorAllocator,private load:AssetLoader,private embedding:PatchEmbedding,private encoder:Encoder,private latent:LatentStack,private landmark:Landmark,private refinement:Refinement,private heads:Heads){}
 static async create(device:GPUDevice,load:AssetLoader,budget=256*1024*1024,residentBudget=0,decoderResident=false,useSharedMatrix=false,useMatrixAttention=false,fusionTile:0|64=0){
  const a=new TensorAllocator(device,budget,useSharedMatrix,useMatrixAttention);
  let engine:NativeGLR;try{engine=new NativeGLR(a,load,await PatchEmbedding.create(a),await Encoder.create(a,fusionTile),await LatentStack.create(a),await Landmark.create(a),await Refinement.create(a),await Heads.create(a));}catch(error){a.destroy();throw error;}
  engine.encoder.residentBudget=residentBudget;engine.decoderResident=decoderResident;engine.latent.residentBudget=decoderResident?64*1024*1024:0;return engine;
 }
 async predict(image:Float32Array,progress?:PredictionProgress){
  validateGLRInput(image);
  if(this.busy)throw Error('Inference already running');
  this.busy=true;
  const a=this.a,d=a.device,live=new Set<GPUBuffer>();
  const own=(b:GPUBuffer)=>{live.add(b);return b;};
  const drop=(b:GPUBuffer)=>{a.release(b);live.delete(b);};
  const upload=(raw:NativeBytes)=>{const b=own(a.acquire(raw.byteLength));d.queue.writeBuffer(b,0,bytesView(raw));return b;};
  const json=async<T>(path:string):Promise<T>=>{if(this.manifests.has(path))return this.manifests.get(path) as T;const value=JSON.parse(new TextDecoder().decode(await this.load(path))) as T;validateGLRManifest(path,value);this.manifests.set(path,value);return value;};
  const fetchFiles=async(dir:string,names:string[])=>Object.fromEntries((await Promise.all(names.map(async n=>[n,await this.load(dir+'/'+n+(((dir==='glr-latent'&&['project','k','v','out','up','down'].includes(n))||(dir==='glr-landmark'&&['k','v','out','up','down'].includes(n)))?'-fp16':'')+'.safetensors')] as const))).map(([n,raw])=>[n,upload(raw)]));
  const retain=async(key:string,fetcher:()=>Promise<Record<string,GPUBuffer>>)=>{
   const cached=this.resident.get(key);if(cached)return cached;
   const w=await fetcher();
   if(this.decoderResident){this.resident.set(key,w);for(const b of Object.values(w))live.delete(b);}
   return w;
  };
  const files=(dir:string,names:string[])=>retain(dir,()=>fetchFiles(dir,names));
  const release=(w:Record<string,GPUBuffer>)=>{if(!this.decoderResident)Object.values(w).forEach(drop);};
  let complete=false;
  d.pushErrorScope('validation');
  try{
   const ew=await files('glr-embedding',['weight','bias','position','prefix']);
   const im=own(a.acquire(image.byteLength));d.queue.writeBuffer(im,0,image);
   const embedded=own(a.batch(()=>this.embedding.run(im,
    {buffer:ew.weight,rows:588,columns:1024,format:'fp32',offset:0},
    ew.bias,ew.position,ew.prefix)));
   drop(im);release(ew);progress?.('embedding',1,1);
   const em=await json<EncoderShard[]>('glr-encoder/manifest.json');
   const encoded=own(await this.encoder.run(embedded,1026,em,n=>this.load('glr-encoder/'+n),(i,n)=>progress?.('encoder',i,n)));drop(embedded);
   const lw=await files('glr-latent','gamma beta project projectBias contextGamma contextBeta v vBias k kBias q out residual gamma2 beta2 up upBias down downBias'.split(' '));
   const lm=await json<EncoderShard[]>('glr-latent/manifest.json');
   const context=own(await this.latent.run(encoded,1026,lw,lm,n=>this.load('glr-latent/'+n)));drop(encoded);release(lw);progress?.('latent',3,3);
   const mw=await files('glr-landmark','contextGamma contextBeta v vBias k kBias q out residual gamma2 beta2 up upBias down downBias'.split(' '));
   let features=own(a.batch(()=>this.landmark.run(context,1030,mw)));release(mw);
   const [rm,hm]=await Promise.all([
    json<Shard[]>('glr-landmark/refine-fp16.json'),
    json<Shard[]>('glr-landmark/heads.json'),
   ]);
   // A head consumes the preceding refinement. Read at most two pairs
   // together on the resident route, keeping the streaming route serial.
   const order=hm.flatMap((head,i)=>i?[rm[i-1],head]:[head]);
   const read=pipelinedLoader(order,s=>this.resident.has(s.file)?Promise.resolve(undefined):this.load('glr-landmark/'+s.file),this.decoderResident?4:1);
   const shard=(index:number)=>{
    const s=order[index];
    return retain(s.file,async()=>{
     const raw=await read(index);
     if(!raw)throw Error('Missing landmark shard '+s.file);
     const bytes=bytesView(raw);
     validateShardPayload(Object.values(s.weights),bytes.byteLength);
     return Object.fromEntries(Object.entries(s.weights).map(([k,e])=>[k,upload(bytes.subarray(e.offset,e.offset+e.bytes))]));
    });
   };
   let coords:GPUBuffer|undefined;
   for(let i=0;i<8;i++){
    if(i){
     const w=await shard(2*i-1);
     const next=own(a.batch(()=>this.refinement.run(context,1030,features,w)));
     drop(features);release(w);features=next;
    }
    const w=await shard(2*i);
    const result=a.batch(()=>this.heads.predict(features,w,coords));
    if(coords)drop(coords);
    coords=own(result.coords);release(w);
    if(!this.decoderResident)await d.queue.onSubmittedWorkDone();progress?.('landmark',i+1,8);
    if(result.pixels&&result.uncertainty){
     const [landmarks,variances]=await a.readOutputs([own(result.pixels),own(result.uncertainty)]);
     complete=true;
     return {landmarks,variances};
    }
   }
   throw Error('Missing final prediction head');
  }finally{
   try{if(!complete)await d.queue.onSubmittedWorkDone();}finally{for(const b of live)a.release(b);this.busy=false;const err=await d.popErrorScope();if(err)throw Error(err.message);}
  }
 }
 set profiling(enabled:boolean){this.a.profiling=enabled;}
 collectTimings(){return this.a.collectTimings();}
 get memoryStats(){return this.a.stats;}
 get kernelCapabilities(){return {sharedMatrix:this.a.sharedMatrix,matrixAttention:this.a.matrixAttention,half:this.a.device.features.has("shader-f16")};}
 destroy(){if(this.busy)throw Error('Inference running');this.resident.clear();this.manifests.clear();this.a.destroy();}
}
