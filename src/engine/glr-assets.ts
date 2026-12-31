import {sha256Hex} from '@bb-studio/gpu-inference/weight-support';
import type {AssetLoader,VerifiedAssetLoader} from '../contracts.js';

const INVENTORY_SHA256='8dd7cf07dec065e8ced22f351f9da2b35c9ce33410fb4a2c4cb150908b53777c';
type Receipt={bytes:number;sha256:string};

export async function verifiedGLRAssets(load:AssetLoader,loadVerified?:VerifiedAssetLoader):Promise<AssetLoader>{
 const raw=await load('assets.json');
 if(await sha256Hex(raw)!==INVENTORY_SHA256)throw Error('GLR Large release inventory integrity failure');
 const m=JSON.parse(new TextDecoder().decode(raw));
 if(m.version!==1||m.model!=='glr-large'||!m.files||Object.keys(m.files).length!==83)
  throw Error('Invalid GLR Large release inventory');
 const files=new Map<string,Receipt>(Object.entries(m.files));
 for(const [path,row] of files){
  if(!/^glr-(?:embedding|encoder|latent|landmark)\/[A-Za-z0-9-]+\.(?:json|safetensors)$/.test(path)||
    !Number.isSafeInteger(row.bytes)||row.bytes<=0||!row.sha256?.match(/^[a-f0-9]{64}$/))
   throw Error('Invalid GLR Large asset receipt');
 }
 return async path=>{
  const row=files.get(path);
  if(!row)throw Error('Unknown GLR Large asset: '+path);
  const bytes=loadVerified?await loadVerified(path,Object.freeze({...row})):await load(path);
  if(bytes.byteLength!==row.bytes||(!loadVerified&&await sha256Hex(bytes)!==row.sha256))
   throw Error('GLR Large asset integrity failure: '+path);
  return bytes;
 };
}

type Range={offset:number;bytes:number};
export function validateShardPayload(weights:Range[],bytes:number):void {
 let end=0;
 for(const e of [...weights].sort((a,b)=>a.offset-b.offset)){
  if(!Number.isSafeInteger(e.offset)||!Number.isSafeInteger(e.bytes)||e.offset!==end||e.offset%4||e.bytes<=0||e.bytes%4)
   throw Error('Invalid GLR Large shard range');
  end+=e.bytes;
 }
 if(end!==bytes)throw Error('Invalid GLR Large shard payload size');
}

type Expected={shape:number[];format:'fp16'|'fp32'};
const f32=(...shape:number[]):Expected=>({shape,format:'fp32'});
const f16=(...shape:number[]):Expected=>({shape,format:'fp16'});

function blockWeights(width:number):Record<string,Expected[]>{
 const linear=(k:number,n:number)=>[f16(k,n),f32(n)];
 const norm=[f32(1024),f32(1024)];
 return {q:linear(1024,1024),k:linear(1024,1024),v:linear(1024,1024),
  projection:linear(1024,1024),up:linear(1024,width),down:linear(width,1024),norm1:norm,norm2:norm};
}
const refinementWeights:Record<string,Expected>={
 v:f16(1024,1024),vBias:f32(1024),k:f16(1024,1024),kBias:f32(1024),q:f16(1024,1024),qBias:f32(1024),
 out:f16(1024,1024),outBias:f32(1024),up:f16(1024,2048),upBias:f32(2048),down:f16(2048,1024),downBias:f32(1024),
 contextGamma:f32(1024),contextBeta:f32(1024),queryGamma:f32(1024),queryBeta:f32(1024),gamma2:f32(1024),beta2:f32(1024),
};
function count(spec:Expected){return spec.shape.reduce((a,b)=>a*b,1);}
function verifyEntry(value:unknown,spec:Expected,shapes:boolean):Range{
 if(!value||typeof value!=='object')throw Error('Invalid GLR Large manifest entry');
 const e=value as Range&{shape?:number[];format?:string};
 if(shapes){
  if(!Array.isArray(e.shape)||!e.shape.every(n=>Number.isSafeInteger(n)&&n>0)||
      (spec.shape.length===2?e.shape.join(',')!==spec.shape.join(','):e.shape.reduce((a,b)=>a*b,1)!==count(spec))||
      e.format!==spec.format)throw Error('Invalid GLR Large weight shape or precision');
 }
 if(e.bytes!==count(spec)*(spec.format==='fp16'?2:4))throw Error('Invalid GLR Large weight size');
 return e;
}
export function validateGLRManifest(path:string,value:unknown):void{
 const encoder=path==='glr-encoder/manifest.json',latent=path==='glr-latent/manifest.json',
  refine=path==='glr-landmark/refine-fp16.json',head=path==='glr-landmark/heads.json';
 if(!encoder&&!latent&&!refine&&!head)throw Error('Unknown GLR Large manifest');
 const names=encoder?Array.from({length:24},(_,i)=>'block-'+String(i).padStart(2,'0')):
  latent?['block-1803','block-1874']:Array.from({length:refine?7:8},(_,i)=>refine?'refine-'+i+'-fp16':'head-'+i);
 if(!Array.isArray(value)||value.length!==names.length)throw Error('Invalid GLR Large manifest shard count');
 for(const [i,s] of value.entries()){
  if(!s||s.file!==names[i]+'.safetensors'||!s.weights||typeof s.weights!=='object')
   throw Error('Invalid GLR Large manifest shard');
  const ranges:Range[]=[];
  if(encoder||latent){
   const expected=blockWeights(encoder?4096:2048);
   if(Object.keys(s.weights).length!==Object.keys(expected).length)throw Error('Invalid GLR Large weight count');
   for(const [key,specs] of Object.entries(expected)){
    const entries=s.weights[key];
    if(!Array.isArray(entries)||entries.length!==specs.length)throw Error('Invalid GLR Large weight count');
    entries.forEach((entry,j)=>ranges.push(verifyEntry(entry,specs[j],true)));
   }
  }else{
   const expected=refine?refinementWeights:{gamma:f32(1024),beta:f32(1024),coord:f32(1024,2),coordBias:f32(2),
    ...(i===7?{variance:f32(1024,1),varianceBias:f32(1)}:{})};
   if(Object.keys(s.weights).length!==Object.keys(expected).length)throw Error('Invalid GLR Large weight count');
   for(const [key,spec] of Object.entries(expected))ranges.push(verifyEntry(s.weights[key],spec,false));
  }
  validateShardPayload(ranges,ranges.reduce((sum,e)=>sum+e.bytes,0));
 }
}
