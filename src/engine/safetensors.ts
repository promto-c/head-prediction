import {sha256Hex} from '@bb-studio/gpu-inference/weight-support';

/** A view into the downloaded checkpoint, with no copy of its packed GPU payload. */
export type NativeBytes=ArrayBuffer|Uint8Array<ArrayBuffer>;
export const bytesView=(raw:NativeBytes):Uint8Array<ArrayBuffer>=>raw instanceof Uint8Array?raw:new Uint8Array<ArrayBuffer>(raw);
export async function nativeDigest(raw:NativeBytes):Promise<string>{
 if(raw instanceof ArrayBuffer)return sha256Hex(raw);
 const digest=await crypto.subtle.digest('SHA-256',raw);
 return Array.from(new Uint8Array(digest),v=>v.toString(16).padStart(2,'0')).join('');
}
const width:Record<string,number>={F16:2,F32:4};
/** Standard SafeTensors header; tensor offsets are relative to the payload. */
export function safeTensorPayload(raw:ArrayBuffer):Uint8Array<ArrayBuffer>{
 if(raw.byteLength<8)throw Error('Truncated Native SafeTensors');
 const headerLength=Number(new DataView(raw).getBigUint64(0,true)),start=8+headerLength;
 if(!Number.isSafeInteger(headerLength)||headerLength<2||headerLength>100_000_000||start>raw.byteLength||start%4)
  throw Error('Invalid Native SafeTensors header length');
 const header=JSON.parse(new TextDecoder('utf-8',{fatal:true}).decode(new Uint8Array(raw,8,headerLength)));
 if(!header||typeof header!=='object'||Array.isArray(header)||header.__metadata__?.layout!=='gnm-native-webgpu-v1')
  throw Error('Invalid Native SafeTensors layout');
 const ranges:[number,number][]=[];
 for(const [key,entry] of Object.entries(header)){
  if(key==='__metadata__')continue;
  const e=entry as {dtype:string;shape:number[];data_offsets:[number,number]};
  if(!e||!Object.hasOwn(width,e.dtype)||!Array.isArray(e.shape)||!e.shape.every(n=>Number.isSafeInteger(n)&&n>=0)||
     !Array.isArray(e.data_offsets)||e.data_offsets.length!==2||!e.data_offsets.every(Number.isSafeInteger))
   throw Error('Invalid Native SafeTensors tensor '+key);
  const [a,b]=e.data_offsets,n=e.shape.reduce((x,y)=>x*y,1)*width[e.dtype];
  if(a<0||b<a||b-a!==n||b>raw.byteLength-start)throw Error('Invalid Native SafeTensors range '+key);
  ranges.push([a,b]);
 }
 let end=0;
 for(const [a,b] of ranges.sort((x,y)=>x[0]-y[0])){
  if(a!==end)throw Error('Non-contiguous Native SafeTensors payload');
  end=b;
 }
 if(!ranges.length||end!==raw.byteLength-start)throw Error('Incomplete Native SafeTensors payload');
 return new Uint8Array<ArrayBuffer>(raw,start,end);
}
