import {validateShardPayload} from './glr-assets.js';
import {TensorAllocator} from './allocator.js';
import {bytesView,type NativeBytes} from './safetensors.js';
import {pipelinedLoader} from './cache.js';
import {TransformerBlock,type Linear,type Norm} from './block.js';
type Entry={shape:number[];offset:number;bytes:number;format:'fp32'|'fp16'};
export type EncoderShard={file:string;weights:Record<string,Entry[]>};
export class Encoder {
 private constructor(private alloc:TensorAllocator,private block:TransformerBlock){}
 private resident=new Map<string,Map<number,GPUBuffer>>();
 private residentBytes=0;
 residentBudget=0;
 static async create(alloc:TensorAllocator,fusionTile:0|64=0){return new Encoder(alloc,await TransformerBlock.create(alloc,fusionTile));}
 async run(input:GPUBuffer,tokens:number,shards:EncoderShard[],load:(file:string)=>Promise<NativeBytes>,progress?:(done:number,total:number)=>void){
  let current=input;
  const read=pipelinedLoader(shards,s=>this.resident.has(s.file)?Promise.resolve(undefined):load(s.file),this.residentBudget?4:2);
  try{
   for(const [i,shard] of shards.entries()){
    const cached=this.resident.get(shard.file);
    const raw=cached?undefined:await read(i),owned:GPUBuffer[]=[];
    const staged=new Map<number,GPUBuffer>();
    if(raw)validateShardPayload(Object.values(shard.weights).flat(),raw.byteLength);
    const keep=!!raw&&this.residentBytes+raw.byteLength<=this.residentBudget;
    const upload=(e:Entry)=>{if(cached){const b=cached.get(e.offset);if(!b)throw Error("Missing resident weight");return b;}const b=this.alloc.acquire(e.bytes);owned.push(b);this.alloc.device.queue.writeBuffer(b,0,bytesView(raw!),e.offset,e.bytes);staged.set(e.offset,b);return b;};
    const linear=(n:string):Linear=>{const [w,b]=shard.weights[n];return {weight:{buffer:upload(w),rows:w.shape[0],columns:w.shape[1],format:w.format,offset:0},bias:upload(b)};};
    const norm=(n:string):Norm=>{const [g,b]=shard.weights[n];return {gamma:upload(g),beta:upload(b),epsilon:1e-6};};
    try{
     const w={q:linear('q'),k:linear('k'),v:linear('v'),projection:linear('projection'),up:linear('up'),down:linear('down'),norm1:norm('norm1'),norm2:norm('norm2')};
     const next=this.alloc.batch(()=>this.block.run(current,tokens,16,64,w,1));
     if(current!==input)this.alloc.release(current);
     current=next;
     // The next layer uses distinct resident weights. Let it start as soon
     // as its data arrives. Bound queued uploads and drain streamed weights.
     if(!cached&&(!keep||i%2===1||i===shards.length-1))await this.alloc.device.queue.onSubmittedWorkDone();
     if(keep){this.resident.set(shard.file,staged);this.residentBytes+=raw!.byteLength;owned.length=0;}
     progress?.(i+1,shards.length);
    }finally{for(const b of owned)this.alloc.release(b);}
   }
   return current;
  }catch(e){if(current!==input)this.alloc.release(current);throw e;}
 }
}
