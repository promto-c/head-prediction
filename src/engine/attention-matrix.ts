import {preamble,repeat} from '@bb-studio/gpu-inference/subgroup-matrix';

/** Check padded storage/dispatch for the optional packed matrix path.
 * Legacy attention can still run when this larger staging shape is unsupported.
 */
export function matrixAttentionLayout(tokens:number,context:number,heads:number,limits:Pick<GPUSupportedLimits,'maxBufferSize'|'maxStorageBufferBindingSize'|'maxComputeWorkgroupsPerDimension'>){
 // Self-attention projections write all three tensors in identical 64-row
 // tiles. Cross-attention only needs a 16-row boundary for the queries.
 const kvPad=Math.ceil(context/64)*64,qPad=tokens===context?kvPad:Math.ceil(tokens/16)*16;
 const qBytes=qPad*heads*64*2,kvBytes=kvPad*heads*64*2;
 const dispatch=Math.ceil(Math.max(qPad,kvPad)*heads*32/128);
 const maxBytes=Math.min(limits.maxBufferSize,limits.maxStorageBufferBindingSize);
 if(![qBytes,kvBytes,dispatch].every(n=>Number.isSafeInteger(n)&&n>0)||
    Math.max(qBytes,kvBytes)>maxBytes||dispatch>limits.maxComputeWorkgroupsPerDimension)return null;
 return {qBytes,kvBytes,dispatch};
}

/** Pack token-major FP32 Q/K/V once into padded contiguous head-major half
 * storage, rather than repeatedly converting overlapping K/V per query tile. */
export const packAttentionShader=`enable f16;
struct Params { tokens:u32, heads:u32, width:u32, factor:f32, context:u32 }
@group(0) @binding(0) var<storage,read> q:array<vec2f>;
@group(0) @binding(1) var<storage,read> k:array<vec2f>;
@group(0) @binding(2) var<storage,read> v:array<vec2f>;
@group(0) @binding(3) var<storage,read_write> qp:array<vec2h>;
@group(0) @binding(4) var<storage,read_write> kp:array<vec2h>;
@group(0) @binding(5) var<storage,read_write> vp:array<vec2h>;
@group(0) @binding(6) var<uniform> p:Params;
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id:vec3u){
 let kvPad=(p.context+63u)/64u*64u;
 let qPad=select((p.tokens+15u)/16u*16u,kvPad,p.tokens==p.context);
 let i=id.x;
 if(i<qPad*p.heads*32u){
   let h=i/(qPad*32u);let t=i/32u%qPad;
   var x=vec2h(0.0h);
   if(t<p.tokens){x=vec2h(q[(t*p.heads+h)*32u+i%32u]);}
   qp[i]=x;
 }
 if(i<kvPad*p.heads*32u){
   let h=i/(kvPad*32u);let t=i/32u%kvPad;
   var x=vec2h(0.0h);var y=vec2h(0.0h);
   if(t<p.context){let src=(t*p.heads+h)*32u+i%32u;x=vec2h(k[src]);y=vec2h(v[src]);}
   kp[i]=x;vp[i]=y;
 }
}`;

/**
 * Streaming 16-query by 64-key attention using shared subgroup matrix
 * capability/aliases. Matrix loads read the packed head-major storage
 * directly. Softmax, rescale and output remain FP32; probability weights
 * are rounded to half for P×V. Select on a numerically qualified path.
 */
export const matrixAttentionShader=preamble+`
struct Params { tokens:u32, heads:u32, width:u32, factor:f32, context:u32 }
@group(0) @binding(0) var<storage,read> q:array<f16>;
@group(0) @binding(1) var<storage,read> k:array<f16>;
@group(0) @binding(2) var<storage,read> v:array<f16>;
@group(0) @binding(3) var<storage,read_write> out:array<f32>;
@group(0) @binding(4) var<uniform> p:Params;
var<workgroup> scratch:array<f32,1024>;
var<workgroup> prob:array<f16,1024>;
fn idx(t:u32,h:u32,d:u32)->u32{return (t*p.heads+h)*64u+d;}
@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) g:vec3u,@builtin(subgroup_invocation_id) lane:u32){
 let t=g.y*16u+lane%16u;let h=g.z;
 let kvPad=(p.context+63u)/64u*64u;
 let qPad=select((p.tokens+15u)/16u*16u,kvPad,p.tokens==p.context);
 let query=(h*qPad+g.y*16u)*64u;
 ${repeat(4,i=>`let q${i}=subgroupMatrixLoad<Left,row_major>(&q,query+${i*16}u,64u);`)}
 var peak=-3.4e38;var denom=0.0;
 var sums:array<f32,32>;
 for(var base=0u;base<p.context;base+=64u){
   let key=(h*kvPad+base)*64u;
   ${repeat(4,j=>`{
     var acc=Acc();
     ${repeat(4,i=>`acc=subgroupMatrixMultiplyAccumulate(q${i},subgroupMatrixLoad<Right,col_major>(&k,key+${j*16*64+i*16}u,64u),acc);`)}
     subgroupMatrixStore<col_major>(&scratch,${j*256}u,acc,16u);
   }`)}
   workgroupBarrier();
   var high=peak;
   var scores:array<f32,32>;
   for(var i=0u;i<32u;i++){
     let col=(lane+32u*i)/16u;
     var x=scratch[lane+32u*i]*(p.factor*1.4426950408889634);
     if(base+col>=p.context){x=-3.4e38;}
     scores[i]=x;high=max(high,x);
   }
   high=max(high,subgroupShuffleXor(high,16u));
   let factor=exp2(peak-high);
   peak=high;
   var sum=0.0;
   for(var i=0u;i<32u;i++){
     let w=exp2(scores[i]-peak);
     sum+=w;prob[lane+32u*i]=f16(w);
   }
   denom=denom*factor+(sum+subgroupShuffleXor(sum,16u));
   workgroupBarrier();
   ${repeat(4,i=>`let p${i}=subgroupMatrixLoad<Left,col_major>(&prob,${i*256}u,16u);`)}
   ${repeat(4,j=>`{
     var acc=Acc();
     ${repeat(4,i=>`acc=subgroupMatrixMultiplyAccumulate(p${i},subgroupMatrixLoad<Right,row_major>(&v,key+${i*16*64+j*16}u,64u),acc);`)}
     subgroupMatrixStore<col_major>(&scratch,${j*256}u,acc,16u);
   }`)}
   workgroupBarrier();
   for(var i=0u;i<32u;i++){sums[i]=sums[i]*factor+scratch[lane+32u*i];}
   workgroupBarrier();
 }
 if(t<p.tokens){
   for(var i=0u;i<32u;i++){out[idx(t,h,2u*i+lane/16u)]=sums[i]/denom;}
 }
}`;
