enable f16;
// 32x32 output tile, 8x8 threads, 4x4 FP32 accumulators per thread.
struct Params { m:u32,n:u32,k:u32,offset:u32,padding:u32 }
@group(0) @binding(0) var<storage,read> a:array<f16>;
@group(0) @binding(1) var<storage,read> packed:array<f16>;
@group(0) @binding(2) var<storage,read_write> output:array<f32>;
@group(0) @binding(3) var<uniform> p:Params;
var<workgroup> ta:array<f16,512>;
var<workgroup> tb:array<f16,512>;
fn weight(i:u32)->f32{let j=p.offset/2u+i;return f32(packed[j]);}
@compute @workgroup_size(8,8)
fn main(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_id) l:vec3<u32>){
 let tid=l.y*8u+l.x;
 var sums:array<f32,16>;
 for(var base=0u;base<p.k;base+=16u){
  for(var i=tid;i<512u;i+=64u){
   let r=g.y*32u+i/16u;let k=base+i%16u;
   ta[i]=0.0h;if(r<p.m&&k<p.k){ta[i]=f16(a[r*p.k+k]);}
   let c=g.x*32u+i%32u;let kb=base+i/32u;
   tb[i]=0.0h;if(c<p.n&&kb<p.k){tb[i]=f16(weight(kb*p.n+c));}
  }
  workgroupBarrier();
  for(var j=0u;j<16u;j++){
   for(var r=0u;r<4u;r++){
    let av=ta[(l.y+r*8u)*16u+j];
    for(var c=0u;c<4u;c++){sums[r*4u+c]+=f32(av)*f32(tb[j*32u+l.x+c*8u]);}
   }
  }
  workgroupBarrier();
 }
 for(var r=0u;r<4u;r++){for(var c=0u;c<4u;c++){
  let y=g.y*32u+l.y+r*8u;let x=g.x*32u+l.x+c*8u;
  if(y<p.m&&x<p.n){output[y*p.n+x]=sums[r*4u+c];}
 }}
}
