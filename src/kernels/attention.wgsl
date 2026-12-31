struct Params { tokens:u32, heads:u32, width:u32, factor:f32, context:u32 }
@group(0) @binding(0) var<storage,read> q:array<f32>;
@group(0) @binding(1) var<storage,read> k:array<f32>;
@group(0) @binding(2) var<storage,read> v:array<f32>;
@group(0) @binding(3) var<storage,read_write> out:array<f32>;
@group(0) @binding(4) var<uniform> p:Params;
var<workgroup> dots:array<f32,64>;
var<workgroup> factors:vec2<f32>;
fn index(t:u32,h:u32,d:u32)->u32{return (t*p.heads+h)*p.width+d;}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_index) lane:u32){
 let t=group.y;let h=group.z;let d=group.x*64u+lane;
 var peak=-3.402823e38;var total=0.0;var accum=0.0;
 for(var j=0u;j<p.context;j++){
  var dot=0.0;
  for(var i=lane;i<p.width;i+=64u){dot+=q[index(t,h,i)]*k[index(j,h,i)];}
  dots[lane]=dot;workgroupBarrier();
  for(var stride=32u;stride>0u;stride/=2u){if(lane<stride){dots[lane]+=dots[lane+stride];}workgroupBarrier();}
  if(lane==0u){let score=dots[0]*p.factor;let next=max(peak,score);factors=vec2<f32>(exp(peak-next),exp(score-next));peak=next;}
  workgroupBarrier();
  let old=factors.x;let w=factors.y;
  if(d<p.width){accum=accum*old+w*v[index(j,h,d)];}
  total=total*old+w;
  workgroupBarrier();
 }
 if(d<p.width){out[index(t,h,d)]=accum/total;}
}
