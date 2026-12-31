// Width-64 attention: sixteen keys per tile, shared scores, stable online softmax.
struct Params { tokens:u32, heads:u32, width:u32, factor:f32, context:u32 }
@group(0) @binding(0) var<storage,read> q:array<f32>;
@group(0) @binding(1) var<storage,read> k:array<f32>;
@group(0) @binding(2) var<storage,read> v:array<f32>;
@group(0) @binding(3) var<storage,read_write> out:array<f32>;
@group(0) @binding(4) var<uniform> p:Params;
var<workgroup> query:array<f32,64>;
var<workgroup> dots:array<f32,64>;
var<workgroup> weights:array<f32,16>;
var<workgroup> factors:vec2<f32>;
fn idx(t:u32,h:u32,d:u32)->u32{return (t*p.heads+h)*64u+d;}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){
 let t=g.y;let h=g.z;let key=lane/4u;let part=lane%4u;
 query[lane]=q[idx(t,h,lane)];workgroupBarrier();
 var peak=-3.402823e38;var total=0.0;var acc=0.0;
 for(var base=0u;base<p.context;base+=16u){
  var dot=0.0;
  if(base+key<p.context){for(var j=part;j<64u;j+=4u){dot+=query[j]*k[idx(base+key,h,j)];}}
  dots[lane]=dot;workgroupBarrier();
  if(part==0u){
   var score=0.0;for(var j=0u;j<4u;j++){score+=dots[lane+j];}
   weights[key]=select(-3.402823e38,score*p.factor,base+key<p.context);
  }
  workgroupBarrier();
  if(lane==0u){
   var next=peak;for(var j=0u;j<16u;j++){next=max(next,weights[j]);}
   var sum=0.0;for(var j=0u;j<16u;j++){weights[j]=exp(weights[j]-next);sum+=weights[j];}
   factors=vec2<f32>(exp(peak-next),sum);peak=next;
  }
  workgroupBarrier();
  acc*=factors.x;total=total*factors.x+factors.y;
  for(var j=0u;j<16u;j++){if(base+j<p.context){acc+=weights[j]*v[idx(base+j,h,lane)];}}
  workgroupBarrier();
 }
 out[idx(t,h,lane)]=acc/total;
}
