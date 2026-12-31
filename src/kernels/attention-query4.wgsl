// Four queries share a 16-key K/V tile. FP32 online softmax.
struct Params { tokens:u32, heads:u32, width:u32, factor:f32, context:u32 }
@group(0) @binding(0) var<storage,read> q:array<f32>;
@group(0) @binding(1) var<storage,read> k:array<f32>;
@group(0) @binding(2) var<storage,read> v:array<f32>;
@group(0) @binding(3) var<storage,read_write> out:array<f32>;
@group(0) @binding(4) var<uniform> p:Params;
var<workgroup> keys:array<f32,1024>;
var<workgroup> vals:array<f32,1024>;
var<workgroup> query:array<f32,256>;
var<workgroup> dots:array<f32,256>;
var<workgroup> weights:array<f32,64>;
var<workgroup> factors:array<vec2<f32>,4>;
fn idx(t:u32,h:u32,d:u32)->u32{return (t*p.heads+h)*64u+d;}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){
 let qi=lane/64u;let d=lane%64u;let t=g.y*4u+qi;let h=g.z;
 let key=d/4u;let part=d%4u;
 query[lane]=0.0;if(t<p.tokens){query[lane]=q[idx(t,h,d)];}
 workgroupBarrier();
 var peak=-3.402823e38;var total=0.0;var acc=0.0;
 for(var base=0u;base<p.context;base+=16u){
  for(var i=lane;i<1024u;i+=256u){
   let kt=base+i/64u;keys[i]=0.0;vals[i]=0.0;
   if(kt<p.context){keys[i]=k[idx(kt,h,i%64u)];vals[i]=v[idx(kt,h,i%64u)];}
  }
  workgroupBarrier();
  var dot=0.0;
  for(var j=part;j<64u;j+=4u){dot+=query[qi*64u+j]*keys[key*64u+j];}
  dots[lane]=dot;workgroupBarrier();
  if(part==0u){weights[qi*16u+key]=select(-3.402823e38,(dots[lane]+dots[lane+1u]+dots[lane+2u]+dots[lane+3u])*p.factor,base+key<p.context);}
  workgroupBarrier();
  if(d==0u){
   var next=peak;for(var j=0u;j<16u;j++){next=max(next,weights[qi*16u+j]);}
   var sum=0.0;for(var j=0u;j<16u;j++){let i=qi*16u+j;weights[i]=exp(weights[i]-next);sum+=weights[i];}
   factors[qi]=vec2<f32>(exp(peak-next),sum);peak=next;
  }
  workgroupBarrier();
  acc*=factors[qi].x;total=total*factors[qi].x+factors[qi].y;
  for(var j=0u;j<16u;j++){acc+=weights[qi*16u+j]*vals[j*64u+d];}
  workgroupBarrier();
 }
 if(t<p.tokens){out[idx(t,h,d)]=acc/total;}
}
