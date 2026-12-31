enable subgroups;
// One 32-lane subgroup per query and head. Match the query4 shader's
// four partial dot products, 16-key softmax update and FP32 sum order.
struct Params { tokens:u32, heads:u32, width:u32, factor:f32, context:u32 }
@group(0) @binding(0) var<storage,read> q:array<f32>;
@group(0) @binding(1) var<storage,read> k:array<f32>;
@group(0) @binding(2) var<storage,read> v:array<f32>;
@group(0) @binding(3) var<storage,read_write> out:array<f32>;
@group(0) @binding(4) var<uniform> p:Params;
@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) g:vec3u,@builtin(subgroup_invocation_id) lane:u32){
 let stride=p.heads*64u;
 let start=g.y*stride+g.z*64u;
 let key=lane/4u;
 let part=lane%4u;
 var query:array<f32,16>;
 for(var j=0u;j<16u;j++){query[j]=q[start+part+j*4u];}
 var peak=-3.402823e38;
 var total=0.0;
 var acc=vec2f(0.);
 for(var base=0u;base<p.context;base+=16u){
  let i=base+key;
  let lo=min(i,p.context-1u)*stride+g.z*64u+part;
  let hi=min(i+8u,p.context-1u)*stride+g.z*64u+part;
  var dot=vec2f(0.);
  for(var j=0u;j<16u;j++){
   dot+=query[j]*vec2f(k[lo+j*4u],k[hi+j*4u]);
  }
  let sum=dot+subgroupShuffleXor(dot,1u)+subgroupShuffleXor(dot,2u)+subgroupShuffleXor(dot,3u);
  let score=select(vec2f(-3.402823e38),sum*p.factor,
                   (vec2u(i,i+8u)<vec2u(p.context)) & vec2<bool>(part==0u));
  let next=max(peak,subgroupMax(max(score.x,score.y)));
  let weights=exp(score-next);
  let factor=exp(peak-next);
  peak=next;
  acc*=factor;
  var denom=0.;
  for(var j=0u;j<16u;j++){
   let w=subgroupShuffle(weights[j/8u],(j%8u)*4u);
   denom+=w;
   let offset=min(base+j,p.context-1u)*stride+g.z*64u+lane;
   acc+=w*vec2f(v[offset],v[offset+32u]);
  }
  total=total*factor+denom;
 }
 out[start+lane]=acc.x/total;
 out[start+lane+32u]=acc.y/total;
}
