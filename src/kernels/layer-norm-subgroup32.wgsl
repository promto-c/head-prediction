// One 32-lane subgroup per 1024-channel row. The caller supplies the
// output scalar type so both FP16 and FP32 use the same FP32 arithmetic.
struct Params { rows:u32, cols:u32, op:u32, epsilon:f32 }
@group(0) @binding(0) var<storage,read> x:array<f32>;
@group(0) @binding(1) var<storage,read> gamma:array<f32>;
@group(0) @binding(2) var<storage,read> beta:array<f32>;
@group(0) @binding(3) var<storage,read_write> out:array<Scalar>;
@group(0) @binding(4) var<uniform> p:Params;

// Match the 64-lane transformer reduction tree. Each lane holds the two
// partial sums that meet at stride 32, then exchanges sums at strides 16..1.
fn reduce(pair:vec2f)->f32{
 var sum=pair.x+pair.y;
 for(var stride=16u;stride>0u;stride/=2u){
  sum+=subgroupShuffleXor(sum,stride);
 }
 return subgroupBroadcastFirst(sum);
}

@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) group:vec3u,@builtin(subgroup_invocation_id) lane:u32){
 let start=group.x*1024u+lane;
 var values:array<vec2f,16>;
 var sum=vec2f(0.);
 for(var j=0u;j<16u;j++){
  let i=start+j*64u;
  values[j]=vec2f(x[i],x[i+32u]);
  sum+=values[j];
 }
 let center=reduce(sum)/f32(p.cols);
 var squares=vec2f(0.);
 for(var j=0u;j<16u;j++){
  values[j]-=center;
  // Keep the square rounded before addition. The NVIDIA compiler otherwise
  // contracts this loop into FMAs, unlike the original transformer shader.
  squares+=max(values[j]*values[j],vec2f(0.));
 }
 let scale=inverseSqrt(reduce(squares)/f32(p.cols)+p.epsilon);
 for(var j=0u;j<16u;j++){
  let i=start+j*64u;
  let c=lane+j*64u;
  let z=values[j]*scale*vec2f(gamma[c],gamma[c+32u])+vec2f(beta[c],beta[c+32u]);
  out[i]=Scalar(z.x);
  out[i+32u]=Scalar(z.y);
 }
}
