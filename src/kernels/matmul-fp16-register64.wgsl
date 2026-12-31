enable f16;
// 64 x 64 tile for dense GLR projections. K is a multiple of 32 and N
// a multiple of 64. Only M may have a partial tile. Each thread owns
// eight rows and two four-column vectors, accumulated in increasing K.
struct Params { m:u32, n:u32, k:u32, offset:u32, flags:u32 }
@group(0) @binding(0) var<storage,read> a:array<vec4f>;
@group(0) @binding(1) var<storage,read> b:array<vec4h>;
@group(0) @binding(2) var<storage,read_write> output:array<vec4f>;
@group(0) @binding(3) var<uniform> p:Params;
@group(0) @binding(4) var<storage,read> bias:array<vec4f>;
@group(0) @binding(5) var<storage,read> residual:array<vec4f>;
// Flag bits select the optional bias (1), residual (2) and GELU (4).
fn finish(sum:vec4f,i:u32,col:u32)->vec4f{
 var z=sum;
 if((p.flags&1u)!=0u){z+=bias[col];}
 if((p.flags&2u)!=0u){z+=residual[i];}
 if((p.flags&4u)!=0u){z=0.5*z*(vec4f(1.0)+tanh(clamp(0.7978845608*(z+0.044715*z*z*z),vec4f(-10.0),vec4f(10.0))));}
 return z;
}
fn storePair(y:u32,c:u32,stride:u32,lo:vec4f,hi:vec4f){
 if(y<p.m){
  let i=y*stride+c;
  output[i]=finish(lo,i,c);
  output[i+8u]=finish(hi,i+8u,c+8u);
 }
}
var<workgroup> ta:array<vec4h,512>;
var<workgroup> tb:array<vec4h,512>;

@compute @workgroup_size(8,8)
fn main(@builtin(workgroup_id) g:vec3u, @builtin(local_invocation_id) l:vec3u,
        @builtin(local_invocation_index) tid:u32){
 let row=g.y*64u;
 let col=g.x*16u;
 let stride=p.n/4u;
 var left:array<vec4f,8>;
 var right:array<vec4f,8>;
 for(var base=0u;base<p.k;base+=32u){
  for(var i=tid;i<512u;i+=64u){
   let r=row+i/8u;
   if(r<p.m){ta[i]=vec4h(a[(r*p.k+base)/4u+i%8u]);}
   tb[i]=b[p.offset/8u+(base+i/16u)*stride+col+i%16u];
  }
  workgroupBarrier();
  for(var k=0u;k<8u;k++){
   var values:array<vec4f,8>;
   for(var r=0u;r<8u;r++){values[r]=vec4f(ta[(l.y+r*8u)*8u+k]);}
   for(var j=0u;j<4u;j++){
    let i=(k*4u+j)*16u+l.x;
    let lo=vec4f(tb[i]);
    let hi=vec4f(tb[i+8u]);
    for(var r=0u;r<8u;r++){
     left[r]+=values[r][j]*lo;
     right[r]+=values[r][j]*hi;
    }
   }
  }
  workgroupBarrier();
 }
 // Keep the accumulator indices constant. A dynamic store loop spills
 // the two arrays to memory on NVIDIA when GELU is enabled.
 storePair(row+l.y+0u,col+l.x,stride,left[0],right[0]);
 storePair(row+l.y+8u,col+l.x,stride,left[1],right[1]);
 storePair(row+l.y+16u,col+l.x,stride,left[2],right[2]);
 storePair(row+l.y+24u,col+l.x,stride,left[3],right[3]);
 storePair(row+l.y+32u,col+l.x,stride,left[4],right[4]);
 storePair(row+l.y+40u,col+l.x,stride,left[5],right[5]);
 storePair(row+l.y+48u,col+l.x,stride,left[6],right[6]);
 storePair(row+l.y+56u,col+l.x,stride,left[7],right[7]);
}
