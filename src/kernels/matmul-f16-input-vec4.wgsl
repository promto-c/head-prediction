// Portable FP16 activations and weights; 32x64 output tile, FP32 accumulation.
// Vectorized contiguous weights/output and named register accumulators.
enable f16;
alias Input=vec4h;
struct Params {m:u32,n:u32,k:u32,offset:u32,padding:u32}
@group(0) @binding(0) var<storage,read> a:array<Input>;
@group(0) @binding(1) var<storage,read> b:array<vec4h>;
@group(0) @binding(2) var<storage,read_write> output:array<vec4f>;
@group(0) @binding(3) var<uniform> p:Params;
var<workgroup> ta:array<vec4h,256>;
var<workgroup> tb:array<vec4h,512>;
@compute @workgroup_size(8,8)
fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_id) l:vec3u){
 let tid=l.y*8u+l.x;
 var s0=vec4f(0.);
var s1=vec4f(0.);
var s2=vec4f(0.);
var s3=vec4f(0.);
var s4=vec4f(0.);
var s5=vec4f(0.);
var s6=vec4f(0.);
var s7=vec4f(0.);
 for(var base=0u;base<p.k/4u;base+=8u){
 for(var i=tid;i<256u;i+=64u){let r=g.y*32u+i/8u;let k=base+i%8u;ta[i]=vec4h(0.);if(r<p.m&&k<p.k/4u){ta[i]=vec4h(a[r*(p.k/4u)+k]);}}
 for(var i=tid;i<512u;i+=64u){let c=g.x*16u+i%16u;let k=base*4u+i/16u;tb[i]=vec4h(0.);if(c<p.n/4u&&k<p.k){tb[i]=b[p.offset/8u+k*(p.n/4u)+c];}}
 workgroupBarrier();
 for(var jj=0u;jj<8u;jj++){ s0+=f32(ta[(l.y+0u)*8u+jj][0])*vec4f(tb[(jj*4u+0u)*16u+l.x+0u]);
s1+=f32(ta[(l.y+0u)*8u+jj][0])*vec4f(tb[(jj*4u+0u)*16u+l.x+8u]);
s2+=f32(ta[(l.y+8u)*8u+jj][0])*vec4f(tb[(jj*4u+0u)*16u+l.x+0u]);
s3+=f32(ta[(l.y+8u)*8u+jj][0])*vec4f(tb[(jj*4u+0u)*16u+l.x+8u]);
s4+=f32(ta[(l.y+16u)*8u+jj][0])*vec4f(tb[(jj*4u+0u)*16u+l.x+0u]);
s5+=f32(ta[(l.y+16u)*8u+jj][0])*vec4f(tb[(jj*4u+0u)*16u+l.x+8u]);
s6+=f32(ta[(l.y+24u)*8u+jj][0])*vec4f(tb[(jj*4u+0u)*16u+l.x+0u]);
s7+=f32(ta[(l.y+24u)*8u+jj][0])*vec4f(tb[(jj*4u+0u)*16u+l.x+8u]);
s0+=f32(ta[(l.y+0u)*8u+jj][1])*vec4f(tb[(jj*4u+1u)*16u+l.x+0u]);
s1+=f32(ta[(l.y+0u)*8u+jj][1])*vec4f(tb[(jj*4u+1u)*16u+l.x+8u]);
s2+=f32(ta[(l.y+8u)*8u+jj][1])*vec4f(tb[(jj*4u+1u)*16u+l.x+0u]);
s3+=f32(ta[(l.y+8u)*8u+jj][1])*vec4f(tb[(jj*4u+1u)*16u+l.x+8u]);
s4+=f32(ta[(l.y+16u)*8u+jj][1])*vec4f(tb[(jj*4u+1u)*16u+l.x+0u]);
s5+=f32(ta[(l.y+16u)*8u+jj][1])*vec4f(tb[(jj*4u+1u)*16u+l.x+8u]);
s6+=f32(ta[(l.y+24u)*8u+jj][1])*vec4f(tb[(jj*4u+1u)*16u+l.x+0u]);
s7+=f32(ta[(l.y+24u)*8u+jj][1])*vec4f(tb[(jj*4u+1u)*16u+l.x+8u]);
s0+=f32(ta[(l.y+0u)*8u+jj][2])*vec4f(tb[(jj*4u+2u)*16u+l.x+0u]);
s1+=f32(ta[(l.y+0u)*8u+jj][2])*vec4f(tb[(jj*4u+2u)*16u+l.x+8u]);
s2+=f32(ta[(l.y+8u)*8u+jj][2])*vec4f(tb[(jj*4u+2u)*16u+l.x+0u]);
s3+=f32(ta[(l.y+8u)*8u+jj][2])*vec4f(tb[(jj*4u+2u)*16u+l.x+8u]);
s4+=f32(ta[(l.y+16u)*8u+jj][2])*vec4f(tb[(jj*4u+2u)*16u+l.x+0u]);
s5+=f32(ta[(l.y+16u)*8u+jj][2])*vec4f(tb[(jj*4u+2u)*16u+l.x+8u]);
s6+=f32(ta[(l.y+24u)*8u+jj][2])*vec4f(tb[(jj*4u+2u)*16u+l.x+0u]);
s7+=f32(ta[(l.y+24u)*8u+jj][2])*vec4f(tb[(jj*4u+2u)*16u+l.x+8u]);
s0+=f32(ta[(l.y+0u)*8u+jj][3])*vec4f(tb[(jj*4u+3u)*16u+l.x+0u]);
s1+=f32(ta[(l.y+0u)*8u+jj][3])*vec4f(tb[(jj*4u+3u)*16u+l.x+8u]);
s2+=f32(ta[(l.y+8u)*8u+jj][3])*vec4f(tb[(jj*4u+3u)*16u+l.x+0u]);
s3+=f32(ta[(l.y+8u)*8u+jj][3])*vec4f(tb[(jj*4u+3u)*16u+l.x+8u]);
s4+=f32(ta[(l.y+16u)*8u+jj][3])*vec4f(tb[(jj*4u+3u)*16u+l.x+0u]);
s5+=f32(ta[(l.y+16u)*8u+jj][3])*vec4f(tb[(jj*4u+3u)*16u+l.x+8u]);
s6+=f32(ta[(l.y+24u)*8u+jj][3])*vec4f(tb[(jj*4u+3u)*16u+l.x+0u]);
s7+=f32(ta[(l.y+24u)*8u+jj][3])*vec4f(tb[(jj*4u+3u)*16u+l.x+8u]); }
 workgroupBarrier();
 }
 {let y=g.y*32u+l.y+0u;let x=g.x*16u+l.x+0u;if(y<p.m&&x<p.n/4u){output[y*(p.n/4u)+x]=s0;}}
{let y=g.y*32u+l.y+0u;let x=g.x*16u+l.x+8u;if(y<p.m&&x<p.n/4u){output[y*(p.n/4u)+x]=s1;}}
{let y=g.y*32u+l.y+8u;let x=g.x*16u+l.x+0u;if(y<p.m&&x<p.n/4u){output[y*(p.n/4u)+x]=s2;}}
{let y=g.y*32u+l.y+8u;let x=g.x*16u+l.x+8u;if(y<p.m&&x<p.n/4u){output[y*(p.n/4u)+x]=s3;}}
{let y=g.y*32u+l.y+16u;let x=g.x*16u+l.x+0u;if(y<p.m&&x<p.n/4u){output[y*(p.n/4u)+x]=s4;}}
{let y=g.y*32u+l.y+16u;let x=g.x*16u+l.x+8u;if(y<p.m&&x<p.n/4u){output[y*(p.n/4u)+x]=s5;}}
{let y=g.y*32u+l.y+24u;let x=g.x*16u+l.x+0u;if(y<p.m&&x<p.n/4u){output[y*(p.n/4u)+x]=s6;}}
{let y=g.y*32u+l.y+24u;let x=g.x*16u+l.x+8u;if(y<p.m&&x<p.n/4u){output[y*(p.n/4u)+x]=s7;}}
}
