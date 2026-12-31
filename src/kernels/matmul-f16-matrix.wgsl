enable f16;
enable chromium_experimental_subgroup_matrix;
struct Params { m:u32,n:u32,k:u32,offset:u32,padding:u32 }
@group(0) @binding(0) var<storage,read> a:array<f32>;
@group(0) @binding(1) var<storage,read> packed:array<u32>;
@group(0) @binding(2) var<storage,read_write> output:array<f32>;
@group(0) @binding(3) var<uniform> p:Params;
var<workgroup> ta:array<f16,256>;
var<workgroup> tb:array<f16,512>;
var<workgroup> tc:array<f32,512>;
@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){
 var acc:subgroup_matrix_result<f32,16,16>;
 var acc2:subgroup_matrix_result<f32,16,16>;
 for(var base=0u;base<p.k;base+=16u){
  for(var i=lane;i<256u;i+=32u){
   let r=g.y*16u+i/16u;let ka=base+i%16u;
   ta[i]=0.0h;
   if(r<p.m&&ka<p.k){ta[i]=f16(a[r*p.k+ka]);}
  }
  for(var i=lane;i<256u;i+=32u){
   let c=g.x*32u+(i%16u)*2u;let kb=base+i/16u;
   var w=vec2<f32>(0.0);
   if(c<p.n&&kb<p.k){
    let j=p.offset/2u+kb*p.n+c;
    w=unpack2x16float(packed[j/2u]);
   }
   tb[i*2u]=f16(w.x);tb[i*2u+1u]=f16(w.y);
  }
  workgroupBarrier();
  let x=subgroupMatrixLoad<subgroup_matrix_left<f16,16,16>,row_major>(&ta,0u,16u);
  let y=subgroupMatrixLoad<subgroup_matrix_right<f16,16,16>,row_major>(&tb,0u,32u);
  let y2=subgroupMatrixLoad<subgroup_matrix_right<f16,16,16>,row_major>(&tb,16u,32u);
  acc=subgroupMatrixMultiplyAccumulate(x,y,acc);
  acc2=subgroupMatrixMultiplyAccumulate(x,y2,acc2);
  workgroupBarrier();
 }
 subgroupMatrixStore<row_major>(&tc,0u,acc,32u);
 subgroupMatrixStore<row_major>(&tc,16u,acc2,32u);
 workgroupBarrier();
 for(var i=lane;i<512u;i+=32u){let r=g.y*16u+i/32u;let c=g.x*32u+i%32u;if(r<p.m&&c<p.n){output[r*p.n+c]=tc[i];}}
}
