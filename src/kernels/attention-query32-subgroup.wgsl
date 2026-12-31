// 32 queries reuse a 16-key shared K/V tile; eight lanes per query.
// Transposed K staging keeps four partial dot terms and FP32 online softmax order.
enable subgroups;
struct Params { tokens:u32,heads:u32,width:u32,factor:f32,context:u32 }
@group(0) @binding(0) var<storage,read> q:array<f32>;
@group(0) @binding(1) var<storage,read> k:array<f32>;
@group(0) @binding(2) var<storage,read> v:array<f32>;
@group(0) @binding(3) var<storage,read_write> out:array<f32>;
@group(0) @binding(4) var<uniform> p:Params;
var<workgroup> keys:array<f32,1024>;var<workgroup> vals:array<f32,1024>;
var<workgroup> weights:array<f32,512>;var<workgroup> factors:array<vec2f,32>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32){
 let qi=lane/8u;
 let d=lane%8u;
 let t=g.y*32u+qi;
 let h=g.z;
 let stride=p.heads*64u;
 let key=d/4u;
 let part=d%4u;
 var query:array<f32,16>;
 for(var j=0u;j<16u;j++){query[j]=0.;if(t<p.tokens){query[j]=q[t*stride+h*64u+part+j*4u];}}
 var peak=-3.402823e38;
 var total=0.;
 var acc=vec4f(0.);
 var acc2=vec4f(0.);
 for(var base=0u;base<p.context;base+=16u){
 for(var i=lane;i<1024u;i+=256u){let kt=base+i/64u;
 let ki=(i%64u/4u)*64u+(i/64u)*4u+i%4u;keys[ki]=0.;vals[i]=0.;if(kt<p.context){let off=kt*stride+h*64u+i%64u;keys[ki]=k[off];vals[i]=v[off];}}
 workgroupBarrier();
 var dot=vec4f(0.);
 var dot2=vec4f(0.);
 for(var j=0u;j<16u;j++){let off=j*64u+key*4u+part;dot+=query[j]*vec4f(keys[off],keys[off+8u],keys[off+16u],keys[off+24u]);dot2+=query[j]*vec4f(keys[off+32u],keys[off+40u],keys[off+48u],keys[off+56u]);}
 let score=dot+subgroupShuffleXor(dot,1u)+subgroupShuffleXor(dot,2u)+subgroupShuffleXor(dot,3u);
 let score2=dot2+subgroupShuffleXor(dot2,1u)+subgroupShuffleXor(dot2,2u)+subgroupShuffleXor(dot2,3u);
 if(part==0u){weights[qi*16u+key+0u]=select(-3.402823e38,score.x*p.factor,base+key+0u<p.context);
 weights[qi*16u+key+2u]=select(-3.402823e38,score.y*p.factor,base+key+2u<p.context);
 weights[qi*16u+key+4u]=select(-3.402823e38,score.z*p.factor,base+key+4u<p.context);
 weights[qi*16u+key+6u]=select(-3.402823e38,score.w*p.factor,base+key+6u<p.context);
 weights[qi*16u+key+8u]=select(-3.402823e38,score2.x*p.factor,base+key+8u<p.context);
 weights[qi*16u+key+10u]=select(-3.402823e38,score2.y*p.factor,base+key+10u<p.context);
 weights[qi*16u+key+12u]=select(-3.402823e38,score2.z*p.factor,base+key+12u<p.context);
 weights[qi*16u+key+14u]=select(-3.402823e38,score2.w*p.factor,base+key+14u<p.context);}
 workgroupBarrier();
 if(d==0u){var next=peak;for(var j=0u;j<16u;j++){next=max(next,weights[qi*16u+j]);}var sum=0.;for(var j=0u;j<16u;j++){let i=qi*16u+j;
 weights[i]=exp(weights[i]-next);sum+=weights[i];}factors[qi]=vec2f(exp(peak-next),sum);peak=next;}
 workgroupBarrier();
 acc*=factors[qi].x;acc2*=factors[qi].x;total=total*factors[qi].x+factors[qi].y;
 for(var j=0u;j<16u;j++){let off=j*64u+d;acc+=weights[qi*16u+j]*vec4f(vals[off],vals[off+8u],vals[off+16u],vals[off+24u]);acc2+=weights[qi*16u+j]*vec4f(vals[off+32u],vals[off+40u],vals[off+48u],vals[off+56u]);}
 workgroupBarrier();
 }
 if(t<p.tokens){let off=t*stride+h*64u+d;
 out[off+0u]=acc.x/total;
 out[off+8u]=acc.y/total;
 out[off+16u]=acc.z/total;
 out[off+24u]=acc.w/total;
 out[off+32u]=acc2.x/total;
 out[off+40u]=acc2.y/total;
 out[off+48u]=acc2.z/total;
 out[off+56u]=acc2.w/total;}
}
