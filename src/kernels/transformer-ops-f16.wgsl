enable f16;
struct Params { rows:u32, cols:u32, op:u32, epsilon:f32 }
@group(0) @binding(0) var<storage,read> x:array<f32>;
@group(0) @binding(1) var<storage,read> y:array<f32>;
@group(0) @binding(2) var<storage,read> bias:array<f32>;
@group(0) @binding(3) var<storage,read_write> out:array<f16>;
@group(0) @binding(4) var<uniform> p:Params;
var<workgroup> scratch:array<f32,64>;
var<workgroup> center:f32;
var<workgroup> scale:f32;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group:vec3<u32>, @builtin(local_invocation_index) lane:u32) {
 let row=group.x;
 if(row>=p.rows){return;}
 let base=row*p.cols;
 if(p.op==0u || p.op==1u){
   var v=select(0.0,-3.402823e38,p.op==1u);
   for(var j=lane;j<p.cols;j+=64u){
     if(p.op==0u){v+=x[base+j];}else{v=max(v,x[base+j]);}
   }
   scratch[lane]=v;
   workgroupBarrier();
   for(var stride=32u;stride>0u;stride/=2u){
     if(lane<stride){
       if(p.op==0u){scratch[lane]+=scratch[lane+stride];}
       else{scratch[lane]=max(scratch[lane],scratch[lane+stride]);}
     }
     workgroupBarrier();
   }
   if(lane==0u){center=select(scratch[0]/f32(p.cols),scratch[0],p.op==1u);}
   workgroupBarrier();
   var total=0.0;
   for(var j=lane;j<p.cols;j+=64u){
     let d=x[base+j]-center;
     if(p.op==0u){total+=d*d;}else{total+=exp(d);}
   }
   scratch[lane]=total;
   workgroupBarrier();
   for(var stride=32u;stride>0u;stride/=2u){
     if(lane<stride){scratch[lane]+=scratch[lane+stride];}
     workgroupBarrier();
   }
   if(lane==0u){if(p.op==0u){scale=inverseSqrt(scratch[0]/f32(p.cols)+p.epsilon);}else{scale=1.0/scratch[0];}}
   workgroupBarrier();
   for(var j=lane;j<p.cols;j+=64u){
     let d=x[base+j]-center;
     if(p.op==0u){out[base+j]=f16(d*scale*y[j]+bias[j]);}
     else{out[base+j]=f16(exp(d)*scale);}
   }
 }else{
   for(var j=lane;j<p.cols;j+=64u){
     let i=base+j;let v=x[i];
     switch p.op {
       case 2u:{out[i]=f16(0.5*v*(1.0+tanh(clamp(0.7978845608*(v+0.044715*v*v*v),-10.0,10.0))));}
       case 3u:{out[i]=f16(v+y[i]);}
       case 4u:{out[i]=f16(v*y[i]);}
       case 5u:{out[i]=f16(v+bias[j]);}
       case 6u:{let z=v+bias[j];out[i]=f16(0.5*z*(1.0+tanh(clamp(0.7978845608*(z+0.044715*z*z*z),-10.0,10.0))));}
       case 7u:{out[i]=f16((v+bias[j])+y[i]);}
       default:{out[i]=f16(v);}
     }
   }
 }
}
