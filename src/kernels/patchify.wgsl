@group(0) @binding(0) var<storage,read> image:array<f32>;
@group(0) @binding(1) var<storage,read_write> patches:array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id:vec3<u32>){
 let i=id.x;if(i>=1024u*588u){return;}
 let t=i/588u;let k=i%588u;
 let y=(t/32u)*14u+k/42u;
 let x=(t%32u)*14u+(k/3u)%14u;
 patches[i]=image[(y*448u+x)*3u+k%3u];
}
