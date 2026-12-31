// Reference fused Floating point GEMM: A[M,K] x B[K,N], row-major.
// Raw little-endian floating point weights.
// Host pads the final storage buffer to a multiple of four bytes.
struct Params { m: u32, n: u32, k: u32, offset: u32, padding: u32 }
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> packed: array<u32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;
fn weight(i:u32) -> f32 { let index=p.offset/2u+i; return unpack2x16float(packed[index/2u])[index%2u]; }
var<workgroup> tile_a: array<f32,64>;
var<workgroup> tile_b: array<f32,64>;
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id:vec3<u32>,
        @builtin(local_invocation_id) local:vec3<u32>) {
    let index = local.y*8u+local.x;
    var sum = 0.0;
    for(var base=0u; base<p.k; base+=8u) {
        tile_a[index] = 0.0;
        tile_b[index] = 0.0;
        if(id.y<p.m && base+local.x<p.k) {
            tile_a[index] = a[id.y*p.k+base+local.x];
        }
        if(id.x<p.n && base+local.y<p.k) {
            tile_b[index] = weight((base+local.y)*p.n+id.x);
        }
        workgroupBarrier();
        for(var j=0u; j<8u; j++) {
            sum += tile_a[local.y*8u+j]*tile_b[j*8u+local.x];
        }
        workgroupBarrier();
    }
    if(id.x<p.n && id.y<p.m) { output[id.y*p.n+id.x] = sum; }
}
