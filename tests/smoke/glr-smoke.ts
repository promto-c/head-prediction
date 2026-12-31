import {verifiedGLRAssets} from "../../src/engine/glr-assets";
import {packedAssets,createFetchAssetLoader} from '../../src/assets';
import {supportsSubgroupMatrix} from '@bb-studio/gpu-inference/subgroup-matrix';
import {sha256Hex} from '@bb-studio/gpu-inference/weight-support';
import {NativeGLR} from '../../src/engine/glr';
export async function smoke(_full=false,policy="stream",requireHardware=false,experimentalMatrix=false,inputU8=false,repeatCount=3,matrixAttention=false,fusionTile:0|64=0){
 if(!["resident","full-resident","profile","stream"].includes(policy))throw Error("Unsupported GLR smoke policy");
 if(fusionTile!==0&&fusionTile!==64)throw Error('Unsupported GLR fusion tile');
 const adapter=await navigator.gpu.requestAdapter();if(!adapter)throw Error('No adapter');
 console.log(JSON.stringify({vendor:adapter.info.vendor,fallback:adapter.info.isFallbackAdapter,f16:adapter.features.has("shader-f16")}));
 if(requireHardware && adapter.info.isFallbackAdapter)throw Error("Hardware benchmark rejected fallback adapter");
 if(requireHardware && policy==="profile" && !adapter.features.has("shader-f16"))throw Error("Hardware FP16 unavailable");
 if(matrixAttention&&adapter.limits.maxComputeWorkgroupStorageSize<6144)throw Error("Matrix attention requires 6 KiB shared memory");
 const device=await adapter.requestDevice({requiredLimits:matrixAttention?{maxComputeWorkgroupStorageSize:6144}:{},requiredFeatures:policy==="profile"?["timestamp-query",...(experimentalMatrix&&supportsSubgroupMatrix(adapter.features,adapter.info)?["chromium-experimental-subgroup-matrix" as GPUFeatureName]:[]),...(adapter.features.has("subgroups")?["subgroups" as GPUFeatureName]:[]),...(adapter.features.has("shader-f16")?["shader-f16" as GPUFeatureName]:[])]:[]});
 const load=async(path:string)=>{const r=await fetch('/native-fixture/'+path);if(!r.ok)throw Error(path);return r.arrayBuffer();};
 const resident=policy==="resident"||(policy==="full-resident"||policy==="profile");
 const assetLoad=packedAssets(await verifiedGLRAssets(createFetchAssetLoader("/models/gnm-v4/glr-large/")));
 let requests=0,bytes=0;let gpuProfile:unknown;
 const measured=async(path:string)=>{const raw=await assetLoad(path);requests++;bytes+=raw.byteLength;return raw;};
 const initStart=performance.now();
 const engine=await NativeGLR.create(device,measured,((policy==="full-resident"||policy==="profile")?1280:resident?1024:256)*1024*1024,resident?640*1024*1024:0,(policy==="full-resident"||policy==="profile"),experimentalMatrix,matrixAttention,fusionTile);
 const initMs=performance.now()-initStart;
 try{
  const input=await load('glr-embedding/image.bin');
  const image=inputU8?Float32Array.from(new Uint8Array(input)):new Float32Array(input);
  const start=performance.now();
  const result=await engine.predict(image,(stage,done,total)=>console.log(stage,done,total));
  if(result.landmarks.length!==1458||result.variances.length!==729||![...result.landmarks,...result.variances].every(Number.isFinite))throw Error('Invalid output');
  const expected=JSON.parse(new TextDecoder().decode(await load('glr-large-reference.json')));
  const compare=(actual:Float32Array,ref:number[])=>{
   if(actual.length!==ref.length)throw Error('Reference shape mismatch');
   let max=0,sum=0,squared=0,passed=true;
   for(let i=0;i<actual.length;i++){const e=Math.abs(actual[i]-ref[i]);max=Math.max(max,e);sum+=e;squared+=e*e;passed&&=Number.isFinite(e)&&e<=.2+.004*Math.abs(ref[i]);}
   return {max,mean:sum/actual.length,rms:Math.sqrt(squared/actual.length),passed};
  };
  const ms=performance.now()-start;
  const repeats=[];
  if(policy==="profile"){engine.profiling=true;await engine.predict(image);engine.profiling=false;gpuProfile=await engine.collectTimings();console.log("GPU_PROFILE",JSON.stringify(gpuProfile));}
  if(resident||policy==="stream"){
   for(let i=0;i<repeatCount;i++){
    requests=0;bytes=0;
    let submitMs:number|undefined;
    const t=performance.now();
    // On the resident route the last head reports progress just before
    // readback. GPU execution overlaps this interval.
    const r=await engine.predict(image,policy==="profile"?(stage,done,total)=>{
     if(stage==="landmark"&&done===total)submitMs=performance.now()-t;
    }:undefined);
    const pixels=compare(r.landmarks,expected.landmarks_pixel.flat(Infinity)),variances=compare(r.variances,expected.landmarks_variances.flat(Infinity));
    if(!pixels.passed||!variances.passed)throw Error("Repeat parity failed");
    repeats.push({ms:performance.now()-t,submitMs,requests,bytes,pixels,variances});
   }
  }
  return {adapter:{vendor:adapter.info.vendor,fallback:adapter.info.isFallbackAdapter,features:[...device.features],...engine.kernelCapabilities},fusionTile,initMs,ms,repeats,gpuProfile,memory:engine.memoryStats,pixels:compare(result.landmarks,expected.landmarks_pixel.flat(Infinity)),variances:compare(result.variances,expected.landmarks_variances.flat(Infinity)),outputHash:{pixels:await sha256Hex(result.landmarks.buffer as ArrayBuffer),variances:await sha256Hex(result.variances.buffer as ArrayBuffer)}};
 }finally{engine.destroy();device.destroy();}
}
