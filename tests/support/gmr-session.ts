import type {PredictionProgress} from '../../src/contracts';
import {selectMatrixKernel} from '@bb-studio/gpu-inference/matrix-kernels';
import {NativeGMR, type NativeGMRLoader} from '../../src/engine/gmr';
/** Independent native session; model assets are explicitly provided by the caller.
 * No hidden fallback or server inference; caller chooses native experimentally.
 */
export async function createNativeGMRSession(load:NativeGMRLoader,options:{matrix?:boolean;progress?:PredictionProgress;requireHardware?:boolean}={}){
 const adapter=await navigator.gpu?.requestAdapter({powerPreference:'high-performance'});
 if(!adapter)throw Error('WebGPU adapter unavailable');
 const info=adapter.info,name=info.description||[info.vendor,info.architecture].filter(Boolean).join(' ')||'WebGPU adapter';
 const software=info.isFallbackAdapter??/swiftshader|llvmpipe|software/i.test(name);
 if(options.requireHardware&&software)throw Error('Native GMR hardware required');
 const {tier,requiredFeatures}=selectMatrixKernel(adapter.features,info,options.matrix!==false);
 const matrix=tier==='subgroup-matrix';
 // Explicit matrix-only requests are test assertions, not the production default.
 if(options.matrix===true&&!matrix)throw Error('Native GMR requires qualified 32-lane FP16 subgroup matrices');
 if(adapter.features.has('timestamp-query'))requiredFeatures.push('timestamp-query');
 const device=await adapter.requestDevice({requiredFeatures});
 const start=performance.now();
 try{
  const engine=await NativeGMR.create(device,load,{matrix,progress:options.progress});
  return {adapter:{name:name+(matrix?' · subgroup matrix':tier==='portable-f16'?' · portable FP16 weights / FP32 compute':' · portable packed FP16 weights / FP32 compute'),software},loadMs:performance.now()-start,matrix,kernelTier:tier,
   predict:(rgb:Float32Array,camera:Float32Array)=>engine.predict(rgb,camera),
   get memoryStats(){return engine.memoryStats;},
   set profiling(enabled:boolean){engine.profiling=enabled;},collectTimings:()=>engine.collectTimings(),
   dispose:()=>{engine.dispose();device.destroy();}};
 }catch(error){device.destroy();throw error;}
}
