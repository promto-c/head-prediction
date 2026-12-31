import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import * as api from '../dist/index.js';

test('catalog matches root exports and model ABI', async () => {
  const catalog = JSON.parse(await readFile(new URL('../API-CATALOG.json',import.meta.url),'utf8'));
  assert.deepEqual(Object.keys(api).sort(),catalog.exports.map(x=>x.name).sort());
  assert.equal(api.GLR_EDGE.cropSize,448);
  assert.equal(api.GLR_LARGE.cropSize,448);
  assert.equal(api.GMR_LARGE.cropSize,252);
  assert.equal(api.GLR_LANDMARK_COUNT,729);
  assert.equal(api.GLR_EDGE.assetDirectory,'gnm-v4/glr-edge/');
  assert.equal(api.GLR_LARGE.assetDirectory,'gnm-v4/glr-large/');
  assert.equal(api.GMR_LARGE.assetDirectory,'gnm-v4/gmr-large/');
  assert.deepEqual(api.GLR_EDGE.manifests,['plan.json']);
  assert.deepEqual(api.GMR_LARGE.manifests,['manifest.json']);
});

test('RGB and camera contracts reject malformed inputs', () => {
  const glr = new Float32Array(448*448*3).fill(127.5);
  const gmr = new Float32Array(252*252*3).fill(127.5);
  const camera = Float32Array.of(252,0,126,0,252,126,0,0,1);
  api.validateGLRInput(glr);
  api.validateGMRInput(gmr,camera);
  for (const invalid of [new Float32Array(1),new Float64Array(glr.length),[],null])
    assert.throws(()=>api.validateGLRInput(invalid));
  for (const value of [NaN,Infinity,-Infinity,-.1,255.1]) {
    glr[glr.length-1]=value;
    gmr[gmr.length-1]=value;
    assert.throws(()=>api.validateGLRInput(glr));
    assert.throws(()=>api.validateGMRInput(gmr,camera));
  }
  assert.throws(()=>api.validateGMRInput(gmr.subarray(1),camera));
  gmr[gmr.length-1]=255;
  for(const invalid of [camera.subarray(1),new Float64Array(camera),Float32Array.of(0,0,126,0,252,126,0,0,1),Float32Array.of(252,0,126,0,-252,126,0,0,1)])
    assert.throws(()=>api.validateGMRInput(gmr,invalid));
});

test('device requirements preserve the qualified tiers and streaming policy', () => {
  const matrix={M:16,N:16,K:16,componentType:'f16',resultComponentType:'f32'};
  const adapter={features:new Set(['shader-f16','subgroups','chromium-experimental-subgroup-matrix','timestamp-query']),
    info:{subgroupMinSize:32,subgroupMaxSize:32,subgroupMatrixConfigs:[matrix]},
    limits:{maxComputeWorkgroupStorageSize:32768,maxStorageBuffersPerShaderStage:8}};
  const glr=api.getPredictionDeviceRequirements(adapter,{model:'glr-large'});
  assert.equal(glr.kernelTier,'subgroup-matrix');assert.equal(glr.matrixAttention,true);
  assert.equal(glr.descriptor.requiredLimits.maxComputeWorkgroupStorageSize,6144);
  assert.deepEqual(glr.descriptor.requiredFeatures,['shader-f16','subgroups','chromium-experimental-subgroup-matrix']);
  assert.deepEqual(api.getPredictionDeviceRequirements(adapter,{model:'glr-large',weightPolicy:'streamed'}).descriptor,{});
  assert.deepEqual(api.getPredictionDeviceRequirements(adapter,{model:'glr-edge-xxs'}).descriptor,{});
  assert.deepEqual(api.getPredictionDeviceRequirements(adapter,{model:'gmr-large'}).descriptor.requiredFeatures,glr.descriptor.requiredFeatures);
  const portable={...adapter,features:new Set(['shader-f16','subgroups']),info:{subgroupMinSize:64,subgroupMaxSize:128}};
  assert.equal(api.getPredictionDeviceRequirements(portable,{model:'glr-large'}).kernelTier,'portable-f16');
  assert.equal(api.getPredictionDeviceRequirements(portable,{model:'gmr-large'}).kernelTier,'portable-f16');
  const packed={...portable,features:new Set()};
  assert.equal(api.getPredictionDeviceRequirements(packed,{model:'gmr-large'}).kernelTier,'portable-f32');
  assert.throws(()=>api.getPredictionDeviceRequirements(adapter,{model:'legacy'}));
  assert.throws(()=>api.getPredictionDeviceRequirements(adapter,{model:'glr-large',weightPolicy:'unsupported'}));
});

test('fetch loader resolves physical files and prevents escaping its directory',async t=>{
  const requests=[];
  t.mock.method(globalThis,'fetch',async url=>{
    requests.push(url.href);
    return new Response(Uint8Array.of(1,2,3),{status:200});
  });
  const load=api.createFetchAssetLoader('https://example.invalid/gnm-v4/glr-edge');
  assert.deepEqual(new Uint8Array(await load('weights.safetensors')),Uint8Array.of(1,2,3));
  assert.deepEqual(requests,['https://example.invalid/gnm-v4/glr-edge/weights.safetensors']);
  await assert.rejects(load('../secret'),/escapes/);
  await assert.rejects(load('https://other.invalid/object'),/escapes/);
  assert.equal(requests.length,1);
});

test('invalid GMR manifest rejects without destroying borrowed device',async()=>{
  let destroyed=0,requests=[];
  const device={features:new Set(),adapterInfo:{},destroy(){destroyed++;}};
  await assert.rejects(api.createGMRSession({device,loadAsset:async path=>{
    requests.push(path);
    return new TextEncoder().encode('{}').buffer;
  }}),/Invalid Native GMR manifest/);
  assert.equal(destroyed,0);
  assert.deepEqual(requests,['manifest.json']);
});
