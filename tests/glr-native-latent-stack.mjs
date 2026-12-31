import {experiment,studioFixture,studioModel} from './support/paths.mjs';
import {build} from 'vite';
import {chromium} from 'playwright-core';
import {readFile,mkdtemp,rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
const dir=await mkdtemp(join(tmpdir(),'gnm-glr-'));
const browser=await chromium.launch({executablePath:'/usr/bin/google-chrome',headless:true,args:['--enable-unsafe-webgpu','--enable-unsafe-swiftshader','--use-angle=swiftshader']});
try{
 await build({configFile:false,build:{outDir:dir,emptyOutDir:true,lib:{entry:'tests/smoke/latent-stack-smoke.ts',formats:['es'],fileName:()=> 'smoke.js'}}});
 const page=await browser.newPage();
 await page.route('**/native-smoke.js',async r=>r.fulfill({contentType:'text/javascript',body:await readFile(join(dir,'smoke.js'),'utf8')}));
 await page.route('**/native-fixture/*',async r=>r.fulfill({path:experiment('glr-latent',r.request().url().split('/').pop())}));
 await page.goto('http://127.0.0.1:7865/');
 console.log(await page.evaluate(async ({full,policy})=> (await import('/native-smoke.js')).smoke(full,policy),{full:process.env.GNM_FULL==='1',policy:process.env.GNM_POLICY??'fp32'}));
}finally{await browser.close();await rm(dir,{recursive:true,force:true});}
