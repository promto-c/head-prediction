import {build} from 'vite';
import {chromium} from 'playwright-core';
import {readFile,mkdtemp,rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
const dir=await mkdtemp(join(tmpdir(),'gnm-native-'));
const browser=await chromium.launch({executablePath:process.env.CHROME??'/usr/bin/google-chrome',headless:true,args:process.env.GNM_TEST_SOFTWARE==='0'?[]:['--enable-unsafe-webgpu','--enable-unsafe-swiftshader','--use-angle=swiftshader']});
try{
 for(const name of ['smoke','ops-smoke','attention-smoke','block-smoke']){
 await build({configFile:false,build:{outDir:dir,emptyOutDir:true,lib:{entry:'tests/smoke/'+name+'.ts',formats:['es'],fileName:()=> 'smoke.js'}}});
 const body=await readFile(join(dir,'smoke.js'),'utf8');
 const page=await browser.newPage();
 try{await page.route('**/native-smoke.js',r=>r.fulfill({contentType:'text/javascript',body}));await page.goto(process.env.GNM_URL??'http://127.0.0.1:7865/');console.log(name,await page.evaluate(async()=> (await import('/native-smoke.js')).smoke()));}finally{await page.close();}
 }
}finally{await browser.close();await rm(dir,{recursive:true,force:true});}
