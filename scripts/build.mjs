import {build} from 'esbuild';
import {readFile,rm} from 'node:fs/promises';
import {relative,resolve,sep} from 'node:path';
import {fileURLToPath} from 'node:url';

const root=fileURLToPath(new URL('../',import.meta.url));

await rm('dist',{recursive:true,force:true});
await build({
  entryPoints:['src/index.ts'],
  outdir:'dist',
  format:'esm',
  platform:'browser',
  target:'es2022',
  bundle:true,
  splitting:true,
  packages:'external',
  chunkNames:'chunks/[name]-[hash]',
  plugins:[{
    name:'wgsl-text',
    setup(builder){
      builder.onResolve({filter:/\.wgsl\?raw$/},args=>({
        // Stable virtual identifiers avoid absolute paths in emitted comments/hashes.
        path:relative(root,resolve(args.resolveDir,args.path.slice(0,-4))).split(sep).join('/'),
        namespace:'wgsl-text',
      }));
      builder.onLoad({filter:/.*/,namespace:'wgsl-text'},async args=>({
        contents:await readFile(resolve(root,args.path),'utf8'),loader:'text',
      }));
    },
  }],
});
