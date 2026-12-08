import {simulate,selfTest} from './core.mjs';
import {mkdirSync,writeFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
const seed=process.argv[2]===undefined?27:Number(process.argv[2]);
const result=simulate(seed); const tests=selfTest();
const dir='runs/seed-'+seed; mkdirSync(dir,{recursive:true});
const manifest=result.checkpoints.map(c=>{const data=JSON.stringify(c,null,2);writeFileSync(dir+'/'+c.stage+'.json',data);return {stage:c.stage,sha256:createHash('sha256').update(data).digest('hex'),metrics:c.metrics}});
writeFileSync(dir+'/manifest.json',JSON.stringify({mode:result.mode,seed,tests,manifest},null,2));
console.table(manifest.map(c=>({stage:c.stage,...c.metrics})));console.log(tests);
