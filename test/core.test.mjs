import {test} from 'node:test'; import assert from 'node:assert/strict'; import {selfTest,simulate} from '../src/core.mjs';
test('core invariants',()=>assert.equal(selfTest().failed,0));
test('seed validation',()=>assert.throws(()=>simulate(-1)));
test('snapshot independence',()=>{const r=simulate(27);const before=JSON.stringify(r.checkpoints[1]);r.checkpoints[2].state.counts.extra=1;assert.equal(JSON.stringify(r.checkpoints[1]),before)});
