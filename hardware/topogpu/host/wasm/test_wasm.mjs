// Cross-check portable Wasm Q1.15 semantics against independent JS integer math.
import fs from 'node:fs';
import assert from 'node:assert/strict';
const path = process.argv[2];
if (!path) throw new Error('Usage: node test_wasm.mjs <tgpu_wasm_ref.wasm>');
const binary = fs.readFileSync(path);
const {instance} = await WebAssembly.instantiate(binary);
const {tgpu_wasm_eval} = instance.exports;
if (typeof tgpu_wasm_eval !== 'function') throw new Error('WASM export missing');
let state = 0x10293847;
function randomU32() { state ^= state << 13; state ^= state >>> 17; state ^= state << 5; return state >>> 0; }
function q15() { return (randomU32() & 0xffff) - 32768; }
function saturate(n) { return Math.max(-32768, Math.min(32767, n)); }
function multiply(a,b) {
  const v=a*b; const magnitude=Math.trunc((Math.abs(v)+16384)/32768);
  return magnitude===0 ? 0 : (v<0 ? -magnitude : magnitude);
}
function expected(op, values) {
  const [a,b,acc,n,s,e,w,wn,ws,we,ww]=values;
  let value=0, saturated=false, illegal=false;
  if(op===1) value=a+b;
  else if(op===2||op===4) value=a-b;
  else if(op===3) value=multiply(a,b);
  else if(op===5) {
    const intermediate=multiply(a,b);
    saturated=intermediate!==saturate(intermediate);
    value=acc+saturate(intermediate);
  } else if(op===0x12) {
    value=multiply(a-n,wn)+multiply(a-s,ws)
         +multiply(a-e,we)+multiply(a-w,ww);
  } else { illegal=true; }
  if(!illegal) {
    saturated ||= value!==saturate(value);
    value=saturate(value);
  }
  return {value,saturated,illegal};
}
function check(op, values) {
  const {value,saturated,illegal}=expected(op,values);
  const raw=tgpu_wasm_eval(op,...values)>>>0;
  const got=((raw&0x8000)?((raw&0xffff)-65536):(raw&0xffff));
  assert.equal(got,value,'WASM Q1.15 result mismatch');
  assert.equal(Boolean(raw&0x10000),saturated,'WASM saturation flag mismatch');
  assert.equal(Boolean(raw&0x20000),illegal,'WASM illegal flag mismatch');
}
const boundary=[-32768,-32767,-1,0,1,32766,32767];
let count=0;
for(const op of [1,2,3,4,5,0x12,0x20]) {
  for(const a of boundary) for(const b of boundary) {
    check(op,[a,b,32767,-32768,32767,-32768,32767,32767,-32768,32767,-32768]);
    count++;
  }
  for(let k=0;k<800;k++) {
    check(op,Array.from({length:11},()=>q15()));
    count++;
  }
}
console.log('PASS: WASM scalar/graph output and flag equivalence',count,'vectors');
