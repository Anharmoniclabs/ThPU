const screen=document.querySelector('#screen'), status=document.querySelector('#status');
const keys=new Set(); let mode='tile', running=true, last=performance.now();
const held=k=>{keys.add(k);}; const released=k=>keys.delete(k);
addEventListener('keydown',e=>{const k=e.key.toLowerCase();if(['w','a','s','d','q','e',' ','arrowup','arrowdown','arrowleft','arrowright'].includes(k))e.preventDefault();if(k==='t')setMode(mode==='tile'?'cpu':'tile');else held(k===' '?'space':k.replace('arrow',''));});
addEventListener('keyup',e=>released(e.key.toLowerCase()===' '?'space':e.key.toLowerCase().replace('arrow','')));
document.querySelectorAll('[data-key]').forEach(b=>{const k=b.dataset.key;b.onpointerdown=()=>held(k);b.onpointerup=b.onpointerleave=()=>released(k)});
document.querySelectorAll('[data-mode]').forEach(b=>b.onclick=()=>setMode(b.dataset.mode));
function setMode(next){mode=next;document.querySelectorAll('[data-mode]').forEach(b=>b.classList.toggle('active',b.dataset.mode===mode));}
function show(s){document.querySelector('#title').textContent=s.title;document.querySelector('#frame').textContent=s.frame.toLocaleString();document.querySelector('#timing').textContent=s.frame_ms.toFixed(1)+' ms';document.querySelector('#tails').textContent=s.p95_ms.toFixed(1)+' / '+s.p99_ms.toFixed(1)+' ms';document.querySelector('#vertices').textContent=s.vertices.toLocaleString();document.querySelector('#qmuls').textContent=s.qmuls_by_tile.map(x=>x.toLocaleString()).join(' · ');status.textContent='LIVE // '+s.mode.toUpperCase();}
async function tick(now){if(!running)return;const dt=Math.min(.08,(now-last)/1000);last=now;try{const r=await fetch('/frame',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({keys:[...keys],mode,dt})});if(!r.ok)throw Error(await r.text());const telemetry=JSON.parse(r.headers.get('x-thpu-state'));const blob=await r.blob(),url=URL.createObjectURL(blob),old=screen.src;screen.src=url;if(old.startsWith('blob:'))URL.revokeObjectURL(old);show(telemetry);}catch(e){status.textContent='FAULT // '+e.message;status.style.color='#ff5a77';running=false;return}requestAnimationFrame(tick)}
requestAnimationFrame(tick);

