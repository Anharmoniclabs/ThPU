'use strict';
const $=id=>document.getElementById(id);
let status=null,jobId=null,assistant=null,history=[],currentPrompt='',currentMode='',busy=false;
const tileNodes=[];
function tileLayout(size){
 if(tileNodes.length===size)return;
 tileNodes.length=0;$('tiles').replaceChildren();
 for(let i=0;i<size;i++){const n=document.createElement('div');n.className='tile';const name=document.createElement('span');name.textContent=`T${i}`;const count=document.createElement('small');count.textContent='—';n.append(name,count);$('tiles').append(n);tileNodes.push(count);}
}
const compact=n=>new Intl.NumberFormat('en',{notation:'compact',maximumFractionDigits:1}).format(n);
function message(label,text,kind){const wrap=document.createElement('article');wrap.className='message '+kind;const title=document.createElement('div');title.className='label';title.textContent=label;const content=document.createElement('div');content.className='text';content.textContent=text;const meta=document.createElement('div');meta.className='meta';wrap.append(title,content,meta);$('messages').append(wrap);$('welcome').hidden=true;return {wrap,content,meta};}
async function post(path,body={}){const r=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json','X-ThPU-Token':status.csrf},body:JSON.stringify(body)});const j=await r.json();if(!r.ok)throw Error(j.error||'Request failed');return j;}
function showJob(job){
 if(!assistant)return;
 assistant.content.textContent=job.text||(job.state==='failed'?'No reply generated.':'Working through the model…');
 const events=job.events.filter(e=>e.type==='token');const elapsed=(job.elapsed_ns?job.elapsed_ns/1e9:Date.now()/1000-job.created);
 assistant.meta.textContent=`${events.length} token steps · ${Math.round(elapsed)}s · ${job.state==='completed'?job.reason:job.state}`;
 const size=events.length?events[0].matrix_tiles.length:status.tiles;tileLayout(size);
 const counts=Array(size).fill(0);for(const e of events)for(let i=0;i<size;i++)counts[i]+=e.matrix_tiles[i];
 counts.forEach((n,i)=>tileNodes[i].textContent=compact(n));$('work').textContent=`${compact(counts.reduce((a,b)=>a+b,0))} matrix QMULs in this request.`;
 if(['completed','failed'].includes(job.state)){
   if(job.state==='completed'&&currentMode==='chat')history.push({user:currentPrompt,answer:job.text});
   $('notice').textContent=job.error||`Finished. The same model worker stays loaded for your next request.`;
   busy=false;jobId=null;assistant=null;$('cancel').hidden=true;
 }
}
async function poll(){
 try{
  const response=await fetch('/api/status');if(!response.ok)throw Error('Local runtime unavailable');status=await response.json();
  tileLayout(status.tiles);$('layout').textContent=`${status.tiles} compute tiles · ${status.workers} CPU workers`;
  const ready=status.state==='ready';$('badge').textContent=({ready:'Model loaded',generating:'Generating',loading:'Loading model',verifying:'Verifying files',restarting:'Restarting worker',failed:'Needs attention'})[status.state]||status.state;
  $('badge').classList.toggle('error',status.state==='failed');
  $('detail').textContent=status.error||(status.state==='loading'?`Mapping checkpoint · ${status.progress||0}%`:ready?`Ready for a request · worker ${status.worker_pid}`:status.state==='generating'?'Working locally. Tokens appear as they finish.':'Starting your resident model…');
  $('startup').textContent=status.startup_enabled?'Enabled':'Not registered';$('loads').textContent=status.load_count;
  $('memory').textContent=status.rss_mib?`${(status.rss_mib/1024).toFixed(1)} GiB`:'—';$('cache').textContent=`${((status.cache_bytes||0)/1048576).toFixed(0)} / 512 MiB`;
  if(status.active&&!jobId){jobId=status.active;busy=true;currentMode='completion';assistant=message('GROK · RESTORED ACTIVE REQUEST','Working…','assistant');$('cancel').hidden=false;}
  if(jobId){let job=status.job;if(!job||job.id!==jobId){const r=await fetch('/api/jobs/'+jobId);if(r.ok)job=await r.json();else{busy=false;jobId=null;assistant=null;$('notice').textContent='The service restarted. Your previous receipt is saved locally.';}}if(job&&job.id===jobId)showJob(job);}
  $('send').disabled=!ready||busy;$('new').disabled=busy;$('mode').disabled=busy;
 }catch(e){$('badge').textContent='Reconnecting';$('detail').textContent='Waiting for the local service. It starts automatically at sign-in.';$('send').disabled=true;}
 finally{setTimeout(poll,1500);}
}
$('composer').addEventListener('submit',async e=>{
 e.preventDefault();if(busy||!status||status.state!=='ready')return;
 const text=$('prompt').value.trim();if(!text)return;currentPrompt=text;currentMode=$('mode').value;
 const prompt=currentMode==='chat'?history.map(h=>`User: ${h.user}\nAssistant: ${h.answer}\n`).join('')+`User: ${text}\nAssistant:`:text;
 try{const job=await post('/api/generate',{prompt,max_tokens:Number($('limit').value)});jobId=job.id;busy=true;message('YOU',text,'user');assistant=message('GROK · THPU','Working through the model…','assistant');$('prompt').value='';$('cancel').hidden=false;$('send').disabled=true;$('notice').textContent='Generating locally. You can stop without unloading the model.';assistant.wrap.scrollIntoView({block:'nearest',behavior:'smooth'});}
 catch(error){$('notice').textContent=error.message;}
});
$('prompt').addEventListener('keydown',e=>{if(e.ctrlKey&&e.key==='Enter')$('composer').requestSubmit();});
$('cancel').addEventListener('click',async()=>{try{await post('/api/cancel');$('notice').textContent='Stopping at the next graph boundary. The model will stay loaded.';}catch(e){$('notice').textContent=e.message;}});
$('new').addEventListener('click',()=>{history=[];$('messages').replaceChildren();$('welcome').hidden=false;$('notice').textContent='New session. The loaded model and weight cache are retained.';});
$('sample').addEventListener('click',()=>{$('mode').value='completion';$('limit').value='2';$('prompt').value='Hello';$('prompt').focus();});
poll();
