const $=id=>document.getElementById(id);
let token='',selected='',lastHistory='',sending=false,activeSeen='';
const duration=seconds=>`${Math.floor(seconds/60)}m ${Math.floor(seconds%60)}s`;
async function request(path,data){const response=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json','X-ThPU-Token':token},body:JSON.stringify(data)});const value=await response.json();if(!response.ok)throw Error(value.error||'Request failed');return value;}
function show(job){
  if(!job)return;
  const completed=job.state==='completed';
  const sampling=job.progress?.steps===8;
  const sampled=job.events?.some(e=>e.type==='progress'&&e.steps===8&&e.step>0);
  $('status').textContent=completed?'Video complete':job.state==='encoding'?'Encoding video…':job.state==='cancelling'?'Stopping at the next safe point…':job.state==='failed'||job.state==='cancelled'?job.error||job.state:sampling?`Generating · step ${job.progress.step} of 8`:sampled?'Decoding video and audio…':'Preparing model and prompt…';
  $('elapsed').textContent=job.created?duration((job.finished||Date.now()/1000)-job.created):'';
  $('progress').max=completed?8:job.progress?.steps||8;
  if(job.state==='running'&&!sampling)$('progress').removeAttribute('value');else $('progress').value=completed?8:job.progress?.step||0;
  if(completed){
    $('empty').classList.add('hidden');$('video').classList.remove('hidden');
    if($('video').getAttribute('src')!==job.video){$('video').src=job.video;$('video').poster=job.poster;}
    $('download').classList.remove('hidden');$('download').href=job.video;
    $('tiles').replaceChildren();(job.native?.tiles||[]).forEach((count,index)=>{const box=document.createElement('div');box.className='tile';box.textContent=`Tile ${index}`;const value=document.createElement('span');value.textContent=`${count.toLocaleString()} QMUL`;box.append(value);$('tiles').append(box);});
    $('timing').textContent=`${job.native.thpu_calls} routed matrix calls · ${job.native.width} × ${job.native.height} · ${job.native.frames} frames · ${duration(job.finished-job.created)} total`;
  }
}
async function poll(){
  try{
    const response=await fetch('/api/status');if(!response.ok)throw Error('Service unavailable');const state=await response.json();token=state.csrf;
    const busy=!!state.active;const ready=state.state==='ready';$('connection').textContent=ready?'Model ready':state.state==='generating'?'Generating':state.state;$('connection').className='pill '+(ready?'ready':busy?'busy':'');
    $('generate').disabled=!ready||sending;$('cancel').disabled=!busy||state.state==='encoding';
    $('startup').textContent=state.startup_enabled?'Windows sign-in startup is installed. Keep Windows signed in and awake.':'The video service runs while this Windows session is awake.';
    if(state.error)$('error').textContent=state.error;
    if(busy&&state.active!==activeSeen){selected=state.active;activeSeen=state.active;}else if(!selected&&state.jobs.length)selected=(state.jobs.filter(j=>j.state==='completed').at(-1)||state.jobs.at(-1)).id;
    const job=state.jobs.find(j=>j.id===selected);if(job)show(job);else $('status').textContent=ready?'Ready to generate':state.state==='loading'?'Loading the video model…':'Preparing the local engine…';
    const completed=state.jobs.filter(j=>j.state==='completed').reverse();const signature=completed.map(j=>j.id).join(',');
    if(signature!==lastHistory){lastHistory=signature;$('history').replaceChildren();for(const j of completed){const button=document.createElement('button');button.type='button';button.className='clip';button.dataset.job=j.id;const img=document.createElement('img');img.src=j.poster;img.alt='Generated clip preview';const caption=document.createElement('p');caption.textContent=j.prompt.slice(0,90);button.append(img,caption);button.onclick=()=>{selected=j.id;show(j);};$('history').append(button);}}
  }catch(error){$('connection').textContent='Reconnecting';$('generate').disabled=true;}
}
$('form').onsubmit=async event=>{event.preventDefault();$('error').textContent='';sending=true;$('generate').disabled=true;try{const [width,height]=$('size').value.split(',').map(Number);const job=await request('/api/generate',{prompt:$('prompt').value,width,height,frames:Number($('frames').value),seed:Number($('seed').value)});selected=job.id;show(job);}catch(error){$('error').textContent=error.message;}finally{sending=false;poll();}};
$('cancel').onclick=async()=>{try{await request('/api/cancel',{});poll();}catch(error){$('error').textContent=error.message;}};
$('random').onclick=()=>{$('seed').value=crypto.getRandomValues(new Uint32Array(1))[0]%2147483648;};
$('prompt').onkeydown=event=>{if((event.ctrlKey||event.metaKey)&&event.key==='Enter'&&!$('generate').disabled){event.preventDefault();$('form').requestSubmit();}};
poll();setInterval(poll,2000);
