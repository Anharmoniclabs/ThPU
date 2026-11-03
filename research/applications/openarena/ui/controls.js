(async () => {
 const session="__SESSION__";
 const shell=document.createElement("div");
 (document.querySelector("#output-area")||document.body).appendChild(shell);
 const root=shell.attachShadow({mode:"open"});
 root.innerHTML=`
 <style>
 :host{display:block;max-width:720px;color:#e6e3da;background:#19232c;font:14px system-ui}
 .box{padding:15px}header{display:flex;gap:8px;align-items:center;justify-content:space-between}
 strong{font-size:20px}button{font:inherit;background:#273641;color:#fff;border:1px solid #788a92;border-radius:4px;padding:6px 13px;cursor:pointer}
 button:disabled{opacity:.5}button.on{background:#465f78} .play{background:#daeed4;color:#152026}
 canvas{width:100%;aspect-ratio:4/3;background:#10181f;image-rendering:pixelated;margin-top:10px;display:block;touch-action:none}
 canvas:focus-visible{outline:2px solid #aacda9}.info{white-space:pre-wrap;font:12px ui-monospace,monospace;margin-top:8px}p{margin:.6em 0}
 .keys{display:flex;flex-wrap:wrap;gap:5px}.keys button{touch-action:none;user-select:none}
 </style>
 <div class="box"><header><strong>OpenArena / Live match</strong><div><button class="play">Start game</button> <button class="stop" disabled>Stop game</button></div></header>
 <canvas width="320" height="240" tabindex="0" aria-label="Live OpenArena, click to focus controls"></canvas>
 <div class="info" role="status">Map oa_dm1 · offline bot match</div>
 <p>W/S move · A/D strafe · arrows turn and aim · Space jumps · J or Ctrl fires. Click the game to focus.</p>
 <details><summary>On-screen controls</summary><div class="keys"></div></details></div>`;
 const get=s=>root.querySelector(s);const canvas=get("canvas"),ctx=canvas.getContext("2d"),status=get(".info");
 const play=get(".play"),stop=get(".stop");
 const bits={KeyW:1,KeyS:2,ArrowLeft:4,ArrowRight:8,KeyJ:16,ControlLeft:16,ControlRight:16,Space:32,KeyA:64,KeyD:128,ArrowUp:256,ArrowDown:512};
 const held=new Map(),taps=new Set();
 function clear(){held.clear();taps.clear();root.querySelectorAll(".on").forEach(b=>b.classList.remove("on"));}
 function down(k,v){if(!held.has(k)){held.set(k,v);taps.add(v);}}
 function sample(){let x=0;for(const v of held.values())x|=v;for(const v of taps)x|=v;taps.clear();return x;}
 let state="stopped",run=0,busy=false;
 function set(v){state=v;play.disabled=v!=="stopped";stop.disabled=v!=="running";}
 canvas.addEventListener("keydown",e=>{if(state==="running"&&bits[e.code]){e.preventDefault();down(e.code,bits[e.code]);}});
 window.addEventListener("keyup",e=>held.delete(e.code));
 canvas.addEventListener("blur",clear);window.addEventListener("blur",clear);
 for(const [label,bit] of [["Forward",1],["Back",2],["Turn ◀",4],["Turn ▶",8],["Fire",16],["Jump",32],["Slide ◀",64],["Slide ▶",128],["Aim ▲",256],["Aim ▼",512]]){
   const b=document.createElement("button");b.textContent=label;get(".keys").appendChild(b);
   b.addEventListener("pointerdown",e=>{if(state!=="running")return;e.preventDefault();b.setPointerCapture(e.pointerId);down("p"+e.pointerId,bit);b.classList.add("on");});
   const up=e=>{held.delete("p"+e.pointerId);b.classList.remove("on");};
   ["pointerup","pointercancel","lostpointercapture"].forEach(n=>b.addEventListener(n,up));
 }
 const sleep=t=>new Promise(r=>setTimeout(r,t));
 async function call(op,mask=0){
   const r=await google.colab.kernel.invokeFunction("thpu_openarena.control",[session,op,mask],{});
   const d=r?.data?.["application/json"];
   if(!d||d.error)throw Error(d?.error||"No reply from the runtime. Run the notebook cell again.");
   return d;
 }
 async function present(d,epoch){
   const image=new Image();image.src="data:image/jpeg;base64,"+d.jpg;await image.decode();
   if(epoch!==run)return;ctx.drawImage(image,0,0,320,240);
   status.textContent="oa_dm1 · frame returned "+d.frame+" · draws offloaded "+d.draws.toLocaleString()+"\nTile multiplies: "+d.tile.map(x=>x.toLocaleString()).join(" / ");
 }
 async function loop(epoch){
   busy=true;
   try{while(state==="running" && run===epoch && shell.isConnected){
     const t=performance.now();await present(await call("step",sample()),epoch);
     await sleep(Math.max(0,85-(performance.now()-t)));
   }}catch(e){if(run===epoch){set("stopped");clear();status.textContent=String(e);}}
   finally{busy=false;}
 }
 play.onclick=async()=>{
   const epoch=++run;set("starting");clear();status.textContent="Loading live map and bots…";
   try{await present(await call("start"),epoch);set("running");canvas.focus();loop(epoch);}
   catch(e){set("stopped");status.textContent=String(e);}
 };
 stop.onclick=async()=>{
   ++run;set("stopping");clear();
   try{while(busy)await sleep(10);await call("stop");status.textContent="Stopped.";}
   catch(e){status.textContent=String(e);}finally{set("stopped");}
 };
 document.addEventListener("visibilitychange",()=>{if(document.hidden&&state==="running")stop.click();});
 if(google.colab.output?.setIframeHeight)new ResizeObserver(()=>google.colab.output.setIframeHeight(document.documentElement.scrollHeight,true)).observe(shell);
})();
