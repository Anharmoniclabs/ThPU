(async () => {
  const session = "__SESSION__";
  const shell = document.createElement("div");
  (document.querySelector("#output-area") || document.body).appendChild(shell);
  const root = shell.attachShadow({ mode: "open" });
  root.innerHTML = `
  <style>
    :host{display:block;max-width:740px;color:#e7e4d8;background:#161c1b;font:14px system-ui,sans-serif}
    *{box-sizing:border-box} .wrap{padding:15px;border:1px solid #394541}
    header,.tools,.info,.controls{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
    header{justify-content:space-between} header strong{font-size:19px;letter-spacing:.02em}
    small{color:#a9b9ad} .stage{margin:12px 0;background:#0b100f;position:relative;line-height:0}
    canvas{image-rendering:pixelated;width:100%;aspect-ratio:4/3;height:auto;outline:0;touch-action:none}
    canvas:focus-visible{outline:2px solid #b5d997}
    .cover{position:absolute;inset:0;display:grid;place-items:center;pointer-events:none;color:#c0cebe;font-size:15px}
    button{font:inherit;border:1px solid #657469;padding:6px 10px;background:#26322d;color:#fff;cursor:pointer;border-radius:3px}
    button:disabled{opacity:.48;cursor:default}.start{background:#c8e1a5;color:#1c271a}
    p{margin:.5em 0 0}.stats{font:12px ui-monospace,monospace;color:#bfd6b7;white-space:pre-wrap}
    .pad{margin-top:10px} .controls button{touch-action:none;user-select:none}.controls button.on{background:#b2c994;color:#111}
  </style>
  <div class="wrap"><header><strong>Freedoom <small>/ Phase 2</small></strong><div class="tools">
    <button class="start">Start game</button><button class="pause" disabled>Pause</button>
    <button class="stop" disabled>Stop</button></div></header>
    <div class="stage"><canvas width="320" height="200" tabindex="0" aria-label="Freedoom playfield"></canvas>
    <div class="cover">Press Start game</div></div>
    <div class="stats" role="status">Map 01 · CPU + ThPU emulation</div>
    <p><small>W/S move · A/D strafe · ←/→ turn · Space fire · E use · Shift run. Click the game to focus.</small></p>
    <details class="pad"><summary>Touch controls</summary><div class="controls"></div></details>
  </div>`;
  const get = s => root.querySelector(s), canvas = get("canvas"), ctx = canvas.getContext("2d");
  const start = get(".start"), pause = get(".pause"), stop = get(".stop");
  const overlay = get(".cover"), status = get(".stats");
  const held = new Map(), taps = new Set();
  const keys = {KeyW:1,ArrowUp:1,KeyS:2,ArrowDown:2,ArrowLeft:4,ArrowRight:8,Space:16,
                KeyE:32,KeyA:64,KeyD:128,ShiftLeft:256,ShiftRight:256};
  const pad = [["Forward",1],["Back",2],["Turn ◀",4],["Turn ▶",8],
               ["Strafe ◀",64],["Strafe ▶",128],["Fire",16],["Use",32]];
  let state = "stopped", generation = 0, inFlight = false, nextFrame = 0, lastSent = 0;
  function controls() {
    start.disabled = state !== "stopped";
    stop.disabled = !["running","paused"].includes(state);
    pause.disabled = stop.disabled;
    pause.textContent = state === "paused" ? "Resume" : "Pause";
  }
  function clearInput() {
    held.clear(); taps.clear();
    root.querySelectorAll("button.on").forEach(b => b.classList.remove("on"));
  }
  function press(id, key) {
    if (!held.has(id)) {held.set(id,key);taps.add(key);}
  }
  function inputMask() {
    let m=0; for (const bit of held.values()) m |= bit; for (const bit of taps) m |= bit;
    taps.clear(); return m;
  }
  canvas.addEventListener("keydown",e => {
    if (state !== "running" || !keys[e.code]) return;
    e.preventDefault(); press(e.code,keys[e.code]);
  });
  window.addEventListener("keyup",e => held.delete(e.code));
  canvas.addEventListener("blur",clearInput);
  window.addEventListener("blur",clearInput);
  document.addEventListener("visibilitychange",()=>{if(document.hidden && state==="running") togglePause();});
  for (const [label,bit] of pad) {
    const b = document.createElement("button");b.textContent=label;get(".controls").appendChild(b);
    b.addEventListener("pointerdown",e=>{
      if(state!=="running")return;
      e.preventDefault(); b.setPointerCapture(e.pointerId);
      press("touch"+e.pointerId,bit); b.classList.add("on");
    });
    const release=e=>{held.delete("touch"+e.pointerId);b.classList.remove("on")};
    b.addEventListener("pointerup",release);b.addEventListener("pointercancel",release);
    b.addEventListener("lostpointercapture",release);
  }
  async function call(op, mask=0, ticks=1) {
    const result = await google.colab.kernel.invokeFunction("thpu_freedoom.control",[session,op,mask,ticks],{});
    const data = result?.data?.["application/json"];
    if (!data || data.error) throw Error(data?.error || "No frame returned. Reconnect the Colab runtime and rerun the cell.");
    return data;
  }
  async function draw(data, epoch) {
    const image = new Image();
    image.src = "data:image/jpeg;base64,"+data.jpg;
    await image.decode();
    if (epoch !== generation) return;
    if (canvas.width!==data.w||canvas.height!==data.h) {canvas.width=data.w;canvas.height=data.h;}
    ctx.drawImage(image,0,0);
    status.textContent = "MAP "+String(data.map).padStart(2,"0")+"  ·  Ammo "+data.ammo+
      "  ·  Rendered "+data.frames+" frames\nThPU geometry multiplies "+data.geometry.toLocaleString()+
      "  ·  Pixel shading instructions "+data.instructions.toLocaleString();
  }
  const sleep = ms => new Promise(resolve=>setTimeout(resolve,ms));
  function failed(e) {
    state="stopped"; clearInput(); controls();overlay.textContent="Game stopped";overlay.style.display="grid";status.textContent=String(e);
  }
  async function loop(epoch) {
    if (inFlight) return;
    inFlight=true;
    try {
      while(epoch===generation && (state==="running" || state==="paused") && shell.isConnected) {
        if(state==="paused") {await sleep(70);continue;}
        const now=performance.now();
        if(now<nextFrame){await sleep(nextFrame-now);continue;}
        // Doom advances at 35 tics/second. Bound inputs per round trip so a delayed
        // Colab frame cannot walk the player a long way with an old key state.
        const batch=Math.min(4,Math.max(1,Math.round((now-lastSent)*35/1000)));
        lastSent=now;nextFrame=now+1000/22;
        const data=await call("step",inputMask(),batch);
        await draw(data,epoch);
      }
    } catch(e) {if(epoch===generation)failed(e);}
    finally {inFlight=false;}
  }
  function togglePause(){
    if(state==="running") {state="paused";clearInput();overlay.textContent="Paused";overlay.style.display="grid";}
    else if(state==="paused") {state="running";overlay.style.display="none";lastSent=performance.now();nextFrame=0;canvas.focus();}
    controls();
  }
  start.onclick = async () => {
    const epoch=++generation;state="starting";controls();clearInput();
    overlay.textContent="Starting map…"; overlay.style.display="grid";
    try {
      const data=await call("start");
      await draw(data,epoch);
      if(epoch!==generation)return;
      overlay.style.display="none";state="running";controls();canvas.focus();
      lastSent=performance.now();nextFrame=lastSent+30;loop(epoch);
    } catch(e){if(epoch===generation)failed(e);}
  };
  pause.onclick=togglePause;
  stop.onclick = async () => {
    ++generation;state="stopping";clearInput();controls();
    try {
      while(inFlight)await sleep(10);
      await call("stop");state="stopped";overlay.textContent="Stopped";overlay.style.display="grid";controls();
    } catch(e){failed(e);}
  };
  if(google.colab.output?.setIframeHeight){
    new ResizeObserver(()=>google.colab.output.setIframeHeight(document.documentElement.scrollHeight,true)).observe(shell);
  }
})();
