"""Live OpenArena via the stock game console and renderer over a private local FIFO."""
import atexit
import base64
import json
import os
from pathlib import Path
import stat
import subprocess
import tempfile
import threading
import time
import uuid

from game.launch import command, environment

_BUTTONS = ('forward','back','left','right','attack','moveup','moveleft','moveright','lookup','lookdown')
_active = None


class Game:
    def __init__(self, paths, driver, out):
        self.out=Path(tempfile.mkdtemp(prefix='live_',dir=Path(out)))
        self.home=self.out/'home'
        basedir=self.home/'baseoa'
        basedir.mkdir(parents=True)
        self.fifo=basedir/'thpu_control'
        self.shots=basedir/'screenshots'
        self.stats=self.out/'tile_stats.json'
        self.mask=0
        self.number=0
        self.fd=None
        self.proc=None
        self.timer=None
        self.guard=threading.RLock()
        self.last_contact=time.monotonic()
        self.log=self.out/'game.log'
        args=command(paths, self.home, interactive=True)
        # Start the map through the stock FIFO once its reader is ready.
        # Keep the number of ioquake3 startup command lines below its fixed limit.
        args=args[:-2]
        args[1:1]=['+set','com_pipefile',self.fifo.name,'+set','logfile','2']
        env=environment(paths,interactive=False)
        for k in list(env):
            if k.startswith(('THPU_CAPTURE_','THPU_GL_','THPU_VERTEX_','THPU_DEMO_')):
                del env[k]
        # Capture's swap hook publishes counters. Game screenshots are requested directly
        # from the stock renderer through its screenshotJPEG command.
        capture=Path(driver).resolve().with_name('libthpu_capture.so')
        env.update(LD_PRELOAD=str(capture)+':'+str(Path(driver).resolve()),THPU_GL_MODE='tile',THPU_GL_REPORT=str(self.stats))
        try:
            with self.log.open('wb') as log:
                self.proc=subprocess.Popen(args,env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
            self._wait(lambda:self.fifo.exists(),40)
            if not stat.S_ISFIFO(self.fifo.stat().st_mode):
                raise RuntimeError('Expected a private game-control FIFO.')
            self.fd=os.open(self.fifo,os.O_WRONLY|os.O_NONBLOCK)
            os.write(self.fd,b'set con_notifytime 0\nset g_doWarmup 0\nset bot_minplayers 0\nmap oa_dm1\n')
            self._wait(lambda: self._map_ready(basedir),60)
            os.write(self.fd,b'addbot Gargoyle 2\n')
            self._wait(lambda:'Gargoyle' in (basedir/'qconsole.log').read_text(errors='replace'),15)
            self._touch()
        except BaseException:
            self.close()
            raise

    def _wait(self, test, duration):
        deadline=time.monotonic()+duration
        while time.monotonic()<deadline:
            if self.proc.poll() is not None:
                raise RuntimeError('Stock game stopped. '+self.log.read_text(errors='replace')[-1000:])
            if test(): return
            time.sleep(.018)
        raise TimeoutError('Game did not become ready. '+self.log.read_text(errors='replace')[-800:])

    def _map_ready(self, basedir):
        log=basedir/'qconsole.log'
        if not log.is_file(): return False
        text=log.read_text(errors='replace')
        return ('entered the game' in text and ' faces, ' in text and ' meshes, ' in text
                and self.counters().get('transformed_draws',0)>0)

    def counters(self):
        try: return json.loads(self.stats.read_text())
        except (OSError,ValueError): return {}

    def _touch(self):
        with self.guard:
            self.last_contact=time.monotonic()
            if self.timer is None:
                self.timer=threading.Timer(30,self._expire)
                self.timer.daemon=True
                self.timer.start()

    def _expire(self):
        with self.guard:
            self.timer=None
            if self.fd is not None:
                if time.monotonic()-self.last_contact>=30: self.close()
                else:
                    self.timer=threading.Timer(30,self._expire)
                    self.timer.daemon=True
                    self.timer.start()

    def frame(self,mask):
        self._touch()
        if self.fd is None: raise RuntimeError('Live session ended. Start a new match.')
        if not isinstance(mask,int) or not 0<=mask<1<<len(_BUTTONS):
            raise ValueError('Invalid game input mask.')
        changed=mask^self.mask
        commands=[('+' if mask & (1<<i) else '-')+button for i,button in enumerate(_BUTTONS) if changed&(1<<i)]
        self.mask=mask
        self.number+=1
        name=f'thpu_{self.number:09d}'
        commands.append('screenshotJPEG '+name)
        os.write(self.fd,('\n'.join(commands)+'\n').encode('ascii'))
        file=self.shots/(name+'.jpg')
        def ready():
            if not file.exists(): return False
            with file.open('rb') as f:
                try: f.seek(-2,os.SEEK_END)
                except OSError: return False
                return f.read()==b'\xff\xd9'
        self._wait(ready,8)
        data=file.read_bytes()
        file.unlink()
        return data,self.counters()

    def close(self):
        with self.guard:
            if self.timer is not None:
                self.timer.cancel();self.timer=None
            self._close()

    def _close(self):
        if self.fd is not None:
            try: os.write(self.fd,b'quit\n')
            except OSError: pass
            os.close(self.fd);self.fd=None
        if self.proc is not None and self.proc.poll() is None:
            try: self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                try: self.proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.proc.kill(); self.proc.wait()


def stop():
    global _active
    if _active is not None: _active.close(); _active=None


atexit.register(stop)


def start(paths,driver,out):
    global _active
    from google.colab import output
    from IPython.display import display,Javascript,JSON
    stop()
    session=uuid.uuid4().hex
    def control(token,op,mask=0):
        global _active
        if token!=session:
            return JSON({'error':'Stale game output. Use the latest game cell.'})
        try:
            if op=='stop':
                stop();return JSON({'stopped':True})
            if op=='start':
                stop();_active=Game(paths,driver,out)
            elif op!='step' or _active is None:
                raise ValueError('Start the game first.')
            image,cts=_active.frame(mask)
            return JSON(dict(jpg=base64.b64encode(image).decode('ascii'),frame=_active.number,
                             draws=cts.get('transformed_draws',0),tile=cts.get('qmuls_by_tile',[])))
        except Exception as exc:
            stop()
            return JSON({'error':str(exc)})
    output.register_callback('thpu_openarena.control',control)
    program=(Path(__file__).parent/'controls.js').read_text()
    display(Javascript(program.replace('"__SESSION__"',json.dumps(session))))
