"""Model-free request, ownership and HTTP checks; no generation claims."""
import importlib.util,io,json,shutil,subprocess,tempfile,threading,unittest,urllib.error,urllib.request
from pathlib import Path
from server import Video,Handler,ThreadingHTTPServer,ROOT,validate

class Child:
    pid=12345
    def __init__(self):self.stdin=io.StringIO()
    def poll(self):return None

class Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.path=Path(self.temp.name)
        self.app=Video({'state':str(self.path/'video'),'compute_lock':str(self.path/'compute.lock')})
        self.app.process=Child();self.app.state.update(state='ready',worker_pid=12345)
    def tearDown(self):self.app.release();self.temp.cleanup()
    def test_bounds(self):
        self.assertEqual(validate({'prompt':'Hello'})['frames'],17)
        for v in ({'prompt':''},{'prompt':'x','frames':10},{'prompt':'x','width':257},{'prompt':'x','seed':-1},{'prompt':'x','frames':97,'width':768,'height':768},{'prompt':'x','seed':True}):
            with self.assertRaises(ValueError):validate(v)
    def test_job_attribution_and_recovery(self):
        job=self.app.submit({'prompt':'A red ball rolls.'})
        with self.assertRaises(RuntimeError):self.app.submit({'prompt':'overlap'})
        with self.assertRaises(ValueError):self.app.event({'type':'error','id':'wrong','error':'bad'})
        self.app.event({'type':'progress','id':job['id'],'step':1,'steps':8,'step_seconds':.1})
        self.assertEqual(self.app.jobs[job['id']]['progress']['step'],1)
        self.app.event({'type':'error','id':job['id'],'error':'test failure'})
        self.assertIsNone(self.app.lease);self.assertEqual(self.app.state['state'],'ready')
        self.app.submit({'prompt':'after error'})
        recovered=Video(self.app.config);self.assertEqual(recovered.jobs[self.app.active]['state'],'failed')
    def test_chat_video_exclusion(self):
        file=ROOT.parent/'llm300/matrix/resident/server.py'
        spec=importlib.util.spec_from_file_location('grok_test_server',file);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        chat=module.Resident({'state':str(self.path/'chat'),'compute_lock':str(self.path/'compute.lock')});chat.process=Child();chat.state.update(state='ready',worker_session='test')
        try:
            job=chat.submit('Hello',1)
            with self.assertRaises(RuntimeError):self.app.submit({'prompt':'video'})
            chat.event({'type':'error','id':job['id'],'hex':'test'.encode().hex()})
            video=self.app.submit({'prompt':'video'})
            with self.assertRaises(RuntimeError):chat.submit('Hello',1)
            self.app.event({'type':'error','id':video['id'],'error':'test'})
            chat.submit('Hello',1)
        finally:chat.release_compute()
    def test_http_and_media_boundaries(self):
        http=ThreadingHTTPServer(('127.0.0.1',0),Handler);http.app=self.app
        thread=threading.Thread(target=http.serve_forever,daemon=True);thread.start();base=f'http://127.0.0.1:{http.server_port}'
        def request(path,data=None,headers=None):
            req=urllib.request.Request(base+path,data=None if data is None else json.dumps(data).encode(),headers=headers or {})
            try:
                with urllib.request.urlopen(req,timeout=3) as response:return response.status,response.read()
            except urllib.error.HTTPError as error:
                with error:return error.code,error.read()
        try:
            code,raw=request('/api/status');self.assertEqual(code,200);csrf=json.loads(raw)['csrf'];h={'Content-Type':'application/json','X-ThPU-Token':csrf}
            self.assertEqual(request('/api/status',headers={'Host':'evil.example'})[0],403)
            self.assertEqual(request('/api/generate',{'prompt':'x'})[0],403)
            self.assertEqual(request('/api/generate',{'prompt':'x'},dict(h,Origin='https://evil.example'))[0],403)
            code,raw=request('/api/generate',{'prompt':'x'},h);self.assertEqual(code,202);ident=json.loads(raw)['id']
            self.assertEqual(request('/api/generate',{'prompt':'x'},h)[0],409)
            folder=self.app.directory/ident;folder.mkdir();(folder/'video.mp4').write_bytes(b'0123456789')
            self.assertEqual(request(f'/media/{ident}/video.mp4',headers={'Range':'bytes=2-5'}),(206,b'2345'))
            self.assertEqual(request(f'/media/{ident}/video.mp4',headers={'Range':'bytes=99-'})[0],416)
            self.assertEqual(request('/media/../config.json')[0],404)
        finally:http.shutdown();http.server_close();thread.join()
    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'FFmpeg tools required')
    def test_short_audio_keeps_all_video_frames(self):
        ident='1'*32;folder=self.app.directory/ident;folder.mkdir()
        (folder/'frames.rgb').write_bytes(b''.join(bytes([i*10])*16*16*3 for i in range(17)))
        (folder/'audio.f32').write_bytes(b'\0'*64*2*4)
        job={'id':ident};event={'width':16,'height':16,'fps':24,'frames':17,'audio':{'sample_rate':48000,'channels':2,'samples':64}}
        self.app.encode(job,event)
        probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames','-of','json',str(folder/'video.mp4')]))
        self.assertEqual(int(probe['streams'][0]['nb_read_frames']),17)
if __name__=='__main__':unittest.main(verbosity=2)
