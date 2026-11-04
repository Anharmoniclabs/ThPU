"""Model-free lifecycle and local HTTP boundary tests; no inference claims."""
import io, json, tempfile, threading, unittest, urllib.error, urllib.request
from pathlib import Path
from server import Resident, Handler, ThreadingHTTPServer
class Child:
    pid=12345
    def __init__(self):self.stdin=io.StringIO()
    def poll(self):return None
class Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.app=Resident({'state':self.temp.name,'compute_lock':str(Path(self.temp.name)/'compute.lock')})
        self.app.process=Child();self.app.state.update(state='ready',worker_session='test')
    def tearDown(self):self.app.release_compute();self.temp.cleanup()
    def test_requests_retain_worker_and_cache_metadata(self):
        pid=self.app.process.pid
        first=self.app.submit('Hello',2)
        with self.assertRaises(RuntimeError):self.app.submit('overlap',1)
        self.app.event({'type':'token','id':first['id'],'hex':'e282','cache_bytes':512,'matrix_tiles':[1]*8})
        self.app.event({'type':'token','id':first['id'],'hex':'ac','cache_bytes':512,'matrix_tiles':[1]*8})
        self.app.event({'type':'done','id':first['id'],'tokens':2,'elapsed_ns':10,'reason':'limit'})
        self.assertEqual(self.app.jobs[first['id']]['text'],'€')
        second=self.app.submit('second',1)
        self.assertEqual(second['worker_pid'],pid);self.assertEqual(self.app.state['cache_bytes'],512)
        self.assertEqual(len(self.app.process.stdin.getvalue().splitlines()),2)
    def test_validation_and_error_recovery(self):
        for prompt,limit in [('',1),('\0',1),('é'*2049,1),('ok',0),('ok',True),('ok',129)]:
            with self.assertRaises(ValueError):self.app.submit(prompt,limit)
        job=self.app.submit('valid',1)
        self.app.event({'type':'error','id':job['id'],'hex':'bad context'.encode().hex()})
        self.assertIsNone(self.app.active);self.assertEqual(self.app.state['state'],'ready')
        self.assertEqual(self.app.jobs[job['id']]['state'],'failed')
        self.assertEqual(self.app.submit('retry',1)['state'],'running')
    def test_mismatched_events_are_rejected(self):
        self.app.submit('Hello',1)
        with self.assertRaises(ValueError):self.app.event({'type':'done','id':'wrong'})
    def test_interrupted_request_receipt_is_recovered(self):
        job=self.app.submit('Hello',1)
        replacement=Resident({'state':self.temp.name});replacement.recover_receipts()
        self.assertEqual(replacement.jobs[job['id']]['state'],'failed')
        self.assertIsNone(replacement.active)
    def test_http_boundaries_and_status(self):
        http=ThreadingHTTPServer(('127.0.0.1',0),Handler);http.app=self.app
        thread=threading.Thread(target=http.serve_forever,daemon=True);thread.start()
        base=f'http://127.0.0.1:{http.server_port}'
        def request(path,body=None,headers=None):
            data=None if body is None else json.dumps(body).encode()
            r=urllib.request.Request(base+path,data=data,headers=headers or {})
            try:
                with urllib.request.urlopen(r,timeout=3) as response:return response.status,response.read()
            except urllib.error.HTTPError as e:
                with e:return e.code,e.read()
        try:
            code,data=request('/api/status');self.assertEqual(code,200);token=json.loads(data)['csrf']
            self.assertEqual(request('/api/status',headers={'Host':'evil.example'})[0],403)
            self.assertEqual(request('/api/generate',{'prompt':'ok'})[0],403)
            h={'X-ThPU-Token':token,'Content-Type':'application/json'}
            self.assertEqual(request('/api/generate',{'prompt':'ok'},dict(h,Origin='https://evil.example'))[0],403)
            self.assertEqual(request('/api/generate',{'prompt':'ok','max_tokens':1},h)[0],202)
            self.assertEqual(request('/api/generate',{'prompt':'overlap','max_tokens':1},h)[0],409)
            self.assertEqual(request('/../../config.json')[0],404)
        finally:http.shutdown();http.server_close();thread.join()
if __name__=='__main__':unittest.main(verbosity=2)
