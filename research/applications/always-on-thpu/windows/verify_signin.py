"""One-shot verification after the next distinct Windows user logon.

Arm from the interactive user's token, then run --check from their Startup
folder. Authentication IDs stay in the local request file, never in reports.
"""
import argparse
import ctypes as C
from ctypes import wintypes as W
import json
from pathlib import Path
import subprocess
import sys
import time
import thpu_service as service

def logon_id():
    class Luid(C.Structure):
        _fields_ = [('low',W.DWORD),('high',W.LONG)]
    class Statistics(C.Structure):
        _fields_ = [('token',Luid),('auth',Luid),('expiration',C.c_int64),
            ('type',W.DWORD),('impersonation',W.DWORD),('charged',W.DWORD),
            ('available',W.DWORD),('groups',W.DWORD),('privileges',W.DWORD),('modified',Luid)]
    kernel = C.WinDLL('kernel32',use_last_error=True)
    advapi = C.WinDLL('advapi32',use_last_error=True)
    kernel.GetCurrentProcess.restype = W.HANDLE
    kernel.CloseHandle.argtypes = [W.HANDLE]
    advapi.OpenProcessToken.argtypes = [W.HANDLE,W.DWORD,C.POINTER(W.HANDLE)]
    advapi.GetTokenInformation.argtypes = [W.HANDLE,C.c_int,C.c_void_p,W.DWORD,C.POINTER(W.DWORD)]
    token = W.HANDLE()
    if not advapi.OpenProcessToken(kernel.GetCurrentProcess(),8,C.byref(token)): raise C.WinError(C.get_last_error())
    try:
        value,needed = Statistics(),W.DWORD()
        if not advapi.GetTokenInformation(token,10,C.byref(value),C.sizeof(value),C.byref(needed)):
            raise C.WinError(C.get_last_error())
        return [value.auth.high,value.auth.low]
    finally: kernel.CloseHandle(token)

def dispatch(*args):
    return json.loads(subprocess.check_output([service.console_python(),str(Path(service.__file__)),*args],
        creationflags=subprocess.CREATE_NO_WINDOW))

def save(path,value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')
    temp.replace(path)

def eligible(request,current_logon):
    return request['state']=='pending' and request['armed_logon'] != current_logon

def check(path):
    with service.exclusive(path.with_suffix('.lock')):
        request = json.loads(path.read_text(encoding='utf-8'))
        if not eligible(request,logon_id()):
            return {'state':'deferred' if request['state']=='pending' else request['state'],
                    'reason':'Verification requires a new normal Windows logon; no job submitted.'}
        result = {'state':'running','new_logon':True,'started':time.time()}
        result_path = path.with_name('next-signin-result.json')
        save(result_path,result)
        try:
            deadline = time.monotonic()+180
            while time.monotonic()<deadline:
                status = dispatch('status')
                worker = status['worker']
                if (worker['state']=='running' and worker['heartbeat']>=result['started']-90
                        and worker['heartbeat']>request['armed']): break
                time.sleep(1)
            else: raise RuntimeError('Sign-in dispatcher did not produce a fresh heartbeat')
            result['worker'] = worker
            result['job'] = dispatch('selftest')['job']
            save(result_path,result)
            deadline = time.monotonic()+600
            while time.monotonic()<deadline:
                job = dispatch('status','--job',result['job'])['jobs'][0]
                if job['state'] in ('passed','failed','interrupted','cancelled'): break
                time.sleep(1)
            else: raise RuntimeError('Sign-in Selftest did not complete within ten minutes')
            result.update(state=job['state'],job_directory=job['directory'],detail=job['detail'])
            if job['state']=='passed':
                result['frame'] = json.loads((Path(job['directory'])/'frame.png.json').read_text())
        except Exception as error:
            result.update(state='failed',error=f'{type(error).__name__}: {error}')
        result['finished'] = time.time()
        save(result_path,result)
        request['state'] = result['state']
        save(path,request)
        return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--arm',action='store_true')
    group.add_argument('--check',action='store_true')
    parser.add_argument('--request',type=Path,default=service.default_state()/'next-signin-request.json')
    args = parser.parse_args()
    args.request.parent.mkdir(parents=True,exist_ok=True)
    if args.arm:
        save(args.request,{'state':'pending','armed':time.time(),'armed_logon':logon_id()})
        result = {'state':'pending','request':str(args.request),'requires':'next distinct Windows logon'}
    else: result = check(args.request)
    if sys.stdout: print(json.dumps(result,indent=2))

if __name__=='__main__': main()
