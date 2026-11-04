"""Hold a local process lock until exit; Windows and Linux use their native file locks."""
import os
import json
import time

def atomic_replace(source,target):
    deadline=time.monotonic()+10
    while True:
        try:
            source.replace(target)
            return
        except PermissionError:
            if time.monotonic()>=deadline: raise
            time.sleep(.1)

def atomic_json(path,value):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8',newline='\n')
    atomic_replace(temp,path)

def acquire(path):
    handle=path.open('a+b')
    handle.seek(0,2)
    if handle.tell()==0: handle.write(b'0'); handle.flush()
    handle.seek(0)
    try:
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except OSError:
        handle.close()
        raise RuntimeError('Another process owns '+str(path)) from None
    return handle
