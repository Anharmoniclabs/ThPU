"""Hold a local process lock until exit; Windows and Linux use their native file locks."""
import os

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
