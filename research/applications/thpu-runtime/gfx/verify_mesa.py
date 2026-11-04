"""Independent Linux software OpenGL oracle (test dependency only)."""
import ctypes as C
import os

import numpy as np


def independent_draw(v,triangles,colors,light,width,height,*,uv=None,textures=None,texture_indices=None):
    os.environ["EGL_PLATFORM"]="surfaceless"
    os.environ["LIBGL_ALWAYS_SOFTWARE"]="1"
    egl=C.CDLL("libEGL.so.1")
    gl=C.CDLL("libGL.so.1")
    h=C.c_void_p; i=C.c_int; u=C.c_uint; f=C.c_float; ip=C.POINTER(i)
    def api(lib,name,returns,*args):
        fn=getattr(lib,name); fn.restype=returns; fn.argtypes=args
        return fn
    def ia(*values): return (i*len(values))(*values)
    d=api(egl,"eglGetDisplay",h,h)(None)
    init=api(egl,"eglInitialize",u,h,ip,ip)
    bind=api(egl,"eglBindAPI",u,u)
    choose=api(egl,"eglChooseConfig",u,h,ip,C.POINTER(h),i,ip)
    pbuffer=api(egl,"eglCreatePbufferSurface",h,h,h,ip)
    context=api(egl,"eglCreateContext",h,h,h,h,ip)
    current=api(egl,"eglMakeCurrent",u,h,h,h,h)
    terminate=api(egl,"eglTerminate",u,h)
    surf_free=api(egl,"eglDestroySurface",u,h,h)
    ctx_free=api(egl,"eglDestroyContext",u,h,h)
    assert d and init(d,None,None)
    surf=ctx=None
    try:
        cfg=h(); count=i()
        attrs=ia(0x3033,1,0x3040,8,0x3024,8,0x3023,8,0x3022,8,0x3021,8,0x3025,24,0x3038)
        assert bind(0x30a2) and choose(d,attrs,C.byref(cfg),1,C.byref(count)) and count.value
        surf=pbuffer(d,cfg,ia(0x3057,width,0x3056,height,0x3038))
        ctx=context(d,cfg,None,ia(0x3038))
        assert surf and ctx and current(d,surf,surf,ctx)
        get_string=api(gl,"glGetString",C.c_char_p,u)
        metadata={"renderer":get_string(0x1f01).decode(),"version":get_string(0x1f02).decode()}
        assert "llvmpipe" in metadata["renderer"].lower()
        api(gl,"glViewport",None,i,i,i,i)(0,0,width,height)
        enable=api(gl,"glEnable",None,u)
        disable=api(gl,"glDisable",None,u)
        enable(0x0b71)  # depth test, default LESS
        disable(0x0bd0)  # dither
        api(gl,"glClearColor",None,f,f,f,f)(20/255,24/255,31/255,1)
        api(gl,"glClear",None,u)(0x4000|0x0100)
        vertex=api(gl,"glVertex4f",None,f,f,f,f)
        color=api(gl,"glColor3f",None,f,f,f)
        begin=api(gl,"glBegin",None,u)
        end=api(gl,"glEnd",None)
        texcoord=api(gl,"glTexCoord2f",None,f,f)
        bind_texture=api(gl,"glBindTexture",None,u,u)
        if textures is not None:
            texture_ids=(u*len(textures))()
            api(gl,"glGenTextures",None,i,C.POINTER(u))(len(textures),texture_ids)
            upload=api(gl,"glTexImage2D",None,u,i,i,i,i,i,u,u,h)
            param=api(gl,"glTexParameteri",None,u,u,i)
            for gl_id,img in zip(texture_ids,textures):
                bind_texture(0x0de1,gl_id)
                param(0x0de1,0x2801,0x2600)  # min and mag NEAREST
                param(0x0de1,0x2800,0x2600)
                src=np.ascontiguousarray(img[::-1,:,:3],dtype=np.float32)
                upload(0x0de1,0,0x8051,src.shape[1],src.shape[0],0,0x1907,0x1406,src.ctypes.data)
        for face,(tri,rgb,gain) in enumerate(zip(triangles,colors,light)):
            tex = -1 if texture_indices is None else texture_indices[face]
            if tex >= 0:
                enable(0x0de1)
                bind_texture(0x0de1,texture_ids[tex])
            else:
                disable(0x0de1)
            color(*(rgb*gain))
            begin(4)
            for corner,index in enumerate(tri):
                if tex >= 0: texcoord(*uv[face,corner])
                vertex(*v[index])
            end()
        data=np.empty((height,width,4),dtype=np.uint8)
        api(gl,"glReadPixels",None,i,i,i,i,u,u,h)(0,0,width,height,0x1908,0x1401,data.ctypes.data)
        assert api(gl,"glGetError",u)()==0
        return data[::-1].copy(),metadata
    finally:
        current(d,None,None,None)
        if ctx: ctx_free(d,ctx)
        if surf: surf_free(d,surf)
        terminate(d)
