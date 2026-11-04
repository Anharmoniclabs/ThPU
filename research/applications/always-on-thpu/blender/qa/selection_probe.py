"""Probe the display texture path in an isolated managed Blender window."""
import ctypes as C
import json
import os
from pathlib import Path
import time
import traceback
import bpy
import gpu
import thpu_session

out=Path(os.environ['THPU_SELECTION_OUT'])
report={'pid':os.getpid(),'phase':'waiting_for_draw','blender':bpy.app.version_string,
        'build_hash':bpy.app.build_hash.decode(),'textures':[]}
out.parent.mkdir(parents=True,exist_ok=True)
def save(): out.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
save()
completed=False
started=time.monotonic()

def gl_context():
    gl=C.WinDLL('opengl32.dll')
    gl.wglGetCurrentContext.restype=C.c_void_p
    gl.glGetString.argtypes=[C.c_uint]
    gl.glGetString.restype=C.c_char_p
    version=gl.glGetString(0x1F02)
    return {'has_context':bool(gl.wglGetCurrentContext()),'version':version.decode() if version else None}

def draw_probe():
    global completed
    if completed: return
    completed=True
    try:
        report['draw_context']=gl_context()
        report['renderer']=gpu.platform.renderer_get()
        report['version']=gpu.platform.version_get()
        report['vendor']=gpu.platform.vendor_get()
        report['limits']={}
        for name in dir(gpu.capabilities):
            if name.startswith('max_texture'):
                report['limits'][name]=getattr(gpu.capabilities,name)()
        gl=C.WinDLL('opengl32.dll')
        gl.glGetIntegerv.argtypes=[C.c_uint,C.POINTER(C.c_int)]
        limit=C.c_int()
        gl.glGetIntegerv(0x8073,C.byref(limit))
        report['gl_max_3d_texture_size']=limit.value
        for dimensions in ((1,1),(1,1,1),(2,2,2)):
            item={'dimensions':dimensions,'format':'RGBA32F'}
            try:
                texture=gpu.types.GPUTexture(dimensions,format='RGBA32F')
                item['result']='created'
                del texture
            except Exception as error: item.update(result='failed',error=str(error))
            report['textures'].append(item)
        report['phase']='textures_probed'
    except Exception: report.update(phase='error',error=traceback.format_exc())
    save()

handler=bpy.types.SpaceView3D.draw_handler_add(draw_probe,(),'WINDOW','POST_PIXEL')

def tick():
    report['timer_seen']=True
    save()
    if time.monotonic()-started>90:
        report.update(phase='error',error='No draw within 90 seconds')
        save()
        bpy.ops.wm.quit_blender()
        return None
    if not completed:
        for w in bpy.context.window_manager.windows:
            for a in w.screen.areas:
                if a.type=='VIEW_3D': a.tag_redraw()
        return .5
    bpy.types.SpaceView3D.draw_handler_remove(handler,'WINDOW')
    report['native_frame']=thpu_session.status()
    if os.environ.get('THPU_SELECTION_TEST')=='1':
        report['phase']='before_selection'
        report['selection_context']=gl_context()
        save()
        for window in bpy.context.window_manager.windows:
            for area in window.screen.areas:
                if area.type=='VIEW_3D':
                    region=next(r for r in area.regions if r.type=='WINDOW')
                    with bpy.context.temp_override(window=window,area=area,region=region):
                        result=bpy.ops.view3d.select(location=(region.width//2,region.height//2))
                    report['selection_result']=list(result)
                    report['phase']='selection_completed'
                    save()
                    bpy.ops.wm.quit_blender()
                    return None
    save()
    bpy.ops.wm.quit_blender()
    return None

bpy.app.timers.register(tick,first_interval=2,persistent=True)
