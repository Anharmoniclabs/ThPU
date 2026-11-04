"""Opt-in managed-window review: two real project loads and viewport orbits.

Set THPU_VIEWPORT_QA to this file and THPU_REVIEW_OUT to an evidence directory
when starting a worker. Leaves the second project open for the user.
"""
import copy
import hashlib
import json
import os
from pathlib import Path
import struct
import time
import traceback
import zlib
import bpy
import thpu_session

out = Path(os.environ['THPU_REVIEW_OUT'])
engine = thpu_session._engine
original_draw = engine.draw_scene
latest = {}
report = {'pid':os.getpid(), 'frames':[], 'started':time.time()}
stage = 0
started = time.monotonic()
wait_sequence = None

def png(path, pixels):
    def chunk(kind, data):
        return struct.pack('>I',len(data))+kind+data+struct.pack('>I',zlib.crc32(kind+data)&0xffffffff)
    h,w,_ = pixels.shape
    rows = b''.join(b'\0'+row.tobytes() for row in pixels)
    path.write_bytes(b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',w,h,8,6,0,0,0))+
                     chunk(b'IDAT',zlib.compress(rows))+chunk(b'IEND',b''))

def capture(*args, **kwargs):
    pixels = original_draw(*args, **kwargs)
    if engine.LAST_FRAME.get('kind') == 'viewport':
        latest.update(pixels=pixels.copy(), receipt=copy.deepcopy(thpu_session.status()))
    return pixels

engine.draw_scene = capture

def close_when_requested():
    # This opt-in review process is the only process that consumes this signal.
    signal = out/'close-reviewed-viewport.request'
    if signal.exists():
        signal.unlink()
        bpy.ops.wm.quit_blender()
        return None
    return 2.0

def orbit():
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == 'VIEW_3D':
                area.spaces.active.region_3d.view_perspective = 'PERSP'
                region = next(r for r in area.regions if r.type == 'WINDOW')
                with bpy.context.temp_override(window=window, area=area, region=region):
                    bpy.ops.view3d.view_orbit(type='ORBITRIGHT', angle=.35)
                area.tag_redraw()
                return
    raise RuntimeError('No managed VIEW_3D region')

def tick():
    global stage, wait_sequence
    try:
        if time.monotonic()-started > 180:
            raise TimeoutError('No fresh native viewport after orbit or project load')
        status = thpu_session.status()
        frame = status['last_native_frame']
        if not frame or frame['kind'] != 'viewport' or 'pixels' not in latest:
            return .5
        if latest['receipt']['file_generation'] != status['file_generation']:
            return .5
        if wait_sequence == (status['file_generation'],frame['sequence']):
            return .5
        labels = ['lab-before-orbit','lab-after-orbit','second-before-orbit','second-after-orbit']
        label = labels[stage]
        pixels = latest['pixels']
        assert hashlib.sha256(pixels.tobytes()).hexdigest() == frame['rgba_sha256']
        assert all(tile['completed']>0 for tile in frame['native']['tiles'])
        if stage in (1,3):
            if frame['rgba_sha256'] == report['frames'][-1]['last_native_frame']['rgba_sha256']:
                return .5
        png(out/(label+'.png'),pixels)
        (out/(label+'.json')).write_text(json.dumps(status,indent=2)+'\n',encoding='utf-8')
        report['frames'].append(copy.deepcopy(status))
        wait_sequence = (status['file_generation'],frame['sequence'])
        stage += 1
        if stage == 2:
            bpy.ops.wm.open_mainfile(filepath=str(out/'second-mesh.blend'))
        elif stage == 4:
            assert report['frames'][2]['file_generation'] > report['frames'][1]['file_generation']
            assert len({f['pid'] for f in report['frames']}) == 1
            report['result'] = 'PASS'
        else:
            orbit()
    except Exception:
        report.update(result='ERROR',error=traceback.format_exc())
    if 'result' in report:
        engine.draw_scene = original_draw
        (out/'viewport-review.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
        bpy.app.timers.register(close_when_requested,first_interval=2,persistent=True)
        return None
    return 1.0

bpy.context.preferences.view.show_splash = False
for window in bpy.context.window_manager.windows:
    for area in window.screen.areas:
        if area.type == 'VIEW_3D': area.tag_redraw()
bpy.app.timers.register(tick, first_interval=2, persistent=True)
