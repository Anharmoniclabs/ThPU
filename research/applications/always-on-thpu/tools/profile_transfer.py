"""Measure actual Blender camera conversion/handoff and validate returned pixels.

Uses profile_camera's disposable, privately staged Blender launcher. Set
THPU_TRANSFER_MODE=sequence or bulk. Output includes warm timings, process peak
working set, native/reference and perturbation controls, and final PNGs.
"""
import ctypes as C
from ctypes import wintypes as W
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
from time import perf_counter_ns
sys.path.insert(0,str(Path(__file__).resolve().parent))
import profile_camera as launcher

def peak_memory():
    class Counters(C.Structure):
        _fields_ = [('cb',W.DWORD),('faults',W.DWORD)]+[(n,C.c_size_t) for n in
            ('peak_ws','ws','peak_paged','paged','peak_nonpaged','nonpaged','pagefile','peak_pagefile')]
    counters = Counters()
    counters.cb = C.sizeof(counters)
    kernel = C.WinDLL('kernel32')
    kernel.GetCurrentProcess.restype = W.HANDLE
    psapi = C.WinDLL('psapi')
    psapi.GetProcessMemoryInfo.argtypes = [W.HANDLE,C.POINTER(Counters),W.DWORD]
    if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(),C.byref(counters),counters.cb):
        raise C.WinError()
    return counters.peak_ws

def profile(args):
    import bpy
    import numpy as np
    sys.path.insert(0,str(args.runtime/'blender'))
    import thpu_engine as engine
    api = engine.backend()
    mode = os.environ.get('THPU_TRANSFER_MODE','sequence')
    assert mode in ('sequence','bulk')
    times = {}
    captured = {}
    validating = False
    reference = False

    def measure(key,call,*a,**kw):
        start = perf_counter_ns()
        try: return call(*a,**kw)
        finally: times[key] = times.get(key,0)+perf_counter_ns()-start

    gather,project,raster = engine.scene_arrays,api.project,api.render
    engine.scene_arrays = lambda *a,**kw: measure('gather_inclusive',gather,*a,**kw)
    api.project = lambda *a,**kw: measure('projection',project,*a,**kw)
    def render_api(*a,**kw):
        result = measure('raster',raster,*a,**dict(kw,reference=reference))
        if validating: captured['native'] = result[0].copy()
        return result
    api.render = render_api

    def render(self,depsgraph):
        started = perf_counter_ns()
        scene = depsgraph.scene_eval
        settings = scene.render
        w = max(1,settings.resolution_x*settings.resolution_percentage//100)
        h = max(1,settings.resolution_y*settings.resolution_percentage//100)
        camera = self.camera_override or scene.camera
        cam = camera.evaluated_get(depsgraph)
        matrix = cam.calc_matrix_camera(depsgraph,x=w,y=h,scale_x=settings.pixel_aspect_x,scale_y=settings.pixel_aspect_y)
        rgba = engine.draw_scene(depsgraph,matrix@cam.matrix_world.normalized().inverted(),w,h,'final')
        result = measure('begin_result',self.begin_result,0,0,w,h)
        try:
            start = perf_counter_ns()
            linear = rgba[::-1].astype(np.float32)/255.0
            times['conversion'] = perf_counter_ns()-start
            render_pass = result.layers[0].passes['Combined']
            start = perf_counter_ns()
            if mode == 'bulk':
                render_pass.rect.foreach_set(linear.ravel())
            else:
                render_pass.rect = linear.reshape(-1,4)
            times['combined_transfer'] = perf_counter_ns()-start
            if validating:
                received = np.empty(linear.size,dtype=np.float32)
                render_pass.rect.foreach_get(received)
                assert np.array_equal(received,linear.ravel()), 'Combined pass differs from native pixels'
                captured['combined_sha256'] = hashlib.sha256(received.tobytes()).hexdigest()
        except Exception:
            self.end_result(result,cancel=True)
            raise
        measure('end_result',self.end_result,result)
        times['callback'] = perf_counter_ns()-started

    engine.ThPURenderEngine.render = render
    engine.register()
    scene = bpy.context.scene
    scene.render.engine = engine.ENGINE_ID
    scene.render.use_compositing = False
    scene.render.use_sequencer = False
    scene.thpu_perturb_tile = -1
    samples = []
    args.out.parent.mkdir(parents=True,exist_ok=True)
    for frame in args.frames or [scene.frame_current]:
        scene.frame_set(frame)
        for i in range(args.repeats+1):
            times.clear()
            start = perf_counter_ns()
            bpy.ops.render.render(write_still=False)
            total = perf_counter_ns()-start
            row = dict(times)
            row['gather'] = row.pop('gather_inclusive')-row['projection']
            row['blender_other'] = total-row['callback']
            row['total'] = total
            samples.append({'warmup':i==0,'frame':frame,'ms':{k:v/1e6 for k,v in row.items()},
                            'rgba_sha256':engine.LAST_FRAME['rgba_sha256']})
    memory = peak_memory()
    validating = True
    controls = {}
    for label,host,tile in [('normal',False,-1),('host-reference',True,-1),('perturb-tile-0',False,0)]:
        reference = host
        scene.thpu_perturb_tile = tile
        bpy.ops.render.render(write_still=False)
        image = bpy.data.images['Render Result']
        image.save_render(str(args.out.with_name(args.out.stem+'-'+label+'.png')),scene=scene)
        controls[label] = {'rgba':captured['native'].copy(),
                           'combined_sha256':captured['combined_sha256'],
                           'receipt':json.loads(json.dumps(engine.LAST_FRAME))}
    normal = controls['normal']['rgba']
    comparison = {'host_reference_differing_pixels':int(np.count_nonzero(np.any(normal!=controls['host-reference']['rgba'],axis=2))),
                  'perturb_tile_0_changed_pixels':int(np.count_nonzero(np.any(normal!=controls['perturb-tile-0']['rgba'],axis=2)))}
    assert comparison['host_reference_differing_pixels'] == 0
    assert comparison['perturb_tile_0_changed_pixels'] > 0
    for value in controls.values(): del value['rgba']
    measured = [s['ms'] for s in samples if not s['warmup']]
    report = {'mode':mode,'runtime_folder':args.runtime.parent.name,'blender':bpy.app.version_string,
        'build_hash':bpy.app.build_hash.decode(),'scene_file':args.scene.name,'resolution':[normal.shape[1],normal.shape[0]],
        'camera':scene.camera.name,'camera_matrix':[list(row) for row in scene.camera.matrix_world],
        'view_transform':scene.view_settings.view_transform,'samples':samples,
        'median_ms':{k:statistics.median(s[k] for s in measured) for k in measured[0]},
        'peak_working_set_before_controls_bytes':memory,'controls':controls,'comparison':comparison,
        'timing_scope':'bpy.ops.render.render; staging/startup and PNG saving excluded; one warmup; controls separate'}
    args.out.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('Transfer profile:',args.out,flush=True)

if __name__ == '__main__':
    if '--' in sys.argv and sys.argv[sys.argv.index('--')+1:][:1] == ['thpu-camera-profile']:
        profile(launcher.arguments(sys.argv[sys.argv.index('--')+2:]))
    else:
        # Reuse launch while making the child execute this instrumented profiler.
        launcher.__file__ = __file__
        launcher.launch(launcher.arguments(sys.argv[1:]))
