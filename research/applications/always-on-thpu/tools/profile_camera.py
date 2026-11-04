"""Profile a real ThPU camera render in a separate, disposable Blender process."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
from time import perf_counter_ns
from unittest.mock import patch


def arguments(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runtime', type=Path, required=True, help='Extracted ThPU-Runtime directory')
    p.add_argument('--blender', help='Blender 5.2 executable')
    p.add_argument('--scene', type=Path, help='Existing .blend with a camera; default: packaged lab scene')
    p.add_argument('--out', type=Path, required=True, help='New JSON report')
    p.add_argument('--frames', type=int, nargs='+', help='Timeline frame numbers; default: saved frame')
    p.add_argument('--repeats', type=int, default=3, help='Measured renders per frame after one warmup')
    args = p.parse_args(argv)
    args.runtime = args.runtime.resolve()
    args.scene = (args.scene or args.runtime / 'blender/demo/thpu-lab-demo.blend').resolve()
    args.out = args.out.resolve()
    if not 1 <= args.repeats <= 100:
        p.error('--repeats must be between 1 and 100')
    if not args.scene.is_file() or args.scene.suffix.lower() != '.blend':
        p.error('--scene must be an existing .blend file')
    if args.out.exists() or args.out.suffix.lower() != '.json':
        p.error('--out must be a fresh .json path')
    if not (args.runtime / 'thpu.py').is_file():
        p.error('Missing thpu.py in --runtime; supply the extracted runtime directory')
    return args


def launch(args):
    launch_start = perf_counter_ns()
    sys.path.insert(0, str(args.runtime))
    import thpu
    exe = thpu.find_blender(args.blender or os.getenv('BLENDER_BIN'))
    with tempfile.TemporaryDirectory(prefix='ThPU-camera-profile-') as temp:
        root = Path(temp)
        config = root / 'profile' / 'config'
        config.mkdir(parents=True)
        env = dict(os.environ, BLENDER_USER_CONFIG=str(config), BLENDER_USER_RESOURCES=str(config.parent),
                   THPU_FRAME_HASH='1', PYTHONDONTWRITEBYTECODE='1')
        if os.name == 'nt':
            exe = thpu.staged_blender(exe, root / 'Blender', args.runtime / 'display/mesa/opengl32.dll')
            env.update(LIBGL_ALWAYS_SOFTWARE='1', GALLIUM_DRIVER='llvmpipe')
            for key in ('MESA_GL_VERSION_OVERRIDE', 'MESA_GLSL_VERSION_OVERRIDE'):
                env.pop(key, None)
        cmd = [str(exe), '--background', '--factory-startup', '--disable-autoexec', str(args.scene),
               '--python-exit-code', '11', '--python', str(Path(__file__).resolve()), '--',
               'thpu-camera-profile', '--runtime', str(args.runtime), '--scene', str(args.scene),
               '--out', str(args.out), '--repeats', str(args.repeats)]
        if args.frames:
            cmd.extend(['--frames', *map(str, args.frames)])
        child_start = perf_counter_ns()
        subprocess.run(cmd, check=True, env=env)
        child_finished = perf_counter_ns()
        report = json.loads(args.out.read_text(encoding='utf-8'))
        report['launcher_ms'] = {
            'staging_and_setup': (child_start-launch_start)/1e6,
            'child_startup_renders_and_shutdown': (child_finished-child_start)/1e6,
            'total_before_cleanup': (child_finished-launch_start)/1e6,
        }
        args.out.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')


def profile(args):
    import bpy
    sys.path.insert(0, str(args.runtime / 'blender'))
    import thpu_engine as engine
    api = engine.backend()
    scene = bpy.context.scene
    if not scene.camera:
        raise ValueError('The selected scene needs a camera')
    if scene.render.use_multiview:
        raise ValueError('This profile expects a single camera view; use a single-view scene')
    scene.render.use_compositing = False
    scene.render.use_sequencer = False
    samples = []
    with ExitStack() as hooks:
        totals = {}

        def observe(module, name, key=None):
            original = getattr(module, name)
            label = key or name

            def measured(*a, **kw):
                t0 = perf_counter_ns()
                try:
                    return original(*a, **kw)
                finally:
                    totals[label] = totals.get(label, 0) + perf_counter_ns() - t0

            # Blender checks the callback's positional argument count on registration.
            def camera_render(self, depsgraph):
                return measured(self, depsgraph)

            hooks.enter_context(patch.object(module, name, camera_render if key == 'callback' else measured))

        observe(engine, 'scene_arrays')
        observe(api, 'project')
        observe(api, 'render')
        observe(engine.ThPURenderEngine, 'render', 'callback')
        engine.register()
        scene.render.engine = engine.ENGINE_ID
        scene.thpu_perturb_tile = -1
        for frame in args.frames or [scene.frame_current]:
            scene.frame_set(frame)
            for i in range(1 + args.repeats):
                totals.clear()
                engine.LAST_FRAME.clear()
                start = perf_counter_ns()
                bpy.ops.render.render(write_still=False)
                elapsed = perf_counter_ns() - start
                receipt = engine.LAST_FRAME
                if receipt.get('kind') != 'final' or receipt['native']['mode'] != 'four_tile_isa':
                    raise RuntimeError('Missing native four-tile camera receipt')
                projection = totals.get('project', 0)
                accounted = {'scene_gather': totals['scene_arrays'] - projection,
                             'vertex_project': projection, 'raster_api': totals['render'],
                             'engine_other': totals['callback'] - totals['scene_arrays'] - totals['render'],
                             'blender_other': elapsed - totals['callback']}
                if min(accounted.values()) < 0:
                    raise RuntimeError('Overlapping measurements; expected a single camera view')
                samples.append({'frame': frame, 'warmup': i == 0, 'width': receipt['width'],
                                'height': receipt['height'], 'triangles': receipt['triangles'],
                                'ms': {k: v / 1e6 for k, v in dict(accounted, total=elapsed).items()},
                                'rgba_sha256': receipt['rgba_sha256'], 'surfaces': receipt['surfaces'],
                                'projection': receipt['projection'], 'raster': receipt['native']})
    measured = [s['ms'] for s in samples if not s['warmup']]
    report = {'blender': bpy.app.version_string, 'platform': sys.platform, 'scene_file': args.scene.name,
              'engine': engine.ENGINE_ID, 'samples': samples,
              'median_ms': {k: statistics.median(s[k] for s in measured) for k in measured[0]}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write('\n')
    print('ThPU camera profile:', args.out, flush=True)


if __name__ == '__main__':
    if '--' in sys.argv and sys.argv[sys.argv.index('--') + 1:][:1] == ['thpu-camera-profile']:
        profile(arguments(sys.argv[sys.argv.index('--') + 2:]))
    else:
        launch(arguments(sys.argv[1:]))
