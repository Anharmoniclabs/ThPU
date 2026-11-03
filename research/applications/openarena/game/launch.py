"""Launch the distro's unchanged OpenArena executable and original campaign data."""
import os
from pathlib import Path
import platform

DEMO = 'demo088-test1'


def paths(root='/'):
    root = Path(root).expanduser().resolve()
    if platform.machine() not in ('x86_64', 'amd64'):
        raise RuntimeError('This OpenArena runner supports x86-64 Linux.')
    engine = root/'usr/lib/ioquake3/ioquake3'
    renderer = engine.parent/'renderer_opengl1_x86_64.so'
    game = root/'usr/lib/openarena'
    archive = game/'baseoa/pak6-patch088.pk3'
    for entry in (engine, renderer, archive):
        if not entry.is_file():
            raise FileNotFoundError(f'Missing stock game component {entry}. Install openarena and ioquake3.')
    return dict(root=root, engine=engine, renderer=renderer, game=game, demo_archive=archive)


def environment(p, interactive=False):
    env = os.environ.copy()
    env['LIBGL_ALWAYS_SOFTWARE'] = '1'
    env['GALLIUM_DRIVER'] = 'llvmpipe'
    env['SDL_AUDIODRIVER'] = 'dummy'
    if not interactive:
        env['SDL_VIDEODRIVER'] = 'offscreen'
    if p['root'] != Path('/'):
        libs = p['root']/'usr/lib/x86_64-linux-gnu'
        env['LD_LIBRARY_PATH'] = str(libs) + (':' + env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else '')
    return env


def command(p, home, interactive=False):
    home = Path(home).resolve()
    home.mkdir(parents=True, exist_ok=True)
    # The first four game switches mirror Ubuntu's /usr/games/openarena launcher.
    cvars = dict(com_basegame='baseoa', fs_basepath=p['game'], com_legacyprotocol=71,
                 com_protocol=71, fs_homepath=home, cl_renderer='opengl1', r_primitives=2,
                 r_ext_compiled_vertex_array=0, r_smp=0, r_swapInterval=0,
                 r_mode=-1, r_customwidth=320, r_customheight=240, r_fullscreen=0,
                 r_allowSoftwareGL=1, cl_motd=0, cl_allowDownload=0, sv_public=0, net_enabled=0,
                 s_initsound=0, cg_drawFPS=0, cg_lagometer=0, cg_drawTimer=0,
                 cg_drawSnapshot=0, ttycon=0, com_maxfps=60 if interactive else 0)
    args = [str(p['engine'])]
    for key, value in cvars.items():
        args.extend(['+set', key, str(value)])
    if interactive:
        args.extend(['+set','bot_minplayers','2','+map','oa_dm1'])
    else:
        args.extend(['+set','timedemo','1','+set','nextdemo','quit','+demo',DEMO])
    return args
