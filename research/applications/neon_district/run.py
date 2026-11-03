#!/usr/bin/env python3
"""Build, validate, capture, or play the ThPU Neon District checkpoint."""
import argparse
import json
from pathlib import Path
import tempfile
import time
import webbrowser

import numpy as np

from runtime import Game, build_library, load_manifest, _perspective, _view


HERE = Path(__file__).resolve().parent


def percentile(times, value):
    return float(np.percentile(np.asarray(times, np.float64), value))


def verify(game, out, frames=24):
    out.mkdir(parents=True, exist_ok=True)
    matrix = _perspective(np.deg2rad(70), game.width/game.height, .1, 160.0) @ _view(game.camera)
    before = game.tile.counters()
    tile_clip = game.tile.transform(matrix, game.vertices)
    after = game.tile.counters()
    cpu_clip = game.cpu_transform(matrix, game.vertices)
    delta = np.abs(tile_clip.astype(np.float64)-cpu_clip.astype(np.float64))
    game.mode = "cpu"; cpu = game.render(telemetry_overlay=False); cpu.save(out/"cpu.png")
    game.mode = "tile"; tile = game.render(telemetry_overlay=False); tile.save(out/"tile.png")
    perturbed = game.render(perturb=True, telemetry_overlay=False); perturbed.save(out/"perturbed.png")
    cpu_pixels, tile_pixels, changed_pixels = np.asarray(cpu), np.asarray(tile), np.asarray(perturbed)
    pixel_equal = bool(np.array_equal(cpu_pixels, tile_pixels))
    perturb_changed = int(np.count_nonzero(np.any(tile_pixels != changed_pixels, axis=2)))
    start_image = tile_pixels.copy()
    initial = dict(x=game.camera.x, z=game.camera.z, yaw=game.camera.yaw)
    game.apply_input(["w", "e", "space"], .25)
    moved = np.asarray(game.render())
    movement_changed = int(np.count_nonzero(np.any(start_image != moved, axis=2)))
    timings = []
    for _ in range(frames):
        start = time.perf_counter(); game.apply_input(["w", "q"], 1/60); game.render()
        timings.append((time.perf_counter()-start)*1000)
    report = {
        "result": "PASS" if pixel_equal and perturb_changed and movement_changed and all(after["qmuls_by_tile"][i] > before["qmuls_by_tile"][i] for i in range(4)) else "FAIL",
        "package": game.manifest,
        "transform": {"vertices": len(game.vertices), "max_abs_error": float(delta.max()),
                      "mean_abs_error": float(delta.mean()), "pixel_exact": pixel_equal},
        "causal_consumption": {"perturbed_pixels": perturb_changed, "movement_changed_pixels": movement_changed},
        "camera_before": initial, "camera_after": {"x": game.camera.x, "z": game.camera.z, "yaw": game.camera.yaw},
        "tile_counters_before": before, "tile_counters_after": after,
        "frame_time_ms": {"samples": frames, "median": percentile(timings,50),
                          "p95": percentile(timings,95), "p99": percentile(timings,99)},
        "boundary": {"thpu": "world-to-clip vertex transforms",
                     "host": "game state, clipping, triangle rasterization, UI and presentation"}
    }
    (out/"report.json").write_text(json.dumps(report, indent=2)+"\n")
    if report["result"] != "PASS":
        raise RuntimeError("verification failed; inspect " + str(out/"report.json"))
    return report


def capture(game, out, frames=90):
    folder = out/"frames"; folder.mkdir(parents=True, exist_ok=True)
    times=[]
    for i in range(frames):
        keys=["w"]
        if i < frames//2: keys.append("q")
        else: keys.append("e")
        if i in range(frames//3, frames//3+7): keys.append("space")
        game.apply_input(keys, 1/30)
        start=time.perf_counter(); image=game.render(); times.append((time.perf_counter()-start)*1000)
        image.save(folder/f"frame_{i:04d}.png")
    movie=out/"neon_district.mp4"
    import subprocess
    subprocess.run(["ffmpeg","-y","-loglevel","error","-framerate","30","-i",str(folder/"frame_%04d.png"),
                    "-c:v","libx264","-pix_fmt","yuv420p",str(movie)],check=True)
    summary={"frames":frames,"median_ms":percentile(times,50),"p95_ms":percentile(times,95),
             "p99_ms":percentile(times,99),"movie":str(movie),**game.telemetry()}
    (out/"capture.json").write_text(json.dumps(summary,indent=2)+"\n")
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action",choices=("test","capture","play","build"),default="test")
    parser.add_argument("--game",type=Path,default=HERE/"game.json")
    parser.add_argument("--cache",type=Path,default=Path.cwd()/"thpu_neon_cache")
    parser.add_argument("--output",type=Path)
    parser.add_argument("--host",default="127.0.0.1")
    parser.add_argument("--port",type=int,default=8765)
    parser.add_argument("--open-browser",action="store_true")
    parser.add_argument("--frames",type=int,default=24)
    args=parser.parse_args()
    if not 4 <= args.frames <= 600:
        parser.error("--frames must be 4..600")
    cache=args.cache.resolve(); cache.mkdir(parents=True,exist_ok=True)
    library=build_library(cache/"build")
    print("ThPU backend:",library,flush=True)
    if args.action=="build": return
    manifest=load_manifest(args.game)
    game=Game(manifest,library)
    out=args.output.resolve() if args.output else Path(tempfile.mkdtemp(prefix="neon_",dir=cache))
    print("Output directory:",out,flush=True)
    if args.action=="test":
        report=verify(game,out,args.frames)
        print(json.dumps(report,indent=2))
    elif args.action=="capture":
        verify(game,out,min(args.frames,24))
        print(json.dumps(capture(game,out,max(60,args.frames)),indent=2))
    else:
        from server import serve
        if args.open_browser:
            import threading
            threading.Timer(.6,lambda:webbrowser.open(f"http://{args.host}:{args.port}")).start()
        serve(game,args.host,args.port)


if __name__=="__main__":
    main()

