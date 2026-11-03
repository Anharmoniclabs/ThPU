"""Run identical MAP01 inputs through native and ThPU render math and frame shading."""
import hashlib, json, os, statistics, sys, time
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"ui"))
from play import Game, FORWARD, BACK, LEFT, RIGHT, FIRE, USE, STRAFE_LEFT, STRAFE_RIGHT

def keymask(i):
    if i < 8: return 0
    if i < 59: return FORWARD
    if i < 74: return LEFT | FORWARD
    if i < 110: return FIRE | FORWARD
    if i < 119: return RIGHT
    if i < 159: return FORWARD | FIRE
    if i < 188: return STRAFE_RIGHT | FIRE
    return BACK | LEFT

def replay(lib,wad,out,ticks=210):
    out.mkdir(exist_ok=True,parents=True)
    reference = []
    get_hash = lambda f: hashlib.sha256(f.rgba).hexdigest()
    report = dict(map='Freedoom Phase 2 MAP01', ticks=ticks, resolution=[320,200],
                  measured='One synchronous native-worker frame request per game tick, excluding startup, capture and hashing. No browser transport.')
    for mode,label in ((2,'cpu_reference'),(1,'thpu')):
        latencies = []
        states = []
        raw = (out/"tile.rgba").open('wb') if mode==1 else None
        try:
            with Game(lib,wad,mode) as game:
                warm = game.step(0)
                for i in range(ticks):
                    t0 = time.perf_counter_ns()
                    f = game.step(keymask(i),1)
                    latencies.append((time.perf_counter_ns()-t0)/1e6)
                    assert f.ingame and f.map==1 and f.frames==warm.frames+i+1
                    record=(get_hash(f),f.player_x,f.player_y,f.angle,f.ammo)
                    if mode==2: reference.append(record)
                    elif reference[i] != record: raise ValueError(f"Frame or game-state mismatch at tick {i}")
                    if raw: raw.write(f.rgba)
                    states.append(record)
                if mode==1:
                    assert f.shade_instructions-warm.shade_instructions==ticks*320*200
                    assert f.geometry_calls>warm.geometry_calls and f.geometry_edges>warm.geometry_edges
                assert len(set((r[1],r[2]) for r in states))>1 and f.ammo<warm.ammo
                report[label]=dict(median_tick_ms=statistics.median(latencies),total_tick_ms=sum(latencies),
                      distinct_frames=len(set(r[0] for r in states)),ammo=[warm.ammo,f.ammo],
                      player_end=[f.player_x,f.player_y],geometry_products=f.geometry_calls-warm.geometry_calls,
                      qmuls=f.geometry_edges-warm.geometry_edges,stencils=f.shade_instructions-warm.shade_instructions)
        finally:
            if raw: raw.close()
    report['matched_frames']=len(reference)
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    return report

if __name__=='__main__':
    print(json.dumps(replay(Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3])),indent=2))
