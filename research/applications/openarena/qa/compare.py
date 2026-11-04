"""Measure the recorded full framebuffer across exact game time/camera matches."""
import argparse
import hashlib
import json
import platform
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def load_run(folder):
    manifest = [json.loads(s) for s in (folder/'frames.jsonl').read_text().splitlines()]
    if not manifest or int((folder/'capture.done').read_text()) != len(manifest):
        raise ValueError(f'Capture incomplete: {folder}')
    for i,m in enumerate(manifest):
        if m['frame'] != i or m['file'] != f'{i:04d}.rgba' or not (0 < m['width'] <= 4096 and 0 < m['height'] <= 4096):
            raise ValueError(f'Malformed frame record {folder} {i}')
        if i and (m['server_ms'] <= manifest[i-1]['server_ms'] or m['world_frame'] != manifest[i-1]['world_frame']+1):
            raise ValueError('Capture must contain strictly increasing, consecutive rendered world frames.')
    return manifest


def get_frame(folder, m):
    return np.fromfile(folder/m['file'],dtype=np.uint8).reshape((m['height'],m['width'],4))


def window_stats(folder):
    start,end=[json.loads((folder/f).read_text()) for f in ['before_stats.json','final_stats.json']]
    if (start['mode'],start['perturbation']) != (end['mode'],end['perturbation']):
        raise ValueError('Driver mode changed in capture.')
    out={'mode':end['mode'], 'perturbation':end['perturbation'],
         'grouped_fabric':end.get('grouped_fabric',False), 'workers':end.get('workers',1)}
    for key,value in end.items():
        if type(value) is int and key not in ('workers','submitted_vertex_hash'):
            out[key]=value-start[key]
            if out[key]<0: raise ValueError(f'Non-monotonic counter: {key}')
    out['qmuls_by_tile']=[y-x for x,y in zip(start['qmuls_by_tile'],end['qmuls_by_tile'])]
    return out


def pair_metrics(ref, img):
    a=img[:,:,:3].astype(np.int16)-ref[:,:,:3].astype(np.int16)
    d=np.abs(a)
    return {'changed_pixels':int(np.any(d,axis=2).sum()), 'max_channel_delta':int(d.max()),
            'sum_abs_rgb':int(d.sum()),'sum_squared_rgb':int(np.square(a,dtype=np.int32).sum())}


def summarize(per,total):
    pixels=total*len(per)
    changed=sum(m['changed_pixels'] for m in per)
    return {'different_pixel_samples':changed,'total_pixel_samples':pixels,'exact_pixel_percent':100*(1-changed/pixels),
            'max_rgb_delta':max(m['max_channel_delta'] for m in per),
            'mean_abs_rgb_delta':sum(m['sum_abs_rgb'] for m in per)/(3*pixels),
            'rms_rgb_delta':(sum(m['sum_squared_rgb'] for m in per)/(3*pixels))**.5,
            'per_frame_changed_pixels':[m['changed_pixels'] for m in per]}


def replay_mp4(folder, frames, path):
    # Demo images are timestamped by the stock gamestate clock, 50 ms apart.
    deltas=np.diff([f['server_ms'] for f in frames]).tolist()
    if not deltas or len(set(deltas))!=1:
        raise ValueError('Video output requires a constant game time delta.')
    w,h=frames[0]['width'],frames[0]['height']
    command=['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgba',
             '-video_size',f'{w}x{h}','-framerate',f'1000/{deltas[0]}','-i','-','-an','-vf','scale=iw*2:ih*2:flags=neighbor',
             '-c:v','libx264','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(path)]
    with subprocess.Popen(command,stdin=subprocess.PIPE) as child:
        for f in frames: child.stdin.write((folder/f['file']).read_bytes())
        child.stdin.close()
        if child.wait():raise RuntimeError('ffmpeg failed.')


def compare(baseline, tile, perturb, out, native_repeat=None, host=None, mp4=False):
    folders = {'baseline':baseline,'tile':tile,'perturb':perturb}
    if native_repeat: folders['native_repeat']=native_repeat
    if host: folders['host']=host
    records = {k:load_run(v) for k,v in folders.items()}
    frames=records['baseline']; nf=len(frames)
    def align(fs):
        return [(f['server_ms'],f['camera'],f['width'],f['height']) for f in fs]
    if any(align(v)!=align(frames) for v in records.values()):
        raise ValueError('Game time, camera, extent or count differs between runs.')
    windows={k:window_stats(v) for k,v in folders.items()}
    if any(w['completed_swaps']!=nf for w in windows.values()):
        raise ValueError('Driver statistics do not cover exactly the captured swap interval.')
    if windows['baseline']['mode']!='native' or windows['baseline']['transformed_draws'] or any(windows['baseline']['qmuls_by_tile']):
        raise ValueError('Invalid native reference window.')
    for k in ('tile','perturb'):
        w=windows[k]
        if (w['mode']!='tile' or bool(w['perturbation'])!=(k=='perturb') or
            w['nontrivial_products']<=0 or not all(x>0 for x in w['qmuls_by_tile']) or
            w['transformed_draws']<=0 or w['original_draws']+w['transformed_draws']!=w['draw_elements_calls']):
            raise ValueError(f'Invalid tile-rendering trace in {k}.')
        if w['grouped_fabric'] and (len(w['qmuls_by_tile'])!=144 or
                                    w['group_publications']!=18*w['transformed_draws']):
            raise ValueError(f'Incomplete Fabric180 controller receipts in {k}.')
    if windows['tile']['perturbed_draws'] or windows['perturb']['perturbed_draws']!=windows['perturb']['transformed_draws']:
        raise ValueError('Causal control did not modify exactly its transformed draws.')
    w,h=frames[0]['width'],frames[0]['height']
    pairs={'native_vs_thpu':('baseline','tile'),'thpu_vs_perturbed':('tile','perturb')}
    if native_repeat:pairs['native_repeatability']=('baseline','native_repeat')
    if host:pairs['host_split_vs_thpu']=('host','tile')
    metrics={k:[] for k in pairs}
    hashes={k:[] for k in folders}
    for i in range(nf):
        images={k:get_frame(v,records[k][i]) for k,v in folders.items()}
        for k,im in images.items():hashes[k].append(hashlib.sha256(im.tobytes()).hexdigest())
        for k,(ref,im) in pairs.items(): metrics[k].append(pair_metrics(images[ref],images[im]))
    stats={k:summarize(v,w*h) for k,v in metrics.items()}
    if stats['thpu_vs_perturbed']['mean_abs_rgb_delta']<=stats['native_vs_thpu']['mean_abs_rgb_delta']:
        raise ValueError('The altered tile return did not move measured output beyond ordinary A/B differences.')
    if nf>1 and len(set(hashes['tile']))==1:
        raise ValueError('Gameplay did not advance between observed frames.')
    out.mkdir(parents=True,exist_ok=True)
    report={'scene':'OpenArena 0.8.8 / official demo088-test1','framebuffer':[w,h],'frames_compared':nf,
            'first_game_ms':frames[0]['server_ms'],'last_game_ms':frames[-1]['server_ms'],
            'distinct_thpu_frames':len(set(hashes['tile'])),'matched_game_time_and_camera':True,
            'metric':'All displayed RGB samples; each channel ranges 0..255.',
            'comparisons':stats,'driver_counters_in_capture_window':windows,'frame_hashes_rgba':hashes,
            'scope':'CPU-hosted tile vertex transforms; Mesa llvmpipe handles remaining OpenGL.',
            'platform':platform.platform()}
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    canvas=Image.new('RGB',(3*w,h+28),(25,28,33)); draw=ImageDraw.Draw(canvas)
    mid=nf//2
    for j,(k,label) in enumerate([('baseline','Stock Mesa reference'),('tile','ThPU vertex transform'),('perturb','Altered tile return')]):
        im=Image.fromarray(get_frame(folders[k],records[k][mid]),'RGBA').convert('RGB')
        canvas.paste(im,(j*w,28)); draw.text((j*w+7,7),label,fill='white')
    canvas.save(out/'comparison.png')
    if mp4:replay_mp4(tile,records['tile'],out/'replay.mp4')
    print('Matched game frames:',nf,'|',w,'x',h,'| time',frames[0]['server_ms'],'to',frames[-1]['server_ms'])
    print('Full framebuffer mean |RGB delta| (0..255):',{k:round(v['mean_abs_rgb_delta'],6) for k,v in stats.items()})
    print('ThPU vertex transforms:',windows['tile']['transformed_vertices'],'| tile QMUL completions',windows['tile']['qmuls_by_tile'])
    print('Report:',out/'report.json')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for s in ('baseline','tile','perturb','out'):p.add_argument(s,type=Path)
    p.add_argument('--native-repeat',type=Path); p.add_argument('--host',type=Path); p.add_argument('--mp4',action='store_true')
    compare(**vars(p.parse_args()))
