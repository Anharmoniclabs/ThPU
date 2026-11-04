"""Archive a selected public test clip and inspect its actual decoded frames."""
import argparse,hashlib,json,shutil,subprocess
from pathlib import Path
def sha(data):return hashlib.sha256(data).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--state',type=Path,required=True);p.add_argument('--job',required=True);p.add_argument('--browser',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    job=json.loads((a.state/(a.job+'.json')).read_text(encoding='utf-8'));assert job['state']=='completed'
    folder=a.state/a.job;native=json.loads((folder/'native-result.json').read_text(encoding='utf-8'));a.out.mkdir(parents=True,exist_ok=True)
    for name in ('video.mp4','poster.png','frames.rgb','native-result.json','tiles.jsonl'):
        shutil.copyfile(folder/name,a.out/name)
    for name in ('browser-test.json','process-observer.json','compute-exclusion.json','completed.png','mobile.png'):
        shutil.copyfile(a.browser/name,a.out/name)
    (a.out/'job.json').write_text(json.dumps(job,indent=2)+'\n',encoding='utf-8')
    raw=(folder/'frames.rgb').read_bytes();stride=job['width']*job['height']*3
    assert len(raw)==stride*native['frames']
    frame_hashes=[sha(raw[i:i+stride]) for i in range(0,len(raw),stride)]
    changed=[sum(x!=y for x,y in zip(raw[i-stride:i],raw[i:i+stride])) for i in range(stride,len(raw),stride)]
    probe=subprocess.check_output(['ffprobe','-v','error','-count_frames','-show_streams','-of','json',str(folder/'video.mp4')])
    streams=json.loads(probe)['streams'];video=next(s for s in streams if s['codec_type']=='video')
    decoded=subprocess.check_output(['ffmpeg','-hide_banner','-loglevel','error','-i',str(folder/'video.mp4'),'-map','0:v:0','-f','rawvideo','-pix_fmt','rgb24','pipe:1'])
    assert len(decoded)==len(raw)
    report={'frame_count':native['frames'],'width':job['width'],'height':job['height'],'raw_rgb_sha256':sha(raw),'frame_sha256':frame_hashes,
            'distinct_rgb_frames':len(set(frame_hashes)),'changed_rgb_channels_between_frames':changed,'decoded_mp4_frames':int(video['nb_read_frames']),
            'decoded_rgb_sha256':sha(decoded),'streams':streams,'request_wall_seconds':job['finished']-job['created'],'native_seconds':native['seconds']}
    (a.out/'media-check.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-i',str(folder/'video.mp4'),'-vf',r"select=not(mod(n\,4)),tile=5x1",'-frames:v','1',str(a.out/'contact-sheet.png')],check=True)
    print('COLLECTED',native['frames'],'frames;',report['distinct_rgb_frames'],'distinct;',round(report['request_wall_seconds'],3),'seconds',flush=True)
if __name__=='__main__':main()
