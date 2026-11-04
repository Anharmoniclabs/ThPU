"""Opt-in real video generation through the local studio, with desktop/mobile evidence."""
import argparse,json,time,urllib.request
from pathlib import Path
from playwright.sync_api import sync_playwright,expect

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True);parser.add_argument('--resume');args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False);report={'browser_errors':[]};base='http://127.0.0.1:8742'
    deadline=time.monotonic()+120
    while True:
        try:
            with urllib.request.urlopen(base+'/api/status',timeout=3) as response:json.load(response)
            break
        except OSError:
            if time.monotonic()>=deadline:raise
            time.sleep(1)
    with sync_playwright() as playwright:
        browser=playwright.chromium.launch(channel='msedge',headless=True)
        page=browser.new_page(viewport={'width':1440,'height':1100})
        page.on('pageerror',lambda error:report['browser_errors'].append(str(error)))
        page.goto(base);page.screenshot(path=str(args.out/'initial.png'),full_page=True)
        if args.resume:ident=args.resume
        else:
            expect(page.locator('#connection')).to_have_text('Model ready',timeout=1800000)
            state=page.request.get(base+'/api/status').json()
            report['initial']={k:v for k,v in state.items() if k not in {'csrf','jobs'}}
            page.locator('#prompt').fill('A tiny red robot walks across a wooden desk. The camera slowly moves closer, soft morning light, detailed cinematic stop-motion style.')
            page.locator('#size').select_option('256,256');page.locator('#frames').select_option('17');page.locator('#seed').fill('42')
            page.locator('#generate').click()
            expect(page.locator('#cancel')).to_be_enabled(timeout=15000)
            ident=page.request.get(base+'/api/status').json()['active'];assert ident
        (args.out/'job-id.txt').write_text(ident,encoding='utf-8');print('RUNNING '+ident,flush=True)
        page.screenshot(path=str(args.out/'running.png'),full_page=True)
        deadline=time.monotonic()+21600;last=''
        while time.monotonic()<deadline:
            job=page.request.get(base+'/api/jobs/'+ident).json()
            progress=json.dumps(job.get('progress',{}))
            if progress!=last:print(job['state'],progress,flush=True);last=progress
            if job['state'] in {'completed','failed','cancelled'}:break
            page.wait_for_timeout(2000)
        (args.out/'job.json').write_text(json.dumps(job,indent=2)+'\n',encoding='utf-8')
        assert job['state']=='completed',job
        if args.resume:page.locator('#history button[data-job="'+ident+'"]').click()
        expect(page.locator('#status')).to_have_text('Video complete',timeout=15000)
        expect(page.locator('#video')).to_be_visible();page.locator('#work').evaluate('(e)=>e.open=true')
        def wait_media(predicate):
            deadline=time.monotonic()+20
            while not page.locator('#video').evaluate(predicate):
                if time.monotonic()>deadline:raise TimeoutError('Media playback did not advance')
                page.wait_for_timeout(50)
        wait_media('v=>v.readyState>=2')
        page.locator('#video').evaluate('async v=>{v.muted=true;await v.play();}')
        wait_media('v=>v.currentTime>=0.2')
        page.locator('#video').evaluate('v=>v.pause()')
        media=page.locator('#video').evaluate('(v)=>({width:v.videoWidth,height:v.videoHeight,duration:v.duration})')
        media['played_to_seconds']=page.locator('#video').evaluate('v=>v.currentTime')
        assert media['width']==job['width'] and media['height']==job['height'],media
        download=page.request.get(base+job['video']);assert download.ok and len(download.body())>1000
        partial=page.request.get(base+job['video'],headers={'Range':'bytes=0-63'});assert partial.status==206 and len(partial.body())==64
        report['media']=media;report['job']=job
        page.screenshot(path=str(args.out/'completed.png'),full_page=True)
        page.set_viewport_size({'width':390,'height':844});page.screenshot(path=str(args.out/'mobile.png'),full_page=True)
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
        assert not report['browser_errors'],report['browser_errors']
        state=page.request.get(base+'/api/status').json();report['final']={k:v for k,v in state.items() if k not in {'csrf','jobs'}}
        if not args.resume:assert state['worker_pid']==job['worker_pid']
        report['resumed']=bool(args.resume)
        if not args.resume:assert state['state']=='ready'
        browser.close()
    (args.out/'browser-test.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('PASS: actual clip, eight-tile work, MP4 playback/download/range, desktop/mobile UI',flush=True)
if __name__=='__main__':main()
