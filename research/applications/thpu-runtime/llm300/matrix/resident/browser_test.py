"""Opt-in real-browser test; sends two small requests to the already loaded model."""
import argparse, json, time, re
from pathlib import Path
from playwright.sync_api import sync_playwright, expect
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--resume',type=Path);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    base='http://127.0.0.1:8741';report={'requests':[],'browser_errors':[]}
    with sync_playwright() as p:
        browser=p.chromium.launch(channel='msedge',headless=True)
        page=browser.new_page(viewport={'width':1440,'height':1000})
        page.on('pageerror',lambda error:report['browser_errors'].append(str(error)))
        page.goto(base);expect(page.locator('#badge')).to_have_text(re.compile('Model loaded|Generating'),timeout=300000)
        first=page.request.get(base+'/api/status').json();report['initial']={k:v for k,v in first.items() if k not in {'csrf','job'}}
        page.screenshot(path=str(a.out/'ready.png'),full_page=True)
        for i,limit in enumerate((2,1)):
            if i==0 and a.resume:
                job=json.loads((a.resume/'request-0.json').read_text())
                assert job['state']=='completed' and job['text']==' World!'
                assert job['worker_pid']==first['worker_pid'] and job['worker_session']==first['worker_session']
                report['requests'].append(job);report['resumed_completed_request']=True
                (a.out/'request-0.json').write_text(json.dumps(job,indent=2))
                (a.out/'request-0-complete.png').write_bytes((a.resume/'request-0-complete.png').read_bytes())
                continue
            if not (i==0 and first['active']):
                if i:page.locator('#new').click()
                page.locator('#sample').click();page.locator('#limit').select_option(str(limit));page.locator('#send').click()
            expect(page.locator('#badge')).to_have_text('Generating',timeout=15000)
            state=page.request.get(base+'/api/status').json();ident=state['active'];assert ident
            print('RUNNING '+ident,flush=True)
            page.screenshot(path=str(a.out/f'request-{i}-running.png'),full_page=True)
            deadline=time.monotonic()+2400
            while time.monotonic()<deadline:
                job=page.request.get(base+'/api/jobs/'+ident).json()
                if job['state'] in {'completed','failed'}:break
                page.wait_for_timeout(2000)
            assert job['state']=='completed',job
            assert job['text']==(' World!' if i==0 else ' World'),job['text']
            expect(page.locator('#badge')).to_have_text('Model loaded',timeout=15000)
            # Let the UI consume the final job response before capturing.
            page.wait_for_timeout(1800)
            report['requests'].append(job);(a.out/f'request-{i}.json').write_text(json.dumps(job,indent=2))
            page.screenshot(path=str(a.out/f'request-{i}-complete.png'),full_page=True)
            print('COMPLETED '+ident+' '+repr(job['text']),flush=True)
        final=page.request.get(base+'/api/status').json();report['final']={k:v for k,v in final.items() if k not in {'csrf','job'}}
        assert first['worker_pid']==final['worker_pid']
        assert first['worker_session']==final['worker_session']
        assert first['load_count']==final['load_count']==1
        assert not report['browser_errors'],report['browser_errors']
        page.set_viewport_size({'width':390,'height':844});page.screenshot(path=str(a.out/'mobile.png'),full_page=True)
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
        report['same_loaded_worker']=True
        browser.close()
    (a.out/'browser-test.json').write_text(json.dumps(report,indent=2)+'\n')
    print('PASS: two requests, one model load, same native worker; desktop/mobile UI',flush=True)
if __name__=='__main__':main()
