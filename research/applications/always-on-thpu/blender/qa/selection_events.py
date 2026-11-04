"""Drive Blender-native selection events in an isolated QA window, without prewarming 3D textures."""
import json,os,time,traceback
from pathlib import Path
import bpy
import thpu_session

out=Path(os.environ['THPU_SELECTION_OUT'])
report={'pid':os.getpid(),'state':'waiting','events':[],'texture_prewarm':False}
report['method']='operator' if os.environ.get('THPU_QA_DIRECT_SELECT')=='1' else 'simulated_input'
report['projects']=[]
stage=0
framed=False
project=0
started=time.monotonic()
def save(): out.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
save()
def tick():
    global stage,framed,project
    try:
        if time.monotonic()-started>90: raise TimeoutError('Selection event review timed out')
        status=thpu_session.status()
        if not status['last_native_frame']: return .5
        if stage%2:
            selected=[obj.name for obj in bpy.context.selected_objects]
            report['events'][-1]['selected_after']=selected
            if not selected: raise RuntimeError('Selection event produced no selected object')
            stage+=1
            if stage==6:
                report['projects'].append(status)
                second=os.environ.get('THPU_SELECTION_SECOND_SCENE')
                if project==0 and second:
                    project=1
                    stage=0
                    framed=False
                    save()
                    bpy.ops.wm.open_mainfile(filepath=second)
                    return 3.0
                report.update(state='passed',native_frame=status)
                save()
                bpy.ops.wm.quit_blender()
                return None
        for window in bpy.context.window_manager.windows:
            for area in window.screen.areas:
                if area.type=='VIEW_3D':
                    region=next(r for r in area.regions if r.type=='WINDOW')
                    with bpy.context.temp_override(window=window,area=area,region=region):
                        if not framed:
                            target=next(o for o in bpy.context.visible_objects if o.type=='MESH' and len(o.data.polygons)>6)
                            bpy.ops.object.select_all(action='DESELECT')
                            target.select_set(True)
                            bpy.context.view_layer.objects.active=target
                            bpy.ops.view3d.view_selected(use_all_regions=False)
                            report['target']=target.name
                            framed=True
                            return 2.0
                        bpy.ops.object.select_all(action='DESELECT')
                        if stage: bpy.ops.view3d.view_orbit(type='ORBITRIGHT',angle=.2)
                    x,y=region.x+region.width//2,region.y+region.height//2
                    report['events'].append({'x':x,'y':y,'selected_before':[],'file':bpy.path.basename(bpy.data.filepath)})
                    report['state']='before_event'
                    save()
                    if os.environ.get('THPU_QA_DIRECT_SELECT')=='1':
                        with bpy.context.temp_override(window=window,area=area,region=region):
                            result=bpy.ops.view3d.select(location=(region.width//2,region.height//2))
                        report['events'][-1]['operator_result']=list(result)
                    else:
                        window.event_simulate(type='MOUSEMOVE',value='NOTHING',x=x,y=y)
                        window.event_simulate(type='LEFTMOUSE',value='PRESS',x=x,y=y)
                        window.event_simulate(type='LEFTMOUSE',value='RELEASE',x=x,y=y)
                    stage+=1
                    return 2.0
        raise RuntimeError('No VIEW_3D window')
    except Exception:
        report.update(state='failed',error=traceback.format_exc())
        save()
        bpy.ops.wm.quit_blender()
        return None
bpy.app.timers.register(tick,first_interval=3,persistent=True)
