"""Matched transport experiment; all configurations run in the same Verilated DUT."""
import argparse
import hashlib
import json
import random
import shutil
import subprocess
import tempfile
from pathlib import Path

ASSETS = Path(__file__).resolve().parent
DIGESTS = {
    'hardware/topogpu/rtl/tgpu_alu.sv':'34c60d1da0146c81fb09afd23e8995e8d2ff2739e69ce32b2ac1b10db7858d8b',
    'hardware/topogpu/rtl/tgpu_decoder.sv':'f900154490568c47e37abe3c7a4a53a00701fa5f80beec7bec40d0e2da9fe85b',
    'hardware/topogpu/rtl/tgpu_graph_accum.sv':'f726853e35349f397570d0ac65faf5fa9c3a17b5889a9418b2af39c2db68e089',
    'hardware/topogpu/rtl/tgpu_compute_tile.sv':'4ae3800bb25fd82196237cc908d72ba186a04890c6f8a369687b1cfea7ebb868',
    'fabric/tgpu_noc_router.sv':'6f14ea8fd60ca18cc01772772ec5d13957f70cd5f9155c2bd4407e47329aa353',
    'fabric/tgpu_sram.sv':'b7ac693d3be9f55c9d58a6caec8d47894d836dc86f880d289b8dac985eb749e0',
}
MODES = ['direct_serial','direct_overlap','shared_pipelined']
FIELDS = ('cycles','halo_cycles','local_reads','local_writes','halo_sram_writes','halo_sram_reads',
          'injections','link_flits','deliveries','blocked_sink_cycles')

def pack(values):
    return sum((v & 65535) << (16*i) for i,v in enumerate(values))

def oracle(pixels):
    values=[];sat_mask=0
    for i,center in enumerate(pixels):
        horizontal=pixels[i^1];vertical=pixels[i^2]
        weights=(-32768 if i&2 else 24576, -16384 if i&1 else 32767)
        products=[(center-value)*w for value,w in zip((vertical,horizontal),weights)]
        total=sum(((abs(v)+16384)//32768)*(1 if v>=0 else -1) for v in products)
        values.append(max(-32768,min(32767,total)))
        sat_mask|=int(values[-1]!=total)<<i
    return pack(values),sat_mask

def run(source,out):
    source=Path(source).resolve();out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    inputs=[source/n for n in DIGESTS]
    for p,digest in zip(inputs,DIGESTS.values()):
        if hashlib.sha256(p.read_bytes()).hexdigest()!=digest:
            raise RuntimeError(f'Unexpected RTL source: {p}')
    binary=shutil.which('verilator')
    if not binary: raise RuntimeError('Verilator is missing from PATH.')
    rng=random.Random(1709)
    grids=[[0]*4,[-32768,32767,32767,-32768],[1,-1,0,2]]+[
        [rng.randint(-32768,32767) for _ in range(4)] for _ in range(61)]
    runs=[(i,m,stress) for i in range(len(grids)) for m in range(3) for stress in (range(2) if m<2 else [0])]
    request=''.join(f'{pack(grids[i]):x} {m} {s}\n' for i,m,s in runs)
    with tempfile.TemporaryDirectory(prefix='mesh_build_') as tmp:
        build=[binary,'--cc','--exe','--build','-j','2','-Wno-fatal','--top-module','matched_mesh',
               '--Mdir',tmp,*inputs,ASSETS/'matched_mesh.sv',ASSETS/'bench.cpp']
        log_path=out/'compile.log'
        with log_path.open('w') as log:
            rc=subprocess.run(build,stdout=log,stderr=subprocess.STDOUT).returncode
        if rc: raise RuntimeError(log_path.read_text()[-5000:])
        lines=subprocess.check_output([Path(tmp)/'Vmatched_mesh'],input=request,text=True,timeout=60).splitlines()
    if len(lines)!=len(runs): raise RuntimeError('Missing simulator outputs')
    rows=[];samples={}
    for (i,m,s),line in zip(runs,lines):
        raw,raw_sat,*rest=line.split()
        if (int(raw,16),int(raw_sat))!=oracle(grids[i]): raise RuntimeError(f'Pixel mismatch: case {i}, {MODES[m]}')
        c=dict(zip(FIELDS,map(int,rest),strict=True))
        expected=(4,8,0,0) if m==2 else (0,0,8,8)
        if tuple(c[k] for k in FIELDS[4:8])!=expected or c['deliveries']!=8: raise RuntimeError('Traffic mismatch')
        if (c['local_reads'],c['local_writes'])!=(8,8) or bool(c['blocked_sink_cycles'])!=bool(s):
            raise RuntimeError('Invalid local memory or stalled-sink counters')
        c.update(common_cycles=c['cycles']-c['halo_cycles'],local_sram_data_bytes=2*(c['local_reads']+c['local_writes']),
                 shared_halo_sram_data_bytes=2*(c['halo_sram_writes']+c['halo_sram_reads']),
                 router_link_wire_bytes=4*c['link_flits'],delivered_payload_bytes=2*c['deliveries'])
        name=MODES[m]+('_stressed' if s else '')
        if samples.setdefault(name,c)!=c: raise RuntimeError('Data-dependent schedule')
        rows.append(dict(case=i,pixels=grids[i],mode=name,output=f'{int(raw,16):016x}',sat_mask=int(raw_sat),**c))
    if len({t['common_cycles'] for t in samples.values()})!=1: raise RuntimeError('Nontransport schedules differ')
    a=samples['direct_overlap'];b=samples['shared_pipelined']
    summary=dict(passed=True,grids=len(grids),pixels_per_mode=4*len(grids),submissions=len(runs),
                 output_values_checked=4*len(rows),schedule_per_image=samples,
                 overlap_vs_shared_cycle_reduction_pct=100*(b['cycles']-a['cycles'])/b['cycles'],
                 scope='One 2x2 no-flux Q1.15 STENCIL4, single shared halo SRAM port, scheduled permutations. '
                       'Shared publishes each pixel once then pipelines eight reads. All modes use the same '
                       'four local SRAMs, tile cores and external input/output schedule. Stressed direct runs '
                       'delay ejection asymmetrically. Wire and memory byte counts measure different interfaces.',
                 verilator=subprocess.check_output([binary,'--version'],text=True).strip(),rtl_sha256=DIGESTS,
                 wrapper_sha256=hashlib.sha256((ASSETS/'matched_mesh.sv').read_bytes()).hexdigest())
    (out/'mesh_cases.json').write_text(json.dumps(rows))
    (out/'mesh_summary.json').write_text(json.dumps(summary,indent=2))
    for name,c in samples.items():
        print(name, 'whole/halo/common cycles', c['cycles'],c['halo_cycles'],c['common_cycles'],
              'shared halo SRAM B',c['shared_halo_sram_data_bytes'],'router link B',c['router_link_wire_bytes'],flush=True)
    return summary

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args();run(args.source,args.out)
