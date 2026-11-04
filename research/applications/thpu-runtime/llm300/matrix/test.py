"""Bounded real-weight operator validation; never runs a whole-model CPU baseline."""
import argparse,hashlib,json,os,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--runtime',type=Path,required=True)
    ap.add_argument('--fixtures',type=Path,required=True)
    ap.add_argument('--llama',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    args.out=args.out.resolve();args.runtime=args.runtime.resolve()
    args.out.mkdir(parents=True,exist_ok=False)
    fixture=json.loads((args.fixtures/'fixtures.json').read_text())
    for row in fixture:
        data=(args.fixtures/row['file']).read_bytes()
        if len(data)!=row['bytes'] or hashlib.sha256(data).hexdigest()!=row['sha256']:
            raise ValueError('Fixture verification failed')
    build=json.loads((args.runtime/'build.json').read_text())
    for name,sha in build['files'].items():
        if hashlib.sha256((args.runtime/name).read_bytes()).hexdigest()!=sha:
            raise ValueError('Runtime verification failed: '+name)
    env=dict(os.environ,LD_LIBRARY_PATH=str(args.runtime/'lib'))
    env.pop('THPU_TEST_ZERO_TILE',None);env.pop('LD_PRELOAD',None)
    def execute(label,argv):
        with (args.out/(label+'.json')).open('wb') as output,(args.out/(label+'.log')).open('wb') as log:
            result=subprocess.run(argv,cwd=args.out,env=env,stdout=output,stderr=log)
        if result.returncode: raise RuntimeError(label+' failed; inspect its log')
        report=json.loads((args.out/(label+'.json')).read_text())
        print(label+': PASS',flush=True);return report
    matrix=execute('matrix-operator',[args.runtime/'matrix-test',args.fixtures])
    # Original owner's packed experiment, unchanged, compiled against the same ISA/libraries.
    binary=args.out/'original-packed-test'
    llm=ROOT.parent.parent/'llm'
    subprocess.run(['g++','-std=c++17','-O2','-ffp-contract=off','-fno-fast-math','-pthread',
        '-I'+str(args.llama/'ggml/include'),'-I'+str(llm/'functional'),'-I'+str(llm/'tile/host/native'),
        str(ROOT/'growth-experiments/packed/native_projection.cpp'),str(llm/'functional/isa.cpp'),
        '-L'+str(args.runtime/'lib'),'-l:libggml-cpu.so.0','-l:libggml-base.so.0','-o',str(binary)],env=env,check=True)
    original=execute('original-packed-optiplex',[binary,args.fixtures/'value.q4k'])
    (args.out/'fixtures.json').write_text(json.dumps(fixture,indent=2)+'\n')
    (args.out/'runtime-build.json').write_text(json.dumps(build,indent=2)+'\n')
    print(json.dumps({'cases':len(matrix['cases']),'original_partitions':len(original['samples']),
                      'matrix_max_relative_l2':max(r['relative_l2'] for r in matrix['cases'])}))
if __name__=='__main__':main()
