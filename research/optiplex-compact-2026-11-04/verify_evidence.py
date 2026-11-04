import hashlib,json,subprocess
from pathlib import Path
root=Path(__file__).resolve().parent
for line in (root/'SHA256SUMS').read_text().splitlines():
    sha,name=line.split('  ',1);assert hashlib.sha256((root/name).read_bytes()).hexdigest()==sha,name
repo=root.parent.parent
prefix='research/applications/thpu-runtime/llm300/matrix/fast/'
source=repo/prefix
# Documentation can advance after this experiment. Verify the original source
# from its published Git commit if the working tree no longer has those bytes.
source_commit='7a4013b0dc00bdf7d6644cba46355adbae83b16a'
for name,sha in json.loads((root/'source-sha256.json').read_text()).items():
    data=(source/name).read_bytes()
    if hashlib.sha256(data).hexdigest()!=sha:
        data=subprocess.check_output(['git','show',source_commit+':'+prefix+name],cwd=repo)
    assert hashlib.sha256(data).hexdigest()==sha,name
isa=json.loads((root/'isa-test.json').read_text())
assert isa['exhaustive_operand_pairs']==65536 and isa['compared_results']==280772 and isa['fault_control']
report=json.loads((root/'summary.json').read_text());count=0
for run in report['runs']:
    for case in run['result']['cases']:
        assert case['different_values']==0 and case['relative_l2']==0 and case['max_abs']==0 and case['fault_changed']>0
        count+=1
assert count==72
print('PASS: source/artifact hashes, exhaustive packed ISA checks and 72 exact matrix configurations')
