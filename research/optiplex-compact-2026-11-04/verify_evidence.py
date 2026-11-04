import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parent
for line in (root/'SHA256SUMS').read_text().splitlines():
    sha,name=line.split('  ',1);assert hashlib.sha256((root/name).read_bytes()).hexdigest()==sha,name
source=root.parent/'applications/thpu-runtime/llm300/matrix/fast'
for name,sha in json.loads((root/'source-sha256.json').read_text()).items():
    assert hashlib.sha256((source/name).read_bytes()).hexdigest()==sha,name
isa=json.loads((root/'isa-test.json').read_text())
assert isa['exhaustive_operand_pairs']==65536 and isa['compared_results']==280772 and isa['fault_control']
report=json.loads((root/'summary.json').read_text());count=0
for run in report['runs']:
    for case in run['result']['cases']:
        assert case['different_values']==0 and case['relative_l2']==0 and case['max_abs']==0 and case['fault_changed']>0
        count+=1
assert count==72
print('PASS: source/artifact hashes, exhaustive packed ISA checks and 72 exact matrix configurations')
