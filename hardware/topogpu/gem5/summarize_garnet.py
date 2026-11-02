"""Extract measured Garnet simulator metrics from stat files, never invent metrics."""
import csv,re,sys
from pathlib import Path
root=Path(sys.argv[1])
metrics=('average_packet_network_latency','average_packet_queueing_latency',
         'packets_injected::total','packets_received::total',
         'flits_injected::total','flits_received::total')
rows=[]
for file in sorted(root.glob('*/stats.txt')):
 row={'run':file.parent.name}
 data=file.read_text(errors='replace')
 for name in metrics:
  key='system.ruby.network.'+name
  matches=re.findall('^'+re.escape(key)+r'\s+([^\s#]+)',data,re.M)
  row[name]=matches[-1] if matches else 'NOT_REPORTED'
 rows.append(row)
with (root/'summary.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=['run',*metrics]);w.writeheader();w.writerows(rows)
print('Garnet stats:',root/'summary.csv','runs',len(rows))
if len(rows)!=6:raise SystemExit('Missing sim outputs; inspect build/garnet logs')
