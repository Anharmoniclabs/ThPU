"""Exercise expert ordering, padding, and groups split across source shards with tiny GGUF fixtures."""
from pathlib import Path
import struct
import tempfile
import unittest
from convert_experts import make_plan,make_header,tensor_bytes,string
from inspect_gguf import inspect

class ConversionTests(unittest.TestCase):
    def fixture(self,root,missing=False,mixed=False):
        rows=[]; expected={}
        for layer in range(64):
            for kind in ('gate','down','up'):
                for expert in (3,0,7,1,6,2,5,4):
                    if missing and layer==0 and kind=='gate' and expert==7: continue
                    qtype=10 if mixed and layer==0 and kind=='gate' and expert==7 else 16
                    rows.append({'name':f'blk.{layer}.ffn_{kind}.{expert}.weight','shape':[256,1],'type':qtype})
            for kind in ('attn_k','attn_q','attn_v','attn_output','attn_norm','attn_output_norm','ffn_norm','layer_output_norm','ffn_gate_inp'):
                rows.append({'name':f'blk.{layer}.{kind}.weight','shape':[1],'type':0})
        rows += [{'name':name,'shape':[1],'type':0} for name in ('token_embd.weight','output_norm.weight')]
        for i,row in enumerate(rows):
            row['bytes']=tensor_bytes(row)
            expected[row['name']]=bytes([i%251])*row['bytes']
        pieces=[rows[i:i+241] for i in range(0,len(rows),241)]
        meta=[string('general.architecture')+struct.pack('<I',8)+string('grok')]
        for index,piece in enumerate(pieces):
            path=root/f'legacy-{index:05d}.gguf'
            with path.open('wb') as f:
                f.write(make_header(meta,piece,index,len(pieces),len(rows)))
                for row in piece:
                    f.write(expected[row['name']]); f.write(b'\0'*((-row['bytes'])%32))
        return expected
    def temporary(self):
        context=tempfile.TemporaryDirectory(prefix='thpu-format-test-')
        path=Path(context.name).resolve()
        assert path.parent==Path(tempfile.gettempdir()).resolve() and path.name.startswith('thpu-format-test-')
        return context
    def test_cross_shard_groups_keep_every_quantized_byte_in_expert_order(self):
        with self.temporary() as folder:
            root=Path(folder); expected=self.fixture(root)
            entries,rows=make_plan(root)
            self.assertEqual(len(rows),770)
            crossed=0
            target=root/'grouped.bin'
            with target.open('wb') as f:
                f.write(make_header(entries,rows,0,1,len(rows)))
                for row in rows:
                    if len({s['file'] for s in row['sources']})>1: crossed+=1
                    names=[s['name'] for s in row['sources']]
                    if len(names)==8:
                        self.assertEqual([int(n.split('.')[-2]) for n in names],list(range(8)))
                        self.assertEqual(row['shape'],[256,1,8])
                    actual=b''
                    for source in row['sources']:
                        with (root/source['file']).open('rb') as original:
                            original.seek(source['absolute_offset']); actual+=original.read(source['bytes'])
                    self.assertEqual(actual,b''.join(expected[n] for n in names))
                    f.write(actual); f.write(b'\0'*((-len(actual))%32))
            self.assertGreater(crossed,0)
            reread=inspect(target,True)
            self.assertEqual(reread['metadata']['general.architecture'],'grok')
            self.assertEqual(reread['metadata']['split.tensors.count'],770)
            with target.open('rb') as f:
                for descriptor,row in zip(reread['tensors'],rows):
                    self.assertEqual(descriptor['shape'],row['shape'])
                    f.seek(reread['data_offset']+descriptor['offset'])
                    self.assertEqual(f.read(row['bytes']),b''.join(expected[s['name']] for s in row['sources']))
    def test_missing_expert_is_rejected(self):
        with self.temporary() as folder:
            root=Path(folder); self.fixture(root,missing=True)
            with self.assertRaisesRegex(ValueError,'Missing expert'): make_plan(root)
    def test_mixed_quantization_is_rejected(self):
        with self.temporary() as folder:
            root=Path(folder); self.fixture(root,mixed=True)
            with self.assertRaisesRegex(ValueError,'Mixed expert'): make_plan(root)

if __name__=='__main__': unittest.main()
