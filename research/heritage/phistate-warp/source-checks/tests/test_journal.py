"""CPU regression tests. Run with PYTHONPATH=src python -m unittest discover -s tests."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from chat_recovery_data import encode_example,prompt_text
from dolly_extra import partition
from journal_data import plan,QUOTA
from journal_state import save, restore_progress
from moe_model import MoEConfig,PhiStateMoELM
from warp_gate import parity_and_timing
from warp_update import spectral_update, update

class ByteTokens:
    def encode(self,s):return list(s.encode())
    def decode(self,ids):return bytes(ids).decode()
    def eos_id(self):return 255

class Owner:
    def check(self):pass

def parent():
    torch.manual_seed(91)
    m=PhiStateMoELM(MoEConfig(width=16,layers=1,heads=2,mix_group=8,vocab=256,
                              mode="dft",experts=3,top_k=2,window=4))
    opt=torch.optim.Adafactor(m.parameters(),lr=.0003,weight_decay=.05,foreach=False)
    p=dict(config=vars(m.cfg),state_dict=copy.deepcopy(m.state_dict()),optimizer_state=copy.deepcopy(opt.state_dict()),
           train_args=dict(lr=.0003,weight_decay=.05,clip=1.),step=10,sft_steps=2,pretrain_step=8,
           data_fingerprint="fixture",chat_template="phistate-chat-newline-v1",tokenizer_sha256="fixture",trained_tokens=0)
    return m,opt,p

def batch(step):
    rng=torch.Generator().manual_seed(step+28)
    result=[]
    for length in (9,15,7,12):
        seq=torch.randint(0,256,(1,length+1),generator=rng)
        labels=seq[:,1:].clone()
        labels[:,:length//2]=-100
        result.append((seq[:,:-1],labels))
    return result

class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_parity_full_update(self):
        _,_,p=parent()
        r=parity_and_timing(p,batch,"cpu",repeats=1)
        self.assertTrue(r["parity_pass"])

    def test_cleanup_on_exception(self):
        m,_,_=parent()
        with self.assertRaisesRegex(RuntimeError,"simulate"):
            with spectral_update(m,[9,12,15,7]):
                raise RuntimeError("simulate")
        for b in m.blocks:
            self.assertNotIn("forward",b.memory.__dict__)
            self.assertNotIn("forward",b.mixer.__dict__)

    def test_turn_mask_and_eos(self):
        t=ByteTokens()
        turns=[dict(role="user",content="Which color?"),dict(role="assistant",content="Blue."),
               dict(role="user",content="Correct it to red."),dict(role="assistant",content="Red.")]
        x,y=encode_example(turns,t,512)
        self.assertTrue(all(v==-100 for v in y[:len(t.encode(prompt_text(turns[:-1])))-1]))
        self.assertEqual([v for v in y if v!=-100],t.encode("Red.")+[t.eos_id()])
        self.assertIn("Blue.",t.decode(x))
        with self.assertRaises(ValueError):encode_example(turns,t,8)

    def test_plan_coverage_and_repeat(self):
        counts={k:3+(j%4) for j,k in enumerate(QUOTA)}
        full=plan(counts,"coverage",8,9)
        self.assertEqual(set(full),{(k,i) for k,n in counts.items() for i in range(n)})
        self.assertEqual(len(set(full)),len(full))
        balanced=plan(counts,"balanced",8,17)
        self.assertEqual(balanced,plan(counts,"balanced",8,17))
        self.assertEqual({k:sum(src==k for src,_ in balanced) for k in counts},QUOTA)

    def test_dolly_groups(self):
        rows=[dict(id=str(i),keys=k) for i,k in enumerate(
            [["i:a","c:b"],["i:a","c:c"],["i:d","c:c"],["i:e"],["c:f"]])]
        t,v=partition(rows)
        self.assertEqual({x["id"] for x in t+v},{str(i) for i in range(5)})
        self.assertFalse(set(k for x in t for k in x["keys"]) & set(k for x in v for k in x["keys"]))

    def test_resume_update_and_corrupt_slot_fallback(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/"run";cache=Path(d)/"local";out.mkdir();cache.mkdir()
            m,opt,p=parent();stats={"input_tokens":50}
            update(m,opt,batch(0),"warp")
            slot,file=save(out,cache,Owner(),"test",-1,1,m,opt,p,stats,p["train_args"])
            st=torch.load(file,weights_only=True,map_location="cpu")
            resumed,opt2,_=parent()
            resumed.load_state_dict(st["state_dict"]);opt2.load_state_dict(st["optimizer_state"])
            update(m,opt,batch(1),"warp");update(resumed,opt2,batch(1),"warp")
            for (n,a),(_,b) in zip(m.named_parameters(),resumed.named_parameters()):
                self.assertTrue(torch.equal(a,b),n)
            _,file2=save(out,cache,Owner(),"test",slot,2,m,opt,p,stats,p["train_args"])
            self.assertEqual(restore_progress(out,"test")[0],2)
            file2.write_bytes(b"damaged")
            self.assertEqual(restore_progress(out,"test")[0],1)
            with self.assertRaises(PermissionError):restore_progress(out,"another experiment")

if __name__=="__main__":unittest.main()
