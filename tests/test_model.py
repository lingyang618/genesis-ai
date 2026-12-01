import math
import unittest
import torch
from genesis.model import Config, Transformer
from genesis.data import Tokenizer, split_text, batch

class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(3)
        self.cfg = Config(vocab_size=7, context=8, width=16, layers=2, heads=4)

    def test_tokenizer_train_only_unknown(self):
        tok = Tokenizer.fit('cabca')
        self.assertEqual(tok.decode(tok.encode('abc')), 'abc')
        with self.assertRaises(ValueError): tok.encode('z')

    def test_split_and_windows_never_cross_boundary(self):
        train, val = split_text('a'*100+'b'*20, fraction=100/120)
        self.assertEqual(train, 'a'*100)
        self.assertEqual(val, 'b'*20)
        x,y = batch(torch.arange(20), 8, 16, torch.Generator().manual_seed(1))
        self.assertTrue(torch.equal(x[:,1:],y[:,:-1]))
        self.assertLessEqual(int(y.max()),19)
        with self.assertRaises(ValueError): batch(torch.arange(8),8,1,torch.Generator())

    def test_causality(self):
        model=Transformer(self.cfg).eval()
        x=torch.randint(7,(2,8)); altered=x.clone(); altered[:,5:]=(x[:,5:]+1)%7
        a,_=model(x); b,_=model(altered)
        torch.testing.assert_close(a[:,:5],b[:,:5],rtol=0,atol=0)

    def test_attention_normalization_and_local_mask(self):
        self.cfg.local_window=3
        model=Transformer(self.cfg).eval()
        _,att=model(torch.randint(7,(1,8)),return_attention=True)
        for a in att:
            torch.testing.assert_close(a.sum(-1),torch.ones(1,4,8))
            for i in range(8):
                for j in range(8):
                    if j>i or j<i-2: self.assertEqual(float(a[0,0,i,j].detach()),0)

    def test_loss_is_cross_entropy_and_gradients_finite(self):
        model=Transformer(self.cfg)
        x=torch.randint(7,(2,8)); y=torch.randint(7,(2,8))
        logits,_=model(x)
        loss=torch.nn.functional.cross_entropy(logits.reshape(-1,7),y.reshape(-1))
        loss.backward()
        self.assertTrue(math.isfinite(loss.item()))
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_generation_and_context_limit(self):
        model=Transformer(self.cfg).eval()
        out=model.generate(torch.zeros((1,12),dtype=torch.long),5,torch.Generator().manual_seed(1))
        self.assertEqual(tuple(out.shape),(1,17))
        with self.assertRaises(ValueError): model(torch.zeros((1,9),dtype=torch.long))
        with self.assertRaises(ValueError): Config(vocab_size=7,width=15,heads=4)

if __name__=='__main__': unittest.main()
