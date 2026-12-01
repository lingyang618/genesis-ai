import tempfile
import unittest
from pathlib import Path
import torch
from genesis.model import Config, Bigram
from genesis.train import run, load_checkpoint

class TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
        self.data=self.root/'input.txt'
        self.data.write_text('abcab cab\n'*100)
        self.options=dict(data=str(self.data),model=Config(vocab_size=5,context=8,width=16,layers=1,heads=2),seed=17,batch_size=2,steps=4,eval_every=2,eval_batches=2,learning_rate=0.003,device='cpu',threads=1,sample_tokens=8,prompts=['ab'])
    def tearDown(self): self.tmp.cleanup()

    def test_exact_resume_and_export_history(self):
        full=run(self.root/'full',**self.options)
        partial={**self.options,'steps':2}
        run(self.root/'resumed',**partial)
        resumed=run(self.root/'resumed',resume=self.root/'resumed'/'step-000002.pt',**self.options)
        a=load_checkpoint(self.root/'full'/'step-000004.pt')
        b=load_checkpoint(self.root/'resumed'/'step-000004.pt')
        for key in a['model']: torch.testing.assert_close(a['model'][key],b['model'][key],rtol=0,atol=0)
        for x,y in zip(full['history'],resumed['history']):
            self.assertEqual(x['val_loss'],y['val_loss'])
            self.assertEqual(x['samples'],y['samples'])
        self.assertEqual(full['tokens_seen'],64)
        self.assertEqual([h['step'] for h in resumed['history']],[0,2,4])

    def test_resume_rejects_corpus_change(self):
        run(self.root/'r',**self.options)
        self.data.write_text('cab\n'*200)
        with self.assertRaises(ValueError): run(self.root/'r',resume=self.root/'r'/'step-000004.pt',**self.options)

    def test_bigram_depends_only_on_last_character(self):
        m=Bigram(Config(vocab_size=5,kind='bigram'))
        a,_=m(torch.tensor([[0,1,2]])); b,_=m(torch.tensor([[4,3,2]]))
        torch.testing.assert_close(a[:,-1],b[:,-1])
        self.assertEqual(sum(p.numel() for p in m.parameters()),25)

    def test_local_receptive_field_and_identical_initialization(self):
        from genesis.model import Transformer
        torch.manual_seed(1); a=Transformer(Config(vocab_size=5,context=12,width=16,layers=2,heads=2))
        torch.manual_seed(1); b=Transformer(Config(vocab_size=5,context=12,width=16,layers=2,heads=2,local_window=3))
        for x,y in zip(a.parameters(),b.parameters()): torch.testing.assert_close(x,y,rtol=0,atol=0)
        x=torch.tensor([[0,1,2,3,4,0,1,2,3,4,0,1]]); y=x.clone(); y[:,:7]=(x[:,:7]+1)%5
        la,_=b(x); lb,_=b(y)
        torch.testing.assert_close(la[:,-1],lb[:,-1],rtol=0,atol=0)

    def test_resume_at_completed_step_returns_result(self):
        result=run(self.root/'r',**self.options)
        resumed=run(self.root/'r',resume=self.root/'r'/'step-000004.pt',**self.options)
        self.assertEqual(resumed['steps'],result['steps'])
        self.assertEqual(resumed['history'],result['history'])


class ExperimentSafetyTests(unittest.TestCase):
    def test_preflight_before_training_or_config_writes(self):
        import os
        from unittest.mock import patch
        from genesis.experiment import main
        with tempfile.TemporaryDirectory() as directory:
            previous=os.getcwd()
            try:
                os.chdir(directory)
                Path('runs/final/bigram-seed-123').mkdir(parents=True)
                Path('runs/final/bigram-seed-123/result.json').write_text('{}')
                with patch('sys.argv',['experiment']),patch('genesis.experiment.run',side_effect=AssertionError('Training started before preflight')):
                    with self.assertRaises(ValueError): main()
                self.assertFalse(Path('configs').exists())
            finally: os.chdir(previous)

class ConfigProvenanceTests(unittest.TestCase):
    def test_new_root_does_not_overwrite_canonical_config(self):
        import os
        from unittest.mock import patch
        from genesis.experiment import main
        with tempfile.TemporaryDirectory() as directory:
            previous=os.getcwd()
            try:
                os.chdir(directory)
                Path('configs').mkdir()
                canonical=Path('configs/full-seed-17.json')
                canonical.write_text('{"steps":1200}')
                with patch('sys.argv',['experiment','--root','runs/short','--steps','3']),patch('genesis.experiment.run',return_value={'id':'test'}):
                    main()
                self.assertEqual(canonical.read_text(),'{"steps":1200}')
                import json
                self.assertEqual(json.loads(Path('runs/short/full-seed-17/config.json').read_text())['steps'],3)
            finally: os.chdir(previous)

if __name__=='__main__': unittest.main()
