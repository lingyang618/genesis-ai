import unittest
from genesis.export import summarize

class ExportTests(unittest.TestCase):
    def test_sample_sd_and_paired_delta(self):
        runs=[]
        for seed in [1,2,3]:
            for kind,loss in [('full',seed),('local',seed+.5),('bigram',seed+1)]:
                runs.append(dict(id=f'{kind}-seed-{seed}',settings={'seed':seed},history=[{'val_loss':loss}],elapsed_seconds=1,parameters=1,tokens_seen=64))
        s=summarize(runs)
        self.assertEqual(s['groups']['full']['mean_val_loss'],2)
        self.assertEqual(s['groups']['full']['sample_sd'],1)
        self.assertEqual(s['paired_local_minus_full'],[.5,.5,.5])
        self.assertEqual(s['paired_mean'],.5)

class ArtifactCoverageTests(unittest.TestCase):
    def test_missing_observation_prompt_mismatch_and_checkpoint_history_are_rejected(self):
        import copy
        import json
        from pathlib import Path
        from genesis.verify import validate_stage
        run=json.loads(Path('docs/data/runs/full-seed-42.json').read_text())
        raw=json.loads(Path('docs/data/raw/full-seed-42.json').read_text())
        stage=run['history'][0]; rawstage=raw['history'][0]
        saved={'step':0,'history':[rawstage]}
        prompts=run['settings']['prompts']
        validate_stage(stage,rawstage,saved,prompts)
        missing=copy.deepcopy(stage);missing['observations'].pop()
        with self.assertRaises(AssertionError):validate_stage(missing,rawstage,saved,prompts)
        mismatch=copy.deepcopy(stage);mismatch['observations'][0]['prompt']='wrong'
        with self.assertRaises(AssertionError):validate_stage(mismatch,rawstage,saved,prompts)
        wrong=copy.deepcopy(saved);wrong['history'][0]['val_loss']+=.1
        with self.assertRaises(AssertionError):validate_stage(stage,rawstage,wrong,prompts)
