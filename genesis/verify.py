"""Verify static exports against raw metrics, checkpoints, corpus and source."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import torch
from .data import Tokenizer,split_text
from .model import Config,build_model
from .train import digest,load_checkpoint,evaluate,source_hashes
from .export import observation,summarize


def validate_stage(stage,rawstage,saved,prompts):
    assert all(stage[k]==v for k,v in rawstage.items()),'Changed raw metric/sample'
    assert saved['step']==stage['step']
    assert saved['history'][-1]==rawstage,'Checkpoint history differs from raw record'
    assert len(stage['observations'])==len(stage['samples'])==len(prompts)==2,'Missing prompt observations'
    assert [x['prompt'] for x in stage['samples']]==prompts
    assert [x['prompt'] for x in stage['observations']]==prompts,'Observation prompt mismatch'


def verify(root='runs/final',site='docs/data'):
    torch.set_num_threads(1)
    root=Path(root); site=Path(site)
    m=json.loads((site/'manifest.json').read_text())
    assert len(m['runs'])==9,'Expected nine runs'
    assert digest('data/shakespeare.txt')==m['corpus']['sha256']
    train_text,val_text=split_text(Path('data/shakespeare.txt').read_text())
    records=[]; checked=0; checked_stages=0; max_loss_difference=0
    for entry in m['runs']:
        exported=site/entry['file']; assert digest(exported)==entry['sha256']
        r=json.loads(exported.read_text()); records.append(r)
        raw=json.loads((root/entry['id']/'result.json').read_text())
        public_raw=json.loads((site/'raw'/f"{entry['id']}.json").read_text())
        assert raw==public_raw
        assert r['settings']==raw['settings']
        assert r['code_hashes']==source_hashes(),'Training source has changed'
        assert r['steps']==1200 and r['tokens_seen']==1228800
        assert len(r['history'])==9 and r['history'][0]['step']==0
        assert [s['step'] for s in r['history']]==list(range(0,1201,150))
        tok=Tokenizer(r['dataset']['vocabulary']); assert tok.chars==Tokenizer.fit(train_text).chars
        assert r['dataset']['train_characters']==len(train_text)
        assert r['dataset']['validation_characters']==len(val_text)
        assert not (set(val_text)-set(tok.chars))
        cfg=Config(**r['settings']['model']); net=build_model(cfg).eval()
        assert sum(p.numel() for p in net.parameters())==r['parameters']
        for stage,rawstage in zip(r['history'],raw['history']):
            assert all(stage[k]==v for k,v in rawstage.items()),'Changed raw metric/sample'
            checkpoint=root/entry['id']/f"step-{stage['step']:06d}.pt"
            assert digest(checkpoint)==stage['checkpoint_sha256']
            saved=load_checkpoint(checkpoint)
            assert saved['settings']==r['settings'] and saved['code_hashes']==r['code_hashes']
            validate_stage(stage,rawstage,saved,r['settings']['prompts'])
            checked_stages+=1
            net.load_state_dict(saved['model'])
            for obs,sample in zip(stage['observations'],stage['samples']):
                assert sample['text'].startswith(sample['prompt'])
                assert len(sample['text'])==len(sample['prompt'])+96
                expected=observation(net,tok,obs['prompt'])
                assert expected==obs,'Export does not match checkpoint activations'
                assert abs(sum(obs['next_probabilities'])-1)<1e-5
                for layer in obs['attention']:
                    for head in layer:
                        for i,row in enumerate(head):
                            assert abs(sum(row)-1)<1e-5
                            assert all(v==0 for v in row[i+1:])
                            if cfg.local_window: assert all(v==0 for v in row[:max(0,i-cfg.local_window+1)])
                checked+=1
        for text,key in [(train_text,'train_loss'),(val_text,'val_loss')]:
            actual=evaluate(net,torch.tensor(tok.encode(text)),cfg.context,r['settings']['batch_size'],r['settings']['eval_batches'],'cpu')
            difference=abs(actual-r['history'][-1][key]); max_loss_difference=max(max_loss_difference,difference)
            assert difference<2e-5,(entry['id'],key,actual,r['history'][-1][key])
        assert math.isclose(r['history'][-1]['bits_per_character'],r['history'][-1]['val_loss']/math.log(2))
    assert checked_stages==81 and checked==162,'Incomplete stage/observation coverage'
    assert summarize(records)==m['summary']
    for seed in [17,42,123]:
        a=next(r for r in records if r['id']==f'full-seed-{seed}')
        b=next(r for r in records if r['id']==f'local-seed-{seed}')
        assert a['initial_parameter_sha256']==b['initial_parameter_sha256']
        for key in ('seed','batch_size','eval_every','eval_batches','learning_rate','corpus_sha256','weight_decay','gradient_clip'):
            assert a['settings'][key]==b['settings'][key]
        assert a['dataset']==b['dataset']
    for path,sha in m['checkpoint_files'].items(): assert digest(path)==sha
    print(json.dumps(dict(verified_runs=len(records),verified_stages=checked_stages,verified_prompt_observations=checked,
                         max_cpu_vs_recorded_loss_difference=max_loss_difference,paired_initializations_match=True),indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',default='runs/final');p.add_argument('--site',default='docs/data')
    a=p.parse_args();verify(a.root,a.site)

if __name__=='__main__':main()
