"""Export recorded metrics and actual checkpoint activations for a static site."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import statistics
import torch
from .data import Tokenizer
from .model import Config, build_model
from .train import digest, load_checkpoint, write_json


def summarize(runs):
    groups={}
    for name in ('full','local','bigram'):
        selected=[r for r in runs if r['id'].startswith(name+'-')]
        values=[r['history'][-1]['val_loss'] for r in selected]
        if not values: raise ValueError(f'Missing group: {name}')
        groups[name]=dict(n=len(values),mean_val_loss=statistics.mean(values),
                          sample_sd=statistics.stdev(values) if len(values)>1 else None,
                          parameters=selected[0]['parameters'],tokens_per_run=selected[0]['tokens_seen'],
                          total_seconds=sum(r['elapsed_seconds'] for r in selected),values=values)
    full={r['settings']['seed']:r['history'][-1]['val_loss'] for r in runs if r['id'].startswith('full-')}
    local={r['settings']['seed']:r['history'][-1]['val_loss'] for r in runs if r['id'].startswith('local-')}
    if set(full)!=set(local): raise ValueError('Unpaired seeds')
    deltas=[local[s]-full[s] for s in sorted(full)]
    return dict(groups=groups,paired_seeds=sorted(full),paired_local_minus_full=deltas,
                paired_mean=statistics.mean(deltas),paired_sample_sd=statistics.stdev(deltas) if len(deltas)>1 else None)


@torch.no_grad()
def observation(net,tok,prompt):
    ids=torch.tensor([tok.encode(prompt)],dtype=torch.long)
    logits,attention=net(ids,return_attention=True)
    probabilities=logits[0,-1].softmax(-1)
    # Round only at JSON export, never during training or metric computation.
    def rounded(tensor):
        return (tensor.double()*1e7).round().div(1e7).tolist()
    return dict(prompt=prompt,tokens=list(prompt),next_probabilities=rounded(probabilities),
                attention=[rounded(a[0]) for a in attention],
                probability_temperature=1.0,activation_device='cpu')


def export(root='runs/final',destination='docs/data'):
    torch.set_num_threads(1)
    root=Path(root); destination=Path(destination)
    all_runs=[]; index=[]; artifacts={}
    for directory in sorted(root.iterdir()):
        if not directory.is_dir() or not (directory/'result.json').exists(): continue
        result=json.loads((directory/'result.json').read_text())
        exported=json.loads(json.dumps(result))
        tok=Tokenizer(result['dataset']['vocabulary'])
        cfg=Config(**result['settings']['model'])
        net=build_model(cfg).eval()
        for stage in exported['history']:
            checkpoint=directory/f"step-{stage['step']:06d}.pt"
            saved=load_checkpoint(checkpoint)
            if saved['step']!=stage['step'] or saved['settings']!=result['settings']:
                raise ValueError('Checkpoint/config mismatch')
            net.load_state_dict(saved['model'])
            stage['observations']=[observation(net,tok,s['prompt']) for s in stage['samples']]
            stage['checkpoint_sha256']=digest(checkpoint)
            artifacts[str(checkpoint)]=stage['checkpoint_sha256']
        target=destination/'runs'/f'{directory.name}.json'
        write_json(target,exported)
        index.append(dict(id=result['id'],seed=result['settings']['seed'],variant=result['id'].split('-')[0],
                          file=f'runs/{directory.name}.json',sha256=digest(target),final_val_loss=result['history'][-1]['val_loss'],device=result['settings']['device']))
        # Also retain unmodified raw metrics/config/environment beside presentation data.
        rawtarget=destination/'raw'/f'{directory.name}.json'
        write_json(rawtarget,result)
        artifacts[str(rawtarget)]=digest(rawtarget)
        all_runs.append(result)
    if not all_runs: raise ValueError('No completed runs')
    meta=dict(format_version=1,title='Genesis — Birth of an AI',runs=index,summary=summarize(all_runs),
              corpus=json.loads(Path('data/provenance.json').read_text()),
              checkpoint_files=artifacts,attention_notice='Actual CPU activations from saved checkpoint weights. Training device recorded per run. Fixed prompts only; no browser inference.',
              execution=json.loads((root/'execution.json').read_text()) if (root/'execution.json').exists() else None)
    write_json(destination/'manifest.json',meta)
    print(f'Exported {len(index)} runs to {destination}')
    return meta


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',default='runs/final'); p.add_argument('--destination',default='docs/data')
    a=p.parse_args(); export(a.root,a.destination)

if __name__=='__main__': main()
