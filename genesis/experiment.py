"""Run the predeclared three-seed paired experiment sequentially."""
import argparse
import json
from pathlib import Path
import time
from .model import Config
from .train import run, write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',choices=['auto','mps','cpu'],default='auto')
    p.add_argument('--steps',type=int,default=1200)
    p.add_argument('--root',default='runs/final')
    a=p.parse_args()
    started=time.perf_counter()
    # Preflight every output before touching any config or starting training.
    for seed in (17,42,123):
        for variant in ('full','local','bigram'):
            out=Path(a.root)/f'{variant}-seed-{seed}'
            if out.exists() and any(out.iterdir()):
                raise ValueError(f'{out} already exists: use a new root or resume individual runs')
    results=[]
    for seed in (17,42,123):
        for variant in ('full','local','bigram'):
            name=f'{variant}-seed-{seed}'
            options=dict(data='data/shakespeare.txt',model=dict(vocab_size=65,context=64,width=128,layers=2,heads=4,
                local_window=8 if variant=='local' else None,kind='bigram' if variant=='bigram' else 'transformer'),
                seed=seed,batch_size=16,steps=a.steps,eval_every=150,eval_batches=8,
                learning_rate=0.03 if variant=='bigram' else 0.001,device=a.device,threads=4,sample_tokens=96)
            cfg=Path('configs')/f'{name}.json'
            out=Path(a.root)/name
            # Canonical configs are immutable; each run also owns its actual config.
            if not cfg.exists(): write_json(cfg,options)
            write_json(out/'config.json',options)
            options['model']=Config(**options['model'])
            results.append(run(out,**options))
    write_json(Path(a.root)/'execution.json',dict(wall_seconds=time.perf_counter()-started,runs=[r['id'] for r in results]))

if __name__=='__main__': main()
