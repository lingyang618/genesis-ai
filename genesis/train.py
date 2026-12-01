"""Reproducible training with separate batch/evaluation/sampling RNG streams."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import time
import torch
from torch.nn import functional as F
from .data import Tokenizer, split_text, batch
from .model import Config, build_model

PROMPTS = ['ROMEO:\n', 'To be, or not to be']


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    temp.replace(path)


def load_checkpoint(path):
    # Do not load arbitrary pickle objects. Checkpoints contain tensors/primitives only.
    return torch.load(path,map_location='cpu',weights_only=True)


def choose_device(requested='auto'):
    if requested=='auto': return 'mps' if torch.backends.mps.is_available() else 'cpu'
    if requested not in ('mps','cpu'): raise ValueError('device must be auto, cpu or mps')
    if requested=='mps' and not torch.backends.mps.is_available(): raise ValueError('MPS is unavailable in this process')
    return requested


def synchronize(device):
    if device=='mps': torch.mps.synchronize()


def eval_starts(length,context,count):
    if length<=context: raise ValueError('Split is shorter than one target window')
    return torch.linspace(0,length-context-1,count).long()


@torch.no_grad()
def evaluate(model, data, context, batch_size, eval_batches, device):
    model.eval()
    starts=eval_starts(len(data),context,batch_size*eval_batches)
    total=0.0
    for s in starts.split(batch_size):
        offsets=s[:,None]+torch.arange(context)[None,:]
        logits,_=model(data[offsets].to(device))
        total+=F.cross_entropy(logits.reshape(-1,logits.shape[-1]),data[offsets+1].reshape(-1).to(device),reduction='sum').item()
    return total/(len(starts)*context)


def source_hashes():
    return {str(p):digest(p) for p in [Path('genesis')/name for name in ('__init__.py','data.py','model.py','train.py')]}


def run(out, *, data, model, seed=42, batch_size=16, steps=600, eval_every=100,
        eval_batches=8, learning_rate=0.001, device='auto', threads=4,
        sample_tokens=96, prompts=None, resume=None):
    if min(batch_size,eval_every,eval_batches,threads)<1 or steps<0 or learning_rate<=0 or sample_tokens<0:
        raise ValueError('Invalid training budget or hyperparameters')
    device=choose_device(device)
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    if device=='cpu': torch.use_deterministic_algorithms(True)
    else: torch.use_deterministic_algorithms(False)  # MPS is not claimed bitwise reproducible.
    raw=Path(data).read_bytes()
    text=raw.decode('utf-8')
    train_text,val_text=split_text(text)
    tok=Tokenizer.fit(train_text)
    if model.vocab_size!=len(tok.chars): raise ValueError('Configured vocabulary does not match train-only vocabulary')
    train=torch.tensor(tok.encode(train_text),dtype=torch.long)
    val=torch.tensor(tok.encode(val_text),dtype=torch.long)
    eval_starts(len(train),model.context,batch_size*eval_batches)
    eval_starts(len(val),model.context,batch_size*eval_batches)
    prompts=PROMPTS if prompts is None else prompts
    for p in prompts:
        if not p: raise ValueError('Prompts must be nonempty')
        tok.encode(p)
    settings=dict(model=asdict(model),seed=seed,batch_size=batch_size,eval_every=eval_every,
                  eval_batches=eval_batches,learning_rate=learning_rate,device=device,
                  threads=threads,sample_tokens=sample_tokens,prompts=prompts,
                  corpus_sha256=hashlib.sha256(raw).hexdigest(),split_fraction=0.9,
                  weight_decay=0.01,gradient_clip=1.0,temperature=0.8)
    net=build_model(model).to(device)
    optimizer=torch.optim.AdamW(net.parameters(),lr=learning_rate,weight_decay=0.01)
    rng=torch.Generator().manual_seed(seed+1000)
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    history=[]; start=0; prior_seconds=0.0
    if resume is not None:
        saved=load_checkpoint(resume)
        if saved['settings']!=settings: raise ValueError('Resume configuration or corpus mismatch')
        if saved['code_hashes']!=source_hashes(): raise ValueError('Source changed since checkpoint; use the original source to resume')
        if steps<saved['step']: raise ValueError('Requested steps precede checkpoint')
        net.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer'])
        for state in optimizer.state.values():
            for k,v in state.items():
                if torch.is_tensor(v) and k!='step': state[k]=v.to(device)
        rng.set_state(saved['batch_rng']); torch.set_rng_state(saved['torch_rng'])
        history=saved['history']; start=saved['step']; prior_seconds=saved['elapsed_seconds']
    elif (out/'result.json').exists():
        raise ValueError('Output already exists; use a new directory or --resume')
    environment=dict(python=platform.python_version(),torch=str(torch.__version__),platform=platform.platform(),
                     machine=platform.machine(),mps_built=torch.backends.mps.is_built(),mps_available=torch.backends.mps.is_available())
    dataset=dict(characters=len(text),train_characters=len(train),validation_characters=len(val),
                 vocabulary=tok.chars,validation_unknown_characters=0,
                 train_sha256=hashlib.sha256(train_text.encode()).hexdigest(),
                 validation_sha256=hashlib.sha256(val_text.encode()).hexdigest(),
                 eval_window_starts={name:eval_starts(len(d),model.context,batch_size*eval_batches).tolist() for name,d in [('train',train),('validation',val)]},
                 eval_tokens_per_split=batch_size*eval_batches*model.context)
    hashes=source_hashes()
    initial_hash=hashlib.sha256(b''.join(bytes(p.detach().cpu().contiguous().view(torch.uint8).flatten().tolist()) for p in net.parameters())).hexdigest()
    if resume is not None: initial_hash=saved['initial_parameter_sha256']
    synchronize(device); began=time.perf_counter()
    created=datetime.now(timezone.utc).isoformat()
    result=dict(format_version=1,id=out.name,settings=settings,environment=environment,dataset=dataset,
                code_hashes=hashes,initial_parameter_sha256=initial_hash,
                parameters=sum(p.numel() for p in net.parameters()),steps=start,tokens_seen=start*batch_size*model.context,
                elapsed_seconds=prior_seconds,created_utc=created,history=history)
    def snapshot(step):
        nonlocal result
        train_loss=evaluate(net,train,model.context,batch_size,eval_batches,device)
        val_loss=evaluate(net,val,model.context,batch_size,eval_batches,device)
        samples=[]
        for i,prompt in enumerate(prompts):
            g=torch.Generator().manual_seed(2026+i)
            idx=torch.tensor([tok.encode(prompt)],device=device)
            generated=net.generate(idx,sample_tokens,g,temperature=0.8)
            samples.append(dict(prompt=prompt,text=tok.decode(generated[0].tolist()),sample_seed=2026+i,temperature=0.8))
        synchronize(device)
        elapsed=prior_seconds+time.perf_counter()-began
        history.append(dict(step=step,tokens=step*batch_size*model.context,train_loss=train_loss,
                            val_loss=val_loss,bits_per_character=val_loss/math.log(2),
                            perplexity=math.exp(val_loss),elapsed_seconds=elapsed,samples=samples))
        state=dict(format_version=1,step=step,model=net.state_dict(),optimizer=optimizer.state_dict(),
                   batch_rng=rng.get_state(),torch_rng=torch.get_rng_state(),settings=settings,
                   tokenizer=tok.chars,history=history,elapsed_seconds=elapsed,code_hashes=hashes,
                   initial_parameter_sha256=initial_hash)
        path=out/f'step-{step:06d}.pt'; temp=path.with_suffix('.tmp')
        torch.save(state,temp); temp.replace(path)
        result=dict(format_version=1,id=out.name,settings=settings,environment=environment,dataset=dataset,
                    code_hashes=hashes,initial_parameter_sha256=initial_hash,
                    parameters=sum(p.numel() for p in net.parameters()),steps=step,tokens_seen=step*batch_size*model.context,
                    elapsed_seconds=elapsed,created_utc=created,history=history)
        write_json(out/'result.json',result)
        print(json.dumps(dict(run=out.name,step=step,train=round(train_loss,5),validation=round(val_loss,5),seconds=round(elapsed,2))),flush=True)
    if not history: snapshot(0)
    for step in range(start+1,steps+1):
        net.train()
        x,y=batch(train,model.context,batch_size,rng)
        logits,_=net(x.to(device))
        loss=F.cross_entropy(logits.reshape(-1,model.vocab_size),y.reshape(-1).to(device))
        if not torch.isfinite(loss): raise RuntimeError('Nonfinite training loss')
        optimizer.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.0)
        optimizer.step()
        if step%eval_every==0 or step==steps: snapshot(step)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True)
    parser.add_argument('--out',required=True)
    parser.add_argument('--resume')
    parser.add_argument('--device',choices=['auto','cpu','mps'])
    args=parser.parse_args()
    options=json.loads(Path(args.config).read_text())
    options['model']=Config(**options['model'])
    if args.device: options['device']=args.device
    run(args.out,resume=args.resume,**options)

if __name__=='__main__': main()
