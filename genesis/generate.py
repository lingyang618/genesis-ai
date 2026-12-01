"""Generate locally from a trusted Genesis checkpoint; no API calls."""
import argparse
import torch
from .data import Tokenizer
from .model import Config,build_model
from .train import load_checkpoint, choose_device


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint'); p.add_argument('--prompt',default='ROMEO:\n')
    p.add_argument('--tokens',type=int,default=200); p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--temperature',type=float,default=.8); p.add_argument('--device',default='auto',choices=['auto','cpu','mps'])
    a=p.parse_args(); state=load_checkpoint(a.checkpoint)
    tok=Tokenizer(state['tokenizer']); device=choose_device(a.device)
    net=build_model(Config(**state['settings']['model'])).to(device).eval()
    net.load_state_dict(state['model'])
    x=torch.tensor([tok.encode(a.prompt)],device=device)
    result=net.generate(x,a.tokens,torch.Generator().manual_seed(a.seed),a.temperature)
    print(tok.decode(result[0].tolist()))

if __name__=='__main__': main()
