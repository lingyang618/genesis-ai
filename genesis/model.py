"""Small pre-norm decoder; explicit attention keeps every weight inspectable."""
from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F

@dataclass
class Config:
    vocab_size: int
    context: int = 64
    width: int = 128
    layers: int = 2
    heads: int = 4
    local_window: int | None = None
    kind: str = 'transformer'

    def __post_init__(self):
        if min(self.vocab_size,self.context,self.width,self.layers,self.heads)<1:
            raise ValueError('All dimensions must be positive')
        if self.width % self.heads: raise ValueError('width must be divisible by heads')
        if self.local_window is not None and not 1<=self.local_window<=self.context:
            raise ValueError('local_window must be in [1, context]')
        if self.kind not in ('transformer','bigram'): raise ValueError('Unknown model kind')

class Attention(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.heads=c.heads
        self.qkv=nn.Linear(c.width,3*c.width)
        self.proj=nn.Linear(c.width,c.width)
        pos=torch.arange(c.context)
        distance=pos[:,None]-pos[None,:]
        mask=distance>=0
        if c.local_window is not None: mask &= distance<c.local_window
        self.register_buffer('mask',mask,persistent=False)

    def forward(self,x):
        b,t,d=x.shape
        q,k,v=self.qkv(x).reshape(b,t,3,self.heads,d//self.heads).permute(2,0,3,1,4).unbind(0)
        scores=(q@k.transpose(-2,-1))/math.sqrt(d//self.heads)
        weights=scores.masked_fill(~self.mask[:t,:t],float('-inf')).softmax(-1)
        values=(weights@v).transpose(1,2).contiguous().reshape(b,t,d)
        return self.proj(values),weights

class Block(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.ln1=nn.LayerNorm(c.width)
        self.attention=Attention(c)
        self.ln2=nn.LayerNorm(c.width)
        self.ff=nn.Sequential(nn.Linear(c.width,4*c.width),nn.GELU(),nn.Linear(4*c.width,c.width))

    def forward(self,x):
        a,w=self.attention(self.ln1(x))
        x=x+a
        return x+self.ff(self.ln2(x)),w

class GenerationMixin:
    @torch.no_grad()
    def generate(self,idx,new_tokens,generator,temperature=0.8):
        if temperature<=0 or new_tokens<0 or idx.shape[1]==0:
            raise ValueError('Use a nonempty prompt, nonnegative length, positive temperature')
        for _ in range(new_tokens):
            logits,_=self(idx[:,-self.config.context:])
            # CPU sampling gives an isolated, checkpointable RNG on CPU and MPS.
            probabilities=F.softmax(logits[:,-1,:]/temperature,-1).cpu()
            token=torch.multinomial(probabilities,1,generator=generator).to(idx.device)
            idx=torch.cat((idx,token),dim=1)
        return idx

class Transformer(nn.Module,GenerationMixin):
    def __init__(self,c):
        super().__init__()
        self.config=c
        self.token=nn.Embedding(c.vocab_size,c.width)
        self.position=nn.Embedding(c.context,c.width)
        self.blocks=nn.ModuleList([Block(c) for _ in range(c.layers)])
        self.norm=nn.LayerNorm(c.width)
        self.output=nn.Linear(c.width,c.vocab_size,bias=False)
        self.apply(self._init)

    @staticmethod
    def _init(module):
        if isinstance(module,(nn.Linear,nn.Embedding)):
            nn.init.normal_(module.weight,mean=0,std=0.02)
            if isinstance(module,nn.Linear) and module.bias is not None: nn.init.zeros_(module.bias)

    def forward(self,idx,return_attention=False):
        if idx.ndim!=2 or not 0<idx.shape[1]<=self.config.context:
            raise ValueError('Input must be (batch, time) within context length')
        x=self.token(idx)+self.position(torch.arange(idx.shape[1],device=idx.device))
        attention=[]
        for block in self.blocks:
            x,w=block(x)
            if return_attention: attention.append(w)
        return self.output(self.norm(x)),attention

class Bigram(nn.Module,GenerationMixin):
    """Learnable V x V logits: only the current character predicts the next."""
    def __init__(self,c):
        super().__init__()
        self.config=c
        self.table=nn.Embedding(c.vocab_size,c.vocab_size)
        nn.init.zeros_(self.table.weight)

    def forward(self,idx,return_attention=False):
        return self.table(idx),[]


def build_model(c):
    return Bigram(c) if c.kind=='bigram' else Transformer(c)
