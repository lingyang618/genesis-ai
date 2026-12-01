"""Train-only vocabulary and contiguous holdout without cross-boundary windows."""
from dataclasses import dataclass
import torch

@dataclass
class Tokenizer:
    chars: str

    @classmethod
    def fit(cls, text):
        if not text: raise ValueError('Cannot fit an empty corpus')
        return cls(''.join(sorted(set(text))))

    def encode(self, text):
        lookup = {c:i for i,c in enumerate(self.chars)}
        try: return [lookup[c] for c in text]
        except KeyError as exc: raise ValueError(f'Unknown character: {exc.args[0]!r}') from exc

    def decode(self, tokens):
        return ''.join(self.chars[int(i)] for i in tokens)


def split_text(text, fraction=0.9):
    if not 0 < fraction < 1: raise ValueError('fraction must be between 0 and 1')
    cut = int(len(text) * fraction)
    if not cut or cut == len(text): raise ValueError('Both splits must be nonempty')
    return text[:cut], text[cut:]


def batch(data, context, size, generator):
    if context < 1 or size < 1 or len(data) <= context:
        raise ValueError('A batch requires positive sizes and context+1 tokens')
    starts = torch.randint(len(data)-context, (size,), generator=generator)
    offsets = starts[:,None]+torch.arange(context)[None,:]
    return data[offsets], data[offsets+1]
