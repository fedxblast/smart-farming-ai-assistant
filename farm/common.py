import hashlib
import json
import math
import random
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else ROOT / p

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def seed_everything(seed=42):
    random.seed(seed); np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError: pass

def finite_number(value, name, low=None, high=None):
    value=float(value)
    if not math.isfinite(value) or (low is not None and value<low) or (high is not None and value>high):
        raise ValueError(f'{name} must be finite and within [{low}, {high}].')
    return value
