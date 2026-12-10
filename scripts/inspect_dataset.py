"""Inspect real CSV headers / image labels before completing schema maps."""
import argparse
from pathlib import Path
from collections import Counter
import pandas as pd

p=argparse.ArgumentParser();p.add_argument('path');a=p.parse_args();root=Path(a.path)
if root.is_file():
    df=pd.read_csv(root);print('Columns:',list(df.columns));print('Rows:',len(df));print(df.head().to_string(index=False));print(df.describe(include='all').to_string())
else:
    counts=Counter(x.parent.name for x in root.rglob('*') if x.suffix.lower() in {'.jpg','.jpeg','.png','.bmp','.tif','.tiff'})
    for label,n in sorted(counts.items()):print(f'{label}: {n}')
