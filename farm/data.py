"""Audited image manifests. Splits precede augmentation and preprocessing."""
import csv
import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from .common import sha256, write_json

EXTENSIONS={'.jpg','.jpeg','.png','.bmp','.tif','.tiff','.webp'}

def grouped_split(df, seed=42, fractions=(.70,.15,.15)):
    """Stratify groups within each class; reject tiny or inconsistent classes."""
    if df.groupby('group_id').label.nunique().max()>1:
        raise ValueError('A group has multiple class labels; resolve annotations before splitting.')
    df=df.copy();rng=np.random.default_rng(seed);mapping={}
    for label, rows in df.groupby('label'):
        groups=sorted(rows.group_id.unique());rng.shuffle(groups);n=len(groups)
        if n<7: raise ValueError(f'{label}: need at least 7 independent groups; found {n}.')
        ntest=max(1,round(n*fractions[2]));nval=max(1,round(n*fractions[1]))
        for i,g in enumerate(groups):mapping[g]='test' if i<ntest else 'val' if i<ntest+nval else 'train'
    df['split']=df.group_id.map(mapping)
    audit_manifest(df)
    return df

def audit_manifest(df):
    required={'path','label','group_id','sha256','split'}
    if not required.issubset(df): raise ValueError(f'Missing columns: {required-set(df.columns)}')
    if df[list(required)].isna().any().any(): raise ValueError('Manifest has empty required fields.')
    if set(df.split)-{'train','val','test','external'}: raise ValueError('Unsupported split name.')
    for key in ['group_id','sha256']:
        if (df.groupby(key).split.nunique()>1).any(): raise ValueError(f'{key} leaks across splits.')
        if (df.groupby(key).label.nunique()>1).any(): raise ValueError(f'{key} has conflicting labels.')
    if len(df)!=len(df.path.unique()): raise ValueError('Duplicate paths in manifest.')

def prepare_images(root, output, groups=None, label_map=None, seed=42, source='user-supplied',external=False):
    root=Path(root).resolve();output=Path(output)
    mapping=json.loads(Path(label_map).read_text()) if label_map else None
    groupmap={}
    if groups:
        g=pd.read_csv(groups,dtype=str)
        if not {'path','group_id'}.issubset(g): raise ValueError('Group CSV needs path and group_id columns.')
        groupmap=dict(zip(g.path.str.replace('\\','/',regex=False),g.group_id))
    rows=[]; rejected=[];seen={}
    for p in sorted(root.rglob('*')):
        if p.suffix.lower() not in EXTENSIONS or not p.is_file():continue
        rel=p.relative_to(root).as_posix(); source_label=p.parent.name
        if mapping is not None and source_label not in mapping: continue
        label=mapping[source_label] if mapping is not None else source_label
        if label is None: continue
        try:
            with Image.open(p) as im:
                im=ImageOps.exif_transpose(im).convert('RGB'); im.load()
                if min(im.size)<32: raise ValueError('Image smaller than 32 pixels')
            digest=sha256(p)
            if digest in seen:
                if seen[digest]!=label: raise ValueError('Exact image duplicated under conflicting labels')
                rejected.append({'path':rel,'reason':'exact_duplicate'});continue
            seen[digest]=label
            # Unknown plant/session grouping is disclosed, never guessed from a UUID.
            group=groupmap.get(rel) if groups else digest
            if groups and not group: raise ValueError(f'No group mapping for {rel}')
            rows.append({'path':str(p),'label':label,'group_id':str(group),'sha256':digest,'source':source})
        except Exception as e:
            if 'conflicting labels' in str(e) or 'No group mapping' in str(e):raise
            rejected.append({'path':rel,'reason':str(e)})
    if not rows:raise ValueError('No valid images. Check root and exact label-map folder names.')
    df=pd.DataFrame(rows)
    if external:df['split']='external';audit_manifest(df)
    else:df=grouped_split(df,seed)
    output.parent.mkdir(parents=True,exist_ok=True);df.to_csv(output,index=False)
    write_json(output.with_suffix('.audit.json'),{'rows':len(df),'counts':{str(k):int(v) for k,v in df.groupby(['split','label']).size().items()},
        'rejected':rejected,'grouping':'explicit leaf/plant/session groups' if groups else 'exact-file groups only; near-duplicate and plant/session leakage require manual audit',
        'seed':seed,'source':source})
    return df

def read_manifest(path):
    df=pd.read_csv(path,dtype={'group_id':str});audit_manifest(df)
    base=Path(path).resolve().parent
    df['path']=df.path.map(lambda p:str(Path(p) if Path(p).is_absolute() else base/p))
    return df

def external_overlap_check(training, external):
    if set(training.sha256)&set(external.sha256):raise ValueError('External data overlaps training data by SHA256.')
