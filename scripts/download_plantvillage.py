"""Resumable tomato-only download, using author-provided splits and leaf mapping.

Default: complete tomato subset. --limit-per-class is only a small smoke run.
Run from the project root with: python scripts/download_plantvillage.py
"""
import argparse
import concurrent.futures
import hashlib
import json
import random
import sys
import urllib.parse
import urllib.request
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
from farm.common import sha256,write_json
from farm.data import audit_manifest
from PIL import Image

AUTHOR='https://huggingface.co/datasets/mohanty/PlantVillage/resolve/main'
RAW='https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/'

def download(url,path):
    path=Path(path)
    if path.exists() and path.stat().st_size:return path
    path.parent.mkdir(parents=True,exist_ok=True)
    req=urllib.request.Request(url,headers={'User-Agent':'SIH26180-research-project'})
    with urllib.request.urlopen(req,timeout=45) as r:body=r.read()
    tmp=path.with_suffix(path.suffix+'.partial');tmp.write_bytes(body);tmp.replace(path)
    return path

def leaf_id(filename,label,mapping):
    identifier=filename.replace('_final_masked','').split('___')[-1].split('copy')[0]
    identifier=Path(identifier.strip()).stem.lower().strip()
    suggestions=mapping.get(identifier,[])
    if len(suggestions)==1:return str(suggestions[0]),True
    matches=[s for s in suggestions if label in s]
    if len(matches)==1:return str(matches[0]),True
    return label+'::fallback::'+identifier,False

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='data/plantvillage');p.add_argument('--manifest',default='data/disease.csv');p.add_argument('--limit-per-class',type=int,default=0);p.add_argument('--workers',type=int,default=6);a=p.parse_args()
    root=Path(a.out).resolve();meta=root/'provenance';meta.mkdir(parents=True,exist_ok=True)
    mapping=json.loads(download(AUTHOR+'/leaf_grouping/leaf-map.json',meta/'leaf-map.json').read_text())
    grouped={};rng=random.Random(42)
    for split in ['train','test']:
        text=download(AUTHOR+f'/splits/color_{split}.txt',meta/f'color_{split}.txt').read_text()
        for rel in text.splitlines():
            parts=rel.strip().split('/')
            if len(parts)!=4 or parts[:2]!=['raw','color'] or not parts[2].startswith('Tomato___'):continue
            group,known=leaf_id(parts[3],parts[2],mapping)
            grouped.setdefault((parts[2],split),[]).append({'relative':rel.strip(),'label':parts[2],'split':split,'group_id':group,'mapped_leaf':known})
    if not grouped:raise RuntimeError('Author split files contained no tomato entries; inspect the source format.')
    selected=[]
    for (label,split),rows in sorted(grouped.items()):
        rng.shuffle(rows)
        if a.limit_per_class:
            limit=max(7,int(a.limit_per_class*(.8 if split=='train' else .2)))
            # Select whole leaf groups, not partial images of a repeated leaf.
            groups=[]
            for row in rows:
                if row['group_id'] not in groups:groups.append(row['group_id'])
            keep=set(groups[:limit]);rows=[r for r in rows if r['group_id'] in keep]
        if split=='train':
            groups=sorted({r['group_id'] for r in rows});rng.shuffle(groups)
            validation=set(groups[:max(1,round(.2*len(groups)))])
            for row in rows:
                if row['group_id'] in validation:row['split']='val'
        selected.extend(rows)
    def worker(row):
        path=download(RAW+urllib.parse.quote(row['relative'],safe='/'),root/row['relative'])
        with Image.open(path) as im:im.verify()
        return {**row,'path':str(path),'sha256':sha256(path),'source':'PlantVillage author color split'}
    results=[];errors=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
        futures={pool.submit(worker,row):row for row in selected}
        for fut in concurrent.futures.as_completed(futures):
            try:results.append(fut.result())
            except Exception as e:errors.append({'path':futures[fut]['relative'],'error':str(e)})
            if (len(results)+len(errors))%100==0:print(f'{len(results)} downloaded, {len(errors)} failed',flush=True)
    write_json(meta/'download_status.json',{'complete':not errors,'limited_smoke_subset':bool(a.limit_per_class),'errors':errors})
    if errors:raise RuntimeError(f'{len(errors)} downloads failed. Re-run to resume; no complete manifest was written.')
    df=pd.DataFrame(results).sort_values(['split','label','path']).reset_index(drop=True)
    # Duplicates within one split are removable; cross-split conflicts fail audit.
    audit_manifest(df);df=df.drop_duplicates('sha256');audit_manifest(df)
    out=Path(a.manifest);out.parent.mkdir(parents=True,exist_ok=True);df.to_csv(out,index=False)
    write_json(out.with_suffix('.audit.json'),{'n':len(df),'counts':{str(k):int(v) for k,v in df.groupby(['split','label']).size().items()},
        'split':'author test retained; grouped validation from author training',
        'limited_smoke_subset':bool(a.limit_per_class),'leaf_map_fallbacks':int((~df.mapped_leaf).sum()),
        'source':'https://github.com/spMohanty/PlantVillage-Dataset','license_note':'Retain author dataset license and attribution; see original dataset card.'})
    print(f'Saved {len(df)} images to {out}',flush=True)

if __name__=='__main__':main()
