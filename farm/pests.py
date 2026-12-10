"""Pest detection uses trained detection weights, never a generic COCO demo."""
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET
import pandas as pd
import yaml
from PIL import Image
from .common import read_json,write_json,sha256
from .data import audit_manifest

def convert_voc(manifest,classes_file,out):
    """Manifest: path,xml,split,group_id; explicit ordered class-name JSON list."""
    df=pd.read_csv(manifest,dtype=str);classes=read_json(classes_file)
    if not isinstance(classes,list) or len(set(classes))!=len(classes) or not classes:raise ValueError('Classes must be a unique ordered JSON list.')
    if not {'path','xml','split','group_id'}.issubset(df):raise ValueError('VOC manifest needs path, xml, split and group_id.')
    if set(df.split)!={'train','val','test'}:raise ValueError('Supply explicit train, val and test splits.')
    base=Path(manifest).resolve().parent
    for col in ['path','xml']:df[col]=df[col].map(lambda x:str(Path(x) if Path(x).is_absolute() else base/x))
    if df.group_id.isna().any():raise ValueError('Every detection image needs a group id.')
    df['sha256']=df.path.map(sha256)
    for key in ['group_id','sha256']:
        if (df.groupby(key).split.nunique()>1).any():raise ValueError(f'Detection {key} leaks across splits.')
    if df.sha256.duplicated().any():raise ValueError('Remove exact duplicate detection images before conversion.')
    out=Path(out).resolve();counts={}
    for i,row in df.iterrows():
        with Image.open(row.path) as im:w,h=im.size
        tree=ET.parse(row.xml);size=tree.find('size')
        if size is not None and (int(size.findtext('width'))!=w or int(size.findtext('height'))!=h):raise ValueError(f'VOC dimensions disagree: {row.xml}')
        labels=[]
        for obj in tree.findall('object'):
            name=obj.findtext('name')
            if name not in classes:raise ValueError(f'Unknown annotation label {name!r}; supply an exact class list.')
            box=obj.find('bndbox');x1,y1,x2,y2=[float(box.findtext(k)) for k in ['xmin','ymin','xmax','ymax']]
            # VOC coordinates are 1-based inclusive, converted to pixel edges.
            x1-=1;y1-=1
            if not 0<=x1<x2<=w or not 0<=y1<y2<=h:raise ValueError(f'Invalid box in {row.xml}')
            labels.append(f'{classes.index(name)} {(x1+x2)/(2*w):.7f} {(y1+y2)/(2*h):.7f} {(x2-x1)/w:.7f} {(y2-y1)/h:.7f}')
        name=f'{i:07d}_{row.sha256[:12]}'
        images=out/'images'/row.split;txt=out/'labels'/row.split;images.mkdir(parents=True,exist_ok=True);txt.mkdir(parents=True,exist_ok=True)
        shutil.copy2(row.path,images/(name+Path(row.path).suffix.lower()))
        (txt/(name+'.txt')).write_text('\n'.join(labels),encoding='utf-8')
        counts[row.split]=counts.get(row.split,0)+1
    spec={'path':str(out),'train':'images/train','val':'images/val','test':'images/test','names':dict(enumerate(classes))}
    (out/'data.yaml').write_text(yaml.safe_dump(spec,sort_keys=False),encoding='utf-8')
    write_json(out/'audit.json',{'counts':counts,'classes':classes,'coordinate_convention':'Pascal VOC 1-based inclusive','manifest_sha256':sha256(manifest)})
    return spec

def train_pests(data_yaml,out,epochs=50,batch=8,device='0'):
    from ultralytics import YOLO
    data=Path(data_yaml).resolve();spec=yaml.safe_load(data.read_text())
    if not {'train','val','test','names'}.issubset(spec):raise ValueError('Detection YAML must define train, val, test and names.')
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    model=YOLO('yolo11n.pt')
    model.train(data=str(data),epochs=epochs,batch=batch,imgsz=640,device=device,seed=42,project=str(out/'runs'),name='train',exist_ok=False,patience=10)
    best=Path(model.trainer.best)
    shutil.copy2(best,out/'best.pt')
    trained=YOLO(str(out/'best.pt'));result=trained.val(data=str(data),split='val',device=device)
    write_json(out/'metadata.json',{'model':'YOLO11n fine-tuned pest detector','training_completed':True,'task':'pest',
        'labels':trained.names,'scope':'general pests; tomato-specific field validation pending',
        'dataset_yaml':str(data),'threshold':.35})
    write_json(out/'validation.json',{k:float(v) for k,v in result.results_dict.items()})
    return str(out/'best.pt')

def evaluate_pests(directory,data_yaml,device='0'):
    from ultralytics import YOLO
    directory=Path(directory)
    result=YOLO(str(directory/'best.pt')).val(data=str(Path(data_yaml).resolve()),split='test',device=device)
    report={k:float(v) for k,v in result.results_dict.items()};write_json(directory/'test.json',report);return report

class PestPredictor:
    def __init__(self,directory):
        from ultralytics import YOLO
        p=Path(directory);self.meta=read_json(p/'metadata.json')
        if not self.meta.get('training_completed'):raise ValueError('Pest model has not been fine-tuned.')
        self.model=YOLO(str(p/'best.pt'))
    def predict(self,image):
        from .vision import decode
        result=self.model.predict(decode(image),conf=self.meta['threshold'],verbose=False)[0]
        boxes=[]
        for box in result.boxes:
            boxes.append({'label':result.names[int(box.cls[0])],'confidence':float(box.conf[0]),'xyxy':box.xyxy[0].cpu().tolist()})
        return {'status':'ok','detections':boxes,'model':self.meta['model'],'note':'No detection does not establish absence of pests. '+self.meta['scope']}
