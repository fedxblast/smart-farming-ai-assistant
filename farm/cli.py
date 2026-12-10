"""Run with python -m farm.cli --help from the project directory."""
import argparse
import json
from pathlib import Path
from .common import write_json,resolve

def parser():
    p=argparse.ArgumentParser(description='SIH26180 iteration runner');s=p.add_subparsers(dest='command',required=True)
    s.add_parser('check')
    d=s.add_parser('prepare-images');d.add_argument('--root',required=True);d.add_argument('--out',required=True);d.add_argument('--groups');d.add_argument('--label-map');d.add_argument('--source',default='user supplied');d.add_argument('--external',action='store_true')
    d=s.add_parser('train-image');d.add_argument('--manifest',required=True);d.add_argument('--out',required=True);d.add_argument('--model',choices=['smallcnn','efficientnet_b0','mobilenet_v3_small'],default='efficientnet_b0');d.add_argument('--task',choices=['disease','nutrient'],default='disease')
    for name,default in [('epochs',20),('batch',32),('workers',0),('size',224),('patience',5)]:d.add_argument('--'+name,type=int,default=default)
    d.add_argument('--lr',type=float,default=.0001);d.add_argument('--device',default='auto');d.add_argument('--no-pretrained',action='store_true')
    d=s.add_parser('ensemble');d.add_argument('--first',required=True);d.add_argument('--second',required=True);d.add_argument('--out',required=True)
    d=s.add_parser('evaluate-image');d.add_argument('--artifact',required=True);d.add_argument('--manifest',required=True);d.add_argument('--out',required=True);d.add_argument('--split',choices=['val','test','external'],default='test');d.add_argument('--device',default='auto');d.add_argument('--training-manifest')
    d=s.add_parser('train-irrigation');d.add_argument('--csv',required=True);d.add_argument('--schema',required=True);d.add_argument('--out',default='artifacts/irrigation');d.add_argument('--rf-only',action='store_true')
    d=s.add_parser('evaluate-irrigation');d.add_argument('--artifact',default='artifacts/irrigation');d.add_argument('--out',default='artifacts/irrigation/test.json')
    d=s.add_parser('fetch-weather');d.add_argument('--latitude',required=True,type=float);d.add_argument('--longitude',required=True,type=float);d.add_argument('--start',required=True);d.add_argument('--end',required=True);d.add_argument('--out',default='data/weather.csv')
    d=s.add_parser('train-weather');d.add_argument('--csv',required=True);d.add_argument('--out',default='artifacts/weather')
    d=s.add_parser('evaluate-weather');d.add_argument('--artifact',default='artifacts/weather');d.add_argument('--out',default='artifacts/weather/test.json')
    d=s.add_parser('convert-voc');d.add_argument('--manifest',required=True);d.add_argument('--classes',required=True);d.add_argument('--out',default='data/pests_yolo')
    d=s.add_parser('train-pests');d.add_argument('--data',required=True);d.add_argument('--out',default='artifacts/pest');d.add_argument('--epochs',type=int,default=50);d.add_argument('--batch',type=int,default=8);d.add_argument('--device',default='0')
    d=s.add_parser('evaluate-pests');d.add_argument('--artifact',default='artifacts/pest');d.add_argument('--data',required=True);d.add_argument('--device',default='0')
    d=s.add_parser('report');d.add_argument('--leaf');d.add_argument('--pest');d.add_argument('--sensors');d.add_argument('--soil-unit');d.add_argument('--weather');d.add_argument('--iteration',type=int,default=9);d.add_argument('--out',default='artifacts/latest_report.json')
    return p

def main():
    a=parser().parse_args();c=a.command
    if c=='check':
        import platform,importlib.metadata
        import torch
        import torchvision
        result={'python':platform.python_version(),'torch':str(torch.__version__),'torchvision':torchvision.__version__,
                'cuda_available':torch.cuda.is_available(),'cuda_runtime':torch.version.cuda,
                'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
        write_json(resolve('artifacts/environment.json'),result)
    elif c=='prepare-images':
        from .data import prepare_images
        df=prepare_images(a.root,a.out,a.groups,a.label_map,source=a.source,external=a.external);result={'rows':len(df),'manifest':a.out}
    elif c=='train-image':
        from .vision import train_image
        result=train_image(a.manifest,a.out,a.model,a.task,a.epochs,a.batch,a.lr,a.workers,a.device,size=a.size,pretrained=not a.no_pretrained,patience=a.patience)
    elif c=='ensemble':
        from .vision import fit_ensemble
        result=fit_ensemble(a.first,a.second,a.out)
    elif c=='evaluate-image':
        from .vision import evaluate_image
        result=evaluate_image(a.artifact,a.manifest,a.out,a.split,a.device,a.training_manifest)
    elif c=='train-irrigation':
        from .tabular import train_irrigation
        result=train_irrigation(a.csv,a.schema,a.out,not a.rf_only)
    elif c=='evaluate-irrigation':
        from .tabular import evaluate_irrigation
        result=evaluate_irrigation(a.artifact,a.out)
    elif c=='fetch-weather':
        from .weather import fetch_history
        result={'rows':len(fetch_history(a.latitude,a.longitude,a.start,a.end,a.out)),'csv':a.out}
    elif c=='train-weather':
        from .weather import train_weather
        result=train_weather(a.csv,a.out)
    elif c=='evaluate-weather':
        from .weather import evaluate_weather
        result=evaluate_weather(a.artifact,a.out)
    elif c=='convert-voc':
        from .pests import convert_voc
        result=convert_voc(a.manifest,a.classes,a.out)
    elif c=='train-pests':
        from .pests import train_pests
        result={'weights':train_pests(a.data,a.out,a.epochs,a.batch,a.device)}
    elif c=='evaluate-pests':
        from .pests import evaluate_pests
        result=evaluate_pests(a.artifact,a.data,a.device)
    else:
        from .engine import FarmAssistant
        from .common import read_json
        result=FarmAssistant(iteration=a.iteration).assess(leaf=a.leaf,pest=a.pest,sensors=read_json(a.sensors) if a.sensors else None,soil_unit=a.soil_unit,weather_history=a.weather)
        write_json(a.out,result)
    print(json.dumps(result,indent=2,allow_nan=False))

if __name__=='__main__':main()
