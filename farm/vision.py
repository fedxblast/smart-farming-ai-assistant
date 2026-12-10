"""CNN training, validation calibration, inference and attribution."""
import copy
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from PIL import Image, ImageOps
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from .common import read_json, write_json, seed_everything, sha256
from .data import read_manifest, external_overlap_check
from .metrics import classification_metrics, save_metrics

MEAN=[.485,.456,.406];STD=[.229,.224,.225]

def device_for(request='auto'):
    if request=='auto':return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if request.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA is unavailable. Install the correct PyTorch CUDA build and NVIDIA driver.')
    return torch.device(request)

def transform(training=False, size=224):
    ops=[transforms.Resize((size,size))]
    if training:ops += [transforms.RandomHorizontalFlip(),transforms.RandomVerticalFlip(),transforms.RandomRotation(15)]
    return transforms.Compose(ops+[transforms.ToTensor(),transforms.Normalize(MEAN,STD)])

def decode(image):
    if not isinstance(image,Image.Image): image=Image.open(image)
    image=ImageOps.exif_transpose(image).convert('RGB')
    image.load()
    if min(image.size)<32:raise ValueError('Use an image at least 32 pixels across.')
    return image

class SmallCNN(nn.Module):
    def __init__(self,classes):
        super().__init__(); layers=[];channels=3
        for width in [32,64,128]:
            layers += [nn.Conv2d(channels,width,3,padding=1),nn.BatchNorm2d(width),nn.ReLU(),nn.MaxPool2d(2)]
            channels=width
        self.features=nn.Sequential(*layers)
        self.pool=nn.AdaptiveAvgPool2d(1)
        self.classifier=nn.Sequential(nn.Dropout(.3),nn.Linear(128,classes))
    def forward(self,x):return self.classifier(self.pool(self.features(x)).flatten(1))

def build_model(name,classes,pretrained=True):
    if name=='smallcnn':return SmallCNN(classes)
    if name=='efficientnet_b0':
        m=models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
    elif name=='mobilenet_v3_small':
        m=models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
    else:raise ValueError(f'Unknown model: {name}')
    last=m.classifier[-1];m.classifier[-1]=nn.Linear(last.in_features,classes)
    return m

class ManifestDataset(Dataset):
    def __init__(self,df,labels,training=False,size=224):
        self.df=df.reset_index(drop=True);self.labels={s:i for i,s in enumerate(labels)};self.tf=transform(training,size)
    def __len__(self):return len(self.df)
    def __getitem__(self,i):
        row=self.df.iloc[i]
        with Image.open(row.path) as im:x=self.tf(decode(im))
        return x,self.labels[row.label]

def logits_for(model,loader,device):
    model.eval();logits=[];truth=[]
    with torch.inference_mode():
        for x,y in loader:
            logits.append(model(x.to(device)).float().cpu().numpy());truth.append(y.numpy())
    if not logits:raise ValueError('Empty evaluation split.')
    return np.concatenate(logits).astype(np.float64),np.concatenate(truth)

def train_image(manifest,out,model_name='efficientnet_b0',task='disease',epochs=20,batch=32,
                lr=.0001,workers=0,device='auto',seed=42,size=224,pretrained=True,patience=5):
    if task not in {'disease','nutrient'}:raise ValueError('Task must be disease or nutrient.')
    if epochs<1 or batch<1 or patience<1:raise ValueError('Epochs, batch and patience must be positive.')
    seed_everything(seed);torch.set_num_threads(min(4,torch.get_num_threads()))
    dev=device_for(device);df=read_manifest(manifest);labels=sorted(df[df.split=='train'].label.unique())
    if len(labels)<2:raise ValueError('Need two or more training classes.')
    if task=='nutrient' and set(labels)!={'healthy','other_stress','magnesium_deficiency_like'}:
        raise ValueError('This nutrient iteration requires healthy, other_stress and magnesium_deficiency_like labels. Check the exact source folder map.')
    train=df[df.split=='train']; val=df[df.split=='val']
    if set(val.label)!=set(labels):raise ValueError('Validation must contain every training class.')
    loaders={split:DataLoader(ManifestDataset(rows,labels,split=='train',size),batch_size=batch,
            shuffle=split=='train',num_workers=workers,pin_memory=dev.type=='cuda') for split,rows in [('train',train),('val',val)]}
    model=build_model(model_name,len(labels),pretrained).to(dev)
    counts=train.label.value_counts();weights=torch.tensor([len(train)/(len(labels)*counts[s]) for s in labels],device=dev,dtype=torch.float32)
    loss_fn=nn.CrossEntropyLoss(weight=weights)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.0001)
    scaler=torch.amp.GradScaler('cuda',enabled=dev.type=='cuda')
    best=-1.;stale=0;history=[];out=Path(out);out.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    for epoch in range(epochs):
        model.train();total=0.
        for x,y in loaders['train']:
            x=x.to(dev);y=y.to(dev);opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type,enabled=dev.type=='cuda'):
                loss=loss_fn(model(x),y)
            if not torch.isfinite(loss):raise RuntimeError('Non-finite training loss.')
            scaler.scale(loss).backward();scaler.step(opt);scaler.update();total+=loss.item()*len(x)
        logits,y=logits_for(model,loaders['val'],dev)
        metrics=classification_metrics(y,softmax(logits,axis=1),labels)
        record={'epoch':epoch+1,'train_loss':total/len(train),'val_macro_f1':metrics['macro_f1'],'val_log_loss':metrics['log_loss']}
        history.append(record);print(record,flush=True)
        if metrics['macro_f1']>best:
            best=metrics['macro_f1'];stale=0
            torch.save({k:v.cpu().clone() for k,v in model.state_dict().items()},out/'weights.pt')
        else:stale+=1
        if stale>=patience:break
    model.load_state_dict(torch.load(out/'weights.pt',map_location=dev,weights_only=True))
    logits,y=logits_for(model,loaders['val'],dev)
    from sklearn.metrics import log_loss
    fit=minimize_scalar(lambda z:log_loss(y,softmax(logits/np.exp(z),axis=1),labels=range(len(labels))),bounds=(-2.3,2.3),method='bounded')
    temperature=float(np.exp(fit.x))
    calibrated=classification_metrics(y,softmax(logits/temperature,axis=1),labels)
    majority=labels.index(train.label.mode()[0])
    calibrated['majority_baseline_accuracy']=float((y==majority).mean())
    write_json(out/'metadata.json',{'model':model_name,'task':task,'crop':'tomato','labels':labels,
        'image_size':size,'normalization':{'mean':MEAN,'std':STD},'temperature':temperature,
        'threshold':.70,'threshold_note':'Provisional screening threshold, not an OOD guarantee.',
        'training_completed':True,'train_n':len(train),'val_n':len(val),'manifest_sha256':sha256(manifest),
        'seed':seed,'seconds':time.perf_counter()-start,'torch_version':str(torch.__version__),
        'device':str(dev),'epochs_completed':len(history),'pretrained_initialization':pretrained})
    write_json(out/'history.json',history);save_metrics(out/'validation.json',calibrated)
    np.savez_compressed(out/'validation_logits.npz',logits=logits,y=y,paths=val.path.to_numpy(dtype=str))
    return calibrated

class ImagePredictor:
    def __init__(self,directory,device='auto'):
        self.directory=Path(directory);self.meta=read_json(self.directory/'metadata.json')
        if not self.meta.get('training_completed'):raise ValueError('Checkpoint is not marked trained.')
        self.device=device_for(device)
        self.model=build_model(self.meta['model'],len(self.meta['labels']),False).to(self.device)
        self.model.load_state_dict(torch.load(self.directory/'weights.pt',map_location=self.device,weights_only=True))
        self.model.eval();self.tf=transform(False,self.meta['image_size'])
    def probabilities(self,image):
        x=self.tf(decode(image)).unsqueeze(0).to(self.device)
        with torch.inference_mode():p=(self.model(x)/self.meta['temperature']).softmax(1)[0].cpu().numpy()
        return p
    def predict(self,image):return prediction(self.probabilities(image),self.meta)
    def gradcam(self,image):
        im=decode(image);activation=[];gradients=[]
        def hook(module,args,out):
            activation.append(out);out.register_hook(lambda g:gradients.append(g))
        handle=self.model.features.register_forward_hook(hook)
        try:
            self.model.zero_grad(set_to_none=True)
            logits=self.model(self.tf(im).unsqueeze(0).to(self.device));label=int(logits.argmax(1))
            logits[0,label].backward()
            cam=(activation[0]*gradients[0].mean((2,3),keepdim=True)).sum(1).relu()[0]
            cam=(cam-cam.min())/(cam.max()-cam.min()+1e-8)
            heat=Image.fromarray(np.uint8(cam.detach().cpu().numpy()*255)).resize(im.size)
            from matplotlib import colormaps
            rgb=Image.fromarray(np.uint8(colormaps['jet'](np.asarray(heat)/255)[...,:3]*255))
            return Image.blend(im,rgb,.35)
        finally:handle.remove();self.model.zero_grad(set_to_none=True)

def prediction(p,meta):
    p=np.asarray(p);idx=int(p.argmax());score=float(p[idx]);threshold=meta.get('threshold',.7)
    return {'status':'ok' if score>=threshold else 'uncertain','label':meta['labels'][idx],
            'confidence':score,'probabilities':dict(zip(meta['labels'],map(float,p))),
            'model':meta['model'],'task':meta['task'],'note':'Model probability, not diagnostic certainty; unsupported inputs can still receive high scores.'}

def fit_ensemble(first,second,out):
    first=Path(first).resolve();second=Path(second).resolve();out=Path(out)
    a=read_json(first/'metadata.json');b=read_json(second/'metadata.json')
    if a['labels']!=b['labels'] or a['task']!=b['task'] or a['manifest_sha256']!=b['manifest_sha256']:
        raise ValueError('Ensemble members must share task, label order and frozen manifest.')
    x=np.load(first/'validation_logits.npz');z=np.load(second/'validation_logits.npz')
    if not np.array_equal(x['paths'],z['paths']) or not np.array_equal(x['y'],z['y']):raise ValueError('Validation rows are not aligned.')
    p=softmax(x['logits']/a['temperature'],1);q=softmax(z['logits']/b['temperature'],1)
    from sklearn.metrics import log_loss
    weights=np.linspace(0,1,21);losses=[log_loss(x['y'],w*p+(1-w)*q,labels=range(len(a['labels']))) for w in weights]
    weight=float(weights[int(np.argmin(losses))])
    import os
    config={'members':[os.path.relpath(first,out.parent),os.path.relpath(second,out.parent)],'weight':weight,
            'labels':a['labels'],'task':a['task'],'model':'validation-selected disease mixture','threshold':.7,
            'selection_metric':'validation log loss','manifest_sha256':a['manifest_sha256']}
    write_json(out,config)
    save_metrics(out.with_suffix('.validation.json'),classification_metrics(x['y'],weight*p+(1-weight)*q,a['labels']))
    return config

class EnsemblePredictor:
    def __init__(self,path,device='auto'):
        path=Path(path);self.meta=read_json(path)
        self.members=[ImagePredictor(path.parent/p,device) for p in self.meta['members']]
        if any(m.meta['labels']!=self.meta['labels'] for m in self.members):raise ValueError('Ensemble label mismatch.')
    def probabilities(self,image):
        im=decode(image);w=self.meta['weight']
        return w*self.members[0].probabilities(im)+(1-w)*self.members[1].probabilities(im)
    def predict(self,image):return prediction(self.probabilities(image),self.meta)
    def gradcam(self,image):
        index=0 if self.meta['weight']>=.5 else 1
        return self.members[index].gradcam(image)

def evaluate_image(artifact,manifest,out,split='test',device='auto',training_manifest=None):
    df=read_manifest(manifest)
    if split=='external':
        if not training_manifest:raise ValueError('External evaluation requires --training-manifest for overlap checks.')
        external_overlap_check(read_manifest(training_manifest),df)
    rows=df[df.split==split]
    if rows.empty:raise ValueError(f'No {split} rows.')
    path=Path(artifact);predictor=EnsemblePredictor(path,device) if path.is_file() else ImagePredictor(path,device)
    labels=predictor.meta['labels']
    if set(rows.label)-set(labels):raise ValueError('Unmapped external labels. Supply an explicit class map.')
    if split!='external' and predictor.meta.get('manifest_sha256')!=sha256(manifest):raise ValueError('Manifest changed after training; do not silently resplit test data.')
    probabilities=np.stack([predictor.probabilities(p) for p in rows.path]);y=[labels.index(s) for s in rows.label]
    result=classification_metrics(y,probabilities,labels);result['split']=split
    save_metrics(out,result);return result
