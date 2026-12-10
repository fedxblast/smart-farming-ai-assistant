import numpy as np
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, log_loss, roc_auc_score)
from .common import write_json

def classification_metrics(y, probabilities, labels, decision_threshold=None):
    p=np.asarray(probabilities,dtype=np.float64)
    if not np.isfinite(p).all() or (p<0).any() or (p.sum(1)<=0).any():raise ValueError('Invalid probability matrix.')
    p=p/p.sum(1,keepdims=True); y=np.asarray(y,dtype=int); pred=p.argmax(1)
    if decision_threshold is not None:
        if p.shape[1]!=2:raise ValueError('A scalar decision threshold requires a binary model.')
        pred=(p[:,1]>=decision_threshold).astype(int)
    out={'n':len(y),'accuracy':float(accuracy_score(y,pred)),
         'macro_f1':float(f1_score(y,pred,labels=range(len(labels)),average='macro',zero_division=0)),
         'log_loss':float(log_loss(y,p,labels=range(len(labels)))),
         'labels':list(labels), 'confusion_matrix':confusion_matrix(y,pred,labels=range(len(labels))).tolist(),
         'classification_report':classification_report(y,pred,labels=range(len(labels)),target_names=labels,output_dict=True,zero_division=0)}
    try:
        out['roc_auc']=float(roc_auc_score(y,p[:,1]) if len(labels)==2 else roc_auc_score(y,p,multi_class='ovr',average='macro',labels=range(len(labels))))
    except ValueError: out['roc_auc']=None
    bins=np.linspace(0,1,11); confidence=p.max(1); correct=(p.argmax(1)==y)
    out['ece_10bins']=float(sum(((confidence>bins[i])&(confidence<=bins[i+1])).mean()*
        abs(confidence[(confidence>bins[i])&(confidence<=bins[i+1])].mean()-correct[(confidence>bins[i])&(confidence<=bins[i+1])].mean())
        for i in range(10) if ((confidence>bins[i])&(confidence<=bins[i+1])).any()))
    return out

def save_metrics(path, result):
    from pathlib import Path
    path=Path(path);write_json(path,result)
    if 'confusion_matrix' not in result: return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    fig,ax=plt.subplots(figsize=(11,9))
    labels=[s.replace('Tomato___','').replace('_',' ') for s in result['labels']]
    ConfusionMatrixDisplay(np.array(result['confusion_matrix']),display_labels=labels).plot(ax=ax,xticks_rotation=70,colorbar=False)
    fig.tight_layout();fig.savefig(path.with_suffix('.png'),dpi=150);plt.close(fig)
