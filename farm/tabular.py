"""Sensor models preserve their exact schema and do not invent weather features."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score
from .common import read_json,write_json,finite_number
from .data import grouped_split
from .metrics import classification_metrics,save_metrics

FEATURES=['soil_moisture','temperature_c','humidity_pct']

def prepare_sensor(csv_path,schema):
    df=pd.read_csv(csv_path);columns=schema['columns']
    if set(FEATURES+['motor_on'])-set(columns):raise ValueError('Schema must map every sensor feature and motor_on.')
    if not schema.get('soil_unit') or schema['soil_unit'].startswith('REPLACE_'):raise ValueError('Name the soil sensor unit; never assume raw ADC is a percentage.')
    missing=set(columns.values())-set(df.columns)
    if missing:raise ValueError(f'CSV is missing configured source columns: {missing}. Actual columns: {list(df)}')
    df=df.rename(columns={v:k for k,v in columns.items()})
    for col in FEATURES:df[col]=pd.to_numeric(df[col],errors='raise')
    if np.isinf(df[FEATURES].to_numpy()).any():raise ValueError('Infinite sensor values are invalid.')
    if (df[FEATURES].notna().sum()==0).any():raise ValueError('A required feature has no observed values.')
    if 'target_map' in schema:
        df['motor_on']=df.motor_on.astype(str).map({str(k):v for k,v in schema['target_map'].items()})
    df['motor_on']=pd.to_numeric(df.motor_on,errors='raise')
    if df.motor_on.isna().any() or set(df.motor_on.unique())!={0,1}:raise ValueError('motor_on must contain both 0 and 1, with no unknown targets.')
    df['signature']=pd.util.hash_pandas_object(df[FEATURES],index=False).astype(str)
    df=df.drop_duplicates(subset=FEATURES+['motor_on']).copy()
    if len(df)<50:raise ValueError('Need at least 50 distinct labeled sensor records.')
    if 'timestamp' in columns:
        df['timestamp']=pd.to_datetime(df.timestamp,errors='raise',utc=True);df=df.sort_values('timestamp')
        times=sorted(df.timestamp.unique());a=int(.7*len(times));b=int(.85*len(times))
        df['split']=np.where(df.timestamp<times[a],'train',np.where(df.timestamp<times[b],'val','test'))
        # Remove feature duplicates across time boundaries without moving future rows into training.
        seen=set();kept=[]
        for split in ['train','val','test']:
            chunk=df[(df.split==split)&~df.signature.isin(seen)].copy();kept.append(chunk);seen.update(chunk.signature)
        df=pd.concat(kept)
        method='chronological; repeated feature vectors purged across splits'
    else:
        df['group_id']=df.signature;df['label']=df.motor_on.astype(str)
        df['sha256']=df.signature;df['path']=df.index.astype(str)
        df=grouped_split(df);method='stratified exact-feature groups; temporal independence not established'
    for split in ['train','val','test']:
        if set(df.loc[df.split==split,'motor_on'])!={0,1}:raise ValueError(f'{split} must contain both target classes after leakage checks.')
    return df,method

def train_irrigation(csv_path,schema_path,out,include_xgboost=True):
    schema=read_json(schema_path);df,method=prepare_sensor(csv_path,schema)
    train=df[df.split=='train'];val=df[df.split=='val'];test=df[df.split=='test']
    if (train[FEATURES].notna().sum()==0).any():raise ValueError('Every required feature needs observed training values.')
    candidates={'random_forest':RandomForestClassifier(n_estimators=250,min_samples_leaf=3,class_weight='balanced',random_state=42,n_jobs=2)}
    if include_xgboost:
        from xgboost import XGBClassifier
        candidates['xgboost']=XGBClassifier(n_estimators=200,max_depth=4,learning_rate=.04,subsample=.9,colsample_bytree=.9,random_state=42,n_jobs=2,eval_metric='logloss')
    scores={};trained={};best_score=-1;best_name=None;threshold=.5
    for name,est in candidates.items():
        pipe=Pipeline([('impute',SimpleImputer(strategy='median')),('model',est)]);pipe.fit(train[FEATURES],train.motor_on)
        p=pipe.predict_proba(val[FEATURES])[:,1]
        options=[(float(f1_score(val.motor_on,p>=t,zero_division=0)),float(t)) for t in np.linspace(.1,.9,17)]
        score,t=max(options,key=lambda x:(x[0],-abs(x[1]-.5)))
        scores[name]={'validation_positive_f1':score,'threshold':t};trained[name]=pipe
        if score>best_score:best_score=score;best_name=name;threshold=t
    model=trained[best_name];out=Path(out);out.mkdir(parents=True,exist_ok=True)
    joblib.dump(model,out/'model.joblib')
    # Keep test records for a separately requested frozen evaluation.
    test[FEATURES+['motor_on']].to_csv(out/'test_records.csv',index=False)
    write_json(out/'metadata.json',{'model':best_name,'task':'irrigation','training_completed':True,'features':FEATURES,
        'soil_unit':schema['soil_unit'],'threshold':threshold,'probability_calibrated':False,'split_method':method,
        'source':schema.get('source','user supplied'),'target_meaning':'source pump/controller decision; not optimal irrigation',
        'train_n':len(train),'val_n':len(val),'test_n':len(test),'candidates':scores,
        'ranges':{f:[float(train[f].min()),float(train[f].max())] for f in FEATURES}})
    result=classification_metrics(val.motor_on.to_numpy(dtype=int),model.predict_proba(val[FEATURES]),['pump_off','pump_on'],threshold)
    result['selected_threshold']=threshold;result['positive_f1_at_selected_threshold']=best_score
    majority=int(train.motor_on.mode()[0]);result['majority_baseline_accuracy']=float((val.motor_on==majority).mean())
    save_metrics(out/'validation.json',result);return result

def evaluate_irrigation(directory,out):
    directory=Path(directory);meta=read_json(directory/'metadata.json');model=joblib.load(directory/'model.joblib')
    df=pd.read_csv(directory/'test_records.csv');p=model.predict_proba(df[FEATURES])
    r=classification_metrics(df.motor_on.to_numpy(dtype=int),p,['pump_off','pump_on'],meta['threshold'])
    r['positive_f1_at_selected_threshold']=float(f1_score(df.motor_on,p[:,1]>=meta['threshold'],zero_division=0))
    r['split']='test';save_metrics(out,r);return r

class IrrigationPredictor:
    def __init__(self,directory):
        p=Path(directory);self.meta=read_json(p/'metadata.json')
        if not self.meta.get('training_completed'):raise ValueError('Irrigation model is not trained.')
        self.model=joblib.load(p/'model.joblib')
    def predict(self,values,soil_unit):
        if soil_unit!=self.meta['soil_unit']:raise ValueError(f"Sensor units mismatch: model expects {self.meta['soil_unit']!r}.")
        if any(values.get(k) is None for k in FEATURES):return {'status':'missing_input','reason':'Supply soil, temperature and humidity.'}
        x={k:finite_number(values[k],k) for k in FEATURES}
        finite_number(x['humidity_pct'],'humidity_pct',0,100)
        outside=[k for k,v in x.items() if not self.meta['ranges'][k][0]<=v<=self.meta['ranges'][k][1]]
        if outside:return {'status':'uncertain','reason':'Outside training ranges: '+', '.join(outside)}
        p=float(self.model.predict_proba(pd.DataFrame([x]))[0,1])
        return {'status':'ok','pump_on_probability':p,'pump_on':bool(p>=self.meta['threshold']),
                'model':self.meta['model'],'note':self.meta['target_meaning'],'soil_unit':soil_unit}
