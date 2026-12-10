"""A chronological next-day weather experiment, distinct from a live forecast API."""
import json
import urllib.parse
import urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error
from .common import write_json,read_json,finite_number

VARIABLES=['temperature_2m_max','precipitation_sum','wind_speed_10m_max']

def fetch_history(latitude,longitude,start,end,out):
    finite_number(latitude,'latitude',-90,90);finite_number(longitude,'longitude',-180,180)
    params={'latitude':latitude,'longitude':longitude,'start_date':start,'end_date':end,
            'daily':','.join(VARIABLES),'timezone':'Asia/Kolkata','models':'era5',
            'temperature_unit':'celsius','wind_speed_unit':'kmh','precipitation_unit':'mm'}
    url='https://archive-api.open-meteo.com/v1/archive?'+urllib.parse.urlencode(params)
    with urllib.request.urlopen(url,timeout=60) as response:payload=json.load(response)
    if 'daily' not in payload:raise ValueError('Weather API did not return daily data.')
    path=Path(out);path.parent.mkdir(parents=True,exist_ok=True)
    df=pd.DataFrame(payload['daily']);df.to_csv(path,index=False)
    write_json(path.with_suffix('.source.json'),{'source':'Open-Meteo ERA5 reanalysis','url':url,'requested':params,
        'latitude':latitude,'longitude':longitude,'grid_latitude':payload['latitude'],'grid_longitude':payload['longitude'],
        'units':payload['daily_units'],'attribution':'Weather data by Open-Meteo; underlying ERA5/Copernicus data.'})
    return df

def daily_frame(path):
    df=pd.read_csv(path);required={'time',*VARIABLES}
    if not required.issubset(df):raise ValueError(f'Weather CSV requires {sorted(required)}.')
    df['time']=pd.to_datetime(df.time,errors='raise');df=df.sort_values('time').reset_index(drop=True)
    if df.time.duplicated().any() or not (df.time.diff().dropna()==pd.Timedelta(days=1)).all():raise ValueError('Weather rows must be unique consecutive days.')
    for v in VARIABLES:df[v]=pd.to_numeric(df[v],errors='raise')
    if not np.isfinite(df[VARIABLES]).all().all():raise ValueError('Missing/nonfinite weather values must be resolved explicitly.')
    if (df.precipitation_sum<0).any() or (df.wind_speed_10m_max<0).any():raise ValueError('Rain and wind cannot be negative.')
    return df

def supervised(df):
    """Row t contains completed daily values t..t-6; target is t+1."""
    features=pd.DataFrame(index=df.index)
    for v in VARIABLES:
        for lag in range(7):features[f'{v}_lag{lag}']=df[v].shift(lag)
    target_day=df.time+pd.Timedelta(days=1)
    features['doy_sin']=np.sin(2*np.pi*target_day.dt.dayofyear/365.25)
    features['doy_cos']=np.cos(2*np.pi*target_day.dt.dayofyear/365.25)
    targets=df[VARIABLES].shift(-1)
    valid=features.notna().all(axis=1)&targets.notna().all(axis=1)
    return features[valid],targets[valid],target_day[valid]

def train_weather(csv_path,out):
    df=daily_frame(csv_path)
    if len(df)<365:raise ValueError('Use at least one year of daily history; several years are preferable.')
    x,y,dates=supervised(df);n=len(x);a=int(.7*n);b=int(.85*n)
    # Seven excluded target rows between partitions prevent shared history windows.
    slices={'train':slice(0,a),'val':slice(a+7,b),'test':slice(b+7,n)}
    xt=x.iloc[slices['train']];xv=x.iloc[slices['val']];yt=y.iloc[slices['train']];yv=y.iloc[slices['val']]
    if len(xv)<10 or len(x.iloc[slices['test']])<10:raise ValueError('Insufficient validation/test history.')
    selected={};models={};metrics={}
    for v in VARIABLES:
        model=RandomForestRegressor(n_estimators=180,min_samples_leaf=5,max_features=.8,random_state=42,n_jobs=2)
        model.fit(xt,yt[v]);p=model.predict(xv);base=xv[f'{v}_lag0'].to_numpy()
        rf_mae=float(mean_absolute_error(yv[v],p));base_mae=float(mean_absolute_error(yv[v],base))
        selected[v]='random_forest' if rf_mae<base_mae else 'persistence';models[v]=model
        metrics[v]={'validation_rf_mae':rf_mae,'validation_persistence_mae':base_mae,'selected':selected[v]}
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    joblib.dump(models,out/'models.joblib')
    source_path=Path(csv_path).with_suffix('.source.json');source=read_json(source_path) if source_path.exists() else {'source':'user-supplied weather CSV; location must be verified'}
    write_json(out/'metadata.json',{'training_completed':True,'task':'weather','model':'per-target validation-selected weather model',
        'features':list(x.columns),'selected':selected,'metrics':metrics,'source':source,
        'counts':{k:len(x.iloc[s]) for k,s in slices.items()},
        'dates':{k:[str(dates.iloc[s].iloc[0].date()),str(dates.iloc[s].iloc[-1].date())] for k,s in slices.items()},
        'validation_note':'Retrospective reanalysis; not a measured live forecast skill score.'})
    pd.concat([x.iloc[slices['test']].reset_index(drop=True),y.iloc[slices['test']].add_prefix('target_').reset_index(drop=True)],axis=1).to_csv(out/'test_records.csv',index=False)
    write_json(out/'validation.json',metrics);return metrics

def evaluate_weather(directory,out):
    directory=Path(directory);meta=read_json(directory/'metadata.json');models=joblib.load(directory/'models.joblib')
    df=pd.read_csv(directory/'test_records.csv');x=df[meta['features']];report={}
    for v in VARIABLES:
        pred=models[v].predict(x) if meta['selected'][v]=='random_forest' else x[f'{v}_lag0']
        truth=df['target_'+v]
        report[v]={'model':meta['selected'][v],'test_mae':float(mean_absolute_error(truth,pred)),
            'test_rmse':float(np.sqrt(mean_squared_error(truth,pred))),
            'persistence_test_mae':float(mean_absolute_error(truth,x[f'{v}_lag0']))}
    write_json(out,report);return report

class WeatherPredictor:
    def __init__(self,directory):
        p=Path(directory);self.meta=read_json(p/'metadata.json');self.models=joblib.load(p/'models.joblib')
        if not self.meta.get('training_completed'):raise ValueError('Weather model is not trained.')
    def predict(self,history):
        provenance=Path(history).with_suffix('.source.json')
        if provenance.exists():
            supplied=read_json(provenance);trained=self.meta.get('source',{})
            for key in ['latitude','longitude']:
                if key in supplied and key in trained and abs(supplied[key]-trained[key])>.01:
                    raise ValueError('Weather history location does not match the training location.')
        df=daily_frame(history)
        if len(df)<7:raise ValueError('Need seven completed days of history.')
        # Append a dummy target row only to reuse causal feature construction.
        future=df.iloc[-1:].copy();future['time']=future.time+pd.Timedelta(days=1)
        padded=pd.concat([df,future],ignore_index=True)
        x,_,dates=supervised(padded);last=x.iloc[[-1]][self.meta['features']]
        values={v:float(self.models[v].predict(last)[0]) if self.meta['selected'][v]=='random_forest' else float(last[f'{v}_lag0'].iloc[0]) for v in VARIABLES}
        return {'status':'ok','target_date':str(dates.iloc[-1].date()),'values':values,'units':{'temperature_2m_max':'°C','precipitation_sum':'mm/day','wind_speed_10m_max':'km/h'},
                'model':self.meta['model'],'source':self.meta['source'],'note':'Next day after uploaded history; not necessarily tomorrow. Use only at the trained location.'}
