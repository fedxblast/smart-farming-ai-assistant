"""Meaningful integration tests. Generated fixtures are NOT agronomic validation."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from farm.common import write_json,read_json,ROOT
from farm.data import prepare_images,audit_manifest
from farm.engine import fuse,FarmAssistant,save_report,report_history

class ProjectTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
    def tearDown(self):self.tmp.cleanup()
    def make_images(self):
        rng=np.random.default_rng(42)
        for label in ['healthy','test_stress']:
            d=self.root/'images'/label;d.mkdir(parents=True)
            for i in range(10):Image.fromarray(rng.integers(0,256,(48,48,3),dtype=np.uint8)).save(d/f'{i}.png')
        manifest=self.root/'images.csv';df=prepare_images(self.root/'images',manifest)
        return manifest,df
    def test_image_leakage_is_rejected(self):
        _,df=self.make_images();bad=df.copy();bad.loc[1,'sha256']=bad.loc[0,'sha256'];bad.loc[1,'split']='val' if bad.loc[0,'split']!='val' else 'test'
        with self.assertRaises(ValueError):audit_manifest(bad)
    def test_cnn_training_reload_ensemble_and_cam(self):
        import torch
        torch.set_num_threads(2)
        from farm.vision import train_image,ImagePredictor,fit_ensemble,EnsemblePredictor,evaluate_image,build_model
        manifest,df=self.make_images();out=self.root/'cnn'
        train_image(manifest,out,'smallcnn',epochs=1,batch=4,size=48,device='cpu')
        p=ImagePredictor(out,'cpu');im=Image.open(df.path.iloc[0]);result=p.predict(im)
        self.assertAlmostEqual(sum(result['probabilities'].values()),1,places=5)
        self.assertEqual(p.gradcam(im).size,im.size)
        ensemble=self.root/'ensemble.json';fit_ensemble(out,out,ensemble)
        q=EnsemblePredictor(ensemble,'cpu');np.testing.assert_allclose(p.probabilities(im),q.probabilities(im),rtol=1e-5)
        metrics=evaluate_image(out,manifest,self.root/'test.json',device='cpu')
        self.assertEqual(metrics['n'],int((df.split=='test').sum()))
        for name in ['efficientnet_b0','mobilenet_v3_small']:
            model=build_model(name,3,False).eval()
            with torch.inference_mode():self.assertEqual(tuple(model(torch.zeros(2,3,64,64)).shape),(2,3))
    def test_irrigation_pipeline_and_units(self):
        from farm.tabular import train_irrigation,IrrigationPredictor,evaluate_irrigation
        rng=np.random.default_rng(1);n=140
        frame=pd.DataFrame({'soil':rng.uniform(10,90,n),'temp':rng.uniform(20,35,n),'rh':rng.uniform(30,80,n)})
        frame['pump']=(frame.soil<45).astype(int);frame.to_csv(self.root/'sensors.csv',index=False)
        schema={'soil_unit':'TEST_FIXTURE_UNITS','columns':{'soil_moisture':'soil','temperature_c':'temp','humidity_pct':'rh','motor_on':'pump'}}
        write_json(self.root/'schema.json',schema);out=self.root/'irrigation'
        train_irrigation(self.root/'sensors.csv',self.root/'schema.json',out)
        p=IrrigationPredictor(out);v={'soil_moisture':35,'temperature_c':27,'humidity_pct':50}
        self.assertEqual(p.predict(v,'TEST_FIXTURE_UNITS')['status'],'ok')
        with self.assertRaises(ValueError):p.predict(v,'different unit')
        v['soil_moisture']=10000;self.assertEqual(p.predict(v,'TEST_FIXTURE_UNITS')['status'],'uncertain')
        self.assertIn('positive_f1_at_selected_threshold',evaluate_irrigation(out,self.root/'test.json'))
    def test_weather_causality_train_and_forecast(self):
        from farm.weather import supervised,train_weather,WeatherPredictor,evaluate_weather
        n=400;t=np.arange(n);rng=np.random.default_rng(3)
        df=pd.DataFrame({'time':pd.date_range('2020-01-01',periods=n),'temperature_2m_max':25+5*np.sin(t/40),'precipitation_sum':rng.uniform(0,3,n),'wind_speed_10m_max':10+rng.uniform(0,5,n)})
        x,_,_=supervised(df);other=df.copy();other.loc[100,'temperature_2m_max']=999;x2,_,_=supervised(other)
        np.testing.assert_allclose(x.loc[99],x2.loc[99])
        path=self.root/'weather.csv';df.to_csv(path,index=False);out=self.root/'weather';train_weather(path,out)
        r=WeatherPredictor(out).predict(path);self.assertEqual(r['target_date'],str((df.time.iloc[-1]+pd.Timedelta(days=1)).date()))
        self.assertIn('precipitation_sum',evaluate_weather(out,self.root/'test.json'))
    def test_missing_evidence_is_not_healthy(self):
        cfg=read_json(ROOT/'config/app.json');cfg['models']={k:str(self.root/k) for k in cfg['models']};write_json(self.root/'config.json',cfg)
        report=FarmAssistant(self.root/'config.json').assess()
        self.assertEqual(report['summary']['risk'],'unknown');self.assertEqual(report['summary']['coverage']['assessed'],0)
        db=self.root/'reports.db';save_report(report,db);self.assertEqual(len(report_history(db)),1)
    def test_conflict_and_rain_review(self):
        from datetime import datetime
        from zoneinfo import ZoneInfo
        cfg=read_json(ROOT/'config/app.json')
        results={'disease':{'status':'ok','label':'Tomato___Early_blight'},'nutrient':{'status':'ok','label':'magnesium_deficiency_like'},
                 'pest':{'status':'unavailable'},'irrigation':{'status':'ok','pump_on':True},
                 'weather':{'status':'ok','target_date':datetime.now(ZoneInfo('Asia/Kolkata')).date().isoformat(),'values':{'precipitation_sum':8,'temperature_2m_max':28,'wind_speed_10m_max':12}}}
        r=fuse(results,cfg['policy']);self.assertEqual(r['risk'],'medium');self.assertTrue(any('overlaps predicted rain' in x for x in r['flags']));self.assertTrue(any('co-occurrence' in x for x in r['flags']))
        results['weather']['target_date']='2000-01-01'
        r=fuse(results,cfg['policy']);self.assertFalse(any('overlaps predicted rain' in x for x in r['flags']));self.assertTrue(any('date-misaligned' in x for x in r['flags']))
    def test_voc_box_conversion_and_leakage(self):
        from farm.pests import convert_voc
        rows=[]
        for j,split in enumerate(['train','val','test']):
            im=self.root/f'{split}.png';Image.new('RGB',(100,100),(j*50,100,20)).save(im)
            xml=self.root/f'{split}.xml';xml.write_text('<annotation><size><width>100</width><height>100</height></size><object><name>test_pest</name><bndbox><xmin>11</xmin><ymin>21</ymin><xmax>40</xmax><ymax>50</ymax></bndbox></object></annotation>')
            rows.append({'path':str(im),'xml':str(xml),'split':split,'group_id':str(j)})
        manifest=self.root/'voc.csv';pd.DataFrame(rows).to_csv(manifest,index=False);classes=self.root/'classes.json';write_json(classes,['test_pest'])
        convert_voc(manifest,classes,self.root/'yolo')
        label=next((self.root/'yolo/labels/train').glob('*.txt')).read_text().split()
        np.testing.assert_allclose(list(map(float,label)),[0,.25,.35,.3,.3])
        rows[1]['group_id']='0';pd.DataFrame(rows).to_csv(manifest,index=False)
        with self.assertRaises(ValueError):convert_voc(manifest,classes,self.root/'bad')

if __name__=='__main__':unittest.main()
