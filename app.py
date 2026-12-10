"""Launch: python -m streamlit run app.py"""
import json
import tempfile
from pathlib import Path
import pandas as pd
from PIL import Image,ImageDraw,ImageOps
import streamlit as st
from farm.common import ROOT,resolve
from farm.engine import FarmAssistant,save_report,report_history

st.set_page_config(page_title='Tomato | Smart Farming Assistant',page_icon='🌱',layout='wide')
st.title('Tomato · Smart Farming Assistant')
st.caption('Crop-health screening, sensor decisions and weather evidence in one report.')

iteration=st.sidebar.selectbox('Project iteration',list(range(10)),index=9)
st.sidebar.caption('Choose an iteration to see which modules it introduces.')

@st.cache_resource
def assistant_for(number,stamp):return FarmAssistant(iteration=number)

# Refresh model loaders when a newly trained artifact is written.
stamp=tuple((str(p),p.stat().st_mtime_ns) for p in (ROOT/'artifacts').rglob('metadata.json')) if (ROOT/'artifacts').exists() else ()
ensemble=ROOT/'artifacts/disease_ensemble.json'
if ensemble.exists():stamp=stamp+((str(ensemble),ensemble.stat().st_mtime_ns),)
assistant=assistant_for(iteration,stamp)
st.sidebar.subheader('Model files')
for name,status in assistant.readiness().items():st.sidebar.write(f'{name.title()}: {status}')
st.sidebar.caption('Present means files were found. Loading and inference are checked when you run a report.')

tab1,tab2,tab3=st.tabs(['Farm assessment','Report history','Iteration guide'])
with tab1:
    left,right=st.columns(2)
    with left:
        leaf_file=st.file_uploader('Tomato leaf photograph',type=['png','jpg','jpeg'])
        pest_file=st.file_uploader('Pest close-up (optional)',type=['png','jpg','jpeg'])
        leaf=None;pest=None
        for file,label in [(leaf_file,'leaf'),(pest_file,'pest')]:
            if file:
                try:
                    im=ImageOps.exif_transpose(Image.open(file)).convert('RGB');im.load()
                    if label=='leaf':leaf=im
                    else:pest=im
                    st.image(im,caption=label.title(),width=320)
                except Exception:st.error(f'Could not decode the {label} photograph.')
    with right:
        use_sensors=st.checkbox('Include soil and air sensor readings')
        soil=st.number_input('Soil sensor reading',value=0.0,disabled=not use_sensors)
        unit=st.text_input('Soil sensor unit / calibration ID',placeholder='Exact unit saved with the trained irrigation model',disabled=not use_sensors)
        temp=st.number_input('Air temperature (°C)',value=25.0,disabled=not use_sensors)
        humidity=st.number_input('Relative humidity (%)',min_value=0.0,max_value=100.0,value=60.0,disabled=not use_sensors)
        weather_file=st.file_uploader('Daily weather CSV (at least seven completed days)',type=['csv'])
        weather_confirm=st.checkbox('This history is for the weather model’s training location',disabled=weather_file is None)
        st.caption('Weather columns: time, temperature_2m_max (°C), precipitation_sum (mm), wind_speed_10m_max (km/h). The predicted date follows the last CSV row.')
        use_example=st.checkbox('Use included Patiala weather example',value=False,disabled=weather_file is not None)
    if st.button('Create farm report',type='primary'):
        sensors={'soil_moisture':soil,'temperature_c':temp,'humidity_pct':humidity} if use_sensors else None
        history=None
        try:
            with tempfile.TemporaryDirectory() as tmp:
                if weather_file:
                    if not weather_confirm:st.error('Confirm the weather history location before using this model.');st.stop()
                    history=Path(tmp)/'history.csv';history.write_bytes(weather_file.getvalue())
                elif use_example:
                    example=ROOT/'data/examples/patiala_history.csv'
                    if not example.exists():st.error('The example weather history is unavailable.');st.stop()
                    history=example
                report=assistant.assess(leaf=leaf,pest=pest,sensors=sensors,soil_unit=unit,weather_history=history)
            st.session_state['report']=report
        except Exception as e:st.error(str(e))
    report=st.session_state.get('report')
    if report:
        summary=report['summary'];st.subheader('Farm report')
        st.caption(f"Created {report['created_at']} · iteration {report['iteration']}")
        c1,c2=st.columns(2);c1.metric('Screening priority',summary['risk'].upper());c2.metric('Modules assessed',f"{summary['coverage']['assessed']} / 5")
        st.caption(summary['risk_meaning'])
        for flag in summary['flags']:st.warning(flag)
        for evidence in summary['evidence']:st.write('• '+evidence)
        for name,result in report['modules'].items():
            with st.expander(name.title()+' · '+result['status'],expanded=result['status']=='ok'):
                if 'label' in result:
                    st.write(result['label']);st.write(f"Model probability: {result['confidence']:.1%}")
                    st.bar_chart(pd.Series(result['probabilities']).sort_values(ascending=False).head(5))
                if 'pump_on_probability' in result:st.write(f"Source-policy pump ON probability: {result['pump_on_probability']:.1%}")
                if 'values' in result:st.write('Forecast date: '+result['target_date']);st.json(result['values'])
                if 'detections' in result:
                    st.dataframe(result['detections'],use_container_width=True)
                    if pest is not None and result['detections']:
                        annotated=pest.copy();draw=ImageDraw.Draw(annotated)
                        for box in result['detections']:
                            draw.rectangle(box['xyxy'],outline='red',width=3);draw.text(tuple(box['xyxy'][:2]),box['label'],fill='red')
                        st.image(annotated,caption='Candidate pest locations')
                if result.get('reason'):st.write(result['reason'])
                if result.get('note'):st.caption(result['note'])
        st.subheader('Next actions')
        for action in summary['actions']:st.write('• '+action)
        st.download_button('Download report JSON',json.dumps(report,indent=2),file_name='farm_report.json',mime='application/json')
        if st.button('Save report to history'):
            key=save_report(report,assistant.config['database']);st.success(f'Saved report {key}.')
        if leaf is not None and report['modules'].get('disease',{}).get('status') in {'ok','uncertain'}:
            if st.button('Show disease attribution'):
                try:st.image(assistant.load('disease').gradcam(leaf),caption='Grad-CAM for the dominant disease model. Attribution is not a lesion mask.')
                except Exception as e:st.error(str(e))
with tab2:
    for item in report_history(assistant.config['database']):
        with st.expander(f"Report {item['id']} · {item['created_at']}"):st.json(item)
with tab3:
    phases=json.loads((ROOT/'docs/phases.json').read_text())
    for phase in phases:
        with st.expander(f"{phase['id']:02d} · {phase['name']}",expanded=phase['id']==iteration):
            st.write(phase['goal']);st.write('Models: '+phase['models']);st.write('Data: '+phase['datasets']);st.write('Libraries: '+phase['libraries'])
            for j,step in enumerate(phase['steps'],1):st.write(f'{j}. {step}')
            st.info(phase['output']);st.caption('Gate: '+phase['gate'])
