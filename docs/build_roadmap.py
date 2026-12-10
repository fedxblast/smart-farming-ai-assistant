"""Render the editable project plan as an exact vector PDF and PNG."""
import json
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.pdfgen import canvas
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph

ROOT = Path(__file__).resolve().parent
PHASES = json.loads((ROOT / 'phases.json').read_text())
SOURCES = json.loads((ROOT / 'sources.json').read_text())
FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans'
pdfmetrics.registerFont(TTFont('D', FONT + '.ttf'))
pdfmetrics.registerFont(TTFont('DB', FONT + '-Bold.ttf'))
pdfmetrics.registerFontFamily('D', normal='D', bold='DB')
INK = colors.HexColor('#12342D')
ACCENT = colors.HexColor('#187B60')
MUTED = colors.HexColor('#496259')
LIGHT = colors.HexColor('#EEF6F1')
W, H = 842, 1191
C = canvas.Canvas(str(ROOT / 'Smart_Farming_Timeline.pdf'), pagesize=(W, H))
C.setTitle('SIH26180 — Tomato Smart Farming Assistant: Iteration Timeline')

def para(text, x, top, width, size=11, bold=False, color=INK):
    style = ParagraphStyle('p', fontName='DB' if bold else 'D', fontSize=size,
                           leading=size*1.45, textColor=color)
    p = Paragraph(text, style)
    _, h = p.wrap(width, H)
    p.drawOn(C, x, top-h)
    return top-h

def header(kicker, title, subtitle):
    C.setFillColor(ACCENT); C.rect(0,H-14,W,14,fill=1,stroke=0)
    para(kicker,44,H-44,W-88,10,True,ACCENT)
    y=para(title,44,H-70,W-88,25,True)
    return para(subtitle,44,y-14,W-88,11,color=MUTED)-22

def footer(page):
    C.setStrokeColor(colors.HexColor('#CCDDD4')); C.line(44,43,W-44,43)
    para('SIH26180  •  Tomato first  •  Local NVIDIA GPU  •  6 October 2026',44,34,W-130,8,color=MUTED)
    para(str(page),W-70,34,30,8,color=MUTED)

def arrow(x,ytop,ybottom):
    C.setStrokeColor(ACCENT); C.setLineWidth(1.4); C.line(x,ytop,x,ybottom)
    p=C.beginPath();p.moveTo(x-3,ybottom+5);p.lineTo(x,ybottom);p.lineTo(x+3,ybottom+5);C.drawPath(p)

y=header('PROJECT DELIVERY MAP', 'From proposal to a working mixed model',
         'Each phase is a cumulative iteration. Estimated effort: 24–37 workdays; training and data access may add elapsed time. These are planning estimates, not a fixed two-month schedule.')
summaries=[
('Data contracts + frozen splits','All source datasets • pandas / Pillow'),
('SmallCNN → first leaf prediction','PlantVillage tomato • PyTorch'),
('EfficientNet-B0 + MobileNetV3','Validation calibration / ensemble • torchvision'),
('Magnesium / healthy / other stress','Mendeley tomato images • EfficientNet-B0'),
('YOLO11n → pest bounding boxes','IP102 detection subset • Ultralytics'),
('Random Forest / XGBoost → pump state','Mendeley sensor records • scikit-learn'),
('Persistence / Random Forest → next day','Open-Meteo history • pandas / scikit-learn'),
('Combine five modules with explicit policy','Evidence + uncertainty + actions • Python'),
('Uploads + farm inputs + saved reports','Streamlit / Plotly / SQLite'),
('Frozen tests + field-domain check + package','Metrics + latency + reproducible environment')]
boxh=77; gap=16
for p,(one,two) in zip(PHASES,summaries):
    C.setFillColor(LIGHT);C.roundRect(44,y-boxh,W-88,boxh,9,fill=1,stroke=0)
    C.setFillColor(ACCENT);C.circle(73,y-25,15,fill=1,stroke=0)
    C.setFillColor(colors.white);C.setFont('DB',11);C.drawCentredString(73,y-29,str(p['id']))
    para(escape(p['name']),100,y-10,510,13,True)
    para(escape(one),100,y-33,575,10)
    para(escape(two),100,y-52,575,9,color=MUTED)
    para(escape(p['effort']),685,y-13,94,9,True,ACCENT)
    if p['id']<9:arrow(W/2,y-boxh,y-boxh-gap+2)
    y-=boxh+gap
footer(1);C.showPage()

y=header('FINAL INFERENCE FLOW', 'How the mixed model works',
         'Models are trained separately on appropriate datasets. Only the disease classifiers share a label space and combine probabilities. The overall farm report uses an explicit policy, because paired farm-level supervision is not available.')

def box(x,top,w,h,title,body):
    C.setFillColor(LIGHT);C.roundRect(x,top-h,w,h,8,fill=1,stroke=0)
    t=para(title,x+15,top-13,w-30,13,True)
    para(body,x+15,t-10,w-30,11)

box(44,y,754,66,'INPUTS','Tomato leaf photo • optional pest photo • soil sensor value and units • temperature / humidity • weather history')
arrow(W/2,y-66,y-97)
row=y-105
box(44,row,238,138,'Disease branch','EfficientNet-B0 + MobileNetV3<br/>Temperature scaling + optional probability mixture<br/>Top labels / abstention / Grad-CAM')
box(302,row,238,138,'Nutrient branch','EfficientNet-B0<br/>Magnesium-like / healthy / other stress<br/>Uncertainty remains visible')
box(560,row,238,138,'Pest branch','Fine-tuned YOLO11n<br/>Bounding boxes + class + score<br/>No boxes ≠ pest-free')
row2=row-165
box(172,row2,238,138,'Irrigation branch','Random Forest or XGBoost<br/>Compatible sensor schema<br/>Pump decision probability')
box(432,row2,238,138,'Weather branch','Persistence or Random Forest<br/>Next-day temperature / rain / wind<br/>Configurable alert thresholds')
end=row2-174
box(44,end,754,145,'EVIDENCE POLICY','Check readiness, crop support, input units and probability thresholds.<br/>Keep missing evidence separate from low-risk evidence.<br/>Flag conflicting disease and deficiency signals; expose rain / irrigation conflicts.<br/><b>Overall priority is a policy result; task probabilities retain their own meanings.</b>')
C.setStrokeColor(ACCENT);C.setLineWidth(1.1)
# Input buses lead to both rows; output buses join at the evidence policy.
C.line(163,row+12,679,row+12)
for x in [163,421,679]:arrow(x,row+12,row+1)
C.line(28,row+12,163,row+12);C.line(28,row+12,28,row2+6)
C.line(28,row2+6,551,row2+6)
for x in [291,551]:arrow(x,row2+6,row2+1)
C.line(163,row-144,814,row-144)
for x in [163,421,679]:C.line(x,row-138,x,row-144)
C.line(814,row-144,814,row2-154)
C.line(291,row2-154,814,row2-154)
for x in [291,551]:C.line(x,row2-138,x,row2-154)
arrow(421,row2-154,end+1)
arrow(W/2,end-145,end-177)
box(44,end-185,754,100,'SMART FARM REPORT','Module results + known risk flags + coverage + uncertainty + recommended inspection steps.<br/>Streamlit dashboard → SQLite report history → downloadable JSON.')
para('<b>Future learned fusion:</b> collect image, sensor, weather, crop-stage and expert-outcome records for the same farm and time. Split by farm/time, train a fusion classifier, and compare it against this policy baseline.',44,end-315,754,12)
para('<b>Failure behavior:</b> The report identifies unavailable models, missing inputs, uncertain predictions and invalid sensor units. These states remain visible in the final assessment.',44,end-390,754,12)
footer(2);C.showPage()

for page,start in enumerate(range(0,10,2),3):
    y=header('ITERATION SPECIFICATIONS',f'Iterations {start} and {start+1}',
             'Each iteration has a tangible output and a gate before it is treated as ready.')
    for p in PHASES[start:start+2]:
        y=para(f"{p['id']:02d}  {escape(p['name'])}",44,y,754,18,True)
        y=para(f"{p['effort']}  |  Depends on: {', '.join(map(str,p['depends'])) or 'none'}",44,y-4,754,10,True,ACCENT)-12
        for label,key in [('Purpose','goal'),('Models','models'),('Data','datasets'),('Libraries','libraries')]:
            y=para(f'<b>{label}.</b> {escape(p[key])}',44,y,754,10.5)-7
        for i,s in enumerate(p['steps'],1):
            y=para(f'{i}. {escape(s)}',58,y,740,10.5)-5
        y=para('<b>Working output.</b> '+escape(p['output']),44,y-4,754,10.5)-8
        y=para('<b>Acceptance gate.</b> '+escape(p['gate']),44,y,754,10.5)-25
    footer(page);C.showPage()

y=header('DATA & LIBRARY REGISTER','Sources and exact roles',
         'Source pages checked on 6 October 2026. Dataset download permissions, labels and units must be retained with every training run.')
for s in SOURCES:
    y=para(f"<b>{s['id']} · {escape(s['title'])}</b>",44,y,754,11)-3
    y=para(escape(s['use']),44,y,754,10)-2
    if s['url'].startswith('https'):
        y=para(f'<link href="{escape(s["url"])}" color="#187B60">{escape(s["url"])}</link>',44,y,754,9)-14
    else:y-=10
footer(8);C.showPage();C.save()

if __name__=='__main__':
    import fitz
    doc=fitz.open(ROOT/'Smart_Farming_Timeline.pdf')
    doc[0].get_pixmap(matrix=fitz.Matrix(1.6,1.6)).save(ROOT/'Smart_Farming_Timeline.png')
    print(f'{len(doc)} PDF pages generated')
