"""Data graphics for the public release. Pass --png for software-only Chrome export."""
import html
import json
import sys
from pathlib import Path
import numpy as np

OUT=Path('results/cross_load')
G=Path('gallery')
MINT='#77f7cf'
GOLD='#ffbf55'
GRAY='#b8cbd3'
WHITE='#f5f9fa'
INK='#091822'
LINE='#28404e'

def text(x,y,s,size=24,c=WHITE,bold=400,align='start',mono=False):
    font='Menlo,monospace' if mono else 'Helvetica Neue,Arial,sans-serif'
    return f'<text x="{x}" y="{y}" font-family="{font}" fill="{c}" font-size="{size}" font-weight="{bold}" text-anchor="{align}">{html.escape(s)}</text>'

def rect(x,y,w,h,fill):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}"/>'

def frame(tag,title,subtitle):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="900" viewBox="0 0 1600 900" role="img"><title>{html.escape(title)}</title>',
    rect(0,0,1600,900,INK),text(70,68,'G1-WORLDBENCH   /   '+tag,22,MINT,600,mono=True),
    text(70,157,title,65,WHITE,650),text(72,218,subtitle,30,GRAY)]

def graph():
    parts=frame('PALM FORCE     /     BOOSTER K1','The grip loss lasted five milliseconds.','The carton stayed up. The left palm lost all measured pressure for one physics tick.')
    f=np.load(OUT/'stops/paired/booster_k1-300-sliding_load-residual.npz')['normals'][:,2:]
    k=int(np.nonzero(f.min(1)<=.1)[0][0])
    assert k==510
    y=f[k-10:k+11]
    top=int(np.ceil(y.max()/10))*10
    def xx(i):return 128+68*i
    def yy(n):return 713-362*n/top
    for j,name in enumerate(['Left palm','Right palm']):
        x=76+236*j
        parts+=[rect(x,280,32,5,[MINT,GOLD][j]),text(x+46,292,name,25)]
    parts.append(text(1490,292,'SEED 300    /    200 Hz    /    v1',20,GRAY,500,'end',True))
    for n in range(0,top+1,10):
        parts+=[rect(xx(0),yy(n),1360,1,LINE),text(112,yy(n)+8,f'{n} N',20,GRAY,400,'end')]
    for i in range(0,21,5):
        parts.append(text(xx(i),763,f'{(k+i-10)/200:.3f} s',21,GRAY,400,'middle',True))
    parts.append(rect(xx(10)-1,330,2,390,'#658490'))
    for j,c in enumerate([GOLD,MINT]):
        pts=' '.join(f'{xx(i)},{yy(v):.2f}' for i,v in enumerate(y[:,1-j]))
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{c}" stroke-width="5"/>')
        for i,v in enumerate(y[:,1-j]):parts.append(f'<circle cx="{xx(i)}" cy="{yy(v):.2f}" r="6" fill="{c}"/>')
    parts += [text(xx(10)+26,708,'0 N',29,MINT,700),
              text(72,845,f'Left palm     {f[k-1,0]:.1f} N    →    0 N    →    {f[k+1,0]:.1f} N',25,MINT,600),
              text(1490,845,'Strict pass requires both sides above 0.1 N throughout.',23,WHITE,400,'end')]
    return parts

def panel():
    d=json.loads((OUT/'v2/summary.json').read_text())
    parts=frame('CROSS-EMBODIMENT LOADED     /     SIMULATION','Which controller kept its grip?','Strict passes on the same 80 new starts. Every successful carry had a rigid load.')
    for x,s in [(72,'CONTROLLER'),(498,'STRICT PASSES   /   80'),(1180,'RIGID  /40'),(1370,'SLIDING  /40')]:
        parts.append(text(x,308,s,21,GRAY,500,mono=True))
    for i,(arm,label) in enumerate([('stock','Original CBWBT'),('residual','Grip feedback · v1'),('v2','Shock response · v2'),('learned','v2 + learned warning')]):
        y=384+i*98
        a=d['fresh'][arm]
        score=a['loaded']['strict']
        c=MINT if i==2 else GOLD if i==3 else WHITE
        parts += [rect(72,y-52,1456,1,LINE),text(72,y+9,label,32,c,550),rect(500,y-15,516,22,LINE),rect(500,y-15,516*score/80,22,c),
            text(1052,y+9,str(score),36,c,700),text(1232,y+9,str(a['rigid_load']['strict']),31,c,500,'middle'),text(1442,y+9,str(a['sliding_load']['strict']),31,c,500,'middle')]
    parts += [rect(72,716,1456,1,LINE),text(72,776,'Four robots × ten starts × two load types. T1 excluded from training and tuning.',28,WHITE),
    text(72,836,'Seeds 600–609   /   ±70 mm rail   /   Continuous grip checked every 5 ms   /   b57d88e',23,GRAY,400,mono=True)]
    return parts

def main():
    files=[]
    for name,draw in [('gap',graph),('four-way',panel)]:
        path=G/f'cross-load-{name}.svg'
        path.write_text('\n'.join(draw()+['</svg>'])+'\n')
        files.append(path)
    if '--png' in sys.argv:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as pw:
            browser=pw.chromium.launch(executable_path='/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',args=['--disable-gpu','--disable-background-networking'])
            page=browser.new_page(viewport={'width':1600,'height':900})
            for path in files:
                page.goto(path.resolve().as_uri())
                assert page.locator('svg').count()==1
                page.screenshot(path=path.with_suffix('.png'))
            browser.close()

if __name__=='__main__':main()
