"""Bundle the playable replay and measured tables in one offline HTML file."""
from pathlib import Path
import json

src = Path(__file__).resolve().parent
dst = src.parents[1]/'results/kirana'
html = (src/'index.template.html').read_text()
for key, file in [('ENGINE','engine'), ('DISPATCH','dispatch'), ('ART','art'), ('APP','store')]:
    html = html.replace('/*'+key+'*/', (src/(file+'.js')).read_text())
for key, file in [('STATS','summary'),('FOLLOW','dispatch'),('GUARD','guard'),('WEIGHT','choice')]:
    data = json.loads((dst/(file+'.json')).read_text())
    html = html.replace('/*'+key+'*/', json.dumps(data['weight'] if key=='WEIGHT' else data))
(dst/'index.html').write_text(html)
