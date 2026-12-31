"""Operator utility. Atomic answer, then wait for the next observation."""
from pathlib import Path
import json,sys,time
import os
p=Path(os.getenv('WORLD_BENCH_MAIL','.cache/mail'))
last=''
if len(sys.argv)>1:
    last=sys.argv[1]
    if len(sys.argv)>2:
        tmp=p/(last+'.tmp')
        tmp.write_text(sys.argv[2])
        tmp.replace(p/(last+'.json'))
for _ in range(1600):
    if (p/'stop').exists():print('end');break
    if (p/'request.json').exists():
        req=json.loads((p/'request.json').read_text())
        if req['id']!=last and not (p/(req['id']+'.json')).exists():
            print(json.dumps(req));break
    time.sleep(.04)
else:print('waiting')
