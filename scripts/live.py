"""Launch sequential live trials. A separate observer watches only the mailbox."""
from pathlib import Path
import argparse,os,importlib
p=argparse.ArgumentParser()
p.add_argument('world',choices=['cafe','server_rack','warehouse'])
p.add_argument('--start',type=int,default=100)
p.add_argument('--count',type=int,default=1)
p.add_argument('--group',default='held')
p.add_argument('--mail',required=True)
args=p.parse_args()
os.environ['WORLD_BENCH_MAIL']=str(Path(args.mail).absolute())
run=importlib.import_module(f'worlds.{args.world}.physics').run
for seed in range(args.start,args.start+args.count):
    f=Path('runs/worldbench')/args.world/args.group/'astra_vision'/f'{seed:03}'
    if (f/'results.json').exists():continue
    r=run(f,seed,'astra_vision')
    print(args.world,seed,r['verified'],flush=True)
