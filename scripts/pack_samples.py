"""Pack (or restore) the original three showcase passes and two failures."""
from pathlib import Path
import shutil,argparse
from core.audit import score
from core.record import sha
SAMPLES={
    'server_rack':('server_rack/bimanual/000',True),
    'warehouse':('warehouse/validation/heuristic',True),
    'cafe':('cafe/smoke/vision/000',True),
    'canister-contact':('cafe/smoke/vision/002',False),
    'unstable-landing':('warehouse/dev6',False),
}
def copy(src,dst,expected):
    result=score(src)
    if bool(result['verified'])!=expected: raise ValueError(src)
    dst.mkdir(parents=True,exist_ok=True)
    for file in ['results.json','audit.csv',*result['hashes']]:
        if (dst/file).exists():
            if sha(dst/file)!=sha(src/file):raise FileExistsError(dst/file)
        else:shutil.copyfile(src/file,dst/file)
    if bool(score(dst)['verified'])!=expected:raise ValueError(dst)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--restore',action='store_true')
    restore=p.parse_args().restore
    for name,(sample,expected) in SAMPLES.items():
        paths=[Path('runs/worldbench')/sample,Path('showcase')/name]
        copy(*(paths[::-1] if restore else paths),expected)
