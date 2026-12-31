"""Local counterfactuals for the live study. Fresh simulations with identical fallback commands."""
from pathlib import Path
import importlib,json
from core.audit import score

def main():
    for world,mode,n in [('warehouse','tactile',10),('cafe','vision',20)]:
        run=importlib.import_module('worlds.'+world+'.physics').run
        for i in range(100,100+n):
            folder=Path('runs/worldbench')/world/('matched_1s' if world=='cafe' else 'matched')/mode/f'{i:03}'
            if (folder/'results.json').exists():
                score(folder)
                continue
            result=run(folder,seed=i,mode=mode,matched=world=="cafe")
            print(world,mode,i,result['verified'],flush=True)

if __name__=='__main__':main()
