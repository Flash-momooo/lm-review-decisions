"""No GPU. Rebuild V27 readouts, numerical tolerance only for floating quantities."""
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
BANK=ROOT/'dev2'
sys.path.insert(0,str(BANK))
os.chdir(BANK)
from features27 import separate,read,classifiers,locate
from policy27 import fitpolicy,runpolicies


def maxdiff(x,y):
    if isinstance(x,dict):
        assert set(x)==set(y)
        return max(maxdiff(x[k],y[k]) for k in x)
    if isinstance(x,str):
        assert x==y
        return 0.
    q=np.asarray(x)
    assert q.shape==np.asarray(y).shape
    return float(np.abs(q-y).max())


def main():
    assert __debug__
    locked=json.loads(Path('sealed.json').read_text())['files']
    checked=0
    for name,h in locked.items():
        if not Path(name).is_file():continue
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==h,name
        checked+=1
    checks={}
    for k in ('g9','q8'):
        x,truth=separate(*read(k,'train'),'train')
        dev,v=separate(*read(k,'dev'),'dev')
        fitted=classifiers(x,truth)
        detected=locate(fitted,dev)
        flag=np.isin(v['label'],[1,2,3])
        score={m:int((detected[m+'_all'][flag]==v['label'][flag]-1).sum()) for m in 'AB'}
        picked=max('AB',key=score.get)
        assert picked=={'g9':'B','q8':'A'}[k]
        rules=fitpolicy(x,truth,dev,v)
        saved=json.loads(Path(f'fitted_{k}.json').read_text())
        dist=dict(location=maxdiff({n:f.export() for n,f in fitted.items()},saved['fit']),
                  decision=maxdiff({n:f.dump() for n,f in rules.items()},saved['rules']))
        assert max(dist.values())<1e-7,dist
        checks[k]=dict(training=len(truth['label']),development=len(v['label']),
            blockA_B=score,chosen=picked,max_abs=dist,nloc=len(fitted),nrules=len(rules),
            thresholds={name:q.cut for name,q in rules.items()})
    print(json.dumps(dict(available_historical_lock_entries=checked,checks=checks),indent=2))


if __name__=='__main__':main()
