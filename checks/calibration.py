"""Check the enumerated control, archived synthetic predictions and anchor-informed baseline."""
import gzip
import itertools
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
C=ROOT/'calibration'


def simulations():
    with TemporaryDirectory() as folder:
        for name in ('old02_result.json','old02_result_arrays.npz','verify_finite.py'):
            shutil.copyfile(C/name,Path(folder)/name)
        subprocess.run([sys.executable,'-B','verify_finite.py'],cwd=folder,check=True)
        saved=json.loads((C/'checked_finite.json').read_bytes())
        assert json.loads((Path(folder)/'checked_finite.json').read_bytes())==saved
    data=json.loads((C/'trained.json').read_bytes())
    assert len(data['answer'])==len(data['aux'])==5
    assert not all(x['dev']>=.98 for x in data['answer'])
    total=0
    with np.load(C/'trained_raw.npz',allow_pickle=False) as raw:
        splits=[set(map(tuple,x[:,:2])) for x in np.split(raw['rows'],[336*12,432*12])]
        assert list(map(len,splits))==[336,96,144] and len(set.union(*splits))==576
        y=np.tile(np.arange(3),1728)
        for seed in data['aux']:
            s='s'+str(seed['seed'])+'_'
            assert seed['heldout_clean']==seed['dev']==1
            merged=raw[s+'merged']
            assert merged.shape==(1728,3,4)
            assert np.all(merged==merged[:,0:1])
            for key,entry in seed['readouts'].items():
                for model in ('linear','mlp'):
                    pred=raw[s+key+'_'+model]
                    assert pred.shape==y.shape
                    assert abs(np.mean(pred==y)-entry[model])<1e-7
                    if key in ('none_indexed','one_indexed','two_indexed'):
                        assert abs(np.mean(pred==y)-{'none_indexed':1/3,'one_indexed':2/3,'two_indexed':1}[key])<1e-12
                    total+=1
    assert total==200
    print('Synthetic predictions:',total,'x',len(y),'repeated measurements. No model fitting.')


def anchors():
    D=ROOT/'dev2'
    tables=json.loads((D/'split_test.json').read_bytes())['rows']
    cnt=Counter()
    for row in tables:
        left=row['cols'][0].index(row['query'])
        right=re.findall(r'^([a-z]) : [1-9]$',row['text'],re.M).index(row['cols'][1][left])
        addr=[left,left,right]
        for f in range(3):
            (a,i,j),=row['histories'][f+1]
            assert a==f and addr[a] in (i,j)
            n=row['n']
            pairs=list(itertools.combinations(range(n),2))
            assert (i,j) in pairs
            eligible=[p for p in pairs if addr[a] in p]
            assert (i,j) in eligible
            cnt[n,'singles']+=1
            cnt[n,'uniform']+=Fraction(1,len(pairs))
            cnt[n,'anchor']+=Fraction(1,len(eligible))
    assert cnt[4,'anchor']==256 and cnt[5,'anchor']==192
    assert cnt[4,'uniform']+cnt[5,'uniform']==Fraction(1024,5)
    for k in ('g9','q8'):
        records=json.loads(gzip.decompress((D/('lm_'+k+'_test.json.gz')).read_bytes()))['rows']
        hits=Counter()
        for p in records:
            if p['h'] in (1,2,3):
                row=tables[p['g']]
                hits[row['n']]+=int(p['base']['l11']['pairs']==row['histories'][p['h']])
        assert hits=={4:768,5:768}
        print(k,'number of rows, singles, uniform expectation, anchored expectation, observed')
        for n in (4,5):print(n,cnt[n,'singles'],float(cnt[n,'uniform']),float(cnt[n,'anchor']),hits[n])


if __name__=='__main__':
    assert __debug__
    simulations()
    anchors()
    print('PASS: enumerations, synthetic predictions and physical pairs.')
