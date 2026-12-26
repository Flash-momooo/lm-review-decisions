"""Read-only, cross-platform audit of the risk-matched replication, without PyTorch."""
import csv
import gzip
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
M=ROOT/'matched29'
sys.path.insert(0,str(M))
import evaluate29 as frozen
from policy29 import answer,fit
from design29 import load,sha

TOL=1e-10
ERR={}


def rows(p):
    with p.open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))


def compare(a,b):
    if isinstance(a,dict):
        assert set(a)==set(b)
        return max(compare(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):
        assert len(a)==len(b)
        return max([0]+[compare(t,u) for t,u in zip(a,b)])
    if isinstance(a,str) or a is None:
        assert a==b,(a,b)
        return 0
    if isinstance(a,(int,bool,np.integer)):
        assert float(a)==float(b),(a,b)
        return 0
    assert abs(float(a)-float(b))<TOL,(a,b)
    return abs(float(a)-float(b))


def compare_result(name,values):
    # Use the original numeric outputs rather than serialization bytes as the target.
    obj=rows(M/name) if name.endswith('.csv') else load(M/name)
    ERR[name]=compare(values,obj)


def independent(k,stamp,panel):
    with gzip.open(M/f'{k}_observed.json.gz','rt') as f: bundle=json.load(f)
    assert stamp['utc'] < bundle['start'] <= bundle['end']
    assert bundle['lock']==sha(M/'locked.json')
    raw=bundle['rows']
    chosen=rows(M/f'{k}_decisions.csv')
    summary=rows(M/f'{k}_contrasts.csv')
    scores=rows(M/f'{k}_performance.csv')
    assert len(raw)==len(panel)==2*len(chosen)==768
    assert [r['g'] for r in raw]==list(range(768))
    heads=load(M/f'{k}_heads.json')
    rerun=fit(k)
    for h in heads['heads']:
        for key,v in rerun['heads'][h].items():
            assert np.max(np.abs(np.asarray(v)-heads['heads'][h][key]))<1e-7
    y={arm:np.array([int(answer(r[arm])==case['goal']) for r,case in zip(raw,panel)]).reshape(-1,2)
       for arm in ['base','full','clean']}
    price={a:np.array([r[a]['input'] for r in raw]).reshape(-1,2) for a in y}
    assert all(np.all(x[:,0]==x[:,1]) for x in price.values())
    base_valid=np.array([bool(answer(r['base'])) for r in raw]).reshape(-1,2)
    est=np.array([[float(r['risk_0']),float(r['risk_1'])] for r in chosen])
    match=(est[:,0]>=.90)&(est[:,1]>=.90)&(abs(est[:,0]-est[:,1])<=.02)
    both=match & (y['base'].sum(1)==0) & base_valid.all(1)
    draws=np.random.default_rng(291211).integers(0,48,size=(50000,48))
    signs=np.random.default_rng(291212).integers(0,2,size=(50000,48),dtype=np.int32)*2-1
    report={}
    for cname,mask in [('all',np.ones(384,bool)),('match',match),('wrong',both)]:
        pairs=np.flatnonzero(mask)
        total=lambda a:a[mask].sum()
        initial=y['base'][mask]
        offered=y['full'][mask]
        value=offered-initial
        bill=total(price['base'])+price['full'][mask,0].sum()
        estimates={}
        for m in ['joint','risk','public_out','out','public','states_out','confidence','strength','path']:
            s=np.asarray([int(chosen[i][m]) for i in pairs])
            for idx,j in zip(pairs,s):
                a,b=(float(chosen[idx][m+'_'+str(r)]) for r in [0,1])
                assert j==(int(chosen[idx]['coin']) if a==b else int(b>a))
            cases=np.arange(len(s))
            final=initial.copy()
            final[cases,s]=offered[cases,s]
            estimates[m]=final
            ref=next(x for x in scores if (x['cohort'],x['endpoint'],x['rule'])==(cname,'original',m))
            assert final.sum()==int(ref['correct']) and int(ref['input'])==bill
            assert ((final>initial).sum(),(final<initial).sum())==(int(ref['fixes']),int(ref['spoils']))
        oracle=initial.sum()+value.max(1).sum()
        random=initial.sum()+value.mean(1).sum()
        assert oracle-random==np.abs(value[:,0]-value[:,1]).sum()/2
        report[cname]=[len(pairs),int(oracle),float(random),int((value[:,0]!=value[:,1]).sum())]
        if cname=='all':continue
        for ctrl in ['risk','public_out']:
            diff=estimates['joint']-estimates[ctrl]
            row=next(x for x in summary if x['primary']=='1' and x['control']==ctrl and x['cohort']==cname)
            assert (diff.sum(),(diff>0).sum(),(diff<0).sum())==tuple(float(row[f]) for f in ['net','wins','losses'])
            raw_diff=np.zeros(384,int)
            raw_diff[mask]=diff.sum(1)
            v=raw_diff.reshape(48,8).sum(1)
            n=mask.reshape(48,8).sum(1)
            fractions=50*v[draws].sum(axis=1)/n[draws].sum(axis=1)
            bounds=np.quantile(fractions,[.003125,.996875])
            p=min(1,(np.count_nonzero(abs((v*signs).sum(1))>=abs(v.sum()))+1)*8/50001)
            np.testing.assert_allclose([*bounds,p],[float(row[f]) for f in ['lo','hi','p_adjusted']],rtol=0,atol=TOL)
    print(k,'pairs, oracle, uniform, unequal gains:',report)


def main():
    assert __debug__
    frozen.write=compare_result  # redirect output only; do not modify the frozen files
    frozen.main()
    stamp=load(M/'locked.json')
    for k in ('g9','q8'):
        independent(k,stamp,load(M/'panel.json'))
    assert len(ERR)==9
    print('max absolute differences:',ERR)
    print('PASS: all discrete choices, outcomes, bills, paired intervals and sign-flip tests.')


if __name__=='__main__':main()
