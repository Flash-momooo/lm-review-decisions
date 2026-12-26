"""Offline MI29 scoring. Predictions are sealed before the evaluator opens branches."""
import csv
import gzip
import io
import json
from functools import lru_cache
import numpy as np
from design29 import HERE, BANK, FRESH, MODELS, audit, generate, load, sha
from policy29 import CONTROLS, answer, stripped, observe, public, policy, rank, fit

B=50000
COUNT=48
ADJUST=8


def write(name, x):
    if isinstance(x,list):
        buf=io.StringIO(newline='')
        w=csv.DictWriter(buf,list(x[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(x)
        raw=buf.getvalue().encode()
    else:
        raw=(json.dumps(x,sort_keys=True,indent=2,allow_nan=False,
                        default=lambda a:a.item() if isinstance(a,np.generic) else a.tolist())+'\n').encode()
    f=HERE/name
    if f.exists():
        assert f.read_bytes()==raw, name
    else:
        with f.open('xb') as v:
            v.write(raw)


@lru_cache(maxsize=1)
def draws():
    idx=np.random.default_rng(291211).integers(COUNT,size=(B,COUNT))
    counts=np.zeros((B,COUNT),dtype=np.int32)
    np.add.at(counts,(np.arange(B)[:,None],idx),1)
    signs=2*np.random.default_rng(291212).integers(2,size=(B,COUNT),dtype=np.int32)-1
    return counts,signs


def infer(delta, groups, adjust):
    sums=np.bincount(groups,weights=delta,minlength=COUNT)
    nums=np.bincount(groups,minlength=COUNT)
    weights, signs=draws()
    den=2*(weights@nums)
    raw=weights@sums
    q=.025/adjust
    good=den>0
    ci=np.quantile(100*raw[good]/den[good],[q,1-q]) if good.any() else [None,None]
    p=(1+np.count_nonzero(np.abs(signs@sums)>=abs(sums.sum())-1e-10))/(B+1)
    return dict(lo=ci[0],hi=ci[1],p=p,p_adjusted=min(1,p*adjust),family=adjust,
                empty=int((~good).sum()),positive_blocks=int((sums>0).sum()),negative_blocks=int((sums<0).sum()))


def score_choices(panel,raw,fitted):
    selected=[]
    for i in range(0,len(panel),2):
        a,b=[rank(public(row),observe(r['base']),fitted)
             for row,r in zip(panel[i:i+2],raw[i:i+2])]
        decisions=policy(a,b,panel[i]['coin'])
        selected.append(dict(pair=i//2,block=panel[i]['block'],coin=panel[i]['coin'],
            **{m+'_'+str(j):v for j,s in enumerate((a,b)) for m,v in s.items()},**decisions))
    return selected


def audit_outcomes(panel,raw):
    rows=[]
    for i,(r,obs) in enumerate(zip(panel,raw)):
        assert obs['g']==r['g']==i
        row=dict(g=i,pair=i//2,block=r['block'],field=r['swap'][0],goal=r['goal'],
                 exact=int(obs['base']['l11']['pairs']==[r['swap']]))
        for action in ['clean','base','full']:
            v=obs[action]
            row[action+'_valid']=int(bool(answer(v)))
            row[action+'_tokens']=v['tokens']
            row[action+'_cost']=v['input']
            row[action+'_parsed']=answer(v)
            for name,z in [('original',answer(v)),('marker',stripped(v)),('digit',v['digit'])]:
                row[action+'_'+name]=int(z==r['goal'])
        rows.append(row)
    return rows


def divide(a,b):
    return float(a)/float(b) if b else None


def analyse(k,panel,raw,heads):
    choices=score_choices(panel,raw,heads)
    write(k+'_decisions.csv',choices)
    data=audit_outcomes(panel,raw)
    write(k+'_outcomes.csv',data)
    pair=lambda f:np.asarray([v[f] for v in data]).reshape(-1,2)
    per=lambda f:np.asarray([c[f] for c in choices])
    risks=np.c_[per('risk_0'),per('risk_1')]
    gaps=abs(risks[:,0]-risks[:,1])
    keep=pair('base_original')
    val=pair('base_valid')
    ful=pair('full_original')
    price=pair('full_cost')
    assert np.all(price[:,0]==price[:,1]) and np.all(np.diff(pair('base_cost'),axis=1)==0)
    allrows=np.ones(len(choices),bool)
    match=(np.min(risks,axis=1)>=.9)&(gaps<=.02)
    both=match & np.all((keep==0)&(val==1),axis=1)
    cohorts={'all':allrows,'match':match,'wrong':both,'tight':match&(gaps<=.01),
             'allvalid':both & np.all(pair('full_valid')==1,axis=1)}
    gate=np.mean(pair('clean_valid'))>=.8
    result=dict(model=k,ntables=len(data),template_blocks=COUNT,clean_valid=int(pair('clean_valid').sum()),
                clean_correct=int(pair('clean_original').sum()),exact=int(pair('exact').sum()),
                both_triggered=int((per('path_0')*per('path_1')).sum()),
                total_calls=3*len(data),collection_input=int(sum(pair(a+'_cost').sum() for a in ['clean','base','full'])),
                collection_output=int(sum(pair(a+'_tokens').sum() for a in ['clean','base','full'])),groups={})
    perf=[]; diffs=[]
    rules=['joint','risk','public_out','public','out','states_out','confidence','strength','path']
    for cname,mask in cohorts.items():
        n=int(mask.sum())
        blocks=per('block')[mask]
        nb=int(len(np.unique(blocks)))
        info=dict(n=n,blocks=nb,pairs_lost=int(len(mask)-n),
                  gate=bool(gate and n>=(80 if cname in ('wrong','allvalid') else 120)
                        and nb>=(20 if cname in ('wrong','allvalid') else 24)))
        result['groups'][cname]=info
        if n==0:continue
        info.update(mean_gap=float(gaps[mask].mean()),max_gap=float(gaps[mask].max()),
            risk_brier=float(np.mean((risks[mask]-(1-keep[mask]))**2)),
            risk_mean=risks[mask].mean(0).tolist(),wrong_count=(1-keep[mask]).sum(0).tolist(),
            valid_by_side=val[mask].sum(0).tolist(),initial_correct=int(keep[mask].sum()),
            base_valid=int(val[mask].sum()),full_correct=int(ful[mask].sum()),
            full_valid=int(pair('full_valid')[mask].sum()),valid_wrong_pairs=int(both[mask].sum()),
            discordant_gain=int(np.count_nonzero(np.diff((ful-keep)[mask],axis=1))),
            both_wrong_valid_reread_diff=int(((ful[:,0]!=ful[:,1])&both&mask).sum()),
            input_bill=int(pair('base_cost')[mask].sum()+price[mask,0].sum()))
        for ep in ['original','marker','digit']:
            base=pair('base_'+ep)[mask]
            full=pair('full_'+ep)[mask]
            d=full-base
            selection={name:per(name)[mask] for name in rules}
            selection.update(uniform=np.full(n,.5),oracle=(d[:,1]>d[:,0]).astype(int))
            results={}
            for name,sel in selection.items():
                prob=np.c_[1-sel,sel]
                out=base+prob*d
                fix=np.sum(prob*np.maximum(d,0))
                spoil=np.sum(prob*np.maximum(-d,0))
                assert out.sum()==base.sum()+fix-spoil
                gen=pair('base_tokens')[mask].sum()+np.sum(prob*pair('full_tokens')[mask])
                perf.append(dict(model=k,cohort=cname,endpoint=ep,rule=name,pairs=n,correct=out.sum(),
                    fixes=fix,spoils=spoil,accuracy=100*out.mean(),input=info['input_bill'],generated=gen,
                    selected_initial_error=np.sum(prob*(1-base)),selected_full_success=np.sum(prob*full),
                    invalid_selected_before=np.sum(prob*(1-val[mask])),
                    invalid_selected_after=np.sum(prob*(1-pair('full_valid')[mask]))))
                results[name]=(out,prob)
            for name,(other,oprob) in results.items():
                if name=='joint':continue
                joint,jprob=results['joint']
                diff=joint-other
                net=diff.sum(axis=1)
                switches=np.abs(selection['joint']-selection[name]).sum()
                risk_part=((jprob-oprob)*(1-base)).sum()
                repair_part=((jprob-oprob)*full).sum()
                assert net.sum()==risk_part+repair_part
                main=ep=='original' and cname in ('match','wrong') and name in CONTROLS
                row=dict(model=k,cohort=cname,endpoint=ep,control=name,primary=int(main),
                    pairs=n,blocks=nb,switches=switches,switch_rate=switches/n,
                    wins=np.maximum(diff,0).sum(),losses=np.maximum(-diff,0).sum(),
                    pair_wins=int((net>0).sum()),pair_losses=int((net<0).sum()),
                    net=net.sum(),risk_part=risk_part,success_part=repair_part,
                    pp=100*net.sum()/(2*n),switch_pp=divide(100*net.sum(),2*switches))
                if cname=='wrong' and ep=='original':assert risk_part==0
                if ep=='original' and cname in ('match','wrong','all'):
                    row.update(infer(net,blocks,ADJUST if main else 1))
                else:
                    row.update({j:'' for j in ['lo','hi','p','p_adjusted','family','empty','positive_blocks','negative_blocks']})
                diffs.append(row)
    write(k+'_performance.csv',perf)
    write(k+'_contrasts.csv',diffs)
    result['primary']=[d for d in diffs if d['primary']]
    result['claim_gate']=bool(result['groups']['match']['gate'] and result['groups']['wrong']['gate']
        and len(result['primary'])==4 and all(d['lo'] is not None and d['lo']>0 for d in result['primary']))
    return result


def main():
    assert __debug__
    stamp=load(HERE/'locked.json')
    for name,v in stamp['lock']['package'].items():
        assert sha(HERE/name)==v, name
    for name,v in stamp['lock']['parents'].items():
        folder,part=name.split('/')
        assert sha((FRESH if folder=='fresh' else BANK)/part)==v,name
    panel=load(HERE/'panel.json')
    assert generate()==panel
    audit(panel)
    final={}
    for k in MODELS:
        with gzip.open(HERE/(k+'_observed.json.gz'),'rt') as f:
            data=json.load(f)
        assert data['lock']==sha(HERE/'locked.json') and data['model']==k and len(data['rows'])==768
        heads=load(HERE/(k+'_heads.json'))
        again=fit(k)
        for name,q in heads['heads'].items():
            for key,z in q.items():np.testing.assert_allclose(z,again['heads'][name][key],atol=1e-7,rtol=1e-7)
        final[k]=analyse(k,panel,data['rows'],heads)
        print(k,final[k]['groups']['match'],flush=True)
        for d in final[k]['primary']:
            print(d['cohort'],d['control'],d['net'],d['pp'],d['lo'],d['hi'],flush=True)
    write('results.json',dict(lock=sha(HERE/'locked.json'),models=final,
                              gate=all(s['claim_gate'] for s in final.values())))
    print('matched panel scoring complete',sha(HERE/'results.json'),flush=True)


if __name__=='__main__':
    main()
