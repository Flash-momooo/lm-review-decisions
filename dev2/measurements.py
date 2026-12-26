"""Paired scoring for source, replay and copy stress. All conditions retained."""
import numpy as np
from functools import lru_cache
from collections import Counter
import json,io,csv,gzip,itertools
from pathlib import Path
from score import parse
def archive(file,rows):
    with gzip.open(file,'wt',encoding='utf8',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
def jwrite(file,body):
    def convert(v):
        if isinstance(v,np.ndarray):return v.tolist()
        if isinstance(v,np.generic):return v.item()
        raise TypeError(type(v).__name__)
    new=json.dumps(body,ensure_ascii=False,indent=2,default=convert,allow_nan=False)
    p=Path(file)
    if p.exists():assert json.loads(p.read_text())==json.loads(new),file
    else:p.write_text(new)
@lru_cache(None)
def draws(b):
    return np.random.default_rng(270699+b).integers(b,size=(50000,b))
def vector_ci(v,g,adjust=8):
    v=np.asarray(v,float)
    group=np.unique(g)
    means=np.array([v[g==i].mean() for i in group])
    assert abs(v.mean()-means.mean())<1e-9
    levels=.025/adjust
    bounds=np.quantile(means[draws(len(group))].mean(1),[levels,1-levels])
    return [float(v.mean()),*bounds.tolist()]
def compare(first,second,grp,adjust=8):
    diff=np.asarray(first,int)-np.asarray(second,int)
    chunks=np.unique(grp)
    return dict(n=len(diff),wins=int((diff==1).sum()),losses=int((diff==-1).sum()),
                diff=int(diff.sum()),ci=vector_ci(diff,grp,adjust),
                batches=len(chunks),identical_batches=int(sum(not np.any(diff[grp==i]) for i in chunks)))
def answer(row):
    p=parse(row)
    assert p==row['parsed']
    return p
def stripped(r):
    txt=r['answer']
    return parse(dict(r,answer=txt.split('<end_of_turn>')[0],terminated=('<end_of_turn>' in txt or r['terminated'])))
def answers(rs,goals):
    return np.array([answer(r)==v for r,v in zip(rs,goals)],int)
def endpoint(rs,goals,base):
    y=answers(rs,goals)
    return dict(n=len(rs),correct=int(y.sum()),valid=sum(bool(answer(r)) for r in rs),
                truncated=sum(not r['terminated'] for r in rs),strict=sum(r['terminated'] and r['answer'].strip()==v for r,v in zip(rs,goals)),
                first=sum(r['first']==v for r,v in zip(rs,goals)),digit=sum(r['digit']==v for r,v in zip(rs,goals)),
                stripped=sum(stripped(r)==v for r,v in zip(rs,goals)),repair=int((y>base).sum()),spoil=int((y<base).sum()),
                inp=sum(r['input'] for r in rs),generation=sum(r['tokens'] for r in rs),
                first_common=Counter(r['first'] for r in rs).most_common(3))
def canon(x):return sorted(map(tuple,x))
def sets(data,rows,key,block=11,kind='main'):
    out=[]
    for r in rows:
        actual=data[r['g']]['histories'][r['h']]
        if kind=='nuisance':actual=r['nuisance']
        if kind=='normal':actual=[]
        det=r[key]['l'+str(block)]
        fields=[p[0] for p in det['pairs']]
        hit=canon(det['pairs'])==canon(actual)
        correct=sorted(fields)==sorted([p[0] for p in actual])
        out.append([hit,correct,len(fields),max(range(3),key=lambda z:det['best'][z][0])==r['h']-1])
    return np.asarray(out,int)
def sumset(k):
    return dict(n=len(k),exact=int(k[:,0].sum()),field_set=int(k[:,1].sum()),any=int((k[:,2]>0).sum()),
                proposals=int(k[:,2].sum()),top_single=int(k[:,3].sum()))
def study(data,rows,k):
    H=np.array([r['h'] for r in rows])
    G=np.array([data[r['g']]['batch'] for r in rows])
    goals=[data[r['g']]['goal'] for r in rows]
    singles=(H>=1)&(H<=3)
    same=[r for r in rows if 'inverse' in r]
    assert len(same)==len(rows)
    arms=['base','obj','link','digit','full','auto','delay','inverse','oracle_late','scramble','known','blind']
    obs={a:[r[a] for r in rows] for a in arms}
    y={a:answers(obs[a],goals) for a in arms}
    subgroups=dict(all=np.ones(len(rows),bool),normal=(H==0),single=singles,double=(H==4),
                   obj=H==1,link=H==2,digit=H==3)
    score={};detect={}
    for name,idx in subgroups.items():
        sub=np.flatnonzero(idx)
        score[name]={a:endpoint([obs[a][i] for i in sub],[goals[i] for i in sub],y['base'][idx]) for a in arms}
        detect[name]={str(j):sumset(sets(data,rows,'base',j)[idx]) for j in (3,11,23)}
    exact={}
    for a in ('auto','delay','known','blind','scramble','inverse'):
        exact[a]=np.array([int(canon(r[a]['edit'])==canon(data[r['g']]['histories'][r['h']])) for r in rows])
    assert np.array_equal(exact['auto'],sets(data,rows,'base')[:,0])
    assert np.array_equal(exact['auto'],exact['delay'])
    assert exact['inverse'].all()
    # Check whether a correct site sufficed, independently of all policy selection.
    exacts={}
    for a in exact:
        t=exact[a][singles].astype(bool)
        exacts[a]=dict(n=len(t),hit=t.sum(),correct_when_hit=y[a][singles][t].sum(),
                correct_when_miss=y[a][singles][~t].sum(),clean_text_match=sum(r[a]['answer']==r['inverse']['answer'] for r in rows if r['h'] in (1,2,3)))
    for r,is_hit in zip(rows,exact['auto']):
        if is_hit:
            assert r['auto']['answer']==r['inverse']['answer']
    def pair(i,j):
        return compare(i[singles],j[singles],G[singles])
    main=dict(pair_known_blind=pair(exact['known'],exact['blind']),
              auto_blind=pair(y['auto'],y['blind']),auto_delay=pair(y['auto'],y['delay']),
              auto_full=pair(y['auto'],y['full']))
    pv=[]
    for i,r in enumerate(rows):
        pv.append(dict(g=r['g'],h=r['h'],batch=G[i],goal=goals[i],truth=json.dumps(data[r['g']]['histories'][r['h']]),
                estimated=json.dumps(r['auto']['edit']),**{a:obs[a][i]['parsed'] or 'NA' for a in arms},
                **{a+'_exact':exact[a][i] for a in exact}))
    archive('paired_'+k+'.csv.gz',pv)
    return dict(scores=score,detector=detect,primary=main,exact_singles=exacts,
                text_oracle_without_full=int(y['base'][singles].size-np.stack([y[u][singles] for u in ['base','obj','link','digit']]).max(0).sum()),
                correct_after_perfect_field=int(sum(y[a][H==j].sum() for j,a in enumerate(arms[1:4],1))),
                impossible_local=int((np.stack([y[a][singles] for a in ['obj','link','digit']]).max(0)==0).sum()),
                impossible_text=int((np.stack([y[a][singles] for a in arms[:5]]).max(0)==0).sum()),
                recovery_vs_reference=dict(auto_answer_agree=int((y['auto']==y['inverse']).sum()),
                            inverse_correct=int(y['inverse'].sum()),always=len(rows)))
def stress_study(data,rows,k):
    with gzip.open(f'control_{k}.json.gz','rt') as f:other=json.load(f)
    assert [(r['g'],r['h']) for r in rows]==[(r['g'],r['h']) for r in other]
    rs=[{**r,**z} for r,z in zip(rows,other)]
    goals=[data[r['g']]['goal'] for r in rows]
    grp=np.array([data[r['g']]['batch'] for r in rows])
    keys=['clean','base','irrelevant','irrelevant_auto','axis','axis_auto','axis_oracle',
          'prot_base','prot_auto','prot_full','prot_restore_protected','auto','inverse','copy_clean','full',
          'copy_second','sync','off','off_scale','matched']+['lag'+str(j) for j in [1,4,8,16,20]]
    obs={a:[r[a] for r in rs] for a in keys}
    y={a:answers(obs[a],goals) for a in keys}
    assert all(r['clean']['answer']==r['inverse']['answer'] for r in rs)
    score={a:endpoint(obs[a],goals,y['base']) for a in keys}
    for a in keys:
        score[a]['text_like_clean']=sum(r[a]['answer']==r['clean']['answer'] for r in rs)
        score[a]['new_errors_vs_clean']=int((y[a]<y['clean']).sum())
        score[a]['improvements_vs_clean']=int((y[a]>y['clean']).sum())
    comp={'second_when_first_bad':('full','sync'),'first_when_second_bad':('copy_second','sync'),
          'one_clean_later_vs_earlier':('full','copy_second'),'matched_off_vs_sync':('matched','sync')}
    main={name:compare(y[a],y[b],grp) for name,(a,b) in comp.items()}
    interaction=vector_ci(y['copy_clean']-y['full']-y['copy_second']+y['sync'],grp,1)
    rates={a:compare(y[a],y[b],grp,1) for a,b in [('auto','base'),('prot_auto','prot_base'),('axis_auto','axis'),('irrelevant_auto','irrelevant')]}
    detects={}
    for a,kind in [('base','main'),('axis','main'),('prot_base','main'),('clean','normal'),('irrelevant','nuisance')]:
        st=sets(data,rs,a,11,kind)
        detects[a]={str(j):sumset(sets(data,rs,a,j,kind)) for j in (3,11,23)}
        detects[a]['same_answer_and_hit']=int(((y[a]==y['clean'])&(st[:,0]==1)).sum())
        detects[a]['correct_and_hit']=int(((y[a]==1)&(st[:,0]==1)).sum())
    ratios=[r['matched']['norm']/r['sync']['norm'] for r in rs]
    norms={a:float(np.mean([r[a]['norms'][0][1] for r in rs])) for a in ['base','axis','prot_base','irrelevant']}
    archive('stress_pairs_'+k+'.csv.gz',[dict(g=r['g'],h=r['h'],goal=goals[i],**{a:r[a]['parsed'] or 'NA' for a in keys},
        predicted=json.dumps(r['base']['l11']['pairs']),nuisance=json.dumps(r['nuisance']),
        nuisance_predicted=json.dumps(r['irrelevant']['l11']['pairs'])) for i,r in enumerate(rs)])
    return dict(scores=score,primary=main,interaction=interaction,repairs=rates,detector=detects,norms=norms,
        norm_match=dict(min=min(ratios),max=max(ratios),mean=np.mean(ratios)),
        max_energy_discrepancy=max(r['axis']['energy_error'] for r in rs))
