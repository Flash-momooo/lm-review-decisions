"""Frozen endpoint and paired source-level analysis."""
import re,json,hashlib,gzip,sys
from pathlib import Path
import numpy as np
from collections import Counter
cfg=json.loads(Path('protocol.json').read_text())
def parse(row):
    if not row['terminated']:return ''
    s=row['answer'].strip().replace('*','').replace(chr(96),'').replace('$','')
    s=re.sub(r'\\boxed\{\s*([1-9])\s*\}',r'\1',s)
    last=s.splitlines()[-1].strip() if s else ''
    m=re.fullmatch(r'[\s(#]*([1-9])[\s.)!]*',last)
    if m:return m[1]
    m=re.search(r'(?i)\b(?:answer|code|digit|result|value|output)\b[^0-9\n]{0,50}(?<!\d)([1-9])[\s.)!]*$',s)
    if m:return m[1]
    values=set(re.findall(r'(?<!\w)[1-9](?!\w)',s))
    return values.pop() if len(values)==1 else ''
def value(r,ep):
    if ep=='free':return parse(r)
    if ep=='strict':return r['answer'].strip() if r['terminated'] else ''
    return r[ep]
def ok(r,ep='free'):return int(value(r,ep)==r['goal'])
def valid(r,ep='free'):return int(value(r,ep) in list('123456789'))
def pair(a,b,ep='free'):
    v=np.array([ok(i,ep) for i in a])
    u=np.array([ok(i,ep) for i in b])
    va=np.array([valid(i,ep) for i in a])
    vb=np.array([valid(i,ep) for i in b])
    return dict(a_wins=int((v>u).sum()),b_wins=int((v<u).sum()),delta=int(v.sum()-u.sum()),
        paired_valid=int((va*vb).sum()),valid_delta=int(((v-u)*va*vb).sum()),
        bounds=[int(v.sum()-u.sum()-(1-vb).sum()),int(v.sum()-u.sum()+(1-va).sum())])
def simple(a):
    return dict(n=len(a),ended=sum(x['terminated'] for x in a),
        input=sum(x['input'] for x in a),generated=sum(x['tokens'] for x in a),
        **{ep:[sum(valid(r,ep) for r in a),sum(ok(r,ep) for r in a)] for ep in ('first','free','strict','digit')})
def score(k):
    path=Path('out_'+k+'.json.gz')
    with gzip.open(path,'rt') as f:data=json.load(f)
    groups={a:[r for r in data['rows'] if r['arm']==a] for a in ['history']+list(cfg['arms'])}
    base=groups['base']
    assert len(base)==144 and len(groups['clean'])==48 and len(groups['history'])==192
    assert all(len({x['i'] for x in rows})==len(rows) for rows in groups.values())
    for a,rows in groups.items():
        if a in ('history','clean'):continue
        assert all((i['i'],i['goal'])==(j['i'],j['goal']) for i,j in zip(rows,base)) and len(rows)==144
        assert all(i['norms'][0]>0 for i in rows)
        if a in ('undo','sync','offcopy','blind','offsite'):assert all(i['norms'][1]>0 for i in rows)
    for a in ['masked','sync','target','offcopy']:
        assert [r['input'] for r in groups[a]]==[r['input'] for r in groups['full']]
    def tab(rows):
        d=simple(rows)
        d['by_task']={n:simple([x for x in rows if x['n']==n]) for n in [4,5]}
        return d
    results={a:tab(rows) for a,rows in groups.items()}
    for a,rows in groups.items():
        if a not in ('history','clean'):
            results[a]['vs_base']=pair(rows,base)
            results[a]['by_field']={j:simple([x for x in rows if x['h']==j]) for j in range(3)}
            results[a]['norm2']=float(np.mean([r['norms'][1] for r in rows]))
    for key in ['history','base','clean']:
        rs=groups[key]
        results[key]['first_to_free']=dict(prev_invalid_now_correct=sum(not valid(r,'first') and ok(r) for r in rs),
            lost=sum(ok(r,'first') and not ok(r) for r in rs),first_hist=Counter(r['first'] for r in rs).most_common(6))
    check=sum(r['answer']==groups['clean'][r['i']//4]['answer'] for r in groups['undo'])
    rng=np.random.default_rng(cfg['seed'])
    draws=rng.integers(0,24,(cfg['bootstrap'],2,24))+np.array([0,24])[None,:,None]
    comparisons={}
    for a,b in cfg['contrasts']:
        c=pair(groups[a],groups[b])
        for ep in ['free','digit','strict']:
            dif=np.array([ok(i,ep)-ok(j,ep) for i,j in zip(groups[a],groups[b])]).reshape(48,3).mean(1)
            low,high=np.quantile(dif[draws].mean((1,2)),[.05/16,1-.05/16])
            c[ep]=[float(dif.mean()),float(low),float(high)]
        comparisons[a+'-'+b]=c
    return dict(meta=data['meta'],sha256=hashlib.sha256(path.read_bytes()).hexdigest(),arms=results,
                gate=results['clean']['free'][0]/48>=.8,undo_same_text=check,contrasts=comparisons,
                exact_blind=sum(set(r['pos'][:2])==set(r['pos'][2:]) for r in groups['blind']))
if __name__=='__main__':
    for f,v in json.loads(Path('mi26_lock.json').read_text()).items():assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==v
    assert parse(dict(answer='To look up 7, read A. The answer is **5**.',terminated=True))=='5'
    assert not parse(dict(answer='2 or 3',terminated=True))
    assert not parse(dict(answer='5',terminated=False))
    for k in ['q8','g9']:
        if not Path('out_'+k+'.json.gz').exists():continue
        result=score(k)
        file=Path('out_'+k+'_score.json')
        body=json.dumps(result,indent=2)
        if file.exists() or 'verify' in sys.argv:assert body==file.read_text()
        else:file.write_text(body)
        print(k,result['meta'],result['gate'],result['undo_same_text'])
        for name,r in result['arms'].items():print(name,r['free'],r['first'],r['digit'])
