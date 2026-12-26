"""Independent, read-only checks of the estimates and fixed-bill certificates.

Run as python -B validation/verify28.py after extraction (NumPy only).
No model runtime, authors' paths, original optimizers or per-host settings.
"""
from collections import Counter,defaultdict
from pathlib import Path
from functools import lru_cache
import csv,gzip,hashlib,json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
A=ROOT/'audit'
Q=ROOT/'fresh'
ARMS=['base','obj','link','digit','full']
POLICIES=['keep','fixed','confidence','random','buy_direct','buy','direct','veto','fine','coarse']
if not __debug__:
    raise RuntimeError('The checks require assertions; do not run with -O.')


def js(p):
    return json.loads(p.read_text(encoding='utf8'))


def csvrows(p):
    with (gzip.open if p.suffix=='.gz' else open)(p,'rt',encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))


def readhashes():
    if (ROOT/'SHA256SUMS.txt').exists():
        for row in (ROOT/'SHA256SUMS.txt').read_text(encoding='utf8').splitlines():
            h,path=row.split('  ',1)
            assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==h,path
    for spec,base in [(js(A/'inputs.json'),ROOT),(js(A/'analysis_lock.json')['files'],A),
                      (js(Q/'frozen.json')['frozen']['files'],Q),(js(Q/'frozen.json')['frozen']['parents'],ROOT)]:
        for path,h in spec.items():
            assert hashlib.sha256((base/path).read_bytes()).hexdigest()==h,path


@lru_cache(None)
def boots(n):
    return np.random.default_rng(281234 if n==24 else 270699+n).integers(n,size=(50000,n))


def contrast(ys,ref,entry,n,m):
    delta=ys-ref
    positives=int((delta>0).sum())
    negatives=int((delta<0).sum())
    assert [positives,negatives]==[int(float(entry[name])) for name in
        (['path_only','other_only'] if n==24 else ['wins','losses'])]
    assert positives-negatives==int(float(entry['net']))
    grouped=delta.reshape(n,-1).mean(axis=1)*100
    bounds=np.quantile(grouped[boots(n)].mean(axis=1),[.025/m,1-.025/m])
    np.testing.assert_allclose([grouped.mean(),*bounds],[float(entry[q]) for q in ('pp','lo','hi')],rtol=0,atol=1e-9)
    return [positives,negatives,round(grouped.mean(),4)]


def policies(k):
    cases=csvrows(A/(k+'_cases.csv.gz'))
    trace=csvrows(A/(k+'_main_actions.csv.gz'))
    want=csvrows(A/(k+'_policy.csv'))
    deltas=csvrows(A/(k+'_contrasts.csv'))
    assert len(cases)==2560 and len(trace)==4*2560
    assert all((int(r['i']),int(r['g']),int(r['h']),int(r['batch']))==(i,i//5,i%5,i//40) for i,r in enumerate(cases))
    prices=np.array([[int(r[a+'_input']) for a in ARMS] for r in cases])
    ids=np.arange(len(cases))
    printed={}
    for cap in ['1.5','2','2.5','3']:
        plan=[r for r in trace if r['cap']==cap]
        assert [int(r['i']) for r in plan]==list(range(2560))
        for parser,field in [('original','_correct'),('marker','_alt')]:
            y=np.array([[int(r[a+field]) for a in ARMS] for r in cases])
            fail=np.array([[1-int(r[a+('_valid' if parser=='original' else '_alt_valid')]) for a in ARMS] for r in cases])
            final={}
            for pol in POLICIES:
                paid=np.array([int(r['bought']) for r in plan]) if pol in ['random','buy','buy_direct'] else np.zeros(2560,int)
                act=np.array([int(r[pol]) for r in plan])
                final[pol]=v=y[ids,act]
                bill=prices[:,0]*(1+paid)+prices[ids,act]*(act>0)
                left=np.floor(float(cap)*prices[:,0].reshape(64,40).sum(1))-bill.reshape(64,40).sum(1)
                assert left.min()>=0
                metrics=[v.sum(),(v>y[:,0]).sum(),(v<y[:,0]).sum(),fail[ids,act].sum(),paid.sum(),bill.sum(),left.sum()]
                expected,=[r for r in want if (r['design'],r['cap'],r['parser'],r['method'])==('main',cap,parser,pol)]
                assert metrics==[int(expected[c]) for c in ('correct','fixes','spoils','invalid','bought','total_input','unspent')]
                if cap=='2.5' and parser=='original':printed[pol]=int(v.sum())
            for x,z in [('buy','buy_direct'),('buy','confidence'),('fine','coarse')]:
                row,=[r for r in deltas if (r['design'],r['cap'],r['parser'],r['left'],r['right'])==('main',cap,parser,x,z)]
                contrast(final[x],final[z],row,64,8)
    allrows=csvrows(ROOT/'dev2'/('policies_'+k+'_2.5.csv.gz'))
    all_eval=js(ROOT/'dev2'/('results_'+k+'.json'))['budgets']['2.5']['totals']
    with gzip.open(ROOT/'dev2'/('lm_'+k+'_test.json.gz'),'rt',encoding='utf8') as f:
        raw=json.load(f)['rows']
    for row in cases:
        i=int(row['i'])
        for arm in ARMS:
            assert int(row[arm+'_correct'])==int(raw[i][arm]['parsed']==row['goal'])
    # Include the probe-on-every-case row, a different purchase pattern from 'buy'.
    for name in ['fixed_role_common']:
        actions=np.asarray([int(r[name]) for r in allrows])
        assert actions.min()>=0 and actions.max()<=4
        res=np.array([[int(r[a+'_correct']) for a in ARMS] for r in cases])
        invalid=np.array([[1-int(r[a+'_valid']) for a in ARMS] for r in cases])
        v=res[ids,actions]
        expected=all_eval[name]
        assert [int(expected[i]) for i in ('correct','repair','spoil','invalid')]==[v.sum(),
            (v>res[:,0]).sum(),(v<res[:,0]).sum(),invalid[ids,actions].sum()]
        bill=2*prices[:,0]+prices[ids,actions]*(actions>0)
        assert int(bill.sum())==int(expected['cost']) and expected['paid']==2560
        assert np.all(bill.reshape(-1,40).sum(1)<=np.floor(2.5*prices[:,0].reshape(-1,40).sum(1)))
        printed[name]=int(v.sum())
    print(k,'main decisions + scoring + budgets + 24 contrasts:',printed)


def dynamic(counts,patterns):
    # Independent DP: assign one case at a time, tracking achievable extrema
    # at each vector of used counts. No appeal to the subset-deficit solver.
    costs=[list(map(int,z)) for z,n in patterns.items() for _ in range(n)]
    @lru_cache(None)
    def go(remaining):
        j=len(costs)-sum(remaining)
        if j==len(costs):return 0,0
        vals=[]
        for a,m in enumerate(remaining):
            if m:
                after=list(remaining)
                after[a]-=1
                u,v=go(tuple(after))
                vals.append((u+costs[j][a],v+costs[j][a]))
        return min(x[0] for x in vals),max(x[1] for x in vals)
    return go(tuple(counts))


def bounds(k):
    for comp in ['forced','optional_role_direct','confidence']:
        groups=js(A/f'{k}_{comp}_groups.json')
        witnesses=csvrows(ROOT/'post3'/f'witness_{k}_{comp}.csv.gz')
        members=defaultdict(list)
        for r in witnesses:
            if r['stratum']=='budget':members[int(r['cell'])].append(r)
        assert len(members)==len(groups)
        combined=Counter();bills=Counter()
        for cell in groups:
            rs=members[cell['cell']]
            assert Counter(r['outcomes'] for r in rs)==cell['outcomes']
            for side in ['a','b']:
                counts,low,high=cell['bounds'][side]
                assert dynamic(counts,cell['outcomes'])==(low,high)
                for when in ('actual','lower','upper'):
                    chosen=[int(r[when+'_'+side]) for r in rs]
                    assert [chosen.count(i) for i in range(len(counts))]==counts
                    correct=sum(int(r['outcomes'][a]) for r,a in zip(rs,chosen))
                    if when!='actual':
                        assert correct==(low if (when=='lower')==(side=='a') else high)
                    combined[when]+=correct if side=='a' else -correct
                    for a,r in zip(chosen,rs):
                        bills[side,int(r['batch']),when]+=int(r['base_price'])*(1+int(r['paid_'+side]))+int(r['price'].split()[a])
        assert len(bills)==2*64*3
        for side in ['a','b']:
            for j in range(64):
                assert len({bills[side,j,st] for st in ('lower','actual','upper')})==1
        exp=js(A/f'{k}_quality.json')['bounds'][comp]
        assert dict(combined)==exp['totals']
        print(k,comp,'DP:',dict(combined),'128 batch bills unchanged')


def queries(k):
    panel=js(Q/'panel.json')
    cases=csvrows(Q/f'{k}_panel.csv')
    choices=csvrows(Q/f'{k}_selections.csv.gz')
    effects=csvrows(Q/f'{k}_effects.csv')
    perf=csvrows(Q/f'{k}_performance.csv')
    with gzip.open(Q/f'{k}_observed.json.gz','rt',encoding='utf8') as f:
        raw=json.load(f)
    assert len(cases)==len(raw)==384
    for j,(v,case) in enumerate(zip(raw,cases)):
        g,q,i=j//4,j//2%2,j%2
        r=panel[g]['queries'][q]
        assert (g,q,i)==(v['g'],v['q'],v['j'])
        # Independent reconstruction from the text, ignoring final digit values.
        import re
        tokens=re.findall(r'^([A-Z]) : ([a-z])$',r['text'],re.M)
        lookup=re.findall(r'^([a-z]) : [1-9]$',r['text'],re.M)
        obj=[a for a,b in tokens].index(r['query'])
        position=(obj,obj,lookup.index(tokens[obj][1]))
        touch=any(position[f] in [x,y] for f,x,y in v['base']['l11']['pairs'])
        assert int(case['predicted'])==int(touch)
        assert int(case['on'])==int(i==r['relevant'])
        for name in ['clean','base','auto','full']:
            assert int(case[name+'_original'])==int(v[name]['parsed']==r['goal'])
    for menu in ['full','auto']:
        costs=set()
        for parser in ['original','marker']:
            res={}
            for name in ('path','gain','confidence','source','direct','physical','disturbed','crossed','first'):
                rows=[r for r in choices if r['method']==name and r['menu']==menu]
                assert len(rows)==384
                take=np.array([int(float(r['chosen'])) for r in rows])
                assert np.all(take.reshape(-1,2).sum(1)==1)
                score=np.asarray([float(r['priority']) for r in rows]).reshape(-1,2)
                tie=np.array([r['tie'] for p in panel for r in p['queries']])
                expected=np.where(score[:,0]==score[:,1],tie,score.argmax(1))
                assert np.array_equal(take.reshape(-1,2).argmax(1),expected)
                if name=='path':assert list(score.ravel())==[int(v['predicted']) for v in cases]
                res[name]=np.array([int(r[(menu if t else 'base')+'_'+parser]) for t,r in zip(take,cases)])
                cost=sum(t*int(r[menu+'_cost']) for t,r in zip(take,cases))
                costs.add(cost)
                item,=[r for r in perf if (r['parser'],r['menu'],r['method'])==(parser,menu,name)]
                assert cost==float(item['extra_bill']) and res[name].sum()==float(item['correct'])
            for name in ['gain','confidence','source']:
                row,=[r for r in effects if (r['parser'],r['menu'],r['method'])==(parser,menu,name)]
                out=contrast(res['path'],res[name],row,24,12)
                if parser=='original':print(k,menu,name,'wins, losses, pp:',out)
        assert len(costs)==1
        print(k,menu,'one per question, common incremental bill',next(iter(costs)))


if __name__=='__main__':
    readhashes()
    for k in ['g9','q8']:
        policies(k)
        bounds(k)
        queries(k)
    print('PASS: all offline checks, no models loaded.')
