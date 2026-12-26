"""Independent scalar enumeration of MI-02. No old simulator imported."""
import itertools as it
import json
import functools
import numpy as np
from pathlib import Path
from collections import Counter, defaultdict

saved = np.load('old02_result_arrays.npz')
ref = json.loads(Path('old02_result.json').read_text())
perms=list(it.permutations(range(4)))
def build(switched):
    result=[]
    for p,q,start,partner in it.product(perms,perms,range(4),range(4)):
        if start==partner:continue
        conflict=next((start+i)%4 for i in (1,2,3) if (start+i)%4!=partner)
        clean=[start,p[start],q[p[start]]]
        other=[partner,p[conflict if switched else partner],q[p[partner]]]
        def route(mask,probe=None):
            z=start
            for k,op in enumerate((range(4),p,q)):
                z=op[z]
                if mask&(4>>k):
                    if z==clean[k]:z=other[k]
                    elif z==other[k]:z=clean[k]
                if probe is not None and probe//4==k:
                    pool=[a for a in range(4) if a!=probe%4]
                    if z in pool:z=pool[(pool.index(z)+1)%3]
            return z
        heads=[route(h) for h in range(8)]
        cases=[]
        for h,y in enumerate(heads):
            bits=[int(route(h,j)!=y) for j in range(12)]
            acts=[int(heads[m]==clean[-1]) for m in (h,h&1,h&6,0,h^1)]
            priv=[bits[k*4+clean[k]] for k in range(3)]
            cases.append([y]+bits+acts+priv)
        result.append(cases)
    table=np.array(result,dtype=int)
    prefix='s' if switched else 'n'
    for idx,sub in enumerate([table[:,:,0],table[:,:,1:13],table[:,:,13:18],table[:,:,18:]]):
        assert np.array_equal(sub,saved[prefix+str(idx)]),(idx,switched)
    return table

def solve(name,allrows,masks):
    previous=ref[name]
    X=allrows[:,masks].reshape(-1,21)
    src=np.tile(masks,len(allrows))
    scores=np.c_[np.eye(8,dtype=int)[src],X[:,13:18]]
    unique,groups=np.unique(X[:,:13],axis=0,return_inverse=True)
    ss=np.zeros((len(unique),13),int)
    np.add.at(ss,groups.reshape(-1),scores)
    def rate(agg):
        return np.stack([agg[:,c].max(1) for c in (list(range(8)),[8,9,10],[8,9,10,11],[8,9,10,12])],axis=1).sum(0)
    def query(cols):
        key=unique[:,0].copy()
        for j in cols:key=2*key+unique[:,1+j]
        sums=np.zeros((key.max()+1,13),int)
        np.add.at(sums,key,ss)
        return rate(sums)
    for it0 in previous['budget']:
        k=it0['k']
        for p,v in zip(it.combinations(range(12),k),it0['panels'],strict=True):
            assert query(p).tolist()==v
    # Verify adaptive optimum independently by support bit masks.
    def adaptive(k):
        part=[sum(1<<int(i) for i in np.flatnonzero(y)) for y in unique[:,1:].T]
        @functools.lru_cache(None)
        def walk(sub,j):
            idx=[i for i in range(len(unique)) if (sub>>i)&1]
            best=rate(ss[idx].sum(0,keepdims=True))
            if j:
                for bits in part:
                    a=sub&bits
                    if 0<a<sub:best=np.maximum(best,walk(a,j-1)+walk(sub^a,j-1))
            return best
        return sum(walk(sum(1<<int(i) for i in np.flatnonzero(unique[:,0]==z)),k) for z in range(4))
    for k in range(4):
        np.testing.assert_allclose(adaptive(k)/len(X),previous['budget'][k]['adaptive'],atol=1e-12,rtol=0)
    np.testing.assert_allclose(rate(ss)/len(X),previous['all12'],atol=1e-12,rtol=0)
    w={}
    for tag,idx in previous['witness'].items():
        assert len(set(map(tuple,X[idx,:13])))==1
        if tag=='action':
            assert not X[idx,13:16].all(0).any()
        else:assert len(set(src[idx]))>1
        w[tag]=[dict(context=int(i//len(masks)),mask=int(src[i]),record=X[i,:13].tolist(),local_ok=X[i,13:16].tolist()) for i in idx]
    def summary(bit):
        return dict(fixed=[e['fixed'][bit] for e in previous['budget']],
                    adaptive=[e['adaptive'][bit] for e in previous['budget']],full=previous['all12'][bit])
    return dict(histories=len(X),classes=len(ss),privileged=previous['privileged'],
                source=summary(0),local=summary(1),reset=summary(2),toggle=summary(3),witness=w,
                all_12_guaranteed=[bool(v==len(X)) for v in rate(ss)],
                contradictory_field_records=int((np.count_nonzero(ss[:,:8],axis=1)>1).sum()),
                no_common_local_records=int((ss[:,8:11].max(1)<ss[:,:8].sum(1)).sum()))
nom=build(False)
alt=build(True)
report={}
for label,rows in [('nominal',nom),('changed',alt),('pooled',np.concatenate([nom,alt]))]:
    for suf,m in [('single',[4,2,1]),('all',list(range(8)))]:
        r=solve(label+'_'+suf,rows,m)
        report[label+'_'+suf]=r
        print(label,suf,r['histories'],r['classes'],[r[k]['full'] for k in ('source','local','reset','toggle')])
Path("checked_finite.json").write_text(json.dumps(report,indent=2))
