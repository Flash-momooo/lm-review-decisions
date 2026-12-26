"""Batch policies access only purchased responses. Costs are input tokens, including the first pass."""
import numpy as np
from features27 import Model,features

def bundle(o,name,idx):
    if name=='free':return features(o,'lex')[idx]
    if name=='out':return features(o,'out')[idx]
    if name=='passive':return features(o,'passive')[idx]
    return np.c_[features(o,'lex')[idx],o['ids'][name][idx,0],o['resp'][name][idx,0]]

class Rule:
    def __init__(self,train,labels,dev,valid,name):
        self.name=name
        x=bundle(train,name,slice(None))
        self.xmean=x.mean(0)
        self.source=Model(x,np.eye(5)[labels['label']])
        self.direct=Model(x,labels['Y'])
        # Only a development-set cutoff; no distribution-free claim on shifted tasks.
        pred=self.source(bundle(dev,name,slice(None)),True)
        indexed=pred[np.arange(len(pred)),valid['label']]
        self.cut=float(np.sort(indexed)[max(int(np.floor((len(indexed)+1)*.10))-1,0)])
        self.avg=np.array([labels['Y'][labels['label']==s].mean(0) for s in range(5)])
    def predict(self,o,ix,flavor='observed'):
        X=bundle(o,self.name,ix)
        if flavor=='average':
            X[:,-6:]=self.xmean[-6:]
        elif flavor=='shuffled':
            X[:,-6:]=np.roll(X[:,-6:],1,axis=0)
        proba=self.source(X,True)
        d=self.direct(X)
        # Every recommendation has to beat keeping the answer under every
        # candidate for local review. Global review is an explicit fallback.
        states=proba>=self.cut
        states[np.arange(len(X)),proba.argmax(1)]=True
        delta=self.avg-self.avg[:,0:1]
        eligible=(states[:,:,None]&(delta[None,:,:]<=0)).sum(1)==0
        expected=proba@delta
        common=np.zeros_like(d)
        common[:,1:4]=np.where(eligible[:,1:4],expected[:,1:4],-1.)
        common[:,4:]=expected[:,4:]
        diagnose=np.zeros_like(d)
        winner=proba.argmax(1)
        act=np.minimum(winner,4)
        diag_gain=expected[np.arange(len(winner)),act]
        diagnose[np.arange(len(winner)),act]=np.maximum(diag_gain,0)
        return dict(direct=d-d[:,0:1],common=common,diagnose=diagnose,
                    prob=proba,width=states.sum(1),has_local=eligible[:,1:4].any(1))
    def dump(self):
        return dict(name=self.name,source=self.source.export(),direct=self.direct.export(),cut=self.cut,
                    avg=self.avg.tolist(),xmean=self.xmean.tolist())

def fitpolicy(train,labels,dev,valid):
    return {k:Rule(train,labels,dev,valid,k) for k in ['out','passive','free','A','B','R']}

def purchase(o,scores,kind,cap):
    # Same list for all post-purchase policies. Ranking never uses a purchased value.
    idx=np.zeros(len(o['out']),bool)
    if kind=='none':return idx
    if kind=='fixed':
        if cap<2:raise ValueError('not feasible')
        return ~idx
    assert kind=='optional'
    unc=scores['prob'].max(1)
    for b in np.unique(o['batch']):
        take=np.flatnonzero(o['batch']==b)
        order=np.lexsort((o['ties'][take],unc[take]))
        for j in take[order[:len(take)//5]]:
            if unc[j]<0.9:idx[j]=True
    return idx

def conditional(o,rules,paid,p,flavor='observed'):
    scores=rules['free'].predict(o,slice(None))
    # Frozen acquired subset; only this part of the field-response array is exposed.
    for b in np.unique(o['batch']):
        ix=np.flatnonzero(paid&(o['batch']==b))
        if not len(ix):continue
        ix=ix[np.argsort(o['compare'][ix])]
        if flavor=='passive':continue
        part=rules[p].predict(o,ix,flavor)
        for k in scores:scores[k][ix]=part[k]
    return scores

def allocate(o,cap,paid,kind,gain=None,columns=5):
    n=len(paid)
    act=np.zeros(n,int)
    costs=o['cost']
    for b in np.unique(o['batch']):
        ix=np.flatnonzero(o['batch']==b)
        start=costs[ix,0].sum()
        budget=int(np.floor(cap*start))-start-costs[ix,0]@paid[ix]
        assert budget>=0
        ranking=[]
        if kind not in ('keep','replay'):
            for j in ix:
                if kind in ('confidence','fixedfull'):
                    score=o['out'][j,0] if kind=='confidence' else 0
                    ranking.append((score,o['ties'][j],4,j))
                else:
                    for a in range(1,columns):
                        if gain[j,a]>0:
                            ranking.append((-gain[j,a]/costs[j,a],o['ties'][j],a,j))
        if kind=='replay':
            # At most one fresh prefill for a nonempty predicted transposition set.
            for j in ix:
                if o['code'][j]!=0:
                    ranking.append((-o['gain'][j].max(),o['ties'][j],5,j))
        for _,__,a,j in sorted(ranking):
            if not act[j] and costs[j,a]<=budget:
                act[j]=a
                budget-=costs[j,a]
        assert budget>=0
    return act

def runpolicies(o,rules,chosen,cap):
    nil=purchase(o,None,'none',cap)
    free=rules['free'].predict(o,slice(None))
    traces={}
    def emit(name,paid,kind,gain=None,probe=None,columns=5):
        act=allocate(o,cap,paid,kind,gain,columns)
        traces[name]=(act,paid,probe)
    for k in ['keep','confidence','fixedfull','replay']:emit(k,nil,k)
    for selector in ('out','passive'):
        emit(selector,nil,'direct',rules[selector].predict(o,slice(None))['direct'])
    for k in ('direct','common','diagnose'):
        emit('free_'+k,nil,k,free[k])
    emit('free_expanded',nil,'direct',free['direct'],columns=6)
    for strategy in ('fixed','optional'):
        if cap<2 and strategy=='fixed':continue
        paid=purchase(o,free,strategy,cap)
        for p in (chosen,'R'):
            tag=strategy+('_role' if p==chosen else '_random')
            scores=conditional(o,rules,paid,p)
            for k in ('direct','common','diagnose'):
                emit(tag+'_'+k,paid,k,scores[k],p)
            emit(tag+'_expanded',paid,'direct',scores['direct'],p,6)
            if p==chosen:
                for flavor in ('shuffled','average','passive'):
                    alt=conditional(o,rules,paid,p,flavor)
                    for k in ('common','direct'):
                        emit(tag+'_'+k+'_'+flavor,paid,k,alt[k],p)
    return traces

def evaluate(o,target,trace,cap):
    act,paid,p=trace
    ix=np.arange(len(act))
    final=target['Y'][ix,act]
    initial=target['Y'][:,0]
    valid=target['valid'][ix,act]
    inp=o['cost']
    cost=inp[:,0]*(1+paid.astype(int))+inp[ix,act]*(act!=0)
    for b in np.unique(o['batch']):
        sub=o['batch']==b
        assert cost[sub].sum()<=cap*inp[sub,0].sum()
    gen=target['generated']
    times=target['seconds']
    estimate=times[:,0]+times[ix,act]*(act!=0)
    if p is not None:estimate+=target['probe_seconds'][p]*paid
    return dict(correct=final,repair=(final>initial).astype(int),spoil=(final<initial).astype(int),
                invalid=1-valid,paid=paid.astype(int),act=act,cost=cost,
                output=gen[:,0]+gen[ix,act]*(act!=0),amortized=estimate)
