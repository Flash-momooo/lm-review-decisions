"""Predefined features. The scorer receives targets in a separate object."""
import gzip,json
from pathlib import Path
import numpy as np
from score import parse

ACT=['base','obj','link','digit','full','auto']
def read(k,split):
    with gzip.open(f'lm_{k}_{split}.json.gz','rt') as f:rows=json.load(f)['rows']
    data=json.loads(Path(f'split_{split}.json').read_text())['rows']
    assert all(data[i]['g']==i for i in range(len(data)))
    hset=[1,2,3] if split=='stress' else range(5)
    assert [(r['g'],r['h']) for r in rows]==[(i,h) for i in range(len(data)) for h in hset]
    return data,rows
def separate(data,rows,split,prefix=''):
    selected=[{key[len(prefix):]:val for key,val in r.items() if key.startswith(prefix) and
               key[len(prefix):] in ['base']+[i+str(j) for i in 'ABR' for j in range(3)]} for r in rows]
    groups=np.array([data[r['g']]['batch'] for r in rows])
    public=observe(selected,groups,split)
    target=dict(label=np.array([r['h'] for r in rows]),domain=np.array([data[r['g']]['domain'] for r in rows]),
                reverse=np.array([data[r['g']]['reverse'] for r in rows]),size=np.array([data[r['g']]['n'] for r in rows]))
    if split!='stress':
        public['cost']=np.array([[r[a]['input'] for a in ACT] for r in rows])
        target['Y']=np.array([[int(r[a]['parsed']==data[r['g']]['goal']) for a in ACT] for r in rows])
        target['valid']=np.array([[int(bool(r[a]['parsed'])) for a in ACT] for r in rows])
        target['generated']=np.array([[r[a]['tokens'] for a in ACT] for r in rows])
        target['seconds']=np.array([[r[a]['seconds'] for a in ACT] for r in rows])
        target['probe_seconds']={p:np.array([r[p+'0']['seconds'] for r in rows]) for p in 'ABR'}
        assert all(r[a]['parsed']==parse(r[a]) for r in rows for a in ACT)
    return public,target
def observe(records,groups,split):
    # No gold, pair, task split code, table identifier or outcome is a feature.
    for r in records:
        assert set(r)==set(['base']+[i+str(j) for i in 'ABR' for j in range(3)])
    b=[r['base'] for r in records]
    out=np.asarray([r['stats'] for r in b])
    # Exclude injection-block measurements from the default decision route.
    last=np.asarray([r['l11']['last']+r['l23']['last'] for r in b])
    gains=np.asarray([[z[0] for z in r['l11']['best']] for r in b])
    top=np.argmax(gains,axis=1)
    flags=(gains>0).astype(int)
    code=np.where(flags.sum(1)>1,4,np.where(flags.sum(1)==0,0,top+1))
    ids={};resp={}
    for p in 'ABR':
        idx=np.asarray([[r[p+str(j)]['edit'][0][1:] for j in range(3)] for r in records])
        ids[p]=np.eye(5)[idx].sum(axis=2)
        resp[p]=np.array([[r[p+str(j)]['r'] for j in range(3)] for r in records])
    rng=np.random.default_rng({'train':27101,'dev':27102,'test':27103,'stress':27104}[split])
    return dict(out=out,last=last,gain=gains,source=top,code=code,ids=ids,resp=resp,
        perm=rng.random((len(out),3)).argsort(1),switch=rng.random((len(out),3,1))<.5,
        ties=rng.random(len(out)),batch=groups,compare=rng.random(len(out)))
def features(o,key):
    if key=='out':return o['out']
    if key=='passive':return np.c_[o['out'],o['last']]
    if key=='lex':return np.c_[o['out'],o['last'],o['gain']]
    if key in ('six','six_pseudo'):
        a,b=o['resp']['A'],o['resp']['B']
        if key=='six_pseudo':
            a,b=np.where(o['switch'],a,b),np.where(o['switch'],b,a)
        parts=[o['ids']['A'],o['ids']['B'],a,b]
    else:
        p,mode=key.split('_')
        a=o['resp'][p]
        ix=o['ids'][p]
        if mode=='pseudo':a=np.take_along_axis(a,o['perm'][:,:,None],axis=1)
        if mode=='identity':a=np.zeros_like(a)
        if mode=='bare':ix=np.zeros_like(ix)
        if mode=='bit':
            a=a.copy()
            a[:,:,:3]=a[:,:,4:]=0
        if mode=='bag':
            order=a[:,:,5].argsort(1)
            a=np.take_along_axis(a,order[:,:,None],axis=1)
            ix=np.zeros_like(ix)
        parts=[ix,a]
    return np.column_stack([o['out']]+[v.reshape(len(v),-1) for v in parts])
def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-35,35)))
class Model:
    """Independent binomial heads, L2=4, unpenalized intercept, train-only standardization."""
    def __init__(self,X,Y):
        self.m=X.mean(0)
        self.sd=X.std(0)
        self.sd[self.sd<1e-7]=1
        x=self.design(X)
        weights=[]
        for y in Y.T:
            w=np.zeros(x.shape[1])
            if np.ptp(y)==0:
                w[-1]=np.log((y.sum()+0.5)/(len(y)-y.sum()+0.5))
            else:
                pen=np.full(len(w),4.)
                pen[-1]=0
                def loss(w):
                    z=x@w
                    return (np.logaddexp(0,z)-y*z).sum()+.5*np.dot(pen,w*w)
                for _ in range(50):
                    p=sigmoid(x@w)
                    g=x.T@(p-y)+pen*w
                    if np.max(np.abs(g))<1e-7:break
                    h=x.T@((p*(1-p))[:,None]*x)+np.diag(pen)
                    step=np.linalg.solve(h,g)
                    size=1
                    old=loss(w)
                    while size>1e-7 and loss(w-size*step)>old-0.0001*size*g.dot(step):size/=2
                    w-=size*step
                assert np.max(np.abs(x.T@(sigmoid(x@w)-y)+pen*w))<1e-4
            weights.append(w)
        self.W=np.column_stack(weights)
    def design(self,X):
        return np.c_[np.clip((X-self.m)/self.sd,-8,8),np.ones(len(X))]
    def __call__(self,X,normalize=False):
        y=sigmoid(self.design(X)@self.W)
        return y/y.sum(1,keepdims=True) if normalize else y
    def export(self):
        return dict(mean=self.m.tolist(),sd=self.sd.tolist(),W=self.W.tolist())
LOC=['out','passive','lex','six','six_pseudo']+[p+'_'+m for p in 'ABR' for m in ('all','pseudo','identity','bare','bit','bag')]
def classifiers(train,truth,which=None):
    take=(truth['label']>0)&(truth['label']<4)
    if which is not None:take&=which
    target=np.eye(5)[truth['label'][take],1:4]
    return {name:Model(features(train,name)[take],target) for name in LOC}
def locate(fits,o):
    return {**{k:np.argmax(f(features(o,k)),1) for k,f in fits.items()},'anchor':o['source']}
