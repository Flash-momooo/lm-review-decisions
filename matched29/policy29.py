"""Two proper-score heads fitted to previous, disjoint development runs."""
import gzip
import json
import os
import sys
from pathlib import Path
import numpy as np
from design29 import BANK, addresses, load

origin = Path.cwd()
try:
    sys.path.insert(0, str(BANK))
    os.chdir(BANK)
    from features27 import Model, sigmoid
    from measurements import answer, stripped
finally:
    os.chdir(origin)

HEADS = ('joint', 'public_out', 'out', 'public', 'states_out')
CONTROLS = ('risk', 'public_out')


def public(r):
    left, _, right = addresses(r)
    n = r['n']-1
    return dict(addr=(left, left, right),
                info=[n+1, r['domain'], r['reverse'], left/n, right/n])


def observe(base):
    # Copy only information available at the first forward pass.
    p = base['l11']
    return dict(length=base['input'], stats=base['stats'][:],
                best=[t[0] for t in p['best']], pairs=[t[:] for t in p['pairs']],
                last=p['last'][:] + base['l23']['last'][:])


def features(u, v):
    assert set(u) == {'addr', 'info'} and set(v) == {'length', 'stats', 'best', 'pairs', 'last'}
    info = u['info']+[v['length']]
    stats = v['stats']
    hits = [int(any(field == f and u['addr'][f] in (i, j) for f,i,j in v['pairs'])) for field in range(3)]
    states = v['last'] + v['best'] + [int(s > 0) for s in v['best']]
    assert len(info) == 6 and len(states) == 70 and len(stats) == 5
    return dict(public=info, public_out=info+stats, out=stats, states_out=states+stats,
                joint=info+stats+states+hits), int(any(hits))


def fit(k):
    xx, yy = [], []
    for section in ['train', 'dev']:
        data = load(BANK/f'split_{section}.json')['rows']
        with gzip.open(BANK/f'lm_{k}_{section}.json.gz','rt',encoding='utf8') as f:
            for row in json.load(f)['rows']:
                if row['h'] not in (1, 2, 3):
                    continue
                case = data[row['g']]
                xx.append(features(public(case), observe(row['base']))[0])
                yy.append([int(answer(row[m]) == case['goal']) for m in ('base','full')])
    y = np.array(yy)
    assert y.shape == (384, 2)
    return dict(n=len(y), correct=y.sum(axis=0).tolist(),
                heads={h: Model(np.asarray([v[h] for v in xx]), y).export() for h in HEADS})


def predict(head, x):
    z = np.clip((np.asarray(x) - head['mean'])/head['sd'], -8, 8)
    return sigmoid(np.r_[z,1] @ np.asarray(head['W']))


def rank(u, v, fits):
    features_by_name, hit = features(u, v)
    estimates = {h:predict(fits['heads'][h], x) for h, x in features_by_name.items()}
    scores = {h:float(p[1]-p[0]) for h,p in estimates.items()}
    scores.update(risk=float(1-estimates['joint'][0]), confidence=-float(v['stats'][0]),
                  strength=float(max(v['best'])), path=hit)
    assert all(np.isfinite(m) for m in scores.values())
    return scores


def policy(x, y, coin):
    assert coin in (0,1)
    return {k:coin if x[k] == y[k] else int(y[k] > x[k]) for k in x}


if __name__ == '__main__':
    from design29 import MODELS
    for k in MODELS:
        f = fit(k)
        print(k, f['n'], f['correct'], {h:len(p['sd']) for h,p in f['heads'].items()})
