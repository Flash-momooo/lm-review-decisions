"""Construct disjoint paired alerts without loading model outcomes."""
import hashlib
import itertools
import json
import random
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED = 291207
MODELS = ("g9", "q8")


def sources(root=HERE.parent):
    # The local source tree keeps MI27 and MI28 in separate directories.
    if (root / 'dev2').is_dir():
        return root / 'dev2', root / 'fresh'
    local = HERE.parents[1] / 'paper' / 'research'
    return local / 'mi27/dev2', local / 'mi28/fresh'


BANK, FRESH = sources()


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def load(p):
    return json.loads(p.read_text(encoding='utf8'))


def addresses(row):
    keys = re.findall(r'^([a-z]) : [1-9]$', row['text'], re.M)
    assert len(keys) == row['n']
    left = row['cols'][0].index(row['query'])
    right = keys.index(row['cols'][1][left])
    return (left, left, right)


def new_row(rng, g, block, spec, layout, letter, field, coin):
    head, question, stop = spec
    n, domain, reverse = layout
    a, b = [('item', 'folder'), ('ticket', 'desk')][domain]
    objects = [letter] + rng.sample('IJKLMNO'.replace(letter, ''), n-1)
    keys = rng.sample('pqrstuv', n)
    values = rng.sample('123456789', n)
    order = lambda: rng.sample(range(n), n)
    left, right = order(), order()
    columns = [[objects[i] for i in left], [keys[i] for i in left], [values[i] for i in right]]
    query = question.format(a=a, x=letter)
    text = f'{head} {query} {stop}\n'
    offsets = [[], [], []]
    for f in [reverse, 1 - reverse]:
        text += (b + ' to digit' if f else a + ' to ' + b) + ':\n'
        for i in (right if f else left):
            if not f:
                offsets[0].append(len(text))
            text += (keys[i] if f else objects[i]) + ' : '
            offsets[f+1].append(len(text))
            text += (values[i] if f else keys[i]) + '\n'
    extra = ['', '', '', '', '\nRead all entries again:\n' + text]
    physical = right if field == 2 else left
    swap = [field, *sorted([physical.index(0), physical.index(rng.randrange(1, n))])]
    row = dict(g=g, pair=g//2, block=block, n=n, domain=domain, reverse=reverse,
               text=text, cols=columns, offsets=offsets, extra=extra, tail='\n'+query+' Answer:',
               query=letter, scan=[order() for _ in range(3)], fallback=order(), goal=values[0],
               triples=sorted([u, v, w] for u, v, w in zip(objects, keys, values)),
               swap=swap, coin=coin)
    assert all(text[pos] == s for pp, ss in zip(offsets, columns) for pos, s in zip(pp, ss))
    loc = addresses(row)
    assert loc[field] in swap[1:] and columns[2][loc[2]] == row['goal']
    return row


def generate():
    rng = random.Random(SEED)
    specs = list(itertools.product(
        ('Use the two registers below.', 'Check this pair of lists.',
         'Look at both parts of the register.', 'Read both parts of this lookup.'),
        ('Which digit matches {a} {x}?', 'Find the digit assigned to {a} {x}.',
         'What digit goes with {a} {x}?', 'Give the digit for {a} {x}.'),
        ('Reply using a single digit.', 'Write only the digit.', 'Respond with one digit only.')))
    rng.shuffle(specs)
    rows = []
    for block, spec in enumerate(specs):
        layouts = list(itertools.product([4, 5], [0, 1], [0, 1]))
        rng.shuffle(layouts)
        for layout in layouts:
            letter = rng.choice('IJKLMNO')
            coin, field = rng.randrange(2), len(rows)//2 % 3
            for _ in range(2):
                rows.append(new_row(rng, len(rows), block, spec, layout, letter, field, coin))
    return rows


def signature(rows):
    triples = set()
    maps = set()
    prompts = set()
    for r in rows:
        rhs = dict(re.findall(r'^([a-z]) : ([1-9])$', r['text'], re.M))
        ts = tuple(sorted((x, y, rhs[y]) for x, y in zip(*r['cols'][:2])))
        if 'triples' in r:
            assert ts == tuple(sorted(map(tuple, r['triples'])))
        maps.add(ts)
        prompts.add(re.sub(r'\s+', '', r['text'].casefold()))
        triples.update(ts)
    return dict(triples=triples, mappings=maps, prompts=prompts)


def audit(rows):
    assert len(rows) == 768 and Counter(r['swap'][0] for r in rows) == {f:256 for f in range(3)}
    for i in range(0, len(rows), 2):
        a, b = rows[i:i+2]
        assert a['pair'] == b['pair'] == i//2 and a['block'] == b['block'] == i//16
        assert all(a[t] == b[t] for t in ['n', 'reverse', 'domain', 'tail', 'coin', 'query'])
        assert a['swap'][0] == b['swap'][0]
    new = signature(rows)
    assert len(new['mappings']) == len(new['prompts']) == len(rows)
    old = {s: load(BANK/f'split_{s}.json')['rows'] for s in ('train', 'dev', 'test', 'stress')}
    old.update({s:[r for r in load(BANK/f'{s}.json') if r['h'] == -1] for s in ('old25', 'old26')})
    old['crossed'] = [r for p in load(FRESH/'panel.json') for r in p['queries']]
    check = {}
    for name, panels in old.items():
        past = signature(panels)
        d = {k:len(new[k] & past[k]) for k in new}
        assert not d['mappings'] and not d['prompts'], (name, d)
        if not name.startswith('old'):
            assert not d['triples'], (name, d)
        check[name] = d
    return dict(n={k:len(v) for k,v in new.items()}, overlap=check, fields=Counter(r['swap'][0] for r in rows))


if __name__ == '__main__':
    print(audit(generate()))
