"""Post hoc enumeration: preserve the physical edit when changing the query."""
import csv
import gzip
from io import StringIO
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
F=ROOT/'fresh'
OUT=Path(__file__).resolve().parent


def emit(name,rows):
    p=OUT/name
    buf=StringIO(newline='')
    writer=csv.DictWriter(buf,list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    if '--save' in sys.argv and not p.exists():
        with p.open('xb') as file:file.write(buf.getvalue().encode())
    assert p.read_text(encoding='utf8')==buf.getvalue()


def load(f):
    with (gzip.open if f.suffix=='.gz' else open)(f,'rt',encoding='utf8',newline='') as x:
        return list(csv.DictReader(x))


def main():
    assert __debug__
    maps=json.loads((F/'panel.json').read_text())
    detail=[]; aggregated=[]
    for k in ['g9','q8']:
        outcomes=load(F/(k+'_panel.csv'))
        selections=load(F/(k+'_selections.csv.gz'))
        selected={(int(s['g']),int(s['q']),s['menu'],s['method']):int(s['j']) for s in selections
                  if s['method'] in ('path','confidence') and float(s['chosen'])==1.0}
        for menu in ['full','auto']:
            for endpoint in ['original','marker']:
                values=[]
                for g,mapping in enumerate(maps):
                    first=sorted(mapping['queries'][0]['exchange'])
                    score=[]; by_question=[]
                    for q,r in enumerate(mapping['queries']):
                        assert first==sorted(r['exchange']) and first[0]!=first[1]
                        jj=[r['exchange'].index(p) for p in first]
                        rows=[outcomes[4*g+2*q+j] for j in jj]
                        assert [(int(t['g']),int(t['q']),int(t['j'])) for t in rows]==[(g,q,j) for j in jj]
                        assert rows[0][menu+'_cost']==rows[1][menu+'_cost']
                        t,c=[jj.index(selected[g,q,menu,z]) for z in ('path','confidence')]
                        assert int(rows[t]['on'])==1 and int(rows[t]['predicted'])==1
                        initial=[int(a['base_'+endpoint]) for a in rows]
                        after=[int(a[menu+'_'+endpoint]) for a in rows]
                        allowed=[initial[1-j]+after[j] for j in (0,1)]
                        score.append(allowed)
                        by_question.append(dict(query=t,path=allowed[t],confidence=allowed[c],initial=sum(initial),
                            offvalid=int(rows[1-t]['base_valid']),onvalid=int(rows[t]['base_valid']),
                            risk=initial[c]-initial[t],success=after[t]-after[c],
                            both_valid_wrong=int(sum(initial)==0 and all(int(a['base_valid']) for a in rows))))
                    assert by_question[0]['query']!=by_question[1]['query']
                    sums=[sum(a[j] for a in score) for j in (0,1)]
                    gaps=[s[0]-s[1] for s in score]
                    coarse=max(sums)
                    fine=sum(map(max,score))
                    loss=(sum(map(abs,gaps))-abs(sum(gaps)))/2
                    assert fine-coarse==loss
                    preferred=[{i for i,x in enumerate(s) if x==max(s)} for s in score]
                    assert (not preferred[0]&preferred[1]) == bool(loss)
                    result=dict(coarse=coarse,oracle=fine,conflict=int(loss>0),gain=fine-coarse,
                        tie=int(any(len(z)>1 for z in preferred)),uniform=sum(sums)/2,
                        **{t:sum(a[t] for a in by_question) for t in by_question[0] if t!='query'})
                    assert result['risk']+result['success']==result['path']-result['confidence']
                    detail.append(dict(model=k,menu=menu,endpoint=endpoint,g=g,
                        pair0=':'.join(map(str,first[0])),pair1=':'.join(map(str,first[1])),
                        q00=score[0][0],q01=score[0][1],q10=score[1][0],q11=score[1][1],**result))
                    values.append(result)
                agg={a:sum(v[a] for v in values) for a in values[0]}
                aggregated.append(dict(model=k,menu=menu,endpoint=endpoint,**agg))
                print(k,menu,endpoint,agg)
    emit('crossed_by_mapping.csv',detail)
    emit('crossed_totals.csv',aggregated)


if __name__=='__main__':main()
