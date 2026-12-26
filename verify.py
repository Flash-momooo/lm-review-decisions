"""CPU-only entry point for the public numerical release. Run without -O."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'checks'),str(ROOT/'validation')]


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def verify_files():
    checked=set()
    for line in (ROOT/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
        expected,name=line.split('  ',1)
        p=ROOT/name
        assert name not in checked and p.resolve().is_relative_to(ROOT)
        assert p.is_file() and digest(p)==expected,name
        checked.add(name)
    print('Public checksums:',len(checked),flush=True)
    def verify_original(section, obj):
        present=0
        for name,expected in obj.items():
            f=ROOT/section/name
            if f.is_file():
                assert digest(f)==expected,(section,name)
                present+=1
            elif f.suffix not in ('.py','.md'):
                raise ValueError(f'Absent data input {name}')
        print('Archived dependencies:',section or 'root',present,'of',len(obj),
              '(training/remote launch utilities outside this public data package)')
    def read(path):return json.loads((ROOT/path).read_bytes())
    verify_original('dev2',read('dev2/sealed.json')['files'])
    verify_original('',read('audit/inputs.json'))
    verify_original('audit',read('audit/analysis_lock.json')['files'])
    verify_original('fresh',read('fresh/frozen.json')['frozen']['files'])
    verify_original('',read('fresh/frozen.json')['frozen']['parents'])
    verify_original('matched29',read('matched29/locked.json')['lock']['package'])
    verify_original('',read('matched29/locked.json')['lock']['parents'])


def risk_matching():
    # The release contains all scoring inputs. Host-specific GPU launchers are not distributed.
    import matched as checks
    from design29 import generate, audit
    m=ROOT/'matched29'
    panel=checks.load(m/'panel.json')
    assert generate()==panel
    audit(panel)
    checks.frozen.write=checks.compare_result
    results={}
    for k in ('g9','q8'):
        with gzip.open(m/(k+'_observed.json.gz'),'rt') as fh: data=json.load(fh)
        assert data['model']==k and data['lock']==digest(m/'locked.json')
        heads=checks.load(m/(k+'_heads.json'))
        results[k]=checks.frozen.analyse(k,panel,data['rows'],heads)
        checks.independent(k,checks.load(m/'locked.json'),panel)
    checks.compare_result('results.json',dict(models=results,lock=digest(m/'locked.json'),
                                             gate=all(q['claim_gate'] for q in results.values())))
    assert len(checks.ERR)==9
    print('Matched outputs checked:',len(checks.ERR),'max. absolute difference:',max(checks.ERR.values()))


def main():
    if not __debug__:raise SystemExit("Assertions are required.")
    verify_files()
    import verify28 as earlier
    for k in ('g9','q8'):
        earlier.policies(k)
        earlier.bounds(k)
        earlier.queries(k)
    for step in ['calibration','refit','crossed']:
        subprocess.run([sys.executable,'-B',str(ROOT/'checks'/(step+'.py'))],cwd=ROOT,check=True)
    risk_matching()
    print('PASS: public data, fixed-bill bounds, fitted readouts, crossing and risk-matched evaluation.')


if __name__=='__main__':main()
