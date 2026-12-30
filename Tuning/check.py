"""Offline smoke tests for the shipped grid. Uses only Python's standard library."""
import json
from pathlib import Path

page = Path(__file__).with_name('Group34_Tuning.html').read_text(encoding='utf-8')
data, _ = json.JSONDecoder().raw_decode(page.split('const data=', 1)[1])
runs = data['runs']
assert len(data['points']) == 5000 and data['n'] == 15153
keys = {(r['method'], r['metric'], r['param'], r['minimum']) for r in runs}
assert len(keys) == len(runs) == 72
for run in runs:
    groups = run['groups']
    assert len(run['labels']) == 5000
    assert all(-1 <= i < len(groups) for i in run['labels'])
    assert sum(g['n'] for g in groups) + run['noise'] == data['n']
    assert all(0 <= g['eligible'] <= g['active'] <= g['n'] for g in groups)
    assert 0 <= run['r2'] <= 1 and -1 <= run['sil'] <= 1
    if run['method'] in ('Ward', 'K-means', 'SOM + K-means'):
        assert run['metric'] == 'Euclidean'
    if run['method'] != 'DBSCAN':
        assert len(groups) == run['param'] and run['noise'] == 0
        assert -1 not in run['labels']
    assert run['separate'] == any(g['zeros']==g['n']==1693 for g in groups)
    if run['method']=='K-means':
        assert run['separate'] == (run['param'] in (5,6))
        if run['param'] in (5,6):
            target = groups[-1]
            estimate = target['basis'] * .04 * 3 * .6 - target['eligible'] * 8
            assert round(estimate) == {5:13597, 6:9408}[run['param']]
assert data['reference'] == {'method':'K-means', 'metric':'Euclidean', 'param':6}
base, = [r for r in runs if all(r[k]==v for k,v in data['reference'].items())]
assert len(data['names']) == len(base['groups']) == 6
assert [g['n'] for g in base['groups']] == [1693,4204,3828,1793,1673,1962]
assert [g['active'] for g in base['groups']] == [474,573,606,423,1369,439]
assert round(base['r2'], 3) == .746 and round(base['sil'],3) == .399
assert base['groups'][5]['eligible'] == 384
assert all(g['n'] >= .05*data['n'] for g in base['groups'])
assert 'K-means · Euclidean · K = 6' in page
print('Verified all 72 configurations, six notebook segments and both example campaigns.')
