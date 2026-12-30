"""Generate the complete offline experiment grid from ACDC's local CSV."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from minisom import MiniSom
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import pairwise_distances_argmin
from threadpoolctl import threadpool_limits
from prepare import prepare

HERE = Path(__file__).resolve().parent
SEED = 42
NAMES = ['Value to verify', 'Short-stay light users', 'Frequent basic users',
         'Moderate-use higher-value members', 'Paying, low-attendance members',
         'Engaged high-value members']
REFERENCE = dict(method='K-means', metric='Euclidean', param=6)

def km(x, k):
    return KMeans(n_clusters=k, n_init=20, random_state=SEED).fit_predict(x)


def configurations(x, raw, original):
    # Lab 10. Preserve the two four-way segmentations used in the report.
    v, b = km(original[:, :3], 4), km(original[:, 3:], 4)
    v_order = raw.model_monthly.groupby(v).mean().sort_values().index
    v = pd.Series(v).map(dict(zip(v_order, range(1, 5))))
    b = pd.Series(b).map(dict(zip(raw.model_usage.groupby(b).median().sort_values().index, range(4))))
    keys = v * 10 + b
    centers = pd.DataFrame(original).groupby(keys).mean()
    assert len(centers) == 16
    for method in ['Ward', 'Average', 'Complete', 'Single']:
        for metric in (['Euclidean'] if method == 'Ward' else ['Euclidean', 'Manhattan']):
            for k in range(3, 9):
                model = AgglomerativeClustering(n_clusters=k, metric=metric.lower(),
                                                linkage=method.lower())
                mapping = pd.Series(model.fit_predict(centers), index=centers.index)
                yield method, metric, k, None, keys.map(mapping).to_numpy()

    # Labs 9 and 12. Assign each member to its nearest SOM unit.
    som = MiniSom(8, 8, x.shape[1], sigma=2, learning_rate=.5, random_seed=SEED)
    som.random_weights_init(x)
    som.train_random(x, 10000)
    units = som.get_weights().reshape(-1, x.shape[1])
    winners = pairwise_distances_argmin(x, units)
    for k in range(3, 9):
        yield 'K-means', 'Euclidean', k, None, km(x, k)
        yield 'SOM + K-means', 'Euclidean', k, None, km(units, k)[winners]

    # Lab 11. Density-based models infer the number of clusters.
    for metric, radii in [('Euclidean', [.75, .8, .9]), ('Manhattan', [.95, 1.1, 1.25])]:
        for eps in radii:
            for minimum in [10, 20, 40]:
                lab = DBSCAN(metric=metric.lower(), eps=eps, min_samples=minimum).fit_predict(x)
                yield 'DBSCAN', metric, eps, minimum, lab


def median(series, digits):
    return round(float(series.median()), digits) if series.notna().any() else None


def summarize(x, raw, sample, lab):
    # Give groups an interpretable order. DBSCAN noise remains unassigned.
    order = raw.monthly.groupby(lab).median().drop(index=-1, errors='ignore').sort_values().index
    labels = pd.Series(lab).map({v: i for i,v in enumerate(order)}).fillna(-1).astype(int).to_numpy()
    valid = labels >= 0
    subset = sample[valid[sample]]
    score = None
    if 1 < len(np.unique(labels[subset])) < len(subset):
        score = float(silhouette_score(x[subset], labels[subset]))
    total = ((x[valid] - x[valid].mean(axis=0))**2).sum() if valid.any() else 0
    within, groups = 0., []
    for i in range(len(order)):
        rows = labels == i
        within += ((x[rows] - x[rows].mean(axis=0))**2).sum()
        r = raw[rows]
        groups.append(dict(n=len(r), active=int(r.active.sum()), eligible=int(r.eligible.sum()),
                           monthly=median(r.monthly, 2), usage=median(r.usage, 4),
                           tenure=median(r.tenure, 2), zeros=int(r.model_monthly.eq(0).sum()),
                           addons=round(r.addons.mean(), 2), basis=round(r.basis.sum(), 2)))
    return dict(groups=groups, noise=int((~valid).sum()), sil=score,
                r2=float(1-within/total) if total else None,
                labels=labels[sample].tolist())


def build():
    raw, original = prepare(HERE.parent / 'Dataset/acdc_dataset.csv')
    # Retain relative recency only for the notebook's 4 x 4 hierarchy.
    x = np.ascontiguousarray(original[:, :5])
    sample = np.random.RandomState(SEED).permutation(len(x))[:5000]
    pca = PCA(n_components=2)
    coords = pca.fit_transform(x)[sample]
    data = dict(n=len(raw), names=NAMES, reference=REFERENCE, variance=(100*pca.explained_variance_ratio_).round(1).tolist(),
                points=coords.round(2).tolist(), runs=[])
    for method, metric, param, minimum, lab in configurations(x, raw, original):
        run = summarize(x, raw, sample, lab)
        run.update(method=method, metric=metric, param=param, minimum=minimum)
        zero_count = int(raw.model_monthly.eq(0).sum())
        run['separate'] = any(g['zeros']==g['n']==zero_count for g in run['groups'])
        if all(run[key]==value for key,value in REFERENCE.items()):
            print('Notebook check:',run['sil'],run['r2'],run['groups'],flush=True)
            assert [g['n'] for g in run['groups']] == [1693,4204,3828,1793,1673,1962]
            assert run['separate'] and round(run['sil'],3)==.399 and round(run['r2'],3)==.746
        assert sum(g['n'] for g in run['groups']) + run['noise'] == len(raw)
        data['runs'].append(run)
    return data


def render(data):
    html = (HERE / 'interface.html').read_text(encoding='utf-8')
    (HERE / 'Group34_Tuning.html').write_text(
        html.replace('/*RESULTS*/null',json.dumps(data,allow_nan=False,separators=(',',':'))),
        encoding='utf-8')


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        render(build())
