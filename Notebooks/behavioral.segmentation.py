# Run after section 1.9 in the current preprocessing notebook with %run -i behavioral.segmentation.py

# %% 3. Behavioral segmentation
from sklearn.cluster import KMeans
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             calinski_harabasz_score, adjusted_rand_score)
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster

SEED = 42
beh_cols = perspective_features['behavioral']
core_cols = ['usage_rate', 'tenure_months', 'recency_vs_usual_gap']

def fit_km(X, k, seed=SEED, n_init=20):
    return KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(X)

def r2(X, labels):
    """Share of the total variance explained by the clusters."""
    X = np.asarray(X)
    sst = ((X - X.mean(axis=0)) ** 2).sum()
    ssw = sum(((X[labels == g] - X[labels == g].mean(axis=0)) ** 2).sum()
              for g in np.unique(labels))
    return 1 - ssw / sst

def stability(X, k, n_boot=20, frac=0.8):
    """Mean ARI between the full solution and refits on 80% subsamples."""
    X = np.asarray(X)
    base = fit_km(X, k).labels_
    rng = np.random.default_rng(SEED)
    scores = []
    for b in range(n_boot):
        idx = rng.choice(len(X), int(frac * len(X)), replace=False)
        scores.append(adjusted_rand_score(base[idx], fit_km(X[idx], k, seed=b, n_init=5).labels_))
    return np.mean(scores)


from IPython.display import display

assert cluster_profiles.index.is_unique
assert cluster_profiles.member_id.notna().all() and cluster_profiles.member_id.is_unique
assert cluster_profiles.member_id.equals(acdc_features.member_id)
for matrix in [prep, prep_capped, X_behavioral, X_behavioral_minmax]:
    assert matrix.index.equals(cluster_profiles.index)
assert prep.loc[cluster_profiles.invalid_swipe, 'recency_vs_usual_gap'].isna().all()
profile_tiers = revised_tier_order + ['Unknown (5 days)']
profile_plan = cluster_profiles['tier_for_profile'].fillna(profile_tiers[-1])
assert profile_plan.eq(profile_tiers[-1]).equals(cluster_profiles.tier_ambiguous.astype(profile_plan.eq(profile_tiers[-1]).dtype))
assert profile_plan.isin(profile_tiers).all()
# Active records with up to three months of exposure have incomplete follow-up.
early_observed = cluster_profiles.early_churn.mask(
    cluster_profiles.is_active.astype(bool) & prep.tenure_months.le(3))

# %% 3.1 Does recent trend change the groups?
rows = []
for k in range(3, 7):
    with_trend = fit_km(X_behavioral, k).labels_
    without = fit_km(X_behavioral[core_cols], k).labels_
    rows.append({'k': k,
                 'smallest_with_%': 100 * np.bincount(with_trend).min() / len(with_trend),
                 'smallest_without_%': 100 * np.bincount(without).min() / len(without),
                 # both solutions are scored on the same three features
                 'r2_core_with': r2(X_behavioral[core_cols], with_trend),
                 'r2_core_without': r2(X_behavioral[core_cols], without),
                 'stability_with': stability(X_behavioral, k),
                 'stability_without': stability(X_behavioral[core_cols], k)})
display(pd.DataFrame(rows).set_index('k').round(3))

# %% 3.2 K-means and Ward
K_BEH = 4
X_beh = X_behavioral[core_cols]
Z_beh = linkage(X_beh.to_numpy(), method='ward')

rows = []
for k in range(2, 9):
    km = fit_km(X_beh, k)
    ward = fcluster(Z_beh, k, criterion='maxclust')
    for method, lab in [('K-Means', km.labels_), ('Ward', ward)]:
        rows.append({'method': method, 'k': k,
                     'inertia': km.inertia_ if method == 'K-Means' else np.nan,
                     'r2': r2(X_beh, lab),
                     'silhouette': silhouette_score(X_beh, lab, sample_size=min(5000, len(X_beh)), random_state=SEED),
                     'davies_bouldin': davies_bouldin_score(X_beh, lab),
                     'calinski_harabasz': calinski_harabasz_score(X_beh, lab)})
scores = pd.DataFrame(rows).set_index(['method', 'k'])
display(scores.round(3))

fig, axes = plt.subplots(1, 3, figsize=(19, 5), layout='constrained')
for ax, metric, title in zip(axes, ['r2', 'silhouette'], ['R² (variance explained)', 'Silhouette (higher is better)']):
    for method, color in [('K-Means', Colors[0]), ('Ward', Colors[1])]:
        s = scores.loc[method, metric]
        ax.plot(s.index, s, marker='o', color=color, label=method)
    ax.axvline(K_BEH, color=Ink, linestyle='--', linewidth=1)
    ax.set(title=title, xlabel='Number of clusters (k)')
    ax.legend()
dendrogram(Z_beh, truncate_mode='lastp', p=30, no_labels=True, ax=axes[2],
           color_threshold=0, above_threshold_color=Colors[3])
axes[2].axhline(Z_beh[-K_BEH:2-K_BEH, 2].mean(), color=Colors[1], linestyle='--')
axes[2].set(title=f'Ward dendrogram (cut at {K_BEH} clusters)', ylabel='Merge distance')
plt.show()

# %% 3.3 Assignments
raw = fit_km(X_beh, K_BEH).labels_

# Order clusters by median usage so that the numbering does not depend on the seed
order = prep_capped['usage_rate'].groupby(raw).median().sort_values().index
beh_cluster = pd.Series(raw, index=X_beh.index).map({c: i for i, c in enumerate(order)})
beh_names = {0: 'Long tenure, low usage', 1: 'Short-stay light users',
             2: 'Long relative absence', 3: 'High usage'}

cluster_profiles['behavioral_cluster'] = beh_cluster
cluster_profiles['behavioral_segment'] = beh_cluster.map(beh_names)
# Members with no visits in the last period: a flag, not a cluster
cluster_profiles['zero_recent_visits'] = prep.visit_trend.eq(0).astype(float).where(prep.visit_trend.notna())

ward4 = fcluster(Z_beh, K_BEH, criterion='maxclust')
cluster_profiles['behavioral_ward'] = ward4
print(f'K-Means vs Ward (ARI): {adjusted_rand_score(beh_cluster, ward4):.3f}')

# %% 3.4 Segment profiles
seg = cluster_profiles['behavioral_segment']
names = list(beh_names.values())

profile = prep[core_cols + ['visit_trend']].groupby(seg).median()
profile['days_since_last_visit'] = acdc_features['days_since_last_visit'].mask(cluster_profiles.invalid_swipe).groupby(seg).median()
profile['monthly_value'] = prep['monthly_value'].groupby(seg).median()
for col in ['is_active', 'has_renewed', 'early_churn', 'zero_recent_visits', 'invalid_swipe']:
    profile[f'{col}_%'] = 100 * (early_observed if col == 'early_churn' else cluster_profiles[col]).astype(float).groupby(seg).mean()
profile.insert(0, 'members', seg.value_counts())
profile.insert(1, 'members_%', 100 * profile['members'] / len(seg))
display(profile.loc[names].round(2))

tier_mix = pd.crosstab(seg, profile_plan, normalize='index').mul(100)
tier_mix = tier_mix.reindex(index=names, columns=profile_tiers, fill_value=0)
assert np.allclose(tier_mix.sum(axis=1), 100)
display(tier_mix.round(1))

centers = X_beh.groupby(seg).mean().loc[names]
lim = centers.abs().to_numpy().max()
fig, axes = plt.subplots(1, 2, figsize=(18, 5), layout='constrained')
sns.heatmap(centers, annot=True, fmt='.2f', cmap=Heatmap[1], center=0, vmin=-lim, vmax=lim,
            linewidths=1, linecolor=White, ax=axes[0])
axes[0].set(title='Cluster centers (standard scores)', ylabel='')
axes[0].tick_params(axis='y', rotation=0)
tier_mix.plot(kind='barh', stacked=True, width=.7, ax=axes[1],
              color=[Tier_Color.get(t, Missing) for t in profile_tiers])
axes[1].set(title='Plan tier within each segment', xlabel='% of segment', ylabel='')
axes[1].invert_yaxis()
axes[1].legend(bbox_to_anchor=(1, 1), loc='upper left')
plt.show()

# %% 3.5 Sensitivity
def ari_final(X, index=None):
    ref = beh_cluster if index is None else beh_cluster.loc[index]
    return adjusted_rand_score(ref, fit_km(X, K_BEH).labels_)

observed = prep.index[prep[core_cols].notna().all(axis=1)]
X_log = prep_capped[core_cols].copy()
X_log['recency_vs_usual_gap'] = np.log1p(X_log['recency_vs_usual_gap'])
X_log = (X_log - X_log.mean()) / X_log.std(ddof=0)

display(pd.Series({
    'With visit trend': ari_final(X_behavioral),
    'Without invalid swipes': ari_final(X_beh.loc[~cluster_profiles.invalid_swipe], X_beh.index[~cluster_profiles.invalid_swipe]),
    'Complete on core features': ari_final(X_beh.loc[observed], observed),
    'log1p on recency': ari_final(X_log),
    'Min-max scaling': ari_final(X_behavioral_minmax[core_cols]),
    'Without tenure': ari_final(X_beh.drop(columns='tenure_months')),
    'Clusters vs active/churned status': adjusted_rand_score(cluster_profiles['is_active'].astype(int), beh_cluster),
}, name='ARI').round(3))
