# ACDC customer segmentation

**NOVA IMS · Data Mining · 2026–2027 · Group 34**

How can Amazing Creative Desk Coworking (ACDC) tailor its services to members with different spending and attendance patterns? We analyzed **15,153 membership IDs** and identified **six segments**. Two higher-value groups use similar numbers of add-ons, yet one uses half its plan and the other uses about four fifths. That distinction gives ACDC a reason to test different retention offers.

[Final notebook](Notebooks/Final/Group34_Clustering_Final.ipynb) · [Tuning demo (1 min 52 s)](Tuning/Group34_Demo_K6.mp4) · [EDA slides](Slides/Group34_EDA_Slides.pdf) · [Project guidelines](DM2627_ProjectGuidelines.pdf)

## Explore the results

- **Read the analysis.** The [final notebook](Notebooks/Final/Group34_Clustering_Final.ipynb) includes the executed analysis, model comparisons and segment profiles. Section 4.6 shows how the five-cluster solution changes at six clusters. Section 6.4 contains the final assignments.
- **Explore the six segments.** The [interactive 3D dashboard](Interactive_Dashboard/README.md) lets you compare the final, value and behavioral groups, inspect a membership and export filtered results. [Watch the dashboard demo](Interactive_Dashboard/ACDC_Option4_Demo.mp4).
- **Try the tuning interface.** Download [Group34_Tuning.html](Tuning/Group34_Tuning.html) and open it locally in a browser. It works offline. Move K from 6 to 5, then choose **Reset to notebook** and compare S4 with S6. The interface switches between 72 precomputed configurations. The [tuning guide](Tuning/README.md) explains the models, campaign assumptions and rebuild steps.
- **Explore the original data.** The [Streamlit dashboard](dashboard.py) covers the exploratory phase. Use the final notebook for the cleaned population and segment assignments.

## Six customer segments

Monthly value, plan usage and tenure are medians. Counts include active and former memberships. The proposed actions are hypotheses for ACDC to test.

| Segment | IDs | Monthly value | Plan usage | Tenure | Proposed action |
|---|---:|---:|---:|---:|---|
| S1 · Free2Play | 1,693 | €0 | 42% | 9.4 mo | Reconcile billing and complimentary access |
| S2 · RageQuitters | 4,204 | €152 | 32% | 1.9 mo | Test first-week onboarding |
| S3 · Grinders | 3,828 | €180 | 90% | 10.0 mo | Test attendance rewards and add-on promotions |
| S4 · Battlepass Buyers | 1,793 | €341 | 50% | 10.7 mo | Reward attendance with a higher-tier trial |
| S5 · AFK Whales | 1,673 | €349 | 5% | 27.2 mo | Check recent attendance and remote service needs |
| S6 · Tryhards | 1,962 | €400 | 81% | 26.2 mo | Test upgrades for eligible five-day plans |

## How we selected the model

The [source CSV](Dataset/acdc_dataset.csv) contains 15,465 rows. We removed 182 redundant rows in the first pass and 130 after standardizing categories, dates and currency. Matching profiles under different IDs are probable duplicates. The data cannot establish that they belong to the same person.

We compared K-Means and Ward hierarchical clustering separately for **customer value** and **behavior**. We then compared clustering the combinations of those groups with fitting K-Means directly to five standardized inputs.

| Perspective | Final inputs |
|---|---|
| Customer value | Add-on count, monthly value, value per visit |
| Behavior | Plan usage rate, tenure in months |

We kept recency for follow-up and validation. Active status, renewals and early churn help describe the resulting segments. The final K-Means model uses 20 initializations and random seed 42.

| Evaluation | Five clusters | Six clusters |
|---|---:|---:|
| Silhouette on the same 5,000 sampled records | 0.393 | 0.399 |
| Variation explained on the five inputs | 71.4% | 74.6% |
| Mean adjusted Rand index across 20 subsample refits | 0.991 | 0.994 |
| Smallest segment | 11.17% | 11.04% |

Of the solutions tested from K = 3 through 8, only five and six met both project checks. Each group had to cover at least 5% of records, and accounts with zero modeled monthly value had to form a separate billing review group.

The silhouette gain was small. We selected six groups because S4 and S6 differ in both usage and tenure, which supports testing separate offers. Campaign estimates depend on assumed retention gains. ACDC would need a controlled pilot to measure actual impact.

## Run locally

From the repository root, create a Python environment. The final notebook was executed with Python 3.14.6.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install jupyterlab numpy pandas scipy "matplotlib>=3.10" seaborn "scikit-learn>=1.4" threadpoolctl
python -m jupyterlab Notebooks/Final/Group34_Clustering_Final.ipynb
```

On Windows PowerShell, use `.venv\Scripts\Activate.ps1` for activation. Keep `Dataset/acdc_dataset.csv` in place and run all cells in order. The notebook reads the semicolon-separated file directly. The resulting `member_segments` table contains one row per retained ID, with `final_cluster` and `final_segment` for the six-cluster model and `cluster_k5` and `segment_k5` for comparison.

To launch the optional EDA dashboard, run these commands from the same environment.

```bash
python -m pip install streamlit plotly
python -m streamlit run dashboard.py
```

To verify the bundled tuning interface, run `python Tuning/check.py`. The check uses only the Python standard library.

## Team

João Neves · José Menezes · Tiago Timóteo · Inês Van Zeller
