# ACDC · Group 34 · Dynamic Parameter Tuning Interface

Deliverable 2, section 7.2, option 5. Open **Group34_Tuning.html** offline. Use **Group34_Demo_K6.mp4** for the captioned walkthrough (1 minute 52 seconds). The older Group34_Demo.mp4 shows a superseded Ward experiment.

## Reproduce the final model

The interface opens on direct K-means, Euclidean distance, K = 6. Reset to notebook restores this fit from `Notebooks/Final/Group34_Clustering_Code.ipynb`. The fitted inputs are add-on count, monthly value, value per visit, usage rate and tenure. All 15,153 membership IDs were checked against the final assignments. All segments cover at least 5% of the population and the 1,693 records with zero modeled monthly value form their own group.

1. Change K from 6 to 5. Observe the highest-value segment grow from 1,962 to 3,133 records. Reset to six and compare S4 (50% utilization, 10.7 months) with S6 (81%, 26.2 months). Use **Isolate target** to locate each group.
2. Select Average or Complete and switch between Euclidean and Manhattan distances. Try DBSCAN to see how radius and minimum samples affect coverage. Scores use the same five inputs across all models.
3. Reset to the final fit and pin **Highest monthly median**. Move K to 5 and compare campaign estimates. Targeting follows the rule because segment numbers are local to each fit. Reset preserves the pinned scenario and campaign assumptions.

## Results and limitations

| Direct K-means | Silhouette | R² | Eligible in highest-median group | Modeled net contribution |
|---|---:|---:|---:|---:|
| Six groups, final | 0.399 | 0.746 | 384 | €9,408 |
| Five groups | 0.393 | 0.714 | 554 | €13,597 |

Six groups distinguish two higher-value profiles with different usage and tenure. The broader five-cluster audience produces a higher illustrative estimate under the same assumed uplift. Test campaign effects within groups before acting on that difference.

Eligible members were active on the inferred reference date of 1 January 2024 and have positive observed monthly value. This excludes zero and missing financial observations from returns while retaining them in the models. The calculator assumes one contact each, identical uplift across targets, no other costs and extra months retained at a constant contribution margin. Illustrative defaults are 4 percentage points of incremental retention, 3 months, 60% margin and €8 per contact.

- Estimated net contribution = sum of eligible monthly values capped at the overall observed 99th percentile × uplift / 100 × extra months × margin / 100 − eligible contacts × cost.
- Break-even uplift in percentage points = 100 × total contact cost / (capped monthly sum × months × margin fraction), when the denominator is positive.
- Revenue per month is a historical proxy. Status, prices and contact permissions must be refreshed before outreach.

## Lab references and design choices

| Material | Application |
|---|---|
| Distance exercises, Labs 01 and 02 | Euclidean and Manhattan distance with method-specific restrictions |
| Lab 03 | Data checks, membership summaries, eligibility counts |
| Labs 04 and 05 | Scatterplot, profile table and bars, consistent visual scales |
| Labs 06 and 07 | Validation, imputation, capping, scaling and PCA for display |
| Lab 09 | K-means with 20 starts and seed 42, K selection and silhouette |
| Lab 10 | Four value × four behavioral clusters, hierarchical linkage on 16 centroids, member-level R² and profiles |
| Lab 11 | DBSCAN with radius and minimum samples, explicit noise and coverage |
| Lab 12 | MiniSom on an 8 × 8 grid, K-means on learned weights and assignment via winning units |

No Lab 08 file was present in the supplied practical folder. The campaign calculator and preset grid are project-specific extensions.

The five standardized inputs drive the direct, SOM and density models, scoring and PCA. Hierarchical alternatives retain relative recency as the sixth feature for the four-by-four combination centroids, as in the notebook. Their displayed scores use five inputs and can differ from the notebook’s six-input Ward diagnostics. Plan names inform financial imputation. Raw member IDs, individual revenue and the original CSV are excluded from the generated page. It embeds rounded PCA coordinates and labels for a fixed sample plus aggregate summaries, so review data-sharing permissions before publication.

To keep the interface responsive on an ordinary laptop, Python fits 72 configurations ahead of time. Controls immediately select the corresponding results, without a backend or refitting in the browser. The four hierarchical linkage rules yield seven valid linkage-distance pairs at six K values. Direct K-means and SOM add twelve fits. DBSCAN contributes eighteen fits with metric-specific radii. New parameter ranges require rebuilding.

Each fit uses the full dataset. Scores use five-dimensional Euclidean geometry for comparability across fitting distances. R² uses all assigned members. Silhouette uses the same fixed 5,000-member sample as the notebook, excluding noise for DBSCAN. Compare DBSCAN coverage alongside its scores. PCA keeps the same axes and sample across all settings and shows 68.3% of variance. Colors order segments by median monthly value within each fit. They do not track individuals across fits. The map can hide separation along the other dimensions.

## Rebuild and submission

From the repository root with Python 3.11 or newer and the original semicolon-separated `Dataset/acdc_dataset.csv` in place, run

```sh
python -m pip install -r Tuning/requirements.txt
python Tuning/build.py
python Tuning/check.py
```

`prepare.py` reproduces the selected preprocessing. `build.py` fits the grid and embeds results in the `interface.html` template. Open the generated **Group34_Tuning.html**. The checks verify the notebook baseline, coverage, valid distances and a campaign calculation. If data or model definitions change, review the baseline assertions, business labels and demo before submission.

Section 7.2 requests a video of at most five minutes and code hosted on GitHub. Include the source files, instructions and working HTML in the authorized project repository. Provide the accessible code link with the demo. Disclose AI assistance with implementation, verification, documentation and demo preparation in the project's AI usage annex.
