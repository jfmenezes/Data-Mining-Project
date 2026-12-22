# ACDC Customer Segmentation — Project Changelog

**Group 34 | 22 December 2026**  
**Current notebook:** `DE_Graphs_CURRENT_Preprocessing_Revised(1).ipynb`  
**Scope:** Visual corrections, environment configuration and preprocessing for clustering.

## 1. Visual revision (17 December)

Implemented visual corrections in response to feedback from the professors, as documented in the original visual revision changelog.

- Standardised membership and account-type colours using the existing green, gold and turquoise palette, with light green and dark blue replacing white and black category fills.
- Improved percentage labels in bar charts and median annotations in boxplots, including adaptive text contrast and positioning.
- Standardised typography, legends, grids, number formatting, spacing and 150 DPI figure resolution.
- Applied sequential green heatmaps for adoption and a diverging gold–white–green scale for signed correlations.
- Corrected the undefined `Edgecolor[1]` reference in the redundancy heatmap.
- Extended visual consistency to feature engineering and redundancy analysis without changing the feature definitions or written interpretations.

The original visual revision log reports that 17 figures were regenerated and that the analytical results were preserved. The professors' original feedback is not included in that log, so complete compliance with every requested correction has not been independently established.

## 2. Environment configuration

- Created and registered the `Fall2627` Conda environment for use in VS Code/Jupyter.
- Reran the notebook using Python 3.12.16, consistent with the course's Python 3.12 requirement.
- Retained the original relative dataset path (`../Dataset/acdc_dataset.csv`).
- Exact package-version parity with other group members has not been established.

## 3. Data preprocessing for clustering

Added 14 cells (eight Markdown and six code cells) after the existing 155 cells. The source of all original cells is unchanged relative to `DE_Graphs_CURRENT_Visual_Revision(3).ipynb`.

### 3.1 Feature validation

- Checked unique member identifiers and row indices, valid tier ranks (1–5), negative feature values, invalid visit inputs and infinite values.
- Converted invalid observations to missing values while retaining meaningful zeros.
- No additional invalid nonmissing feature values were identified.
- Recorded 107 customers with zero total visits, 14 with zero weekly visits and 50 with usage rates above one.

### 3.2 Missing-value treatment

Financial features are imputed using membership-tier medians, with overall medians as a fallback. Behavioral features use overall medians; tier rank uses the mode. Missingness is examined by active membership status, and imputation flags are retained for profiling. Churn and renewal outcomes are not used for imputation.

| Feature | Imputed values | Percentage |
|---|---:|---:|
| tier_rank | 103 | 0.67% |
| monthly_value | 1,239 | 8.11% |
| value_per_visit | 1,210 | 7.92% |
| usage_rate | 96 | 0.63% |
| tenure_months | 149 | 0.97% |
| recency_vs_usual_gap | 92 | 0.60% |
| visit_trend | 109 | 0.71% |

There were 13,734 complete cases before imputation and 1,549 customers with at least one missing feature. All 15,283 customers were retained; no missing values remain in the modeling matrices. For zero-visit customers, imputed value per visit is a modeling proxy rather than an observed economic measure.

### 3.3 Outlier treatment

Potential outliers are identified using the 1.5 × IQR rule. Rather than deleting customers, financial variables are capped at the observed 1st and 99th percentiles (preserving zeros), recency and visit trend at the 99th percentile, and usage rate at one. Tenure and tier rank are unchanged. Thresholds are estimated before imputation.

| Feature | Upper cap | Values changed |
|---|---:|---:|
| monthly_value | 915.748 | 141 |
| value_per_visit | 2,165.045 | 141 |
| recency_vs_usual_gap | 16.329 | 151 |
| visit_trend | 1.437 | 145 |
| usage_rate | 1.000 | 50 |

### 3.4 Feature transformation

Applied `np.log1p()` to monthly value and value per visit after capping. This preserves zeros and compresses the upper tail. Behavioral features receive no logarithmic transformation. Added histograms comparing observed, capped and transformed financial distributions.

| Feature | Observed skewness | Capped | Transformed |
|---|---:|---:|---:|
| monthly_value | 20.484 | 1.414 | -2.046 |
| value_per_visit | 66.068 | 5.937 | -0.397 |
| usage_rate | 9.516 | -0.102 | -0.102 |
| recency_vs_usual_gap | 28.318 | 1.703 | 1.703 |
| visit_trend | -1.183 | -1.794 | -1.794 |

The monthly-value log transformation and visit-trend cap warrant sensitivity analysis; reducing skewness is not itself a clustering requirement.

### 3.5 Feature scaling

- StandardScaler is the primary representation for distance-based clustering; MinMaxScaler is retained as an alternative.
- Saved summary statistics show means of zero and population standard deviations of one (to displayed precision), and min-max ranges of 0–1 for all seven features.
- Added a boxplot of standardized features.

### 3.6 Modeling datasets and profiling

| Object | Purpose | Dimensions |
|---|---|---|
| X_value | Standardized value segmentation | 15,283 × 3 |
| X_behavioral | Standardized behavioral segmentation | 15,283 × 4 |
| X_value_minmax | Alternative value representation | 15,283 × 3 |
| X_behavioral_minmax | Alternative behavioral representation | 15,283 × 4 |

Value features: `tier_rank`, `monthly_value`, `value_per_visit`.

Behavioral features: `usage_rate`, `tenure_months`, `recency_vs_usual_gap`, `visit_trend`.

`cluster_profiles` retains original features, identifiers, profiling variables, imputation indicators and zero-visit flags. `complete_case_mask` supports sensitivity analysis. Customer indices are aligned across perspectives; the final assertions check finite values and row retention.

## 4. Documentation revision

Rewrote the eight preprocessing Markdown cells to describe the methodology, rationale, segmentation objectives and limitations in academic English. Removed unnecessary references to implementation instructions and practical classes from the narrative. Executable source code is unchanged relative to the preceding preprocessing notebook.

## 5. Execution verification

The latest saved notebook contains 169 cells: 99 Markdown and 70 code cells. All 70 code cells have sequential execution counts (1–70), no saved error outputs and completed final dataset checks. Kernel metadata identifies Fall2627 and Python 3.12.16. This verification is based on saved notebook contents; no independent execution was performed for this changelog.

## 6. Open methodological considerations

- Assess sensitivity to imputation, especially the approximately 8% missingness in financial features and undefined value per visit for non-visitors.
- Compare monthly-value transformation alternatives and the impact of capping on premium customers and visit trends.
- Evaluate whether ordinal tier rank introduces redundancy or unjustified equal spacing between tiers.
- Compare StandardScaler and MinMaxScaler where useful.
- Consider right-censored tenure and differences in observation periods and utilization between active and former members.

## 7. Project status and next steps

| Stage | Status |
|---|---|
| Environment configuration | Complete |
| EDA and visual corrections | Complete |
| Feature engineering and selection | Complete — initial baseline |
| Data preprocessing for clustering | Complete — initial baseline |
| Value-based segmentation | Next step |
| Behavioral segmentation | Pending |
| Merged segmentation | Pending |
| Cluster validation and profiling | Pending |
| Strategic recommendations | Pending |
| Final report | Pending |

Next: implement and compare K-Means and hierarchical clustering for the value perspective, following the course methodology. Evaluate cluster quality, stability and business interpretability before selecting a solution and proceeding to behavioral segmentation. These algorithm choices are proposed, not yet implemented.

## 8. AI usage record

ChatGPT assisted with visual revisions, environment setup guidance, preprocessing code, methodological explanations, documentation revision and inspection of saved outputs. The group should review and understand the implementation, verify methodological decisions and disclose the assistance in its required AI Usage Statement. The latest notebook was executed locally by the user; no notebook execution or model change was performed for this changelog.

## Source records

- `Visual_Revision_ChangeLog(1).md`
- `DE_Graphs_CURRENT_Visual_Revision(3).ipynb`
- `DE_Graphs_CURRENT_Preprocessing(1).ipynb`
- `DE_Graphs_CURRENT_Preprocessing_Revised(1).ipynb`
