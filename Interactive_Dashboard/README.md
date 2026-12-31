# ACDC Customer Segmentation Explorer

NOVA IMS, Group 34, Deliverable 2, Option 4

[Watch the two-minute live demonstration](ACDC_Option4_Demo.mp4) · [Final notebook](../Notebooks/Final/Group34_Clustering_Final.ipynb) · [Validation results](data_validation.json)

## Open the dashboard

Download the repository from the **2nd-Deliverable** branch using **Code → Download ZIP** and extract it. Open [dashboard/index.html](dashboard/index.html) locally in Chrome, Edge or Firefox. Keep the four files in the dashboard folder together. GitHub displays the HTML source when you browse the file online.

The viewer works offline. If your browser blocks local scripts, run the following command from the repository root and visit [localhost:8000](http://localhost:8000).

```sh
python -m http.server 8000 --bind 127.0.0.1 --directory Interactive_Dashboard/dashboard
```

## Explore an audience

1. Drag the 3D chart to rotate it and scroll to zoom. The final view projects five standardized features onto three principal components covering 86.8% of variance. The group assignments come from the full model.
2. Switch between the six final segments and the four groups in each of the value and behavioral perspectives. Click a point or membership ID to compare one record across all three views.
3. In the final view, choose **None** under Segments, then select **AFK Whales** and **Active at extraction**. This narrows 1,673 records to 1,369. The visible counts change while the full-segment benchmarks remain fixed.
4. Export the selected records or segment profiles as CSV, or save the chart as a PNG. Reset the filters to restore all 15,153 memberships.

The dashboard lets ACDC investigate why high spending and low attendance can coexist. Precomputing the three sets of coordinates keeps filtering responsive and preserves the same membership assignments when switching views. The underlying data include membership IDs, historical values and activity. Handle exports accordingly. Active status refers to the inferred extraction date of 1 January 2024.

## Rebuild and test

The supplied dashboard is ready to use. The six recommendations and their leading and lagging indicators in [segment_metadata.json](segment_metadata.json) correspond to Table 4 of the [project report](../Reports/Group34_Clustering_Report.pdf). The builder checks segment names, renewal rates and early churn against the notebook. Early churn excludes missing tenure and active memberships with three months or less of follow-up.

The live demonstration was recorded separately. The optional frame-rendering script in the tests folder only generates a preview.

To regenerate it, run these commands from the repository root in an isolated Python environment.

```sh
python -m pip install -r Interactive_Dashboard/requirements.txt
python Interactive_Dashboard/build_data.py
```

The builder runs selected cells from the trusted final notebook and verifies the notebook and CSV hashes first. It checks the resulting assignments, population counts, profiles and model scores against saved notebook outputs. If the notebook changes, review the source cells and expected results before updating the hash.

Optional interaction checks from the Interactive_Dashboard directory require Node.js and the canvas package. A second check uses Python Playwright and Chromium.

```sh
cd Interactive_Dashboard
npm install --no-save @napi-rs/canvas
node tests/test_dashboard.cjs
python -m pip install playwright
python -m playwright install chromium
python tests/browser_smoke.py
```
