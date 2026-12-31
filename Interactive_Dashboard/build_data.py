"""Reproduce the selected solutions from the pinned Group 34 notebook.

Runs the relevant source cells in memory, not the notebook file or a notebook kernel.
Skips exploratory charts and alternative-model sweeps; preserves selected preprocessing,
model inputs, seeds, label ordering and all member IDs. Fails closed on mismatches.
"""
import argparse, hashlib, io, json, os, sys
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS","1")
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("MKL_NUM_THREADS","1")
os.environ.setdefault("MPLBACKEND","Agg")
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
NB_HASH = "dda5116faa5a6b3f67719619fa58b991f214011a5d1bef8225596acac5486a36"
DATA_HASH = "98332f8b31fbe1b99cb73a59c0e6e0f05cbfc37de2371021209b51f82ead20ed"
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def build(notebook, dataset, out):
    if sha(notebook) != NB_HASH or sha(dataset) != DATA_HASH:
        raise ValueError("Source version mismatch: use the exact notebook and dataset reviewed for this release.")
    nb = json.loads(notebook.read_text(encoding="utf-8"))
    g = {"display": lambda *a, **k: None}
    def cell(i, until=None):
        src = "".join(nb["cells"][i]["source"])
        if until:
            assert until in src
            src = src.split(until, 1)[0]
        exec(compile(src, f"source_cell_{i}", "exec"), g)
        g["display"] = lambda *a, **k: None
    def saved(i,j):
        return pd.read_html(io.StringIO("".join(nb["cells"][i]["outputs"][j]["data"]["text/html"])))[0]
    checks=[]
    def equal(name, actual, expected, tolerance=0):
        a,b=np.asarray(actual),np.asarray(expected)
        assert a.shape==b.shape, (name,a.shape,b.shape)
        if tolerance:
            np.testing.assert_allclose(a.astype(float), b.astype(float), rtol=0, atol=tolerance, equal_nan=True, err_msg=name)
        else:
            np.testing.assert_array_equal(a,b,err_msg=name)
        checks.append(name)
        print("PASS:", name, flush=True)
    with threadpool_limits(limits=1):
        cell(1)
        g["acdc_dataset"]=pd.read_csv(dataset,sep=";")
        equal("Raw dataset shape",[len(g["acdc_dataset"]),g["acdc_dataset"].shape[1]],[15465,31])
        for i in [25,33,37,41,46,50,55,59,61,63]: cell(i)
        cell(90, "\nadoption =")
        for i in [104,106,110,113,116,119,122,124,127,130,133,136,156,161,163,165,167,169,171]: cell(i)
        cell(173,"\nfig, axes")
        cell(177)
        cell(179,"\nfig, ax")
        cell(181)
        # 183 defines comparison matrices then runs experiments; only definitions needed by 187.
        g["threadpool_limits"]=threadpool_limits
        cell(183,"\nrank_inputs =")
        cell(187)
        cell(189)
        cell(210)
        cell(212)
        # Selected K=4 in 215, same fit settings as cell 214.
        g["K_VALUE_B"]=4
        g["value_kmeans_b"]=g["order_by_value"](KMeans(n_clusters=4,init="k-means++",n_init=20,random_state=g["SEED"]).fit(g["X_value_b"]).labels_)
        g["cluster_profiles"]["value_kmeans_addons"]=g["value_kmeans_b"]
        cell(243)
        cell(245)
        # Selected behavioral K=4 (249), and actual label ordering in 251.
        g["K_BEH"]=4
        g["X_beh"]=g["X_behavioral"][g["core_cols"]]
        cell(251,"\nward4 =")
        cell(264,"\nfig, ax")
        equal("Value x behavioral: all 16 saved contingency counts", g["cross_counts"].to_numpy(), saved(264,1).iloc[:,1:5].to_numpy())
        # Only selected direct five-feature models, as in 269. K5 is comparison, K6 final.
        g["selected_method"]="K-means · five inputs"
        g["merge_candidates"]={};g["direct_models"]={}
        rows=[]
        for k in (5,6):
            method=g["selected_method"]; matrix=g["X_merged"]; model=g["fit_km"](matrix,k)
            labels=pd.Series(model.labels_,index=matrix.index)
            g["direct_models"][method,k]=model;g["merge_candidates"][method,k]=labels
            zero=g["zero_value"]; counts=pd.crosstab(labels,zero).reindex(columns=[False,True],fill_value=0)
            own=g["cluster_scores"](matrix,labels.to_numpy());shared=g["cluster_scores"](g["X_reference"],labels.to_numpy())
            rows.append(dict(method=method,k=k,**own,shared_silhouette=shared["silhouette"],shared_R2=shared["r2"],
                nonzero_silhouette=g["silhouette_score"](matrix.loc[~zero],labels[~zero],sample_size=5000,random_state=g["SEED"]),
                smallest_pct=100*labels.value_counts(normalize=True).min(),
                zero_group_separate=(counts[True].eq(zero.sum()) & counts[False].eq(0)).any()))
        g["merge_scores"]=pd.DataFrame(rows).set_index(["method","k"])
        cell(271,"\nfig, ax")
        equal("All 96 value-behavior combinations x final cluster cells",g["merge_mapping"].to_numpy(),saved(271,1).iloc[:,1:7].to_numpy())
        cell(273,"\nshares =")
        equal("All 30 five-to-six transition cells",g["flows"].to_numpy(),saved(273,2).iloc[:,1:7].to_numpy())
        cell(282,"\ntest_categorical =")
        cell(284)
        cell(291)
        cell(292)
        equal("All saved final cluster profile metrics (display precision)",g["final_profile"].T.round(2).to_numpy(),saved(284,0).iloc[:,1:].to_numpy(),0.000001)
        equal("Observed-data coverage by segment (display precision)",g["coverage"].T.round(1).to_numpy(),saved(284,1).iloc[:,1:].to_numpy(),0.000001)
        head=saved(291,1).iloc[:,1:].copy()
        pd.testing.assert_frame_equal(g["member_segments"].head().reset_index(drop=True),head.reset_index(drop=True),check_dtype=False)
        checks.append("All fields of the five saved member assignment examples")
        expected=saved(273,0).set_index("k")
        for k in (5,6):
            for m in ["r2","silhouette","shared_silhouette","shared_R2","nonzero_silhouette","smallest_pct"]:
                equal(f"K={k} {m} (saved output precision)", [g["merge_scores"].loc[(g["selected_method"],k),m]],[float(expected.loc[m,str(k)])],0.0000006)
        equal("Final IDs and counts",g["final_cluster"].value_counts().sort_index().tolist(),[1693,4204,3828,1793,1673,1962])
        assert len(g["member_segments"])==15153 and g["member_segments"].member_id.is_unique
        assert g["final_cluster"].eq(1).equals(g["zero_value"])
        checks.extend(["15,153 unique membership IDs", "Segment 1 exactly equals modeled zero monthly value"])

        # Three-dimensional PCA is a visualization only, not a new segmentation.
        pca=PCA(n_components=3)
        fin=pca.fit_transform(g["X_merged"])
        # Preserve perspective-specific input dimensions with no additional scaling.
        val=g["X_value_b"].to_numpy()
        beh=g["X_beh"].to_numpy()
        assert all(np.isfinite(a).all() for a in (fin,val,beh))
        def axis_range(a):
            bound=float(np.ceil(np.abs(a).max()*2)/2)
            return max(1,bound)
        # Equal-scale axes within a view to preserve Euclidean geometry.
        meta={}
        descriptions = {1:"Value to verify", 2:"Short-stay light users", 3:"Frequent basic users",
                        4:"Moderate use, higher value", 5:"Paying, low attendance", 6:"Engaged, high value"}
        recs={
            1:["Check billing records for data errors, missed invoices and uncollected payments.","Share reconciled and payments recovered"],
            2:["Test onboarding for new members and a tailored win-back offer for former members.","Reactivation, visits after 30 days and retention after 90 days"],
            3:["Test attendance discounts and promote guest passes and add-ons.","Extra revenue less discounts and service costs"],
            4:["Reward consistent visits with a trial of the next plan tier.","Utilization and upgrades after the trial"],
            5:["Keep outreach light. Ask about business address needs before offering relevant add-on discounts.","Add-on uptake, renewals and retained revenue"],
            6:["Check upgrade eligibility for Full Time and Dedicated Desk members and offer a trial of the next tier.","Upgrade rate, value per visit and visit frequency"]}
        specs=[
            ("final",g["final_cluster"],g["final_names"],fin,[f"PC{i+1} ({v:.1%})" for i,v in enumerate(pca.explained_variance_ratio_)],
             ["n_add_ons","monthly_value","value_per_visit","usage_rate","tenure_months"],
             f"3D PCA of the five standardized fitted inputs; {pca.explained_variance_ratio_.sum():.1%} of variance retained. Labels are unchanged."),
            ("value",g["value_kmeans_b"],g["value_segment_names"],val,["Add-ons (z)","Log monthly value (z)","Log value / visit (z)"],
             ["n_add_ons","monthly_value","value_per_visit"],"Selected value segmentation (version B), K-means on three standardized inputs."),
            ("behavior",g["beh_cluster"],g["beh_names"],beh,["Usage rate (z)","Tenure (z)","Relative recency (z)"],
             ["usage_rate","tenure_months","recency_vs_usual_gap"],"Behavioral K-means on three standardized inputs; relative recency is not in the final model.")]
        obs=g["observed_profile"]; member=g["member_segments"]
        for key,labels,names,coords,axes,features,note in specs:
            prof=[]
            for i,name in names.items():
                mask=labels.eq(i); group=obs.loc[mask]
                item=dict(id=int(i),name=name,n=int(mask.sum()),active=int(member.loc[mask,"is_active"].sum()),
                          monthly=float(group.monthly_value.median()),usage=float(group.usage_rate.median()),
                          tenure=float(group.tenure_months.median()),addons=float(group.n_add_ons.mean()),
                          dormant=int(member.loc[mask,"active_dormant"].sum()),
                          valid_gap=int(member.loc[mask,"active_dormant"].count()))
                if key=="final":
                    item.update(description=descriptions[i],recommendation=recs[i][0],kpi=recs[i][1])
                prof.append(item)
            meta[key]=dict(axes=axes,features=features,note=note,range=axis_range(coords),groups=prof)
        fields=["member_id","final_cluster","value_kmeans_addons","behavioral_cluster","is_active","active_dormant",
                "financial_review","plan_tier","monthly_value","value_per_visit","usage_rate","tenure_months",
                "n_add_ons","recency_vs_usual_gap","days_since_last_visit","final_x","final_y","final_z",
                "value_x","value_y","value_z","behavior_x","behavior_y","behavior_z"]
        frame=member[fields[:7]].copy()
        frame["plan_tier"]=g["profile_plan"]
        for key in fields[8:15]: frame[key]=obs[key]
        for prefix,arr in [("final",fin),("value",val),("behavior",beh)]:
            for j,axis in enumerate("xyz"): frame[f"{prefix}_{axis}"]=arr[:,j]
        frame=frame[fields]
        assert frame.member_id.equals(member.member_id)
        # Full precision numeric data (to 10 decimals JSON) and explicit nulls for missing observations.
        records=json.loads(frame.to_json(orient="values",double_precision=10))
        payload=dict(schema=1,source=dict(notebook=notebook.name,dataset=dataset.name,notebook_sha256=NB_HASH,dataset_sha256=DATA_HASH,
                                        reference_date="2024-01-01",member_count=len(frame)),
                     views=meta,fields=fields,rows=records,validation=checks,
                     metrics=dict(silhouette=float(g["merge_scores"].loc[(g["selected_method"],6),"silhouette"]),
                                  r2=float(g["merge_scores"].loc[(g["selected_method"],6),"r2"])))
        out.mkdir(parents=True,exist_ok=True)
        (out/"data.js").write_text("window.ACDC_DATA = "+json.dumps(payload,separators=(",",":"),allow_nan=False)+";\n",encoding="utf-8")
        (out.parent/"data_validation.json").write_text(json.dumps({k:payload[k] for k in ["source","validation","metrics"]},indent=2),encoding="utf-8")
        print("Wrote",len(records),"members,",len(checks),"checks passed.",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--notebook",type=Path,default=ROOT.parent/"Notebooks/Final/Group34_Clustering_Final.ipynb")
    p.add_argument("--dataset",type=Path,default=ROOT.parent/"Dataset/acdc_dataset.csv")
    p.add_argument("--out",type=Path,default=ROOT/"dashboard")
    a=p.parse_args(); build(a.notebook.resolve(),a.dataset.resolve(),a.out.resolve())
