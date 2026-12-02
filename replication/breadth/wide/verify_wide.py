"""Check the transferred recurrent model against its original WTI control and external compact dates."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def verify_control(package, item):
    old = pd.read_csv(package / "studies/wide/all_forecasts.csv.gz").query("asset=='wti' and year==2021 and seed==11")
    new = pd.read_csv(item / "forecasts.csv.gz")
    cols = ["date", "horizon","target_date"]
    joined = new.merge(old, on=cols, how="outer", validate="one_to_one", indicator=True, suffixes=("_new","_old"))
    if not joined["_merge"].eq("both").all(): raise ValueError("Control dates differ")
    pairs = [("origin_price_new","origin_price_old"),("actual_log","actual_old"),("direct_log","direct_old"),("slff_log","teacher"),
             ("initial_log","initial"),("training_target_rms_new","training_target_rms_old")]
    residuals = {key:float(np.max(np.abs(joined[key]-joined[reference]))) for key,reference in pairs}
    if max(residuals.values()) > 5e-13: raise ValueError(f"WTI raw/log predictions changed: {residuals}")
    oldcurves = pd.read_csv(package/"studies/wide/all_curves.csv").query("asset=='wti' and year==2021 and seed==11")
    newcurves = pd.read_csv(item/"curves.csv").replace({"model":{"slff":"teacher"}})
    c = oldcurves.merge(newcurves,on=["model","epoch"],how="outer",validate="one_to_one",indicator=True)
    if not c["_merge"].eq("both").all(): raise ValueError("WTI epochs differ")
    for k in ["training_mse","validation_mse"]:
        residuals[k]=float(np.max(np.abs(c[k+"_x"]-c[k+"_y"])))
    if max(residuals.values())>5e-13:raise ValueError(f"WTI curves changed: {residuals}")
    return {"horizon_predictions_per_fitted_model":len(old),"training_and_validation_epoch_records":len(c),"max_abs_discrepancies":residuals}


def verify_external(compact, wide):
    t=pd.read_csv(wide / "forecasts.csv.gz")
    fits=pd.read_csv(wide / "fits.csv")
    expected=12*3*3*2
    if len(fits)!=expected or fits["parameters"].nunique()!=1 or fits["parameters"].iloc[0]!=421075:raise ValueError("Incomplete model grid")
    keys=["asset","fold","date","target_date","seed","horizon"]
    common=[]
    for a in t.asset.unique():
        w=t[t.asset.eq(a)]
        s=pd.read_csv(compact/f"forecasts_{a}.csv.gz",usecols=keys+['actual','origin_price'])
        s=s[s.fold.isin([2021,2023,2025])]
        m=w.merge(s,on=keys,how="outer",validate="one_to_one",indicator=True,suffixes=("_wide","_compact"))
        if not m["_merge"].eq("both").all():raise ValueError(f"Forecast date mismatch for {a}")
        if not np.allclose(m.actual_wide,m.actual_compact,atol=0,rtol=0):raise ValueError("Targets differ")
        if not np.allclose(m.origin_price_wide,m.origin_price_compact,atol=0,rtol=0):raise ValueError("Origins differ")
        common.append(dict(asset=a,matched_horizon_seed_rows=len(m),distinct_origins=len(m.date.unique())))
    return {"network_fits":len(fits),"row_count":len(t),"training_epochs_run_range":[int(fits.epochs_run.min()),int(fits.epochs_run.max())],
            "selected_epochs_range":[int(fits.best_epoch.min()),int(fits.best_epoch.max())],
            "common_dates":common}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True);p.add_argument("--control",type=Path,required=True)
    p.add_argument("--wide",type=Path);p.add_argument("--compact",type=Path);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    output={"original_wti_2021_seed11":verify_control(a.root,a.control)}
    if a.wide is not None:
        output["external"]=verify_external(a.compact,a.wide)
    a.out.write_text(json.dumps(output,indent=2)+"\n")


if __name__=="__main__":
    main()
