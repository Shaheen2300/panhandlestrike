"""Alternative modelling approach for the block-group x month anomaly target:
history-based features + temporal (leave-one-year-out) validation.

Why a different approach:
  * The "burst" half of the target needs >=5 flashes INSIDE the block group in
    30 minutes - an absolute count, so a block group's land AREA should matter
    a lot (big polygons catch more flashes). Area was never a model feature.
  * Each block group's own track record (how often it was flagged in other
    years, how many flashes it usually gets in that calendar month) and its
    neighbours' track record are far more direct priors than static geography.
  * The real use case is forecasting a future year, so model selection uses
    leave-one-year-out CV on 2022-25, not county hold-outs.

Leakage rules:
  * Every history feature for a row from year y is computed only from OTHER
    years. Inside each CV fold the held-out year is excluded from history too,
    so the held-out year's labels never reach training features.
  * `flash_per_km2_4yr` (which includes each row's own year) is replaced by
    out-of-year flash history in the new feature set.
  * 2026 is touched once, at the end. The decision threshold is picked from the
    2022-25 out-of-fold predictions, never from 2026.

Inputs:  data/processed/features/blockgroup_month_4yr.csv,
         data/processed/features/blockgroup_month_2026_test_4yr.csv,
         data/processed/features/flashes_with_blockgroup_4yr.parquet,
         data/processed/suitability_4yr/blockgroup_suitability_4yr.geojson
Output:  data/processed/features/model_history_features_results.csv
"""

import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
RNG = 42
TRAIN_YEARS = [2022, 2023, 2024, 2025]
OUT_PATH = "data/processed/features/model_history_features_results.csv"

OLD_FEATS = ["P1_001N", "flash_per_km2_4yr", "drive_min_to_shelter", "coast_dist_km",
             "pct_developed", "pct_forest", "pct_wetland", "prev_month_flagged",
             "same_month_last_yr_flagged", "is_may", "oni", "doy_sin", "doy_cos"]

STATIC = ["P1_001N", "log_area_km2", "drive_min_to_shelter", "coast_dist_km",
          "pct_developed", "pct_forest", "pct_wetland"]
CALENDAR = ["is_may", "oni", "doy_sin", "doy_cos", "prev_month_flagged", "same_month_last_yr_flagged"]
HISTORY = ["hist_rate", "hist_rate_m", "hist_logflash", "hist_logflash_m",
           "hist_log_density_m", "nbr_hist_rate", "nbr_hist_rate_m", "nbr_hist_logflash_m"]
NEW_FEATS = STATIC + CALENDAR + HISTORY


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def load():
    train = pd.read_csv("data/processed/features/blockgroup_month_4yr.csv", dtype={"GEOID": str})
    test = pd.read_csv("data/processed/features/blockgroup_month_2026_test_4yr.csv", dtype={"GEOID": str})

    geo = gpd.read_file("data/processed/suitability_4yr/blockgroup_suitability_4yr.geojson")
    geo["GEOID"] = geo["GEOID"].astype(str)
    geo = geo.to_crs("EPSG:5070")
    geo["area_km2"] = geo.geometry.area / 1e6
    # queen contiguity (shared edge or corner)
    nb = gpd.sjoin(geo[["GEOID", "geometry"]], geo[["GEOID", "geometry"]], predicate="touches")
    nbrs = nb[nb["GEOID_left"] != nb["GEOID_right"]][["GEOID_left", "GEOID_right"]]
    nbrs.columns = ["GEOID", "NBR"]

    fl = pd.read_parquet("data/processed/features/flashes_with_blockgroup_4yr.parquet",
                         columns=["GEOID", "timestamp"])
    fl["GEOID"] = fl["GEOID"].astype(str)
    fl["year"], fl["month"] = fl["timestamp"].dt.year, fl["timestamp"].dt.month
    monthly = fl.groupby(["GEOID", "year", "month"]).size().rename("flashes").reset_index()

    pool = train[["GEOID", "year", "month", "target"]].merge(monthly, on=["GEOID", "year", "month"], how="left")
    pool["flashes"] = pool["flashes"].fillna(0)
    pool = pool.merge(geo[["GEOID", "area_km2"]], on="GEOID")
    pool["lf"] = np.log1p(pool["flashes"])
    pool["ld"] = np.log1p(pool["flashes"] / pool["area_km2"])

    area = geo[["GEOID", "area_km2"]].assign(log_area_km2=lambda d: np.log(d["area_km2"]))
    train = train.merge(area[["GEOID", "log_area_km2"]], on="GEOID")
    test = test.merge(area[["GEOID", "log_area_km2"]], on="GEOID")
    return train, test, pool, nbrs


def add_history(rows, pool, allowed_years, nbrs):
    """History features for `rows`, built only from `allowed_years` of `pool`,
    and for each row also excluding that row's own year."""
    out = []
    for y, grp in rows.groupby("year"):
        p = pool[pool["year"].isin(allowed_years) & (pool["year"] != y)]
        bg = p.groupby("GEOID").agg(hist_rate=("target", "mean"), hist_logflash=("lf", "mean")).reset_index()
        bgm = p.groupby(["GEOID", "month"]).agg(hist_rate_m=("target", "mean"), hist_logflash_m=("lf", "mean"),
                                                hist_log_density_m=("ld", "mean")).reset_index()
        n1 = nbrs.merge(bg.rename(columns={"GEOID": "NBR"}), on="NBR").groupby("GEOID").agg(
            nbr_hist_rate=("hist_rate", "mean")).reset_index()
        n2 = nbrs.merge(bgm.rename(columns={"GEOID": "NBR"}), on="NBR").groupby(["GEOID", "month"]).agg(
            nbr_hist_rate_m=("hist_rate_m", "mean"), nbr_hist_logflash_m=("hist_logflash_m", "mean")).reset_index()
        g = (grp.merge(bg, on="GEOID", how="left").merge(bgm, on=["GEOID", "month"], how="left")
             .merge(n1, on="GEOID", how="left").merge(n2, on=["GEOID", "month"], how="left"))
        # islands with no neighbours fall back to their own history
        g["nbr_hist_rate"] = g["nbr_hist_rate"].fillna(g["hist_rate"])
        g["nbr_hist_rate_m"] = g["nbr_hist_rate_m"].fillna(g["hist_rate_m"])
        g["nbr_hist_logflash_m"] = g["nbr_hist_logflash_m"].fillna(g["hist_logflash_m"])
        out.append(g)
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------
def models():
    return {
        "LogReg": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=5000)),
        "RandomForest": lambda: RandomForestClassifier(n_estimators=500, max_depth=10, min_samples_leaf=5,
                                                       max_features="sqrt", random_state=RNG, n_jobs=-1),
        "HistGB": lambda: HistGradientBoostingClassifier(learning_rate=0.04, max_iter=300, max_depth=4,
                                                         min_samples_leaf=40, l2_regularization=1.0,
                                                         random_state=RNG),
    }


def fit_predict(train_df, test_df, feats):
    preds = {}
    for name, make in models().items():
        m = make().fit(train_df[feats], train_df["target"])
        preds[name] = m.predict_proba(test_df[feats])[:, 1]
    preds["Ensemble"] = np.mean([preds["LogReg"], preds["RandomForest"], preds["HistGB"]], axis=0)
    return preds


def loyo_oof(train, pool, nbrs, feats, use_history):
    """Leave-one-year-out CV on 2022-25 -> out-of-fold probabilities."""
    oof = {k: np.zeros(len(train)) for k in list(models()) + ["Ensemble"]}
    fold_auc = {k: [] for k in oof}
    for y in TRAIN_YEARS:
        allowed = [t for t in TRAIN_YEARS if t != y]
        tr_idx, te_idx = np.where(train["year"] != y)[0], np.where(train["year"] == y)[0]
        tr, te = train.iloc[tr_idx], train.iloc[te_idx]
        if use_history:
            tr = add_history(tr, pool, allowed, nbrs).set_index(tr.index)
            te = add_history(te, pool, allowed, nbrs).set_index(te.index)
        p = fit_predict(tr, te, feats)
        for k, v in p.items():
            oof[k][te_idx] = v
            fold_auc[k].append(roc_auc_score(te["target"], v))
    return oof, fold_auc


def best_threshold(y, p):
    grid = np.linspace(0.1, 0.9, 81)
    accs = [accuracy_score(y, p >= t) for t in grid]
    return float(grid[int(np.argmax(accs))])


def scores(y, p, t):
    pred = p >= t
    return {"AUC": roc_auc_score(y, p), "accuracy": accuracy_score(y, pred),
            "balanced_acc": balanced_accuracy_score(y, pred), "F1": f1_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred),
            "pct_flagged": pred.mean()}


# ===========================================================================
if __name__ == "__main__":
    train, test, pool, nbrs = load()
    y_tr, y_te = train["target"].to_numpy(), test["target"].to_numpy()
    print(f"Train 2022-25: {len(train)} rows, positive {y_tr.mean():.3f}")
    print(f"Test  2026   : {len(test)} rows, positive {y_te.mean():.3f}  "
          f"(always-'no' baseline accuracy {1 - y_te.mean():.3f})\n")

    rows = []
    for label, feats, use_hist in (("OLD 13 features", OLD_FEATS, False),
                                   ("NEW history+area", NEW_FEATS, True)):
        oof, fold_auc = loyo_oof(train, pool, nbrs, feats, use_hist)

        tr_full = add_history(train, pool, TRAIN_YEARS, nbrs) if use_hist else train
        te_full = add_history(test, pool, TRAIN_YEARS, nbrs) if use_hist else test
        test_pred = fit_predict(tr_full, te_full, feats)

        print("=" * 100)
        print(label)
        print("=" * 100)
        for name in oof:
            t = best_threshold(y_tr, oof[name])
            cv = scores(y_tr, oof[name], t)
            te = scores(y_te, test_pred[name], t)
            te05 = scores(y_te, test_pred[name], 0.5)
            print(f"{name:<13} LOYO-CV AUC {cv['AUC']:.3f} (folds {np.mean(fold_auc[name]):.3f}+/-{np.std(fold_auc[name]):.3f})"
                  f" acc {cv['accuracy']:.3f} | 2026 TEST AUC {te['AUC']:.3f} acc {te['accuracy']:.3f}"
                  f" bal-acc {te['balanced_acc']:.3f} F1 {te['F1']:.3f} prec {te['precision']:.3f}"
                  f" rec {te['recall']:.3f} (thr {t:.2f}; acc@0.5 {te05['accuracy']:.3f})")
            rows.append({"feature_set": label, "model": name, "threshold": t,
                         "cv_AUC": cv["AUC"], "cv_fold_AUC_std": np.std(fold_auc[name]), "cv_accuracy": cv["accuracy"],
                         **{f"test_{k}": v for k, v in te.items()}, "test_accuracy@0.5": te05["accuracy"]})
        print()

    res = pd.DataFrame(rows)
    res.to_csv(OUT_PATH, index=False, float_format="%.4f")
    print(f"Saved -> {OUT_PATH}")

    # which new features carry the signal (HistGB permutation importance on 2026)
    from sklearn.inspection import permutation_importance
    tr_full = add_history(train, pool, TRAIN_YEARS, nbrs)
    te_full = add_history(test, pool, TRAIN_YEARS, nbrs)
    hgb = models()["HistGB"]().fit(tr_full[NEW_FEATS], y_tr)
    imp = permutation_importance(hgb, te_full[NEW_FEATS], y_te, scoring="roc_auc", n_repeats=10, random_state=RNG)
    print("\nPermutation importance (AUC drop on 2026, HistGB):")
    print(pd.Series(imp.importances_mean, NEW_FEATS).sort_values(ascending=False).round(4).to_string())
