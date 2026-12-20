"""K9/K10 inference engine: frozen models + frozen calibrators + frozen conformal cutoffs.

Inference only. Nothing is trained, tuned or re-thresholded here.
Used by 07_Missingness_Experiments.ipynb (validation) and 08_Final_Evaluation.ipynb (test).
Contains no patient data.
"""
import json, hashlib, time
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (average_precision_score, roc_auc_score, brier_score_loss,
                             confusion_matrix)

from gru_model import IDHGRU
from idh_features import make_pairs, HIST_MIN
import calibration_conformal as cc

MODEL_IDS = ["lr_no_pheno", "rf_no_pheno", "xgb_no_pheno", "gru_no_pheno",
             "lr_with_pheno", "rf_with_pheno", "xgb_with_pheno", "gru_with_pheno"]
CLASSICAL = [m for m in MODEL_IDS if not m.startswith("gru")]
PATTERNS = ["random", "block", "reduced_freq"]
RATES = [0.1, 0.2, 0.3]
SEEDS = [42, 43]
COMPLETE_SEED = -1            # documented sentinel: complete history has no seed
KEY = ["anchor_id", "model_id", "missing_pattern", "missing_rate", "seed"]


def algo_of(model_id):
    return model_id.split("_")[0]


def feature_set_of(model_id):
    return "pheno" if model_id.endswith("with_pheno") else "no_pheno"


def scenario_grid():
    grid = [dict(name="complete", pattern="complete", rate=0.0, seed=COMPLETE_SEED)]
    for p in PATTERNS:
        for r in RATES:
            for s in SEEDS:
                grid.append(dict(name=f"{p}_{int(round(r * 100))}_{s}", pattern=p, rate=r, seed=s))
    return grid


class Engine:
    def __init__(self, workdir, split, subset=None, device="cpu"):
        W = Path(workdir)
        self.W, self.split, self.subset, self.device = W, split, subset, torch.device(device)
        self.models_dir, self.results_dir, self.missing_dir = W / "models", W / "results", W / "missing"

        # ---- frozen artifacts (hash-verified) ----
        self.frozen = json.loads((self.results_dir / "k6_frozen_thresholds.json").read_text())
        assert set(self.frozen) == set(MODEL_IDS)
        for mid, c in self.frozen.items():
            h = hashlib.sha256((self.models_dir / c["model_file"]).read_bytes()).hexdigest()
            assert h == c["model_sha256"], f"HASH MISMATCH {mid}: stop and tell Khaula"
        k7 = joblib.load(self.models_dir / "k7_calibrators.joblib")
        self.cal = k7["calibrators"]
        k8 = json.loads((self.results_dir / "k8_conformal_cutoffs.json").read_text())
        assert k8["calibrated"] is True
        self.alpha, self.cut = k8["alpha"], k8["cutoffs"]
        assert set(self.cal) == set(MODEL_IDS) == set(self.cut)

        # ---- columns ----
        self.FEATURES = json.loads((W / "feature_cols.json").read_text())["features"]
        pc = json.loads((W / "pheno_cols.json").read_text())
        self.PH_CUR, self.PH_PREV = pc["current"], pc["previous"]
        self.PHENO = self.PH_CUR + self.PH_PREV
        self.ALL = self.FEATURES + self.PHENO

        # ---- target frame ----
        anchors = pd.read_parquet(W / "anchors.parquet")
        anchors["pid"] = anchors["pid"].astype(str)
        splits = pd.read_csv(W / "splits.csv", dtype={"pid": str})
        f = anchors.drop(columns=["split", "val_subset"], errors="ignore").merge(
            splits[["pid", "split"]], on="pid", how="left", validate="many_to_one")
        f = f[f["split"] == split].copy()
        if split == "val":
            vs = pd.read_csv(W / "validation_splits.csv", dtype={"pid": str})
            f = f.merge(vs, on="pid", how="left", validate="many_to_one")
            assert f["val_subset"].notna().all()
            if subset is not None:
                f = f[f["val_subset"] == subset].copy()
        else:
            assert subset is None
            f["val_subset"] = "none"
        pheno = pd.read_parquet(W / "pheno.parquet")
        f = f.merge(pheno[["anchor_id"] + self.PHENO], on="anchor_id", how="left",
                    validate="one_to_one", indicator=True)
        assert (f["_merge"] == "both").all()
        keep = ["anchor_id", "pid", "label", "split", "val_subset"] + self.FEATURES + self.PHENO
        self.frame = f[keep].reset_index(drop=True)
        assert self.frame["anchor_id"].is_unique and set(self.frame["label"].unique()) == {0, 1}
        self.n = len(self.frame)

        # ---- removal table and observations ----
        rem = pd.read_parquet(W / "missing_removed.parquet")
        rem = rem[rem["anchor_id"].isin(self.frame["anchor_id"])].copy()
        rem["rate"] = rem["rate"].round(4)
        self.rem = rem
        obs_idx = pd.read_parquet(W / "obs_idx.parquet")
        sub = obs_idx[obs_idx["pid"].astype(str).isin(self.frame["pid"])]

        # ---- GRU checkpoints and base pairs (same rules as corrected Notebook 05) ----
        self.ckpt = {m: torch.load(self.models_dir / self.frozen[m]["model_file"],
                                   map_location="cpu", weights_only=True)
                     for m in ("gru_no_pheno", "gru_with_pheno")}
        base = self.ckpt["gru_no_pheno"]
        self.SEQ, self.L = base["feature_names"], base["max_seq_len"]
        for c in self.ckpt.values():
            assert c["feature_names"] == self.SEQ and c["max_seq_len"] == self.L
        pairs = make_pairs(sub, anchor_ids=self.frame["anchor_id"].to_numpy())
        pairs = pairs[(pairs["dt"] >= -HIST_MIN) & (pairs["dt"] <= 0)]
        pairs = pairs[(pairs["dt"] < 0) | (pairs["b_id"] <= pairs["anchor_id"])]
        self.pairs = pairs.sort_values(["anchor_id", "dt", "b_id"], kind="mergesort").reset_index(drop=True)
        self._cls = {}

    # ------------------------------------------------------------------ scenario inputs
    def removed_keys(self, cond):
        if cond["pattern"] == "complete":
            return None
        r = self.rem
        r = r[(r["pattern"] == cond["pattern"]) & np.isclose(r["rate"], cond["rate"]) & (r["seed"] == cond["seed"])]
        k = r[["anchor_id", "b_id"]].drop_duplicates()
        assert not (k["anchor_id"] == k["b_id"]).any(), "anchor's own reading was removed"
        return k

    def scenario_frame(self, cond):
        fr = self.frame
        if cond["pattern"] == "complete":
            return fr
        s = pd.read_parquet(self.missing_dir / f"{cond['name']}.parquet")
        assert s["anchor_id"].is_unique, cond["name"]
        need = self.FEATURES + self.PH_CUR
        assert set(need).issubset(s.columns), f"{cond['name']}: missing columns"
        s = s.set_index("anchor_id").reindex(fr["anchor_id"])
        assert s["split"].notna().all(), f"{cond['name']}: target anchors missing"
        out = fr.copy()
        for c in need:                     # prev_mix_* and n_prev_sessions stay as in pheno.parquet
            out[c] = s[c].to_numpy()
        return out

    def audit(self, cond):
        """Anchors with NO removed reading must have identical features to complete history."""
        if cond["pattern"] == "complete":
            return {}
        sf, k = self.scenario_frame(cond), self.removed_keys(cond)
        untouched = ~self.frame["anchor_id"].isin(k["anchor_id"]).to_numpy()
        a = self.frame.loc[untouched, self.FEATURES].to_numpy(dtype=float)
        b = sf.loc[untouched, self.FEATURES].to_numpy(dtype=float)
        bad = ~np.isclose(a, b, rtol=1e-5, atol=1e-6, equal_nan=True).all(axis=1)
        return {"name": cond["name"], "n_anchors": self.n, "anchors_with_removals": int(k["anchor_id"].nunique()),
                "removed_readings": int(len(k)), "untouched_anchors_with_changed_features": int(bad.sum()),
                "mean_n_hist_scenario": float(sf["n_hist"].mean()) if "n_hist" in sf else np.nan,
                "mean_n_hist_complete": float(self.frame["n_hist"].mean()) if "n_hist" in self.frame else np.nan}

    def sequences(self, cond):
        pairs = self.pairs
        k = self.removed_keys(cond)
        if k is not None:
            m = pairs.merge(k.assign(_rm=1), on=["anchor_id", "b_id"], how="left", validate="many_to_one")
            pairs = pairs[m["_rm"].isna().to_numpy()]          # remove BEFORE taking the last 8
        pairs = pairs.groupby("anchor_id", sort=False).tail(self.L)
        ids = pd.Index(self.frame["anchor_id"])
        pos = pairs.groupby("anchor_id", sort=False).cumcount().to_numpy()
        rows = ids.get_indexer(pairs["anchor_id"])
        assert (rows >= 0).all()
        X = np.zeros((self.n, self.L, len(self.SEQ)), dtype=np.float32)
        X[rows, pos] = pairs[self.SEQ].to_numpy(dtype=np.float32)
        lengths = np.bincount(rows, minlength=self.n).astype(np.int64)
        assert (lengths > 0).all() and (lengths <= self.L).all()
        return X, lengths

    # ------------------------------------------------------------------ prediction
    def _predict_gru(self, mid, frame, X, lengths):
        ck = self.ckpt[mid]
        model = IDHGRU(**ck["model_config"]).to(self.device)
        model.load_state_dict(ck["model_state_dict"]); model.eval()
        mean, std = np.asarray(ck["seq_mean"]), np.asarray(ck["seq_std"])
        mask = np.arange(X.shape[1])[None, :] < lengths[:, None]
        Xn = np.where(np.isfinite(X), X, mean)
        Xn = (Xn - mean) / std
        Xn[~mask] = 0
        Xn = Xn.astype(np.float32)
        use_p = ck["model_config"]["phenotype_size"] > 0
        if use_p:
            P = frame[ck["phenotype_features"]].to_numpy(dtype=np.float32)
            P = np.where(np.isfinite(P), P, np.asarray(ck["pheno_imputer_statistics"]))
            P = ((P - np.asarray(ck["pheno_mean"])) / np.asarray(ck["pheno_scale"])).astype(np.float32)
            ds = TensorDataset(torch.tensor(Xn), torch.tensor(lengths), torch.tensor(P))
        else:
            ds = TensorDataset(torch.tensor(Xn), torch.tensor(lengths))
        out = []
        with torch.no_grad():
            for b in DataLoader(ds, batch_size=512, shuffle=False):
                if use_p:
                    x, l, p = b; z = model(x.to(self.device), l, p.to(self.device))
                else:
                    x, l = b; z = model(x.to(self.device), l)
                out.append(torch.sigmoid(z).cpu().numpy())
        return np.concatenate(out).astype("float64")

    def predict(self, mid, frame, X, lengths):
        if mid.startswith("gru"):
            return self._predict_gru(mid, frame, X, lengths)
        if mid not in self._cls:
            self._cls[mid] = joblib.load(self.models_dir / self.frozen[mid]["model_file"])
        cols = self.ALL if mid.endswith("with_pheno") else self.FEATURES
        return self._cls[mid].predict_proba(frame[cols])[:, 1]

    def run_condition(self, cond):
        fr = self.scenario_frame(cond)
        X, L = self.sequences(cond)
        parts = []
        for mid in MODEL_IDS:
            raw = self.predict(mid, fr, X, L)
            assert len(raw) == self.n and np.isfinite(raw).all() and ((raw >= 0) & (raw <= 1)).all(), mid
            pc = cc.apply_platt(self.cal[mid], raw)
            i0, i1, size = cc.prediction_sets(pc, self.cut[mid])
            parts.append(pd.DataFrame({
                "anchor_id": self.frame["anchor_id"].to_numpy(), "pid": self.frame["pid"].to_numpy(),
                "label": self.frame["label"].to_numpy().astype("int8"), "split": self.split,
                "val_subset": self.frame["val_subset"].to_numpy(),
                "model_id": mid, "model": algo_of(mid), "feature_set": feature_set_of(mid),
                "missing_pattern": cond["pattern"], "missing_rate": float(cond["rate"]), "seed": int(cond["seed"]),
                "prob": raw, "prob_cal": pc,
                "pred_thr": (raw >= self.frozen[mid]["threshold"]).astype("int8"),
                "include_0": i0, "include_1": i1, "set_size": size.astype("int8"), "abstain": size != 1}))
        return pd.concat(parts, ignore_index=True)

    # ------------------------------------------------------------------ resumable grid
    def run_grid(self, out_dir, tag, conds=None, verbose=True):
        out_dir = Path(out_dir); part_dir = out_dir / f"{tag}_parts"; part_dir.mkdir(parents=True, exist_ok=True)
        manifest = []
        for cond in (conds or scenario_grid()):
            f = part_dir / f"{cond['name']}.parquet"
            if f.exists():
                n = len(pd.read_parquet(f, columns=["anchor_id"]))
                if n == self.n * len(MODEL_IDS):
                    if verbose: print("skip (done):", cond["name"])
                    continue
                f.unlink()                       # incomplete part from an interrupted run
            t0 = time.time()
            df = self.run_condition(cond)
            assert len(df) == self.n * len(MODEL_IDS)
            df.to_parquet(f.with_suffix(".tmp"), index=False); f.with_suffix(".tmp").replace(f)
            if verbose: print(f"done: {cond['name']:18s} rows={len(df)} {time.time() - t0:5.0f}s", flush=True)
        return part_dir

    def assemble(self, part_dir, conds=None):
        parts = []
        for cond in (conds or scenario_grid()):
            parts.append(pd.read_parquet(Path(part_dir) / f"{cond['name']}.parquet"))
        return pd.concat(parts, ignore_index=True)

    def verify(self, preds, expect_groups=152):
        g = preds.groupby(["model_id", "missing_pattern", "missing_rate", "seed"], observed=True).size()
        assert len(g) == expect_groups, f"{len(g)} groups, expected {expect_groups}"
        assert (g == self.n).all(), "a group does not cover every target anchor exactly once"
        assert not preds.duplicated(KEY).any(), "duplicate prediction keys"
        for c in ["prob", "prob_cal"]:
            assert np.isfinite(preds[c]).all() and preds[c].between(0, 1).all()
        assert set(preds["anchor_id"].unique()) == set(self.frame["anchor_id"])
        return {"groups": int(len(g)), "anchors_per_group": int(self.n), "rows": int(len(preds))}


# ---------------------------------------------------------------------- metrics
def group_metrics(preds, frozen, cutoffs):
    rows = []
    gcols = ["model_id", "missing_pattern", "missing_rate", "seed"]
    for (mid, pat, rate, seed), g in preds.groupby(gcols, observed=True, sort=False):
        y, p, pc, pr = (g["label"].to_numpy(), g["prob"].to_numpy(), g["prob_cal"].to_numpy(), g["pred_thr"].to_numpy())
        tn, fp, fn, tp = confusion_matrix(y, pr, labels=[0, 1]).ravel()
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        d = cc.conformal_diagnostics(y, pc, cutoffs[mid])
        rows.append({"model_id": mid, "model": algo_of(mid), "feature_set": feature_set_of(mid),
                     "missing_pattern": pat, "missing_rate": rate, "seed": seed,
                     "n": len(y), "n_pos": int(y.sum()),
                     "AUPRC": average_precision_score(y, p), "AUROC": roc_auc_score(y, p),
                     "Brier_raw": brier_score_loss(y, p), "Brier_cal": brier_score_loss(y, pc),
                     "threshold": frozen[mid]["threshold"], "Precision": prec, "Recall": rec,
                     "F1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
                     "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
                     **{f"conf_{k}": v for k, v in d.items() if k != "n"}})
    return pd.DataFrame(rows)


def ablation_table(m):
    """Rows per (algorithm, pattern, rate): baseline, +phenotype, +phenotype+calibration, +abstention.
    Seeds are averaged for missingness conditions. Retained metrics use a different population."""
    m = m.copy()
    m["rate_key"] = m["missing_rate"].round(4)
    g = m.groupby(["model", "feature_set", "missing_pattern", "rate_key"], observed=True).mean(numeric_only=True).reset_index()
    out = []
    for (algo, pat, rate), d in g.groupby(["model", "missing_pattern", "rate_key"]):
        b = d[d["feature_set"] == "no_pheno"].iloc[0]; p = d[d["feature_set"] == "pheno"].iloc[0]
        base = dict(model=algo, missing_pattern=pat, missing_rate=rate)
        out += [
            {**base, "variant": "1 baseline", "AUPRC": b.AUPRC, "Brier": b.Brier_raw, "F1_at_frozen_thr": b.F1},
            {**base, "variant": "2 +phenotype", "AUPRC": p.AUPRC, "Brier": p.Brier_raw, "F1_at_frozen_thr": p.F1},
            {**base, "variant": "3 +phenotype+calibration", "AUPRC": p.AUPRC, "Brier": p.Brier_cal, "F1_at_frozen_thr": p.F1},
            {**base, "variant": "4 +phenotype+calibration+abstention", "AUPRC": p.conf_retained_auprc, "Brier": np.nan,
             "F1_at_frozen_thr": p.conf_retained_f1, "coverage": p.conf_coverage, "abstention_rate": p.conf_abstention_rate,
             "n_retained": p.conf_n_retained, "retained_pos": p.conf_retained_pos,
             "retained_precision": p.conf_retained_precision, "retained_recall": p.conf_retained_recall},
        ]
    return pd.DataFrame(out)


def patient_bootstrap_paired(probs, y, pids, stat_fn, B=1000, seed=42):
    """Patient-level paired bootstrap. probs: {name: probability vector aligned with y}.
    stat_fn(P, y) -> {stat_name: value}, called once per resample on the SAME resampled data for every
    statistic, so differences between models/conditions are paired. Whole patients are resampled with
    replacement (multiplicity kept). Resamples without both classes are skipped and counted."""
    y = np.asarray(y); pids = np.asarray(pids)
    uniq = np.unique(pids)
    idx = {p: np.flatnonzero(pids == p) for p in uniq}
    rng = np.random.default_rng(seed)
    est = stat_fn(probs, y)
    draws = {k: [] for k in est}
    valid = 0
    for _ in range(B):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        ii = np.concatenate([idx[p] for p in pick])
        yb = y[ii]
        if yb.min() == yb.max():
            continue
        r = stat_fn({n: v[ii] for n, v in probs.items()}, yb)
        for k, v in r.items():
            draws[k].append(v)
        valid += 1
    rows = []
    for k in est:
        a = np.asarray(draws[k], dtype=float)
        rows.append({"statistic": k, "estimate": est[k], "ci_low": np.nanpercentile(a, 2.5),
                     "ci_high": np.nanpercentile(a, 97.5), "valid_resamples": int(valid), "requested": int(B)})
    return pd.DataFrame(rows)
