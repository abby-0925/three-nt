#!/usr/bin/env python3
"""C3 4S156: archived fold PC1 effects and two fixed nine-map discovery formulas."""
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

def add_archive_args(parser):
    """Use the same raw-data readers and defaults as the formal ABS/SIGNED run."""
    from pathlib import Path
    from importlib import import_module
    source = import_module("10_cv_signed_fdc")
    source.core.add_input_args(parser)
    clinical = source.project / "FDC_NT_without_3death"
    parser.set_defaults(
        clinical_csv1=str(clinical / "merged_clinical_lesion.csv"),
        clinical_csv2=str(clinical / "phenotype.csv"),
        cst_load_csv=str(clinical / "cst_load.csv"),
        baseline_sas=None, sas_id_col=None,
    )
    parser.add_argument("--run-dir", type=Path, default=source.cvdir / "results_signed" /
                        "signed_20261205_150359_912256", help="Completed paired SIGNED run directory")


def load_archives(args, *, covariate_counts=(11, 12)):
    """Reconstruct immutable ABS and SIGNED frames and verify the saved training inputs."""
    from copy import copy
    from pathlib import Path
    import json
    from importlib import import_module
    import pandas as pd

    source = import_module("10_cv_signed_fdc")
    core = source.core
    run = Path(args.run_dir).resolve()
    if not (run / "eligibility.csv").is_file():
        raise ValueError(f"Missing completed SIGNED result directory or eligibility table: {run}")
    def read_json(path):
        return json.loads(path.read_text(encoding="utf-8-sig"))
    def verify_frame(df, digest, label):
        if core.fingerprint(df) != digest:
            raise ValueError(f"{label}: current inputs differ from the original run.")
    def read_folds(folder, settings):
        table = pd.read_csv(folder / "fold_assignments.csv", dtype={"id": str})[["id", "repeat", "fold"]]
        verify_frame(table, settings["assignment_fingerprint"], str(folder / "fold_assignments.csv"))
        return table.sort_values(["repeat", "id"]).reset_index(drop=True)

    up = core.get_upstream()
    features = [c.lower() for c in up["04"].feature_cols]
    z = pd.read_csv(run / "SIGNED_FisherZ.csv", dtype={"id": str, **dict.fromkeys(features, float)},
                    float_precision="round_trip").set_index("id")
    if list(z) != features or not z.index.is_unique or z.index.hasnans:
        raise ValueError("SIGNED_FisherZ.csv: invalid patient IDs or candidate features.")
    spatial = read_json(run / "spatial_qc.json")
    verify_frame(z, spatial["fingerprint"], str(run / "SIGNED_FisherZ.csv"))
    branches = {}
    folds = None
    for n_cov in covariate_counts:
        signed_dir = run / f"signed_{n_cov}"
        signed_cfg = read_json(signed_dir / "run_manifest.json")["settings"]
        reps = int(signed_cfg["repeats"])
        absolute_dir = Path(signed_cfg["absolute_reference"])
        manifest = read_json(absolute_dir / "run_manifest.json")
        abs_cfg = manifest["settings"]
        a = copy(args)
        a.repeats = reps
        # Honor overrides, otherwise use the actual saved patient-table paths and SAS settings.
        for t in core.TAGS:
            if getattr(a, t + "_fdnt") is None:
                setattr(a, t + "_fdnt", manifest["inputs"][t]["fdnt_path"])
        sas = abs_cfg.get("baseline_sas") or {}
        a.baseline_sas = a.baseline_sas or sas.get("path")
        a.sas_id_col = a.sas_id_col or sas.get("id_column", "code_n")
        a.sas_encoding = a.sas_encoding or sas.get("encoding")
        a.sas_column = a.sas_column or list(sas.get("column_mapping") or [])

        cov = [*up["06"].clinical_candidate_covariates, "cst_load(%)", "mean_fdc"]
        if n_cov == 12:
            cov.append("mean_sdc")
        for mode, folder, cfg in (("ABS", absolute_dir, abs_cfg), ("SIGNED", signed_dir, signed_cfg)):
            if list(cfg["covariates"]) != cov or list(cfg["features"]) != features or cfg["folds"] != 5:
                raise ValueError(f"{mode} model specification differs from archived protocol: {folder}")
            models_hash = (cfg.get("modules") or cfg.get("code") or {}).get("cv_models.py")
            if models_hash and core.sha256(source.here/"cv_models.py") != models_hash:
                raise ValueError(f"{folder}: cv_models.py changed since archived analysis.")
            local = read_folds(folder, cfg)
            local = local.loc[local["repeat"].between(1, reps)].reset_index(drop=True)
            fold_groups = local.groupby("repeat")
            if (local.duplicated(["id","repeat"]).any() or local.isna().any().any()
                    or set(fold_groups.groups) != set(range(1, reps + 1))
                    or any(set(g.id) != set(local.id) or set(g.fold) != set(range(1, 6))
                           for _, g in fold_groups)):
                raise ValueError(f"Incomplete or duplicate saved patient folds: {folder}")
            if folds is None:
                folds = local
            elif not folds.equals(local):
                raise ValueError(f"Patient assignments differ between branches: {folder}")
        originals = source.get_frames(a, up, abs_cfg, absolute_dir / "fold_assignments.csv", n_cov == 12)
        signed = {}
        for t, frame in originals.items():
            verify_frame(frame, abs_cfg["input_fingerprints"][t], f"ABS {n_cov} {t}")
            if not frame.index.is_unique or not frame.index.isin(folds.id).all():
                raise ValueError(f"Unknown or duplicate patient IDs in {n_cov}/{t}.")
            part = z.reindex(frame.index)
            signed[t] = frame.assign(**{f: part[f] for f in features}).loc[part.notna().any(axis=1)].copy()
            verify_frame(signed[t], signed_cfg["input_fingerprints"][t], f"SIGNED {n_cov} {t}")
        for mode, directory, cfg, frames in (("ABS", absolute_dir, abs_cfg, originals),
                                             ("SIGNED", signed_dir, signed_cfg, signed)):
            branches[mode, n_cov] = dict(directory=directory, settings=cfg, frames=frames, covariates=cov)
    return branches, folds, features, up

import importlib
import json
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.miscmodels.ordinal_model import OrderedModel


def pc_anchor_direction(weights, anchor_features):
    """Orient standardized PCA loadings toward a fixed, equal-weight positive reference."""
    if not weights.index.is_unique or not anchor_features or len(set(anchor_features)) != len(anchor_features):
        raise ValueError("The loading vector and the anchor must have unique features")
    norm = np.linalg.norm(weights.to_numpy(dtype=float))
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("Nonfinite or zero PCA loading norm")
    cosine = float(weights.reindex(anchor_features, fill_value=0).sum() /
                   (np.sqrt(len(anchor_features)) * norm))
    sign = 0 if abs(cosine) <= 1e-8 else int(np.sign(cosine))
    return sign, cosine


def _effect_ordinal(y, x):
    if len(y) < max(20, x.shape[1] + 3) or y.nunique() < 2:
        raise ValueError("Too few complete training cases or observed outcome categories")
    if x.empty or np.linalg.matrix_rank(x.to_numpy()) < x.shape[1]:
        raise ValueError("Empty or rank-deficient ordinal regression design")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = OrderedModel(y, x, distr="logit").fit(method="bfgs", maxiter=500, disp=False)
    if (not fit.mle_retvals.get("converged", False) or not np.isfinite(fit.params).all()
            or not np.isfinite(fit.llf)):
        raise ValueError("Ordinal model did not converge to a finite fit")
    return fit, " | ".join(sorted({str(w.message) for w in caught}))


def fit_score_effect(frame, outcome, covariates, score, model_module, *, validate_outcome=None):
    """Fit two proportional-odds models on identical rows in the original score unit."""
    if (not frame.index.is_unique or not score.index.is_unique or
            len(set(covariates)) != len(covariates) or "pc1" in covariates):
        raise ValueError("Duplicate patient IDs or invalid baseline covariate list")
    m = frame[[outcome, *covariates]].copy()
    validator = model_module.valid_mrs if validate_outcome is None else validate_outcome
    m[outcome] = validator(m[outcome])
    m["pc1"] = score.reindex(m.index)
    for k in [*covariates, "pc1"]:
        if k in model_module.known_categorical_covariates:
            v = m[k].astype(object)
            m[k] = v.where(~v.isin([np.inf, -np.inf]))
        else:
            m[k] = pd.to_numeric(m[k], errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)
    m = m.dropna()
    if len(m) < 20:
        raise ValueError("Fewer than 20 complete paired model cases")
    y0, x0, dropped0 = model_module.build_design(m, outcome, list(covariates))
    y1, x1, dropped1 = model_module.build_design(m, outcome, [*covariates, "pc1"])
    if ("pc1" not in x1 or not y0.equals(y1) or not y1.index.equals(m.index)
            or set(x1.columns) != set(x0.columns) | {"pc1"}
            or not x0.equals(x1[x0.columns])):
        raise ValueError("Baseline and extended fits do not have the same sample and nested designs")
    if "mean_sdc" in covariates and "mean_sdc" not in x0:
        raise ValueError("Mean SDC was not estimable in the paired baseline design")
    sd = float(m.pc1.std(ddof=1))
    if not np.isfinite(sd) or sd <= 0 or not np.allclose((m.pc1 - m.pc1.mean())/sd, x1.pc1):
        raise ValueError("Original design did not encode PC1 per one paired-sample SD")
    m0, warn0 = _effect_ordinal(y0, x0)
    m1, warn1 = _effect_ordinal(y1, x1)
    k0, k1 = len(m0.params), len(m1.params)
    if k1 != k0 + 1 or m1.llf < m0.llf - 1e-4:
        raise ValueError("Paired fitted models failed the nested parameter or likelihood check")
    a0, a1 = 2 * k0 - 2 * m0.llf, 2 * k1 - 2 * m1.llf
    beta = float(m1.params["pc1"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        se = float(m1.bse["pc1"])
    unit_beta, unit_se = beta / sd, se / sd
    with np.errstate(over="ignore", under="ignore"):
        or_model, or_unit = np.exp([beta, unit_beta])
        limit = 1.959963984540054 * unit_se
        lo, hi = np.exp([unit_beta - limit, unit_beta + limit])
    if not np.isfinite(or_model) or or_model <= 0:
        raise ValueError("Model-standardized PC1 odds ratio is not finite and positive")
    return dict(n_model=len(m), n_base_parameters=k0, n_extended_parameters=k1,
                n_base_design_columns=len(x0.columns), n_extended_design_columns=len(x1.columns),
                base_dropped=";".join(dropped0), extended_dropped=";".join(dropped1),
                llf_base=float(m0.llf), llf_extended=float(m1.llf),
                aic_base=float(a0), aic_extended=float(a1), delta_aic=float(a1-a0),
                score_mean_model=float(m.pc1.mean()), score_sd_model=sd,
                beta_per_model_sd=beta, se_per_model_sd=se, or_per_model_sd=float(or_model),
                beta_per_input_unit=unit_beta, se_per_input_unit=unit_se,
                or_per_input_unit=float(or_unit), or_per_input_unit_wald_low=float(lo),
                or_per_input_unit_wald_high=float(hi), warnings_base=warn0, warnings_extended=warn1)


_EFFECT_STATE = {}


def _effect_initialize(frames, split, weights, covariates, anchor):
    driver_name = "09_cv_mean_sdc" if "mean_sdc" in covariates else "08_run_repeated_cv"
    _EFFECT_STATE.update(frames=frames, split=split, weights=weights, cov=list(covariates),
                         anchor=list(anchor), model=importlib.import_module(driver_name).get_upstream()["06"])


def _effect_job(d):
    S = _EFFECT_STATE
    t, r, k = key = (d["timepoint"], int(d["repeat"]), int(d["fold"]))
    row = dict(timepoint=t, repeat=r, fold=k, archive_status=d["status"], n_selected=int(d["n_selected"]),
               n_train_model_archive=int(d["n_train_model"]), or_per_model_sd=np.nan,
               delta_aic=np.nan, reason="", anchor_cosine=np.nan, orientation_sign=np.nan)
    if d["status"] != "ok":
        row.update(status="fallback_no_pc1" if d["status"] == "fallback" else "archive_failed",
                   reason=str(d["reason"]))
        return row
    frame = S["frames"][t]
    train = frame.loc[S["split"][r].loc[frame.index].ne(k)]
    if len(train) != int(d["n_train"]):
        raise ValueError(f"{key}: training roster differs from archived run")
    w = S["weights"].get(key)
    if w is None or len(w) != int(d["n_selected"]) or not w.index.is_unique:
        raise ValueError(f"{key}: archived selected features and PCA weights do not agree")
    if not np.isfinite(w[["weight","mean","scale","pca_center"]]).all().all() or w.scale.le(0).any():
        raise ValueError(f"{key}: invalid archived projection formula")
    sign, cos = pc_anchor_direction(w.weight, S["anchor"])
    x = train[w.index].apply(pd.to_numeric, errors="coerce").replace([np.inf,-np.inf], np.nan)
    score = ((x - w["mean"])/w.scale - w.pca_center).dot(w.weight)
    outcome = t + "_mrs"
    observed = S["model"].valid_mrs(train[outcome]).notna()
    if (score.notna() & observed).sum() != int(d["n_pca"]):
        raise ValueError(f"{key}: training PCA roster differs from archived run")
    row.update(anchor_cosine=cos, orientation_sign=sign)
    try:
        out = fit_score_effect(train, outcome, S["cov"], score * (sign or 1), S["model"])
    except (ValueError, RuntimeError, np.linalg.LinAlgError, ArithmeticError) as exc:
        return dict(row, status="fit_failed", reason=str(exc))
    if out["n_model"] != row["n_train_model_archive"]:
        raise ValueError(f"{key}: rebuilt paired model sample differs from archived n_train_model")
    if sign == 0:
        for col in ("or_per_model_sd","beta_per_model_sd","beta_per_input_unit","or_per_input_unit",
                    "or_per_input_unit_wald_low","or_per_input_unit_wald_high"):
            out[col] = np.nan
    row.update(out, status="ok" if sign else "aic_only_undefined_orientation")
    return row


def run_archived_fold_effects(frames, archive, covariates, anchor_features, jobs=30):
    """Return one row per archived fold and descriptive percentiles per timepoint."""
    archive = Path(archive)
    meta = json.loads((archive/"run_manifest.json").read_text(encoding="utf-8"))["settings"]
    if list(covariates) != list(meta["covariates"]) or jobs < 1:
        raise ValueError(f"Baseline covariates or jobs invalid for {archive}")
    split = pd.read_csv(archive/"fold_assignments.csv", dtype={"id":str}).pivot(
        index="id", columns="repeat", values="fold")
    keycols = ["timepoint","repeat","fold"]
    diag = pd.read_csv(archive/"fold_diagnostics.csv", keep_default_na=False)
    keys = set((t,r,k) for t in frames for r in range(1,meta["repeats"]+1) for k in range(1,meta["folds"]+1))
    if (set(diag[keycols].itertuples(index=False,name=None)) != keys or diag.duplicated(keycols).any()
            or diag.status.isin(["ok","fallback","failed"]).all() == False
            or split.isna().any().any()):
        raise ValueError(f"Missing, unexpected or duplicate archived folds in {archive}")
    pca = pd.read_csv(archive/"fold_pca.csv")
    weights = {k:g.set_index("feature") for k,g in pca.groupby(keycols)}
    args = (frames, split, weights, covariates, anchor_features)
    records = diag.to_dict("records")
    if jobs == 1:
        _effect_initialize(*args)
        result = list(map(_effect_job, records))
    else:
        with ProcessPoolExecutor(max_workers=min(jobs,len(records)), initializer=_effect_initialize,
                                 initargs=args) as pool:
            result = list(pool.map(_effect_job, records))
    detail = pd.DataFrame(result)
    # A documented fallback made identical baseline and extended predictions.
    # Preserve the PC1-specific delta as missing on that fold.
    detail["pipeline_delta_aic"] = detail["delta_aic"].mask(detail.status.eq("fallback_no_pc1"), 0.0)
    summary = []
    for tag,g in detail.groupby("timepoint", sort=False):
        summary_row = dict(timepoint=tag, n_folds=len(g),
                           n_fallback=int(g.status.eq("fallback_no_pc1").sum()),
                           n_archive_failed=int(g.status.eq("archive_failed").sum()),
                           n_fit_failed=int(g.status.eq("fit_failed").sum()),
                           n_unoriented=int(g.status.eq("aic_only_undefined_orientation").sum()))
        for value in ("or_per_model_sd","delta_aic"):
            v = g[value].dropna()
            summary_row[f"{value}_n"] = len(v)
            for p,label in ((.025,"p025"),(.5,"median"),(.975,"p975")):
                summary_row[f"{value}_{label}"] = v.quantile(p) if len(v) else np.nan
        summary.append(summary_row)
    return detail, pd.DataFrame(summary)

# Fixed nine-map discovery-cohort score. These weights never enter the CV fits.
FREEZE_NINE_FEATURES = (
    "5ht1a_way_hc36_savli", "5ht1b_p943_hc65_gallezot", "5ht2a_cimbi_hc29_beliveau",
    "5ht4_sb20_hc59_beliveau", "5ht6_gsk_hc30_radhakrishnan", "5htt_dasb_hc100_beliveau",
    "a4b2_flubatine_hc30_hillmer", "gabaa-bz_flumazenil_hc16_norgaard", "mglur5_abp_hc22_rosaneto",
)

def _freeze_matrices(frames, features, mode, tags):
    """Coalesce identical, static measurements. Contradictory finite values invalidate pooling."""
    import numpy as np
    import pandas as pd

    visits = {}
    for tag in tags:
        frame = frames[tag]
        if not frame.index.is_unique or frame.index.hasnans:
            raise ValueError(f"{mode}/{tag}: missing or duplicated discovery patient ID")
        missing = set(features).difference(frame.columns)
        if missing:
            raise ValueError(f"{mode}/{tag}: missing feature columns: {sorted(missing)}")
        values = frame[features].apply(pd.to_numeric, errors="raise").astype(float)
        if np.isinf(values.to_numpy()).any():
            raise ValueError(f"{mode}/{tag}: infinite Fisher Z in frozen features")
        visits[tag] = values

    stacked = pd.concat(list(visits.values()))
    grouped = stacked.groupby(level=0, sort=False)
    minima, maxima = grouped.min(), grouped.max()
    conflicts = ~np.isclose(minima, maxima, rtol=1e-7, atol=1e-9, equal_nan=True)
    if conflicts.any():
        i, j = np.argwhere(conflicts)[0]
        raise ValueError(f"{mode}: {int(conflicts.sum())} patient-feature conflicts across follow-ups; "
                         f"first id={minima.index[i]}, feature={features[j]}, "
                         f"range=({minima.iat[i,j]}, {maxima.iat[i,j]})")
    # first() takes the first nonmissing instance per feature, one row per patient.
    return visits, grouped.first()


def freeze_nine(frames_by_mode, feature_names, upstream, out, *, allow_single_mode=False):
    """Create one fixed nine-map formula per representation for all follow-ups."""
    from pathlib import Path
    import numpy as np
    import pandas as pd

    tags = ("m3", "m6", "m12")
    features = list(feature_names)
    if len(features) != 9 or len(set(features)) != 9:
        raise ValueError(f"Expected nine distinct frozen feature names: {features}")
    modes = set(frames_by_mode)
    if modes != {"ABS", "SIGNED"} and not (allow_single_mode and len(modes) == 1):
        raise ValueError("Expected paired ABS/SIGNED discovery frames or a single explicitly allowed mode")
    mats = {mode: _freeze_matrices(frames, features, mode, tags)
            for mode, frames in frames_by_mode.items()}

    formulae, statuses, audit, score_tables = [], [], [], []
    selection = {}
    group = "pooled"
    raw = {mode: pooled for mode, (_, pooled) in mats.items()}
    rosters = iter(matrix.index for matrix in raw.values())
    roster = next(rosters)
    for ids in rosters:
        roster = roster.union(ids, sort=False)
    # Stable order when the caller presents the same patients in a different order.
    roster = roster.sort_values()
    matrices = {mode: matrix.reindex(roster) for mode, matrix in raw.items()}
    complete = {mode: matrix.notna().all(axis=1) for mode, matrix in matrices.items()}
    common = int((complete["ABS"] & complete["SIGNED"]).sum()) if len(modes) == 2 else None
    for mode, matrix in matrices.items():
        valid = complete[mode]
        clean = matrix.loc[valid]
        context = f"{mode}/{group}"
        if len(clean) < 2:
            raise ValueError(f"{context}: only {len(clean)} patients complete for the nine-map PCA")
        constant = clean.columns[clean.nunique(dropna=True) < 2].tolist()
        if constant:
            raise ValueError(f"{context}: constant discovery features: {constant}")

        fit = upstream["05"].run_pca(clean)
        center = np.asarray(fit["x_scaled"], dtype=float).mean(axis=0)
        mean = np.asarray(fit["scaler_mean"], dtype=float)
        scale = np.asarray(fit["scaler_scale"], dtype=float)
        weight = np.asarray(fit["components"][0], dtype=float)
        if not np.isfinite(np.r_[mean, scale, center, weight]).all() or (scale <= 0).any():
            raise ValueError(f"{context}: invalid PCA coefficients or scaling")
        # Positive direction = positive inner product with an equal-positive unit vector.
        anchor_cosine = float(np.sum(weight) / np.sqrt(len(weight)))
        if abs(anchor_cosine) <= 1e-8:
            raise ValueError(f"{context}: ambiguous nine-map direction, |anchor cosine| <= 1e-8")
        sign = 1 if anchor_cosine > 0 else -1
        weight = weight * sign
        pc = pd.Series(np.nan, index=roster, dtype=float, name="pc1")
        pc.loc[valid] = (np.asarray(fit["scores"], dtype=float)[:, 0] * sign)
        pc_mean, pc_sd = float(pc.mean()), float(pc.std(ddof=1))
        if not np.isfinite(pc_sd) or pc_sd <= 0:
            raise ValueError(f"{context}: invalid score SD")
        raw_weight = weight / scale
        intercept = float(-(weight * (mean / scale + center)).sum())
        unit_weight, unit_intercept = raw_weight / pc_sd, (intercept - pc_mean) / pc_sd
        unit_scores = (pc - pc_mean) / pc_sd
        if not (np.allclose(clean @ raw_weight + intercept, pc.loc[valid], atol=1e-9, rtol=1e-8)
                and np.allclose(clean @ unit_weight + unit_intercept, unit_scores.loc[valid],
                                atol=1e-9, rtol=1e-8)):
            raise ValueError(f"{context}: frozen formula failed patient-level score reconstruction")

        formula_id = f"{mode}_{group}_fixed9"
        summary = dict(formula_id=formula_id, mode=mode, formula_scope=group,
                       n_roster=len(roster), n_matched_mode=len(raw[mode]), n_pca=len(clean),
                       n_absent_mode_id=len(roster)-len(raw[mode]), n_missing_any9=len(roster)-len(clean),
                       n_complete_both_modes=common, explained_ratio=float(fit["explained_ratio"][0]),
                       raw_pc1_mean=pc_mean, raw_pc1_sd_ddof1=pc_sd, orientation_multiplier=sign,
                       oriented_cosine_equal_positive9=abs(anchor_cosine))
        statuses.append(summary)
        for column, name in enumerate(features):
            formulae.append(dict(formula_id=formula_id, mode=mode, formula_scope=group,
                                feature_order=column+1, feature=name, fisher_z_mean=mean[column],
                                fisher_z_scale_ddof0=scale[column], pca_center_z=center[column],
                                oriented_pc1_weight=weight[column], raw_fisher_z_weight=raw_weight[column],
                                raw_pc1_intercept=intercept, raw_pc1_mean=pc_mean, raw_pc1_sd_ddof1=pc_sd,
                                unit_pc1_fisher_z_weight=unit_weight[column], unit_pc1_intercept=unit_intercept))
        score_tables.append(pd.DataFrame(dict(id=roster, formula_id=formula_id, mode=mode, formula_scope=group,
                                              complete_nine=valid.to_numpy(), pc1=pc.to_numpy(),
                                              pc1_in_frozen_sd=unit_scores.to_numpy())))
        for tag in tags:
            ids = mats[mode][0][tag].index
            selection[mode, tag] = unit_scores.reindex(ids).rename("pc1")
            audit.append(dict(mode=mode, timepoint=tag, formula_id=formula_id, n_mode_roster=len(ids),
                              n_complete_this_table=int(mats[mode][0][tag].notna().all(axis=1).sum()),
                              n_with_frozen_score=int(selection[mode, tag].notna().sum())))


    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    status_frame = pd.DataFrame(statuses)
    for name, frame in (("frozen9_formula", pd.DataFrame(formulae)), ("frozen9_status", status_frame),
                        ("frozen9_scores", pd.concat(score_tables, ignore_index=True)),
                        ("frozen9_dataset", pd.DataFrame(audit))):
        frame.to_csv(out / (name + ".csv"), index=False, encoding="utf-8-sig")
    return selection, status_frame


def effect_display(rows):
    def interval(row, key, places):
        values = [row[key + suffix] for suffix in ("_median", "_p025", "_p975")]
        if not all(pd.notna(v) for v in values):
            return "NA"
        m, lo, hi = [format(v, f".{places}f") for v in values]
        return f"{m} [{lo}, {hi}]"
    report = []
    for _, row in rows.iterrows():
        report.append(dict(timepoint=row.timepoint, mean_SDC="yes" if row.base_terms == 12 else "no",
                           mode=row["mode"], OR_folds=f"{row.or_per_model_sd_n}/{row.n_folds}",
                           OR_median_P025_P975=interval(row, "or_per_model_sd", 3),
                           AIC_folds=f"{row.delta_aic_n}/{row.n_folds}",
                           deltaAIC_median_P025_P975=interval(row, "delta_aic", 2)))
    return pd.DataFrame(report)


def main():
    import argparse
    from datetime import datetime
    source = importlib.import_module("10_cv_signed_fdc")
    parser = argparse.ArgumentParser(description=__doc__)
    add_archive_args(parser)
    parser.add_argument("--jobs", type=int, default=30)
    parser.add_argument("--output-root", type=Path, default=source.cvdir / "results_or_freeze9")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    branches, assignments, features, upstream = load_archives(args)
    if not set(FREEZE_NINE_FEATURES) <= set(features):
        raise ValueError("The declared fixed nine maps do not match discovery features")
    out = args.output_root / ("effects9_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True, exist_ok=False)
    save = source.core.write_csv
    print("Results directory:", out.resolve(), flush=True)
    manifest = dict(status="started", signed_archive=str(args.run_dir.resolve()),
                    archive_dirs={f"{m}_{n}":str(b["directory"]) for (m,n),b in branches.items()},
                    covariates={str(n):branches["ABS",n]["covariates"] for n in (11,12)},
                    formula_features=list(FREEZE_NINE_FEATURES), formula_cohort="union of original discovery visit rosters, unique patient IDs",
                    n_assigned=assignments.id.nunique(), fold_rule="archived train-only Bonferroni selection and PCA",
                    orientation="positive dot product with equal-positive reference on nine standardized features",
                    delta_aic="AIC(baseline + PC1) minus AIC(baseline), identical training rows", 
                    fold_interval="median, empirical percentiles 2.5 and 97.5 of estimable training-fold results",
                    fold_OR_unit="one model-sample SD per training fold",
                    frozen_OR_unit="one SD in the unique-patient complete-nine discovery PCA sample of each representation",
                    source_script_sha256=source.core.sha256(Path(__file__)))
    source.core.write_json(out / "analysis_manifest.json", manifest)
    # Complete each requested analysis even when the other analysis reports a data issue.
    issues = []
    try:
        feature_frames = {m:branches[m,11]["frames"] for m in ("ABS","SIGNED")}
        score_by_tag, freeze_stats = freeze_nine(feature_frames, FREEZE_NINE_FEATURES, upstream, out)
        all_models = []
        for n in (11,12):
            model = (source.sdc.get_upstream() if n==12 else upstream)["06"]
            for mode in ("ABS","SIGNED"):
                b=branches[mode,n]
                for t in source.core.TAGS:
                    row=dict(mode=mode, base_terms=n, extended_terms=n+1, timepoint=t, formula_id=f"{mode}_pooled_fixed9")
                    try:
                        effect=fit_score_effect(b["frames"][t], t+"_mrs", b["covariates"], score_by_tag[mode,t], model)
                        row.update(effect, status="ok")
                        if not np.isfinite([effect[k] for k in ("or_per_input_unit","or_per_input_unit_wald_low","or_per_input_unit_wald_high")]).all():
                            issues.append(f"Missing full-sample OR/interval: {mode}/{n}/{t}")
                    except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as exc:
                        row.update(status="failed", reason=str(exc))
                        issues.append(f"Full model {mode}/{n}/{t}: {exc}")
                    all_models.append(row)
        whole = pd.DataFrame(all_models)
        save(out/"discovery_frozen9_models.csv", whole)
        print("\nFull discovery (OR per one frozen discovery SD, within-model 95% Wald CI):")
        print(whole.reindex(columns=["timepoint","mode","base_terms","n_model","or_per_input_unit","or_per_input_unit_wald_low","or_per_input_unit_wald_high","delta_aic","status"]).to_string(index=False))
    except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as exc:
        issues.append(f"Nine-map freeze: {exc}")
        print(issues[-1], flush=True)
    summaries, details = [], []
    for n in (11,12):
        for mode in ("ABS","SIGNED"):
            b=branches[mode,n]
            print(f"Processing archived training folds: {mode}, {n} baseline terms",flush=True)
            detail, summary = run_archived_fold_effects(b["frames"], b["directory"], b["covariates"],
                                                        list(FREEZE_NINE_FEATURES), jobs=args.jobs)
            detail=detail.assign(mode=mode,base_terms=n,extended_terms=n+1)
            summary=summary.assign(mode=mode,base_terms=n,extended_terms=n+1)
            details.append(detail)
            summaries.append(summary)
            # Preserve completed branches if a later branch stops.
            save(out/"fold_effects.csv",pd.concat(details,ignore_index=True))
            agg=pd.concat(summaries,ignore_index=True)
            save(out/"fold_intervals.csv",agg)
            if summary.n_fit_failed.sum() or summary.n_archive_failed.sum() or (summary.or_per_model_sd_n==0).any():
                issues.append(f"Review nonestimable folds in {mode}/{n}")
    display=effect_display(agg)
    save(out/"fold_display.csv",display)
    print("\nTraining-fold medians [P2.5, P97.5], descriptive intervals:")
    print(display.to_string(index=False))
    manifest.update(status="finished_with_diagnostics" if issues else "completed",issues=issues)
    source.core.write_json(out/"analysis_manifest.json",manifest)
    for issue in issues: print("CHECK:",issue)
    print("Results:",out.resolve(), flush=True)
    return 2 if issues else 0


if __name__ == "__main__":
    sys.exit(main())
