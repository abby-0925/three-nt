#!/usr/bin/env python3
"""Compare nested ordinal mRS models with S156 PCA scores.

Inputs are the outputs of:
1. run_fdc_clinical_tableone.py
2. run_fdnt_univariate_mrs_regression.py
3. run_fdnt_pca_from_ordinal_bonferroni.py

Main analysis: model 4 adds PC1.
Sensitivity analysis: model 4 adds PC1 + PC2.

All nested models within one timepoint/analysis are fit on the same complete
cases defined by the full model. This keeps AIC and likelihood-ratio tests
comparable.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2
from statsmodels.miscmodels.ordinal_model import OrderedModel


tableone_root = "tableone_outputs"
pca_root = "fdnt_pca_outputs"
clinical_csv1 = "merged_clinical_lesion.csv"
clinical_csv2 = "phenotype.csv"
cst_load_csv = "cst_load.csv"

fdnt_id_col = "id"
clinical_id_col = "id"
cst_id_col = "id"
cst_load_col = "cst_load(%)"
mean_fdc_col = "mean_fdc"

template = "s156"
timepoint_configs = [
    {"tag": "m3", "mrs_col": "m3_mrs"},
    {"tag": "m6", "mrs_col": "m6_mrs"},
    {"tag": "m12", "mrs_col": "m12_mrs"},
]

clinical_candidate_covariates = [
    "gender",
    "age",
    "a_nihss",
    "h_mrs",
    "h_stroke",
    "log_volume",
    "d_hypt",
    "d_diab",
    "d_lipid",
]

known_continuous_covariates = {
    "age",
    "a_nihss",
    "log_volume",
    cst_load_col,
    mean_fdc_col,
    "pc1",
    "pc2",
}

known_categorical_covariates = {
    "gender",
    "h_mrs",
    "h_stroke",
    "d_hypt",
    "d_diab",
    "d_lipid",
}

tableone_p_threshold = 0.05


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tableone-root", default=tableone_root, help="Root containing tableone_outputs/s156/.")
    parser.add_argument("--pca-root", default=pca_root, help="Root containing fdnt_pca_outputs/s156/{m3,m6,m12}/.")
    parser.add_argument("--clinical-csv1", default=clinical_csv1, help="Primary clinical CSV.")
    parser.add_argument(
        "--clinical-csv2",
        default=clinical_csv2,
        help="Secondary clinical CSV. Only columns absent from clinical_csv1 are appended.",
    )
    parser.add_argument("--cst-load-csv", default=cst_load_csv, help="Input CST load CSV.")
    parser.add_argument("--fdnt-id-col", default=fdnt_id_col, help="ID column in filtered FDNT and PCA score CSV files.")
    parser.add_argument("--clinical-id-col", default=clinical_id_col, help="ID column in clinical CSV files.")
    parser.add_argument("--cst-id-col", default=cst_id_col, help="ID column in CST load CSV.")
    parser.add_argument("--cst-load-col", default=cst_load_col, help="CST load column name.")
    parser.add_argument("--mean-fdc-col", default=mean_fdc_col, help="Mean FDC column name in filtered FDNT files.")
    parser.add_argument("--tableone-p-threshold", type=float, default=tableone_p_threshold)
    parser.add_argument("--min-n", type=int, default=20, help="Minimum complete-case N before fitting a model.")
    parser.add_argument("--out-dir", default="s156_pca_ordinal_mrs_model_outputs", help="Output directory.")
    return parser.parse_args()


def lowercase_columns(df: pd.DataFrame, label: str) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(col).strip().lower() for col in df.columns]
    duplicated = df.columns[df.columns.duplicated()].tolist()
    if duplicated:
        raise ValueError(f"{label} has duplicate columns after lowercasing: {', '.join(duplicated)}")
    return df


def read_csv_lower(path: Path, label: str) -> pd.DataFrame:
    return lowercase_columns(pd.read_csv(path), label)


def normalize_id(series: pd.Series) -> pd.Series:
    raw = series.astype("string").str.strip()
    numeric = pd.to_numeric(raw, errors="coerce")
    bad_mask = raw.notna() & numeric.isna()
    if bad_mask.any():
        examples = raw[bad_mask].drop_duplicates().head(5).tolist()
        raise ValueError(f"ID column contains non-numeric values: {examples}")

    whole_number_mask = numeric.notna() & ((numeric % 1) != 0)
    if whole_number_mask.any():
        examples = raw[whole_number_mask].drop_duplicates().head(5).tolist()
        raise ValueError(f"ID column contains non-integer numeric values: {examples}")

    return numeric.astype("Int64").astype("string")


def require_columns(df: pd.DataFrame, columns: list[str], label: str) -> None:
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise ValueError(f"{label} is missing columns: {', '.join(missing)}")


def unique_keep_order(items: list[str]) -> list[str]:
    output: list[str] = []
    for item in items:
        if item and item not in output:
            output.append(item)
    return output


def merge_clinical_tables(clinical1: pd.DataFrame, clinical2: pd.DataFrame, id_col: str) -> pd.DataFrame:
    require_columns(clinical1, [id_col], "clinical CSV 1")
    require_columns(clinical2, [id_col], "clinical CSV 2")

    clinical1 = clinical1.copy()
    clinical2 = clinical2.copy()
    clinical1_cols = set(clinical1.columns)
    clinical2_extra_cols = [col for col in clinical2.columns if col != id_col and col not in clinical1_cols]

    clinical1["_merge_id"] = normalize_id(clinical1[id_col])
    clinical2["_merge_id"] = normalize_id(clinical2[id_col])
    clinical2_extra = clinical2[["_merge_id"] + clinical2_extra_cols]
    return clinical1.merge(clinical2_extra, on="_merge_id", how="left")


def merge_cst_load(
    clinical: pd.DataFrame,
    cst: pd.DataFrame,
    cst_id: str,
    load_col: str,
) -> tuple[pd.DataFrame, str]:
    require_columns(cst, [cst_id, load_col], "CST load CSV")
    cst = cst.copy()
    cst["_merge_id"] = normalize_id(cst[cst_id])
    output_col = f"cst_{load_col}" if load_col in clinical.columns else load_col
    cst_part = cst[["_merge_id", load_col]].rename(columns={load_col: output_col})
    merged = clinical.merge(cst_part, on="_merge_id", how="left")
    return merged, output_col


def prepare_clinical(args: argparse.Namespace) -> tuple[pd.DataFrame, str]:
    clinical1 = read_csv_lower(Path(args.clinical_csv1).expanduser(), "clinical CSV 1")
    clinical2 = read_csv_lower(Path(args.clinical_csv2).expanduser(), "clinical CSV 2")
    cst = read_csv_lower(Path(args.cst_load_csv).expanduser(), "CST load CSV")
    clinical = merge_clinical_tables(clinical1, clinical2, args.clinical_id_col)
    clinical, cst_model_col = merge_cst_load(clinical, cst, args.cst_id_col, args.cst_load_col)
    if "log_volume" not in clinical.columns:
        require_columns(clinical, ["volume"], "clinical data")
        clinical["log_volume"] = np.log1p(pd.to_numeric(clinical["volume"], errors="coerce"))
    required = [cfg["mrs_col"] for cfg in timepoint_configs]
    require_columns(clinical, required, "clinical data")
    return clinical, cst_model_col


def find_tableone_file(root: Path, tag: str) -> Path:
    template_dir = root / template
    matches = sorted(template_dir.glob(f"tableone_{template}_{tag}_*.csv"))
    if not matches:
        matches = sorted(template_dir.glob(f"*tableone*{template}*{tag}*.csv"))
    if not matches:
        raise FileNotFoundError(f"No TableOne file matched {template_dir}/tableone_{template}_{tag}_*.csv")
    if len(matches) > 1:
        raise ValueError(f"Multiple TableOne files matched {template_dir}/tableone_{template}_{tag}_*.csv: {matches}")
    return matches[0]


def find_filtered_fdnt_file(root: Path, tag: str) -> Path:
    template_dir = root / template
    matches = sorted(template_dir.glob(f"*_{template}_{tag}.csv"))
    matches = [path for path in matches if not path.name.startswith("tableone_")]
    if not matches:
        raise FileNotFoundError(f"No filtered FDNT file matched {template_dir}/*_{template}_{tag}.csv")
    if len(matches) > 1:
        raise ValueError(f"Multiple filtered FDNT files matched {template_dir}/*_{template}_{tag}.csv: {matches}")
    return matches[0]


def find_pca_scores_file(root: Path, tag: str) -> Path:
    candidates = [
        root / template / tag / f"pca_scores_{template}_{tag}.csv",
        root / template / f"pca_scores_{template}_{tag}.csv",
        root / f"pca_scores_{template}_{tag}.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    matches = sorted(root.glob(f"**/pca_scores_{template}_{tag}.csv"))
    if not matches:
        raise FileNotFoundError(
            f"No PCA score file found for {template} {tag}. Tried: "
            + "; ".join(str(path) for path in candidates)
        )
    if len(matches) > 1:
        raise ValueError(f"Multiple PCA score files found for {template} {tag}: {matches}")
    return matches[0]


def find_pca_explained_file(root: Path, tag: str) -> Path | None:
    candidates = [
        root / template / tag / f"pca_explained_variance_{template}_{tag}.csv",
        root / template / f"pca_explained_variance_{template}_{tag}.csv",
        root / f"pca_explained_variance_{template}_{tag}.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    matches = sorted(root.glob(f"**/pca_explained_variance_{template}_{tag}.csv"))
    return matches[0] if len(matches) == 1 else None


def parse_p_value(value: object) -> float | None:
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none"}:
        return None
    less_than_match = re.search(r"<\s*([0-9]*\.?[0-9]+(?:[eE][-+]?\d+)?)", text.replace(",", ""))
    if less_than_match:
        return float(less_than_match.group(1))
    match = re.search(r"([0-9]*\.?[0-9]+(?:[eE][-+]?\d+)?)", text.replace(",", ""))
    if not match:
        return None
    return float(match.group(1))


def normalize_tableone_label(label: object) -> str:
    text = str(label).strip().lower()
    text = text.strip('"').strip("'")
    text = re.sub(r"\s+", " ", text)
    text = text.split(",", 1)[0].strip()
    return text.replace(" ", "_")


def tableone_significant_clinical_covariates(
    tableone_path: Path,
    available_cols: set[str],
    alpha: float,
) -> tuple[list[str], pd.DataFrame]:
    raw = pd.read_csv(tableone_path, header=None, dtype=str, keep_default_na=False)
    p_col = None
    header_row = None
    for row_idx in range(len(raw)):
        for col_idx in range(raw.shape[1]):
            cell = str(raw.iat[row_idx, col_idx]).strip().lower()
            if cell in {"p-value", "p value", "pvalue", "p"}:
                p_col = col_idx
                header_row = row_idx
                break
        if p_col is not None:
            break
    if p_col is None or header_row is None:
        raise ValueError(f"Could not find a P-Value column in {tableone_path}")

    rows: list[dict[str, object]] = []
    selected: list[str] = []
    candidates = set(clinical_candidate_covariates)
    for row_idx in range(header_row + 1, len(raw)):
        p_value = parse_p_value(raw.iat[row_idx, p_col])
        if p_value is None:
            continue
        row = raw.iloc[row_idx, :p_col]
        matched = ""
        for cell in row:
            candidate = normalize_tableone_label(cell)
            if candidate in candidates:
                matched = candidate
                break
        if not matched:
            continue
        rows.append(
            {
                "tableone_file": str(tableone_path),
                "covariate": matched,
                "p_value": p_value,
                "available": matched in available_cols,
                "selected": bool(p_value < alpha and matched in available_cols),
            }
        )
        if p_value < alpha and matched in available_cols and matched not in selected:
            selected.append(matched)
    return selected, pd.DataFrame(rows)


def read_pca_explained(path: Path | None) -> dict[str, float]:
    if path is None:
        return {}
    explained = read_csv_lower(path, f"PCA explained variance {path}")
    if not {"pc", "explained_variance_ratio"}.issubset(explained.columns):
        return {}
    ratios = {
        str(row["pc"]).lower(): float(row["explained_variance_ratio"])
        for _, row in explained.iterrows()
        if pd.notna(row.get("explained_variance_ratio"))
    }
    return {
        "pc1_explained_variance": ratios.get("pc1", np.nan),
        "pc2_explained_variance": ratios.get("pc2", np.nan),
    }


def zscore(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    std = values.std(skipna=True, ddof=1)
    if not np.isfinite(std) or std == 0:
        return pd.Series(np.nan, index=series.index, dtype="float64")
    return (values - values.mean(skipna=True)) / std


def split_terms(data: pd.DataFrame, terms: list[str]) -> tuple[list[str], list[str]]:
    continuous: list[str] = []
    categorical: list[str] = []
    for col in terms:
        if col in known_continuous_covariates:
            continuous.append(col)
        elif col in known_categorical_covariates:
            categorical.append(col)
        else:
            numeric = pd.to_numeric(data[col], errors="coerce")
            if numeric.nunique(dropna=True) > 5:
                continuous.append(col)
            else:
                categorical.append(col)
    return continuous, categorical


def valid_mrs(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    return values.where((values >= 0) & (values <= 6) & ((values % 1) == 0))


def prepare_common_sample(
    data: pd.DataFrame,
    outcome_col: str,
    full_model_terms: list[str],
    min_n: int,
) -> pd.DataFrame:
    required = unique_keep_order([outcome_col] + full_model_terms)
    require_columns(data, required, "analysis data")
    work = data[["_merge_id"] + required].copy()
    work[outcome_col] = valid_mrs(work[outcome_col])
    for col in full_model_terms:
        if col in known_categorical_covariates:
            continue
        work[col] = pd.to_numeric(work[col], errors="coerce")
    work = work.dropna(subset=required).copy()
    if len(work) < min_n:
        raise ValueError(f"too few complete cases for full model: n={len(work)}, min_n={min_n}")
    if work[outcome_col].nunique(dropna=True) < 2:
        raise ValueError("outcome has fewer than 2 observed mRS levels")
    return work


def build_design(data: pd.DataFrame, outcome_col: str, terms: list[str]) -> tuple[pd.Series, pd.DataFrame, list[str]]:
    y = data[outcome_col].astype(int)
    terms = unique_keep_order(terms)
    continuous_terms, categorical_terms = split_terms(data, terms)
    pieces: list[pd.DataFrame] = []
    dropped: list[str] = []

    if continuous_terms:
        x_num = pd.DataFrame(index=data.index)
        for col in continuous_terms:
            values = zscore(data[col])
            if values.notna().sum() == 0 or values.nunique(dropna=True) < 2:
                dropped.append(col)
                continue
            x_num[col] = values
        if not x_num.empty:
            pieces.append(x_num)

    if categorical_terms:
        cat_data = data[categorical_terms].copy()
        for col in categorical_terms:
            cat_data[col] = cat_data[col].astype("category")
        x_cat = pd.get_dummies(cat_data, drop_first=True, dtype=float)
        if not x_cat.empty:
            pieces.append(x_cat)

    if pieces:
        x = pd.concat(pieces, axis=1)
        variable = x.nunique(dropna=True) > 1
        dropped.extend([str(col) for col in x.columns[~variable]])
        x = x.loc[:, variable]
    else:
        x = pd.DataFrame(index=data.index)

    x = x.apply(pd.to_numeric, errors="coerce").astype(float)
    x = x.dropna(axis=0)
    y = y.loc[x.index]
    return y, x, dropped


def fit_ordered_logit(
    data: pd.DataFrame,
    outcome_col: str,
    terms: list[str],
    model_id: str,
    model_label: str,
) -> tuple[dict[str, object], pd.DataFrame]:
    y, x, dropped = build_design(data, outcome_col, terms)
    if len(y) < max(10, x.shape[1] + 3):
        raise ValueError(f"too few complete cases after design matrix: n={len(y)}, predictors={x.shape[1]}")
    if y.nunique(dropna=True) < 2:
        raise ValueError("outcome has fewer than 2 values")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = OrderedModel(y, x, distr="logit").fit(method="bfgs", disp=False, maxiter=500)

    warning_text = "; ".join(sorted({str(item.message) for item in caught}))
    params = fit.params
    conf = fit.conf_int()
    if not isinstance(conf, pd.DataFrame):
        conf = pd.DataFrame(conf, index=params.index)
    pvalues = fit.pvalues
    bse = fit.bse
    exog_names = list(x.columns)

    coef_rows: list[dict[str, object]] = []
    for name in exog_names:
        beta = float(params[name])
        ci_low = float(conf.loc[name, 0])
        ci_high = float(conf.loc[name, 1])
        coef_rows.append(
            {
                "model_id": model_id,
                "model_label": model_label,
                "term": name,
                "beta": beta,
                "se": float(bse[name]),
                "p": float(pvalues[name]),
                "ci_low": ci_low,
                "ci_high": ci_high,
                "odds_ratio": float(math.exp(beta)),
                "or_ci_low": float(math.exp(ci_low)),
                "or_ci_high": float(math.exp(ci_high)),
            }
        )

    k_params = int(len(params))
    llf = float(fit.llf)
    converged = bool(fit.mle_retvals.get("converged", False)) if hasattr(fit, "mle_retvals") else True
    model_row = {
        "model_id": model_id,
        "model_label": model_label,
        "n": int(len(y)),
        "n_mrs_levels": int(y.nunique()),
        "mrs_levels": ";".join(str(int(v)) for v in sorted(y.unique())),
        "raw_terms": ";".join(terms),
        "expanded_predictors": ";".join(exog_names),
        "dropped_predictors": ";".join(dropped),
        "n_predictors": int(x.shape[1]),
        "n_params_total": k_params,
        "log_likelihood": llf,
        "aic": float(-2 * llf + 2 * k_params),
        "bic": float(-2 * llf + math.log(len(y)) * k_params),
        "converged": converged,
        "fit_warnings": warning_text,
    }
    return model_row, pd.DataFrame(coef_rows)


def likelihood_ratio_row(
    reduced: dict[str, object],
    full: dict[str, object],
    comparison_label: str,
) -> dict[str, object]:
    lr_stat = 2 * (float(full["log_likelihood"]) - float(reduced["log_likelihood"]))
    df_diff = int(full["n_params_total"]) - int(reduced["n_params_total"])
    lr_for_p = max(lr_stat, 0.0)
    p_value = float(chi2.sf(lr_for_p, df_diff)) if df_diff > 0 else np.nan
    return {
        "comparison": comparison_label,
        "reduced_model": reduced["model_id"],
        "full_model": full["model_id"],
        "n": int(full["n"]),
        "lr_stat": float(lr_stat),
        "df_diff": df_diff,
        "p_value": p_value,
        "aic_reduced": float(reduced["aic"]),
        "aic_full": float(full["aic"]),
        "delta_aic_full_minus_reduced": float(full["aic"]) - float(reduced["aic"]),
    }


def fit_analysis_set(
    merged: pd.DataFrame,
    tag: str,
    outcome_col: str,
    clinical_terms: list[str],
    cst_model_col: str,
    pca_terms: list[str],
    analysis_type: str,
    min_n: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    model1_terms = unique_keep_order(clinical_terms)
    model2_terms = unique_keep_order(model1_terms + [cst_model_col])
    model3_terms = unique_keep_order(model2_terms + [mean_fdc_col])
    model4_terms = unique_keep_order(model3_terms + pca_terms)
    model_specs = [
        ("model1_clinical", "Model 1: significant clinical", model1_terms),
        ("model2_clinical_cst", "Model 2: significant clinical + CST load", model2_terms),
        ("model3_clinical_cst_meanfdc", "Model 3: significant clinical + CST load + mean-FDC", model3_terms),
        ("model4_clinical_cst_meanfdc_pca", "Model 4: Model 3 + PCA score(s)", model4_terms),
    ]

    common = prepare_common_sample(merged, outcome_col, model4_terms, min_n)
    model_rows: list[dict[str, object]] = []
    coef_tables: list[pd.DataFrame] = []
    fit_by_id: dict[str, dict[str, object]] = {}

    for model_id, model_label, terms in model_specs:
        row, coef = fit_ordered_logit(common, outcome_col, terms, model_id, model_label)
        row.update(
            {
                "template": template,
                "timepoint": tag,
                "outcome_col": outcome_col,
                "analysis_type": analysis_type,
                "pca_terms": ";".join(pca_terms),
            }
        )
        coef.insert(0, "template", template)
        coef.insert(1, "timepoint", tag)
        coef.insert(2, "outcome_col", outcome_col)
        coef.insert(3, "analysis_type", analysis_type)
        coef.insert(4, "pca_terms", ";".join(pca_terms))
        model_rows.append(row)
        coef_tables.append(coef)
        fit_by_id[model_id] = row

    lr_rows = [
        likelihood_ratio_row(fit_by_id["model1_clinical"], fit_by_id["model2_clinical_cst"], "model2_vs_model1"),
        likelihood_ratio_row(
            fit_by_id["model2_clinical_cst"],
            fit_by_id["model3_clinical_cst_meanfdc"],
            "model3_vs_model2",
        ),
        likelihood_ratio_row(
            fit_by_id["model3_clinical_cst_meanfdc"],
            fit_by_id["model4_clinical_cst_meanfdc_pca"],
            "model4_vs_model3",
        ),
    ]
    for row in lr_rows:
        row.update(
            {
                "template": template,
                "timepoint": tag,
                "outcome_col": outcome_col,
                "analysis_type": analysis_type,
                "pca_terms": ";".join(pca_terms),
            }
        )

    sample_cols = ["_merge_id", outcome_col] + model4_terms
    sample = common[sample_cols].copy()
    sample.insert(0, "template", template)
    sample.insert(1, "timepoint", tag)
    sample.insert(2, "analysis_type", analysis_type)

    return (
        pd.DataFrame(model_rows),
        pd.concat(coef_tables, ignore_index=True),
        pd.DataFrame(lr_rows),
        sample,
    )


def load_merged_timepoint_data(
    args: argparse.Namespace,
    clinical: pd.DataFrame,
    tag: str,
) -> tuple[pd.DataFrame, Path, Path, Path | None, dict[str, float]]:
    tableone_root_path = Path(args.tableone_root).expanduser()
    pca_root_path = Path(args.pca_root).expanduser()
    fdnt_path = find_filtered_fdnt_file(tableone_root_path, tag)
    pca_scores_path = find_pca_scores_file(pca_root_path, tag)
    explained_path = find_pca_explained_file(pca_root_path, tag)

    fdnt = read_csv_lower(fdnt_path, f"{template} {tag} filtered FDNT")
    pca_scores = read_csv_lower(pca_scores_path, f"{template} {tag} PCA scores")
    require_columns(fdnt, [args.fdnt_id_col, args.mean_fdc_col], f"{template} {tag} filtered FDNT")
    require_columns(pca_scores, [args.fdnt_id_col, "pc1"], f"{template} {tag} PCA scores")

    fdnt = fdnt[[args.fdnt_id_col, args.mean_fdc_col]].copy()
    fdnt["_merge_id"] = normalize_id(fdnt[args.fdnt_id_col])
    pca_scores = pca_scores.copy()
    pca_scores["_merge_id"] = normalize_id(pca_scores[args.fdnt_id_col])

    merged = pca_scores.merge(fdnt[["_merge_id", args.mean_fdc_col]], on="_merge_id", how="inner")
    merged = merged.merge(clinical, on="_merge_id", how="inner", suffixes=("", "_clinical"))
    explained = read_pca_explained(explained_path)
    return merged, fdnt_path, pca_scores_path, explained_path, explained


def add_delta_aic(model_df: pd.DataFrame) -> pd.DataFrame:
    out = model_df.copy()
    out["delta_aic_vs_model3"] = np.nan
    for (tag, analysis_type), group in out.groupby(["timepoint", "analysis_type"], dropna=False):
        ref = group.loc[group["model_id"] == "model3_clinical_cst_meanfdc", "aic"]
        if ref.empty:
            continue
        ref_value = float(ref.iloc[0])
        mask = (out["timepoint"] == tag) & (out["analysis_type"] == analysis_type)
        out.loc[mask, "delta_aic_vs_model3"] = out.loc[mask, "aic"] - ref_value
    return out


def aic_support_label(delta_aic: float) -> str:
    if not np.isfinite(delta_aic):
        return "missing"
    if delta_aic <= 2:
        return "similar_to_best"
    if delta_aic <= 6:
        return "weaker"
    if delta_aic <= 10:
        return "much_weaker"
    return "strongly_worse"


def rank_models_by_aic(model_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for (_tag, _analysis_type), group in model_df.groupby(["timepoint", "analysis_type"], dropna=False):
        group = group.copy().sort_values("aic", ascending=True)
        best_aic = float(group["aic"].min())
        best_model_id = str(group.iloc[0]["model_id"])
        group["aic_rank"] = np.arange(1, len(group) + 1)
        group["delta_aic_vs_best"] = group["aic"] - best_aic
        group["best_model_id"] = best_model_id
        group["is_best_model"] = group["model_id"].eq(best_model_id)
        group["aic_support_label"] = group["delta_aic_vs_best"].apply(aic_support_label)
        rows.append(group)

    if not rows:
        return pd.DataFrame()

    ranked = pd.concat(rows, ignore_index=True)
    keep_cols = [
        "template",
        "timepoint",
        "outcome",
        "analysis_type",
        "model_id",
        "model_label",
        "n",
        "n_predictors",
        "log_likelihood",
        "aic",
        "bic",
        "aic_rank",
        "delta_aic_vs_best",
        "delta_aic_vs_model3",
        "best_model_id",
        "is_best_model",
        "aic_support_label",
        "raw_terms",
    ]
    return ranked[[col for col in keep_cols if col in ranked.columns]]


def extract_pca_or(coef_df: pd.DataFrame, explained_lookup: dict[tuple[str, str], dict[str, float]]) -> pd.DataFrame:
    pca = coef_df[
        (coef_df["model_id"] == "model4_clinical_cst_meanfdc_pca")
        & (coef_df["term"].isin(["pc1", "pc2"]))
    ].copy()
    for col in ["pc1_explained_variance", "pc2_explained_variance"]:
        pca[col] = np.nan
    for idx, row in pca.iterrows():
        explained = explained_lookup.get((row["timepoint"], row["analysis_type"]), {})
        pca.at[idx, "pc1_explained_variance"] = explained.get("pc1_explained_variance", np.nan)
        pca.at[idx, "pc2_explained_variance"] = explained.get("pc2_explained_variance", np.nan)
    return pca


def plot_pca_or(pca_or: pd.DataFrame, out_path: Path, analysis_type: str) -> None:
    work = pca_or[pca_or["analysis_type"] == analysis_type].copy()
    if work.empty:
        return
    order = {"m3": 0, "m6": 1, "m12": 2}
    work["sort_key"] = work["timepoint"].map(order).fillna(99) + work["term"].map({"pc1": 0.0, "pc2": 0.25}).fillna(0)
    work = work.sort_values("sort_key", ascending=True)
    labels = [f"{row.timepoint.upper()} {row.term.upper()}" for row in work.itertuples()]
    y = np.arange(len(work))

    fig, ax = plt.subplots(figsize=(8.5, max(3.8, 0.55 * len(work) + 1.6)))
    colors = [red_blue_color(term) for term in work["term"]]
    ax.errorbar(
        work["odds_ratio"],
        y,
        xerr=[
            work["odds_ratio"] - work["or_ci_low"],
            work["or_ci_high"] - work["odds_ratio"],
        ],
        fmt="none",
        ecolor="#444444",
        elinewidth=1.2,
        capsize=3,
    )
    ax.scatter(work["odds_ratio"], y, s=64, c=colors, zorder=3)
    for idx, row in enumerate(work.itertuples()):
        ax.text(row.or_ci_high * 1.03, idx, f"p={row.p:.3g}", va="center", fontsize=9)
    ax.axvline(1, color="#333333", linewidth=0.9, linestyle="--")
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Odds ratio per 1 SD PCA score")
    ax.set_title(f"S156 ordinal mRS: model 4 PCA effect ({analysis_type})")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def red_blue_color(term: str) -> str:
    return "#b23b3b" if term == "pc1" else "#2f6f9f"


def plot_aic(model_df: pd.DataFrame, out_path: Path, analysis_type: str) -> None:
    work = model_df[model_df["analysis_type"] == analysis_type].copy()
    if work.empty:
        return
    timepoints = ["m3", "m6", "m12"]
    model_order = [
        ("model1_clinical", "M1"),
        ("model2_clinical_cst", "M2"),
        ("model3_clinical_cst_meanfdc", "M3"),
        ("model4_clinical_cst_meanfdc_pca", "M4"),
    ]
    x = np.arange(len(timepoints))
    width = 0.18
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    palette = ["#7C8790", "#4D8FB3", "#6BAA75", "#B23B3B"]
    for offset_idx, (model_id, label) in enumerate(model_order):
        values = []
        for tag in timepoints:
            item = work[(work["timepoint"] == tag) & (work["model_id"] == model_id)]["aic"]
            values.append(float(item.iloc[0]) if not item.empty else np.nan)
        ax.bar(x + (offset_idx - 1.5) * width, values, width=width, label=label, color=palette[offset_idx])
    ax.set_xticks(x)
    ax.set_xticklabels([tag.upper() for tag in timepoints])
    ax.set_ylabel("AIC (lower is better)")
    ax.set_title(f"S156 ordinal mRS nested model AIC ({analysis_type})")
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.10))
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_aic_ranking(ranking_df: pd.DataFrame, out_path: Path) -> None:
    if ranking_df.empty:
        return
    analyses = [a for a in ["main_pc1", "sensitivity_pc1_pc2"] if a in set(ranking_df["analysis_type"])]
    if not analyses:
        return

    timepoints = ["m3", "m6", "m12"]
    model_order = [
        ("model1_clinical", "M1"),
        ("model2_clinical_cst", "M2"),
        ("model3_clinical_cst_meanfdc", "M3"),
        ("model4_clinical_cst_meanfdc_pca", "M4"),
    ]
    palette = {
        "model1_clinical": "#7C8790",
        "model2_clinical_cst": "#4D8FB3",
        "model3_clinical_cst_meanfdc": "#6BAA75",
        "model4_clinical_cst_meanfdc_pca": "#B23B3B",
    }

    fig, axes = plt.subplots(1, len(analyses), figsize=(6.2 * len(analyses), 5.0), sharey=True)
    axes = np.atleast_1d(axes)
    width = 0.18
    x = np.arange(len(timepoints))
    finite_delta = ranking_df["delta_aic_vs_best"].replace([np.inf, -np.inf], np.nan).dropna()
    y_max = max(1.0, float(finite_delta.max()) if not finite_delta.empty else 1.0)

    for ax, analysis_type in zip(axes, analyses):
        work = ranking_df[ranking_df["analysis_type"] == analysis_type]
        for offset_idx, (model_id, label) in enumerate(model_order):
            values: list[float] = []
            ranks: list[str] = []
            for tag in timepoints:
                item = work[(work["timepoint"] == tag) & (work["model_id"] == model_id)]
                if item.empty:
                    values.append(np.nan)
                    ranks.append("")
                else:
                    row = item.iloc[0]
                    values.append(float(row["delta_aic_vs_best"]))
                    ranks.append(f"#{int(row['aic_rank'])}")
            xpos = x + (offset_idx - 1.5) * width
            bars = ax.bar(xpos, values, width=width, label=label, color=palette[model_id])
            for bar, value, rank in zip(bars, values, ranks):
                if np.isfinite(value):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        value + max(0.15, y_max * 0.015),
                        rank,
                        ha="center",
                        va="bottom",
                        fontsize=8,
                    )
        ax.axhline(0, color="#333333", linewidth=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels([tag.upper() for tag in timepoints])
        ax.set_title(analysis_type)
        ax.set_ylim(0, y_max * 1.16)
        ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12))

    axes[0].set_ylabel("Delta AIC vs best model (0 = best)")
    fig.suptitle("S156 ordinal mRS: model1-4 AIC ranking")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_lr_focus(lr_df: pd.DataFrame, out_path: Path) -> None:
    work = lr_df[lr_df["comparison"] == "model4_vs_model3"].copy()
    if work.empty:
        return
    timepoints = ["m3", "m6", "m12"]
    analyses = ["main_pc1", "sensitivity_pc1_pc2"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharex=True)
    width = 0.34
    x = np.arange(len(timepoints))
    colors = {"main_pc1": "#B23B3B", "sensitivity_pc1_pc2": "#2F6F9F"}

    for idx, analysis_type in enumerate(analyses):
        subset = work[work["analysis_type"] == analysis_type]
        lr_values = []
        daic_values = []
        labels = []
        for tag in timepoints:
            item = subset[subset["timepoint"] == tag]
            if item.empty:
                lr_values.append(np.nan)
                daic_values.append(np.nan)
                labels.append("")
            else:
                row = item.iloc[0]
                lr_values.append(float(row["lr_stat"]))
                daic_values.append(float(row["delta_aic_full_minus_reduced"]))
                labels.append(f"p={row['p_value']:.3g}")
        xpos = x + (idx - 0.5) * width
        axes[0].bar(xpos, lr_values, width=width, color=colors[analysis_type], label=analysis_type)
        axes[1].bar(xpos, daic_values, width=width, color=colors[analysis_type], label=analysis_type)
        for bar_x, value, label in zip(xpos, lr_values, labels):
            if np.isfinite(value):
                axes[0].text(bar_x, value, label, ha="center", va="bottom", fontsize=8)

    axes[0].set_ylabel("LR statistic: model 4 vs model 3")
    axes[0].set_title("Likelihood-ratio gain")
    axes[1].axhline(0, color="#333333", linewidth=0.9)
    axes[1].set_ylabel("Delta AIC: model 4 - model 3")
    axes[1].set_title("Negative Delta AIC favors model 4")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([tag.upper() for tag in timepoints])
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("S156 ordinal mRS: added value of PCA beyond clinical + CST + mean-FDC")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def save_outputs(
    out_dir: Path,
    model_df: pd.DataFrame,
    ranking_df: pd.DataFrame,
    coef_df: pd.DataFrame,
    lr_df: pd.DataFrame,
    pca_or: pd.DataFrame,
    selected_covariates: pd.DataFrame,
    sample_df: pd.DataFrame,
) -> None:
    csv_dir = out_dir / "csv"
    fig_dir = out_dir / "figures"
    csv_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    model_df.to_csv(csv_dir / "s156_ordinal_mrs_pca_model_fit.csv", index=False)
    ranking_df.to_csv(csv_dir / "s156_ordinal_mrs_pca_model_aic_ranking.csv", index=False)
    coef_df.to_csv(csv_dir / "s156_ordinal_mrs_pca_coefficients.csv", index=False)
    lr_df.to_csv(csv_dir / "s156_ordinal_mrs_pca_lr_tests.csv", index=False)
    pca_or.to_csv(csv_dir / "s156_ordinal_mrs_pca_model4_or.csv", index=False)
    selected_covariates.to_csv(csv_dir / "s156_selected_clinical_covariates.csv", index=False)
    sample_df.to_csv(csv_dir / "s156_analysis_samples.csv", index=False)

    plot_pca_or(pca_or, fig_dir / "s156_model4_pca_or_main_pc1.png", "main_pc1")
    plot_pca_or(pca_or, fig_dir / "s156_model4_pca_or_sensitivity_pc1_pc2.png", "sensitivity_pc1_pc2")
    plot_aic(model_df, fig_dir / "s156_aic_main_pc1.png", "main_pc1")
    plot_aic(model_df, fig_dir / "s156_aic_sensitivity_pc1_pc2.png", "sensitivity_pc1_pc2")
    plot_aic_ranking(ranking_df, fig_dir / "s156_model_aic_delta_ranking.png")
    plot_lr_focus(lr_df, fig_dir / "s156_lr_aic_model4_vs_model3.png")


def main() -> int:
    args = parse_args()
    args.fdnt_id_col = args.fdnt_id_col.lower()
    args.clinical_id_col = args.clinical_id_col.lower()
    args.cst_id_col = args.cst_id_col.lower()
    args.cst_load_col = args.cst_load_col.lower()
    args.mean_fdc_col = args.mean_fdc_col.lower()

    global mean_fdc_col
    mean_fdc_col = args.mean_fdc_col

    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        clinical, cst_model_col = prepare_clinical(args)
        model_tables: list[pd.DataFrame] = []
        coef_tables: list[pd.DataFrame] = []
        lr_tables: list[pd.DataFrame] = []
        sample_tables: list[pd.DataFrame] = []
        selected_rows: list[pd.DataFrame] = []
        explained_lookup: dict[tuple[str, str], dict[str, float]] = {}

        for cfg in timepoint_configs:
            tag = cfg["tag"]
            outcome_col = cfg["mrs_col"]
            merged, fdnt_path, pca_scores_path, explained_path, explained = load_merged_timepoint_data(args, clinical, tag)
            tableone_path = find_tableone_file(Path(args.tableone_root).expanduser(), tag)
            available_cols = set(merged.columns)
            clinical_terms, tableone_rows = tableone_significant_clinical_covariates(
                tableone_path,
                available_cols,
                args.tableone_p_threshold,
            )
            tableone_rows.insert(0, "template", template)
            tableone_rows.insert(1, "timepoint", tag)
            selected_rows.append(tableone_rows)

            if cst_model_col not in merged.columns:
                raise ValueError(f"{tag}: CST covariate {cst_model_col} is missing after merge.")
            if mean_fdc_col not in merged.columns:
                raise ValueError(f"{tag}: mean-FDC covariate {mean_fdc_col} is missing after merge.")

            analyses = [
                ("main_pc1", ["pc1"]),
            ]
            if "pc2" in merged.columns:
                analyses.append(("sensitivity_pc1_pc2", ["pc1", "pc2"]))
            else:
                print(f"WARNING: {template} {tag} has no pc2 column. Skip PC1+PC2 sensitivity analysis.")

            for analysis_type, pca_terms in analyses:
                explained_lookup[(tag, analysis_type)] = explained
                model_df, coef_df, lr_df, sample_df = fit_analysis_set(
                    merged,
                    tag,
                    outcome_col,
                    clinical_terms,
                    cst_model_col,
                    pca_terms,
                    analysis_type,
                    args.min_n,
                )
                for df in [model_df, coef_df, lr_df, sample_df]:
                    df["tableone_file"] = str(tableone_path)
                    df["fdnt_file"] = str(fdnt_path)
                    df["pca_scores_file"] = str(pca_scores_path)
                    df["pca_explained_file"] = str(explained_path) if explained_path else ""
                    df["significant_clinical_covariates"] = ";".join(clinical_terms)
                    df["cst_model_col"] = cst_model_col
                    df["mean_fdc_col"] = mean_fdc_col
                model_tables.append(model_df)
                coef_tables.append(coef_df)
                lr_tables.append(lr_df)
                sample_tables.append(sample_df)
                focus = lr_df[lr_df["comparison"] == "model4_vs_model3"].iloc[0]
                print(
                    f"{template} {tag} {analysis_type}: n={int(model_df['n'].iloc[0])}, "
                    f"clinical={';'.join(clinical_terms) if clinical_terms else 'none'}, "
                    f"model4_vs_model3 LR={focus['lr_stat']:.3f}, p={focus['p_value']:.3g}, "
                    f"deltaAIC={focus['delta_aic_full_minus_reduced']:.3f}"
                )

        model_df = add_delta_aic(pd.concat(model_tables, ignore_index=True))
        ranking_df = rank_models_by_aic(model_df)
        coef_df = pd.concat(coef_tables, ignore_index=True)
        lr_df = pd.concat(lr_tables, ignore_index=True)
        sample_df = pd.concat(sample_tables, ignore_index=True)
        selected_covariates = pd.concat(selected_rows, ignore_index=True) if selected_rows else pd.DataFrame()
        pca_or = extract_pca_or(coef_df, explained_lookup)

        save_outputs(out_dir, model_df, ranking_df, coef_df, lr_df, pca_or, selected_covariates, sample_df)
        best_models = ranking_df[ranking_df["aic_rank"] == 1][
            ["timepoint", "analysis_type", "model_id", "delta_aic_vs_model3"]
        ]
        if not best_models.empty:
            print("Best model by AIC:")
            print(best_models.to_string(index=False))

        manifest = {
            "template": template,
            "timepoints": [cfg["tag"] for cfg in timepoint_configs],
            "main_analysis": "model4 adds pc1",
            "sensitivity_analysis": "model4 adds pc1 and pc2",
            "model1": "significant clinical covariates from TableOne p < threshold",
            "model2": "model1 + cst_load(%)",
            "model3": "model2 + mean_fdc",
            "model4": "model3 + PCA score(s)",
            "ordinal_model": "statsmodels.miscmodels.ordinal_model.OrderedModel, logit link",
            "continuous_predictors": "z-scored; OR is per 1 SD increase",
            "same_sample_rule": "models 1-4 are fit on full-model complete cases for each timepoint/analysis",
            "primary_model_comparison": "model4 vs model3 by likelihood-ratio test and Delta AIC",
            "model1_to_model4_comparison": "AIC rank and Delta AIC vs best model are written to s156_ordinal_mrs_pca_model_aic_ranking.csv",
            "tableone_p_threshold": args.tableone_p_threshold,
            "out_dir": str(out_dir),
        }
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        print(f"Done. Tables: {out_dir / 'csv'}")
        print(f"Done. Figures: {out_dir / 'figures'}")
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
