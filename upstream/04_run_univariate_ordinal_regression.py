#!/usr/bin/env python3
"""Run covariate-adjusted univariate regressions for filtered FDNT features."""

from __future__ import annotations

import argparse
import math
import re
import sys
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.miscmodels.ordinal_model import OrderedModel


fdnt_root = "tableone_outputs"
clinical_csv1 = "merged_clinical_lesion.csv"
clinical_csv2 = "phenotype.csv"
cst_load_csv = "cst_load.csv"

fdnt_id_col = "id"
clinical_id_col = "id"
cst_id_col = "id"
cst_load_col = "cst_load(%)"
mean_fdc_col = "mean_fdc"

# Leave empty to analyze every numeric FDNT column except ID, _merge_id, and mean_fdc.
feature_cols: list[str] = [
    "5HT1a_way_hc36_savli",
    "5HT1b_p943_hc65_gallezot",
    "5HT2a_cimbi_hc29_beliveau",
    "5HT4_sb20_hc59_beliveau",
    "5HT6_gsk_hc30_radhakrishnan",
    "5HTT_dasb_hc100_beliveau",
    "D1_SCH23390_hc13_kaller",
    "D2_flb457_hc37_smith",
    "DAT_fpcit_hc174_dukart_spect",
    "GABAa-bz_flumazenil_hc16_norgaard",
    "mGluR5_abp_hc22_rosaneto",
    "VAChT_feobv_hc18_aghourian_sum",
    "A4B2_flubatine_hc30_hillmer"

]
tableone_p_threshold = 0.05

known_continuous_covariates = {
    "age",
    "a_nihss",
    "log_volume",
    cst_load_col,
    mean_fdc_col,
}

known_categorical_covariates = {
    "gender",
    "h_mrs",
    "h_stroke",
    "d_hypt",
    "d_diab",
    "d_lipid",
}

outcome_configs = [
    {"tag": "m3", "mrs_col": "m3_mrs"},
    {"tag": "m6", "mrs_col": "m6_mrs"},
    {"tag": "m12", "mrs_col": "m12_mrs"},
]

templates = ["s156", "s256", "s356"]

plot_alpha = 0.05
plot_top_n = 80  # Set to 0 to plot all features.


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fdnt-root", default=fdnt_root, help="Root containing tableone_outputs/{s156,s256,s356}/.")
    parser.add_argument("--clinical-csv1", default=clinical_csv1, help="Primary clinical CSV.")
    parser.add_argument(
        "--clinical-csv2",
        default=clinical_csv2,
        help="Secondary clinical CSV. Only columns absent from clinical_csv1 are appended.",
    )
    parser.add_argument("--cst-load-csv", default=cst_load_csv, help="Input CST load CSV.")
    parser.add_argument("--fdnt-id-col", default=fdnt_id_col, help="ID column in filtered FDNT CSV files.")
    parser.add_argument("--clinical-id-col", default=clinical_id_col, help="ID column in clinical CSV files.")
    parser.add_argument("--cst-id-col", default=cst_id_col, help="ID column in CST load CSV.")
    parser.add_argument("--out-dir", default="fdnt_regression_outputs", help="Output directory.")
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
    clinical = clinical1.merge(clinical2_extra, on="_merge_id", how="left")
    print(
        "clinical merge: "
        f"clinical_csv1_rows={len(clinical1)}, "
        f"clinical_csv2_rows={len(clinical2)}, "
        f"clinical_csv2_added_cols={len(clinical2_extra_cols)}, "
        f"merged_rows={len(clinical)}"
    )
    return clinical


def merge_cst_load(clinical: pd.DataFrame, cst: pd.DataFrame, cst_id: str, load_col: str) -> pd.DataFrame:
    require_columns(cst, [cst_id, load_col], "CST load CSV")
    cst = cst.copy()
    cst["_merge_id"] = normalize_id(cst[cst_id])
    output_col = f"cst_{load_col}" if load_col in clinical.columns else load_col
    cst_part = cst[["_merge_id", load_col]].rename(columns={load_col: output_col})
    merged = clinical.merge(cst_part, on="_merge_id", how="left")
    print(
        "cst merge: "
        f"cst_rows={len(cst)}, "
        f"load_col={load_col}, "
        f"output_col={output_col}"
    )
    return merged


def prepare_clinical(args: argparse.Namespace) -> pd.DataFrame:
    clinical1 = read_csv_lower(Path(args.clinical_csv1).expanduser(), "clinical CSV 1")
    clinical2 = read_csv_lower(Path(args.clinical_csv2).expanduser(), "clinical CSV 2")
    cst = read_csv_lower(Path(args.cst_load_csv).expanduser(), "CST load CSV")
    id_col = args.clinical_id_col.lower()
    cst_id = args.cst_id_col.lower()
    load_col = cst_load_col.lower()
    clinical = merge_clinical_tables(clinical1, clinical2, id_col)
    clinical = merge_cst_load(clinical, cst, cst_id, load_col)
    if "log_volume" not in clinical.columns:
        require_columns(clinical, ["volume"], "clinical data")
        clinical["log_volume"] = np.log1p(pd.to_numeric(clinical["volume"], errors="coerce"))
    required = [id_col] + [cfg["mrs_col"] for cfg in outcome_configs]
    require_columns(clinical, required, "clinical data")
    return clinical


def find_fdnt_file(root: Path, template: str, tag: str) -> Path:
    template_dir = root / template
    matches = sorted(template_dir.glob(f"*_{template}_{tag}.csv"))
    if not matches:
        raise FileNotFoundError(f"No filtered FDNT file matched {template_dir}/*_{template}_{tag}.csv")
    if len(matches) > 1:
        raise ValueError(f"Multiple filtered FDNT files matched {template_dir}/*_{template}_{tag}.csv: {matches}")
    return matches[0]


def find_tableone_file(root: Path, template: str, tag: str) -> Path:
    template_dir = root / template
    matches = sorted(template_dir.glob(f"tableone_{template}_{tag}_*.csv"))
    if not matches:
        matches = sorted(template_dir.glob(f"*tableone*{template}*{tag}*.csv"))
    if not matches:
        raise FileNotFoundError(f"No TableOne file matched {template_dir}/tableone_{template}_{tag}_*.csv")
    if len(matches) > 1:
        raise ValueError(f"Multiple TableOne files matched {template_dir}/tableone_{template}_{tag}_*.csv: {matches}")
    return matches[0]


def parse_p_value(value: object) -> float | None:
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none"}:
        return None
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


def tableone_significant_covariates(tableone_path: Path, available_cols: set[str]) -> list[str]:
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

    selected: list[str] = []
    for row_idx in range(header_row + 1, len(raw)):
        p_value = parse_p_value(raw.iat[row_idx, p_col])
        if p_value is None or p_value >= tableone_p_threshold:
            continue
        row = raw.iloc[row_idx, :p_col]
        for cell in row:
            candidate = normalize_tableone_label(cell)
            if candidate in available_cols and candidate not in selected:
                selected.append(candidate)
                break
    return selected


def select_feature_columns(fdnt: pd.DataFrame, id_col: str) -> list[str]:
    if feature_cols:
        selected = [col.lower() for col in feature_cols]
        require_columns(fdnt, selected, "filtered FDNT")
        return selected

    excluded_cols = {id_col, "_merge_id", mean_fdc_col}
    candidates = [col for col in fdnt.columns if col not in excluded_cols]
    numeric_candidates = [
        col for col in candidates if pd.to_numeric(fdnt[col], errors="coerce").notna().sum() > 0
    ]
    if not numeric_candidates:
        raise ValueError("No numeric FDNT feature columns found. Fill feature_cols at the top of the script.")
    return numeric_candidates


def zscore(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    std = values.std(skipna=True)
    if not np.isfinite(std) or std == 0:
        return pd.Series(np.nan, index=series.index, dtype="float64")
    return (values - values.mean(skipna=True)) / std


def split_covariates(data: pd.DataFrame, selected_covariates: list[str]) -> tuple[list[str], list[str]]:
    continuous: list[str] = []
    categorical: list[str] = []
    for col in selected_covariates:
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


def prepare_design(
    data: pd.DataFrame,
    feature: str,
    outcome_col: str,
    selected_covariates: list[str],
    add_constant: bool = True,
) -> tuple[pd.Series, pd.DataFrame, int]:
    needed = [outcome_col, feature] + selected_covariates
    model_data = data[needed].copy()
    model_data[outcome_col] = pd.to_numeric(model_data[outcome_col], errors="coerce")
    model_data[feature] = zscore(model_data[feature])
    continuous_covariates, categorical_covariates = split_covariates(model_data, selected_covariates)

    for col in continuous_covariates:
        model_data[col] = zscore(model_data[col])
    for col in categorical_covariates:
        model_data[col] = model_data[col].astype("category")

    model_data = model_data.dropna(subset=[outcome_col, feature] + selected_covariates)
    y = model_data[outcome_col]
    x_num = model_data[[feature] + continuous_covariates].apply(pd.to_numeric, errors="coerce")
    if categorical_covariates:
        x_cat = pd.get_dummies(model_data[categorical_covariates], drop_first=True, dtype=float)
        x = pd.concat([x_num, x_cat], axis=1)
    else:
        x = x_num
    x = x.loc[:, x.notna().any(axis=0)]
    x = x.dropna(axis=0)
    y = y.loc[x.index]
    if add_constant:
        x = sm.add_constant(x, has_constant="add")
    return y, x, len(model_data)


def fit_ordinal(data: pd.DataFrame, feature: str, outcome_col: str, selected_covariates: list[str]) -> dict[str, object]:
    work = data.copy()
    mrs = pd.to_numeric(work[outcome_col], errors="coerce")
    valid_mrs = (mrs >= 0) & (mrs <= 6) & ((mrs % 1) == 0)
    work[outcome_col] = mrs.where(valid_mrs)

    y, x, n_after_dropna = prepare_design(work, feature, outcome_col, selected_covariates, add_constant=False)
    if len(y) < max(10, x.shape[1] + 3):
        raise ValueError("too few complete cases")
    if y.nunique(dropna=True) < 2:
        raise ValueError("outcome has fewer than 2 values")
    if x[feature].nunique(dropna=True) < 2:
        raise ValueError("feature has fewer than 2 values")
    y = y.astype(int)
    fit = OrderedModel(y, x, distr="logit").fit(method="bfgs", disp=False, maxiter=200)
    return {
        "model": "ordinal_logit_mrs_0_6",
        "n": int(len(y)),
        "n_after_dropna": int(n_after_dropna),
        "beta": float(fit.params[feature]),
        "se": float(fit.bse[feature]),
        "p": float(fit.pvalues[feature]),
        "ci_low": float(fit.conf_int().loc[feature, 0]),
        "ci_high": float(fit.conf_int().loc[feature, 1]),
    }


def fit_binary(data: pd.DataFrame, feature: str, outcome_col: str, selected_covariates: list[str]) -> dict[str, object]:
    work = data.copy()
    mrs = pd.to_numeric(work[outcome_col], errors="coerce")
    work[f"{outcome_col}_binary"] = np.nan
    work.loc[(mrs >= 0) & (mrs <= 2), f"{outcome_col}_binary"] = 0
    work.loc[(mrs >= 3) & (mrs <= 6), f"{outcome_col}_binary"] = 1

    y, x, n_after_dropna = prepare_design(work, feature, f"{outcome_col}_binary", selected_covariates)
    if len(y) < max(10, x.shape[1] + 3):
        raise ValueError("too few complete cases")
    if y.nunique(dropna=True) < 2:
        raise ValueError("binary outcome has fewer than 2 classes")
    if x[feature].nunique(dropna=True) < 2:
        raise ValueError("feature has fewer than 2 values")
    fit = sm.Logit(y, x).fit(disp=False, maxiter=200)
    conf = fit.conf_int().loc[feature]
    return {
        "model": "logit_mrs_3_6_vs_0_2",
        "n": int(len(y)),
        "n_after_dropna": int(n_after_dropna),
        "beta": float(fit.params[feature]),
        "se": float(fit.bse[feature]),
        "p": float(fit.pvalues[feature]),
        "ci_low": float(conf[0]),
        "ci_high": float(conf[1]),
        "odds_ratio": float(math.exp(fit.params[feature])),
    }


def adjust_pvalues(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    valid = df["p"].notna()
    m = int(valid.sum())
    df["p_bonferroni"] = np.nan
    df["p_fdr_bh"] = np.nan
    if m == 0:
        return df

    p = df.loc[valid, "p"].astype(float).to_numpy()
    df.loc[valid, "p_bonferroni"] = np.minimum(p * m, 1.0)

    order = np.argsort(p)
    ranked = p[order]
    q = ranked * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.minimum(q, 1.0)
    adjusted = np.empty_like(q)
    adjusted[order] = q
    df.loc[valid, "p_fdr_bh"] = adjusted
    return df


def covariate_text(selected_covariates: list[str]) -> str:
    return ", ".join(selected_covariates) if selected_covariates else "none"


def analyze_one(
    data: pd.DataFrame,
    features: list[str],
    selected_covariates: list[str],
    template: str,
    tag: str,
    outcome_col: str,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for feature in features:
        model_covariates = [cov for cov in selected_covariates if cov != feature]
        for fit_name, fit_func in [("ordinal", fit_ordinal), ("binary", fit_binary)]:
            base = {
                "template": template,
                "timepoint": tag,
                "outcome_col": outcome_col,
                "outcome_type": fit_name,
                "feature": feature,
                "adjusted_covariates": covariate_text(model_covariates),
                "tableone_selected_covariates": covariate_text(selected_covariates),
            }
            try:
                stats = fit_func(data, feature, outcome_col, model_covariates)
                rows.append({**base, **stats, "error": ""})
            except Exception as exc:
                rows.append({**base, "model": fit_name, "n": 0, "beta": np.nan, "se": np.nan, "p": np.nan, "error": str(exc)})
    result = pd.DataFrame(rows)
    adjusted = []
    for (_template, _tag, outcome_type), group in result.groupby(["template", "timepoint", "outcome_type"], dropna=False):
        adjusted.append(adjust_pvalues(group))
    return pd.concat(adjusted, ignore_index=True)


def plot_betas(df: pd.DataFrame, out_path: Path, title: str, selected_covariates: list[str]) -> None:
    plot_df = df.dropna(subset=["beta"]).copy()
    if plot_df.empty:
        return
    plot_df["abs_beta"] = plot_df["beta"].abs()
    plot_df = plot_df.sort_values("abs_beta", ascending=False)
    if plot_top_n and len(plot_df) > plot_top_n:
        plot_df = plot_df.head(plot_top_n)
    plot_df = plot_df.sort_values("beta", ascending=True)

    height = max(5.0, min(24.0, 0.28 * len(plot_df) + 1.8))
    fig, ax = plt.subplots(figsize=(10, height))
    colors = ["#b23b3b" if beta > 0 else "#2f6f9f" for beta in plot_df["beta"]]
    alphas = [0.95 if q <= plot_alpha else 0.25 for q in plot_df["p_fdr_bh"].fillna(1.0)]
    bars = ax.barh(plot_df["feature"], plot_df["beta"], color=colors)
    for bar, alpha in zip(bars, alphas):
        bar.set_alpha(alpha)

    xerr_low = plot_df["beta"] - plot_df["ci_low"]
    xerr_high = plot_df["ci_high"] - plot_df["beta"]
    if xerr_low.notna().all() and xerr_high.notna().all():
        ax.errorbar(
            plot_df["beta"],
            plot_df["feature"],
            xerr=[xerr_low, xerr_high],
            fmt="none",
            ecolor="#222222",
            elinewidth=0.7,
            alpha=0.55,
        )

    for _, row in plot_df.iterrows():
        label = ""
        if row.get("p_bonferroni", 1.0) <= plot_alpha:
            label = "**"
        elif row.get("p_fdr_bh", 1.0) <= plot_alpha:
            label = "*"
        if label:
            offset = 0.02 * max(plot_df["abs_beta"].max(), 1e-6)
            ax.text(row["beta"] + np.sign(row["beta"] or 1) * offset, row["feature"], label, va="center", fontsize=8)

    ax.axvline(0, color="#222222", linewidth=0.8)
    ax.set_xlabel("Standardized feature beta")
    ax.set_ylabel("")
    ax.set_title(title)
    adjusted_text = textwrap.fill(f"Adjusted covariates: {covariate_text(selected_covariates)}", width=120)
    ax.text(
        0.01,
        0.99,
        adjusted_text,
        transform=ax.transAxes,
        fontsize=8,
        va="top",
    )
    ax.text(
        0.01,
        0.01,
        "* FDR q <= 0.05; ** Bonferroni p <= 0.05; transparent bars are not FDR-significant",
        transform=ax.transAxes,
        fontsize=8,
        va="bottom",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out_dir).expanduser()
    csv_dir = out_dir / "csv"
    fig_dir = out_dir / "figures"
    csv_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    try:
        args.fdnt_id_col = args.fdnt_id_col.lower()
        args.clinical_id_col = args.clinical_id_col.lower()
        clinical = prepare_clinical(args)
        all_results: list[pd.DataFrame] = []
        covariate_rows: list[dict[str, object]] = []

        for template in templates:
            for cfg in outcome_configs:
                tag = cfg["tag"]
                outcome_col = cfg["mrs_col"]
                fdnt_path = find_fdnt_file(Path(args.fdnt_root).expanduser(), template, tag)
                fdnt = read_csv_lower(fdnt_path, f"{template} {tag} FDNT")
                require_columns(fdnt, [args.fdnt_id_col], f"{template} {tag} FDNT")
                fdnt = fdnt.copy()
                fdnt["_merge_id"] = normalize_id(fdnt[args.fdnt_id_col])
                features = select_feature_columns(fdnt, args.fdnt_id_col)
                tableone_path = find_tableone_file(Path(args.fdnt_root).expanduser(), template, tag)

                merged = fdnt.merge(clinical, on="_merge_id", how="inner", suffixes=("", "_clinical"))
                available_covariates = set(merged.columns) - {args.fdnt_id_col, "_merge_id", outcome_col}
                selected_covariates = tableone_significant_covariates(tableone_path, available_covariates)
                if mean_fdc_col not in merged.columns:
                    print(
                        f"WARNING: {template} {tag} has no {mean_fdc_col} column. "
                        "Rerun run_fdc_clinical_tableone.py if you want mean_fdc considered as a covariate."
                    )
                if mean_fdc_col in selected_covariates:
                    print(f"{template} {tag}: {mean_fdc_col} selected as covariate from TableOne p < {tableone_p_threshold}")
                covariate_rows.append(
                    {
                        "template": template,
                        "timepoint": tag,
                        "tableone_file": str(tableone_path),
                        "adjusted_covariates": covariate_text(selected_covariates),
                        "n_adjusted_covariates": len(selected_covariates),
                        "mean_fdc_selected": mean_fdc_col in selected_covariates,
                    }
                )
                print(
                    f"{template} {tag}: fdnt_rows={len(fdnt)}, merged_rows={len(merged)}, "
                    f"features={len(features)}, adjusted_covariates={covariate_text(selected_covariates)}"
                )
                result = analyze_one(merged, features, selected_covariates, template, tag, outcome_col)
                result_path = csv_dir / f"fdnt_regression_{template}_{tag}.csv"
                result.to_csv(result_path, index=False)
                all_results.append(result)

                for outcome_type, group in result.groupby("outcome_type"):
                    fig_path = fig_dir / f"beta_{template}_{tag}_{outcome_type}.png"
                    plot_betas(group, fig_path, f"{template.upper()} {tag} {outcome_type}", selected_covariates)

        combined = pd.concat(all_results, ignore_index=True)
        combined_path = csv_dir / "fdnt_regression_all_results.csv"
        combined.to_csv(combined_path, index=False)
        covariates_path = csv_dir / "selected_covariates_from_tableone.csv"
        pd.DataFrame(covariate_rows).to_csv(covariates_path, index=False)
        print(f"Done. Combined results: {combined_path}")
        print(f"Selected covariates: {covariates_path}")
        print(f"Figures: {fig_dir}")
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
