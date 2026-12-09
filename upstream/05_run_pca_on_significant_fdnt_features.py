#!/usr/bin/env python3
"""Run PCA on ordinal Bonferroni-significant FDNT features.

This script does not run mRS regression. It uses the ordinal results generated
by run_fdnt_univariate_mrs_regression.py to choose Bonferroni-significant
features, then runs PCA on the matching filtered FDNT table for each
template/timepoint combination.

The FDNT input tables are assumed to have already been Fisher-z transformed.
The PCA step therefore uses scikit-learn StandardScaler followed by
scikit-learn PCA on the selected features.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from sklearn.decomposition import PCA as SklearnPCA
    from sklearn.preprocessing import StandardScaler
except ImportError:
    SklearnPCA = None
    StandardScaler = None


fdnt_root = "tableone_outputs"
regression_root = "fdnt_regression_outputs"
regression_csv = ""

fdnt_id_col = "id"
templates = ["s156", "s256", "s356"]
timepoints = ["m3", "m6", "m12"]

bonferroni_alpha = 0.05
variance_target = 0.80
missing_policy = "complete_case"  # complete_case or mean_impute
min_features_for_pca = 2
max_pcs_for_loading_heatmap = 6


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fdnt-root", default=fdnt_root, help="Root containing tableone_outputs/{s156,s256,s356}/.")
    parser.add_argument(
        "--regression-root",
        default=regression_root,
        help="Root containing fdnt_regression_outputs/csv/*.csv.",
    )
    parser.add_argument(
        "--regression-csv",
        default=regression_csv,
        help="Optional combined regression CSV. If set, it overrides --regression-root discovery.",
    )
    parser.add_argument("--fdnt-id-col", default=fdnt_id_col, help="ID column in filtered FDNT CSV files.")
    parser.add_argument("--templates", default=",".join(templates), help="Comma-separated templates, e.g. s156,s256,s356.")
    parser.add_argument("--timepoints", default=",".join(timepoints), help="Comma-separated timepoints, e.g. m3,m6,m12.")
    parser.add_argument("--bonferroni-alpha", type=float, default=bonferroni_alpha)
    parser.add_argument("--variance-target", type=float, default=variance_target)
    parser.add_argument(
        "--missing-policy",
        choices=["complete_case", "mean_impute"],
        default=missing_policy,
        help="How to handle missing FDNT feature values before PCA.",
    )
    parser.add_argument("--min-features-for-pca", type=int, default=min_features_for_pca)
    parser.add_argument("--out-dir", default="fdnt_pca_outputs", help="Output directory.")
    return parser.parse_args()


def split_csv_arg(value: str) -> list[str]:
    return [item.strip().lower() for item in value.split(",") if item.strip()]


def normalize_template_name(value: str) -> str:
    template = value.strip().lower()
    if template.startswith("4s"):
        return template[1:]
    return template


def split_template_arg(value: str) -> list[str]:
    return [normalize_template_name(item) for item in split_csv_arg(value)]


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


def find_fdnt_file(root: Path, template: str, tag: str) -> Path:
    template_dir = root / template
    matches = sorted(template_dir.glob(f"*_{template}_{tag}.csv"))
    if not matches:
        raise FileNotFoundError(f"No filtered FDNT file matched {template_dir}/*_{template}_{tag}.csv")
    if len(matches) > 1:
        raise ValueError(f"Multiple filtered FDNT files matched {template_dir}/*_{template}_{tag}.csv: {matches}")
    return matches[0]


def regression_candidates(args: argparse.Namespace, template: str, tag: str) -> list[Path]:
    if args.regression_csv:
        return [Path(args.regression_csv).expanduser()]

    root = Path(args.regression_root).expanduser()
    return [
        root / "csv" / f"fdnt_regression_{template}_{tag}.csv",
        root / f"fdnt_regression_{template}_{tag}.csv",
        root / "csv" / "fdnt_regression_all_results.csv",
        root / "fdnt_regression_all_results.csv",
    ]


def read_regression_results(args: argparse.Namespace, template: str, tag: str) -> tuple[pd.DataFrame, Path]:
    tried: list[str] = []
    for path in regression_candidates(args, template, tag):
        tried.append(str(path))
        if path.exists():
            df = read_csv_lower(path, f"{template} {tag} regression results")
            return df, path
    raise FileNotFoundError(
        f"No regression CSV found for {template} {tag}. Tried: " + "; ".join(tried)
    )


def filter_ordinal_results(results: pd.DataFrame, template: str, tag: str) -> pd.DataFrame:
    require_columns(results, ["feature"], "regression results")
    work = results.copy()

    if "template" in work.columns:
        work = work[work["template"].astype("string").str.lower() == template]
    if "timepoint" in work.columns:
        work = work[work["timepoint"].astype("string").str.lower() == tag]

    if "outcome_type" in work.columns:
        ordinal_mask = work["outcome_type"].astype("string").str.lower().eq("ordinal")
    elif "model" in work.columns:
        ordinal_mask = work["model"].astype("string").str.lower().str.contains("ordinal", na=False)
    else:
        raise ValueError("Regression results must contain outcome_type or model to identify ordinal rows.")
    work = work[ordinal_mask].copy()

    if "error" in work.columns:
        work = work[work["error"].fillna("").astype(str).str.len() == 0]

    if "p_bonferroni" not in work.columns:
        require_columns(work, ["p"], "ordinal regression results")
        p_values = pd.to_numeric(work["p"], errors="coerce")
        m = int(p_values.notna().sum())
        work["p_bonferroni"] = np.minimum(p_values * max(m, 1), 1.0)
    else:
        work["p_bonferroni"] = pd.to_numeric(work["p_bonferroni"], errors="coerce")

    for col in ["p", "p_fdr_bh", "beta", "ci_low", "ci_high"]:
        if col in work.columns:
            work[col] = pd.to_numeric(work[col], errors="coerce")

    work["feature"] = work["feature"].astype("string").str.strip().str.lower()
    return work


def select_bonferroni_features(
    ordinal_results: pd.DataFrame,
    alpha: float,
) -> tuple[list[str], pd.DataFrame]:
    selected = ordinal_results[ordinal_results["p_bonferroni"] <= alpha].copy()
    if "beta" in selected.columns:
        selected = selected.sort_values("beta", key=lambda s: s.abs(), ascending=False)
    else:
        selected = selected.sort_values("p_bonferroni", ascending=True)

    features: list[str] = []
    for feature in selected["feature"].dropna().tolist():
        if feature not in features:
            features.append(feature)
    return features, selected


def prepare_feature_matrix(
    fdnt: pd.DataFrame,
    features: list[str],
    id_col: str,
    policy: str,
    min_features: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    require_columns(fdnt, [id_col] + features, "filtered FDNT")

    ids = fdnt[[id_col]].copy()
    ids["_merge_id"] = normalize_id(ids[id_col])
    raw = fdnt[features].apply(pd.to_numeric, errors="coerce")
    n_raw = len(raw)
    missing_values = int(raw.isna().sum().sum())

    qc_stds = raw.std(axis=0, skipna=True, ddof=1)
    usable = [col for col in features if np.isfinite(qc_stds[col]) and qc_stds[col] > 0 and raw[col].notna().any()]
    dropped = [col for col in features if col not in usable]
    if len(usable) < min_features:
        raise ValueError(
            f"PCA needs at least {min_features} usable features, got {len(usable)}. "
            f"Dropped features: {', '.join(dropped) if dropped else 'none'}"
        )

    raw = raw[usable]
    ids = ids.copy()
    if policy == "complete_case":
        keep = raw.notna().all(axis=1)
        raw = raw.loc[keep].copy()
        ids = ids.loc[keep].copy()
    elif policy == "mean_impute":
        raw = raw.fillna(raw.mean(axis=0, skipna=True))
    else:
        raise ValueError(f"Unknown missing policy: {policy}")

    if len(raw) < 2:
        raise ValueError("PCA needs at least 2 complete/imputed rows.")

    qc_means = raw.mean(axis=0, skipna=True)
    qc_stds = raw.std(axis=0, skipna=True, ddof=1)
    feature_matrix = raw.reset_index(drop=True)

    scaling = pd.DataFrame(
        {
            "feature": usable,
            "qc_mean_fisherz_before_scaling": [qc_means[col] for col in usable],
            "qc_std_fisherz_ddof1_before_scaling": [qc_stds[col] for col in usable],
        }
    )
    dropped_df = pd.DataFrame({"feature": dropped, "dropped_reason": "non_numeric_or_zero_variance"})
    info = {
        "n_rows_raw": int(n_raw),
        "n_rows_pca": int(len(feature_matrix)),
        "n_rows_dropped_missing": int(n_raw - len(feature_matrix)) if policy == "complete_case" else 0,
        "n_missing_values": missing_values,
        "n_features_requested": int(len(features)),
        "n_features_used": int(len(usable)),
        "n_features_dropped": int(len(dropped)),
        "dropped_features": ";".join(dropped),
    }
    return ids.reset_index(drop=True), feature_matrix, scaling, dropped_df, info


def orient_pcs(scores: np.ndarray, components: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scores = scores.copy()
    components = components.copy()
    for pc_idx in range(components.shape[0]):
        weights = components[pc_idx]
        anchor = int(np.argmax(np.abs(weights)))
        if weights[anchor] < 0:
            components[pc_idx, :] *= -1
            scores[:, pc_idx] *= -1
    return scores, components


def run_pca(feature_matrix: pd.DataFrame) -> dict[str, object]:
    if SklearnPCA is None or StandardScaler is None:
        raise ImportError("scikit-learn is required. Install it with: python3 -m pip install scikit-learn")

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(feature_matrix.to_numpy(dtype=float))

    model = SklearnPCA(n_components=min(x_scaled.shape), svd_solver="full")
    scores = model.fit_transform(x_scaled)
    components = model.components_
    eigenvalues = model.explained_variance_
    explained_ratio = model.explained_variance_ratio_

    valid = eigenvalues > 1e-12
    if not valid.any():
        raise ValueError("PCA failed because all eigenvalues are zero.")

    scores = scores[:, valid]
    components = components[valid, :]
    eigenvalues = eigenvalues[valid]
    explained_ratio = explained_ratio[valid]
    scores, components = orient_pcs(scores, components)
    cumulative = np.cumsum(explained_ratio)
    correlation_loadings = components.T * np.sqrt(eigenvalues)
    return {
        "scores": scores,
        "components": components,
        "eigenvalues": eigenvalues,
        "explained_ratio": explained_ratio,
        "cumulative": cumulative,
        "correlation_loadings": correlation_loadings,
        "x_scaled": x_scaled,
        "scaler_mean": scaler.mean_,
        "scaler_scale": scaler.scale_,
        "sklearn_pca_class": "sklearn.decomposition.PCA",
        "sklearn_scaler_class": "sklearn.preprocessing.StandardScaler",
    }


def save_pca_tables(
    out_dir: Path,
    template: str,
    tag: str,
    ids: pd.DataFrame,
    z: pd.DataFrame,
    pca: dict[str, object],
    selected_results: pd.DataFrame,
    scaling: pd.DataFrame,
    dropped_df: pd.DataFrame,
) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)

    scores = pca["scores"]
    components = pca["components"]
    eigenvalues = pca["eigenvalues"]
    explained_ratio = pca["explained_ratio"]
    cumulative = pca["cumulative"]
    correlation_loadings = pca["correlation_loadings"]

    pc_names = [f"pc{i + 1}" for i in range(scores.shape[1])]
    scores_df = pd.concat(
        [
            ids.reset_index(drop=True),
            pd.DataFrame(scores, columns=pc_names),
        ],
        axis=1,
    )
    scores_path = out_dir / f"pca_scores_{template}_{tag}.csv"
    scores_df.to_csv(scores_path, index=False)

    explained_df = pd.DataFrame(
        {
            "pc": pc_names,
            "eigenvalue": eigenvalues,
            "explained_variance_ratio": explained_ratio,
            "cumulative_explained_variance": cumulative,
        }
    )
    explained_path = out_dir / f"pca_explained_variance_{template}_{tag}.csv"
    explained_df.to_csv(explained_path, index=False)

    loading_rows: list[dict[str, object]] = []
    features = list(z.columns)
    for pc_idx, pc_name in enumerate(pc_names):
        for feature_idx, feature in enumerate(features):
            weight = float(components[pc_idx, feature_idx])
            loading_rows.append(
                {
                    "template": template,
                    "timepoint": tag,
                    "pc": pc_name,
                    "feature": feature,
                    "component_weight_for_score": weight,
                    "loading_correlation": float(correlation_loadings[feature_idx, pc_idx]),
                    "contribution": float(weight**2),
                }
            )
    loadings_df = pd.DataFrame(loading_rows)
    loadings_path = out_dir / f"pca_loadings_{template}_{tag}.csv"
    loadings_df.to_csv(loadings_path, index=False)

    selected_path = out_dir / f"pca_selected_features_from_regression_{template}_{tag}.csv"
    selected_results.to_csv(selected_path, index=False)

    scaling_path = out_dir / f"pca_feature_scaling_{template}_{tag}.csv"
    scaling.to_csv(scaling_path, index=False)

    z_path = out_dir / f"pca_input_z_features_{template}_{tag}.csv"
    pd.concat([ids.reset_index(drop=True), z.reset_index(drop=True)], axis=1).to_csv(z_path, index=False)

    corr_path = out_dir / f"pca_feature_correlation_{template}_{tag}.csv"
    z.corr().to_csv(corr_path)

    dropped_path = out_dir / f"pca_dropped_features_{template}_{tag}.csv"
    dropped_df.to_csv(dropped_path, index=False)

    return {
        "scores": scores_path,
        "explained": explained_path,
        "loadings": loadings_path,
        "selected": selected_path,
        "scaling": scaling_path,
        "z_features": z_path,
        "correlation": corr_path,
        "dropped": dropped_path,
    }


def plot_scree(explained: pd.DataFrame, out_path: Path, title: str, target: float) -> None:
    fig, ax1 = plt.subplots(figsize=(8, 5))
    x = np.arange(1, len(explained) + 1)
    ax1.bar(x, explained["explained_variance_ratio"], color="#2f6f9f", alpha=0.85)
    ax1.set_xlabel("Principal component")
    ax1.set_ylabel("Explained variance ratio")
    ax1.set_xticks(x)

    ax2 = ax1.twinx()
    ax2.plot(x, explained["cumulative_explained_variance"], color="#b23b3b", marker="o")
    ax2.axhline(target, color="#777777", linestyle="--", linewidth=1)
    ax2.set_ylabel("Cumulative explained variance")
    ax2.set_ylim(0, 1.05)
    ax1.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_pc1_loadings(loadings: pd.DataFrame, out_path: Path, title: str) -> None:
    pc1 = loadings[loadings["pc"] == "pc1"].copy()
    pc1["abs_weight"] = pc1["component_weight_for_score"].abs()
    pc1 = pc1.sort_values("component_weight_for_score", ascending=True)
    height = max(4.5, 0.35 * len(pc1) + 1.5)
    fig, ax = plt.subplots(figsize=(8, height))
    colors = ["#b23b3b" if value > 0 else "#2f6f9f" for value in pc1["component_weight_for_score"]]
    ax.barh(pc1["feature"], pc1["component_weight_for_score"], color=colors)
    ax.axvline(0, color="#222222", linewidth=0.8)
    ax.set_xlabel("PC1 component weight in score formula")
    ax.set_ylabel("")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_loading_heatmap(loadings: pd.DataFrame, out_path: Path, title: str) -> None:
    pcs = sorted(loadings["pc"].unique(), key=lambda item: int(str(item).replace("pc", "")))
    pcs = pcs[:max_pcs_for_loading_heatmap]
    matrix = loadings[loadings["pc"].isin(pcs)].pivot(index="feature", columns="pc", values="component_weight_for_score")
    matrix = matrix.loc[matrix.abs().max(axis=1).sort_values(ascending=False).index]

    fig, ax = plt.subplots(figsize=(max(5, 1.0 * len(pcs) + 3), max(4.5, 0.3 * len(matrix) + 1.5)))
    vmax = float(np.nanmax(np.abs(matrix.to_numpy()))) if matrix.size else 1.0
    image = ax.imshow(matrix.to_numpy(), cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(np.arange(len(pcs)))
    ax.set_xticklabels(pcs)
    ax.set_yticks(np.arange(len(matrix.index)))
    ax.set_yticklabels(matrix.index)
    ax.set_title(title)
    fig.colorbar(image, ax=ax, label="Component weight")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_correlation_heatmap(correlation_path: Path, out_path: Path, title: str) -> None:
    corr = pd.read_csv(correlation_path, index_col=0)
    fig, ax = plt.subplots(figsize=(max(6, 0.45 * len(corr) + 3), max(5, 0.45 * len(corr) + 2)))
    image = ax.imshow(corr.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1, aspect="equal")
    ax.set_xticks(np.arange(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(corr.index)))
    ax.set_yticklabels(corr.index)
    ax.set_title(title)
    fig.colorbar(image, ax=ax, label="Pearson r among z-scored features")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def save_plots(
    out_dir: Path,
    template: str,
    tag: str,
    paths: dict[str, Path],
    target: float,
) -> dict[str, Path]:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    explained = pd.read_csv(paths["explained"])
    loadings = pd.read_csv(paths["loadings"])

    scree_path = fig_dir / f"pca_scree_{template}_{tag}.png"
    pc1_path = fig_dir / f"pca_pc1_loadings_{template}_{tag}.png"
    heatmap_path = fig_dir / f"pca_loading_heatmap_{template}_{tag}.png"
    corr_path = fig_dir / f"pca_feature_correlation_{template}_{tag}.png"

    plot_scree(explained, scree_path, f"{template.upper()} {tag} PCA explained variance", target)
    plot_pc1_loadings(loadings, pc1_path, f"{template.upper()} {tag} PC1 weights")
    plot_loading_heatmap(loadings, heatmap_path, f"{template.upper()} {tag} component weights")
    plot_correlation_heatmap(paths["correlation"], corr_path, f"{template.upper()} {tag} selected feature correlation")

    return {
        "scree": scree_path,
        "pc1_loadings": pc1_path,
        "loading_heatmap": heatmap_path,
        "feature_correlation": corr_path,
    }


def summarize_combination(
    template: str,
    tag: str,
    regression_path: Path,
    fdnt_path: Path,
    selected_features: list[str],
    pca: dict[str, object],
    matrix_info: dict[str, object],
    target: float,
) -> dict[str, object]:
    explained_ratio = pca["explained_ratio"]
    cumulative = pca["cumulative"]
    eigenvalues = pca["eigenvalues"]
    pcs_to_target = int(np.searchsorted(cumulative, target, side="left") + 1)
    pcs_to_target = min(pcs_to_target, len(cumulative))
    kaiser_n = int((eigenvalues > 1.0).sum())
    summary = {
        "template": template,
        "timepoint": tag,
        "regression_file": str(regression_path),
        "fdnt_file": str(fdnt_path),
        "selected_features": ";".join(selected_features),
        "n_selected_features": int(len(selected_features)),
        "n_components": int(len(explained_ratio)),
        "pc1_explained_variance": float(explained_ratio[0]) if len(explained_ratio) else np.nan,
        "pc2_explained_variance": float(explained_ratio[1]) if len(explained_ratio) > 1 else np.nan,
        "pcs_to_variance_target": pcs_to_target,
        "variance_target": target,
        "kaiser_eigen_gt1_n": kaiser_n,
        "pc1_cumulative_explained_variance": float(cumulative[0]) if len(cumulative) else np.nan,
    }
    summary.update(matrix_info)
    warnings: list[str] = []
    if matrix_info["n_features_used"] < 3:
        warnings.append("very_few_features")
    if matrix_info["n_rows_pca"] <= matrix_info["n_features_used"]:
        warnings.append("n_not_larger_than_p")
    if matrix_info["n_rows_dropped_missing"] > 0:
        warnings.append("missing_rows_dropped")
    summary["warnings"] = ";".join(warnings)
    return summary


def run_one(args: argparse.Namespace, template: str, tag: str, out_root: Path) -> dict[str, object] | None:
    regression_results, regression_path = read_regression_results(args, template, tag)
    ordinal_results = filter_ordinal_results(regression_results, template, tag)
    selected_features, selected_results = select_bonferroni_features(ordinal_results, args.bonferroni_alpha)
    if len(selected_features) < args.min_features_for_pca:
        print(
            f"WARNING: {template} {tag} has {len(selected_features)} Bonferroni-significant ordinal features. "
            "Skip PCA."
        )
        return {
            "template": template,
            "timepoint": tag,
            "regression_file": str(regression_path),
            "status": "skipped_too_few_bonferroni_features",
            "n_selected_features": len(selected_features),
        }

    fdnt_path = find_fdnt_file(Path(args.fdnt_root).expanduser(), template, tag)
    fdnt = read_csv_lower(fdnt_path, f"{template} {tag} filtered FDNT")
    id_col = args.fdnt_id_col.lower()
    require_columns(fdnt, [id_col], f"{template} {tag} filtered FDNT")

    ids, feature_matrix, scaling, dropped_df, matrix_info = prepare_feature_matrix(
        fdnt,
        selected_features,
        id_col,
        args.missing_policy,
        args.min_features_for_pca,
    )
    pca = run_pca(feature_matrix)
    z = pd.DataFrame(pca["x_scaled"], columns=feature_matrix.columns)
    scaling["standard_scaler_mean"] = pca["scaler_mean"]
    scaling["standard_scaler_scale"] = pca["scaler_scale"]

    combo_dir = out_root / template / tag
    table_paths = save_pca_tables(
        combo_dir,
        template,
        tag,
        ids,
        z,
        pca,
        selected_results,
        scaling,
        dropped_df,
    )
    fig_paths = save_plots(combo_dir, template, tag, table_paths, args.variance_target)
    summary = summarize_combination(
        template,
        tag,
        regression_path,
        fdnt_path,
        selected_features,
        pca,
        matrix_info,
        args.variance_target,
    )
    summary["status"] = "ok"
    summary["scores_file"] = str(table_paths["scores"])
    summary["loadings_file"] = str(table_paths["loadings"])
    summary["explained_file"] = str(table_paths["explained"])
    summary["scree_plot"] = str(fig_paths["scree"])
    summary["pc1_loadings_plot"] = str(fig_paths["pc1_loadings"])
    print(
        f"{template} {tag}: PCA ok, "
        f"n={summary['n_rows_pca']}, features={summary['n_features_used']}, "
        f"PC1={summary['pc1_explained_variance']:.3f}, "
        f"PCs_to_{args.variance_target:.0%}={summary['pcs_to_variance_target']}, "
        f"Kaiser={summary['kaiser_eigen_gt1_n']}"
    )
    return summary


def main() -> int:
    args = parse_args()
    args.fdnt_id_col = args.fdnt_id_col.lower()
    selected_templates = split_template_arg(args.templates)
    selected_timepoints = split_csv_arg(args.timepoints)
    out_root = Path(args.out_dir).expanduser()
    out_root.mkdir(parents=True, exist_ok=True)

    print(
        "PCA input note: FDNT features are assumed Fisher-z transformed; "
        "this script uses scikit-learn StandardScaler then scikit-learn PCA."
    )

    summaries: list[dict[str, object]] = []
    try:
        for template in selected_templates:
            for tag in selected_timepoints:
                try:
                    summary = run_one(args, template, tag, out_root)
                    if summary is not None:
                        summaries.append(summary)
                except Exception as exc:
                    message = f"{template} {tag}: {exc}"
                    print(f"WARNING: {message}")
                    summaries.append(
                        {
                            "template": template,
                            "timepoint": tag,
                            "status": "error",
                            "error": str(exc),
                        }
                    )

        summary_path = out_root / "pca_summary.csv"
        pd.DataFrame(summaries).to_csv(summary_path, index=False)
        manifest_path = out_root / "pca_manifest.json"
        manifest = {
            "fdnt_root": args.fdnt_root,
            "regression_root": args.regression_root,
            "regression_csv": args.regression_csv,
            "templates": selected_templates,
            "timepoints": selected_timepoints,
            "bonferroni_alpha": args.bonferroni_alpha,
            "variance_target": args.variance_target,
            "missing_policy": args.missing_policy,
            "scaler": "sklearn.preprocessing.StandardScaler",
            "pca": "sklearn.decomposition.PCA",
            "note": "No mRS regression is run by this script.",
            "summary_csv": str(summary_path),
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"Summary: {summary_path}")
        print(f"Manifest: {manifest_path}")
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
