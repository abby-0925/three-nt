#!/usr/bin/env python3
"""Compare fixed-nine FDC–NT PC1 across three atlases in follow-up mRS models."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from importlib import import_module
from pathlib import Path

sys.dont_write_bytecode = True
analysis = import_module("18_lesion_nt_fixed9")
core, effects = analysis.core, analysis.effects

import pandas as pd
from statsmodels.stats.multitest import multipletests

from c3_fixed9_atlas_inputs import read_atlas_inputs, read_mean_sdc
from exclude4_plot import plot_summary


ATLASES = ("4S156", "4S256", "4S356")
FEATURES = list(analysis.FEATURES)
ALIASES = dict(zip(FEATURES, analysis.SHORT_NAMES))
TAGS = core.TAGS
PROJECT = analysis.PROJECT
HERE = Path(__file__).resolve().parent
PLOT_COLUMNS = {"n_model": "n", "p_lrt": "lrt_p", "or_per_input_unit": "or",
                "or_per_input_unit_wald_low": "or_ci_low", "or_per_input_unit_wald_high": "or_ci_high"}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    core.add_input_args(parser)
    clinical = PROJECT / "FDC_NT_without_3death"
    parser.set_defaults(tableone_root=str(PROJECT / "tableone_outputs"),
                        clinical_csv1=str(clinical / "merged_clinical_lesion.csv"),
                        clinical_csv2=str(clinical / "phenotype.csv"),
                        cst_load_csv=str(clinical / "cst_load.csv"),
                        baseline_sas=str(PROJECT / "C3_CV/c3_bl_v1y_210714.sas7bdat"),
                        sas_id_col="code_n")
    parser.add_argument("--no-baseline-sas", action="store_const", const=None, dest="baseline_sas",
                        help="Use only the clinical CSVs if they include the three history fields.")
    parser.add_argument("--fdc-root", type=Path, default=PROJECT / "C3/FDC_NT_ABS_POS_NEG")
    parser.add_argument("--sdc-root", type=Path, default=PROJECT / "C3/C3_SDC_NT")
    parser.add_argument("--mode", choices=("ABS", "SIGNED"), default="ABS")
    parser.add_argument("--native-156", action="store_true",
                        help="In ABS mode, read 4S156 Fisher Z and mean FDC from --fdc-root too.")
    parser.add_argument("--signed-min-rois", type=int, choices=range(3, 157), metavar="3–156", default=3)
    parser.add_argument("--baseline", choices=("original", "both-means"), default="original",
                        help="Original: clinical + CST + atlas-specific mean FDC. Both-means adds mean SDC.")
    parser.add_argument("--out-root", type=Path, default=HERE.parent / "results_atlas_fixed9")
    execution = parser.add_mutually_exclusive_group()
    execution.add_argument("--check-only", action="store_true", help="Audit inputs and matched sample sizes.")
    execution.add_argument("--plot-only", type=Path, metavar="CSV",
                           help="Regenerate the summary from an existing pc1_mrs_ordinal.csv.")
    return analysis.set_c3_visit_paths(parser.parse_args())


def read_atlases(args, reference, manifest):
    matrices, means, issues = {}, {}, []
    for atlas in ATLASES:
        audit = manifest["atlas_inputs"].setdefault(atlas, {})
        try:
            if atlas == "4S156" and args.mode == "ABS" and not args.native_156:
                _, values = effects._freeze_matrices(reference, FEATURES, atlas, TAGS)
                _, average = effects._freeze_matrices(reference, ["mean_fdc"], atlas, TAGS)
                fdc = average["mean_fdc"]
                audit.update(fisher_z_source="C3 ABS visit tables", mean_fdc_definition="C3 visit-table mean_fdc")
            else:
                z, fdc, qc = read_atlas_inputs(args.fdc_root, atlas, ALIASES, (args.mode,), args.signed_min_rois)
                values = z[args.mode]
                audit.update(qc)
            matrices[atlas] = values
            means[atlas] = {"mean_fdc": fdc}
            if not fdc.notna().any():
                raise ValueError(f"No valid mean FDC; expected FDC_ABS_ROI_mean_{atlas}.csv.")
            if args.baseline == "both-means":
                source = args.sdc_root.expanduser().resolve() / atlas / f"SDC_mean_matrix_{atlas}.csv"
                audit["mean_sdc_source"] = source
                means[atlas]["mean_sdc"] = read_mean_sdc(source, atlas)
                if not means[atlas]["mean_sdc"].notna().any():
                    raise ValueError(f"No valid mean SDC in {source}.")
        except analysis.DATA_ERRORS as exc:
            message = f"{atlas}: {exc}"
            issues.append(message)
            audit.update(status="input_error", reason=message)
    return matrices, means, issues


def matched_samples(reference, matrices, means, clinical_terms, adjustment_terms, manifest):
    roster = pd.Index(sorted(set().union(*(frame.index for frame in reference.values()))), name="id")
    coverage = {atlas: values.reindex(roster).notna().all(axis=1) for atlas, values in matrices.items()}
    common_ids = None
    if len(coverage) == len(ATLASES):
        complete = pd.DataFrame(coverage).all(axis=1)
        common_ids = complete.index[complete]
    baseline_ready = all(set(means.get(atlas, {})) == set(adjustment_terms) for atlas in ATLASES)
    manifest.update(n_unique_reference=len(roster), n_pca_common=None if common_ids is None else len(common_ids))
    counts, model_inputs = [], {}
    for tag, frame in reference.items():
        outcome = f"{tag}_mrs"
        clinical = frame[[outcome, *clinical_terms]].dropna()
        counts_row = dict(timepoint=tag, n_reference=len(frame), n_complete_mrs_clinical_cst=len(clinical))
        for atlas in ATLASES:
            flags = coverage.get(atlas)
            counts_row[f"n_complete_nine_{atlas}"] = None if flags is None else int(flags.loc[frame.index].sum())
            for name in adjustment_terms:
                values = means.get(atlas, {}).get(name)
                counts_row[f"n_with_{name}_{atlas}"] = (
                    None if values is None else int(values.reindex(frame.index).notna().sum())
                )
        counts_row["n_complete_nine_all_atlases"] = (
            None if common_ids is None else int(frame.index.isin(common_ids).sum())
        )
        counts_row.update(n_model_common=None, n_mrs_levels=None)
        if common_ids is not None and baseline_ready:
            matched = clinical.loc[clinical.index.isin(common_ids)]
            all_means = pd.DataFrame({f"{atlas}_{name}": values.reindex(matched.index)
                                      for atlas in ATLASES for name, values in means[atlas].items()})
            matched = matched.loc[all_means.notna().all(axis=1)]
            for atlas in ATLASES:
                model_inputs[atlas, tag] = matched.assign(**means[atlas])
            counts_row.update(n_model_common=len(matched), n_mrs_levels=matched[outcome].nunique())
        counts.append(counts_row)
    return common_ids, model_inputs, pd.DataFrame(counts)


def fit_atlases(reference, matrices, common_ids, model_inputs, covariates, upstream, out):
    summaries, rows = [], []
    for atlas in ATLASES:
        print(f"Fitting {atlas}", flush=True)
        visits = {tag: matrices[atlas].loc[frame.index.intersection(common_ids, sort=False)]
                  for tag, frame in reference.items()}
        scores, summary = effects.freeze_nine({atlas: visits}, FEATURES, upstream, out / atlas,
                                              allow_single_mode=True)
        if summary.n_pca.iat[0] != len(common_ids):
            raise ValueError(f"{atlas}: PCA sample differs from the shared discovery sample.")
        summaries.append(summary.assign(atlas=atlas))
        for tag in TAGS:
            frame = model_inputs[atlas, tag]
            score = scores[atlas, tag].reindex(frame.index)
            if score.isna().any():
                raise ValueError(f"{atlas}/{tag}: missing PC1 on the common regression sample.")
            result = analysis.ordinal_row(frame, tag, score, covariates, upstream["06"])
            if result["n_model"] != len(frame):
                raise ValueError(f"{atlas}/{tag}: fitted sample differs from the common regression sample.")
            rows.append(dict(atlas=atlas, pc1_explained_variance=summary.explained_ratio.iat[0],
                             n_pca=len(common_ids), **result))
    results = pd.DataFrame(rows)
    for column in ("p_wald", "p_lrt"):
        raw = results.reindex(columns=[column])[column]
        adjusted = multipletests(raw.fillna(1).to_numpy(), method="holm")[1]
        results[f"{column}_holm_9_tests"] = pd.Series(adjusted, index=raw.index).where(raw.notna())
    return results, pd.concat(summaries, ignore_index=True)


def make_plot(results, out, subtitle):
    normalized = results.rename(columns=PLOT_COLUMNS)
    normalized["atlas"] = normalized["atlas"].map({atlas: int(atlas[2:]) for atlas in ATLASES})
    columns = ["atlas", "timepoint", "n", "or", "or_ci_low", "or_ci_high", "lrt_p", "delta_aic", "status"]
    plot_summary(normalized.reindex(columns=columns), out, subtitle=subtitle)


def main():
    args = parse_args()
    out = args.out_root.expanduser().resolve() / f"atlas_fixed9_{datetime.now():%Y%m%d_%H%M%S_%f}"
    out.mkdir(parents=True, exist_ok=False)
    print(f"Results: {out}", flush=True)
    manifest = dict(status="started", mode=args.mode, baseline=args.baseline, atlases=ATLASES, timepoints=TAGS,
                    excluded=analysis.EXCLUDED, retained=FEATURES, upstream_commit=core.UPSTREAM_REV,
                    atlas_inputs={}, pca="One standardized nine-map PCA per atlas on the same pooled patients. "
                    "Sign aligned to equal positive loadings. Effect unit is one pooled PC1 SD.",
                    regression="Proportional odds for higher mRS. At each visit all atlas models use the same "
                    "patients. Each atlas baseline uses its own FDC/SDC global means.")
    try:
        if args.plot_only:
            results = pd.read_csv(args.plot_only)
            modes, baselines = results["mode"].unique(), results["baseline"].unique()
            if len(modes) != 1 or len(baselines) != 1:
                raise ValueError("Plot input must contain one FDC mode and one baseline specification.")
            make_plot(results, out, plot_note(modes[0], baselines[0]))
            manifest.update(status="plotted", source=args.plot_only.resolve(), mode=modes[0], baseline=baselines[0])
            return 0

        upstream = core.get_upstream()
        model = upstream["06"]
        clinical_terms = [*model.clinical_candidate_covariates, "cst_load(%)"]
        adjustment_terms = ["mean_fdc"]
        if args.baseline == "both-means":
            adjustment_terms.append("mean_sdc")
            model.known_continuous_covariates.add("mean_sdc")
        covariates = clinical_terms + adjustment_terms
        manifest.update(covariates=covariates, run_mode="check_only" if args.check_only else "fit",
                        fdc_root=args.fdc_root.expanduser().resolve(), signed_min_rois=args.signed_min_rois,
                        clinical_inputs={key: getattr(args, key) for key in
                                         ("clinical_csv1", "clinical_csv2", "cst_load_csv", "baseline_sas")})
        reference = core.load_inputs(args, upstream)
        manifest["visit_inputs"] = {tag: frame.attrs["audit"] for tag, frame in reference.items()}
        matrices, means, issues = read_atlases(args, reference, manifest)
        common_ids, model_inputs, counts = matched_samples(reference, matrices, means, clinical_terms,
                                                          adjustment_terms, manifest)
        core.write_csv(out / "sample_counts.csv", counts)
        print(counts.to_string(index=False), flush=True)
        if issues:
            manifest["input_issues"] = issues
            raise ValueError(" | ".join(issues))
        if len(common_ids) < 2:
            raise ValueError("Fewer than two patients have complete Fisher Z across all three atlases.")
        for atlas, matrix in matrices.items():
            unique = matrix.loc[common_ids].nunique()
            if unique.lt(2).any():
                raise ValueError(f"{atlas}: invariant maps on the shared PCA sample: {unique.index[unique.lt(2)].tolist()}.")
        if args.check_only:
            poor = counts.loc[counts.n_model_common.lt(20) | counts.n_mrs_levels.lt(2), "timepoint"]
            if not poor.empty:
                raise ValueError(f"Insufficient paired model input at {', '.join(poor)}.")
            manifest["status"] = "checked"
            return 0

        results, summary = fit_atlases(reference, matrices, common_ids, model_inputs, covariates, upstream, out)
        results = results.assign(mode=args.mode, baseline=args.baseline)
        core.write_csv(out / "pca_summary.csv", summary.drop(columns="mode").assign(mode=args.mode))
        core.write_csv(out / "pc1_mrs_ordinal.csv", results)
        print(results.reindex(columns=["atlas", "timepoint", "n_model", "or_per_input_unit",
                                      "p_lrt_holm_9_tests", "delta_aic", "status", "reason"]).to_string(index=False))
        make_plot(results, out, plot_note(args.mode, args.baseline))
        manifest["status"] = "complete" if results.status.eq("ok").all() else "model_failure"
        return 0 if manifest["status"] == "complete" else 2
    except analysis.DATA_ERRORS as exc:
        manifest.update(status="failed", error=str(exc))
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    finally:
        core.write_json(out / "run_manifest.json", manifest)


def plot_note(mode, baseline):
    terms = " + mean SDC" if baseline == "both-means" else ""
    return f"FDC-{mode} | Clinical covariates + CST load + mean FDC{terms} | Matched sample at each visit"


if __name__ == "__main__":
    raise SystemExit(main())
