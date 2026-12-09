#!/usr/bin/env python3
"""Refit C3's fixed-nine PCA to lesion-location Fisher Z and test follow-up mRS."""

from __future__ import annotations

import argparse
import csv
import re
import sys
from datetime import datetime
from importlib import import_module
from pathlib import Path

sys.dont_write_bytecode = True
core = import_module("08_run_repeated_cv")
effects = import_module("11_fold_effects_freeze9")

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm
from statsmodels.stats.multitest import multipletests

PROJECT = Path("/data02/linzhenzong/GB2/Pan-neuro")
LESION_DIR = Path("/data02/linzhenzong/c3/Lesion_NT_4S156")
TAGS = core.TAGS
FEATURES = effects.FREEZE_NINE_FEATURES
SHORT_NAMES = ("5HT1A", "5HT1B", "5HT2A", "5HT4", "5HT6", "5HTT", "A4B2", "GABAA_BZ", "mGluR5")
EXCLUDED = ("D1", "D2", "DAT", "VAChT")
ID_HEADERS = {"id", "subjectid", "patientid", "participantid", "selectedid", "lesionid", "caseid",
              "subid", "subject", "patient", "subjectcode", "patientcode", "coden"}
INDEX_HEADER = "unnamed: 0"
LESION_Z_MATRIX = "04_lesion_NT_Z_matrix.csv"
C3_LESION_ID = re.compile(r"(?:(?:sub|lesion)[_-])?([0-9]+)(?:_Lesion2MNI1mmNL)?(?:\.nii(?:\.gz)?)?",
                          re.IGNORECASE)
DATA_ERRORS = (OSError, ValueError, KeyError, TypeError, RuntimeError, ArithmeticError, np.linalg.LinAlgError)


def add_c3_input_args(parser):
    core.add_input_args(parser)
    clinical = PROJECT / "FDC_NT_without_3death"
    parser.set_defaults(tableone_root=str(PROJECT / "tableone_outputs"),
                        clinical_csv1=str(clinical / "merged_clinical_lesion.csv"),
                        clinical_csv2=str(clinical / "phenotype.csv"),
                        cst_load_csv=str(clinical / "cst_load.csv"),
                        baseline_sas=str(PROJECT / "C3_CV/c3_bl_v1y_210714.sas7bdat"),
                        sas_id_col="code_n")
    parser.add_argument("--no-baseline-sas", action="store_const", const=None, dest="baseline_sas",
                        help="Use only clinical CSVs if they contain the three required history fields.")
    parser.add_argument("--lesion-dir", type=Path, default=LESION_DIR,
                        help="Search this directory for the unique patient-level Fisher Z CSV.")
    parser.add_argument("--lesion-fisher-z", type=Path, metavar="CSV",
                        help="Explicit patient-level wide CSV. Overrides --lesion-dir.")
    parser.add_argument("--lesion-id-col", help="Patient ID header, or 'Unnamed: 0' for a blank first header.")
    parser.add_argument("--lesion-id-regex", metavar="REGEX",
                        help="Full-match each lesion ID basename. Supply one capture group for the numeric C3 ID.")


def set_c3_visit_paths(args):
    for tag in TAGS:
        option = f"{tag}_fdnt"
        if getattr(args, option) is None:
            path = Path(args.tableone_root) / "s156" / f"FDNT_absFDC_FisherZ_4S156_s156_{tag}.csv"
            setattr(args, option, str(path))
    return args


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    add_c3_input_args(parser)
    parser.add_argument("--clinical-cst-only", action="store_true",
                        help="Use clinical covariates and CST load as baseline without mean_fdc.")
    parser.add_argument("--out-root", type=Path, default=PROJECT / "C3_CV/results_lesion_nt_fixed9")
    parser.add_argument("--check-only", action="store_true", help="Audit matching and model input counts.")
    return set_c3_visit_paths(parser.parse_args())


def compact(value):
    return re.sub(r"[^a-z0-9]", "", value.casefold())


def lesion_headers(path, explicit_id):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        headers = [value.strip().lower() for value in next(csv.reader(stream), [])]
    if headers and not headers[0]:
        headers[0] = INDEX_HEADER
    if not headers or "" in headers or len(set(headers)) != len(headers):
        raise ValueError(f"{path.name}: missing or duplicated CSV headers.")
    if explicit_id is not None:
        ids = {explicit_id.strip().lower()}.intersection(headers)
    else:
        ids = {header for header in headers if compact(header) in ID_HEADERS}
        if not ids and headers[0] == INDEX_HEADER:
            ids = {INDEX_HEADER}
    if len(ids) != 1:
        raise ValueError(f"{path.name}: expected one patient ID column, found {sorted(ids)}. "
                         f"Use --lesion-id-col to specify the column. Available headers: {headers}")
    id_col = ids.pop()
    mapping = {}
    for feature, short in zip(FEATURES, SHORT_NAMES):
        tokens = {compact(feature), compact(short)}
        allowed = tokens | {"fisherz" + token for token in tokens} | {token + "fisherz" for token in tokens}
        hits = [header for header in headers if header != id_col and compact(header) in allowed]
        if len(hits) != 1:
            raise ValueError(f"{path.name}: expected one Fisher Z column for {short}, found {hits}.")
        mapping[hits[0]] = feature
    return id_col, mapping, headers


def find_lesion_csv(args):
    if args.lesion_fisher_z is not None:
        path = args.lesion_fisher_z.expanduser().resolve()
        return path, *lesion_headers(path, args.lesion_id_col)
    directory = args.lesion_dir.expanduser().resolve()
    if not directory.is_dir():
        raise FileNotFoundError(f"Lesion-NT directory does not exist: {directory}")
    hits, unusable = [], []
    for path in sorted(directory.iterdir()):
        is_fisher_z_name = path.name.lower() == LESION_Z_MATRIX.lower() or "fisherz" in compact(path.stem)
        if not path.is_file() or path.suffix.lower() != ".csv" or not is_fisher_z_name:
            continue
        try:
            hits.append((path, *lesion_headers(path, args.lesion_id_col)))
        except ValueError as exc:
            unusable.append(str(exc))
    if len(hits) != 1:
        details = [item[0].name for item in hits] or unusable
        raise ValueError(f"{directory}: found {len(hits)} matching patient-level Fisher Z CSVs. "
                         f"Use --lesion-fisher-z to specify the wide patient table. {details}")
    return hits[0]


def normalize_lesion_ids(series, path, id_col, custom_regex, model):
    raw = series.astype("string").str.strip()
    missing = raw.isna() | raw.eq("")
    if missing.any():
        raise ValueError(f"{path}: {int(missing.sum())} missing values in the lesion ID column {id_col}.")

    if custom_regex is None:
        pattern = C3_LESION_ID
        extract = pd.to_numeric(raw, errors="coerce").isna()
    else:
        try:
            pattern = re.compile(custom_regex)
        except re.error as exc:
            raise ValueError(f"Invalid --lesion-id-regex: {exc}") from None
        if pattern.groups != 1:
            raise ValueError("--lesion-id-regex must have exactly one capture group for the numeric C3 ID.")
        extract = pd.Series(True, index=raw.index)

    def extract_id(value):
        basename = re.split(r"[/\\]", value)[-1]
        match = pattern.fullmatch(basename)
        if match and match[1] and re.fullmatch(r"[0-9]+", match[1]):
            return match[1]
        return pd.NA

    parsed = raw.copy()
    parsed.loc[extract] = raw.loc[extract].map(extract_id)
    failed = parsed.isna()
    if failed.any():
        positions = (np.flatnonzero(failed)[:5] + 1).tolist()
        raise ValueError(f"{path}: could not extract a numeric C3 ID from {int(failed.sum())}/{len(raw)} values "
                         f"in {id_col} (first affected data rows, 1-based: {positions}). "
                         "Inspect the ID format and use --lesion-id-regex for a different naming convention.")
    try:
        ids = model.normalize_id(parsed)
    except (ValueError, TypeError, OverflowError):
        raise ValueError(f"{path}: expected integer-valued patient IDs.") from None
    if ids.isna().any() or ids.duplicated().any():
        raise ValueError(f"{path}: missing or duplicate IDs after integer normalization.")
    if id_col == INDEX_HEADER:
        ordered = np.sort(ids.astype("int64").to_numpy())
        if ordered[0] in (0, 1) and np.array_equal(ordered, np.arange(len(ids)) + ordered[0]):
            raise ValueError(f"{path}: the unnamed first column looks like sequential row numbers. "
                             "Use --lesion-id-col with the actual patient ID column, or re-export the matrix with IDs.")
    audit = dict(mode="custom_regex" if custom_regex is not None else "c3_numeric_or_filename",
                 n_extracted=int(extract.sum()), pattern=pattern.pattern)
    return ids, audit


def read_lesion(args, model):
    path, id_col, mapping, headers = find_lesion_csv(args)
    table = pd.read_csv(path, header=0, names=headers, dtype=str, encoding="utf-8-sig")
    if table.empty:
        raise ValueError(f"{path}: no patient rows.")
    ids, id_audit = normalize_lesion_ids(table[id_col], path, id_col, args.lesion_id_regex, model)
    values = table[list(mapping)].rename(columns=mapping)
    values = values.apply(pd.to_numeric, errors="raise").astype(float)
    values.index = pd.Index(ids, name="id")
    finite = values.replace([np.inf, -np.inf], np.nan)
    audit = dict(path=path, sha256=core.sha256(path), id_column=id_col, id_normalization=id_audit, feature_columns=mapping,
                 n_rows=len(values), n_complete_nine=int(finite.notna().all(axis=1).sum()),
                 n_valid_by_feature=finite.notna().sum().to_dict(),
                 n_infinite_by_feature=np.isinf(values).sum().to_dict())
    return finite, audit


def ordinal_row(frame, tag, score, covariates, model):
    outcome = f"{tag}_mrs"
    complete = frame[[outcome, *covariates]].assign(pc1=score).dropna()
    row = dict(timepoint=tag, base_terms=len(covariates), extended_terms=len(covariates) + 1,
               n_model=len(complete), n_mrs_levels=complete[outcome].nunique())
    try:
        result = effects.fit_score_effect(complete, outcome, covariates, complete.pc1, model)
        interval = [result[key] for key in ("or_per_input_unit", "or_per_input_unit_wald_low",
                                            "or_per_input_unit_wald_high", "se_per_input_unit")]
        if not np.isfinite(interval).all() or min(interval) <= 0:
            raise ValueError("PC1 odds ratio, interval or standard error is invalid.")
        if "mean_fdc" in covariates and "mean_fdc" in result["base_dropped"].split(";"):
            raise ValueError("Mean FDC was not estimable in the baseline design.")
        lr = max(0.0, 2 * (result["llf_extended"] - result["llf_base"]))
        wald = result["beta_per_model_sd"] / result["se_per_model_sd"]
        return dict(row | result, lr_chi2=lr, p_lrt=float(chi2.sf(lr, 1)),
                    p_wald=float(2 * norm.sf(abs(wald))), status="ok", reason="")
    except DATA_ERRORS as exc:
        return dict(row, status="failed", reason=str(exc))


def main():
    args = parse_args()
    out = args.out_root.expanduser().resolve() / f"lesion_nt_fixed9_{datetime.now():%Y%m%d_%H%M%S_%f}"
    out.mkdir(parents=True, exist_ok=False)
    print(f"Results: {out}", flush=True)
    audit = dict(status="started", run_mode="check_only" if args.check_only else "fit",
                 retained=list(FEATURES), excluded=list(EXCLUDED),
                 pca="One lesion Fisher Z PCA on the union of three C3 4S156 discovery rosters; "
                     "StandardScaler, full SVD, equal-positive direction, discovery-sample PC1 SD.",
                 upstream_commit=core.UPSTREAM_REV)
    try:
        upstream = core.get_upstream()
        model = upstream["06"]
        lesion, audit["lesion_input"] = read_lesion(args, model)
        reference = core.load_inputs(args, upstream)
        audit["fdc_inputs"] = {tag: frame.attrs["audit"] for tag, frame in reference.items()}
        audit["source_inputs"] = {key: getattr(args, key) for key in
                                  ("clinical_csv1", "clinical_csv2", "cst_load_csv", "baseline_sas", "sas_id_col")}
        covariates = [*model.clinical_candidate_covariates, "cst_load(%)"]
        if not args.clinical_cst_only:
            covariates.append("mean_fdc")
        audit["covariates"] = covariates

        frames, counts = {}, []
        for tag, frame in reference.items():
            outcomes = [f"{tag}_mrs", *covariates]
            values = lesion.reindex(frame.index)
            frames[tag] = frame[outcomes].join(values, validate="one_to_one")
            has_nine = values.notna().all(axis=1)
            model_cases = frame[outcomes].notna().all(axis=1) & has_nine
            counts.append(dict(timepoint=tag, n_reference=len(frame),
                               n_id_matched=int(frame.index.isin(lesion.index).sum()),
                               n_complete_nine=int(has_nine.sum()),
                               n_valid_mrs=int(frame[outcomes[0]].notna().sum()),
                               n_complete_mrs_and_covariates=int(frame[outcomes].notna().all(axis=1).sum()),
                               n_model=int(model_cases.sum()),
                               n_model_mrs_levels=int(frame.loc[model_cases, outcomes[0]].nunique())))
        roster = reference[TAGS[0]].index.union(reference[TAGS[1]].index).union(reference[TAGS[2]].index)
        pooled = lesion.reindex(roster).dropna()
        audit["coverage"] = dict(n_unique_reference=len(roster), n_pca_complete_nine=len(pooled),
                                 n_lesion_ids_outside_reference=int((~lesion.index.isin(roster)).sum()))
        count_table = pd.DataFrame(counts)
        core.write_csv(out / "sample_counts.csv", count_table)
        print(count_table.to_string(index=False), flush=True)
        print(f"Pooled PCA: {len(pooled)}/{len(roster)} discovery patients with nine valid values.", flush=True)
        constant = pooled.columns[pooled.nunique() < 2].tolist()
        if len(pooled) < 2 or constant:
            raise ValueError(f"Unusable pooled PCA input: N={len(pooled)}, constant columns={constant}.")
        if args.check_only:
            poor = count_table.loc[(count_table.n_model < 20) | (count_table.n_model_mrs_levels < 2), "timepoint"]
            if not poor.empty:
                raise ValueError(f"Insufficient paired model input at {', '.join(poor)}.")
            audit["status"] = "checked"
            return 0

        # SIGNED identifies the preserved sign of lesion Fisher Z, as in the C3 PCA helper.
        scores, status = effects.freeze_nine({"SIGNED": frames}, FEATURES, upstream, out, allow_single_mode=True)
        audit["pca_result"] = status.iloc[0].to_dict()
        results = pd.DataFrame([ordinal_row(frames[tag], tag, scores["SIGNED", tag], covariates, model)
                                for tag in TAGS])
        raw = results.reindex(columns=["p_lrt"])["p_lrt"]
        results["p_lrt_holm_3_timepoints"] = pd.Series(
            multipletests(raw.fillna(1.0).to_numpy(), method="holm")[1], index=results.index
        ).where(raw.notna())
        core.write_csv(out / "pc1_mrs_ordinal.csv", results)
        columns = ["timepoint", "n_model", "or_per_input_unit", "or_per_input_unit_wald_low",
                   "or_per_input_unit_wald_high", "delta_aic", "p_lrt_holm_3_timepoints", "status", "reason"]
        print(results.reindex(columns=columns).to_string(index=False), flush=True)
        audit["status"] = "complete" if results.status.eq("ok").all() else "model_failure"
        return 0 if audit["status"] == "complete" else 2
    except DATA_ERRORS as exc:
        audit.update(status="failed", error=str(exc))
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    finally:
        core.write_json(out / "run_manifest.json", audit)


if __name__ == "__main__":
    raise SystemExit(main())
