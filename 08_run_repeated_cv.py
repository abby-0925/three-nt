#!/usr/bin/env python3
"""Offline repeated patient-level five-fold CV for the S156 ordinal mRS analysis."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile

# One BLAS thread per fit; --jobs controls the number of simultaneous CPU fits.
for _key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd

from cv_inputs import add_input_args, load_inputs, make_folds
from cv_models import run_fold


HERE = Path(__file__).resolve().parent
UPSTREAM_REV = "f9b83d0229ff37fad4a2b9a96172f89d0500c3c6"
SOURCE_FILES = {
    "04": ("04_run_univariate_ordinal_regression.py", "c8b4c96a220bab25ac131d6ff1b8c327b5a56c011ae871d0a3e97e8c34b739ed"),
    "05": ("05_run_pca_on_significant_fdnt_features.py", "4e98d1f6568c80828fcd26fb53142a83fa2a32b956deb559ec238f1e986bcc8d"),
    "06": ("06_compare_pca_ordinal_models.py", "19bf96c869da35ab342b99f8deceded786d37ea774ff4355ee546116870586a4"),
}
TAGS = ("m3", "m6", "m12")
PROB_COLS = {model: [f"{model}_p{k}" for k in range(7)] for model in ("m3", "m4")}
JOB_STATE = {}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def get_upstream():
    modules = {}
    for stage, (filename, expected) in SOURCE_FILES.items():
        path = HERE / "upstream" / filename
        if sha256(path) != expected:
            raise ValueError(f"Upstream script has changed: {path}. Use the distributed copy.")
        spec = importlib.util.spec_from_file_location(f"fdnt_source_{stage}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        modules[stage] = module
    return modules


@contextmanager
def output_lock(directory):
    # The OS releases the lock automatically if the run is interrupted.
    with (directory / ".cv.lock").open("a+b") as handle:
        handle.seek(0, 2)
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Output directory is in use: {directory}") from exc
        yield


@contextmanager
def atomic_writer(path):
    handle = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False)
    try:
        with handle:
            yield handle
        os.replace(handle.name, path)
    finally:
        Path(handle.name).unlink(missing_ok=True)


def json_value(value):
    if isinstance(value, dict):
        return {k: json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    if value is pd.NA:
        return None
    return value


def write_json(path, data):
    with atomic_writer(path) as handle:
        json.dump(json_value(data), handle, ensure_ascii=False, allow_nan=False)


def write_csv(path, frame):
    with atomic_writer(path) as handle:
        frame.to_csv(handle, index=False)


def fingerprint(frame):
    h = hashlib.sha256()
    h.update(repr(list(zip(frame.columns, frame.dtypes.astype(str)))).encode("utf-8"))
    h.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
    return h.hexdigest()


def initialize_jobs(frames, assignments, features, covariates):
    split = assignments.pivot(index="id", columns="repeat", values="fold")
    JOB_STATE.update(frames=frames, split=split, features=features, covariates=covariates,
                     upstream=get_upstream())


def fit_job(key):
    tag, repeat, fold = key
    state = JOB_STATE
    frame = state["frames"][tag]
    outcome = f"{tag}_mrs"
    members = state["split"][repeat].loc[frame.index]
    test_mask = members.eq(fold)
    result = run_fold(frame.loc[~test_mask], frame.loc[test_mask], outcome, state["features"],
                      state["covariates"], state["upstream"])
    # Define the coverage denominator without reference to which NTs passed screening.
    test = frame.loc[test_mask]
    eligible = test[outcome].isin(range(7)) & test[state["covariates"]].notna().all(axis=1)
    expected = set(test.index)
    pred = result["predictions"]
    if len(pred) != len(expected) or {x["id"] for x in pred} != expected:
        raise RuntimeError(f"Fold did not account for every test patient: {key}")
    for row in pred:
        row["eligible"] = bool(eligible.at[row["id"]])
    return key, result


def checkpoint_path(output, key):
    tag, repeat, fold = key
    return output / "checkpoints" / f"{tag}_r{repeat:03d}_f{fold}.json"


def collect_results(output, keys):
    tables = {name: [] for name in ("predictions", "screening", "pca", "diagnostics")}
    for key in keys:
        tag, repeat, fold = key
        result = json.loads(checkpoint_path(output, key).read_text(encoding="utf-8"))
        for name in tables:
            rows = [result[name]] if name == "diagnostics" else result[name]
            tables[name].extend(dict(timepoint=tag, repeat=repeat, fold=fold, **row) for row in rows)
    frames = {name: pd.DataFrame(rows) for name, rows in tables.items()}
    if frames["pca"].empty:
        frames["pca"] = pd.DataFrame(columns=["timepoint", "repeat", "fold", "feature", "mean",
                                               "scale", "pca_center", "weight",
                                               "pc1_explained_variance", "n_pca"])
    return frames


def add_losses(predictions):
    for cols in PROB_COLS.values():
        for col in cols:
            if col not in predictions:
                predictions[col] = np.nan
    ok = predictions.status.eq("ok")
    if (ok & ~predictions.eligible).any():
        raise ValueError("A scored patient failed baseline eligibility checks.")
    y = predictions.loc[ok, "y"].astype(int).to_numpy()
    for model, cols in PROB_COLS.items():
        probs = predictions.loc[ok, cols].to_numpy(dtype=float)
        if not (np.isfinite(probs).all() and (probs >= 0).all() and (probs <= 1).all()
                and np.allclose(probs.sum(axis=1), 1, atol=1e-8, rtol=0)):
            raise ValueError(f"Invalid {model} ordinal probabilities")
        observed = probs[np.arange(len(y)), y]
        # Finite, explicit loss convention shared by M3 and M4, including numerical underflow.
        losses = -np.log(np.maximum(observed, np.finfo(np.float64).eps))
        predictions[f"{model}_logloss"] = np.nan
        predictions.loc[ok, f"{model}_logloss"] = losses
    return predictions


def summarize(pred, diagnostics):
    rows = []
    for (tag, repeat), group in pred.groupby(["timepoint", "repeat"], sort=False):
        n_eligible = int(group.eligible.sum())
        paired = group.loc[group.status.eq("ok")]
        n = len(paired)
        d = diagnostics.loc[diagnostics.timepoint.eq(tag) & diagnostics.repeat.eq(repeat)]
        base, extended = paired[["m3_logloss", "m4_logloss"]].mean()
        full = n_eligible > 0 and n == n_eligible and not d.status.eq("failed").any()
        rows.append(dict(timepoint=tag, repeat=repeat, n_present=len(group), n_eligible=n_eligible,
                         n_scored=n, coverage=n / n_eligible if n_eligible else np.nan,
                         complete_coverage=full,
                         n_fallback_folds=int(d.status.eq("fallback").sum()),
                         n_failed_folds=int(d.status.eq("failed").sum()),
                         m3_logloss=base if full else np.nan, m4_logloss=extended if full else np.nan,
                         delta_logloss=base - extended if full else np.nan,
                         available_m3_logloss=base, available_m4_logloss=extended,
                         available_delta_logloss=base - extended))
    by_repeat = pd.DataFrame(rows)
    rows = []
    for tag, group in by_repeat.groupby("timepoint", sort=False):
        comparable = group.available_delta_logloss.notna()
        full = bool(group.complete_coverage.all())
        # Average per-repeat pooled patient losses, never average the predicted probabilities first.
        rows.append(dict(timepoint=tag, n_repeats=len(group), n_evaluable_repeats=int(comparable.sum()),
                         n_full_coverage_repeats=int(group.complete_coverage.sum()),
                         n_patient_repeats_eligible=int(group.n_eligible.sum()),
                         n_patient_repeats_scored=int(group.n_scored.sum()),
                         min_repeat_coverage=group.coverage.min(),
                         n_fallback_folds=int(group.n_fallback_folds.sum()),
                         n_failed_folds=int(group.n_failed_folds.sum()),
                         m3_logloss=group.m3_logloss.mean() if full else np.nan,
                         m4_logloss=group.m4_logloss.mean() if full else np.nan,
                         delta_logloss=group.delta_logloss.mean() if full else np.nan,
                         available_m3_logloss=group.available_m3_logloss.mean(),
                         available_m4_logloss=group.available_m4_logloss.mean(),
                         available_delta_logloss=group.available_delta_logloss.mean(),
                         complete_coverage=full))
    return by_repeat, pd.DataFrame(rows)


def execute(args):
    upstream = get_upstream()
    frames = load_inputs(args, upstream)
    covariates = [*upstream["06"].clinical_candidate_covariates, "cst_load(%)", "mean_fdc"]
    if args.check_only or args.baseline_sas:
        for tag, frame in frames.items():
            audit = frame.attrs["audit"]
            print(f"{tag}: FDNT={audit['n_fdnt']}, matched clinical IDs={audit['n_joined']}, "
                  f"valid mRS={audit['n_observed_outcome']}, "
                  f"complete outcome and 11 covariates={audit['n_complete_outcome_and_covariates']}")
            if args.baseline_sas:
                other = [name for name in covariates if name not in {"d_hypt", "d_diab", "d_lipid"}]
                before = int(frame[[f"{tag}_mrs", *other]].notna().all(axis=1).sum())
                audit["n_complete_except_three_baseline_fields"] = before
                audit["n_excluded_due_to_three_baseline_fields"] = before - audit["n_complete_outcome_and_covariates"]
                print(f"{tag}: otherwise eligible={before}, excluded for missing baseline fields="
                      f"{audit['n_excluded_due_to_three_baseline_fields']}", flush=True)
    if args.check_only:
        return 0
    features = [x.lower() for x in upstream["04"].feature_cols]
    assignments = make_folds(frames, args.repeats, args.seed)
    settings = dict(upstream_commit=UPSTREAM_REV, repeats=args.repeats, seed=args.seed, folds=5,
                    features=features, covariates=covariates, outcomes=list(TAGS),
                    python=sys.version.split()[0],
                    packages={p: importlib.metadata.version(p) for p in
                              ["numpy", "pandas", "scipy", "statsmodels", "scikit-learn", "matplotlib"]},
                    input_fingerprints={tag: fingerprint(frame) for tag, frame in frames.items()},
                    assignment_fingerprint=fingerprint(assignments),
                    code={n: sha256(HERE / n) for n in
                          [Path(__file__).name, "cv_inputs.py", "cv_models.py"]})
    if args.baseline_sas:
        settings["baseline_sas"] = {
            "path": str(Path(args.baseline_sas).expanduser().resolve()),
            "id_column": args.sas_id_col,
            "column_mapping": args.sas_column,
            "encoding": args.sas_encoding,
            "audit": {t: frames[t].attrs["audit"]["baseline_sas"] for t in TAGS},
        }
    output = args.out_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with output_lock(output):
        manifest = output / "run_manifest.json"
        if manifest.exists():
            previous = json.loads(manifest.read_text(encoding="utf-8"))
            if not args.resume or previous["settings"] != settings:
                raise ValueError("Existing run: use a fresh --out-dir, or --resume with identical inputs, settings and code.")
        else:
            if any(p.name != ".cv.lock" for p in output.iterdir()):
                raise ValueError(f"Choose an empty output directory: {output}")
            write_json(manifest, dict(settings=settings, inputs={tag: f.attrs.get("audit", {})
                                                                 for tag, f in frames.items()}))
        write_csv(output / "fold_assignments.csv", assignments)
        (output / "checkpoints").mkdir(exist_ok=True)
        keys = [(tag, r, k) for r in range(1, args.repeats + 1) for k in range(1, 6) for tag in TAGS]
        pending = [key for key in keys if not checkpoint_path(output, key).is_file()]
        completed = len(keys) - len(pending)
        print(f"Patient IDs: {assignments.id.nunique()}; pending fits: {len(pending)}/{len(keys)}", flush=True)
        pool = None
        if pending:
            init = (frames, assignments, features, covariates)
            if args.jobs == 1:
                initialize_jobs(*init)
                results = map(fit_job, pending)
            else:
                pool = ProcessPoolExecutor(max_workers=args.jobs, initializer=initialize_jobs, initargs=init)
                results = pool.map(fit_job, pending, chunksize=1)
            try:
                for key, result in results:
                    write_json(checkpoint_path(output, key), result)
                    completed += 1
                    print(f"{completed}/{len(keys)} {key} {result['diagnostics']['status']}", flush=True)
            finally:
                if pool is not None:
                    pool.shutdown(wait=True, cancel_futures=True)
        tables = collect_results(output, keys)
        pred = add_losses(tables["predictions"])
        by_repeat, by_tag = summarize(pred, tables["diagnostics"])
        for name, table in (("oof_predictions", pred), ("fold_screening", tables["screening"]),
                            ("fold_pca", tables["pca"]), ("fold_diagnostics", tables["diagnostics"]),
                            ("gain_by_repeat", by_repeat), ("gain_by_timepoint", by_tag)):
            write_csv(output / f"{name}.csv", table)
        print(by_tag[["timepoint", "delta_logloss", "min_repeat_coverage", "n_failed_folds"]].to_string(index=False))
        print(f"Results: {output}", flush=True)
        return 0 if by_tag.complete_coverage.all() and not by_tag.n_failed_folds.any() else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_input_args(parser)
    parser.add_argument("--out-dir", type=Path, help="New or empty results directory; required unless --check-only")
    parser.add_argument("--check-only", action="store_true",
                        help="Read and match inputs, report eligibility, then exit before fitting or writing results")
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--resume", action="store_true", help="Reuse completed folds in an identical run")
    args = parser.parse_args()
    if not args.check_only and args.out_dir is None:
        parser.error("--out-dir is required unless --check-only is set")
    if args.repeats < 1 or args.jobs < 1 or not 0 <= args.seed < 2**32:
        parser.error("repeats and jobs must be positive; seed must be in [0, 2**32)")
    return execute(args)


if __name__ == "__main__":
    sys.exit(main())
