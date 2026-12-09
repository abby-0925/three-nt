"""Read the public S156 inputs and assign whole patients to repeated folds."""
from __future__ import annotations

import argparse
import codecs
import json
from decimal import Decimal, InvalidOperation
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd


TIMEPOINTS = ("m3", "m6", "m12")
N_FOLDS = 5
SAS_FIELDS = ("d_hypt", "d_diab", "d_lipid")
SAS_FIELD_HINTS = {
    "id": ("id", "patient", "subject", "研究编号", "患者编号", "受试者", "登记号", "编号"),
    "d_hypt": ("hypt", "hyperten", "htn", "高血压"),
    "d_diab": ("diab", "diabetes", "糖尿病"),
    "d_lipid": ("lipid", "dyslip", "cholester", "血脂", "胆固醇"),
}


def add_input_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--tableone-root", default="tableone_outputs",
                        help="Root with s156/*_s156_m{3,6,12}.csv patient-level FDNT tables.")
    for tag in TIMEPOINTS:
        parser.add_argument(f"--{tag}-fdnt", metavar="CSV",
                            help=f"Explicit {tag} FDNT table; overrides discovery under --tableone-root.")
    parser.add_argument("--clinical-csv1", default="merged_clinical_lesion.csv")
    parser.add_argument("--clinical-csv2", default="phenotype.csv")
    parser.add_argument("--cst-load-csv", default="cst_load.csv")
    parser.add_argument("--fdnt-id-col", default="id")
    parser.add_argument("--clinical-id-col", default="id")
    parser.add_argument("--cst-id-col", default="id")
    parser.add_argument("--cst-load-col", default="cst_load(%)")
    parser.add_argument("--mean-fdc-col", default="mean_fdc")
    parser.add_argument("--baseline-sas", metavar="FILE.sas7bdat",
                        help="Baseline SAS7BDAT roster supplying d_hypt, d_diab and d_lipid.")
    parser.add_argument("--sas-id-col", default="id", help="Patient ID column in --baseline-sas.")
    parser.add_argument("--sas-encoding", metavar="ENCODING",
                        help="Decode selected SAS text fields with this codec (default: file encoding, else UTF-8).")
    parser.add_argument("--sas-column", action="append", default=[], metavar="TARGET=SOURCE",
                        help="Override one SAS field name, e.g. d_hypt=HTN_HISTORY. Repeat as needed.")


def _read_patients(path: Path, label: str, id_col: str, source: ModuleType) -> pd.DataFrame:
    data = source.read_csv_lower(path, label)
    source.require_columns(data, [id_col], label)
    try:
        ids = source.normalize_id(data[id_col])
    except (ValueError, TypeError, OverflowError):
        raise ValueError(f"{label} ({path}): expected integer-valued patient IDs.") from None
    if ids.isna().any() or ids.duplicated().any():
        raise ValueError(f"{label} ({path}): each row needs a unique nonmissing patient ID "
                         "after the public code's integer-ID normalization.")
    data[id_col] = ids
    return data


def _sas_text(value: object, encoding: str) -> str | None:
    if pd.isna(value):
        return None
    if isinstance(value, bytes):
        try:
            value = value.decode(encoding)
        except UnicodeDecodeError:
            raise ValueError(f"Cannot decode selected SAS text with {encoding!r}; specify --sas-encoding.") from None
    return str(value).strip().strip("\0").strip() or None


def _sas_header(value: object, encoding: str) -> str:
    # With read_sas(encoding=None), pandas reads header metadata as Latin-1
    # while preserving the bytes of text data. Recover the original field name.
    if isinstance(value, bytes):
        return value.decode(encoding, errors="replace").strip()
    text = str(value)
    try:
        return text.encode("latin-1").decode(encoding).strip()
    except UnicodeError:
        return text.strip()


def _sas_names(reader, args: argparse.Namespace, encoding: str) -> tuple[dict, dict[str, str]]:
    requested = {"id": args.sas_id_col, **{name: name for name in SAS_FIELDS}}
    overridden = set()
    for assignment in args.sas_column:
        target, separator, source = assignment.partition("=")
        target, source = target.strip().casefold(), source.strip()
        if not separator or target not in SAS_FIELDS or not source or target in overridden:
            raise ValueError(f"--sas-column must specify a unique TARGET=SOURCE, TARGET in {SAS_FIELDS}.")
        requested[target] = source
        overridden.add(target)

    names = {key: _sas_header(key, encoding) for key in reader.column_names}
    labels = {c.name: _sas_header(c.label, encoding) for c in getattr(reader, "columns", ())}
    found = {}
    problems = []
    for target, wanted in requested.items():
        matches = [key for key, name in names.items() if name.casefold() == wanted.strip().casefold()]
        if len(matches) == 1:
            found[target] = matches[0]
            continue
        candidates = [name for key, name in names.items() if any(
            hint in f"{name} {labels.get(key, '')}".casefold() for hint in SAS_FIELD_HINTS[target]
        )]
        flag = "--sas-id-col NAME" if target == "id" else f"--sas-column {target}=NAME"
        problems.append(f"{target}: {wanted!r} has {len(matches)} exact matches. "
                        f"Possible field names: {candidates[:20] or '(none by name or label)'}. Use {flag}.")
    if problems:
        raise ValueError("SAS field mapping failed. " + " ".join(problems)
                         + f" First field names: {list(names.values())[:20]}")
    if len(set(found.values())) != len(found):
        raise ValueError("A single SAS column cannot represent multiple baseline fields or serve as both ID and a covariate.")
    return found, {target: names[key] for target, key in found.items()}


def _sas_patient_id(value: object, encoding: str) -> str | None:
    text = _sas_text(value, encoding)
    if text is None:
        return None
    try:
        number = Decimal(text)
        if number.is_finite() and -(2 ** 63) <= number < 2 ** 63 and number == number.to_integral_value():
            return str(int(number))
    except InvalidOperation:
        pass
    return ""  # invalid nonmissing ID, cannot match a canonical clinical ID


def _read_baseline_sas(args: argparse.Namespace, cohort: pd.Index) -> tuple[pd.DataFrame, dict]:
    path = Path(args.baseline_sas).expanduser()
    rows = missing_ids = invalid_ids = 0
    parts = []
    # Full chunks are discarded after retaining the four fields for our roster.
    # Never ask pandas to decode unrelated character columns in the baseline file.
    with pd.read_sas(path, format="sas7bdat", encoding=None, chunksize=1024) as reader:
        encoding = args.sas_encoding or getattr(reader, "inferred_encoding", None)
        try:
            encoding = codecs.lookup(encoding or "utf-8").name
        except LookupError:
            if args.sas_encoding:
                raise ValueError(f"Unknown codec for --sas-encoding: {args.sas_encoding!r}.") from None
            encoding = "utf-8"
        fields, source_names = _sas_names(reader, args, encoding)
        for chunk in reader:
            rows += len(chunk)
            ids = chunk[fields["id"]].map(lambda v: _sas_patient_id(v, encoding))
            missing_ids += int(ids.isna().sum())
            invalid_ids += int(ids.eq("").sum())
            matched = ids.isin(cohort)
            if matched.any():
                kept = chunk.loc[matched, [fields[k] for k in SAS_FIELDS]].copy()
                kept.columns = list(SAS_FIELDS)
                kept.index = pd.Index(ids[matched], name="id")
                parts.append(kept)
    frame = pd.concat(parts) if parts else pd.DataFrame(columns=SAS_FIELDS, index=pd.Index([], name="id"))
    duplicate_count = frame.index[frame.index.duplicated(keep=False)].nunique()
    if duplicate_count:
        raise ValueError(f"Baseline SAS contains {duplicate_count} duplicated matched patient IDs; supply one baseline record per patient.")
    summary = {"path": str(path.resolve()), "id_column": source_names["id"],
               "columns": {field: source_names[field] for field in SAS_FIELDS}, "encoding": encoding,
               "n_sas_rows": rows, "n_sas_missing_id": missing_ids, "n_sas_invalid_id": invalid_ids}
    return frame, summary


def _baseline_code(value: object, encoding: str) -> str | None:
    text = _sas_text(value, encoding)
    if text is None:
        return None
    try:
        number = Decimal(text)
        if number.is_finite() and number == number.to_integral_value() and abs(number) <= 999:
            return str(int(number))
    except InvalidOperation:
        pass
    return text.casefold()


def _code_counts(series: pd.Series) -> dict[str, int]:
    # Unknown free text may identify a patient if a user maps the wrong field.
    # Give every such category an anonymous label while preserving its count.
    counts = series.dropna().value_counts().sort_index()
    output = {}
    for i, (code, n) in enumerate(counts.items(), 1):
        printable = code in {"yes", "no", "是", "否"} or (code.lstrip("-").isdigit() and len(code) <= 3)
        key = code if printable else f"<other code {i}>"
        output[key] = int(n)
    return output


def _coding(levels: set[str]) -> str:
    if not levels:
        return "no observed values"
    if levels == {"1"}:
        return "only 1 observed (0/1 vs 1/2 undetermined)"
    for allowed, name in [({"0", "1"}, "0/1"), ({"1", "2"}, "1/2"), ({"yes", "no"}, "yes/no"), ({"是", "否"}, "是/否")]:
        if levels <= allowed:
            return name
    return "unrecognized or mixed codes"


def _attach_baseline_sas(frames: dict[str, pd.DataFrame], args: argparse.Namespace) -> None:
    cohort = pd.Index(sorted(set().union(*(frame.index for frame in frames.values()))))
    sas, source = _read_baseline_sas(args, cohort)
    problems = []
    all_levels = {field: set() for field in SAS_FIELDS}
    print(f"Baseline SAS: {source['path']} | ID={source['id_column']} | rows={source['n_sas_rows']} | "
          f"missing ID={source['n_sas_missing_id']}, invalid ID={source['n_sas_invalid_id']}")
    for tag, frame in frames.items():
        incoming = sas.reindex(frame.index)
        matched = frame.index.isin(sas.index)
        observed = frame[f"{tag}_mrs"].notna()
        n_matched = int(matched.sum())
        fields = {}
        print(f"{tag} SAS match: {n_matched}/{len(frame)} patients; unmatched={len(frame) - n_matched}")
        if not n_matched:
            problems.append(f"{tag}: no FDNT/clinical patient ID matched the baseline SAS.")
        for field in SAS_FIELDS:
            before = frame[field].map(lambda v: _baseline_code(v, source["encoding"]))
            extra = incoming[field].map(lambda v: _baseline_code(v, source["encoding"]))
            conflicts = before.notna() & extra.notna() & before.ne(extra)
            fill = before.isna() & extra.notna()
            final = before.where(before.notna(), extra)
            levels = set(before.dropna()) | set(extra.dropna())
            all_levels[field].update(levels)
            coding = _coding(levels)
            fields[field] = {
                "n_filled": int(fill.sum()), "n_conflicts": int(conflicts.sum()),
                "n_missing_after": int(final.isna().sum()), "coding": coding,
                "csv_counts": _code_counts(before), "sas_counts": _code_counts(extra), "final_counts": _code_counts(final),
            }
            record = fields[field]
            line = (f"  {field} <- {source['columns'][field]}: filled={record['n_filled']}, "
                    f"missing={record['n_missing_after']}, conflicts={record['n_conflicts']}, "
                    f"codes={json.dumps(record['final_counts'], ensure_ascii=False)}")
            if record["n_conflicts"] or coding == "unrecognized or mixed codes":
                line += f"; SAS codes={json.dumps(record['sas_counts'], ensure_ascii=False)}"
            print(line)
            if conflicts.any():
                problems.append(f"{tag}/{field}: {int(conflicts.sum())} overlapping CSV/SAS values conflict.")
            if coding == "unrecognized or mixed codes":
                problems.append(f"{tag}/{field}: {coding}; verify codebook and source-column mapping.")
            if not final[observed].notna().any():
                problems.append(f"{tag}/{field}: no usable values in patients with observed mRS.")
            frame[field] = final
        audit = {**source, "n_matched": n_matched, "n_unmatched": int(len(frame) - n_matched),
                 "n_matched_with_observed_mrs": int((matched & observed).sum()), "fields": fields}
        frame.attrs["audit"]["baseline_sas"] = audit
    for field, levels in all_levels.items():
        if _coding(levels) == "unrecognized or mixed codes":
            problems.append(f"{field}: incompatible or unknown codes across the three timepoints.")
    if problems:
        raise ValueError("Baseline SAS checks failed. " + " ".join(problems))


def load_inputs(args: argparse.Namespace, upstream: dict[str, ModuleType]) -> dict[str, pd.DataFrame]:
    """Return per-month FDNT/clinical intersections, indexed by the canonical patient ID.

    Each filtered FDNT file defines initial membership at its own timepoint.
    Clinical CSV 1 supplies the patient roster, CSV 2 adds columns absent from 1,
    and the dedicated CST file supplies CST load. Rows lacking measurements or
    valid outcomes stay in the joined frame for fold-level eligibility accounting.
    Clinical TableOne summary files and previously calculated scores are unused.
    """
    screening, models = upstream["04"], upstream["06"]
    clinical_id = args.clinical_id_col.strip().lower()
    cst_id = args.cst_id_col.strip().lower()
    fdnt_id = args.fdnt_id_col.strip().lower()
    load_col = args.cst_load_col.strip().lower()
    mean_col = args.mean_fdc_col.strip().lower()
    clinical1 = _read_patients(Path(args.clinical_csv1).expanduser(), "clinical CSV 1", clinical_id, models)
    clinical2 = _read_patients(Path(args.clinical_csv2).expanduser(), "clinical CSV 2", clinical_id, models)
    cst = _read_patients(Path(args.cst_load_csv).expanduser(), "CST load", cst_id, models)
    models.require_columns(cst, [load_col], "CST load")
    clinical = models.merge_clinical_tables(clinical1, clinical2, clinical_id)
    clinical, cst_in_model = models.merge_cst_load(clinical, cst, cst_id, load_col)
    if "log_volume" not in clinical:
        models.require_columns(clinical, ["volume"], "clinical data")
        with np.errstate(divide="ignore", invalid="ignore"):
            clinical["log_volume"] = np.log1p(pd.to_numeric(clinical["volume"], errors="coerce"))
    clinical["cst_load(%)"] = clinical[cst_in_model]
    clinical = clinical.set_index("_merge_id", verify_integrity=True)
    fixed_clinical = list(models.clinical_candidate_covariates) + ["cst_load(%)"]
    outcomes = [f"{tag}_mrs" for tag in TIMEPOINTS]
    if getattr(args, "baseline_sas", None):
        for field in SAS_FIELDS:
            if field not in clinical:
                clinical[field] = pd.NA
    elif getattr(args, "sas_column", []) or getattr(args, "sas_encoding", None):
        raise ValueError("--sas-column and --sas-encoding require --baseline-sas.")
    models.require_columns(clinical, fixed_clinical + outcomes, "clinical data")
    for col in models.known_continuous_covariates & set(fixed_clinical):
        clinical[col] = pd.to_numeric(clinical[col], errors="coerce")
    clinical = clinical[fixed_clinical + outcomes].replace([np.inf, -np.inf], np.nan)
    for outcome in outcomes:
        clinical[outcome] = models.valid_mrs(clinical[outcome])

    frames = {}
    root = Path(args.tableone_root).expanduser()
    for tag in TIMEPOINTS:
        explicit = getattr(args, f"{tag}_fdnt")
        path = Path(explicit).expanduser() if explicit else models.find_filtered_fdnt_file(root, tag)
        fdnt = _read_patients(path, f"S156 {tag} FDNT", fdnt_id, models)
        features = screening.select_feature_columns(fdnt, fdnt_id)
        models.require_columns(fdnt, [mean_col], f"S156 {tag} FDNT")
        fdnt = fdnt.set_index(fdnt_id, verify_integrity=True)[features + [mean_col]]
        fdnt = fdnt.rename(columns={mean_col: "mean_fdc"}).apply(pd.to_numeric, errors="coerce")
        fdnt = fdnt.replace([np.inf, -np.inf], np.nan)
        outcome = f"{tag}_mrs"
        frame = fdnt.join(clinical[fixed_clinical + [outcome]], how="inner", validate="one_to_one")
        if frame.empty:
            raise ValueError(f"{tag}: no common patient IDs between {path} and clinical CSV 1.")
        frame.index.name = "id"
        frame.attrs["audit"] = {
            "fdnt_path": str(path.resolve()),
            "n_fdnt": len(fdnt),
            "n_clinical_roster": len(clinical),
            "n_fdnt_without_clinical": len(fdnt) - len(frame),
            "n_joined": len(frame),
            "n_observed_outcome": int(frame[outcome].notna().sum()),
            "n_missing_or_invalid_outcome": int(frame[outcome].isna().sum()),
        }
        frames[tag] = frame
    if getattr(args, "baseline_sas", None):
        _attach_baseline_sas(frames, args)
    for tag, frame in frames.items():
        needed = fixed_clinical + ["mean_fdc", f"{tag}_mrs"]
        frame.attrs["audit"]["n_complete_outcome_and_covariates"] = int(frame[needed].notna().all(axis=1).sum())
    return frames


def make_folds(frames: dict[str, pd.DataFrame], repeats: int, seed: int) -> pd.DataFrame:
    """Assign the union of patients to five folds, balancing each month's mRS.

    The greedy procedure balances each observed level plus missingness at each
    timepoint. Fold sizes differ by at most one. Rare levels and correlated
    outcomes can prevent exact marginal balance. Outcomes enter only this
    allocation step and subsequent training/evaluation on the relevant split.
    """
    if repeats < 1 or seed < 0:
        raise ValueError("repeats must be positive and seed must be nonnegative.")
    ids = pd.Index(sorted(set().union(*(frame.index for frame in frames.values()))), name="id")
    if len(ids) < N_FOLDS:
        raise ValueError(f"Five-fold CV needs at least {N_FOLDS} distinct patients (found {len(ids)}).")

    # Disjoint label ranges for the three timepoints: 0..6 = mRS, 7 = missing.
    labels = np.column_stack([
        frames[tag][f"{tag}_mrs"].reindex(ids).fillna(7).to_numpy(dtype=int) + 8 * j
        for j, tag in enumerate(TIMEPOINTS)
    ])
    totals = np.bincount(labels.ravel(), minlength=8 * len(TIMEPOINTS))
    frequencies = totals[labels]
    rarity = (1.0 / frequencies).sum(axis=1)
    rng = np.random.default_rng(seed)
    results = []
    for repeat in range(1, repeats + 1):
        remaining = np.full(N_FOLDS, len(ids) // N_FOLDS, dtype=int)
        remaining[rng.permutation(N_FOLDS)[:len(ids) % N_FOLDS]] += 1
        counts = np.zeros((N_FOLDS, len(totals)), dtype=int)
        folds = np.zeros(len(ids), dtype=int)
        shuffled = rng.permutation(len(ids))
        order = shuffled[np.argsort(-rarity[shuffled], kind="stable")]
        for patient in order:
            available = np.flatnonzero(remaining > 0)
            # Prefer folds currently containing the smallest shares of this
            # patient's three outcome levels. Break ties by capacity, then seed.
            shares = counts[available][:, labels[patient]] / frequencies[patient]
            costs = shares.sum(axis=1)
            candidates = available[np.isclose(costs, costs.min(), rtol=0, atol=1e-12)]
            candidates = candidates[remaining[candidates] == remaining[candidates].max()]
            fold = int(rng.choice(candidates))
            remaining[fold] -= 1
            counts[fold, labels[patient]] += 1
            folds[patient] = fold + 1
        results.append(pd.DataFrame({"id": ids, "repeat": repeat, "fold": folds}))
    return pd.concat(results, ignore_index=True)
