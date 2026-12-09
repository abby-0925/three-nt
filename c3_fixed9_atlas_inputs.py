"""Read native C3 atlas-specific FDC inputs for the fixed nine-template analysis."""

from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np
import pandas as pd


ROI_COUNTS = {"4S156": 156, "4S256": 256, "4S356": 356}
ID_COLUMNS = {"id", "subject_id", "selected_id", "patient_id", "participant_id",
              "sub_id", "subject", "subjectid", "patientid"}
PET_LABELS = {"roi", "roi_id", "roi_index", "parcel", "parcel_id", "region", "label"}
ROI_LABEL = re.compile(r"(?:(?:sdc[_ -]*)?(?:roi|parcel|region|label)[_ -]*)?(\d+)(?:\.0+)?")


def _atlas(atlas):
    atlas = str(atlas).upper()
    if atlas not in ROI_COUNTS:
        raise ValueError(f"Unknown atlas {atlas!r}; choose from {', '.join(ROI_COUNTS)}.")
    return atlas, ROI_COUNTS[atlas]


def _source(folder, names, *, required=True):
    targets = {name.casefold() for name in names}
    hits = sorted(p for p in folder.iterdir() if p.is_file() and p.name.casefold() in targets)
    if not hits and not required:
        return None
    if not hits:
        raise FileNotFoundError(f"{folder}: missing required file, expected one of {names}.")
    if len(hits) != 1:
        raise ValueError(f"{folder}: ambiguous paths for {names}: {hits}.")
    return hits[0]


def _read_csv(path, *, allow_unnamed_id=False):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        headers = [value.strip().casefold() for value in next(csv.reader(stream), [])]
    if allow_unnamed_id and headers and headers[0] in {"", "unnamed: 0"}:
        headers[0] = "unnamed: 0"
    if not headers or "" in headers or len(set(headers)) != len(headers):
        raise ValueError(f"{path}: missing or duplicated column headers.")
    table = pd.read_csv(path, header=0, names=headers, dtype=str, encoding="utf-8-sig")
    if table.empty:
        raise ValueError(f"{path}: no input rows.")
    return table


def _patients(path, *, allow_unnamed_id=False):
    table = _read_csv(path, allow_unnamed_id=allow_unnamed_id)
    names = ID_COLUMNS.intersection(table)
    if not names and allow_unnamed_id and table.columns[0] == "unnamed: 0":
        names = {table.columns[0]}
    if len(names) != 1:
        raise ValueError(f"{path}: expected exactly one patient ID header; found {sorted(names)}.")
    name = names.pop()
    try:
        # Match the C3 CV normalization for numeric IDs, including Excel strings and leading zeros.
        ids = pd.to_numeric(table.pop(name).str.strip(), errors="raise")
        ids = pd.Index(ids.astype("Int64").astype("string"), name="id")
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{path}: patient IDs must be integer valued.") from exc
    if ids.hasnans or ids.has_duplicates:
        raise ValueError(f"{path}: missing or duplicate normalized patient IDs.")
    if name == "unnamed: 0" and ids.tolist() == list(map(str, range(len(ids)))):
        raise ValueError(f"{path}: the unnamed first column looks like row numbers; supply an ID column.")
    table.index = ids
    return table


def _roi_id(value):
    match = ROI_LABEL.fullmatch(str(value).strip().casefold())
    return int(match[1]) if match else None


def _numeric(table, path):
    try:
        result = table.apply(pd.to_numeric, errors="raise").astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path}: expected numeric measurements.") from exc
    if np.isinf(result.to_numpy()).any():
        raise ValueError(f"{path}: infinite values are invalid.")
    return result


def _parcel_means(table, path, n_roi):
    parcels = sorted((number, column) for column in table
                     if (number := _roi_id(column)) is not None)
    if [number for number, _ in parcels] != list(range(1, n_roi + 1)):
        raise ValueError(f"{path}: expected one column for each ROI label 1–{n_roi}.")
    numeric = _numeric(table[[column for _, column in parcels]], path)
    numeric.columns = pd.RangeIndex(1, n_roi + 1)
    return numeric


def _template_token(value):
    value = str(value).strip().casefold()
    value = re.sub(r"^(?:fdc[_ -])?(?:abs[_ -])?(?:nt[_ -])?", "", value)
    value = re.sub(r"^(?:fisher[_ -]?z|n?valid[_ -]?roi)[_ -]", "", value)
    value = re.sub(r"_(?:parcellated|atlas_4s\d+|4s\d+)$", "", value)
    return re.sub(r"[^a-z0-9]", "", value)


def _features(table, path, aliases):
    tokens = {column: _template_token(column) for column in table}
    matched = {}
    for name, alias in aliases.items():
        keys = {_template_token(name), _template_token(alias)}
        choices = [column for column, token in tokens.items() if token in keys]
        if len(choices) != 1:
            raise ValueError(f"{path}: expected one template column for {name}; "
                             f"found {choices} for canonical name or alias {alias!r}.")
        matched[name] = choices[0]
    if len(set(matched.values())) != len(aliases):
        raise ValueError(f"{path}: one column resolved to several selected templates.")
    data = _numeric(table[list(matched.values())], path)
    data.columns = list(aliases)
    return data


def _pet_matrix(path, aliases, n_roi):
    table = _read_csv(path)
    labels = PET_LABELS.intersection(table)
    if len(labels) != 1:
        raise ValueError(f"{path}: expected exactly one named PET ROI column; found {sorted(labels)}.")
    rows = table.pop(labels.pop()).map(_roi_id)
    ref = list(range(1, n_roi + 1))
    if len(rows) != n_roi or set(rows) != set(ref):
        raise ValueError(f"{path}: expected one PET row for each label 1–{n_roi}.")
    table.index = rows.astype(int)
    selected = _features(table.loc[ref], path, aliases)
    if (selected.nunique(dropna=True) < 2).any():
        raise ValueError(f"{path}: invariant or empty PET template among the fixed nine.")
    return selected


def _signed_fisher_z(parcels, pet, minimum):
    x = parcels.to_numpy()
    z, roi_counts = {}, {}
    for name in pet:
        y = pet[name].to_numpy()
        keep = np.isfinite(x) & np.isfinite(y)
        n_pairs = keep.sum(axis=1)
        a = np.where(keep, x, 0)
        b = np.where(keep, y, 0)
        a -= keep * (a.sum(axis=1) / np.maximum(n_pairs, 1))[:, None]
        b -= keep * (b.sum(axis=1) / np.maximum(n_pairs, 1))[:, None]
        denominator = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        varies_x = np.where(keep, x, -np.inf).max(axis=1) > np.where(keep, x, np.inf).min(axis=1)
        varies_y = np.where(keep, y, -np.inf).max(axis=1) > np.where(keep, y, np.inf).min(axis=1)
        good = (n_pairs >= minimum) & varies_x & varies_y & (denominator > 0)
        r = np.divide((a * b).sum(axis=1), denominator, out=np.full(len(x), np.nan), where=good)
        z[name] = np.arctanh(np.clip(r, -.999999, .999999))
        roi_counts[name] = n_pairs
    return pd.DataFrame(z, index=parcels.index), pd.DataFrame(roi_counts, index=parcels.index)


def _validate_minimum(value, n_roi, mode):
    if not isinstance(value, int) or isinstance(value, bool) or not 3 <= value <= n_roi:
        raise ValueError(f"{mode} minimum valid ROI pairs must be an integer in 3–{n_roi}.")


def read_atlas_inputs(fdc_dir, atlas, feature_aliases, modes, signed_min_roi, abs_min_roi=None):
    """Return mode-specific Fisher Z frames, ABS-based mean FDC, and input QC."""
    atlas, n_roi = _atlas(atlas)
    fdc_dir = Path(fdc_dir).expanduser().resolve()
    if not fdc_dir.is_dir():
        raise FileNotFoundError(f"C3 FDC directory not found: {fdc_dir}")
    subfolders = [path for path in fdc_dir.iterdir()
                  if path.is_dir() and path.name.casefold() == atlas.casefold()]
    if len(subfolders) > 1:
        raise ValueError(f"{fdc_dir}: ambiguous atlas directories for {atlas}: {subfolders}")
    folder = subfolders[0] if subfolders else fdc_dir
    modes = tuple(modes)
    if not modes or len(set(modes)) != len(modes) or not set(modes) <= {"ABS", "SIGNED"}:
        raise ValueError("Expected one or both of ABS and SIGNED.")
    aliases = dict(feature_aliases)
    if len(aliases) != 9:
        raise ValueError("Expected nine distinct fixed template names and their archived aliases.")

    abs_roi_name = f"FDC_ABS_ROI_mean_{atlas}.csv"
    abs_roi_path = _source(folder, (abs_roi_name,), required=False)
    qc = dict(atlas=atlas, n_roi=n_roi, fdc_directory=str(folder), modes={},
              mean_fdc_definition="Equal-weight mean of finite ABS ROI means per patient")
    if abs_roi_path is None:
        mean_fdc = pd.Series(index=pd.Index([], dtype="string", name="id"), dtype=float, name="mean_fdc")
        qc.update(abs_roi_source=None, mean_fdc_status=f"Missing {abs_roi_name} in {folder}.")
    else:
        abs_roi = _parcel_means(_patients(abs_roi_path), abs_roi_path, n_roi)
        mean_fdc = abs_roi.mean(axis=1, skipna=True).rename("mean_fdc")
        qc.update(abs_roi_source=str(abs_roi_path), mean_fdc_status="present",
                  abs_roi_negative_cells=int(abs_roi.lt(0).sum().sum()))
        del abs_roi
    qc["n_finite_mean_fdc"] = int(mean_fdc.notna().sum())

    zs = {}
    for mode in modes:
        counts = None
        if mode == "ABS":
            source = _source(folder, (f"FDC_ABS_NT_FisherZ_{atlas}.csv",))
            z = _features(_patients(source), source, aliases)
            mode_qc = dict(fisher_z_source=str(source), minimum_valid_roi=abs_min_roi)
            if abs_min_roi is not None:
                _validate_minimum(abs_min_roi, n_roi, mode)
                count_file = _source(folder, (f"FDC_ABS_NT_NvalidROI_{atlas}.csv",
                                               f"FDC_ABS_NT_ValidROI_{atlas}.csv"))
                counts = _features(_patients(count_file), count_file, aliases)
                if set(counts.index) != set(z.index):
                    raise ValueError(f"{count_file}: patient IDs differ from ABS Fisher Z.")
                counts = counts.reindex(z.index)
                count_array = counts.to_numpy()
                count_array = count_array[np.isfinite(count_array)]
                if ((count_array < 0) | (count_array > n_roi)
                        | (count_array != np.floor(count_array))).any():
                    raise ValueError(f"{count_file}: invalid jointly valid ROI counts.")
                z = z.where(counts.ge(abs_min_roi))
                mode_qc["counts_source"] = str(count_file)
        else:
            _validate_minimum(signed_min_roi, n_roi, mode)
            source = _source(folder, (f"FDC_SIGNED_ROI_mean_{atlas}.csv",))
            pet_path = _source(folder, ("NT_receptor_matrix.csv", f"NT_receptor_matrix_{atlas}.csv"))
            pet = _pet_matrix(pet_path, aliases, n_roi)
            signed = _parcel_means(_patients(source), source, n_roi)
            z, counts = _signed_fisher_z(signed, pet, signed_min_roi)
            mode_qc = dict(signed_roi_source=str(source), pet_source=str(pet_path),
                           minimum_valid_roi=signed_min_roi)
        if counts is not None:
            mode_qc["minimum_observed_valid_pairs"] = (
                int(counts.min().min()) if counts.notna().any().any() else None
            )
        zs[mode] = z
        qc["modes"][mode] = dict(mode_qc, n_patients=len(z),
                                 n_complete_nine=int(z.notna().all(axis=1).sum()),
                                 missing_z_by_feature=z.isna().sum().to_dict(),
                                 n_missing_mean_fdc=int(mean_fdc.reindex(z.index).isna().sum()))
    return zs, mean_fdc, qc


def read_mean_sdc(path, atlas):
    """Read mean SDC, or calculate it as in the C3 CV from complete atlas ROIs."""
    _, n_roi = _atlas(atlas)
    path = Path(path).expanduser().resolve()
    data = _patients(path, allow_unnamed_id=True)
    means = [key for key in ("mean_sdc", "sdc_mean") if key in data]
    if len(means) > 1:
        raise ValueError(f"{path}: multiple patient-level mean SDC columns.")
    if means:
        result = _numeric(data[means], path)[means[0]]
    else:
        result = _parcel_means(data, path, n_roi).mean(axis=1, skipna=False)
    return result.rename("mean_sdc")
