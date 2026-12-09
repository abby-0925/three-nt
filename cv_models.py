"""Fold-local implementations for the S156 ordinal mRS comparison."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.miscmodels.ordinal_model import OrderedModel
from statsmodels.tools.sm_exceptions import ConvergenceWarning


FIT_ERRORS = (ValueError, RuntimeError, FloatingPointError, ArithmeticError, np.linalg.LinAlgError)


def _screen(train, outcome, features, covariates, univariate, pca_module, alpha):
    rows = []
    for feature in features:
        row = {"feature": feature, "n": 0, "beta": np.nan, "p": np.nan, "error": ""}
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                stats = univariate.fit_ordinal(train, feature, outcome, covariates)
            row["n"] = stats["n"]
            if any(issubclass(item.category, ConvergenceWarning) for item in caught):
                raise ValueError("Screening ordinal model failed to converge")
            if not np.isfinite(stats["beta"]) or not 0 <= stats["p"] <= 1:
                raise ValueError("Invalid coefficient or Wald P value")
            row.update(beta=stats["beta"], p=stats["p"])
        except FIT_ERRORS as exc:
            row["error"] = str(exc)
        rows.append(row)
    table = univariate.adjust_pvalues(pd.DataFrame(rows))
    selected, _ = pca_module.select_bonferroni_features(table, alpha)
    table["selected"] = table["feature"].isin(selected)
    table["n_valid_tests"] = int(table["p"].notna().sum())
    return selected, table.drop(columns="p_fdr_bh")


def _project_pc(train, test, selected, pca_module):
    # This is 05's complete-case PCA policy. The index is a validated patient ID.
    matrix = train[selected].dropna()
    if len(matrix) < 2 or (matrix.nunique() < 2).all():
        raise ValueError("Insufficient complete, variable training features for PCA")
    pca = pca_module.run_pca(matrix)
    means, scales = pca["scaler_mean"], pca["scaler_scale"]
    weights = pca["components"][0]
    center = np.asarray(pca["x_scaled"]).mean(axis=0)

    def project(frame):
        standardized = (frame[selected].to_numpy(dtype=float) - means) / scales
        scores = (standardized - center) @ weights
        return pd.Series(scores, index=frame.index, name="pc1")

    train_scores = project(train)
    if not np.allclose(train_scores.loc[matrix.index], pca["scores"][:, 0], atol=1e-8):
        raise ValueError("Training PC1 projection disagrees with script 05")
    records = [
        {"feature": f, "mean": m, "scale": s, "pca_center": c, "weight": w,
         "pc1_explained_variance": pca["explained_ratio"][0], "n_pca": len(matrix)}
        for f, m, s, c, w in zip(selected, means, scales, center, weights)
    ]
    return train_scores, project(test), records


def _test_design(train, test, terms, columns, model_module):
    """Encode held-out covariates using the training levels, means and sample SDs."""
    continuous, categorical = model_module.split_terms(train, terms)
    pieces = []
    invalid = pd.Series("", index=test.index, dtype=object)
    for col in terms:
        missing = test[col].isna() & invalid.eq("")
        invalid.loc[missing] = "Missing " + col
    for col in continuous:
        if col in columns:
            pieces.append(((test[col] - train[col].mean()) / train[col].std(ddof=1)).rename(col))
    for col in categorical:
        levels = pd.Categorical(train[col]).categories
        unknown = test[col].notna() & ~test[col].isin(levels) & invalid.eq("")
        invalid.loc[unknown] = "Unseen training level for " + col
        coded = pd.Series(pd.Categorical(test[col], categories=levels), index=test.index, name=col)
        pieces.append(pd.get_dummies(coded, prefix=col, drop_first=True, dtype=float))
    encoded = pd.concat(pieces, axis=1) if pieces else pd.DataFrame(index=test.index)
    return encoded.loc[:, columns].astype(float), invalid


def _fit_predict(common, test, outcome, terms, model_module):
    y, design, dropped = model_module.build_design(common, outcome, terms)
    if len(y) < max(10, design.shape[1] + 3):
        raise ValueError("Too few complete training cases for expanded design")
    if design.shape[1] == 0:
        raise ValueError("Training design contains no variable predictors")
    if "pc1" in terms and "pc1" not in design:
        raise ValueError("PC1 has no training variation on the paired model sample")
    levels = sorted(int(k) for k in y.unique())
    if len(levels) < 2:
        raise ValueError("Training outcome has fewer than two mRS levels")
    if np.linalg.matrix_rank(design.to_numpy()) < design.shape[1]:
        raise ValueError("Training design is rank-deficient")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = OrderedModel(y, design, distr="logit").fit(method="bfgs", disp=False, maxiter=500)
    if not fit.mle_retvals.get("converged", False) or not np.isfinite(fit.params).all():
        raise ValueError("Ordinal outcome model failed to converge or returned nonfinite coefficients")

    x_test, invalid = _test_design(common, test, terms, design.columns, model_module)
    eligible = invalid.eq("")
    predictions = pd.DataFrame(np.nan, index=test.index, columns=range(7))
    if eligible.any():
        local = np.asarray(fit.model.predict(fit.params, exog=x_test.loc[eligible]))
        if local.shape != (int(eligible.sum()), len(levels)):
            raise ValueError("Unexpected ordinal probability dimensions")
        valid = (np.isfinite(local).all(axis=1) & (local >= 0).all(axis=1)
                 & (local <= 1).all(axis=1) & np.isclose(local.sum(axis=1), 1, atol=1e-8))
        idx = x_test.index[eligible]
        invalid.loc[idx[~valid]] = "Invalid ordinal probabilities"
        predictions.loc[idx[valid], :] = 0.0
        predictions.loc[idx[valid], levels] = local[valid]
    return predictions, invalid, dropped, "; ".join(sorted({str(w.message) for w in caught}))


def run_fold(train: pd.DataFrame, test: pd.DataFrame, outcome: str, features: list[str],
             covariates: list[str], upstream: dict, *, alpha: float = 0.05, min_n: int = 20) -> dict:
    """Return paired predictions, screening and PCA rows, and one diagnostic record.

    Upstream maps '04', '05', '06' to the corresponding imported modules.
    Train and test indices must be unique, non-overlapping patient IDs.
    """
    if not train.index.is_unique or not test.index.is_unique or len(train.index.intersection(test.index)):
        raise ValueError("Training and validation patient IDs must be unique and disjoint")
    if not (0 < alpha < 1) or min_n < 2:
        raise ValueError("Invalid alpha or minimum model sample size")
    if len(set(features + covariates + [outcome])) != len(features + covariates) + 1:
        raise ValueError("Features, covariates and outcome must be distinct")

    univariate, pca_module, model_module = (upstream[k] for k in ("04", "05", "06"))
    train, test = (df.loc[:, [outcome] + covariates + features].copy() for df in (train, test))
    for data in (train, test):
        for name in features + covariates:
            if name in model_module.known_categorical_covariates:
                # Remove pandas category dictionaries originating outside this split.
                values = data[name].astype(object)
                data[name] = values.where(~values.isin([np.inf, -np.inf]))
            else:
                values = pd.to_numeric(data[name], errors="coerce").astype(float)
                data[name] = values.replace([np.inf, -np.inf], np.nan)
        data[outcome] = model_module.valid_mrs(data[outcome])
    n_train = len(train)
    train = train.loc[train[outcome].notna()].copy()

    selected, screening = _screen(train, outcome, features, covariates, univariate, pca_module, alpha)
    targets = test[outcome]
    pred = pd.DataFrame({"id": test.index, "y": targets, "status": "excluded", "reason": "",
                         "pc1": np.nan}, index=test.index)
    for prefix in ("m3", "m4"):
        for k in range(7):
            pred[f"{prefix}_p{k}"] = np.nan
    pca_rows = []
    n_valid = int(screening["p"].notna().sum())
    diag = {"status": "failed", "reason": "", "n_train": n_train, "n_test": len(test),
            "n_valid_tests": n_valid, "n_selected": len(selected), "n_pca": 0, "n_train_model": 0,
            "n_predicted": 0, "training_mrs_levels": "", "n_unseen_outcome_level": 0,
            "m3_dropped": "", "m4_dropped": "", "m3_warnings": "", "m4_warnings": ""}
    stage = "screening"
    try:
        if not n_valid:
            raise ValueError("All candidate screening tests failed")
        terms = list(covariates)
        has_pc = len(selected) >= 2
        if has_pc:
            stage = "PCA"
            train["pc1"], test["pc1"], pca_rows = _project_pc(train, test, selected, pca_module)
            diag["n_pca"] = pca_rows[0]["n_pca"]
            pred["pc1"] = test["pc1"]
            terms.append("pc1")
        stage = "paired training sample"
        common = train.dropna(subset=[outcome] + terms)
        diag["n_train_model"] = len(common)
        levels = np.sort(common[outcome].astype(int).unique())
        diag["training_mrs_levels"] = ";".join(str(v) for v in levels)
        if len(common) < min_n:
            raise ValueError(f"Too few paired training cases ({len(common)} < {min_n})")
        stage = "M3"
        base, bad3, dropped, warn = _fit_predict(common, test, outcome, covariates, model_module)
        diag.update(m3_dropped=";".join(dropped), m3_warnings=warn)
        if has_pc:
            stage = "M4"
            ext, bad4, dropped, warn = _fit_predict(common, test, outcome, terms, model_module)
            diag.update(m4_dropped=";".join(dropped), m4_warnings=warn)
        else:
            ext, bad4 = base, bad3
        for prefix, prob in (("m3", base), ("m4", ext)):
            pred.loc[:, [f"{prefix}_p{k}" for k in range(7)]] = prob.to_numpy()
        pred["reason"] = bad3.where(bad3.ne(""), bad4)
        pred.loc[targets.isna(), "reason"] = "Missing or invalid mRS"
        unseen_outcome = targets.notna() & ~targets.isin(levels)
        diag["n_unseen_outcome_level"] = int(unseen_outcome.sum())
        unseen_scored = unseen_outcome & pred["reason"].eq("")
        pred.loc[unseen_scored, ["status", "reason"]] = [
            "unseen_outcome_level", "Observed mRS level absent from paired training sample"
        ]
        ok = pred["reason"].eq("")
        pred.loc[ok, "status"] = "ok"
        diag.update(n_predicted=int(ok.sum()), status="ok" if has_pc else "fallback",
                    reason="" if has_pc else "Fewer than two selected features; used M3 for both predictions")
    except FIT_ERRORS as exc:
        diag["reason"] = f"{stage}: {exc}"
        pred["reason"] = diag["reason"]
    return {"predictions": pred.to_dict("records"), "screening": screening.to_dict("records"),
            "pca": pca_rows, "diagnostics": diag}
