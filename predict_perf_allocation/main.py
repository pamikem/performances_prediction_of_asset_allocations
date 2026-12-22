import gc
import json
import logging
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, r2_score
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import StratifiedKFold
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import MinMaxScaler

from predict_perf_allocation.svc import SVMTS
from predict_perf_allocation.svr import SVMRegTS

RET_COLS = [f"RET_{i}" for i in range(20, 0, -1)]
VOL_COLS = [f"SIGNED_VOLUME_{i}" for i in range(20, 0, -1)]
TURNOVER_COL = "MEDIAN_DAILY_TURNOVER"
GROUP_COL = "GROUP"
TS_COL = "TS"
TARGET_COL = "target"
SCORE_DECIMALS = 3
SVM_PARAMS = {
    "C": 0.1,
    "soft_dtw_gamma": 0.1,
    "lambda_": 1.0,
    "rbf_gamma": 1.0,
    "alpha": 0.0,
    "kernel_combination": "additive",
    "random_state": 1984,
    "max_memory_usage_fraction": 0.85
}

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
MODELS_DIR = PROJECT_ROOT / "models"
SAMPLE_SUBMISSION_PATH = RAW_DATA_DIR / "sample_submission.csv"


def _fit_transform_flattened_columns(df, cols):
    scaler = MinMaxScaler()
    values = df[cols].to_numpy(dtype=float)
    scaled_values = scaler.fit_transform(values.reshape(-1, 1)).reshape(values.shape)
    return scaled_values, scaler


def _transform_flattened_columns(df, cols, scaler):
    values = df[cols].to_numpy(dtype=float)
    return scaler.transform(values.reshape(-1, 1)).reshape(values.shape)


def _fit_transform_column(df, col):
    scaler = MinMaxScaler()
    values = df[[col]].to_numpy(dtype=float)
    return scaler.fit_transform(values), scaler


def _turnover_imputation_values(X_train):
    group_means = X_train.groupby(GROUP_COL)[TURNOVER_COL].mean()
    global_mean = X_train[TURNOVER_COL].mean()
    if pd.isna(global_mean):
        raise ValueError(f"Cannot impute {TURNOVER_COL}: all training values are NaN.")
    return {
        "group_means": group_means,
        "global_mean": global_mean,
    }


def _impute_turnover_by_group(df, imputation_values, dataset_name):
    missing_turnover = df[TURNOVER_COL].isna()
    if not missing_turnover.any():
        return df

    group_means = imputation_values["group_means"]
    global_mean = imputation_values["global_mean"]
    imputed_values = df.loc[missing_turnover, GROUP_COL].map(group_means).fillna(global_mean)
    df.loc[missing_turnover, TURNOVER_COL] = imputed_values.to_numpy(dtype=float)
    logging.info(
        "Imputed %s %s NaNs with %s means.",
        missing_turnover.sum(),
        dataset_name,
        GROUP_COL,
    )
    return df


def _feature_columns(k_last_days):
    if k_last_days is None:
        return RET_COLS, VOL_COLS
    if not isinstance(k_last_days, int):
        raise ValueError("k_last_days must be an integer between 1 and 20 or None.")
    if not 1 <= k_last_days <= len(RET_COLS):
        raise ValueError("k_last_days must be an integer between 1 and 20 or None.")
    return RET_COLS[-k_last_days:], VOL_COLS[-k_last_days:]


def _required_feature_cols(ret_cols, vol_cols):
    return ret_cols + vol_cols + [TURNOVER_COL]


def preprocess_data(
    X_train,
    y_train,
    X_test=None,
    drop_na=True,
    use_svc=True,
    ret_cols=None,
    vol_cols=None,
):
    """Scale model inputs and prepare the training target."""
    ret_cols = RET_COLS if ret_cols is None else ret_cols
    vol_cols = VOL_COLS if vol_cols is None else vol_cols
    y_train = y_train.copy()
    X_train = X_train.copy()
    X_test = None if X_test is None else X_test.copy()

    if drop_na:
        rows_not_na = X_train[_required_feature_cols(ret_cols, vol_cols)].notna().all(axis=1)
        dropped_rows = len(X_train) - rows_not_na.sum()
        y_train = y_train.loc[rows_not_na, TARGET_COL]
        X_train = X_train.loc[rows_not_na].copy()
        logging.info("Dropped %s X_train rows with NaNs.", dropped_rows)
        turnover_imputation_values = None
    else:
        y_train = y_train.loc[X_train.index, TARGET_COL]
        turnover_imputation_values = _turnover_imputation_values(X_train)
        X_train = _impute_turnover_by_group(
            X_train,
            turnover_imputation_values,
            "X_train",
        )
        if X_test is not None:
            X_test = _impute_turnover_by_group(
                X_test,
                turnover_imputation_values,
                "X_test",
            )

    X_train.loc[:, vol_cols], vol_scaler = _fit_transform_flattened_columns(X_train, vol_cols)
    X_train.loc[:, [TURNOVER_COL]], turnover_scaler = _fit_transform_column(X_train, TURNOVER_COL)

    if X_test is not None:
        X_test.loc[:, vol_cols] = _transform_flattened_columns(X_test, vol_cols, vol_scaler)
        X_test.loc[:, [TURNOVER_COL]] = turnover_scaler.transform(
            X_test[[TURNOVER_COL]].to_numpy(dtype=float)
        )

    X_train_ret = X_train[ret_cols].to_numpy(dtype=float)[:, :, np.newaxis]
    X_train_vol = X_train[vol_cols].to_numpy(dtype=float)[:, :, np.newaxis]
    X_train_ts = np.concatenate((X_train_ret, X_train_vol), axis=2)
    X_train_features = X_train[[TURNOVER_COL]].to_numpy(dtype=float)
    train_groups = X_train[GROUP_COL].to_numpy()
    y_train_raw = y_train.to_numpy(dtype=float).ravel()
    y_train_binary = _sign_labels(y_train_raw)
    y_train_model = y_train_binary if use_svc else y_train_raw

    X_test_ts = None
    X_test_features = None
    test_groups = None
    if X_test is not None:
        X_test_ret = X_test[ret_cols].to_numpy(dtype=float)[:, :, np.newaxis]
        X_test_vol = X_test[vol_cols].to_numpy(dtype=float)[:, :, np.newaxis]
        X_test_ts = np.concatenate((X_test_ret, X_test_vol), axis=2)
        X_test_features = X_test[[TURNOVER_COL]].to_numpy(dtype=float)
        test_groups = X_test[GROUP_COL].to_numpy()

    scalers = {
        "volumes": vol_scaler,
        "turnover": turnover_scaler,
        "turnover_imputation": turnover_imputation_values,
    }
    return {
        "X_train_ts": X_train_ts,
        "X_train_features": X_train_features,
        "train_groups": train_groups,
        "y_train": y_train_model,
        "y_train_raw": y_train_raw,
        "X_test_ts": X_test_ts,
        "X_test_features": X_test_features,
        "test_groups": test_groups,
        "scalers": scalers,
    }


def _model_params(use_svc):
    if use_svc:
        return SVM_PARAMS
    return {key: value for key, value in SVM_PARAMS.items() if key != "random_state"}


def fit_group_svms(X_train_ts, X_train_features, y_train, train_groups, use_svc=True):
    models = {}
    for group in sorted(np.unique(train_groups)):
        group_mask = train_groups == group
        group_y = y_train[group_mask]

        if use_svc and np.unique(group_y).size < 2:
            logging.warning("Skipping group %s because it contains only one class.", group)
            continue

        group_X_ts = X_train_ts[group_mask]
        group_X_features = X_train_features[group_mask]
        model_class = SVMTS if use_svc else SVMRegTS
        model = model_class(**_model_params(use_svc))
        logging.info(
            "Fitting %s for group %s on %s rows.",
            model_class.__name__,
            group,
            group_X_ts.shape[0],
        )
        model.fit(group_X_ts, group_y, Xf=group_X_features)
        models[group] = model

        del group_X_ts, group_X_features, group_y, group_mask, model
        gc.collect()

    return models


def predict_group_svms(models, X_ts, X_features, groups):
    y_pred = np.empty(len(groups), dtype=float)

    for group in sorted(np.unique(groups)):
        if group not in models:
            raise ValueError(f"No fitted SVM found for group {group}.")

        group_mask = groups == group
        y_pred[group_mask] = models[group].predict(
            X_ts[group_mask],
            Xf=X_features[group_mask],
        )

        del group_mask
        gc.collect()

    return y_pred


def preprocess_test_data(X_test, scalers, ret_cols, vol_cols, drop_na=True):
    X_test = X_test.copy()
    if drop_na:
        rows_not_na = X_test[_required_feature_cols(ret_cols, vol_cols)].notna().all(axis=1)
        dropped_rows = len(X_test) - rows_not_na.sum()
        X_test = X_test.loc[rows_not_na].copy()
        logging.info("Dropped %s X_test rows with NaNs.", dropped_rows)
    else:
        X_test = _impute_turnover_by_group(
            X_test,
            scalers["turnover_imputation"],
            "X_test",
        )

    X_test.loc[:, vol_cols] = _transform_flattened_columns(
        X_test,
        vol_cols,
        scalers["volumes"],
    )
    X_test.loc[:, [TURNOVER_COL]] = scalers["turnover"].transform(
        X_test[[TURNOVER_COL]].to_numpy(dtype=float)
    )

    X_test_ret = X_test[ret_cols].to_numpy(dtype=float)[:, :, np.newaxis]
    X_test_vol = X_test[vol_cols].to_numpy(dtype=float)[:, :, np.newaxis]
    return {
        "row_ids": X_test.index.to_numpy(),
        "X_test_ts": np.concatenate((X_test_ret, X_test_vol), axis=2),
        "X_test_features": X_test[[TURNOVER_COL]].to_numpy(dtype=float),
        "test_groups": X_test[GROUP_COL].to_numpy(),
    }


def _drop_rows_with_nans(X_train, y_train, ret_cols, vol_cols):
    rows_not_na = X_train[_required_feature_cols(ret_cols, vol_cols)].notna().all(axis=1)
    dropped_rows = len(X_train) - rows_not_na.sum()
    logging.info("Dropped %s X_train rows with NaNs.", dropped_rows)
    return X_train.loc[rows_not_na].copy(), y_train.loc[rows_not_na].copy()


def _sign_labels(values):
    return (np.sign(np.asarray(values).ravel()) == 1).astype(int)


def _binary_labels(y):
    return _sign_labels(y[TARGET_COL].to_numpy(dtype=float))


def _sign_accuracy(y_true, y_pred):
    return accuracy_score(_sign_labels(y_true), _sign_labels(y_pred))


def _cv_stratification_labels(X_train, y_binary):
    return X_train[GROUP_COL].astype(str).to_numpy() + "_" + y_binary.astype(str)


def _sample_rows_per_group(X_train, y_train, n_rows_per_group, random_state):
    if n_rows_per_group is not None:
        if not isinstance(n_rows_per_group, int):
            raise ValueError("n_rows_per_group must be a positive integer or None.")
        if n_rows_per_group <= 0:
            raise ValueError("n_rows_per_group must be a positive integer or None.")

    sampled_indexes = []
    row_counts = []
    for group, group_data in X_train.groupby(GROUP_COL, sort=True):
        n_selected = len(group_data)
        if n_rows_per_group is not None:
            n_selected = min(n_rows_per_group, len(group_data))
            sampled_index = group_data.sample(n=n_selected, random_state=random_state).index
        else:
            sampled_index = group_data.index

        selected_targets = y_train.loc[sampled_index, TARGET_COL]
        sampled_indexes.append(sampled_index)
        row_counts.append(
            {
                GROUP_COL: group,
                "available_rows": len(group_data),
                "selected_rows": n_selected,
                "positive_targets": (selected_targets > 0).sum(),
                "negative_targets": (selected_targets <= 0).sum(),
            }
        )

    sampled_index = sampled_indexes[0].append(sampled_indexes[1:])

    X_train_sampled = X_train.loc[sampled_index].copy()
    y_train_sampled = y_train.loc[sampled_index].copy()
    logging.info(
        "Sampled up to %s rows per %s: %s -> %s rows.",
        n_rows_per_group,
        GROUP_COL,
        len(X_train),
        len(X_train_sampled),
    )
    for counts in row_counts:
        logging.info(
            "Group %s rows: selected %s/%s, positive targets: %s, negative targets: %s.",
            counts[GROUP_COL],
            counts["selected_rows"],
            counts["available_rows"],
            counts["positive_targets"],
            counts["negative_targets"],
        )
    return X_train_sampled, y_train_sampled


def _date_number_from_ts(ts_values):
    ts_numbers = ts_values.astype("string").str.extract(r"^DATE_(\d+)$", expand=False)
    if ts_numbers.isna().any():
        invalid_values = sorted(ts_values.loc[ts_numbers.isna()].astype(str).unique())
        invalid_preview = ", ".join(invalid_values[:5])
        raise ValueError(
            f"{TS_COL} values must have format 'DATE_XXXX'. "
            f"Invalid values include: {invalid_preview}"
        )
    return ts_numbers.astype(int)


def _validate_timestamp_bound(bound, bound_name):
    if bound is None:
        return
    if not isinstance(bound, int):
        raise ValueError(f"{bound_name} must be an integer or None.")
    if bound < 0:
        raise ValueError(f"{bound_name} must be a non-negative integer or None.")


def _filter_rows_by_timestamp_window(X_train, y_train, T0, T1):
    if T0 is None and T1 is None:
        return X_train, y_train

    _validate_timestamp_bound(T0, "T0")
    _validate_timestamp_bound(T1, "T1")
    if T0 is not None and T1 is not None and T0 > T1:
        raise ValueError("T0 must be less than or equal to T1.")

    ts_numbers = _date_number_from_ts(X_train[TS_COL])
    rows_in_window = pd.Series(True, index=X_train.index)
    if T0 is not None:
        rows_in_window &= ts_numbers >= T0
    if T1 is not None:
        rows_in_window &= ts_numbers <= T1

    lower_bound = "-inf" if T0 is None else f"DATE_{T0:04d}"
    upper_bound = "+inf" if T1 is None else f"DATE_{T1:04d}"
    logging.info(
        "Kept %s/%s X_train rows with %s between %s and %s.",
        rows_in_window.sum(),
        len(X_train),
        TS_COL,
        lower_bound,
        upper_bound,
    )
    if not rows_in_window.any():
        raise ValueError(
            f"No X_train rows found with {TS_COL} between {lower_bound} and {upper_bound}."
        )
    return X_train.loc[rows_in_window].copy(), y_train.loc[rows_in_window].copy()


def _group_accuracy_scores(y_true, y_pred, groups, prefix):
    scores = {}
    for group in sorted(np.unique(groups)):
        group_mask = groups == group
        scores[f"{prefix}_accuracy_group_{group}"] = _sign_accuracy(
            y_true[group_mask],
            y_pred[group_mask],
        )
    return scores


def _save_run_config(model_dir, run_args):
    config = {
        "run_svm_args": run_args,
        "svm_params": SVM_PARAMS,
    }
    config_path = model_dir / "run_config.json"
    with config_path.open("w", encoding="utf-8") as file:
        json.dump(config, file, indent=2)
    logging.info("Saved run configuration to %s.", config_path)


def save_best_models_and_predict_test(
    best_bundle,
    model_dir,
    use_svc,
    drop_na,
    ret_cols,
    vol_cols,
):
    best_models_dir = model_dir / "best_models"
    best_models_dir.mkdir(parents=True, exist_ok=True)

    for group, model in best_bundle["models"].items():
        model_path = best_models_dir / f"group_{group}.pkl"
        with model_path.open("wb") as file:
            pickle.dump(model, file)

    scalers_path = best_models_dir / "scalers.pkl"
    with scalers_path.open("wb") as file:
        pickle.dump(best_bundle["scalers"], file)

    metadata_path = best_models_dir / "metadata.json"
    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "best_fold": best_bundle["fold"],
                "best_valid_accuracy": round(best_bundle["valid_accuracy"], SCORE_DECIMALS),
                "use_svc": use_svc,
                "ret_cols": ret_cols,
                "vol_cols": vol_cols,
            },
            file,
            indent=2,
        )
    logging.info(
        "Saved best fold %s models to %s.",
        best_bundle["fold"],
        best_models_dir,
    )

    X_test = pd.read_csv(RAW_DATA_DIR / "X_test.csv", index_col="ROW_ID")
    test_data = preprocess_test_data(
        X_test,
        best_bundle["scalers"],
        ret_cols,
        vol_cols,
        drop_na=drop_na,
    )
    del X_test
    gc.collect()

    y_pred = predict_group_svms(
        best_bundle["models"],
        test_data["X_test_ts"],
        test_data["X_test_features"],
        test_data["test_groups"],
    )
    submission = pd.read_csv(SAMPLE_SUBMISSION_PATH)
    predictions = pd.Series(_sign_labels(y_pred), index=test_data["row_ids"])
    submission.loc[:, "prediction"] = (
        submission["ROW_ID"].map(predictions).fillna(submission["prediction"]).astype(int)
    )
    submission.to_csv(SAMPLE_SUBMISSION_PATH, index=False)
    logging.info("Saved X_test predictions to %s.", SAMPLE_SUBMISSION_PATH)


def run_svm(
    model_name="svm_group_cv",
    use_svc=True,
    drop_na=True,
    n_splits=2,
    random_state=42,
    n_rows_per_group=2000,
    k_last_days=None,
    predict_test=False,
    T0=None,
    T1=None,
):
    ret_cols, vol_cols = _feature_columns(k_last_days)
    model_dir = MODELS_DIR / model_name
    model_dir.mkdir(parents=True, exist_ok=True)
    _save_run_config(
        model_dir,
        {
            "model_name": model_name,
            "use_svc": use_svc,
            "drop_na": drop_na,
            "n_splits": n_splits,
            "random_state": random_state,
            "n_rows_per_group": n_rows_per_group,
            "k_last_days": k_last_days,
            "predict_test": predict_test,
            "T0": T0,
            "T1": T1,
        },
    )

    X_train = pd.read_csv(RAW_DATA_DIR / "X_train.csv", index_col="ROW_ID")
    y_train = pd.read_csv(RAW_DATA_DIR / "y_train.csv", index_col="ROW_ID")

    X_train, y_train = _filter_rows_by_timestamp_window(X_train, y_train, T0, T1)

    if drop_na:
        X_train, y_train = _drop_rows_with_nans(X_train, y_train, ret_cols, vol_cols)

    X_train, y_train = _sample_rows_per_group(
        X_train,
        y_train,
        n_rows_per_group=n_rows_per_group,
        random_state=random_state,
    )

    y_binary = _binary_labels(y_train)
    cv_stratification = _cv_stratification_labels(X_train, y_binary)
    splitter = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
    train_on_smaller_cv_fold = n_splits > 2
    if train_on_smaller_cv_fold:
        logging.warning(
            "n_splits > 2: training on the smaller fold and validating on the larger split."
        )

    cv_scores = []
    best_bundle = None
    best_valid_score = -np.inf

    for fold, (train_idx, valid_idx) in enumerate(
        splitter.split(X_train, cv_stratification),
        start=1,
    ):
        logging.info("Starting fold %s/%s.", fold, n_splits)

        if train_on_smaller_cv_fold:
            train_idx, valid_idx = valid_idx, train_idx

        fold_X_train = X_train.iloc[train_idx].copy()
        fold_y_train = y_train.iloc[train_idx].copy()
        fold_X_valid = X_train.iloc[valid_idx].copy()
        fold_y_valid = y_train.iloc[valid_idx][TARGET_COL].to_numpy(dtype=float)

        data = preprocess_data(
            fold_X_train,
            fold_y_train,
            X_test=fold_X_valid,
            drop_na=drop_na,
            use_svc=use_svc,
            ret_cols=ret_cols,
            vol_cols=vol_cols,
        )
        del fold_X_train, fold_y_train, fold_X_valid
        gc.collect()

        models = fit_group_svms(
            data["X_train_ts"],
            data["X_train_features"],
            data["y_train"],
            data["train_groups"],
            use_svc=use_svc,
        )
        train_pred = predict_group_svms(
            models,
            data["X_train_ts"],
            data["X_train_features"],
            data["train_groups"],
        )
        y_pred = predict_group_svms(
            models,
            data["X_test_ts"],
            data["X_test_features"],
            data["test_groups"],
        )
        train_score = _sign_accuracy(data["y_train_raw"], train_pred)
        valid_score = _sign_accuracy(fold_y_valid, y_pred)
        train_group_scores = _group_accuracy_scores(
            data["y_train_raw"],
            train_pred,
            data["train_groups"],
            prefix="train",
        )
        valid_group_scores = _group_accuracy_scores(
            fold_y_valid,
            y_pred,
            data["test_groups"],
            prefix="valid",
        )
        logging.info(
            "Fold %s train accuracy: %.3f, validation accuracy: %.3f",
            fold,
            train_score,
            valid_score,
        )
        fold_scores = {
            "fold": fold,
            "train_accuracy": train_score,
            "valid_accuracy": valid_score,
            "n_train": len(train_idx),
            "n_valid": len(valid_idx),
            "n_models": len(models),
        }
        if not use_svc:
            train_r2 = r2_score(data["y_train_raw"], train_pred)
            valid_r2 = r2_score(fold_y_valid, y_pred)
            logging.info(
                "Fold %s train R2: %.3f, validation R2: %.3f",
                fold,
                train_r2,
                valid_r2,
            )
            fold_scores |= {
                "train_r2": train_r2,
                "valid_r2": valid_r2,
            }

        cv_scores.append(fold_scores | train_group_scores | valid_group_scores)

        if valid_score > best_valid_score:
            if best_bundle is not None:
                del best_bundle
                gc.collect()
            best_valid_score = valid_score
            best_bundle = {
                "fold": fold,
                "valid_accuracy": valid_score,
                "models": models,
                "scalers": data["scalers"],
            }
            models = None
            logging.info("Fold %s is the new best validation fold.", fold)

        if models is not None:
            del models

        del (
            data,
            train_pred,
            y_pred,
            fold_y_valid,
            train_idx,
            valid_idx,
            fold_scores,
            train_group_scores,
            valid_group_scores,
        )
        gc.collect()

    scores = pd.DataFrame(cv_scores).round(SCORE_DECIMALS)
    scores_path = model_dir / "scores.csv"
    scores.to_csv(scores_path, index=False, float_format="%.3f")
    logging.info("Saved cross-validation scores to %s.", scores_path)

    if predict_test:
        if best_bundle is None:
            raise ValueError("Cannot predict X_test because no fold model was fitted.")
        save_best_models_and_predict_test(
            best_bundle,
            model_dir,
            use_svc=use_svc,
            drop_na=drop_na,
            ret_cols=ret_cols,
            vol_cols=vol_cols,
        )


def run_boosting_tree(
    pca_run_dir="pca_run_sample",
    model_name="boosting_tree_group",
    max_iter=100,
    n_splits=2,
    random_state=42,
):
    """Fit one HistGradientBoostingRegressor per GROUP using saved KPCA embeddings.

    ``INPUT_ID`` in each embedding file is matched to the ``ROW_ID`` index in
    ``y_train.csv``. ``TS`` is converted from values such as ``DATE_0001`` to
    an integer. ``GROUP`` and ``cluster_alloc`` are categorical features;
    ``RET_1``, ``MEDIAN_DAILY_TURNOVER``, and the PCA components are numeric.
    ``cluster_alloc`` is aligned from ``cluster_labels_train.csv`` using the
    embedding ``INPUT_ID``; ``ALLOCATION`` and ``INPUT_ID`` are excluded.
    Stratified cross
    validation reports sign accuracy overall and for each GROUP. Models from
    the fold with the best validation accuracy are saved under
    ``models/<model_name>``.
    """
    pca_dir = Path(pca_run_dir)
    if not pca_dir.is_absolute():
        pca_dir = MODELS_DIR / pca_dir
    embedding_paths = sorted(pca_dir.glob("group_00*/embedding.csv"))
    if not embedding_paths:
        raise FileNotFoundError(
            f"No group embedding files found under {pca_dir} "
            "(expected group_00*/embedding.csv)."
        )

    y_train = pd.read_csv(RAW_DATA_DIR / "y_train.csv", index_col="ROW_ID")
    if TARGET_COL not in y_train.columns:
        raise ValueError(f"y_train.csv must contain a {TARGET_COL!r} column.")
    cluster_labels = pd.read_csv(
        MODELS_DIR / "cluster_labels_train.csv",
        index_col="ROW_ID",
    )
    if "cluster_alloc" not in cluster_labels.columns:
        raise ValueError("cluster_labels_train.csv must contain a 'cluster_alloc' column.")
    cluster_labels.index = pd.to_numeric(cluster_labels.index, errors="raise")

    model_dir = MODELS_DIR / model_name
    model_dir.mkdir(parents=True, exist_ok=True)
    X_parts = []
    y_parts = []
    group_parts = []

    for embedding_path in embedding_paths:
        embedding = pd.read_csv(embedding_path, index_col="INPUT_ID")
        component_cols = [
            col for col in embedding.columns if col.startswith("component_")
        ]
        if not component_cols:
            raise ValueError(f"No component_* columns found in {embedding_path}.")
        if GROUP_COL not in embedding.columns:
            raise ValueError(f"{embedding_path} must contain a {GROUP_COL!r} column.")
        if embedding[GROUP_COL].nunique(dropna=False) != 1:
            raise ValueError(f"{embedding_path} contains multiple GROUP values.")

        embedding.index = pd.to_numeric(embedding.index, errors="raise")
        aligned_target = y_train[TARGET_COL].reindex(embedding.index)
        aligned_cluster = cluster_labels["cluster_alloc"].reindex(embedding.index)
        missing_cluster_labels = aligned_cluster.isna()
        if missing_cluster_labels.any():
            missing_ids = embedding.index[missing_cluster_labels].tolist()[:5]
            raise ValueError(
                "cluster_labels_train.csv is missing cluster_alloc values for "
                f"embedding INPUT_IDs such as {missing_ids}."
            )
        valid = aligned_target.notna()
        numeric_metadata_cols = ["RET_1", TURNOVER_COL]
        for feature_col in numeric_metadata_cols:
            if feature_col not in embedding.columns:
                raise ValueError(
                    f"{embedding_path} must contain a {feature_col!r} column."
                )
        feature_cols = [
            TS_COL,
            GROUP_COL,
            *numeric_metadata_cols,
            *component_cols,
        ]
        X = embedding.loc[valid, feature_cols].copy()
        X[TS_COL] = _date_number_from_ts(X[TS_COL])
        X["cluster_alloc"] = aligned_cluster.loc[valid].to_numpy()
        for categorical_col in (GROUP_COL, "cluster_alloc"):
            X[categorical_col] = X[categorical_col].astype("category")
        y = aligned_target.loc[valid].to_numpy(dtype=float)
        if len(y) == 0:
            raise ValueError(f"No matching targets found for {embedding_path}.")

        X_parts.append(X)
        y_parts.append(pd.Series(y, index=X.index))
        group_parts.append(embedding.loc[valid, GROUP_COL].reset_index(drop=True))

    X_all = pd.concat(X_parts, ignore_index=True)
    for categorical_col in (GROUP_COL, "cluster_alloc"):
        X_all[categorical_col] = X_all[categorical_col].astype("category")
    y_all = pd.concat(y_parts, ignore_index=True).to_numpy(dtype=float)
    groups = pd.concat(group_parts, ignore_index=True)
    y_binary = _sign_labels(y_all)
    stratification = groups.astype(str).to_numpy() + "_" + y_binary.astype(str)
    splitter = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )

    cv_scores = []
    best_models = None
    best_valid_score = -np.inf
    for fold, (train_idx, valid_idx) in enumerate(
        splitter.split(X_all, stratification),
        start=1,
    ):
        fold_models = {}
        train_predictions = np.empty(len(train_idx), dtype=float)
        valid_predictions = np.empty(len(valid_idx), dtype=float)
        train_groups = groups.iloc[train_idx].to_numpy()
        valid_groups = groups.iloc[valid_idx].to_numpy()

        for group in pd.unique(groups):
            train_mask = train_groups == group
            valid_mask = valid_groups == group
            model = HistGradientBoostingRegressor(
                max_iter=max_iter,
                random_state=random_state,
                categorical_features="from_dtype",
            )
            model.fit(X_all.iloc[train_idx[train_mask]], y_all[train_idx[train_mask]])
            fold_models[group] = model
            train_predictions[train_mask] = model.predict(
                X_all.iloc[train_idx[train_mask]]
            )
            valid_predictions[valid_mask] = model.predict(
                X_all.iloc[valid_idx[valid_mask]]
            )
            importance = permutation_importance(
                model,
                X_all.iloc[valid_idx[valid_mask]],
                y_all[valid_idx[valid_mask]],
                scoring="r2",
                n_repeats=5,
                n_jobs=2,
                random_state=random_state,
            )
            ranked_importance = sorted(
                zip(
                    X_all.columns,
                    importance.importances_mean,
                    importance.importances_std,
                ),
                key=lambda item: item[1],
                reverse=True,
            )
            importance_summary = ", ".join(
                f"{name}={mean:.4f}±{std:.4f}"
                for name, mean, std in ranked_importance
            )
            logging.info(
                "Fold %s GROUP %r validation permutation importance "
                "(R² decrease): %s",
                fold,
                group,
                importance_summary,
            )

        train_y = y_all[train_idx]
        valid_y = y_all[valid_idx]
        train_accuracy = _sign_accuracy(train_y, train_predictions)
        valid_accuracy = _sign_accuracy(valid_y, valid_predictions)
        fold_scores = {
            "fold": fold,
            "train_accuracy": train_accuracy,
            "valid_accuracy": valid_accuracy,
            "n_train": len(train_idx),
            "n_valid": len(valid_idx),
            "n_models": len(fold_models),
        }
        for group in pd.unique(groups):
            train_group_mask = train_groups == group
            valid_group_mask = valid_groups == group
            group_name = str(group)
            fold_scores[f"train_accuracy_{group_name}"] = _sign_accuracy(
                train_y[train_group_mask], train_predictions[train_group_mask]
            )
            fold_scores[f"valid_accuracy_{group_name}"] = _sign_accuracy(
                valid_y[valid_group_mask], valid_predictions[valid_group_mask]
            )
        cv_scores.append(fold_scores)
        logging.info(
            "Fold %s train sign accuracy: %.3f, validation sign accuracy: %.3f",
            fold,
            train_accuracy,
            valid_accuracy,
        )
        if valid_accuracy > best_valid_score:
            best_valid_score = valid_accuracy
            best_models = fold_models

    pd.DataFrame(cv_scores).round(SCORE_DECIMALS).to_csv(
        model_dir / "scores.csv",
        index=False,
        float_format="%.3f",
    )
    with (model_dir / "models.pkl").open("wb") as file:
        pickle.dump(best_models, file)
    logging.info("Saved cross-validation scores and best fold models under %s.", model_dir)


def run_boosting_tree_v2(
    model_name="boosting_tree_v2_group",
    max_iter=100,
    max_leaf_nodes=31,
    max_depth=None,
    l2_regularization=0.0,
    max_features=1.0,
    n_splits=2,
    random_state=42,
    drop_na=True,
    n_rows_per_group=None,
):
    """Fit per-GROUP boosting classifiers on manually selected raw-data features.

    GROUP remains the per-model grouping variable. Returns and volumes are left on their
    original scale, matching the preprocessing used by ``run_boosting_tree``.
    """
    raw_feature_cols = [
        "RET_1",
        "RET_2",
        "RET_3",
        "RET_4",
        "RET_5",
        "SIGNED_VOLUME_1",
        "SIGNED_VOLUME_2",
        TURNOVER_COL,
    ]
    engineered_feature_cols = [
        "ret_momentum",
        "ret_acceleration",
        "vol_change",
        "rolling_ret",
        "rolling_volability",
        "ret_vol_interact",
        "sign_ret_vol_interact",
    ]
    feature_cols = [
        "RET_1",
        "SIGNED_VOLUME_1",
        TURNOVER_COL,
        *engineered_feature_cols,
    ]
    X_all = pd.read_csv(RAW_DATA_DIR / "X_train.csv", index_col="ROW_ID")
    y_all = pd.read_csv(RAW_DATA_DIR / "y_train.csv", index_col="ROW_ID")
    missing_cols = [col for col in [*raw_feature_cols, GROUP_COL] if col not in X_all.columns]
    if missing_cols:
        raise ValueError(f"X_train.csv is missing required columns: {missing_cols}")
    if TARGET_COL not in y_all.columns:
        raise ValueError(f"y_train.csv must contain a {TARGET_COL!r} column.")

    aligned_y = y_all[TARGET_COL].reindex(X_all.index)
    valid = aligned_y.notna()
    X_all = X_all.loc[valid, [*raw_feature_cols, GROUP_COL]].copy()
    y_all = aligned_y.loc[valid].to_frame(name=TARGET_COL)
    if drop_na:
        rows_not_na = X_all[[*raw_feature_cols, GROUP_COL]].notna().all(axis=1)
        dropped_rows = len(X_all) - rows_not_na.sum()
        X_all = X_all.loc[rows_not_na].copy()
        y_all = y_all.loc[rows_not_na].copy()
        logging.info("Dropped %s X_train rows with NaNs for boosting tree v2.", dropped_rows)

    X_all, y_all = _sample_rows_per_group(
        X_all,
        y_all,
        n_rows_per_group=n_rows_per_group,
        random_state=random_state,
    )
    y_all = y_all[TARGET_COL].to_numpy(dtype=float)
    X_all["ret_momentum"] = X_all["RET_1"] + X_all["RET_2"] + X_all["RET_3"]
    X_all["ret_acceleration"] = X_all["RET_1"] - X_all["RET_2"]
    X_all["vol_change"] = X_all["SIGNED_VOLUME_1"] / X_all["SIGNED_VOLUME_2"] - 1
    rolling_returns = X_all[[f"RET_{day}" for day in range(5, 0, -1)]]
    X_all["rolling_ret"] = rolling_returns.mean(axis=1)
    X_all["rolling_volability"] = rolling_returns.std(axis=1)
    X_all["ret_vol_interact"] = X_all["RET_1"] * (
        X_all["SIGNED_VOLUME_1"] - X_all["SIGNED_VOLUME_2"]
    )
    X_all["sign_ret_vol_interact"] = np.sign(X_all["RET_1"]) * (
        X_all["SIGNED_VOLUME_1"] - X_all["SIGNED_VOLUME_2"]
    )
    X_all = X_all[[*feature_cols, GROUP_COL]]
    X_all[GROUP_COL] = X_all[GROUP_COL].astype("category")
    groups = X_all[GROUP_COL].astype(object).reset_index(drop=True)
    X_all = X_all.reset_index(drop=True)

    stratification = groups.astype(str).to_numpy() + "_" + _sign_labels(y_all).astype(str)
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    model_dir = MODELS_DIR / model_name
    model_dir.mkdir(parents=True, exist_ok=True)
    cv_scores = []
    best_models = None
    best_valid_score = -np.inf

    for fold, (train_idx, valid_idx) in enumerate(splitter.split(X_all, stratification), start=1):
        fold_models = {}
        train_predictions = np.empty(len(train_idx), dtype=int)
        valid_predictions = np.empty(len(valid_idx), dtype=int)
        y_binary = _sign_labels(y_all)
        train_groups = groups.iloc[train_idx].to_numpy()
        valid_groups = groups.iloc[valid_idx].to_numpy()
        for group in pd.unique(groups):
            train_mask = train_groups == group
            valid_mask = valid_groups == group
            model = HistGradientBoostingClassifier(
                max_iter=max_iter,
                max_leaf_nodes=max_leaf_nodes,
                max_depth=max_depth,
                l2_regularization=l2_regularization,
                max_features=max_features,
                random_state=random_state,
                categorical_features="from_dtype",
            )
            model.fit(
                X_all.iloc[train_idx[train_mask]],
                y_binary[train_idx[train_mask]],
            )
            fold_models[group] = model
            train_predictions[train_mask] = model.predict(X_all.iloc[train_idx[train_mask]])
            valid_predictions[valid_mask] = model.predict(X_all.iloc[valid_idx[valid_mask]])
            importance = permutation_importance(
                model,
                X_all.iloc[valid_idx[valid_mask]],
                y_binary[valid_idx[valid_mask]],
                scoring="accuracy",
                n_repeats=5,
                n_jobs=2,
                random_state=random_state,
            )
            ranked = sorted(
                zip(X_all.columns, importance.importances_mean, importance.importances_std),
                key=lambda item: item[1],
                reverse=True,
            )
            logging.info(
                "V2 fold %s GROUP %r validation permutation importance (accuracy decrease): %s",
                fold,
                group,
                ", ".join(f"{name}={mean:.4f}±{std:.4f}" for name, mean, std in ranked),
            )

        train_y, valid_y = y_all[train_idx], y_all[valid_idx]
        train_accuracy = _sign_accuracy(train_y, train_predictions)
        valid_accuracy = _sign_accuracy(valid_y, valid_predictions)
        row = {
            "fold": fold,
            "train_accuracy": train_accuracy,
            "valid_accuracy": valid_accuracy,
            "n_train": len(train_idx),
            "n_valid": len(valid_idx),
            "n_models": len(fold_models),
        }
        for group in pd.unique(groups):
            train_mask, valid_mask = train_groups == group, valid_groups == group
            row[f"train_accuracy_{group}"] = _sign_accuracy(
                train_y[train_mask], train_predictions[train_mask]
            )
            row[f"valid_accuracy_{group}"] = _sign_accuracy(
                valid_y[valid_mask], valid_predictions[valid_mask]
            )
        cv_scores.append(row)
        logging.info(
            "V2 fold %s train sign accuracy: %.3f, validation sign accuracy: %.3f",
            fold,
            train_accuracy,
            valid_accuracy,
        )
        if valid_accuracy > best_valid_score:
            best_valid_score, best_models = valid_accuracy, fold_models

    pd.DataFrame(cv_scores).round(SCORE_DECIMALS).to_csv(
        model_dir / "scores.csv",
        index=False,
        float_format="%.3f",
    )
    with (model_dir / "models.pkl").open("wb") as file:
        pickle.dump(best_models, file)
    logging.info("Saved v2 cross-validation scores and best fold models under %s.", model_dir)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
    # run_svm(
    #     model_name="svr_add_kernel",
    #     use_svc=False,
    #     drop_na=False,
    #     n_splits=2,
    #     random_state=42,
    #     n_rows_per_group=5000,
    #     k_last_days=None,
    #     predict_test=False,
    #     T0=1,
    #     T1=3,
    # )
    run_boosting_tree_v2(
        model_name="boosting_tree_v2_group",
        max_iter=100,
        max_leaf_nodes=31,
        max_features=0.5,
        max_depth=3,
        l2_regularization=0.1,
        n_splits=2,
        random_state=42,
        drop_na=True,
        n_rows_per_group=10000,
    )
