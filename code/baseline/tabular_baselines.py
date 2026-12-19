import json

import numpy as np
from sklearn import svm
from sklearn.feature_selection import RFE
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from baseline_common import compute_metrics, log_split_diagnostics

try:
    from lightgbm import LGBMClassifier
    LIGHTGBM_AVAILABLE = True
except Exception:
    LGBMClassifier = None
    LIGHTGBM_AVAILABLE = False


def tabular_param_grid(model_name, n_features):
    if model_name == "svm":
        return [{"C": c} for c in (0.1, 1.0, 10.0)]
    if model_name == "svm_rfe":
        max_features = max(1, min(n_features, 16))
        candidate_counts = sorted(set([min(max_features, x) for x in (4, 8, 12, 16)]))
        return [
            {"C": c, "n_features_to_select": n_select}
            for c in (0.1, 1.0, 10.0)
            for n_select in candidate_counts
        ]
    if model_name == "mlp":
        return [
            {"hidden_layer_sizes": (16,), "alpha": 1e-3, "learning_rate_init": 1e-3, "max_iter": 800},
            {"hidden_layer_sizes": (32,), "alpha": 1e-3, "learning_rate_init": 1e-3, "max_iter": 1000},
            {"hidden_layer_sizes": (64,), "alpha": 1e-2, "learning_rate_init": 5e-4, "max_iter": 1200},
        ]
    if model_name == "lightgbm":
        return [
            {"n_estimators": 80, "learning_rate": 0.05, "num_leaves": 15, "subsample": 0.9, "colsample_bytree": 0.9},
            {"n_estimators": 120, "learning_rate": 0.05, "num_leaves": 31, "subsample": 0.9, "colsample_bytree": 0.9},
            {"n_estimators": 160, "learning_rate": 0.03, "num_leaves": 31, "subsample": 0.85, "colsample_bytree": 0.85},
        ]
    raise ValueError(f"Unsupported tabular model: {model_name}")


def build_tabular_model(model_name, param, config, rfe_step):
    if model_name == "svm":
        return svm.SVC(kernel="linear", C=param.get("C", 1.0), probability=True, random_state=config.seed)
    if model_name == "svm_rfe":
        estimator = svm.SVC(kernel="linear", C=param.get("C", 1.0), probability=True, random_state=config.seed)
        return RFE(estimator=estimator, n_features_to_select=param.get("n_features_to_select", 8), step=max(1, rfe_step))
    if model_name == "mlp":
        return MLPClassifier(
            hidden_layer_sizes=param.get("hidden_layer_sizes", (32,)),
            alpha=param.get("alpha", 1e-3),
            learning_rate_init=param.get("learning_rate_init", 1e-3),
            max_iter=param.get("max_iter", 1000),
            random_state=config.seed,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=25,
            tol=1e-4,
        )
    if model_name == "lightgbm":
        if not LIGHTGBM_AVAILABLE:
            raise ImportError("lightgbm is not installed in current environment")
        return LGBMClassifier(
            n_estimators=param.get("n_estimators", 120),
            learning_rate=param.get("learning_rate", 0.05),
            num_leaves=param.get("num_leaves", 31),
            subsample=param.get("subsample", 0.9),
            colsample_bytree=param.get("colsample_bytree", 0.9),
            objective="multiclass" if config.class_num > 2 else "binary",
            random_state=config.seed,
            n_jobs=-1,
            verbosity=-1,
        )
    raise ValueError(f"Unsupported tabular model: {model_name}")


def fit_tabular_preprocessor(X_train):
    """Fit train-only imputer and scaler for aggregate features."""
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_train_imp = imputer.fit_transform(X_train)
    X_train_scaled = scaler.fit_transform(X_train_imp)
    return imputer, scaler, X_train_scaled


def transform_tabular(X, imputer, scaler):
    X_imp = imputer.transform(X)
    return scaler.transform(X_imp)


def get_ovr_scores(model, X):
    if hasattr(model, "predict_proba"):
        score = model.predict_proba(X)
    elif hasattr(model, "decision_function"):
        score = model.decision_function(X)
    else:
        pred = model.predict(X)
        classes = np.unique(pred)
        score = np.zeros((len(pred), max(len(classes), 2)))
        for i, value in enumerate(pred):
            score[i, int(value)] = 1.0
    score = np.asarray(score)
    if score.ndim == 1:
        score = np.vstack([-score, score]).T
    return score


def nested_cv_tabular(X, y, subject_ids, folds, model_name, param_grid, config, logger, rfe_step, preset_best_params=None):
    """Run subject-wise nested CV for tabular baselines."""
    fold_metrics = []
    best_params = []
    num_classes = max(int(np.max(y)) + 1, len(np.unique(y)))

    for i_test, _ in enumerate(folds):
        if preset_best_params is not None:
            best_param = preset_best_params[i_test]
            logger.info(f"[{model_name}] fold {i_test + 1}: using preset best params {best_param}")
        else:
            best_param = None
            best_score = -np.inf
            for param in param_grid:
                inner_scores = []
                for j_dev, dev_subjects in enumerate(folds):
                    if j_dev == i_test:
                        continue
                    train_subjects = [s for k, fold in enumerate(folds) if k not in (i_test, j_dev) for s in fold]
                    train_mask = np.isin(subject_ids, train_subjects)
                    dev_mask = np.isin(subject_ids, dev_subjects)
                    if not train_mask.any() or not dev_mask.any():
                        continue
                    X_train, y_train = X[train_mask], y[train_mask]
                    X_dev, y_dev = X[dev_mask], y[dev_mask]
                    imputer, scaler, X_train_scaled = fit_tabular_preprocessor(X_train)
                    X_dev_scaled = transform_tabular(X_dev, imputer, scaler)
                    model = build_tabular_model(model_name, param, config, rfe_step)
                    model.fit(X_train_scaled, y_train)
                    y_pred = model.predict(X_dev_scaled)
                    y_score = get_ovr_scores(model, X_dev_scaled)
                    inner_scores.append(compute_metrics(y_dev, y_pred, y_score, num_classes, logger)["f1_macro"])
                if inner_scores:
                    mean_score = float(np.mean(inner_scores))
                    if mean_score > best_score:
                        best_score = mean_score
                        best_param = param
            if best_param is None:
                best_param = param_grid[0]
        best_params.append(best_param)

        dev_fold_idx = (i_test + 1) % len(folds)
        dev_subjects = folds[dev_fold_idx]
        train_subjects = [s for k, fold in enumerate(folds) if k not in (i_test, dev_fold_idx) for s in fold]
        test_subjects = folds[i_test]
        train_mask = np.isin(subject_ids, train_subjects)
        dev_mask = np.isin(subject_ids, dev_subjects)
        test_mask = np.isin(subject_ids, test_subjects)
        X_train, y_train = X[train_mask], y[train_mask]
        X_dev, y_dev = X[dev_mask], y[dev_mask]
        X_test, y_test = X[test_mask], y[test_mask]
        log_split_diagnostics(train_subjects, dev_subjects, test_subjects, y_train, y_dev, y_test, f"[{model_name}] fold {i_test + 1}", logger)

        imputer, scaler, X_train_scaled = fit_tabular_preprocessor(X_train)
        X_test_scaled = transform_tabular(X_test, imputer, scaler)
        model = build_tabular_model(model_name, best_param, config, rfe_step)
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        y_score = get_ovr_scores(model, X_test_scaled)
        metrics = compute_metrics(y_test, y_pred, y_score, num_classes, logger)
        metrics["fold"] = i_test + 1
        metrics["best_params"] = json.dumps(best_param, ensure_ascii=False)
        metrics["y_true_json"] = json.dumps(y_test.astype(int).tolist())
        metrics["y_score_json"] = json.dumps(np.asarray(y_score, dtype=float).tolist())
        fold_metrics.append(metrics)

    return fold_metrics, best_params
