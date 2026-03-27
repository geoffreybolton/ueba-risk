#!/usr/bin/env python
"""
Train a LightGBM (or fallback logistic) classifier on entity-day features,
apply isotonic calibration, and export model artifacts.

This script is optional for the endpoint: it fits a classifier on entity-day
features, applies isotonic calibration, and writes out an ONNX model plus
accompanying metadata (calibrator.json and feature_order.json).

Example:
    Train on synthetic demo data:
        $ python train_gbm.py --demo --out dist_model

    Train on real features data:
        $ python train_gbm.py --features features_entity_day.parquet \
            --out dist_model
"""
import argparse, pathlib, json, numpy as np, sys, inspect


def _log(m):
    """Lightweight logger with a consistent prefix."""
    print(f"[train_gbm] {m}", flush=True)


def _make_demo(n=5000, seed=7):
    """
    Generate a synthetic binary classification dataset for demo/testing.

    Features (columns):
        0: proc_create_5m
        1: proc_create_1h
        2: net_conn_5m
        3: net_conn_1h
        4: first_time_proc
        5: first_time_parent_child
        6: ti_hit (rare but strong signal)
    """
    rng = np.random.default_rng(seed)
    X = np.zeros((n, 7), dtype=np.float32)
    X[:, 0] = rng.poisson(2.0, size=n)
    X[:, 1] = X[:, 0] + rng.poisson(8.0, size=n)
    X[:, 2] = rng.poisson(3.0, size=n)
    X[:, 3] = X[:, 2] + rng.poisson(12.0, size=n)
    X[:, 4] = rng.integers(0, 2, size=n)
    X[:, 5] = rng.integers(0, 2, size=n)
    X[:, 6] = rng.binomial(1, 0.02, size=n)

    logit = (0.08 * X[:, 0] + 0.03 * X[:, 1] + 0.07 * X[:, 2] + 0.02 * X[:, 3]
             + 0.9 * X[:, 4] + 0.7 * X[:, 5] + 3.0 * X[:, 6] - 3.5)
    p = 1 / (1 + np.exp(-logit))
    y = (rng.random(n) < p).astype(np.int32)
    return X, y


def main():
    """
    CLI entry point: parse arguments, collect indicators, deduplicate them,
    and export bundles.

    It writes the following files to `--out`:
        - ti_domains.txt: one domain indicator per line
        - ti_sha256.txt: one SHA256 hash per line
        - ti_domains.bloom: optional Bloom filter for domains (if Bloom support
          is installed)
        - ti_sha256.bloom: optional Bloom filter for SHA256 hashes
        - manifest.json: JSON manifest with counts and metadata
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", help="Parquet file with entity-day features",
                    default=None)
    ap.add_argument("--out", default="dist_model")
    ap.add_argument("--demo", action="store_true", help="Use synthetic data")
    args = ap.parse_args()

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    FEATURES = ["proc_create_5m", "proc_create_1h", "net_conn_5m",
                "net_conn_1h",
                "first_time_proc", "first_time_parent_child", "ti_hit"]

    # Load data from either synthetic demo or real Parquet features
    if args.demo:
        X, y = _make_demo()
    else:
        try:
            import pandas as pd
        except Exception:
            _log(
                "pandas not installed; rerun with --demo or pip install pandas")
            sys.exit(2)
        if not args.features:
            _log("Provide --features or use --demo");
            sys.exit(2)
        df = pd.read_parquet(args.features)
        for f in FEATURES:
            if f not in df.columns:
                _log(f"Missing feature {f} in {args.features}")
                sys.exit(2)
        X = df[FEATURES].values.astype("float32")
        y = df["label"].astype("int32").values

    # Simple holdout split. For non-demo data you would likely use a
    # time-based split
    n = X.shape[0]
    idx = np.arange(n)
    rng = np.random.default_rng(7)
    rng.shuffle(idx)
    cut = int(0.8 * n)
    tr, va = idx[:cut], idx[cut:]
    Xtr, Xva, ytr, yva = X[tr], X[va], y[tr], y[va]

    # First try LightGBM and fall back to LogisticRegression if it fails
    try:
        import lightgbm as lgb
        from sklearn.metrics import average_precision_score

        gbm = lgb.LGBMClassifier(
            n_estimators=800, learning_rate=0.05, num_leaves=63,
            subsample=0.8, colsample_bytree=0.8, class_weight="balanced"
        )

        # Probe fit() signature once for LightGBM version compatibility
        fit_params = set(inspect.signature(gbm.fit).parameters)

        try:
            if {"callbacks", "eval_metric", "eval_set"}.issubset(fit_params):
                # Use callbacks and explicit PR-AUC logging when supported
                gbm.fit(
                    Xtr, ytr,
                    eval_set=[(Xva, yva)],
                    eval_metric="aucpr",
                    callbacks=[
                        lgb.early_stopping(200),
                        # stop if no improvement for 200 iters
                        lgb.log_evaluation(50)  # print every 50 iters
                    ]
                )
            elif {"early_stopping_rounds", "eval_set"}.issubset(fit_params):
                # Use early_stopping_rounds when callbacks are unavailable
                gbm.fit(Xtr, ytr, eval_set=[(Xva, yva)],
                        early_stopping_rounds=200)
            else:
                # Fallback: plain fit with no validation hooks
                gbm.fit(Xtr, ytr)
        except TypeError:
            # Any fit() signature mismatch falls back to a plain fit
            gbm.fit(Xtr, ytr)

        use_lgb = True
        best_iter = getattr(gbm, "best_iteration_", None)
        if isinstance(best_iter, (int, np.integer)) and best_iter > 0:
            _log(f"Best iteration: {best_iter}")
            p_raw = gbm.predict_proba(Xva, num_iteration=best_iter)[:, 1]
        else:
            p_raw = gbm.predict_proba(Xva)[:, 1]

        pr_auc = average_precision_score(yva, p_raw)
        _log(f"PR-AUC (val): {pr_auc:.4f}")

    except Exception as e:
        # If LightGBM is unavailable or fails, fall back to LogisticRegression
        _log(f"LightGBM issue, falling back to LogisticRegression: {e}")
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import average_precision_score
        clf = LogisticRegression(max_iter=1000).fit(Xtr, ytr)
        p_raw = clf.predict_proba(Xva)[:, 1]
        pr_auc = average_precision_score(yva, p_raw)
        _log(f"PR-AUC (val, LogisticRegression): {pr_auc:.4f}")
        model = clf
        use_lgb = False

    # Fit isotonic calibration on validation predictions. Fall back to identity
    try:
        from sklearn.isotonic import IsotonicRegression
        cal = IsotonicRegression(out_of_bounds="clip").fit(p_raw, yva)
        grid = np.linspace(0, 1, 101)
        cal_map = cal.predict(grid)
    except Exception as e:
        _log(
            f"Isotonic calibration unavailable; using identity calibration: "
            f"{e}")
        grid = np.linspace(0, 1, 101)
        cal_map = grid

    # Save calibrator and feature order used by the runtime scoring code
    (out / "calibrator.json").write_text(
        json.dumps(
            {"x": grid.tolist(), "y": cal_map.tolist(), "schema": "iso_v1"},
            indent=2)
    )
    (out / "feature_order.json").write_text(json.dumps(FEATURES, indent=2))

    # Export ONNX if possible so the runtime can use onnxruntime in production
    onnx_ok = False
    if use_lgb:
        try:
            # Convert LightGBM to ONNX via onnxmltools (no manual registration)
            from onnxmltools import convert_lightgbm
            from onnxmltools.convert.common.data_types import FloatTensorType

            model_for_onnx = gbm

            onx = convert_lightgbm(
                model_for_onnx,
                initial_types=[("input", FloatTensorType([None, X.shape[1]]))]
            )
            (out / "gbm.onnx").write_bytes(onx.SerializeToString())
            onnx_ok = True
            _log("Exported ONNX model (gbm.onnx) via onnxmltools")
        except Exception as e:
            _log(f"LightGBM->ONNX export failed: {e}")
    else:
        try:
            # Convert LogisticRegression to ONNX via skl2onnx.
            # Disable ZipMap to get a plain Nx2 array
            from skl2onnx import convert_sklearn
            from skl2onnx.common.data_types import FloatTensorType
            options = {id(model): {"zipmap": False}}
            onx = convert_sklearn(
                model,
                initial_types=[("input", FloatTensorType([None, X.shape[1]]))],
                options=options
            )
            (out / "gbm.onnx").write_bytes(onx.SerializeToString())
            onnx_ok = True
            _log("Exported ONNX model from LogisticRegression (gbm.onnx)")
        except Exception as e:
            _log(f"ONNX export failed for LogisticRegression: {e}")


if __name__ == "__main__":
    main()
