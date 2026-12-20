
import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score
)

from config import *
from preprocessing import (
    load_dataset,
    make_windows,
    fit_zscore,
    save_manifest
)
from models import build_model


# =========================================================
# TRAINING CONFIGURATION
# =========================================================

EPOCHS = 100
BATCH_SIZE = 32
LEARNING_RATE = 0.001
PATIENCE = 15

VALID_MODELS = ["1dcnn", "cnn_lstm"]

METRIC_COLUMNS = [
    "accuracy",
    "precision_incorrect",
    "recall_incorrect",
    "f1_incorrect",
    "macro_f1",
    "balanced_accuracy",
    "roc_auc"
]


# =========================================================
# REPRODUCIBILITY
# =========================================================

def set_seed(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)

    random.seed(seed)
    np.random.seed(seed)

    tf.keras.utils.set_random_seed(seed)


# =========================================================
# LOPO SPLITTING
# =========================================================

def make_lopo_splits(rec_df, test_person, seed):

    rng = np.random.default_rng(seed)

    test_files = set(
        rec_df.loc[
            rec_df.Participant == test_person,
            "Source_File"
        ]
    )

    trainval = rec_df[
        ~rec_df.Source_File.isin(test_files)
    ]

    val_files = set()

    # One recording per class per non-test participant
    # is selected for validation.

    for (person, label), group in trainval.groupby(
        ["Participant", "Label"],
        sort=True
    ):

        candidates = (
            group.sort_values("Source_File")
            ["Source_File"]
            .to_numpy()
        )

        val_files.add(
            str(rng.choice(candidates))
        )

    train_files = (
        set(trainval.Source_File) - val_files
    )

    return train_files, val_files, test_files


# =========================================================
# CLASSIFICATION METRICS
# =========================================================

def metrics(y, prob):

    pred = (
        prob.reshape(-1) >= 0.5
    ).astype(int)

    out = {
        "accuracy": float(
            accuracy_score(y, pred)
        ),

        "precision_incorrect": float(
            precision_score(
                y, pred, zero_division=0
            )
        ),

        "recall_incorrect": float(
            recall_score(
                y, pred, zero_division=0
            )
        ),

        "f1_incorrect": float(
            f1_score(
                y, pred, zero_division=0
            )
        ),

        "macro_f1": float(
            f1_score(
                y,
                pred,
                average="macro",
                zero_division=0
            )
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(y, pred)
        )
    }

    if len(np.unique(y)) == 2:
        out["roc_auc"] = float(
            roc_auc_score(y, prob)
        )
    else:
        out["roc_auc"] = float("nan")

    cm = confusion_matrix(
        y,
        pred,
        labels=[0, 1]
    )

    out["tn"], out["fp"], out["fn"], out["tp"] = [
        int(v) for v in cm.ravel()
    ]

    return out, pred


# =========================================================
# RECORDING-LEVEL AGGREGATION
# =========================================================

def aggregate_recordings(meta, y, prob):

    d = meta.copy()

    d["y_true"] = y
    d["prob_incorrect"] = prob.reshape(-1)

    out = []

    for source, group in d.groupby(
        "Source_File",
        sort=True
    ):

        p = float(
            group.prob_incorrect.mean()
        )

        pred = int(p >= 0.5)

        out.append({
            "Source_File": source,
            "Participant": group.Participant.iloc[0],
            "Label": group.Label.iloc[0],
            "y_true": int(group.y_true.iloc[0]),
            "prob_incorrect_mean": p,
            "prediction": pred,
            "correct_prediction": int(
                pred == int(group.y_true.iloc[0])
            ),
            "n_windows": len(group)
        })

    return pd.DataFrame(out)


# =========================================================
# WINDOW SUBSETTING
# =========================================================

def subset(X, y, meta, files):

    mask = meta.Source_File.isin(files).to_numpy()

    return (
        X[mask],
        y[mask],
        meta.loc[mask].reset_index(drop=True)
    )


# =========================================================
# SINGLE LOPO FOLD
# =========================================================

def run_fold(
    df,
    rec_df,
    X,
    y,
    meta,
    model_name,
    person,
    seed,
    out_root
):

    set_seed(seed)

    train_files, val_files, test_files = (
        make_lopo_splits(
            rec_df,
            person,
            seed
        )
    )

    train_df = df[
        df.Source_File.isin(train_files)
    ]

    # Fit scaler using training data only.
    mean, std = fit_zscore(train_df)

    Xtr, ytr, mtr = subset(
        X, y, meta, train_files
    )

    Xv, yv, mv = subset(
        X, y, meta, val_files
    )

    Xte, yte, mte = subset(
        X, y, meta, test_files
    )

    # Apply training scaler.
    Xtr = ((Xtr - mean) / std).astype(np.float32)
    Xv = ((Xv - mean) / std).astype(np.float32)
    Xte = ((Xte - mean) / std).astype(np.float32)

    # Class weights.
    classes = np.unique(ytr)

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=ytr
    )

    class_weights = {
        int(c): float(w)
        for c, w in zip(classes, weights)
    }

    # Build model.
    model = build_model(
        model_name,
        (WINDOW_SIZE, len(FEATURES))
    )

    # Model-specific fold directory.
    fold_dir = (
        Path(out_root)
        / "lopo"
        / model_name
        / f"test_{person}_seed{seed}"
    )

    fold_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    callbacks = [

        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=PATIENCE,
            restore_best_weights=True,
            verbose=1
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=6,
            min_lr=1e-5,
            verbose=1
        ),

        tf.keras.callbacks.CSVLogger(
            str(fold_dir / "training_log.csv")
        )
    ]

    # Training.
    hist = model.fit(
        Xtr,
        ytr,
        validation_data=(Xv, yv),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=2
    )

    # Window-level prediction.
    prob = model.predict(
        Xte,
        batch_size=BATCH_SIZE,
        verbose=0
    ).reshape(-1)

    met, pred = metrics(yte, prob)

    met.update({
        "model": model_name,
        "test_person": person,
        "seed": seed,
        "n_train_windows": len(ytr),
        "n_val_windows": len(yv),
        "n_test_windows": len(yte),
        "best_epoch": int(
            np.argmin(hist.history["val_loss"]) + 1
        )
    })

    # Save window metrics.
    pd.DataFrame([met]).to_csv(
        fold_dir / "metrics_window.csv",
        index=False
    )

    # Confusion matrix.
    cm = np.array([
        [met["tn"], met["fp"]],
        [met["fn"], met["tp"]]
    ], dtype=int)

    pd.DataFrame(
        cm,
        index=["true_CORRECT", "true_INCORRECT"],
        columns=["pred_CORRECT", "pred_INCORRECT"]
    ).to_csv(
        fold_dir / "confusion_matrix.csv"
    )

    # Visualization.
    try:

        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(4, 3))

        ax.imshow(cm)

        ax.set_xticks(
            [0, 1],
            ["CORRECT", "INCORRECT"]
        )

        ax.set_yticks(
            [0, 1],
            ["CORRECT", "INCORRECT"]
        )

        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

        for (i, j), v in np.ndenumerate(cm):
            ax.text(
                j, i, str(v),
                ha="center",
                va="center"
            )

        fig.tight_layout()

        fig.savefig(
            fold_dir / "confusion_matrix.png",
            dpi=150
        )

        plt.close(fig)

        fig, ax = plt.subplots(figsize=(5, 3))

        ax.plot(
            hist.history["loss"],
            label="train"
        )

        ax.plot(
            hist.history["val_loss"],
            label="validation"
        )

        ax.set_xlabel("Epoch")
        ax.set_ylabel("Binary crossentropy")
        ax.legend()

        fig.tight_layout()

        fig.savefig(
            fold_dir / "loss_curve.png",
            dpi=150
        )

        plt.close(fig)

    except Exception as e:

        print("Plot skipped:", e)

    # Save window predictions.
    pd.DataFrame({
        "y_true": yte,
        "prob_incorrect": prob,
        "prediction": pred,
        "Source_File": mte.Source_File,
        "Participant": mte.Participant,
        "Label": mte.Label,
        "start_sample": mte.start_sample,
        "end_sample": mte.end_sample
    }).to_csv(
        fold_dir / "predictions_window.csv",
        index=False
    )

    # Recording-level predictions.
    rec = aggregate_recordings(
        mte,
        yte,
        prob
    )

    rec.to_csv(
        fold_dir / "predictions_recording.csv",
        index=False
    )

    rec_metrics, _ = metrics(
        rec.y_true.to_numpy(),
        rec.prob_incorrect_mean.to_numpy()
    )

    pd.DataFrame([rec_metrics]).to_csv(
        fold_dir / "metrics_recording.csv",
        index=False
    )

    # Save model.
    model.save(
        fold_dir / "model.keras"
    )

    # Save scaler.
    with open(
        fold_dir / "scaler.json",
        "w"
    ) as f:

        json.dump({
            "features": FEATURES,
            "mean": mean.tolist(),
            "std": std.tolist(),
            "fitted_on_files": sorted(train_files)
        }, f, indent=2)

    # Save split information.
    with open(
        fold_dir / "split.json",
        "w"
    ) as f:

        json.dump({
            "train_files": sorted(train_files),
            "validation_files": sorted(val_files),
            "test_files": sorted(test_files)
        }, f, indent=2)

    pd.DataFrame(
        hist.history
    ).to_csv(
        fold_dir / "history.csv",
        index=False
    )

    print(
        f"{model_name} {person} seed{seed}: "
        f"acc={met['accuracy']:.4f}, "
        f"macroF1={met['macro_f1']:.4f}"
    )

    return met, rec_metrics


# =========================================================
# MAIN
# =========================================================

def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--data",
        default=str(DATA_DIR)
    )

    ap.add_argument(
        "--out",
        default=str(OUTPUT_DIR)
    )

    ap.add_argument(
        "--seeds",
        default="42",
        help="Contoh: 42 atau 42,43,44"
    )

    ap.add_argument(
        "--models",
        default="1dcnn,cnn_lstm"
    )

    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # Load the same balanced dataset.
    df, rec_df, excluded = load_dataset(
        args.data,
        seed=42,
        balance=True
    )

    X, y, meta, qc = make_windows(df)

    # Shared dataset manifests.
    save_manifest(
        rec_df,
        excluded,
        out
    )

    meta.to_csv(
        out / "window_manifest.csv",
        index=False
    )

    qc.to_csv(
        out / "window_qc.csv",
        index=False
    )

    seeds = [
        int(x.strip())
        for x in args.seeds.split(",")
    ]

    model_names = [
        x.strip().lower()
        for x in args.models.split(",")
    ]

    # Validate model names.
    invalid_models = [
        m for m in model_names
        if m not in VALID_MODELS
    ]

    if invalid_models:
        raise ValueError(
            f"Model tidak dikenal: {invalid_models}. "
            f"Gunakan: {VALID_MODELS}"
        )

    # Run each model independently.
    for model_name in model_names:

        print("\n" + "=" * 60)
        print(f"STARTING MODEL: {model_name}")
        print("=" * 60)

        all_metrics = []
        all_rec_metrics = []

        # Model-specific output directory.
        model_out = (
            out / "lopo" / model_name
        )

        model_out.mkdir(
            parents=True,
            exist_ok=True
        )

        for seed in seeds:

            for person in sorted(
                rec_df.Participant.unique()
            ):

                met, rmet = run_fold(
                    df,
                    rec_df,
                    X,
                    y,
                    meta,
                    model_name,
                    person,
                    seed,
                    out
                )

                all_metrics.append(met)

                all_rec_metrics.append({
                    **rmet,
                    "model": model_name,
                    "test_person": person,
                    "seed": seed
                })

        # Combine results for this model only.
        wm = pd.DataFrame(all_metrics)
        rm = pd.DataFrame(all_rec_metrics)

        # Unique filenames per model.
        window_file = (
            model_out /
            f"all_lopo_{model_name}_window_metrics.csv"
        )

        recording_file = (
            model_out /
            f"all_lopo_{model_name}_recording_metrics.csv"
        )

        wm.to_csv(
            window_file,
            index=False
        )

        rm.to_csv(
            recording_file,
            index=False
        )

        # Model-specific summaries.
        summary = wm.groupby("model")[
            METRIC_COLUMNS
        ].agg(["mean", "std"])

        recording_summary = rm.groupby("model")[
            METRIC_COLUMNS
        ].agg(["mean", "std"])

        summary.to_csv(
            model_out /
            f"summary_lopo_{model_name}_window.csv"
        )

        recording_summary.to_csv(
            model_out /
            f"summary_lopo_{model_name}_recording.csv"
        )

        # Best epoch summary.
        epoch_summary = (
            wm.groupby("model")
            ["best_epoch"]
            .median()
        )

        epoch_summary.to_csv(
            model_out /
            f"summary_lopo_{model_name}_best_epoch.csv"
        )

        print("\nWINDOW SUMMARY")
        print(summary)

        print("\nRECORDING SUMMARY")
        print(recording_summary)

        print("\nBEST EPOCH MEDIAN")
        print(epoch_summary)

        print("\nSAVED OUTPUTS:")
        print(window_file)
        print(recording_file)

        print(f"\nFINISHED MODEL: {model_name}")


if __name__ == "__main__":
    main()
