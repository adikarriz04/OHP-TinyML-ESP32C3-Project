
import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from config import *
from preprocessing import (
    load_dataset,
    make_windows,
    fit_zscore,
    save_manifest
)
from models import build_model


# ======================================================
# FINAL TRAINING CONFIGURATION
# ======================================================

FINAL_EPOCHS = 20
FINAL_BATCH_SIZE = 32
FINAL_LEARNING_RATE = 0.001


# ======================================================
# REPRODUCIBILITY
# ======================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


# ======================================================
# CLASS WEIGHTS
# ======================================================

def calculate_class_weights(y):

    classes, counts = np.unique(y, return_counts=True)

    total = len(y)
    n_classes = len(classes)

    weights = {
        int(cls): float(total / (n_classes * count))
        for cls, count in zip(classes, counts)
    }

    return weights


# ======================================================
# MAIN
# ======================================================

def main():

    parser = argparse.ArgumentParser(
        description="Final training model CNN-LSTM untuk OHP."
    )

    parser.add_argument(
        "--data",
        default=str(DATA_DIR)
    )

    parser.add_argument(
        "--out",
        default=str(OUTPUT_DIR / "final_cnn_lstm")
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=FINAL_EPOCHS
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=FINAL_BATCH_SIZE
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED
    )

    args = parser.parse_args()

    if args.epochs <= 0 or args.batch_size <= 0:
        raise ValueError(
            "Epoch dan batch size harus lebih dari 0."
        )

    set_seed(args.seed)

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    # ==================================================
    # 1. LOAD DATASET
    # ==================================================

    print("\n========== 1. LOADING DATASET ==========")

    df, rec_df, excluded = load_dataset(
        data_dir=args.data,
        seed=args.seed,
        balance=True
    )

    print("Jumlah rekaman:", len(rec_df))

    print("\nDistribusi rekaman:")

    recording_counts = (
        rec_df.groupby(["Participant", "Label"])
        .size()
        .unstack(fill_value=0)
    )

    print(recording_counts)

    # Validasi dataset final.
    if len(rec_df) != 100:
        raise ValueError(
            f"Jumlah rekaman seharusnya 100, ditemukan {len(rec_df)}."
        )

    if len(recording_counts) != 5:
        raise ValueError(
            "Dataset seharusnya terdiri dari 5 peserta."
        )

    if not (
        (recording_counts["CORRECT"] == 10).all()
        and
        (recording_counts["INCORRECT"] == 10).all()
    ):
        raise ValueError(
            "Distribusi rekaman tidak sesuai."
        )

    # ==================================================
    # 2. WINDOWING
    # ==================================================

    print("\n========== 2. CREATING WINDOWS ==========")

    X, y, meta, qc = make_windows(df)

    print("X shape:", X.shape)
    print("y shape:", y.shape)

    label_counts = (
        pd.Series(y)
        .map({
            0: "CORRECT",
            1: "INCORRECT"
        })
        .value_counts()
    )

    print("\nDistribusi window:")
    print(label_counts)

    # Validasi dimensi input.
    expected_shape = (
        WINDOW_SIZE,
        len(FEATURES)
    )

    if X.ndim != 3 or X.shape[1:] != expected_shape:
        raise ValueError(
            f"Dimensi X tidak sesuai. "
            f"Expected: (N, {expected_shape[0]}, {expected_shape[1]}), "
            f"Found: {X.shape}"
        )

    if not np.isfinite(X).all():
        raise ValueError(
            "Dataset mengandung NaN atau infinite values."
        )

    # ==================================================
    # 3. FIT Z-SCORE SCALER
    # ==================================================

    print("\n========== 3. FITTING SCALER ==========")

    mean, std = fit_zscore(df)

    if not np.isfinite(mean).all():
        raise ValueError("Scaler mean mengandung nilai tidak valid.")

    if not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError("Scaler std tidak valid.")

    print("\nFeature normalization:")

    for i, feature in enumerate(FEATURES):
        print(
            f"{feature}: "
            f"mean={mean[i]:.8f}, "
            f"std={std[i]:.8f}"
        )

    # Normalisasi seluruh window.
    X = (
        X - mean.reshape(1, 1, -1)
    ) / std.reshape(1, 1, -1)

    X = X.astype(np.float32)

    if not np.isfinite(X).all():
        raise ValueError(
            "Hasil normalisasi mengandung NaN atau infinite values."
        )

    # Simpan scaler final.
    scaler_data = {
        "features": FEATURES,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "normalization": "z-score",
        "ddof": 0,
        "window_size": WINDOW_SIZE,
        "stride": STRIDE,
        "sampling_frequency_hz": FS_HZ
    }

    scaler_path = outdir / "scaler.json"

    with open(scaler_path, "w") as f:
        json.dump(scaler_data, f, indent=4)

    # ==================================================
    # 4. CLASS WEIGHTS
    # ==================================================

    print("\n========== 4. CALCULATING CLASS WEIGHTS ==========")

    class_weights = calculate_class_weights(y)

    print("Class weights:", class_weights)

    # ==================================================
    # 5. BUILD CNN-LSTM MODEL
    # ==================================================

    print("\n========== 5. BUILDING CNN-LSTM ==========")

    model = build_model(
        name="cnn_lstm",
        input_shape=(
            WINDOW_SIZE,
            len(FEATURES)
        )
    )

    model.summary()

    # Pastikan optimizer menggunakan learning rate final.
    model.optimizer.learning_rate.assign(
        FINAL_LEARNING_RATE
    )

    # ==================================================
    # 6. FINAL TRAINING
    # ==================================================

    print("\n========== 6. FINAL TRAINING ==========")

    print("Model        : CNN-LSTM")
    print("Epochs       :", args.epochs)
    print("Batch size   :", args.batch_size)
    print("Learning rate:", FINAL_LEARNING_RATE)
    print("Input shape  :", X.shape)
    print("Seed         :", args.seed)

    history = model.fit(
        X,
        y,
        epochs=args.epochs,
        batch_size=args.batch_size,
        shuffle=True,
        class_weight=class_weights,
        verbose=2
    )

    # ==================================================
    # 7. SAVE MODEL AND TRAINING ARTIFACTS
    # ==================================================

    print("\n========== 7. SAVING ARTIFACTS ==========")

    model_path = outdir / "final_cnn_lstm.keras"

    model.save(model_path)

    history_path = outdir / "training_history.csv"

    pd.DataFrame(history.history).to_csv(
        history_path,
        index=False
    )

    save_manifest(
        rec_df,
        excluded,
        outdir
    )

    meta.to_csv(
        outdir / "window_manifest.csv",
        index=False
    )

    qc.to_csv(
        outdir / "window_qc.csv",
        index=False
    )

    # ==================================================
    # 8. SAVE TRAINING SUMMARY
    # ==================================================

    summary = {
        "model": "cnn_lstm",
        "architecture": {
            "conv1_filters": 32,
            "conv1_kernel": 5,
            "conv2_filters": 64,
            "conv2_kernel": 3,
            "lstm_units": 48,
            "dense_units": 64,
            "dropout": 0.3,
            "output_units": 1,
            "output_activation": "sigmoid"
        },
        "recordings": int(len(rec_df)),
        "windows": int(len(y)),
        "input_shape": list(X.shape[1:]),
        "features": FEATURES,
        "sampling_frequency_hz": FS_HZ,
        "window_size": WINDOW_SIZE,
        "stride": STRIDE,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": FINAL_LEARNING_RATE,
        "optimizer": "Adam",
        "loss": "binary_crossentropy",
        "normalization": "z-score",
        "class_weights": class_weights,
        "seed": args.seed,
        "excluded_recordings": excluded
    }

    summary_path = outdir / "training_summary.json"

    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=4)

    # ==================================================
    # 9. COMPLETION
    # ==================================================

    print("\n========== FINAL CNN-LSTM TRAINING COMPLETED ==========")

    print("Model  :", model_path)
    print("Scaler :", scaler_path)
    print("History:", history_path)
    print("Output :", outdir)

    print("\nTraining loss akhir:",
          history.history["loss"][-1])

    print("Training accuracy akhir:",
          history.history["accuracy"][-1])

    print("\nCatatan:")
    print("Training accuracy bukan hasil evaluasi generalisasi.")
    print("Gunakan hasil LOPO sebagai evaluasi generalisasi.")
    print("Model ini dilatih menggunakan seluruh dataset final.")
    print("Scaler ini harus digunakan kembali saat deployment.")


if __name__ == "__main__":
    main()
