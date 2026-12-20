
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from config import ROOT, OUTPUT_DIR, FEATURES, RANDOM_SEED
from preprocessing import load_dataset, make_windows


# =========================================================
# PATH
# =========================================================

FINAL_DIR = OUTPUT_DIR / "final_1dcnn"

MODEL_PATH = FINAL_DIR / "final_1dcnn_int8.tflite"
SCALER_PATH = FINAL_DIR / "scaler.json"
PARITY_PATH = FINAL_DIR / "int8_parity_comparison.csv"

FIRMWARE_DIR = ROOT / "firmware" / "ohp_tflm_test"
HEADER_PATH = FIRMWARE_DIR / "test_vectors.h"


# =========================================================
# SELECTED WINDOWS
# =========================================================

# Mencakup window biasa dan dua kasus mismatch
# yang ditemukan pada pengujian parity sebelumnya.

SELECTED_INDICES = [
    0, 500, 1000, 1243, 1368, 1500, 2008
]


# =========================================================
# VALIDATE FILES
# =========================================================

for path in [MODEL_PATH, SCALER_PATH, PARITY_PATH]:
    if not path.exists():
        raise FileNotFoundError(f"File tidak ditemukan: {path}")


# =========================================================
# LOAD SCALER
# =========================================================

with open(SCALER_PATH, "r", encoding="utf-8") as f:
    scaler = json.load(f)

if scaler["features"] != FEATURES:
    raise ValueError("Urutan fitur scaler tidak sesuai config.py")

mean = np.asarray(scaler["mean"], dtype=np.float32)
std = np.asarray(scaler["std"], dtype=np.float32)

if len(mean) != 6 or len(std) != 6:
    raise ValueError("Scaler harus memiliki enam fitur.")


# =========================================================
# RECONSTRUCT WINDOWS
# =========================================================

print("=== RECONSTRUCTING DATASET ===")

df, rec_df, excluded = load_dataset(
    seed=RANDOM_SEED,
    balance=True
)

X, y, meta, qc = make_windows(df)

print("Recordings :", len(rec_df))
print("Windows    :", len(X))
print("X shape    :", X.shape)
print("y shape    :", y.shape)

if X.shape != (2009, 100, 6):
    raise ValueError(
        f"Jumlah/dimensi window tidak sesuai: {X.shape}"
    )


# =========================================================
# LOAD PYTHON PARITY REFERENCE
# =========================================================

parity = pd.read_csv(PARITY_PATH)

required_columns = [
    "Actual_Label",
    "INT8_Probability",
    "INT8_Prediction"
]

if not all(c in parity.columns for c in required_columns):
    raise ValueError("Kolom parity CSV tidak lengkap.")

if len(parity) != len(X):
    raise ValueError(
        f"Jumlah parity ({len(parity)}) berbeda "
        f"dengan jumlah window ({len(X)})."
    )

if not np.array_equal(
    y,
    parity["Actual_Label"].to_numpy(dtype=np.int64)
):
    raise ValueError(
        "Label window tidak sesuai parity CSV. "
        "Jangan lanjut sebelum urutan data diperiksa."
    )


# =========================================================
# NORMALIZATION
# =========================================================

print("\n=== NORMALIZATION ===")

X_norm = ((X - mean) / std).astype(np.float32)

print("Normalized shape:", X_norm.shape)


# =========================================================
# LOAD TFLITE INT8
# =========================================================

print("\n=== LOADING TFLITE ===")

interpreter = tf.lite.Interpreter(
    model_path=str(MODEL_PATH)
)

interpreter.allocate_tensors()

input_details = interpreter.get_input_details()[0]
output_details = interpreter.get_output_details()[0]

input_scale, input_zero_point = input_details["quantization"]
output_scale, output_zero_point = output_details["quantization"]

if input_details["dtype"] != np.int8:
    raise ValueError("Model input bukan INT8.")

if output_details["dtype"] != np.int8:
    raise ValueError("Model output bukan INT8.")

print("Input scale:", input_scale)
print("Input zero point:", input_zero_point)
print("Output scale:", output_scale)
print("Output zero point:", output_zero_point)


# =========================================================
# FULL DATASET PARITY VALIDATION
# =========================================================

print("\n=== VALIDATING ALL 2009 WINDOWS ===")

esp_reference_probs = []

for i in range(len(X_norm)):

    # Quantize normalized input
    q = np.rint(
        X_norm[i] / input_scale + input_zero_point
    )

    q = np.clip(q, -128, 127).astype(np.int8)

    interpreter.set_tensor(
        input_details["index"],
        q.reshape(1, 100, 6)
    )

    interpreter.invoke()

    q_output = interpreter.get_tensor(
        output_details["index"]
    )[0, 0]

    probability = (
        int(q_output) - output_zero_point
    ) * output_scale

    esp_reference_probs.append(probability)


esp_reference_probs = np.asarray(
    esp_reference_probs,
    dtype=np.float32
)

expected_probs = parity[
    "INT8_Probability"
].to_numpy(dtype=np.float32)

max_error = np.max(
    np.abs(esp_reference_probs - expected_probs)
)

mean_error = np.mean(
    np.abs(esp_reference_probs - expected_probs)
)

print("Mean absolute error:", mean_error)
print("Max absolute error :", max_error)

if max_error > 1e-6:
    raise ValueError(
        "Parity validation gagal. "
        "Urutan window atau kuantisasi belum identik."
    )

print("[OK] All 2009 windows match Python reference.")


# =========================================================
# GENERATE TEST VECTOR HEADER
# =========================================================

print("\n=== GENERATING TEST VECTORS ===")

FIRMWARE_DIR.mkdir(parents=True, exist_ok=True)

selected = []

for idx in SELECTED_INDICES:

    q = np.rint(
        X_norm[idx] / input_scale + input_zero_point
    )

    q = np.clip(q, -128, 127).astype(np.int8)

    selected.append(q.reshape(-1))


with HEADER_PATH.open("w", encoding="utf-8") as f:

    f.write("#pragma once\n")
    f.write("#include <stdint.h>\n\n")

    f.write(f"constexpr int TEST_VECTOR_COUNT = {len(selected)};\n")
    f.write("constexpr int TEST_VECTOR_SIZE = 600;\n\n")

    f.write(
        "const int32_t g_window_indices[TEST_VECTOR_COUNT] = {\n"
    )
    f.write(
        "  " + ", ".join(map(str, SELECTED_INDICES)) + "\n"
    )
    f.write("};\n\n")

    f.write(
        "const int8_t g_test_labels[TEST_VECTOR_COUNT] = {\n"
    )
    f.write(
        "  " + ", ".join(
            str(int(y[i])) for i in SELECTED_INDICES
        ) + "\n"
    )
    f.write("};\n\n")

    f.write(
        "const float g_expected_probs[TEST_VECTOR_COUNT] = {\n"
    )
    f.write(
        "  " + ", ".join(
            f"{float(expected_probs[i]):.9f}f"
            for i in SELECTED_INDICES
        ) + "\n"
    )
    f.write("};\n\n")

    f.write(
        "const int8_t g_test_vectors[TEST_VECTOR_COUNT][TEST_VECTOR_SIZE] = {\n"
    )

    for vector in selected:

        f.write("  {\n")

        for j in range(0, len(vector), 20):
            values = ", ".join(
                str(int(v)) for v in vector[j:j + 20]
            )
            f.write(f"    {values},\n")

        f.write("  },\n")

    f.write("};\n")


print("[OK] Test vector header generated.")
print("Output:", HEADER_PATH)
print("Selected windows:", SELECTED_INDICES)
print("Total vectors:", len(selected))
print("Total input values:", len(selected) * 600)
