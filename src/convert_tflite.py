
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from config import OUTPUT_DIR, FEATURES
from preprocessing import load_dataset, make_windows


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_DIR = OUTPUT_DIR / "final_1dcnn"

KERAS_MODEL_PATH = MODEL_DIR / "final_1dcnn.keras"
SCALER_PATH = MODEL_DIR / "scaler.json"
TFLITE_PATH = MODEL_DIR / "final_1dcnn_float32.tflite"

RANDOM_SEED = 42
THRESHOLD = 0.5


# ============================================================
# LOAD SCALER
# ============================================================

def load_scaler(path):
    with open(path, "r", encoding="utf-8") as f:
        scaler = json.load(f)

    mean_data = scaler["mean"]
    std_data = scaler["std"]

    # Mendukung format dictionary maupun list
    if isinstance(mean_data, dict):
        mean = np.array(
            [mean_data[feature] for feature in FEATURES],
            dtype=np.float32
        )
    else:
        mean = np.asarray(mean_data, dtype=np.float32)

    if isinstance(std_data, dict):
        std = np.array(
            [std_data[feature] for feature in FEATURES],
            dtype=np.float32
        )
    else:
        std = np.asarray(std_data, dtype=np.float32)

    if mean.shape != (len(FEATURES),):
        raise ValueError(f"Mean shape tidak sesuai: {mean.shape}")

    if std.shape != (len(FEATURES),):
        raise ValueError(f"Std shape tidak sesuai: {std.shape}")

    if np.any(std <= 0):
        raise ValueError("Scaler memiliki nilai std <= 0.")

    return mean, std


# ============================================================
# LOAD DATASET AND CREATE WINDOWS
# ============================================================

print("\n========== 1. LOADING DATASET ==========")

df, rec_df, excluded = load_dataset(
    seed=RANDOM_SEED,
    balance=True
)

print(f"Jumlah rekaman : {len(rec_df)}")
print(f"Jumlah sampel  : {len(df)}")

X_raw, y, meta, qc = make_windows(df)

print(f"X raw shape    : {X_raw.shape}")
print(f"y shape        : {y.shape}")


# ============================================================
# NORMALIZATION
# ============================================================

print("\n========== 2. NORMALIZATION ==========")

mean, std = load_scaler(SCALER_PATH)

X = (X_raw - mean.reshape(1, 1, -1)) / std.reshape(1, 1, -1)
X = X.astype(np.float32)

print(f"Normalized X shape: {X.shape}")
print(f"Input dtype        : {X.dtype}")


# ============================================================
# LOAD KERAS MODEL
# ============================================================

print("\n========== 3. LOADING KERAS MODEL ==========")

keras_model = tf.keras.models.load_model(KERAS_MODEL_PATH)

keras_predictions = keras_model.predict(
    X,
    batch_size=32,
    verbose=0
).reshape(-1)

print("Keras model loaded.")
print(f"Keras predictions: {keras_predictions.shape}")


# ============================================================
# CONVERT TO FLOAT32 TFLITE
# ============================================================

print("\n========== 4. CONVERTING TO TFLITE ==========")

converter = tf.lite.TFLiteConverter.from_keras_model(keras_model)

# Tidak menggunakan quantization.
# Model tetap menggunakan float32.
tflite_model = converter.convert()

with open(TFLITE_PATH, "wb") as f:
    f.write(tflite_model)

model_size_kb = TFLITE_PATH.stat().st_size / 1024

print(f"TFLite model saved: {TFLITE_PATH}")
print(f"Model size        : {model_size_kb:.2f} KB")


# ============================================================
# LOAD TFLITE INTERPRETER
# ============================================================

print("\n========== 5. LOADING TFLITE MODEL ==========")

interpreter = tf.lite.Interpreter(
    model_path=str(TFLITE_PATH)
)

interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print("Input details :", input_details)
print("Output details:", output_details)

input_index = input_details[0]["index"]
output_index = output_details[0]["index"]

input_shape = input_details[0]["shape"]

if tuple(input_shape) != (1, 100, 6):
    raise ValueError(
        f"Input TFLite tidak sesuai. Expected (1,100,6), "
        f"got {tuple(input_shape)}"
    )


# ============================================================
# TFLITE INFERENCE
# ============================================================

print("\n========== 6. TFLITE INFERENCE ==========")

tflite_predictions = []

for i in range(len(X)):
    sample = X[i:i+1]

    interpreter.set_tensor(
        input_index,
        sample
    )

    interpreter.invoke()

    output = interpreter.get_tensor(output_index)

    tflite_predictions.append(float(output[0][0]))

tflite_predictions = np.asarray(
    tflite_predictions,
    dtype=np.float32
)

print(f"TFLite predictions: {tflite_predictions.shape}")


# ============================================================
# COMPARE KERAS AND TFLITE
# ============================================================

print("\n========== 7. MODEL PARITY TEST ==========")

absolute_errors = np.abs(
    keras_predictions - tflite_predictions
)

mean_error = float(np.mean(absolute_errors))
max_error = float(np.max(absolute_errors))

keras_classes = (keras_predictions >= THRESHOLD).astype(int)
tflite_classes = (tflite_predictions >= THRESHOLD).astype(int)

agreement = float(
    np.mean(keras_classes == tflite_classes) * 100
)

print(f"Mean absolute probability error : {mean_error:.8f}")
print(f"Maximum absolute probability error: {max_error:.8f}")
print(f"Classification agreement        : {agreement:.2f}%")

print("\nPrediction comparison:")

comparison = pd.DataFrame({
    "Actual_Label": y,
    "Keras_Probability": keras_predictions,
    "TFLite_Probability": tflite_predictions,
    "Keras_Prediction": keras_classes,
    "TFLite_Prediction": tflite_classes,
    "Absolute_Error": absolute_errors
})

comparison.to_csv(
    MODEL_DIR / "tflite_parity_comparison.csv",
    index=False
)

print("\nPrediction distribution:")
print(
    pd.Series(tflite_classes)
    .map({0: "CORRECT", 1: "INCORRECT"})
    .value_counts()
)

print("\n========== CONVERSION COMPLETED ==========")
print(f"Model       : {TFLITE_PATH}")
print(f"Model size  : {model_size_kb:.2f} KB")
print(f"Mean error  : {mean_error:.8f}")
print(f"Max error   : {max_error:.8f}")
print(f"Agreement   : {agreement:.2f}%")
