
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

TFLITE_INT8_PATH = MODEL_DIR / "final_1dcnn_int8.tflite"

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

    if isinstance(mean_data, dict):
        mean = np.array(
            [mean_data[f] for f in FEATURES],
            dtype=np.float32
        )
    else:
        mean = np.asarray(mean_data, dtype=np.float32)

    if isinstance(std_data, dict):
        std = np.array(
            [std_data[f] for f in FEATURES],
            dtype=np.float32
        )
    else:
        std = np.asarray(std_data, dtype=np.float32)

    if mean.shape != (len(FEATURES),):
        raise ValueError(f"Mean shape tidak sesuai: {mean.shape}")

    if std.shape != (len(FEATURES),):
        raise ValueError(f"Std shape tidak sesuai: {std.shape}")

    if np.any(std <= 0):
        raise ValueError("Scaler memiliki std <= 0.")

    return mean, std


# ============================================================
# LOAD DATASET
# ============================================================

print("\n========== 1. LOADING DATASET ==========")

df, rec_df, excluded = load_dataset(
    seed=RANDOM_SEED,
    balance=True
)

X_raw, y, meta, qc = make_windows(df)

print(f"Jumlah rekaman : {len(rec_df)}")
print(f"Jumlah window  : {len(X_raw)}")


# ============================================================
# NORMALIZATION
# ============================================================

print("\n========== 2. NORMALIZATION ==========")

mean, std = load_scaler(SCALER_PATH)

X = (
    X_raw - mean.reshape(1, 1, -1)
) / std.reshape(1, 1, -1)

X = X.astype(np.float32)

print(f"Input shape: {X.shape}")
print(f"Input dtype: {X.dtype}")


# ============================================================
# LOAD KERAS MODEL
# ============================================================

print("\n========== 3. LOADING KERAS MODEL ==========")

keras_model = tf.keras.models.load_model(
    KERAS_MODEL_PATH
)

keras_predictions = keras_model.predict(
    X,
    batch_size=32,
    verbose=0
).reshape(-1)

print("Keras model loaded.")


# ============================================================
# REPRESENTATIVE DATASET
# ============================================================

print("\n========== 4. PREPARING REPRESENTATIVE DATASET ==========")

def representative_dataset():
    # Gunakan seluruh window hasil normalisasi.
    # Input harus float32 dengan shape (1, 100, 6).
    for i in range(len(X)):
        yield [X[i:i + 1].astype(np.float32)]


# ============================================================
# INT8 QUANTIZATION
# ============================================================

print("\n========== 5. INT8 QUANTIZATION ==========")

converter = tf.lite.TFLiteConverter.from_keras_model(
    keras_model
)

converter.optimizations = [tf.lite.Optimize.DEFAULT]

converter.representative_dataset = representative_dataset

# Memaksa seluruh operasi menggunakan integer INT8.
converter.target_spec.supported_ops = [
    tf.lite.OpsSet.TFLITE_BUILTINS_INT8
]

# Input dan output juga menggunakan INT8.
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8

tflite_model = converter.convert()

with open(TFLITE_INT8_PATH, "wb") as f:
    f.write(tflite_model)

model_size_kb = TFLITE_INT8_PATH.stat().st_size / 1024

print(f"INT8 model saved: {TFLITE_INT8_PATH}")
print(f"INT8 model size : {model_size_kb:.2f} KB")


# ============================================================
# LOAD INT8 INTERPRETER
# ============================================================

print("\n========== 6. LOADING INT8 MODEL ==========")

interpreter = tf.lite.Interpreter(
    model_path=str(TFLITE_INT8_PATH)
)

interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

input_info = input_details[0]
output_info = output_details[0]

print("Input details :", input_info)
print("Output details:", output_info)

if input_info["dtype"] != np.int8:
    raise TypeError("Input model bukan INT8.")

if output_info["dtype"] != np.int8:
    raise TypeError("Output model bukan INT8.")

input_scale, input_zero_point = input_info["quantization"]
output_scale, output_zero_point = output_info["quantization"]

if input_scale <= 0 or output_scale <= 0:
    raise ValueError("Quantization scale tidak valid.")

if tuple(input_info["shape"]) != (1, 100, 6):
    raise ValueError(
        f"Input shape tidak sesuai: {input_info['shape']}"
    )

print("\nQuantization parameters:")
print(f"Input scale       : {input_scale}")
print(f"Input zero point  : {input_zero_point}")
print(f"Output scale      : {output_scale}")
print(f"Output zero point : {output_zero_point}")


# ============================================================
# INT8 INFERENCE
# ============================================================

print("\n========== 7. INT8 INFERENCE ==========")

input_index = input_info["index"]
output_index = output_info["index"]

int8_predictions = []

for i in range(len(X)):
    sample = X[i:i + 1]

    # Quantize float32 input menjadi INT8.
    quantized_input = np.round(
        sample / input_scale + input_zero_point
    )

    quantized_input = np.clip(
        quantized_input, -128, 127
    ).astype(np.int8)

    interpreter.set_tensor(
        input_index,
        quantized_input
    )

    interpreter.invoke()

    quantized_output = interpreter.get_tensor(
        output_index
    )

    # Dequantize output INT8 menjadi probabilitas float32.
    probability = (
        quantized_output.astype(np.float32)
        - output_zero_point
    ) * output_scale

    int8_predictions.append(float(probability[0][0]))

int8_predictions = np.asarray(
    int8_predictions,
    dtype=np.float32
)

print(f"INT8 predictions: {int8_predictions.shape}")


# ============================================================
# PARITY TEST
# ============================================================

print("\n========== 8. INT8 PARITY TEST ==========")

absolute_errors = np.abs(
    keras_predictions - int8_predictions
)

mean_error = float(np.mean(absolute_errors))
max_error = float(np.max(absolute_errors))

keras_classes = (
    keras_predictions >= THRESHOLD
).astype(int)

int8_classes = (
    int8_predictions >= THRESHOLD
).astype(int)

agreement = float(
    np.mean(keras_classes == int8_classes) * 100
)

print(f"Mean absolute probability error : {mean_error:.8f}")
print(f"Maximum absolute probability error: {max_error:.8f}")
print(f"Classification agreement        : {agreement:.2f}%")


# ============================================================
# SAVE COMPARISON
# ============================================================

comparison = pd.DataFrame({
    "Actual_Label": y,
    "Keras_Probability": keras_predictions,
    "INT8_Probability": int8_predictions,
    "Keras_Prediction": keras_classes,
    "INT8_Prediction": int8_classes,
    "Absolute_Error": absolute_errors
})

comparison.to_csv(
    MODEL_DIR / "int8_parity_comparison.csv",
    index=False
)


# ============================================================
# MODEL SIZE COMPARISON
# ============================================================

FLOAT32_PATH = MODEL_DIR / "final_1dcnn_float32.tflite"

if FLOAT32_PATH.exists():
    float32_size = FLOAT32_PATH.stat().st_size / 1024

    reduction = (
        (1 - model_size_kb / float32_size) * 100
    )

    print("\nModel size comparison:")
    print(f"Float32 : {float32_size:.2f} KB")
    print(f"INT8    : {model_size_kb:.2f} KB")
    print(f"Reduction: {reduction:.2f}%")


# ============================================================
# SUMMARY
# ============================================================

print("\n========== INT8 QUANTIZATION COMPLETED ==========")

print(f"Model size  : {model_size_kb:.2f} KB")
print(f"Mean error  : {mean_error:.8f}")
print(f"Max error   : {max_error:.8f}")
print(f"Agreement   : {agreement:.2f}%")

print("\nOutput:")
print(TFLITE_INT8_PATH)
print(MODEL_DIR / "int8_parity_comparison.csv")
