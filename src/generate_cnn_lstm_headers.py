
"""
Generate Arduino headers for final CNN-LSTM INT8 model.

Outputs:
1. model_data.h
2. test_vectors.h
3. cnn_lstm_test_vectors_metadata.json

Run from project root:
    python src/generate_cnn_lstm_headers.py

Optional:
    python src/generate_cnn_lstm_headers.py --indices 0,500,1000,1243,1368,1500,2008
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf


# ============================================================
# PROJECT IMPORTS
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from config import FEATURES, RANDOM_SEED
from preprocessing import load_dataset, make_windows


# ============================================================
# CONFIGURATION
# ============================================================

WINDOW_SIZE = 100
N_FEATURES = 6
THRESHOLD = 0.5

TEST_INDICES = [
    0,
    500,
    1000,
    1243,
    1368,
    1500,
    2008,
]


# ============================================================
# CHECKSUM
# ============================================================

def calculate_checksum(data):
    """
    Unsigned byte-sum checksum.

    Python and ESP32 use the same calculation:
    sum of each INT8 value interpreted as uint8,
    modulo 2^32.
    """

    values = np.asarray(data, dtype=np.int8)

    unsigned_values = values.view(np.uint8).astype(np.uint64)

    return int(
        unsigned_values.sum() % (2**32)
    )


# ============================================================
# LOAD SCALER
# ============================================================

def load_scaler(scaler_path):

    if not scaler_path.exists():
        raise FileNotFoundError(
            f"Scaler tidak ditemukan: {scaler_path}"
        )

    with open(
        scaler_path,
        "r",
        encoding="utf-8"
    ) as f:
        scaler = json.load(f)

    mean = scaler["mean"]
    std = scaler["std"]

    if isinstance(mean, dict):

        mean = [
            mean[name]
            for name in FEATURES
        ]

        std = [
            std[name]
            for name in FEATURES
        ]

    mean = np.asarray(
        mean,
        dtype=np.float32
    )

    std = np.asarray(
        std,
        dtype=np.float32
    )

    if mean.shape != (N_FEATURES,):
        raise ValueError(
            f"Mean scaler tidak sesuai: {mean.shape}"
        )

    if std.shape != (N_FEATURES,):
        raise ValueError(
            f"Std scaler tidak sesuai: {std.shape}"
        )

    if not np.all(np.isfinite(mean)):
        raise ValueError(
            "Mean scaler mengandung nilai tidak valid."
        )

    if (
        not np.all(np.isfinite(std))
        or np.any(std <= 0)
    ):
        raise ValueError(
            "Std scaler mengandung nilai tidak valid."
        )

    scaler_features = scaler.get("features")

    if (
        scaler_features is not None
        and list(scaler_features) != list(FEATURES)
    ):
        raise ValueError(
            "Urutan fitur scaler berbeda dengan config.py."
        )

    return mean, std


# ============================================================
# GENERATE MODEL_DATA.H
# ============================================================

def generate_model_header(
    model_path,
    output_path
):

    model_bytes = model_path.read_bytes()

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as f:

        f.write("#pragma once\n")
        f.write("#include <stdint.h>\n\n")

        f.write(
            "// Generated from final_cnn_lstm_int8.tflite\n"
        )

        f.write(
            "alignas(16) const unsigned char g_model[] = {\n"
        )

        for i in range(0, len(model_bytes), 12):

            chunk = model_bytes[i:i + 12]

            values = ", ".join(
                f"0x{byte:02X}"
                for byte in chunk
            )

            f.write(
                f"    {values},\n"
            )

        f.write("};\n\n")

        f.write(
            f"const unsigned int g_model_len = {len(model_bytes)};\n"
        )

    return len(model_bytes)


# ============================================================
# INPUT QUANTIZATION
# ============================================================

def quantize_window(
    window,
    mean,
    std,
    input_scale,
    input_zero_point
):

    window = np.asarray(
        window,
        dtype=np.float32
    )

    if window.shape != (
        WINDOW_SIZE,
        N_FEATURES
    ):
        raise ValueError(
            f"Window shape salah: {window.shape}"
        )

    # Standardization
    normalized = (
        window - mean.reshape(1, N_FEATURES)
    ) / std.reshape(1, N_FEATURES)

    # Affine INT8 quantization
    quantized = np.rint(
        normalized / float(input_scale)
        + int(input_zero_point)
    )

    quantized = np.clip(
        quantized,
        -128,
        127
    ).astype(np.int8)

    return quantized


# ============================================================
# CREATE REFERENCE TFLITE INTERPRETER
# ============================================================

def create_reference_interpreter(model_path):

    print(
        "[INFO] Creating TensorFlow Lite BUILTIN_REF interpreter."
    )

    try:

        resolver_type = (
            tf.lite.experimental.OpResolverType.BUILTIN_REF
        )

    except AttributeError as exc:

        raise RuntimeError(
            "TensorFlow pada environment ini tidak menyediakan "
            "tf.lite.experimental.OpResolverType.BUILTIN_REF. "
            "Periksa versi TensorFlow sebelum melanjutkan."
        ) from exc

    interpreter = tf.lite.Interpreter(
        model_path=str(model_path),
        experimental_op_resolver_type=resolver_type,
        num_threads=1
    )

    interpreter.allocate_tensors()

    return interpreter


# ============================================================
# TFLITE REFERENCE INFERENCE
# ============================================================

def run_tflite_inference(
    interpreter,
    input_detail,
    output_detail,
    quantized_window
):

    input_data = np.asarray(
        quantized_window,
        dtype=np.int8
    ).reshape(
        1,
        WINDOW_SIZE,
        N_FEATURES
    )

    interpreter.set_tensor(
        input_detail["index"],
        input_data
    )

    interpreter.invoke()

    raw_output = interpreter.get_tensor(
        output_detail["index"]
    )

    raw_value = int(
        np.asarray(raw_output).reshape(-1)[0]
    )

    output_scale, output_zero_point = (
        output_detail["quantization"]
    )

    probability = (
        raw_value - int(output_zero_point)
    ) * float(output_scale)

    probability = float(
        np.clip(probability, 0.0, 1.0)
    )

    prediction = int(
        probability >= THRESHOLD
    )

    return raw_value, probability, prediction


# ============================================================
# GENERATE TEST_VECTORS.H
# ============================================================

def generate_test_header(
    output_path,
    indices,
    labels,
    vectors,
    checksums,
    raw_outputs,
    probabilities,
    predictions,
    input_scale,
    input_zero_point,
    output_scale,
    output_zero_point
):

    count = len(indices)
    vector_size = WINDOW_SIZE * N_FEATURES

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as f:

        f.write("#pragma once\n")
        f.write("#include <stdint.h>\n\n")

        f.write(
            "// Generated using final_cnn_lstm_int8.tflite\n"
        )

        f.write(
            "// Reference: TensorFlow Lite BUILTIN_REF\n"
        )

        f.write(
            "// Label: 0=CORRECT, 1=INCORRECT\n\n"
        )

        f.write(
            f"constexpr int TEST_VECTOR_COUNT = {count};\n"
        )

        f.write(
            f"constexpr int TEST_VECTOR_SIZE = {vector_size};\n"
        )

        f.write(
            "constexpr float TEST_THRESHOLD = 0.5f;\n\n"
        )

        f.write(
            f"constexpr float TEST_INPUT_SCALE = {float(input_scale):.12g}f;\n"
        )

        f.write(
            f"constexpr int TEST_INPUT_ZERO_POINT = {int(input_zero_point)};\n"
        )

        f.write(
            f"constexpr float TEST_OUTPUT_SCALE = {float(output_scale):.12g}f;\n"
        )

        f.write(
            f"constexpr int TEST_OUTPUT_ZERO_POINT = {int(output_zero_point)};\n\n"
        )

        def write_array(
            name,
            ctype,
            values,
            formatter=str
        ):

            f.write(
                f"const {ctype} {name}[TEST_VECTOR_COUNT] = {{\n"
            )

            f.write("    ")

            f.write(
                ", ".join(
                    formatter(value)
                    for value in values
                )
            )

            f.write("\n};\n\n")

        write_array(
            "g_window_indices",
            "int32_t",
            indices
        )

        write_array(
            "g_test_labels",
            "int8_t",
            labels
        )

        write_array(
            "g_input_checksums",
            "uint32_t",
            checksums,
            lambda x: f"{int(x)}UL"
        )

        write_array(
            "g_expected_raw_outputs",
            "int8_t",
            raw_outputs
        )

        write_array(
            "g_expected_probs",
            "float",
            probabilities,
            lambda x: f"{x:.9f}f"
        )

        write_array(
            "g_expected_predictions",
            "int8_t",
            predictions
        )

        # Input vectors
        f.write(
            "const int8_t g_test_vectors"
            "[TEST_VECTOR_COUNT][TEST_VECTOR_SIZE] = {\n"
        )

        for vector in vectors:

            f.write("    {\n")

            for i in range(0, vector_size, 20):

                chunk = vector[i:i + 20]

                values = ", ".join(
                    str(int(x))
                    for x in chunk
                )

                f.write(
                    f"        {values},\n"
                )

            f.write("    },\n")

        f.write("};\n")


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data",
        default=str(PROJECT_ROOT / "dataset")
    )

    parser.add_argument(
        "--model-dir",
        default=str(
            PROJECT_ROOT
            / "outputs"
            / "final_cnn_lstm"
        )
    )

    parser.add_argument(
        "--out",
        default=str(
            PROJECT_ROOT
            / "firmware"
            / "ohp_cnn_lstm"
        )
    )

    parser.add_argument(
        "--indices",
        default=",".join(
            str(x)
            for x in TEST_INDICES
        )
    )

    args = parser.parse_args()

    data_dir = Path(args.data)
    model_dir = Path(args.model_dir)
    output_dir = Path(args.out)

    model_path = (
        model_dir
        / "final_cnn_lstm_int8.tflite"
    )

    scaler_path = (
        model_dir
        / "scaler.json"
    )

    if not model_path.exists():
        raise FileNotFoundError(model_path)

    if not scaler_path.exists():
        raise FileNotFoundError(scaler_path)

    indices = [
        int(x.strip())
        for x in args.indices.split(",")
        if x.strip()
    ]

    if not indices:
        raise ValueError(
            "Tidak ada indeks test vector."
        )

    if len(set(indices)) != len(indices):
        raise ValueError(
            "Indeks test vector duplikat."
        )

    # --------------------------------------------------------
    # 1. LOAD SCALER
    # --------------------------------------------------------

    print(
        "\n========== 1. LOAD SCALER =========="
    )

    mean, std = load_scaler(scaler_path)

    print("Features:", FEATURES)
    print("Mean    :", mean)
    print("Std     :", std)

    # --------------------------------------------------------
    # 2. LOAD DATASET
    # --------------------------------------------------------

    print(
        "\n========== 2. LOAD DATASET =========="
    )

    df, recording_df, excluded = load_dataset(
        str(data_dir),
        seed=RANDOM_SEED,
        balance=True
    )

    X, y, meta, qc = make_windows(df)

    print("Recordings:", len(recording_df))
    print("Windows   :", len(X))
    print("X shape   :", X.shape)
    print("y shape   :", y.shape)

    if X.ndim != 3:
        raise ValueError(
            "Dataset bukan array 3 dimensi."
        )

    if X.shape[1:] != (
        WINDOW_SIZE,
        N_FEATURES
    ):
        raise ValueError(
            f"Shape dataset salah: {X.shape}"
        )

    if min(indices) < 0 or max(indices) >= len(X):
        raise IndexError(
            f"Indeks harus berada pada 0 sampai {len(X)-1}."
        )

    # --------------------------------------------------------
    # 3. LOAD REFERENCE TFLITE MODEL
    # --------------------------------------------------------

    print(
        "\n========== 3. LOAD INT8 TFLITE REFERENCE =========="
    )

    interpreter = create_reference_interpreter(
        model_path
    )

    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]

    if input_detail["dtype"] != np.int8:
        raise TypeError(
            "Input model bukan INT8."
        )

    if output_detail["dtype"] != np.int8:
        raise TypeError(
            "Output model bukan INT8."
        )

    input_shape = tuple(
        int(x)
        for x in input_detail["shape"]
    )

    output_shape = tuple(
        int(x)
        for x in output_detail["shape"]
    )

    if input_shape != (
        1,
        WINDOW_SIZE,
        N_FEATURES
    ):
        raise ValueError(
            f"Input shape model salah: {input_shape}"
        )

    if output_shape not in (
        (1, 1),
        (1,)
    ):
        raise ValueError(
            f"Output shape model tidak didukung: {output_shape}"
        )

    input_scale, input_zero_point = (
        input_detail["quantization"]
    )

    output_scale, output_zero_point = (
        output_detail["quantization"]
    )

    if input_scale <= 0 or output_scale <= 0:
        raise ValueError(
            "Quantization scale harus lebih besar dari nol."
        )

    print(
        "Model size:",
        model_path.stat().st_size,
        "bytes"
    )

    print("Input shape :", input_shape)
    print("Output shape:", output_shape)

    print(
        "Input quantization:",
        input_scale,
        input_zero_point
    )

    print(
        "Output quantization:",
        output_scale,
        output_zero_point
    )

    print(
        "Interpreter reference: BUILTIN_REF"
    )

    # --------------------------------------------------------
    # 4. GENERATE MODEL HEADER
    # --------------------------------------------------------

    print(
        "\n========== 4. GENERATE MODEL_DATA.H =========="
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    model_header = (
        output_dir
        / "model_data.h"
    )

    model_bytes = generate_model_header(
        model_path,
        model_header
    )

    print("[OK]", model_header)
    print("Model bytes:", model_bytes)

    # --------------------------------------------------------
    # 5. GENERATE TEST VECTORS
    # --------------------------------------------------------

    print(
        "\n========== 5. GENERATE TEST_VECTORS.H =========="
    )

    vectors = []
    labels = []
    checksums = []
    raw_outputs = []
    probabilities = []
    predictions = []

    for index in indices:

        q_window = quantize_window(
            X[index],
            mean,
            std,
            input_scale,
            input_zero_point
        )

        raw, probability, prediction = (
            run_tflite_inference(
                interpreter,
                input_detail,
                output_detail,
                q_window
            )
        )

        flat_vector = q_window.reshape(-1).copy()

        checksum = calculate_checksum(
            flat_vector
        )

        vectors.append(flat_vector)
        labels.append(int(y[index]))
        checksums.append(checksum)
        raw_outputs.append(raw)
        probabilities.append(probability)
        predictions.append(prediction)

        print(
            f"Window {index:4d} | "
            f"GT={int(y[index])} | "
            f"Checksum={checksum:10d} | "
            f"Raw={raw:4d} | "
            f"P(INCORRECT)={probability:.6f} | "
            f"Prediction={prediction}"
        )

    test_header = (
        output_dir
        / "test_vectors.h"
    )

    generate_test_header(
        test_header,
        indices,
        labels,
        vectors,
        checksums,
        raw_outputs,
        probabilities,
        predictions,
        input_scale,
        input_zero_point,
        output_scale,
        output_zero_point
    )

    print("[OK]", test_header)

    # --------------------------------------------------------
    # 6. SAVE METADATA
    # --------------------------------------------------------

    metadata = {

        "model": str(model_path),

        "model_bytes": model_bytes,

        "interpreter": "TensorFlow Lite BUILTIN_REF",

        "tensorflow_version": tf.__version__,

        "input_shape": list(input_shape),

        "output_shape": list(output_shape),

        "input_scale": float(input_scale),

        "input_zero_point": int(input_zero_point),

        "output_scale": float(output_scale),

        "output_zero_point": int(output_zero_point),

        "feature_order": list(FEATURES),

        "window_size": WINDOW_SIZE,

        "feature_count": N_FEATURES,

        "window_indices": indices,

        "labels": labels,

        "input_checksums": checksums,

        "expected_raw_outputs": raw_outputs,

        "expected_probabilities": probabilities,

        "expected_predictions": predictions,

        "threshold": THRESHOLD,

        "scaler_mean": mean.tolist(),

        "scaler_std": std.tolist()
    }

    metadata_path = (
        output_dir
        / "cnn_lstm_test_vectors_metadata.json"
    )

    with open(
        metadata_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            metadata,
            f,
            indent=4
        )

    # --------------------------------------------------------
    # 7. SUMMARY
    # --------------------------------------------------------

    print(
        "\n========== GENERATION COMPLETED =========="
    )

    print("Model header:")
    print(model_header)

    print("\nTest vector header:")
    print(test_header)

    print("\nMetadata:")
    print(metadata_path)

    print("\nInterpreter:")
    print("TensorFlow Lite BUILTIN_REF")

    print("\nSelanjutnya:")
    print("1. Salin model_data.h dan test_vectors.h ke sketch Arduino.")
    print("2. Upload sketch test_cnn_lstm_tflm.ino.")
    print("3. Bandingkan checksum dan output ESP32 dengan metadata.")


if __name__ == "__main__":
    main()
