
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from config import *
from preprocessing import load_dataset, make_windows


def main():

    parser = argparse.ArgumentParser(
        description="Convert final CNN-LSTM to full INT8 TFLite."
    )

    parser.add_argument(
        "--data",
        default=str(DATA_DIR)
    )

    parser.add_argument(
        "--model",
        default=str(
            OUTPUT_DIR / "final_cnn_lstm" / "final_cnn_lstm.keras"
        )
    )

    parser.add_argument(
        "--scaler",
        default=str(
            OUTPUT_DIR / "final_cnn_lstm" / "scaler.json"
        )
    )

    parser.add_argument(
        "--out",
        default=str(
            OUTPUT_DIR / "final_cnn_lstm"
        )
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED
    )

    args = parser.parse_args()

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    model_path = Path(args.model)
    scaler_path = Path(args.scaler)

    if not model_path.exists():
        raise FileNotFoundError(model_path)

    if not scaler_path.exists():
        raise FileNotFoundError(scaler_path)

    # ==================================================
    # 1. LOAD FINAL MODEL
    # ==================================================

    print("\n========== 1. LOADING CNN-LSTM MODEL ==========")

    model = tf.keras.models.load_model(
        model_path,
        compile=False
    )

    print("Model:", model_path)
    print("Input shape:", model.input_shape)
    print("Output shape:", model.output_shape)

    # ==================================================
    # 2. LOAD FINAL SCALER
    # ==================================================

    print("\n========== 2. LOADING FINAL SCALER ==========")

    with open(scaler_path, "r") as f:
        scaler = json.load(f)

    mean = np.asarray(scaler["mean"], dtype=np.float32)
    std = np.asarray(scaler["std"], dtype=np.float32)

    if scaler["features"] != FEATURES:
        raise ValueError(
            "Urutan fitur scaler tidak sesuai dengan config.py."
        )

    if not np.isfinite(mean).all():
        raise ValueError("Scaler mean tidak valid.")

    if not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError("Scaler std tidak valid.")

    print("Features:", scaler["features"])
    print("Mean:", mean)
    print("Std :", std)

    # ==================================================
    # 3. LOAD DATA FOR REPRESENTATIVE DATASET
    # ==================================================

    print("\n========== 3. PREPARING REPRESENTATIVE DATASET ==========")

    df, rec_df, excluded = load_dataset(
        data_dir=args.data,
        seed=args.seed,
        balance=True
    )

    X, y, meta, qc = make_windows(df)

    if X.shape[1:] != (WINDOW_SIZE, len(FEATURES)):
        raise ValueError(
            f"Unexpected input shape: {X.shape}"
        )

    # Gunakan scaler final dari training.
    X = (
        X - mean.reshape(1, 1, -1)
    ) / std.reshape(1, 1, -1)

    X = X.astype(np.float32)

    if not np.isfinite(X).all():
        raise ValueError(
            "Representative dataset mengandung NaN/Inf."
        )

    print("Recordings:", len(rec_df))
    print("Windows:", len(X))
    print("Representative input shape:", X.shape)

    # Gunakan seluruh window sebagai representative dataset.
    def representative_dataset():
        for i in range(len(X)):
            yield [X[i:i + 1]]

 
    # ==================================================
    # 4. FULL INTEGER QUANTIZATION
    # ==================================================

    print("\n========== 4. CONVERTING TO FULL INT8 ==========")

    # Tetapkan batch size menjadi 1 dan bentuk input statis.
    @tf.function(
        input_signature=[
            tf.TensorSpec(
                shape=[1, WINDOW_SIZE, len(FEATURES)],
                dtype=tf.float32,
                name="imu_window"
            )
        ]
    )
    def serving_function(input_data):

        output = model(input_data, training=False)

        return {
            "incorrect_probability": output
        }


    concrete_function = serving_function.get_concrete_function()

    # Konversi menggunakan concrete function.
    converter = tf.lite.TFLiteConverter.from_concrete_functions(
        [concrete_function],
        model
    )

    converter.optimizations = [
        tf.lite.Optimize.DEFAULT
    ]

    converter.representative_dataset = representative_dataset

    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS_INT8
    ]

    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    print("Input signature: [1, 100, 6]")
    print("Quantization: Full INT8")
    print("Starting conversion...")

    tflite_model = converter.convert()

    tflite_path = outdir / "final_cnn_lstm_int8.tflite"

    with open(tflite_path, "wb") as f:
        f.write(tflite_model)

    model_size = tflite_path.stat().st_size

    print("\nConversion successful.")
    print("TFLite model:", tflite_path)
    print("Model size:", f"{model_size / 1024:.2f} KB")


    # ==================================================
    # 5. INSPECT TFLITE MODEL
    # ==================================================

    print("\n========== 5. INSPECTING TFLITE MODEL ==========")

    interpreter = tf.lite.Interpreter(
        model_path=str(tflite_path)
    )

    interpreter.allocate_tensors()

    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]

    input_scale, input_zero_point = input_detail["quantization"]
    output_scale, output_zero_point = output_detail["quantization"]

    ops = interpreter._get_ops_details()

    op_names = sorted(
        set(op["op_name"] for op in ops)
    )

    print("\nINPUT")
    print("Shape:", input_detail["shape"])
    print("Type:", input_detail["dtype"])
    print("Scale:", input_scale)
    print("Zero point:", input_zero_point)

    print("\nOUTPUT")
    print("Shape:", output_detail["shape"])
    print("Type:", output_detail["dtype"])
    print("Scale:", output_scale)
    print("Zero point:", output_zero_point)

    print("\nOPERATORS")
    for op in op_names:
        print("-", op)

    print("Total operator nodes:", len(ops))
    print("Unique operators:", len(op_names))

    if input_detail["dtype"] != np.int8:
        raise RuntimeError("Input model bukan INT8.")

    if output_detail["dtype"] != np.int8:
        raise RuntimeError("Output model bukan INT8.")

    if input_scale <= 0 or output_scale <= 0:
        raise RuntimeError("Quantization scale tidak valid.")

    
    # ==================================================
    # 6. VALIDATE QUANTIZED MODEL
    # ==================================================

    print("\n========== 6. VALIDATING INT8 MODEL ==========")

    # --------------------------------------------------
    # A. KERAS PREDICTION
    # --------------------------------------------------

    keras_prob = model.predict(
        X,
        batch_size=128,
        verbose=0
    ).reshape(-1)

    # --------------------------------------------------
    # B. TFLITE INT8 PREDICTION
    # --------------------------------------------------

    tflite_prob = []
    tflite_output_raw = []

    for i in range(len(X)):

        input_float = X[i:i + 1]

        input_quantized = np.round(
            input_float / input_scale + input_zero_point
        )

        input_quantized = np.clip(
            input_quantized,
            -128,
            127
        ).astype(np.int8)

        # Reset LSTM internal state
        interpreter.reset_all_variables()

        interpreter.set_tensor(
            input_detail["index"],
            input_quantized
        )

        interpreter.invoke()

        output_quantized = interpreter.get_tensor(
            output_detail["index"]
        )

        output_raw = int(output_quantized.reshape(-1)[0])

        probability = (
            output_raw - output_zero_point
        ) * output_scale

        tflite_output_raw.append(output_raw)
        tflite_prob.append(float(probability))

    tflite_prob = np.asarray(tflite_prob, dtype=np.float32)
    tflite_output_raw = np.asarray(tflite_output_raw)

    # --------------------------------------------------
    # C. COMPARE PREDICTIONS
    # --------------------------------------------------

    keras_pred = (keras_prob >= 0.5).astype(np.int32)
    tflite_pred = (tflite_prob >= 0.5).astype(np.int32)

    abs_error = np.abs(keras_prob - tflite_prob)

    mismatch_mask = keras_pred != tflite_pred

    mismatch = int(np.sum(mismatch_mask))

    mean_abs_error = float(np.mean(abs_error))
    max_abs_error = float(np.max(abs_error))

    print("\n========== OVERALL VALIDATION ==========")

    print("Number of windows       :", len(X))
    print("Prediction mismatch     :", mismatch)
    print("Mismatch percentage    :", mismatch / len(X) * 100, "%")
    print("Mean absolute error     :", mean_abs_error)
    print("Maximum absolute error :", max_abs_error)

    print("\nError percentiles:")
    for percentile in [50, 75, 90, 95, 99, 100]:
        print(
            f"P{percentile}: "
            f"{np.percentile(abs_error, percentile):.6f}"
        )

    # --------------------------------------------------
    # D. PRINT TOP 20 LARGEST ERRORS
    # --------------------------------------------------

    print("\n========== TOP 20 LARGEST ERRORS ==========")

    top_indices = np.argsort(abs_error)[::-1][:20]

    print(
        f"{'Index':>6} | "
        f"{'Keras':>10} | "
        f"{'TFLite':>10} | "
        f"{'Abs Error':>10} | "
        f"{'Keras Cls':>9} | "
        f"{'TFLite Cls':>10} | "
        f"{'Mismatch':>8} | "
        f"{'Raw INT8':>8}"
    )

    print("-" * 105)

    for idx in top_indices:

        print(
            f"{idx:6d} | "
            f"{keras_prob[idx]:10.6f} | "
            f"{tflite_prob[idx]:10.6f} | "
            f"{abs_error[idx]:10.6f} | "
            f"{keras_pred[idx]:9d} | "
            f"{tflite_pred[idx]:10d} | "
            f"{str(mismatch_mask[idx]):>8} | "
            f"{tflite_output_raw[idx]:8d}"
        )

    # --------------------------------------------------
    # E. PRINT ALL CLASSIFICATION MISMATCHES
    # --------------------------------------------------

    print("\n========== CLASSIFICATION MISMATCH DETAILS ==========")

    mismatch_indices = np.where(mismatch_mask)[0]

    if len(mismatch_indices) == 0:

        print("No classification mismatch.")

    else:

        for idx in mismatch_indices:

            print(
                f"Index={idx} | "
                f"Keras={keras_prob[idx]:.6f} | "
                f"TFLite={tflite_prob[idx]:.6f} | "
                f"Error={abs_error[idx]:.6f} | "
                f"Keras class={keras_pred[idx]} | "
                f"TFLite class={tflite_pred[idx]}"
            )

    # --------------------------------------------------
    # F. CHECK OUTPUT RANGE
    # --------------------------------------------------

    print("\n========== OUTPUT RANGE CHECK ==========")

    print(
        "Keras probability range :",
        float(np.min(keras_prob)),
        "to",
        float(np.max(keras_prob))
    )

    print(
        "TFLite probability range:",
        float(np.min(tflite_prob)),
        "to",
        float(np.max(tflite_prob))
    )

    print(
        "TFLite raw INT8 range   :",
        int(np.min(tflite_output_raw)),
        "to",
        int(np.max(tflite_output_raw))
    )

    print("\n========== VALIDATION DIAGNOSTICS COMPLETED ==========")

    # ==================================================
    # 7. SAVE METADATA
    # ==================================================

    print("\n========== 7. SAVING METADATA ==========")

    metadata = {
        "model": "cnn_lstm",
        "quantization": "full_integer_int8",
        "model_file": tflite_path.name,
        "model_size_bytes": model_size,
        "model_size_kb": model_size / 1024,
        "input": {
            "shape": input_detail["shape"].tolist(),
            "dtype": str(input_detail["dtype"]),
            "scale": float(input_scale),
            "zero_point": int(input_zero_point)
        },
        "output": {
            "shape": output_detail["shape"].tolist(),
            "dtype": str(output_detail["dtype"]),
            "scale": float(output_scale),
            "zero_point": int(output_zero_point)
        },
        "operators": op_names,
        "total_operator_nodes": len(ops),
        "unique_operators": len(op_names),
        "representative_windows": len(X),
        "validation": {
            "windows": len(X),
            "prediction_mismatch": mismatch,
            "mean_absolute_error": mean_abs_error,
            "maximum_absolute_error": max_abs_error
        },
        "scaler_file": scaler_path.name,
        "features": FEATURES,
        "window_size": WINDOW_SIZE,
        "stride": STRIDE,
        "sampling_frequency_hz": FS_HZ
    }

    metadata_path = outdir / "tflite_metadata.json"

    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=4)

    print("Metadata:", metadata_path)

    # ==================================================
    # 8. COMPLETION
    # ==================================================

    print("\n========== CNN-LSTM INT8 CONVERSION COMPLETED ==========")

    print("TFLite :", tflite_path)
    print("Metadata:", metadata_path)

    print("\nIMPORTANT:")
    print("Conversion success does not guarantee TFLM compatibility.")
    print("Inspect operator support before ESP32 deployment.")


if __name__ == "__main__":
    main()
