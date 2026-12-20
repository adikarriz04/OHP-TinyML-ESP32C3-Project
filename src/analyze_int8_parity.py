
from pathlib import Path
import pandas as pd
import numpy as np

MODEL_DIR = Path("outputs/final_1dcnn")

CSV_PATH = MODEL_DIR / "int8_parity_comparison.csv"

THRESHOLD = 0.5

df = pd.read_csv(CSV_PATH)

# Perbedaan kelas
df["Class_Mismatch"] = (
    df["Keras_Prediction"] != df["INT8_Prediction"]
)

# Jarak probabilitas Keras dari threshold
df["Keras_Threshold_Margin"] = abs(
    df["Keras_Probability"] - THRESHOLD
)

# Jarak probabilitas INT8 dari threshold
df["INT8_Threshold_Margin"] = abs(
    df["INT8_Probability"] - THRESHOLD
)

print("\n========== 1. SUMMARY ==========")

print(f"Total windows       : {len(df)}")
print(f"Class mismatches    : {df['Class_Mismatch'].sum()}")
print(
    f"Agreement           : "
    f"{(~df['Class_Mismatch']).mean() * 100:.2f}%"
)

print(
    f"Mean absolute error : "
    f"{df['Absolute_Error'].mean():.8f}"
)

print(
    f"Maximum error       : "
    f"{df['Absolute_Error'].max():.8f}"
)


print("\n========== 2. CLASS MISMATCHES ==========")

mismatch = df[df["Class_Mismatch"]].copy()

if mismatch.empty:
    print("Tidak ditemukan perbedaan kelas.")
else:
    print(
        mismatch[
            [
                "Actual_Label",
                "Keras_Probability",
                "INT8_Probability",
                "Keras_Prediction",
                "INT8_Prediction",
                "Absolute_Error",
                "Keras_Threshold_Margin"
            ]
        ].to_string(index=True)
    )


print("\n========== 3. TOP 10 MAXIMUM ERRORS ==========")

top_errors = df.nlargest(
    10, "Absolute_Error"
)

print(
    top_errors[
        [
            "Actual_Label",
            "Keras_Probability",
            "INT8_Probability",
            "Keras_Prediction",
            "INT8_Prediction",
            "Absolute_Error",
            "Keras_Threshold_Margin"
        ]
    ].to_string(index=True)
)


print("\n========== 4. ERROR ANALYSIS ==========")

print(
    "Windows dengan error > 0.01:",
    (df["Absolute_Error"] > 0.01).sum()
)

print(
    "Windows dengan error > 0.05:",
    (df["Absolute_Error"] > 0.05).sum()
)

print(
    "Windows dengan error > 0.10:",
    (df["Absolute_Error"] > 0.10).sum()
)

print("\n========== ANALYSIS COMPLETED ==========")
