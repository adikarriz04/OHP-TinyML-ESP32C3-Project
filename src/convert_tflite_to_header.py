
from pathlib import Path

# Lokasi utama proyek
ROOT = Path(__file__).resolve().parents[1]

# Model INT8 hasil quantization
MODEL_PATH = ROOT / "outputs" / "final_1dcnn" / "final_1dcnn_int8.tflite"

# Folder firmware Arduino
OUTPUT_DIR = ROOT / "firmware" / "ohp_tflm_test"
OUTPUT_PATH = OUTPUT_DIR / "model_data.h"

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model tidak ditemukan: {MODEL_PATH}")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

model_bytes = MODEL_PATH.read_bytes()

with OUTPUT_PATH.open("w", encoding="utf-8") as f:
    f.write("#pragma once\n")
    f.write("#include <stdint.h>\n\n")
    f.write("alignas(16) const unsigned char g_model[] = {\n")

    for i in range(0, len(model_bytes), 12):
        chunk = model_bytes[i:i + 12]
        line = ", ".join(f"0x{b:02X}" for b in chunk)
        f.write(f"  {line},\n")

    f.write("};\n\n")
    f.write(f"const unsigned int g_model_len = {len(model_bytes)};\n")

print("=== TFLite Model Header Generator ===")
print(f"Model     : {MODEL_PATH}")
print(f"Model size: {len(model_bytes):,} bytes")
print(f"Header    : {OUTPUT_PATH}")
print("Conversion completed.")
