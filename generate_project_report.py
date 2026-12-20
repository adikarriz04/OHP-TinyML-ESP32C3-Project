
from pathlib import Path
from datetime import datetime
import argparse
import ast
import csv
import json
import re
import statistics
import sys


# ============================================================
# 1. KONFIGURASI
# ============================================================

EXCLUDED_DIRS = {
    ".git", ".venv", "venv", "__pycache__", ".pytest_cache",
    ".mypy_cache", ".idea", ".vscode", "node_modules",
    "build", "dist", "cmake-build-debug", "cmake-build-release"
}

EXCLUDED_EXTENSIONS = {
    ".pyc", ".pyo", ".o", ".a", ".so", ".dll", ".exe",
    ".bin", ".elf", ".map", ".hex", ".jpg", ".jpeg",
    ".png", ".gif", ".webp", ".mp4", ".avi", ".zip",
    ".rar", ".7z"
}

TEXT_EXTENSIONS = {
    ".py", ".ino", ".h", ".hpp", ".c", ".cpp",
    ".md", ".txt", ".json", ".yaml", ".yml",
    ".ini", ".toml", ".csv"
}

MAX_TEXT_FILE_SIZE = 2 * 1024 * 1024
MAX_FILES_TO_REPORT = 1000

# ============================================================
# 2. INFORMASI PENELITIAN YANG SUDAH DIKETAHUI
# ============================================================

PROJECT_INFO = {
    "title": "Pengembangan Sistem Klasifikasi Gerakan Overhead Press "
             "Berbasis TinyML pada ESP32-C3",

    "objective": [
        "Mengembangkan sistem klasifikasi gerakan Overhead Press (OHP) "
        "menjadi CORRECT dan INCORRECT menggunakan data sensor MPU6050.",

        "Mengembangkan dan membandingkan model 1D-CNN dan CNN-LSTM.",

        "Mengevaluasi generalisasi model menggunakan Leave-One-Participant-Out "
        "(LOPO).",

        "Mengonversi model menjadi TensorFlow Lite INT8 dan menjalankannya "
        "pada ESP32-C3 menggunakan TensorFlow Lite Micro.",

        "Mengevaluasi performa klasifikasi dan kinerja sistem embedded."
    ],

    "scope": [
        "Klasifikasi biner: CORRECT = 0 dan INCORRECT = 1.",
        "INCORRECT merupakan kelas gabungan beberapa kesalahan teknik.",
        "Penelitian berfokus pada embedded systems dan TinyML, bukan diagnosis medis.",
        "Fitur masukan terdiri dari enam kanal akselerometer dan giroskop.",
        "Data suhu tidak digunakan sebagai masukan model."
    ],

    "hardware": {
        "Microcontroller": "ESP32-C3 SuperMini",
        "Sensor": "MPU6050",
        "I2C SDA": "GPIO 1",
        "I2C SCL": "GPIO 0",
        "I2C Address": "0x68",
        "Sampling Rate": "50 Hz",
        "Accelerometer Range": "+/- 2g",
        "Gyroscope Range": "+/- 500 dps",
        "OLED": "SSD1306, alamat 0x3C (ukuran perlu dikonfirmasi)",
        "MicroSD CS": "GPIO 7",
        "Arduino IDE": "ESP32 board package 3.3.12"
    },

    "recording": {
        "Participants": 5,
        "Participant IDs": "P01-P05",
        "Recordings per class per participant": 10,
        "Initial recordings": 100,
        "Repetitions per set": 12,
        "Load": "7.5 kg",
        "Correct protocol": "OHP duduk dengan posisi punggung didukung",
        "Incorrect protocol": "Variasi kesalahan teknik, termasuk ROM dan tempo"
    },

    "preprocessing": {
        "Features": [
            "Accel_X_g",
            "Accel_Y_g",
            "Accel_Z_g",
            "Gyro_X_dps",
            "Gyro_Y_dps",
            "Gyro_Z_dps"
        ],
        "Sampling Rate": "50 Hz",
        "Window Size": 100,
        "Window Duration": "2 seconds",
        "Stride": 50,
        "Stride Duration": "1 second",
        "Input Shape": "(100, 6)",
        "Normalization": "Z-score",
        "Split Strategy": "Recording-level split; windows from one recording "
                          "must remain in the same partition"
    },

    "dataset": {
        "Initial Recordings": 100,
        "Excluded Recordings": [
            "Person02/CORRECT/REC0122",
            "Person02/INCORRECT/REC0036"
        ],
        "Saturation Windows Removed": 43,
        "Timestamp Windows Removed": 0,
        "CORRECT Windows": 1205,
        "INCORRECT Windows": 804,
        "Total Windows": 2009
    },

    "evaluation": {
        "Main Strategy": "Leave-One-Participant-Out (LOPO)",
        "Number of Folds": 5,
        "Seed": 42,
        "Validation": "Validation recordings are selected from training participants",
        "Test": "One held-out participant per fold",
        "Important Note": "Jangan mencampur window dari rekaman yang sama "
                          "ke train dan test."
    }
}


# ============================================================
# 3. HASIL EVALUASI YANG SUDAH TERSEDIA
# ============================================================

MODEL_RESULTS = {
    "1D-CNN": {
        "participants": {
            "P01": [1.00, 1.00, 1.00, 1.00, 1.00, 1.00],
            "P02": [0.60, 1.00, 0.20, 0.3333, 0.60, 0.38],
            "P03": [0.70, 0.6250, 1.00, 0.7692, 0.70, 0.95],
            "P04": [1.00, 1.00, 1.00, 1.00, 1.00, 1.00],
            "P05": [0.80, 0.7143, 1.00, 0.8333, 0.80, 0.99]
        },
        "pooled_confusion": {
            "TN": 40, "FP": 10, "FN": 8, "TP": 42
        },
        "mean_metrics": {
            "Accuracy": 0.82,
            "Precision INCORRECT": 0.8679,
            "Recall INCORRECT": 0.84,
            "F1 INCORRECT": 0.7872,
            "Macro-F1": 0.7972,
            "Balanced Accuracy": 0.82,
            "ROC-AUC": 0.864
        }
    },

    "CNN-LSTM": {
        "participants": {
            "P01": [1.00, 1.00, 1.00, 1.00, 1.00, 1.00],
            "P02": [0.25, 0.1429, 0.10, 0.1176, 0.25, 0.16],
            "P03": [0.85, 0.8182, 0.90, 0.8571, 0.85, 0.95],
            "P04": [0.90, 0.8333, 1.00, 0.9091, 0.90, 1.00],
            "P05": [0.95, 0.9091, 1.00, 0.9524, 0.95, 1.00]
        },
        "pooled_confusion": {
            "TN": 39, "FP": 11, "FN": 10, "TP": 40
        },
        "mean_metrics": {
            "Accuracy": 0.79,
            "Precision INCORRECT": 0.7407,
            "Recall INCORRECT": 0.80,
            "F1 INCORRECT": 0.7672,
            "Macro-F1": 0.7863,
            "Balanced Accuracy": 0.79,
            "ROC-AUC": 0.822
        }
    }
}


# ============================================================
# 4. HASIL MODEL FINAL
# ============================================================

FINAL_MODEL_INFO = {
    "1D-CNN": {
        "file": "outputs/final_1dcnn/final_1dcnn_int8.tflite",
        "size": "50.53 KB",
        "input": "[1, 100, 6]",
        "input_scale": 0.0864262581,
        "input_zero_point": 13,
        "output_scale": 0.00390625,
        "output_zero_point": -128,
        "validation": "Python validation: 2,009 windows, reported "
                      "mean/max probability error 0.0."
    },

    "CNN-LSTM": {
        "keras_file": "outputs/final_cnn_lstm/final_cnn_lstm.keras",
        "tflite_file": "outputs/final_cnn_lstm/final_cnn_lstm_int8.tflite",
        "scaler_file": "outputs/final_cnn_lstm/scaler.json",
        "size": "44.81 KB",
        "input": "[1, 100, 6]",
        "input_scale": 0.0864262581,
        "input_zero_point": 13,
        "output_scale": 0.00390625,
        "output_zero_point": -128,
        "nodes": 20,
        "unique_operators": 9,
        "operators": [
            "ADD", "CONV_2D", "FULLY_CONNECTED", "LOGISTIC",
            "MAX_POOL_2D", "MUL", "RESHAPE", "STRIDED_SLICE",
            "UNIDIRECTIONAL_SEQUENCE_LSTM"
        ],
        "desktop_validation": {
            "windows": 2009,
            "classification_mismatch": 0,
            "mean_absolute_probability_error": 0.00281796,
            "max_absolute_probability_error": 0.2450285
        },
        "esp32_test": {
            "test_vectors": 7,
            "parity": "7/7 exact raw INT8 output parity",
            "tensor_arena_used": "10,604 bytes",
            "tensor_arena_capacity": "98,304 bytes",
            "mean_inference_time": "111.67 ms"
        }
    }
}


# ============================================================
# 5. STATUS PROYEK
# ============================================================

COMPLETED = [
    "Penetapan tujuan dan batasan penelitian.",
    "Penetapan kelas CORRECT dan INCORRECT.",
    "Penetapan enam fitur sensor.",
    "Pengumpulan 100 rekaman dari lima partisipan.",
    "Quality control dan pemeriksaan saturasi.",
    "Pembentukan 2.009 window.",
    "Implementasi preprocessing dan Z-score scaling.",
    "Pemisahan data berdasarkan rekaman.",
    "Implementasi evaluasi LOPO.",
    "Pengembangan model 1D-CNN.",
    "Pengembangan model CNN-LSTM.",
    "Evaluasi kedua model menggunakan LOPO.",
    "Konversi kedua model ke TFLite INT8.",
    "Validasi desktop CNN-LSTM INT8 terhadap Keras.",
    "Registrasi sembilan operator CNN-LSTM pada TFLite Micro.",
    "Pengujian CNN-LSTM INT8 pada ESP32-C3.",
    "Pengujian parity tujuh test vector pada ESP32-C3.",
    "Pengujian awal firmware dengan MPU6050.",
    "Pengujian awal penyimpanan log ke MicroSD."
]

PENDING = [
    "Audit implementasi sliding window pada firmware.",
    "Audit indeks sampel dan konsistensi panjang window.",
    "Investigasi sensor read error pada firmware terintegrasi.",
    "Pengujian live yang mencakup kedua kelas secara seimbang.",
    "Perbaikan pencatatan ground truth saat transisi gerakan.",
    "Penambahan event marker dan timestamp transisi.",
    "Parity test ESP32 dengan lebih banyak test vector.",
    "Pengukuran mean dan P95 inference time pada firmware final.",
    "Pengukuran transition detection latency.",
    "Pengukuran minimum free heap saat seluruh fitur aktif.",
    "Pengukuran ukuran firmware final.",
    "Pengukuran sensor read error rate dan dropped sample rate.",
    "Pengujian kestabilan sistem dalam sesi panjang.",
    "Finalisasi pemilihan model berdasarkan kriteria evaluasi.",
    "Finalisasi analisis kesalahan P02.",
    "Penyelesaian dokumentasi dan penulisan bab hasil."
]


# ============================================================
# 6. UTILITAS
# ============================================================

def md_escape(value):
    return str(value).replace("|", "\\|").replace("\n", " ")


def format_size(size):
    if size < 1024:
        return f"{size} B"
    if size < 1024 ** 2:
        return f"{size / 1024:.2f} KB"
    return f"{size / (1024 ** 2):.2f} MB"


def redact_secrets(text):
    """Samarkan token/password/key pada konten yang ditampilkan."""
    patterns = [
        r'(?i)(BLYNK_AUTH_TOKEN\s*[:=]\s*)["\']?[^"\',\s]+',
        r'(?i)(WIFI_PASSWORD\s*[:=]\s*)["\']?[^"\',\s]+',
        r'(?i)(PASSWORD\s*[:=]\s*)["\']?[^"\',\s]+',
        r'(?i)(AUTH_TOKEN\s*[:=]\s*)["\']?[^"\',\s]+',
        r'(?i)(API_KEY\s*[:=]\s*)["\']?[^"\',\s]+',
        r'(?i)(SECRET\s*[:=]\s*)["\']?[^"\',\s]+',
    ]

    result = text
    for pattern in patterns:
        result = re.sub(pattern, r'\1[REDACTED]', result)

    return result


def write_section(lines, title):
    lines.extend(["", f"## {title}", ""])


def write_subsection(lines, title):
    lines.extend(["", f"### {title}", ""])


def table(lines, headers, rows):
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")

    for row in rows:
        lines.append("| " + " | ".join(md_escape(x) for x in row) + " |")

    lines.append("")


def read_text(path):
    try:
        if path.stat().st_size > MAX_TEXT_FILE_SIZE:
            return None
        return path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return None


def is_excluded(path, root):
    try:
        relative = path.relative_to(root)
    except ValueError:
        return True

    if any(part in EXCLUDED_DIRS for part in relative.parts):
        return True

    if path.suffix.lower() in EXCLUDED_EXTENSIONS:
        return True

    return False


# ============================================================
# 7. PEMINDAIAN FOLDER
# ============================================================

def scan_project(root):
    files = []

    for path in root.rglob("*"):
        if not path.is_file():
            continue

        if is_excluded(path, root):
            continue

        files.append(path)

        if len(files) >= MAX_FILES_TO_REPORT:
            break

    return sorted(files)


def file_inventory(files, root):
    rows = []

    for path in files:
        relative = path.relative_to(root).as_posix()

        try:
            size = format_size(path.stat().st_size)
        except Exception:
            size = "Unknown"

        rows.append([relative, path.suffix or "(tanpa ekstensi)", size])

    return rows


# ============================================================
# 8. ANALISIS CSV
# ============================================================

def analyze_csv(path):
    result = {
        "rows": 0,
        "columns": [],
        "numeric": {},
        "sample": []
    }

    try:
        with path.open("r", encoding="utf-8-sig", errors="replace",
                       newline="") as f:

            reader = csv.DictReader(f)
            result["columns"] = reader.fieldnames or []

            numeric_values = {}
            for row in reader:
                result["rows"] += 1

                if len(result["sample"]) < 3:
                    result["sample"].append(row)

                for key, value in row.items():
                    if value is None:
                        continue

                    try:
                        number = float(value)
                        if number == number:
                            numeric_values.setdefault(key, []).append(number)
                    except (ValueError, TypeError):
                        pass

            for key, values in numeric_values.items():
                if not values:
                    continue

                result["numeric"][key] = {
                    "count": len(values),
                    "min": min(values),
                    "max": max(values),
                    "mean": statistics.fmean(values)
                }

    except Exception as e:
        result["error"] = str(e)

    return result


def summarize_csv(path, root, lines):
    info = analyze_csv(path)
    relative = path.relative_to(root).as_posix()

    write_subsection(lines, f"CSV: `{relative}`")

    if "error" in info:
        lines.append(f"- Gagal membaca CSV: `{info['error']}`")
        return

    lines.append(f"- Jumlah baris data: **{info['rows']}**")
    lines.append(f"- Jumlah kolom: **{len(info['columns'])}**")
    lines.append("- Kolom: " + ", ".join(
        f"`{x}`" for x in info["columns"]
    ))

    if info["numeric"]:
        lines.append("")
        lines.append("Ringkasan kolom numerik:")
        table(
            lines,
            ["Kolom", "Jumlah nilai", "Minimum", "Maksimum", "Rata-rata"],
            [
                [
                    key,
                    value["count"],
                    f"{value['min']:.5f}",
                    f"{value['max']:.5f}",
                    f"{value['mean']:.5f}"
                ]
                for key, value in info["numeric"].items()
            ]
        )

    # Tidak menampilkan seluruh data sensor agar laporan tetap ringkas.


# ============================================================
# 9. ANALISIS JSON
# ============================================================

def flatten_json(data, prefix=""):
    output = []

    if isinstance(data, dict):
        for key, value in data.items():
            new_prefix = f"{prefix}.{key}" if prefix else str(key)
            output.extend(flatten_json(value, new_prefix))

    elif isinstance(data, list):
        output.append((prefix, f"Array dengan {len(data)} elemen"))

    else:
        if isinstance(data, (str, int, float, bool)) or data is None:
            value = str(data)
            value = redact_secrets(value)
            if len(value) > 180:
                value = value[:180] + "..."
            output.append((prefix, value))

    return output


def summarize_json(path, root, lines):
    relative = path.relative_to(root).as_posix()
    write_subsection(lines, f"JSON: `{relative}`")

    raw = read_text(path)
    if raw is None:
        lines.append("- File terlalu besar atau tidak dapat dibaca.")
        return

    try:
        data = json.loads(raw)
    except Exception as e:
        lines.append(f"- JSON tidak valid: `{e}`")
        return

    entries = flatten_json(data)

    if entries:
        table(lines, ["Key", "Value"], entries[:100])

        if len(entries) > 100:
            lines.append(
                f"- Hanya 100 dari {len(entries)} item yang ditampilkan."
            )


# ============================================================
# 10. ANALISIS SOURCE CODE PYTHON
# ============================================================

def summarize_python(path, root, lines):
    relative = path.relative_to(root).as_posix()
    write_subsection(lines, f"Python source: `{relative}`")

    raw = read_text(path)
    if raw is None:
        lines.append("- File terlalu besar atau tidak dapat dibaca.")
        return

    try:
        tree = ast.parse(raw)
    except Exception as e:
        lines.append(f"- Gagal melakukan parsing AST: `{e}`")
        return

    imports = set()
    functions = []
    classes = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name)

        elif isinstance(node, ast.ImportFrom):
            imports.add(node.module or "")

        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions.append(node.name)

        elif isinstance(node, ast.ClassDef):
            classes.append(node.name)

    lines.append("- Imports: " + (
        ", ".join(f"`{x}`" for x in sorted(imports)) or "Tidak ditemukan"
    ))

    lines.append("- Functions: " + (
        ", ".join(f"`{x}`" for x in sorted(set(functions))) or "Tidak ditemukan"
    ))

    lines.append("- Classes: " + (
        ", ".join(f"`{x}`" for x in sorted(set(classes))) or "Tidak ditemukan"
    ))


# ============================================================
# 11. ANALISIS ARDUINO / C++
# ============================================================

def summarize_firmware(path, root, lines):
    relative = path.relative_to(root).as_posix()
    write_subsection(lines, f"Firmware/source: `{relative}`")

    raw = read_text(path)
    if raw is None:
        lines.append("- File terlalu besar atau tidak dapat dibaca.")
        return

    safe = redact_secrets(raw)

    includes = sorted(set(re.findall(
        r'^\s*#include\s*[<"]([^>"]+)[>"]',
        safe,
        re.MULTILINE
    )))

    defines = re.findall(
        r'^\s*#define\s+([A-Za-z_][A-Za-z0-9_]*)\s+(.+)$',
        safe,
        re.MULTILINE
    )

    pin_lines = []
    for line in safe.splitlines():
        if re.search(r'\b(GPIO|SDA|SCL|CS|MOSI|MISO|SCK|INT)\b', line,
                     re.IGNORECASE):
            if re.search(r'\b(pin|gpio|sda|scl|cs|mosi|miso|sck|int)\b',
                         line, re.IGNORECASE):
                pin_lines.append(line.strip())

    lines.append("- Include/library:")
    if includes:
        lines.extend([f"  - `{x}`" for x in includes[:50]])
    else:
        lines.append("  - Tidak ditemukan")

    if defines:
        lines.append("")
        lines.append("- Macro/configuration:")
        for key, value in defines[:60]:
            lines.append(f"  - `{key}` = `{value.strip()[:150]}`")

    if pin_lines:
        lines.append("")
        lines.append("- Baris yang kemungkinan berkaitan dengan pin:")
        for item in pin_lines[:30]:
            lines.append(f"  - `{item[:180]}`")


# ============================================================
# 12. ANALISIS DOKUMENTASI TEKS
# ============================================================

def summarize_document(path, root, lines):
    relative = path.relative_to(root).as_posix()
    write_subsection(lines, f"Dokumen: `{relative}`")

    raw = read_text(path)
    if raw is None:
        lines.append("- File terlalu besar atau tidak dapat dibaca.")
        return

    safe = redact_secrets(raw)
    excerpt = safe[:5000]

    lines.append("```text")
    lines.append(excerpt)
    lines.append("```")

    if len(safe) > 5000:
        lines.append("- Isi dipotong pada 5.000 karakter pertama.")


# ============================================================
# 13. MEMBUAT LAPORAN MARKDOWN
# ============================================================

def generate_report(root, output):
    files = scan_project(root)
    lines = []

    lines.append("# Laporan Progres Skripsi OHP TinyML")
    lines.append("")
    lines.append(f"- Tanggal pembuatan: **{datetime.now():%d-%m-%Y %H:%M:%S}**")
    lines.append(f"- Folder proyek: `{root}`")
    lines.append("- Dokumen dibuat otomatis menggunakan `generate_project_report.py`.")
    lines.append("")
    lines.append("> Catatan: Informasi penelitian yang sudah diketahui digabungkan "
                 "dengan hasil pemindaian file proyek. Data dari folder merupakan "
                 "indikasi isi artefak, bukan bukti bahwa seluruh eksperimen "
                 "telah berhasil atau tervalidasi.")

    # --------------------------------------------------------
    # Tujuan
    # --------------------------------------------------------

    write_section(lines, "1. Tujuan Utama Penelitian")

    lines.extend(f"- {item}" for item in PROJECT_INFO["objective"])

    write_subsection(lines, "Batasan Penelitian")
    lines.extend(f"- {item}" for item in PROJECT_INFO["scope"])

    # --------------------------------------------------------
    # Hardware
    # --------------------------------------------------------

    write_section(lines, "2. Perangkat Keras dan Konfigurasi")

    table(
        lines,
        ["Parameter", "Konfigurasi"],
        list(PROJECT_INFO["hardware"].items())
    )

    # --------------------------------------------------------
    # Data acquisition
    # --------------------------------------------------------

    write_section(lines, "3. Pipeline Pengambilan Data")

    write_subsection(lines, "Protokol Perekaman")
    table(
        lines,
        ["Parameter", "Nilai"],
        list(PROJECT_INFO["recording"].items())
    )

    write_subsection(lines, "Fitur Sensor")
    lines.extend(
        f"- `{feature}`"
        for feature in PROJECT_INFO["preprocessing"]["Features"]
    )

    # --------------------------------------------------------
    # Preprocessing
    # --------------------------------------------------------

    write_section(lines, "4. Preprocessing dan Pembentukan Dataset")

    table(
        lines,
        ["Parameter", "Nilai"],
        [
            ["Sampling rate", "50 Hz"],
            ["Window size", "100 sampel"],
            ["Durasi window", "2 detik"],
            ["Stride", "50 sampel"],
            ["Interval update nominal", "1 detik"],
            ["Input shape", "(100, 6)"],
            ["Normalisasi", "Z-score"],
            ["Split", "Recording-level"]
        ]
    )

    write_subsection(lines, "Hasil Quality Control")
    table(
        lines,
        ["Keterangan", "Jumlah"],
        [
            ["Rekaman awal", 100],
            ["Rekaman dikeluarkan", 2],
            ["Window saturasi dikeluarkan", 43],
            ["Window dikeluarkan karena timestamp", 0],
            ["Window CORRECT", 1205],
            ["Window INCORRECT", 804],
            ["Total window", 2009]
        ]
    )

    lines.append(
        "Rekaman yang dikeluarkan: `Person02/CORRECT/REC0122` dan "
        "`Person02/INCORRECT/REC0036`."
    )

    # --------------------------------------------------------
    # LOPO
    # --------------------------------------------------------

    write_section(lines, "5. Pembagian Dataset dan Evaluasi")

    lines.append(
        "Evaluasi utama menggunakan Leave-One-Participant-Out (LOPO) "
        "dengan lima fold. Satu partisipan menjadi data uji pada setiap fold, "
        "sedangkan empat partisipan lainnya menjadi data pengembangan."
    )

    lines.append(
        "Scaler untuk setiap fold harus dihitung hanya menggunakan data "
        "pelatihan fold tersebut. Window dari rekaman yang sama tidak boleh "
        "tersebar ke partisi berbeda."
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    write_section(lines, "6. Arsitektur Model")

    write_subsection(lines, "1D-CNN")
    lines.extend([
        "1. Conv1D 32 filter, kernel 5.",
        "2. Batch Normalization dan MaxPooling.",
        "3. Conv1D 64 filter, kernel 5.",
        "4. Batch Normalization dan MaxPooling.",
        "5. Conv1D 96 filter, kernel 3.",
        "6. Global Average Pooling.",
        "7. Dense 64 ReLU.",
        "8. Dropout 0,3.",
        "9. Dense 1 sigmoid."
    ])

    write_subsection(lines, "CNN-LSTM")
    lines.extend([
        "1. Conv1D 32 filter, kernel 5.",
        "2. Batch Normalization dan MaxPooling.",
        "3. Conv1D 64 filter, kernel 3.",
        "4. Batch Normalization dan MaxPooling.",
        "5. LSTM 48 unit.",
        "6. Dense 64 ReLU.",
        "7. Dropout 0,3.",
        "8. Dense 1 sigmoid."
    ])

    lines.append("")
    lines.append(
        "Konfigurasi pelatihan yang tercatat: Adam, learning rate 0,001, "
        "binary cross-entropy, batch size 32, dan seed 42."
    )

    # --------------------------------------------------------
    # Results
    # --------------------------------------------------------

    write_section(lines, "7. Hasil Evaluasi LOPO")

    metric_names = [
        "Accuracy", "Precision INCORRECT", "Recall INCORRECT",
        "F1 INCORRECT", "Balanced Accuracy", "ROC-AUC"
    ]

    for model_name, result in MODEL_RESULTS.items():
        write_subsection(lines, model_name)

        table(
            lines,
            ["Partisipan"] + metric_names,
            [
                [participant] + [
                    f"{x:.4f}" for x in values
                ]
                for participant, values in result["participants"].items()
            ]
        )

        write_subsection(lines, f"{model_name} — Rata-rata antarpartisipan")

        table(
            lines,
            ["Metrik", "Nilai"],
            [
                [key, f"{value:.4f}"]
                for key, value in result["mean_metrics"].items()
            ]
        )

        cm = result["pooled_confusion"]
        write_subsection(lines, f"{model_name} — Pooled confusion matrix")

        table(
            lines,
            ["Aktual", "Prediksi CORRECT", "Prediksi INCORRECT"],
            [
                ["CORRECT", cm["TN"], cm["FP"]],
                ["INCORRECT", cm["FN"], cm["TP"]]
            ]
        )

    lines.append(
        "**Catatan interpretasi:** hasil di atas merupakan hasil tingkat "
        "rekaman dan rata-rata antarpartisipan sebagaimana rekap eksperimen. "
        "Jangan mencampurkannya dengan metrik window-level."
    )

    write_subsection(lines, "Interpretasi")
    lines.extend([
        "- 1D-CNN memiliki akurasi gabungan tingkat rekaman 82%.",
        "- CNN-LSTM memiliki akurasi gabungan tingkat rekaman 79%.",
        "- P02 merupakan partisipan dengan kesulitan generalisasi paling "
          "menonjol pada kedua model.",
        "- Hasil ini belum membuktikan bahwa perbedaan kedua model signifikan "
          "secara statistik.",
        "- Dugaan bahwa sebagian gerakan INCORRECT P02 menyerupai CORRECT "
          "masih merupakan hipotesis yang perlu dianalisis lebih lanjut."
    ])

    # --------------------------------------------------------
    # Deployment
    # --------------------------------------------------------

    write_section(lines, "8. Konversi INT8 dan Deployment ESP32-C3")

    for model_name, info in FINAL_MODEL_INFO.items():
        write_subsection(lines, model_name)

        for key, value in info.items():
            if isinstance(value, dict):
                lines.append(f"- **{key}:**")
                for subkey, subvalue in value.items():
                    lines.append(f"  - {subkey}: `{subvalue}`")
            elif isinstance(value, list):
                lines.append(f"- **{key}:** " + ", ".join(
                    f"`{x}`" for x in value
                ))
            else:
                lines.append(f"- **{key}:** `{value}`")

    write_subsection(lines, "Alur Deployment")
    lines.extend([
        "1. Memuat model final dan scaler.",
        "2. Mengonversi model ke TFLite INT8.",
        "3. Memeriksa tensor dan parameter kuantisasi.",
        "4. Mengubah model menjadi array C/C++ pada header.",
        "5. Mengintegrasikan TFLite Micro pada Arduino IDE.",
        "6. Mendaftarkan operator model.",
        "7. Mengalokasikan tensor arena.",
        "8. Membaca data MPU6050.",
        "9. Membentuk window 100 × 6.",
        "10. Melakukan normalisasi dan kuantisasi input.",
        "11. Menjalankan inferensi dan membaca probabilitas INCORRECT.",
        "12. Mencatat hasil pengujian."
    ])

    # --------------------------------------------------------
    # Firmware tests
    # --------------------------------------------------------

    write_section(lines, "9. Pengujian Firmware yang Sudah Dilakukan")

    write_subsection(lines, "Pengujian CNN-LSTM terisolasi")
    lines.extend([
        "- `AllocateTensors()` berhasil.",
        "- Tensor arena terpakai 10.604 byte dari kapasitas 98.304 byte.",
        "- Tujuh test vector menghasilkan parity raw INT8 7/7.",
        "- Rata-rata inference time sekitar 111,67 ms.",
        "- Pengujian tujuh vector tidak dapat dianggap sebagai validasi "
          "seluruh dataset."
    ])

    write_subsection(lines, "Sesi T0001 — CORRECT")
    lines.extend([
        "- Terdapat 33 keluaran yang tercatat.",
        "- Seluruh keluaran memprediksi CORRECT.",
        "- Rata-rata inference time sekitar 131,45 ms.",
        "- Dropped sample dan dropped log event tercatat nol.",
        "- Sensor read error bertambah hingga 27.",
        "- Sesi ini hanya menguji satu kondisi, sehingga tidak dapat "
          "digunakan untuk menyimpulkan akurasi klasifikasi umum."
    ])

    write_subsection(lines, "Sesi T0002 — Transisi INCORRECT ke CORRECT")
    lines.extend([
        "- Model sempat menghasilkan prediksi INCORRECT dengan probabilitas "
          "tinggi pada sejumlah window.",
        "- Setelah perubahan gerakan, prediksi berubah menjadi CORRECT, "
          "dengan keluaran transisi yang belum sepenuhnya stabil.",
        "- Rata-rata inference time berada sekitar 130 ms.",
        "- Sensor read error bertambah hingga 21.",
        "- Ground truth pada log masih konstan INCORRECT walaupun gerakan "
          "dilaporkan sudah berubah menjadi CORRECT.",
        "- Karena itu, log T0002 belum dapat digunakan untuk menghitung "
          "akurasi setelah transisi."
    ])

    # --------------------------------------------------------
    # Completed / pending
    # --------------------------------------------------------

    write_section(lines, "10. Progress yang Sudah Tercapai")
    lines.extend(f"- [x] {item}" for item in COMPLETED)

    write_section(lines, "11. Pekerjaan yang Belum Selesai atau Belum Tervalidasi")
    lines.extend(f"- [ ] {item}" for item in PENDING)

    # --------------------------------------------------------
    # Priority
    # --------------------------------------------------------

    write_section(lines, "12. Prioritas Pekerjaan Berikutnya")

    table(
        lines,
        ["Prioritas", "Pekerjaan", "Tujuan"],
        [
            [
                1,
                "Audit sliding window dan indeks sampel",
                "Memastikan input firmware konsisten dengan window 100 dan stride 50."
            ],
            [
                2,
                "Investigasi sensor read error",
                "Memastikan kualitas akuisisi saat seluruh fitur aktif."
            ],
            [
                3,
                "Perbaiki ground truth dan event marker",
                "Membuat pengujian transisi dapat dievaluasi."
            ],
            [
                4,
                "Uji live CORRECT dan INCORRECT",
                "Menguji kedua kelas pada perangkat."
            ],
            [
                5,
                "Perluas parity test ESP32",
                "Memastikan kesesuaian output model pada lebih banyak input."
            ],
            [
                6,
                "Ukur inference time, P95, dan transition latency",
                "Membedakan waktu komputasi dan keterlambatan respons."
            ],
            [
                7,
                "Ukur RAM, heap, ukuran firmware, dan reliabilitas",
                "Melengkapi evaluasi kelayakan deployment."
            ],
            [
                8,
                "Finalisasi hasil dan penulisan skripsi",
                "Menyusun kesimpulan berdasarkan hasil tervalidasi."
            ]
        ]
    )

    # --------------------------------------------------------
    # System metrics
    # --------------------------------------------------------

    write_section(lines, "13. Metrik Evaluasi Sistem")

    table(
        lines,
        ["Kategori", "Metrik", "Keterangan"],
        [
            [
                "Klasifikasi",
                "Accuracy, Precision, Recall, F1",
                "Nyatakan kelas positif dan level agregasi."
            ],
            [
                "Penyimpanan",
                "Model size, firmware size",
                "Pisahkan ukuran model dan firmware."
            ],
            [
                "Memori",
                "Tensor arena, minimum free heap",
                "Laporkan tensor arena terpisah dari heap."
            ],
            [
                "Komputasi",
                "Mean inference time, P95",
                "Ukur pada firmware dengan konfigurasi yang dinyatakan."
            ],
            [
                "Respons",
                "Transition detection latency",
                "Ukur dari perubahan gerak aktual hingga keputusan berubah."
            ],
            [
                "Akuisisi",
                "Sensor read error rate, dropped sample rate",
                "Sertakan denominator."
            ],
            [
                "Logging",
                "Dropped log event",
                "Ukur keberhasilan penyimpanan hasil."
            ]
        ]
    )

    lines.append(
        "Inference time tidak sama dengan transition detection latency. "
        "Window 100 sampel pada 50 Hz memerlukan riwayat data 2 detik, "
        "sedangkan stride 50 berarti pembaruan nominal setiap 1 detik."
    )

    # --------------------------------------------------------
    # Folder inventory
    # --------------------------------------------------------

    write_section(lines, "14. Inventaris Folder Proyek")

    lines.append(f"- Total file yang ditemukan: **{len(files)}**")
    lines.append(
        "- Folder yang dikecualikan: `.venv`, `.git`, `build`, `dist`, "
        "`__pycache__`, dan direktori cache lainnya."
    )

    table(
        lines,
        ["Path", "Ekstensi", "Ukuran"],
        file_inventory(files, root)
    )

    # --------------------------------------------------------
    # Dynamic file summaries
    # --------------------------------------------------------

    write_section(lines, "15. Ringkasan Isi File Proyek")

    lines.append(
        "Bagian ini dibuat dari pemindaian file yang ditemukan di folder "
        "proyek. Konten CSV diringkas secara numerik; data mentah tidak "
        "disalin seluruhnya."
    )

    for path in files:
        suffix = path.suffix.lower()

        if suffix == ".csv":
            summarize_csv(path, root, lines)

        elif suffix == ".json":
            summarize_json(path, root, lines)

        elif suffix == ".py":
            summarize_python(path, root, lines)

        elif suffix in {".ino", ".h", ".hpp", ".c", ".cpp"}:
            summarize_firmware(path, root, lines)

        elif suffix in {".md", ".txt"}:
            summarize_document(path, root, lines)

    # --------------------------------------------------------
    # Final conclusion
    # --------------------------------------------------------

    write_section(lines, "16. Kesimpulan Status Penelitian")

    lines.extend([
        "Pipeline utama penelitian telah terbentuk mulai dari pengambilan "
        "data, preprocessing, pelatihan model, evaluasi LOPO, konversi INT8, "
        "hingga implementasi awal pada ESP32-C3.",
        "",
        "Model CNN-LSTM telah berhasil dijalankan pada ESP32-C3 dalam "
        "pengujian terisolasi dan firmware awal. Namun, pengujian tersebut "
        "belum cukup untuk menyatakan keseluruhan sistem telah tervalidasi.",
        "",
        "Fokus pekerjaan berikutnya adalah memastikan konsistensi sliding "
        "window firmware, menginvestigasi sensor read error, memperbaiki "
        "ground truth pengujian transisi, serta melengkapi pengukuran "
        "performa dan reliabilitas sistem."
    ])

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")

    print("\n==============================================")
    print("LAPORAN PROYEK BERHASIL DIBUAT")
    print("==============================================")
    print(f"Folder proyek : {root}")
    print(f"Jumlah file   : {len(files)}")
    print(f"Output        : {output}")
    print(f"Ukuran        : {format_size(output.stat().st_size)}")
    print("==============================================")


# ============================================================
# 14. MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Membuat laporan Markdown proyek OHP TinyML."
    )

    parser.add_argument(
        "--root",
        default=".",
        help="Folder utama proyek OHP TinyML. Default: folder aktif."
    )

    parser.add_argument(
        "--output",
        default="RINGKASAN_PROYEK_OHP_TINYML.md",
        help="Nama/path file Markdown output."
    )

    args = parser.parse_args()

    root = Path(args.root).expanduser().resolve()

    if not root.exists() or not root.is_dir():
        print(f"ERROR: Folder proyek tidak ditemukan: {root}")
        sys.exit(1)

    output = Path(args.output).expanduser()

    if not output.is_absolute():
        output = root / output

    output = output.resolve()

    if output == Path(__file__).resolve():
        print("ERROR: Output tidak boleh menimpa script Python.")
        sys.exit(1)

    generate_report(root, output)


if __name__ == "__main__":
    main()
