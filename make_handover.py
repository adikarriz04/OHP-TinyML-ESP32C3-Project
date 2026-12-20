
from pathlib import Path
from datetime import datetime
from collections import Counter
import csv
import re
import json

# ============================================================
# OHP TINYML - PROJECT HANDOVER GENERATOR
# ============================================================

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "PROJECT_HANDOVER.md"

# Batas agar dokumen tidak terlalu besar
MAX_REPORT_LINES = 420
MAX_CODE_FILES = 14
MAX_CSV_FILES = 30
MAX_LOG_FILES = 8
MAX_FILE_BYTES = 500_000

# Folder yang tidak perlu dibaca
EXCLUDED_DIRS = {
    ".venv", "venv", "__pycache__", ".git",
    ".idea", ".vscode", "node_modules",
    "build", "dist", ".pytest_cache"
}

# File-file ini akan diprioritaskan jika ditemukan.
# Tambahkan nama file aktual di sini jika diperlukan.
IMPORTANT_FILES = [
    "preprocessing.py",
    "train.py",
    "train_final_1dcnn.py",
    "evaluate.py",
    "model.py",
    "config.py",
    "dataset.py",
    "main.ino",
]

CODE_EXTENSIONS = {
    ".py", ".ino", ".h", ".hpp", ".cpp", ".c"
}

CONFIG_EXTENSIONS = {
    ".json", ".yaml", ".yml", ".toml", ".ini"
}

LOG_EXTENSIONS = {".log", ".txt"}

MODEL_EXTENSIONS = {
    ".tflite", ".h5", ".keras", ".onnx"
}

CSV_EXTENSIONS = {".csv"}

# ============================================================
# SECRET REDACTION
# ============================================================

SECRET_PATTERNS = [
    (
        r'(?i)(BLYNK_AUTH_TOKEN\s*=\s*)["\'][^"\']*["\']',
        r'\1"***REDACTED***"'
    ),
    (
        r'(?i)(WIFI_PASSWORD\s*=\s*)["\'][^"\']*["\']',
        r'\1"***REDACTED***"'
    ),
    (
        r'(?i)(WIFI_PASS\s*=\s*)["\'][^"\']*["\']',
        r'\1"***REDACTED***"'
    ),
    (
        r'(?i)(AUTH_TOKEN\s*=\s*)["\'][^"\']*["\']',
        r'\1"***REDACTED***"'
    ),
    (
        r'(?i)(PASSWORD\s*=\s*)["\'][^"\']*["\']',
        r'\1"***REDACTED***"'
    ),
    (
        r'(?i)(API_KEY\s*=\s*)["\'][^"\']*["\']',
        r'\1"***REDACTED***"'
    ),
    (
        r'(?i)(ssid\s*=\s*)["\'][^"\']*["\']',
        r'\1"***REDACTED***"'
    ),
]

def redact(text):
    for pattern, replacement in SECRET_PATTERNS:
        text = re.sub(pattern, replacement, text)

    # Mask common #define credential declarations
    text = re.sub(
        r'(?im)(#define\s+\w*(?:TOKEN|PASSWORD|PASS|API_KEY)\w*\s+)'
        r'("[^"]*"|\'[^\']*\')',
        r'\1"***REDACTED***"',
        text
    )

    return text


# ============================================================
# FILE DISCOVERY
# ============================================================

def excluded(path):
    return any(part in EXCLUDED_DIRS for part in path.parts)


def discover():
    result = {
        "code": [],
        "config": [],
        "csv": [],
        "logs": [],
        "models": [],
    }

    for p in ROOT.rglob("*"):
        if not p.is_file() or excluded(p.relative_to(ROOT)):
            continue

        if p == OUTPUT or p.name == Path(__file__).name:
            continue

        ext = p.suffix.lower()

        if ext in CODE_EXTENSIONS:
            result["code"].append(p)
        elif ext in CONFIG_EXTENSIONS:
            result["config"].append(p)
        elif ext in CSV_EXTENSIONS:
            result["csv"].append(p)
        elif ext in LOG_EXTENSIONS:
            result["logs"].append(p)
        elif ext in MODEL_EXTENSIONS:
            result["models"].append(p)

    return result


def relative(path):
    return str(path.relative_to(ROOT)).replace("\\", "/")


# ============================================================
# FILE PRIORITY
# ============================================================

KEYWORDS = {
    "preprocess": [
        "preprocess", "dataset", "window", "split", "scaler"
    ],
    "training": [
        "train", "model", "cnn", "lstm"
    ],
    "evaluation": [
        "eval", "test", "metric", "confusion"
    ],
    "firmware": [
        ".ino", "firmware", "esp32", "inference"
    ],
}

def file_score(path):
    name = path.name.lower()
    score = 0

    for i, important in enumerate(IMPORTANT_FILES):
        if name == important.lower():
            score += 100 - i

    for group, words in KEYWORDS.items():
        if any(word in name for word in words):
            score += 20

    if path.suffix.lower() == ".ino":
        score += 30

    return score


def select_code_files(files):
    return sorted(
        files,
        key=lambda p: file_score(p),
        reverse=True
    )[:MAX_CODE_FILES]


# ============================================================
# PROJECT TREE
# ============================================================

def project_tree():
    lines = []

    for p in sorted(ROOT.rglob("*")):
        if excluded(p.relative_to(ROOT)):
            continue

        if p == OUTPUT:
            continue

        rel = p.relative_to(ROOT)

        # Hindari menampilkan seluruh isi folder besar
        if len(rel.parts) > 4:
            continue

        indent = "  " * (len(rel.parts) - 1)

        if p.is_dir():
            lines.append(f"{indent}- {p.name}/")
        elif p.is_file():
            lines.append(f"{indent}- {p.name}")

    return lines


# ============================================================
# TEXT FILE READER
# ============================================================

def read_text(path):
    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            return None

        content = path.read_text(
            encoding="utf-8",
            errors="replace"
        )

        return redact(content)

    except Exception:
        return None


# ============================================================
# EXTRACT IMPORTANT CODE SECTIONS
# ============================================================

CODE_PATTERNS = [
    r"^\s*(?:async\s+)?def\s+\w+",
    r"^\s*class\s+\w+",
    r"^\s*(?:const|constexpr|static)\s+.*(?:=|;)",
    r"^\s*#define\s+",
    r"^\s*(?:WINDOW|BATCH|EPOCH|LEARNING|SAMPLE|INPUT|OUTPUT|"
    r"NUM_|MAX_|MIN_|TENSOR|ACCEL|GYRO|LABEL|SEED)\w*\s*=",
    r"^\s*(?:model|optimizer|callbacks|history)\s*=",
]

def extract_code_sections(path, max_blocks=7, context=5):
    content = read_text(path)

    if content is None:
        return ["[File terlalu besar atau gagal dibaca.]"]

    lines = content.splitlines()
    matches = []

    for i, line in enumerate(lines):
        if any(re.search(p, line, re.IGNORECASE)
               for p in CODE_PATTERNS):
            matches.append(i)

    if not matches:
        return [
            "[Tidak ditemukan definisi fungsi/konfigurasi otomatis.]",
            "[Gunakan nama file dan struktur project untuk menelusuri.]"
        ]

    # Prioritaskan bagian dengan kata kunci penting
    important_words = [
        "window", "scaler", "normalize", "split",
        "train", "compile", "fit", "evaluate",
        "quant", "tflite", "tensor", "predict",
        "sensor", "sample", "inference", "mpu"
    ]

    ranked = []

    for i in matches:
        score = sum(
            word in lines[i].lower()
            for word in important_words
        )
        ranked.append((score, i))

    ranked.sort(reverse=True)

    selected = sorted(
        i for _, i in ranked[:max_blocks]
    )

    blocks = []

    for i in selected:
        start = max(0, i - context)
        end = min(len(lines), i + context + 12)

        block = "\n".join(
            f"{j+1}: {lines[j]}"
            for j in range(start, end)
        )

        blocks.append(block)

    return blocks


# ============================================================
# DATASET SUMMARY
# ============================================================

def summarize_csv(path):
    try:
        with path.open(
            "r",
            encoding="utf-8-sig",
            newline=""
        ) as f:
            reader = csv.DictReader(f)
            columns = reader.fieldnames or []

            count = 0
            label_counts = Counter()
            participant_counts = Counter()
            conditions = Counter()

            for row in reader:
                count += 1

                for key in [
                    "Label", "label", "Ground_Truth"
                ]:
                    if row.get(key):
                        label_counts[row[key]] += 1

                for key in [
                    "Participant_ID", "Participant"
                ]:
                    if row.get(key):
                        participant_counts[row[key]] += 1
                        break

                for key in [
                    "Test_Condition", "Exercise"
                ]:
                    if row.get(key):
                        conditions[row[key]] += 1
                        break

        return [
            f"**File:** `{relative(path)}`",
            f"- Rows: {count}",
            f"- Columns: {len(columns)}",
            f"- Column names: {', '.join(columns)}",
            f"- Label distribution: {dict(label_counts)}",
            f"- Participants: {dict(participant_counts)}",
            f"- Conditions: {dict(conditions)}",
        ]

    except Exception as e:
        return [
            f"**File:** `{relative(path)}`",
            f"- CSV read error: {e}"
        ]


# ============================================================
# MODEL SUMMARY
# ============================================================

def summarize_models(files):
    lines = []

    for p in sorted(files):
        size = p.stat().st_size

        lines.append(
            f"- `{relative(p)}` — "
            f"{size:,} bytes ({size/1024:.2f} KB)"
        )

    return lines or ["Tidak ditemukan file model."]


# ============================================================
# LOG SUMMARY
# ============================================================

def summarize_logs(files):
    result = []

    for p in sorted(files)[:MAX_LOG_FILES]:
        content = read_text(p)

        if content is None:
            continue

        lines = content.splitlines()

        result.extend([
            f"### {relative(p)}",
            "```text",
            *lines[-35:],
            "```",
            ""
        ])

    return result or ["Tidak ditemukan log yang dapat dibaca."]


# ============================================================
# BUILD REPORT
# ============================================================

def build_report():
    files = discover()
    report = []

    def add(title, content):
        report.append("")
        report.append(f"## {title}")
        report.extend(content)

    # 1. Overview
    report.extend([
        "# OHP TINYML PROJECT HANDOVER",
        "",
        f"- Generated: {datetime.now().isoformat(timespec='seconds')}",
        f"- Project: `{ROOT.name}`",
        "- Purpose: handover untuk melanjutkan eksperimen CNN-LSTM",
        "",
        "Dokumen dibuat otomatis. Informasi yang tidak ditemukan "
        "tidak boleh dianggap sebagai konfigurasi yang sudah benar.",
    ])

    add("1. PROJECT STRUCTURE", project_tree())

    # 2. File inventory
    inventory = []

    for key, values in files.items():
        inventory.append(f"- {key}: {len(values)} files")

    add("2. FILE INVENTORY", inventory)

    # 3. Dataset
    csv_lines = []

    for p in sorted(files["csv"])[:MAX_CSV_FILES]:
        csv_lines.extend(summarize_csv(p))
        csv_lines.append("")

    if len(files["csv"]) > MAX_CSV_FILES:
        csv_lines.append(
            f"[Hanya {MAX_CSV_FILES} CSV pertama yang diringkas.]"
        )

    add("3. DATASET SUMMARY", csv_lines)

    # 4. Model artifacts
    add("4. MODEL FILES", summarize_models(files["models"]))

    # 5. Config files
    config_lines = []

    for p in sorted(files["config"]):
        content = read_text(p)

        if content is None:
            continue

        config_lines.extend([
            f"### `{relative(p)}`",
            "```text",
            *content.splitlines()[:45],
            "```",
            ""
        ])

    add(
        "5. CONFIGURATION FILES",
        config_lines or ["Tidak ditemukan file konfigurasi."]
    )

    # 6. Source code excerpts
    code_lines = []

    selected = select_code_files(files["code"])

    for p in selected:
        code_lines.extend([
            f"### `{relative(p)}`",
            f"- File size: {p.stat().st_size:,} bytes",
            ""
        ])

        blocks = extract_code_sections(p)

        for index, block in enumerate(blocks, start=1):
            code_lines.extend([
                f"**Code excerpt {index}**",
                "```python",
                block,
                "```",
                ""
            ])

    add(
        "6. IMPORTANT SOURCE CODE EXCERPTS",
        code_lines or ["Tidak ditemukan file kode."]
    )

    # 7. Logs
    add("7. TRAINING AND TEST LOGS", summarize_logs(files["logs"]))

    # 8. Known project context
    add("8. KNOWN EXPERIMENT CONFIGURATION", [
        "- Exercise: Overhead Press (OHP)",
        "- Task: binary classification",
        "- CORRECT = 0",
        "- INCORRECT = 1",
        "- Sensor: MPU6050",
        "- Target device: ESP32-C3",
        "- Sampling target: 50 Hz",
        "- Window size: 100 samples",
        "- Window stride: 50 samples",
        "- Input features: Accel_X/Y/Z and Gyro_X/Y/Z",
        "- Main comparison: 1D-CNN vs CNN-LSTM",
        "",
        "**Catatan:** nilai di atas berasal dari konteks project "
        "yang diketahui dan tetap perlu diverifikasi terhadap "
        "file aktual."
    ])

    # 9. Questions
    add("9. ITEMS TO VERIFY", [
        "- Apakah preprocessing aktual sama dengan konfigurasi eksperimen?",
        "- Apakah scaler dihitung hanya dari training set?",
        "- Apakah recording dipisahkan sebelum windowing?",
        "- Apakah split train/validation/test identik antar model?",
        "- Apakah CNN-LSTM menggunakan input [100, 6]?",
        "- Apakah quantization INT8 benar-benar full integer?",
        "- Apakah semua operator CNN-LSTM tersedia di TFLite Micro?",
        "- Apakah output ESP32 sesuai dengan output TFLite Python?",
        "- Apakah evaluasi test set dilakukan tanpa tuning threshold?"
    ])

    # Limit report length
    if len(report) > MAX_REPORT_LINES:
        report = report[:MAX_REPORT_LINES]
        report.extend([
            "",
            "> REPORT TRUNCATED",
            "> Beberapa bagian mungkin tidak tercantum karena batas baris."
        ])

    OUTPUT.write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    print("\n======================================")
    print("PROJECT HANDOVER GENERATED")
    print("======================================")
    print(f"Output: {OUTPUT}")
    print(f"Lines : {len(report)}")
    print(f"Size  : {OUTPUT.stat().st_size / 1024:.2f} KB")
    print("======================================")


if __name__ == "__main__":
    build_report()
