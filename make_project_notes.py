
from pathlib import Path
import csv
import re
from datetime import datetime
from collections import Counter

# ============================================================
# OHP TINYML PROJECT NOTES GENERATOR
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_FILE = PROJECT_DIR / "OHP_PROJECT_NOTES.txt"

# Folder yang tidak perlu dipindai
EXCLUDED_DIRS = {
    ".venv",
    "venv",
    "__pycache__",
    ".git",
    ".idea",
    ".vscode",
    "node_modules"
}

# Ekstensi file kode dan konfigurasi yang akan dikumpulkan
CODE_EXTENSIONS = {
    ".py", ".ino", ".h", ".hpp", ".cpp", ".c",
    ".json", ".yaml", ".yml", ".ini", ".toml",
    ".md", ".txt"
}

# File dataset hanya diringkas, bukan dimasukkan seluruh isinya
DATA_EXTENSIONS = {".csv"}

# File model hanya dicatat nama dan ukurannya
MODEL_EXTENSIONS = {".tflite", ".h5", ".keras", ".onnx"}

# Batas ukuran file teks agar catatan tidak terlalu besar
MAX_TEXT_SIZE = 500_000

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
        r'(?i)(PASSWORD\s*=\s*)["\'][^"\']*["\']',
        r'\1"***REDACTED***"'
    ),
    (
        r'(?i)(AUTH_TOKEN\s*=\s*)["\'][^"\']*["\']',
        r'\1"***REDACTED***"'
    ),
    (
        r'(?i)(WIFI_PASS\s*=\s*)["\'][^"\']*["\']',
        r'\1"***REDACTED***"'
    ),
]

def redact_secrets(content):
    for pattern, replacement in SECRET_PATTERNS:
        content = re.sub(pattern, replacement, content)

    return content


# ============================================================
# FILE DISCOVERY
# ============================================================

def discover_files():
    code_files = []
    data_files = []
    model_files = []

    for path in PROJECT_DIR.rglob("*"):

        if not path.is_file():
            continue

        relative = path.relative_to(PROJECT_DIR)

        if any(part in EXCLUDED_DIRS for part in relative.parts):
            continue

        suffix = path.suffix.lower()

        if suffix in CODE_EXTENSIONS:
            code_files.append(path)

        elif suffix in DATA_EXTENSIONS:
            data_files.append(path)

        elif suffix in MODEL_EXTENSIONS:
            model_files.append(path)

    return code_files, data_files, model_files


# ============================================================
# PROJECT TREE
# ============================================================

def generate_tree():
    lines = []

    for path in sorted(PROJECT_DIR.rglob("*")):

        relative = path.relative_to(PROJECT_DIR)

        if any(part in EXCLUDED_DIRS for part in relative.parts):
            continue

        depth = len(relative.parts) - 1
        prefix = "    " * depth

        if path.is_dir():
            lines.append(f"{prefix}[DIR]  {path.name}")

        else:
            lines.append(f"{prefix}[FILE] {path.name}")

    return "\n".join(lines)


# ============================================================
# READ TEXT FILE
# ============================================================

def read_text_file(path):

    try:
        if path.stat().st_size > MAX_TEXT_SIZE:
            return (
                f"[FILE SKIPPED: ukuran melebihi "
                f"{MAX_TEXT_SIZE} bytes]"
            )

        content = path.read_text(
            encoding="utf-8",
            errors="replace"
        )

        return redact_secrets(content)

    except Exception as error:
        return f"[ERROR: {error}]"


# ============================================================
# CSV SUMMARY
# ============================================================

def summarize_csv(path):

    try:
        with path.open(
            "r",
            encoding="utf-8-sig",
            newline=""
        ) as file:

            reader = csv.DictReader(file)

            columns = reader.fieldnames or []
            row_count = 0
            label_counts = Counter()

            for row in reader:
                row_count += 1

                for key in ("Label", "Test_Condition"):
                    if key in row and row[key]:
                        label_counts[
                            f"{key}={row[key]}"
                        ] += 1

        result = [
            f"File: {path.relative_to(PROJECT_DIR)}",
            f"Jumlah baris: {row_count}",
            f"Jumlah kolom: {len(columns)}",
            f"Nama kolom: {columns}",
        ]

        if label_counts:
            result.append(
                f"Distribusi label/kondisi: {dict(label_counts)}"
            )

        return "\n".join(result)

    except Exception as error:
        return f"CSV ERROR: {error}"


# ============================================================
# MODEL INFORMATION
# ============================================================

def summarize_model(path):

    size_bytes = path.stat().st_size
    size_kb = size_bytes / 1024

    return (
        f"File: {path.relative_to(PROJECT_DIR)}\n"
        f"Ukuran: {size_kb:.2f} KB\n"
        f"Ukuran bytes: {size_bytes}"
    )


# ============================================================
# GENERATE NOTES
# ============================================================

def generate_notes():

    code_files, data_files, model_files = discover_files()

    sections = []

    sections.append("=" * 70)
    sections.append("OHP TINYML PROJECT NOTES")
    sections.append("=" * 70)

    sections.append(
        f"Tanggal dibuat: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    )

    sections.append(f"Project directory: {PROJECT_DIR}")

    # --------------------------------------------------------
    # PROJECT STRUCTURE
    # --------------------------------------------------------

    sections.append("\n\n" + "=" * 70)
    sections.append("1. PROJECT STRUCTURE")
    sections.append("=" * 70)

    sections.append(generate_tree())

    # --------------------------------------------------------
    # SOURCE CODE AND CONFIGURATION
    # --------------------------------------------------------

    sections.append("\n\n" + "=" * 70)
    sections.append("2. SOURCE CODE AND CONFIGURATION")
    sections.append("=" * 70)

    for path in sorted(code_files):

        sections.append("\n\n" + "-" * 70)
        sections.append(
            f"FILE: {path.relative_to(PROJECT_DIR)}"
        )
        sections.append("-" * 70)

        sections.append(read_text_file(path))

    # --------------------------------------------------------
    # DATASET SUMMARY
    # --------------------------------------------------------

    sections.append("\n\n" + "=" * 70)
    sections.append("3. DATASET SUMMARY")
    sections.append("=" * 70)

    if data_files:
        for path in sorted(data_files):
            sections.append("\n" + summarize_csv(path))
    else:
        sections.append("Tidak ditemukan file CSV.")

    # --------------------------------------------------------
    # MODEL SUMMARY
    # --------------------------------------------------------

    sections.append("\n\n" + "=" * 70)
    sections.append("4. MODEL FILE SUMMARY")
    sections.append("=" * 70)

    if model_files:
        for path in sorted(model_files):
            sections.append("\n" + summarize_model(path))
    else:
        sections.append("Tidak ditemukan file model.")

    # --------------------------------------------------------
    # OUTPUT
    # --------------------------------------------------------

    final_content = "\n".join(sections)

    OUTPUT_FILE.write_text(
        final_content,
        encoding="utf-8"
    )

    print("\n========================================")
    print("PROJECT NOTES BERHASIL DIBUAT")
    print("========================================")
    print(f"Output       : {OUTPUT_FILE}")
    print(f"Source files : {len(code_files)}")
    print(f"CSV files    : {len(data_files)}")
    print(f"Model files  : {len(model_files)}")
    print(f"Size         : {OUTPUT_FILE.stat().st_size / 1024:.2f} KB")
    print("========================================")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    generate_notes()
