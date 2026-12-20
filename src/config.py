
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "dataset"
OUTPUT_DIR = ROOT / "outputs"
FEATURES = [
    "Accel_X_g", "Accel_Y_g", "Accel_Z_g",
    "Gyro_X_dps", "Gyro_Y_dps", "Gyro_Z_dps",
]
SATURATION_COLS = ["Accel_Saturated", "Gyro_Saturated"]
CSV_COLUMNS = [
    "Session_ID", "Participant_ID", "Exercise", "Label", "Set_ID",
    "Sample_Index", "Timestamp_us", "Elapsed_us",
    *FEATURES, *SATURATION_COLS
]
FS_HZ = 50
WINDOW_SIZE = 100
STRIDE = 50
MAX_GAP_US = 40000
RANDOM_SEED = 42
N_PER_CLASS_PER_PERSON = 10
LABEL_MAP = {"CORRECT": 0, "INCORRECT": 1}
