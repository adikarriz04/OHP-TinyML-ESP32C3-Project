
import argparse, json, re
from pathlib import Path
import numpy as np
import pandas as pd
from config import *

def _person_num(path):
    m = re.search(r"Person\s*(\d+)", str(path), re.I)
    if not m: raise ValueError(f"Folder partisipan tidak dikenali: {path}")
    return int(m.group(1))


def load_dataset(data_dir=DATA_DIR, seed=RANDOM_SEED, balance=True,
                 exclude_groups=None):
    """
    Membaca CSV 16 kolom.
    Header CSV dapat tidak konsisten, tetapi setiap baris data
    tetap menggunakan 16 kolom kanonis.
    """
    data_dir = Path(data_dir)
    exclude_groups = set(exclude_groups or [])
    rows, records = [], []

    # Mengambil setiap file CSV hanya satu kali.
    csv_files = sorted(
        p for p in data_dir.glob("Person */*/*")
        if p.is_file() and p.suffix.lower() == ".csv"
    )

    for p in csv_files:
        parent_label = p.parent.name.upper()

        if parent_label not in ("CORRECT", "INCORRECT"):
            continue

        person_num = _person_num(p.parent.parent)
        df = pd.read_csv(p, header=0, names=CSV_COLUMNS)

        if len(df.columns) != 16 or df.empty:
            raise ValueError(f"Format CSV tidak valid/kosong: {p}")

        required = set(CSV_COLUMNS)
        if set(df.columns) != required:
            raise ValueError(f"Kolom tidak sesuai: {p}")

        # Verifikasi identitas peserta, jenis latihan, dan label.
        csv_person = str(df["Participant_ID"].iloc[0]).upper()
        exercise = df["Exercise"].astype(str).str.upper()
        csv_label = df["Label"].astype(str).str.upper()

        if csv_person != f"P{person_num:02d}":
            raise ValueError(
                f"Participant_ID {csv_person} tidak cocok folder Person {person_num}: {p}"
            )

        if set(exercise) != {"OHP"}:
            raise ValueError(
                f"Exercise harus OHP, ditemukan {set(exercise)} pada {p}"
            )

        if set(csv_label) != {parent_label}:
            raise ValueError(
                f"Label CSV {set(csv_label)} tidak cocok folder {parent_label}: {p}"
            )

        group = f"Person{person_num:02d}/{parent_label}/{p.stem}"

        if group in exclude_groups:
            continue

        # Konversi kolom numerik.
        for c in FEATURES + SATURATION_COLS + [
            "Sample_Index", "Timestamp_us", "Elapsed_us"
        ]:
            df[c] = pd.to_numeric(df[c], errors="coerce")

        if df[
            FEATURES + SATURATION_COLS + ["Sample_Index", "Timestamp_us"]
        ].isna().any().any():
            raise ValueError(f"NaN/non-numeric ditemukan: {p}")

        if not np.all(np.diff(df["Sample_Index"].to_numpy()) == 1):
            raise ValueError(f"Sample_Index tidak kontigu: {p}")

        dt = np.diff(df["Timestamp_us"].to_numpy())

        if (dt <= 0).any():
            raise ValueError(f"Timestamp duplikat/mundur: {p}")

        # Metadata.
        df["Participant"] = f"P{person_num:02d}"
        df["Record"] = p.stem
        df["Source_File"] = group
        df["Folder_Label"] = parent_label
        df["y"] = LABEL_MAP[parent_label]
        df["Path"] = str(p)

        rows.append(df)

        records.append({
            "Participant": f"P{person_num:02d}",
            "Label": parent_label,
            "Record": p.stem,
            "Source_File": group,
            "Path": str(p),
            "Samples": len(df),
            "Exercise": "OHP"
        })

    if not rows:
        raise RuntimeError(f"Tidak ada CSV ditemukan di {data_dir}")

    all_df = pd.concat(rows, ignore_index=True)
    rec_df = pd.DataFrame(records).drop_duplicates("Source_File")

    # Balancing jumlah rekaman per peserta dan kelas.
    if balance:
        rng = np.random.default_rng(seed)
        selected, excluded = [], []

        for (person, label), g in rec_df.groupby(
            ["Participant", "Label"], sort=True
        ):
            g = g.sort_values("Record")

            if len(g) < N_PER_CLASS_PER_PERSON:
                raise ValueError(
                    f"{person}/{label} hanya {len(g)} rekaman; "
                    f"butuh {N_PER_CLASS_PER_PERSON}"
                )

            if len(g) > N_PER_CLASS_PER_PERSON:
                keep_idx = sorted(
                    rng.choice(
                        len(g),
                        size=N_PER_CLASS_PER_PERSON,
                        replace=False
                    ).tolist()
                )
                keep = g.iloc[keep_idx]
                drop = g.drop(keep.index)
            else:
                keep = g
                drop = g.iloc[0:0]

            selected.extend(keep["Source_File"].tolist())
            excluded.extend(drop["Source_File"].tolist())

        rec_df = rec_df[rec_df.Source_File.isin(selected)].copy()
        all_df = all_df[all_df.Source_File.isin(selected)].copy()

    else:
        excluded = []

    # Validasi keseimbangan dataset.
    counts = rec_df.groupby(
        ["Participant", "Label"]
    ).size().unstack(fill_value=0)

    if balance and (
        counts.get("CORRECT", 0).ne(10).any()
        or counts.get("INCORRECT", 0).ne(10).any()
    ):
        raise AssertionError(f"Dataset tidak seimbang: {counts}")

    return all_df, rec_df, sorted(excluded)

def make_windows(df):
    X, y, meta = [], [], []
    qc = []
    for source, g in df.groupby("Source_File", sort=True):
        g = g.sort_values("Sample_Index").reset_index(drop=True)
        a = g[FEATURES].to_numpy(dtype=np.float32)
        ts = g["Timestamp_us"].to_numpy(dtype=np.int64)
        sat = g[SATURATION_COLS].to_numpy()
        f_sat = f_gap = f_short = 0
        for start in range(0, len(g)-WINDOW_SIZE+1, STRIDE):
            end = start + WINDOW_SIZE
            if np.any(sat[start:end] != 0):
                f_sat += 1; continue
            dt = np.diff(ts[start:end])
            if (dt <= 0).any() or (dt > MAX_GAP_US).any():
                f_gap += 1; continue
            X.append(a[start:end])
            y.append(int(g["y"].iloc[0]))
            meta.append({"Source_File":source, "Participant":g["Participant"].iloc[0],
                         "Record":g["Record"].iloc[0], "Label":g["Folder_Label"].iloc[0],
                         "start_sample":int(g["Sample_Index"].iloc[start]),
                         "end_sample":int(g["Sample_Index"].iloc[end-1])})
        if len(g) < WINDOW_SIZE: f_short = 1
        qc.append({"Source_File":source,"windows_saturation_rejected":f_sat,
                   "windows_timestamp_rejected":f_gap,"record_shorter_than_window":f_short})
    if not X: raise RuntimeError("Tidak ada window valid setelah QC.")
    return np.stack(X), np.asarray(y,dtype=np.int64), pd.DataFrame(meta), pd.DataFrame(qc)

def fit_zscore(train_df):
    # Fit only on raw samples belonging to training recordings; exclude saturated rows.
    valid = train_df[(train_df[SATURATION_COLS] == 0).all(axis=1)]
    if valid.empty: raise RuntimeError("Tidak ada sampel valid untuk fit scaler.")
    mean = valid[FEATURES].mean().to_numpy(dtype=np.float32)
    std = valid[FEATURES].std(ddof=0).to_numpy(dtype=np.float32)
    std[std < 1e-8] = 1.0
    return mean, std

def save_manifest(rec_df, excluded, outdir):
    outdir=Path(outdir); outdir.mkdir(parents=True,exist_ok=True)
    rec_df.to_csv(outdir/"selected_recordings_manifest.csv",index=False)
    pd.DataFrame({"excluded_Source_File":excluded}).to_csv(outdir/"excluded_recordings.csv",index=False)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",default=str(DATA_DIR))
    ap.add_argument("--out",default=str(OUTPUT_DIR))
    ap.add_argument("--seed",type=int,default=RANDOM_SEED)
    args=ap.parse_args()
    df, rec, excluded=load_dataset(args.data,args.seed,True)
    X,y,meta,qc=make_windows(df)
    save_manifest(rec,excluded,args.out)
    meta.to_csv(Path(args.out)/"window_manifest.csv",index=False)
    qc.to_csv(Path(args.out)/"window_qc.csv",index=False)
    print("Recordings:",len(rec),"| windows:",len(y))
    print(rec.groupby(["Participant","Label"]).size().unstack(fill_value=0))
    print("Window counts:",pd.Series(y).map({0:"CORRECT",1:"INCORRECT"}).value_counts().to_dict())
    print("Excluded:",excluded)
if __name__=="__main__": main()
