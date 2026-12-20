# OHP TINYML PROJECT HANDOVER

- Generated: 2026-12-11T17:02:57
- Project: `OHP_TinyML_ESP32C3_Project`
- Purpose: handover untuk melanjutkan eksperimen CNN-LSTM

Dokumen dibuat otomatis. Informasi yang tidak ditemukan tidak boleh dianggap sebagai konfigurasi yang sudah benar.

## 1. PROJECT STRUCTURE
- dataset/
  - Person 1/
    - Correct/
      - REC0077.CSV
      - REC0078.CSV
      - REC0079.CSV
      - REC0080.CSV
      - REC0081.CSV
      - REC0083.CSV
      - REC0084.CSV
      - REC0085.CSV
      - REC0086.CSV
      - REC0087.CSV
    - Incorrect/
      - REC0088.CSV
      - REC0089.CSV
      - REC0090.CSV
      - REC0091.CSV
      - REC0092.CSV
      - REC0093.CSV
      - REC0094.CSV
      - REC0096.CSV
      - REC0097.CSV
      - REC0098.CSV
  - Person 2/
    - Correct/
      - REC0030.CSV
      - REC0031.CSV
      - REC0032.CSV
      - REC0033.CSV
      - REC0038.CSV
      - REC0039.CSV
      - REC0040.CSV
      - REC0041.CSV
      - REC0120.CSV
      - REC0121.CSV
      - REC0122.CSV
    - Incorrect/
      - REC0034.CSV
      - REC0035.CSV
      - REC0036.CSV
      - REC0037.CSV
      - REC0042.CSV
      - REC0043.CSV
      - REC0044.CSV
      - REC0045.CSV
      - REC0123.CSV
      - REC0124.CSV
      - REC0125.CSV
  - Person 3/
    - Correct/
      - REC0046.CSV
      - REC0047.CSV
      - REC0048.CSV
      - REC0049.CSV
      - REC0050.CSV
      - REC0126.CSV
      - REC0127.CSV
      - REC0128.CSV
      - REC0129.CSV
      - REC0130.CSV
    - Incorrect/
      - REC0051.CSV
      - REC0052.CSV
      - REC0053.CSV
      - REC0054.CSV
      - REC0055.CSV
      - REC0131.CSV
      - REC0132.CSV
      - REC0133.CSV
      - REC0134.CSV
      - REC0135.CSV
  - Person 4/
    - Correct/
      - REC0056.CSV
      - REC0057.CSV
      - REC0058.CSV
      - REC0059.CSV
      - REC0060.CSV
      - REC0061.CSV
      - REC0062.CSV
      - REC0063.CSV
      - REC0064.CSV
      - REC0065.CSV
    - Incorrect/
      - REC0066.CSV
      - REC0067.CSV
      - REC0068.CSV
      - REC0069.CSV
      - REC0070.CSV
      - REC0071.CSV
      - REC0072.CSV
      - REC0073.CSV
      - REC0074.CSV
      - REC0075.CSV
  - Person 5/
    - Correct/
      - REC0100.CSV
      - REC0101.CSV
      - REC0102.CSV
      - REC0103.CSV
      - REC0104.CSV
      - REC0105.CSV
      - REC0106.CSV
      - REC0107.CSV
      - REC0108.CSV
      - REC0109.CSV
    - Incorrect/
      - REC0110.CSV
      - REC0111.CSV
      - REC0112.CSV
      - REC0113.CSV
      - REC0114.CSV
      - REC0115.CSV
      - REC0116.CSV
      - REC0117.CSV
      - REC0118.CSV
      - REC0119.CSV
- firmware/
  - ohp_tflm_test/
    - model_data.h
    - ohp_tflm_test.ino
    - test_vectors.h
- make_handover.py
- make_project_notes.py
- OHP_PROJECT_NOTES.txt
- outputs/
  - all_lopo_recording_metrics.csv
  - all_lopo_window_metrics.csv
  - excluded_recordings.csv
  - final_1dcnn/
    - excluded_recordings.csv
    - final_1dcnn.keras
    - final_1dcnn_float32.tflite
    - final_1dcnn_int8.tflite
    - int8_parity_comparison.csv
    - scaler.json
    - selected_recordings_manifest.csv
    - tflite_parity_comparison.csv
    - training_history.csv
    - training_summary.json
    - window_manifest.csv
    - window_qc.csv
  - lopo/
    - 1dcnn/
      - test_P01_seed42/
      - test_P02_seed42/
      - test_P03_seed42/
      - test_P04_seed42/
      - test_P05_seed42/
    - cnn_lstm/
      - test_P01_seed42/
      - test_P02_seed42/
      - test_P03_seed42/
      - test_P04_seed42/
      - test_P05_seed42/
  - selected_recordings_manifest.csv
  - summary_lopo_recording.csv
  - summary_lopo_window.csv
  - window_manifest.csv
  - window_qc.csv
- README.md
- requirements.txt
- src/
  - analyze_int8_parity.py
  - config.py
  - convert_tflite.py
  - convert_tflite_to_header.py
  - export_tflite.py
  - generate_test_vectors.py
  - inspect_tflite.py
  - models.py
  - preprocessing.py
  - quantize_int8.py
  - train.py
  - train_final_1dcnn.py

## 2. FILE INVENTORY
- code: 16 files
- config: 22 files
- csv: 187 files
- logs: 2 files
- models: 13 files

## 3. DATASET SUMMARY
**File:** `dataset/Person 1/Correct/REC0077.CSV`
- Rows: 1209
- Columns: 15
- Column names: Session_ID, Participant_ID, Exercise, Set_ID, Sample_Index, Timestamp_us, Elapsed_us, Accel_X_g, Accel_Y_g, Accel_Z_g, Gyro_X_dps, Gyro_Y_dps, Gyro_Z_dps, Accel_Saturated, Gyro_Saturated
- Label distribution: {}
- Participants: {'P01': 1209}
- Conditions: {'OHP': 1209}

**File:** `dataset/Person 1/Correct/REC0078.CSV`
- Rows: 1179
- Columns: 15
- Column names: Session_ID, Participant_ID, Exercise, Set_ID, Sample_Index, Timestamp_us, Elapsed_us, Accel_X_g, Accel_Y_g, Accel_Z_g, Gyro_X_dps, Gyro_Y_dps, Gyro_Z_dps, Accel_Saturated, Gyro_Saturated
- Label distribution: {}
- Participants: {'P01': 1179}
- Conditions: {'OHP': 1179}

**File:** `dataset/Person 1/Correct/REC0079.CSV`
- Rows: 1183
- Columns: 15
- Column names: Session_ID, Participant_ID, Exercise, Set_ID, Sample_Index, Timestamp_us, Elapsed_us, Accel_X_g, Accel_Y_g, Accel_Z_g, Gyro_X_dps, Gyro_Y_dps, Gyro_Z_dps, Accel_Saturated, Gyro_Saturated
- Label distribution: {}
- Participants: {'P01': 1183}
- Conditions: {'OHP': 1183}

**File:** `dataset/Person 1/Correct/REC0080.CSV`
- Rows: 1248
- Columns: 15
- Column names: Session_ID, Participant_ID, Exercise, Set_ID, Sample_Index, Timestamp_us, Elapsed_us, Accel_X_g, Accel_Y_g, Accel_Z_g, Gyro_X_dps, Gyro_Y_dps, Gyro_Z_dps, Accel_Saturated, Gyro_Saturated
- Label distribution: {}
- Participants: {'P01': 1248}
- Conditions: {'OHP': 1248}

**File:** `dataset/Person 1/Correct/REC0081.CSV`
- Rows: 1342
- Columns: 15
- Column names: Session_ID, Participant_ID, Exercise, Set_ID, Sample_Index, Timestamp_us, Elapsed_us, Accel_X_g, Accel_Y_g, Accel_Z_g, Gyro_X_dps, Gyro_Y_dps, Gyro_Z_dps, Accel_Saturated, Gyro_Saturated
- Label distribution: {}
- Participants: {'P01': 1342}
- Conditions: {'OHP': 1342}

**File:** `dataset/Person 1/Correct/REC0083.CSV`
- Rows: 1296
- Columns: 15
- Column names: Session_ID, Participant_ID, Exercise, Set_ID, Sample_Index, Timestamp_us, Elapsed_us, Accel_X_g, Accel_Y_g, Accel_Z_g, Gyro_X_dps, Gyro_Y_dps, Gyro_Z_dps, Accel_Saturated, Gyro_Saturated
- Label distribution: {}
- Participants: {'P01': 1296}
- Conditions: {'OHP': 1296}

**File:** `dataset/Person 1/Correct/REC0084.CSV`
- Rows: 1356
- Columns: 15
- Column names: Session_ID, Participant_ID, Exercise, Set_ID, Sample_Index, Timestamp_us, Elapsed_us, Accel_X_g, Accel_Y_g, Accel_Z_g, Gyro_X_dps, Gyro_Y_dps, Gyro_Z_dps, Accel_Saturated, Gyro_Saturated
- Label distribution: {}
- Participants: {'P01': 1356}
- Conditions: {'OHP': 1356}

**File:** `dataset/Person 1/Correct/REC0085.CSV`
- Rows: 1353
- Columns: 15
- Column names: Session_ID, Participant_ID, Exercise, Set_ID, Sample_Index, Timestamp_us, Elapsed_us, Accel_X_g, Accel_Y_g, Accel_Z_g, Gyro_X_dps, Gyro_Y_dps, Gyro_Z_dps, Accel_Saturated, Gyro_Saturated
- Label distribution: {}
- Participants: {'P01': 1353}
- Conditions: {'OHP': 1353}

**File:** `dataset/Person 1/Correct/REC0086.CSV`
- Rows: 1368
- Columns: 15
- Column names: Session_ID, Participant_ID, Exercise, Set_ID, Sample_Index, Timestamp_us, Elapsed_us, Accel_X_g, Accel_Y_g, Accel_Z_g, Gyro_X_dps, Gyro_Y_dps, Gyro_Z_dps, Accel_Saturated, Gyro_Saturated
- Label distribution: {}
- Participants: {'P01': 1368}
- Conditions: {'OHP': 1368}

**File:** `dataset/Person 1/Correct/REC0087.CSV`
- Rows: 1363
- Columns: 15
- Column names: Session_ID, Participant_ID, Exercise, Set_ID, Sample_Index, Timestamp_us, Elapsed_us, Accel_X_g, Accel_Y_g, Accel_Z_g, Gyro_X_dps, Gyro_Y_dps, Gyro_Z_dps, Accel_Saturated, Gyro_Saturated
- Label distribution: {}
- Participants: {'P01': 1363}
- Conditions: {'OHP': 1363}

**File:** `dataset/Person 1/Incorrect/REC0088.CSV`
- Rows: 876
- Columns: 15
- Column names: Session_ID, Participant_ID, Exercise, Set_ID, Sample_Index, Timestamp_us, Elapsed_us, Accel_X_g, Accel_Y_g, Accel_Z_g, Gyro_X_dps, Gyro_Y_dps, Gyro_Z_dps, Accel_Saturated, Gyro_Saturated
- Label distribution: {}
- Participants: {'P01': 876}
- Conditions: {'OHP': 876}

**File:** `dataset/Person 1/Incorrect/REC0089.CSV`
- Rows: 876
- Columns: 15
- Column names: Session_ID, Participant_ID, Exercise, Set_ID, Sample_Index, Timestamp_us, Elapsed_us, Accel_X_g, Accel_Y_g, Accel_Z_g, Gyro_X_dps, Gyro_Y_dps, Gyro_Z_dps, Accel_Saturated, Gyro_Saturated
- Label distribution: {}
- Participants: {'P01': 876}
- Conditions: {'OHP': 876}

**File:** `dataset/Person 1/Incorrect/REC0090.CSV`
- Rows: 854
- Columns: 15
- Column names: Session_ID, Participant_ID, Exercise, Set_ID, Sample_Index, Timestamp_us, Elapsed_us, Accel_X_g, Accel_Y_g, Accel_Z_g, Gyro_X_dps, Gyro_Y_dps, Gyro_Z_dps, Accel_Saturated, Gyro_Saturated
- Label distribution: {}
- Participants: {'P01': 854}
- Conditions: {'OHP': 854}

**File:** `dataset/Person 1/Incorrect/REC0091.CSV`
- Rows: 798
- Columns: 15
- Column names: Session_ID, Participant_ID, Exercise, Set_ID, Sample_Index, Timestamp_us, Elapsed_us, Accel_X_g, Accel_Y_g, Accel_Z_g, Gyro_X_dps, Gyro_Y_dps, Gyro_Z_dps, Accel_Saturated, Gyro_Saturated
- Label distribution: {}
- Participants: {'P01': 798}
- Conditions: {'OHP': 798}

**File:** `dataset/Person 1/Incorrect/REC0092.CSV`
- Rows: 926
- Columns: 15
- Column names: Session_ID, Participant_ID, Exercise, Set_ID, Sample_Index, Timestamp_us, Elapsed_us, Accel_X_g, Accel_Y_g, Accel_Z_g, Gyro_X_dps, Gyro_Y_dps, Gyro_Z_dps, Accel_Saturated, Gyro_Saturated
- Label distribution: {}
- Participants: {'P01': 926}
- Conditions: {'OHP': 926}

**File:** `dataset/Person 1/Incorrect/REC0093.CSV`
- Rows: 872
- Columns: 15
- Column names: Session_ID, Participant_ID, Exercise, Set_ID, Sample_Index, Timestamp_us, Elapsed_us, Accel_X_g, Accel_Y_g, Accel_Z_g, Gyro_X_dps, Gyro_Y_dps, Gyro_Z_dps, Accel_Saturated, Gyro_Saturated
- Label distribution: {}
- Participants: {'P01': 872}
- Conditions: {'OHP': 872}

**File:** `dataset/Person 1/Incorrect/REC0094.CSV`
- Rows: 839
- Columns: 15
- Column names: Session_ID, Participant_ID, Exercise, Set_ID, Sample_Index, Timestamp_us, Elapsed_us, Accel_X_g, Accel_Y_g, Accel_Z_g, Gyro_X_dps, Gyro_Y_dps, Gyro_Z_dps, Accel_Saturated, Gyro_Saturated
- Label distribution: {}
- Participants: {'P01': 839}
- Conditions: {'OHP': 839}

**File:** `dataset/Person 1/Incorrect/REC0096.CSV`
- Rows: 872
- Columns: 15
- Column names: Session_ID, Participant_ID, Exercise, Set_ID, Sample_Index, Timestamp_us, Elapsed_us, Accel_X_g, Accel_Y_g, Accel_Z_g, Gyro_X_dps, Gyro_Y_dps, Gyro_Z_dps, Accel_Saturated, Gyro_Saturated
- Label distribution: {}
- Participants: {'P01': 872}
- Conditions: {'OHP': 872}

**File:** `dataset/Person 1/Incorrect/REC0097.CSV`
- Rows: 756
- Columns: 15
- Column names: Session_ID, Participant_ID, Exercise, Set_ID, Sample_Index, Timestamp_us, Elapsed_us, Accel_X_g, Accel_Y_g, Accel_Z_g, Gyro_X_dps, Gyro_Y_dps, Gyro_Z_dps, Accel_Saturated, Gyro_Saturated
- Label distribution: {}
- Participants: {'P01': 756}
- Conditions: {'OHP': 756}

**File:** `dataset/Person 1/Incorrect/REC0098.CSV`
- Rows: 933
- Columns: 15
- Column names: Session_ID, Participant_ID, Exercise, Set_ID, Sample_Index, Timestamp_us, Elapsed_us, Accel_X_g, Accel_Y_g, Accel_Z_g, Gyro_X_dps, Gyro_Y_dps, Gyro_Z_dps, Accel_Saturated, Gyro_Saturated
- Label distribution: {}
- Participants: {'P01': 933}
- Conditions: {'OHP': 933}

**File:** `dataset/Person 2/Correct/REC0030.CSV`
- Rows: 1409
- Columns: 14
- Column names: Session_ID, Participant_ID, Exercise, Set_ID, Sample_Index, Timestamp_us, Elapsed_us, Accel_X_g, Accel_Y_g, Accel_Z_g, Gyro_X_dps, Gyro_Y_dps, Gyro_Z_dpsAccel_Saturated, Gyro_Saturated
- Label distribution: {}
- Participants: {'P02': 1409}
- Conditions: {'OHP': 1409}

**File:** `dataset/Person 2/Correct/REC0031.CSV`
- Rows: 1369
- Columns: 14
- Column names: Session_ID, Participant_ID, Exercise, Set_ID, Sample_Index, Timestamp_us, Elapsed_us, Accel_X_g, Accel_Y_g, Accel_Z_g, Gyro_X_dps, Gyro_Y_dps, Gyro_Z_dpsAccel_Saturated, Gyro_Saturated
- Label distribution: {}
- Participants: {'P02': 1369}
- Conditions: {'OHP': 1369}

**File:** `dataset/Person 2/Correct/REC0032.CSV`
- Rows: 1484
- Columns: 14
- Column names: Session_ID, Participant_ID, Exercise, Set_ID, Sample_Index, Timestamp_us, Elapsed_us, Accel_X_g, Accel_Y_g, Accel_Z_g, Gyro_X_dps, Gyro_Y_dps, Gyro_Z_dpsAccel_Saturated, Gyro_Saturated
- Label distribution: {}
- Participants: {'P02': 1484}
- Conditions: {'OHP': 1484}

**File:** `dataset/Person 2/Correct/REC0033.CSV`
- Rows: 1340
- Columns: 14
- Column names: Session_ID, Participant_ID, Exercise, Set_ID, Sample_Index, Timestamp_us, Elapsed_us, Accel_X_g, Accel_Y_g, Accel_Z_g, Gyro_X_dps, Gyro_Y_dps, Gyro_Z_dpsAccel_Saturated, Gyro_Saturated
- Label distribution: {}
- Participants: {'P02': 1340}
- Conditions: {'OHP': 1340}

**File:** `dataset/Person 2/Correct/REC0038.CSV`
- Rows: 1513
- Columns: 14
- Column names: Session_ID, Participant_ID, Exercise, Set_ID, Sample_Index, Timestamp_us, Elapsed_us, Accel_X_g, Accel_Y_g, Accel_Z_g, Gyro_X_dps, Gyro_Y_dps, Gyro_Z_dpsAccel_Saturated, Gyro_Saturated
- Label distribution: {}
- Participants: {'P02': 1513}
- Conditions: {'OHP': 1513}

**File:** `dataset/Person 2/Correct/REC0039.CSV`
- Rows: 1318
- Columns: 14
- Column names: Session_ID, Participant_ID, Exercise, Set_ID, Sample_Index, Timestamp_us, Elapsed_us, Accel_X_g, Accel_Y_g, Accel_Z_g, Gyro_X_dps, Gyro_Y_dps, Gyro_Z_dpsAccel_Saturated, Gyro_Saturated
- Label distribution: {}
- Participants: {'P02': 1318}
- Conditions: {'OHP': 1318}

**File:** `dataset/Person 2/Correct/REC0040.CSV`
- Rows: 1338
- Columns: 14
- Column names: Session_ID, Participant_ID, Exercise, Set_ID, Sample_Index, Timestamp_us, Elapsed_us, Accel_X_g, Accel_Y_g, Accel_Z_g, Gyro_X_dps, Gyro_Y_dps, Gyro_Z_dpsAccel_Saturated, Gyro_Saturated
- Label distribution: {}
- Participants: {'P02': 1338}
- Conditions: {'OHP': 1338}

**File:** `dataset/Person 2/Correct/REC0041.CSV`
- Rows: 1435
- Columns: 14
- Column names: Session_ID, Participant_ID, Exercise, Set_ID, Sample_Index, Timestamp_us, Elapsed_us, Accel_X_g, Accel_Y_g, Accel_Z_g, Gyro_X_dps, Gyro_Y_dps, Gyro_Z_dpsAccel_Saturated, Gyro_Saturated
- Label distribution: {}
- Participants: {'P02': 1435}
- Conditions: {'OHP': 1435}

**File:** `dataset/Person 2/Correct/REC0120.CSV`
- Rows: 1347

> REPORT TRUNCATED
> Beberapa bagian mungkin tidak tercantum karena batas baris.