# OHP TinyML ESP32-C3: Real-Time Overhead Press Form Classification

Real-time classification of **Overhead Press (OHP)** exercise form (`CORRECT` vs. `INCORRECT`) deployed on an **ESP32-C3** microcontroller using **TensorFlow Lite Micro (INT8)**. This project implements and compares two deep learning architectures—**1D-CNN** and **CNN-LSTM**—with on-device inference, OLED display feedback, asynchronous MicroSD data logging, and Blynk IoT monitoring.

---

## Key Features

- **Dual TinyML Architectures (INT8 Quantized):**
  - **1D-CNN (`1D_CNN_INT8`):** Lightweight convolutional model (`24 KB` tensor arena).
  - **CNN-LSTM (`CNN_LSTM_INT8`):** Hybrid spatio-temporal model (`96 KB` tensor arena).
- **Real-Time Sensor Acquisition:** Reads 6-axis IMU data (`Accel X/Y/Z` and `Gyro X/Y/Z`) from an **MPU6050** sensor at **50 Hz** (`20 ms` interval).
- **On-Device Preprocessing:** Applies Z-score standardization (`mean`/`std` scaler), INT8 quantization (`scale` & `zero_point`), and sliding window buffering (**window size: 100**, **stride: 50**).
- **FreeRTOS Multi-Tasking:** Separates execution into three dedicated tasks:
  1. `SensorTask` (Priority 3) — Deterministic 50 Hz IMU sampling.
  2. `SD_Writer` (Priority 2) — Asynchronous CSV logging to MicroSD via queue.
  3. `InferenceTask` (Priority 1) — Sliding window management and TFLite Micro inference.
- **Local & Cloud Monitoring:**
  - **OLED SSD1306 (128×32):** Displays system state (`READY`, `RUNNING`, `DONE`, `ERROR`), predicted form, confidence, and inference time.
  - **Blynk IoT Cloud:** Remote start/stop control, test condition selection, and live telemetry.
- **Automated Session Logging:** Generates paired CSV files on MicroSD per test session:
  - `/TxxxxS.CSV` — Raw sensor telemetry with microsecond timestamps and deltas.
  - `/TxxxxI.CSV` — Inference predictions, confidence, latency (`us`), end-to-end latency, heap usage, and drop/error counters.

---

## Project Structure

```text
OHP_TinyML_ESP32C3_Project/
├── firmware/
│   ├── ohp_1D_cnn/ohp_1D_CNN_tflm/1D-CNN_Classification_Deployment/
│   │   ├── 1D-CNN_Classification_Deployment.ino
│   │   ├── model_data.h
│   │   └── test_vectors.h
│   └── ohp_cnn_lstm/ohp_cnn_lstm_tflm/CNN-LSTM_Classification_Deployment/
│       ├── CNN-LSTM_Classification_Deployment.ino
│       ├── model_data.h
│       ├── test_vectors.h
│       └── cnn_lstm_test_vectors_metadata.json
├── src/
│   ├── config.py
│   ├── preprocessing.py
│   ├── models.py
│   ├── train.py
│   ├── train_final_1dcnn.py
│   ├── train_final_cnn_lstm.py
│   ├── quantize_int8.py
│   ├── convert_tflite.py
│   ├── convert_cnn_lstm_int8.py
│   ├── convert_tflite_to_header.py
│   ├── export_tflite.py
│   ├── generate_1D_cnn_headers.py
│   ├── generate_cnn_lstm_headers.py
│   ├── inspect_tflite.py
│   └── analyze_int8_parity.py
├── outputs/
│   ├── final_1dcnn/
│   ├── final_cnn_lstm/
│   └── lopo/                  # Leave-One-Participant-Out cross-validation results
├── flowchart_output/          # Architecture/flowchart assets (PNG & SVG)
├── generate_confusion_matrix.py
├── generate_flowchart_ohp.py
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Hardware Wiring (ESP32-C3)

| Peripheral | Pin / Bus | ESP32-C3 GPIO | Notes |
| :--- | :--- | :--- | :--- |
| **MPU6050** | I2C (`SDA`) | `GPIO 1` | Address `0x68`, 400 kHz I2C |
| **MPU6050** | I2C (`SCL`) | `GPIO 0` | Configured for ±2g, ±500 dps, 50 Hz |
| **OLED SSD1306** | I2C (`SDA`/`SCL`) | `GPIO 1` / `GPIO 0` | Address `0x3C`, 128×32 resolution |
| **MicroSD Module** | SPI (`CS`) | `GPIO 7` | 4 MHz SPI clock |
| **MicroSD Module** | SPI (`SCK`) | `GPIO 4` | — |
| **MicroSD Module** | SPI (`MISO`) | `GPIO 5` | — |
| **MicroSD Module** | SPI (`MOSI`) | `GPIO 6` | — |

---

## System Runtime Specifications

| Parameter | 1D-CNN (`1D_CNN_INT8`) | CNN-LSTM (`CNN_LSTM_INT8`) |
| :--- | :--- | :--- |
| **Sampling Rate** | 50 Hz (20 ms interval) | 50 Hz (20 ms interval) |
| **Window Size / Stride** | 100 samples / 50 samples | 100 samples / 50 samples |
| **Input Features** | 6 (`ax, ay, az, gx, gy, gz`) | 6 (`ax, ay, az, gx, gy, gz`) |
| **Tensor Arena Size** | 24 KB (`24 * 1024` bytes) | 96 KB (`96 * 1024` bytes) |
| **Classification Threshold** | `0.5` | `0.5` |
| **Overload Warning Threshold** | `500 ms` mean inference | `500 ms` mean inference |

---

## Getting Started

### 1. Python Environment (Training & Conversion)
Install the required Python dependencies:
```bash
pip install -r requirements.txt
```

To run training, INT8 quantization, or header generation, refer to the scripts inside `src/` (e.g., `train_final_1dcnn.py`, `train_final_cnn_lstm.py`, `quantize_int8.py`, `convert_tflite_to_header.py`).

### 2. ESP32-C3 Firmware Setup
1. Open either `.ino` sketch inside `firmware/` using **Arduino IDE** (with ESP32 board support installed).
2. Install the required Arduino libraries:
   - `Blynk`
   - `Adafruit GFX Library`
   - `Adafruit SSD1306`
   - TensorFlow Lite Micro (`tflm` / `MicroInterpreter`)
3. Fill in your local Wi-Fi and Blynk credentials **locally before flashing** (do **not** commit credentials to Git):
   ```cpp
   #define BLYNK_TEMPLATE_ID ""
   #define BLYNK_TEMPLATE_NAME ""
   #define BLYNK_AUTH_TOKEN ""

   char wifiSSID[] = "";
   char wifiPassword[] = "";
   ```
4. Select **ESP32C3 Dev Module**, choose the correct COM port, and upload the sketch.

### 3. Blynk Virtual Pin Mapping
| Virtual Pin | Direction | Function |
| :--- | :--- | :--- |
| `V0` | App → Device | Start classification session |
| `V1` | App → Device | Stop classification & finalize CSV |
| `V2` | App ↔ Device | Select ground-truth condition (`0`: `OHP_CORRECT`, `1`: `OHP_INCORRECT`) |
| `V3` | Device → App | Current system state |
| `V4` | Device → App | Latest prediction (`CORRECT` / `INCORRECT` / `WAITING`) |
| `V5` | Device → App | Confidence (%) |
| `V6` | Device → App | Probability of `INCORRECT` (%) |
| `V7` | Device → App | Latest inference time (ms) |
| `V8` | Device → App | Total inference count |
| `V9`–`V11` | Device → App | Reliability counters (dropped samples, sensor errors, dropped logs) |
| `V12` | Device → App | Active `Test_ID` (`Txxxx`) |
| `V13` | Device → App | Wi-Fi connection status |
| `V17` | App → Device | Return from `DONE` summary to `READY` menu |

---

## Security Note

Never commit actual `BLYNK_AUTH_TOKEN`, `wifiSSID`, or `wifiPassword` values to a public repository. Keep credential fields empty in tracked `.ino` files and ensure `.gitignore` excludes local notes or raw session CSV logs.

---

## License

This project is intended for academic research and educational purposes.