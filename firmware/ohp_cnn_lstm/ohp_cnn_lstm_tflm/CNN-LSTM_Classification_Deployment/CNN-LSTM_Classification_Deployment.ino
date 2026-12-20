#define BLYNK_TEMPLATE_ID ""
#define BLYNK_TEMPLATE_NAME ""
#define BLYNK_AUTH_TOKEN ""

#define BLYNK_PRINT Serial

#include <Arduino.h>
#include <Wire.h>
#include <SPI.h>
#include <SD.h>
#include <WiFi.h>
#include <BlynkSimpleEsp32.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <math.h>
#include <string.h>

#include "model_data.h"

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

// =====================================================
// WIFI CONFIGURATION
// =====================================================

char wifiSSID[] = "";
char wifiPassword[] = "";

BlynkTimer blynkTimer;

// =====================================================
// HARDWARE CONFIGURATION (ESP32-C3 SuperMini)
// =====================================================

#define MPU_ADDR       0x68
#define I2C_SDA        1
#define I2C_SCL        0

#define WHO_AM_I_REG   0x75
#define PWR_MGMT_1     0x6B
#define CONFIG_REG     0x1A
#define GYRO_CONFIG    0x1B
#define ACCEL_CONFIG   0x1C
#define SMPLRT_DIV     0x19
#define ACCEL_XOUT_H   0x3B

#define SD_CS_PIN      7
#define SPI_SCK_PIN    4
#define SPI_MISO_PIN   5
#define SPI_MOSI_PIN   6

#define SCREEN_WIDTH   128
#define SCREEN_HEIGHT  32
#define OLED_ADDRESS   0x3C
#define OLED_RESET     -1

Adafruit_SSD1306 display(
  SCREEN_WIDTH,
  SCREEN_HEIGHT,
  &Wire,
  OLED_RESET
);

// =====================================================
// MODEL & SAMPLING CONFIGURATION (CNN-LSTM)
// =====================================================

#define MODEL_ARCH_NAME      "CNN_LSTM_INT8"
#define SAMPLE_RATE_HZ       50
#define SAMPLE_INTERVAL_MS   20

#define WINDOW_SIZE          100
#define WINDOW_STRIDE        50
#define FEATURE_COUNT        6

#define ACCEL_SENSITIVITY    16384.0f
#define GYRO_SENSITIVITY     65.5f

constexpr size_t TENSOR_ARENA_SIZE = 96 * 1024;

constexpr float INPUT_SCALE = 0.0864262581f;
constexpr int INPUT_ZERO_POINT = 13;

constexpr float OUTPUT_SCALE = 0.00390625f;
constexpr int OUTPUT_ZERO_POINT = -128;

constexpr float CLASSIFICATION_THRESHOLD = 0.5f;

// Batas penilaian efisiensi sistem pada OLED ringkas
constexpr float OVERLOAD_INF_MS_THRESHOLD = 500.0f;

alignas(16) static uint8_t tensor_arena[TENSOR_ARENA_SIZE];

const tflite::Model* model = nullptr;
tflite::MicroMutableOpResolver<9> resolver;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;
size_t arenaUsedBytes = 0;

// =====================================================
// TRAINING SCALER
// Feature order: Accel_X, Accel_Y, Accel_Z, Gyro_X, Gyro_Y, Gyro_Z
// =====================================================

const float scaler_mean[FEATURE_COUNT] = {
  -0.1331564486f,
  -0.7962710261f,
   0.1620372981f,
  -1.9215857983f,
  -1.4768154621f,
  -1.5373573308f
};

const float scaler_std[FEATURE_COUNT] = {
  0.3789050579f,
  0.4452964962f,
  0.2230238467f,
  25.5608692169f,
  33.7078895569f,
  42.9110908508f
};

// =====================================================
// ENUMS & STRUCTS
// =====================================================

enum SystemState : uint8_t {
  STATE_INITIALIZING = 0,
  STATE_READY = 1,
  STATE_STARTING = 2,
  STATE_RUNNING = 3,
  STATE_STOPPING = 4,
  STATE_DONE = 5,
  STATE_ERROR = 6
};

enum SensorErrorCode : uint8_t {
  ERR_NONE = 0,
  ERR_I2C_MUTEX_TIMEOUT = 1,
  ERR_MPU_READ_FAIL = 2
};

enum LogEventType : uint8_t {
  LOG_START = 0,
  LOG_SAMPLE = 1,
  LOG_INFERENCE = 2,
  LOG_STOP = 3
};

struct IMUSample {
  uint32_t sampleIndex;
  uint32_t timestampUs;
  uint32_t elapsedUs;
  uint32_t sampleDeltaUs;
  float values[FEATURE_COUNT];
  uint8_t errorCode;
  bool stopMarker;
};

struct SystemStats {
  uint32_t totalSamples;
  uint32_t inferenceCount;
  uint32_t correctPredCount;
  uint32_t incorrectPredCount;
  uint32_t matchedPredictions;
  uint32_t droppedSamples;
  uint32_t sensorReadErrors;
  uint32_t droppedLogEvents;
  uint64_t sumInferenceTimeUs;
  uint32_t maxInferenceTimeUs;
  uint64_t sumEndToEndLatencyUs;
  uint32_t maxEndToEndLatencyUs;
};

struct LogEvent {
  LogEventType type;
  IMUSample sample;
  uint32_t inferenceId;
  uint32_t windowStartSample;
  uint32_t windowEndSample;
  uint32_t inferenceTimestampMs;
  float probabilityIncorrect;
  uint32_t inferenceTimeUs;
  uint32_t endToEndLatencyUs;
  uint8_t groundTruth;
  uint8_t prediction;
  uint8_t predictionMatch;
  uint32_t freeHeapBytes;
  uint32_t minFreeHeapBytes;
  uint32_t snapDroppedSamples;
  uint32_t snapSensorReadErrors;
  uint32_t snapDroppedLogEvents;
};

// =====================================================
// TEST CONDITION (2 KONDISI: CORRECT & INCORRECT)
// 0 = OHP_CORRECT   (Ground Truth = 0)
// 1 = OHP_INCORRECT (Ground Truth = 1: TEMPO / ROM / NO_BACK)
// =====================================================

const char* testConditions[] = {
  "OHP_CORRECT",
  "OHP_INCORRECT"
};

const uint8_t NUM_TEST_CONDITIONS = 2;

volatile uint8_t selectedCondition = 0;
volatile uint8_t activeCondition = 0;
volatile SystemState currentState = STATE_INITIALIZING;

char errorMessage[32] = "NONE";
char summaryFormLine[22] = "FORM: -";
char summarySysLine[22] = "SYS: -";

uint8_t conditionToGroundTruth(uint8_t condition) {
  return condition == 0 ? 0 : 1;
}

const char* groundTruthName(uint8_t gt) {
  return gt == 0 ? "CORRECT" : "INCORRECT";
}

const char* stateName(SystemState state) {
  switch (state) {
    case STATE_INITIALIZING: return "INITIALIZING";
    case STATE_READY:        return "READY";
    case STATE_STARTING:     return "STARTING";
    case STATE_RUNNING:      return "RUNNING";
    case STATE_STOPPING:     return "STOPPING";
    case STATE_DONE:         return "DONE";
    case STATE_ERROR:        return "ERROR";
    default:                 return "UNKNOWN";
  }
}

// =====================================================
// QUEUES, MUTEX & ATOMIC STATS
// =====================================================

QueueHandle_t sampleQueue = nullptr;
QueueHandle_t sdQueue = nullptr;
SemaphoreHandle_t i2cMutex = nullptr;
portMUX_TYPE statsMux = portMUX_INITIALIZER_UNLOCKED;

IMUSample windowBuffer[WINDOW_SIZE];

volatile bool recordingActive = false;
volatile bool samplerStopped = true;

volatile uint32_t droppedSamples = 0;
volatile uint32_t sensorReadErrors = 0;
volatile uint32_t droppedLogEvents = 0;
volatile uint32_t totalSamples = 0;
volatile uint32_t inferenceCount = 0;
volatile uint32_t correctPredCount = 0;
volatile uint32_t incorrectPredCount = 0;
volatile uint32_t matchedPredictions = 0;
volatile uint64_t sumInferenceTimeUs = 0;
volatile uint32_t maxInferenceTimeUs = 0;
volatile uint64_t sumEndToEndLatencyUs = 0;
volatile uint32_t maxEndToEndLatencyUs = 0;

uint32_t nextSampleIndex = 0;
uint32_t recordingStartUs = 0;
uint32_t prevSampleTimestampUs = 0;
int windowCount = 0;

SystemStats getStatsSnapshot() {
  SystemStats snap = {};
  portENTER_CRITICAL(&statsMux);
  snap.totalSamples = totalSamples;
  snap.inferenceCount = inferenceCount;
  snap.correctPredCount = correctPredCount;
  snap.incorrectPredCount = incorrectPredCount;
  snap.matchedPredictions = matchedPredictions;
  snap.droppedSamples = droppedSamples;
  snap.sensorReadErrors = sensorReadErrors;
  snap.droppedLogEvents = droppedLogEvents;
  snap.sumInferenceTimeUs = sumInferenceTimeUs;
  snap.maxInferenceTimeUs = maxInferenceTimeUs;
  snap.sumEndToEndLatencyUs = sumEndToEndLatencyUs;
  snap.maxEndToEndLatencyUs = maxEndToEndLatencyUs;
  portEXIT_CRITICAL(&statsMux);
  return snap;
}

void incSensorReadErrors() {
  portENTER_CRITICAL(&statsMux);
  sensorReadErrors++;
  portEXIT_CRITICAL(&statsMux);
}

void incDroppedSamples() {
  portENTER_CRITICAL(&statsMux);
  droppedSamples++;
  portEXIT_CRITICAL(&statsMux);
}

void incDroppedLogEvents() {
  portENTER_CRITICAL(&statsMux);
  droppedLogEvents++;
  portEXIT_CRITICAL(&statsMux);
}

void incTotalSamples() {
  portENTER_CRITICAL(&statsMux);
  totalSamples++;
  portEXIT_CRITICAL(&statsMux);
}

void recordInferenceStats(uint8_t pred, uint8_t match, uint32_t infUs, uint32_t e2eUs) {
  portENTER_CRITICAL(&statsMux);
  inferenceCount++;
  if (pred == 1) incorrectPredCount++;
  else correctPredCount++;
  if (match) matchedPredictions++;
  sumInferenceTimeUs += infUs;
  if (infUs > maxInferenceTimeUs) maxInferenceTimeUs = infUs;
  sumEndToEndLatencyUs += e2eUs;
  if (e2eUs > maxEndToEndLatencyUs) maxEndToEndLatencyUs = e2eUs;
  portEXIT_CRITICAL(&statsMux);
}

// =====================================================
// INFERENCE RESULT & TASK/SD/BLYNK GLOBALS
// =====================================================

volatile float latestProbability = 0.0f;
volatile float latestConfidence = 0.0f;
volatile uint8_t latestPrediction = 0;
volatile uint32_t latestInferenceTimeUs = 0;
volatile uint32_t latestEndToEndLatencyUs = 0;
volatile bool hasPrediction = false;

static constexpr uint16_t SAMPLE_QUEUE_LENGTH = 100;
static constexpr uint16_t SD_QUEUE_LENGTH = 64;

static constexpr uint32_t WRITER_TASK_STACK = 3584;
static constexpr uint32_t SENSOR_TASK_STACK = 2560;
static constexpr uint32_t INFERENCE_TASK_STACK = 6144;

File sensorFile;
File inferenceFile;
bool sensorFileOpen = false;
bool inferenceFileOpen = false;

volatile bool writerReady = false;
volatile bool writerFinished = false;
volatile bool writerError = false;
bool stopEventQueued = false;

char testID[12] = "T0001";
char sensorFilename[24] = "";
char inferenceFilename[24] = "";

TaskHandle_t sensorTaskHandle = nullptr;
TaskHandle_t inferenceTaskHandle = nullptr;
TaskHandle_t writerTaskHandle = nullptr;

volatile bool commandStart = false;
volatile bool commandStop = false;
volatile bool commandConfirmMenu = false;

uint32_t lastBlynkReconnectMs = 0;
static constexpr uint32_t BLYNK_RECONNECT_INTERVAL_MS = 10000;
static constexpr uint32_t BLYNK_CONNECT_TIMEOUT_MS = 1500;

bool oledActive = false;
uint32_t lastOLEDUpdateMs = 0;
static constexpr uint32_t OLED_REFRESH_MS = 500;

// =====================================================
// MPU REGISTER & INIT FUNCTIONS
// =====================================================

bool writeMPURegister(uint8_t reg, uint8_t value) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);
  Wire.write(value);
  return Wire.endTransmission() == 0;
}

bool readMPURegister(uint8_t reg, uint8_t& value) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom((uint8_t)MPU_ADDR, (uint8_t)1) != 1) return false;
  value = Wire.read();
  return true;
}

bool initializeMPU() {
  Serial.println("\n=== MPU INITIALIZATION ===");
  uint8_t identity = 0;
  if (!readMPURegister(WHO_AM_I_REG, identity)) {
    Serial.println("[ERROR] WHO_AM_I read failed.");
    return false;
  }
  Serial.printf("WHO_AM_I: 0x%02X\n", identity);
  if (identity != 0x68 && identity != 0x70) {
    Serial.println("[ERROR] Unsupported MPU.");
    return false;
  }
  if (!writeMPURegister(PWR_MGMT_1, 0x00)) return false;
  delay(100);
  if (!writeMPURegister(CONFIG_REG, 0x03)) return false;
  if (!writeMPURegister(GYRO_CONFIG, 0x08)) return false;
  if (!writeMPURegister(ACCEL_CONFIG, 0x00)) return false;
  if (!writeMPURegister(SMPLRT_DIV, 19)) return false;
  delay(50);

  uint8_t gyroConfig = 0, accelConfig = 0, sampleRate = 0, dlpfConfig = 0;
  if (!readMPURegister(GYRO_CONFIG, gyroConfig)) return false;
  if (!readMPURegister(ACCEL_CONFIG, accelConfig)) return false;
  if (!readMPURegister(SMPLRT_DIV, sampleRate)) return false;
  if (!readMPURegister(CONFIG_REG, dlpfConfig)) return false;

  if ((gyroConfig & 0x18) != 0x08 || (accelConfig & 0x18) != 0x00 ||
      sampleRate != 19 || (dlpfConfig & 0x07) != 0x03) {
    return false;
  }

  Serial.println("[OK] MPU configuration verified (+/-2g, +/-500dps, 50Hz).");
  return true;
}

// =====================================================
// MODEL INITIALIZATION (CNN-LSTM INT8)
// =====================================================

bool registerOperators() {
  if (resolver.AddAdd() != kTfLiteOk) return false;
  if (resolver.AddConv2D() != kTfLiteOk) return false;
  if (resolver.AddFullyConnected() != kTfLiteOk) return false;
  if (resolver.AddLogistic() != kTfLiteOk) return false;
  if (resolver.AddMaxPool2D() != kTfLiteOk) return false;
  if (resolver.AddMul() != kTfLiteOk) return false;
  if (resolver.AddReshape() != kTfLiteOk) return false;
  if (resolver.AddStridedSlice() != kTfLiteOk) return false;
  if (resolver.AddUnidirectionalSequenceLSTM() != kTfLiteOk) return false;
  return true;
}

bool initializeModel() {
  Serial.println("\n=== MODEL INITIALIZATION (CNN-LSTM) ===");
  Serial.printf("[MEMORY] Free heap before model init: %u bytes\n", (unsigned int)ESP.getFreeHeap());

  model = tflite::GetModel(g_model);
  if (model == nullptr || model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("[ERROR] Model null or schema mismatch.");
    return false;
  }
  if (!registerOperators()) {
    Serial.println("[ERROR] Operator registration failed.");
    return false;
  }

  static tflite::MicroInterpreter staticInterpreter(
    model, resolver, tensor_arena, TENSOR_ARENA_SIZE
  );
  interpreter = &staticInterpreter;

  if (interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("[ERROR] AllocateTensors failed.");
    return false;
  }

  arenaUsedBytes = interpreter->arena_used_bytes();
  Serial.printf(
    "[FOOTPRINT] Model_Flash=%u bytes | Arena_Used=%u / %u bytes | Free_Heap=%u bytes | Min_Free_Heap=%u bytes\n",
    (unsigned int)g_model_len,
    (unsigned int)arenaUsedBytes,
    (unsigned int)TENSOR_ARENA_SIZE,
    (unsigned int)ESP.getFreeHeap(),
    (unsigned int)ESP.getMinFreeHeap()
  );

  input = interpreter->input(0);
  output = interpreter->output(0);
  if (input == nullptr || output == nullptr) return false;
  if (input->type != kTfLiteInt8 || output->type != kTfLiteInt8) return false;

  if (
    input->dims->size != 3 ||
    input->dims->data[0] != 1 ||
    input->dims->data[1] != WINDOW_SIZE ||
    input->dims->data[2] != FEATURE_COUNT ||
    input->bytes != WINDOW_SIZE * FEATURE_COUNT ||
    output->bytes < 1
  ) {
    return false;
  }

  if (
    fabsf(input->params.scale - INPUT_SCALE) > 0.00001f ||
    input->params.zero_point != INPUT_ZERO_POINT ||
    fabsf(output->params.scale - OUTPUT_SCALE) > 0.00001f ||
    output->params.zero_point != OUTPUT_ZERO_POINT
  ) {
    return false;
  }

  Serial.println("[OK] INT8 CNN-LSTM model initialized.");
  return true;
}

// =====================================================
// MPU DATA READING
// =====================================================

bool readMPU(IMUSample& sample) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(ACCEL_XOUT_H);
  if (Wire.endTransmission(false) != 0) return false;

  if (Wire.requestFrom((uint8_t)MPU_ADDR, (uint8_t)14) != 14) {
    while (Wire.available()) Wire.read();
    return false;
  }

  int16_t rawAX = (int16_t)(((uint16_t)Wire.read() << 8) | Wire.read());
  int16_t rawAY = (int16_t)(((uint16_t)Wire.read() << 8) | Wire.read());
  int16_t rawAZ = (int16_t)(((uint16_t)Wire.read() << 8) | Wire.read());
  Wire.read();
  Wire.read();
  int16_t rawGX = (int16_t)(((uint16_t)Wire.read() << 8) | Wire.read());
  int16_t rawGY = (int16_t)(((uint16_t)Wire.read() << 8) | Wire.read());
  int16_t rawGZ = (int16_t)(((uint16_t)Wire.read() << 8) | Wire.read());

  sample.values[0] = rawAX / ACCEL_SENSITIVITY;
  sample.values[1] = rawAY / ACCEL_SENSITIVITY;
  sample.values[2] = rawAZ / ACCEL_SENSITIVITY;
  sample.values[3] = rawGX / GYRO_SENSITIVITY;
  sample.values[4] = rawGY / GYRO_SENSITIVITY;
  sample.values[5] = rawGZ / GYRO_SENSITIVITY;
  sample.errorCode = ERR_NONE;
  return true;
}

// =====================================================
// MICROSD & LOGGING HELPERS
// =====================================================

bool initializeSDCard() {
  Serial.println("\n=== MICROSD INITIALIZATION ===");
  SPI.begin(SPI_SCK_PIN, SPI_MISO_PIN, SPI_MOSI_PIN, SD_CS_PIN);
  if (!SD.begin(SD_CS_PIN, SPI, 4000000)) {
    Serial.println("[ERROR] SD initialization failed.");
    return false;
  }
  if (SD.cardType() == CARD_NONE) {
    Serial.println("[ERROR] No SD card detected.");
    return false;
  }
  Serial.println("[OK] MicroSD initialized.");
  return true;
}

bool createTestFiles() {
  for (uint16_t number = 1; number <= 9999; number++) {
    snprintf(testID, sizeof(testID), "T%04u", number);
    snprintf(sensorFilename, sizeof(sensorFilename), "/T%04uS.CSV", number);
    snprintf(inferenceFilename, sizeof(inferenceFilename), "/T%04uI.CSV", number);
    if (!SD.exists(sensorFilename) && !SD.exists(inferenceFilename)) {
      Serial.printf("[SD] New test: %s\n", testID);
      return true;
    }
  }
  return false;
}

bool enqueueLogEvent(const LogEvent& event) {
  if (xQueueSend(sdQueue, &event, 0) == pdTRUE) {
    return true;
  }
  incDroppedLogEvents();
  return false;
}

// =====================================================
// SD WRITER TASK
// =====================================================

void writerTask(void* parameter) {
  LogEvent event;
  for (;;) {
    if (xQueueReceive(sdQueue, &event, portMAX_DELAY) != pdTRUE) continue;

    if (event.type == LOG_START) {
      if (sensorFileOpen) { sensorFile.close(); sensorFileOpen = false; }
      if (inferenceFileOpen) { inferenceFile.close(); inferenceFileOpen = false; }

      sensorFile = SD.open(sensorFilename, FILE_WRITE);
      inferenceFile = SD.open(inferenceFilename, FILE_WRITE);
      sensorFileOpen = (bool)sensorFile;
      inferenceFileOpen = (bool)inferenceFile;

      if (!sensorFileOpen || !inferenceFileOpen) {
        writerError = true;
        if (sensorFileOpen) { sensorFile.close(); sensorFileOpen = false; }
        if (inferenceFileOpen) { inferenceFile.close(); inferenceFileOpen = false; }
        continue;
      }

      sensorFile.println(
        "Model_Arch,Test_ID,Test_Condition,Sample_Index,"
        "Timestamp_us,Elapsed_us,Sample_Delta_us,"
        "Accel_X_g,Accel_Y_g,Accel_Z_g,"
        "Gyro_X_dps,Gyro_Y_dps,Gyro_Z_dps,Read_Error_Code"
      );

      inferenceFile.println(
        "Model_Arch,Test_ID,Test_Condition,Ground_Truth,Ground_Truth_Label,"
        "Inference_ID,Window_Start_Sample,Window_End_Sample,"
        "Timestamp_ms,Probability_Incorrect,"
        "Predicted_Label,Prediction_Match,"
        "Inference_Time_us,End_to_End_Latency_us,"
        "Model_Size_Bytes,Arena_Used_Bytes,Free_Heap_Bytes,Min_Free_Heap_Bytes,"
        "Dropped_Samples,Sensor_Read_Errors,Dropped_Log_Events"
      );

      sensorFile.flush();
      inferenceFile.flush();

      if (sensorFile.getWriteError() != 0 || inferenceFile.getWriteError() != 0) {
        writerError = true;
        sensorFile.close();
        inferenceFile.close();
        sensorFileOpen = false;
        inferenceFileOpen = false;
        continue;
      }

      writerReady = true;
      Serial.println("[SD] CSV files opened.");
      continue;
    }

    if (event.type == LOG_SAMPLE) {
      if (!sensorFileOpen) {
        incDroppedLogEvents();
        continue;
      }
      sensorFile.print(MODEL_ARCH_NAME);
      sensorFile.print(',');
      sensorFile.print(testID);
      sensorFile.print(',');
      sensorFile.print(testConditions[activeCondition]);
      sensorFile.print(',');
      sensorFile.print(event.sample.sampleIndex);
      sensorFile.print(',');
      sensorFile.print(event.sample.timestampUs);
      sensorFile.print(',');
      sensorFile.print(event.sample.elapsedUs);
      sensorFile.print(',');
      sensorFile.print(event.sample.sampleDeltaUs);
      sensorFile.print(',');
      for (int i = 0; i < FEATURE_COUNT; i++) {
        sensorFile.print(event.sample.values[i], 6);
        sensorFile.print(',');
      }
      sensorFile.println((uint16_t)event.sample.errorCode);
      if (sensorFile.getWriteError() != 0) writerError = true;
      continue;
    }

    if (event.type == LOG_INFERENCE) {
      if (!inferenceFileOpen) {
        incDroppedLogEvents();
        continue;
      }
      inferenceFile.print(MODEL_ARCH_NAME);
      inferenceFile.print(',');
      inferenceFile.print(testID);
      inferenceFile.print(',');
      inferenceFile.print(testConditions[activeCondition]);
      inferenceFile.print(',');
      inferenceFile.print(groundTruthName(event.groundTruth));
      inferenceFile.print(',');
      inferenceFile.print((uint8_t)event.groundTruth);
      inferenceFile.print(',');
      inferenceFile.print(event.inferenceId);
      inferenceFile.print(',');
      inferenceFile.print(event.windowStartSample);
      inferenceFile.print(',');
      inferenceFile.print(event.windowEndSample);
      inferenceFile.print(',');
      inferenceFile.print(event.inferenceTimestampMs);
      inferenceFile.print(',');
      inferenceFile.print(event.probabilityIncorrect, 6);
      inferenceFile.print(',');
      inferenceFile.print(event.prediction == 1 ? "INCORRECT" : "CORRECT");
      inferenceFile.print(',');
      inferenceFile.print(event.predictionMatch);
      inferenceFile.print(',');
      inferenceFile.print(event.inferenceTimeUs);
      inferenceFile.print(',');
      inferenceFile.print(event.endToEndLatencyUs);
      inferenceFile.print(',');
      inferenceFile.print((unsigned long)g_model_len);
      inferenceFile.print(',');
      inferenceFile.print((unsigned long)arenaUsedBytes);
      inferenceFile.print(',');
      inferenceFile.print(event.freeHeapBytes);
      inferenceFile.print(',');
      inferenceFile.print(event.minFreeHeapBytes);
      inferenceFile.print(',');
      inferenceFile.print(event.snapDroppedSamples);
      inferenceFile.print(',');
      inferenceFile.print(event.snapSensorReadErrors);
      inferenceFile.print(',');
      inferenceFile.println(event.snapDroppedLogEvents);
      if (inferenceFile.getWriteError() != 0) writerError = true;
      continue;
    }

    if (event.type == LOG_STOP) {
      if (sensorFileOpen) {
        sensorFile.flush();
        if (sensorFile.getWriteError() != 0) writerError = true;
        sensorFile.close();
        sensorFileOpen = false;
      }
      if (inferenceFileOpen) {
        inferenceFile.flush();
        if (inferenceFile.getWriteError() != 0) writerError = true;
        inferenceFile.close();
        inferenceFileOpen = false;
      }
      writerFinished = true;
      Serial.println("[SD] CSV files finalized.");
      continue;
    }
  }
}

// =====================================================
// SENSOR TASK (50 Hz)
// =====================================================

void sensorTask(void* parameter) {
  TickType_t lastWakeTime = xTaskGetTickCount();
  const TickType_t samplePeriod = pdMS_TO_TICKS(SAMPLE_INTERVAL_MS);
  Serial.println("[SENSOR TASK] Started.");

  for (;;) {
    vTaskDelayUntil(&lastWakeTime, samplePeriod);

    if (!recordingActive) {
      samplerStopped = true;
      continue;
    }
    samplerStopped = false;

    IMUSample sample = {};
    bool mutexOK = (xSemaphoreTake(i2cMutex, pdMS_TO_TICKS(15)) == pdTRUE);
    if (!mutexOK) {
      incSensorReadErrors();
      Serial.println("[WARN][SENSOR] I2C mutex timeout");
      continue;
    }

    bool readOK = readMPU(sample);
    xSemaphoreGive(i2cMutex);

    if (!readOK) {
      incSensorReadErrors();
      Serial.println("[WARN][SENSOR] MPU read fail");
      continue;
    }

    uint32_t nowUs = micros();
    sample.sampleIndex = nextSampleIndex++;
    sample.timestampUs = nowUs;
    sample.elapsedUs = nowUs - recordingStartUs;
    sample.sampleDeltaUs = (sample.sampleIndex == 0) ? 0 : (nowUs - prevSampleTimestampUs);
    prevSampleTimestampUs = nowUs;

    if (xQueueSend(sampleQueue, &sample, 0) == pdTRUE) {
      incTotalSamples();
    } else {
      incDroppedSamples();
    }
  }
}

// =====================================================
// MODEL INFERENCE & INFERENCE TASK (Window 100, Stride 50)
// =====================================================

bool runModelInference(float& probability, uint32_t& inferenceTime) {
  for (int t = 0; t < WINDOW_SIZE; t++) {
    for (int f = 0; f < FEATURE_COUNT; f++) {
      float val = windowBuffer[t].values[f];
      if (!isfinite(val)) val = scaler_mean[f];

      float normalized = (val - scaler_mean[f]) / scaler_std[f];
      int32_t quantized = (int32_t)lrintf(normalized / input->params.scale) + input->params.zero_point;
      quantized = constrain(quantized, -128, 127);
      input->data.int8[t * FEATURE_COUNT + f] = (int8_t)quantized;
    }
  }

  uint32_t startTime = micros();
  TfLiteStatus status = interpreter->Invoke();
  inferenceTime = micros() - startTime;

  if (status != kTfLiteOk) {
    Serial.println("[ERROR] Inference failed.");
    return false;
  }

  const int8_t quantizedOutput = output->data.int8[0];
  probability = (
    static_cast<float>(quantizedOutput) -
    static_cast<float>(output->params.zero_point)
  ) * output->params.scale;
  probability = constrain(probability, 0.0f, 1.0f);
  return true;
}

void inferenceTask(void* parameter) {
  Serial.println("[INFERENCE TASK] Started.");
  IMUSample sample;

  for (;;) {
    if (xQueueReceive(sampleQueue, &sample, portMAX_DELAY) != pdTRUE) continue;

    if (sample.stopMarker) {
      LogEvent stopEvent = {};
      stopEvent.type = LOG_STOP;
      while (xQueueSend(sdQueue, &stopEvent, 0) != pdTRUE) {
        vTaskDelay(pdMS_TO_TICKS(10));
      }
      Serial.println("[INFERENCE] All samples processed.");
      continue;
    }

    LogEvent sampleEvent = {};
    sampleEvent.type = LOG_SAMPLE;
    sampleEvent.sample = sample;
    enqueueLogEvent(sampleEvent);

    if (windowCount < WINDOW_SIZE) {
      windowBuffer[windowCount] = sample;
      windowCount++;
    }

    if (windowCount == WINDOW_SIZE) {
      float probability = 0.0f;
      uint32_t inferenceTime = 0;

      if (runModelInference(probability, inferenceTime)) {
        uint32_t nowUs = micros();
        uint32_t e2eLatencyUs = nowUs - windowBuffer[WINDOW_SIZE - 1].timestampUs;
        uint8_t prediction = probability >= CLASSIFICATION_THRESHOLD ? 1 : 0;
        uint8_t groundTruth = conditionToGroundTruth(activeCondition);
        uint8_t predictionMatch = prediction == groundTruth ? 1 : 0;
        float confidence = prediction == 1 ? probability : (1.0f - probability);

        recordInferenceStats(prediction, predictionMatch, inferenceTime, e2eLatencyUs);
        SystemStats snap = getStatsSnapshot();

        latestProbability = probability;
        latestConfidence = confidence;
        latestPrediction = prediction;
        latestInferenceTimeUs = inferenceTime;
        latestEndToEndLatencyUs = e2eLatencyUs;
        hasPrediction = true;

        LogEvent inferenceEvent = {};
        inferenceEvent.type = LOG_INFERENCE;
        inferenceEvent.inferenceId = snap.inferenceCount;
        inferenceEvent.windowStartSample = windowBuffer[0].sampleIndex;
        inferenceEvent.windowEndSample = windowBuffer[WINDOW_SIZE - 1].sampleIndex;
        inferenceEvent.inferenceTimestampMs = (uint32_t)((nowUs - recordingStartUs) / 1000UL);
        inferenceEvent.probabilityIncorrect = probability;
        inferenceEvent.inferenceTimeUs = inferenceTime;
        inferenceEvent.endToEndLatencyUs = e2eLatencyUs;
        inferenceEvent.groundTruth = groundTruth;
        inferenceEvent.prediction = prediction;
        inferenceEvent.predictionMatch = predictionMatch;
        inferenceEvent.freeHeapBytes = (uint32_t)ESP.getFreeHeap();
        inferenceEvent.minFreeHeapBytes = (uint32_t)ESP.getMinFreeHeap();
        inferenceEvent.snapDroppedSamples = snap.droppedSamples;
        inferenceEvent.snapSensorReadErrors = snap.sensorReadErrors;
        inferenceEvent.snapDroppedLogEvents = snap.droppedLogEvents;

        enqueueLogEvent(inferenceEvent);

        Serial.printf(
          "[INF #%lu] W=[%lu..%lu] GT=%s P_INC=%.4f PRED=%s MATCH=%u INF=%lu us E2E=%lu us\n",
          (unsigned long)snap.inferenceCount,
          (unsigned long)inferenceEvent.windowStartSample,
          (unsigned long)inferenceEvent.windowEndSample,
          groundTruthName(groundTruth),
          probability,
          prediction == 1 ? "INCORRECT" : "CORRECT",
          predictionMatch,
          (unsigned long)inferenceTime,
          (unsigned long)e2eLatencyUs
        );
      }

      memmove(
        &windowBuffer[0],
        &windowBuffer[WINDOW_STRIDE],
        WINDOW_STRIDE * sizeof(IMUSample)
      );
      windowCount = WINDOW_STRIDE;
    }
  }
}

// =====================================================
// CLASSIFICATION CONTROL & OLED (128x32 RINGKAS) & BLYNK
// =====================================================

void buildSessionSummaryLines(const SystemStats& snap) {
  float meanInfMs = snap.inferenceCount > 0
    ? ((float)snap.sumInferenceTimeUs / snap.inferenceCount / 1000.0f)
    : 0.0f;

  if (snap.inferenceCount == 0) {
    snprintf(summaryFormLine, sizeof(summaryFormLine), "FORM: NO DATA");
  } else {
    float correctPct = 100.0f * snap.correctPredCount / snap.inferenceCount;
    if (correctPct >= 70.0f) {
      snprintf(summaryFormLine, sizeof(summaryFormLine), "FORM: GOOD (%.0f%%)", correctPct);
    } else if (correctPct >= 40.0f) {
      snprintf(summaryFormLine, sizeof(summaryFormLine), "FORM: MIXED (%.0f%%)", correctPct);
    } else {
      snprintf(summaryFormLine, sizeof(summaryFormLine), "FORM: POOR (%.0f%%)", correctPct);
    }
  }

  bool isOverload =
    (meanInfMs > OVERLOAD_INF_MS_THRESHOLD) ||
    (snap.droppedSamples > 0) ||
    (snap.droppedLogEvents > 0);

  if (isOverload) {
    snprintf(summarySysLine, sizeof(summarySysLine), "SYS: OVERLOAD (%.0fms)", meanInfMs);
  } else {
    snprintf(summarySysLine, sizeof(summarySysLine), "SYS: EFF (%.0fms)", meanInfMs);
  }
}

void updateOLED() {
  if (!oledActive || i2cMutex == nullptr) return;
  if (xSemaphoreTake(i2cMutex, pdMS_TO_TICKS(10)) != pdTRUE) return;

  display.clearDisplay();
  display.setTextColor(SSD1306_WHITE);
  display.setTextSize(1);
  display.setCursor(0, 0);

  if (currentState == STATE_INITIALIZING) {
    display.println("OHP TINYML");
    display.println("BOOTING...");
  } else if (currentState == STATE_READY) {
    display.println("OHP TINYML | READY");
    display.println("OPT: START");
    display.print("COND: ");
    display.println(testConditions[selectedCondition]);
    display.print("SD:OK ");
    display.println(Blynk.connected() ? "BLK:OK" : "BLK:OFF");
  } else if (currentState == STATE_STARTING) {
    display.println("OHP TINYML | START");
    display.print("FILE: ");
    display.println(testID);
  } else if (currentState == STATE_RUNNING) {
    display.print("RUN ");
    display.println(testID);
    display.print("FORM: ");
    if (!hasPrediction) {
      display.println("WAIT...");
    } else {
      display.println(latestPrediction == 1 ? "INCORRECT" : "CORRECT");
    }
    display.print("C:");
    display.print(latestConfidence * 100.0f, 0);
    display.print("% I:");
    display.print(latestInferenceTimeUs / 1000.0f, 0);
    display.println("ms");
  } else if (currentState == STATE_STOPPING) {
    display.println("OHP TINYML | STOP");
    display.println("SAVING CSV...");
  } else if (currentState == STATE_DONE) {
    display.print("DONE ");
    display.println(testID);
    display.println(summaryFormLine);
    display.println(summarySysLine);
    display.println("V17 -> MAIN MENU");
  } else if (currentState == STATE_ERROR) {
    display.println("SYS ERROR");
    display.println(errorMessage);
  }

  display.display();
  xSemaphoreGive(i2cMutex);
}

bool startClassification() {
  if (currentState != STATE_READY) return false;
  if (writerError) {
    snprintf(errorMessage, sizeof(errorMessage), "SD WRITER ERROR");
    currentState = STATE_ERROR;
    return false;
  }
  if (!createTestFiles()) {
    snprintf(errorMessage, sizeof(errorMessage), "FILE NAME ERROR");
    currentState = STATE_ERROR;
    return false;
  }

  activeCondition = selectedCondition;
  portENTER_CRITICAL(&statsMux);
  droppedSamples = 0;
  sensorReadErrors = 0;
  droppedLogEvents = 0;
  totalSamples = 0;
  inferenceCount = 0;
  correctPredCount = 0;
  incorrectPredCount = 0;
  matchedPredictions = 0;
  sumInferenceTimeUs = 0;
  maxInferenceTimeUs = 0;
  sumEndToEndLatencyUs = 0;
  maxEndToEndLatencyUs = 0;
  portEXIT_CRITICAL(&statsMux);

  nextSampleIndex = 0;
  prevSampleTimestampUs = 0;
  windowCount = 0;
  hasPrediction = false;
  latestProbability = 0.0f;
  latestConfidence = 0.0f;
  latestPrediction = 0;
  latestInferenceTimeUs = 0;
  latestEndToEndLatencyUs = 0;
  writerReady = false;
  writerFinished = false;
  writerError = false;
  stopEventQueued = false;
  currentState = STATE_STARTING;

  xQueueReset(sampleQueue);
  xQueueReset(sdQueue);

  LogEvent startEvent = {};
  startEvent.type = LOG_START;
  if (xQueueSend(sdQueue, &startEvent, pdMS_TO_TICKS(1000)) != pdTRUE) {
    snprintf(errorMessage, sizeof(errorMessage), "SD QUEUE ERROR");
    currentState = STATE_ERROR;
    return false;
  }

  Serial.printf("[SYSTEM] Starting classification. Condition: %s\n", testConditions[activeCondition]);
  return true;
}

void serviceStopClassification() {
  if (currentState != STATE_STOPPING || !samplerStopped) return;

  if (!stopEventQueued) {
    IMUSample marker = {};
    marker.stopMarker = true;
    if (xQueueSend(sampleQueue, &marker, 0) == pdTRUE) {
      stopEventQueued = true;
      Serial.println("[SYSTEM] Stop marker queued.");
    }
    return;
  }

  if (writerFinished) {
    SystemStats snap = getStatsSnapshot();
    buildSessionSummaryLines(snap);

    float sessionAcc = snap.inferenceCount > 0 ? (100.0f * snap.matchedPredictions / snap.inferenceCount) : 0.0f;
    float meanInfMs = snap.inferenceCount > 0 ? ((float)snap.sumInferenceTimeUs / snap.inferenceCount / 1000.0f) : 0.0f;
    float maxInfMs = snap.maxInferenceTimeUs / 1000.0f;
    float meanE2EMs = snap.inferenceCount > 0 ? ((float)snap.sumEndToEndLatencyUs / snap.inferenceCount / 1000.0f) : 0.0f;
    float maxE2EMs = snap.maxEndToEndLatencyUs / 1000.0f;
    uint32_t attemptedSamples = snap.totalSamples + snap.droppedSamples + snap.sensorReadErrors;
    float dropRatePct = (snap.totalSamples + snap.droppedSamples) > 0
      ? (100.0f * snap.droppedSamples / (snap.totalSamples + snap.droppedSamples)) : 0.0f;
    float errRatePct = attemptedSamples > 0
      ? (100.0f * snap.sensorReadErrors / attemptedSamples) : 0.0f;

    if (writerError || snap.droppedLogEvents > 0) {
      Serial.println("[WARNING] CSV may be incomplete. Check SD/log counters.");
    } else {
      Serial.println("[SYSTEM] CSV saved successfully.");
    }

    Serial.println("================ SESSION BENCHMARK SUMMARY ================");
    Serial.printf("Model: %s | Test_ID: %s | Condition: %s\n", MODEL_ARCH_NAME, testID, testConditions[activeCondition]);
    Serial.printf("OLED Summary  : %s | %s\n", summaryFormLine, summarySysLine);
    Serial.printf("Form Counts   : CORRECT=%lu | INCORRECT=%lu | Match=%lu/%lu (%.2f%%)\n",
      (unsigned long)snap.correctPredCount,
      (unsigned long)snap.incorrectPredCount,
      (unsigned long)snap.matchedPredictions,
      (unsigned long)snap.inferenceCount,
      sessionAcc
    );
    Serial.printf("Flash & RAM   : Model_Size=%u B | Arena_Used=%u B | Min_Free_Heap=%u B\n",
      (unsigned int)g_model_len,
      (unsigned int)arenaUsedBytes,
      (unsigned int)ESP.getMinFreeHeap()
    );
    Serial.printf("Latency       : Inf_Mean=%.3f ms (Max=%.3f ms) | E2E_Mean=%.3f ms (Max=%.3f ms)\n",
      meanInfMs, maxInfMs, meanE2EMs, maxE2EMs
    );
    Serial.printf("Reliability   : Samples=%lu | Drop=%lu (%.3f%%) | Sensor_Err=%lu (%.3f%%) | Log_Drop=%lu\n",
      (unsigned long)snap.totalSamples,
      (unsigned long)snap.droppedSamples,
      dropRatePct,
      (unsigned long)snap.sensorReadErrors,
      errRatePct,
      (unsigned long)snap.droppedLogEvents
    );
    Serial.println("===========================================================");

    stopEventQueued = false;
    currentState = STATE_DONE;
    updateOLED();
  }
}

BLYNK_WRITE(V0) { if (param.asInt() == 1) commandStart = true; }
BLYNK_WRITE(V1) { if (param.asInt() == 1) commandStop = true; }
BLYNK_WRITE(V2) {
  int value = param.asInt();
  if ((currentState == STATE_READY || currentState == STATE_DONE) &&
      value >= 0 && value < NUM_TEST_CONDITIONS) {
    selectedCondition = (uint8_t)value;
    Serial.printf("[BLYNK] Condition: %s\n", testConditions[selectedCondition]);
    if (currentState == STATE_READY) updateOLED();
  }
}
BLYNK_WRITE(V17) {
  if (param.asInt() == 1) commandConfirmMenu = true;
}
BLYNK_CONNECTED() {
  Blynk.virtualWrite(V2, selectedCondition);
  Serial.println("[BLYNK] Connected.");
}

void processBlynkCommands() {
  if (commandConfirmMenu) {
    commandConfirmMenu = false;
    if (currentState == STATE_DONE) {
      currentState = STATE_READY;
      Serial.println("[SYSTEM] Returned from DONE summary to READY main menu.");
      updateOLED();
    }
  }
  if (commandStart) {
    commandStart = false;
    if (currentState == STATE_READY) {
      startClassification();
    }
  }
  if (commandStop) {
    commandStop = false;
    if (currentState == STATE_RUNNING) {
      recordingActive = false;
      currentState = STATE_STOPPING;
      Serial.println("[SYSTEM] Stop requested.");
      updateOLED();
    }
  }
  if (currentState == STATE_STARTING) {
    if (writerError) {
      snprintf(errorMessage, sizeof(errorMessage), "SD OPEN ERROR");
      currentState = STATE_ERROR;
      updateOLED();
    } else if (writerReady) {
      recordingStartUs = micros();
      prevSampleTimestampUs = recordingStartUs;
      samplerStopped = false;
      currentState = STATE_RUNNING;
      recordingActive = true;
      Serial.println("[SYSTEM] Classification RUNNING.");
      updateOLED();
    }
  }
}

void publishBlynkStatus() {
  if (!Blynk.connected()) return;
  SystemStats snap = getStatsSnapshot();

  Blynk.virtualWrite(V3, stateName(currentState));
  Blynk.virtualWrite(V4, hasPrediction ? (latestPrediction == 1 ? "INCORRECT" : "CORRECT") : "WAITING");
  Blynk.virtualWrite(V5, latestConfidence * 100.0f);
  Blynk.virtualWrite(V6, latestProbability * 100.0f);
  Blynk.virtualWrite(V7, latestInferenceTimeUs / 1000.0f);
  Blynk.virtualWrite(V8, snap.inferenceCount);
  Blynk.virtualWrite(V9, snap.droppedSamples);
  Blynk.virtualWrite(V10, snap.sensorReadErrors);
  Blynk.virtualWrite(V11, snap.droppedLogEvents);
  Blynk.virtualWrite(V12, testID);
  Blynk.virtualWrite(V13, WiFi.status() == WL_CONNECTED ? "CONNECTED" : "DISCONNECTED");
}

void serviceNetwork() {
  if (WiFi.status() != WL_CONNECTED) {
    static uint32_t lastWifiLogMs = 0;
    const uint32_t now = millis();
    if (now - lastWifiLogMs >= 5000) {
      lastWifiLogMs = now;
      Serial.printf("[WiFi] Waiting connection... status=%d | freeHeap=%u\n", WiFi.status(), (unsigned int)ESP.getFreeHeap());
    }
    return;
  }
  if (Blynk.connected()) {
    Blynk.run();
    return;
  }
  const uint32_t now = millis();
  if (now - lastBlynkReconnectMs >= BLYNK_RECONNECT_INTERVAL_MS) {
    lastBlynkReconnectMs = now;
    Serial.printf("[Blynk] Connecting... IP=%s | freeHeap=%u\n", WiFi.localIP().toString().c_str(), (unsigned int)ESP.getFreeHeap());
    Blynk.connect(BLYNK_CONNECT_TIMEOUT_MS);
  }
}

// =====================================================
// SETUP & LOOP
// =====================================================

void setup() {
  Serial.begin(115200);
  delay(1500);
  Serial.println("\n================================\n OHP TINYML CLASSIFICATION\n ESP32-C3 | CNN-LSTM INT8\n================================");
  Serial.printf("Free heap: %u bytes\n", (unsigned int)ESP.getFreeHeap());

  Wire.begin(I2C_SDA, I2C_SCL);
  Wire.setClock(400000);
  i2cMutex = xSemaphoreCreateMutex();
  if (i2cMutex == nullptr) {
    Serial.println("[FATAL] I2C mutex failed.");
    while (true) delay(1000);
  }

  oledActive = display.begin(SSD1306_SWITCHCAPVCC, OLED_ADDRESS);
  if (oledActive) {
    display.clearDisplay();
    display.setTextSize(1);
    display.setTextColor(SSD1306_WHITE);
    display.setCursor(0, 0);
    display.println("OHP TINYML");
    display.println("BOOTING...");
    display.display();
    Serial.println("[OK] OLED initialized.");
  } else {
    Serial.println("[WARNING] OLED unavailable.");
  }

  if (!initializeMPU()) { snprintf(errorMessage, sizeof(errorMessage), "MPU INIT ERROR"); currentState = STATE_ERROR; updateOLED(); while (true) delay(1000); }
  if (!initializeModel()) { snprintf(errorMessage, sizeof(errorMessage), "MODEL INIT ERROR"); currentState = STATE_ERROR; updateOLED(); while (true) delay(1000); }
  if (!initializeSDCard()) { snprintf(errorMessage, sizeof(errorMessage), "SD INIT ERROR"); currentState = STATE_ERROR; updateOLED(); while (true) delay(1000); }

  sampleQueue = xQueueCreate(SAMPLE_QUEUE_LENGTH, sizeof(IMUSample));
  sdQueue = xQueueCreate(SD_QUEUE_LENGTH, sizeof(LogEvent));
  if (sampleQueue == nullptr || sdQueue == nullptr) {
    snprintf(errorMessage, sizeof(errorMessage), "QUEUE INIT ERROR");
    currentState = STATE_ERROR;
    updateOLED();
    while (true) delay(1000);
  }

  if (
    xTaskCreate(writerTask, "SD_Writer", WRITER_TASK_STACK, nullptr, 2, &writerTaskHandle) != pdPASS ||
    xTaskCreate(sensorTask, "SensorTask", SENSOR_TASK_STACK, nullptr, 3, &sensorTaskHandle) != pdPASS ||
    xTaskCreate(inferenceTask, "InferenceTask", INFERENCE_TASK_STACK, nullptr, 1, &inferenceTaskHandle) != pdPASS
  ) {
    snprintf(errorMessage, sizeof(errorMessage), "TASK INIT ERROR");
    currentState = STATE_ERROR;
    updateOLED();
    while (true) delay(1000);
  }

  WiFi.mode(WIFI_STA);
  WiFi.setAutoReconnect(true);
  WiFi.persistent(false);
  WiFi.begin(wifiSSID, wifiPassword);
  Blynk.config(BLYNK_AUTH_TOKEN);
  blynkTimer.setInterval(1000L, publishBlynkStatus);

  currentState = STATE_READY;
  Serial.println("[SYSTEM] READY (50Hz, Window=100, Stride=50, Thresh=0.5)");
  updateOLED();
}

void loop() {
  serviceNetwork();
  if (Blynk.connected()) blynkTimer.run();
  processBlynkCommands();
  serviceStopClassification();

  if (millis() - lastOLEDUpdateMs >= OLED_REFRESH_MS) {
    lastOLEDUpdateMs = millis();
    updateOLED();
  }

  static uint32_t lastDiagnosticMs = 0;
  if (millis() - lastDiagnosticMs >= 2000) {
    lastDiagnosticMs = millis();
    SystemStats snap = getStatsSnapshot();
    Serial.printf(
      "[SYSTEM] STATE=%s | SAMPLES=%lu | INFERENCES=%lu | DROP=%lu | SENSOR_ERR=%lu | LOG_DROP=%lu | BLYNK=%s | HEAP=%u | MIN_HEAP=%u\n",
      stateName(currentState),
      (unsigned long)snap.totalSamples,
      (unsigned long)snap.inferenceCount,
      (unsigned long)snap.droppedSamples,
      (unsigned long)snap.sensorReadErrors,
      (unsigned long)snap.droppedLogEvents,
      Blynk.connected() ? "ONLINE" : "OFFLINE",
      (unsigned int)ESP.getFreeHeap(),
      (unsigned int)ESP.getMinFreeHeap()
    );
  }

  vTaskDelay(pdMS_TO_TICKS(1));
}