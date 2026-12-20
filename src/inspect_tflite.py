
from pathlib import Path
import tensorflow as tf
import json

MODEL_PATH = Path(
    "outputs/final_1dcnn/final_1dcnn_int8.tflite"
)

print("\n========== 1. MODEL INFORMATION ==========")

print(f"Model path: {MODEL_PATH}")
print(f"Model size: {MODEL_PATH.stat().st_size / 1024:.2f} KB")

interpreter = tf.lite.Interpreter(
    model_path=str(MODEL_PATH)
)

interpreter.allocate_tensors()

print("\n========== 2. INPUT / OUTPUT ==========")

for detail in interpreter.get_input_details():
    print("INPUT:")
    print("Name :", detail["name"])
    print("Shape:", detail["shape"])
    print("Dtype:", detail["dtype"])
    print("Quantization:", detail["quantization"])

for detail in interpreter.get_output_details():
    print("\nOUTPUT:")
    print("Name :", detail["name"])
    print("Shape:", detail["shape"])
    print("Dtype:", detail["dtype"])
    print("Quantization:", detail["quantization"])


print("\n========== 3. OPERATOR LIST ==========")

ops = interpreter._get_ops_details()

operator_names = sorted(
    set(op["op_name"] for op in ops)
)

for name in operator_names:
    count = sum(
        op["op_name"] == name for op in ops
    )
    print(f"{name}: {count}")

print("\nTotal operator nodes:", len(ops))
print("Unique operators:", len(operator_names))


print("\n========== 4. TENSOR INFORMATION ==========")

tensors = interpreter.get_tensor_details()

for tensor in tensors:
    if tensor["dtype"].__name__ in ("int8", "int32"):
        print(
            f'{tensor["name"]} | '
            f'{tensor["shape"]} | '
            f'{tensor["dtype"]} | '
            f'{tensor["quantization"]}'
        )


print("\n========== 5. TFLITE ANALYZER ==========")

tf.lite.experimental.Analyzer.analyze(
    model_path=str(MODEL_PATH)
)

print("\n========== INSPECTION COMPLETED ==========")
