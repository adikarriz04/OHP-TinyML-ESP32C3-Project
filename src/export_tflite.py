
import argparse, json
from pathlib import Path
import numpy as np
import tensorflow as tf
from config import *
from preprocessing import load_dataset, make_windows

def write_header(path, symbol, data):
    arr=np.asarray(data).reshape(-1)
    with open(path,"w") as f:
        f.write("#pragma once\n#include <stdint.h>\n")
        f.write(f"const unsigned char {symbol}[] = {{\n")
        for i in range(0,len(arr),12):
            f.write("  "+", ".join(str(int(x)) for x in arr[i:i+12])+",\n")
        f.write("};\n")
        f.write(f"const unsigned int {symbol}_len = {len(arr)};\n")

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--model-dir",required=True)
    ap.add_argument("--data",default=str(DATA_DIR))
    ap.add_argument("--out",default=str(ROOT/"firmware"/"ESP32C3_OHP_Compare"/"generated"))
    ap.add_argument("--prefix",default="ohp_model")
    args=ap.parse_args()
    md=Path(args.model_dir); out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    final_meta_path=md/"final_training.json"
    if not final_meta_path.exists():
        raise ValueError("Export hanya menerima model final hasil train_final.py; model fold LOPO tidak boleh diekspor sebagai deployment final.")
    final_meta=json.loads(final_meta_path.read_text())
    model=tf.keras.models.load_model(md/"model.keras")
    scaler=json.loads((md/"scaler.json").read_text())
    df,rec,_=load_dataset(args.data,seed=42,balance=True)
    selected_files=set(rec.Source_File.tolist())
    if set(final_meta.get("training_files",[])) != selected_files:
        raise ValueError("Daftar file training final tidak sama dengan dataset yang dipilih.")
    if set(scaler.get("fitted_on_files",[])) != selected_files:
        raise ValueError("Scaler bukan hasil fit seluruh file training final.")
    if final_meta.get("model") not in ("1dcnn","cnn_lstm"):
        raise ValueError("Metadata arsitektur final tidak valid.")
    expected_prefix = "ohp_" + final_meta["model"]
    if args.prefix != expected_prefix:
        raise ValueError(f"Prefix harus {expected_prefix} untuk model {final_meta['model']}.")
    X,y,meta,qc=make_windows(df)
    mean=np.array(scaler["mean"],np.float32); std=np.array(scaler["std"],np.float32)
    X=((X-mean)/std).astype(np.float32)
    def representative():
        rng=np.random.default_rng(42)
        ids=rng.choice(len(X),size=min(300,len(X)),replace=False)
        for i in ids: yield [X[i:i+1]]
    converter=tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations=[tf.lite.Optimize.DEFAULT]
    converter.representative_dataset=representative
    converter.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type=tf.int8
    converter.inference_output_type=tf.int8
    tflite_model=converter.convert()
    tfl_path=out/(args.prefix+"_int8.tflite"); tfl_path.write_bytes(tflite_model)
    interpreter=tf.lite.Interpreter(model_content=tflite_model)
    interpreter.allocate_tensors()
    inp=interpreter.get_input_details()[0]; otp=interpreter.get_output_details()[0]
    qscale,qzero=inp["quantization"]; oscale,ozero=otp["quantization"]
    if qscale<=0 or oscale<=0: raise RuntimeError("Quantization parameters tidak valid.")
    ids=np.linspace(0,len(X)-1,min(200,len(X)),dtype=int)
    keras_prob=model.predict(X[ids],verbose=0).reshape(-1)
    tfl_prob=[]
    for i in ids:
        q=np.clip(np.rint(X[i:i+1]/qscale+qzero),-128,127).astype(np.int8)
        interpreter.set_tensor(inp["index"],q); interpreter.invoke()
        raw=interpreter.get_tensor(otp["index"]).astype(np.float32)
        tfl_prob.append(float((raw-ozero)*oscale))
    tfl_prob=np.asarray(tfl_prob)
    agree=float(np.mean((keras_prob>=0.5)==(tfl_prob>=0.5)))
    mae=float(np.mean(np.abs(keras_prob-tfl_prob)))
    (out/(args.prefix+"_parity_report.json")).write_text(json.dumps({
        "keras_tflite_label_agreement":agree,"probability_mae":mae,
        "input_scale":float(qscale),"input_zero_point":int(qzero),
        "output_scale":float(oscale),"output_zero_point":int(ozero),
        "model_bytes":len(tflite_model),
        "note":"PC-side parity only; ESP32 build, latency, RAM and power need device measurement."
    },indent=2))
    write_header(out/(args.prefix+"_data.h"),"g_"+args.prefix,np.frombuffer(tflite_model,dtype=np.uint8))
    macro=args.prefix.upper()
    mean_s=", ".join([format(float(v),".9g")+"f" for v in mean])
    std_s=", ".join([format(float(v),".9g")+"f" for v in std])
    config = (
        "#pragma once\\n"
        "#define OHP_WINDOW_SIZE 100\\n#define OHP_FEATURES 6\\n"
        f"#define {macro}_INPUT_SCALE ({qscale:.10g}f)\\n"
        f"#define {macro}_INPUT_ZERO_POINT ({int(qzero)})\\n"
        f"#define {macro}_OUTPUT_SCALE ({oscale:.10g}f)\\n"
        f"#define {macro}_OUTPUT_ZERO_POINT ({int(ozero)})\\n"
        f"static const float {macro}_MEAN[6] = {{{mean_s}}};\\n"
        f"static const float {macro}_STD[6] = {{{std_s}}};\\n"
    )
    (out/(args.prefix+"_config.h")).write_text(config)
    print("TFLite:",tfl_path,"bytes:",len(tflite_model))
    print("Keras/TFLite label agreement:",agree,"probability MAE:",mae)
    print("Check exact TFLite Micro operator support before ESP32-C3 deployment.")
if __name__=="__main__": main()
