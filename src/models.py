
import tensorflow as tf
from tensorflow.keras import layers, models

def build_model(name, input_shape=(100,6)):
    inp = layers.Input(shape=input_shape, name="imu_window")
    if name == "1dcnn":
        x = layers.Conv1D(32, 5, padding="same", activation="relu")(inp)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling1D(2)(x)
        x = layers.Conv1D(64, 5, padding="same", activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling1D(2)(x)
        x = layers.Conv1D(96, 3, padding="same", activation="relu")(x)
        x = layers.GlobalAveragePooling1D()(x)
        x = layers.Dense(64, activation="relu")(x)
        x = layers.Dropout(0.3)(x)
    elif name == "cnn_lstm":
        # CNN extracts local temporal patterns; LSTM models their sequence.
        x = layers.Conv1D(32, 5, padding="same", activation="relu")(inp)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling1D(2)(x)       # 50 steps
        x = layers.Conv1D(64, 3, padding="same", activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling1D(2)(x)       # 25 steps
        x = layers.LSTM(48, return_sequences=False)(x)
        x = layers.Dense(64, activation="relu")(x)
        x = layers.Dropout(0.3)(x)
    else:
        raise ValueError(name)
    out = layers.Dense(1, activation="sigmoid", name="incorrect_probability")(x)
    model = models.Model(inp, out, name=name)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                  loss="binary_crossentropy",
                  metrics=["accuracy"])
    return model
