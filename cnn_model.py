import h5py
import numpy as np
import os
from sklearn.model_selection import train_test_split
import tensorflow as tf
import tensorflow_model_optimization as tfmot
from tensorflow.keras import layers, models, optimizers, callbacks

# ==========================================
# 1. CONFIGURATION
# ==========================================
DOWNSAMPLE_FACTOR = 40
NUM_QUBITS = 5
ORIGINAL_LENGTH = 1000
USE_TEST_SET = False

M_PARAM = 8
START_LR = 5e-4
DECAY_RATE = 0.95
DECAY_STEP = 3

TIME_SLICE = (0, 1000)

BASE_DIR = "/home/sandra/"
TRAIN_PATH = os.path.join(BASE_DIR, f"Qubit_5Channel_ds{DOWNSAMPLE_FACTOR}_train.h5")
TEST_PATH  = os.path.join(BASE_DIR, f"Qubit_5Channel_ds{DOWNSAMPLE_FACTOR}_test.h5")

# ==========================================
# 2. DATA PROCESSING
# ==========================================
def prepare_data(path, is_test=False):
    if not os.path.exists(path):
        raise FileNotFoundError(path)

    with h5py.File(path, "r") as hf:
        key_suffix = "test" if is_test else "train"
        X = hf[f"X_{key_suffix}"][:]
        y = hf[f"y_{key_suffix}"][:]

    # 1. Reshape to isolate the 5 Qubits, each having an I and Q component
    # Current X is (Samples, 1000). We break it into (Samples, Time, Qubits, IQ)
    # This assumes the 10 channels are ordered [I0, Q0, I1, Q1, ... I4, Q4]
    X_temp = X.reshape(-1, ORIGINAL_LENGTH // 10, 5, 2)

    # 2. Per-Qubit Scaling
    # Find the max absolute value for each qubit (axis 0, 1, and 3 are reduced)
    # Resulting q_scales shape: (1, 1, 5, 1)
    q_scales = np.max(np.abs(X_temp), axis=(0, 1, 3), keepdims=True)
    
    # Divide by the scales. Because of the (1, 1, 5, 1) shape, 
    # both I and Q for Qubit 0 get divided by the same scale0, etc.
    X_scaled = X_temp / (q_scales + 1e-12)

    # 3. Reshape back to the 10-channel format for the Conv2D
    # Shape: (Samples, Original_Time_Steps, 10)
    X = X_scaled.reshape(-1, ORIGINAL_LENGTH // 10, 10)

    # 4. Labels (unchanged)
    y_bits = np.array([
        [(label >> i) & 1 for i in range(NUM_QUBITS)]
        for label in y
    ])

    # 5. Downsampling and Slicing logic
    total_ds_steps = ORIGINAL_LENGTH // DOWNSAMPLE_FACTOR
    X = X.reshape(-1, total_ds_steps, 1, 10)

    start_ds = TIME_SLICE[0] // DOWNSAMPLE_FACTOR
    end_ds = TIME_SLICE[1] // DOWNSAMPLE_FACTOR if TIME_SLICE[1] else None

    X = X[:, start_ds:end_ds, :, :]

    return X, y_bits


# ==========================================
# 3. MODEL
# ==========================================
def build_model(input_shape, m_param):
    inputs = layers.Input(shape=input_shape)

    x = layers.Conv2D(m_param, (3, 1), strides=(2, 1), padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)

    x = layers.Conv2D(m_param, (3, 1), strides=(2, 1), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)

    # residual
    shortcut = x
    x = layers.Conv2D(m_param, (3, 1), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)

    x = layers.Conv2D(m_param, (3, 1), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)

    x = layers.Add()([x, shortcut])
    # x = layers.Activation('relu')(x)

    x = layers.GlobalAveragePooling2D()(x)

    outputs = layers.Dense(NUM_QUBITS, activation='sigmoid', name="qubits")(x)

    return models.Model(inputs, outputs, name="qubit_model")


# ==========================================
# 4. EVALUATION
# ==========================================
def run_evaluation(model, X, y, name="Dataset"):
    preds = model.predict(X, verbose=0)
    preds = (preds > 0.5).astype(int)

    print(f"\n[Evaluation: {name}]")

    qubit_accs = []
    for i in range(NUM_QUBITS):
        acc = np.mean(preds[:, i] == y[:, i])
        qubit_accs.append(acc)
        print(f"  Qubit {i} Accuracy: {acc*100:.2f}%")

    global_acc = np.mean(np.all(preds == y, axis=1))
    fidelity = np.exp(np.mean(np.log(np.array(qubit_accs) + 1e-12)))

    print(f"  Global Accuracy: {global_acc*100:.2f}%")
    print(f"  Fidelity (G-Mean): {fidelity*100:.2f}%")


# ==========================================
# 5. MAIN
# ==========================================
X_raw, y_raw = prepare_data(TRAIN_PATH)

X_train, X_val, y_train, y_val = train_test_split(
    X_raw, y_raw, test_size=0.35, random_state=42
)

model = build_model(X_train.shape[1:], M_PARAM)
print(model.summary())

model.compile(
    optimizer=optimizers.Adam(1e-4),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

def step_decay(epoch):
    return START_LR * (DECAY_RATE ** (epoch // DECAY_STEP))

lr_callback = callbacks.LearningRateScheduler(step_decay)

print("Starting training...")

model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=5,
    batch_size=64,
    callbacks=[lr_callback],
    verbose=1
)

run_evaluation(model, X_val, y_val, name="Validation")

if USE_TEST_SET:
    X_test, y_test = prepare_data(TEST_PATH, is_test=True)
    run_evaluation(model, X_test, y_test, name="Test Set")

model.save(f"qubit_model_ds{DOWNSAMPLE_FACTOR}_m{M_PARAM}.h5")
print(f"\nSaved: qubit_model_ds{DOWNSAMPLE_FACTOR}_m{M_PARAM}.h5")