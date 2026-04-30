import h5py
import numpy as np
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks

# ==========================================
# CONFIG
# ==========================================
num_qubits = 5
chunk_size = 5000
RAW_TIME_SLICE = (0, 1000)

M_PARAM = 32 # Increased capacity since model handles raw extraction
START_LR = 5e-4
DECAY_RATE = 0.95
DECAY_STEP = 3

train_cfg = {
    "file_path": "/share/manos/DRaw_C_Tr_v0-001",
    "dataset_X": "X_train",
    "dataset_y": "y_train",
}

# ==========================================
# 1. PREPROCESS (RAW SIGNAL)
# ==========================================
def preprocess_raw_dataset(cfg):
    print("\nStep 1: Preprocessing Raw Signal...")

    with h5py.File(cfg["file_path"], "r") as hf:
        N = hf[cfg["dataset_X"]].shape[0]
        s0, s1 = RAW_TIME_SLICE
        T_len = s1 - s0

        # Output shape: (N, Time, 1, 2) -> The 2 represents Raw I and Raw Q
        X_out = np.zeros((N, T_len, 1, 2), dtype=np.float32)
        y_raw = hf[cfg["dataset_y"]][:]

        for start in range(0, N, chunk_size):
            end = min(start + chunk_size, N)
            
            # Extract raw chunk (I and Q)
            X_chunk = hf[cfg["dataset_X"]][start:end, s0:s1, :]
            
            # Simple Normalization (Standardize based on typical ADC range or Max)
            # This helps the neural network converge faster
            X_chunk = X_chunk.astype(np.float32) / np.max(np.abs(X_chunk))
            
            X_out[start:end, :, 0, :] = X_chunk
            print(f"Progress: {end/N:6.1%}", end="\r")

    print("\nDone.")
    return X_out, y_raw

# ==========================================
# 2. LABELS
# ==========================================
def prepare_labels(y):
    # Converts integer state (0-31) to bit array of length 5
    return np.array([[(label >> i) & 1 for i in range(num_qubits)] for label in y])

def format_labels(y):
    return {f"q{i}": y[:, i] for i in range(num_qubits)}

# ==========================================
# 3. MODEL (RAW SIGNAL RESNET)
# ==========================================
def residual_block(x, filters):
    shortcut = x
    x = layers.Conv2D(filters, (3,1), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(filters, (3,1), padding='same')(x)
    x = layers.BatchNormalization()(x)

    if shortcut.shape[-1] != filters:
        shortcut = layers.Conv2D(filters, (1,1))(shortcut)

    x = layers.Add()([x, shortcut])
    return layers.Activation('relu')(x)

def build_model(input_shape):
    inp = layers.Input(shape=input_shape)

    # Initial downsampling in time domain
    x = layers.Conv2D(M_PARAM, (3,1), strides=(2,1), padding='same')(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)

    x = layers.MaxPooling2D((2,1), strides=(2,1), padding='same')(x)

    x = layers.Conv2D(M_PARAM, (5,1), strides=(4,1), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)

    x = layers.MaxPooling2D((2,1), strides=(2,1), padding='same')(x)

    x = layers.Conv2D(M_PARAM, (3,1), strides=(2,1), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)

    x = residual_block(x, M_PARAM)
    x = residual_block(x, M_PARAM * 2)
    x = residual_block(x, M_PARAM)
    x = layers.GlobalAveragePooling2D()(x)

    # Multi-head output for 5 qubits
    outputs = [
        layers.Dense(1, activation='sigmoid', name=f"q{i}")(x)
        for i in range(num_qubits)
    ]

    model = models.Model(inp, outputs)
    model.compile(
        optimizer=optimizers.Adam(learning_rate=START_LR),
        loss="binary_crossentropy",
        metrics=["accuracy"] * 5
    )
    return model

# ==========================================
# 4. EXECUTION
# ==========================================

# 1. Load and Preprocess
X, y = preprocess_raw_dataset(train_cfg)
y_bits = prepare_labels(y)

# 2. Split
X_train, X_val, y_train, y_val = train_test_split(
    X, y_bits, test_size=0.35, random_state=42
)

# 3. Build and Train
model = build_model(X_train.shape[1:])
model.summary()

def step_decay(epoch):
    return START_LR * (DECAY_RATE ** (epoch // DECAY_STEP))

callbacks_list = [callbacks.LearningRateScheduler(step_decay)]

model.fit(
    X_train, format_labels(y_train),
    validation_data=(X_val, format_labels(y_val)),
    epochs=40,
    batch_size=128,
    callbacks=callbacks_list
)

# ==========================================
# 5. EVALUATION
# ==========================================
def evaluate(model, X, y):
    preds = model.predict(X, verbose=0)
    # Reconstruct the bitstrings from the 5 output heads
    preds = np.hstack([(p > 0.5).astype(int) for p in preds])

    print("\nIndividual Qubit Accuracies:")
    for i in range(num_qubits):
        acc = (preds[:, i] == y[:, i]).mean()
        print(f"Q{i}: {acc*100:.2f}%")
    
    global_acc = np.mean(np.all(preds == y, axis=1))
    print(f"\nGlobal State Fidelity (Exact Match): {global_acc*100:.2f}%")

evaluate(model, X_val, y_val)