import os
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from PIL import Image
from io import BytesIO

def _decode_image_from_row(image_bytes, image_shape):
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    arr = arr.reshape(tuple(image_shape))
    return arr.astype(np.float32)

def load_parquet_dataframe(data_dir):
    data_dir = Path(data_dir)

    if not data_dir.exists():
        raise FileNotFoundError(f"Dossier introuvable : {data_dir.resolve()}")

    parquet_files = sorted(data_dir.rglob("*.parquet"))

    if not parquet_files:
        raise ValueError(f"Aucun fichier parquet trouvé dans {data_dir.resolve()}")

    dfs = [pd.read_parquet(p) for p in parquet_files]
    df = pd.concat(dfs, ignore_index=True)

    if "processed" not in df.columns:
        raise ValueError("Colonne 'processed' introuvable dans les parquets")
    if "processed_shape" not in df.columns:
        raise ValueError("Colonne 'processed_shape' introuvable dans les parquets")
    if "label" not in df.columns:
        raise ValueError("Colonne 'label' introuvable dans les parquets")

    return df

def get_tf_datasets_from_parquet(data_dir, batch_size, val_split, seed):
    df = load_parquet_dataframe(data_dir)

    class_names = sorted(df["label"].dropna().unique().tolist())
    class_to_index = {label: i for i, label in enumerate(class_names)}
    num_classes = len(class_names)

    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)

    X = []
    y = []

    for _, row in df.iterrows():
        img = _decode_image_from_row(row["processed"], row["processed_shape"])
        X.append(img)
        y.append(class_to_index[row["label"]])

    X = np.stack(X, axis=0)
    y = np.array(y, dtype=np.int32)

    split_idx = int(len(X) * (1 - val_split))
    X_train, X_val = X[:split_idx], X[split_idx:]
    y_train, y_val = y[:split_idx], y[split_idx:]

    train_ds = tf.data.Dataset.from_tensor_slices((X_train, y_train))
    val_ds = tf.data.Dataset.from_tensor_slices((X_val, y_val))

    train_ds = train_ds.shuffle(buffer_size=len(X_train), seed=seed).batch(batch_size).prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    input_shape = X.shape[1:]  # ex: (224, 224, 3)

    return train_ds, val_ds, class_names, num_classes, input_shape

def train_model_landscape(
    data_dir,
    save_path,
    img_size=(224, 224),
    batch_size=32,
    epochs=20,
    val_split=0.2,
    seed=42,
    color_mode="rgb"
):
    train_ds, val_ds, class_names, num_classes, input_shape = get_tf_datasets_from_parquet(
        data_dir=data_dir,
        batch_size=batch_size,
        val_split=val_split,
        seed=seed
    )

    model = keras.Sequential([
        keras.layers.Input(shape=input_shape),
        keras.layers.Rescaling(1.0 / 255.0),

        keras.layers.Conv2D(32, (3, 3), activation="relu"),
        keras.layers.MaxPooling2D((2, 2)),

        keras.layers.Conv2D(64, (3, 3), activation="relu"),
        keras.layers.MaxPooling2D((2, 2)),

        keras.layers.Conv2D(128, (3, 3), activation="relu"),
        keras.layers.MaxPooling2D((2, 2)),

        keras.layers.GlobalAveragePooling2D(),
        keras.layers.Dense(128, activation="relu"),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(num_classes, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    )

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=[early_stop]
    )

    val_loss, val_acc = model.evaluate(val_ds, verbose=1)

    os.makedirs(save_path, exist_ok=True)
    model.save(os.path.join(save_path, "keras_model.keras"))

    with open(os.path.join(save_path, "labels.json"), "w", encoding="utf-8") as f:
        json.dump(class_names, f, ensure_ascii=False, indent=2)

    with open(os.path.join(save_path, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump({
            "val_loss": float(val_loss),
            "val_accuracy": float(val_acc),
            "img_size": list(img_size),
            "batch_size": batch_size,
            "epochs": epochs,
            "num_classes": num_classes,
            "input_shape": list(input_shape)
        }, f, ensure_ascii=False, indent=2)

    print("Modèle sauvegardé dans :", save_path)
    print("Classes détectées :", class_names)
    print(f"Validation accuracy : {val_acc:.4f}")
    print(f"Validation loss : {val_loss:.4f}")

    return model, class_names, history, val_loss, val_acc