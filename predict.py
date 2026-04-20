import json
from pathlib import Path

import numpy as np
import pandas as pd
from tensorflow import keras
from io import BytesIO
from PIL import Image

def decode_processed_image(image_bytes, image_shape):
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    arr = arr.reshape(tuple(image_shape))
    return arr.astype(np.float32)

def load_labels(labels_path: str):
    with open(labels_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_parquet_dataframe_predict(data_dir):
    data_dir = Path(data_dir)

    if not data_dir.exists():
        raise FileNotFoundError(f"Dossier introuvable : {data_dir.resolve()}")

    parquet_files = sorted(data_dir.rglob("*.parquet"))

    if not parquet_files:
        raise ValueError(f"Aucun fichier parquet trouvé dans {data_dir.resolve()}")

    dfs = [pd.read_parquet(p) for p in parquet_files]
    df = pd.concat(dfs, ignore_index=True)
    return df


def predict_dataset(
    data_dir,
    model_dir,
    img_size=(224, 224),
    color_mode="rgb",
    batch_size=32,
):
    model_path = Path(model_dir) / "keras_model.keras"
    labels_path = Path(model_dir) / "labels.json"

    if not model_path.exists():
        raise FileNotFoundError(f"Modèle introuvable : {model_path}")

    if not labels_path.exists():
        raise FileNotFoundError(f"Labels introuvables : {labels_path}")

    class_names = load_labels(str(labels_path))
    class_to_index = {label: i for i, label in enumerate(class_names)}

    model = keras.models.load_model(model_path)

    df = load_parquet_dataframe_predict(data_dir)

    if "processed" not in df.columns:
        raise ValueError("Colonne 'processed' introuvable dans les parquets")
    if "processed_shape" not in df.columns:
        raise ValueError("Colonne 'processed_shape' introuvable dans les parquets")

    if "label" not in df.columns:
        df["label"] = None

    if "path" not in df.columns:
        df["path"] = None

    rows = []
    batch_inputs = []
    row_buffer = []

    for _, row in df.iterrows():
        model_input = decode_processed_image(row["processed"], row["processed_shape"])

        true_label = row["label"]
        true_index = class_to_index.get(true_label, -1) if true_label is not None else -1

        current_row = {
            "path": row.get("path", None),
            "original": row.get("original", None),
            "original_shape": row.get("original_shape", None),
            "processed": row["processed"],
            "processed_shape": row["processed_shape"],
            "label": true_label,
            "label_index": int(true_index),
        }

        batch_inputs.append(model_input)
        row_buffer.append(current_row)

        if len(batch_inputs) == batch_size:
            batch_array = np.stack(batch_inputs, axis=0)
            preds = model.predict(batch_array, verbose=0)
            batch_pred_indices = np.argmax(preds, axis=1).tolist()

            for row_item, pred_idx in zip(row_buffer, batch_pred_indices):
                row_item["predicted_index"] = int(pred_idx)
                row_item["predicted_label"] = class_names[int(pred_idx)]
                rows.append(row_item)

            batch_inputs = []
            row_buffer = []

    if batch_inputs:
        batch_array = np.stack(batch_inputs, axis=0)
        preds = model.predict(batch_array, verbose=0)
        batch_pred_indices = np.argmax(preds, axis=1).tolist()

        for row_item, pred_idx in zip(row_buffer, batch_pred_indices):
            row_item["predicted_index"] = int(pred_idx)
            row_item["predicted_label"] = class_names[int(pred_idx)]
            rows.append(row_item)

    result_df = pd.DataFrame(rows)

    if "label_index" in result_df.columns and (result_df["label_index"] != -1).any():
        accuracy = (result_df["label_index"] == result_df["predicted_index"]).mean()
        print(f"Accuracy globale : {accuracy:.4f}")
    else:
        print("Pas de labels réels disponibles, accuracy non calculée.")

    return result_df