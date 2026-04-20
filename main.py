from pathlib import Path

from model_landscape import train_model_landscape
from predict import predict_dataset
from save import save_predictions_parquet


def main():
    data_dir_train = "processed_training.parquet"
    data_dir_test = "processed_test.parquet"
    model_dir = "./saved_model/landscape_model"
    save_path = "./results/data.parquet"

    Path(model_dir).mkdir(parents=True, exist_ok=True)

    model_path = Path(model_dir) / "keras_model.keras"
    labels_path = Path(model_dir) / "labels.json"
    # on train si pas de modèle déjà présent sinon passe direct au prediction
    if not model_path.exists() or not labels_path.exists():
        print("pas de modèle trouvé donc on train")

        model, class_names, history, val_loss, val_acc = train_model_landscape(
            data_dir=data_dir_train,
            save_path=model_dir
        )

        print("Entraînement terminé")
        print("Classes détectées :", class_names)
        print(f"Accuracy validation : {val_acc:.4f}")
        print(f"Loss validation : {val_loss:.4f}")
        print(f"Modèle sauvegardé dans : {model_dir}")
    else:
        print("Entrainement skip, modèle trouvé")

    df = predict_dataset(
        data_dir=data_dir_test,
        model_dir=model_dir,
        img_size=(224, 224),
        color_mode="rgb",
        batch_size=32,
    )
    save_predictions_parquet(df, save_path)

if __name__ == "__main__":
    main()