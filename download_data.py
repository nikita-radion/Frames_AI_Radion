"""Скачивает датасеты с Kaggle в data/ (нужен ~/.kaggle/kaggle.json). Пропускает уже скачанные."""
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
DATASETS = {
    "cardio": ("sulianova/cardiovascular-disease-dataset", "cardio_train.csv"),
    "flight": ("shubhambathwal/flight-price-prediction", "Clean_Dataset.csv"),
}

if __name__ == "__main__":
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    for folder, (slug, filename) in DATASETS.items():
        if (DATA / folder / filename).exists():
            print(f"{folder}: уже скачан")
            continue
        api.dataset_download_files(slug, path=str(DATA / folder), unzip=True)
        print(f"{folder}: скачан")
