import os
from pathlib import Path
import pickle

import boto3
from botocore.exceptions import BotoCoreError, ClientError
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


NUMERIC = [
    "latitude", "longitude", "accommodates", "bathrooms",
    "bedrooms", "beds", "minimum_nights",
]
CATEGORICAL = ["neighbourhood_cleansed", "property_type", "room_type"]
FEATURES = NUMERIC + CATEGORICAL


def read_s3_csv(bucket, key, s3_client=None):
    """Чтение CSV из S3. Клиент можно передать в тесте."""
    if s3_client is None:
        s3_client = boto3.client(
            "s3",
            endpoint_url=os.getenv("S3_ENDPOINT_URL", "https://storage.yandexcloud.net"),
            region_name=os.getenv("AWS_DEFAULT_REGION", "ru-central1"),
        )
    response = s3_client.get_object(Bucket=bucket, Key=key)
    return pd.read_csv(response["Body"])


def read_data(bucket, key, local_path=None, s3_client=None):
    """При ошибке S3 используем локальный CSV, если он передан."""
    try:
        return read_s3_csv(bucket, key, s3_client)
    except (BotoCoreError, ClientError, OSError) as error:
        if local_path is None:
            raise
        print(f"Не удалось прочитать S3: {type(error).__name__}. Читаем {local_path}")
        return pd.read_csv(local_path)


def load_data():
    return read_data(
        os.getenv("S3_BUCKET", "mlops26-course-bucket"),
        os.getenv("S3_KEY", "prepared/listings.csv"),
    )


def prepare_data(df):
    """Исключаем отсутствующие ID и некорректные цены."""
    data = df.dropna(subset=["listing_id", "price"])
    return data.loc[data["price"] > 0].copy()


def split_data(df, random_state=42):
    """Групповое разбиение как в ДЗ1: один listing_id не попадает в обе выборки."""
    data = prepare_data(df)
    train_ids = data.listing_id.drop_duplicates().sample(frac=0.8, random_state=random_state)
    train_mask = data["listing_id"].isin(train_ids)
    return data.loc[train_mask].copy(), data.loc[~train_mask].copy()


def build_pipeline(n_estimators=100, max_depth=12, min_samples_leaf=3,
                   random_state=42, n_jobs=4):
    preprocessor = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), NUMERIC),
        ("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="unknown")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), CATEGORICAL),
    ])
    model = TransformedTargetRegressor(
        regressor=RandomForestRegressor(
            n_estimators=n_estimators, max_depth=max_depth,
            min_samples_leaf=min_samples_leaf, random_state=random_state, n_jobs=n_jobs,
        ),
        func=np.log1p, inverse_func=np.expm1,
    )
    return Pipeline([("preprocess", preprocessor), ("model", model)])


def evaluate(y_true, predictions):
    return {
        "mae": mean_absolute_error(y_true, predictions),
        "rmse": root_mean_squared_error(y_true, predictions),
        "r2": r2_score(y_true, predictions),
    }


def save_pipeline(pipeline, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        pickle.dump(pipeline, file)


def load_pipeline(path):
    with Path(path).open("rb") as file:
        return pickle.load(file)


def main():
    train, test = split_data(load_data())
    x_train, y_train = train[FEATURES], train["price"]
    x_test, y_test = test[FEATURES], test["price"]
    print(f"Обучение: {len(train):,} строк, {train.listing_id.nunique():,} объявлений")
    print(f"Тест: {len(test):,} строк, {test.listing_id.nunique():,} объявлений")
    pipeline = build_pipeline()
    pipeline.fit(x_train, y_train)
    baseline = DummyRegressor(strategy="median").fit(x_train, y_train)
    for name, estimate in [("Baseline", baseline.predict(x_test)),
                           ("RandomForestRegressor", pipeline.predict(x_test))]:
        metrics = evaluate(y_test, estimate)
        print(f"{name}: MAE={metrics['mae']:.2f} GBP, RMSE={metrics['rmse']:.2f} GBP, "
              f"R²={metrics['r2']:.3f}")
    model_path = Path(os.getenv("MODEL_PATH") or "artifacts/model.pkl")
    save_pipeline(pipeline, model_path)
    print(f"Сохранена модель: {model_path}")


if __name__ == "__main__":
    main()
