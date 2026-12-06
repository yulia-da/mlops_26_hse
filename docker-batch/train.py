"""Обучение модели цен Airbnb и сохранение Pipeline."""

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


def read_s3_csv(bucket, key):
    """Прочитайте CSV из S3 и верните DataFrame.

    1. Получите объект: s3.get_object(Bucket=bucket, Key=key).
    2. Прочитайте CSV через pd.read_csv(response["Body"]).
    """
    response = s3.get_object(Bucket=bucket, Key=key)
    return pd.read_csv(response["Body"])


def read_data(bucket, key, local_path=None):
    """Попробуйте S3, при сбое доступа или сети прочитайте локальную копию.

    1. В try вызовите read_s3_csv(bucket, key) и верните результат.
    2. Перехватите BotoCoreError, ClientError и OSError.
    3. Если local_path не передан, повторно поднимите исходную ошибку: raise.
    4. Иначе выведите тип ошибки и сообщение о переходе к локальному файлу.
    5. Прочитайте local_path через pd.read_csv.
       Верните DataFrame.

    Не используйте except Exception. Ошибки разбора CSV должны быть видны.
    Если локального файла нет, должен возникнуть FileNotFoundError.
    """
    try:
        return read_s3_csv(bucket, key)
    except (BotoCoreError, ClientError, OSError) as e:
        if local_path is None:
            raise
        print(f"[{type(e).__name__}] Не удалось прочитать s3://{bucket}/{key}: {e}")
        print(f"Переключаюсь на локальный файл: {local_path}")
        return pd.read_csv(local_path)


if __name__ == "__main__":
    from secretkeys import ACCESS_KEY, KEY_ID

    S3_BUCKET = "mlops26-course-bucket"
    S3_KEY = "prepared/listings.csv"
    LOCAL_PATH = Path("data/listings.csv")

    s3 = boto3.client(
        "s3",
        endpoint_url="https://storage.yandexcloud.net",
        aws_access_key_id=KEY_ID,
        aws_secret_access_key=ACCESS_KEY,
        region_name="ru-central1",
    )
    df = read_data(S3_BUCKET, S3_KEY)

    print("Размер таблицы:", df.shape)
    print("Колонки:", df.columns.tolist())

    numeric = [
        "latitude", "longitude", "accommodates", "bathrooms",
        "bedrooms", "beds", "minimum_nights",
    ]
    categorical = ["neighbourhood_cleansed", "property_type", "room_type"]
    features = numeric + categorical

    data = df.dropna(subset=["listing_id", "price"])
    data = data.loc[data["price"] > 0]

    train_id = data.listing_id.drop_duplicates().sample(frac=0.8, random_state=42)

    train_mask = data["listing_id"].isin(train_id)
    x_train, y_train = data.loc[train_mask, features], data.loc[train_mask, "price"]
    x_test, y_test = data.loc[~train_mask, features], data.loc[~train_mask, "price"]

    print(f"Обучение: {len(x_train):,} строк, {train_id.nunique():,} объявлений")
    print(f"Тест: {len(x_test):,} строк, {data.listing_id.nunique() - train_id.nunique():,} объявлений")

    preprocessor = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), numeric),
        ("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="unknown")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), categorical),
    ])
    model = TransformedTargetRegressor(
        regressor=RandomForestRegressor(
            n_estimators=100,
            max_depth=12,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=4,
        ),
        func=np.log1p,
        inverse_func=np.expm1,
    )

    pipeline = Pipeline([("preprocess", preprocessor), ("model", model)])
    pipeline.fit(x_train, y_train)
    predictions = pipeline.predict(x_test)

    baseline = DummyRegressor(strategy="median").fit(x_train, y_train)
    for name, estimate in [("Baseline", baseline.predict(x_test)), ("RandomForestRegressor", predictions)]:
        print(f"{name}: MAE={mean_absolute_error(y_test, estimate):.2f} GBP, "
              f"RMSE={root_mean_squared_error(y_test, estimate):.2f} GBP, "
              f"R²={r2_score(y_test, estimate):.3f}")

    model_path = Path("/artifacts/model.pkl")
    model_path.parent.mkdir(parents=True, exist_ok=True)

    with model_path.open("wb") as file:
        pickle.dump(pipeline, file)
    print(f"Сохранена модель: {model_path}")
