# mlops_26_hse
## Airbnb London Price

Проект по ML/DLOps. Модель предсказывает цену одной ночи для лондонского объявления Airbnb в фунтах стерлингов (GBP). Используются координаты, район, тип жилья и комнаты, вместимость, количество ванных, спален, кроватей и минимальный срок аренды.

Исходный CSV Inside Airbnb содержит 20 151 строку и 8 986 объявлений. Разбиение по listing_id оставляет примерно 20% объявлений для теста.

## Что где находится

| Файл | Назначение |
| --- | --- |
| `01_training.ipynb` | Загрузка, разбиение, предобработка, обучение модели и сравнение с медианой |
| `02_pipeline.ipynb` | Обучение sklearn Pipeline, сохранение в pickle, загрузка и проверка прогнозов |
| `train.py` | Чтение CSV, разбиение, предобработка, обучение и запись `model.pkl` |
| `app.py` | FastAPI и `POST /predict` |
| `Dockerfile.train`, `Dockerfile.api` | Образы обучения и API |
| `compose.train.yaml` | Отдельный batch-запуск сервиса `train` |
| `compose.yaml` | Совместный запуск `train` и `api` с общим Docker volume |

## Данные и доступ к S3

По умолчанию `train.py` и ноутбуки читают `s3://mlops26-course-bucket/prepared/listings.csv` через boto3. Доступ настраивается файлом `secretkeys.py` в корне проекта:

```python
# secretkeys.py
KEY_ID = "ВАШ_ACCESS_KEY_ID"
ACCESS_KEY = "ВАШ_SECRET_ACCESS_KEY"
```

## Docker Compose

Выполняйте команды из корня проекта с запущенным Docker. Файл `secretkeys.py` должен лежать рядом с `compose.yaml`.

### Только обучение

```bash
docker compose -f compose.train.yaml up --build --exit-code-from train
```

Сервис `train` читает данные, обучает модель, печатает метрики на тестовой выборке, сохраняет `/artifacts/model.pkl` в Docker volume `model-data` и завершается.

Чтобы контейнер увидел ключи, в `compose.train.yaml` для сервиса `train` должен быть смонтирован файл секретов в режиме только для чтения:

```yaml
services:
  train:
    volumes:
      - ./secretkeys.py:/app/secretkeys.py:ro
      - model-data:/artifacts
```

### Обучение и FastAPI

```bash
docker compose up --build
```

Файл `compose.yaml` запускает оба сервиса вместе — `train` и `api`. Определение `train` берётся из `compose.train.yaml`, чтобы не дублировать настройки. Оба сервиса подключают один и тот же Docker volume `model-data`: `train` записывает туда `model.pkl`, а `api` читает его оттуда.

Сначала `train` обучает модель и сохраняет `/artifacts/model.pkl` в `model-data`. Когда обучение успешно завершится, запускается `api`. Он подключает `model-data` только для чтения (`:ro`) и при старте загружает Pipeline из этого тома, чтобы отвечать на запросы `POST /predict`.

Когда API запустится, отправьте запросы из другого терминала.

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  --data-binary @examples/request.json
```

Swagger UI доступен по адресу `http://127.0.0.1:8000/docs`.

### Запуск с локальным CSV

Если у вас есть копия `data/listings.csv` и S3 недоступен, `read_data` автоматически переключится на локальный файл после ошибки S3. Достаточно, чтобы `data/listings.csv` существовал в контейнере — смонтируйте папку `data/` или скопируйте файл в образ.

```yaml
services:
  train:
    volumes:
      - ./data:/app/data:ro
```

## Запуск скриптов без Docker

В активированном окружении Python 3.12 запустите обучение и API.

```bash
python -m pip install -r requirements-train.txt -r requirements-api.txt
python train.py
python -m uvicorn app:app --port 8000
```

`train.py` читает данные из S3, используя ключи из `secretkeys.py`. Если S3 недоступен, а файл `data/listings.csv` есть в корне проекта, `read_data` автоматически переключится на него: выведет причину ошибки и прочитает локальную копию. Отдельный флаг для этого не нужен — достаточно, чтобы `train.py` передавал `local_path`:

```python
df = read_data(S3_BUCKET, S3_KEY, local_path=Path("data/listings.csv"))
```

Скрипт сохраняет модель в `artifacts/model.pkl`, и API по умолчанию использует этот же файл.

Для запуска ноутбуков из корня проекта установите `requirements-notebooks.txt` и выполните `jupyter lab`. Ячейки в каждом ноутбуке выполняются сверху вниз.

## Результаты на приложенном CSV

В тесте 4 008 строк от 1 797 объявлений.

| Модель | MAE, GBP | RMSE, GBP | R² |
| --- | ---: | ---: | ---: |
| Медиана цены на train | 146,38 | 426,17 | -0,031 |
| Случайный лес | 91,54 | 391,19 | 0,131 |

Ответ на запрос из `examples/request.json` при обучении на этом CSV.

```json
{"predicted_price": 217.95, "currency": "GBP"}
```
