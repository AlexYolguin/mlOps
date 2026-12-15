# MLOps: учебный ML-проект

Прогнозируем `price` жилья Airbnb London в GBP по характеристикам объявления. Это регрессия, соответствующая лекции 1 и разрешённая пунктом 2 ДЗ1. Wine из семинаров используется как образец процесса, данные проекта читаются из выданного S3.

ДЗ1 проходит этапы S3 → подготовка данных → обучение → воспроизводимый Pipeline → `model.pkl` → Docker Batch → FastAPI/Compose. Первый notebook исследует данные и обучает медианный baseline и фиксированный Ridge. Второй показывает сохранение и загрузку полного Pipeline. Batch-скрипт выполняет тот же процесс из Python, сервис `train` запускает его в Docker, а FastAPI применяет сохранённую модель. Все пять этапов ДЗ1 интегрированы в `main` через PR. ДЗ2 продолжает этот же проект: третий notebook регистрирует и сравнивает два эксперимента в MLflow.

## Структура

```text
.github/workflows/
  tests.yml       # GitHub Actions: установка зависимостей и pytest
requirements/
  runtime.in      # прямые зависимости приложения
  runtime.txt     # зафиксированные runtime-версии и их зависимости
  dev.in          # инструменты ноутбуков и MLflow поверх runtime
  dev.txt         # зафиксированное полное окружение разработки
  test.in         # pytest и HTTP-клиент поверх runtime
  test.txt        # зафиксированные версии для тестов
scripts/
  check_data.py   # read-only проверка S3 и схемы первых строк
mlops_project/
  data.py         # S3, валидация, exact dedup, временные выборки
  training.py     # preprocessing, baseline, Ridge и метрики
  train.py        # запуск S3 → обучение → оценка → model.pkl
  api.py          # загрузка Pipeline при старте и POST /predict
tests/
  conftest.py     # синтетические данные и маленький Pipeline
  test_data.py    # чтение CSV, подготовка и временные выборки
  test_pipeline.py # преобразования, прогнозы и pickle
  test_api.py     # POST /predict через TestClient
  test_train.py   # обучение и сохранение Pipeline на маленьких данных
pytest.ini       # поиск тестов и импорт пакета проекта
01_training.ipynb # постановка, EDA, обучение, validation/test
02_pipeline.ipynb # полный Pipeline, pickle, загрузка и прогноз
03_mlflow.ipynb   # два эксперимента, параметры, метрики и Pipeline в MLflow
Dockerfile.train # образ batch-обучения
Dockerfile.api   # отдельный образ FastAPI
compose.yaml     # сервисы train/api и общий volume модели
models/
  model.pkl       # создаётся notebook или batch-скриптом, исключён из Git
outputs/mlflow/  # локальная SQLite, артефакты и отчёт MLflow, исключены из Git
docs/
  data_access.md  # результат проверки и ограничения выводов
  data_split.md   # подтверждённые снимки и роли train/validation/test
.env.example     # имена настроек, без ключей
.python-version  # Python 3.12
.gitignore
.dockerignore
```

## Локальная настройка

Работать из корня этого Git-репозитория. Проверено на Python **3.12.3**, macOS arm64. Выбор Python 3.12 — решение проекта, а не требование курса.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/dev.txt
python -m pip check
```

Для среды без Jupyter устанавливать `requirements/runtime.txt`. Оба `.txt` содержат точные версии; `dev.txt` включает также runtime. `.in` описывают прямые зависимости и используются для осознанного обновления версий.

Фиксация получена на macOS; `dev.txt` содержит платформенные зависимости локальных notebook-инструментов. Dockerfile устанавливает только `requirements/runtime.txt`. Установка этих версий, `pip check` и обучение проверены в Linux arm64-контейнере с Python 3.12.16.

При обновлении зависимостей используем отдельные чистые окружения: сначала runtime, затем dev поверх выбранных runtime-версий. Не создавать runtime-файл через `pip freeze` из окружения с Jupyter. Изменения `.in`/`.txt` проверять совместно через diff и `pip check` в отдельной рабочей ветке.

## Настройки S3

Создать локальный `.env` по `.env.example`, если файла ещё нет, и заполнить credentials. Существующий `.env` не перезаписывать. Значения можно также передать через окружение процесса; они имеют приоритет над `.env`.

| Переменная | Назначение |
| --- | --- |
| `AWS_ACCESS_KEY_ID` | Идентификатор ключа доступа |
| `AWS_SECRET_ACCESS_KEY` | Секретная часть ключа |
| `AWS_DEFAULT_REGION` | Регион; для выданного доступа используется `ru-central1` |
| `S3_ENDPOINT_URL` | Endpoint: `https://storage.yandexcloud.net` |
| `S3_BUCKET` | `mlops26-course-bucket` |
| `S3_KEY` | `prepared/listings.csv` |

`.env`, ключи, `.venv`, данные и generated model исключены из Git и Docker build context. `.env.example` содержит только имена и несекретные параметры. `secretkeys.py` из исходников курса не является зависимостью кода проекта.

Проверка доступа и схемы:

```bash
python scripts/check_data.py --rows 1000
```

Скрипт делает `head_object` и `get_object` через boto3, читает первые N строк и закрывает клиент/поток. В stdout выводит JSON с размером объекта, схемой и sample-агрегатами. Строки данных и credentials не печатаются, CSV на диск не сохраняется. Буферизация чтения может получить больше байтов, чем требуется для N строк. При ошибке код завершения ненулевой; для S3 выводится код/тип ошибки без полного текста ответа.

Результат первой успешной проверки — [docs/data_access.md](docs/data_access.md). Это предварительная схема, а не окончательное исследование датасета.

Позже отдельно проверен полный CSV: 20 151 строка, март/июнь/сентябрь 2026. Роли train/validation/test определяем по датам из лекции 1; counts до очистки и нюансы ID — в [docs/data_split.md](docs/data_split.md). Скрипт `check_data.py` по-прежнему выводит только sample-отчёт.

## Jupyter

Зарегистрировать ядро внутри `.venv` и запускать Jupyter из активированного окружения:

```bash
python -m ipykernel install --prefix .venv --name mlops-course --display-name "MLOps (Python 3.12)"
python -m jupyterlab
```

В ноутбуке выбрать `MLOps (Python 3.12)`. Проверять, что `sys.executable` указывает на проектную `.venv`.

## Обучение и анализ

Открыть `01_training.ipynb` и выполнить Restart Kernel / Run All. Notebook сам читает CSV через boto3, без предварительного ручного скачивания и скрытых ячеек подготовки. Он показывает аудит дедупликации, train-only EDA, предобработку, baseline/Ridge, validation и итоговую test-оценку.

Результаты видны в ячейках ноутбука. В конце выполнения ноутбук записывает метрики в `outputs/training_metrics.json`.

Чтение и подготовка вынесены в `mlops_project/data.py`, модель/метрики — в `mlops_project/training.py`. Оба notebook и batch-скрипт используют эти функции.

Основная метрика — MAE в GBP, дополнительные — RMSE в GBP и R². Март — train, июнь — validation, сентябрь — test; статистики обработки обучаются только на train. Удаляются точные повторы всех исходных полей; один listing_id в разные даты сохраняется. Дорогие объявления не отбрасываются для улучшения метрики. Обоснование постановки, признаков, imputer/scaler/OHE и ограничений — в [01_training.ipynb](01_training.ipynb).

## Сохранение и загрузка Pipeline

Открыть `02_pipeline.ipynb` в проектном ядре `MLOps (Python 3.12)` и выполнить Restart Kernel / Run All. Notebook сам читает данные из S3, формирует временные выборки и обучает Pipeline на марте. Он использует те же десять исходных признаков и `Ridge(alpha=1.0)`, что и первый notebook.

`ColumnTransformer` применяет медианное заполнение и масштабирование к семи числовым полям, заполнение и OneHotEncoder — к трём категориальным. Обучаемые статистики получаются только из train. В `models/model.pkl` через `pickle` сохраняется весь обученный Pipeline с предобработкой и моделью.

Затем notebook загружает файл и вызывает `predict` на исходных признаках. Загруженная модель применяет сохранённые преобразования без нового `fit`. Notebook сравнивает прогнозы до и после сохранения на одинаковом `X_validation`, проверяет пропуски и неизвестные категории, а также загрузку и прогноз в отдельном Python-процессе.

При каждом полном запуске создаётся `models/model.pkl`. Каталог `models/` исключён из Git. Для загрузки артефакта нужны совместимые зависимости из `requirements/` и пакет `mlops_project` из этого репозитория.

## Эксперименты MLflow

`03_mlflow.ipynb` выполняет первый блок ДЗ2. Нужны проектная `.venv` с
`requirements/dev.txt`, ядро `MLOps (Python 3.12)` и S3-настройки из раздела выше.
Из корня репозитория в активированном окружении:

```bash
python -m jupyterlab 03_mlflow.ipynb
```

Выбрать проектное ядро и выполнить **Restart Kernel / Run All**. Установка
проверена с MLflow **3.18.1**, Python 3.12.3 на macOS arm64; runtime-версии ДЗ1
сохранены. MLflow используется как Python-библиотека с локальным Tracking.

Notebook один раз читает S3 через общий `data.py`, сохраняет прежнюю очистку и
временные части. Он создаёт два независимых Pipeline из `training.py`:
`Ridge(alpha=1.0)` и `Ridge(alpha=10.0)`. Предобработка и solver `lsqr` одинаковые,
fit только на марте. Пара alpha зафиксирована до обучения. Сравнение идёт по
июньской MAE, затем test-метрики сентября записываются в те же два run без нового
fit. Сентябрь уже изучен в ДЗ1, поэтому повторная оценка не считается новым
независимым holdout.

Для каждого run записываются alpha, solver и validation/test MAE, RMSE и R².
Сохраняется свой полный Pipeline с предобработкой и общим Python-пакетом.
Итоговая таблица читает параметры, метрики и URI моделей через `mlflow.search_runs()`.

Проверенные результаты на 6 846 validation- и 6 621 test-строках:

| Alpha | Validation MAE, GBP | Validation RMSE, GBP | Validation R² | Test MAE, GBP | Test RMSE, GBP | Test R² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 113,967690 | 416,388868 | 0,159149 | 111,534034 | 440,812915 | 0,114776 |
| 10 | 112,397662 | 416,685982 | 0,157949 | 109,973136 | 440,966354 | 0,114160 |

По заранее выбранной June MAE предпочтительна alpha=10: ошибка меньше примерно
на 1,57 GBP. RMSE немного выше, R² ниже; это описательное сравнение двух
настроек без утверждения о статистической значимости. Модели экспериментов
хранятся отдельно от `models/model.pkl`, используемого API.

SQLite — `outputs/mlflow/mlflow.db`, артефакты — `outputs/mlflow/artifacts/`.
Эти generated файлы исключены из Git и Docker context; результаты сравнения
сохранены в notebook. Новый полный запуск создаёт новую серию. Таблица показывает
текущие модели, предыдущая история сохраняется. Для выполнения блока сервер,
UI и Registry не требуются.

## Тестирование

Из корня репозитория в активированном `.venv`:

```bash
python -m pip install -r requirements/test.txt
pytest
```

Тесты проверяют чтение и подготовку данных, временной split, конфликтующие записи
и неверные значения, обработку пропусков и новых категорий, число прогнозов
и совпадение после сохранения Pipeline. Отдельный тест запускает batch-функцию
на четырёх синтетических train-строках и проверяет отчёт и сохранённую модель.
API проверяется через FastAPI TestClient: успешные прогнозы совпадают с прямым
`predict`, а неверные запросы возвращают `422`.

Используются восемь синтетических строк, подменённый S3-клиент и временная модель.
Настоящие credentials, `.env`, S3, Docker и предварительное обучение не нужны.
Тестовые модели создаются во временных каталогах; `models/model.pkl` не используется.
`requirements/test.txt` включает pinned runtime и тестовые инструменты; устанавливать
Jupyter и MLflow для запуска тестов не требуется.

## GitHub Actions

Workflow [`.github/workflows/tests.yml`](.github/workflows/tests.yml) настроен на
события `push` и `pull_request`. Один job на Ubuntu 24.04 получает код, настраивает
Python 3.12, устанавливает `requirements/test.txt`, выполняет `pip check` и `pytest`.
Используются те же синтетические данные и временные модели, что в локальных тестах.

Статус и логи каждого шага доступны во вкладке
[Actions](https://github.com/AlexYolguin/mlOps/actions) и в проверках Pull Request.

## Batch-обучение

Из активированного проектного окружения запустить:

```bash
python -m mlops_project.train
```

Скрипт читает S3 через общую функцию загрузки, проверяет и очищает данные, обучает Pipeline на марте, вычисляет метрики на июне и сентябре и сохраняет весь обученный объект в `models/model.pkl`. В stdout выводятся агрегаты источника, очистки и метрики. Ошибка чтения, обучения или сохранения даёт ненулевой код завершения.

Путь артефакта можно задать аргументом:

```bash
python -m mlops_project.train --model-path models/model.pkl
```

## Обучение в Docker

Нужны работающий Docker Engine, Docker Compose и заполненная локальная `.env`. Запускать команды из корня репозитория.

```bash
docker compose up --build --abort-on-container-exit --exit-code-from train train
```

Compose собирает `Dockerfile.train` с Python 3.12 и runtime-зависимостями, передаёт S3-настройки из `.env` при запуске и выполняет `python -m mlops_project.train`. Процесс работает от пользователя `app`. Завершение `train` с кодом `0` означает успешное обучение и сохранение модели.

Проверить состояние и журнал:

```bash
docker compose ps -a
docker compose logs train
```

Именованный volume `model-data` подключён в `/app/models`, модель находится в `/app/models/model.pkl` внутри контейнера. Docker хранит этот volume отдельно от локального каталога `models/`. Volume сохраняется после завершения контейнера; сервис API подключает тот же артефакт с правом только на чтение.

Проверенный запуск завершился с кодом `0`. На 6 621 тестовом объявлении MAE составила около 111,53 GBP, RMSE — 440,81 GBP, R² — 0,115. Модель из volume загружена в отдельном контейнере и выполнила прогноз при заблокированных вызовах обучения и S3.

При повторном запуске нужно заново выполнить обучение:

```bash
docker compose up --build --force-recreate --abort-on-container-exit --exit-code-from train train
```

Остановить и убрать контейнеры можно командой `docker compose down`. Именованный volume с моделью сохраняется.

## API и полный запуск Compose

Полный запуск проверен в Linux arm64: Compose завершил `train` с кодом `0`, затем поднял API; запрос из примера ниже вернул HTTP `200`.

Из корня репозитория запустить:

```bash
docker compose up --build
```

Compose сначала запускает обучение. Сервис `api` зависит от `train` с `condition: service_completed_successfully` и стартует после завершения обучения с кодом `0`. Отдельный `Dockerfile.api` использует те же runtime-зависимости. API получает `MODEL_PATH=/app/models/model.pkl` и подключает `model-data:/app/models:ro`. При старте он один раз загружает готовый Pipeline, а запросы выполняют только `predict`; повторного обучения и чтения S3 в API нет. S3-переменные передаются только сервису `train`.

API доступен на `http://127.0.0.1:8000`, интерактивная документация Swagger — [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs). Порт Compose опубликован только на `127.0.0.1` этого компьютера.

Для запуска в фоне:

```bash
docker compose up --build -d
docker compose ps -a
docker compose logs train api
```

В `POST /predict` передаётся один JSON-объект со всеми десятью исходными признаками. Пример запроса из другого терминала:

```bash
curl --fail-with-body --request POST http://127.0.0.1:8000/predict \
  --header 'Content-Type: application/json' \
  --data '{
    "latitude": 51.5074,
    "longitude": -0.1278,
    "accommodates": 2,
    "bathrooms": 1,
    "bedrooms": 1,
    "beds": 1,
    "minimum_nights": 2,
    "neighbourhood_cleansed": "Westminster",
    "property_type": "Entire rental unit",
    "room_type": "Entire home/apt"
  }'
```

Каждый ключ обязателен, но значение может быть `null`: сохранённый imputer заполнит пропуск. Числовые признаки принимают конечные числа, без преобразования строк или boolean. Границы соответствуют проверке обучающих данных: широта от −90 до 90, долгота от −180 до 180, `accommodates` и `minimum_nights` не меньше 1, `bathrooms`, `bedrooms` и `beds` не меньше 0. Категориальные признаки принимают строки; неизвестные категории обрабатывает сохранённый OneHotEncoder. Лишние поля, в том числе `price`, `listing_id` и `snapshot_date`, запрещены.

В ответе JSON с единственным полем `price_gbp` — числовым прогнозом цены в GBP. Ridge может вернуть отрицательный прогноз; API возвращает его без обрезания. Ограничения качества разобраны в первом notebook; доступность HTTP сама по себе не подтверждает качество модели.

Фактический ответ для указанного примера в проверенном Linux-контейнере:

```json
{"price_gbp": 283.07927987314645}
```

Это прогноз учебной модели для данного входа и артефакта; конкретное число не является частью контракта для других объявлений.

Шесть допустимых запросов, включая все `null`, неизвестную категорию, дробные ванные, допустимые нули и другой порядок ключей, совпали с прямым `Pipeline.predict` с разницей `0` GBP. Одиннадцать нарушений схемы и ещё пять запросов с неконечными числами или некорректным JSON вернули `422`. Swagger `/docs` и OpenAPI вернули `200`.

API читает полный Pipeline размером 5 855 байт из того же volume в режиме `ro`; загрузка при старте и прогноз без вызовов обучения/S3 проверены отдельным Linux-контейнером. При изолированной проверке отказа `train` с кодом `1` сервис API остался в состоянии `Created` и не стартовал, даже когда в volume уже находилась готовая модель.

Для остановки:

```bash
docker compose down
```

Volume сохраняется. Чтобы заново обучить модель и загрузить новый артефакт в API, сначала выполнить `docker compose down` без `-v`, затем `docker compose up --build`. Новый процесс API загрузит модель после успешного нового обучения.

Повторный запуск `docker compose down` без `-v` → `docker compose up --build -d` проверен с сохранённым volume: обучение вновь завершилось с кодом `0`, API стартовал, пример запроса повторно вернул `283.07927987314645` GBP.

## Локальный запуск API

Из корня репозитория в активированном проектном `.venv`, после создания локального `models/model.pkl` вторым notebook или batch-скриптом:

```bash
python -m uvicorn mlops_project.api:app --host 127.0.0.1 --port 8000
```

Локальный API использует `models/model.pkl` на компьютере. Модель из именованного Docker volume этим запуском не подключается. Контракт `/predict` и адрес `/docs` совпадают с контейнерным запуском.

## Процесс разработки

Все рабочие ветки — `feature/<этап>`, включая настройку и документацию. Этапы идут от актуального `main` через проверку diff, commit, PR и merge. Первый этап — `feature/setup`; локальные изменения сами по себе не подтверждают PR или сдачу.

ДЗ1 включает два notebook, batch-обучение, FastAPI и отдельные Dockerfile для обучения и API. Полный `docker compose up --build`, порядок запуска, `POST /predict` и повторный запуск с сохранённым volume проверены. `03_mlflow.ipynb` добавляет первый блок ДЗ2: параметры, метрики, полные Pipeline и сравнение двух экспериментов.

## Технические справочники

Условия и баллы определяет PDF курса `MLOps_Проект.pdf`: ДЗ1 на с. 1–2, ДЗ2 на с. 2–3. Следующие ссылки уточняют использование библиотек и не добавляют требований к ДЗ:

- [boto3: настройка и credentials](https://boto3.amazonaws.com/v1/documentation/api/latest/guide/quickstart.html)
- [boto3: get_object](https://boto3.amazonaws.com/v1/documentation/api/latest/reference/services/s3/client/get_object.html)
- [pandas.read_csv](https://pandas.pydata.org/docs/reference/api/pandas.read_csv.html)
- [scikit-learn: установка в изолированное окружение](https://scikit-learn.org/stable/install.html)
