# MLOps: учебный ML-проект

Прогнозируем `price` жилья Airbnb London в GBP по характеристикам объявления. Это регрессия, соответствующая лекции 1 и разрешённая пунктом 2 ДЗ1. Wine из семинаров используется как образец процесса, данные проекта читаются из выданного S3.

ДЗ1 проходит этапы S3 → подготовка данных → обучение → воспроизводимый Pipeline → `model.pkl` → Docker Batch → FastAPI/Compose. Первый notebook исследует данные и обучает медианный baseline и фиксированный Ridge. Второй notebook показывает сохранение и загрузку полного Pipeline. Следующие этапы — batch-обучение, API, Dockerfile и Compose. ДЗ2 продолжит этот же репозиторий.

## Структура

```text
requirements/
  runtime.in      # прямые зависимости приложения
  runtime.txt     # зафиксированные runtime-версии и их зависимости
  dev.in          # инструменты ноутбуков поверх runtime
  dev.txt         # зафиксированное полное окружение разработки
scripts/
  check_data.py   # read-only проверка S3 и схемы первых строк
mlops_project/
  data.py         # S3, валидация, exact dedup, временные выборки
  training.py     # preprocessing, baseline, Ridge и метрики
01_training.ipynb # постановка, EDA, обучение, validation/test
02_pipeline.ipynb # полный Pipeline, pickle, загрузка и прогноз
models/
  model.pkl       # создаётся вторым notebook, исключён из Git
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

Фиксация получена на macOS; `dev.txt` содержит платформенные зависимости локальных notebook-инструментов. Проверка runtime в Linux-образах будет выполнена на этапе Docker. Наличие `.txt` пока не означает проверенную переносимость контейнеров.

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

Чтение и подготовка вынесены в `mlops_project/data.py`, модель/метрики — в `mlops_project/training.py`. Оба notebook используют эти функции. Общий код также подготовлен для будущего batch-обучения.

Основная метрика — MAE в GBP, дополнительные — RMSE в GBP и R². Март — train, июнь — validation, сентябрь — test; статистики обработки обучаются только на train. Удаляются точные повторы всех исходных полей; один listing_id в разные даты сохраняется. Дорогие объявления не отбрасываются для улучшения метрики. Обоснование постановки, признаков, imputer/scaler/OHE и ограничений — в [01_training.ipynb](01_training.ipynb).

## Сохранение и загрузка Pipeline

Открыть `02_pipeline.ipynb` в проектном ядре `MLOps (Python 3.12)` и выполнить Restart Kernel / Run All. Notebook сам читает данные из S3, формирует временные выборки и обучает Pipeline на марте. Он использует те же десять исходных признаков и `Ridge(alpha=1.0)`, что и первый notebook.

`ColumnTransformer` применяет медианное заполнение и масштабирование к семи числовым полям, заполнение и OneHotEncoder — к трём категориальным. Обучаемые статистики получаются только из train. В `models/model.pkl` через `pickle` сохраняется весь обученный Pipeline с предобработкой и моделью.

Затем notebook загружает файл и вызывает `predict` на исходных признаках. Загруженная модель применяет сохранённые преобразования без нового `fit`. Notebook сравнивает прогнозы до и после сохранения на одинаковом `X_validation`, проверяет пропуски и неизвестные категории, а также загрузку и прогноз в отдельном Python-процессе.

При каждом полном запуске создаётся `models/model.pkl`. Каталог `models/` исключён из Git. Для загрузки артефакта нужны совместимые зависимости из `requirements/` и пакет `mlops_project` из этого репозитория.

## Процесс разработки

Все рабочие ветки — `feature/<этап>`, включая настройку и документацию. Этапы идут от актуального `main` через проверку diff, commit, PR и merge. Первый этап — `feature/setup`; локальные изменения сами по себе не подтверждают PR или сдачу.

Обучение интегрировано через PR #2. Ветка `feature/pipeline` содержит этап Pipeline/pickle с `02_pipeline.ipynb`. После его проверки и интеграции через PR следуют batch и API.

Docker CLI/Compose установлены, но Engine в текущей рабочей среде пока недоступен. Команды запуска контейнеров будут добавлены после реализации и проверки соответствующего этапа. Для сдачи ДЗ1 нужны два Dockerfile, общий volume, зависимость API от успешного завершения train и проверенный `POST /predict`.

## Технические справочники

Условия и баллы определяет PDF курса `MLOps_Проект.pdf`, с. 1–2. Следующие ссылки уточняют использование библиотек и не добавляют требований к ДЗ:

- [boto3: настройка и credentials](https://boto3.amazonaws.com/v1/documentation/api/latest/guide/quickstart.html)
- [boto3: get_object](https://boto3.amazonaws.com/v1/documentation/api/latest/reference/services/s3/client/get_object.html)
- [pandas.read_csv](https://pandas.pydata.org/docs/reference/api/pandas.read_csv.html)
- [scikit-learn: установка в изолированное окружение](https://scikit-learn.org/stable/install.html)
