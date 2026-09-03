# Titanic — ML & DL Final Project

Проект решает задачу бинарной классификации `Survived` в соревновании Kaggle Titanic.

В проекте реализованы EDA, предобработка данных, Feature Engineering, Classic ML, бустинги, DNN, ансамбли, несколько вариантов валидации и отдельные режимы `train`, `inference` и `tuning`.

## Результаты

### Основной pipeline

Основной pipeline использует `5-fold Stratified Cross-Validation`.

После настройки XGBoost через `RandomizedSearchCV` лучшая средняя CV accuracy составила:

| Model | CV Accuracy |
| --- | ---: |
| XGBoost tuned | **0.8462** |
| CatBoost | 0.8361 |
| LightGBM | 0.8316 |
| Random Forest | 0.8260 |
| Logistic Regression | 0.8238 |
| KNN | 0.8193 |

**Kaggle Public Score: 0.76315**

Лучшие параметры XGBoost:

```yaml
n_estimators: 200
max_depth: 2
learning_rate: 0.1
subsample: 0.9
colsample_bytree: 0.8
reg_lambda: 1.0
```

### Эксперименты в notebook

На hold-out validation были получены следующие результаты:

| Model | Validation Accuracy |
| --- | ---: |
| Random Forest tuned | **0.871508** |
| XGBoost | **0.871508** |
| DNN | 0.865922 |
| Logistic Regression | 0.865922 |
| LightGBM | 0.843575 |
| CatBoost | 0.843575 |
| KNN baseline | 0.821229 |

Также были проверены Voting, Stacking и усреднение нескольких boosting-моделей, но они не улучшили лучший отдельный результат.

## Что реализовано

- EDA: статистики, распределения, анализ `Survived`, `Age`, `Sex`, `Pclass`.
- Предобработка: обработка пропусков, масштабирование, One-Hot Encoding.
- Валидация: hold-out и `StratifiedKFold` на 5 фолдах.
- Classic ML: KNN, Logistic Regression, Decision Tree, Random Forest.
- Boosting: CatBoost, LightGBM, XGBoost.
- DNN: MLP, BatchNorm, Dropout, разные активации, оптимизаторы, scheduler, Early Stopping, `pos_weight`, Embedding для `Title`.
- Feature Engineering: `FamilySize`, `IsAlone`, `Title`, `CabinKnown`, `FarePerPerson`.
- Ensembles: averaging, Voting, weighted Voting, Stacking.
- Hyperparameter tuning через `RandomizedSearchCV`.
- Сохранение обученной модели в `joblib`.
- Отдельный inference без повторного обучения.
- Генерация `submission.csv`.

## Структура проекта

```text
titanic-ml-dl/
├── data/
├── models/
├── notebooks/
│   └── titanic_final.ipynb
├── outputs/
├── src/
│   ├── __init__.py
│   ├── cross_validate.py
│   ├── data.py
│   ├── features.py
│   ├── inference.py
│   ├── modeling.py
│   ├── train.py
│   └── tuning.py
├── config.py
├── config.yaml
├── main.py
├── requirements.txt
├── PROJECT_NOTES.md
└── README.md
```

## Архитектура

- `src/data.py` — загрузка данных.
- `src/features.py` — Feature Engineering.
- `src/modeling.py` — preprocessing pipeline и создание моделей.
- `src/cross_validate.py` — cross-validation и сравнение моделей.
- `src/train.py` — финальное обучение и сохранение лучшей модели.
- `src/inference.py` — загрузка сохранённой модели и получение предсказаний.
- `src/tuning.py` — подбор гиперпараметров XGBoost.
- `config.yaml` — единая конфигурация проекта.
- `config.py` — загрузка параметров из YAML.
- `main.py` — единая точка запуска.

## Установка

```bash
pip install -r requirements.txt
```

Проект рассчитан на Python 3.12.

## Данные

Поместите файлы соревнования Titanic:

```text
data/
├── train.csv
└── test.csv
```

В Kaggle стандартный путь соревнования также определяется автоматически.

## Режимы запуска

### Train

```bash
python main.py train
```

Режим:
1. загружает данные;
2. создаёт engineered-признаки;
3. строит preprocessing pipeline;
4. сравнивает модели через 5-fold Stratified CV;
5. выбирает лучшую модель;
6. обучает её на полном train dataset;
7. сохраняет обученную модель;
8. создаёт итоговый submission.

Результаты:

```text
outputs/results.csv
outputs/submission.csv
models/best_model.joblib
```

### Inference

```bash
python main.py inference
```

Режим не запускает cross-validation и повторное обучение. Он загружает сохранённую модель, делает Feature Engineering для test dataset, получает предсказания и сохраняет `outputs/submission.csv`.

### Tuning

```bash
python main.py tuning
```

Режим выполняет подбор гиперпараметров XGBoost через `RandomizedSearchCV` и тот же `StratifiedKFold`, который используется в основном pipeline.

После поиска лучшие параметры автоматически записываются в `config.yaml`.

## Config

Основные настройки находятся в `config.yaml`:

- random seed;
- количество CV-фолдов;
- пути к данным и outputs;
- путь для сохранения модели;
- используемые признаки;
- список моделей;
- гиперпараметры моделей.

`config.py` загружает значения из YAML и предоставляет их остальным модулям проекта.

## Notebook

`notebooks/titanic_final.ipynb` содержит экспериментальный этап проекта: EDA, preprocessing, Classic ML, boosting, DNN, Feature Engineering, ансамбли и сравнение моделей.

Notebook сохранён вместе с результатами выполнения ячеек и визуализациями.

## Git

Локальные данные, outputs, модели, PyCharm settings и служебные файлы исключены через `.gitignore`.

```text
data/*.csv
outputs/*.csv
models/
.idea/
__pycache__/
.ipynb_checkpoints/
catboost_info/
```
