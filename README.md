# Titanic — ML & DL Final Project

Проект решает задачу бинарной классификации `Survived` в соревновании Kaggle Titanic.

В проекте реализованы EDA, предобработка данных, Feature Engineering, Classic ML, бустинги, DNN, ансамбли и несколько вариантов валидации.

## Результаты

### Основной pipeline

Основной запуск проекта использует `5-fold Stratified Cross-Validation`.

Лучшей моделью по средней CV accuracy стал **XGBoost**:

| Model | CV Accuracy |
| --- | ---: |
| XGBoost | **0.8395** |
| CatBoost | 0.8361 |
| LightGBM | 0.8316 |
| Random Forest | 0.8260 |
| Logistic Regression | 0.8238 |
| KNN | 0.8193 |

**Kaggle Public Score: 0.76315**

После выбора лучшей модели она обучается на полном train dataset и используется для генерации `submission.csv`.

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
- Feature Engineering:
  - `FamilySize`
  - `IsAlone`
  - `Title`
  - `CabinKnown`
  - `FarePerPerson`
- Ensembles: averaging, Voting, weighted Voting, Stacking.
- Генерация итогового `submission.csv`.

## Структура проекта

```text
titanic-ml-dl/
├── data/
├── notebooks/
│   └── titanic_final.ipynb
├── outputs/
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── features.py
│   ├── modeling.py
│   ├── cross_validate.py
│   └── train.py
├── config.py
├── config.yaml
├── main.py
├── requirements.txt
├── PROJECT_NOTES.md
└── README.md
```

## Архитектура

Проект разделён на отдельные модули:

- `src/data.py` — загрузка данных.
- `src/features.py` — Feature Engineering.
- `src/modeling.py` — создание моделей и preprocessing pipeline.
- `src/cross_validate.py` — cross-validation и оценка моделей.
- `src/train.py` — финальное обучение лучшей модели.
- `config.yaml` — единая конфигурация проекта.
- `config.py` — загрузка параметров из YAML.
- `main.py` — основная точка запуска pipeline.

## Запуск

### 1. Установка зависимостей

```bash
pip install -r requirements.txt
```

### 2. Данные

Поместите файлы соревнования Titanic:

```text
data/
├── train.csv
└── test.csv
```

В Kaggle стандартный путь к данным также определяется автоматически.

### 3. Запуск pipeline

```bash
python main.py
```

Pipeline:

1. загружает данные;
2. создаёт engineered-признаки;
3. строит preprocessing pipeline;
4. сравнивает модели через 5-fold Stratified CV;
5. выбирает лучшую модель;
6. обучает её на полном train dataset;
7. сохраняет результаты.

Результаты сохраняются в:

```text
outputs/results.csv
outputs/submission.csv
```

## Config

Основные настройки проекта находятся в `config.yaml`.

В конфигурации задаются:

- random seed;
- количество CV-фолдов;
- пути к данным;
- используемые признаки;
- список моделей;
- гиперпараметры моделей.

`config.py` загружает настройки из YAML и предоставляет их остальным модулям проекта.

## Notebook

`notebooks/titanic_final.ipynb` содержит полный экспериментальный этап проекта:

- EDA;
- preprocessing;
- Classic ML;
- boosting;
- DNN;
- Feature Engineering;
- ансамбли;
- сравнение результатов.

Notebook сохранён вместе с результатами выполнения ячеек и визуализациями.
