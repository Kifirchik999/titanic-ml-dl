# Titanic — ML & DL Final Project

Проект решает задачу бинарной классификации `Survived` в Kaggle Titanic и закрывает чеклист по Classic ML, DL, бустингам, Feature Engineering, ансамблям и валидации.

## Результат

На использованном hold-out разбиении лучший accuracy составил **0.871508**. Такой результат получили tuned Random Forest и XGBoost. Для финального submission в notebook выбран tuned Random Forest.

Ключевые результаты:

| Model | Validation accuracy |
|---|---:|
| Random Forest tuned | **0.871508** |
| XGBoost | **0.871508** |
| DNN | 0.865922 |
| Logistic Regression | 0.865922 |
| LightGBM | 0.843575 |
| CatBoost | 0.843575 |
| KNN baseline | 0.821229 |

Ансамбли Voting, Stacking и усреднение трех бустингов были проверены, но не улучшили лучший отдельный результат.

## Что реализовано

- EDA: статистики, распределения, анализ `Survived`, `Age`, `Sex`, `Pclass`.
- Предобработка: пропуски, масштабирование, One-Hot Encoding, корреляции, константные признаки, выбросы.
- Валидация: hold-out и `StratifiedKFold` на 5 фолдах.
- Classic ML: KNN, Logistic Regression, Decision Tree, Random Forest.
- Boosting: CatBoost, LightGBM, XGBoost.
- DNN: MLP, BatchNorm, Dropout, разные активации, оптимизаторы, scheduler, Early Stopping, `pos_weight`, Embedding для `Title`.
- Feature Engineering: `FamilySize`, `IsAlone`, `Title`, `CabinKnown`, `FarePerPerson`.
- Ensembles: averaging, Voting, weighted Voting, Stacking с Logistic Regression и Ridge.
- Итоговая таблица моделей и генерация `submission.csv`.

## Структура

```text
titanic_final_project/
├── config.py
├── main.py
├── requirements.txt
├── README.md
├── PROJECT_NOTES.md
├── data/
├── outputs/
├── notebooks/
│   └── titanic_final.ipynb
└── src/
    ├── __init__.py
    ├── features.py
    └── modeling.py
```

## Запуск

### 1. Установка окружения

```bash
pip install -r requirements.txt
```

### 2. Данные

Локально положите `train.csv` и `test.csv` соревнования Titanic в папку `data/`. В Kaggle стандартный путь соревнования определяется автоматически.

### 3. Один основной запуск

```bash
python main.py
```

Скрипт:

1. загружает данные;
2. создает engineered-признаки;
3. строит preprocessing pipeline;
4. сравнивает основные модели через 5-fold Stratified CV;
5. обучает лучшую модель на полном train;
6. сохраняет `outputs/results.csv` и `outputs/submission.csv`.

## Config

В `config.py` можно менять random seed, число фолдов, используемые модели, пути к данным и основные гиперпараметры.

## Почему финально Random Forest

На hold-out он разделил первое место с XGBoost (`0.871508`), при этом оказался проще как финальный воспроизводимый вариант. Более сложные ансамбли не дали прироста, поэтому выбор сделан по validation metric, а не по сложности архитектуры.
