# kaggle-supervised-ml

Два соревнования Kaggle на scikit-learn: классификация нефтегазовых месторождений (суша или море)
и регрессия критической температуры сверхпроводников.

[![CI](https://github.com/radif-ru/kaggle-supervised-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/radif-ru/kaggle-supervised-ml/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![pandas](https://img.shields.io/badge/pandas-3.1-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Jupyter](https://img.shields.io/badge/notebooks-Jupyter-F37626?logo=jupyter&logoColor=white)](notebooks)
[![uv](https://img.shields.io/badge/uv-managed-DE5FE9?logo=uv&logoColor=white)](https://docs.astral.sh/uv/)
[![Ruff](https://img.shields.io/badge/lint-ruff-D7FF64?logo=ruff&logoColor=black)](https://docs.astral.sh/ruff/)
[![Kaggle](https://img.shields.io/badge/Kaggle-2%20competitions-20BEFF?logo=kaggle&logoColor=white)](#результаты)

Проект выполнен в рамках дисциплины «Машинное обучение с учителем» магистерской
программы [«Обработка данных и применение искусственного интеллекта»](https://eis2.mephi.ru/programs/Program/Details/1354)
(направление 01.04.02 «Прикладная математика и информатика»),
[Институт интеллектуальных кибернетических систем](https://icis.mephi.ru/)
[НИЯУ МИФИ](https://mephi.ru/).

## Задача

| Соревнование | Задача | Данные | Метрика |
|--------------|--------|--------|---------|
| [Oil & Gas Field Classification Challenge](https://www.kaggle.com/competitions/oil-gas-field-classification-challenge-2026) | по геологии и географии месторождения определить, на суше оно, в море или и там и там | 309 месторождений в обучении, 133 в тесте, 19 признаков | F1 |
| [Superconductivity Prediction](https://www.kaggle.com/competitions/superconductivity-prediction-2026) | предсказать критическую температуру сверхпроводника по химическому составу и свойствам элементов | 17 010 материалов в обучении, 4 253 в тесте, 167 признаков | MSE |

Каждое решение — ноутбук с полным циклом: анализ данных, предобработка, Feature Engineering,
анализ и отбор признаков, сравнение нескольких моделей, подбор гиперпараметров, выбор модели,
предсказание для теста и скриншот лидерборда.

## Результаты

| Соревнование | Итоговая модель | Кросс-валидация | Публичный лидерборд | Место на 04.12.2026 |
|--------------|-----------------|-----------------|---------------------|---------------------|
| Oil & Gas | мягкое голосование: логистическая регрессия, случайный лес, kNN по координатам | F1 weighted 0,877 (5×3 фолда) | F1 0,87520 | 12 из 38 |
| Superconductivity | среднее Extra Trees и градиентного бустинга | MSE 82,9, R² 0,93 (5 фолдов) | MSE 81,86357 | 3 из 10 |

## Принципы реализации

- **Без утечек на валидации.** Все преобразования, которые учатся на данных (импутация,
  one-hot, масштабирование, признак соседей по карте), живут внутри `Pipeline` и обучаются
  только на обучающих фолдах. Признак «тип ближайших месторождений» на обучающей выборке
  считается out-of-fold — объект не видит собственную метку.
- **Признаки из предметной области.** Составные описания геологии (`SALT/PASSIVE MARGIN`)
  разложены на термины; координаты восстановлены по бассейну, стране и региону; для
  сверхпроводников — признаки семейств (купраты Cu + O, железосодержащие, редкоземельные) и
  доли кислорода и меди. Признак `is_cuprate` — самый важный в модели температуры.
- **Честный выбор модели.** На 309 месторождениях разница между моделями меньше разброса между
  фолдами, поэтому сравнение — на повторной стратифицированной кросс-валидации, а решение и его
  причина записаны в ноутбуке.
- **Воспроизводимость.** Все генераторы случайных чисел зафиксированы (`RANDOM_STATE = 42`),
  зависимости закреплены в `uv.lock`. Повторный запуск ноутбуков воспроизводит весь текстовый
  вывод и файлы посылок, отправленные на Kaggle: для месторождений — байт в байт, для
  сверхпроводников — с расхождением порядка 1e-14 из-за порядка суммирования в параллельных
  деревьях.
- **Данные не в репозитории.** Правила Kaggle запрещают распространять данные соревнований:
  ноутбуки ищут их в `data/` (см. [data/README.md](data/README.md)), а CI проверяет
  сохранённые результаты.

## Запуск

```bash
uv sync
# данные соревнований — в data/oil-gas/ и data/superconductivity/ (см. data/README.md)
cd notebooks
uv run jupyter nbconvert --to notebook --execute --inplace oil_gas_classification.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace superconductivity_regression.ipynb
```

Ноутбуки пишут файлы посылок в `submissions/`. Ноутбук по месторождениям выполняется около двух
минут, по сверхпроводникам — около десяти (подбор гиперпараметров ансамблей на 17 тыс. строк).

## Проверки

```bash
uv run ruff check .
uv run ruff format --check .
uv run python -m unittest discover -s tests -t . -v
# с данными в data/ — повторный запуск ноутбуков и сверка вывода с сохранённым
RERUN_NOTEBOOKS=1 uv run python -m unittest discover -s tests -t . -v
```

Тесты проверяют, что ноутбуки выполнены целиком и по порядку без ошибок, ключевые результаты на
месте, нет локальных путей и следов Colab, скриншот лидерборда вложен, а посылки совпадают с
форматом соревнований (колонки, число строк, индексы, классы). CI на GitHub Actions выполняет
линтер, проверку форматирования и тесты.

## Структура проекта

```text
kaggle-supervised-ml/
├── notebooks/
│   ├── oil_gas_classification.ipynb       # месторождения: суша или море (F1)
│   └── superconductivity_regression.ipynb # критическая температура (MSE)
├── submissions/                           # файлы, отправленные на Kaggle
│   ├── oil_gas_submission.csv
│   └── superconductivity_submission.csv
├── data/README.md                         # как скачать данные соревнований
├── tests/test_notebooks.py                # проверки ноутбуков и посылок
├── .github/workflows/ci.yml               # ruff и тесты
├── pyproject.toml                         # зависимости и настройки ruff
└── uv.lock
```

## Автор

[Радиф Илалтдинов](https://radif.ru)
