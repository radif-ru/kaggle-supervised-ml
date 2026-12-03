# Данные

Данные соревнований распространяются только через Kaggle и в репозиторий не входят
(правила соревнований). Скачайте их после принятия правил соревнования и разложите так:

```text
data/
├── oil-gas/               # Oil & Gas Field Classification Challenge
│   ├── train_oil.csv
│   └── oil_test.csv
└── superconductivity/     # Superconductivity Prediction
    ├── train.csv
    ├── formula_train.csv
    ├── test.csv
    └── formula_test.csv
```

Через [Kaggle CLI](https://github.com/Kaggle/kaggle-api):

```bash
kaggle competitions download -c oil-gas-field-classification-challenge-2026 -p data/oil-gas
kaggle competitions download -c superconductivity-prediction-2026 -p data/superconductivity
unzip -o data/oil-gas/*.zip -d data/oil-gas && unzip -o data/superconductivity/*.zip -d data/superconductivity
```
