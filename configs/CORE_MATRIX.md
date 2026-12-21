# STANDARD CORE Experiment Matrix

Сформировано по результатам SMOKE (256 experiments) без полного декартова перебора.
P4 **не** фиксируется заранее как лучшая предобработка: ablation выполняется заново на полном train.

## Изоляция

- SMOKE legacy: `artifacts/metrics/` (сохраняется)
- STANDARD: `artifacts/runs/standard/` + `data/splits/standard/`
- Ключи целостности: `dataset_hash`, `config_hash`, `split_hash`, `code_version`, `profile`

## Ограничение general

- Detection `general`: **CORE** (оба класса есть)
- Sentiment 3-class `general`: **исключён** из основного сравнения (нет оценок 6–10)
- Binary sentiment `general`: **EXTENDED** (несопоставимо с 3-class)

Основные сопоставимые аспекты тональности: `food`, `interior`, `service`.

## CORE (обязательно)

| ID | Фактор | Фиксировано | Варьируется |
|----|--------|-------------|-------------|
| B | Baselines | raw text | Majority, Rule-Based, Stratified Dummy × detection(all viable) × sentiment(food/interior/service) |
| C | Preprocessing ablation | Word TF-IDF + LogReg + cw=None + C=1 | P0–P4 |
| D1 | Word TF-IDF | best prep from C, cw=None, C=1 | LogReg, LinearSVC, MNB, CNB × tasks |
| D2 | Char TF-IDF | best prep, cw=None, C=1 | LogReg, LinearSVC × tasks |
| D3 | Hybrid TF-IDF | best prep, cw=None, C=1 | LogReg, LinearSVC × tasks |
| E1 | Word2Vec | best prep, avg embeddings, cw=None | LogReg, LinearSVC × tasks |
| E2 | FastText | best prep, cw=None | LogReg, LinearSVC × tasks |
| F | Class imbalance | best prep + Word TF-IDF + LogReg/LinearSVC | cw=None vs balanced |
| H | Final test | configs fixed on val | Word TF-IDF + LogReg/LinearSVC (и лучшие по val при наличии) |
| I | Error analysis | final predictions | qualitative+quantitative |
| J | Two-stage | Word TF-IDF + LogReg | food/interior/service |

## EXTENDED (после CORE)

- Learning curves 10–100%
- Binary sentiment for `general`
- Char ngram 3–6 / analyzer=char

## OPTIONAL

- Multi-seed stability
- Extra C grid {0.5, 1, 2}

## Контроль

Один фактор за раз; одинаковые splits; test только после фиксации.
