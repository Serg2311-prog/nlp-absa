# Журнал экспериментов

Хронология серий, команды запуска и происхождение файлов `analysis_data/`. Все серии выполнены локально (Windows, Python 3.12.10, scikit-learn 1.7.2), seed 42.

## 1. Smoke (15.12.2026)

- Команда: `python scripts/run_experiments.py --profile smoke`.
- 2000 отзывов, все этапы базового конвейера; проверка работоспособности, памяти и изоляции артефактов.
- Результаты в `artifacts/runs/smoke/` (в репозиторий не входят).

## 2. Предварительный аудит и оценка ресурсов (15.12.2026)

- `scripts/pre_standard_audit.py`: SHA-256 исходного файла `e4452d44…2032`, разбиение 32 996 / 7 072 / 7 071, пересечений текстов между выборками нет, проверки разметки. Результат: `analysis_data/pre_standard_audit.json`, `general_label_investigation.json`, `general_detection_viability.json`, `schema_issues.json`, `standard_launch_plan.json`.
- Для General найдены только оценки 0–5; трёхклассовая тональность General исключена из основного сравнения.
- `scripts/benchmark_resources.py` на 5000 и 10 000 отзывах: `analysis_data/resource_benchmark_*.json`. По его итогам `char_max_features` снижен до 60 000.

## 3. Базовая серия, профиль standard (15.12.2026)

- Команда: `python scripts/run_experiments.py --profile standard --resume`; недостающие конфигурации символьного и гибридного TF-IDF дополнены `scripts/complete_sparse_gaps.py` (часть матриц прерывалась защитой от нехватки памяти).
- Этапы и файлы `analysis_data/`: EDA (`eda_summary.json`, `split_meta.json`), базовые методы на валидации (`baselines_val.json`), абляция предобработки P0–P4 (`preprocessing_ablation.json`, `best_preprocessing.json`, `preprocessing_examples.json`), разреженные и плотные признаки на валидации (`sparse_features.json`, `dense_features.json`), финальная оценка Word TF-IDF на тесте (`final_test.json`, 14 оценок), анализ ошибок (`errors_*.json`), двухэтапная схема (`two_stage_pipeline.json`).
- Этап `class_imbalance` не выполнил ни одной конфигурации: проверка свободной памяти остановила матрицу до первой конфигурации, и был записан пустой список. Файл исключён из публикации; в `run_experiments.py` добавлена проверка, чтобы пустой результат больше не сохранялся как выполненный. Сравнение с балансировкой и без неё выполнено в расширенной серии.

## 4. Контекстные эмбеддинги на GPU (16.12.2026)

- Команда: `python scripts/extract_gpu_embeddings.py` (окружение `requirements-gpu.txt`, PyTorch 2.15.0 + CUDA, float16).
- Модели и ревизии: DeepPavlov/rubert-base-cased (`4036cab6…`), ai-forever/sbert_large_nlu_ru (`89deeaa1…`), sentence-transformers/paraphrase-multilingual-mpnet-base-v2 (`4328cf26…`). Усреднение по токенам с маской, длинные тексты разбиты на фрагменты (512, 512 и 128 токенов), фрагменты усреднены с весами по числу токенов, L2-нормировка.
- Время инференса по всему корпусу: 102 / 267 / 124 с; см. `analysis_data/feature_costs.json`.
- `scripts/run_gpu_classification.py` — предварительная классификация на эмбеддингах; её файл `validation_winners.json` входит в манифест расширенной серии, но в опубликованные таблицы не включён.

## 5. Расширенная серия (16–17.12.2026)

- `python scripts/run_extended.py`: RuBERT, SBERT RU, Multilingual SBERT (готовые эмбеддинги), Word TF-IDF, Char WB TF-IDF (3–5), Hybrid TF-IDF, Word2Vec, FastText; предобработка P4.
- `python scripts/run_extended_optimized.py`: Char TF-IDF (3–6) и Char WB TF-IDF (3–6) с решателем lbfgs для логистической регрессии.
- Для каждого представления и задачи: поиск по классификатору (LogReg, LinearSVC), C ∈ {0,5; 1; 2} и балансировке на валидации; выбор лучшей сошедшейся конфигурации; кривые обучения (10–100 %, при 50 % — три зерна); вспомогательная задача General (1–4 против 5); тестовая оценка только выбранных конфигураций.
- Итог: 1440 записей (840 поиск, 490 кривые, 30 General, 80 тест), 60 предупреждений о несходимости (LogReg с решателем SAGA и балансировкой).
- Сводные таблицы `analysis_data/registry.csv`, `final_validation_selected.csv`, `test_comparison.csv` собираются из `artifacts/runs/extended*/*/result.json` скриптом `scripts/build_analysis_tables.py`. Проверка `--check` подтверждает совпадение всех 1440 записей и 80 финальных строк с опубликованными файлами (исходный порядок строк registry не восстанавливается, сравнение выполняется по ключам конфигураций). `test_comparison.csv` перезаписан в плоском формате с теми же значениями.

## Происхождение кода

SHA-256 исходных файлов, использованных в расширенной серии, записаны в манифестах запусков (`artifacts/runs/extended*/manifest.json`). Сверка с текущим репозиторием:

- совпадают все файлы `src/`, кроме `src/data_loader.py`, и `scripts/run_extended_optimized.py`;
- `src/data_loader.py` после запусков дополнен проверкой контрольной суммы в `update_passport_stats` (используется только при загрузке данных, на результаты не влияет);
- `scripts/run_extended.py` после запусков изменён: из списка признаков удалены Char TF-IDF (3–6) и Char WB TF-IDF (3–6), так как опубликованные результаты для них получены `run_extended_optimized.py` (пять незавершённых записей этих признаков в каталоге `extended` в таблицы не входят). Из-за изменения хеша возобновление старого каталога `artifacts/runs/extended` этой версией остановится на проверке манифеста; новый запуск выполняется в чистый каталог;
- `scripts/extract_gpu_embeddings.py` совпадает с хешем в манифесте `gpu_full`.

## Дополнения при подготовке к публикации (21.12.2026)

Модели не обучались, результаты экспериментов не изменялись.

- `scripts/describe_dataset.py` → `analysis_data/eda_extended.json`, `label_structure.json` (описательная статистика корпуса).
- `scripts/build_analysis_tables.py --feature-costs` → `analysis_data/feature_costs.json` (время построения признаков из журналов запусков).
- Тексты отзывов в `errors_*.json` и `preprocessing_examples.json` сокращены до 300 символов; метки и прогнозы не изменены.
- В `pre_standard_audit.json` абсолютные локальные пути заменены относительными.
- Вспомогательные скрипты проверки CUDA и сравнения CPU/GPU-реализаций логистической регрессии (`gpu_smoke.py`, `smoke_cuda_models.py`, `smoke_cuda_ovr.py`, `benchmark_gpu_logreg.py`, `prepare_gpu_benchmark.py`, `src/cuda_models.py`) перенесены в архив вне репозитория: их результаты не входят в опубликованные таблицы и выводы.
