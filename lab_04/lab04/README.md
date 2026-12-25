# ЛР № 4. Оценка качества машинного перевода (вариант 3)

Медицина: кардиология и кардиохирургия. Три системы (MarianMT, NLLB, LLM `controlled`) на 12 одинаковых сегментах:
BLEU, chrF, chrF++, COMET, MQM, MTPE и выбор workflow.

## Как воспроизвести
1. Ноутбук: открыть `LAB_04.ipynb` в Google Colab, положить `lab02_results.zip` и `lab03_results.zip` в `lab04/input/`,
   `Среда выполнения → Выполнить все`. COMET: GPU T4 желательно, CPU допустим.
2. Без ноутбука: `pip install -r requirements.txt`, затем
   `python evaluate.py` (без COMET) или `python evaluate.py --comet` (`--gpus 0` — только CPU).
   Скрипт пересчитывает `results/*.csv` из `data/evaluation_dataset.csv`, `results/mqm_annotations.csv`,
   `results/postediting_time.csv`.

## Структура
- `data/evaluation_dataset.csv` — единый набор: segment_id, source, reference, marian, nllb, llm
- `data/source_en.md`, `data/reference_ru.md`, `data/glossary.csv` — исходник, эталон, глоссарий (ЛР № 1–2)
- `results/metrics.csv`, `results/signatures.json` — корпусные метрики, сигнатуры, версии
- `results/segment_scores.csv`, `results/comet_scores.csv` — посегментные оценки
- `results/mqm_annotations.csv`, `results/mqm_summary.csv`, `results/mqm_detailed_cases.csv` — MQM
- `results/postediting_time.csv`, `results/mtpe_summary.csv` — MTPE и WPH
- `results/comparison.csv`, `results/correlation.csv` — итоговое сопоставление
- `mqm_guideline.md` — правила разметки; `report.md` — отчёт; `figures/` — рисунки

## Версии
sacreBLEU 2.6.0, unbabel-comet 2.3.1, pandas 2.2.3, Python 3.13.18.
Сигнатуры — `results/signatures.json`.
