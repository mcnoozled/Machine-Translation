#!/usr/bin/env python3
"""ЛР № 4. Воспроизводимый расчёт оценки качества машинного перевода.

Один запуск пересчитывает все таблицы работы из трёх входных файлов:

    data/evaluation_dataset.csv     segment_id,source,reference,marian,nllb,llm
    results/mqm_annotations.csv     segment_id,system,error_type,severity,span,comment
    results/postediting_time.csv    segment_id,system,seconds,words,edited

Результаты (в каталог results/):
    metrics.csv            корпусные BLEU, chrF, chrF++ (и COMET, если посчитан)
    signatures.json        сигнатуры sacreBLEU и версии библиотек
    segment_scores.csv     посегментные sentence-BLEU, chrF (и COMET)
    mqm_summary.csv        число ошибок по severity, штраф P_s и штраф на 1000 слов
    mqm_segment_penalties.csv
    mtpe_summary.csv       секунды, слова, часы, WPH
    comparison.csv         итоговая сравнительная таблица (шаг 12)
    correlation.csv        корреляция Спирмена chrF ↔ MQM (шаг 13)

Примеры запуска:
    python evaluate.py                   # без COMET
    python evaluate.py --comet           # COMET: GPU, если есть, иначе CPU
    python evaluate.py --comet --gpus 0  # COMET принудительно на CPU
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from importlib import metadata
from pathlib import Path

import pandas as pd
from sacrebleu.metrics import BLEU, CHRF

SYSTEMS = ["marian", "nllb", "llm"]
SYSTEM_NAMES = {"marian": "MarianMT", "nllb": "NLLB", "llm": "LLM"}
WEIGHTS = {"minor": 1, "major": 5, "critical": 20}          # учебная конфигурация, не официальная формула MQM
ERROR_TYPES = {
    "Accuracy/Mistranslation", "Accuracy/Omission", "Accuracy/Addition", "Terminology",
    "Linguistic/Grammar", "Linguistic/Spelling", "Style", "Audience appropriateness", "Design/Markup",
}
# Правило подсчёта слов (одинаковое для MQM и MTPE): последовательности латинских букв и цифр,
# дефис и апостроф внутри слова не разбивают его (take-off = 1 слово, 200 = 1 слово, Hz = 1 слово).
WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*")
COMET_MODEL = "Unbabel/wmt22-comet-da"


def count_words(text: str) -> int:
    return len(WORD_RE.findall(str(text)))


def version(package: str) -> str:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return "не установлен"


# ------------------------------------------------------------------ шаг 1
def load_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str)
    required = {"segment_id", "source", "reference", *SYSTEMS}
    missing = required - set(df.columns)
    assert not missing, f"Missing columns: {missing}"
    assert df["segment_id"].is_unique, "segment_id повторяется"
    assert len(df) >= 12, f"Сегментов {len(df)}, нужно не меньше 12"
    empty = df[list(required)].isna() | (df[list(required)].apply(lambda c: c.str.strip()) == "")
    assert not empty.any().any(), f"Пустые значения: {empty.sum()[empty.sum() > 0].to_dict()}"
    return df


# ------------------------------------------------------------------ шаги 2–4
def sacrebleu_scores(df: pd.DataFrame):
    bleu, chrf, chrfpp = BLEU(), CHRF(word_order=0), CHRF(word_order=2)
    sent_bleu = BLEU(effective_order=True)      # для отдельных предложений, как рекомендует sacreBLEU
    reference = df["reference"].tolist()
    corpus = []
    for name in SYSTEMS:
        hyp = df[name].tolist()
        b = bleu.corpus_score(hyp, [reference])
        corpus.append({
            "system": name, "Система": SYSTEM_NAMES[name],
            "BLEU": round(b.score, 2),
            "chrF": round(chrf.corpus_score(hyp, [reference]).score, 2),
            "chrF++": round(chrfpp.corpus_score(hyp, [reference]).score, 2),
        })
    rows = []
    for _, row in df.iterrows():
        for name in SYSTEMS:
            rows.append({
                "segment_id": row["segment_id"], "system": name,
                "bleu_sentence": round(sent_bleu.sentence_score(row[name], [row["reference"]]).score, 2),
                "chrf_sentence": round(chrf.sentence_score(row[name], [row["reference"]]).score, 2),
            })
    signatures = {
        "BLEU": str(bleu.get_signature()),
        "sentence-BLEU": str(sent_bleu.get_signature()),
        "chrF": str(chrf.get_signature()),
        "chrF++": str(chrfpp.get_signature()),
    }
    return pd.DataFrame(corpus), pd.DataFrame(rows), signatures


# ------------------------------------------------------------------ шаг 5
def comet_scores(df: pd.DataFrame, gpus: int | None = None, batch_size: int = 8):
    """COMET для трёх систем. Возвращает (system_scores, segment_scores, info) или None при неудаче."""
    try:
        from comet import download_model, load_from_checkpoint
    except ImportError:
        print("COMET не установлен: pip install unbabel-comet (см. README)")
        return None
    try:
        import torch
        has_gpu = torch.cuda.is_available()
    except ImportError:
        has_gpu = False
    gpus = (1 if has_gpu else 0) if gpus is None else gpus
    try:
        model = load_from_checkpoint(download_model(COMET_MODEL))
    except Exception as error:                              # нет сети, нет доступа к Hugging Face и т. п.
        print(f"Модель {COMET_MODEL} не загружена: {error}")
        return None
    system_scores, segment_rows = {}, []
    for name in SYSTEMS:
        data = [{"src": r.source, "mt": getattr(r, name), "ref": r.reference} for r in df.itertuples(index=False)]
        attempts = [(gpus, batch_size), (gpus, 2), (0, 4)] if gpus else [(0, batch_size)]
        for attempt_gpus, attempt_bs in attempts:
            try:
                output = model.predict(data, batch_size=attempt_bs, gpus=attempt_gpus, progress_bar=False)
                break
            except (RuntimeError, MemoryError) as error:    # torch.OutOfMemoryError — подкласс RuntimeError
                print(f"COMET {name}: gpus={attempt_gpus}, batch={attempt_bs} — {type(error).__name__}; пробую дальше")
                if has_gpu:
                    torch.cuda.empty_cache()
        else:
            return None
        system_scores[name] = round(float(output.system_score), 4)
        segment_rows += [{"segment_id": sid, "system": name, "comet_segment": round(float(s), 4)}
                         for sid, s in zip(df["segment_id"], output.scores)]
    info = {"model": COMET_MODEL, "gpus": gpus, "unbabel-comet": version("unbabel-comet")}
    return system_scores, pd.DataFrame(segment_rows), info


# ------------------------------------------------------------------ шаги 9–10, 13
def load_annotations(path: Path, df: pd.DataFrame) -> pd.DataFrame:
    ann = pd.read_csv(path, dtype=str).fillna("")
    assert {"segment_id", "system", "error_type", "severity", "span", "comment"} <= set(ann.columns)
    bad = ann[~ann["severity"].isin(WEIGHTS)]
    assert bad.empty, f"Неизвестный severity: {bad['severity'].unique()}"
    bad = ann[~ann["error_type"].isin(ERROR_TYPES)]
    assert bad.empty, f"Тип ошибки вне профиля MQM: {bad['error_type'].unique()}"
    assert ann["system"].isin(SYSTEMS).all(), "system должен быть marian, nllb или llm"
    assert ann["segment_id"].isin(df["segment_id"]).all(), "segment_id нет в evaluation_dataset.csv"
    ann["penalty"] = ann["severity"].map(WEIGHTS)
    return ann


def mqm_tables(ann: pd.DataFrame, n_src: int):
    counts = pd.crosstab(ann["system"], ann["severity"]).reindex(index=SYSTEMS, columns=list(WEIGHTS), fill_value=0)
    summary = counts.copy()
    summary["errors"] = counts.sum(axis=1)
    summary["penalty"] = ann.groupby("system")["penalty"].sum().reindex(SYSTEMS, fill_value=0)
    summary["n_src_words"] = n_src
    summary["penalty_per_1000"] = (1000 * summary["penalty"] / n_src).round(1)
    per_segment = (ann.groupby(["segment_id", "system"], as_index=False)["penalty"].sum()
                      .rename(columns={"penalty": "mqm_penalty"}))
    return summary.reset_index(), per_segment


# ------------------------------------------------------------------ шаг 11
def mtpe_table(path: Path, df: pd.DataFrame) -> pd.DataFrame:
    pe = pd.read_csv(path)
    assert {"segment_id", "system", "seconds", "words", "edited"} <= set(pe.columns)
    per_system = pe.groupby("system")["segment_id"].nunique()
    assert (per_system.reindex(SYSTEMS, fill_value=0) >= 6).all(), f"Нужно ≥ 6 сегментов на систему: {per_system.to_dict()}"
    same = pe.groupby("system")["segment_id"].apply(frozenset)
    assert same.nunique() == 1, "У систем разный состав сегментов MTPE — сравнение WPH некорректно"
    summary = pe.groupby("system").agg(seconds=("seconds", "sum"), words=("words", "sum"))
    summary["hours"] = summary["seconds"] / 3600
    summary["wph"] = (summary["words"] / summary["hours"]).round(0)
    summary["hours"] = summary["hours"].round(4)
    summary["segments"] = pe.groupby("system")["segment_id"].nunique()
    summary["edited"] = pe.groupby("system")["edited"].sum()
    return summary.reindex(SYSTEMS).reset_index()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default=Path(__file__).resolve().parent, type=Path)
    parser.add_argument("--comet", action="store_true", help="посчитать COMET (нужен unbabel-comet)")
    parser.add_argument("--gpus", type=int, default=None, help="0 — CPU; по умолчанию GPU, если доступен")
    args = parser.parse_args()
    data, results = args.base / "data", args.base / "results"
    results.mkdir(exist_ok=True)

    df = load_dataset(data / "evaluation_dataset.csv")
    n_src = sum(count_words(s) for s in df["source"])
    metrics, segment_scores, signatures = sacrebleu_scores(df)

    metrics["COMET"] = float("nan")
    comet = comet_scores(df, args.gpus) if args.comet else None
    if comet:
        system_scores, comet_segments, info = comet
        metrics["COMET"] = metrics["system"].map(system_scores)
        segment_scores = segment_scores.merge(comet_segments, on=["segment_id", "system"], how="left")
        signatures["COMET"] = f"{info['model']}; unbabel-comet {info['unbabel-comet']}; gpus={info['gpus']}"
        comet_segments.to_csv(results / "comet_scores.csv", index=False)
    elif (results / "comet_scores.csv").exists():           # готовые оценки из среды с GPU
        saved = pd.read_csv(results / "comet_scores.csv")
        metrics["COMET"] = metrics["system"].map(saved.groupby("system")["comet_segment"].mean().round(4))
        segment_scores = segment_scores.merge(saved, on=["segment_id", "system"], how="left")
        signatures["COMET"] = "из results/comet_scores.csv"
    metrics.drop(columns="system").to_csv(results / "metrics.csv", index=False)
    segment_scores.to_csv(results / "segment_scores.csv", index=False)
    sig_path = results / "signatures.json"
    stored = json.loads(sig_path.read_text(encoding="utf-8")) if sig_path.exists() else {}
    stored.setdefault("signatures", {}).update({k: v for k, v in signatures.items()})
    stored["versions"] = {**stored.get("versions", {}),
                          **{p: version(p) for p in ("sacrebleu", "pandas", "unbabel-comet", "torch")},
                          "python": sys.version.split()[0]}
    stored.update({"n_segments": len(df), "n_src_words": n_src, "word_count_rule": WORD_RE.pattern})
    sig_path.write_text(json.dumps(stored, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    ann = load_annotations(results / "mqm_annotations.csv", df)
    mqm_summary, mqm_segments = mqm_tables(ann, n_src)
    mqm_summary.to_csv(results / "mqm_summary.csv", index=False)
    mqm_segments.to_csv(results / "mqm_segment_penalties.csv", index=False)

    mtpe = mtpe_table(results / "postediting_time.csv", df)
    mtpe.to_csv(results / "mtpe_summary.csv", index=False)

    comparison = (metrics[["system", "Система", "BLEU", "chrF", "chrF++", "COMET"]]
                  .merge(mqm_summary[["system", "errors", "penalty", "penalty_per_1000"]], on="system")
                  .merge(mtpe[["system", "seconds", "wph"]], on="system")
                  .rename(columns={"BLEU": "BLEU ↑", "chrF": "chrF ↑", "chrF++": "chrF++ ↑", "COMET": "COMET ↑",
                                   "errors": "MQM errors", "penalty": "MQM penalty ↓",
                                   "penalty_per_1000": "MQM per 1000 words ↓", "seconds": "MTPE seconds ↓",
                                   "wph": "WPH ↑"}))
    comparison.drop(columns="system").to_csv(results / "comparison.csv", index=False)

    merged = segment_scores.merge(mqm_segments, on=["segment_id", "system"], how="left")
    merged["mqm_penalty"] = merged["mqm_penalty"].fillna(0)
    from scipy.stats import spearmanr
    rows = []
    for metric in ("chrf_sentence", "bleu_sentence", "comet_segment"):
        if metric in merged and merged[metric].notna().all():
            rho, p = spearmanr(merged[metric], merged["mqm_penalty"])
            rows.append({"pair": f"{metric} ~ mqm_penalty", "n": len(merged), "spearman": round(rho, 3),
                         "p_value": round(p, 4)})
    pd.DataFrame(rows).to_csv(results / "correlation.csv", index=False)

    pd.set_option("display.width", 160)
    print("Сегментов:", len(df), "| слов в исходном корпусе:", n_src)
    print(json.dumps({k: v for k, v in signatures.items() if k in ("BLEU", "chrF", "chrF++", "COMET")},
                     ensure_ascii=False, indent=2))
    print(comparison.drop(columns="system").to_string(index=False))
    print(pd.DataFrame(rows).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
