#!/usr/bin/env python3
"""Вычисляет попримерный WER для каждого запуска и отбирает 5 самых сложных примеров на язык."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.normalize import normalize_for_scoring, score

RUN_DIRS = [
    "outputs/whisper_ru",
    "outputs/nemotron_ru",
    "outputs/gigaam_ru",
    "outputs/whisper_en",
    "outputs/nemotron_en",
    "outputs/gigaam_en",
]


def process_run(run_dir: Path) -> dict[str, dict]:
    pred_path = run_dir / "predictions.jsonl"
    out_path = run_dir / "predictions_metrics.jsonl"
    records_by_id: dict[str, dict] = {}

    with pred_path.open("r", encoding="utf-8") as fin, out_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            rec = json.loads(line)
            lang = rec["language"]
            summary = score([rec["reference"]], [rec["hypothesis"]], lang)
            norm_hyp = normalize_for_scoring(rec["hypothesis"], lang)
            enriched = {
                **rec,
                "wer": round(summary.wer, 6),
                "cer": round(summary.cer, 6),
                "word_errors": summary.word_errors,
                "word_reference_length": summary.word_reference_length,
                "is_all_deletions": len(norm_hyp.split()) == 0,
            }
            fout.write(json.dumps(enriched, ensure_ascii=False) + "\n")
            records_by_id[rec["item_id"]] = enriched
    print(f"Сохранено: {out_path} ({len(records_by_id)} записей)")
    return records_by_id


def inspect_hardest(language: str, base_model: str, all_runs: dict[str, dict[str, dict]], top_k: int = 5) -> None:
    base_records = all_runs[f"{base_model}_{language}"]
    candidates = [
        rec for rec in base_records.values()
        if not rec["is_all_deletions"] and rec["word_reference_length"] > 0
    ]
    candidates.sort(key=lambda r: (r["wer"], r["word_errors"]), reverse=True)

    print(f"\n==================== ТОП-{top_k} ОШИБОК ({language.upper()}, базовая модель: {base_model}) ====================")
    for rank, rec in enumerate(candidates[:top_k], start=1):
        item_id = rec["item_id"]
        w = all_runs[f"whisper_{language}"][item_id]
        n = all_runs[f"nemotron_{language}"][item_id]
        g = all_runs[f"gigaam_{language}"][item_id]
        print(f"\n--- #{rank} | item_id: {item_id} | audio: {rec['audio_seconds']:.2f}s ---")
        print(f"REF      : {rec['reference']}")
        print(f"WHISPER  (WER={w['wer']:.4f}): {w['hypothesis']}")
        print(f"NEMOTRON (WER={n['wer']:.4f}): {n['hypothesis']}")
        print(f"GIGAAM   (WER={g['wer']:.4f}): {g['hypothesis']}")


def main() -> None:
    all_runs: dict[str, dict[str, dict]] = {}
    for rel in RUN_DIRS:
        p = ROOT / rel
        key = p.name
        all_runs[key] = process_run(p)

    inspect_hardest("ru", "whisper", all_runs, top_k=5)
    inspect_hardest("en", "whisper", all_runs, top_k=5)


if __name__ == "__main__":
    main()
