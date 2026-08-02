from __future__ import annotations

import json
import time
from argparse import ArgumentParser
from pathlib import Path

import pandas as pd

from qac_gap.data.qac.cas_query import add_halide_to_smiles, query_cas_numbers
from qac_gap.paths import OUTPUTS_DIR, PROJECT_ROOT

DEFAULT_PREDICTION_DIR = OUTPUTS_DIR / "qac_finetune" / "predictions"

SEEDS = [42, 123, 456, 789, 2024]
HALIDES = {"Cl": "Chloride", "Br": "Bromide"}
TERMINAL = {"FOUND", "NOT_FOUND"}
CAS_COLUMNS = [f"{name}_CAS" for name in HALIDES.values()]


def result_columns(name: str) -> list[str]:
    return [
        f"{name}_CAS",
        f"{name}_CAS_status",
        f"{name}_CAS_error",
        f"{name}_CAS_http_status",
        f"{name}_CAS_attempts",
        f"{name}_CAS_discarded_numeric_synonyms",
    ]


ALL_RESULT_COLUMNS = [column for name in HALIDES.values() for column in result_columns(name)]


def load_predictions(prediction_dir: Path) -> dict[int, pd.DataFrame]:
    frames: dict[int, pd.DataFrame] = {}
    for seed in SEEDS:
        path = prediction_dir / f"qac_candidates_seed_{seed}.csv"
        frame = pd.read_csv(path)
        eligible = frame[frame["xlogp_eligible"].astype(str).str.lower().eq("true")].copy()
        eligible["candidate_rank"] = pd.to_numeric(eligible["candidate_rank"], errors="raise").astype(int)
        frames[seed] = eligible.sort_values(["candidate_rank", "SMILES"]).reset_index(drop=True)
    return frames


def initialize_cas_frame(
    frames: dict[int, pd.DataFrame], cas_output: Path
) -> pd.DataFrame:
    base = pd.concat(
        [frame[["Index", "Num_c", "SMILES", "cid", "xlogp", "candidate_name"]] for frame in frames.values()],
        ignore_index=True,
    ).drop_duplicates("SMILES")
    base = base.sort_values("SMILES").reset_index(drop=True)
    for column in ALL_RESULT_COLUMNS:
        base[column] = ""

    if cas_output.exists():
        previous = pd.read_csv(cas_output, dtype=str).set_index("SMILES")
        for column in ALL_RESULT_COLUMNS:
            if column in previous:
                mapped = base["SMILES"].map(previous[column])
                base[column] = mapped.combine_first(base[column]).fillna("")
    base[ALL_RESULT_COLUMNS] = base[ALL_RESULT_COLUMNS].astype(object)
    return base


def is_complete(row: pd.Series) -> bool:
    return all(str(row[f"{name}_CAS_status"]).upper() in TERMINAL for name in HALIDES.values())


def has_any_cas(row: pd.Series) -> bool:
    return any(str(row[column]).strip() not in {"", "nan"} for column in CAS_COLUMNS)


def save_cas(frame: pd.DataFrame, cas_output: Path) -> None:
    cas_output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(cas_output, index=False)


def query_candidate(cas_frame: pd.DataFrame, idx: int, cas_output: Path) -> None:
    smiles = str(cas_frame.at[idx, "SMILES"])
    print(f"Querying ranked candidate: {smiles}", flush=True)
    for halide, name in HALIDES.items():
        status_column = f"{name}_CAS_status"
        if str(cas_frame.at[idx, status_column]).upper() in TERMINAL:
            continue
        result = query_cas_numbers(add_halide_to_smiles(smiles, halide))
        cas_frame.at[idx, f"{name}_CAS"] = result.get("cas_numbers", "")
        cas_frame.at[idx, status_column] = result.get("cas_status", "QUERY_ERROR")
        cas_frame.at[idx, f"{name}_CAS_error"] = result.get("cas_error", "")
        cas_frame.at[idx, f"{name}_CAS_http_status"] = result.get("cas_http_status", "")
        cas_frame.at[idx, f"{name}_CAS_attempts"] = result.get("cas_attempts", "")
        cas_frame.at[idx, f"{name}_CAS_discarded_numeric_synonyms"] = result.get(
            "discarded_numeric_synonyms", 0
        )
        time.sleep(0.5)
    save_cas(cas_frame, cas_output)
    if not is_complete(cas_frame.loc[idx]):
        raise RuntimeError(f"Incomplete PubChem query for {smiles}; rerun to resume")


def next_required_smiles(
    predictions: dict[int, pd.DataFrame], cas_by_smiles: pd.DataFrame
) -> tuple[list[str], bool]:
    pending: list[str] = []
    all_resolved = True
    for seed, frame in predictions.items():
        hits = 0
        seed_resolved = False
        for row in frame.itertuples(index=False):
            cas_row = cas_by_smiles.loc[row.SMILES]
            if not is_complete(cas_row):
                pending.append(row.SMILES)
                all_resolved = False
                break
            if has_any_cas(cas_row):
                hits += 1
                if hits == 5:
                    seed_resolved = True
                    break
        if not seed_resolved:
            all_resolved = False
    return list(dict.fromkeys(pending)), all_resolved


def build_outputs(
    predictions: dict[int, pd.DataFrame], cas_frame: pd.DataFrame, prediction_dir: Path
) -> dict:
    top5_output = prediction_dir / "qac_chloride_bromide_top5_by_seed.csv"
    frequency_output = prediction_dir / "qac_chloride_bromide_top5_frequency.csv"
    summary_output = prediction_dir / "qac_chloride_bromide_top5_summary.json"
    report_output = prediction_dir / "qac_chloride_bromide_top5_report.md"
    cas_by_smiles = cas_frame.set_index("SMILES", drop=False)
    selected_frames = []
    original_slots = 0
    original_slots_with_cas = 0
    original_unique: set[str] = set()
    original_unique_with_cas: set[str] = set()

    for seed, frame in predictions.items():
        merged = frame.merge(cas_frame[["SMILES", *ALL_RESULT_COLUMNS]], on="SMILES", how="left")
        merged["has_any_halide_cas"] = merged.apply(has_any_cas, axis=1)
        selected = merged[merged["has_any_halide_cas"]].sort_values(
            ["candidate_rank", "SMILES"]
        ).head(5).copy()
        if len(selected) != 5:
            raise RuntimeError(f"seed {seed}: CAS-constrained Top5 is incomplete")
        selected["cas_constrained_rank"] = range(1, 6)
        selected_frames.append(selected)

        original = merged[merged["is_top5"].astype(str).str.lower().eq("true")]
        original_slots += len(original)
        original_slots_with_cas += int(original["has_any_halide_cas"].sum())
        original_unique.update(original["SMILES"])
        original_unique_with_cas.update(original.loc[original["has_any_halide_cas"], "SMILES"])

    selected_all = pd.concat(selected_frames, ignore_index=True)
    output_columns = [
        "training_seed", "cas_constrained_rank", "candidate_rank", "Index", "cid",
        "candidate_name", "SMILES", "xlogp", "predicted_gap", *CAS_COLUMNS,
    ]
    selected_all[output_columns].to_csv(top5_output, index=False)

    identity_columns = ["Index", "cid", "candidate_name", "SMILES", "xlogp"]
    frequency = (
        selected_all.groupby(identity_columns, dropna=False)
        .agg(
            top5_count=("training_seed", "size"),
            predicted_gap_mean=("predicted_gap", "mean"),
            predicted_gap_sd=("predicted_gap", "std"),
            original_rank_mean=("candidate_rank", "mean"),
            original_rank_min=("candidate_rank", "min"),
            original_rank_max=("candidate_rank", "max"),
        )
        .reset_index()
    )
    frequency["top5_frequency"] = frequency["top5_count"] / len(SEEDS)
    frequency = frequency.merge(cas_frame[["SMILES", *CAS_COLUMNS]], on="SMILES", how="left")
    frequency = frequency.sort_values(
        ["top5_frequency", "original_rank_mean", "SMILES"], ascending=[False, True, True]
    )
    frequency.to_csv(frequency_output, index=False)

    queried = cas_frame[cas_frame.apply(is_complete, axis=1)]
    def display_path(path: Path) -> str:
        try:
            return str(path.relative_to(PROJECT_ROOT))
        except ValueError:
            return str(path)

    summary = {
        "definition": "XLogP <= 5 and a chloride or bromide PubChem synonym that passes CAS format/checksum validation",
        "commercial_availability_verified": False,
        "queried_rank_prefix_unique_candidates": int(len(queried)),
        "queried_candidates_with_any_halide_cas": int(queried.apply(has_any_cas, axis=1).sum()),
        "original_top5_slots": original_slots,
        "original_top5_slots_with_any_halide_cas": original_slots_with_cas,
        "original_top5_slot_cas_hit_rate": original_slots_with_cas / original_slots,
        "original_top5_unique_candidates": len(original_unique),
        "original_top5_unique_candidates_with_any_halide_cas": len(original_unique_with_cas),
        "original_top5_unique_cas_hit_rate": len(original_unique_with_cas) / len(original_unique),
        "seeds": SEEDS,
        "top5_by_seed_path": display_path(top5_output),
        "frequency_path": display_path(frequency_output),
    }
    summary_output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# 有效氯化盐/溴化盐 CAS 约束下的 Top5",
        "",
        "- 条件：XLogP <= 5，且氯化盐或溴化盐至少一种在 PubChem 同义词中包含通过格式与校验位验证的 CAS。",
        "- 注意：该条件只证明 PubChem 可解析到 CAS，不代表已验证供应商现货或可采购性。",
        f"- 为严格确定 Top5，按每个 Seed 的原始排名查询到第 5 个 CAS 命中为止；共查询 {len(queried)} 个排名前缀候选。",
        f"- 原 Top5 槽位 CAS 命中率：{original_slots_with_cas}/{original_slots} ({original_slots_with_cas / original_slots:.1%})。",
        f"- 原 Top5 去重候选 CAS 命中率：{len(original_unique_with_cas)}/{len(original_unique)} ({len(original_unique_with_cas) / len(original_unique):.1%})。",
        "",
        "## CAS 约束 Top5 入选频率",
        "",
        "| 候选 | CID | XLogP | 原排名均值（范围） | 五 Seed 入选率 | CAS |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in frequency.itertuples(index=False):
        name = row.candidate_name if isinstance(row.candidate_name, str) and row.candidate_name else f"Index {row.Index}"
        cas_values = sorted(
            {
                value.strip()
                for column in CAS_COLUMNS
                for value in str(getattr(row, column)).split(",")
                if value.strip() and value.strip() != "nan"
            }
        )
        lines.append(
            f"| {name} | {int(row.cid)} | {float(row.xlogp):.2f} | "
            f"{row.original_rank_mean:.2f} ({int(row.original_rank_min)}-{int(row.original_rank_max)}) | "
            f"{row.top5_frequency:.0%} | {', '.join(cas_values)} |"
        )
    report_output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = ArgumentParser(description="Select Cl/Br salts with validated CAS numbers.")
    parser.add_argument("--prediction-dir", type=Path, default=DEFAULT_PREDICTION_DIR)
    args = parser.parse_args()
    prediction_dir = args.prediction_dir.resolve()
    cas_output = prediction_dir / "qac_ranked_chloride_bromide_cas.csv"
    predictions = load_predictions(prediction_dir)
    cas_frame = initialize_cas_frame(predictions, cas_output)
    save_cas(cas_frame, cas_output)

    while True:
        cas_by_smiles = cas_frame.set_index("SMILES", drop=False)
        pending, resolved = next_required_smiles(predictions, cas_by_smiles)
        if resolved:
            break
        for smiles in pending:
            idx = cas_frame.index[cas_frame["SMILES"].eq(smiles)][0]
            query_candidate(cas_frame, idx, cas_output)

    build_outputs(predictions, cas_frame, prediction_dir)
    print(f"Report: {prediction_dir / 'qac_chloride_bromide_top5_report.md'}", flush=True)


if __name__ == "__main__":
    main()
