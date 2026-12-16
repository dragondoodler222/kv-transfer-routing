# Question-by-question comparison of two record parquet files.
# Duplicate MMLU questions share question_id and are paired in (subtask, question) order.

from pathlib import Path

import polars as pl

from kvrelay.evaluation import records

KEY = ["benchmark", "question_id", "copy"]


def main(ours_path: Path, theirs_path: Path) -> None:
    columns = ["benchmark", "question_id", "score"]
    copy = pl.int_range(pl.len()).over("benchmark", "question_id").alias("copy")
    order = ["benchmark", "subtask", "question"]
    ours = records.load(ours_path).sort(order).select(*columns, copy)
    theirs = records.load(theirs_path).sort(order).select(*columns, copy)
    joined = ours.join(theirs, on=KEY, suffix="_theirs")
    matched = joined.group_by("benchmark").agg(
        pl.len().alias("matched"),
        pl.col("score").mean().alias("ours"),
        pl.col("score_theirs").mean().alias("theirs"),
        (pl.col("score") == pl.col("score_theirs")).mean().alias("agreement"),
    )
    benchmarks = pl.concat([ours.select("benchmark"), theirs.select("benchmark")]).unique()
    summary = benchmarks.join(matched, on="benchmark", how="left")
    unmatched = (
        ("only_ours", ours.join(theirs, on=KEY, how="anti")),
        ("only_theirs", theirs.join(ours, on=KEY, how="anti")),
    )
    for name, frame in unmatched:
        counts_frame = frame.group_by("benchmark").len().rename({"len": name})
        summary = summary.join(counts_frame, on="benchmark", how="left")
    counts = pl.col("matched", "only_ours", "only_theirs")
    summary = summary.with_columns(counts.fill_null(0)).sort("benchmark")
    with pl.Config(tbl_rows=-1, tbl_cols=-1, float_precision=4):
        print(summary)
