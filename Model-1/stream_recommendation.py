"""
Student Stream Recommendation System
------------------------------------
Recommends Science / Commerce / Humanities for Class 11
based on Class 5–10 marks, and suggests best 3-subject combination.
"""

import pandas as pd
import numpy as np
from pathlib import Path


# -------------------------------------------------
# 1. Configuration
# -------------------------------------------------
STREAMS = {
    "Science": [
        "score_math",
        "score_computer",
        "score_life_science",
        "score_physical_science",
    ],
    "Commerce": [
        "score_math",
        "score_computer",
        "score_english",
    ],
    "Humanities": [
        "score_bengali",
        "score_english",
        "score_history",
        "score_geography",
    ],
}

# Weights for the final stream score
WEIGHT_MEAN = 0.45          # overall average
WEIGHT_RECENT = 0.30        # Class 9 & 10 performance
WEIGHT_CONSISTENCY = 0.15   # lower std = more consistent
WEIGHT_TREND = 0.10         # improving trend is good


# -------------------------------------------------
# 2. Load & clean data
# -------------------------------------------------
def load_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    # Forward-fill student name
    df["student_name"] = df["student_name"].ffill()

    # Ensure numeric
    score_cols = [c for c in df.columns if c.startswith("score_")]
    df[score_cols] = df[score_cols].apply(pd.to_numeric, errors="coerce")

    return df.sort_values("standard").reset_index(drop=True)


# -------------------------------------------------
# 3. Feature calculation for a group of subjects
# -------------------------------------------------
def calc_subject_stats(df: pd.DataFrame, subjects: list) -> dict:
    """Calculate mean, recent mean, consistency and trend for each subject."""
    stats = {}

    for subj in subjects:
        series = df[subj].dropna()
        if len(series) == 0:
            continue

        mean_score = series.mean()
        recent = series.tail(2).mean()          # Class 9 & 10
        std = series.std(ddof=0)
        consistency = max(0, 100 - std)         # higher = more consistent

        # Simple linear trend (slope)
        x = np.arange(len(series))
        if len(series) >= 2:
            slope = np.polyfit(x, series.values, 1)[0]
        else:
            slope = 0.0

        stats[subj] = {
            "mean": round(mean_score, 2),
            "recent": round(recent, 2),
            "std": round(std, 2),
            "consistency": round(consistency, 2),
            "trend": round(slope, 2),
        }

    return stats


def stream_score(subject_stats: dict) -> float:
    """Weighted score for a whole stream (0–100)."""
    if not subject_stats:
        return 0.0

    means = [v["mean"] for v in subject_stats.values()]
    recents = [v["recent"] for v in subject_stats.values()]
    consistencies = [v["consistency"] for v in subject_stats.values()]
    trends = [v["trend"] for v in subject_stats.values()]

    avg_mean = np.mean(means)
    avg_recent = np.mean(recents)
    avg_consistency = np.mean(consistencies)
    avg_trend = np.mean(trends)

    # Normalize trend contribution (roughly -5 to +5 → 0 to 100 scale)
    trend_component = np.clip(50 + avg_trend * 8, 0, 100)

    score = (
        WEIGHT_MEAN * avg_mean
        + WEIGHT_RECENT * avg_recent
        + WEIGHT_CONSISTENCY * avg_consistency
        + WEIGHT_TREND * trend_component
    )
    return round(score, 2)


# -------------------------------------------------
# 4. Main recommendation engine
# -------------------------------------------------
def recommend_stream(df: pd.DataFrame) -> dict:
    student = df["student_name"].iloc[0]
    results = {}

    for stream_name, subjects in STREAMS.items():
        stats = calc_subject_stats(df, subjects)
        score = stream_score(stats)

        # Rank subjects inside the stream by a combined strength metric
        ranked = sorted(
            stats.items(),
            key=lambda x: (0.5 * x[1]["mean"] + 0.3 * x[1]["recent"] + 0.2 * x[1]["consistency"]),
            reverse=True,
        )

        results[stream_name] = {
            "score": score,
            "subject_stats": stats,
            "ranked_subjects": ranked,
        }

    # Best stream
    best_stream = max(results, key=lambda s: results[s]["score"])
    best_info = results[best_stream]

    # Best 3 subjects (or all if fewer than 3)
    top_subjects = [s[0].replace("score_", "").replace("_", " ").title()
                    for s in best_info["ranked_subjects"][:3]]

    return {
        "student": student,
        "all_streams": results,
        "recommended_stream": best_stream,
        "stream_score": best_info["score"],
        "best_subject_combination": top_subjects,
        "detailed_stats": best_info["subject_stats"],
    }


# -------------------------------------------------
# 5. Pretty print
# -------------------------------------------------
def print_report(report: dict):
    print("=" * 65)
    print(f"  STREAM RECOMMENDATION REPORT")
    print(f"  Student : {report['student']}")
    print("=" * 65)

    print("\nStream Strength Scores:")
    print("-" * 40)
    for stream, info in sorted(report["all_streams"].items(),
                               key=lambda x: x[1]["score"], reverse=True):
        marker = "  ← RECOMMENDED" if stream == report["recommended_stream"] else ""
        print(f"  {stream:<12} : {info['score']:6.2f}{marker}")

    print("\n" + "-" * 40)
    print(f"Recommended Stream for Class 11 : {report['recommended_stream']}")
    print(f"Suggested Subject Combination   : {', '.join(report['best_subject_combination'])}")
    print("-" * 40)

    print("\nDetailed Subject Analysis (Recommended Stream):")
    print(f"{'Subject':<22} {'Mean':>7} {'Recent':>8} {'Consistency':>12} {'Trend':>8}")
    print("-" * 60)
    for subj, st in report["detailed_stats"].items():
        name = subj.replace("score_", "").replace("_", " ").title()
        print(f"{name:<22} {st['mean']:7.1f} {st['recent']:8.1f} {st['consistency']:12.1f} {st['trend']:+8.2f}")

    print("\n" + "=" * 65)


# -------------------------------------------------
# 6. Run
# -------------------------------------------------
if __name__ == "__main__":
    csv_path = Path("student_marks.csv")
    df = load_data(csv_path)

    print("\nLoaded marks (Class 5 → 10):\n")
    print(df.to_string(index=False))
    print()

    report = recommend_stream(df)
    print_report(report)
