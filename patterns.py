"""Descriptive timeline plot. It shows WHEN things happened relative to each other.
It does not show cause, and the caption says so."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SEV = {"none": 0.5, "": 0.5, "mild": 1, "moderate": 2, "severe": 3}


def plot_timeline(events_df, symptom=None, path=None):
    df = events_df.copy()
    df["d"] = pd.to_datetime(df["date"])
    sym = df[df.event_type == "symptom"]
    if symptom:
        sym = sym[sym["name"].str.lower().str.contains(symptom.lower())]
    starts = (df[df.event_type.isin(["medication", "treatment"])]
              .assign(k=lambda x: x["name"].str.lower().str.strip())
              .sort_values("d").drop_duplicates("k"))  # first mention only
    appts = df[df.event_type == "appointment"]

    fig, ax = plt.subplots(figsize=(11, 4.5))
    if not sym.empty:
        y = sym["severity"].map(SEV).fillna(0.5)
        ax.scatter(sym["d"], y, s=40, color="#b5532c", zorder=3, label="symptom (higher = more severe)")
    for _, r in starts.iterrows():
        ax.axvline(r["d"], color="#1f2a2e", alpha=0.35, linestyle="--")
        ax.text(r["d"], 3.35, r["name"][:18], rotation=90, va="top", fontsize=8)
    for _, r in appts.iterrows():
        ax.axvline(r["d"], color="#5d6b70", alpha=0.25, linestyle=":")
    ax.set_ylim(0, 3.5)
    ax.set_yticks([0.5, 1, 2, 3])
    ax.set_yticklabels(["not stated", "mild", "moderate", "severe"])
    ax.set_title("Timeline: symptoms, first mention of each medication/treatment (dashed), appointments (dotted)")
    ax.legend(loc="upper left", fontsize=8)
    fig.text(0.01, 0.01, "Shows timing only. Association is not cause. Discuss patterns with a practitioner.",
             fontsize=8, color="#5d6b70")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    if path:
        fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
