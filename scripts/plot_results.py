"""Draw the results chart for the README from the evaluations in evals/.

    python scripts/plot_results.py            # writes docs/results.png

Needs matplotlib (pip install matplotlib). Rows with no results yet are left out.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from reboot3.agent.evaluate import load  # noqa: E402

# (row label, evaluation folder per model). Top row first.
ROWS = [
    ("Real robot", {"Haiku": "real-haiku", "Opus": "real-opus"}),
    ("Sim, realistic", {"Haiku": "simr-haiku", "Opus": "simr-opus"}),
    ("Sim, realistic,\ncoarse tools", {"Haiku": "simr-coarse-haiku", "Opus": "simr-coarse-opus"}),
    ("Sim, tilted camera", {"Haiku": "simt-haiku", "Opus": "simt-opus"}),
    ("Sim, tilted camera,\ncoarse tools", {"Haiku": "simt-coarse-haiku", "Opus": "simt-coarse-opus"}),
]
# Fixed categorical order (validated: CVD and normal-vision separation pass).
COLOURS = {"Haiku": "#257de0", "Opus": "#f47230"}
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def tally(name: str) -> tuple[int, int] | None:
    trials = load(ROOT / "evals" / name / "results.jsonl")
    return (sum(t.success for t in trials), len(trials)) if trials else None


def main() -> None:
    rows = [(label, {m: tally(e) for m, e in evals.items()}) for label, evals in ROWS]
    rows = [(label, r) for label, r in rows if any(r.values())]
    models = list(COLOURS)
    bar_h, gap = 0.34, 0.06

    fig, ax = plt.subplots(figsize=(8, 0.9 + 0.95 * len(rows)), dpi=150)
    for i, (label, r) in enumerate(rows):
        for j, m in enumerate(models):
            result = r[m]
            if result is None:
                continue
            ok, n = result
            y = i + (j - (len(models) - 1) / 2) * (bar_h + gap)
            ax.barh(y, 100 * ok / n, height=bar_h, color=COLOURS[m], edgecolor="white", linewidth=1)
            ax.text(100 * ok / n + 1.5, y, f"{ok}/{n}", va="center", ha="left", fontsize=9, color=TEXT)

    ax.set_yticks(range(len(rows)), [label for label, _ in rows], fontsize=10, color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, 112)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"], fontsize=9, color=MUTED)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0)

    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOURS[m]) for m in models]
    ax.legend(handles, [f"Claude {m}" for m in models], loc="lower center", bbox_to_anchor=(0.45, 1.0),
              ncol=len(models), frameon=False, fontsize=9, labelcolor=TEXT)
    ax.set_title("Missions completed: find the red brick and stop 150-300 mm from it",
                 fontsize=11, color=TEXT, loc="left", pad=28)
    fig.text(0.01, 0.01, "Coarse tools: drives up to 1.5 m and no advice to approach in steps; all safety stops kept.\n"
             "Tilted camera: over-reads distance more the further away the brick is, as the real camera did.",
             fontsize=7.5, color=MUTED, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    out = ROOT / "docs" / "results.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, facecolor="white")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
