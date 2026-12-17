from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DEFAULT_CSV = Path(__file__).resolve().parent.parent / "data" / "isolates_data.csv"
DEFAULT_OUT = Path(__file__).resolve().parent.parent / "outputs" / "isolate_summary.png"

def generate_fake_data(output_csv: str = "isolates_data.csv", seed: int = 42) -> pd.DataFrame:
    """Create a realistic synthetic CSV of microbial isolates for testing."""
    rng = np.random.default_rng(seed)
    n_isolates = 120

    samples = [f"Sample_{i:02d}" for i in range(1, 7)]
    sample_weights = np.array([0.22, 0.18, 0.20, 0.15, 0.13, 0.12])
    field_samples = rng.choice(samples, size=n_isolates, p=sample_weights)

    # Log-normal relative abundance (%) within each community sample
    community_abundance_pct = np.round(rng.lognormal(mean=-1.2, sigma=1.1, size=n_isolates), 3)

    # Roughly 68% sequenced so far
    is_sequenced = rng.random(n_isolates) < 0.68

    genera_pool = [
        ("Pseudomonas", "Pseudomonas fluorescens"),
        ("Bacillus", "Bacillus subtilis"),
        ("Streptomyces", "Streptomyces coelicolor"),
        ("Rhizobium", "Rhizobium leguminosarum"),
        ("Flavobacterium", "Flavobacterium johnsoniae"),
        ("Arthrobacter", "Arthrobacter globiformis"),
        ("Sphingomonas", "Sphingomonas paucimobilis"),
    ]
    genus_probs = np.array([0.28, 0.22, 0.16, 0.12, 0.09, 0.07, 0.06])

    best_matches = []
    for seq in is_sequenced:
        if seq:
            idx = rng.choice(len(genera_pool), p=genus_probs)
            best_matches.append(genera_pool[idx][1])
        else:
            best_matches.append("")  # Blank when not yet sequenced

    df = pd.DataFrame({
        "Isolate_ID": [f"ISO_{i:03d}" for i in range(1, n_isolates + 1)],
        "Field_Sample": field_samples,
        "Community_Abundance_Pct": community_abundance_pct,
        "Genus sp. ID best match": best_matches,
    })

    df.to_csv(output_csv, index=False)
    print(f"Saved synthetic dataset to '{output_csv}' ({len(df)} rows).")
    return df


def extract_genus(best_match: object) -> str | None:
    """Extract the first token (Genus) from 'Genus sp. ID best match' if non-blank."""
    if pd.isna(best_match):
        return None
    text = str(best_match).strip()
    if not text:
        return None
    return text.split()[0]


def summarize_and_plot(csv_path: str = "isolates_data.csv", out_png: str = "isolate_summary.png") -> None:
    """Load isolate CSV, print summary statistics, and generate summary figures."""
    df = pd.read_csv(csv_path)

    # restrict to only sequences for targeting
    df = df[(df["Target for sequencing (1%)"] == "Yes")]

    # Clean and classify sequencing status + genus
    raw_match = df["Genus sp. ID best match"]
    df["Genus"] = raw_match.apply(extract_genus)
    df["Sequenced"] = df["Genus"].notna()

    total = len(df)
    n_seq = int(df["Sequenced"].sum())
    n_unseq = total - n_seq
    frac_seq = n_seq / total if total else 0.0

    print("\n=== ISOLATE COLLECTION SUMMARY ===")
    print(f"Total isolates:      {total}")
    print(f"Sequenced isolates:  {n_seq} ({frac_seq:.1%})")
    print(f"Unsequenced:         {n_unseq} ({1 - frac_seq:.1%})")

    seq_df = df[df["Sequenced"]].copy()
    genus_counts = seq_df["Genus"].value_counts()

    print("\n--- Sequenced Genera Breakdown ---")
    for genus, count in genus_counts.items():
        pct_of_seq = count / n_seq if n_seq else 0.0
        pct_of_all = count / total if total else 0.0
        print(f"  {genus:<18} {count:>3}  ({pct_of_seq:.1%} of sequenced | {pct_of_all:.1%} of all isolates)")

    # Optional additional summaries if columns exist
    sample_summary = None
    if "Community" in df.columns:
        sample_summary = (
            df.groupby("Community", observed=False)
            .agg(
                Total=("Isolate_ID", "count") if "Isolate_ID" in df.columns else ("Sequenced", "count"),
                Sequenced=("Sequenced", "sum"),
            )
        )
        sample_summary["Unsequenced"] = sample_summary["Total"] - sample_summary["Sequenced"]
        sample_summary["Frac_Sequenced"] = sample_summary["Sequenced"] / sample_summary["Total"]
        print("\n--- Progress by Field Sample ---")
        print(sample_summary.to_string())

    abundance_col_name = "% abundance by media type (CFUperML/Sum(CFUperML by media))"
    has_abundance = abundance_col_name in df.columns
    if has_abundance:
        df["Community_Abundance_Pct"] = pd.to_numeric(df[abundance_col_name], errors="coerce")
        print("\n--- Community Abundance (%) by Sequencing Status ---")
        print(
            df.groupby("Sequenced")["Community_Abundance_Pct"]
            .describe()[["count", "mean", "50%", "min", "max"]]
            .rename(index={False: "Unsequenced", True: "Sequenced"})
            .to_string()
        )

    # Create 2x2 summary figure
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle("Microbial Isolate Sequencing & Community Summary", fontsize=15, fontweight="bold", y=0.98)

    # Panel A: Overall fraction sequenced
    ax_seq = axes[0, 0]
    bars_seq = ax_seq.bar(
        ["Sequenced", "Unsequenced"],
        [n_seq, n_unseq],
        color=["#2b8cbe", "#bdbdbd"],
        edgecolor="black",
        linewidth=0.6,
    )
    ax_seq.set_title(f"Sequencing Progress ({frac_seq:.1%} Sequenced)", fontsize=12, fontweight="bold")
    ax_seq.set_ylabel("Number of Isolates")
    ax_seq.set_ylim(0, max(n_seq, n_unseq, 1) * 1.18)
    for bar in bars_seq:
        h = bar.get_height()
        pct = h / total * 100 if total else 0
        ax_seq.annotate(
            f"{int(h)}\n({pct:.1f}%)",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    # Panel B: Breakdown of genera (sequenced isolates)
    ax_gen = axes[0, 1]
    if len(genus_counts) > 0:
        genus_plot = genus_counts.sort_values(ascending=True)
        bars_gen = ax_gen.barh(genus_plot.index, genus_plot.values, color="#4eb3d3", edgecolor="black", linewidth=0.6)
        ax_gen.tick_params(axis="y", labelsize=8)  #
        ax_gen.set_title("Genus Breakdown (Sequenced Isolates)", fontsize=12, fontweight="bold")
        ax_gen.set_xlabel("Isolate Count")
        ax_gen.set_xlim(0, genus_plot.values.max() * 1.22)
        for bar in bars_gen:
            w = bar.get_width()
            pct = w / n_seq * 100 if n_seq else 0
            ax_gen.annotate(
                f" {int(w)} ({pct:.0f}%)",
                xy=(w, bar.get_y() + bar.get_height() / 2),
                va="center",
                ha="left",
                fontsize=8.0,
            )
    else:
        ax_gen.text(0.5, 0.5, "No sequenced isolates found", ha="center", va="center")
        ax_gen.set_title("Genus Breakdown (Sequenced Isolates)", fontsize=12, fontweight="bold")

    # Panel C: Stacked counts by field sample
    ax_samp = axes[1, 0]
    if sample_summary is not None and len(sample_summary) > 0:
        x = np.arange(len(sample_summary))
        ax_samp.bar(x, sample_summary["Sequenced"], label="Sequenced", color="#2b8cbe", edgecolor="black", linewidth=0.5)
        ax_samp.bar(
            x,
            sample_summary["Unsequenced"],
            bottom=sample_summary["Sequenced"],
            label="Unsequenced",
            color="#d9d9d9",
            edgecolor="black",
            linewidth=0.5,
        )
        ax_samp.set_xticks(x)
        ax_samp.set_xticklabels(sample_summary.index, rotation=25, ha="right")
        ax_samp.set_ylabel("Isolate Count")
        ax_samp.set_title("Isolates per Field Sample", fontsize=12, fontweight="bold")
        ax_samp.legend(frameon=True)
    else:
        ax_samp.text(0.5, 0.5, "No 'Field_Sample' column found", ha="center", va="center")
        ax_samp.set_title("Isolates per Field Sample", fontsize=12, fontweight="bold")

    # Panel D: Community abundance distribution (log scale)
    ax_ab = axes[1, 1]
    if has_abundance and df["Community_Abundance_Pct"].dropna().gt(0).any():
        seq_ab = df.loc[df["Sequenced"], "Community_Abundance_Pct"].dropna()
        unseq_ab = df.loc[~df["Sequenced"], "Community_Abundance_Pct"].dropna()
        data_to_plot = [d[d > 0] for d in [seq_ab, unseq_ab] if len(d[d > 0]) > 0]
        labels_to_plot = [
            lbl for lbl, d in [("Sequenced", seq_ab), ("Unsequenced", unseq_ab)] if len(d[d > 0]) > 0
        ]
        bp = ax_ab.boxplot(data_to_plot, tick_labels=labels_to_plot, patch_artist=True)
        colors = ["#74a9cf", "#e0e0e0"]
        for patch, color in zip(bp["boxes"], colors[: len(bp["boxes"])]):
            patch.set_facecolor(color)
        ax_ab.set_yscale("log")
        ax_ab.set_ylabel("Community Abundance (%) [log scale]")
        ax_ab.set_title("Community Abundance by Sequencing Status", fontsize=12, fontweight="bold")
    else:
        ax_ab.text(0.5, 0.5, "No positive 'Community_Abundance_Pct' values", ha="center", va="center")
        ax_ab.set_title("Community Abundance by Sequencing Status", fontsize=12, fontweight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(out_png, dpi=300)
    print(f"\nSaved summary figure to '{out_png}'.")
    plt.show()


if __name__ == "__main__":
    if not DEFAULT_CSV.exists():
        generate_fake_data(str(DEFAULT_CSV))
    summarize_and_plot(str(DEFAULT_CSV), DEFAULT_OUT)