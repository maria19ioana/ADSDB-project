"""Shared functions for the versioned Trusted Zone quality reports."""

import json
from pathlib import Path

import matplotlib

# Generate plots without opening graphical windows.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


PROJECT_DIR = Path(__file__).resolve().parent.parent


def get_context():
    """Find the reports belonging to the configured dataset version."""

    with (PROJECT_DIR / "dataset_config.json").open(
        encoding="utf-8"
    ) as file:
        config = json.load(file)

    report_dir = (
        PROJECT_DIR
        / "quality_reports"
        / config["dataset_version"]
    )

    (report_dir / "plots").mkdir(
        parents=True,
        exist_ok=True
    )

    return config, report_dir


def read_quality(report_dir, filename, config):
    """Load a completed quality CSV and verify its structure."""

    df = pd.read_csv(
        report_dir / filename,
        keep_default_na=False
    )

    required = {
        "pair_id", "species", "status",
        "quality_action", "reason", "flags",
        "before_size_bytes",
        "formatted_sha256", "trusted_sha256"
    }

    if not required.issubset(df.columns):
        raise ValueError(
            f"{filename}: missing columns "
            f"{required - set(df.columns)}"
        )

    # Calculate the expected number of original assets.
    expected_species = (
        config["species_end"]
        - config["species_start"] + 1
    )

    expected = (
        expected_species * config["images_per_species"]
    )

    # Every original asset must appear once in the report,
    # including assets that were excluded.
    if (
        len(df) != expected
        or df["pair_id"].duplicated().any()
        or df["pair_id"].eq("").any()
    ):
        raise ValueError(
            f"{filename}: unexpected number or identity of assets"
        )

    # Verify the original species coverage.
    counts = df.groupby("species").size()

    if (
        len(counts) != expected_species
        or not counts.eq(config["images_per_species"]).all()
    ):
        raise ValueError(
            f"{filename}: unexpected original species coverage"
        )

    # Verify that the quality status and action are consistent.
    valid = (
        (
            df["status"].eq("trusted")
            & df["quality_action"].isin(["unchanged", "cleaned"])
        )
        |
        (
            df["status"].eq("excluded")
            & df["quality_action"].eq("excluded")
        )
    )

    if not valid.all():
        raise ValueError(
            f"{filename}: inconsistent quality decisions"
        )

    if df.loc[
        df["status"].eq("trusted"),
        "trusted_sha256"
    ].eq("").any():
        raise ValueError(
            f"{filename}: missing accepted checksum"
        )

    return df


def numeric(df, column):
    """Read numerical values while preserving missing measurements."""

    # Some metrics may be unavailable for invalid assets.
    if column not in df.columns:
        return pd.Series(
            np.nan,
            index=df.index,
            dtype=float
        )

    values = pd.to_numeric(
        df[column],
        errors="coerce"
    )

    # Detect unexpected invalid numerical values.
    if (
        (df[column].ne("") & values.isna()).any()
        or np.isinf(values).any()
    ):
        raise ValueError(
            f"Invalid numerical values in {column}"
        )

    return values.astype(float)


def flag_count(df, flag):
    """Count assets containing a particular quality warning."""

    return int(
        df["flags"]
        .str.split("; ")
        .apply(lambda flags: flag in flags)
        .sum()
    )


def markdown_table(df):
    """Convert a DataFrame into a Markdown table."""

    # This avoids requiring the optional tabulate library.
    def cell(value):

        if pd.isna(value):
            return "—"

        if isinstance(value, (float, np.floating)):
            return f"{value:.2f}"

        return (
            str(value)
            .replace("|", r"\|")
            .replace("\n", " ")
        )

    lines = [
        "| " + " | ".join(map(str, df.columns)) + " |",
        "| " + " | ".join(["---"] * len(df.columns)) + " |"
    ]

    for row in df.itertuples(index=False, name=None):

        lines.append(
            "| " + " | ".join(cell(v) for v in row) + " |"
        )

    return "\n".join(lines)


def quality_summary(df):
    """Summarize the quality decisions for one modality."""

    accepted = df["status"].eq("trusted")

    return {
        "Inspected": len(df),
        "Accepted": int(accepted.sum()),
        "Unchanged": int(
            df["quality_action"].eq("unchanged").sum()
        ),
        "Cleaned": int(
            df["quality_action"].eq("cleaned").sum()
        ),
        "Excluded": int((~accepted).sum()),
        "Accepted with warnings": int(
            (accepted & df["flags"].ne("")).sum()
        )
    }


def profile_quality(df, metrics, report_dir, name):
    """Compare before/after descriptive statistics."""

    retained = df[df["status"].eq("trusted")]

    profiles = []
    changes = []
    distributions = {}

    for metric, label in metrics.items():

        # Separate the three populations.
        before_all = numeric(df, f"before_{metric}")

        before_kept = numeric(
            retained, f"before_{metric}"
        )

        after_kept = numeric(
            retained, f"after_{metric}"
        )

        # Missing measurements are allowed for excluded assets,
        # but not for successfully retained assets.
        if (
            before_kept.isna().any()
            or after_kept.isna().any()
        ):
            raise ValueError(
                f"Missing retained measurement: {metric}"
            )

        stages = {
            "before_all": before_all,
            "before_retained": before_kept,
            "after_retained": after_kept
        }

        distributions[metric] = stages

        # Calculate a complete descriptive profile for each population.
        for stage, values in stages.items():

            measured = values.dropna()

            profiles.append({
                "metric": metric,
                "stage": stage,
                "assets": len(values),
                "measured": len(measured),
                "missing": int(values.isna().sum()),
                "mean": measured.mean(),
                "std": measured.std(),
                "min": measured.min(),
                "q1": measured.quantile(0.25),
                "median": measured.median(),
                "q3": measured.quantile(0.75),
                "max": measured.max()
            })

        # Compare the same retained assets before and after cleaning.
        delta = (after_kept - before_kept).dropna()

        changes.append({
            "metric": metric,
            "paired_assets": len(delta),
            "decreased": int((delta < 0).sum()),
            "unchanged": int((delta == 0).sum()),
            "increased": int((delta > 0).sum()),
            "mean_change": delta.mean(),
            "median_change": delta.median()
        })

    profile = pd.DataFrame(profiles)
    paired = pd.DataFrame(changes)

    # Save the statistical profiles and paired comparisons.
    profile.to_csv(
        report_dir / f"{name}_profiles.csv",
        index=False
    )

    paired.to_csv(
        report_dir / f"{name}_paired_changes.csv",
        index=False
    )

    # Use consistent colors across the distribution plots.
    colors = {
        "before_all": "#64748b",
        "before_retained": "#d97706",
        "after_retained": "#16803c"
    }

    labels = {
        "before_all": "A: Before (all)",
        "before_retained": "B: Before (retained)",
        "after_retained": "C: After (retained)"
    }

    columns = 2
    rows = (len(metrics) + columns - 1) // columns

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(11, 3.2 * rows),
        squeeze=False
    )

    # Create one distribution plot per quality metric.
    for ax, (metric, label) in zip(
        axes.flat, metrics.items()
    ):

        stages = distributions[metric]

        nonempty = [
            values.dropna().to_numpy()
            for values in stages.values()
            if values.notna().any()
        ]

        if nonempty:

            # Use identical histogram bins for a fair comparison.
            bins = np.histogram_bin_edges(
                np.concatenate(nonempty),
                bins=25
            )

            for stage, values in stages.items():

                values = values.dropna()

                if len(values):

                    # Use percentages rather than absolute counts
                    # because the population sizes may differ.
                    ax.hist(
                        values,
                        bins=bins,
                        histtype="step",
                        weights=np.full(
                            len(values),
                            100 / len(values)
                        ),
                        color=colors[stage],
                        linewidth=1.6,
                        linestyle=(
                            "--"
                            if stage == "before_retained"
                            else "-"
                        )
                    )

        else:

            ax.text(
                0.5,
                0.5,
                "No measured values",
                ha="center",
                va="center",
                transform=ax.transAxes
            )

        ax.set_title(label)
        ax.set_ylabel("% of measured assets")
        ax.grid(axis="y", alpha=0.2)

    # Hide unused subplot positions.
    for ax in list(axes.flat)[len(metrics):]:
        ax.set_visible(False)

    handles = [
        Line2D(
            [0],
            [0],
            color=colors[stage],
            label=labels[stage],
            linestyle=(
                "--"
                if stage == "before_retained"
                else "-"
            )
        )
        for stage in colors
    ]

    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=3,
        frameon=False
    )

    fig.tight_layout(rect=(0, 0, 1, 0.94))

    fig.savefig(
        report_dir / "plots" / f"{name}_distributions.png",
        dpi=180
    )

    plt.close(fig)

    # Create a compact table for the final Markdown report.
    # The complete descriptive profiles remain available in CSV.
    comparison = profile.pivot(
        index="metric",
        columns="stage",
        values="mean"
    )

    comparison = comparison.reindex(
        metrics.keys()
    ).reset_index()

    comparison = comparison.merge(
        paired[[
            "metric",
            "paired_assets",
            "mean_change"
        ]],
        on="metric"
    )

    comparison["metric"] = comparison["metric"].map(metrics)

    comparison = comparison[[
        "metric",
        "before_all",
        "before_retained",
        "after_retained",
        "paired_assets",
        "mean_change"
    ]]

    return comparison.rename(columns={
        "metric": "Metric",
        "before_all": "A mean",
        "before_retained": "B mean",
        "after_retained": "C mean",
        "paired_assets": "Paired N",
        "mean_change": "C - B"
    })


def exclusion_table(df):
    """Summarize the reasons for excluding assets."""

    reasons = df.loc[
        df["status"].eq("excluded"),
        "reason"
    ].copy()

    # Group duplicate exclusions under one common reason.
    reasons.loc[
        reasons.str.startswith("Exact duplicate of ")
    ] = "Exact pixel duplicate"

    reasons = reasons.replace("", "Unspecified")

    if reasons.empty:
        return "No assets were excluded."

    table = (
        reasons.value_counts()
        .rename_axis("Reason")
        .reset_index(name="Count")
    )

    return markdown_table(table)