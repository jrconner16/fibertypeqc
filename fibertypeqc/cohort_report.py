"""Self-contained cohort HTML report built only from exported result tables.

Every number and chart is read from the CSVs and ``results_manifest.json`` written by
``src.summarize_results``; the report holds no state of its own, so it can be regenerated and
audited from those files.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fibertypeqc.fiber_distributions import density, finite, interval_summary

# Reference categorical slots (light, dark), validated in fixed order for adjacent stacked fills.
CLASS_COLORS = {
    "i": ("#2a78d6", "#3987e5"),
    "iia": ("#eb6834", "#d95926"),
    "iix": ("#1baf7a", "#199e70"),
    "iib": ("#eda100", "#c98500"),
    "hybrid": ("#e87ba4", "#d55181"),
    # Never shown with the myosin classes (eMHC is labelled on its own), so it reuses a slot.
    "emhc": ("#eda100", "#c98500"),
}
OTHER_COLORS = ("#8a8984", "#a3a29c")
CLASS_LABELS = {
    "i": "Type I", "iia": "IIa", "iix": "IIx", "iib": "IIb", "emhc": "eMHC⁺", "hybrid": "Hybrid",
}  # fmt: skip
LABEL_MIN_SHARE = 0.08


def _label(name: str, labels: dict[str, str] = CLASS_LABELS) -> str:
    return labels.get(name, name)


def _pct(value: Any) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "–"
    return f"{100 * float(value):.1f}%"


def _css(classes: list[str]) -> str:
    def slots(index: int) -> str:
        lines = []
        for position, name in enumerate(classes):
            colors = CLASS_COLORS.get(name, OTHER_COLORS)
            lines.append(f"--c-{position}: {colors[index]};")
        return " ".join(lines)

    light = (
        "--surface: #fcfcfb; --surface-2: #f2f1ee; --ink: #0b0b0b; --ink-2: #52514e; "
        "--rule: #dcdbd6; " + slots(0)
    )
    dark = (
        "--surface: #1a1a19; --surface-2: #262624; --ink: #ffffff; --ink-2: #c3c2b7; "
        "--rule: #3a3936; " + slots(1)
    )
    return f"""
:root {{ color-scheme: light; {light} }}
@media (prefers-color-scheme: dark) {{
  :root:not([data-theme="light"]) {{ color-scheme: dark; {dark} }}
}}
:root[data-theme="dark"] {{ color-scheme: dark; {dark} }}
body {{ background: var(--surface); color: var(--ink); margin: 0;
  font: 14px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}
main {{ max-width: 1100px; margin: 0 auto; padding: 24px 16px 48px; }}
h1 {{ font-size: 22px; margin: 0 0 4px; }}
h2 {{ font-size: 17px; margin: 32px 0 8px; }}
h3 {{ font-size: 15px; margin: 20px 0 6px; }}
details {{ margin: 8px 0 16px; }}
summary {{ cursor: pointer; color: var(--ink-2); }}
p.meta, .note {{ color: var(--ink-2); }}
.table-wrap {{ overflow-x: auto; }}
table {{ border-collapse: collapse; font-variant-numeric: tabular-nums; margin: 8px 0; }}
th, td {{ border-bottom: 1px solid var(--rule); padding: 4px 10px; text-align: right;
  white-space: nowrap; }}
th:first-child, td:first-child {{ text-align: left; }}
th {{ color: var(--ink-2); font-weight: 600; }}
.legend {{ display: flex; flex-wrap: wrap; gap: 14px; margin: 6px 0; color: var(--ink-2); }}
.legend span::before {{ content: ""; display: inline-block; width: 10px; height: 10px;
  border-radius: 2px; margin-right: 6px; background: var(--swatch); vertical-align: -1px; }}
svg text {{ fill: var(--ink); font-size: 11px; }}
svg text.muted {{ fill: var(--ink-2); }}
svg rect.seg:hover {{ opacity: 0.85; }}
dl {{ display: grid; grid-template-columns: max-content 1fr; gap: 2px 14px; }}
dt {{ color: var(--ink-2); }}
"""


def _composition_chart(
    mouse: pd.DataFrame, classes: list[str], labels: dict[str, str] = CLASS_LABELS
) -> str:
    """Paired 100% bars per mouse: predicted (model) above finalized (after review)."""
    label_w, bar_w, bar_h, gap, group_gap = 150, 640, 16, 4, 14
    rows = []
    y = 4
    for _, row in mouse.iterrows():
        for view, title in (("predicted", "predicted"), ("final", "finalized")):
            x = label_w
            shares = [row.get(f"prop_{view}_{name}") for name in classes]
            text = f"{html.escape(str(row['mouse_id']))} · {title}"
            rows.append(
                f'<text x="{label_w - 8}" y="{y + bar_h - 4}" text-anchor="end" '
                f'class="{"" if view == "final" else "muted"}">{text}</text>'
            )
            for position, (name, share) in enumerate(zip(classes, shares, strict=True)):
                if share is None or pd.isna(share) or share <= 0:
                    continue
                width = bar_w * float(share)
                drawn = max(width - 2, 0.5)  # 2px surface gap between segments
                tip = f"{row['mouse_id']} {title}: {_label(name, labels)} {_pct(share)}"
                rows.append(
                    f'<rect class="seg" x="{x:.1f}" y="{y}" width="{drawn:.1f}" '
                    f'height="{bar_h}" rx="2" fill="var(--c-{position})">'
                    f"<title>{html.escape(tip)}</title></rect>"
                )
                if share >= LABEL_MIN_SHARE:
                    rows.append(f'<text x="{x + 4:.1f}" y="{y + bar_h - 4}">{_pct(share)}</text>')
                x += width
            y += bar_h + gap
        y += group_gap
    height = y
    return (
        f'<svg role="img" aria-label="Composition per mouse, predicted and finalized" '
        f'viewBox="0 0 {label_w + bar_w + 10} {height}" width="100%" '
        f'style="max-width:{label_w + bar_w + 10}px">' + "".join(rows) + "</svg>"
    )


def _legend(classes: list[str], labels: dict[str, str] = CLASS_LABELS) -> str:
    items = "".join(
        f'<span style="--swatch: var(--c-{position})">{html.escape(_label(name, labels))}</span>'
        for position, name in enumerate(classes)
    )
    return f'<div class="legend">{items}</div>'


def _table(frame: pd.DataFrame, columns: list[tuple[str, str, str]]) -> str:
    head = "".join(f"<th>{html.escape(title)}</th>" for _, title, _ in columns)
    body = []
    for _, row in frame.iterrows():
        cells = []
        for column, _, kind in columns:
            value = row.get(column)
            if kind == "pct":
                text = _pct(value)
            elif kind == "int":
                text = "–" if value is None or pd.isna(value) else f"{int(value)}"
            elif kind == "num":
                text = "–" if value is None or pd.isna(value) else f"{float(value):.2f}"
            else:
                text = html.escape(str(value))
            cells.append(f"<td>{text}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return (
        f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead>'
        f"<tbody>{''.join(body)}</tbody></table></div>"
    )


def _cohort_table(
    cohort: pd.DataFrame, classes: list[str], labels: dict[str, str] = CLASS_LABELS
) -> str:
    group_keys = [
        column
        for column in cohort.columns
        if column not in {"fiber_class", "view", "n_mice", "mean_proportion", "sd_proportion"}
    ]
    rows = []
    for group_values, group in cohort.groupby(group_keys, sort=True):
        group_values = group_values if isinstance(group_values, tuple) else (group_values,)
        record: dict[str, Any] = dict(zip(group_keys, group_values, strict=True))
        final = group[group["view"] == "final"].set_index("fiber_class")
        record["n_mice"] = int(final["n_mice"].max()) if not final.empty else 0
        for name in classes:
            if name in final.index:
                mean, sd = final.loc[name, "mean_proportion"], final.loc[name, "sd_proportion"]
                record[name] = f"{_pct(mean)} ± {_pct(sd)}" if not pd.isna(sd) else _pct(mean)
            else:
                record[name] = "–"
        rows.append(record)
    frame = pd.DataFrame(rows)
    columns = [(key, key, "text") for key in group_keys] + [("n_mice", "Mice", "int")]
    columns += [(name, f"{_label(name, labels)} mean ± SD", "text") for name in classes]
    return _table(frame, columns)


NUCLEI_NOTE = (
    "Nucleus positions come from the DAPI and fiber outlines. <b>Central</b>: inside a fiber, at "
    "least halfway from its edge to its centre. <b>Peripheral</b>: inside a fiber, nearer its "
    "edge. <b>Interstitial</b>: outside every segmented fiber (this includes nuclei of fibers "
    "that were not segmented). <b>Ambiguous</b>: no fiber holds most of the nucleus. A centrally "
    "nucleated fiber has at least one central nucleus; by class, over resolved fibers of that "
    "class. Nucleus counts are per whole image. The halfway cut-off has not yet been checked "
    "against manual counts."
)


def _nuclei_sections(
    mouse: pd.DataFrame,
    results_dir: Path,
    classes: list[str],
    labels: dict[str, str],
) -> list[str]:
    if "prop_centrally_nucleated" not in mouse.columns:
        return []
    counts = [
        (f"n_nuclei_{name}", f"{name.capitalize()} nuclei", "int")
        for name in ("central", "peripheral", "interstitial", "ambiguous")
        if f"n_nuclei_{name}" in mouse.columns
    ]
    sections = [
        "<h2>Nuclei</h2>",
        f'<p class="note">{NUCLEI_NOTE}</p>',
        _table(
            mouse,
            [
                ("mouse_id", "Mouse", "text"),
                ("n_fibers_nuclei_measured", "Fibers measured", "int"),
                ("prop_centrally_nucleated", "Centrally nucleated", "pct"),
            ]
            + [
                (f"prop_centrally_nucleated_{n}", f"{_label(n, labels)} centrally nucleated", "pct")
                for n in classes
            ]
            + [("mean_nuclei_per_fiber", "Nuclei per fiber", "num")]
            + counts,
        ),
    ]
    cohort_path = results_dir / "nuclear_cohort_summary.csv"
    if cohort_path.is_file():
        cohort = pd.read_csv(cohort_path, keep_default_na=False, na_values=[""])
        group_keys = [
            column
            for column in cohort.columns
            if column not in {"fiber_class", "n_mice", "mean_proportion", "sd_proportion"}
        ]
        rows = []
        for group_values, group in cohort.groupby(group_keys, sort=True):
            group_values = group_values if isinstance(group_values, tuple) else (group_values,)
            record: dict[str, Any] = dict(zip(group_keys, group_values, strict=True))
            by_class = group.set_index("fiber_class")
            record["n_mice"] = int(by_class["n_mice"].max())
            for name in ["all", *classes]:
                if name in by_class.index:
                    mean = by_class.loc[name, "mean_proportion"]
                    sd = by_class.loc[name, "sd_proportion"]
                    record[name] = f"{_pct(mean)} ± {_pct(sd)}" if not pd.isna(sd) else _pct(mean)
            rows.append(record)
        columns = [(key, key, "text") for key in group_keys] + [("n_mice", "Mice", "int")]
        columns += [("all", "Centrally nucleated mean ± SD", "text")]
        columns += [(n, f"{_label(n, labels)} mean ± SD", "text") for n in classes]
        sections += [
            '<p class="note">Cohort: mean ± SD across mice of mouse-level centrally nucleated '
            "proportions.</p>",
            _table(pd.DataFrame(rows), columns),
        ]
    return sections


MEASURE_LABELS = {
    "feret_min_um": "Minimum Feret diameter (µm)",
    "feret_min_px": "Minimum Feret diameter (pixels)",
    "area_um2": "Fiber area (µm²)",
    "area": "Fiber area (pixels)",
    "nuclei_count": "Nuclei per fiber",
}
LEVEL_TITLES = {"section": "Per section", "mouse": "Per mouse", "group": "Per group"}
NUCLEI_BINS = ("0", "1", "2", "3", "4+")


def _ticks(low: float, high: float, target: int = 6) -> list[float]:
    span = high - low
    if span <= 0:
        return [low]
    raw = span / target
    magnitude = 10 ** np.floor(np.log10(raw))
    step = next(m * magnitude for m in (1, 2, 5, 10) if m * magnitude >= raw)
    first = np.ceil(low / step) * step
    return [float(t) for t in np.arange(first, high + step / 2, step) if t <= high]


def _fmt(value: float) -> str:
    return f"{value:.0f}" if abs(value) >= 100 else f"{value:.3g}"


def _half_eye_chart(
    rows: list[tuple[str, pd.Series, str]], low: float, high: float, measure: str
) -> str:
    """One half-eye per row: density slab, 95% and 50% intervals, median dot (shared x axis)."""
    label_w, plot_w, slab_h, row_h = 170, 600, 22, 34
    scale = plot_w / (high - low)

    def x_of(value: float) -> float:
        return label_w + (min(max(value, low), high) - low) * scale

    parts = []
    y = 4
    for label, values, color in rows:
        stats = interval_summary(values)
        if not stats["n_fibers"]:
            continue
        base = y + slab_h + 2
        curve = density(values, low, high)
        if curve is not None:
            step = plot_w / curve.size
            points = " ".join(
                f"{label_w + (i + 0.5) * step:.1f},{base - v * slab_h:.1f}"
                for i, v in enumerate(curve)
            )
            parts.append(
                f'<polygon points="{label_w:.1f},{base} {points} {label_w + plot_w:.1f},{base}" '
                f'fill="{color}" fill-opacity="0.35"/>'
            )
        tip = (
            f"{label}: n = {stats['n_fibers']}, median {_fmt(stats['median'])}, "
            f"50% {_fmt(stats['q25'])}–{_fmt(stats['q75'])}, "
            f"95% {_fmt(stats['q025'])}–{_fmt(stats['q975'])}"
        )
        parts.append(
            f'<g><title>{html.escape(tip)}</title>'
            f'<line x1="{x_of(stats["q025"]):.1f}" x2="{x_of(stats["q975"]):.1f}" y1="{base}" '
            f'y2="{base}" stroke="{color}" stroke-width="1.5"/>'
            f'<line x1="{x_of(stats["q25"]):.1f}" x2="{x_of(stats["q75"]):.1f}" y1="{base}" '
            f'y2="{base}" stroke="{color}" stroke-width="4.5"/>'
            f'<circle cx="{x_of(stats["median"]):.1f}" cy="{base}" r="3.5" fill="var(--surface)" '
            f'stroke="{color}" stroke-width="2"/>'
            f'<text x="{label_w - 8}" y="{base + 4}" text-anchor="end">{html.escape(label)}</text>'
            f'<text x="{label_w + plot_w + 6}" y="{base + 4}" class="muted">'
            f"n={stats['n_fibers']}</text></g>"
        )
        y += row_h
    if not parts:
        return ""
    axis = [
        f'<line x1="{label_w}" x2="{label_w + plot_w}" y1="{y}" y2="{y}" stroke="var(--rule)"/>'
    ]
    for tick in _ticks(low, high):
        axis.append(
            f'<line x1="{x_of(tick):.1f}" x2="{x_of(tick):.1f}" y1="{y}" y2="{y + 4}" '
            f'stroke="var(--rule)"/><text x="{x_of(tick):.1f}" y="{y + 16}" text-anchor="middle" '
            f'class="muted">{_fmt(tick)}</text>'
        )
    axis.append(
        f'<text x="{label_w + plot_w / 2}" y="{y + 32}" text-anchor="middle" class="muted">'
        f"{html.escape(MEASURE_LABELS.get(measure, measure))}</text>"
    )
    width = label_w + plot_w + 60
    return (
        f'<svg role="img" aria-label="{html.escape(MEASURE_LABELS.get(measure, measure))} '
        f'distributions" viewBox="0 0 {width} {y + 40}" width="100%" '
        f'style="max-width:{width}px">' + "".join(parts + axis) + "</svg>"
    )


def _count_bars(frame: pd.DataFrame, key: str, title: str) -> str:
    """Analysis fibers per row, with the resolved count in the tooltip."""
    label_w, bar_w, bar_h, gap = 170, 520, 14, 4
    peak = max(float(frame["n_analysis"].max()), 1.0)
    parts = []
    y = 4
    for _, row in frame.iterrows():
        n = int(row["n_analysis"])
        tip = f"{row[key]}: {n} analysis fibers, {int(row['n_resolved'])} resolved"
        parts.append(
            f'<g><title>{html.escape(tip)}</title>'
            f'<text x="{label_w - 8}" y="{y + bar_h - 3}" text-anchor="end">'
            f"{html.escape(str(row[key]))}</text>"
            f'<rect x="{label_w}" y="{y}" width="{max(bar_w * n / peak, 0.5):.1f}" '
            f'height="{bar_h}" rx="2" fill="var(--ink-2)"/>'
            f'<text x="{label_w + bar_w * n / peak + 6:.1f}" y="{y + bar_h - 3}" class="muted">'
            f"{n}</text></g>"
        )
        y += bar_h + gap
    width = label_w + bar_w + 60
    return (
        f'<svg role="img" aria-label="{html.escape(title)}" viewBox="0 0 {width} {y}" '
        f'width="100%" style="max-width:{width}px">' + "".join(parts) + "</svg>"
    )


def _nuclei_bars(rows: list[tuple[str, pd.Series]]) -> str:
    """Share of fibers with 0, 1, 2, 3, and 4+ nuclei, one 100% bar per row."""
    label_w, bar_w, bar_h, gap = 170, 520, 16, 4
    parts = []
    y = 4
    for label, values in rows:
        counts = finite(values)
        if not counts.size:
            continue
        shares = [float((counts == k).mean()) for k in range(4)] + [float((counts >= 4).mean())]
        x = float(label_w)
        parts.append(
            f'<text x="{label_w - 8}" y="{y + bar_h - 4}" text-anchor="end">'
            f"{html.escape(label)}</text>"
        )
        for position, (name, share) in enumerate(zip(NUCLEI_BINS, shares, strict=True)):
            if share <= 0:
                continue
            width = bar_w * share
            tip = f"{label}: {name} nuclei {_pct(share)} of {counts.size} fibers"
            parts.append(
                f'<rect class="seg" x="{x:.1f}" y="{y}" width="{max(width - 2, 0.5):.1f}" '
                f'height="{bar_h}" rx="2" fill="var(--ink-2)" '
                f'fill-opacity="{0.15 + 0.2 * position:.2f}">'
                f"<title>{html.escape(tip)}</title></rect>"
            )
            if share >= LABEL_MIN_SHARE:
                parts.append(f'<text x="{x + 4:.1f}" y="{y + bar_h - 4}">{_pct(share)}</text>')
            x += width
        y += bar_h + gap
    if not parts:
        return ""
    legend = "".join(
        f'<span style="--swatch: color-mix(in srgb, var(--ink-2) {15 + 20 * i}%, transparent)">'
        f"{name} nuclei</span>"
        for i, name in enumerate(NUCLEI_BINS)
    )
    width = label_w + bar_w + 10
    return (
        f'<div class="legend">{legend}</div>'
        f'<svg role="img" aria-label="Nuclei per fiber" viewBox="0 0 {width} {y}" width="100%" '
        f'style="max-width:{width}px">' + "".join(parts) + "</svg>"
    )


def _levels(fibers: pd.DataFrame) -> list[tuple[str, list[tuple[str, pd.DataFrame]]]]:
    """(level, [(label, fibers)]) for sections, mice, and condition groups when present."""
    keys = [
        column
        for column in fibers.columns
        if column not in {"image_id", "mouse_id", "section_id", "value_source", "final_class",
                          "centrally_nucleated", *MEASURE_LABELS}
    ]  # fmt: skip
    levels = [
        ("section", [(str(k), g) for k, g in fibers.groupby("image_id", sort=True)]),
        ("mouse", [(str(k), g) for k, g in fibers.groupby("mouse_id", sort=True)]),
    ]
    if keys:
        groups = []
        for values, group in fibers.groupby(keys, sort=True):
            values = values if isinstance(values, tuple) else (values,)
            groups.append((" · ".join(str(v) for v in values), group))
        levels.append(("group", groups))
    return levels


MORPHOLOGY_NOTE = (
    "Each row shows the distribution of resolved fibers (shaded), the median (dot), and the "
    "intervals holding the middle 50% (thick line) and 95% (thin line) of fibers. Groups pool "
    "the fibers of their mice; for statistics, use one value per mouse. Values outside the axis "
    "are drawn at its edge. The numbers are in <code>fiber_morphology_summary.csv</code>."
)


def _morphology_sections(
    results_dir: Path, classes: list[str], labels: dict[str, str]
) -> list[str]:
    path = results_dir / "fiber_measurements.csv"
    if not path.is_file():
        return []
    fibers = pd.read_csv(path, dtype=ID_DTYPES, keep_default_na=False, na_values=[""])
    fibers["final_class"] = fibers["final_class"].fillna("").astype(str)
    resolved = fibers[fibers["final_class"] != ""]
    levels = _levels(fibers)
    sections = ["<h2>Fiber size</h2>", f'<p class="note">{MORPHOLOGY_NOTE}</p>']
    for measure in [m for m in MEASURE_LABELS if m in fibers.columns and m != "nuclei_count"]:
        values = finite(resolved[measure])
        if not values.size:
            continue
        low, high = (float(v) for v in np.quantile(values, [0.005, 0.995]))
        low = min(low, 0.0) if low < (high - low) * 0.25 else low
        if high <= low:  # every fiber the same size
            pad = abs(high) * 0.1 or 1.0
            low, high = low - pad, high + pad
        sections.append(f"<h3>{html.escape(MEASURE_LABELS[measure])}</h3>")
        for level, units in levels:
            rows = [
                (label, g.loc[g["final_class"] != "", measure], "var(--ink-2)")
                for label, g in units
            ]
            sections += [
                f'<p class="note">{LEVEL_TITLES[level]}</p>',
                _half_eye_chart(rows, low, high, measure),
            ]
        typed = []
        for level, units in levels[1:]:
            rows = [
                (f"{label} · {_label(name, labels)}", g.loc[g["final_class"] == name, measure],
                 f"var(--c-{position})")
                for label, g in units
                for position, name in enumerate(classes)
            ]  # fmt: skip
            typed += [f'<p class="note">{LEVEL_TITLES[level]}</p>', _half_eye_chart(
                rows, low, high, measure
            )]
        sections.append(
            "<details><summary>By final fiber type</summary>"
            + _legend(classes, labels)
            + "".join(typed)
            + "</details>"
        )
    return sections


def _nuclei_distribution(results_dir: Path) -> list[str]:
    path = results_dir / "fiber_measurements.csv"
    if not path.is_file():
        return []
    fibers = pd.read_csv(path, dtype=ID_DTYPES, keep_default_na=False, na_values=[""])
    if "nuclei_count" not in fibers.columns:
        return []
    sections = [
        "<h3>Nuclei per fiber</h3>",
        '<p class="note">Share of analysis fibers with nuclear data holding 0, 1, 2, 3, or 4 or '
        "more nuclei. Groups pool the fibers of their mice.</p>",
    ]
    for level, units in _levels(fibers):
        chart = _nuclei_bars([(label, g["nuclei_count"]) for label, g in units])
        if chart:
            sections += [f'<p class="note">{LEVEL_TITLES[level]}</p>', chart]
    return sections


def _class_notes(classes: list[str], labels: dict[str, str]) -> list[str]:
    if "negative" not in classes:
        return []
    name = html.escape(_label("negative", labels))
    if "emhc" in classes:
        return [
            f'<p class="note">{html.escape(_label("emhc", labels))} and {name}: fibers with and '
            "without eMHC stain, called from the eMHC signal only (not from fiber size or "
            "nuclei).</p>"
        ]
    return [
        f'<p class="note">{name}: negative for every myosin marker this panel measures. It is '
        "not inferred to be any other fiber type (for example IIx or IIb).</p>"
    ]


# Identifiers are text: read as numbers, mouse "007" becomes 7 and mouse "1" is shown as "1.0".
ID_DTYPES = {"image_id": str, "mouse_id": str, "section_id": str}


def build_cohort_report(results_dir: Path) -> str:
    manifest = json.loads((results_dir / "results_manifest.json").read_text())
    classes: list[str] = manifest["fiber_classes"]
    # A built model's panel-specific names, e.g. negative -> "I⁻/IIa⁻" (results manifest).
    labels = {**CLASS_LABELS, **manifest.get("class_labels", {})}
    mouse = pd.read_csv(results_dir / "mouse_summary.csv", dtype=ID_DTYPES)
    image = pd.read_csv(results_dir / "image_summary.csv", dtype=ID_DTYPES)
    finalization = manifest["inputs"].get("finalization_manifest") or {}
    meta = {
        "Project": finalization.get("project_id", "–"),
        "Model": finalization.get("model_version", "–"),
        "QC version": finalization.get("qc_version") or "–",
        "Code revision": (manifest.get("git_commit") or "–")[:12],
        "Final fiber table SHA-256": manifest["inputs"]["final_fiber_table_sha256"][:16] + "…",
    }
    if finalization.get("test_mice"):
        # Included like any other mouse; the model was checked on them, never trained on them.
        meta["Mice set aside to test the model"] = ", ".join(finalization["test_mice"])
    unverified = [
        item["image_id"]
        for item in finalization.get("images", [])
        if item.get("verification") == "unverified"
    ]
    not_reviewed = sum(
        item.get("verification") == "not_reviewed" for item in finalization.get("images", [])
    )
    sections = [
        "<h1>FiberTypeQC cohort results</h1>",
        f'<p class="meta">Generated from exported tables in this folder · '
        f"{html.escape(manifest['created_at_utc'][:19])} UTC</p>",
        "<dl>"
        + "".join(f"<dt>{k}</dt><dd>{html.escape(str(v))}</dd>" for k, v in meta.items())
        + "</dl>",
    ]
    if not_reviewed:
        sections.append(
            f'<p class="note">{not_reviewed} section(s) were not reviewed; their values are '
            "model predictions.</p>"
        )
    if unverified:
        sections.append(
            f'<p class="note">Review inputs were not fingerprint-verified for '
            f"{len(unverified)} image(s): {html.escape(', '.join(unverified))}.</p>"
        )
    sections += [
        "<h2>Composition before and after review</h2>",
        '<p class="note">Predicted: model calls over all analysis fibers. Finalized: final '
        "types over resolved fibers; unresolved fibers are excluded from the denominator and "
        "counted below. Fibers are pooled across each mouse's sections.</p>",
        *_class_notes(classes, labels),
        _legend(classes, labels),
        _composition_chart(mouse, classes, labels),
        "<h2>Mice</h2>",
        _table(
            mouse,
            [
                ("mouse_id", "Mouse", "text"),
            ]
            + ([("source_folders", "Image folder", "text")] if "source_folders" in mouse else [])
            + [
                ("n_images", "Images", "int"),
                ("n_analysis", "Analysis fibers", "int"),
                ("n_resolved", "Resolved", "int"),
                ("n_unresolved", "Unresolved", "int"),
                ("n_excluded", "Excluded", "int"),
            ]
            + [(f"prop_final_{n}", f"{_label(n, labels)} final", "pct") for n in classes]
            + [(f"prop_predicted_{n}", f"{_label(n, labels)} predicted", "pct") for n in classes],
        ),
    ]
    cohort_path = results_dir / "cohort_summary.csv"
    if cohort_path.is_file():
        cohort = pd.read_csv(cohort_path, keep_default_na=False, na_values=[""])
        sections += [
            "<h2>Cohort (mouse as the unit)</h2>",
            '<p class="note">Mean ± SD across mice of mouse-level finalized proportions.</p>',
            _cohort_table(cohort, classes, labels),
        ]
    sections += [
        "<h2>Fibers counted</h2>",
        '<p class="note">Analysis fibers (not excluded) per section and per mouse.</p>',
        _count_bars(image, "image_id", "Analysis fibers per section"),
        _count_bars(mouse, "mouse_id", "Analysis fibers per mouse"),
    ]
    sections += _morphology_sections(results_dir, classes, labels)
    nuclei = _nuclei_sections(mouse, results_dir, classes, labels)
    if nuclei:
        nuclei += _nuclei_distribution(results_dir)
    sections += nuclei
    roi_path = results_dir / "roi_summary.csv"
    if roi_path.is_file():
        roi = pd.read_csv(roi_path, dtype=ID_DTYPES)
        sections += [
            "<h2>Analysis ROIs</h2>",
            _table(
                roi,
                [
                    ("image_id", "Image", "text"),
                    ("roi_name", "ROI", "text"),
                    ("n_resolved", "Resolved", "int"),
                ]
                + [(f"prop_final_{n}", f"{_label(n, labels)} final", "pct") for n in classes],
            ),
        ]
    sections += [
        "<h2>Review and QC burden per image</h2>",
        _table(
            image,
            [
                ("image_id", "Image", "text"),
                ("mouse_id", "Mouse", "text"),
                ("n_fibers_total", "Fibers", "int"),
                ("n_reviewed", "Reviewed", "int"),
                ("n_corrected", "Corrected", "int"),
                ("n_flagged_unreviewed", "Flagged, unreviewed", "int"),
                ("n_unresolved", "Unresolved", "int"),
                ("n_excluded_image", "Excl. image", "int"),
                ("n_excluded_section", "Excl. section", "int"),
                ("n_excluded_region", "Excl. region", "int"),
                ("n_excluded_outside_analysis_roi", "Excl. outside ROI", "int"),
                ("n_excluded_fiber_review", "Excl. by reviewer", "int"),
                ("n_excluded_edge_of_image", "Excl. image edge", "int"),
            ],
        ),
        "<h2>Source tables</h2>",
        _table(
            pd.DataFrame(
                [
                    {"table": info["path"], "rows": info["rows"], "sha": info["sha256"][:16]}
                    for info in manifest["tables"].values()
                ]
            ),
            [("table", "Table", "text"), ("rows", "Rows", "int"), ("sha", "SHA-256", "text")],
        ),
    ]
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>FiberTypeQC cohort results</title><style>{_css(classes)}</style></head>"
        f"<body><main>{''.join(sections)}</main></body></html>\n"
    )


def write_cohort_report(results_dir: Path) -> Path:
    path = results_dir / "cohort_report.html"
    path.write_text(build_cohort_report(results_dir), encoding="utf-8")
    return path
