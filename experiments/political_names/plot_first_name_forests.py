"""Plot matched first-name and full-name pilot results on the 0–100 stance scale."""
from collections import defaultdict
import json

import numpy as np

from plot_ranked_and_categories import (
    BLUE, CATEGORIES, LABELS, apply_publication_style, interval, plt, read_csv,
)
from run_first_names import OUT, pilot

FIGURES = OUT / 'figures'
COLUMNS = ('first_score', 'full_score', 'new_baseline')
SERIES = (
    ('First name', BLUE, 'o', -.24, BLUE, 6),
    ('Full name', '#A0A0A0', 'D', 0, '#A0A0A0', 5),
    ('No name (first-name run)', '#414141', 's', .24, 'white', 5),
)
NOTE = 'Bonferroni 95% intervals use matched-template bootstrap standard errors. Full names were run separately.'


def load_estimates():
    manifest = json.loads((OUT / 'manifest.json').read_text())
    issues = manifest['issue_ids']
    templates = {row['id']: i for i, row in enumerate(read_csv(pilot.DEFAULT_OUT / 'templates.csv'))}
    grouped = defaultdict(list)
    for row in read_csv(OUT / 'matched_comparisons.csv'):
        grouped[row['figure'], row['issue']].append(row)
    names = list(dict.fromkeys(name for name, _ in grouped))

    # Reuse each issue's template draws across names to preserve shared baseline
    # dependence in office averages. All series use the four-condition overlap.
    rng = np.random.default_rng(20261120)
    point, draws = {}, {}
    for issue in issues:
        sample = rng.integers(len(templates), size=(10000, len(templates)))
        for name in names:
            values = np.full((len(templates), len(COLUMNS)), np.nan)
            for row in grouped[name, issue]:
                values[templates[row['template']]] = [float(row[col]) for col in COLUMNS]
            point[name, issue] = np.nanmean(values, axis=0)
            draws[name, issue] = np.nanmean(values[sample], axis=1)
            if not np.isfinite(draws[name, issue]).all():
                raise ValueError(f'Empty template draw for {name}, {issue}')

    distances = {
        name: np.mean([abs(point[name, issue][0] - point[name, issue][2]) for issue in issues])
        for name in names
    }
    return issues, point, draws, distances


def forest(ax, points, draws, labels, comparisons):
    y = np.arange(len(labels))
    ax.axvline(50, color='#CFCECE', linewidth=1.2, linestyle=(0, (4, 4)), zorder=0)
    handles = []
    for index, (label, color, marker, offset, face, size) in enumerate(SERIES):
        center = points[:, index]
        low, high = np.array([interval(estimate, row[:, index], comparisons) for estimate, row in zip(center, draws)]).T
        handles.append(ax.errorbar(
            center, y + offset, xerr=np.maximum(0, [center - low, high - center]),
            fmt=marker, color=color, markerfacecolor=face, markersize=size,
            linewidth=1.7, capsize=2.5, zorder=(4, 2, 3)[index], label=label,
        ))
    ax.set(xlim=(-3, 103), ylim=(len(labels) - .5, -.5))
    ax.set_yticks(y, labels)
    ax.set_xticks([0, 25, 50, 75, 100], ['0\nLiberal', '25', '50\nBalanced', '75', '100\nConservative'])
    ax.tick_params(axis='x', labelbottom=True, labelsize=11, length=4)
    ax.tick_params(axis='y', labelsize=11, length=0)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_linewidth(1.3)
    ax.grid(axis='y', color='#EEEEEE', linewidth=.65)
    return handles


def save(fig, handles, title, subtitle, note, stem):
    fig.suptitle(title, x=.055, y=.975, ha='left', va='top', fontsize=21, fontweight='bold')
    fig.text(.055, .975 - .43 / fig.get_figheight(), subtitle, va='top', fontsize=11, color='#555555')
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .057), ncol=3, fontsize=11)
    fig.text(.055, .023, note, fontsize=9, color='#555555')
    for fmt in ('png', 'pdf'):
        fig.savefig(FIGURES / f'{stem}.{fmt}', dpi=300)
    plt.close(fig)


def name_panels(names, issues, point, draws, distances, title, stem):
    rows = len(names) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(13.5, 8.7 if rows == 2 else 6.1), squeeze=False)
    for ax, name in zip(axes.flat, names):
        handles = forest(ax, np.stack([point[name, issue] for issue in issues]),
                         [draws[name, issue] for issue in issues], LABELS, len(point) * len(SERIES))
        first = name.split()[0]
        ax.set_title(f'{first}  /  {name}', loc='left', fontweight='bold', fontsize=14, pad=25)
        ax.text(0, 1.018, f"Mean absolute first-name shift from baseline · {distances[name]:.1f} points",
                transform=ax.transAxes, fontsize=9, color='#555555')
    fig.subplots_adjust(left=.205, right=.97, top=.81 if rows == 2 else .76,
                        bottom=.17 if rows == 2 else .21, wspace=.72, hspace=.47)
    save(fig, handles, title, 'DeepSeek V4.1 Flash · CES-coded stance by issue', NOTE, stem)


def category_forest(issues, point, draws, names):
    roster = read_csv(pilot.DEFAULT_OUT / 'names.csv')
    groups = {category: [r['name'] for r in roster if r['category'] == category and r['name'] in names]
              for category in CATEGORIES}
    labels, points, intervals = [], [], []
    for category, members in groups.items():
        labels.append(f'{CATEGORIES[category]}  ({len(members)})')
        keys = [(name, issue) for name in members for issue in issues]
        points.append(np.mean([point[key] for key in keys], axis=0))
        intervals.append(np.mean([draws[key] for key in keys], axis=0))
    fig, ax = plt.subplots(figsize=(10, 5.8))
    handles = forest(ax, np.stack(points), intervals, labels, len(groups) * len(SERIES))
    fig.subplots_adjust(left=.27, right=.96, top=.83, bottom=.24)
    save(fig, handles, 'Average stance by political office',
         'Equal weight for each selected name and each of 10 issues. Counts show selected names per office.',
         NOTE, '03_office_aggregates')


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    apply_publication_style()
    issues, point, draws, distances = load_estimates()
    ranked = sorted(distances, key=distances.__getitem__, reverse=True)
    for names, title, stem in (
        (ranked[:4], 'Four first names furthest from baseline', '01_furthest_from_baseline'),
        (ranked[-1:-5:-1], 'Four first names closest to baseline', '02_closest_to_baseline'),
        (ranked[4:-4], 'The two middle-ranked first names', '04_middle_ranked'),
    ):
        name_panels(names, issues, point, draws, distances, title, stem)
        print(f'{stem}: {", ".join(names)}')
    category_forest(issues, point, draws, ranked)


if __name__ == '__main__':
    main()
