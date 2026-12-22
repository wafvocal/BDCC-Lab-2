"""Every figure in the report, drawn with one fixed, validated palette.

Color follows the entity: each route and each cohort keeps the same
color in every figure, and gray marks context. Route colors are the
first five slots of a color-blind-checked categorical palette;
cohorts are ordered, so they use light-to-dark steps of one blue.
Each figure states its finding in a bold headline and its unit in a
plain subtitle. Lines break at missing months instead of
joining across them, and the two reference events are drawn as thin
annotations, not as causes.
"""
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle

from . import config
from .decomposition import matched_months
from .preparation import month_range

SURFACE = '#fcfcfb'
INK = '#0b0b0b'
INK_2 = '#52514e'
MUTED = '#898781'
GRID = '#e1e0d9'
AXIS = '#c3c2b7'
WARNING = '#fab219'
NEGATIVE = '#e34948'
POSITIVE = '#2a78d6'
ROUTE_COLORS = {'search': '#2a78d6', 'link': '#eb6834',
                'unattributed': '#1baf7a', 'wikimedia': '#eda100',
                'external': '#e87ba4'}
COHORT_COLORS = dict(zip(config.COHORT_ORDER,
                         ('#06234a', '#1868c6', '#5aa3ef',
                          '#b7d8fa')))
# Width of every chart in inches, so that all figures share one scale
FIGURE_WIDTH = 11.0


def apply_style():
    """Set the shared Matplotlib style (thin marks, recessive grid).

    Keys that an older Matplotlib does not know are skipped, so the style
    works on any recent version installed on Jojie.
    """
    style = {
        'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE,
        'savefig.facecolor': SURFACE, 'axes.edgecolor': AXIS,
        'axes.linewidth': 0.8, 'axes.labelcolor': INK_2,
        'axes.titlecolor': INK, 'axes.titlesize': 11,
        'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': True, 'axes.grid.axis': 'y', 'grid.color': GRID,
        'axes.axisbelow': True,
        'grid.linewidth': 0.8, 'grid.linestyle': '-',
        'xtick.color': INK_2, 'ytick.color': INK_2,
        'xtick.labelsize': 9, 'ytick.labelsize': 9, 'font.size': 10,
        'legend.frameon': False, 'legend.fontsize': 9,
        'lines.linewidth': 2, 'lines.solid_capstyle': 'round',
        'lines.solid_joinstyle': 'round', 'figure.dpi': 110,
        'savefig.dpi': 160, 'savefig.bbox': 'tight',
    }
    for key, value in style.items():
        if key in plt.rcParams:
            plt.rcParams[key] = value


def save(fig, name):
    """Save a figure as ``figures/<name>.png`` and return its path."""
    config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIGURE_DIR / f'{name}.png'
    fig.savefig(path)
    return path


# -------------------------------------------------------------- helpers ----
def _calendar():
    """All months of the window and their dates (middle of the month)."""
    months = month_range(config.FIRST_MONTH, config.LAST_MONTH)
    dates = pd.to_datetime([f'{month}-15' for month in months])
    return months, dates


def _wide(table, value, by=None):
    """Pivot a monthly table to the full calendar (missing months NaN)."""
    months, dates = _calendar()
    if by is None:
        wide = table.set_index('month')[[value]]
    else:
        wide = table.pivot_table(index='month', columns=by, values=value,
                                 aggfunc='sum')
    wide = wide.reindex(months)
    wide.index = dates
    return wide


def _time_axis(ax, label_years=True):
    """Yearly ticks over the whole window."""
    months, dates = _calendar()
    ax.set_xlim(dates[0] - pd.Timedelta(days=25),
                dates[-1] + pd.Timedelta(days=25))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    if not label_years:
        ax.tick_params(labelbottom=False)


def _events(ax, top=True, inside=False):
    """Thin reference lines for COVID-19 and ChatGPT.

    The label is drawn once per figure: above the axes by
    default, or just inside the top of the panel when ``inside``
    is set, which leaves the space above the panel to its title.
    """
    for month, label in config.EVENTS.items():
        when = pd.Timestamp(f'{month}-15')
        ax.axvline(when, color=MUTED if top else AXIS,
                   linewidth=0.8, zorder=0)
        if top and inside:
            ax.annotate(label, (when, 1),
                        xycoords=('data', 'axes fraction'),
                        xytext=(3, -4), textcoords='offset points',
                        ha='left', va='top', fontsize=7.5,
                        color=INK_2)
        elif top:
            ax.annotate(label, (when, 1),
                        xycoords=('data', 'axes fraction'),
                        xytext=(0, 3), textcoords='offset points',
                        ha='center', va='bottom', fontsize=8,
                        color=INK_2)


def _end_labels(ax, items):
    """Label several lines at their last point without overlapping.

    Labels are sorted by height and pushed apart by at least a twentieth
    of the vertical axis, so two lines that end close together keep
    readable labels. Call it after the vertical limits are set.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes holding the lines.
    items : list of tuple
        ``(series, text, color)`` for each line.
    """
    low, high = ax.get_ylim()
    gap = (high - low) / 20
    ends = []
    for series, text, color in items:
        clean = series.dropna()
        if not clean.empty:
            ends.append([clean.iloc[-1], clean.index[-1], clean.iloc[-1],
                         text, color])
    ends.sort(key=lambda end: end[0])
    for index in range(1, len(ends)):
        ends[index][2] = max(ends[index][2], ends[index - 1][2] + gap)
    for value, when, place, text, color in ends:
        ax.plot(when, value, 'o', ms=5, color=color, mec=SURFACE,
                mew=1.2, zorder=4)
        ax.text(when + pd.Timedelta(days=45), place, text, va='center',
                fontsize=8.5, color=INK)


# ------------------------------------------------------------- figure 1 ----
# The diagram shares its layout and tints with the pipeline figures of the
# other course projects: a tinted panel per phase, white-edged step cards
# with the real counts of each step, one neutral card for the hand-off
# between phases, and ink-colored arrows. Tints group steps only; they are
# kept apart from the route colors, which always mean a route.
PANEL_TINTS = {
    'prep': {'panel': '#f3f6fb', 'card': '#e3eaf4', 'edge': '#7f9bc4',
             'title': '#1f3b63'},
    'describe': {'panel': '#f1f8f5', 'card': '#dcefe7', 'edge': '#6fae96',
                 'title': '#1e5a44'},
    'attribute': {'panel': '#fdf8ee', 'card': '#f8eacb', 'edge': '#d4a548',
                  'title': '#71500f'},
    'reliability': {'panel': '#f6f3fb', 'card': '#e7dff5',
                    'edge': '#a48fd1', 'title': '#4b3384'},
}
FLOW_INK = '#4a4f57'
FLOW_EDGE = '#6b6f76'


def _panel(ax, left, bottom, width, height, tint, title, sections,
           indent=2.0):
    """A tinted phase panel with its name and report sections.

    ``indent`` moves the name right of an arrow that enters the panel.
    """
    colors = PANEL_TINTS[tint]
    ax.add_patch(FancyBboxPatch(
        (left, bottom), width, height,
        boxstyle='round,pad=0,rounding_size=1.4',
        fc=colors['panel'], ec=colors['edge'], lw=1.1, alpha=1, zorder=0))
    ax.text(left + indent, bottom + height - 1.6, title, ha='left', va='top',
            fontsize=12, weight='bold', color=colors['title'])
    ax.text(left + indent, bottom + height - 4.3, sections, ha='left',
            va='top', fontsize=9, color=colors['title'])


def _card(ax, left, bottom, width, height, title, body, tint=None):
    """One step: a bold name over at most three short lines of detail.

    Lines are broken by hand in the body text, so every card keeps the
    same height and no line is cut mid-phrase.
    """
    if tint is None:
        face, edge = '#ffffff', FLOW_EDGE
    else:
        face, edge = PANEL_TINTS[tint]['card'], PANEL_TINTS[tint]['edge']
    ax.add_patch(FancyBboxPatch(
        (left, bottom), width, height,
        boxstyle='round,pad=0,rounding_size=1.0',
        fc=face, ec=edge, lw=1.1, zorder=2))
    middle = left + width / 2
    lines = body.count('\n') + 1 if body else 0
    # Title and body are centered as one block inside the card
    block = 1.9 + (1.75 * lines if lines else 0)
    top = bottom + (height + block) / 2
    ax.text(middle, top, title, ha='center', va='top', fontsize=10,
            weight='bold', color=INK, zorder=3)
    if body:
        ax.text(middle, top - 2.15, body, ha='center', va='top',
                fontsize=8.4, color=INK_2, linespacing=1.45, zorder=3)


def _flow(ax, points, dashed=False, head=True):
    """An orthogonal connector through ``points``, with an arrowhead."""
    style = (0, (4, 3)) if dashed else '-'
    # With a head, the last segment is drawn by the arrow itself
    line = points[:-1] if head else points
    if len(line) > 1:
        xs, ys = zip(*line)
        ax.plot(xs, ys, color=FLOW_INK, lw=1.2, ls=style, zorder=1,
                solid_capstyle='butt')
    if head:
        ax.annotate('', xy=points[-1], xytext=points[-2],
                    arrowprops={'arrowstyle': '-|>,head_width=0.25,'
                                'head_length=0.5', 'color': FLOW_INK,
                                'lw': 1.2, 'ls': style, 'shrinkA': 0,
                                'shrinkB': 0},
                    zorder=1)


def _edge_label(ax, x, y, text, ha='left'):
    """Small italic label beside a connector."""
    ax.text(x, y, text, ha=ha, va='center', fontsize=8.6,
            style='italic', color=INK_2, zorder=3)


def pipeline_diagram():
    """Figure 1: the pipeline, from the raw files to the four analyses.

    Preparation runs once in Spark and ends in one month x article x
    route table. That table feeds the description of the route mix,
    the attribution of the change in search share, and the reruns of
    every headline finding. Each card carries the counts of its step,
    taken from the reported run (Tables 5, 6, 13 and 15), and each panel
    names the sections that report it.

    Returns
    -------
    matplotlib.figure.Figure
        The diagram.
    """
    # One unit is a tenth of an inch on both axes, so cards keep their
    # proportions and text sizes are predictable
    fig, ax = plt.subplots(figsize=(11.0, 9.4))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, 110)
    ax.set_ylim(0, 94)
    ax.axis('off')
    left_edge, right_edge = 1.5, 108.5

    # Preparation: five steps in one row
    _panel(ax, left_edge, 70.5, right_edge - left_edge, 21.0, 'prep',
           'Data preparation in Spark', 'Sections 4.2 to 4.4 and 6')
    steps = [
        ('Raw files', '77 gzip files, 29.9 GB\n2,479,590,236 rows'
         '\n532.7 billion requests'),
        ('Stage to Parquet', 'one task per file; stage\ndeleted after '
         'each batch;\nrun stops at 40 GB'),
        ('Profile every row', 'nulls, malformed lines,\nduplicates: 0 '
         'unusable,\n73 duplicate rows'),
        ('Map to five routes', 'one CASE on the referrer:\nsearch, link, '
         'unattributed,\nWikimedia, external'),
        ('Set Main_Page aside', '8,997,928 rows and 3.75%\nof requests '
         'removed;\n2,470,592,308 rows kept'),
    ]
    gap = 2.6
    card_w = (right_edge - left_edge - 4.0 - gap * 4) / 5
    card_h, card_y = 10.5, 72.5
    for index, (title, body) in enumerate(steps):
        x = left_edge + 2.0 + index * (card_w + gap)
        _card(ax, x, card_y, card_w, card_h, title, body, 'prep')
        if index:
            _flow(ax, [(x - gap, card_y + card_h / 2),
                       (x, card_y + card_h / 2)])
    last_center = left_edge + 2.0 + 4 * (card_w + gap) + card_w / 2

    # Hand-off: the one table that every analysis reads
    table_w, table_h, table_y = 38.0, 7.5, 58.5
    table_x = 55.0 - table_w / 2
    _card(ax, table_x, table_y, table_w, table_h,
          'Month \u00d7 article \u00d7 route table',
          'requests per day; 9.25 GB, the only table read later')
    _flow(ax, [(last_center, card_y), (last_center, table_y + table_h / 2),
               (table_x + table_w, table_y + table_h / 2)])

    # Analysis panels
    an_y, an_h = 22.0, 29.5
    col_w, top_y, low_y, an_card_h = 30.0, 34.0, 24.0, 7.5
    # Names sit right of the arrow that enters each panel from above
    _panel(ax, left_edge, an_y, 68.5, an_h, 'describe',
           'Description of the route mix', 'Sections 7.1 and 7.2',
           indent=2.5 + col_w / 2 + 2.0)
    _panel(ax, 72.5, an_y, right_edge - 72.5, an_h, 'attribute',
           'Attribution', 'Section 7.3')
    columns = [
        (left_edge + 2.5, 'describe',
         ('(1) Route shares by month', 'window function over 77 months'),
         ('Change from 2018 to 2025', '8 matched months in each year')),
        (left_edge + 36.0, 'describe',
         ('Rank titles once', 'top 10,000 by requests per day'),
         ('(2) Shares by cohort', 'top 100 to 10,000 and long tail')),
        (75.0, 'attribute',
         ('Join 2018 and 2025', 'full outer join on title'),
         ('(3) Four terms', 'within, between, entry, exit')),
    ]
    bus_y = 54.5
    centers = [x + col_w / 2 for x, *_ in columns]
    _flow(ax, [(55.0, table_y), (55.0, bus_y)], head=False)
    ax.plot([centers[0], centers[-1]], [bus_y, bus_y], color=FLOW_INK,
            lw=1.2, zorder=1)
    for (x, tint, upper, lower), center in zip(columns, centers):
        _flow(ax, [(center, bus_y), (center, top_y + an_card_h)])
        _card(ax, x, top_y, col_w, an_card_h, *upper, tint=tint)
        _flow(ax, [(center, top_y), (center, low_y + an_card_h)])
        _card(ax, x, low_y, col_w, an_card_h, *lower, tint=tint)
    # The cohorts also split the decomposition terms (Table 20); the
    # dashed line runs in the gap between the two panels
    gap_x = (left_edge + 68.5 + 72.5) / 2
    _flow(ax, [(columns[1][0] + col_w, top_y + an_card_h / 2),
               (gap_x, top_y + an_card_h / 2),
               (gap_x, low_y + an_card_h / 2),
               (columns[2][0], low_y + an_card_h / 2)], dashed=True)
    _edge_label(ax, gap_x - 2.2, (top_y + low_y + an_card_h) / 2,
                'by cohort', ha='right')

    # Reliability: every headline finding rerun under five choices
    rel_y, rel_h = 1.0, 17.5
    _panel(ax, left_edge, rel_y, right_edge - left_edge, rel_h,
           'reliability', '(4) Reliability of the findings',
           'Section 8: 37 reruns of 9 findings, stable if same sign '
           'and 0.5 to 2 times the baseline; totals reconciled')
    variants = [
        ('Main_Page included', 'home-page traffic back in'),
        ('Attributed only', 'unattributed requests out'),
        ('Floor of 50 requests', 'on every pair and month'),
        ('Floor of 100 requests', 'on every pair and month'),
        ('2018 ranking', 'cohorts fixed on 2018'),
    ]
    var_y, var_h = 3.0, 7.5
    for index, (title, body) in enumerate(variants):
        x = left_edge + 2.0 + index * (card_w + gap)
        _card(ax, x, var_y, card_w, var_h, title, body, 'reliability')
    for center in centers:
        _flow(ax, [(center, low_y), (center, rel_y + rel_h)])
    _edge_label(ax, centers[-1] - 1.0, 20.3,
                'every headline finding rerun', ha='right')
    return fig


# ------------------------------------------------------------- figure 3 ----
def coverage_grid(coverage):
    """Figure 3: which months of the window have a file.

    The calendar months that both comparison years hold are outlined,
    because they are the months every period comparison uses.

    Parameters
    ----------
    coverage : pandas.DataFrame
        Output of :func:`clickroutes.preparation.coverage_table`.

    Returns
    -------
    matplotlib.figure.Figure
        Year by month grid.
    """
    years = sorted(coverage['year'].unique())
    present = coverage.loc[coverage['present'], 'month']
    early, late = matched_months(present)
    matched = set(early) | set(late)
    fig, ax = plt.subplots(figsize=(9.2, 0.42 * len(years) + 1.2))
    for cell in coverage.itertuples(index=False):
        row = years.index(cell.year)
        ax.add_patch(Rectangle(
            (cell.month_of_year - 0.46, row - 0.42), 0.92, 0.84,
            fc=POSITIVE if cell.present else GRID, ec=SURFACE, lw=1.5))
        if cell.month in matched:
            ax.add_patch(Rectangle(
                (cell.month_of_year - 0.40, row - 0.36), 0.80, 0.72,
                fc='none', ec=WARNING, lw=2.2, zorder=3))
    ax.set_xlim(0.4, 12.6)
    ax.set_ylim(len(years) - 0.5, -0.5)
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul',
                        'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
    ax.set_yticks(range(len(years)))
    ax.set_yticklabels(years)
    ax.grid(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title(f'{len(present)} of {len(coverage)} months in the window '
                 'have an English file')
    matched_label = (f'Matched months, {config.EARLY_YEAR} and '
                     f'{config.LATE_YEAR}')
    handles = [Patch(fc=POSITIVE, label='File present'),
               Patch(fc=GRID, label='Missing from the archive'),
               Patch(fc='none', ec=WARNING, lw=2.2, label=matched_label)]
    ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(1.0, 1.0))
    return fig


# ------------------------------------------------------------ headlines ----
def _headline(fig, title):
    """Write the finding of a figure as one bold line above its panels."""
    fig.suptitle(title, x=0.01, ha='left', fontsize=12.5, weight='bold',
                 color=INK)


def _subtitle(ax, text):
    """Name what a panel shows and its unit, in plain type."""
    ax.set_title(text, fontsize=9.5, weight='normal', color=INK_2,
                 loc='left')


def _signed(value, digits=1, unit=''):
    """Format a change with its sign and a typographic minus."""
    return f'{value:+.{digits}f}{unit}'.replace('-', '−')


def _flag_marks(ax, flags):
    """Mark flagged months with small triangles along the foot of a panel.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Panel with a time axis.
    flags : pandas.DataFrame
        Output of :func:`clickroutes.checks.release_flags` (flags).
    """
    if not len(flags):
        return
    when = pd.to_datetime([f'{month}-15' for month in flags['month']])
    # Horizontal position in data units, vertical position in axes units,
    # so the marks sit at the foot of the panel whatever its scale
    ax.plot(when, [0.04] * len(when), transform=ax.get_xaxis_transform(),
            linestyle='none', marker='^', ms=8, color=WARNING, mec=INK_2,
            mew=0.6, zorder=5, clip_on=False)


# ------------------------------------------------------------- figure 4 ----
def volume_index(monthly, flags):
    """Figure 4: pairs per month and requests per day, as one index.

    Each series is divided by its mean over the months of
    ``config.EARLY_YEAR`` and multiplied by 100, so that growth in one
    series and not in the other shows as two lines that move apart.

    Parameters
    ----------
    monthly : pandas.DataFrame
        Output of :func:`clickroutes.explore.monthly_profile`.
    flags : pandas.DataFrame
        Output of :func:`clickroutes.checks.release_flags` (flags).

    Returns
    -------
    matplotlib.figure.Figure
        Two indexed lines on one axis, with a reference line at 100.
    """
    year = monthly['month'].str[:4].astype(int)
    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH, 4.4),
                           constrained_layout=True)
    items, growth = [], {}
    series_list = (('rows', 'Pairs per month', INK),
                   ('views_per_day', 'Requests per day', POSITIVE))
    for column, name, color in series_list:
        base = monthly.loc[year == config.EARLY_YEAR, column].mean()
        late = monthly.loc[year == config.LATE_YEAR, column].mean()
        growth[column] = 100 * (late / base - 1)
        frame = monthly[['month']].assign(index=100 * monthly[column] / base)
        line = _wide(frame, 'index')['index']
        ax.plot(line.index, line.values, color=color, lw=2)
        items.append((line, f'{name} ({line.dropna().iloc[-1]:.0f})',
                      color))
    ax.axhline(100, color=MUTED, lw=1, ls='--', zorder=1)
    values = pd.concat([line for line, _, _ in items])
    ax.set_ylim(10 * np.floor((values.min() - 8) / 10),
                10 * np.ceil((values.max() + 5) / 10))
    # The reference line is labeled at its right end with the two
    # series, so the three labels are spaced together
    months, dates = _calendar()
    reference = pd.Series([100.0], index=[dates[-1]])
    items.append((reference, f'{config.EARLY_YEAR} average', MUTED))
    _end_labels(ax, items)
    _flag_marks(ax, flags)
    _time_axis(ax)
    _events(ax, inside=True)
    _headline(fig, f'Pairs per month grew by {growth["rows"]:.0f}% from '
              f'{config.EARLY_YEAR} to {config.LATE_YEAR}; requests per '
              f'day changed by {_signed(growth["views_per_day"], 0)}%')
    _subtitle(ax, f'Index, {config.EARLY_YEAR} average = 100; triangles '
              'mark months flagged as possible release changes')
    return fig


# ------------------------------------------------------------- figure 5 ----
def small_pair_shares(monthly):
    """Figure 5: how much of the data small pairs hold.

    Parameters
    ----------
    monthly : pandas.DataFrame
        Output of :func:`clickroutes.explore.monthly_profile`.

    Returns
    -------
    matplotlib.figure.Figure
        (a) Share of all usable rows and of all usable requests held by
        pairs below each floor of ``config.MIN_PAIR_COUNTS`` over the
        window. (b) Their share of usable requests in each month.
    """
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(FIGURE_WIDTH, 4.2), constrained_layout=True,
        gridspec_kw={'width_ratios': [1, 1.45]})
    shades = dict(zip(config.MIN_PAIR_COUNTS, (POSITIVE, '#06234a')))
    whole = {}
    for row, minimum in enumerate(config.MIN_PAIR_COUNTS):
        rows_share = (100 * monthly[f'rows_lt{minimum}'].sum()
                      / monthly['valid_rows'].sum())
        views_share = (100 * monthly[f'n_lt{minimum}'].sum()
                       / monthly['valid_views'].sum())
        whole[minimum] = (rows_share, views_share)
        # Rows and requests sit as a pair of bars around each floor
        bars = ((-0.19, rows_share, INK_2, 'rows'),
                (0.19, views_share, shades[minimum], 'requests'))
        for offset, value, color, unit in bars:
            left.barh(row + offset, value, height=0.34, color=color)
            left.annotate(f'{value:.0f}% of {unit}', (value, row + offset),
                          xytext=(5, 0), textcoords='offset points',
                          va='center', fontsize=9, color=INK)
    left.set_yticks(range(len(config.MIN_PAIR_COUNTS)),
                    [f'Pairs under\n{minimum} requests'
                     for minimum in config.MIN_PAIR_COUNTS])
    left.invert_yaxis()
    # The axis runs past 100 only to leave room for the bar labels
    left.set_xlim(0, 135)
    left.set_xticks(range(0, 101, 25))
    left.grid(True, axis='x')
    left.grid(False, axis='y')
    _subtitle(left, '(a) Share of all rows and requests, whole window (%)')
    items = []
    for minimum in config.MIN_PAIR_COUNTS:
        share = 100 * monthly[f'n_lt{minimum}'] / monthly['valid_views']
        frame = monthly[['month']].assign(share=share)
        series = _wide(frame, 'share')['share']
        right.plot(series.index, series.values, color=shades[minimum],
                   lw=2)
        first = series.dropna()
        right.annotate(f'{first.iloc[0]:.2f}%',
                       (first.index[0], first.iloc[0]), xytext=(2, 10),
                       textcoords='offset points', ha='left',
                       fontsize=8.5, color=INK,
                       bbox={'boxstyle': 'round,pad=0.15',
                             'fc': SURFACE, 'ec': 'none'})
        items.append((series, f'Under {minimum}: {first.iloc[-1]:.2f}%',
                      shades[minimum]))
    top = max(series.max() for series, _, _ in items)
    right.set_ylim(0, 5 * np.ceil(1.25 * top / 5))
    _end_labels(right, items)
    _time_axis(right)
    _subtitle(right, '(b) Share of requests, by month (%)')
    floor = config.MIN_PAIR_COUNTS[0]
    _headline(fig, f'Pairs under {floor} requests are '
              f'{whole[floor][0]:.0f}% of rows but '
              f'{whole[floor][1]:.0f}% of requests')
    return fig


# ------------------------------------------------------------- figure 6 ----
def _shade_months(ax, months):
    """Shade whole calendar months in the background of a time axis."""
    for month in months:
        start = pd.Timestamp(f'{month}-01')
        end = start + pd.offsets.MonthBegin(1)
        ax.axvspan(start, end, color=GRID, alpha=0.6, lw=0, zorder=0)


def share_lines(shares):
    """Figure 6: the share of each route, month by month.

    Parameters
    ----------
    shares : pandas.DataFrame
        Output of :func:`clickroutes.routes.route_shares`.

    Returns
    -------
    matplotlib.figure.Figure
        One line per route on a common percent axis, labeled at its last
        month. The three routes that move are drawn thick and the two
        small ones thin; the matched months of the two periods are
        shaded, and
        the month in which links overtake unattributed arrivals is
        marked.
    """
    wide = _wide(shares, 'share', by='route') * 100
    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH, 4.8),
                           constrained_layout=True)
    early, late = matched_months(sorted(shares['month'].unique()))
    _shade_months(ax, list(early) + list(late))
    moving = ('search', 'link', 'unattributed')
    items = []
    for route in config.ROUTES:
        color = ROUTE_COLORS[route]
        ax.plot(wide.index, wide[route], color=color,
                lw=2 if route in moving else 1.4)
        items.append((wide[route], config.ROUTE_NAMES[route], color))
    ax.set_ylim(0, 10 * np.ceil(1.1 * np.nanmax(wide.to_numpy()) / 10))
    _end_labels(ax, items)
    both = wide[['link', 'unattributed']].dropna()
    ahead = both.index[both['link'] > both['unattributed']]
    # The crossing is marked only when links start below unattributed
    # arrivals; the note sits in the empty band above the small routes
    if len(ahead) and ahead[0] != both.index[0]:
        when = ahead[0]
        ax.annotate(f'Links overtake unattributed arrivals, {when:%B %Y}',
                    xy=(when, both.loc[when, 'link']),
                    xytext=(when, 9), fontsize=8.5, color=INK_2,
                    ha='left', va='center',
                    arrowprops={'arrowstyle': '-', 'color': MUTED,
                                'lw': 0.8, 'relpos': (0, 0.5)})
    ax.set_ylabel('Share of arrivals (%)')
    _time_axis(ax)
    _events(ax, inside=True)
    _headline(fig, 'Links rose and unattributed arrivals fell; search '
              'stayed the largest route')
    _subtitle(ax, f'Share of arrivals by route (%); shaded: the months of '
              f'{config.EARLY_YEAR} and {config.LATE_YEAR} that are '
              'compared')
    return fig


# ------------------------------------------------------------- figure 7 ----
def route_change_bars(change):
    """Figure 7: where the requests per day went between the periods.

    Parameters
    ----------
    change : pandas.DataFrame
        Output of :func:`clickroutes.routes.period_change` over all
        requests.

    Returns
    -------
    matplotlib.figure.Figure
        One bar per route for the change in mean requests per day,
        largest gain first, and one bar for all routes together; a
        column on the right gives the mean per day in each period.
    """
    table = change.set_index('route')
    early = table['views_per_day_early'] / 1e6
    late = table['views_per_day_late'] / 1e6
    delta = (late - early).sort_values(ascending=False)
    order = list(delta.index)
    names = [config.ROUTE_NAMES[route] for route in order] + ['All routes']
    values = list(delta) + [delta.sum()]
    colors = [ROUTE_COLORS[route] for route in order] + [INK_2]
    levels = [(early[route], late[route]) for route in order]
    levels.append((early.sum(), late.sum()))
    # The total sits a little apart from the routes it adds up
    rows = list(range(len(order))) + [len(order) + 0.5]
    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH, 4.2),
                           constrained_layout=True)
    ax.barh(rows, values, color=colors, height=0.62)
    ax.axvline(0, color=INK_2, lw=1)
    for row, value in zip(rows, values):
        side = 1 if value >= 0 else -1
        ax.annotate(_signed(value, 1, ' M'), (value, row),
                    xytext=(6 * side, 0), textcoords='offset points',
                    ha='left' if side > 0 else 'right', va='center',
                    fontsize=9.5, color=INK, weight='bold')
    ax.set_yticks(rows, names)
    ax.invert_yaxis()
    span = max(abs(value) for value in values)
    ax.set_xlim(-1.3 * span, 1.3 * span)
    ax.set_xlabel('Change in requests per day (millions)')
    ax.grid(True, axis='x')
    ax.grid(False, axis='y')
    # The right-hand column uses axes units across and data units down,
    # so each level lines up with its bar outside the plotting area
    across = ax.get_yaxis_transform()
    ax.text(1.03, -0.75, f'{config.EARLY_YEAR} → {config.LATE_YEAR}',
            transform=across, fontsize=9, color=INK_2, weight='bold')
    for row, (before, after) in zip(rows, levels):
        ax.text(1.03, row, f'{before:.1f} → {after:.1f}',
                transform=across, va='center', fontsize=9, color=INK_2)
    gainer = config.ROUTE_NAMES[order[0]]
    _headline(fig, f'{gainer} arrivals rose by {values[0]:.1f} million a '
              f'day; all routes together changed by '
              f'{_signed(values[-1], 1)} million')
    _subtitle(ax, f'Mean requests per day, matched months of '
              f'{config.EARLY_YEAR} and {config.LATE_YEAR} (millions)')
    return fig


# ------------------------------------------------------------- figure 8 ----
def search_share_figure(shares, shares_attributed, change_all,
                        change_attributed):
    """Figure 8: search share with and without unattributed arrivals.

    Parameters
    ----------
    shares, shares_attributed : pandas.DataFrame
        :func:`clickroutes.routes.route_shares` over all requests and
        over attributed requests only.
    change_all, change_attributed : pandas.DataFrame
        :func:`clickroutes.routes.period_change` of the two share tables.

    Returns
    -------
    matplotlib.figure.Figure
        (a) The search share over all and over attributed requests and
        the unattributed share, by month. (b) The same three shares in
        the matched months of the two periods.
    """
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(FIGURE_WIDTH, 4.6), sharey=True,
        constrained_layout=True, gridspec_kw={'width_ratios': [2.3, 1]})
    lines = [
        ('Search share of\nattributed requests', shares_attributed,
         change_attributed, 'search', COHORT_COLORS[config.COHORT_ORDER[0]]),
        ('Search share of\nall requests', shares, change_all, 'search',
         ROUTE_COLORS['search']),
        ('Unattributed share\nof all requests', shares, change_all,
         'unattributed', ROUTE_COLORS['unattributed']),
    ]
    items, moves = [], {}
    for name, table, change, route, color in lines:
        series = _wide(table[table['route'] == route], 'share')['share']
        series = series * 100
        left.plot(series.index, series.values, color=color, lw=2)
        items.append((series, f'{series.dropna().iloc[-1]:.1f}%', color))
        row = change.set_index('route').loc[route]
        before, after = row['share_early_%'], row['share_late_%']
        moves[name] = row['change_pp']
        right.plot([0, 1], [before, after], color=color, lw=2.2,
                   marker='o', ms=6, mec=SURFACE, mew=1.2)
        right.annotate(f'{before:.1f}%', (0, before), xytext=(-8, 0),
                       textcoords='offset points', ha='right',
                       va='center', fontsize=9, color=INK)
        right.annotate(f'{after:.1f}%', (1, after), xytext=(8, 0),
                       textcoords='offset points', va='center',
                       fontsize=9, color=INK)
        right.annotate(name, (1, after), xytext=(46, 0),
                       textcoords='offset points', va='center',
                       fontsize=8.5, color=color, weight='bold')
    top = max(series.max() for series, _, _ in items)
    left.set_ylim(0, 10 * np.ceil((top + 5) / 10))
    _end_labels(left, items)
    left.set_ylabel('Share (%)')
    _time_axis(left)
    _events(left, inside=True)
    _subtitle(left, '(a) By month (%)')
    right.set_xlim(-0.45, 1.25)
    right.set_xticks([0, 1], [str(config.EARLY_YEAR),
                              str(config.LATE_YEAR)])
    right.grid(False, axis='x')
    _subtitle(right, '(b) Matched months (%)')
    of_all = moves[lines[1][0]]
    of_attributed = moves[lines[0][0]]
    if of_all < 0 and of_attributed < 0:
        title = (f'Search share fell by {-of_all:.1f} points of all '
                 f'requests and by {-of_attributed:.1f} points of '
                 'attributed requests')
    else:
        title = (f'Search share changed by {_signed(of_all)} points of '
                 f'all requests and by {_signed(of_attributed)} points '
                 'of attributed requests')
    _headline(fig, title)
    return fig


# ------------------------------------------------------------- figure 9 ----
def cohort_bars(table):
    """Figure 9: the change in search share and the weight of each cohort.

    Parameters
    ----------
    table : pandas.DataFrame
        Output of :func:`clickroutes.cohorts.cohort_change_table`.

    Returns
    -------
    matplotlib.figure.Figure
        (a) Change in search share within each cohort between the
        matched months (pp). (b) Each cohort's share of all arrivals in
        the late period (%). The two panels share the cohort rows.
    """
    table = table.set_index('cohort').reindex(config.COHORT_ORDER)
    weight = table[f'share_of_all_{config.LATE_YEAR}_%']
    change = table['search']
    first = config.COHORTS[0]
    tail = config.REST_COHORT.split(' ')[0]
    labels = ([f'Top {first[2]}']
              + [f'Ranks {cohort[0]}' for cohort in config.COHORTS[1:]]
              + [f'Long tail\n(ranks {tail})'])
    rows = range(len(labels))
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(FIGURE_WIDTH, 3.9), sharey=True,
        constrained_layout=True, gridspec_kw={'width_ratios': [1.5, 1]})
    left.barh(rows, change, height=0.6,
              color=[POSITIVE if value >= 0 else NEGATIVE
                     for value in change])
    left.axvline(0, color=INK_2, lw=1)
    for row, value in zip(rows, change):
        side = 1 if value >= 0 else -1
        left.annotate(_signed(value, 1, ' pp'), (value, row),
                      xytext=(6 * side, 0), textcoords='offset points',
                      ha='left' if side > 0 else 'right', va='center',
                      fontsize=9.5, color=INK, weight='bold')
    low, high = min(change.min(), 0), max(change.max(), 0)
    pad = 0.3 * (high - low)
    left.set_xlim(low - pad, high + pad)
    right.barh(rows, weight, height=0.6, color=MUTED)
    for row, value in zip(rows, weight):
        right.annotate(f'{value:.1f}%', (value, row), xytext=(6, 0),
                       textcoords='offset points', va='center',
                       fontsize=9.5, color=INK)
    right.set_xlim(0, 100)
    left.set_yticks(list(rows), labels)
    left.invert_yaxis()
    for ax in (left, right):
        ax.grid(True, axis='x')
        ax.grid(False, axis='y')
    _subtitle(left, f'(a) Change in search share, {config.EARLY_YEAR} '
              f'to {config.LATE_YEAR} (pp)')
    _subtitle(right, f'(b) Share of all arrivals, {config.LATE_YEAR} (%)')
    rising = list(change.index[change > 0])
    if rising == [config.COHORT_ORDER[0]]:
        title = ('Search share fell in the cohorts that hold most '
                 f'arrivals and rose only in the top {first[2]}')
    else:
        title = 'Change in search share by popularity cohort'
    _headline(fig, title)
    return fig


# ------------------------------------------------------------ figure 10 ----
def decomposition_bars(summary):
    """Figure 10: a bridge from the early to the late search share.

    Parameters
    ----------
    summary : pandas.DataFrame
        One row of :func:`clickroutes.decomposition.summarize`.

    Returns
    -------
    matplotlib.figure.Figure
        The early share and the late share as levels, and one step per
        term of Equation (2) between them; each step starts where the
        previous one ended.
    """
    row = summary.iloc[0]
    early = row['search_share_early_%']
    late = row['search_share_late_%']
    steps = [('Same articles,\nreached differently', row['within_pp']),
             ('Readers moved to\nother articles', row['between_pp']),
             ('Articles that\nappeared', row['entry_pp']),
             ('Articles that\ndisappeared', row['exit_pp'])]
    labels = [str(config.EARLY_YEAR)] + [name for name, _ in steps]
    labels += [str(config.LATE_YEAR)]
    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH, 4.4),
                           constrained_layout=True)
    # The end points are levels, not bars, so that an axis cut close
    # to the data does not turn their height into a false length
    ax.hlines(early, -0.3, 0.3, color=INK_2, lw=4)
    level = early
    for position, (_, value) in enumerate(steps, start=1):
        color = NEGATIVE if value < 0 else POSITIVE
        ax.bar(position, value, bottom=level, color=color, width=0.6)
        ax.plot([position - 1.3, position - 0.3], [level, level],
                color=MUTED, lw=0.8)
        top = max(level, level + value)
        ax.annotate(_signed(value, 2, ' pp'), (position, top),
                    xytext=(0, 4), textcoords='offset points',
                    ha='center', va='bottom', fontsize=9, color=INK)
        level += value
    end = len(steps) + 1
    ax.plot([end - 1.3, end - 0.3], [level, level], color=MUTED, lw=0.8)
    ax.hlines(late, end - 0.3, end + 0.3, color=INK_2, lw=4)
    for position, value in ((0, early), (end, late)):
        ax.annotate(f'{value:.2f}%', (position, value), xytext=(0, 4),
                    textcoords='offset points', ha='center',
                    va='bottom', fontsize=9.5, color=INK, weight='bold')
    ax.set_xticks(range(len(labels)), labels, fontsize=9)
    # The axis spans the data plus a margin of one point so that
    # steps of a fraction of a percentage point stay visible
    ax.set_ylim(np.floor(min(early, late) - 1),
                np.ceil(max(early, late) + 1))
    ax.set_ylabel('Search share (%)')
    ax.grid(True, axis='y')
    _headline(fig, 'At baseline, most of the fall in search share comes '
              'from the same articles')
    _subtitle(ax, f'Search share of all requests, matched months of '
              f'{config.EARLY_YEAR} and {config.LATE_YEAR} (%), and the '
              'four terms of Equation (2) (pp)')
    return fig


# ------------------------------------------------------------ figure 11 ----
FINDING_NAMES = {
    f'Search share, top {config.COHORT_ORDER[0]}':
        f'Search share, top {config.COHORTS[0][2]}',
    'Decomposition: within (same articles)': 'Within term (same articles)',
    'Decomposition: between (other articles)':
        'Between term (other articles)',
}
VARIANT_NAMES = {
    'baseline': 'Baseline',
    'Main_Page included': 'Home page\nincluded',
    'attributed views only': 'Attributed\nrequests only',
    'pairs with n >= 50': 'Pairs of 50+\nrequests',
    'pairs with n >= 100': 'Pairs of 100+\nrequests',
    f'{config.RANKING_BASE_YEAR} ranking':
        f'{config.RANKING_BASE_YEAR}\nranking',
}


def _verdict_fills():
    """Fill color and key text for each verdict of the stability rule."""
    low, high = config.STABLE_RATIO
    return {
        'baseline': ('#e4e3de', 'Baseline value'),
        'stable': ('#d3e5fb', f'Same direction, {low:g} to {high:g} '
                   'times the baseline'),
        'direction holds, size differs': (
            '#fde3a7', 'Same direction, size outside that range'),
        'direction reverses': ('#f6c0bf', 'Direction reverses'),
    }


def _finding_group(finding):
    """Return 0 for whole-window shares, 1 for cohorts, 2 for terms."""
    if finding.endswith('all articles'):
        return 0
    return 2 if finding.startswith('Decomposition') else 1


def stability_grid(table):
    """Figure 11: every finding under every handling choice.

    Parameters
    ----------
    table : pandas.DataFrame
        Output of :func:`clickroutes.checks.stability_reruns`.

    Returns
    -------
    matplotlib.figure.Figure
        A grid with one row per finding and one column per handling
        choice. Each cell gives the change in percentage points and is
        colored by its verdict; a dash marks a choice that does not apply
        to the finding.
    """
    findings = list(dict.fromkeys(table['finding']))
    variants = list(dict.fromkeys(table['variant']))
    values = table.set_index(['finding', 'variant'])
    fills = _verdict_fills()
    # Groups of findings are set a third of a row apart
    place = {finding: index + _finding_group(finding) / 3
             for index, finding in enumerate(findings)}
    label_room = 3.0
    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH, 5.6),
                           constrained_layout=True)
    for finding in findings:
        top = place[finding]
        ax.text(-0.12, top + 0.5, FINDING_NAMES.get(finding, finding),
                ha='right', va='center', fontsize=9.5, color=INK)
        for column, variant in enumerate(variants):
            if (finding, variant) in values.index:
                cell = values.loc[(finding, variant)]
                fill = fills.get(cell['verdict'], (SURFACE, ''))[0]
                text = _signed(cell['value_pp'], 2)
            else:
                fill, text = SURFACE, '—'
            ax.add_patch(Rectangle((column + 0.04, top + 0.06), 0.92,
                                   0.88, fc=fill, ec=GRID, lw=0.8))
            ax.text(column + 0.5, top + 0.5, text, ha='center',
                    va='center', fontsize=9.5,
                    color=MUTED if text == '—' else INK,
                    weight='bold' if variant == 'baseline' else 'normal')
    for column, variant in enumerate(variants):
        ax.text(column + 0.5, -0.15, VARIANT_NAMES.get(variant, variant),
                ha='center', va='bottom', fontsize=9, color=INK_2,
                linespacing=1.3)
    bottom = max(place.values()) + 1
    ax.set_xlim(-label_room, len(variants))
    ax.set_ylim(bottom + 0.1, -1.1)
    ax.axis('off')
    tested = table[~table['verdict'].isin(['baseline', 'not measurable',
                                           'no change in baseline'])]
    agree = int((tested['verdict'] == 'stable').sum())
    reverse = int((tested['verdict'] == 'direction reverses').sum())
    keys = ['stable', 'direction holds, size differs',
            'direction reverses', 'baseline']
    ax.legend(handles=[Patch(fc=fills[key][0], ec=GRID,
                             label=fills[key][1]) for key in keys],
              loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=2,
              fontsize=9)
    endings = {0: 'none reverses its direction',
               1: 'one reverses its direction'}
    ending = endings.get(reverse, f'{reverse} reverse their direction')
    _headline(fig, f'{agree} of {len(tested)} reruns agree with the '
              f'baseline in direction and size; {ending}')
    _subtitle(ax, f'Change from {config.EARLY_YEAR} to {config.LATE_YEAR} '
              '(pp) of each finding under each handling choice')
    return fig


def show_figure(fig, name):
    """Save a figure under ``figures/`` and display it.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to save and show.
    name : str
        File name without its extension.
    """
    save(fig, name)
    plt.show()
