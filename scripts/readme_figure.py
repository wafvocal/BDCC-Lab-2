"""Draw the README chart: route shares in 2018 and 2025.

Values are the pooled shares of the eight matched months, Main_Page set
aside, as printed in Table 17a of main.ipynb.

Run from the repository root: ``python scripts/readme_figure.py``.
"""
import matplotlib.pyplot as plt

ROUTES = [  # name, 2018 share %, 2025 share %
    ('Search engine', 46.84, 44.46),
    ('Unattributed (no referrer)', 25.04, 16.64),
    ('Article link', 24.01, 35.88),
    ('External site', 2.29, 0.84),
    ('Other Wikimedia project', 1.82, 2.18),
]
UP, DOWN, EARLY = '#2a6fdb', '#d1495b', '#9aa0a6'


def main():
    fig, ax = plt.subplots(figsize=(9.5, 3.6), dpi=150)
    for row, (_name, early, late) in enumerate(reversed(ROUTES)):
        color = UP if late > early else DOWN
        ax.plot([early, late], [row, row], color=color, lw=2.5,
                zorder=1)
        ax.scatter(early, row, s=60, color=EARLY, zorder=2)
        ax.scatter(late, row, s=60, color=color, zorder=2)
        change = f'{late - early:+.1f}'.replace('-', '\u2212')
        ax.text(53, row, f'{early:.1f}% \u2192 {late:.1f}%',
                ha='left', va='center', fontsize=9, color='#333')
        ax.text(73, row, f'{change} pp', ha='right', va='center',
                fontsize=9, color=color, fontweight='bold')
    ax.text(53, len(ROUTES) - 0.4, '2018 \u2192 2025', fontsize=9,
            color='#666')
    ax.set_yticks(range(len(ROUTES)),
                  [name for name, *_ in reversed(ROUTES)])
    ax.set_xlim(0, 73)
    ax.set_xticks(range(0, 51, 10))
    ax.set_xlabel('Share of arrivals at English Wikipedia articles (%)')
    ax.scatter([], [], s=40, color=EARLY, label='2018')
    ax.scatter([], [], s=40, color=UP, label='2025, rose')
    ax.scatter([], [], s=40, color=DOWN, label='2025, fell')
    ax.legend(loc='lower center', bbox_to_anchor=(0.38, 1.0), ncol=3,
              frameon=False, fontsize=9)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_bounds(0, 50)
    ax.tick_params(axis='y', length=0)
    ax.grid(axis='x', color='#eee')
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig('figures/readme_route_change.png', facecolor='white')


if __name__ == '__main__':
    main()
