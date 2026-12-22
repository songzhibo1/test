#!/usr/bin/env python3
"""Collect crown-results-breakdown/<protocol>/<strategy>/<model>/<network>/breakdown.csv
into <strategy dir>/summary.csv and draw a stacked-bar figure (summary.pdf/.png).

Usage (from MP-SPDZ root):
  python3 crown-results-breakdown/crown_breakdown_summary.py crown-results-breakdown/semi2k-online_2pc/crown_elemwise
"""
import csv
import os
import sys

CATS = ['Linear', 'Comparison', 'Reciprocal', 'Selection', 'Abs']
COLORS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac']


def collect(root):
    rows = []
    for model in sorted(os.listdir(root)):
        mdir = os.path.join(root, model)
        if not os.path.isdir(mdir):
            continue
        for net in sorted(os.listdir(mdir)):
            f = os.path.join(mdir, net, 'breakdown.csv')
            if not os.path.isfile(f):
                continue
            with open(f) as fh:
                for r in csv.DictReader(fh):
                    rows.append({'model': model, 'network': net, **r})
    return rows


def write_summary(root, rows):
    out = os.path.join(root, 'summary.csv')
    with open(out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['model', 'network', 'category', 'time_s', 'MB_p0', 'rounds', 'share_pct'])
        w.writeheader()
        w.writerows(rows)
    print('wrote', out)


def plot(root, rows):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('matplotlib not installed; skipping figure')
        return
    models = sorted({r['model'] for r in rows})
    fig, axes = plt.subplots(1, len(models), figsize=(3.6 * len(models), 3.0), squeeze=False, sharey=True)
    for ax, model in zip(axes[0], models):
        nets = sorted({r['network'] for r in rows if r['model'] == model}, key=lambda n: (n != 'LAN', n))
        for i, net in enumerate(nets):
            t = {r['category']: float(r['time_s'] or 0) for r in rows if r['model'] == model and r['network'] == net}
            tot = sum(t.get(c, 0) for c in CATS)
            bottom = 0
            for c, col in zip(CATS, COLORS):
                h = 100 * t.get(c, 0) / tot if tot else 0
                ax.bar(i, h, bottom=bottom, color=col, width=0.6, edgecolor='white', linewidth=1,
                       label=c if (i == 0 and ax is axes[0][0]) else None)
                bottom += h
            ax.text(i, 101.5, f'{tot:,.1f} s' if tot < 100 else f'{tot:,.0f} s', ha='center', va='bottom', fontsize=7.5)
        ax.set_xticks(range(len(nets)))
        ax.set_xticklabels(nets, fontsize=7.5)
        ax.set_title(model, fontsize=9)
        ax.set_ylim(0, 110)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        ax.grid(axis='y', color='#e6e6e6', linewidth=0.6)
        ax.set_axisbelow(True)
    axes[0][0].set_ylabel('Share of online time (%)', fontsize=8)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=5, fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(root, f'summary.{ext}'), dpi=200, bbox_inches='tight')
    print('wrote', os.path.join(root, 'summary.pdf'))


if __name__ == '__main__':
    root = sys.argv[1] if len(sys.argv) > 1 else 'crown-results-breakdown/semi2k-online_2pc/crown_elemwise'
    rows = collect(root)
    if not rows:
        sys.exit(f'no breakdown.csv under {root}')
    write_summary(root, rows)
    plot(root, rows)
