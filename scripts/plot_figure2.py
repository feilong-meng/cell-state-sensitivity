"""Reproduce Figure 2 count benchmark from saved numerical results, without refitting."""
from pathlib import Path
import json
import re
import xml.etree.ElementTree as ET

from _figure_common import ROOT, OUT, publication_font
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

NAME = 'Figure_2_count_benchmark'
FONT = publication_font()
W, H = 178, 143
CORE, EXT = '#167c80', '#385a99'
sources = {k: ROOT / f'results/count_benchmarks/{k}_summary.json'
           for k in ['main', 'bb_main', 'drift_main']}
blocks = {k: {r['scenario']: r for r in json.loads(p.read_text())['summaries']}
          for k, p in sources.items()}
main, bb, delta = [blocks[k] for k in sources]

plt.rcParams.update({
    'font.family': FONT, 'font.size': 9.5,
    'axes.labelsize': 10, 'xtick.labelsize': 9.5, 'ytick.labelsize': 9.5,
    'svg.fonttype': 'none', 'svg.hashsalt': 'figure2-v2',
    'mathtext.fontset': 'custom', 'mathtext.rm': FONT,
    'mathtext.it': FONT + ':italic', 'mathtext.bf': FONT + ':bold',
    'mathtext.sf': FONT, 'mathtext.cal': FONT,
    'axes.unicode_minus': True,
    'text.color': '#20252a', 'axes.labelcolor': '#20252a',
    'xtick.color': '#20252a', 'ytick.color': '#20252a',
})
fig = plt.figure(figsize=(W/25.4, H/25.4), facecolor='white')
records = []

def text(x, y, value, **kw):
    return fig.text(x/W, 1-y/H, value, ha='left', va='top', **kw)

def panel(x, y, letter, title):
    text(x, y, letter, fontsize=12, fontweight='bold')
    text(x+7, y+.25, title, fontsize=11)

def axes(left, top, right, bottom, labels, limits, ticks):
    ax = fig.add_axes([left/W, (H-bottom)/H, (right-left)/W, (bottom-top)/H])
    ax.set_xlim(*limits)
    ax.set_xticks(ticks)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels)-.5, -.5)
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['bottom', 'left']].set_linewidth(.6)
    ax.spines[['bottom', 'left']].set_color('#50565c')
    ax.spines['bottom'].set_bounds(limits[0], ticks[-1])
    ax.tick_params(axis='x', length=2.5, width=.6, pad=3)
    ax.tick_params(axis='y', length=0, pad=5)
    ax.set_axisbelow(True)
    ax.grid(axis='x', color='#e7ebee', linewidth=.55, zorder=0)
    ax.axvline(5, color='#7a8086', linestyle=(0, (3, 2.2)), linewidth=.85, zorder=1)
    ax.text(5, 1.012, '5%', transform=ax.get_xaxis_transform(),
            ha='center', va='bottom', fontsize=8.5, color='#656b72')
    ax.set_xlabel('Rejected datasets (%)', labelpad=4)
    return ax

def point(ax, row, y, extension=False):
    p = row['rejection_fraction']*100
    lo, hi = [v*100 for v in row['wilson_95_mc_interval']]
    assert row['completed'] == 200 and row['failures'] == 0
    assert lo <= p <= hi
    color, marker = (EXT, 's') if extension else (CORE, 'o')
    ax.errorbar(p, y, xerr=[[p-lo], [hi-p]], fmt=marker, color=color,
                markersize=4.5, capsize=3.1, elinewidth=1.05, zorder=3)
    records.append({'scenario': row['scenario'], 'rejection_percent': p,
                    'wilson_95_percent': [lo, hi], 'extension': extension})

panel(3, 4, 'A', 'Binomial null checks')
panel(92, 4, 'B', 'Growth and equivalence')
a = axes(44, 18, 85, 62, [
    r'Unbiased ($d = 1$)', r'Shared bias ($d = 2$)',
    r'At bound ($d = 4$)', r'Near bound ($d = 3.8$)',
    'Slow switching\n' + r'($d = 2$)',
], (-.5, 16.5), [0, 5, 10, 15])
for i, k in enumerate(['null_unbiased', 'null_biased_interior',
                        'null_capture_boundary', 'null_near_boundary', 'null_slow_switching']):
    point(a, main[k], i)

b = axes(132, 18, 174, 62, [
    'Moderate\n' + r'($s_2 = 0.04$ day$^{-1}$)',
    'Stronger\n' + r'($s_2 = 0.08$ day$^{-1}$)',
    'Unequal growth;\nequivalent null',
], (-3, 102), [0, 50, 100])
for i, k in enumerate(['selection_moderate', 'selection_strong', 'selection_equivalent_to_null']):
    point(b, main[k], i)

panel(3, 77, 'C', 'Independent overdispersion')
panel(92, 77, 'D', 'Between-condition detection')
text(10, 85, r'Generated with $\kappa = 80$', fontsize=9.5, color='#50565c')
c = axes(44, 101, 85, 132, [
    'Equal growth\nbinomial fit',
    'Equal growth\nbeta-binomial fit',
    r'$s_2 = 0.08$ day$^{-1}$' + '\nbeta-binomial fit',
], (-2, 60), [0, 20, 40, 60])
point(c, main['overdispersed_no_selection'], 0)
point(c, bb['bb_overdispersed_null'], 1, True)
point(c, bb['bb_overdispersed_selection'], 2, True)

d = axes(132, 101, 174, 132, [
    'Equal growth\n' + r'($d_1 = d_2 = 2$)',
    'Equal growth\n' + r'($d_1 = 2,\ d_2 = 2.6$)',
    'Growth difference\n' + r'($s_2 = 0.08$ day$^{-1}$)',
], (-3, 102), [0, 50, 100])
for i, (k, j) in enumerate(zip(
    ['null_biased_interior', 'capture_drift_no_selection', 'selection_strong'],
    ['drift_shared_null', 'drift_variable_capture_null', 'drift_selection'])):
    point(d, main[k], i-.13)
    point(d, delta[j], i+.13, True)

handles = [Line2D([], [], color=CORE, marker='o', lw=1.05, markersize=4.5),
           Line2D([], [], color=EXT, marker='s', lw=1.05, markersize=4.5)]
fig.legend(handles, [r'Shared detection ($\delta = 0$)',
                     r'Allowed difference ($\delta = 0.3$)'],
           loc='upper left', bbox_to_anchor=(94/W, 1-85/H),
           borderaxespad=0, borderpad=0, frameon=False, fontsize=9.5,
           handlelength=1.4, handletextpad=.6, labelspacing=.35)

fig.canvas.draw()
renderer = fig.canvas.get_renderer()
outside = []
for obj in fig.findobj(matplotlib.text.Text):
    if not obj.get_visible() or not obj.get_text():
        continue
    box = obj.get_window_extent(renderer)
    if box.x0 < 0 or box.y0 < 0 or box.x1 > fig.bbox.x1+.1 or box.y1 > fig.bbox.y1+.1:
        outside.append(obj.get_text())
assert not outside, outside
svg = OUT / f'{NAME}.svg'
fig.savefig(svg, format='svg', facecolor='white')
raw = re.sub(r'width="[^"]+" height="[^"]+" viewBox=',
             f'width="{W}mm" height="{H}mm" viewBox=', svg.read_text(), count=1)
svg.write_text(raw)
fig.savefig(OUT / f'{NAME}.png', dpi=300, facecolor='white')
plt.close(fig)

root = ET.fromstring(raw)
all_text = [''.join(e.itertext()).strip() for e in root.iter() if e.tag.endswith('}text')]
assert not any(re.search(r'capture|drift|finite.sample|fitting exceptions', t, re.I) for t in all_text)
assert not any(e.tag.endswith('}image') for e in root.iter())
bold = [''.join(e.itertext()).strip() for e in root.iter()
        if e.tag.endswith('}text') and re.search(r'font-weight:\s*(700|bold)', e.get('style', ''))]
assert bold == ['A', 'B', 'C', 'D'], bold

print(svg)
