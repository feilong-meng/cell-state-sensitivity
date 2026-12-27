"""Reproduce Figure 3 matched comparison from saved numerical results, without refitting."""
from pathlib import Path
import json
import re
import xml.etree.ElementTree as ET

from _figure_common import ROOT, OUT, publication_font
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

NAME = 'Figure_3_matched_comparison'
FONT = publication_font()
W, H = 178, 90
source = ROOT / 'results/comparison/main_summary.json'
saved = json.loads(source.read_text())
rows = {r['scenario']: r for r in saved['summaries']}
assert saved['design']['arguments']['replicates'] == 200
assert saved['design']['arguments']['resamples'] == 199
assert saved['design']['sigma'] == .02
assert saved['design']['alpha'] == .05

plt.rcParams.update({
    'font.family': FONT, 'font.size': 9.5,
    'axes.labelsize': 10, 'xtick.labelsize': 9.5, 'ytick.labelsize': 9.5,
    'svg.fonttype': 'none', 'svg.hashsalt': 'figure3-v2',
    'mathtext.fontset': 'custom', 'mathtext.rm': FONT,
    'mathtext.it': FONT + ':italic', 'mathtext.bf': FONT + ':bold',
    'mathtext.sf': FONT, 'mathtext.cal': FONT,
    'axes.unicode_minus': True, 'text.color': '#20252a',
    'axes.labelcolor': '#20252a', 'xtick.color': '#20252a', 'ytick.color': '#20252a',
})
fig = plt.figure(figsize=(W/25.4, H/25.4), facecolor='white')

def text(x, y, value, **kw):
    return fig.text(x/W, 1-y/H, value, ha='left', va='top', **kw)

def panel(x, letter, title):
    fig.text(x/W, 1-7.3/H, letter, ha='left', va='baseline', fontsize=12, fontweight='bold')
    return fig.text((x+7)/W, 1-7.3/H, title, ha='left', va='baseline', fontsize=11)

titles = [panel(3, 'A', 'Equal true net growth'),
          panel(96, 'B', r'Growth difference ($s_2 = 0.08$ day$^{-1}$)')]
styles = [
    ('gfl_product_chi2', r'Fixed detection ($\Gamma = 1$), $\chi^2$', '#8d939b', '^', -.18),
    ('gfl_product_bootstrap', r'Fixed detection ($\Gamma = 1$), bootstrap', '#d07b42', 's', 0),
    ('shared_detection_bootstrap', r'Shared detection ($\Gamma = 4$), bootstrap', '#167c80', 'o', .18),
]
axes, records = [], []
for index, (left, right, scenarios) in enumerate([
    (41, 102, ['null_unbiased', 'null_biased']),
    (114, 175, ['selection_unbiased', 'selection_biased']),
]):
    top, bottom = 18, 58
    ax = fig.add_axes([left/W, (H-bottom)/H, (right-left)/W, (bottom-top)/H])
    axes.append(ax)
    for method, label, color, marker, offset in styles:
        for y, scenario in enumerate(scenarios):
            row = rows[scenario]
            assert row['completed'] == 200 and row['failures'] == 0
            result = row['methods'][method]
            p = 100*result['fraction']
            lo, hi = [100*v for v in result['wilson_95']]
            assert lo <= p <= hi
            ax.errorbar(p, y+offset, xerr=[[p-lo], [hi-p]], color=color,
                        fmt=marker, markersize=4.5, capsize=3.1, elinewidth=1.05, zorder=3)
            records.append({'scenario': scenario, 'method': method,
                            'rejection_percent': p, 'wilson_95_percent': [lo, hi]})
    ax.set_yticks([0, 1], ['Unbiased detection\n' + r'($d = 1$)',
                          'Biased detection\n' + r'($d = 2$)'])
    ax.set_ylim(1.5, -.5)
    ax.set_xlim(-3, 103)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.tick_params(axis='x', length=2.5, width=.6, pad=3)
    ax.tick_params(axis='y', length=0, pad=8, labelleft=index == 0)
    for label in ax.get_yticklabels():
        label.set_horizontalalignment('right')
        label.set_multialignment('right')
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['bottom', 'left']].set_linewidth(.6)
    ax.spines[['bottom', 'left']].set_color('#50565c')
    ax.spines['bottom'].set_bounds(-3, 100)
    ax.set_axisbelow(True)
    ax.grid(axis='x', color='#e7ebee', linewidth=.55)
    ax.axvline(5, color='#7a8086', linestyle=(0, (3, 2.2)), linewidth=.85, zorder=1)
    ax.text(5, 1.012, '5%', transform=ax.get_xaxis_transform(),
            fontsize=8.5, color='#656b72', ha='center', va='bottom')
    ax.set_xlabel('Rejected datasets (%)', labelpad=4)

handles = [Line2D([], [], color=color, marker=marker, lw=1.05, markersize=4.5)
           for _, _, color, marker, _ in styles]
legend = fig.legend(handles, [s[1] for s in styles], loc='upper center',
                    bbox_to_anchor=(.5, 1-73/H), frameon=False, fontsize=9.5,
                    borderpad=0, borderaxespad=0, handlelength=1.4,
                    handletextpad=.6, labelspacing=.45)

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
label_gaps_mm = [(axes[0].bbox.x0 - label.get_window_extent(renderer).x1)*25.4/fig.dpi
                 for label in axes[0].get_yticklabels()]
assert min(label_gaps_mm) >= 2.7, label_gaps_mm
legend_box = legend.get_window_extent(renderer)
assert abs((legend_box.x0+legend_box.x1)/2-fig.bbox.width/2) < .01
svg = OUT / f'{NAME}.svg'
fig.savefig(svg, format='svg', facecolor='white')
raw = re.sub(r'width="[^"]+" height="[^"]+" viewBox=',
             f'width="{W}mm" height="{H}mm" viewBox=', svg.read_text(), count=1)
svg.write_text(raw)
fig.savefig(OUT / f'{NAME}.png', dpi=300, facecolor='white')
plt.close(fig)

root = ET.fromstring(raw)
strings = [''.join(e.itertext()).strip() for e in root.iter() if e.tag.endswith('}text')]
assert not any('GFL' in s or 'Same model' in s or 'bootstrap refits' in s for s in strings)
assert not any(e.tag.endswith('}image') for e in root.iter())
bold = [''.join(e.itertext()).strip() for e in root.iter()
        if e.tag.endswith('}text') and re.search(r'font-weight:\s*(700|bold)', e.get('style', ''))]
assert bold == ['A', 'B'], bold
assert len(records) == 12
print(svg)
