"""Reproduce Figure 4 HCC38 comparison from saved numerical results, without refitting."""
from pathlib import Path
import json
import re
import sys
import xml.etree.ElementTree as ET

from _figure_common import ROOT, OUT, publication_font
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(ROOT / 'src'))
from joint_inference import probability_jacobian

NAME = 'Figure_4_HCC38_comparison'
FONT = publication_font()
W, H = 178, 158
SOURCE = ROOT / 'results/comparison/real_data_comparison.json'
hcc = json.loads(SOURCE.read_text())['hcc38']
ORDER = ('free_growth', 'equal_growth_gamma1', 'shared_bias_equal_growth_gamma4')
COLORS = ('#0072B2', '#D55E00', '#009E73')
STYLES = ('-', '--', '-.')
LABELS = ('Free growth', r'Equal growth, $\Gamma = 1$',
          r'Equal growth, shared $d$ ($\Gamma = 4$)')

plt.rcParams.update({
    'font.family': FONT, 'font.size': 9.5,
    'axes.labelsize': 10, 'axes.titlesize': 11, 'axes.titleweight': 'normal',
    'axes.linewidth': .65, 'xtick.labelsize': 9.5, 'ytick.labelsize': 9.5,
    'xtick.major.width': .65, 'ytick.major.width': .65,
    'xtick.major.size': 3, 'ytick.major.size': 3,
    'legend.fontsize': 9.5, 'legend.frameon': False,
    'svg.fonttype': 'none', 'svg.hashsalt': 'figure4-v2',
    'mathtext.fontset': 'custom', 'mathtext.rm': FONT,
    'mathtext.it': FONT + ':italic', 'mathtext.bf': FONT + ':bold',
    'mathtext.sf': FONT, 'mathtext.tt': FONT,
    'mathtext.cal': FONT, 'mathtext.fallback': None,
    'text.color': '#20252a', 'axes.labelcolor': '#20252a',
    'xtick.color': '#20252a', 'ytick.color': '#20252a',
    'savefig.facecolor': 'white', 'figure.facecolor': 'white',
})
rows = hcc['observations_in_input_order']
names = hcc['condition_names']
cond = np.array([names.index(row['condition']) for row in rows])
time = np.array([float(row['time_days']) for row in rows])
initial = np.array([float(row['observed_p0_M_within_Venus']) for row in rows])
values = np.array([float(row['fraction_M_within_Venus']) for row in rows])
groups = [np.flatnonzero(cond == e) for e in range(len(names))]
titles = ['Control IgG', 'Anti-TGFβ', 'DMSO', 'LGK974', 'AG490']
grid = np.linspace(0, max(time), 241)
fig, axes = plt.subplots(3, 2, figsize=(W/25.4, H/25.4))
fig.subplots_adjust(left=.12, right=.985, bottom=.14, top=.938, wspace=.34, hspace=.70)
curves = []
observation_count = 0

def decorate(axis, letter):
    axis.spines[['top', 'right']].set_visible(False)
    axis.spines[['bottom', 'left']].set_color('#50565c')
    axis.text(-.18, 1.105, letter, transform=axis.transAxes,
              fontsize=12, fontweight='bold', va='bottom', ha='left')

for e, (indices, title, axis) in enumerate(zip(groups, titles, axes.flat)):
    source_orders = sorted(set(rows[i]['source_row_order'] for i in indices))
    starts = []
    for order, marker in zip(source_orders, ('o', 's', '^')):
        chosen = np.array([i for i in indices if rows[i]['source_row_order'] == order])
        starts.append(initial[chosen[0]])
        observation_count += len(chosen)
        axis.scatter(time[chosen], values[chosen], s=16, marker=marker,
                     color='#666666', alpha=.7, zorder=4, linewidths=.5)
    assert len(starts) == 3
    for key, label, color, style in zip(ORDER, LABELS, COLORS, STYLES):
        prediction = np.mean([
            probability_jacobian(hcc['models'][key]['full_parameters'][e],
                                 np.full(grid.shape, start), grid/max(time))[0]
            for start in starts], axis=0)
        curves.append(prediction)
        axis.plot(grid, prediction, color=color, linestyle=style, linewidth=1.2, label=label)
    axis.set(title=title, xlabel='Time (days)', xlim=(0, 12.2), ylim=(0, .23),
             xticks=[0, 3, 6, 9, 12], yticks=[0, .05, .10, .15, .20])
    if e % 2 == 0:
        axis.set_ylabel('EpCAM− fraction\nwithin Venus+')
    decorate(axis, chr(65+e))

axis = axes.flat[-1]
gaps = [2*(hcc['models'][key]['nll'] - hcc['models'][ORDER[0]]['nll']) for key in ORDER]
assert np.allclose(gaps, [hcc['models'][key]['profile_score_gap_from_free'] for key in ORDER],
                   rtol=0, atol=1e-12)
axis.barh(np.arange(3), gaps, color=COLORS, alpha=.85, height=.65)
axis.set_yticks(np.arange(3), ['Free', r'Equal, $\Gamma = 1$', r'Equal, $\Gamma = 4$'])
axis.tick_params(axis='y', pad=5)
for i, value in enumerate(gaps):
    axis.text(value+.5, i, f'{value:.2f}', va='center', fontsize=9.5)
axis.set(xlim=(0, max(gaps)*1.24), xlabel=r'Profiled criterion gap ($\Delta J$)',
         title='Descriptive fit gap', xticks=[0, 10, 20, 30, 40])
axis.invert_yaxis()
decorate(axis, 'F')
legend = fig.legend(*axes.flat[0].get_legend_handles_labels(), loc='lower center',
                    bbox_to_anchor=(.5, .025), ncol=3, handlelength=2.3,
                    handletextpad=.7, columnspacing=1.8, borderpad=0, borderaxespad=0)

fig.canvas.draw()
renderer = fig.canvas.get_renderer()
overflow = []
for obj in fig.findobj(matplotlib.text.Text):
    if not obj.get_visible() or not obj.get_text():
        continue
    box = obj.get_window_extent(renderer)
    if box.x0 < 0 or box.y0 < 0 or box.x1 > fig.bbox.width+.1 or box.y1 > fig.bbox.height+.1:
        overflow.append(obj.get_text())
assert not overflow, overflow
legend_text_boxes = [t.get_window_extent(renderer) for t in legend.get_texts()]
legend_line_boxes = [line.get_window_extent(renderer) for line in legend.legend_handles]
column_gaps_mm = [(legend_line_boxes[i+1].x0-legend_text_boxes[i].x1)*25.4/fig.dpi
                 for i in range(2)]
assert min(column_gaps_mm) > 5, column_gaps_mm
assert observation_count == 60
assert hcc['models'][ORDER[2]]['capture_ratio'] == .25

svg = OUT / f'{NAME}.svg'
fig.savefig(svg, format='svg', facecolor='white')
raw = re.sub(r'width="[^"]+" height="[^"]+" viewBox=',
             f'width="{W}mm" height="{H}mm" viewBox=', svg.read_text(), count=1)
svg.write_text(raw)
fig.savefig(OUT / f'{NAME}.png', dpi=300, facecolor='white')
plt.close(fig)
root = ET.fromstring(raw)
strings = [''.join(e.itertext()).strip() for e in root.iter() if e.tag.endswith('}text')]
assert not any('Profile score' in s or 'Shared equal growth' in s or 'Curves average' in s for s in strings)
assert not any(e.tag.endswith('}image') for e in root.iter())
bold = [''.join(e.itertext()).strip() for e in root.iter()
        if e.tag.endswith('}text') and re.search(r'font-weight:\s*(700|bold)', e.get('style', ''))]
assert bold == list('ABCDEF'), bold
print(svg)
