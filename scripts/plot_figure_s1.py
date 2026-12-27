"""Reproduce Figure S1 SW620 reproduction from saved numerical results, without refitting."""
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

NAME = 'Figure_S1_SW620_reproduction'
FONT = publication_font()
W, H = 178, 78
SOURCE = ROOT / 'results/comparison/real_data_comparison.json'
sw = json.loads(SOURCE.read_text())['sw620']
ORDER = ('free_growth', 'equal_growth_gamma1')
COLORS = ('#0072B2', '#D55E00')
STYLES = ('-', '--')
LABELS = ('Model Ia (free growth)\n' + r'Equal-growth equivalent: $d \approx 1.525$',
          r'Model IIa (equal growth, $d = 1$)')

plt.rcParams.update({
    'font.family': FONT, 'font.size': 9.5,
    'axes.labelsize': 10, 'axes.titlesize': 11, 'axes.titleweight': 'normal',
    'axes.linewidth': .65, 'xtick.labelsize': 9.5, 'ytick.labelsize': 9.5,
    'xtick.major.width': .65, 'ytick.major.width': .65,
    'xtick.major.size': 3, 'ytick.major.size': 3,
    'legend.fontsize': 9.5, 'legend.frameon': False,
    'svg.fonttype': 'none', 'svg.hashsalt': 'figure-s1-v2',
    'mathtext.fontset': 'custom', 'mathtext.rm': FONT,
    'mathtext.it': FONT + ':italic', 'mathtext.bf': FONT + ':bold',
    'mathtext.sf': FONT, 'mathtext.tt': FONT,
    'mathtext.cal': FONT, 'mathtext.fallback': None,
    'text.color': '#20252a', 'axes.labelcolor': '#20252a',
    'xtick.color': '#20252a', 'ytick.color': '#20252a',
    'savefig.facecolor': 'white', 'figure.facecolor': 'white',
})
time = np.array(sw['time_days'])
initial = np.array(sw['initial_fraction'])
values = np.array(sw['values'])
grid = np.linspace(0, max(time), 241)
fig, axes = plt.subplots(1, 2, figsize=(W/25.4, H/25.4), sharex=True, sharey=True)
fig.subplots_adjust(left=.092, right=.985, bottom=(H-65)/H, top=1-12/H, wspace=.19)
curves = []
observation_count = 0
equivalence_differences = []
for axis, start, letter in zip(axes, (1., 0.), ('A', 'B')):
    chosen = initial == start
    observation_count += np.count_nonzero(chosen)
    axis.scatter(time[chosen], values[chosen], s=18, facecolors='white',
                 edgecolors='#333333', linewidths=.8, zorder=4, label='Reported mean')
    for key, label, color, style in zip(ORDER, LABELS, COLORS, STYLES):
        prediction = probability_jacobian(sw['models'][key]['full_parameters'][0],
                                         np.full(grid.shape, start), grid/max(time))[0]
        curves.append(prediction)
        axis.plot(grid, prediction, color=color, linestyle=style, linewidth=1.25, label=label)
        if key == 'free_growth':
            equal_prediction = probability_jacobian(
                sw['models']['shared_bias_equal_growth_gamma4']['full_parameters'][0],
                np.full(grid.shape, start), grid/max(time))[0]
            equivalence_differences.append(float(np.max(np.abs(prediction-equal_prediction))))
    axis.set(title=f'Initial CD133+ fraction = {start:.0f}', xlabel='Time (days)',
             ylim=(0, 1.03), xlim=(0, 24.4), xticks=[0, 6, 12, 18, 24],
             yticks=[0, .2, .4, .6, .8, 1.])
    axis.spines[['top', 'right']].set_visible(False)
    axis.spines[['bottom', 'left']].set_color('#50565c')
    axis.text(-.18, 1.105, letter, transform=axis.transAxes,
              fontsize=12, fontweight='bold', va='bottom', ha='left')
axes[0].set_ylabel('CD133+ fraction')
legend = axes[1].legend(loc='lower right', handlelength=2.1, handletextpad=.65,
                       borderaxespad=.01, borderpad=.25, labelspacing=.55)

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
legend_box = legend.get_window_extent(renderer)
assert axes[1].bbox.contains(legend_box.x0, legend_box.y0)
assert axes[1].bbox.contains(legend_box.x1, legend_box.y1)

assert observation_count == 24
assert max(equivalence_differences) < 1e-12
svg = OUT / f'{NAME}.svg'
fig.savefig(svg, format='svg', facecolor='white')
raw = re.sub(r'width="[^"]+" height="[^"]+" viewBox=',
             f'width="{W}mm" height="{H}mm" viewBox=', svg.read_text(), count=1)
svg.write_text(raw)
fig.savefig(OUT / f'{NAME}.png', dpi=300, facecolor='white')
plt.close(fig)
root = ET.fromstring(raw)
strings = [''.join(e.itertext()).strip() for e in root.iter() if e.tag.endswith('}text')]
assert not any('24 reported means' in s or 'exactly reproduces' in s for s in strings)
assert not any(e.tag.endswith('}image') for e in root.iter())
bold = [''.join(e.itertext()).strip() for e in root.iter()
        if e.tag.endswith('}text') and re.search(r'font-weight:\s*(700|bold)', e.get('style', ''))]
assert bold == ['A', 'B'], bold
print(svg)
