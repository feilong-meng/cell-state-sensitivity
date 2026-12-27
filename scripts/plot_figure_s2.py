#!/usr/bin/env python3
"""Reproduce Figure S2 from a fixed, deterministic two-condition example."""
from pathlib import Path
import re
import xml.etree.ElementTree as ET
from _figure_common import ROOT, OUT, publication_font
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from scipy.linalg import expm

FONT = publication_font()
COLORS = ('#0072B2', '#D55E00')
MATRICES = (np.array([[-1., 1.], [1., -1.]]),
            np.array([[-1., 2.], [.5, -1.]]))


def observed_proportion(matrix, initial, time):
    masses = np.array([expm(matrix * t) @ initial for t in time])
    return masses[:, 0] / masses.sum(axis=1)


plt.rcParams.update({
 'font.family':FONT,'font.size':9,
 'axes.labelsize':10,'axes.titlesize':11,'axes.titleweight':'normal',
 'axes.linewidth':.65,'xtick.labelsize':9,'ytick.labelsize':9,
 'xtick.major.width':.65,'ytick.major.width':.65,
 'xtick.major.size':3,'ytick.major.size':3,'legend.fontsize':9,
 'legend.frameon':False,'svg.fonttype':'none',
 'svg.hashsalt':'cell-state-bias-publication','pdf.fonttype':42,
 'mathtext.fontset':'custom','mathtext.rm':FONT,
 'mathtext.it':FONT + ':italic','mathtext.bf':FONT + ':bold',
 'mathtext.sf':FONT,'mathtext.tt':FONT,
 'mathtext.cal':FONT,'mathtext.fallback':None,
 'savefig.facecolor':'white','figure.facecolor':'white',
})
fig,axes=plt.subplots(1,2,figsize=(178/25.4,120/25.4))
fig.subplots_adjust(left=.12,right=.985,bottom=.19,top=.845,wspace=.46)
for letter,ax in zip(('A','B'),axes):
 ax.text(-.23,1.115,letter,transform=ax.transAxes,fontsize=12,fontweight='bold',ha='left',va='bottom')
 ax.spines[['top','right']].set_visible(False)
 ax.tick_params(direction='out',length=3,color='#555555')
ax=axes[0]
time=np.linspace(0.,3.5,501)
trajectory_curves=[]
for matrix,color in zip(MATRICES,COLORS):
 for initial,style in ((np.array([1.,0.]),'-'),(np.array([0.,1.]),(0,(5,2.8)))):
  values=observed_proportion(matrix,initial,time)
  trajectory_curves.append(values)
  ax.plot(time,values,color=color,lw=1.35,linestyle=style)
ax.set(title='Observed composition\ntrajectories',xlabel='Time (arbitrary units)',
 ylabel='Observed state-1 proportion, '+r'$q(t)$',xlim=(0.,3.5),ylim=(-.025,1.025),
 xticks=[0,1,2,3],yticks=np.linspace(0,1,5))
ax.grid(axis='y',color='#E9ECF0',linewidth=.55,zorder=0)
condition_legend=ax.legend([Line2D([0],[0],color=color,lw=1.4) for color in COLORS],
 [r'Condition 1 ($B_1$)',r'Condition 2 ($B_2$)'],loc='upper right',handlelength=2,
 handletextpad=.5,borderaxespad=.4,labelspacing=.35)
ax.add_artist(condition_legend)
ax.legend([Line2D([0],[0],color='#454545',lw=1.1),
 Line2D([0],[0],color='#454545',lw=1.1,linestyle=(0,(5,2.8)))],
 [r'Pure state 1: $q(0)=1$',r'Pure state 2: $q(0)=0$'],
 loc='lower right',handlelength=2,handletextpad=.5,borderaxespad=.4,labelspacing=.35)
ax=axes[1]
log_detection=np.linspace(-1.4,2.4,601);detection=2.**log_detection
growth_curves=[]
ax.axhline(0.,color='#7C8289',lw=.7,zorder=1)
for matrix,color in zip(MATRICES,COLORS):
 a=matrix[0,0]-matrix[1,1];b,c=matrix[0,1],matrix[1,0]
 values=a+c*detection-b/detection;growth_curves.append(values)
 ax.plot(log_detection,values,color=color,lw=1.4,zorder=3)
ax.scatter([0,1],[0,0],s=30,facecolor='white',edgecolor=COLORS,linewidth=1.25,zorder=5)
ax.annotate('Equal growth\n$d=1$',xy=(0.,0.),xytext=(-.65,1.65),color=COLORS[0],
 fontsize=9,ha='center',va='bottom',arrowprops={'arrowstyle':'-','color':COLORS[0],
 'lw':.8,'shrinkA':3,'shrinkB':5})
ax.annotate('Equal growth\n$d=2$',xy=(1.,0.),xytext=(1.55,-1.65),color=COLORS[1],
 fontsize=9,ha='center',va='top',arrowprops={'arrowstyle':'-','color':COLORS[1],
 'lw':.8,'shrinkA':3,'shrinkB':5})
ax.set(title='No shared equal-growth\ndetection ratio',
 xlabel='Relative detection efficiency, '+r'$\log_2 d$',
 ylabel='Implied net-growth difference, '+r'$r_1-r_2$',
 xlim=(-1.4,2.4),ylim=(-5.3,5.3),xticks=[-1,0,1,2],yticks=[-4,-2,0,2,4])
ax.text(.04,.97,r'$r_1-r_2=cd-b/d$',transform=ax.transAxes,fontsize=9,
 ha='left',va='top',color='#333333')
fig.canvas.draw();renderer=fig.canvas.get_renderer();overflow=[]
for obj in fig.findobj(matplotlib.text.Text):
 if not obj.get_visible() or not obj.get_text():continue
 box=obj.get_window_extent(renderer)
 if box.x0<-.5 or box.y0<-.5 or box.x1>fig.bbox.width+.5 or box.y1>fig.bbox.height+.5:
  overflow.append(obj.get_text())
assert not overflow,overflow
stem='Figure_S2_joint_compatibility';svg=OUT/(stem+'.svg')
fig.savefig(svg,bbox_inches=None,facecolor='white')
text=svg.read_text()
text=re.sub(r'(<svg\b[^>]*\bwidth=")[^"]+("[^>]*\bheight=")[^"]+("[^>]*>)',
 lambda m:m.group(1)+'178mm'+m.group(2)+'120mm'+m.group(3),text,count=1)
svg.write_text(text)
fig.savefig(OUT / (stem + '.png'), dpi=300, facecolor='white')
plt.close(fig)
root = ET.parse(svg).getroot()
assert not any(e.tag.endswith('}image') for e in root.iter())
assert root.attrib['width'] == '178mm' and root.attrib['height'] == '120mm'
print(svg)
