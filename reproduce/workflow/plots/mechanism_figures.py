#!/usr/bin/env python3
"""Fig. 5, Fig. S5 and Table S6 from the per-condition block means."""
from pathlib import Path
from io import BytesIO
import json
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter,FixedLocator,FixedFormatter,NullLocator
from matplotlib.patches import Patch
P=Path(__file__).resolve().parents[1]
D=pd.read_csv(P/'source_data/mechanism/condition_measures.csv')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,'axes.titlesize':8.5,
'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
'axes.linewidth':.65,'lines.linewidth':1.1,'hatch.linewidth':.65,'savefig.facecolor':'white'})
E=['1koh','25koh','AEM_T350K_lambda50','AEM_T350K_lambda5']; C=['#0072B2']*2+['#D55E00']*2
X=np.array([0,1,2.7,3.7]); A=[]
def sub(metric,conds=E):return D[D.metric==metric].set_index('condition').loc[conds]
def base(h=150):
 f,ax=plt.subplots(2,2,figsize=(170/25.4,h/25.4))
 f.subplots_adjust(left=.11,right=.98,bottom=.12,top=.94,wspace=.43,hspace=.58)
 for i,a in enumerate(ax.flat):
  a.set_box_aspect(1/1.4);a.spines[['top','right']].set_visible(False)
  a.tick_params(width=.65,length=3)
  a.text(-.21,1.10,chr(97+i),transform=a.transAxes,fontweight='bold',fontsize=10,va='top')
 return f,ax

def bars(ax,metric,label,ylim=None,percent=False):
 t=sub(metric)
 for i,row in enumerate(t.itertuples()):
  ax.bar(X[i],row.mean,width=.72,color=C[i],alpha=.85,edgecolor='#222222',linewidth=.65,hatch='///' if i%2 else '')
 ax.errorbar(X,t['mean'],yerr=t['sem'],fmt='none',ecolor='#222222',capsize=2,elinewidth=.8)
 ax.set_xticks(X,['Rich','Poor','Rich','Poor']);ax.set_ylabel(label)
 ax.text(.17,-.25,'KOH',transform=ax.transAxes,ha='center')
 ax.text(.83,-.25,'AEM',transform=ax.transAxes,ha='center')
 if ylim:ax.set_ylim(*ylim)
 if percent:ax.yaxis.set_major_formatter(PercentFormatter(1))

def save(f,path):
 f.canvas.draw();renderer=f.canvas.get_renderer();bad=[]
 for t in f.findobj(matplotlib.text.Text):
  if t.get_visible() and t.get_text():
   bb=t.get_window_extent(renderer)
   if bb.x0<-.5 or bb.y0<-.5 or bb.x1>f.bbox.width+.5 or bb.y1>f.bbox.height+.5:bad.append(t.get_text())
 assert not bad,bad
 intersections=[]
 for ax in f.axes:
  legend=ax.get_legend()
  if legend is None:continue
  box=legend.get_window_extent(renderer)
  for line in ax.lines:
   if line.get_path().transformed(line.get_transform()).intersects_bbox(box,filled=False):intersections.append('line')
  for patch in ax.patches:
   if patch.get_path().transformed(patch.get_transform()).intersects_bbox(box,filled=True):intersections.append('bar')
  for collection in ax.collections:
   for path0 in collection.get_paths():
    if path0.transformed(collection.get_transform()).intersects_bbox(box,filled=False):intersections.append('error bar')
 assert not intersections,intersections
 for ext in ['pdf','svg','png']:
  stream=BytesIO();f.savefig(stream,format=ext,dpi=600)
  dest=path.with_suffix('.'+ext);tmp=dest.with_suffix(dest.suffix+'.complete')
  tmp.write_bytes(stream.getvalue());tmp.replace(dest)
 A.append({'figure':path.name,'outside_canvas_text':bad,'legend_data_intersections':intersections,'axes_width_height_ratio':1.4})
 plt.close(f)

f,axes=base()
for ax,ids,water,title,color in [
 (axes[0,0],['1koh','2koh','4koh','10koh','18koh','25koh'],[98,48,23,8,64/18,2],'KOH','#0072B2'),
 (axes[0,1],[f'AEM_T350K_lambda{x}' for x in [50,20,15,12,10,5]],[50,20,15,12,10,5],'AEM','#D55E00')]:
 for metric,label,marker,col,ls in [('P_exact_matched','Observed','o',color,'-'),('P_exact_null','Uniform reference','s','#555555','--')]:
  t=sub(metric,ids);ax.errorbar(water,t['mean'],yerr=t['sem'],color=col,marker=marker,markersize=4,
   markerfacecolor=col if marker=='o' else 'white',linestyle=ls,capsize=2,elinewidth=.8,label=label)
 ax.set_xscale('log');ax.set_xlim(max(water)*1.13,min(water)/1.13);ax.set_ylim(.12,.83)
 ticks=[98,23,8,2] if title=='KOH' else [50,20,10,5]
 ax.xaxis.set_major_locator(FixedLocator(ticks));ax.xaxis.set_major_formatter(FixedFormatter([str(x) for x in ticks]));ax.xaxis.set_minor_locator(NullLocator())
 ax.set_xlabel(r'Nominal loading, $w$');ax.set_ylabel('Exact-return probability');ax.set_title(title,pad=9)
 ax.legend(loc='upper left',frameon=False,handlelength=1.8,borderaxespad=.1)
bars(axes[1,0],'entry_fraction_no_alternative_A','No alternative water donor to A',(0,.50),True)
bars(axes[1,1],'B_three_water_accept_and_donate_adjacent_ratio','Adjacent signed ratio',(-.92,0))
axes[1,1].set_title('3 accepted water HBs + water donation',fontsize=7.3,pad=9)
save(f,P/'figures/main/Fig6_water_connections_and_return')

f,axes=base(156)
bars(axes[0,0],'equilibrium_mean_accepted_water_HB','Accepted HBs from water',(0,4.65))
bars(axes[0,1],'B_three_water_accept_and_donate_P_exact','Exact-return probability',(0,.65))
axes[0,1].set_title('3 accepted water HBs + water donation',fontsize=7.3,pad=9)
bars(axes[1,0],'reference_selection_ratio',r'$D_{0,\mathrm{match}}/D_{0,\mathrm{raw}}$',(.93,1.07))
axes[1,0].axhline(1,color='#444444',ls='--',lw=.7)
ax=axes[1,1]
metrics=['G_internal2','G_terminal2','G_internal_terminal2'];colors=['#56B4E9','#E69F00','#555555'];labels=['Internal squared','Terminal squared','Mixed term']
for j,(m,c,lab) in enumerate(zip(metrics,colors,labels)):
 t=sub(m);xx=X+(j-1)*.24
 for i,row in enumerate(t.itertuples()):ax.bar(xx[i],row.mean,width=.23,color=c,edgecolor='#222222',linewidth=.65,hatch='///' if i%2 else '',label=lab if i==0 else None)
 ax.errorbar(xx,t['mean'],yerr=t['sem'],fmt='none',ecolor='#222222',capsize=1.5,elinewidth=.65)
ax.set_xticks(X,['Rich','Poor','Rich','Poor']);ax.set_ylabel(r'Contribution to $G_0$ ($\AA^2$)');ax.set_ylim(0,9.7)
ax.text(.17,-.25,'KOH',transform=ax.transAxes,ha='center');ax.text(.83,-.25,'AEM',transform=ax.transAxes,ha='center')
ax.legend(loc='upper left',frameon=False,fontsize=6.7,ncol=1,borderaxespad=.0)
save(f,P/'figures/supplementary/FigS8_mechanism_controls')

from mechanism_table import build_table
build_table(P,D)
(P/'checks/new_figure_layout.json').write_text(json.dumps(A,indent=2)+'\n')
print('Built new main and supplementary figures, and Table S6')
