"""Plotting functions for the pair-activity panels of Figs. 3, 4 and S6."""
from pathlib import Path
import importlib.util,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('main_figures',ROOT/'main/build_figures.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
SRC=ROOT/'source_data/pair_residences';D=SRC/'derived'
AUD=[]

def axes(rows,height,cols=2):
 fig,aa=plt.subplots(rows,cols,figsize=(180/25.4,height/25.4),squeeze=False)
 fig.subplots_adjust(left=.14,right=.98,bottom=.13 if rows>1 else .23,
                     top=.83 if rows>1 else .67,wspace=.38,hspace=.85)
 for ax,letter in zip(aa.flat,'abcdefghijklmnopqrstuvwxyz'):
  ax.spines[['top','right']].set_visible(False)
  ax.tick_params(width=1.2,length=2.5)
  for spine in ax.spines.values():spine.set_linewidth(1.2)
  ax.text(-.25,1.25,letter,transform=ax.transAxes,weight='bold',fontsize=9)
 return fig,aa

def save(fig,stem,folder):
 for ax in fig.axes:
  for line in ax.lines:line.set_linewidth(max(1.2,line.get_linewidth()))
  for c in ax.collections:
   if isinstance(c,matplotlib.collections.LineCollection):c.set_linewidth(1.2)
  h,l=ax.get_legend_handles_labels()
  if getattr(ax,"_no_legend",False):h,l=[],[]
  if hasattr(ax,"_extra_legend"):
   eh,el=ax._extra_legend;h+=eh;l+=el
  if h:ax.legend(h,l,loc='lower left',bbox_to_anchor=(0,1.015),borderaxespad=0,
                frameon=False,ncol=3 if len(l) in [3,6] else 2,fontsize=6 if len(l)>4 else 6.6,
                columnspacing=.7,handlelength=1.15,labelspacing=.3)
 fig.canvas.draw();ren=fig.canvas.get_renderer()
 for ax in fig.axes:
  leg=ax.get_legend()
  if leg:assert not leg.get_window_extent(ren).overlaps(ax.get_window_extent(ren)),stem
  for t in ax.texts:
   if len(t.get_text())==1 and ax.get_ylabel():assert not t.get_window_extent(ren).overlaps(ax.yaxis.label.get_window_extent(ren)),(stem,'label collision')
 folder.mkdir(exist_ok=True)
 for ext in ['pdf','svg','png']:fig.savefig(folder/(stem+'.'+ext),dpi=600)
 AUD.append({'figure':stem,'legends_outside_data_axes':True})
 plt.close(fig)

def titles(aa):
 for j,title in enumerate(['Aqueous KOH, 333 K','AEM, 350 K']):aa[0,j].set_title(title,pad=37,fontsize=9)

def fig4():
 fig,aa=axes(3,170);titles(aa)
 pair=pd.read_csv(D/'pair_activity.csv')
 k=pd.read_csv(ROOT/'main/data/confinement_KOH.csv').sort_values('c_M')
 a=pd.read_csv(ROOT/'main/data/confinement_AEM.csv').set_index('lambda').loc[m.LAM]
 for j,(base,conf) in enumerate(zip(m.select(),[k,a])):
  p=pair[pair.family==['KOH','AEM'][j]].set_index('condition_id').loc[base.condition_id]
  for key,e,col,mark,label in [('pair_rate_mean','pair_rate_sem',m.BLUE,'o',r'$\Gamma_{\rm pair}$'),('G0_mean','G0_sem',m.AMBER,'s',r'$\langle|\mathbf{g}|^2\rangle$')]:
   y=p[key].to_numpy();err=p[e].to_numpy();se=np.sqrt((err/y[0])**2+(y*err[0]/y[0]**2)**2);se[0]=0
   m.eb(aa[0,j],base.w,y/y[0],se,col,mark,label)
  aa[0,j].set(ylim=(0,1.4),yticks=[0,.4,.8,1.2]);aa[0,j].axhline(1,color=m.GREY,lw=1.2,ls=':')
  for key,col,mark,label in [('eta_intra',m.TEAL,'o',r'$f_{\rm intra}$'),('eta_inter',m.AMBER,'s',r'$f_{\rm inter}$')]:m.eb(aa[1,j],base.w,base[key+'_mean'],base[key+'_sem'],col,mark,label)
  aa[1,j].set(ylim=(0,.52),yticks=[0,.2,.4])
  raw='mean_n_raw_sameblock' if j==0 else 'mean_n_raw'
  m.eb(aa[2,j],base.w,conf[raw+'_mean'],conf[raw+'_sem'],m.GREY,'o',r'$N_{\rm raw}$')
  m.eb(aa[2,j],base.w,conf.N_eff_mean,conf.N_eff_sem,m.TEAL,'s',r'$N_{\rm eff}$')
  aa[2,j].set(ylim=(0,11),yticks=[0,4,8])
  for i in range(3):m.water(aa[i,j],i==2)
 for ax,label in zip(aa[:,0],['Relative to water-rich value','Displacement factors','Changes / displacement units']):ax.set_ylabel(label)
 save(fig,'Fig4_intra_inter_cancellation',ROOT/'figures/main')

def cross(channels=False):
 fig,aa=axes(1,86);titles(aa)
 k=pd.read_csv(ROOT/'main/data/cross_KOH.csv').sort_values('c_M')
 a=pd.read_csv(ROOT/'main/data/cross_AEM_temporal.csv');a=a[(a.K==30)&(a.temperature_K==350)].set_index('lambda').loc[m.LAM]
 ac=pd.read_csv(ROOT/'main/data/cross_AEM_channels.csv')
 for j,(base,q) in enumerate(zip(m.select(),[k,a])):
  if channels:
   for field,col,mark,label in [('within_pair',m.GREY,'^','Internal exchange')]+m.FATES:
    if j==0:y=k['Dcross_'+field+'_mean'];e=k['Dcross_'+field+'_sem']
    else:
     z=ac[(ac.K==30)&(ac.temperature_K==350)&(ac.pathway==field)].set_index('lambda').loc[m.LAM];y=z.Dcross_mean;e=z.Dcross_sem
    m.eb(aa[0,j],base.w,y,e,col,mark,label)
   aa[0,j].set(ylim=(-.085,.078),yticks=[-.08,-.04,0,.04])
  else:
   for key,col,mark,label in [('Dcross_local',m.TEAL,'o','Same residence'),('Dcross_memory',m.PURPLE,'s','Delayed'),('Dcross_cumulative',m.INK,'D','Sum')]:m.eb(aa[0,j],base.w,q[key+'_mean'],q[key+'_sem'],col,mark,label)
   aa[0,j].set(ylim=(-.24,.25),yticks=[-.2,0,.2])
  m.zero(aa[0,j]);m.water(aa[0,j])
 aa[0,0].set_ylabel(r'Cross contribution ($\mathrm{\AA^2\,ps^{-1}}$)')
 save(fig,'FigS27_cross_channels' if channels else 'Fig6_structural_vehicular_coupling',ROOT/('figures/supplementary' if channels else 'figures/main'))

def si2():
 fig,aa=axes(1,86);titles(aa);fig.subplots_adjust(right=.90,wspace=.60)
 k=pd.read_csv(ROOT/'main/data/confinement_KOH.csv').sort_values('c_M')
 a=pd.read_csv(ROOT/'main/data/confinement_AEM.csv').set_index('lambda').loc[m.LAM]
 for j,(base,q) in enumerate(zip(m.select(),[k,a])):
  raw='mean_n_raw_sameblock' if j==0 else 'mean_n_raw';dur='mean_pair_residence_ps_sameblock' if j==0 else 'mean_pair_residence_ps'
  ax=aa[0,j];m.eb(ax,base.w,q[raw+'_mean'],q[raw+'_sem'],m.TEAL,'o','Raw changes');ax.set_ylim(0,11.7);m.water(ax)
  twin=ax.twinx();twin.spines[['top','left']].set_visible(False);twin.spines['right'].set_linewidth(1.2)
  m.eb(twin,base.w,q[dur+'_mean'],q[dur+'_sem'],m.AMBER,'s','Duration');twin.set_ylim(0,3.6);twin.set_yticks([0,1,2,3]);twin.set_ylabel('Duration (ps)');ax._extra_legend=twin.get_legend_handles_labels();twin._no_legend=True
 aa[0,0].set_ylabel('Assigned raw changes')
 save(fig,'FigS2_pair_confinement',ROOT/'figures/supplementary')

def si5():
 fig,aa=axes(1,86);titles(aa)
 for j in range(2):
  m.fate_curves(aa[0,j],j,'mean_cos_mean','mean_cos_sem');m.water(aa[0,j]);aa[0,j].set(ylim=(-1.08,.37),yticks=[-1,-.5,0]);m.zero(aa[0,j])
 aa[0,0].set_ylabel('Conditional pair-vector cosine')
 save(fig,'FigS5_pathway_geometry',ROOT/'figures/supplementary')

def si10():
 fig,aa=axes(2,144)
 d=pd.read_csv(D/'KOH_completed_fit_windows.csv')
 specs=[('D_tot','Total diffusion'),('D_str','Structural diffusion'),('D_cross','Cross contribution')]
 for ax,(key,title) in zip(aa.flat,specs):
  for win,col,mark in [('10:100',m.TEAL,'o'),('100:500',m.PURPLE,'s')]:
   z=d[d.fit_window==win].sort_values('c_M');m.eb(ax,z.c_M,z[key+'_mean'],z[key+'_sem'],col,mark,win.replace(':','-')+' ps')
  ax.set_title(title,pad=37,fontsize=9);ax.set_xlabel('KOH concentration (M)');ax.set_xlim(-.2,18.5);ax.set_xticks([0,5,10,15]);m.zero(ax)
  ax.set_ylabel(r'$D$ ($\mathrm{\AA^2\,ps^{-1}}$)')
 ax=aa[1,1]
 for key,col,mark in [('exponent_tot',m.INK,'o'),('exponent_str',m.BLUE,'s')]:
  for win,ls in [('10:100','-'),('100:500','--')]:
   z=d[d.fit_window==win].sort_values('c_M');m.eb(ax,z.c_M,z[key+'_mean'],z[key+'_sem'],col,mark,('Total' if key.endswith('tot') else 'Structural')+', '+win.replace(':','-'),ls=ls)
 ax.axhline(1,color=m.GREY,lw=1.2);ax.set(xlim=(-.2,18.5),xticks=[0,5,10,15],ylim=(.5,1.3),yticks=[.6,.8,1,1.2],xlabel='KOH concentration (M)',ylabel=r'Window exponent $\alpha$');ax.set_title('Fitted MSD exponent',pad=37,fontsize=9)
 save(fig,'FigS10_KOH_MSD',ROOT/'figures/supplementary')

def si12():
 fig,aa=axes(2,142);d=pd.read_csv(SRC/'koh/pair_rewards/M0_pair_step_transport.csv');d=d[d.fit_window=='10:100']
 colours=['#6F58A8','#3D579C','#0072B2','#009E73','#E69F00','#D55E00']
 for ax,(key,title) in zip(aa.flat,[('D_tot','Total'),('D_str','Structural'),('D_veh','Vehicular'),('D_cross','Cross')]):
  for col,(cid,z) in zip(colours,d.groupby('system',sort=False)):
   z=z.sort_values('block');ax.plot(z.block+.5,z[key+'_A2_per_ps'],color=col,marker='o',ms=3,mfc='white',label=f'{z.c_M.iloc[0]:g} M')
  ax.set(xlim=(0,10),xticks=[0,2,4,6,8,10],xlabel='Block midpoint (ns)',ylabel=r'$D$ ($\mathrm{\AA^2\,ps^{-1}}$)');ax.set_title(title,pad=37,fontsize=9)
 save(fig,'FigS12_block_variation',ROOT/'figures/supplementary')

def run():
 fig4();cross();cross(True);si2();si5();si10();si12()
 (ROOT/'logs/pair_activity_layout.json').write_text(json.dumps(AUD,indent=2))
if __name__=='__main__':run()
