#!/usr/bin/env python3
"""Plotting functions and data for the main figures.

No smoothing, digitization or extrapolation. Fig. 1 panels are illustrations.
"""
from pathlib import Path
from io import BytesIO
import hashlib, json, zipfile, math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, Rectangle
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
from PIL import Image
import fitz

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'; FIG=ROOT/'figures'; FIG.mkdir(exist_ok=True)
MM=1/25.4
INK='#273444'; TEAL='#187F8A'; BLUE='#3868A8'; AMBER='#C98221'
PURPLE='#9256A5'; GREY='#7B8794'; GREEN='#548B57'; LIGHT='#EAF2F4'
FATES=[('onward',BLUE,'o','Onward'),('branch_back',AMBER,'s','Branch-back'),
       ('exact_return',PURPLE,'D','Exact return')]
LAM=[50,20,15,12,10,5]; WATER=[98,48,23,8,64/18,2]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,
 'axes.titlesize':9,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,
 'axes.linewidth':.7,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
 'mathtext.fontset':'dejavusans','savefig.facecolor':'white'})
CAPTIONS=[]; CHECKS={}; AXES_AUDIT=[]

def read(name):return pd.read_csv(DATA/name)
def select():
 d=read('conditions.csv')
 k=d[(d.family=='KOH')&(d.temperature_K==333)].sort_values('concentration_M').copy()
 a=d[(d.family=='AEM')&(d.temperature_K==350)&d['lambda'].isin(LAM)].set_index('lambda').loc[LAM].reset_index().copy()
 assert len(k)==len(a)==6
 k['w']=WATER;a['w']=a['lambda']
 return k,a

def save(fig,stem,caption):
 fig.canvas.draw()
 renderer=fig.canvas.get_renderer()
 outside=[]
 for artist in fig.findobj(matplotlib.text.Text):
  if not artist.get_visible() or not artist.get_text():continue
  bb=artist.get_window_extent(renderer)
  if bb.x0 < -1 or bb.y0 < -1 or bb.x1 > fig.bbox.width+1 or bb.y1 > fig.bbox.height+1:
   outside.append(artist.get_text())
 AXES_AUDIT.append({'figure':stem,'outside_canvas_text':outside})
 for ext in ['pdf','svg','png']:
  buffer=BytesIO();fig.savefig(buffer,format=ext,dpi=600)
  path=FIG/(stem+'.'+ext);temporary=path.with_suffix(path.suffix+'.complete')
  temporary.write_bytes(buffer.getvalue());temporary.replace(path)
 CAPTIONS.append((stem,caption));plt.close(fig)

def arrow(ax,start,end,color=INK,lw=1.5,scale=9,style='-|>',z=4):
 ax.add_patch(FancyArrowPatch(start,end,arrowstyle=style,mutation_scale=scale,
                            color=color,linewidth=lw,shrinkA=0,shrinkB=0,zorder=z))

def molecule(ax,x,y,carrier=False,angle=0,label=None,scale=.25):
 """Planar water/OH schematic; water H-O-H angle is exactly 104.5 degrees."""
 r=scale;directions=[angle] if carrier else [angle-52.25,angle+52.25]
 for theta in directions:
  theta=math.radians(theta);hx=x+1.9*r*math.cos(theta);hy=y+1.9*r*math.sin(theta)
  ax.plot([x,hx],[y,hy],color=GREY,lw=1.8,zorder=2)
  ax.add_patch(Circle((hx,hy),r*.48,facecolor='white',edgecolor=GREY,lw=.65,zorder=4))
 ax.add_patch(Circle((x,y),r,facecolor=TEAL if carrier else '#D97C6E',edgecolor=INK,lw=.7,zorder=5))
 ax.add_patch(Circle((x-r*.25,y+r*.25),r*.15,color='white',alpha=.65,zorder=6))
 if label:ax.text(x,y,label,ha='center',va='center',color='white',weight='bold',fontsize=8,zorder=7)

def fig1():
 fig=plt.figure(figsize=(180*MM,84*MM))
 fig.text(.035,.955,'a',weight='bold',fontsize=10,color=INK)
 fig.text(.085,.955,'Aqueous KOH',weight='bold',fontsize=10,color=INK)
 fig.text(.535,.955,'b',weight='bold',fontsize=10,color=INK)
 fig.text(.585,.955,'Hydrated AEM',weight='bold',fontsize=10,color=INK)
 ax=fig.add_axes([.025,.07,.46,.80]);ax.set(xlim=(-.1,10.15),ylim=(-.1,7.65));ax.set_aspect('equal');ax.axis('off')
 ax.add_patch(Ellipse((3.65,3.55),6.4,6.45,angle=7,facecolor='#E8F3F8',edgecolor='#CADFEA',lw=.8))
 ax.add_patch(Ellipse((8.15,5.0),3.8,4.5,angle=-12,facecolor='#F8EEE1',edgecolor='#EADAC4',lw=.8))
 OH=np.array([3.65,3.35]);ion=np.array([8.45,5.0])
 audit=[]

 def atom_molecule(pos,directions,hydroxide=False,label=None,r=.25):
  pos=np.array(pos,float);hydrogens=[]
  for angle in directions:
   v=np.array([math.cos(math.radians(angle)),math.sin(math.radians(angle))]);h=pos+1.9*r*v;hydrogens.append(h)
   ax.plot([pos[0],h[0]],[pos[1],h[1]],color='#6A7179',lw=2.2,zorder=3)
   ax.plot([pos[0],h[0]],[pos[1],h[1]],color='#DCE1E5',lw=1.2,zorder=4)
   ax.add_patch(Circle(h,r*.48,facecolor='white',edgecolor=GREY,lw=.65,zorder=6))
  ax.add_patch(Circle(pos,r,facecolor='#74A849' if hydroxide else '#CF6558',edgecolor=INK,lw=.75,zorder=7))
  ax.add_patch(Circle(pos+np.array([-.24,.28])*r,r*.14,color='white',alpha=.6,zorder=8))
  if label:ax.text(*pos,label,ha='center',va='center',fontsize=9.5,weight='bold',color='white',zorder=9)
  assert len(hydrogens)==(1 if hydroxide else 2)
  if not hydroxide:
   u,v=[h-pos for h in hydrogens];theta=np.degrees(np.arccos(np.clip(u@v/(np.linalg.norm(u)*np.linalg.norm(v)),-1,1)))
   assert abs(theta-104.5)<1e-9
  return hydrogens

 def donor(pos,target,side=1,r=.25,name='water'):
  pos=np.array(pos,float);target=np.array(target,float);theta=np.degrees(np.arctan2(*(target-pos)[::-1]))
  h=atom_molecule(pos,[theta,theta+side*104.5],r=r)
  align=(h[0]-pos)@(target-pos)/(np.linalg.norm(h[0]-pos)*np.linalg.norm(target-pos))
  assert align>1-1e-12
  ax.plot([h[0][0],target[0]],[h[0][1],target[1]],color='#8F9C87',lw=.7,ls=(0,(2,3)),zorder=1)
  audit.append({'molecule':name,'target_type':'hydrogen-bond acceptor','water_O':pos.tolist(),'target_O':target.tolist(),'H_donor_cosine':float(align),'HOH_angle_deg':104.5})
  return h

 def ion_water(pos,ion,r=.25,name='water'):
  pos=np.array(pos,float);ion=np.array(ion,float);away=pos-ion;theta=np.degrees(np.arctan2(away[1],away[0]))
  h=atom_molecule(pos,[theta-52.25,theta+52.25],r=r)
  distances=[float(np.linalg.norm(v-ion)) for v in h];od=float(np.linalg.norm(pos-ion))
  assert all(d>od for d in distances)
  ax.plot([ion[0],pos[0]],[ion[1],pos[1]],color=PURPLE,lw=.65,ls=(0,(2,3)),zorder=1)
  audit.append({'molecule':name,'target_type':'K+','water_O':pos.tolist(),'K':ion.tolist(),'O_K_drawing_distance':od,'H_K_drawing_distances':distances,'HOH_angle_deg':104.5})

 # One hydroxide, four accepted H-bonds: schematic hypercoordination motif.
 atom_molecule(OH,[-88],hydroxide=True,label=r'$\mathrm{OH}^{-}$',r=.53)
 donor((1.60,5.30),OH,side=1,r=.30,name='OH_donor_1')
 donor((1.50,1.60),OH,side=-1,r=.30,name='OH_donor_2')
 shared=np.array([5.90,5.50])
 shared_h=donor(shared,OH,side=-1,r=.30,name='OH_donor_3')
 donor((5.95,1.35),OH,side=1,r=.30,name='OH_donor_4')
 # A single nearby potassium ion; one water bridges the two environments.
 ax.add_patch(Circle(ion,.48,facecolor='#F5EFF8',edgecolor=PURPLE,lw=1.1,zorder=7))
 ax.text(*ion,r'$\mathrm{K}^{+}$',ha='center',va='center',fontsize=10,color=PURPLE,zorder=8)
 ax.plot([ion[0],shared[0]],[ion[1],shared[1]],color=PURPLE,lw=.65,ls=(0,(2,3)),zorder=1)
 assert all(np.linalg.norm(h-ion)>np.linalg.norm(shared-ion) for h in shared_h)
 ion_water((8.20,6.95),ion,r=.30,name='K_water_upper')
 ion_water((9.00,3.25),ion,r=.30,name='K_water_lower')
 ax2=fig.add_axes([.52,.14,.465,.70]);ax2.imshow(Image.open(ROOT/'assets/AEM_parent_channel.jpeg'));ax2.axis('off')
 (ROOT/'Fig1_chemistry_checks.json').write_text(json.dumps({'hydroxide_count':1,'K_count':1,'hydroxide_covalent_H_count':1,'accepted_hydrogen_bonds':4,'A_B_labels':False,'drawing_units_not_angstroms':True,'water_orientation_checks':audit,'coordination_reference':'Tuckerman, Marx and Parrinello, Nature 417, 925-929 (2002), doi:10.1038/nature00797; https://wp.nyu.edu/tuckerman_group/research/hydroxide-aem/'},indent=2))
 save(fig,'Fig1_systems','Figure 1. Aqueous KOH and a hydrated anion-exchange membrane. (a) Schematic local environment of one hydroxide and one nearby potassium ion. Four water molecules donate hydrogen bonds to the hydroxide oxygen, illustrating the hypercoordinated hydration motif described by Tuckerman, Marx and Parrinello (Nature 417, 925–929, 2002; doi:10.1038/nature00797). The hydroxide has one covalent hydrogen; each water has two and a 104.5-degree planar H–O–H angle. Waters coordinated to K+ present their oxygen toward the cation. Dashed lines illustrate hydrogen bonding or ion–water coordination rather than additional covalent bonds. Positions, distances, potassium hydration and the four-water motif are schematic, not measured condition-specific coordination statistics. The hydroxide–water transfer pair and A/B labels are introduced separately in Figure 2. (b) Parent-study membrane-channel illustration with its original scale bar and molecular inset. The enlarged parent channel illustrates membrane morphology and chemistry; it is not asserted to be one of the six analysed simulation cells. Only selected neighbouring waters are shown; the drawing does not specify a complete potassium hydration shell.')

def fig2():
 fig=plt.figure(figsize=(180*MM,156*MM))
 fig.text(.035,.956,'a',weight='bold',fontsize=10)
 fig.text(.08,.956,'Pair residence and escape pathways',weight='bold',fontsize=9)
 ax=fig.add_axes([.025,.59,.48,.34]);ax.set(xlim=(0,5),ylim=(0,3.65));ax.set_aspect('equal');ax.axis('off')
 ax.add_patch(Ellipse((2.9,1.2),2.0,1.12,facecolor=LIGHT,edgecolor=GREY,ls=(0,(4,3)),lw=.9))
 molecule(ax,.6,1.2,angle=0,label='X',scale=.24)
 molecule(ax,2.35,1.2,carrier=True,angle=250,label='A',scale=.24)
 molecule(ax,3.55,1.2,angle=180,label='B',scale=.24)
 molecule(ax,1.7,2.85,angle=-65,label='C',scale=.24)
 molecule(ax,4.4,2.9,angle=190,label='C',scale=.24)
 arrow(ax,(2.02,1.21),(.95,1.21),PURPLE,1.6)
 arrow(ax,(2.12,1.55),(1.76,2.45),AMBER,1.6)
 arrow(ax,(3.83,1.53),(4.25,2.50),BLUE,1.6)
 arrow(ax,(2.63,1.38),(3.24,1.38),GREY,1.1,7,style='<->')
 ax.text(1.45,.63,'Exact return',ha='center',color=PURPLE,fontsize=7)
 ax.text(1.55,2.05,'Branch-back',ha='right',color=AMBER,fontsize=7)
 ax.text(4.42,2.05,'Onward',ha='left',color=BLUE,fontsize=7)
 ax.text(2.95,.53,'Internal '+r'$A\leftrightarrow B$'+' exchange',ha='center',fontsize=7)
 ax.text(2.5,.05,'Carrier-on-A snapshot during exchange',ha='center',fontsize=6.6,color=GREY)
 fig.text(.54,.91,r'Entry: $A\rightarrow B$; preceding pair $\{X,A\}$',fontsize=8)
 fig.text(.54,.855,r'Current pair: $\{A,B\}$',fontsize=8)
 fig.text(.54,.785,r'$\mathbf{g}_m=\mathbf{a}_m+\mathbf{q}_m$',fontsize=12,color=TEAL)
 fig.text(.54,.735,'Internal exchange + terminal escape',fontsize=7.5)
 fig.text(.54,.68,r'$G_k=\langle\mathbf{g}_m\cdot\mathbf{g}_{m+k}\rangle$',fontsize=10)
 fig.text(.54,.635,r'$G_0=\langle|\mathbf{g}_m|^2\rangle$',fontsize=10)
 fig.text(.035,.553,'b',weight='bold',fontsize=10)
 fig.text(.08,.553,'An illustrative sequence of complete pair displacements',weight='bold',fontsize=9)
 cols=[BLUE,AMBER,GREEN,PURPLE]
 for j,col in enumerate(cols):
  ax=fig.add_axes([.04+j*.24,.31,.22,.20]);ax.set(xlim=(-.1,2.8),ylim=(-.05,2.65));ax.set_aspect('equal');ax.axis('off')
  rev=j%2;start=2.3 if rev else .3;end=.3 if rev else 2.3
  pair=r'$\{B,C\}$' if rev else r'$\{A,B\}$';idx='m' if j==0 else f'm+{j}'
  ax.text(1.3,2.52,rf'${idx}$: '+pair,ha='center',fontsize=7.2)
  ax.add_patch(Ellipse((1.8 if rev else .8,1.34),1.68,.7,facecolor=LIGHT,edgecolor=GREY,ls='--',lw=.7))
  for x,lab in [(.3,'A'),(1.3,'B'),(2.3,'C')]:
   ax.add_patch(Circle((x,1.34),.18,facecolor=TEAL if x==start else '#E9C1BA',edgecolor=INK,lw=.6,zorder=3))
   ax.text(x,1.34,lab,ha='center',va='center',fontsize=7,color='white' if x==start else INK,zorder=4)
  arrow(ax,(start,1.97),(1.3,1.97),AMBER,1.25,7);ax.text((start+1.3)/2,2.1,rf'$\mathbf{{a}}_{{{idx}}}$',ha='center',fontsize=8)
  arrow(ax,(1.3,.82),(end,.82),GREY,1.25,7);ax.text((end+1.3)/2,.96,rf'$\mathbf{{q}}_{{{idx}}}$',ha='center',fontsize=8)
  arrow(ax,(start,.3),(end,.3),col,2.0,8);ax.text(1.3,0,rf'$\mathbf{{g}}_{{{idx}}}$',ha='center',fontsize=9,color=col)
 fig.text(.035,.285,'c',weight='bold',fontsize=10)
 for k,col in enumerate(cols[1:],1):
  ax=fig.add_axes([.08+(k-1)*.30,.12,.26,.15]);ax.set(xlim=(0,3),ylim=(0,2));ax.axis('off')
  ax.text(1.5,1.80,rf'$G_{k}=\langle\mathbf{{g}}_m\cdot\mathbf{{g}}_{{m+{k}}}\rangle$',ha='center',fontsize=8.5)
  arrow(ax,(.45,1.2),(2.55,1.2),BLUE,1.7,8)
  arrow(ax,(2.55,.65) if k%2 else (.45,.65),(.45,.65) if k%2 else (2.55,.65),col,1.7,8)
  ax.text(1.5,1.35,r'$\mathbf{g}_m$',ha='center',fontsize=7.5,color=BLUE)
  ax.text(1.5,.81,rf'$\mathbf{{g}}_{{m+{k}}}$',ha='center',fontsize=7.5,color=col)
  ax.text(1.5,.12,'Opposite: negative' if k%2 else 'Aligned: positive',ha='center',fontsize=7)
 fig.text(.5,.055,r'$D_{\mathrm{str}}=D_{0,\mathrm{raw}}\,f_{\mathrm{eff}},\qquad f_{\mathrm{eff}}=f_{\mathrm{intra}}f_{\mathrm{inter}}$',ha='center',fontsize=11,color=TEAL)
 save(fig,'Fig2_pair_representation','Figure 2. Transfer-pair representation and signed displacement correlations. (a) Following entry A→B, repeated exchange between the same unordered pair {A,B} forms one residence. Relative to the preceding pair {X,A}, escape produces {B,C} (onward), {A,C} with C different from X (branch-back), or {A,X} (exact return). The depicted two C sites are alternative partners. The molecular drawing shows an internal-exchange instant with the carrier on A, not the immediate post-entry configuration. The complete structural displacement g_m=a_m+q_m includes internal exchange after entry and the terminal escape once; the pair-creating entry belongs to the preceding interval. (b) An illustrative fixed-site sequence uses alternating pairs {A,B} and {B,C}. Each net g arrow is the sum of internal and exit vectors, not another transfer. (c) The example illustrates negative, positive and negative dot products at separations 1, 2 and 3; these signs are not imposed on ensemble measurements. Lowercase g denotes a vector; uppercase G_k denotes the averaged dot product. Pair grouping preserves the original defect displacement and assumes neither independent nor Markovian pair transitions.')

def grids(rows,height):
 fig,ax=plt.subplots(rows,2,figsize=(180*MM,height*MM),squeeze=False)
 fig.subplots_adjust(left=.12,right=.98,bottom=.11,top=.92,wspace=.28,hspace=.40)
 for a,l in zip(ax.flat,'abcdefghijklmnopqrstuvwxyz'):
  a.spines[['top','right']].set_visible(False);a.tick_params(direction='out',length=2.5,width=.6)
  a.text(-.17,1.035,l,transform=a.transAxes,fontsize=10,weight='bold',va='bottom')
 for j in range(2):ax[0,j].set_title(['Aqueous KOH, 333 K','AEM, 350 K'][j],pad=10,fontweight='bold')
 return fig,ax
def water(ax,label=True):
 ax.set_xscale('log');ax.set_xlim(110,1.7)
 ax.xaxis.set_major_locator(FixedLocator([100,50,20,10,5,2]));ax.xaxis.set_major_formatter(FixedFormatter(['100','50','20','10','5','2']));ax.xaxis.set_minor_locator(NullLocator())
 if label:ax.set_xlabel(r'Nominal waters per charge, $w$')
 else:ax.tick_params(labelbottom=False)
def eb(ax,x,y,e,color,marker,label,ls='-'):
 ax.errorbar(np.asarray(x,float),np.asarray(y,float),yerr=np.asarray(e,float),color=color,
             marker=marker,ms=3.3,mfc='white',mew=.7,lw=1.05,elinewidth=.65,capsize=1.5,label=label,ls=ls)
def zero(ax):ax.axhline(0,color=GREY,lw=.6,zorder=0)

def fig3():
 fig,axs=grids(3,158)
 for j,d in enumerate(select()):
  for field,col,m,lab in [('D_total',INK,'o',r'$D_{\mathrm{tot}}$'),('D_structural',TEAL,'^',r'$D_{\mathrm{str}}$'),('D_vehicular',BLUE,'s',r'$D_{\mathrm{veh}}$'),('D_cross',PURPLE,'D',r'$D_{\mathrm{cross}}$')]:
   eb(axs[0,j],d.w,d[field+'_mean'],d[field+'_sem'],col,m,lab)
  zero(axs[0,j]);axs[0,j].set(ylim=(-.11,.53),yticks=[-.1,0,.2,.4]);axs[0,j].legend(loc='upper right',frameon=False,ncol=2,columnspacing=.7,handlelength=1.5)
  for field,col,m,lab in [('raw_rate',GREEN,'o',r'$\Gamma_{\mathrm{raw}}$'),('jump2',AMBER,'s',r'$\langle|\mathbf{d}|^2\rangle$'),('D_structural',TEAL,'^',r'$D_{\mathrm{str}}$')]:
   y=d[field+'_mean'].to_numpy();e=d[field+'_sem'].to_numpy();err=np.sqrt((e/y[0])**2+(y*e[0]/y[0]**2)**2);err[0]=0
   eb(axs[1,j],d.w,y/y[0],err,col,m,lab)
  axs[1,j].set(ylim=(0,1.3),yticks=[0,.4,.8,1.2]);axs[1,j].axhline(1,color=GREY,lw=.6,ls=':');axs[1,j].legend(loc='lower left',frameon=False)
  eb(axs[2,j],d.w,d.f_eff_mean,d.f_eff_sem,TEAL,'o',r'$f_{\mathrm{eff}}$');axs[2,j].set(ylim=(0,.085),yticks=[0,.02,.04,.06,.08])
  for i in range(3):water(axs[i,j],i==2)
 axs[0,0].set_ylabel(r'Fitted $D$ ($\mathrm{\AA^2\,ps^{-1}}$)');axs[1,0].set_ylabel('Relative to water-rich value');axs[2,0].set_ylabel(r'Absolute $f_{\mathrm{eff}}$')
 save(fig,'Fig3_diffusion_budget','Figure 3. Transfer activity persists while diffusion falls. Columns compare KOH at 333 K and AEM at 350 K. (a,b) Total, structural, vehicular and cross coefficients fitted over 10–100 ps using identical accepted origins for all components. (c,d) Raw transfer frequency, mean-squared raw displacement and structural diffusion, each normalized to its own water-rich endpoint. (e,f) Absolute f_eff=D_str/D_0,raw. All symbols show source block means and error bars show block SEM; normalized errors follow the archived propagation convention, with zero error for the reference divided by itself. Nominal water availability decreases from left to right. AEM displacement estimates require uninterrupted aqueous-active intervals, whereas raw transfer rates use all active exposure; its ratio is therefore a conditional transport index. These are finite-window estimates, not automatically asymptotic diffusion coefficients.')

def fig4():
 fig,axs=grids(2,120)
 k=read('confinement_KOH.csv').sort_values('c_M');a=read('confinement_AEM.csv').set_index('lambda').loc[LAM].reset_index()
 for j,(d,c) in enumerate(zip(select(),[k,a])):
  for field,col,m,lab in [('eta_intra',TEAL,'o',r'$f_{\mathrm{intra}}$'),('eta_inter',AMBER,'s',r'$f_{\mathrm{inter}}$')]:eb(axs[0,j],d.w,d[field+'_mean'],d[field+'_sem'],col,m,lab)
  axs[0,j].set(ylim=(0,.52),yticks=[0,.1,.2,.3,.4,.5]);axs[0,j].legend(loc='upper right',frameon=False)
  raw='mean_n_raw_sameblock' if j==0 else 'mean_n_raw'
  eb(axs[1,j],d.w,c[raw+'_mean'],c[raw+'_sem'],GREY,'o',r'$N_{\mathrm{raw}}$')
  eb(axs[1,j],d.w,c.N_eff_mean,c.N_eff_sem,TEAL,'s',r'$N_{\mathrm{eff}}$')
  axs[1,j].set(ylim=(0,11),yticks=[0,2,4,6,8,10]);axs[1,j].legend(loc='upper right',frameon=False)
  water(axs[0,j],False);water(axs[1,j])
 axs[0,0].set_ylabel('Absolute displacement factors');axs[1,0].set_ylabel('Changes / squared-displacement units')
 save(fig,'Fig4_intra_inter_cancellation','Figure 4. Cancellation within pair intervals and between successive pairs. (a,b) Absolute f_intra=D_0,pair/D_0,raw and f_inter=D_str/D_0,pair. (c,d) Mean raw changes assigned to a complete residence, N_raw, and N_eff=G_0/C_0, the retained squared displacement in raw-transfer units. N_eff is not a count of successful transfers. The complete pair displacement includes its terminal escape, so f_intra describes the specified pair interval rather than internal exchange alone. Values and SEM are the archived block estimates. Factorization is exact for consistently defined individual estimates; separately averaged factors need not multiply to the averaged f_eff. AEM ratio and survival-conditioning qualifications follow Figure 3.')

def fate_table(j):
 return read('pathways_KOH.csv') if j==0 else read('pathways_AEM.csv')
def fate_curves(ax,j,field,err):
 p=fate_table(j)
 for f,c,m,l in FATES:
  q=p[p.fate==f]
  q=q.sort_values('c_M') if j==0 else q[(q.temperature_K==350)&q['lambda'].isin(LAM)].set_index('lambda').loc[LAM]
  eb(ax,WATER if j==0 else LAM,q[field],q[err],c,m,l)

def fig5():
 fig,axs=grids(3,176);fig.subplots_adjust(hspace=.55)
 corr=read('pair_correlations.csv')
 for j,family in enumerate(['KOH','AEM']):
  ids=['1koh','25koh'] if j==0 else ['T350K_lambda50','T350K_lambda5']
  labs=['Water-rich: 0.56 M','Water-poor: 17.89 M'] if j==0 else [r'Water-rich: $\lambda=50$',r'Water-poor: $\lambda=5$']
  for cond,col,m,lab in zip(ids,[TEAL,PURPLE],['o','s'],labs):
   q=corr[corr.condition_id==cond].sort_values('k');x=q.k.to_numpy();y=q['mean'].to_numpy();e=q['sem'].to_numpy()
   axs[0,j].fill_between(x,y-e,y+e,color=col,alpha=.16,lw=0);axs[0,j].plot(x,y,color=col,lw=.85,marker=m,ms=2.0,mfc='white',mew=.5,label=lab)
  zero(axs[0,j]);axs[0,j].set(xlim=(-.3,30.3),ylim=(-.8,1.05),xticks=[0,5,10,15,20,25,30],yticks=[-.5,0,.5,1]);axs[0,j].set_xlabel(r'Pair-residence separation, $k$');axs[0,j].legend(loc='upper right',frameon=False,fontsize=6.6)
  fate_curves(axs[1,j],j,'P_fate_mean','P_fate_sem');axs[1,j].set(ylim=(0,.76),yticks=[0,.2,.4,.6]);water(axs[1,j],False)
  fate_curves(axs[2,j],j,'G1_contribution_over_G0_mean','G1_contribution_over_G0_sem')
  p=fate_table(j);q=p.drop_duplicates('c_M' if j==0 else 'lambda')
  q=q.sort_values('c_M') if j==0 else q[(q.temperature_K==350)&q['lambda'].isin(LAM)].set_index('lambda').loc[LAM]
  eb(axs[2,j],WATER if j==0 else LAM,q.G1_triple_over_G0_mean,q.G1_triple_over_G0_sem,INK,'^','Sum','--')
  zero(axs[2,j]);axs[2,j].set(ylim=(-.85,.17),yticks=[-.8,-.6,-.4,-.2,0]);water(axs[2,j]);axs[1,j].legend(loc='lower center',bbox_to_anchor=(.5,1.025),frameon=False,fontsize=6.4,ncol=3,columnspacing=.55,handlelength=1.2);axs[2,j].legend(loc='lower left',frameon=False,fontsize=6.6,ncol=2,columnspacing=.6)
 axs[0,0].set_ylabel(r'$G_k/G_0$');axs[1,0].set_ylabel('Exit-pathway probability');axs[2,0].set_ylabel(r'Contribution to $G_1/G_0$')
 save(fig,'Fig5_signed_memory_and_pathways','Figure 5. Signed inter-pair correlations and exit pathways. (a,b) Measured G_k/G_0 for water-rich and water-poor endpoints through k=30; k counts complete pair residences, not raw transfers or physical time. Shading shows one block SEM. (c,d) Onward, branch-back and exact-return probabilities across all six conditions. (e,f) Pathway-weighted adjacent-pair contributions P_alpha <g_(m-1)·g_m | alpha_m>/G_0; the dashed curve is their sum on the classifiable-triple cohort. Pathway labels belong to the right-hand residence. Error bars are source block SEM. The full correlation and classifiable-triple populations differ slightly, so their first-lag estimates need not coincide exactly. Finite-lag curves diagnose memory but do not establish convergence of the infinite sum. No pair-correlation data for k=31–60 are extrapolated. Conditional directional cosines remain available in the supplied source tables and are distinct from the magnitude-weighted dot products shown here.')

def fig6():
 fig,axs=grids(2,130)
 k=read('cross_KOH.csv').sort_values('c_M');a=read('cross_AEM_temporal.csv');a=a[(a.K==30)&(a.temperature_K==350)].set_index('lambda').loc[LAM]
 for j,(d,q) in enumerate(zip(select(),[k,a])):
  for field,col,m,lab in [('Dcross_local',TEAL,'o','Same residence'),('Dcross_memory',PURPLE,'s','Delayed'),('Dcross_cumulative',INK,'D','Sum')]:eb(axs[0,j],d.w,q[field+'_mean'],q[field+'_sem'],col,m,lab)
  axs[0,j].set(ylim=(-.24,.25),yticks=[-.2,-.1,0,.1,.2]);zero(axs[0,j]);water(axs[0,j],False);axs[0,j].legend(loc='upper right',frameon=False,fontsize=7)
  ad=read('cross_AEM_channels.csv')
  for field,col,m,lab in [('within_pair',GREY,'^','Internal exchange')]+FATES:
   if j==0:y=k['Dcross_'+field+'_mean'];e=k['Dcross_'+field+'_sem']
   else:
    p=ad[(ad.K==30)&(ad.temperature_K==350)&(ad.pathway==field)].set_index('lambda').loc[LAM];y=p.Dcross_mean;e=p.Dcross_sem
   eb(axs[1,j],d.w,y,e,col,m,lab)
  axs[1,j].set(ylim=(-.085,.078),yticks=[-.08,-.04,0,.04]);zero(axs[1,j]);water(axs[1,j]);axs[1,j].legend(loc='upper right',frameon=False,ncol=2,fontsize=6.4,columnspacing=.55,handlelength=1.25)
 axs[0,0].set_ylabel(r'Cross sum ($\mathrm{\AA^2\,ps^{-1}}$)');axs[1,0].set_ylabel(r'Channel contribution ($\mathrm{\AA^2\,ps^{-1}}$)')
 fig.text(.5,.025,r'Finite reconstruction at $K=30$ residence lags; both structural–vehicular time orders retained',ha='center',fontsize=7,color=GREY)
 save(fig,'Fig6_structural_vehicular_coupling','Figure 6. Positive local covariance and negative delayed coupling. (a,b) Same-residence, delayed and summed contributions to the finite K=30 structural–vehicular cross reconstruction. (c,d) Structural channels: internal exchange and onward, branch-back and exact-return terminal transfers. Each channel includes both same-residence and delayed covariance, and both time orders enter the delayed sum. Error bars are archived block SEM. The KOH values use the publication pathway table and the AEM temporal values use the matching classifiable-residence table, so channel totals and temporal totals refer to consistent retained populations. A negative channel does not mean all covariance within that residence is negative. The delayed negative contribution need not grow in absolute magnitude with water scarcity; weaker positive compensation exposes the negative net coupling. K=30 does not establish complete memory convergence. AEM classifiable-residence sums and survival-conditioned physical-time diffusion remain distinct estimators.')

def numerical_checks():
 k,a=select()
 CHECKS['conditions']={'KOH':k.condition_id.tolist(),'AEM':a.condition_id.tolist()}
 CHECKS['max_diffusion_component_closure']=float(max(np.max(np.abs(d.D_total_mean-d.D_structural_mean-d.D_vehicular_mean-d.D_cross_mean)) for d in [k,a]))
 assert CHECKS['max_diffusion_component_closure']<1e-8  # archived decimal precision
 CHECKS['max_factorization_product_error']=float(max(np.max(np.abs(d.factorization_product_mean-d.f_eff_mean)) for d in [k,a]))
 CHECKS['factorization_note']='The algebraic product is exact on matched estimates. Archived complete-pair products and raw-fit ratios use slightly different finite-boundary populations; this residual is preserved, not corrected.'
 CHECKS['pathway_checks']=[]
 for j in range(2):
  p=fate_table(j);key='c_M' if j==0 else 'lambda'
  if j==1:p=p[(p.temperature_K==350)&p['lambda'].isin(LAM)]
  sums=p.groupby(key).agg(prob=('P_fate_mean','sum'),weighted=('G1_contribution_over_G0_mean','sum'),total=('G1_triple_over_G0_mean','first'))
  e=float(np.max(np.abs(sums.weighted-sums.total)));pe=float(np.max(np.abs(sums.prob-1)))
  assert e<1e-10 and pe<1e-10
  assert (p.mean_cos_mean.abs()<=1+1e-12).all()
  CHECKS['pathway_checks'].append({'family':['KOH','AEM'][j],'probability_error':pe,'weighted_G1_error':e})
 c=read('pair_correlations.csv');assert c.groupby('condition_id').k.apply(lambda s:set(s)==set(range(31))).all()
 CHECKS['pair_correlation_max_lag']=30
 kk=read('cross_KOH.csv');cols=['Dcross_'+f+'_mean' for f in ['within_pair','onward','branch_back','exact_return']]
 ke=float(np.max(np.abs(kk[cols].sum(axis=1)-kk.Dcross_cumulative_mean)))
 ac=read('cross_AEM_channels.csv');at=read('cross_AEM_temporal.csv');ac=ac[(ac.K==30)&(ac.temperature_K==350)];at=at[(at.K==30)&(at.temperature_K==350)].set_index('lambda')
 ae=float(np.max(np.abs(ac.groupby('lambda').Dcross_mean.sum()-at.Dcross_cumulative_mean)))
 CHECKS['cross_channel_closure']={'KOH':ke,'AEM':ae};assert max(ke,ae)<1e-10
 for p in DATA.glob('*.csv'):
  q=pd.read_csv(p)
  for col in q.columns:
   if col.endswith('_sem'):assert (q[col].dropna()>=0).all(),(p,col)
 CHECKS['passed']=True

def review():
 from reportlab.pdfgen import canvas
 from reportlab.lib.utils import simpleSplit
 from reportlab.pdfbase import pdfmetrics
 from reportlab.pdfbase.ttfonts import TTFont
 pdfmetrics.registerFont(TTFont('ReviewSans','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'))
 pdfmetrics.registerFont(TTFont('ReviewBold','/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'))
 path=ROOT/'Paper1_figures_review.pdf';cv=canvas.Canvas(str(path),pagesize=(595.276,841.89))
 for i,(stem,cap) in enumerate(CAPTIONS,1):
  cv.setFont('ReviewBold',13);cv.setFillColorRGB(.15,.20,.27);cv.drawString(34,803,f'Paper 1 | Figure {i}')
  cv.setFont('ReviewSans',8);cv.setFillColorRGB(.4,.45,.5);cv.drawString(34,786,'Figure review • 14 October 2026')
  h=fitz.open(FIG/(stem+'.pdf'))[0].rect.height;w=fitz.open(FIG/(stem+'.pdf'))[0].rect.width
  height=min(530,527*h/w);bottom=765-height
  # Blank slot is filled with vector PDF by PyMuPDF below.
  cv.setFillColorRGB(.15,.20,.27);cv.setFont('ReviewSans',8.2)
  y=bottom-18
  for line in simpleSplit(cap,'ReviewSans',8.2,527):cv.drawString(34,y,line);y-=11.5
  assert y>35,(stem,y)
  cv.setFont('ReviewSans',7);cv.setFillColorRGB(.5,.5,.5);cv.drawRightString(560,24,f'{i}/6');cv.showPage()
 cv.save()
 doc=fitz.open(path)
 for i,(stem,_) in enumerate(CAPTIONS):
  src=fitz.open(FIG/(stem+'.pdf'));r=src[0].rect;height=min(530,527*r.height/r.width)
  doc[i].show_pdf_page(fitz.Rect(34,841.89-765,561,841.89-765+height),src,0,keep_proportion=True)
 temp=ROOT/'review_complete.pdf';doc.save(temp,garbage=4,deflate=True);doc.close();temp.replace(path)

if __name__=='__main__':
 numerical_checks()
 for f in [fig1,fig2,fig3,fig4,fig5,fig6]:f()
 (ROOT/'figure_captions.txt').write_text('\n\n'.join(c for _,c in CAPTIONS)+'\n')
 CHECKS['layout_audit']=AXES_AUDIT
 assert all(not r['outside_canvas_text'] for r in AXES_AUDIT),AXES_AUDIT
 (ROOT/'validation.json').write_text(json.dumps(CHECKS,indent=2))
 review()
 print('PASS: six figures, source-value checks, probability and covariance closure, layout bounds, vector review PDF.')
