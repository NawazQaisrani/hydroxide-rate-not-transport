"""Supplementary Figs. S1-S4 and S7-S9.

Figs. S2 and S3 reuse the drawing paths of the original vector panels (no digitized
data); reproduce/check_S2_S3.py checks them against the Stage-1 tables.
"""
from pathlib import Path
from io import BytesIO
import hashlib, json, re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.path import Path as MPath
from matplotlib.patches import PathPatch, Circle, FancyArrowPatch
import fitz

ROOT=Path(__file__).resolve().parents[2]
DATA=Path(__file__).resolve().parent/'data'
OUT=ROOT/'figures/supplementary'
MM=1/25.4
TEAL='#008B85';BLUE='#0072B2';PURPLE='#7650A1';AMBER='#B57800';INK='#30343B';GREY='#777777'
COLS=['#6F58A8','#3D579C','#0072B2','#009E73','#B57800','#D55E00']
CONCS=[.56,1.13,2.32,6.26,12.25,17.89]
LAM=[50,20,15,12,10,5]
WATERS=[98,48,23,8,64/18,2]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,
 'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':6.7,
 'axes.linewidth':.75,'grid.linewidth':.55,'lines.linewidth':1.15,
 'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','mathtext.default':'regular'})
AUDIT=[]
def read(n):return pd.read_csv(DATA/n)
def grid(rows=2):
    h=32+rows*(64/1.4)+(rows-1)*30+15
    fig=plt.figure(figsize=(170*MM,h*MM));axes=[]
    for i in range(2*rows):
        row,col=divmod(i,2);y=h-32-(row+1)*(64/1.4)-row*30
        ax=fig.add_axes([(19+84*col)/170,y/h,64/170,(64/1.4)/h]);axes.append(ax)
        ax.spines[['top','right']].set_visible(False)
        ax.tick_params(width=.7,length=2.8,pad=2)
        ax.grid(axis='y',color='#E2E5E8',lw=.55);ax.set_axisbelow(True)
        ax.text(-.20,1.055,chr(97+i),transform=ax.transAxes,fontsize=9,fontweight='bold',va='bottom')
    return fig,axes
def eb(ax,x,y,e,c,m,label=None,ls='-'):
    ax.errorbar(np.asarray(x,float),np.asarray(y,float),yerr=np.asarray(e,float),
      color=c,marker=m,mfc='white',mew=.8,ms=3.5,lw=1.1,elinewidth=.7,capsize=1.6,label=label,ls=ls)
def legend(ax,ncol=2):
    h,l=ax.get_legend_handles_labels()
    if h:ax.legend(h,l,loc='lower left',bbox_to_anchor=(0,1.025),ncol=ncol,
       frameon=False,handlelength=1.25,columnspacing=.8,labelspacing=.35,borderaxespad=0)
def native(ax):ax.set(xlim=(-.2,18.6),xticks=[0,5,10,15],xlabel='KOH concentration (M)')
def water(ax):
    ax.set_xscale('log');ax.set_xlim(110,1.7)
    ax.set_xticks([100,50,20,10,5,2],labels=['100','50','20','10','5','2'])
    ax.minorticks_off();ax.set_xlabel(r'Nominal loading, $w$')
def zero(ax,value=0):ax.axhline(value,color=GREY,lw=.6,ls='--')
def save(fig,name,sources,mode='numerical tables'):
    fig.canvas.draw();ren=fig.canvas.get_renderer()
    boxes=[a.get_window_extent(ren) for a in fig.axes if a.axison]
    issues=[]
    for ax in fig.axes:
        le=ax.get_legend()
        if le and any(le.get_window_extent(ren).overlaps(b) for b in boxes):issues.append('legend intersects data region')
    # Tick artists beyond the view are not drawn by Matplotlib.
    for ax in fig.axes:
        for axis,lim in [(ax.xaxis,ax.get_xlim()),(ax.yaxis,ax.get_ylim())]:
            for t in axis.get_major_ticks()+axis.get_minor_ticks():
                if not min(lim)<=t.get_loc()<=max(lim):t.label1.set_visible(False);t.label2.set_visible(False)
    for t in fig.findobj(matplotlib.text.Text):
        if t.get_visible() and t.get_text():
            b=t.get_window_extent(ren)
            if b.x0<-.5 or b.y0<-.5 or b.x1>fig.bbox.width+.5 or b.y1>fig.bbox.height+.5:issues.append('off canvas: '+t.get_text())
    if issues:raise ValueError((name,issues))
    for ext in ['pdf','svg','png']:
        stream=BytesIO();fig.savefig(stream,format=ext,dpi=450)
        p=OUT/(name+'.'+ext);tmp=p.with_suffix(p.suffix+'.complete');tmp.write_bytes(stream.getvalue());tmp.replace(p)
    AUDIT.append({'figure':name,'mode':mode,'sources':sources,'width_mm':170,'panel_ratio':1.4,'issues':issues})
    plt.close(fig)

def construction():
    fig,aa=grid();d=read('boundary.csv').sort_values('c_M')
    for key,c,m,label in [('Dtot',INK,'o','Total'),('Dstr',TEAL,'^','Structural'),('Dveh',BLUE,'s','Vehicular'),('Dcross',PURPLE,'D','Cross')]:
        eb(aa[0],d.c_M,d[key+'_single'],d[key+'_single_sem'],c,m,label)
        aa[0].errorbar(d.c_M,d[key+'_pair'],yerr=d[key+'_pair_sem'],color=c,marker=m,mfc=c,ms=2.5,ls='--',lw=.9,elinewidth=.7,capsize=1.5)
    native(aa[0]);aa[0].set_ylabel(r'$D$ ($\mathrm{\AA^2\,ps^{-1}}$)');zero(aa[0]);legend(aa[0])
    d=read('filtering.csv')
    for c,(con,z) in zip(COLS,d.groupby('c_M',sort=True)):
        z=z.sort_values('tau_core_fs');ref=z[z.tau_core_fs==0].iloc[0]
        ys=[z.Gamma_core_per_OH_ps_mean/ref.Gamma_core_per_OH_ps_mean,
            z.Dstr_core_msd_A2_per_ps_mean/z.D0_core_A2_per_ps_mean,
            z.Dstr_core_msd_A2_per_ps_mean/ref.Dstr_core_msd_A2_per_ps_mean]
        for ax,y in zip(aa[1:],ys):ax.plot(z.tau_core_fs,y,color=c,marker='o',mfc='white',ms=3,label=f'{con:g} M')
    for ax,ylabel,lims in zip(aa[1:],[r'$\Gamma_{\mathrm{filtered}}/\Gamma_{\mathrm{raw}}$',r'$D_{\mathrm{str,filtered}}/D_{0,\mathrm{filtered}}$',r'$D_{\mathrm{str,filtered}}/D_{\mathrm{str,raw}}$'],[(0,1.1),(0,.85),(.65,1.18)]):
        ax.set(xlim=(-8,510),ylim=lims,xlabel='Minimum persistence (fs)',ylabel=ylabel);legend(ax,3)
    zero(aa[1],1);zero(aa[3],1)
    save(fig,'FigS1_construction_controls',['boundary.csv','filtering.csv'])

def returns():
    fig,aa=grid();g=read('return_sides.csv').sort_values('c_M')
    t=read('return_cutoffs.csv');q=read('return_lifetimes.csv')
    n=read('return_reference.csv').query("null_model=='hbond'").sort_values('c_M')
    for key,c,m,label in [('P_entry_side',TEAL,'o','Exit through A'),('P_X_given_entry_side',PURPLE,'D','Return given exit through A')]:
        eb(aa[0],g.c_M,g[key+'_mean'],g[key+'_sem'],c,m,label)
    native(aa[0]);aa[0].set(ylim=(.4,.94),ylabel='Probability');legend(aa[0],1)
    for c,con in zip(COLS,CONCS):
        z=t[np.isclose(t.c_M,con)].sort_values('threshold_ps')
        eb(aa[1],z.threshold_ps,z.P_exact_return_retained_gt_mean,z.P_exact_return_retained_gt_sem,c,'o',f'{con:g} M')
        z=q[np.isclose(q.c_M,con)].sort_values('lifetime_quantile')
        eb(aa[2],z.lifetime_quantile+1,z.P_exact_return_mean,z.P_exact_return_sem,c,'o',f'{con:g} M')
    aa[1].set(xlabel='Minimum residence duration (ps)',ylabel='Exact-return probability',xlim=(0,None));legend(aa[1],3)
    aa[2].set(xlabel='Residence-lifetime quintile',ylabel='Exact-return probability',xticks=[1,2,3,4,5],xlim=(.8,5.2));legend(aa[2],3)
    for key,c,m,label in [('P_exact_obs_valid',PURPLE,'D','Observed'),('P_exact_null',TEAL,'o','Uniform-choice reference')]:
        eb(aa[3],n.c_M,n[key+'_mean'],n[key+'_sem'],c,m,label)
    native(aa[3]);aa[3].set_ylabel('Exact-return probability');legend(aa[3],1)
    save(fig,'FigS2_return_controls',['return_sides.csv','return_cutoffs.csv','return_lifetimes.csv','return_reference.csv'])

def select():
    d=read('conditions.csv');k=d[(d.family=='KOH')&(d.temperature_K==333)].sort_values('concentration_M').copy()
    a=d[(d.family=='AEM')&(d.temperature_K==350)&d['lambda'].isin(LAM)].set_index('lambda').loc[LAM].reset_index().copy()
    k['w']=WATERS;a['w']=LAM;return k,a
def cross_convergence():
    fig,aa=grid();k=read('cross_cutoffs_KOH.csv');a=read('cross_cutoffs_AEM.csv')
    for j,d in enumerate(select()):
        for i,row in enumerate(d.itertuples(index=False)):
            q=k[k.system==row.condition_id].sort_values('event_lag') if j==0 else a[(a.temperature_K==350)&(a['lambda']==row.control_value)].sort_values('K')
            eb(aa[j],q.event_lag if j==0 else q.K,q.Dcross_cumulative_mean,q.Dcross_cumulative_sem,COLS[i],'o',f'{row.concentration_M:g} M' if j==0 else fr'$\lambda={row.control_value:g}$')
        aa[j].set(xlabel=r'Pair-separation cutoff, $K$',ylabel=r'Cross sum ($\mathrm{\AA^2\,ps^{-1}}$)');zero(aa[j]);legend(aa[j],3)
        eb(aa[j+2],d.w,d.D_cross_mean,d.D_cross_sem,PURPLE,'o','Time-domain fit')
        eb(aa[j+2],d.w,d.Dcross_cumulative_mean,d.Dcross_cumulative_sem,INK,'D',r'Pair sum, $K=30$')
        water(aa[j+2]);aa[j+2].set_ylabel(r'$D_{\mathrm{cross}}$ ($\mathrm{\AA^2\,ps^{-1}}$)');zero(aa[j+2]);legend(aa[j+2],1)
    save(fig,'FigS3_cross_convergence',['cross_cutoffs_KOH.csv','cross_cutoffs_AEM.csv','conditions.csv'])

def fitting():
    fig,aa=grid();d=read('fit_windows.csv');s=read('local_slopes.csv')
    for ax,key in zip(aa[:2],['D_tot','D_str']):
        for win,c,m in [('10:100',TEAL,'o'),('100:500',PURPLE,'s')]:
            z=d[d.fit_window==win].sort_values('c_M');eb(ax,z.c_M,z[key+'_mean'],z[key+'_sem'],c,m,win.replace(':','--')+' ps')
        native(ax);ax.set_ylabel(r'$D_{\mathrm{'+('tot' if key=='D_tot' else 'str')+r'}}$ ($\mathrm{\AA^2\,ps^{-1}}$)');legend(ax,1)
    for ax,key in zip(aa[2:],['tot','str']):
        ax.axvspan(10,100,color=GREY,alpha=.07,lw=0)
        for c,con in zip(COLS,CONCS):
            z=s[np.isclose(s.c_M,con)&(s.quantity==key)].sort_values('lag_ps');eb(ax,z.lag_ps,z['mean'],z['sem'],c,'o',f'{con:g} M')
        ax.set(xscale='log',xlabel='Physical lag (ps)',ylabel=r'Local slope, $\alpha_{\mathrm{'+key+r'}}$',ylim=(.35,1.30));zero(ax,1);legend(ax,3)
    save(fig,'FigS4_fit_window_checks',['fit_windows.csv','local_slopes.csv'])

VECTOR_AUDIT=[]
def reuse_vectors(ax,page,box,skip_below=None,recolour=None):
    """Reuse complete source PDF paths in normalized axis coordinates."""
    b=fitz.Rect(box);items=[];tickx=[];ticky=[]
    def norm(p):return ((p.x-b.x0)/b.width,(b.y1-p.y)/b.height)
    for drawing in page.get_drawings():
        col=drawing['color'];rr=drawing['rect']
        if col is None:continue
        # Tick marks determine original scale positions exactly.
        if max(col)<.1 and len(drawing['items'])==1 and drawing['items'][0][0]=='l':
            _,p,q=drawing['items'][0]
            if b.x0-.03<=p.x<=b.x1+.03 and abs(p.x-q.x)<.01 and abs(p.y-b.y1)<.03 and abs(q.y-p.y)<4:tickx.append(p.x)
            if b.y0-.03<=p.y<=b.y1+.03 and abs(p.y-q.y)<.01 and abs(p.x-b.x0)<.03 and abs(q.x-p.x)<4:ticky.append(p.y)
        # Data paths are coloured or mid-grey, not the black frame/light grid.
        if max(col)-min(col)<.015 and not .35<sum(col)/3<.7:continue
        if rr.x0<b.x0-1 or rr.x1>b.x1+1 or rr.y0<b.y0-1 or rr.y1>b.y1+1:continue
        if skip_below is not None and rr.y0>skip_below:continue
        # Drop legacy legend handles inside otherwise empty plot corners.
        if b.x0>270 and b.y0>150 and rr.y0<185 and rr.x0>340:continue
        vertices=[];codes=[]
        def move(p):
            v=norm(p)
            if not vertices or vertices[-1]!=v or codes[-1]==MPath.CLOSEPOLY:
                vertices.append(v);codes.append(MPath.MOVETO)
        def line(p):vertices.append(norm(p));codes.append(MPath.LINETO)
        for it in drawing['items']:
            op=it[0]
            if op=='l':move(it[1]);line(it[2])
            elif op=='c':
                move(it[1])
                for p in it[2:]:vertices.append(norm(p));codes.append(MPath.CURVE4)
            elif op=='re':
                r=it[1];move(r.tl);line(r.tr);line(r.br);line(r.bl);vertices.append(norm(r.tl));codes.append(MPath.CLOSEPOLY)
            elif op=='qu':
                q=it[1];move(q.ul);line(q.ur);line(q.lr);line(q.ll);vertices.append(norm(q.ul));codes.append(MPath.CLOSEPOLY)
            else:raise ValueError(op)
        if not vertices:continue
        if drawing['closePath'] and codes[-1]!=MPath.CLOSEPOLY:vertices.append(vertices[0]);codes.append(MPath.CLOSEPOLY)
        original=tuple(round(x,6) for x in col)
        if recolour:col=recolour(col)
        display_vertices=vertices
        # Marker size is a drawing style: preserve its centre but use isotropic
        # physical sizing so the relayout does not turn circles into ellipses.
        if drawing['fill'] is not None and rr.width<5 and rr.height<5:
            centre=norm(fitz.Point((rr.x0+rr.x1)/2,(rr.y0+rr.y1)/2))
            aw=ax.get_position().width*ax.figure.get_figwidth()*72
            ah=ax.get_position().height*ax.figure.get_figheight()*72
            sc=3.5/max(rr.width,rr.height)
            display_vertices=[(centre[0]+(v[0]-centre[0])*b.width*sc/aw,
                               centre[1]+(v[1]-centre[1])*b.height*sc/ah) for v in vertices]
        fill=(*drawing['fill'],drawing['fill_opacity']) if drawing['fill'] is not None else 'none'
        patch=PathPatch(MPath(display_vertices,codes),transform=ax.transAxes,
            facecolor=fill,edgecolor=(*col,drawing['stroke_opacity']),
            linewidth=max(.65,min(1.15,drawing['width'] or .7)),clip_on=True,zorder=3)
        ds=re.findall(r'[-+]?[0-9]*\.?[0-9]+',drawing.get('dashes',''))
        if len(ds)>1:
            lengths=[float(x) for x in ds[:-1]]
            if lengths:patch.set_linestyle((float(ds[-1]),lengths))
        ax.add_patch(patch)
        items.append({'vertices':vertices,'codes':codes,'source_color':original})
    ax.set(xlim=(0,1),ylim=(0,1));ax.grid(False)
    VECTOR_AUDIT.append({'source_page_sha256':hashlib.sha256(page.parent.tobytes()).hexdigest(),
       'source_plot_rect':list(box),'retained_paths':len(items),
       'normalized_path_sha256':hashlib.sha256(json.dumps(items,sort_keys=True,default=int).encode()).hexdigest(),
       'operation':'Exact drawing primitives; affine relayout only; no digitization/refit'})
    return sorted(set(tickx)),sorted(set(ticky))
def ticks(ax,box,xx,yy,xlabels,ylabels):
    b=fitz.Rect(box)
    assert len(xx)==len(xlabels),(xx,xlabels)
    assert len(yy)==len(ylabels),(yy,ylabels)
    ax.set_xticks([(x-b.x0)/b.width for x in xx],labels=xlabels)
    ax.set_yticks([(b.y1-y)/b.height for y in yy],labels=ylabels)

def single_identity():
    fig,aa=grid();ax=aa[0];ax.axis('off')
    ax.text(.02,.94,'Initiating defect transfer',fontsize=8,va='top')
    for x,label,col in [(.35,'A', '#D54D44'),(.72,'B','#E88728')]:
        ax.add_patch(Circle((x,.72),.055,facecolor=col,edgecolor='white',lw=.7))
        ax.text(x,.72,label,ha='center',va='center',fontsize=7,color='white',weight='bold')
    ax.add_patch(FancyArrowPatch((.43,.72),(.64,.72),arrowstyle='-|>',mutation_scale=9,lw=1,color=INK))
    ax.text(.02,.50,r'Inspect the carrier after time $\tau$',fontsize=8)
    for y,selected,lab in [(.35,'A','Return to A'),(.20,'B','Retention at B'),(.05,'C','Outside {A,B}')]:
        for x,oxygen in zip([.10,.24,.38],'ABC'):
            ax.add_patch(Circle((x,y),.04,facecolor='#E88728' if oxygen==selected else '#D54D44',lw=0))
            ax.text(x,y,oxygen,ha='center',va='center',fontsize=6,color='white')
        ax.text(.49,y,lab,fontsize=7.5,va='center')
    doc=fitz.open(Path(__file__).resolve().parent/'reference/endpoint_time_original.pdf');page=doc[0]
    boxes=[(76.3049,26.7559,173.7661,178.8813),(204.9534,26.7559,302.4143,178.8813),(333.6018,26.7559,431.0631,178.8813)]
    for i,(ax,b) in enumerate(zip(aa[1:],boxes)):
        xx,yy=reuse_vectors(ax,page,b,skip_below=150 if i==0 else None)
        # Display a readable subset of the original tick positions.
        yl=[f'{v:.1f}' for v in ([.4,.3,.2,.1,0] if i==0 else [.5,.4,.3,.2,.1,0])] if i<2 else [f'{v:.2f}' for v in [.4,.35,.3,.25,.2,.15,.1,.05,0]]
        ticks(ax,b,xx,yy,['0','5','10','15'],yl)
        if i==2:
            vals=ax.get_yticks();labs=[x.get_text() for x in ax.get_yticklabels()];ax.set_yticks(vals[::2],labels=labs[::2])
        ax.set_xlabel('KOH concentration (M)');ax.set_ylabel([r'$P_A(\tau)$',r'$P_B(\tau)$',r'$P_{\mathrm{out}}(\tau)$'][i])
        hs=[Line2D([],[],color=GREY,ls='--'),Line2D([],[],color=GREY,ls='-.'),Line2D([],[],color=['#D55E00','#E69F00',BLUE][i],ls='-'),Line2D([],[],color=GREY,ls=':')]
        ax.legend(hs,[r'$\tau=0.2$ ps',r'$\tau=0.5$ ps',r'$\tau=1$ ps',r'$\tau=2$ ps'],loc='lower left',bbox_to_anchor=(0,1.025),frameon=False,ncol=2,handlelength=1.5,columnspacing=1,borderaxespad=0)
    save(fig,'FigS5_single_oxygen_endpoints',['reference/endpoint_time_original.pdf'],'schematic and reused exact vector curves')

def raw_memory():
    fig,aa=grid();doc=fitz.open(Path(__file__).resolve().parent/'reference/raw_memory_original.pdf');page=doc[0]
    boxes=[(86.1045,37.6695,236.0865,131.4547),(281.0811,37.6695,431.0631,131.4547),(86.1045,163.3417,236.0865,257.1269),(281.0811,163.3417,431.0631,257.1269)]
    old=[(.280267,.073417,.397163),(.246811,.283237,.535941),(.171176,.452530,.557965),(.119423,.611141,.538982),(.288921,.758394,.428426),(.688944,.865448,.182725)]
    from matplotlib.colors import to_rgb
    def recolour(c):
        distances=[sum((a-b)**2 for a,b in zip(c,z)) for z in old];j=int(np.argmin(distances))
        return to_rgb(COLS[j]) if distances[j]<1e-7 else c
    for i,(ax,b) in enumerate(zip(aa,boxes)):
        xx,yy=reuse_vectors(ax,page,b,recolour=recolour)
        # Exclude short minor log ticks (the PDF has two major x ticks).
        if i==1:
            xx=[x for x in xx if abs(x-287.898)<.1 or abs(x-380.2)<1]
            # The exact log-decade x positions are the longest bottom ticks.
            xx=[];yy=[]
            for drawing in page.get_drawings():
                if not drawing['color'] or max(drawing['color'])>.1 or len(drawing['items'])!=1:continue
                it=drawing['items'][0]
                if it[0]!='l':continue
                p,q=it[1:]
                if b[0]-.03<=p.x<=b[2]+.03 and abs(p.y-b[3])<.03 and abs(p.x-q.x)<.01 and 2.5<abs(p.y-q.y)<4:xx.append(p.x)
                if abs(p.x-b[0])<.03 and b[1]-.03<=p.y<=b[3]+.03 and abs(p.y-q.y)<.01 and 2.5<abs(p.x-q.x)<4:yy.append(p.y)
            xx=sorted(set(xx));yy=sorted(set(yy))
        xlab=['0','5','10','15','20','25','30'] if i in [0,2] else ([r'$10^0$',r'$10^1$'] if i==1 else ['0','5','10','15'])
        ylab=[r'$10^0$',r'$10^{-1}$'] if i==1 else ([f'{v:g}' for v in [.75,.5,.25,0,-.25,-.5,-.75]] if i in [0,2] else ['0.06','0.05','0.04','0.03','0.02','0.01'])
        ticks(ax,b,xx,yy,xlab,ylab)
        ax.set_xlabel('KOH concentration (M)' if i==3 else ('Cutoff, K' if i==2 else 'Transfer separation, k'))
        ax.set_ylabel([r'$C_k/C_0$',r'$|C_k/C_0|$',r'$F_K$',r'$f_{\mathrm{eff}}$'][i])
        if i<3:
            hs=[Line2D([],[],color=c,lw=1.1) for c in COLS]
            ax.legend(hs,[f'{c:g} M' for c in CONCS],loc='lower left',bbox_to_anchor=(0,1.025),frameon=False,ncol=3,handlelength=1.2,columnspacing=.8,borderaxespad=0)
        else:
            hs=[Line2D([],[],color=GREY,marker='s',mfc='white'),Line2D([],[],color='#CC79A7',marker='o',mfc='white')]
            ax.legend(hs,[r'Adjacent-cutoff mean, $K=30$','Time-domain factor'],loc='lower left',bbox_to_anchor=(0,1.025),frameon=False,ncol=1,handlelength=1.2,borderaxespad=0)
    save(fig,'FigS6_raw_transfer_correlations',['reference/raw_memory_original.pdf'],'reused exact vector curves; updated typography and palette')

def channels():
    fig,aa=grid(1);k=read('channels_KOH.csv').sort_values('c_M');a=read('channels_AEM.csv')
    for j,(base,ax) in enumerate(zip(select(),aa)):
        for field,c,m,label in [('within_pair',GREY,'^','Internal exchange'),('onward',BLUE,'o','Onward'),('branch_back',AMBER,'s','Branch-back'),('exact_return',PURPLE,'D','Exact return')]:
            if j==0:y=k['Dcross_'+field+'_mean'];e=k['Dcross_'+field+'_sem']
            else:
                z=a[(a.K==30)&(a.temperature_K==350)&(a.pathway==field)].set_index('lambda').loc[LAM];y=z.Dcross_mean;e=z.Dcross_sem
            eb(ax,base.w,y,e,c,m,label)
        water(ax);zero(ax);ax.set(ylim=(-.085,.078),yticks=[-.08,-.04,0,.04],ylabel=r'Cross contribution ($\mathrm{\AA^2\,ps^{-1}}$)');legend(ax)
    save(fig,'FigS7_covariance_channels',['channels_KOH.csv','channels_AEM.csv','conditions.csv'])

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    construction();returns();cross_convergence();fitting();single_identity();raw_memory();channels()
    (ROOT/'checks/figure_layout.json').write_text(json.dumps(AUDIT,indent=2)+'\n')
    (ROOT/'checks/vector_reuse.json').write_text(json.dumps(VECTOR_AUDIT,indent=2)+'\n')
    print('Built seven figures with 1.4:1 data panels and external legends.')
