"""Format Table S6 from the per-condition block means."""
from pathlib import Path
import pandas as pd

def build_table(P,D):
 ids=['1koh','2koh','4koh','10koh','18koh','25koh']+[f'AEM_T350K_lambda{x}' for x in [50,20,15,12,10,5]]
 names=[r'KOH 0.56 M',r'KOH 1.13 M',r'KOH 2.32 M',r'KOH 6.26 M',r'KOH 12.25 M',r'KOH 17.89 M']+[rf'AEM $\lambda={x}$' for x in [50,20,15,12,10,5]]
 def get(i,m):return D[(D.condition==i)&(D.metric==m)].iloc[0]
 def val(i,m,dec=3):
  r=get(i,m);return f'${r["mean"]:.{dec}f}\\pm{r["sem"]:.{dec}f}$'
 lines=[r'\begin{table}[H]\centering\footnotesize\setlength{\tabcolsep}{3.5pt}',
 r'\caption{\textbf{Return probabilities, reference weighting and local water coordination.} Entries are block means; uncertainties are one standard error across complete 1~ns blocks. Coverage is reported without an error bar, and $n_{\rm blk}$ is the block count. All six compositions in each environment are included. Definitions and sampling are given in Notes~2, 3 and 7.}\label{tab:mechanism}',
 r'\textbf{a. Observed return and the uniform-choice reference}\par\smallskip',r'\begin{tabular}{lrrrrr}\toprule',
 r'Condition & $n_{\rm blk}$ & $P_{\rm obs}$ & $P_{\rm ref}$ & $\Delta P$ & Coverage\\\midrule']
 for i,name in zip(ids,names):
  n=int(get(i,'P_exact_matched').n_blocks)
  lines.append(name+' & '+str(n)+' & '+' & '.join(val(i,m) for m in ['P_exact_matched','P_exact_null','observed_minus_reference'])+' & '+f'{get(i,"coverage")["mean"]:.4f}'+r'\\')
 lines.extend([r'\bottomrule\end{tabular}',
 r'\par\smallskip\begin{minipage}{\textwidth}\footnotesize $P_{\rm obs}$ is measured exact return, $P_{\rm ref}$ is uniform selection among eligible water donors with the observed exit side retained, and $\Delta P=P_{\rm obs}-P_{\rm ref}$ is calculated within each block. Coverage is the mean fraction of classified exits whose observed destination belongs to the eligible candidate set.\end{minipage}',
 r'\par\medskip\textbf{b. Reference weighting and return within a coordination class}\par\smallskip',
 r'\begin{tabular}{lrrrrr}\toprule',
 r'Condition & $f_{\rm match}$ & $\rho_{\rm ref}$ & $p_{0,A}$ & $P_{\mathrm{exact}\mid s}$ & $R_{1,s}$\\\midrule'])
 for i,name in zip(ids,names):
  lines.append(name+' & '+' & '.join(val(i,m,4 if m in ['f_matched','entry_fraction_no_alternative_A'] else 3) for m in ['f_matched','reference_selection_ratio','entry_fraction_no_alternative_A','B_three_water_accept_and_donate_P_exact','B_three_water_accept_and_donate_adjacent_ratio'])+r'\\')
 lines.extend([r'\bottomrule\end{tabular}',
 r'\par\smallskip\begin{minipage}{\textwidth}\footnotesize $f_{\rm match}$ uses the same physical-time windows for structural motion and its independent-transfer reference; $\rho_{\rm ref}=D_{0,\rm match}/D_{0,\rm raw}$. The fraction $p_{0,A}$ counts pair entries with no alternative water donor to $A$, excluding the current pair and $X$. Class $s$ contains entries where $B$ accepts three HBs from neutral water and donates at least one to neutral water. $P_{\mathrm{exact}\mid s}$ is return within this class; $R_{1,s}$ is the adjacent signed ratio in Eq.~\ref{eq:si_class_ratio}.\end{minipage}',r'\end{table}'])
 (P/'SI_mechanism_table.tex').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':
 P=Path(__file__).resolve().parents[1]
 build_table(P,pd.read_csv(P/'source_data/mechanism/condition_measures.csv'))
