#!/usr/bin/env python3
"""Endpoint intervals (Table S2).

KOH: Welch-t interval on the log ratio from unrounded block means and standard errors.
AEM: joint block bootstrap. The matched-window check is bootstrapped separately,
because its KOH time-origin convention differs from the primary fit.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.stats import t

P = Path(__file__).resolve().parents[1]
OUT = P / 'source_data/endpoint_intervals'
OUT.mkdir(exist_ok=True)
SEED = 20261029
REPS = 100000
SUMMARY = P / 'plots/supplementary/data/conditions.csv'
METRICS = ['D_total', 'D_structural', 'raw_rate', 'f_eff', 'pair_rate']
LABELS = [r'$D_{\rm tot}$ decrease (fold)', r'$D_{\rm str}$ decrease (fold)',
          r'$\Gamma_{\rm raw}$ decrease (\%)', r'$f_{\rm eff}$ decrease (\%)',
          r'$\Gamma_{\rm pair}$ decrease (fold)']
KEYS = dict(zip(METRICS, ['D_total_A2_ps', 'D_structural_A2_ps',
                        'raw_hop_rate_per_defect_ps', 'f_eff_raw',
                        'pair_rate_per_defect_ps']))
hashes = {}

def read(path):
    hashes[str(path.relative_to(P))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return pd.read_csv(path)

def transform(x, key):
    return 100 * (1 - 1 / x) if key in ['raw_rate', 'f_eff'] else x

def log_interval(rich, poor, key):
    a, b = rich[key+'_mean'], poor[key+'_mean']
    va, vb = (rich[key+'_sem']/a)**2, (poor[key+'_sem']/b)**2
    df = (va+vb)**2 / (va**2/(rich.n_blocks-1) + vb**2/(poor.n_blocks-1))
    width = t.ppf(.975, df) * np.sqrt(va+vb)
    ratio = a/b
    low, high = ratio*np.exp(-width), ratio*np.exp(width)
    return transform(ratio, key), transform(low, key), transform(high, key), df

def bootstrap(a, b, keys, rng):
    # Reuse each condition's index matrix for every quantity: joint block data
    # stay together, and distinct conditions are sampled independently.
    av, bv = a[keys].to_numpy(), b[keys].to_numpy()
    ia = rng.integers(len(a), size=(REPS, len(a)))
    ib = rng.integers(len(b), size=(REPS, len(b)))
    ratio = av[ia].mean(axis=1) / bv[ib].mean(axis=1)
    return av.mean(axis=0)/bv.mean(axis=0), np.quantile(ratio,[.025,.975],axis=0)

conditions = read(SUMMARY)
rows = []
rng = np.random.default_rng(SEED)
kr = conditions[(conditions.family=='KOH') & (conditions.condition_id=='1koh')].iloc[0]
kp = conditions[(conditions.family=='KOH') & (conditions.condition_id=='25koh')].iloc[0]
for key in METRICS:
    value, lo, hi, df = log_interval(kr, kp, key)
    rows.append(dict(analysis='primary', environment='KOH', metric=key,
                     estimate=value, ci025=lo, ci975=hi, n_rich=int(kr.n_blocks),
                     n_poor=int(kp.n_blocks), method='log_delta_Welch_t', df=df))

at = read(P/'source_data/pair_residences/aem/AEM_transport_blocks.csv')
ap = read(P/'source_data/pair_residences/aem/AEM_pair_factorization_blocks.csv')
aem = at.merge(ap, on=['condition_id','temperature_K','lambda','block'], validate='one_to_one')
ar = aem[(aem.temperature_K==350)&(aem['lambda']==50)]
ab = aem[(aem.temperature_K==350)&(aem['lambda']==5)]
ratio, ci = bootstrap(ar, ab, list(KEYS.values()), rng)
for j,key in enumerate(METRICS):
    # Require agreement with the actual unrounded primary quantities.
    for lam, block in [(50,ar),(5,ab)]:
        ref=conditions[(conditions.family=='AEM')&(conditions.temperature_K==350)&(conditions['lambda']==lam)].iloc[0]
        assert np.isclose(block[KEYS[key]].mean(), ref[key+'_mean'], rtol=1e-10, atol=1e-12), (lam,key)
    rows.append(dict(analysis='primary', environment='AEM', metric=key,
                     estimate=transform(ratio[j],key), ci025=transform(ci[0,j],key),
                     ci975=transform(ci[1,j],key), n_rich=len(ar), n_poor=len(ab),
                     method='joint_block_percentile_bootstrap', df=np.nan))

for env,rich,poor in [('KOH','1koh','25koh'),('AEM','AEM_T350K_lambda50','AEM_T350K_lambda5')]:
    fits=[]
    for name in [rich,poor]:
        d=read(P/'source_data/mechanism/block_tables'/name/'transport_factors.csv')
        d=d[(d.fit_min_ps==10)&(d.fit_max_ps==100)].copy()
        assert not d.block.duplicated().any()
        fits.append(d)
    keys=['D_total_A2_ps','D_str_A2_ps','f_matched']
    ratio,ci=bootstrap(*fits,keys,rng)
    for j,key in enumerate(['D_total','D_structural','f_eff']):
        rows.append(dict(analysis='matched_window_check',environment=env,metric=key,
                         estimate=transform(ratio[j],key),ci025=transform(ci[0,j],key),
                         ci975=transform(ci[1,j],key),n_rich=len(fits[0]),n_poor=len(fits[1]),
                         method='joint_block_percentile_bootstrap',df=np.nan))

R=pd.DataFrame(rows)
assert (R.ci025<R.estimate).all() and (R.ci975>R.estimate).all()
R.to_csv(OUT/'headline_endpoint_intervals.csv',index=False)
meta=dict(seed=SEED,bootstrap_resamples=REPS,confidence=.95,input_sha256=hashes,
          primary_KOH='Approximate log-delta Welch-t interval from archived unrounded means, SEMs and block counts; original block vectors unavailable in supplied archive.',
          primary_AEM='Percentile interval from joint resampling of available complete 1 ns primary blocks.',
          matched_check='Separate percentile bootstrap of matched-window fits; primary estimates unchanged.',
          scope='Within-trajectory block uncertainty, conditional on the sampling and block-independence approximation; not morphology, force-field, nuclear-quantum or asymptotic uncertainty.')
(OUT/'uncertainty_provenance.json').write_text(json.dumps(meta,indent=2)+'\n')

def cell(env,key,analysis):
    z=R[(R.environment==env)&(R.metric==key)&(R.analysis==analysis)].iloc[0]
    fmt='.1f' if key in ['raw_rate','f_eff'] else '.2f'
    return f"{z.estimate:{fmt}} [{z.ci025:{fmt}}, {z.ci975:{fmt}}]"

tex=[r'\begin{table}[H]\centering\small',
     r'\caption{\textbf{Uncertainty in water-rich to water-poor endpoint comparisons.} Endpoints are 0.56 and 17.89~M KOH and $\lambda=50$ and 5 in AEM. Entries are estimates [95\% intervals]. Fold decreases are ratios of rich to poor condition means; percentage decreases are $100(1-\overline z_{\rm poor}/\overline z_{\rm rich})$. All fits use 10--100~ps. Panel a retains the primary estimators in Tables~\ref{tab:allcoefficients} and \ref{tab:allfactors}. Panel b uses the separate matched-window check in Note~2; its factor is $f_{\rm match}$, rather than the exposure-based $f_{\rm eff}$.}\label{tab:headline_intervals}',
     r'\textbf{a. Primary comparisons}\par\smallskip',
     r'\begin{tabular}{lrr}\toprule',r'Quantity & KOH & AEM\\\midrule']
for key,label in zip(METRICS,LABELS):
    tex.append(label+' & '+cell('KOH',key,'primary')+' & '+cell('AEM',key,'primary')+r'\\')
tex.extend([r'\bottomrule\end{tabular}',r'\par\medskip\textbf{b. Matched-window check}\par\smallskip',
            r'\begin{tabular}{lrr}\toprule',r'Quantity & KOH & AEM\\\midrule'])
for key,label in zip(['D_total','D_structural','f_eff'],[LABELS[0],LABELS[1],r'$f_{\rm match}$ decrease (\%)']):
    tex.append(label+' & '+cell('KOH',key,'matched_window_check')+' & '+cell('AEM',key,'matched_window_check')+r'\\')
tex.extend([r'\bottomrule\end{tabular}',
            r'\par\medskip\begin{minipage}{0.96\textwidth}\footnotesize',
            r'Primary KOH intervals use the approximate log-delta Student-$t$ method with Welch degrees of freedom, based on the archived means, standard errors and ten blocks per endpoint. Primary AEM intervals use 100,000 joint block-bootstrap resamples, with five rich and 22 poor blocks. Panel b uses the same bootstrap method, with ten blocks per KOH endpoint and five and 22 AEM blocks. Quantities from a block are resampled together; endpoints are sampled independently. These intervals describe variation within the sampled trajectories under the block-independence approximation. They do not quantify variation between channel morphologies or systematic model errors. Note~5 gives the procedures.',
            r'\end{minipage}\end{table}'])
(P/'SI_headline_table.tex').write_text('\n'.join(tex)+'\n')
print(R.to_string(index=False))
