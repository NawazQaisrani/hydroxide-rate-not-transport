#!/usr/bin/env python3
"""Rebuild every quantitative figure and the derived tables of the article, and compare them
with the published figures in figures/published/ (printed numbering).

Usage (from the repository root, in an environment with requirements.txt):
    python reproduce/make_figures.py --out <new folder>
Options:
    --skip-records   do not run the checks that need the Zenodo record bundle, even if present

What it does
  1. Recomputes the mechanism summaries, pair activity and endpoint intervals from the archived
     per-block results and checks them byte for byte against the stored tables.
  2. Checks the KOH Stage-1 tables against the vector paths of the published panels.
  3. If the record bundle is unpacked in reproduce/records/ (see data/README.md):
     checks the KOH transfer events against the Stage-1 correlations, the AEM pair catalogues
     against the per-block factorization tables, and recomputes the Fig. S10 counts.
  4. Runs the plotting scripts and compares each figure with the published PDF at 144 dpi (RGB).
Exact pixel agreement needs the tested library versions in requirements.txt.
"""
from pathlib import Path
import argparse, csv, hashlib, json, os, shutil, subprocess, sys, tarfile, tempfile
import fitz

R = Path(__file__).resolve().parent          # reproduce/
REPO = R.parent
P = R / 'workflow'
PUB = REPO / 'figures' / 'published'

# printed number, file written by the plotting code (working name), published file (printed name)
FIGURES = [
    ('1ab', 'main/Fig1_systems.pdf', 'main/Fig1ab_systems.pdf'),
    ('1c', 'main/Fig2_pair_representation.pdf', 'main/Fig1c_pair_representation.pdf'),
    ('2', 'main/Fig3_diffusion_budget.pdf', 'main/Fig2_diffusion_budget.pdf'),
    ('3', 'main/Fig4_intra_inter_cancellation.pdf', 'main/Fig3_intra_inter_cancellation.pdf'),
    ('4', 'main/Fig5_signed_memory_and_pathways.pdf', 'main/Fig4_signed_memory_and_pathways.pdf'),
    ('5', 'main/Fig6_water_connections_and_return.pdf', 'main/Fig5_water_connections_and_return.pdf'),
    ('S1', 'supplementary/FigS1_construction_controls.pdf', 'supplementary/FigS1_construction_controls.pdf'),
    ('S2', 'supplementary/FigS5_single_oxygen_endpoints.pdf', 'supplementary/FigS2_single_oxygen_endpoints.pdf'),
    ('S3', 'supplementary/FigS6_raw_transfer_correlations.pdf', 'supplementary/FigS3_raw_transfer_correlations.pdf'),
    ('S4', 'supplementary/FigS2_return_controls.pdf', 'supplementary/FigS4_return_controls.pdf'),
    ('S5', 'supplementary/FigS8_mechanism_controls.pdf', 'supplementary/FigS5_mechanism_controls.pdf'),
    ('S6', 'main/Fig7_structural_vehicular_coupling.pdf', 'supplementary/FigS6_structural_vehicular_coupling.pdf'),
    ('S7', 'supplementary/FigS3_cross_convergence.pdf', 'supplementary/FigS7_cross_convergence.pdf'),
    ('S8', 'supplementary/FigS7_covariance_channels.pdf', 'supplementary/FigS8_covariance_channels.pdf'),
    ('S9', 'supplementary/FigS4_fit_window_checks.pdf', 'supplementary/FigS9_fit_window_checks.pdf'),
]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def render(path):
    with fitz.open(path) as d:
        assert len(d) == 1
        pix = d[0].get_pixmap(dpi=144, colorspace=fitz.csRGB, alpha=False)
        return (pix.width, pix.height, hashlib.sha256(pix.samples).hexdigest())


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--out', type=Path, required=True, help='a new output directory')
    ap.add_argument('--skip-records', action='store_true', help='skip checks that need the Zenodo record bundle')
    o = ap.parse_args()
    out = o.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    rec = R / 'records'
    have_records = (rec / 'KOH/complete_block_events').is_dir() and (rec / 'AEM_pair_catalogues').is_dir() \
        and (rec / 'AEM/transfer_events').is_dir() and not o.skip_records
    env = dict(os.environ, MPLBACKEND='Agg', PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='1')

    def run(script, *args, base):
        print('Running', script, flush=True)
        subprocess.run([sys.executable, '-B', str(script), *map(str, args)], env=env, cwd=base, check=True)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp); w = tmp / 'workflow'; env['MPLCONFIGDIR'] = str(tmp / 'mpl')
        shutil.copytree(P, w, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        for sub in ('main', 'supplementary', 'toc'):
            (w / 'figures' / sub).mkdir(parents=True, exist_ok=True)
        for f in (R / 'artwork').glob('Fig[12]_*'):
            shutil.copy2(f, w / 'figures/main')
        (w / 'logs').mkdir(exist_ok=True)

        # 1. tables recomputed from the archived per-block results
        m = Path('source_data/mechanism')
        with tarfile.open(P / m / 'per_block_results.tar.gz') as z:
            z.extractall(tmp / 'aggregate', filter='data',
                         members=[i for i in z.getmembers() if i.isfile() and i.name.startswith('full_20261027/')])
        run('tables/condition_tables.py', '--input', tmp / 'aggregate/full_20261027', '--output', tmp / 'summary', base=w)
        checks = {}
        for name in ('condition_measures.csv', 'endpoint_bootstrap.csv', 'fit_windows.csv', 'block_checks.csv', 'source_file_hashes.csv'):
            checks[name] = digest(tmp / 'summary/data' / name) == digest(P / m / name)
        shutil.copytree(tmp / 'summary/data', out / 'analysis')
        run('tables/pair_activity.py', base=w)
        q = Path('source_data/pair_residences/derived/pair_activity.csv')
        checks[q.name] = digest(w / q) == digest(P / 'plots' / q)
        shutil.copy2(w / q, out / 'analysis')
        run('tables/endpoint_intervals.py', base=w)
        q = Path('source_data/endpoint_intervals/headline_endpoint_intervals.csv')
        checks[q.name] = digest(w / q) == digest(P / q)
        shutil.copy2(w / q, out / 'analysis')

        # 2. S2/S3 numerical tables against the published vector paths
        run(R / 'check_S2_S3.py', out / 'S2_S3_check.csv', base=w)

        # 3. record-bundle checks and Fig. S10 counts
        if have_records:
            run(R / 'check_records_KOH.py', out / 'KOH_blocks.csv', base=w)
            run(R / 'check_records_AEM.py', out / 'AEM_blocks.csv', base=w)
            run(REPO / 'analysis/distinct_oxygens.py', '--koh-events', rec / 'KOH/complete_block_events',
                '--aem-events', rec / 'AEM/transfer_events', '--out', out / 'S10', base=w)
            for name in ('figS10_distinct_oxygens.csv', 'figS10_window_check.csv'):
                checks[name] = digest(out / 'S10' / name) == digest(REPO / 'data/source_data' / name)
        else:
            print('Record bundle not found in reproduce/records/: skipping event and catalogue checks '
                  'and the Fig. S10 recomputation (see data/README.md).', flush=True)
        (out / 'table_checks.json').write_text(json.dumps(checks, indent=2) + '\n')

        # 4. figures
        run('plots/final_layout.py', base=w)
        run('plots/supplementary/build_figures.py', base=w)
        run('plots/mechanism_figures.py', base=w)
        run(P / 'plots/figS10_distinct_oxygens.py', '--data', REPO / 'data', '--out', w / 'figures/supplementary', base=w)
        rows = []
        figs = FIGURES + [('S10', 'supplementary/FigS10_distinct_oxygens.pdf', 'supplementary/FigS10_distinct_oxygens.pdf')]
        for num, built_rel, pub_rel in figs:
            built = w / 'figures' / built_rel
            target = out / 'figures' / pub_rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(built, target)
            same = render(built) == render(PUB / pub_rel)
            kind = 'artwork' if num in ('1ab', '1c') else ('vector reuse, tables checked' if num in ('S2', 'S3') else 'rebuilt')
            rows.append([num, pub_rel, kind, same])
            print(f'Fig. {num:4s} {pub_rel:52s} {kind:30s} identical to published: {same}', flush=True)
        with (out / 'figure_checks.csv').open('w', newline='') as f:
            wr = csv.writer(f); wr.writerow(['printed_figure', 'published_file', 'operation', 'identical_144dpi_RGB']); wr.writerows(rows)
        ok = all(r[3] for r in rows) and all(checks.values())
        print(json.dumps(checks, indent=1))
        if not ok:
            sys.exit('Some checks differ: see figure_checks.csv and table_checks.json. Library versions and fonts can change pixels.')
        print(f'All {len(rows)} figures and {len(checks)} tables agree with the published versions.')


if __name__ == '__main__':
    main()
