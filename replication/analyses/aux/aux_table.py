"""Generate the auxiliary matching table from the paired dated forecast tests."""
import argparse
from pathlib import Path
import pandas as pd


def render(directory, destination):
    all_results = pd.read_csv(directory/'aux_comparisons.csv')
    comp = all_results.query("focal=='aux1' and comparator=='direct_sparse'").set_index(['period','asset','horizon'])
    lines = [r'\begin{table}[tbp]\centering\small',
             r'\caption{Auxiliary matching at unit weight versus direct training alone. Gains are percentage reductions in RMSE relative to direct training. Historical intervals are paired pointwise 95\% circular block-bootstrap intervals. The $p$-values use 99,999 draws and Holm correction across nine cells separately for each panel. HAC reports a two-sided normal approximation with Bartlett weights to lag $\max(20,q)-1$, centered within test segments, also adjusted within its nine-cell family.}',
             r'\label{tab:auxiliary}\begin{tabular}{llrrrrrr}\toprule',
             r'& & \multicolumn{4}{c}{Seven historical test years} & \multicolumn{2}{c}{Later period} \\',
             r'\cmidrule(lr){3-6}\cmidrule(lr){7-8}',
             r'Market & $q$ & Gain & 95\% interval & $p_{\rm block}$ & $p_{\rm HAC}$ & Gain & $p_{\rm block}$ \\ \midrule']
    for asset in ['copper','wti','gold']:
        for h in [1,5,22]:
            row=comp.loc['history',asset,h]
            later=comp.loc['later',asset,h]
            label=({'copper':'Copper','wti':'WTI','gold':'Gold'}[asset] if h==1 else '')
            lines.append(f'{label} & {h} & {row.rmse_gain_pct:+.3f} & [{row.gain_ci_lower:+.3f}, {row.gain_ci_upper:+.3f}] & {row.p_holm:.4f} & {row.p_hac_holm:.4f} & {later.rmse_gain_pct:+.3f} & {later.p_holm:.4f} '+r'\\')
    lines.append(r'\bottomrule\end{tabular}\end{table}')
    destination.write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    render(a.results, a.out)
