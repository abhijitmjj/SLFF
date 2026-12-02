"""Typeset the primary paired comparisons from the high-resolution inference outputs."""
import argparse
from pathlib import Path
import pandas as pd
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    for panel,period,file in [('historical','','forecast_historical.tex'),('later','later_2026','forecast_later.tex')]:
        audit=pd.read_csv(args.root/'studies/inference/inference_audit.csv')
        selected=audit[(audit.panel==panel)&(audit.window==20)].set_index(['asset','horizon'])
        metrics=pd.read_csv(args.root/'results'/period/'metrics.csv').set_index(['asset','horizon','model'])
        rr=[r'\begin{table}[tbp]\centering\small',r'\caption{'+('Seven historical test years' if panel=='historical' else 'Later 2026 test period')+r'. Pooled RMSE in native units. Gain is the percentage reduction in RMSE for substitution relative to direct supervision. The interval is pointwise; the adjusted $p$ uses the centered paired squared-loss test and Holm correction for nine comparisons.}',r'\label{tab:'+('forecast-historic' if panel=='historical' else 'forecast-later')+r'}\begin{tabular}{lrrrrrrr}\toprule',
            r'Market & $q$ & Persist. & Direct & Substitution & Gain (\%) & 95\% interval & Adj. $p$ \\ \midrule']
        for asset in ['copper','wti','gold']:
            for h in [1,5,22]:
                x=selected.loc[asset,h];prec=4 if asset=='copper' else 2
                name= ('WTI' if asset=='wti' else asset.capitalize()) if h==1 else ''
                row=[name,str(h),f'{metrics.loc[(asset,h,"persistence"),"rmse"]:.{prec}f}',f'{x.direct_rmse:.{prec}f}',f'{x.focal_rmse:.{prec}f}',f'{x.gain_pct:+.2f}',f'[{x.gain_ci_low:+.2f}, {x.gain_ci_high:+.2f}]',f'{x.p_boot_holm:.4f}']
                rr.append(' & '.join(row)+r' \\')
        rr.extend([r'\bottomrule\end{tabular}\end{table}',''])
        (args.out/file).write_text('\n'.join(rr))
if __name__=='__main__':main()
