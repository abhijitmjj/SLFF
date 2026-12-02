"""Run one independent process per asset, then combine results without rounding."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prices',required=True,type=Path)
    parser.add_argument('--out',default=Path('output'),type=Path)
    parser.add_argument('--jobs',type=int,default=3)
    parser.add_argument('--asset-set',nargs='+',default=None)
    args, forwarded=parser.parse_known_args()
    script=Path(__file__).with_name('model_run.py')
    with args.prices.open() as f:
        fields=next(csv.reader(f))
    assets=args.asset_set or [field.strip().lower() for field in fields if field.lower()!='date']
    args.out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='slff-model-folds-') as stage:
        dirs=[Path(stage)/str(i) for i in range(len(assets))]
        def fit(item):
            asset,dest=item
            cmd=[sys.executable,str(script),'--prices',str(args.prices),'--out',str(dest),'--assets',asset,*forwarded]
            env=dict(os.environ,OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
            subprocess.run(cmd,check=True,env=env)
        with ThreadPoolExecutor(max_workers=args.jobs) as executor:
            list(executor.map(fit,zip(assets,dirs)))
        for name in ['predictions.csv','latents.csv','fits.csv']:
            with (args.out/name).open('w',newline='') as out:
                writer=None
                for dest in dirs:
                    with (dest/name).open(newline='') as f:
                        reader=csv.reader(f)
                        header=next(reader)
                        if writer is None:
                            writer=csv.writer(out)
                            writer.writerow(header)
                            canonical_header=header
                        elif header!=canonical_header:
                            raise ValueError(f'Inconsistent {name} schema')
                        writer.writerows(reader)
        configs={asset:json.loads((dest/'model_config.json').read_text()) for asset,dest in zip(assets,dirs)}
        for config in configs.values():
            config.pop('command',None)
            config.pop('out',None)
        (args.out/'model_config.json').write_text(json.dumps({'command':sys.argv,'assets':configs},indent=2))
    print('Dated forecasts and latent codes are complete:',args.out,flush=True)


if __name__=='__main__':main()
