"""Evaluate the conditional gold, five-session resampling tails without Monte Carlo.

Each admissible circular start has probability 1/n. At length 40 the distribution
can be counted exactly. At other lengths convolve a finely discretized empirical
block-sum distribution and bound its location deterministically by rounding down.
FFT arithmetic uses double precision; bounds allow an additional absolute 1e-10
for numerical error. Halving the grid is a separate numerical stability check.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import fftconvolve
from scipy import fft
from inference_audit import compact_losses, recurrent_losses


def block_sums(d, length):
    prefix=np.r_[0., np.tile(d, 2).cumsum()]
    starts=np.arange(len(d))
    return prefix[starts+length]-prefix[starts]


def bounds(a,b,full,tail,thresholds,step):
    laws=[a]*full+([b] if tail else [])
    dist=np.array([1.])
    offset=0.
    for law in laws:
        offset += law.min()
        bins=np.floor((law-law.min())/step).astype(int)
        mass=np.bincount(bins,minlength=1).astype(float)/len(law)
        dist=fftconvolve(dist,mass)
    dist=np.maximum(dist,0)
    dist/=dist.sum()
    grid=np.arange(len(dist))*step+offset
    max_round=len(laws)*step
    lo,hi=thresholds
    lower=dist[(grid+max_round<=lo) | (grid>=hi)].sum()
    upper=dist[(grid<=lo) | (grid+max_round>=hi)].sum()
    return max(0,lower-1e-10),min(1,upper+1e-10)


def stratified_bound(segments, length, step):
    laws=[]
    offset=0.
    n_blocks=0
    for values in segments:
        full, rest=divmod(len(values), length)
        for size,count in ((length,full),(rest,1)):
            if size==0 or count==0:
                continue
            law=block_sums(values,size)
            offset += count*law.min()
            n_blocks += count
            bins=np.floor((law-law.min())/step).astype(int)
            prob=np.bincount(bins).astype(float)/len(law)
            laws.append((count,prob))
    support=1+sum(count*(len(prob)-1) for count,prob in laws)
    fft_length=fft.next_fast_len(support)
    product=np.ones(fft_length//2+1,dtype=complex)
    for count,prob in laws:
        product *= fft.rfft(prob,n=fft_length)**count
    dist=np.maximum(fft.irfft(product,n=fft_length)[:support],0)
    dist/=dist.sum()
    grid=np.arange(support)*step+offset
    total=sum(values.sum() for values in segments)
    lo,hi=total-abs(total),total+abs(total)
    lower=dist[(grid+n_blocks*step<=lo) | (grid>=hi)].sum()
    upper=dist[(grid<=lo) | (grid+n_blocks*step>=hi)].sum()
    return max(0,lower-1e-10),min(1,upper+1e-10)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    data=compact_losses(args.root/'output_2026/predictions.csv',True)
    rows=data.query("asset=='gold' and horizon==5").pivot(index='date',columns='model',values='sq')
    d=(rows.direct_sparse-rows.slff).to_numpy()
    total=d.sum(); thresholds=(total-abs(total),total+abs(total))
    records=[]
    for block in (10,20,40):
        full,tail=divmod(len(d),block)
        a=block_sums(d,block); b=block_sums(d,tail)
        for step in (4.,2.):
            lower,upper=bounds(a,b,full,tail,thresholds,step)
            records.append(dict(block=block,method="convolution",grid_step=step,
                                conditional_p_lower=lower,conditional_p_upper=upper))
        if full==3 and tail:
            first=(a[:,None]+a).ravel()
            second=np.sort((a[:,None]+b).ravel())
            lower_count=np.searchsorted(second,thresholds[0]-first,side='right').sum()
            upper_count=(len(second)-np.searchsorted(second,thresholds[1]-first)).sum()
            probability=(lower_count+upper_count)/(len(first)*len(second))
            records.append(dict(block=block,method="all_start_tuples",grid_step=0.,
                                conditional_p_lower=probability,conditional_p_upper=probability,
                                possible_tuples=len(first)*len(second),
                                lower_extremes=lower_count,upper_extremes=upper_count))
    for row in records:
        row["panel"]="later"
    recurrent=recurrent_losses(args.root/'results/lstm_panel/predictions.csv.gz')
    rec=recurrent.query("asset=='gold' and horizon==5").pivot(
        index=['fold','date'],columns='model',values='sq')
    folds=[(rows.direct-rows.teacher10).to_numpy() for _,rows in rec.groupby(level='fold')]
    for step in (2.,1.,0.5):
        lower,upper=stratified_bound(folds,20,step)
        records.append(dict(panel="recurrent",block=20,method="stratified_convolution",
                            grid_step=step,conditional_p_lower=lower,conditional_p_upper=upper))
    pd.DataFrame(records).to_csv(args.out/'gold_conditional_distribution.csv',index=False)


if __name__=='__main__':
    main()
