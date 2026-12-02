"""Build the market and information-timing figures from the frozen observation panel."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as md
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

INK, TEAL, ORANGE, MUTED = "#263541", "#00796b", "#a64316", "#5a6970"
HIST, LATER = "#d7eaf1", "#f7dfc4"

def style():
    plt.rcParams.update({"font.size":9,"font.family":"DejaVu Sans","pdf.fonttype":42,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.edgecolor":"#a8b3b7","axes.labelcolor":INK,
                         "xtick.color":INK,"ytick.color":INK,"text.color":INK,"legend.frameon":False,
                         "axes.titlelocation":"left","axes.titleweight":"bold"})

def market_figure(root, out, prices):
    past=pd.read_csv(root/'output/predictions.csv',usecols=['asset','fold','date'],parse_dates=['date']).drop_duplicates()
    later=pd.read_csv(root/'output_2026/predictions.csv',usecols=['asset','date'],parse_dates=['date']).drop_duplicates()
    fig,axes=plt.subplots(3,1,sharex=True,figsize=(7.15,4.3),layout='constrained')
    for ax,asset,title in zip(axes,['copper','wti','gold'],['Copper  ·  USD/lb','WTI crude  ·  USD/barrel','Gold  ·  USD/troy ounce']):
        s=prices[asset].dropna()
        for _, dates in past.loc[past.asset==asset].groupby('fold'):
            ax.axvspan(dates.date.min(),dates.date.max(),color=HIST,zorder=0,alpha=.85,lw=0)
        dates=later.loc[later.asset==asset,'date']
        ax.axvspan(dates.min(),dates.max(),color=LATER,zorder=0,alpha=.97,lw=0)
        ax.plot(s.index,s,linewidth=.63,color=INK)
        ax.set_title(title,fontsize=9,pad=1);ax.yaxis.set_major_locator(MaxNLocator(4));ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
        ax.grid(axis='y',color='#aebbc0',lw=.4,alpha=.45)
        ax.tick_params(length=2,pad=2,labelsize=8)
        if asset=='wti':
            low=s.idxmin()
            ax.scatter(low,s.loc[low],s=13,color=ORANGE,zorder=3)
            ax.annotate('April 2020',xy=(low,s.loc[low]),xytext=(-50,8),textcoords='offset points',
                        color=ORANGE,fontsize=7.7,arrowprops=dict(arrowstyle='-',lw=.6,color=ORANGE))
    axes[-1].xaxis.set_major_locator(md.YearLocator(2));axes[-1].xaxis.set_major_formatter(md.DateFormatter('%Y'))
    axes[-1].set_xlim(prices.index.min(),prices.index.max()+pd.Timedelta(days=60))
    axes[0].legend(handles=[Patch(facecolor=HIST,label='Historical forecast origins'),Patch(facecolor=LATER,label='2026 forecast origins')],ncol=2,
                   fontsize=8,loc='lower left',bbox_to_anchor=(.32,1.0),borderaxespad=0)
    fig.savefig(out/'market_history.pdf',bbox_inches='tight',pad_inches=.03);plt.close(fig)

def timeline(root,out,prices):
    s=prices['copper'].dropna(); t=pd.Timestamp('2026-02-17'); i=s.index.get_loc(t)
    window=s.iloc[i-59:i+23]; xx=np.arange(-59,23); vals=window.values
    future=np.array([1,5,22]); inds=i+future
    source=pd.read_csv(root/'data/aux_asof_origins.csv',index_col='date',parse_dates=['date'])
    ledger=source.loc[:t-pd.Timedelta(days=1)].iloc[-1]
    fig=plt.figure(figsize=(7.08,3.08),layout='constrained');gs=fig.add_gridspec(1,2,width_ratios=[1.8,1])
    ax=fig.add_subplot(gs[0,0]);text=fig.add_subplot(gs[0,1]);text.set_axis_off()
    ax.axvspan(-59,0,color=HIST,ec='none',alpha=.7);ax.axvspan(0,22,color=LATER,ec='none',alpha=.65)
    ax.plot(xx[:60],vals[:60],color=TEAL,lw=1.6);ax.plot(xx[59:],vals[59:],color=ORANGE,lw=1.1)
    ax.axvline(0,color=INK,ls=':',lw=.9);ax.scatter([0],[s.iloc[i]],s=24,marker='o',color=TEAL,zorder=4)
    ax.scatter(future,s.iloc[inds],marker='D',s=21,color=ORANGE,zorder=4)
    ax.set_title('Copper close, USD per pound',fontsize=10);ax.set_xlabel('Observed market sessions relative to forecast origin',fontsize=8.5)
    ax.set_xticks([-59,-40,-20,0,5,22]);ax.tick_params(labelsize=8);ax.grid(axis='y',lw=.4,alpha=.4)
    ax.text(.03,.97,'Available history',transform=ax.transAxes,va='top',fontsize=8,color=TEAL)
    text.text(.01,.97,'At the 17 February 2026 close',va='top',fontsize=9.5,weight='bold',color=INK)
    for y,label,value in [(.80,'Treasury source observation',pd.Timestamp(ledger.DGS2).strftime('%d %b')),
                           (.68,'Exchange-rate observation',pd.Timestamp(ledger.DEXUSEU).strftime('%d %b')),
                           (.56,'Origin price',f'${s.iloc[i]:.4f}'),
                           (.35,'1-session realization',s.index[inds[0]].strftime('%d %b')),
                           (.23,'5-session realization',s.index[inds[1]].strftime('%d %b')),
                           (.11,'22-session realization',s.index[inds[2]].strftime('%d %b'))]:
        text.text(.01,y,label,fontsize=8,va='center');text.text(.995,y,value,fontsize=8,ha='right',va='center',weight='bold',color=INK)
    text.plot([.01,.995],[.457,.457],color='#b1bfc5',lw=.6,transform=text.transAxes)
    text.set_xlim(0,1);text.set_ylim(0,1)
    fig.savefig(out/'origin_example.pdf',bbox_inches='tight',pad_inches=.035);plt.close(fig)

def main():
    pa=argparse.ArgumentParser(description=__doc__);pa.add_argument('--root',type=Path,required=True);pa.add_argument('--out',type=Path,required=True)
    args=pa.parse_args();args.out.mkdir(parents=True,exist_ok=True);style()
    prices=pd.read_csv(args.root/'data/prices_to_2026_10.csv',parse_dates=['date']).set_index('date').sort_index()
    market_figure(args.root,args.out,prices);timeline(args.root,args.out,prices)
if __name__=='__main__':main()
