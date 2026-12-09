"""Plot verified correspondence coverage and full live-geometry error distributions."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def errors(path):
    report=json.loads(path.read_text());values=[];missing=0
    for episode in report['episodes']:
        for update in episode.get('updates',[]):
            for point in update['points']:
                if point['error_mm'] is None:missing+=1
                else:values.append(point['error_mm'])
    return np.sort(values),missing


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(12.5,4.8),layout='constrained')
    x=np.arange(2);denominator=np.array([251,535]);counts=np.array([104,27])
    axes[0].bar(x-.16,[0,0],.3,color='#888888',label='Original matcher')
    axes[0].bar(x+.16,100*counts/denominator,.3,color='#167d9b',label='RoMa / DINOv2, aligned')
    for i,(count,total) in enumerate(zip(counts,denominator)):
        axes[0].text(i+.16,100*count/total+1.2,f'{count}/{total}',ha='center')
        axes[0].text(i-.16,1.2,f'0/{total}',ha='center',color='#555555')
    axes[0].set(xticks=x,xticklabels=['Initial 4 image pairs','9 held-out tube pairs'],ylim=(0,55),
                ylabel='Fixed queries reconstructed within 5 mm (%)',title='A. Same inputs and query pixels')
    axes[0].legend(loc='upper right',frameon=False,fontsize=9)
    wood,missing=errors(a.root/'r10-tracked-geometry-accuracy.json')
    tube,tube_missing=errors(a.root/'r12-tracked-geometry-accuracy.json')
    for values,color,label in [(wood,'#167d9b',f'Wood: all {len(wood)} scored point observations'),
                               (tube,'#c36b26',f'Tube: all {len(tube)} scored point observations')]:
        axes[1].step(np.r_[0,values],np.r_[0,100*np.arange(1,len(values)+1)/len(values)],where='post',color=color,label=label,lw=2)
    axes[1].axvline(5,color='#777777',ls='--',lw=1)
    axes[1].text(5.5,9,'5 mm',color='#555555')
    axes[1].set(xlim=(0,30),ylim=(0,103),xlabel='Actual runtime 3D point error (mm)',
                ylabel='Scored observations within error (%)',title='B. Continuous tracking in robot runs')
    axes[1].legend(loc='lower right',frameon=False,fontsize=9)
    fig.suptitle('Perception accuracy improved in some conditions; grasp-rate benefit remains unproven',fontsize=13)
    fig.supxlabel(f'Exact asset-mesh scoring after policy exit. Wood also has {missing} unscorable points; tube has {tube_missing}. '
                  'All approach, closure and lift measurements included.',fontsize=9)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(a.out,dpi=170)
    fig.savefig(a.out.with_suffix('.pdf'))


if __name__=='__main__':main()
