"""Standalone descriptive figure; two timing replicas share data and seed."""
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
p=argparse.ArgumentParser();p.add_argument('analysis',type=Path);a=p.parse_args();r=json.loads(a.analysis.read_text())
names=['frozen','lora','full','body','output','hybrid'];labels=['Frozen','LoRA','Full','Body','Output','Hybrid'];x=np.arange(len(names))
fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
axes[0].bar(x,[r['replicas'][0][n]['tokens_per_call'] for n in names],color=['#999999','#4682b4','#db8934','#339966','#a184b8','#9d6c51'])
axes[0].set(ylabel='Useful tokens / verification call',title='Quality proxy (identical across repeats)',xticks=x,xticklabels=labels,ylim=(0,5))
for rep in [0,1]:axes[1].bar(x+(rep-.5)*.35,[r['replicas'][rep][n]['tokens_per_second'] for n in names],width=.35,label=f'Order {rep+1}')
axes[1].set(ylabel='Useful tokens / charged second',title='All intrinsic online costs included',xticks=x,xticklabels=labels)
axes[1].legend(frameon=False);fig.suptitle('EAGLE3 component development screen: same 64 prompts and seed')
for ax in axes:ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
fig.savefig(a.analysis.with_name('component_comparison.png'),dpi=180)
