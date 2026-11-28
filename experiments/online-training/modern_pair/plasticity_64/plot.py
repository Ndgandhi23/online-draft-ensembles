"""Standalone descriptive figures for the completed short-prefix development run."""
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p=argparse.ArgumentParser();p.add_argument('results',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
x=json.loads(a.results.read_text())
if not x.get('passed'):raise ValueError('passed complete run required')
fig,axes=plt.subplots(1,2,figsize=(12,4.4))
labels={'frozen':'Frozen','full_1e-5':'Full draft 1e-5','full_3e-5':'Full draft 3e-5','lora_1e-4':'LoRA 1e-4','lora_3e-4':'LoRA 3e-4'}
for arm in x['arms']:
 cost=arm['adaptive_setup_seconds']+arm['initial_deployment_seconds'];times=[cost];tokens=[0];total=0
 for row in arm['rows']:
  cost+=row['method_seconds'];total+=row['useful_tokens'];times.append(cost);tokens.append(total)
 line=axes[0].plot(times,tokens,label=labels[arm['name']],linewidth=1.8,linestyle='--' if arm['name'].startswith('lora') else '-')[0]
 windows=[arm['rows'][i:i+8] for i in range(0,64,8)]
 q=[sum(r['useful_tokens'] for r in rows)/sum(r['verification_calls'] for r in rows) for rows in windows]
 axes[1].plot(range(8,65,8),q,color=line.get_color(),linewidth=1.8,linestyle=line.get_linestyle(),marker='o',markersize=3)
axes[0].set(xlabel='Cumulative charged method time (seconds)',ylabel='Cumulative useful output tokens',title='All online update work included')
axes[0].legend(fontsize=8);axes[0].grid(alpha=.2)
axes[1].axvspan(16,48,color='gray',alpha=.12);axes[1].set(xlabel='Completed requests (eight-request windows)',ylabel='Useful tokens / verification call',title='Math → SQL → math; quality proxy')
axes[1].grid(alpha=.2)
fig.suptitle('Qwen3-1.7B / EAGLE3: one 64-request development screen',fontsize=12)
fig.text(.5,.015,'64-token response cap. Common load, disposable warmups and research validation excluded. Timing order is not counterbalanced.',ha='center',fontsize=8)
fig.tight_layout(rect=(0,.04,1,.94));fig.savefig(a.output,dpi=170)
