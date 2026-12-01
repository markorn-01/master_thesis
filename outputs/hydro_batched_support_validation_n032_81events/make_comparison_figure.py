"""Render the saved uninstrumented host-replay timings, not GPU timings."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
report=json.loads((root/'verification.json').read_text())
assert report['passed'] and not report['gpu_workflow_speedup_measured']
keys=['reference','batched']; med=[report['host_median_seconds'][k] for k in keys]
lo=[m-min(report['host_tracker_seconds'][k]) for k,m in zip(keys,med)]
hi=[max(report['host_tracker_seconds'][k])-m for k,m in zip(keys,med)]
fig,ax=plt.subplots(figsize=(8,6))
bars=ax.bar(['Frozen reference','Batched support'],med,color=['#89939f','#0d8391'],width=.55)
ax.errorbar(range(2),med,yerr=[lo,hi],fmt='none',ecolor='black',capsize=5)
for i,(bar,key,value) in enumerate(zip(bars,keys,med)):
 ax.text(i,max(report['host_tracker_seconds'][key])+.4,f'{value:.2f} s',ha='center')
ax.set_ylim(0,max(max(v) for v in report['host_tracker_seconds'].values())*1.22)
ax.set_ylabel('Host tracker push/finish time (seconds)')
ax.set_title(f'81 saved catalogs | same complete tracking records\n{report["local_host_tracker_speedup"]:.2f}× local host speedup')
ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
fig.text(.08,.035,'Medians and min–max of three runs after warmup; alternating order on the local Mac.\nNo cProfile. Excludes catalog reads, hydro, device transfers and file output.\nThis does not measure a GPU workflow speedup.',fontsize=9)
fig.tight_layout(rect=(0,.13,1,1));fig.savefig(root/'host_tracker_comparison.png',dpi=160);plt.close(fig)
