"""Render the verified GPU benchmark table; no simulations or new timings."""
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT/'outputs/hydro_tracking_batched_benchmark_iwr_n032_81events'
OUT = Path(__file__).resolve().parent
report = json.loads((OUT/'local_review.json').read_text())
assert report['local_readback_passed']
assert hashlib.sha256((RUN/'benchmark.json').read_bytes()).hexdigest() == report['benchmark_sha256']
data = json.loads((RUN/'benchmark.json').read_text())
rows = data['summary']
assert data['status'] == 'complete' and data['verification']['passed']
fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
labels = ['Diagnostics', 'Reference\ntracking', 'Batched\ntracking']
colors = ['#87929e', '#cc793e', '#0b8191']
metrics = [
    ('median_workflow_seconds', 1, 'Workflow execution time', 'Seconds'),
    ('median_output_payload_bytes', 1e6, 'Saved diagnostic output per run', 'MB (decimal)'),
    ('sampled_peak_gpu_process_mib', 1, 'Sampled worker GPU peak', 'MiB'),
    ('worker_peak_host_rss_bytes', 1e9, 'Worker peak host RSS', 'GB (decimal)'),
]
for ax, (key, divisor, title, unit) in zip(axes.flat, metrics):
    values = [row[key]/divisor for row in rows]
    bars = ax.bar(labels, values, color=colors, width=.6)
    if key == 'median_workflow_seconds':
        lo = [r['median_workflow_seconds']-r['min_workflow_seconds'] for r in rows]
        hi = [r['max_workflow_seconds']-r['median_workflow_seconds'] for r in rows]
        ax.errorbar(range(3), values, yerr=[lo, hi], fmt='none', ecolor='black', capsize=4)
    for index, (bar, value) in enumerate(zip(bars, values)):
        height = rows[index]['max_workflow_seconds'] if key == 'median_workflow_seconds' else value
        ax.text(bar.get_x()+bar.get_width()/2, height*1.025, f'{value:.2f}', ha='center', va='bottom')
    ax.set(title=title, ylabel=unit, ylim=(0, max(values)*1.25))
    ax.grid(axis='y', alpha=.2); ax.set_axisbelow(True)
fig.suptitle('Batched tracking: complete workflow cost | 32³ | 81 events through t=0.50', fontsize=14)
fig.text(.08, .035, 'NVIDIA TITAN Xp (compgpu1), JAX 0.6.2. Time: median and min–max of three runs after one excluded warmup.\n'
    'Setup/compilation excluded from execution time. Memory: whole-worker peaks including compilation and warmup.\n'
    'Sampled GPU peaks can miss brief allocations. Output includes saved catalogs, slices and tracking audit products.', fontsize=9)
fig.tight_layout(rect=(0, .13, 1, .95))
fig.savefig(OUT/'tracking_cost_comparison.png', dpi=160)
plt.close(fig)
