"""Stage 8, series 2: ten reproducible RRT-Connect obstacle-avoidance trials."""
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
OUT.mkdir(exist_ok=True)
SEEDS = [42 + i for i in range(10)]
TIMEOUT_S = 180

records = []
for index, seed in enumerate(SEEDS, 1):
    run_dir = OUT / f'config_{index:02d}'
    run_dir.mkdir(exist_ok=True)
    env = os.environ.copy()
    env.update(EXPERIMENT_INDEX=str(index), EXPERIMENT_SEED=str(seed), EXPERIMENT_MAX_ITER='1200')
    t0 = time.perf_counter()
    try:
        completed = subprocess.run(
            [sys.executable, str(ROOT / 'worker.py')],
            cwd=str(ROOT), env=env, capture_output=True, text=True,
            timeout=TIMEOUT_S, check=False,
        )
        wall = time.perf_counter() - t0
        (run_dir / 'console.txt').write_text(completed.stdout + '\n--- STDERR ---\n' + completed.stderr, encoding='utf-8')
        summary_file = run_dir / 'summary.json'
        data = json.loads(summary_file.read_text(encoding='utf-8')) if summary_file.exists() else {}
        success = bool(data.get('success', False)) and completed.returncode == 0
        error = '' if success else ('execution_or_validation_failed' if completed.returncode == 0 else f'process_exit_{completed.returncode}')
    except subprocess.TimeoutExpired as exc:
        wall = time.perf_counter() - t0
        out = exc.stdout or b''
        err = exc.stderr or b''
        if isinstance(out, bytes): out = out.decode('utf-8', errors='replace')
        if isinstance(err, bytes): err = err.decode('utf-8', errors='replace')
        (run_dir / 'console.txt').write_text(out + '\n--- STDERR ---\n' + err + '\nTIMEOUT', encoding='utf-8')
        data, success, error = {}, False, 'timeout'
    record = {
        'configuration': index, 'seed': seed, 'success': success,
        'wall_time_s': round(wall, 5),
        'rrt_iterations': data.get('rrt_iterations'),
        'rrt_nodes': data.get('rrt_nodes'),
        'actual_obstacle_contact_steps': data.get('actual_obstacle_contact_steps'),
        'min_observed_signed_distance_m': data.get('min_observed_signed_distance_m'),
        'final_ee_position_error_m': data.get('final_ee_position_error_m'),
        'naive_path_colliding_samples': data.get('naive_path_colliding_samples'),
        'failure_reason': error,
    }
    records.append(record)
    print(f"Config {index:02d}/10: success={success}, iterations={record['rrt_iterations']}, "
          f"contacts={record['actual_obstacle_contact_steps']}, wall={wall:.2f} s" +
          (f", failure={error}" if error else ''), flush=True)

with (OUT / 'configurations.csv').open('w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)

successes = [r for r in records if r['success']]
summary = {
    'stage': 8, 'series': 'scene_02_obstacle_avoidance',
    'configurations': len(records), 'success_count': len(successes),
    'success_rate': len(successes) / len(records), 'seeds': SEEDS,
    'mean_wall_time_s': sum(r['wall_time_s'] for r in records) / len(records),
    'mean_successful_rrt_iterations': (sum(r['rrt_iterations'] for r in successes) / len(successes)) if successes else None,
    'observed_contacts_total': sum(r['actual_obstacle_contact_steps'] or 0 for r in records),
    'note': 'Failures have no execution metrics when planning stops before motion. '
            'Obstacle is automatically selected per run; goals vary slightly with seed. '
            'Collision checks cover robot-obstacle only, not self-collisions or ground. '
            'Wall time includes subprocess startup, planning, simulation and plot creation.'
}
(OUT / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig, axes = plt.subplots(2, 1, figsize=(11, 7), constrained_layout=True)
xs = [r['configuration'] for r in records]
axes[0].bar(xs, [r['wall_time_s'] for r in records])
axes[0].set(title='RRT-Connect: elapsed wall time by configuration', ylabel='Wall time, s', xticks=xs)
axes[0].grid(axis='y', alpha=.25)
axes[1].bar(xs, [r['rrt_iterations'] or 0 for r in records])
for r in records:
    if not r['success']:
        axes[1].text(r['configuration'], 5, 'FAIL', rotation=90, ha='center', va='bottom')
axes[1].set(title='Planning iterations (FAIL = unsuccessful trial)', xlabel='Configuration', ylabel='Iterations', xticks=xs)
axes[1].grid(axis='y', alpha=.25)
fig.savefig(OUT / 'experiment_results.png', dpi=160)
plt.close(fig)
print(json.dumps(summary, ensure_ascii=False, indent=2))
print(f'Saved: {OUT}')
