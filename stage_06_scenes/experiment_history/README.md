# Stage 06 — failure and recovery evidence

This folder documents **observed console outputs**, not reconstructed PyBullet simulation frames.

## Scene 02 — obstacle avoidance
- First version: `RuntimeError: Start or goal collides with obstacle.`
- Second version: `RRT failed after 9000 iterations (seed 42); no unsafe fallback used.`
- Corrected RRT-Connect: path found in 14 iterations, 0 actual obstacle contact steps, minimum observed distance 32.30 mm, `success: true`.

## Scene 03 — pick and place
- Initial run: placement error 729.36 mm, failed phases `descend_to_grasp` (0.20046 rad) and `lower_to_place` (0.20320 rad), `success: false`.
- Corrected run: placement error 3.90 mm, pre-release error 3.64 mm, all six phases within tolerance, `success: true`.
- `scene_03_failure_vs_success.png` is a **comparison chart generated from console metrics**; it is not a simulation screenshot or GIF.

## Preserve real artifacts
Copy any existing failed-run `summary.json`, trajectory CSV and PNG/GIF to dedicated `failed_run` directories **before running scripts again**. If a previous run overwrote the files, the original artifacts cannot be recovered from the console output. Do not label a successful-run image as a failure screenshot.
