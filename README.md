# szeinali.github.io

Personal site with a profile and a live project log. Pages are marked `noindex, nofollow, noarchive`, so search engines are asked not to list or cache them. Anyone with the link can still open them.

```
index.html                       profile
projects/sim2real/index.html     project log page
projects/sim2real/entries.json   the log: one entry per milestone, newest shown first
projects/sim2real/data/<entry>/  metrics.json, distributions.json, rollouts.json
assets/viz.js                    renders every visual listed in entries.json (no dependencies)
code/sim2real/                   scripts that produce the data
```

## Train on GitHub Actions
Actions tab → **Train sim2real (MuJoCo Reacher)** → **Run workflow**. Pick the algorithm, steps, seeds and an output folder name. The run trains on a GitHub-hosted runner, commits the three JSON files to `projects/sim2real/data/<out_name>/`, and keeps the model checkpoints plus the training log as a downloadable run artifact for 30 days. Then write the entry in `entries.json` (step 2 below).

## Add a new result
1. Run a script with `--out projects/sim2real/data/<new-entry>`, e.g.
   `python code/sim2real/train_mujoco_reacher.py --algo sac --out projects/sim2real/data/week1-mujoco`
2. Copy an entry in `entries.json`, point its `src` paths at the new folder, and write the title, takeaways and a `why` for each visual.
3. Commit and push. GitHub Pages redeploys automatically.

Visual types: `kpis`, `learning_curve` (`metric`: `success_rate` | `mean_return` | `mean_final_dist_cm`), `dist_over_time`, `histogram`, `arm_replay`, `throughput_scaling` (reads `throughput.json`), `compare_curves` (`sources`: list of `{src, label, color}`; plots a metric against wall-clock minutes).

## GPU runs (Week 2+)
Open [`code/sim2real/week2_colab.ipynb` in Colab](https://colab.research.google.com/github/szeinali/szeinali.github.io/blob/main/code/sim2real/week2_colab.ipynb), switch the runtime to a T4 GPU, and Run all. It downloads `week2-mjx.zip` with the JSON files for `projects/sim2real/data/week2-mjx/`. Tested versions: jax 0.9.2, flax 0.12.6, brax 0.14.2, mujoco/mujoco-mjx 4.2.0, gymnasium 1.4.0 (newer JAX removed a function Brax's PPO still calls).

Local preview: `python -m http.server` in the repo root, then open http://localhost:8000.
