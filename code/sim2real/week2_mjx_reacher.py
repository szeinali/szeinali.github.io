"""
Week 2: GPU-parallel training with MJX (MuJoCo in JAX) + Brax PPO.

Same task, physics model and evaluation protocol as Week 1 (Gymnasium
Reacher-v5): the arm, reward, reset distribution and 50-step / 1 s episodes
are re-implemented in JAX so thousands of copies run in parallel on one GPU.

Outputs (same schema as earlier weeks, plus throughput.json):
  throughput.json     physics steps/sec vs number of parallel environments
  metrics.json        learning curves (evaluated on the same 200 held-out
                      targets as Day 0 / Week 1), wall-clock time per point,
                      and a cross-simulator check (MJX vs CPU MuJoCo)
  distributions.json  final policy evaluated in Gymnasium (CPU MuJoCo)
  rollouts.json       arm replays at several training checkpoints

Run on a GPU (see week2_colab.ipynb):
    python week2_mjx_reacher.py --out ../../projects/sim2real/data/week2-mjx
Quick CPU smoke test:
    python week2_mjx_reacher.py --smoke --out /tmp/week2
"""
import argparse, functools, json, os, sys, time

import jax
import jax.numpy as jp
import numpy as np
import mujoco
import gymnasium as gym
from brax.envs.base import PipelineEnv, State
from brax.io import mjcf
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as ppo

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_mujoco_reacher import (EVAL_SEED0, SUCCESS_DIST, evaluate, jacobian_transpose_controller,
                                  hist, band, BINS)

XML = os.path.join(os.path.dirname(gym.__file__), "envs/mujoco/assets/reacher.xml")
EP_LEN = 50
CTRL_WEIGHT = 1.0   # what Reacher-v5 actually applies (its docs say 0.1)


class MJXReacher(PipelineEnv):
    """Reacher-v5 in MJX: frame_skip 2 (dt = 0.02 s), 10-D observation,
    reward = -|fingertip - target| - |a|^2, same reset distribution."""

    def __init__(self, **kw):
        mj = mujoco.MjModel.from_xml_path(XML)
        super().__init__(mjcf.load_model(mj), backend="mjx", n_frames=2, **kw)
        self._tip = mj.body("fingertip").id
        self._tgt = mj.body("target").id
        self._q0 = jp.array(mj.qpos0)

    def _obs(self, ps):
        q, qd = ps.qpos, ps.qvel
        vec = (ps.xpos[self._tip] - ps.xpos[self._tgt])[:2]
        return jp.concatenate([jp.cos(q[:2]), jp.sin(q[:2]), q[2:], qd[:2], vec])

    def _dist(self, ps):
        return jp.linalg.norm((ps.xpos[self._tip] - ps.xpos[self._tgt])[:2])

    def reset_to(self, qpos, qvel):
        ps = self.pipeline_init(qpos, qvel)
        z = jp.zeros(())
        return State(ps, self._obs(ps), z, z, {"dist": self._dist(ps)})

    def reset(self, rng):
        k1, k2, k3, k4 = jax.random.split(rng, 4)
        qpos = self._q0 + jax.random.uniform(k1, (4,), minval=-0.1, maxval=0.1)
        # uniform in the 0.2 m disk == Gymnasium's rejection sampling from the square
        r = 0.2 * jp.sqrt(jax.random.uniform(k2))
        th = jax.random.uniform(k3, minval=0, maxval=2 * jp.pi)
        qpos = qpos.at[2:].set(jp.array([r * jp.cos(th), r * jp.sin(th)]))
        qvel = jax.random.uniform(k4, (4,), minval=-0.005, maxval=0.005).at[2:].set(0.0)
        return self.reset_to(qpos, qvel)

    def step(self, state, action):
        ps = self.pipeline_step(state.pipeline_state, action)
        d = self._dist(ps)
        reward = -d - CTRL_WEIGHT * jp.sum(action ** 2)
        return state.replace(pipeline_state=ps, obs=self._obs(ps), reward=reward,
                             metrics={"dist": d})


# ---------------------------------------------------------------- helpers
VAL_SEED0 = 20_000   # validation episodes for picking checkpoints; disjoint from the reported eval set


def eval_set(n, seed0=EVAL_SEED0):
    """Initial states of fixed episodes (Gymnasium seeds seed0+i). seed0=EVAL_SEED0 is the
    held-out set every week reports on; VAL_SEED0 is only used to choose checkpoints."""
    env = gym.make("Reacher-v5")
    qp, qv = [], []
    for i in range(n):
        env.reset(seed=seed0 + i)
        qp.append(env.unwrapped.data.qpos.copy()); qv.append(env.unwrapped.data.qvel.copy())
    return jp.array(np.stack(qp)), jp.array(np.stack(qv))


def make_mjx_evaluator(env, qpos, qvel):
    """Deterministic rollouts of a policy from the fixed eval states, all in parallel."""
    def run(policy):
        def one(qp, qv):
            s0 = env.reset_to(qp, qv)
            def body(s, _):
                a, _ = policy(s.obs, jax.random.PRNGKey(0))
                s = env.step(s, a)
                return s, (s.reward, s.metrics["dist"])
            _, (r, d) = jax.lax.scan(body, s0, None, length=EP_LEN)
            return r.sum(), d
        return jax.vmap(one)(qpos, qvel)
    return run


def summarize(ret, dists):
    ret, dists = np.asarray(ret), np.asarray(dists)
    final = dists[:, -1]
    return {"mean_return": float(ret.mean()), "success_rate": float((final <= SUCCESS_DIST).mean()),
            "mean_final_dist_cm": float(100 * final.mean())}


def benchmark(env, sizes, steps=EP_LEN, reps=3):
    """Physics-only throughput: vmapped env.step with random actions."""
    out = []
    for n in sizes:
        @jax.jit
        def roll(key):
            s = jax.vmap(env.reset)(jax.random.split(key, n))
            def body(c, k):
                a = jax.random.uniform(k, (n, 2), minval=-1, maxval=1)
                return jax.vmap(env.step)(c, a), ()
            s, _ = jax.lax.scan(body, s, jax.random.split(key, steps))
            return s.obs.sum()
        roll(jax.random.PRNGKey(0)).block_until_ready()          # compile
        t = time.perf_counter()
        for r in range(reps):
            roll(jax.random.PRNGKey(r + 1)).block_until_ready()
        sps = n * steps * reps / (time.perf_counter() - t)
        out.append(sps)
        print(f"  {n:>7} envs: {sps:,.0f} steps/s", flush=True)
    return out


def gym_single_env_sps(n_steps=5000):
    env = gym.make("Reacher-v5"); env.reset(seed=0)
    t = time.perf_counter()
    for i in range(n_steps):
        _, _, term, trunc, _ = env.step(env.action_space.sample())
        if term or trunc:
            env.reset()
    return n_steps / (time.perf_counter() - t)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=40_000_000, help="env steps per seed")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--num-envs", type=int, default=2048)
    ap.add_argument("--num-evals", type=int, default=40)
    ap.add_argument("--bench-sizes", type=int, nargs="+",
                    default=[1, 4, 16, 64, 256, 1024, 4096, 16384, 65536])
    ap.add_argument("--n-eval", type=int, default=200)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch-size", type=int, default=256,
                    help="PPO minibatch size in envs; batch_size*32 must be a multiple of --num-envs")
    ap.add_argument("--smoke", action="store_true", help="tiny CPU run to check the pipeline")
    ap.add_argument("--out", default="out")
    a = ap.parse_args()
    if a.smoke:
        a.steps, a.seeds, a.num_envs, a.num_evals = 200_000, [0], 64, 5
        a.bench_sizes, a.n_eval = [1, 16, 64], 20
    os.makedirs(a.out, exist_ok=True)
    dev = jax.devices()[0]
    device = getattr(dev, "device_kind", str(dev))
    print("device:", device, flush=True)

    env = MJXReacher()
    gym_env = gym.make("Reacher-v5")
    dt = float(gym_env.unwrapped.dt)

    # ---- 1. throughput scaling
    print("throughput benchmark", flush=True)
    sps = benchmark(env, a.bench_sizes)
    thr = {"schema": "sim2real.throughput.v1", "device": device, "num_envs": a.bench_sizes,
           "steps_per_sec": sps, "episode_steps": EP_LEN,
           "reference": {"cpu_mujoco_single_env": gym_single_env_sps(),
                         "week1_sac_training": 120.0}}
    json.dump(thr, open(os.path.join(a.out, "throughput.json"), "w"), separators=(",", ":"))

    # ---- 2. training
    qpos, qvel = eval_set(a.n_eval)
    evaluator = make_mjx_evaluator(env, qpos, qvel)
    val_evaluator = make_mjx_evaluator(env, *eval_set(a.n_eval, VAL_SEED0))
    net = functools.partial(ppo_networks.make_ppo_networks, policy_hidden_layer_sizes=(64, 64),
                            value_hidden_layer_sizes=(64, 64))
    runs, finals = [], {}
    for seed in a.seeds:
        print(f"seed {seed}", flush=True)
        log, snaps, clock = [], {}, {"t0": None, "eval": 0.0}
        cache = {}

        def on_params(step, make_policy, params):
            t = time.perf_counter()
            if clock["t0"] is None:
                clock["t0"] = t
            if "f" not in cache:
                cache["f"] = jax.jit(lambda p: evaluator(make_policy(p, deterministic=True)))
                cache["v"] = jax.jit(lambda p: val_evaluator(make_policy(p, deterministic=True)))
            ret, d = cache["f"](params)
            m = summarize(ret, d)
            m["val_success_rate"] = summarize(*cache["v"](params))["success_rate"]
            wall = t - clock["t0"] - clock["eval"]
            m.update(iter=len(log), env_steps=int(step), wall_s=wall,
                     steps_per_sec=(step / wall) if wall > 0 else None)
            log.append(m); snaps[int(step)] = jax.device_get(params)
            print(f"  {step:>10,} steps  {wall:7.1f}s  success={m['success_rate']:.2f}  "
                  f"dist={m['mean_final_dist_cm']:.2f}cm", flush=True)
            clock["eval"] += time.perf_counter() - t

        t0 = time.perf_counter()
        make_policy, params, _ = ppo.train(
            environment=env, num_timesteps=a.steps, episode_length=EP_LEN, action_repeat=1,
            num_envs=a.num_envs, batch_size=16 if a.smoke else a.batch_size, num_minibatches=8 if a.smoke else 32,
            unroll_length=10, num_updates_per_batch=4, discounting=0.97, learning_rate=a.lr,
            max_grad_norm=1.0, clipping_epsilon=0.2,
            entropy_cost=1e-3, reward_scaling=1.0, normalize_observations=True,
            network_factory=net, num_evals=a.num_evals, num_eval_envs=128,
            policy_params_fn=on_params, seed=seed, run_evals=False)
        total = time.perf_counter() - t0
        sel = max(range(len(log)), key=lambda i: (log[i]["val_success_rate"], i))
        runs.append({"seed": seed, "log": log, "selected": sel, "steps_per_sec": a.steps / total,
                     "total_wall_s": total})
        finals[seed] = (make_policy, snaps[log[sel]["env_steps"]], snaps)
        print(f"  selected checkpoint at {log[sel]['env_steps']:,} steps "
              f"(val {log[sel]['val_success_rate']:.2f}, eval {log[sel]['success_rate']:.2f})", flush=True)

    # ---- 3. cross-simulator check + charts, using the best seed's final policy
    best = max(runs, key=lambda r: r["log"][r["selected"]]["val_success_rate"])["seed"]
    make_policy, params, snaps = finals[best]

    def gym_policy(p):
        f = jax.jit(make_policy(p, deterministic=True))
        return lambda o: np.asarray(f(jp.asarray(o, dtype=jp.float32), jax.random.PRNGKey(0))[0])

    m_cpu, fin_f, fin_dt, _ = evaluate(gym_env, gym_policy(params), a.n_eval)
    br = runs[[r["seed"] for r in runs].index(best)]
    m_mjx = br["log"][br["selected"]]
    rng = np.random.default_rng(7)
    rand_m, rand_f, rand_dt, _ = evaluate(gym_env, lambda o: rng.uniform(-1, 1, 2), a.n_eval)
    cls_m, cls_f, cls_dt, _ = evaluate(gym_env, jacobian_transpose_controller(gym_env), a.n_eval)

    metrics = {"schema": "sim2real.metrics.v1", "task": "Reacher-v5 re-implemented in MJX",
               "algo": f"PPO (Brax), {a.num_envs} parallel envs, MLP 64-64, lr {a.lr}", "device": device,
               "selection": "per seed, the checkpoint with the highest success on 200 separate validation episodes",
               "success_threshold_cm": SUCCESS_DIST * 100, "eval_episodes": a.n_eval, "runs": runs,
               "reference": {"random_policy": rand_m, "classical_controller": cls_m},
               "cross_sim": {"seed": best, "mjx": {k: m_mjx[k] for k in m_cpu}, "mujoco_cpu": m_cpu}}
    T = fin_dt.shape[1]
    dist = {"schema": "sim2real.distributions.v1", "bins_cm": BINS.tolist(),
            "evaluated_in": "Gymnasium Reacher-v5 (CPU MuJoCo)",
            "final_dist_hist": {"random_policy": hist(rand_f), "trained": hist(fin_f),
                                "classical_controller": hist(cls_f)},
            "time_s": (dt * np.arange(1, T + 1)).round(3).tolist(),
            "dist_over_time_cm": {"random_policy": band(rand_dt), "trained": band(fin_dt),
                                  "classical_controller": band(cls_dt)}}

    steps_sorted = sorted(snaps)
    want = [0] + [a.steps * f for f in (0.02, 0.1, 0.3)] + [br["log"][br["selected"]]["env_steps"]]
    picks = sorted({min(steps_sorted, key=lambda s: abs(s - w)) for w in want})
    stages, targets, q0s = {}, None, None
    for st in picks:
        _, _, _, rec = evaluate(gym_env, gym_policy(snaps[st]), 6, record_first=6)
        targets = [r[0].round(4).tolist() for r in rec]; q0s = [r[1].round(4).tolist() for r in rec]
        stages[str(st)] = {"q": [r[2].round(4).tolist() for r in rec],
                           "final_dist_cm": [round(100 * r[3], 2) for r in rec]}
    rollouts = {"schema": "sim2real.rollouts.v1", "seed": best, "dt": dt, "links": [0.1, 0.11],
                "targets": targets, "q0": q0s, "stages": stages}

    for name, obj in [("metrics", metrics), ("distributions", dist), ("rollouts", rollouts)]:
        with open(os.path.join(a.out, f"{name}.json"), "w") as f:
            json.dump(obj, f, separators=(",", ":"))
    print("cross-sim:", json.dumps(metrics["cross_sim"]))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
