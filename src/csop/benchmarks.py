import os, time, json, random
import numpy as np
import pandas as pd
from .policies import apply_mask, softban_mask
from .metrics import novelty_kl, selection_score
from .control import update_lambda

def _toy_mdp_defs():
    # Two-path toy: action 0 = default short, action 1 = long; rewards depend on constraint regime
    return {
        "two_path": {
            "pi": np.array([0.8, 0.2]),
            "cost": np.array([1.0, 0.0]),  # default path penalized by constraints
            "reward": np.array([1.0, 2.0]),
            "A": np.array([1.0, 3.0]),     # assembly proxy by action
        },
        "deceptive_shortcut": {
            "pi": np.array([0.7, 0.3]),
            "cost": np.array([1.0, 0.0]),
            "reward": np.array([0.2, 1.5]),
            "A": np.array([1.0, 4.0]),
        },
    }

def run_suite(name="toy_mdps", out_dir="runs", seeds=20, novelty_target=0.15):
    if name != "toy_mdps":
        raise ValueError("Only toy_mdps implemented in scaffold.")
    ts = time.strftime("%Y%m%d-%H%M%S")
    run_dir = os.path.join(out_dir, ts)
    os.makedirs(run_dir, exist_ok=True)

    rows = []
    mdps = _toy_mdp_defs()
    for env_name, env in mdps.items():
        pi = env["pi"]
        cost = env["cost"]
        reward = env["reward"]
        A_by_action = env["A"]
        A_bar = float(np.dot(pi, A_by_action))

        lam = 0.0
        for seed in range(seeds):
            rng = np.random.default_rng(seed)
            mask = softban_mask(cost, lam)
            pi_c = apply_mask(pi, mask)
            novelty = novelty_kl(pi_c, pi)

            # sample action and compute realized utility and assembly
            a = int(rng.choice(len(pi_c), p=pi_c))
            util = float(reward[a])
            A = float(A_by_action[a])

            # repeatability proxy N: for scaffold, use running success count of choosing non-default action (a==1)
            # Replace with proper N(o) across trials in implementation task.
            # Here we treat action==1 as "nontrivial" solution.
            N = 1.0 if a == 1 else 0.0

            S = float(selection_score(A=A, N=N, A_bar=A_bar, novelty=novelty, alpha=1.0))

            rows.append({
                "env": env_name,
                "seed": seed,
                "lambda": lam,
                "novelty": novelty,
                "utility": util,
                "A": A,
                "N": N,
                "S": S,
                "action": a,
            })

            lam = update_lambda(lam, novelty, novelty_target, k=0.2)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(run_dir, "summary.csv"), index=False)
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump({"suite": name, "seeds": seeds, "novelty_target": novelty_target}, f, indent=2)

    print("Wrote:", run_dir)
