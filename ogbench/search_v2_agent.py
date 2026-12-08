"""Constrained training edits and the frozen Cube Double worker."""
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import sys

UPSTREAM = Path("upstream/impls")
PINS = {
    "agents/gciql.py": "05a0b5d9b987d3049df8a1158bbfbaba2ca2611604d24f9e484f8fb6d0cd92bc",
    "main.py": "375fad6375047ff59f3baea408ab7197784c1ec1457588a78a631025e434faee",
    "utils/datasets.py": "52c373922a87e1ba8ad8b3b96c3474d5e6385e2ea2c7206930f7a8a315816609",
    "utils/evaluation.py": "4d9a2732bc9ef89ce99fbc0f07a76d3f4d035783af3a658251709140ff9de3d5",
}
PROTOCOL = {"smoke": (10, [10], 1), "screen": (400000, [200000, 400000], 20),
            "promotion": (1000000, [800000, 900000, 1000000], 50)}
FUNCTIONS = {"zero_arm": 1, "world_rms": 1, "world_mean": 1, "absolute": 1,
             "sqrt": 1, "square": 1, "tanh": 1, "exp": 1, "sigmoid": 1,
             "maximum": 2, "minimum": 2, "where": 3, "clip": 3}
INPUTS = {"state", "goal", "motion", "spread", "center", "uniform", "noise"}
BANNED = re.compile(r"oracle_reps?|qpos|qvel|button_states?|task_goal|drop_orientation|eval|"
                    r"cube[-_](?!double)|triple|scene|puzzle|antmaze|humanoid|pointmaze|antsoccer", re.I)


class Rejected(ValueError):
    pass


def check_expression(expression):
    if not isinstance(expression, str) or len(expression) > 600 or BANNED.search(expression) or '#' in expression:
        raise Rejected("Forbidden reference, comment or overlong expression")
    try:
        tree = ast.parse(expression, mode="eval")
    except (SyntaxError, ValueError) as error:
        raise Rejected("Expected a single numeric expression") from error
    if len(list(ast.walk(tree))) > 110:
        raise Rejected("Expression too large")

    def check(node):
        if isinstance(node, ast.Name) and node.id in INPUTS:
            return
        if isinstance(node, ast.Constant) and type(node.value) in (int, float) and -1000 <= node.value <= 1000:
            return
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            return check(node.operand)
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            check(node.left)
            return check(node.right)
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], (ast.Lt, ast.Gt, ast.LtE, ast.GtE)):
            check(node.left)
            return check(node.comparators[0])
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and FUNCTIONS.get(node.func.id) == len(node.args) and not node.keywords):
            for arg in node.args:
                check(arg)
            return
        raise Rejected(f"Unsupported expression {ast.unparse(node)[:80]}")
    check(tree.body)
    return ast.unparse(tree.body)


def pinned(path):
    data = (UPSTREAM / path).read_bytes()
    if hashlib.sha256(data).hexdigest() != PINS[path]:
        raise Rejected(f"Pinned source changed: {path}")
    return data.decode()


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise Rejected(f"Missing unique hook: {before}")
    return source.replace(before, after)


HELPERS = """
PROPRIO_DIM = 19
from jax.numpy import abs as absolute, sqrt, square, tanh, exp, maximum, minimum, where, clip
from jax.nn import sigmoid


def zero_arm(values):
    return jnp.asarray(values).at[..., :PROPRIO_DIM].set(0.0)


def world_mean(values):
    return values[..., PROPRIO_DIM:].mean(axis=-1, keepdims=True)


def world_rms(values):
    return sqrt(world_mean(square(values)) + 1e-12)

"""


def render(goal_expression, hit_expression):
    goal = check_expression(goal_expression)
    hit = check_expression(hit_expression) if hit_expression else ""
    files = {}
    source = pinned("agents/gciql.py")
    extra = HELPERS
    if hit:
        files["sampler_candidate.py"] = "import jax.numpy as jnp\n" + HELPERS + f"""
def extra_hit(state, goal, motion, spread, center, uniform, noise):
    return {hit}
"""
        extra += "\nfrom sampler_candidate import extra_hit\n"
    extra += f"""
def critic_goal(state, goal, motion, spread, center, uniform, noise):
    return {goal}


def prepare(batch, rng):
    observations = batch['observations']
    goals = batch['value_goals']
    def inputs(state, goal, key):
        return (state, goal, *training_stats, jax.random.uniform(key, goal.shape),
                jax.random.normal(jax.random.fold_in(key, 1), goal.shape))
    current = inputs(observations, goals, rng)
    following = inputs(batch['next_observations'], goals, rng)
    policy = inputs(observations, batch['actor_goals'], jax.random.fold_in(rng, 2))
"""
    if hit:
        extra += """    hit = jnp.asarray(extra_hit(*current))
    assert hit.shape == (goals.shape[0], 1)
    masks = batch['masks'] * (1.0 - jnp.clip(hit.squeeze(-1), 0., 1.))
    batch = dict(batch, rewards=-masks, masks=masks)
"""
    extra += """    transformed = critic_goal(*current)
    assert transformed.shape == goals.shape and transformed.dtype == goals.dtype
    return dict(batch, value_goals=transformed, next_value_goals=critic_goal(*following),
                policy_critic_goals=critic_goal(*policy))


"""
    source = replace_once(source, "class GCIQLAgent", extra + "class GCIQLAgent")
    source = replace_once(source, "        value_loss, value_info = self.value_loss(",
                          "        batch = prepare(batch, rng)\n        value_loss, value_info = self.value_loss(")
    source = replace_once(source, "batch['next_observations'], batch['value_goals']",
                          "batch['next_observations'], batch['next_value_goals']")
    source = replace_once(source, "batch['actor_goals'], q_actions", "batch['policy_critic_goals'], q_actions")
    files["agent_candidate.py"] = source
    return files


def verify(directory, proposal):
    expected = render(proposal["goal"], proposal["hit"])
    if {p.name for p in directory.glob("*.py")} != set(expected):
        raise Rejected("Unexpected candidate module")
    for name, source in expected.items():
        path = directory / name
        if path.is_symlink() or path.read_text() != source or BANNED.search(source):
            raise Rejected("Candidate differs from the checked training surface")
        compile(source, name, "exec")


def main_source(steps):
    source = pinned("main.py")
    for path in ("utils/datasets.py", "utils/evaluation.py"):
        pinned(path)
    # Compute feature summaries once, strictly from training data, without touching the training RNG.
    source = replace_once(source, "    agent_class = agents[config['agent_name']]", """    import agent_candidate
    assert jax.default_backend() == "gpu"
    observations = train_dataset.dataset['observations']
    valid = train_dataset.dataset['valids'][:-1].astype(bool)
    differences = np.diff(observations, axis=0)[valid]
    agent_candidate.training_stats = (np.abs(differences).mean(axis=0), observations.std(axis=0),
                                      observations.mean(axis=0))
    del differences
    agent_class = agent_candidate.GCIQLAgent""")
    return replace_once(source, "        if i == 1 or i % FLAGS.eval_interval == 0:",
                        f"        if i in {tuple(steps)}:\n            env.reset(seed=1000000 + 100 * FLAGS.seed + i // 100000)")


def worker():
    root = Path.cwd()
    history = json.loads(Path("search/history.json").read_text())
    job = history["jobs"][sys.argv[1]]
    index = int(os.environ["SLURM_ARRAY_TASK_ID"])
    name, seed = job["tasks"][index]
    phase = job["protocol"]
    directory = root / "search" / name
    verify(directory, history["entries"][name])
    budget, steps, episodes = PROTOCOL[phase]
    run = root / "runs" / os.environ["SLURM_ARRAY_JOB_ID"] / str(index)
    run.mkdir(parents=True, exist_ok=False)
    entry = run / "main.py"
    entry.write_text(main_source(steps))
    os.environ.update(PYTHONPATH=os.pathsep.join(str(root / item) for item in
                      (directory, UPSTREAM, "upstream", "support", "extra")),
                      OGBENCH_DATA_DIR=str(root / "data"), WANDB_MODE="disabled", TQDM_DISABLE="1",
                      OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      XLA_PYTHON_CLIENT_PREALLOCATE="false", PYTHONDONTWRITEBYTECODE="1",
                      JAX_COMPILATION_CACHE_DIR=str(root / "jax-cache"))
    os.chdir(UPSTREAM)
    args = [sys.executable, "-u", str(entry), "--env_name=cube-double-play-v0", "--agent=agents/gciql.py",
            "--agent.alpha=1.0", "--agent.expectile=0.9", f"--train_steps={budget}", f"--seed={seed}",
            f"--eval_episodes={episodes}", "--video_episodes=0", f"--save_dir={run}", "--run_group=double",
            f"--save_interval={budget}", "--log_interval=10" if phase == "smoke" else "--log_interval=5000"]
    if phase == "smoke":
        args.append("--eval_tasks=1")
    os.execv(sys.executable, args)


if __name__ == "__main__":
    worker()
