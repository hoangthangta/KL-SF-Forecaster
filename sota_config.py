"""Settings of DLinear, FITS, CycleNet and PatchTST, parsed from their released scripts
and merged with the argparse defaults of their run files.

    python sota_config.py --root ./original          # print all parsed settings
"""
import argparse
import ast
import os
import re
import shlex

DATA_FILES = {"ETTh1": "ETTh1.csv", "ETTh2": "ETTh2.csv", "ETTm1": "ETTm1.csv", "ETTm2": "ETTm2.csv",
              "Weather": "weather.csv", "Electricity": "electricity.csv", "Traffic": "traffic.csv"}

# repo folder, run file, script folder, script file per dataset
REPOS = {
    "DLinear": dict(repo="LTSF-Linear", run="run_longExp.py", scripts="scripts/EXP-LongForecasting/Linear",
                    files={"ETTh1": "etth1.sh", "ETTh2": "etth2.sh", "ETTm1": "ettm1.sh", "ETTm2": "ettm2.sh",
                           "Weather": "weather.sh", "Electricity": "electricity.sh", "Traffic": "traffic.sh"}),
    "FITS": dict(repo="FITS", run="run_longExp_F.py", scripts="scripts/FITS",
                 files={"ETTh1": "etth1_best.sh", "ETTh2": "etth2_best.sh", "ETTm1": "ettm1_best.sh",
                        "ETTm2": "ettm2_best.sh", "Weather": "weather_best.sh",
                        "Electricity": "electricity.sh", "Traffic": "traffic.sh"}),
    "CycleNet": dict(repo="CycleNet", run="run.py", scripts="scripts/CycleNet/Linear-Input-720",
                     files={"ETTh1": "etth1.sh", "ETTh2": "etth2.sh", "ETTm1": "ettm1.sh", "ETTm2": "ettm2.sh",
                            "Weather": "weather.sh", "Electricity": "electricity.sh", "Traffic": "traffic.sh"}),
    "PatchTST": dict(repo="PatchTST/PatchTST_supervised", run="run_longExp.py", scripts="scripts/PatchTST",
                     files={"ETTh1": "etth1.sh", "ETTh2": "etth2.sh", "ETTm1": "ettm1.sh", "ETTm2": "ettm2.sh",
                            "Weather": "weather.sh", "Electricity": "electricity.sh", "Traffic": "traffic.sh"}),
}


def argparse_defaults(path):
    """--name -> default of every parser.add_argument call (literal defaults only)."""
    tree = ast.parse(open(path).read())
    out = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument" and node.args:
            name = node.args[0]
            if not (isinstance(name, ast.Constant) and str(name.value).startswith("--")):
                continue
            key = name.value[2:]
            default, action = None, None
            for kw in node.keywords:
                if kw.arg == "default":
                    try:
                        default = ast.literal_eval(kw.value)
                    except ValueError:
                        default = None
                if kw.arg == "action" and isinstance(kw.value, ast.Constant):
                    action = kw.value.value
            if action == "store_true" and default is None:
                default = False
            out[key] = default
    return out


def _subst(s, env):
    s = re.sub(r"\$\{(\w+)\}", lambda m: str(env.get(m.group(1), "")), s)
    return re.sub(r"\$(\w+)", lambda m: str(env.get(m.group(1), "")), s)


def _cast(v):
    for f in (int, float):
        try:
            return f(v)
        except ValueError:
            pass
    return v


def parse_script(path):
    """Returns a list of dicts (one per python command, pred_len loop expanded)."""
    text = open(path).read().replace("\\\n", " ")
    lines = [l.split("#")[0].strip() if not l.strip().startswith("python") else l.strip()
             for l in text.split("\n")]
    runs = []

    def execute(block, env):
        i = 0
        while i < len(block):
            l = block[i]
            m_for = re.match(r"for (\w+) in (.*)$", l)
            if m_for:
                var, vals = m_for.group(1), _subst(m_for.group(2), env).replace(";", " ").split()
                vals = [v for v in vals if v != "do"]
                depth, j = 0, i + 1          # find the matching `done`
                body = []
                while j < len(block):
                    t = block[j]
                    if re.match(r"for \w+ in", t):
                        depth += 1
                    if t == "done":
                        if depth == 0:
                            break
                        depth -= 1
                    if t != "do":
                        body.append(t)
                    j += 1
                use = vals if var == "pred_len" else vals[:1]
                for v in use:
                    execute(body, dict(env, **{var: v}))
                i = j + 1
                continue
            m_set = re.match(r"^(\w+)=(\S*)$", l)
            if m_set:
                env[m_set.group(1)] = _subst(m_set.group(2), env).strip("'\"")
            elif re.match(r"^python\b", l):
                cmd = re.split(r"\s[>|]\s?|\s>", l)[0]
                toks = shlex.split(_subst(cmd, env).replace("'", " ").replace('"', " "))
                args, k = {}, 0
                while k < len(toks):
                    t = toks[k]
                    if t.startswith("--"):
                        if k + 1 < len(toks) and not toks[k + 1].startswith("--"):
                            args[t[2:]] = _cast(toks[k + 1]); k += 2
                        else:
                            args[t[2:]] = True; k += 1
                    else:
                        k += 1
                runs.append(args)
            i += 1

    execute([l for l in lines if l], {})
    return runs


def load(root):
    """cfg[model][dataset][H] = merged argparse namespace (dict)."""
    cfg = {}
    for model, r in REPOS.items():
        base = os.path.join(root, r["repo"])
        defaults = argparse_defaults(os.path.join(base, r["run"]))
        cfg[model] = {}
        for ds, f in r["files"].items():
            cfg[model][ds] = {}
            for args in parse_script(os.path.join(base, r["scripts"], f)):
                if args.get("data_path") not in (DATA_FILES[ds], None) or "pred_len" not in args:
                    continue
                if args.get("model", model) != model:
                    continue
                H = int(args["pred_len"])
                if H in cfg[model][ds]:          # grid scripts: keep the first command of each horizon
                    continue
                cfg[model][ds][H] = dict(defaults, **args)
    return cfg


KEYS = ["seq_len", "batch_size", "learning_rate", "train_epochs", "patience", "lradj", "pct_start",
        "individual", "H_order", "base_T", "train_mode", "cycle", "model_type", "use_revin",
        "e_layers", "n_heads", "d_model", "d_ff", "dropout", "fc_dropout", "patch_len", "stride"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="./original")
    a = ap.parse_args()
    for model, per_ds in load(a.root).items():
        print("=" * 30, model, REPOS[model]["repo"])
        for ds, per_h in per_ds.items():
            for H, c in sorted(per_h.items()):
                print(f"{ds:12s} H={H:3d}  " + "  ".join(f"{k}={c[k]}" for k in KEYS if k in c and c[k] is not None))
