"""Build a model from trained checkpoints by recipe (weight-space programming): no training, choose on validation,
test once.

    PYTHONPATH=training:python .venv-train/bin/python -m model.merge training/recipes/calls-wise.toml

A recipe names the shared starting point (the base), the trained checkpoints (the ingredients) and how to combine
what each one learned (see `model.weightspace`):

    out = "runs/ws-calls"
    base = "~/.cache/cuewise/smart-turn-v3.2-gpu.onnx"   # or a run's start.pt: then every head is merged too
    method = "linear"        # linear: sum of scaled changes | soup: their average | ties: sign-elected merge
    validate = "training/data/manifests/smart_turn,training/data/manifests/perit"
    test_sets = "smart_turn,eot_bench_en"     # scored once, on the chosen candidate only
    lambda = [1.0]           # scale on the combined change (every method)
    density = [0.2]          # ties: the share of each change that is kept

    [ingredients.calls]
    checkpoint = "runs/v3-pilot/best.pt"
    scale = [0.5, 0.7, 0.9]                  # linear: every combination of the listed scales is a candidate
    groups = { "encoder.layers.0" = 0.5 }    # optional: keep less (or none) of some layers' change

    [heads]                  # a head the base does not have cannot be merged: it is copied from one ingredient
    continue_head = "calls"  # (with a start.pt base, "average" takes the mean of the ingredients' heads: runs
    floor_head = "calls"     #  that share a start.pt began with the same random head, so their mean is sound)

    [guard]                  # optional: a candidate scoring below this on a validation set is rejected
    smart_turn = 0.985

Every candidate is scored on the validation sets with the training score (mean over sets). The base and each
ingredient alone are scored too, as references. Only the chosen candidate is compared with Smart Turn on the test
sets, and each such look is appended to runs/test-ledger.jsonl.

Writes <out>/merge.json, merge.md, best.pt, and the usual config.json, metrics.jsonl, compare-test.*, report.*.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import itertools
import json
import sys
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .integrity import SplitGuard, record_sources, training_sources
from . import outside
from . import report as run_report
from .network import N_FRAMES, N_MELS, CuewiseNet, net_for
from .train import NEW_HEADS, collate, parse_manifests, pick_device, score, val_sets, validate
from .warm_start import load_smart_turn
from .weightspace import State, apply, combine, interference, relative_change, scaled, task_vector, ties, require_compatible

METHODS = ("linear", "soup", "ties")
RECIPE_KEYS = {"out", "base", "method", "validate", "data_dir", "test_sets", "manifest_root", "lambda", "density",
               "ingredients", "heads", "guard", "fresh_heads", "max_candidates", "limit", "batch"}
INGREDIENT_KEYS = {"checkpoint", "scale", "groups", "source"}
AVERAGE = "average"  # [heads] value: the mean of the ingredients' heads, at full strength whatever the body's scales


@dataclass(frozen=True)
class Ingredient:
    name: str
    checkpoint: Path
    scales: tuple[float, ...] = (1.0,)
    groups: dict = field(default_factory=dict)
    source: str = ""
    """Where an outside model came from (a URL), for the data trail."""

    @property
    def outside(self) -> bool:
        """An ONNX file is someone else's fine-tune of the base (`model.outside`); our own runs are checkpoints."""
        return self.checkpoint.suffix == ".onnx"


@dataclass(frozen=True)
class Recipe:
    name: str
    out: Path
    base: Path
    method: str
    validate: str
    ingredients: tuple[Ingredient, ...]
    data_dir: Path = Path("training/data")
    test_sets: str = ""
    manifest_root: str = "training/data/manifests"
    lambdas: tuple[float, ...] = (1.0,)
    densities: tuple[float, ...] = (0.2,)
    fresh_heads: tuple[str, ...] = NEW_HEADS
    heads: dict = field(default_factory=dict)
    guard: dict = field(default_factory=dict)
    max_candidates: int = 64
    limit: int | None = None
    batch: int = 32


def _floats(value, what: str) -> tuple[float, ...]:
    values = value if isinstance(value, list) else [value]
    if not values or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in values):
        raise ValueError(f"{what} must be a number or a list of numbers, got {value!r}")
    return tuple(float(v) for v in values)


def parse_recipe(table: dict, name: str) -> Recipe:
    unknown = set(table) - RECIPE_KEYS
    if unknown:
        raise ValueError(f"Unknown recipe settings: {', '.join(sorted(unknown))}")
    for key in ("out", "base", "validate", "ingredients"):
        if not table.get(key):
            raise ValueError(f"The recipe needs `{key}`")
    method = table.get("method", "linear")
    if method not in METHODS:
        raise ValueError(f"method must be one of {', '.join(METHODS)}, got {method!r}")
    ingredients = []
    for label, spec in table["ingredients"].items():
        if set(spec) - INGREDIENT_KEYS or "checkpoint" not in spec:
            raise ValueError(f"Ingredient {label}: needs `checkpoint`; allowed settings are {', '.join(sorted(INGREDIENT_KEYS))}")
        ingredients.append(Ingredient(label, Path(spec["checkpoint"]).expanduser(), _floats(spec.get("scale", 1.0), f"{label}.scale"),
                                      {k: float(v) for k, v in spec.get("groups", {}).items()}, str(spec.get("source", ""))))
    base = Path(table["base"]).expanduser()
    # heads the base lacks: Smart Turn's ONNX has only the end-of-turn head; a .pt base has every head
    fresh = tuple(table["fresh_heads"]) if "fresh_heads" in table else (NEW_HEADS if base.suffix == ".onnx" else ())
    names = [i.name for i in ingredients]
    ours = [i.name for i in ingredients if not i.outside]  # an outside file has only Smart Turn's own head
    if fresh and not ours:
        raise ValueError(f"The base lacks {', '.join(fresh)} and no ingredient is one of our runs to take them from")
    heads = {head: table.get("heads", {}).get(head, ours[0]) for head in fresh}
    stray = set(table.get("heads", {})) - set(fresh)
    if stray:
        raise ValueError(f"[heads] lists {', '.join(sorted(stray))}, which the base already has: those are merged, not copied")
    if AVERAGE in names:
        raise ValueError(f"An ingredient cannot be named {AVERAGE!r}")
    for head, source in heads.items():
        if source == AVERAGE and base.suffix == ".onnx":
            raise ValueError(f"[heads] {head} = \"average\" needs a checkpoint base (a run's start.pt): heads that began "
                             "from different random weights cannot be averaged")
        if source not in (*names, AVERAGE):
            raise ValueError(f"[heads] {head} = {source!r} is not an ingredient ({', '.join(names)})")
        if source in names and source not in ours:
            raise ValueError(f"[heads] {head} = {source!r}: an outside model does not have this head")
    return Recipe(name=name, out=Path(table["out"]), base=base, method=method, validate=table["validate"],
                  ingredients=tuple(ingredients), data_dir=Path(table.get("data_dir", "training/data")),
                  test_sets=table.get("test_sets", ""), manifest_root=table.get("manifest_root", "training/data/manifests"),
                  lambdas=_floats(table.get("lambda", 1.0), "lambda"), densities=_floats(table.get("density", 0.2), "density"),
                  fresh_heads=fresh, heads=heads, guard={k: float(v) for k, v in table.get("guard", {}).items()},
                  max_candidates=int(table.get("max_candidates", 64)), limit=table.get("limit") or None,
                  batch=int(table.get("batch", 32)))


def load_recipe(path: str | Path) -> Recipe:
    with open(path, "rb") as handle:
        return parse_recipe(tomllib.load(handle), Path(path).stem)


def candidates(recipe: Recipe) -> list[dict]:
    """Every setting the recipe asks to try, each with a readable label."""
    names = [i.name for i in recipe.ingredients]
    tail = lambda lam: "" if lam == 1.0 else f" · λ{lam:g}"
    if recipe.method == "linear":
        out = [{"scales": dict(zip(names, combo)), "lambda": lam,
                "label": " + ".join(f"{n}×{s:g}" for n, s in zip(names, combo)) + tail(lam)}
               for combo in itertools.product(*[i.scales for i in recipe.ingredients]) for lam in recipe.lambdas]
    elif recipe.method == "soup":
        out = [{"scales": {n: 1 / len(names) for n in names}, "lambda": lam, "label": f"soup of {len(names)}" + tail(lam)}
               for lam in recipe.lambdas]
    else:
        out = [{"density": d, "lambda": lam, "label": f"ties, density {d:g}" + tail(lam)}
               for d in recipe.densities for lam in recipe.lambdas]
    if len(out) > recipe.max_candidates:
        raise ValueError(f"The recipe asks for {len(out)} candidates; the limit is max_candidates = {recipe.max_candidates}")
    return out


def change(recipe: Recipe, vectors: dict[str, State], settings: dict) -> State:
    """The combined change one candidate applies to the base."""
    groups = {i.name: i.groups for i in recipe.ingredients}
    if recipe.method == "ties":
        return scaled(ties([scaled(vectors[n], 1.0, groups[n]) for n in vectors], settings["density"]), settings["lambda"])
    return combine([scaled(vectors[n], settings["scales"][n] * settings["lambda"], groups[n]) for n in vectors])


def assemble(base: State, body_change: State, states: dict[str, State], recipe: Recipe) -> State:
    """base + change, with each fresh head copied whole from the ingredient the recipe names, or averaged over all
    ingredients."""
    state = apply(base, body_change)
    for head, source in recipe.heads.items():
        for name in [n for n in base if n.startswith(head + ".")]:
            state[name] = (torch.stack([s[name] for s in states.values()]).mean(0) if source == AVERAGE
                           else states[source][name].clone())
    return state


def choose(rows: list[dict], guard: dict[str, float]) -> str | None:
    """The best-scoring candidate that meets every guard rail (marks the others' `rejected`); None if none does."""
    for row in rows:
        row["rejected"] = [] if math.isfinite(row["score"]) else ["non-finite score"]
        for name, minimum in guard.items():
            value = row["sets"].get(name)
            if value is None or not math.isfinite(value) or not math.isfinite(minimum):
                row["rejected"].append(f"{name} missing or non-finite")
            elif value < minimum:
                row["rejected"].append(f"{name} {value:.4f} < {minimum:g}")
    passing = [row for row in rows if not row["rejected"]]
    return max(passing, key=lambda row: row["score"])["label"] if passing else None


def search(recipe: Recipe, base: State, states: dict[str, State], evaluate) -> dict:
    """Score the references and every candidate with `evaluate(state) -> train.validate result`; pick one."""
    for state in states.values():
        require_compatible(base, state)
    vectors = {name: task_vector(base, state, recipe.fresh_heads) for name, state in states.items()}

    def row(label: str, state: State, **extra) -> dict:
        result = evaluate(state)
        out = {"label": label, "score": result["score"], "sets": {n: score(r) for n, r in result["val_sets"].items()},
               "validation": result, **extra}
        print(json.dumps({"label": label, "score": round(out["score"], 4), "sets": {n: round(s, 4) for n, s in out["sets"].items()}}), flush=True)
        return out

    references = [row("base", assemble(base, {}, states, recipe))] + [row(f"{name} alone", states[name]) for name in states]
    tried = [row(settings["label"], assemble(base, change(recipe, vectors, settings), states, recipe), settings=settings)
             for settings in candidates(recipe)]
    return {"references": references, "candidates": tried, "chosen": choose(tried, recipe.guard),
            "interference": {f"{a} vs {b}": interference(vectors[a], vectors[b]) for a, b in itertools.combinations(vectors, 2)},
            "relative_change": {name: relative_change(base, vector) for name, vector in vectors.items()}}


def used(recipe: Recipe, settings: dict) -> list[str]:
    """The ingredients that are really in a build: a copied head contributes even at zero body scale."""
    names = [item.name for item in recipe.ingredients]
    return [n for n in names if n in recipe.heads.values() or AVERAGE in recipe.heads.values()
            or (settings["lambda"] != 0 and (recipe.method == "ties" or settings["scales"][n] != 0))]


def lineage(run: Path, config: dict) -> list[tuple[Path, dict]]:
    """A run and the runs it continued (`train --init <their checkpoint>`), newest first, each with its settings."""
    chain = [(run, config)]
    while chain[-1][1].get("init") and len(chain) < 8:
        earlier = Path(chain[-1][1]["init"]).expanduser().parent
        record = earlier / "config.json"
        chain.append((earlier, json.loads(record.read_text()) if record.exists() else {}))
    return chain


def same_weights(a: Path, b: Path) -> bool:
    ours, theirs = torch.load(a, map_location="cpu"), torch.load(b, map_location="cpu")
    return set(ours) == set(theirs) and all(torch.equal(ours[k], theirs[k]) for k in ours)


def same_base(recipe: Recipe, run: Path, config: dict) -> bool | None:
    """Did the run in `run` start from the recipe's base? None when the run left no record. An ONNX base is matched
    by the run's warm-start path; a checkpoint base by the weights in the run's start.pt (written by train.py).
    A run that continued an earlier run is followed back to the run that began the chain; every link is checked
    (the later run's start.pt must hold the weights of the checkpoint it names)."""
    chain = lineage(run, config)
    for later, settings in chain[:-1]:
        named, start = Path(settings["init"]).expanduser(), later / "start.pt"
        if not named.exists() or not start.exists():
            return None
        if not same_weights(named, start):
            return False
        if named.resolve() == recipe.base.resolve():  # the base is itself a build we made: the chain ends there
            return True
    run, config = chain[-1]
    if recipe.base.suffix == ".onnx":
        start = config.get("warm_start")
        return Path(start).expanduser().resolve() == recipe.base.resolve() if start else None
    start = run / "start.pt"
    if not start.exists():
        return None
    return start.resolve() == recipe.base.resolve() or same_weights(recipe.base, start)


def provenance(recipe: Recipe) -> dict[str, dict]:
    """Where each ingredient came from: file hash, the data it was trained on, and whether its run started from
    this recipe's base (weight arithmetic is only meaningful between models with the same start)."""
    out = {}
    for item in recipe.ingredients:
        if item.outside:  # no run record: `outside.state` proves the family tie from the weights when it is loaded
            out[item.name] = {"checkpoint": str(item.checkpoint), "sha256": hashlib.sha256(item.checkpoint.read_bytes()).hexdigest(),
                              "trained_on": f"outside model {item.source or item.checkpoint.name}", "warm_start": None,
                              "same_base": None, "outside": True}
            continue
        config_path = item.checkpoint.parent / "config.json"
        config = json.loads(config_path.read_text()) if config_path.exists() else {}
        chain = lineage(item.checkpoint.parent, config)  # the data of every run in the chain is in the model
        data = [part.split("*")[0] for _, c in chain for part in (c.get("trained_on") or c.get("manifests") or "").split(",") if part]
        out[item.name] = {"checkpoint": str(item.checkpoint), "sha256": hashlib.sha256(item.checkpoint.read_bytes()).hexdigest(),
                          "trained_on": ",".join(dict.fromkeys(data)) or None,
                          "warm_start": next((c["warm_start"] for _, c in chain if c.get("warm_start")), None),
                          "same_base": same_base(recipe, item.checkpoint.parent, config)}
        if out[item.name]["same_base"] is False:
            raise ValueError(f"Ingredient {item.name} did not start from the recipe's base {recipe.base}")
    return out


def smart_turn_of(recipe: Recipe, sources: dict[str, dict]) -> Path | None:
    """The Smart Turn ONNX a build is compared with on the test sets: the base itself, or, for a checkpoint base,
    the warm start every ingredient's run recorded (None when they differ or left no record)."""
    if recipe.base.suffix == ".onnx":
        return recipe.base
    starts = {s.get("warm_start") for s in sources.values() if not s.get("outside")}
    return Path(starts.pop()).expanduser() if len(starts) == 1 and None not in starts else None


def markdown(recipe: Recipe, result: dict, sources: dict[str, dict]) -> str:
    sets = list(result["references"][0]["sets"])
    cut = lambda row, name: (row["validation"]["val_sets"][name].get("end_of_turn") or {}).get("false_cutoff_rate")
    cell = lambda row, name: f"{row['sets'][name]:.4f}" + (f" ({cut(row, name) * 100:.1f}%)" if cut(row, name) is not None else "")
    lines = [f"# Weight-space build: {recipe.name}", "",
             f"- Method: {recipe.method}; base: {recipe.base.name}; {len(result['candidates'])} candidates scored on validation, no training",
             f"- Chosen: **{result['chosen'] or 'none (no candidate met the guard rails)'}**"]
    if recipe.heads:
        lines.append("- Heads copied whole: " + ", ".join(f"{head} from {source}" for head, source in recipe.heads.items()))
    if recipe.guard:
        lines.append("- Guard rails (minimum set score): " + ", ".join(f"{k} ≥ {v:g}" for k, v in recipe.guard.items()))
    lines += ["", "## Ingredients", "", "| Name | Checkpoint | Trained on | Same base | SHA-256 |", "|---|---|---|---|---|"]
    for name, s in sources.items():
        same = {True: "yes", False: "no", None: "not recorded"}[s["same_base"]]
        if s.get("distance_from_base") is not None:
            same += f" (weights {s['distance_from_base']:.2%} from the base)"
        lines.append(f"| {name} | {s['checkpoint']} | {s['trained_on'] or 'not recorded'} | {same} | {s['sha256'][:12]} |")
    lines += ["", "## Candidates", "",
              "Score: mean over validation sets of the set score (mean AUROC of the heads the set labels). In brackets: "
              "end-of-turn false cut-offs at 90% of turn ends caught. References are scored for context and are never chosen.", "",
              "| | Setting | Score | " + " | ".join(sets) + " | Guard |", "|---|---|---|" + "---|" * (len(sets) + 1)]
    for kind, rows in (("reference", result["references"]), ("candidate", sorted(result["candidates"], key=lambda r: -r["score"]))):
        for row in rows:
            mark = "**chosen**" if row["label"] == result["chosen"] and kind == "candidate" else kind
            guard = "; ".join(row.get("rejected", [])) or ("ok" if kind == "candidate" and recipe.guard else "")
            lines.append(f"| {mark} | {row['label']} | {row['score']:.4f} | " + " | ".join(cell(row, n) for n in sets) + f" | {guard} |")
    if result["interference"]:
        lines += ["", "## Do the ingredients conflict?", "",
                  "Cosine near 0: unrelated changes that should add cleanly. Negative: they pull the same weights opposite "
                  "ways. Sign conflict: among the weights that matter to both, the share where they disagree on direction.", "",
                  "| Pair | Cosine | Sign conflict | Weights important to both |", "|---|---|---|---|"]
        pct = lambda v: "–" if v is None else f"{v * 100:.1f}%"
        for pair, r in result["interference"].items():
            cosine = "–" if r["cosine"] is None else f"{r['cosine']:+.3f}"  # None: one ingredient equals the base
            lines.append(f"| {pair} | {cosine} | {pct(r['sign_conflict'])} | {pct(r['weights_important_to_both'])} |")
    names = list(result["relative_change"])
    lines += ["", "## Where each ingredient changed the model", "", "Size of the change relative to the base's weights, per part.", "",
              "| Part | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for group in result["relative_change"][names[0]]:
        lines.append(f"| {group} | " + " | ".join(f"{result['relative_change'][n].get(group, 0) * 100:.2f}%" for n in names) + " |")
    return "\n".join(lines) + "\n"


def load_base(path: Path, complete_head: bool) -> State:
    if path.suffix == ".onnx":
        model = CuewiseNet(complete_head=complete_head)
        load_smart_turn(model, path)
        return model.state_dict()
    return torch.load(path, map_location="cpu")


def cached(loaders: dict[str, DataLoader], budget_gb: float = 3.0) -> dict:
    """Validation inputs are the same for every candidate, so read and featurise them once when they fit in memory."""
    size = sum(len(loader.dataset) for loader in loaders.values()) * N_MELS * N_FRAMES * 4 / 1e9
    if size > budget_gb:
        print(f"validation features need {size:.1f} GB (> {budget_gb:g} GB): reading them again for every candidate", flush=True)
        return loaders
    return {name: list(loader) for name, loader in loaders.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("recipe")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--no-test", action="store_true", help="choose on validation only; do not look at the test sets")
    args = parser.parse_args()

    recipe = load_recipe(args.recipe)
    device = pick_device(args.device)
    sources = provenance(recipe)
    states = {item.name: torch.load(item.checkpoint, map_location="cpu") for item in recipe.ingredients if not item.outside}
    with_complete = {name: any(k.startswith("complete_head.") for k in state) for name, state in states.items()}
    if len(set(with_complete.values())) > 1:
        raise ValueError(f"Ingredients must have the same heads; the complete head is present in {with_complete}")
    complete_head = next(iter(with_complete.values()), False)
    base = load_base(recipe.base, complete_head)
    for item in recipe.ingredients:
        if item.outside:
            states[item.name], distance = outside.state(item.checkpoint, base)
            sources[item.name].update(same_base=True, distance_from_base=distance)
    states = {item.name: states[item.name] for item in recipe.ingredients}  # in the recipe's order
    for name, state in states.items():
        if set(state) != set(base):
            raise ValueError(f"Ingredient {name} and the base have different tensors: {sorted(set(state) ^ set(base))[:5]}")

        require_compatible(base, state)

    sets = val_sets(parse_manifests(recipe.validate), recipe.data_dir, recipe.limit)
    guard = SplitGuard(r for ds in sets.values() for r in ds.records)
    for item in recipe.ingredients:
        if not item.outside:
            guard.checkpoint(item.checkpoint)
        else:
            print(f"{item.name}: outside training data not independently verified", flush=True)
    missing = set(recipe.guard) - set(sets)
    if missing:
        raise ValueError(f"[guard] names sets that are not validated: {', '.join(sorted(missing))}")
    loaders = cached({name: DataLoader(ds, batch_size=recipe.batch, num_workers=args.workers, collate_fn=collate)
                      for name, ds in sets.items()})
    model = net_for(base).to(device)

    def evaluate(state: State) -> dict:
        model.load_state_dict(state)
        return validate(model, loaders, device)

    began = time.time()
    result = search(recipe, base, states, evaluate)
    recipe.out.mkdir(parents=True, exist_ok=True)
    recipe_sha = hashlib.sha256(Path(args.recipe).read_bytes()).hexdigest()
    (recipe.out / "merge.json").write_text(json.dumps({"recipe": recipe.name, "recipe_sha256": recipe_sha, "method": recipe.method,
                                                       "ingredients": sources, "seconds": round(time.time() - began), **result}, indent=2))
    (recipe.out / "merge.md").write_text(markdown(recipe, result, sources))
    print(markdown(recipe, result, sources), flush=True)
    if result["chosen"] is None:
        sys.exit("No candidate met the guard rails; nothing was saved or tested.")

    best = next(row for row in result["candidates"] if row["label"] == result["chosen"])
    smart_turn = smart_turn_of(recipe, sources)
    vectors = {name: task_vector(base, state, recipe.fresh_heads) for name, state in states.items()}
    torch.save(assemble(base, change(recipe, vectors, best["settings"]), states, recipe), recipe.out / "best.pt")
    included = [i for i in recipe.ingredients if i.name in used(recipe, best["settings"])]
    if included and not any(i.outside for i in included):
        sources_used = set().union(*(training_sources(i.checkpoint) for i in included))
        if recipe.base.name not in ("start.pt", "open-start.pt") and recipe.base.suffix == ".pt":
            sources_used |= training_sources(recipe.base)
        record_sources(recipe.out / "best.pt", sources_used)
    trained_on = sorted({part for name in used(recipe, best["settings"]) for part in (sources[name]["trained_on"] or "").split(",") if part})
    (recipe.out / "config.json").write_text(json.dumps({
        "manifests": recipe.validate, "data_dir": str(recipe.data_dir), "warm_start": str(smart_turn or recipe.base), "batch": recipe.batch,
        "epochs": 1, "device": str(device), "complete_from": "", "val_sets": {name: len(ds) for name, ds in sets.items()},
        "val_examples": sum(map(len, sets.values())), "trained_on": ",".join(trained_on),
        "merge": {"recipe": recipe.name, "method": recipe.method, "chosen": result["chosen"], "settings": best["settings"],
                  "ingredients": {name: sources[name]["checkpoint"] for name in used(recipe, best["settings"])},
                  "heads": recipe.heads}}, indent=2))
    # the standard report reads these as "start" (row 0: the base) and "result" (row 1: the chosen build)
    rows = [{"epoch": 0, "step": 0, **result["references"][0]["validation"]}, {"epoch": 1, "step": 0, **best["validation"]}]
    (recipe.out / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    if recipe.test_sets and not args.no_test and smart_turn is None:
        print("test comparison skipped: the ingredients' runs do not record one Smart Turn warm start to compare with", flush=True)
    elif recipe.test_sets and not args.no_test:
        with open(recipe.out.parent / "test-ledger.jsonl", "a") as ledger:  # every look at the test sets is on record
            ledger.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "run": recipe.out.name, "recipe_sha256": recipe_sha,
                                     "chosen": result["chosen"], "sets": recipe.test_sets}) + "\n")
        from .compare import run_comparison
        run_comparison(recipe.out, "best.pt", recipe.test_sets, "test", recipe.manifest_root, device, args.workers)
    print(run_report.markdown(run_report.write(recipe.out)), flush=True)


if __name__ == "__main__":
    main()
