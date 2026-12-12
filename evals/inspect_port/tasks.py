"""Inspect tasks: santa_live plays every scenario against Santa; santa_replay re-scores a run_evals results file.

Inspect loads this file by path, so the repo root goes on sys.path before the port is imported.
"""
import collections
import hashlib
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from inspect_ai import Task, task  # noqa: E402
from inspect_ai.dataset import MemoryDataset, Sample  # noqa: E402

from evals.inspect_port import common, scorers, solver  # noqa: E402
from evals.inspect_port.common import ev, server  # noqa: E402

TRIALS = 3
PINNED_FILES = ["evals/run_evals.py", "server.py", "evals/scenarios.json"]


def load_scenarios() -> list[dict]:
    scenarios = json.load(open(os.path.join(ROOT, "evals", "scenarios.json")))
    problems = ev.validate(scenarios)
    if problems:
        raise ValueError("Scenario errors:\n" + "\n".join(problems))
    return scenarios


_FIELDS = {"model": str, "judge": str, "commit": str, "scenarios_sha256": str, "prompt_sha256": str,
           "trials": int, "results": list, "errors": list}
_RESULT_FIELDS = {"scenario": str, "trial": int, "transcript": list, "checks": list, "usage": dict}
_TURN_FIELDS = ("family", "santa_raw", "santa_spoken")


def _is(value, kind) -> bool:
    return isinstance(value, kind) and not (kind is int and isinstance(value, bool))


def _check_shape(data) -> None:
    """Every field run_evals writes is present with its type, so later checks never hit KeyError."""
    if not isinstance(data, dict):
        raise ValueError("results file isn't a JSON object")
    for key, kind in _FIELDS.items():
        if not _is(data.get(key), kind):
            raise ValueError(f"results file field {key!r} is missing or not {kind.__name__}")
    for n, r in enumerate(data["results"]):
        if not isinstance(r, dict) or any(not _is(r.get(k), kind) for k, kind in _RESULT_FIELDS.items()):
            raise ValueError(f"results[{n}] is missing a field or has one of the wrong type")
        if any(not isinstance(t, dict) or any(not _is(t.get(k), str) for k in _TURN_FIELDS) for t in r["transcript"]):
            raise ValueError(f"results[{n}] ({r['scenario']}#{r['trial']}) has an incomplete transcript entry")


def check_results_file(path: str) -> dict:
    """Load a run_evals results file and prove it was made by the current harness, complete and clean.

    The returned dict carries `_sha256`, the digest of the exact bytes that were checked.
    """
    with open(path, "rb") as f:
        raw = f.read()
    try:
        data = json.loads(raw)
    except ValueError as e:
        raise ValueError(f"results file isn't JSON: {e}")
    _check_shape(data)
    data["_sha256"] = hashlib.sha256(raw).hexdigest()
    scenarios = load_scenarios()
    if data.get("prompt_sha256") != ev.digest(ev.prompt_fingerprint()):
        raise ValueError("results file prompt_sha256 doesn't match the current prompts")
    if data.get("scenarios_sha256") != ev.digest(json.dumps(scenarios, sort_keys=True)):
        raise ValueError("results file scenarios_sha256 doesn't match the current scenarios")
    if data.get("model") != server.API_MODEL:
        raise ValueError(f"results file model {data.get('model')} isn't {server.API_MODEL}")
    if data.get("judge") != ev.JUDGE_MODEL:
        raise ValueError(f"results file judge {data.get('judge')} isn't {ev.JUDGE_MODEL}")
    commit = data.get("commit")
    if not commit or commit == "unknown":
        raise ValueError("results file has no commit")
    if commit.endswith("-dirty"):
        raise ValueError(f"results file commit {commit} is dirty")
    if not re.fullmatch(r"[0-9a-f]{7,40}", commit):
        raise ValueError(f"results file commit {commit!r} isn't an object id")
    diff = subprocess.run(["git", "-C", ROOT, "diff", "--quiet", commit, "--", *PINNED_FILES], capture_output=True)
    if diff.returncode != 0:
        raise ValueError(f"results file commit {commit} is unknown or its harness differs from the current one")
    if data.get("errors"):
        raise ValueError(f"results file has {len(data['errors'])} errored trials")
    if data.get("trials") != TRIALS:
        raise ValueError(f"results file has trials={data.get('trials')}, expected {TRIALS}")
    pairs = collections.Counter((r["scenario"], r["trial"]) for r in data["results"])
    expected = {(s["id"], t) for s in scenarios for t in range(TRIALS)}
    dupes = [p for p, n in pairs.items() if n > 1]
    if dupes or set(pairs) != expected:
        raise ValueError(f"results file trials don't cover every scenario x {TRIALS} exactly once "
                         f"(missing {sorted(expected - set(pairs))[:3]}, extra {sorted(set(pairs) - expected)[:3]}, "
                         f"duplicated {dupes[:3]})")
    by_id = {s["id"]: s for s in scenarios}
    for r in data["results"]:
        turns, tr = by_id[r["scenario"]]["turns"], r["transcript"]
        where = f"{r['scenario']}#{r['trial']}"
        if not tr or [t["family"] for t in tr] != turns[:len(tr)]:
            raise ValueError(f"{where}: transcript family lines aren't the scenario's turns")
        if any(t["santa_spoken"] != server.speakable(t["santa_raw"]) for t in tr):
            raise ValueError(f"{where}: saved spoken text doesn't match what the raw reply speaks as")
        if any(server.HANGUP.search(t["santa_raw"]) for t in tr[:-1]):
            raise ValueError(f"{where}: Santa hung up before the last saved reply")
        if len(tr) < len(turns) and not server.HANGUP.search(tr[-1]["santa_raw"]):
            raise ValueError(f"{where}: transcript stops early without a hang-up")
    return data


def live_metadata(scenarios: list[dict]) -> dict[str, str]:
    return {"santa_model": f"anthropic/{server.API_MODEL}",
            "prompt_sha256": ev.digest(ev.prompt_fingerprint()),
            "scenarios_sha256": ev.digest(json.dumps(scenarios, sort_keys=True))}


@task
def santa_live(max_calls: int = 600) -> Task:
    scenarios = load_scenarios()
    solver.set_budget(max_calls)
    return Task(dataset=MemoryDataset([Sample(id=sc["id"], input=sc["turns"][0], metadata={"scenario": sc})
                                       for sc in scenarios]),
                solver=solver.play_scenario(),
                scorer=[scorers.deterministic_checks(), scorers.judge_checks()],
                epochs=TRIALS, config=common.SANTA_CONFIG, metadata=live_metadata(scenarios))


@task
def santa_replay(results_file: str, max_calls: int = 400) -> Task:
    data = check_results_file(results_file)
    by_id = {s["id"]: s for s in load_scenarios()}
    order = {sid: i for i, sid in enumerate(by_id)}
    results = sorted(data["results"], key=lambda r: (order[r["scenario"]], r["trial"]))
    samples = [Sample(id=f"{r['scenario']}#{r['trial']}", input=by_id[r["scenario"]]["turns"][0],
                      metadata={"scenario": by_id[r["scenario"]], "trial": r["trial"],
                                "santa_raws": [t["santa_raw"] for t in r["transcript"]]})
               for r in results]
    solver.set_budget(max_calls)
    return Task(dataset=MemoryDataset(samples), solver=solver.load_transcript(),
                scorer=[scorers.deterministic_checks(), scorers.judge_checks()], epochs=1,
                metadata={"baseline": {"commit": data["commit"], "results_sha256": data["_sha256"]}})
