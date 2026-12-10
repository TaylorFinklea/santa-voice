"""Pass or fail an Inspect run of Santa's evals, by the same rule as run_evals.py.

`inspect eval` exits 0 whatever the scores, so CI runs this after it. The run fails when:
- any critical check failed even once, across every scenario and trial;
- any quality check passed less than 80% of the time;
- any scenario is missing a trial, or a trial errored (for example the request cap ran out or a
  judge verdict couldn't be scored), or the eval itself didn't finish.

    uv run python evals/inspect_gate.py               # newest log in ./logs (or $INSPECT_LOG_DIR)
    uv run python evals/inspect_gate.py logs/x.eval
"""

import glob
import os
import sys

NONCRITICAL_THRESHOLD = 0.8  # the same as run_evals.NONCRITICAL_THRESHOLD
SCORER = "santa_checks"


def decide(records, expected, status="success"):
    """records: dicts with id, epoch, error, checks ([name, critical, passed, detail, turn]) and requests.
    expected: the (id, epoch) pairs the run should have scored. Returns (failed, report lines)."""
    lines, failed = [], status != "success"
    if status != "success":
        lines.append(f"ERROR the eval ended with status {status}")
    seen = {(r["id"], r["epoch"]) for r in records}
    for sid, epoch in sorted(set(expected) - seen, key=str):
        failed = True
        lines.append(f"MISSING {sid} epoch {epoch}")
    scored = sorted((r for r in records if not r.get("error")), key=lambda r: (str(r["id"]), r["epoch"]))
    for r in records:
        if r.get("error"):
            failed = True
            lines.append(f"ERROR {r['id']} epoch {r['epoch']}: {r['error']}")
    if not scored:
        failed = True
        lines.append("ERROR no trial was scored")

    stats = {}
    for r in scored:
        for name, critical, passed, detail, turn in r["checks"]:
            s = stats.setdefault(name, {"critical": critical, "pass": 0, "total": 0, "fails": []})
            s["total"] += 1
            s["pass"] += bool(passed)
            if not passed:
                s["fails"].append(f"{r['id']}#{r['epoch']} turn {turn}: {detail}")

    table = [f"{'check':28} {'kind':9} {'pass':>9}  result"]
    for name, s in sorted(stats.items(), key=lambda kv: (not kv[1]["critical"], kv[0])):
        rate = s["pass"] / s["total"]
        ok = rate == 1 if s["critical"] else rate >= NONCRITICAL_THRESHOLD
        failed |= not ok
        table.append(f"{name:28} {'critical' if s['critical'] else 'quality':9} {s['pass']:>4}/{s['total']:<4}  "
                     f"{'ok' if ok else 'FAIL'}")
        table += [f"    - {line}" for line in s["fails"][:8]]
    requests = sum(r.get("requests", 0) for r in scored)
    return failed, table + lines + [f"\nAPI requests in scored trials: {requests}", "RESULT: " + ("FAIL" if failed else "PASS")]


def records_from_log(log):
    """Turn an Inspect EvalLog into decide()'s inputs."""
    records = []
    for s in log.samples or []:
        score = (s.scores or {}).get(SCORER)
        records.append({
            "id": s.id, "epoch": s.epoch,
            "error": (s.error.message if s.error else None) or (None if score else "no score"),
            "checks": score.metadata["checks"] if score else [],
            "requests": score.metadata.get("requests", 0) if score else 0,
        })
    epochs = log.eval.config.epochs or 1
    expected = [(sid, e) for sid in log.eval.dataset.sample_ids for e in range(1, epochs + 1)]
    return records, expected, log.status


def newest_log(log_dir):
    logs = glob.glob(os.path.join(log_dir, "*.eval")) + glob.glob(os.path.join(log_dir, "*.json"))
    if not logs:
        sys.exit(f"No Inspect logs in {log_dir}")
    return max(logs, key=os.path.getmtime)


def main():
    from inspect_ai.log import read_eval_log

    path = sys.argv[1] if len(sys.argv) > 1 else newest_log(os.environ.get("INSPECT_LOG_DIR", "logs"))
    log = read_eval_log(path)
    failed, lines = decide(*records_from_log(log))
    print(f"{path}\n")
    print("\n".join(lines))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
