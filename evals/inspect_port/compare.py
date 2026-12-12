"""Compare the Inspect port with the original harness: verdict agreement, the re-judge noise floor, cost, attempts.

    uv run python -m evals.inspect_port.compare rejudge RESULTS.json OUT.json [--max-calls N]
    uv run python -m evals.inspect_port.compare summary LOG.eval
    uv run python -m evals.inspect_port.compare report RESULTS.json REJUDGE.json REPLAY.eval
"""
import argparse
import concurrent.futures as cf
import json
import os
import sys
import tempfile
import threading
from collections import defaultdict
from types import SimpleNamespace

from evals.inspect_port import common, oracle, scorers, tasks
from evals.inspect_port.common import ev

Key = tuple[str, int, int, str]  # scenario, trial, turn, check


def _unique(pairs, where: str) -> dict:
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"{where}: duplicate verdict {key}")
        out[key] = value
    return out


# ---- baseline and loaders ----

def _verdict(value, where: str) -> bool:
    if not isinstance(value, bool):  # the original judge() accepts only a JSON boolean
        raise ValueError(f"{where}: verdict {value!r} isn't a boolean")
    return value


def baseline_id(results_file: str) -> dict:
    data = tasks.check_results_file(results_file)
    return {"commit": data["commit"], "results_sha256": data["_sha256"]}


def load_original(results_file: str) -> dict[Key, bool]:
    data = tasks.check_results_file(results_file)
    return _unique((((r["scenario"], r["trial"], turn, name), _verdict(passed, results_file))
                    for r in data["results"] for name, _, passed, _, turn in r["checks"]), results_file)


def load_rejudge(path: str, baseline: dict | None = None) -> dict[Key, bool]:
    data = json.load(open(path))
    if data.get("complete") is not True:
        raise ValueError(f"{path}: re-judge run is incomplete")
    if baseline is not None and data.get("baseline") != baseline:
        raise ValueError(f"{path}: re-judged a different baseline ({data.get('baseline')})")
    bad = sorted({v[3] for v in data["verdicts"]} - set(ev.JUDGES))
    if bad:
        raise ValueError(f"{path}: re-judge holds rows for checks that aren't judges: {bad}")
    return _unique((((s, t, turn, name), _verdict(p, path)) for s, t, turn, name, p, _ in data["verdicts"]), path)


def expected_samples(mode: str) -> set[tuple[str, int]]:
    """(sample id, epoch) for a complete run: replay has scenario#trial at epoch 1, live every scenario x 3 epochs."""
    ids = [s["id"] for s in tasks.load_scenarios()]
    if mode == "replay":
        return {(f"{sid}#{t}", 1) for sid in ids for t in range(tasks.TRIALS)}
    return {(sid, e) for sid in ids for e in range(1, tasks.TRIALS + 1)}


def _role_model(log, role: str) -> str | None:
    cfg = (log.eval.model_roles or {}).get(role)
    cfg = cfg[0] if isinstance(cfg, list) else cfg
    return getattr(cfg, "model", None)


def _read_complete_log(log_path: str, expected: set[tuple[str, int]] | None, grader: str | None):
    from inspect_ai.log import read_eval_log
    log = read_eval_log(log_path)
    if log.status != "success":
        raise ValueError(f"{log_path}: eval status is {log.status}")
    if grader is not None and _role_model(log, "grader") != grader:
        raise ValueError(f"{log_path}: graded by {_role_model(log, 'grader')}, not the grader {grader}")
    samples = log.samples or []
    replay = any("#" in str(s.id) for s in samples)
    if expected is None:
        expected = expected_samples("replay" if replay else "live")
    got = [(str(s.id), s.epoch) for s in samples]
    if len(got) != len(set(got)) or set(got) != expected:
        raise ValueError(f"{log_path}: samples don't match a complete run ({len(got)} found, {len(expected)} expected; "
                         f"missing {sorted(expected - set(got))[:3]}, extra {sorted(set(got) - expected)[:3]})")
    if not replay:
        current = tasks.live_metadata(tasks.load_scenarios())
        if log.eval.model != current["santa_model"]:
            raise ValueError(f"{log_path}: model {log.eval.model} isn't {current['santa_model']}")
        for field in ("prompt_sha256", "scenarios_sha256"):
            if (log.eval.metadata or {}).get(field) != current[field]:
                raise ValueError(f"{log_path}: {field} is missing or stale")
    for s in samples:
        where = f"{log_path}: sample {s.id} epoch {s.epoch}"
        if s.error or s.limit or getattr(s, "invalidation", None):
            raise ValueError(f"{where} has an error, hit a limit, or was invalidated")
        if set(s.scores or {}) != {"deterministic_checks", "judge_checks"}:
            raise ValueError(f"{where} is missing a score")
        for scorer in ("deterministic_checks", "judge_checks"):
            verdicts = (s.scores[scorer].metadata or {}).get("verdicts")
            if not isinstance(verdicts, list) or not verdicts:
                raise ValueError(f"{where}: {scorer} has no verdicts")
            for v in verdicts:
                if not (isinstance(v, list) and len(v) == 5 and isinstance(v[0], str) and isinstance(v[4], int)):
                    raise ValueError(f"{where}: malformed verdict {v!r}")
                _verdict(v[2], where)
        # the verdicts must be exactly the ones the played call calls for: same checks, criticality and turns
        sc, turns = s.metadata["scenario"], (s.store or {}).get("turns")
        if not isinstance(turns, list) or not turns:
            raise ValueError(f"{where}: the played call isn't in the sample store")
        want = {"deterministic_checks": [(n, c, t) for n, c, _, _, t in
                                         scorers.turn_verdicts(sc, turns) + scorers.call_verdicts(sc, turns)],
                "judge_checks": [(n, c, t) for n, c, t, _, _ in scorers.judge_requests(sc, turns)]}
        for scorer, expected_rows in want.items():
            got_rows = [(n, c, t) for n, c, _, _, t in s.scores[scorer].metadata["verdicts"]]
            if got_rows != expected_rows:
                raise ValueError(f"{where}: {scorer} verdicts don't match the played call")
    return log


def load_inspect(log_path: str, expected: set[tuple[str, int]] | None = None, baseline: dict | None = None,
                 grader: str | None = None) -> dict[Key, bool]:
    """Every verdict in a complete log. Replay samples are keyed by their scenario#trial id; live by epoch - 1."""
    log = _read_complete_log(log_path, expected, grader)
    if baseline is not None and (log.eval.metadata or {}).get("baseline") != baseline:
        raise ValueError(f"{log_path}: scored a different baseline ({(log.eval.metadata or {}).get('baseline')})")
    pairs = []
    for s in log.samples:
        sid = str(s.id)
        scenario, trial = (sid.split("#")[0], int(sid.split("#")[1])) if "#" in sid else (sid, s.epoch - 1)
        for scorer in ("deterministic_checks", "judge_checks"):
            for name, _, passed, _, turn in s.scores[scorer].metadata["verdicts"]:
                pairs.append(((scenario, trial, turn, name), passed))
    return _unique(pairs, log_path)


def attempts(log_path: str) -> dict[str, dict[str, int]]:
    """Per model: logical calls and attempts.

    Inspect 0.3.297 writes one ModelEvent per attempt (a retried call leaves several) and never fills
    ModelEvent.retries, so attempts are the events; logical calls are what the call needed: one Santa
    reply per played turn, one judge call per judge verdict. Meant for complete logs (the report loads
    them through load_inspect first); a failed sample's unfinished calls aren't counted.
    """
    from inspect_ai.log import read_eval_log
    out: dict[str, dict[str, int]] = defaultdict(lambda: {"calls": 0, "attempts": 0})
    for s in read_eval_log(log_path).samples or []:
        by_role: dict[str | None, str] = {}
        for e in s.events:
            if getattr(e, "event", None) == "model":
                out[e.model]["attempts"] += 1
                by_role[e.role] = e.model
        judge = (s.scores or {}).get("judge_checks")
        if "grader" in by_role and judge is not None:
            out[by_role["grader"]]["calls"] += len(judge.metadata.get("verdicts", []))
        if None in by_role:
            out[by_role[None]]["calls"] += len((s.store or {}).get("turns") or [])
    return dict(out)


# ---- agreement ----

def check_sets(*sources: dict[Key, bool]) -> tuple[set[str], set[str]]:
    """(deterministic, judge) check names found on any side, so a check missing from one side is an error, not a gap."""
    names = {key[3] for src in sources for key in src}
    return names - set(ev.JUDGES), names & set(ev.JUDGES)


def agreement(a: dict[Key, bool], b: dict[Key, bool], checks: set[str]) -> dict[str, dict]:
    if not checks:
        raise ValueError("no checks to compare")
    ka, kb = {x for x in a if x[3] in checks}, {x for x in b if x[3] in checks}
    if ka != kb:
        raise ValueError(f"verdict keys differ: {len(ka - kb)} only in the first, {len(kb - ka)} only in the second "
                         f"(e.g. {sorted(ka ^ kb)[:3]})")
    out = {}
    for check in sorted(checks):
        keys = [x for x in ka if x[3] == check]
        n = len(keys)
        disagree = sum(a[x] != b[x] for x in keys)
        po = 1 - disagree / n
        pa, pb = sum(a[x] for x in keys) / n, sum(b[x] for x in keys) / n
        pe = pa * pb + (1 - pa) * (1 - pb)
        kappa = (po - pe) / (1 - pe) if pe < 1 else (1.0 if po == 1 else 0.0)
        either_fail = [x for x in keys if not a[x] or not b[x]]
        fail_agree = sum(not a[x] and not b[x] for x in either_fail) / len(either_fail) if either_fail else None
        out[check] = {"n": n, "disagree": disagree, "raw": po, "kappa": kappa, "fail_agreement": fail_agree}
    return out


def faithful(io: dict[str, dict], oo: dict[str, dict]) -> dict[str, bool | None]:
    """Per judge: Inspect-vs-original disagreements within 1.5x the original's own re-judge disagreements + 1."""
    return {c: None if r["n"] < 10 else r["disagree"] <= 1.5 * oo[c]["disagree"] + 1 for c, r in io.items()}


# ---- summary (run_evals' table and gate, from an Inspect log) ----

def summary(log_path: str, expected: set[tuple[str, int]] | None = None, grader: str | None = None) -> bool:
    log = _read_complete_log(log_path, expected, grader)
    stats: dict[str, dict] = {}
    for s in log.samples:
        for scorer in ("deterministic_checks", "judge_checks"):
            for name, critical, passed, _, _ in s.scores[scorer].metadata["verdicts"]:
                st = stats.setdefault(name, {"critical": critical, "pass": 0, "total": 0})
                st["total"] += 1
                st["pass"] += bool(passed)
    failed = not stats
    print(f"{'check':28} {'kind':9} {'pass':>9}  result")
    for name, st in sorted(stats.items(), key=lambda kv: (not kv[1]["critical"], kv[0])):
        rate = st["pass"] / st["total"]
        ok = rate == 1 if st["critical"] else rate >= ev.NONCRITICAL_THRESHOLD
        failed |= not ok
        print(f"{name:28} {'critical' if st['critical'] else 'quality':9} {st['pass']:>4}/{st['total']:<4}  "
              f"{'ok' if ok else 'FAIL'}")
    print("RESULT:", "FAIL" if failed else "PASS")
    return not failed


# ---- cost ----

def price(usage: dict[str, tuple[int, int, int, int]]) -> float:
    return sum(common.usd(m, input_tokens=i, output_tokens=o, cache_read=cr, cache_write=cw)
               for m, (i, o, cr, cw) in usage.items())


def cost(source: str) -> float:
    """Dollars for a run_evals results file (at Sonnet rates: an upper bound), a re-judge file, or an Inspect log."""
    data = None
    if source.endswith(".json"):
        data = json.load(open(source))
    if isinstance(data, dict) and "verdicts" in data and "baseline" in data:
        return price({m: tuple(u) for m, u in data["usage"].items()}) + data.get("forfeited_usd", 0.0)
    if isinstance(data, dict) and "prompt_sha256" in data:  # run_evals writes this; Inspect logs don't
        tok_in = sum(r["usage"]["input"] for r in data["results"])
        tok_out = sum(r["usage"]["output"] for r in data["results"])
        return price({ev.JUDGE_MODEL: (tok_in, tok_out, 0, 0)})
    from inspect_ai.log import read_eval_log
    usage = read_eval_log(source, header_only=True).stats.model_usage
    return price({m: (u.input_tokens, u.output_tokens, u.input_tokens_cache_read or 0, u.input_tokens_cache_write or 0)
                  for m, u in usage.items()})


# ---- re-judge: the original judge() on the original transcripts, for the noise floor ----

def _refuse_overrides() -> None:
    for var in ("SANTA_API_MODEL", "SANTA_JUDGE_MODEL"):
        if var in os.environ:
            sys.exit(f"{var} is set; unset it so the re-judge uses the baseline's judge")


def _write(path: str, data: dict) -> None:
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(path)), suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(data, f, indent=1)
    os.replace(tmp, path)


def rejudge(results_file: str, out: str, max_calls: int = 400, client=None) -> None:
    _refuse_overrides()
    from evals.inspect_port import run
    if os.path.exists(out):
        raise ValueError(f"{out} exists; re-judge output must be a new file")
    same = lambda p: os.path.realpath(p).casefold()  # noqa: E731 -- macOS disks are case-insensitive
    if same(out) in {same(results_file), same(run.LEDGER)}:
        raise ValueError(f"{out} is the baseline or the spend ledger")
    data = tasks.check_results_file(results_file)
    base = {"commit": data["commit"], "results_sha256": data["_sha256"]}
    if client is None:
        import anthropic
        key = os.environ.get("ANTHROPIC_API_KEY") or run.keychain_key()
        if not key:
            sys.exit("No Anthropic key: set ANTHROPIC_API_KEY or save one in the app.")
        client = anthropic.Anthropic(api_key=key, max_retries=0, timeout=60)  # as run_evals builds it

    lock = threading.RLock()
    stop = threading.Event()
    usage: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0])
    forfeited = [0.0]
    verdicts: list[list] = []
    inner = client.messages.create

    def save(complete: bool) -> None:
        with lock:
            _write(out, {"baseline": base, "complete": complete, "verdicts": verdicts, "usage": dict(usage),
                         "forfeited_usd": forfeited[0]})

    def charged_create(**kw):  # every attempt is reserved and charged, even one judge() can't parse
        if stop.is_set():
            raise RuntimeError("re-judge stopped after an earlier failure")
        held = common.GUARD.reserve(kw["model"], max_out=kw.get("max_tokens", 1000), est_in=6000, attempts=1)
        try:
            r = inner(**kw)
        except BaseException:
            common.GUARD.forfeit(held)  # it may have been sent and billed
            with lock:
                forfeited[0] += held
                save(False)
            raise
        common.GUARD.charge(kw["model"], r.usage, reserved=held)
        u = r.usage
        with lock:
            row = usage[kw["model"]]
            row[0] += u.input_tokens
            row[1] += u.output_tokens
            row[2] += getattr(u, "cache_read_input_tokens", 0) or 0
            row[3] += getattr(u, "cache_creation_input_tokens", 0) or 0
            save(False)
        return r

    wrapped = SimpleNamespace(messages=SimpleNamespace(create=charged_create))
    budget = ev.Budget(max_calls)
    by_id = {s["id"]: s for s in tasks.load_scenarios()}
    jobs = [(r["scenario"], r["trial"], j) for r in data["results"]
            for j in oracle.plan_trial(by_id[r["scenario"]], [t["santa_raw"] for t in r["transcript"]]).judges]

    def one(job):
        if stop.is_set():
            return
        scenario, trial, j = job
        try:
            passed, reason, _ = ev.judge(wrapped, budget, j.name, j.context, j.reply)
            with lock:
                verdicts.append([scenario, trial, j.turn, j.name, passed, reason])
                save(False)
        except BaseException:
            stop.set()  # before this worker can pick up another job
            raise

    save(False)
    ex = cf.ThreadPoolExecutor(4)
    try:
        for f in cf.as_completed([ex.submit(one, job) for job in jobs]):
            f.result()  # the first failure stops the run, leaving complete=false
    except BaseException:
        stop.set()
        ex.shutdown(wait=True, cancel_futures=True)
        raise
    ex.shutdown(wait=True)
    save(True)


def report(results_file: str, rejudge_file: str, replay_log: str, grader: str = f"anthropic/{ev.JUDGE_MODEL}") -> bool:
    """Print the comparison and return the faithfulness gate: deterministic agreement 100%, every eligible judge faithful."""
    base = baseline_id(results_file)
    orig = load_original(results_file)
    ins = load_inspect(replay_log, baseline=base, grader=grader)
    again = load_rejudge(rejudge_file, baseline=base)
    det, judges = check_sets(orig, ins, again)
    det_agree = agreement(ins, orig, det)
    io, oo = agreement(ins, orig, judges), agreement(again, orig, judges)
    fair = faithful(io, oo)
    det_ok = all(r["disagree"] == 0 for r in det_agree.values())
    passed = det_ok and all(v is not False for v in fair.values())
    print("Deterministic checks, Inspect vs original:",
          "all agree" if det_ok else {c: r["disagree"] for c, r in det_agree.items() if r["disagree"]})
    print(f"\n{'judge':24} {'n':>4} {'I-vs-O':>7} {'O-vs-O':>7} {'kappa':>6} {'fail-agr':>8}  faithful")
    for c in sorted(io):
        fa = io[c]["fail_agreement"]
        print(f"{c:24} {io[c]['n']:>4} {io[c]['disagree']:>7} {oo[c]['disagree']:>7} {io[c]['kappa']:>6.2f} "
              f"{'-' if fa is None else f'{fa:.2f}':>8}  {fair[c]}")
    print(json.dumps({"deterministic": det_agree, "inspect_vs_original": io, "original_vs_original": oo,
                      "faithful": fair, "cost": {"baseline_upper_bound": cost(results_file),
                                                 "rejudge": cost(rejudge_file), "replay": cost(replay_log)},
                      "attempts": attempts(replay_log)}, indent=1, default=str))
    print("FAITHFUL:", "yes" if passed else "no")
    return passed


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="evals.inspect_port.compare")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rejudge")
    r.add_argument("results")
    r.add_argument("out")
    r.add_argument("--max-calls", type=int, default=400)
    s = sub.add_parser("summary")
    s.add_argument("log")
    p = sub.add_parser("report")
    p.add_argument("results")
    p.add_argument("rejudge")
    p.add_argument("replay")
    args = ap.parse_args(argv)
    if args.cmd == "rejudge":
        if args.max_calls < 1:
            sys.exit("--max-calls must be at least 1")
        step = "rejudge"
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        from evals.inspect_port import run
        common.set_guard(run.CEILING_USD, run.LEDGER, step)
        try:
            rejudge(args.results, args.out, args.max_calls)
        finally:
            common.GUARD.close(step)
        print(f"spent ${common.GUARD.spent:.4f} this step; ledger total ${common.GUARD.ledger_total():.4f}")
    elif args.cmd == "summary":
        sys.exit(0 if summary(args.log, grader=f"anthropic/{ev.JUDGE_MODEL}") else 1)
    else:
        sys.exit(0 if report(args.results, args.rejudge, args.replay) else 1)


if __name__ == "__main__":
    main()
