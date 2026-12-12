"""Run the Inspect port for real, under the shared spend ceiling.

    uv run python -m evals.inspect_port.run live [--max-calls N] [--sample-id ID ...] [--epochs N]
    uv run python -m evals.inspect_port.run replay RESULTS.json [--max-calls N] [--sample-id ID ...]
"""
import argparse
import os
import sys

from evals.inspect_port import common, tasks
from evals.inspect_port.common import ROOT, ev, server

LEDGER = os.path.join(ROOT, "evals", "results", "spend.json")
LOG_DIR = os.path.join(ROOT, "evals", "results", "inspect")
CEILING_USD = 10.0


def keychain_key():
    import keyring
    return keyring.get_password(server.KEYCHAIN_SERVICE, "anthropic")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="evals.inspect_port.run")
    ap.add_argument("mode", choices=["live", "replay"])
    ap.add_argument("results", nargs="?", help="run_evals results file (replay only)")
    ap.add_argument("--max-calls", type=int)
    ap.add_argument("--sample-id", action="append", help="run only these samples (repeatable)")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args(argv)
    for var in ("SANTA_API_MODEL", "SANTA_JUDGE_MODEL"):
        if var in os.environ:  # even empty: server.py and run_evals keep an empty value
            sys.exit(f"{var} is set; unset it so the port runs the same models as the baseline")
    for name in ("max_calls", "epochs", "limit"):
        value = getattr(args, name)
        if value is not None and value < 1:
            sys.exit(f"--{name.replace('_', '-')} must be at least 1")
    if (args.mode == "replay") != bool(args.results):
        sys.exit("replay takes a results file; live takes none")

    if not os.environ.get("ANTHROPIC_API_KEY"):
        key = keychain_key()
        if not key:
            sys.exit("No Anthropic key: set ANTHROPIC_API_KEY or save one in the app.")
        os.environ["ANTHROPIC_API_KEY"] = key  # this process only; never printed
    # Inspect's Anthropic provider prefers ANTHROPIC_AUTH_TOKEN over the key; run_evals always uses the key.
    os.environ.pop("ANTHROPIC_AUTH_TOKEN", None)

    step = args.mode + ("-canary" if args.sample_id else "")
    os.makedirs(os.path.dirname(LEDGER), exist_ok=True)
    common.set_guard(CEILING_USD, LEDGER, step)
    if args.mode == "live":
        task = tasks.santa_live(**({"max_calls": args.max_calls} if args.max_calls is not None else {}))
    else:
        task = tasks.santa_replay(args.results, **({"max_calls": args.max_calls} if args.max_calls is not None else {}))

    from inspect_ai import eval as inspect_eval
    from inspect_ai.model import get_model
    santa = get_model(f"anthropic/{server.API_MODEL}", memoize=False, **common.MODEL_ARGS)
    grader = get_model(f"anthropic/{ev.JUDGE_MODEL}", memoize=False, **common.MODEL_ARGS)
    extra = {k: v for k, v in {"sample_id": args.sample_id, "epochs": args.epochs, "limit": args.limit}.items() if v is not None}
    try:
        log = inspect_eval(task, model=santa, model_roles={"grader": grader}, log_dir=LOG_DIR,
                           max_samples=4, max_connections=4, log_model_api=True, **extra)[0]
    finally:
        common.GUARD.close(step)
    print(f"spent ${common.GUARD.spent:.4f} this step; ledger total ${common.GUARD.ledger_total():.4f}")
    print(f"log: {log.location}")
    sys.exit(0 if log.status == "success" else 1)


if __name__ == "__main__":
    main()
