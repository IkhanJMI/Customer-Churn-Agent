"""Measures how often each method finds the true reason.

Uses its own fixed set of simulated customers, separate from the live data, so
results can be repeated. The hidden answers are read here to pick and grade
cases. They are never passed to a method.
"""
import hashlib
import json
import math
import random
import shutil
import time
from datetime import date, timedelta
from pathlib import Path

from . import db, features, simulator
from .agent import CAUSES, SUBMIT_SPEC, SYSTEM_PROMPT, run_agent, run_rules, run_single_prompt
from .llm import LLMError
from .tools import TOOL_SPECS, Toolbox

START, DAYS, CUSTOMERS = date(2025, 1, 1), 365, 500
SEEDS = {"dev": 101, "test": 202}  # tune prompts on dev only
CASES_PER_CAUSE, HEALTHY_CASES = 8, 10
METHODS = {"rules": "Fixed rules", "single_prompt": "Single LLM prompt", "agent": "Agent"}


def open_world(split: str, root=None):
    """Creates the evaluation customers on first use."""
    folder = db.data_dir(root) / f"eval_{split}"
    if not db.exists(folder):
        print(f"Creating the {split} evaluation customers...")
        building = folder.with_name(folder.name + "_building")
        conn = db.create(building, overwrite=True)
        simulator.initialise(conn, CUSTOMERS, START, SEEDS[split])
        simulator.advance_to(conn, START + timedelta(days=DAYS - 1))
        conn.close()
        if folder.exists():
            shutil.rmtree(folder)
        building.rename(folder)
    return folder


def pick_cases(folder: Path, split: str) -> list[dict]:
    """8 customers per cause, seen partway through the problem, plus 10 with no problem."""
    conn, rng = db.connect_simulator(folder), random.Random(f"cases:{SEEDS[split]}")
    first, last = START + timedelta(days=features.LOOKBACK_DAYS), START + timedelta(days=DAYS)
    cases, taken = [], set()
    for cause in simulator.ACTION_FOR_CAUSE:
        rows = conn.execute("SELECT * FROM truth.episodes WHERE cause = ? ORDER BY episode_id", (cause,)).fetchall()
        rng.shuffle(rows)
        chosen = 0
        for e in rows:
            onset, end = date.fromisoformat(e["onset_date"]), date.fromisoformat(e["end_date"])
            as_of = onset + timedelta(days=round((end - onset).days * 0.7))
            if chosen < CASES_PER_CAUSE and first <= as_of < last and e["customer_id"] not in taken:
                cases.append(_case(e["customer_id"], as_of, cause, simulator.ACTION_FOR_CAUSE[cause]))
                taken.add(e["customer_id"])
                chosen += 1
        if chosen < CASES_PER_CAUSE:
            raise ValueError(f"Not enough {cause} customers for the evaluation.")

    # Healthy customers: half are on a harmless break, which looks like churn.
    wanted = {True: HEALTHY_CASES // 2, False: HEALTHY_CASES - HEALTHY_CASES // 2}
    customers = conn.execute("SELECT * FROM customers ORDER BY customer_id").fetchall()
    while any(wanted.values()):
        c, as_of = rng.choice(customers), first + timedelta(days=rng.randrange((last - first).days - 30))
        cid, today = c["customer_id"], as_of.isoformat()
        active = c["signup_date"] < (as_of - timedelta(days=60)).isoformat() and (c["churn_date"] or "9") > today
        troubled = conn.execute(
            "SELECT 1 FROM truth.episodes WHERE customer_id = ? AND onset_date < ? AND end_date > ?",
            (cid, (as_of + timedelta(days=30)).isoformat(), (as_of - timedelta(days=60)).isoformat())).fetchone()
        on_break = all(simulator._on_break(SEEDS[split], cid, as_of - timedelta(days=d)) for d in range(1, 6))
        if active and not troubled and cid not in taken and wanted[on_break]:
            cases.append(_case(cid, as_of, "no_problem", "do_nothing"))
            taken.add(cid)
            wanted[on_break] -= 1
    conn.close()
    return cases


def _case(customer_id, as_of, cause, action):
    return {"customer_id": customer_id, "as_of": as_of.isoformat(), "cause": cause, "action": action}


def run(split="test", llm=None, limit=None, root=None) -> dict:
    """Runs every method. Answers are saved one by one, so a stopped run continues later."""
    folder = open_world(split, root)
    cases = pick_cases(folder, split)[:limit]
    methods = {"rules": lambda box: run_rules(box)}
    if llm:
        methods["single_prompt"] = lambda box: run_single_prompt(llm, box)
        methods["agent"] = lambda box: run_agent(llm, box)

    # Saved answers are only reused for the same model and the same prompts. The file
    # names stay short because Windows limits the length of a full path.
    version = [llm.provider, llm.model, SYSTEM_PROMPT, SUBMIT_SPEC, TOOL_SPECS] if llm else []
    version = hashlib.sha256(json.dumps(version).encode()).hexdigest()[:8]
    answers = {}
    conn = db.connect_readonly(folder)
    tables = features.load_tables(conn)
    built, stopped = {}, ""
    files = {}
    for method in methods:
        files[method] = folder / f"{method}_{version}.jsonl"
        answers[method] = {}
        if method != "rules" and files[method].exists():
            for line in files[method].read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                answers[method][(row["customer_id"], row["as_of"])] = row
    try:
        for i, case in enumerate(cases, 1):
            key = (case["customer_id"], case["as_of"])
            for method, call in methods.items():
                if key in answers[method]:
                    continue
                if case["as_of"] not in built:
                    built[case["as_of"]] = features.build_features(tables, case["as_of"])
                r = call(Toolbox(conn, case["customer_id"], case["as_of"], built[case["as_of"]]))
                p = r.proposal or {}
                row = {"customer_id": key[0], "as_of": key[1], "cause": p.get("cause"), "action": p.get("action"),
                       "error": r.error, "calls": r.calls, "tokens": r.tokens_in + r.tokens_out,
                       "seconds": r.seconds, "trace": r.trace}
                answers[method][key] = row
                if method != "rules":
                    with open(files[method], "a", encoding="utf-8") as f:
                        f.write(json.dumps(row) + "\n")
            if llm:
                print(f"\r{i}/{len(cases)} cases", end="", flush=True)
    except LLMError as error:
        stopped = str(error)
    if llm:
        print()
    conn.close()

    # Compare all methods on the same cases: those that every method has finished.
    done = [c for c in cases if all((c["customer_id"], c["as_of"]) in answers[m] for m in methods)]
    return {"split": split, "cases": len(done), "planned_cases": len(cases), "stopped": stopped,
            "model": f"{llm.provider}/{llm.model}" if llm else None, "date": time.strftime("%Y-%m-%d"),
            "methods": {m: _grade(done, answers[m]) for m in methods} if done else {},
            "agent_vs_single_prompt": _compare(done, answers["agent"], answers["single_prompt"]) if llm else None}


def _grade(cases, answers) -> dict:
    rows = [(c, answers[(c["customer_id"], c["as_of"])]) for c in cases]
    n, right = len(rows), sum(a["cause"] == c["cause"] for c, a in rows)
    healthy = [a for c, a in rows if c["cause"] == "no_problem"]
    by_cause = {}
    for cause in CAUSES:
        mine = [a["cause"] == cause for c, a in rows if c["cause"] == cause]
        if mine:
            by_cause[cause] = [sum(mine), len(mine)]
    return {
        "right_reason": right, "accuracy": round(right / n, 3), "accuracy_95ci": wilson(right, n),
        "right_action": sum(a["action"] == c["action"] for c, a in rows),
        "healthy_customers_contacted": [sum(a["action"] not in ("do_nothing", None) for a in healthy), len(healthy)],
        "failed": sum(a["cause"] is None for _, a in rows), "by_cause": by_cause,
        "mean_llm_calls": round(sum(a["calls"] for _, a in rows) / n, 2),
        "mean_tokens": round(sum(a["tokens"] for _, a in rows) / n),
    }


def wilson(k: int, n: int) -> list:
    """95% interval for a proportion. Works for small samples."""
    z, p = 1.96, k / n
    scale = 1 + z * z / n
    middle = (p + z * z / (2 * n)) / scale
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / scale
    return [round(max(0.0, middle - spread), 3), round(min(1.0, middle + spread), 3)]


def _compare(cases, first, second) -> dict:
    """Exact McNemar test on the cases where only one of the two was right."""
    a = b = 0
    for c in cases:
        key = (c["customer_id"], c["as_of"])
        one, two = first[key]["cause"] == c["cause"], second[key]["cause"] == c["cause"]
        a, b = a + (one and not two), b + (two and not one)
    n = a + b
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(a, b) + 1)) / 2 ** n) if n else 1.0
    return {"only_agent_right": a, "only_single_prompt_right": b, "p_value": round(p, 3)}


def format_report(r: dict) -> str:
    lines = [f"{r['cases']} of {r['planned_cases']} cases, {r['split']} set, model: {r['model'] or 'none'}", ""]
    if r["methods"]:
        lines.append(f"{'':20}{'Right reason':>14}{'95% interval':>16}{'Right action':>14}"
                     f"{'Healthy contacted':>19}{'Calls':>7}{'Tokens':>8}")
        for m, x in r["methods"].items():
            low, high = x["accuracy_95ci"]
            bad, healthy = x["healthy_customers_contacted"]
            lines.append(f"{METHODS[m]:20}{x['right_reason']:>8} ({x['accuracy']:.0%}){f'{low:.0%} to {high:.0%}':>15}"
                         f"{x['right_action']:>14}{f'{bad} of {healthy}':>19}{x['mean_llm_calls']:>7}{x['mean_tokens']:>8}")
        lines += ["", "Right reason, by true cause:"]
        for cause in CAUSES:
            lines.append(f"  {cause:20}" + "".join(
                f"{METHODS[m]}: {'/'.join(map(str, x['by_cause'][cause])):<8}" for m, x in r["methods"].items()
                if cause in x["by_cause"]))
        if r["agent_vs_single_prompt"]:
            c = r["agent_vs_single_prompt"]
            lines += ["", f"Agent vs single prompt: only the agent was right on {c['only_agent_right']} cases, only the "
                          f"single prompt on {c['only_single_prompt_right']} (p = {c['p_value']})."]
    if r["stopped"]:
        lines += ["", f"Stopped early: {r['stopped']}", "Finished answers are saved. Run the command again to continue."]
    return "\n".join(lines)
