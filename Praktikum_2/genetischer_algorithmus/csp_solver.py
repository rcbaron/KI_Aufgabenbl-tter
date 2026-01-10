#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ZebraLogicBench CSP Solver + Trace Generator + Evaluation
- Symbolic CSP: Backtracking + MRV + LCV + Forward Checking + MAC (AC-3 per assignment)
- Parsing: rule-based templates (regex) from puzzle text + entity lists in backticks
- Trace: JSONL with features per decision
- Eval: compare predicted grid to ground-truth solution header/rows
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Set, Tuple, Callable, Optional, Any
from collections import defaultdict, deque
import argparse
import json
import os
import random
import re
import time

# -----------------------------
# Trace logging (JSONL)
# -----------------------------

class TraceLogger:
    def __init__(self, path: Optional[str]):
        self.path = path
        self.fp = open(path, "w", encoding="utf-8") if path else None
        self.t0 = time.time()
        self.step = 0

    def close(self):
        if self.fp:
            self.fp.close()
            self.fp = None

    def log(self, event: str, **payload):
        if not self.fp:
            return
        self.step += 1
        rec = {
            "step": self.step,
            "t_ms": int((time.time() - self.t0) * 1000),
            "event": event,
            **payload,
        }
        self.fp.write(json.dumps(rec, ensure_ascii=False) + "\n")


# -----------------------------
# CSP core
# -----------------------------

Var = str
Val = str
Assignment = Dict[Var, Val]   # var -> position string "1".."H"

@dataclass
class CSP:
    variables: List[Var]
    domains: Dict[Var, Set[Val]]
    neighbors: Dict[Var, Set[Var]]
    binary_predicates: Dict[Tuple[Var, Var], Callable[[Val, Val], bool]]
    alldiff_groups: List[List[Var]]

def add_binary(csp: CSP, xi: Var, xj: Var, pred: Callable[[Val, Val], bool]):
    csp.neighbors[xi].add(xj)
    csp.binary_predicates[(xi, xj)] = pred

def add_all_different(csp: CSP, vars_: List[Var]):
    csp.alldiff_groups.append(vars_)
    for i in range(len(vars_)):
        for j in range(len(vars_)):
            if i == j:
                continue
            xi, xj = vars_[i], vars_[j]
            add_binary(csp, xi, xj, lambda a, b: a != b)

def revise(csp: CSP, domains: Dict[Var, Set[Val]], xi: Var, xj: Var, tr: Optional[TraceLogger]) -> bool:
    pred = csp.binary_predicates.get((xi, xj))
    if pred is None:
        return False
    removed = set()
    Dj = domains[xj]
    for a in domains[xi]:
        if not any(pred(a, b) for b in Dj):
            removed.add(a)
    if removed:
        domains[xi] = domains[xi] - removed
        if tr:
            tr.log("prune", var=xi, removed=sorted(list(removed)), by=xj, new_size=len(domains[xi]))
        return True
    return False

def ac3(csp: CSP, domains: Dict[Var, Set[Val]], queue: Optional[deque]=None, tr: Optional[TraceLogger]=None) -> bool:
    if queue is None:
        queue = deque(csp.binary_predicates.keys())
    while queue:
        xi, xj = queue.popleft()
        if revise(csp, domains, xi, xj, tr):
            if not domains[xi]:
                if tr:
                    tr.log("domain_wipeout", var=xi, by=xj)
                return False
            for xk in csp.neighbors[xi]:
                if xk != xj:
                    queue.append((xk, xi))
    return True

def is_consistent(csp: CSP, var: Var, val: Val, assignment: Assignment) -> bool:
    # binary constraints with assigned neighbors
    for nb in csp.neighbors[var]:
        if nb in assignment:
            pred = csp.binary_predicates.get((var, nb))
            if pred and not pred(val, assignment[nb]):
                return False
    # alldiff groups
    for group in csp.alldiff_groups:
        if var in group:
            for v in group:
                if v != var and v in assignment and assignment[v] == val:
                    return False
    return True

def select_unassigned_var_mrv(csp: CSP, domains: Dict[Var, Set[Val]], assignment: Assignment) -> Var:
    unassigned = [v for v in csp.variables if v not in assignment]
    return min(unassigned, key=lambda v: (len(domains[v]), -len(csp.neighbors[v])))

def order_values_lcv(csp: CSP, domains: Dict[Var, Set[Val]], var: Var, assignment: Assignment) -> List[Val]:
    def conflicts(value: Val) -> int:
        cnt = 0
        for nb in csp.neighbors[var]:
            if nb in assignment:
                continue
            pred = csp.binary_predicates.get((var, nb))
            if pred:
                cnt += sum(1 for b in domains[nb] if not pred(value, b))
        return cnt
    return sorted(domains[var], key=conflicts)

def forward_check(csp: CSP, domains: Dict[Var, Set[Val]], var: Var, tr: Optional[TraceLogger]) -> bool:
    # simple FC: after var fixed, prune neighbors with binary constraint
    for nb in csp.neighbors[var]:
        if len(domains[var]) != 1:
            continue
        a = next(iter(domains[var]))
        pred = csp.binary_predicates.get((nb, var))
        if pred is None:
            continue
        removed = {b for b in domains[nb] if not pred(b, a)}
        if removed:
            domains[nb] -= removed
            if tr:
                tr.log("fc_prune", var=nb, removed=sorted(list(removed)), by=var, new_size=len(domains[nb]))
            if not domains[nb]:
                return False
    return True

def extract_feature_vector(csp: CSP, domains: Dict[Var, Set[Val]], assignment: Assignment, chosen_var: Optional[Var]=None) -> Dict[str, Any]:
    sizes = [len(domains[v]) for v in csp.variables if v not in assignment]
    feat = {
        "depth": len(assignment),
        "unassigned": len(sizes),
        "min_dom": min(sizes) if sizes else 0,
        "max_dom": max(sizes) if sizes else 0,
        "mean_dom": (sum(sizes)/len(sizes)) if sizes else 0.0,
        "chosen_var": chosen_var,
        "chosen_dom": len(domains[chosen_var]) if chosen_var else None,
        "n_vars": len(csp.variables),
        "n_bin_constraints": len(csp.binary_predicates),
        "n_alldiff_groups": len(csp.alldiff_groups),
    }
    return feat

def mac_backtracking(
    csp: CSP,
    domains: Dict[Var, Set[Val]],
    assignment: Assignment,
    tr: Optional[TraceLogger],
    stats: Dict[str, int],
    step_budget: Optional[int],
) -> Optional[Assignment]:
    if len(assignment) == len(csp.variables):
        return dict(assignment)

    if step_budget is not None and stats["steps"] >= step_budget:
        return None

    var = select_unassigned_var_mrv(csp, domains, assignment)
    if tr:
        tr.log("select_var", **extract_feature_vector(csp, domains, assignment, chosen_var=var))

    for val in order_values_lcv(csp, domains, var, assignment):
        stats["steps"] += 1
        stats["tries"] += 1
        if step_budget is not None and stats["steps"] > step_budget:
            return None

        if tr:
            tr.log("try", var=var, val=val, **extract_feature_vector(csp, domains, assignment, chosen_var=var))

        if not is_consistent(csp, var, val, assignment):
            stats["reject_inconsistent"] += 1
            if tr:
                tr.log("reject", var=var, val=val, reason="inconsistent")
            continue

        new_domains = {v: set(domains[v]) for v in domains}
        assignment[var] = val
        new_domains[var] = {val}

        # forward checking
        if not forward_check(csp, new_domains, var, tr):
            stats["backtracks"] += 1
            if tr:
                tr.log("backtrack", var=var, val=val, reason="forward_check_fail")
            assignment.pop(var, None)
            continue

        # MAC: AC-3 only on arcs impacted by var
        q = deque((nb, var) for nb in csp.neighbors[var])
        ok = ac3(csp, new_domains, queue=q, tr=tr)
        if ok:
            res = mac_backtracking(csp, new_domains, assignment, tr, stats, step_budget)
            if res is not None:
                return res

        stats["backtracks"] += 1
        if tr:
            tr.log("backtrack", var=var, val=val, reason="mac_fail_or_deeper_fail")
        assignment.pop(var, None)

    return None

def solve_csp(csp: CSP, trace_path: Optional[str], step_budget: Optional[int]) -> Tuple[Optional[Assignment], Dict[str, int]]:
    stats = defaultdict(int)
    tr = TraceLogger(trace_path) if trace_path else None
    try:
        if tr:
            tr.log("start", n_vars=len(csp.variables), n_constraints=len(csp.binary_predicates))
        domains0 = {v: set(csp.domains[v]) for v in csp.variables}
        if not ac3(csp, domains0, tr=tr):
            if tr:
                tr.log("unsat_initial")
            return None, dict(stats)

        sol = mac_backtracking(csp, domains0, {}, tr, stats, step_budget)
        if tr:
            tr.log("done", solved=(sol is not None), stats=dict(stats))
        return sol, dict(stats)
    finally:
        if tr:
            tr.close()


# -----------------------------
# Parsing ZebraLogicBench puzzle text -> CSP constraints
# -----------------------------

def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())

def parse_house_count(puzzle_text: str) -> int:
    m = re.search(r"There are (\d+) houses", puzzle_text)
    if not m:
        raise ValueError("Could not parse house count.")
    return int(m.group(1))

def parse_categories_and_values(puzzle_text: str) -> Dict[str, List[str]]:
    """
    Extracts blocks like:
    - Each person has a unique name: `Bob`, `Arnold`, ...
    - People have unique favorite sports: `tennis`, ...
    We'll map to categories with canonical-ish names (heuristic).
    """
    # Find all lines with backticks lists
    # Example: "- Each person has a unique name: `Bob`, `Arnold`"
    cats: Dict[str, List[str]] = {}

    # heuristic category name from left side of colon
    for line in puzzle_text.splitlines():
        if "`" not in line or ":" not in line:
            continue
        # extract "thing: `a`, `b`, `c`"
        left, right = line.split(":", 1)
        vals = re.findall(r"`([^`]+)`", right)
        if not vals:
            continue
        key = left
        key = key.replace("-", " ").strip()
        key = re.sub(r"^(each|everyone|people|the people|each person)\s+", "", key, flags=re.I)
        key = re.sub(r"\bhas\b.*$", "", key, flags=re.I).strip()
        key = re.sub(r"\bin\b.*$", "", key, flags=re.I).strip()
        key = key.replace(" ", "")
        if not key:
            key = f"Cat{len(cats)+1}"
        cats[key] = vals
    if not cats:
        raise ValueError("Could not parse categories/values from puzzle text.")
    return cats

def build_phrase_index(categories: Dict[str, List[str]]) -> Dict[str, Tuple[str, str]]:
    """
    Map any mentioned value phrase -> (category, value).
    Includes all values across categories; later regex will match them.
    """
    idx: Dict[str, Tuple[str, str]] = {}
    for cat, vals in categories.items():
        for v in vals:
            idx[norm(v)] = (cat, v)
    return idx

def find_atom(phrase_idx: Dict[str, Tuple[str, str]], text: str) -> Optional[Tuple[str, str]]:
    """
    Best-effort: match the longest value phrase contained in text.
    """
    t = norm(text)
    candidates = []
    for p, atom in phrase_idx.items():
        if p and p in t:
            candidates.append((len(p), atom))
    if not candidates:
        return None
    candidates.sort(reverse=True, key=lambda x: x[0])
    return candidates[0][1]

def parse_clues(puzzle_text: str) -> List[str]:
    # Clues appear after "## Clues:" in the text viewer
    if "## Clues" not in puzzle_text:
        # fallback: sometimes clues are inline "Clues: 1. ..."
        return []
    after = puzzle_text.split("## Clues", 1)[1]
    # split by numbered clue pattern "1." "2." etc.
    parts = re.split(r"\n?\s*\d+\.\s*", after)
    clues = [p.strip() for p in parts[1:] if p.strip()]
    # remove trailing solution grid preview if present
    cleaned = []
    for c in clues:
        if c.startswith("{") and '"header"' in c:
            break
        cleaned.append(c)
    return cleaned

def build_csp_from_puzzle_text(puzzle_text: str) -> Tuple[CSP, Dict[str, List[str]], int]:
    """
    CSP modeling:
      var = "{Category}:{Value}" domain = positions 1..H (strings)
      alldiff per category
      clue constraints as binary predicates on positions
    """
    H = parse_house_count(puzzle_text)
    categories = parse_categories_and_values(puzzle_text)
    phrase_idx = build_phrase_index(categories)
    pos_domain = {str(i) for i in range(1, H+1)}

    variables: List[Var] = []
    domains: Dict[Var, Set[Val]] = {}
    neighbors: Dict[Var, Set[Var]] = defaultdict(set)
    binary_predicates: Dict[Tuple[Var, Var], Callable[[Val, Val], bool]] = {}
    alldiff_groups: List[List[Var]] = []

    csp = CSP(variables, domains, neighbors, binary_predicates, alldiff_groups)

    cat_vars: Dict[str, List[Var]] = {}
    for cat, vals in categories.items():
        cat_vars[cat] = []
        for v in vals:
            var = f"{cat}:{v}"
            variables.append(var)
            domains[var] = set(pos_domain)
            cat_vars[cat].append(var)
    for cat, vs in cat_vars.items():
        add_all_different(csp, vs)

    # helper: atom -> var string
    def V(cat_val: Tuple[str, str]) -> str:
        cat, v = cat_val
        return f"{cat}:{v}"

    # clue template regexes (cover most ZebraLogicBench templates)
    clues = parse_clues(puzzle_text)

    for clue in clues:
        c = clue.strip().rstrip(".")
        c_norm = norm(c)

        # 1) "X is in the Nth house" / "X is in the first house"
        m = re.search(r"\b(in|is in)\s+the\s+(\w+)\s+house\b", c_norm)
        if m:
            ordw = m.group(2)
            ord_map = {"first":1,"second":2,"third":3,"fourth":4,"fifth":5,"sixth":6,"seventh":7,"eighth":8,"ninth":9,"tenth":10}
            if ordw.isdigit():
                pos = int(ordw)
            else:
                pos = ord_map.get(ordw)
            if pos is not None:
                a = find_atom(phrase_idx, c)
                if a:
                    domains[V(a)] = {str(pos)}
                    continue

        # 2) "X is not in the Nth house"
        m = re.search(r"\bnot in the\s+(\w+)\s+house\b", c_norm)
        if m:
            ordw = m.group(1)
            ord_map = {"first":1,"second":2,"third":3,"fourth":4,"fifth":5,"sixth":6,"seventh":7,"eighth":8,"ninth":9,"tenth":10}
            pos = int(ordw) if ordw.isdigit() else ord_map.get(ordw)
            a = find_atom(phrase_idx, c)
            if pos is not None and a:
                var = V(a)
                if str(pos) in domains[var]:
                    domains[var].remove(str(pos))
                continue

        # 3) "X and Y are next to each other" / "X and Y are next to each other."
        if "next to each other" in c_norm or re.search(r"\bare next to each other\b", c_norm):
            # find two atoms: we take the top-2 longest matches
            atoms = []
            for p, atom in phrase_idx.items():
                if p in c_norm:
                    atoms.append((len(p), atom))
            atoms.sort(reverse=True, key=lambda x: x[0])
            if len(atoms) >= 2:
                a, b = atoms[0][1], atoms[1][1]
                A, B = V(a), V(b)
                add_binary(csp, A, B, lambda pa, pb: abs(int(pa) - int(pb)) == 1)
                add_binary(csp, B, A, lambda pb, pa: abs(int(pb) - int(pa)) == 1)
                continue

        # 4) "X is directly left of Y"
        if "directly left of" in c_norm:
            # split around phrase
            parts = c_norm.split("directly left of")
            a = find_atom(phrase_idx, parts[0])
            b = find_atom(phrase_idx, parts[1])
            if a and b:
                A, B = V(a), V(b)
                add_binary(csp, A, B, lambda pa, pb: int(pa) + 1 == int(pb))
                add_binary(csp, B, A, lambda pb, pa: int(pa) - 1 == int(pb))
                continue

        # 5) "X is somewhere to the left of Y"
        if "somewhere to the left of" in c_norm:
            parts = c_norm.split("somewhere to the left of")
            a = find_atom(phrase_idx, parts[0])
            b = find_atom(phrase_idx, parts[1])
            if a and b:
                A, B = V(a), V(b)
                add_binary(csp, A, B, lambda pa, pb: int(pa) < int(pb))
                add_binary(csp, B, A, lambda pb, pa: int(pb) > int(pa))
                continue

        # 6) "X is somewhere to the right of Y"
        if "somewhere to the right of" in c_norm:
            parts = c_norm.split("somewhere to the right of")
            a = find_atom(phrase_idx, parts[0])
            b = find_atom(phrase_idx, parts[1])
            if a and b:
                A, B = V(a), V(b)
                add_binary(csp, A, B, lambda pa, pb: int(pa) > int(pb))
                add_binary(csp, B, A, lambda pb, pa: int(pb) < int(pa))
                continue

        # 7) "There is one house between X and Y" / "There are two houses between X and Y"
        m = re.search(r"\bthere (?:is|are)\s+(\w+)\s+houses?\s+between\b", c_norm)
        if m:
            kword = m.group(1)
            num_map = {"one":1,"two":2,"three":3,"four":4,"five":5,"six":6}
            k = int(kword) if kword.isdigit() else num_map.get(kword)
            if k is not None:
                # extract atoms by scanning all matches
                atoms = []
                for p, atom in phrase_idx.items():
                    if p in c_norm:
                        atoms.append((len(p), atom))
                atoms.sort(reverse=True, key=lambda x: x[0])
                if len(atoms) >= 2:
                    a, b = atoms[0][1], atoms[1][1]
                    A, B = V(a), V(b)
                    dist = k + 1
                    add_binary(csp, A, B, lambda pa, pb, d=dist: abs(int(pa) - int(pb)) == d)
                    add_binary(csp, B, A, lambda pb, pa, d=dist: abs(int(pb) - int(pa)) == d)
                    continue

        # 8) Equality style: "X is Y" / "X is the person who ..." often reduces to same position
        # Example in viewer: "The German is Bob." / "Eric is the person who is a teacher."
        m = re.search(r"\bis\b", c, flags=re.I)
        if m:
            # take two atoms from the sentence; if exactly 2, tie them together
            atoms = []
            for p, atom in phrase_idx.items():
                if p in c_norm:
                    atoms.append((len(p), atom))
            atoms.sort(reverse=True, key=lambda x: x[0])
            # unique atom list
            uniq = []
            seen = set()
            for _, a in atoms:
                if a not in seen:
                    uniq.append(a)
                    seen.add(a)
            if len(uniq) >= 2:
                a, b = uniq[0], uniq[1]
                A, B = V(a), V(b)
                add_binary(csp, A, B, lambda pa, pb: pa == pb)
                add_binary(csp, B, A, lambda pb, pa: pb == pa)
                continue

        # Wenn ein Clue nicht erkannt wurde, lassen wir ihn (für Robustheit) weg.
        # In der Praxis: Parser erweitern, bis nahezu 100% der Clues abgedeckt sind.
        # (Du siehst diese Fälle später in der Evaluation-CSV als "unsolved"/low accuracy.)
        # print("UNPARSED:", clue)

    return csp, categories, H


# -----------------------------
# Solution handling & evaluation
# -----------------------------

def assignment_to_table(assignment: Assignment, categories: Dict[str, List[str]], H: int) -> Dict[str, Dict[str, str]]:
    """
    Output format similar to evaluation util: House i -> {CategoryName: value}
    We'll name houses "House 1", "House 2", ... and columns are the parsed category keys.
    """
    table: Dict[str, Dict[str, str]] = {f"House {i}": {} for i in range(1, H+1)}
    for cat, vals in categories.items():
        for v in vals:
            var = f"{cat}:{v}"
            if var not in assignment:
                continue
            pos = int(assignment[var])
            table[f"House {pos}"][cat] = v
    return table

def solution_dict_to_table(solution: dict) -> Tuple[Dict[str, Dict[str, str]], int, List[str]]:
    """
    solution has shape like:
      { "header": ["House","Name",...], "rows": [[...], ...] }
    """
    header = solution["header"]
    rows = solution["rows"]
    H = len(rows)
    cols = header[1:]  # skip "House"
    table: Dict[str, Dict[str, str]] = {}
    for i in range(H):
        house = f"House {i+1}"
        table[house] = {cols[j]: rows[i][j+1] for j in range(len(cols))}
    return table, H, cols

def cell_accuracy(pred: Dict[str, Dict[str, str]], truth: Dict[str, Dict[str, str]], cols: List[str], H: int) -> Tuple[int, int]:
    total = 0
    correct = 0
    for i in range(1, H+1):
        house = f"House {i}"
        for col in cols:
            total += 1
            tv = norm(str(truth.get(house, {}).get(col, "")))
            pv = norm(str(pred.get(house, {}).get(col, "")))
            if tv and pv and tv == pv:
                correct += 1
    return total, correct

def puzzle_solved(pred: Dict[str, Dict[str, str]], truth: Dict[str, Dict[str, str]], cols: List[str], H: int) -> bool:
    total, correct = cell_accuracy(pred, truth, cols, H)
    return total == correct


# -----------------------------
# Dataset loading + split
# -----------------------------

def load_zebra_dataset(subset: str = "grid_mode", split: str = "test"):
    """
    Loads via Hugging Face datasets library.
    ZebraLogicBench has subset grid_mode with fields: id, size, puzzle, solution, created_at (as seen in viewer).
    """
    from datasets import load_dataset
    ds = load_dataset("allenai/ZebraLogicBench", subset, split=split)
    return ds

def make_split(ids: List[str], val_ratio: float, seed: int) -> Tuple[Set[str], Set[str]]:
    rng = random.Random(seed)
    ids2 = ids[:]
    rng.shuffle(ids2)
    n_val = int(round(len(ids2) * val_ratio))
    val = set(ids2[:n_val])
    train = set(ids2[n_val:])
    return train, val


# -----------------------------
# Main run: solve + trace + eval + composite score
# -----------------------------

def run(
    out_dir: str,
    subset: str,
    split: str,
    val_ratio: float,
    seed: int,
    make_traces: bool,
    step_budget: Optional[int],
    alpha: float,
):
    os.makedirs(out_dir, exist_ok=True)
    traces_dir = os.path.join(out_dir, "traces")
    if make_traces:
        os.makedirs(traces_dir, exist_ok=True)

    ds = load_zebra_dataset(subset=subset, split=split)
    ids = [row["id"] for row in ds]
    train_ids, val_ids = make_split(ids, val_ratio=val_ratio, seed=seed)

    results = []
    steps_sum = 0
    solved_count = 0
    total_count = 0

    # Evaluate on "val" by default (as per assignment milestone)
    eval_ids = val_ids

    for row in ds:
        pid = row["id"]
        if pid not in eval_ids:
            continue

        total_count += 1
        puzzle_text = row["puzzle"]
        solution = row["solution"]

        # build CSP
        try:
            csp, categories, H = build_csp_from_puzzle_text(puzzle_text)
        except Exception as e:
            results.append({
                "id": pid,
                "status": "parse_error",
                "error": str(e),
                "solved": False,
                "steps": 0,
                "time_ms": 0,
                "cell_acc": 0.0,
                "puzzle_acc": 0,
            })
            continue

        # solve + trace
        trace_path = os.path.join(traces_dir, f"{pid}.jsonl") if make_traces else None
        t0 = time.time()
        asn, stats = solve_csp(csp, trace_path=trace_path, step_budget=step_budget)
        dt_ms = int((time.time() - t0) * 1000)

        # evaluate
        truth_table, truth_H, truth_cols = solution_dict_to_table(solution)
        # note: category names in truth header are e.g. "Name", "Animal"... our parsed keys are heuristic;
        # many puzzles use CamelCase keys in header; our parser often produces same (e.g., BookGenre, PhoneModel).
        # We'll compare by truth columns: we need to map our predicted category keys to those.
        # Strategy: match by normalized column name overlap.
        pred_raw = assignment_to_table(asn or {}, categories, H)

        # Build a remapped prediction table using best matching of our categories -> truth cols.
        pred_table: Dict[str, Dict[str, str]] = {f"House {i}": {} for i in range(1, truth_H+1)}
        our_cats = list(categories.keys())
        # greedy match: exact name preferred, else case-insensitive, else skip
        cat_map = {}
        truth_cols_norm = {norm(c): c for c in truth_cols}
        for oc in our_cats:
            k = norm(oc)
            if k in truth_cols_norm:
                cat_map[oc] = truth_cols_norm[k]
        for house in pred_raw:
            if house not in pred_table:
                continue
            for oc, v in pred_raw[house].items():
                tc = cat_map.get(oc)
                if tc:
                    pred_table[house][tc] = v

        total_cells, correct_cells = cell_accuracy(pred_table, truth_table, truth_cols, truth_H)
        cell_acc = (correct_cells / total_cells) if total_cells else 0.0
        ok_puzzle = puzzle_solved(pred_table, truth_table, truth_cols, truth_H)

        steps = int(stats.get("steps", 0))
        steps_sum += steps
        if ok_puzzle:
            solved_count += 1

        results.append({
            "id": pid,
            "status": "ok",
            "solved": ok_puzzle,
            "steps": steps,
            "time_ms": dt_ms,
            "cell_acc": cell_acc,
            "puzzle_acc": 1 if ok_puzzle else 0,
            "tries": int(stats.get("tries", 0)),
            "backtracks": int(stats.get("backtracks", 0)),
            "reject_inconsistent": int(stats.get("reject_inconsistent", 0)),
        })

    # aggregate metrics
    acc = (solved_count / total_count * 100.0) if total_count else 0.0
    avg_steps = (steps_sum / total_count) if total_count else 0.0

    # In a real Kaggle leaderboard you need MaxAvgSteps across teams; locally you can set a constant baseline.
    # We'll store composite as "Accuracy - alpha*(AvgSteps / MaxAvgSteps)" with MaxAvgSteps approximated
    # by max steps observed in this run (so you at least get a stable local objective).
    max_avg_steps_proxy = max(1.0, avg_steps)  # fallback to avoid div0; replace with leaderboard value if known
    composite = acc - alpha * (avg_steps / max_avg_steps_proxy)

    summary = {
        "subset": subset,
        "split": split,
        "eval_size": total_count,
        "puzzle_accuracy_percent": acc,
        "avg_steps": avg_steps,
        "alpha": alpha,
        "composite_local_proxy": composite,
    }

    # write files
    with open(os.path.join(out_dir, "eval_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    with open(os.path.join(out_dir, "eval_results.jsonl"), "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, default="runs/run1")
    ap.add_argument("--subset", type=str, default="grid_mode")
    ap.add_argument("--split", type=str, default="test")
    ap.add_argument("--val_ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--traces", action="store_true")
    ap.add_argument("--step_budget", type=int, default=0, help="0 => no budget; else max search steps per puzzle")
    ap.add_argument("--alpha", type=float, default=10.0)
    args = ap.parse_args()

    step_budget = None if args.step_budget == 0 else args.step_budget
    run(
        out_dir=args.out_dir,
        subset=args.subset,
        split=args.split,
        val_ratio=args.val_ratio,
        seed=args.seed,
        make_traces=args.traces,
        step_budget=step_budget,
        alpha=args.alpha,
    )

if __name__ == "__main__":
    main()
