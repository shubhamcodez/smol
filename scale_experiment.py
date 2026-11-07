"""Five-scale recursive pretraining search.

Each scale starts from base.py, keeps its own paper ledger, and runs a fixed
number of iterations. A paper may be tried at more than one scale. It is never
repeated inside one scale. After a kept paper edit, the next three iterations
tune learning rate and weight decay.

Trials require the CUDA build of PyTorch in the project virtualenv
(`.venv`). The system interpreter is CPU-only and cannot see the RTX 3050.
Every trial uses the same wall-clock budget. Tokens seen are recorded because
a smaller model takes more steps in that budget.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import urllib.request
from pathlib import Path
from typing import Any

from grok_propose import choose_method_query, load_api_key, propose_architecture
from loop import evaluate, tail_text
from papers import append_row, load_rows, normalize_arxiv_id, paper_url, search_papers, utc_now
from research_notes import write_note


ROOT = Path(__file__).resolve().parent
BASE_PATH = ROOT / "base.py"
MODEL_PATH = ROOT / "model.py"
SCALES_ROOT = ROOT / "scales"
PAPER_DIR = ROOT / "research" / "papers"
FIGURE_DIR = ROOT / "research" / "figures"
CITATIONS_PATH = ROOT / "research" / "citations.md"

BUDGET_SECONDS = 60.0
HPO_TURNS = 3
MIN_IMPROVEMENT = 1e-2
YEAR_MIN = 2017
YEAR_MAX = 2026

SCALES: list[dict[str, Any]] = [
    {"name": "10m", "target": 10_000_000, "n_layer": 17, "n_embd": 128, "n_head": 2, "n_kv_head": 1, "intermediate_size": 384},
    {"name": "50m", "target": 50_000_000, "n_layer": 16, "n_embd": 384, "n_head": 6, "n_kv_head": 2, "intermediate_size": 1152},
    {"name": "100m", "target": 100_000_000, "n_layer": 22, "n_embd": 512, "n_head": 8, "n_kv_head": 4, "intermediate_size": 1536},
    {"name": "150m", "target": 150_000_000, "n_layer": 15, "n_embd": 768, "n_head": 12, "n_kv_head": 4, "intermediate_size": 2304},
    {"name": "200m", "target": 200_000_000, "n_layer": 22, "n_embd": 768, "n_head": 12, "n_kv_head": 4, "intermediate_size": 2304},
]


def scale_dir(scale: dict[str, Any]) -> Path:
    path = SCALES_ROOT / scale["name"]
    path.mkdir(parents=True, exist_ok=True)
    return path


def candidate_for(scale: dict[str, Any], **overrides: Any) -> dict[str, Any]:
    candidate = {
        "n_layer": scale["n_layer"],
        "n_embd": scale["n_embd"],
        "n_head": scale["n_head"],
        "n_kv_head": scale["n_kv_head"],
        "intermediate_size": scale["intermediate_size"],
        "max_seq_len": 512,
        "learning_rate": 3e-4,
        "weight_decay": 0.1,
        "batch_size": 1,
        "beta1": 0.9,
        "beta2": 0.95,
        "seed": 1337,
    }
    candidate.update(overrides)
    candidate["learning_rate"] = min(3e-3, max(1e-5, float(candidate["learning_rate"])))
    candidate["weight_decay"] = min(0.2, max(0.0, float(candidate["weight_decay"])))
    return candidate


def log_path(scale: dict[str, Any]) -> Path:
    return scale_dir(scale) / "metrics.jsonl"


def ledger_path(scale: dict[str, Any]) -> Path:
    return scale_dir(scale) / "papers.tsv"


def architecture_path(scale: dict[str, Any]) -> Path:
    return scale_dir(scale) / "architecture.py"


def read_rows(scale: dict[str, Any]) -> list[dict[str, Any]]:
    path = log_path(scale)
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def append_metrics(scale: dict[str, Any], row: dict[str, Any]) -> None:
    path = log_path(scale)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")


def iteration_dir(scale: dict[str, Any]) -> Path:
    return scale_dir(scale) / "iterations"


def iteration_stem(iteration: int, phase: str) -> str:
    if phase == "baseline" or int(iteration) == 0:
        return "baseline"
    return f"i{int(iteration):03d}"


def archive_iteration(
    scale: dict[str, Any],
    iteration: int,
    phase: str,
    paper_id: str,
    idea: str,
    candidate: dict[str, Any],
) -> None:
    """Keep the source that was trained. Later trials overwrite model.py."""
    folder = iteration_dir(scale)
    folder.mkdir(parents=True, exist_ok=True)
    stem = iteration_stem(iteration, phase)
    source = folder / f"{stem}.py"
    if not source.exists():
        shutil.copy2(MODEL_PATH, source)
    meta_path = folder / f"{stem}.json"
    if meta_path.exists():
        return
    meta_path.write_text(
        json.dumps(
            {
                "scale": scale["name"],
                "iteration": iteration,
                "phase": phase,
                "paper_id": paper_id,
                "idea": idea,
                "candidate": candidate,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def install_architecture(scale: dict[str, Any]) -> None:
    source = architecture_path(scale)
    if not source.exists():
        shutil.copy2(BASE_PATH, source)
    shutil.copy2(source, MODEL_PATH)


def keep_architecture(scale: dict[str, Any]) -> None:
    shutil.copy2(MODEL_PATH, architecture_path(scale))


def hpo_remaining(rows: list[dict[str, Any]]) -> int:
    seen = 0
    for row in reversed(rows):
        if row.get("phase") == "hpo":
            seen += 1
            continue
        if row.get("phase") == "paper" and row.get("status") == "keep":
            return max(0, HPO_TURNS - seen)
        return 0
    return 0


def hpo_override(candidate: dict[str, Any], turn: int) -> tuple[dict[str, Any], str]:
    if turn % HPO_TURNS == 0:
        updated = candidate_for_existing(candidate, learning_rate=float(candidate["learning_rate"]) * 0.5)
        return updated, "halve learning rate"
    if turn % HPO_TURNS == 1:
        updated = candidate_for_existing(candidate, learning_rate=float(candidate["learning_rate"]) * 2.0)
        return updated, "double learning rate"
    updated = candidate_for_existing(candidate, weight_decay=float(candidate["weight_decay"]) * 0.5)
    return updated, "halve weight decay"


def candidate_for_existing(candidate: dict[str, Any], **overrides: Any) -> dict[str, Any]:
    merged = dict(candidate)
    merged.update(overrides)
    return candidate_for(
        {
            "n_layer": merged["n_layer"],
            "n_embd": merged["n_embd"],
            "n_head": merged["n_head"],
            "n_kv_head": merged["n_kv_head"],
            "intermediate_size": merged["intermediate_size"],
        },
        max_seq_len=merged["max_seq_len"],
        learning_rate=merged["learning_rate"],
        weight_decay=merged["weight_decay"],
        batch_size=merged["batch_size"],
        beta1=merged["beta1"],
        beta2=merged["beta2"],
        seed=merged["seed"],
    )


def load_candidate(scale: dict[str, Any]) -> dict[str, Any]:
    path = scale_dir(scale) / "best.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return candidate_for(scale)


def save_candidate(scale: dict[str, Any], candidate: dict[str, Any]) -> None:
    (scale_dir(scale) / "best.json").write_text(json.dumps(candidate, indent=2) + "\n", encoding="utf-8")


def year_ok(hit: dict[str, Any]) -> bool:
    arxiv_id = normalize_arxiv_id(str(hit.get("arxiv_id") or ""))
    if not re.fullmatch(r"\d{4}\.\d{4,5}", arxiv_id):
        return False
    stamp = int(arxiv_id[:4])
    if stamp < 1701 or stamp > 2610:
        return False
    year = str(hit.get("year") or "")
    if year.isdigit() and not YEAR_MIN <= int(year) <= YEAR_MAX:
        return False
    return True


def select_paper(api_key: str, scale: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, str]:
    seen = {row["arxiv_id"] for row in load_rows(ledger_path(scale)) if row.get("arxiv_id")}
    avoid = ""
    last_query = ""
    context = (
        f"Scale {scale['name']}, target {scale['target']} parameters, "
        f"actual configuration n_layer={scale['n_layer']} n_embd={scale['n_embd']}.\n"
        + tail_text(log_path(scale))
    )
    for _ in range(4):
        last_query = choose_method_query(
            api_key,
            model="grok-4.6",
            results_tail=context,
            papers_tail=tail_text(ledger_path(scale)),
            avoid=avoid,
            tried=tail_text(ledger_path(scale), limit=40),
        )
        hits = search_papers(last_query, limit=25)
        fresh = [hit for hit in hits if year_ok(hit) and hit["arxiv_id"] not in seen]
        fresh.sort(key=lambda hit: (str(hit.get("year") or hit["arxiv_id"][:4]), hit["arxiv_id"]), reverse=True)
        if fresh:
            chosen = fresh[0]
            chosen["query"] = last_query
            return chosen
        avoid = last_query
    raise RuntimeError(f"no unseen 2017-2026 paper for query {last_query!r}")


def bibtex_for(arxiv_id: str, fallback_title: str) -> dict[str, str]:
    url = "http://export.arxiv.org/api/query?id_list=" + urllib.request.quote(arxiv_id)
    request = urllib.request.Request(url, headers={"User-Agent": "smol-autoresearch/1.0"})
    title = fallback_title
    authors: list[str] = []
    year = "20" + arxiv_id[:2]
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            text = response.read().decode("utf-8", errors="replace")
        entry = text.split("<entry>", 1)[-1]
        found = re.search(r"<title>(.*?)</title>", entry, re.S)
        if found:
            title = re.sub(r"\s+", " ", found.group(1)).strip()
        authors = [re.sub(r"\s+", " ", name).strip() for name in re.findall(r"<name>([^<]+)</name>", entry)]
        published = re.search(r"<published>(\d{4})", entry)
        if published:
            year = published.group(1)
    except Exception:
        pass
    author = " and ".join(authors) if authors else "Unknown"
    key = re.sub(r"[^A-Za-z0-9]", "", (authors[0].split()[-1] if authors else "paper")) + year + arxiv_id.replace(".", "")
    bib = (
        f"@article{{{key},\n"
        f"  title={{{title}}},\n"
        f"  author={{{author}}},\n"
        f"  year={{{year}}},\n"
        f"  journal={{arXiv preprint arXiv:{arxiv_id}}},\n"
        f"  url={{https://arxiv.org/abs/{arxiv_id}}}\n"
        f"}}\n"
    )
    return {"title": title, "authors": author, "year": year, "key": key, "bibtex": bib}


def record_citation(hit: dict[str, str], scale_name: str, idea: str, status: str) -> None:
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    arxiv_id = normalize_arxiv_id(hit["arxiv_id"])
    meta = bibtex_for(arxiv_id, hit.get("title") or arxiv_id)
    note = PAPER_DIR / f"{arxiv_id}.md"
    trial = (
        f"\n\n### {scale_name}\n\n"
        f"- status: {status}\n"
        f"- idea: {idea}\n"
    )
    if note.exists():
        text = note.read_text(encoding="utf-8")
        if f"### {scale_name}" not in text:
            note.write_text(text.rstrip() + trial, encoding="utf-8")
    else:
        write_note(
            note,
            title=meta["title"],
            abstract=hit.get("summary") or "",
            core_idea=idea,
            math_basis=meta["bibtex"],
            source="arxiv",
            ident=arxiv_id,
        )
        extra = (
            f"\n- authors: {meta['authors']}\n"
            f"- year: {meta['year']}\n"
            f"- url: {paper_url(arxiv_id)}\n"
            f"\n## Trials\n{trial}"
        )
        note.write_text(note.read_text(encoding="utf-8").rstrip() + extra, encoding="utf-8")
        citations = CITATIONS_PATH.read_text(encoding="utf-8") if CITATIONS_PATH.exists() else "# Citations\n\n"
        if arxiv_id not in citations:
            citations += f"\n## {arxiv_id}\n\n{meta['bibtex']}\n"
            CITATIONS_PATH.write_text(citations, encoding="utf-8")
    text = note.read_text(encoding="utf-8")
    text = re.sub(r"^(- status:).*$", rf"\1 {status}", text, count=1, flags=re.M)
    note.write_text(text, encoding="utf-8")
    append_row(
        ledger_path({"name": scale_name}),
        {
            "timestamp_utc": utc_now(),
            "arxiv_id": arxiv_id,
            "title": meta["title"],
            "venue": hit.get("venue") or "",
            "year": meta["year"],
            "status": status,
            "idea": idea[:400],
            "run_id": "",
            "notes": hit.get("query") or "",
            "url": paper_url(arxiv_id),
        },
    )


def public_row(scale: dict[str, Any], metrics: dict[str, Any], *, iteration: int, phase: str, status: str, idea: str, paper_id: str) -> dict[str, Any]:
    steps = int(metrics.get("training_steps") or 0)
    seq = int(metrics["candidate"]["max_seq_len"])
    batch = int(metrics["candidate"]["batch_size"])
    return {
        "scale": scale["name"],
        "target_parameters": scale["target"],
        "iteration": iteration,
        "phase": phase,
        "status": status,
        "idea": idea,
        "paper_id": paper_id,
        "score": metrics.get("score"),
        "bpb": metrics.get("bpb"),
        "validation_loss": metrics.get("validation_loss"),
        "mean_benchmark_acc": metrics.get("mean_benchmark_acc"),
        "task_accuracy": metrics.get("task_accuracy"),
        "parameter_count": metrics.get("parameter_count"),
        "training_seconds": metrics.get("training_seconds"),
        "training_steps": steps,
        "tokens": steps * batch * seq,
        "learning_rate": metrics["candidate"].get("learning_rate"),
        "weight_decay": metrics["candidate"].get("weight_decay"),
        "run_id": metrics.get("run_id"),
    }


def run_trial(
    scale: dict[str, Any],
    candidate: dict[str, Any],
    run_id: str,
    paper_ids: list[str],
    budget_seconds: float,
    max_steps: int | None = None,
) -> dict[str, Any]:
    return evaluate(
        scale_dir(scale) / "candidate.json",
        candidate,
        run_id,
        scale_dir(scale) / "artifacts",
        budget_seconds,
        "cuda",
        64,
        32,
        None,
        paper_ids,
        1337,
        max_steps=max_steps,
    )


def run_scale(
    scale: dict[str, Any],
    iterations: int,
    budget_seconds: float,
    api_key: str,
    scale_test: bool = False,
    scale_test_steps: int | None = None,
    max_steps: int | None = None,
    reject_noop: bool = False,
) -> None:
    install_architecture(scale)
    rows = read_rows(scale)
    candidate = load_candidate(scale)
    if not any(row.get("phase") == "baseline" for row in rows):
        print(f"[{scale['name']}] baseline", flush=True)
        archive_iteration(scale, 0, "baseline", "", "base.py", candidate)
        metrics = run_trial(
            scale,
            candidate,
            f"{scale['name']}-baseline",
            [],
            budget_seconds,
            max_steps=max_steps,
        )
        row = public_row(scale, metrics, iteration=0, phase="baseline", status="baseline", idea="base.py", paper_id="")
        append_metrics(scale, row)
        rows.append(row)
        save_candidate(scale, candidate)
        print(f"[{scale['name']}] baseline bpb {row['bpb']}", flush=True)
        if scale_test:
            steps = int(row["training_steps"]) if scale_test_steps is None else scale_test_steps
            scale_test_trial(scale, candidate, 0, "baseline", "", steps)
    best_score = min(float(row["score"]) for row in rows if row.get("score") is not None)
    done = max((int(row["iteration"]) for row in rows if row.get("phase") != "baseline"), default=0)
    for iteration in range(done + 1, iterations + 1):
        rows = read_rows(scale)
        phase_hpo = hpo_remaining(rows) > 0
        paper_id = ""
        idea = ""
        print(f"[{scale['name']}] iteration {iteration} {'hpo' if phase_hpo else 'paper'}", flush=True)
        try:
            if phase_hpo:
                turn = HPO_TURNS - hpo_remaining(rows)
                proposal, idea = hpo_override(candidate, turn)
                phase = "hpo"
            else:
                hit = select_paper(api_key, scale, rows)
                paper_id = hit["arxiv_id"]
                print(f"[{scale['name']}] paper {paper_id} {hit.get('title', '')}", flush=True)
                proposal_arch = propose_architecture(
                    api_key,
                    MODEL_PATH.read_text(encoding="utf-8"),
                    hit,
                    candidate_json=json.dumps(candidate, indent=2),
                    best_score=best_score,
                    tried=tail_text(ledger_path(scale), limit=40),
                )
                idea = proposal_arch.idea
                current_hash = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
                proposal_hash = hashlib.sha256(proposal_arch.source.encode("utf-8")).hexdigest()
                if reject_noop and proposal_hash == current_hash:
                    install_architecture(scale)
                    append_metrics(
                        scale,
                        {
                            "scale": scale["name"],
                            "iteration": iteration,
                            "phase": "paper",
                            "status": "discard",
                            "idea": idea or "noop: proposal identical to current architecture",
                            "paper_id": paper_id,
                            "score": None,
                            "noop": True,
                        },
                    )
                    if paper_id:
                        record_citation(
                            {"arxiv_id": paper_id, "title": paper_id, "summary": "", "query": ""},
                            scale["name"],
                            idea or "noop",
                            "rejected",
                        )
                    print(f"[{scale['name']}] discard noop {paper_id}", flush=True)
                    continue
                MODEL_PATH.write_text(proposal_arch.source, encoding="utf-8")
                proposal = candidate
                phase = "paper"
            archive_iteration(scale, iteration, phase, paper_id, idea, proposal)
            metrics = run_trial(
                scale,
                proposal,
                f"{scale['name']}-i{iteration:03d}",
                [paper_id] if paper_id else [],
                budget_seconds,
                max_steps=max_steps,
            )
            if scale_test:
                try:
                    steps = (
                        int(metrics.get("training_steps") or 0)
                        if scale_test_steps is None
                        else scale_test_steps
                    )
                    scale_test_trial(scale, proposal, iteration, phase, paper_id, steps)
                except Exception as error:
                    print(f"[{scale['name']}] scale-test failed {error}", flush=True)
        except Exception as error:
            install_architecture(scale)
            append_metrics(
                scale,
                {
                    "scale": scale["name"],
                    "iteration": iteration,
                    "phase": "hpo" if phase_hpo else "paper",
                    "status": "crash",
                    "idea": idea or str(error)[:300],
                    "paper_id": paper_id,
                    "score": None,
                },
            )
            if paper_id:
                record_citation({"arxiv_id": paper_id, "title": paper_id, "summary": "", "query": ""}, scale["name"], idea or "crash", "rejected")
            print(f"[{scale['name']}] crash {error}", flush=True)
            continue
        improved = float(metrics["score"]) < best_score - MIN_IMPROVEMENT
        status = "keep" if improved else "discard"
        if improved:
            best_score = float(metrics["score"])
            candidate = proposal
            save_candidate(scale, candidate)
            keep_architecture(scale)
        else:
            install_architecture(scale)
        row = public_row(scale, metrics, iteration=iteration, phase=phase, status=status, idea=idea, paper_id=paper_id)
        append_metrics(scale, row)
        if paper_id:
            record_citation(
                {"arxiv_id": paper_id, "title": paper_id, "summary": "", "query": ""},
                scale["name"],
                idea,
                "applied" if improved else "rejected",
            )
        print(
            f"[{scale['name']}] {status} score {row['score']} bpb {row['bpb']} steps {row['training_steps']}",
            flush=True,
        )


def paper_titles() -> dict[str, str]:
    titles: dict[str, str] = {}
    for scale in SCALES:
        path = ledger_path(scale)
        if not path.exists():
            continue
        for row in load_rows(path):
            title = (row.get("title") or "").strip()
            arxiv_id = row.get("arxiv_id") or ""
            if arxiv_id and title:
                titles[arxiv_id] = title
    return titles


def short_title(title: str, arxiv_id: str) -> str:
    text = title.strip() or arxiv_id
    if len(text) > 42:
        text = text[:39].rstrip() + "..."
    return text


def score_parts(row: dict[str, Any]) -> tuple[float, float, float]:
    bpb = float(row["bpb"])
    accuracy = float(row.get("mean_benchmark_acc") or 0.0)
    count = float(row.get("parameter_count") or 0)
    return bpb, 2.0 * (1.0 - accuracy), 1e-9 * count


def score_agreement(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Replay the 0.01 keep rule on the composite score and on bits per byte alone."""
    usable = [row for row in rows if row.get("bpb") is not None and row.get("score") is not None]
    if not usable:
        return []
    best_score = float(usable[0]["score"])
    best_bpb = float(usable[0]["bpb"])
    decisions = []
    for row in usable[1:]:
        bpb, bench, param = score_parts(row)
        score_keep = float(row["score"]) < best_score - MIN_IMPROVEMENT
        bpb_keep = bpb < best_bpb - MIN_IMPROVEMENT
        decisions.append(
            {
                "iteration": row.get("iteration"),
                "phase": row.get("phase"),
                "logged": row.get("status"),
                "score_keep": score_keep,
                "bpb_keep": bpb_keep,
                "agree": score_keep == bpb_keep,
                "bpb": bpb,
                "bench_term": bench,
                "param_term": param,
                "score": float(row["score"]),
            }
        )
        if score_keep:
            best_score = float(row["score"])
        if bpb_keep:
            best_bpb = bpb
    return decisions


def _escape_tex(text: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(char, char) for char in text)


_CITE = re.compile(r"\[@(\*?)([A-Za-z0-9]+)\]")


def _prose_tex(part: str) -> str:
    pieces: list[str] = []
    last = 0
    for match in _CITE.finditer(part):
        pieces.append(_escape_tex(part[last:match.start()]))
        command = r"\citet*" if match.group(1) else r"\citet"
        pieces.append(command + "{" + match.group(2) + "}")
        last = match.end()
    pieces.append(_escape_tex(part[last:]))
    return "".join(pieces)


def _inline_tex(text: str) -> str:
    parts = text.split("`")
    rendered = []
    for index, part in enumerate(parts):
        if index % 2 == 1:
            rendered.append(_breakable_texttt(part))
        else:
            rendered.append(_prose_tex(part))
    return "".join(rendered)


def _breakable_texttt(part: str) -> str:
    escaped = _escape_tex(part)
    for token in ("/", ".", r"\textbackslash{}", r"\_"):
        escaped = escaped.replace(token, token + r"\allowbreak{}")
    return r"\texttt{" + escaped + "}"


def markdown_to_tex(text: str) -> str:
    lines = text.splitlines()
    if lines and lines[0].startswith("# "):
        lines = lines[1:]
    out: list[str] = []
    in_code = False
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.startswith("```"):
            out.append(r"\end{verbatim}" if in_code else r"\begin{verbatim}")
            in_code = not in_code
            index += 1
            continue
        if in_code:
            out.append(line)
            index += 1
            continue
        if line.startswith("|") and index + 1 < len(lines) and re.match(r"^\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)+\|?$", lines[index + 1]):
            rows = []
            while index < len(lines) and lines[index].startswith("|"):
                cells = [cell.strip() for cell in lines[index].strip().strip("|").split("|")]
                rows.append(cells)
                index += 1
            header, body = rows[0], rows[2:]
            spec = "l" * len(header)
            out.append(r"\begin{tabular}{" + spec + "}")
            out.append(r"\toprule")
            out.append(" & ".join(_inline_tex(cell) for cell in header) + r" \\")
            out.append(r"\midrule")
            for cells in body:
                out.append(" & ".join(_inline_tex(cell) for cell in cells) + r" \\")
            out.append(r"\bottomrule")
            out.append(r"\end{tabular}")
            out.append("")
            continue
        if line.startswith("### "):
            out.append(r"\subsubsection{" + _inline_tex(line[4:]) + "}")
        elif line.startswith("## "):
            out.append(r"\subsection{" + _inline_tex(line[3:]) + "}")
        elif line.strip() == "":
            out.append("")
        else:
            out.append(_inline_tex(line))
        index += 1
    return "\n".join(out).strip() + "\n"


def write_section_bodies() -> None:
    research = ROOT / "research"
    for name in ("introduction", "data", "methods"):
        source = research / f"{name}.md"
        if source.exists():
            (research / f"{name}_body.tex").write_text(markdown_to_tex(source.read_text(encoding="utf-8")), encoding="utf-8")


def _ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    cursor = 0
    while cursor < len(order):
        end = cursor
        while end + 1 < len(order) and values[order[end + 1]] == values[order[cursor]]:
            end += 1
        average = (cursor + end) / 2.0 + 1.0
        for index in range(cursor, end + 1):
            ranks[order[index]] = average
        cursor = end + 1
    return ranks


def _spearman(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3:
        return None
    rx, ry = _ranks(xs), _ranks(ys)
    mean_x = sum(rx) / len(rx)
    mean_y = sum(ry) / len(ry)
    numerator = sum((x - mean_x) * (y - mean_y) for x, y in zip(rx, ry))
    denom_x = sum((x - mean_x) ** 2 for x in rx) ** 0.5
    denom_y = sum((y - mean_y) ** 2 for y in ry) ** 0.5
    if denom_x == 0.0 or denom_y == 0.0:
        return None
    return numerator / (denom_x * denom_y)


def _replay(rows: list[dict[str, Any]], value_fn) -> list[bool]:
    if len(rows) < 2:
        return []
    best = value_fn(rows[0])
    flags = []
    for row in rows[1:]:
        value = value_fn(row)
        keep = value < best - MIN_IMPROVEMENT
        flags.append(keep)
        if keep:
            best = value
    return flags


def _rule_word(flag: bool) -> str:
    return "keep" if flag else "discard"


def _architecture_edit(scale_name: str) -> str:
    path = SCALES_ROOT / scale_name / "architecture.py"
    if not path.exists():
        return ""
    text = path.read_text(encoding="utf-8")
    if not text.startswith('"""'):
        return ""
    document = text[3 : text.find('"""', 3)]
    kept: list[str] = []
    for line in document.splitlines():
        stripped = line.strip()
        if not kept and (
            stripped.startswith("Architecture edit")
            or stripped.startswith("Paper edit")
            or stripped.startswith("One paper edit")
        ):
            kept.append(stripped)
        elif kept and stripped and not stripped.startswith("A practical"):
            kept.append(stripped)
        elif kept:
            break
    return " ".join(kept)


def _architecture_family(text: str) -> str:
    lowered = text.lower()
    has_layerscale = ("layerscale" in lowered) or ("layer_scale" in lowered) or ("ls_gamma" in lowered)
    has_parallel = ("parallel residual" in lowered) or ("parallel attn" in lowered) or (
        "palm/gpt-j parallel" in lowered
    ) or ("parallel attention" in lowered)
    if has_layerscale and has_parallel:
        return "LayerScale on parallel residuals"
    if has_layerscale:
        return "LayerScale"
    if has_parallel:
        return "parallel residuals"
    return "other / baseline-like"


def final_architecture_lines() -> list[str]:
    lines = [
        "## Final architectures",
        "",
        "Each width ends with its own `scales/<name>/architecture.py`. The five files are pairwise distinct by SHA-256; no two widths share an identical kept file. They are not five unrelated designs. The kept edits collapse into two families: PaLM/GPT-J parallel residuals (attention and MLP from the same pre-norm state, summed in one skip), and LayerScale (learnable per-channel residual multipliers), alone or on top of parallel residuals. Width, depth, heads, and feed-forward size still follow the scale table in `data.md`; only the block topology differs across keeps.",
        "",
        "| Scale | SHA-256 | Bytes | Family | Last keep |",
        "|---|---|---:|---|---|",
    ]
    digests: list[str] = []
    families: dict[str, list[str]] = {}
    edit_notes: list[str] = []
    for scale in SCALES:
        path = architecture_path(scale)
        if not path.exists():
            lines.append(f"| {scale['name']} |  |  |  | missing |")
            continue
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        digests.append(digest)
        text = raw.decode("utf-8", errors="replace")
        family = _architecture_family(text)
        families.setdefault(family, []).append(scale["name"])
        edit = _architecture_edit(scale["name"]) or "(no edit banner)"
        edit_notes.append(f"{scale['name']}: {edit}")
        rows = read_rows(scale)
        keeps = [row for row in rows if row.get("status") == "keep"]
        if keeps:
            keep = keeps[-1]
            last = f"i{int(keep['iteration'])}"
            if keep.get("paper_id"):
                last += f" / {keep['paper_id']}"
            elif keep.get("phase"):
                last += f" / {keep['phase']}"
        else:
            last = "none"
        lines.append(
            f"| {scale['name']} | `{digest[:12]}` | {len(raw)} | {family} | {last} |"
        )
    lines.append("")
    lines.append(
        f"Distinct file hashes: {len(set(digests))} of {len(digests)}. "
        "Family counts: "
        + ", ".join(f"{name} ({', '.join(members)})" for name, members in families.items())
        + "."
    )
    lines.append("")
    lines.append(
        "So the search did produce a different on-disk keep at every width, but the inductive bias that survived is narrow: three widths kept parallel residuals without LayerScale (10M, 150M, 200M), and two kept LayerScale (50M on parallel residuals, 100M as CaiT-style LayerScale). The 10M and 150M files are not byte-identical—their banners and a few lines differ—but they implement the same parallel-residual change relative to the sequential sandwich baseline."
    )
    lines.append("")
    lines.append("Edit banners from each file:")
    lines.append("")
    for note in edit_notes:
        lines.append(f"- {note}")
        lines.append("")
    return lines


def ledger_index() -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    found: dict[str, dict[str, str]] = {}
    titles: dict[str, str] = {}
    for scale in SCALES:
        path = ledger_path(scale)
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines()[1:]:
            parts = line.split("\t")
            if len(parts) < 6 or not parts[1].strip():
                continue
            arxiv_id = parts[1].strip()
            title = parts[2].strip().replace("|", "/")
            status = parts[5].strip()
            label = {"applied": "keep", "rejected": "discard"}.get(status, status or "-")
            found.setdefault(arxiv_id, {})[scale["name"]] = label
            titles.setdefault(arxiv_id, title)
    return found, titles


def transfer_lines() -> list[str]:
    found, titles = ledger_index()
    notes = {path.stem for path in (ROOT / "research" / "papers").glob("*.md")}
    missing = sorted(arxiv_id for arxiv_id in found if arxiv_id not in notes)
    kept_ids = [arxiv_id for arxiv_id, statuses in found.items() if "keep" in statuses.values()]

    def sort_key(arxiv_id: str) -> tuple[int, str]:
        names = [scale["name"] for scale in SCALES]
        kept_at = [names.index(name) for name, label in found[arxiv_id].items() if label == "keep"]
        return (min(kept_at) if kept_at else len(names), arxiv_id)

    lines = [
        "## Cross-scale outcomes",
        "",
        "Each scale has its own ledger. A paper is a keep at a width when that ledger marks it applied, and a discard when the ledger marks it rejected. The table lists every paper kept at least once and the outcome at every width where it was also tried.",
        "",
        "| Paper | Title | " + " | ".join(scale["name"] for scale in SCALES) + " |",
        "|---|---|" + "|".join("---" for _ in SCALES) + "|",
    ]
    kept_twice = 0
    kept_then_discarded = 0
    kept_once_only = 0
    for arxiv_id in sorted(kept_ids, key=sort_key):
        cells = []
        keep_count = 0
        discard_count = 0
        for scale in SCALES:
            label = found[arxiv_id].get(scale["name"], "-")
            cells.append(label)
            keep_count += label == "keep"
            discard_count += label == "discard"
        if keep_count > 1:
            kept_twice += 1
        elif discard_count:
            kept_then_discarded += 1
        else:
            kept_once_only += 1
        title = short_title(titles.get(arxiv_id, ""), arxiv_id)
        if len(title) > 32:
            title = title[:29].rstrip() + "..."
        lines.append(f"| {arxiv_id} | {title} | " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            (
                f"{len(kept_ids)} papers were kept at least once. {kept_twice} were kept at two widths. "
                f"{kept_then_discarded} were kept at one width and discarded at another. "
                f"{kept_once_only} were kept at one width and have not been tried at another width in these logs."
            ),
            "",
            "The logged idea is the edit that was written into the model. It is not a check that the edit implements the named paper. At each finished width, most paper turns repeat the change already kept there.",
            "",
            "| Scale | Paper trials | Mention parallel | Mention LayerScale |",
            "|---|---:|---:|---:|",
        ]
    )
    for scale in SCALES:
        papers = [row for row in read_rows(scale) if row.get("phase") == "paper" and row.get("idea")]
        parallel = sum(1 for row in papers if "parallel" in str(row["idea"]).lower())
        layerscale = sum(1 for row in papers if "layerscale" in str(row["idea"]).lower())
        lines.append(f"| {scale['name']} | {len(papers)} | {parallel} | {layerscale} |")
    lines.extend(
        [
            "",
            f"Notes under `research/papers` cover {len(found) - len(missing)} of {len(found)} ledger ids.",
            "",
        ]
    )
    if missing:
        lines.append("Missing notes: " + ", ".join(missing) + ".")
        lines.append("")
    return lines


def write_score_report(bundles: list[tuple[dict[str, Any], list[dict[str, Any]]]]) -> str:
    lines = [
        "# Score measurement",
        "",
        "The search minimizes `score = bpb + 2.0 * (1 - mean_benchmark_acc) + 1e-9 * parameter_count`. A trial is kept when that score falls by at least 0.01. The tables replay that same threshold on the logged score, on bits per byte alone, on bits per byte plus the parameter term (quiz removed), and on bits per byte plus the quiz term (parameter term removed). A flip is a trial where two of those rules disagree. In the second table, vs BPB, No quiz, and No param are those flip counts. Spearman correlation is between the composite and bits per byte across scored trials, including the baseline. Numbers are whatever `scales/*/metrics.jsonl` contains when this file is generated. Each width is finished when its log reaches iteration 100.",
        "",
        "| Scale | Scored | Crashes | Start BPB | Best BPB | Start score | Best score | Spearman |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    bench_values: list[float] = []
    param_values: list[float] = []
    disagreements: list[str] = []
    kept_notes: list[str] = []
    rule_rows: list[str] = []
    for scale, rows in bundles:
        logged = read_rows(scale)
        crashes = sum(1 for row in logged if row.get("status") == "crash")
        finished = any(row.get("iteration") == 100 for row in logged)
        if not rows:
            lines.append(f"| {scale['name']} | 0 | {crashes} |  |  |  |  |  |")
            rule_rows.append(f"| {scale['name']} | 0 | 0 | 0 | 0 | 0 | 0 |")
            continue
        bench_values.extend(score_parts(row)[1] for row in rows)
        param_values.extend(score_parts(row)[2] for row in rows)
        correlation = _spearman([float(row["score"]) for row in rows], [float(row["bpb"]) for row in rows])
        correlation_text = "n/a" if correlation is None else f"{correlation:.3f}"
        lines.append(
            f"| {scale['name']} | {len(rows)} | {crashes} | {float(rows[0]['bpb']):.3f} | {min(float(row['bpb']) for row in rows):.3f} | {float(rows[0]['score']):.3f} | {min(float(row['score']) for row in rows):.3f} | {correlation_text} |"
        )
        composite = _replay(rows, lambda row: float(row["score"]))
        bpb_only = _replay(rows, lambda row: float(row["bpb"]))
        no_quiz = _replay(rows, lambda row: float(row["bpb"]) + score_parts(row)[2])
        no_param = _replay(rows, lambda row: float(row["bpb"]) + score_parts(row)[1])
        logged_keeps = sum(1 for row in rows if row.get("status") == "keep")
        rule_rows.append(
            "| {name} | {logged} | {composite} | {bpb} | {flip_bpb} | {flip_quiz} | {flip_param} |".format(
                name=scale["name"],
                logged=logged_keeps,
                composite=sum(composite),
                bpb=sum(bpb_only),
                flip_bpb=sum(left != right for left, right in zip(composite, bpb_only)),
                flip_quiz=sum(left != right for left, right in zip(composite, no_quiz)),
                flip_param=sum(left != right for left, right in zip(composite, no_param)),
            )
        )
        for row, score_keep, bpb_keep in zip(rows[1:], composite, bpb_only):
            if score_keep == bpb_keep:
                continue
            paper = row.get("paper_id") or "-"
            disagreements.append(
                f"| {scale['name']} | {row.get('iteration')} | {row.get('phase')} | {paper} | {_rule_word(score_keep)} | {_rule_word(bpb_keep)} | {float(row['bpb']):.3f} | {float(row['score']):.3f} |"
            )
        kept = [row for row in rows if row.get("status") == "keep"]
        current = kept[-1] if kept else rows[0]
        state = "finished" if finished else "still running"
        edit = _architecture_edit(scale["name"])
        idea = " ".join(str(current.get("idea") or "").split())
        if len(idea) > 160:
            idea = idea[:157].rstrip() + "..."
        label = "Last composite keep" if kept else "Baseline, with no keep yet"
        where = f"paper {current.get('paper_id')}" if current.get("paper_id") else str(current.get("phase"))
        note = (
            f"{scale['name']} ({state}). {label}: iteration {current.get('iteration')} ({where}), "
            f"learning rate {current.get('learning_rate')}, weight decay {current.get('weight_decay')}, "
            f"{int(current.get('training_steps') or 0)} steps, "
            f"bits per byte {float(current['bpb']):.3f}, score {float(current['score']):.3f}. "
            f"Logged change: {idea}."
        )
        if edit:
            note += " " + edit
        kept_notes.append(note)
    lines.extend(
        [
            "",
            "| Scale | Logged | Composite | BPB only | vs BPB | No quiz | No param |",
            "|---|---:|---:|---:|---:|---:|---:|",
            *rule_rows,
            "",
        ]
    )
    if bench_values and param_values:
        lines.append(
            f"Across the scored trials in this file, the quiz term ranges from {min(bench_values):.3f} to {max(bench_values):.3f} and the parameter term ranges from {min(param_values):.3f} to {max(param_values):.3f}. The quiz term is the same order of magnitude as bits per byte. The parameter term moves a keep only when an edit changes the parameter count by about ten million or more."
        )
        lines.append("")
    lines.append("## Trials where the composite and bits per byte disagree")
    lines.append("")
    if disagreements:
        lines.extend(
            [
                "| Scale | Iteration | Phase | Paper | Composite | Bits per byte | BPB | Score |",
                "|---|---:|---|---|---|---|---:|---:|",
                *disagreements,
                "",
            ]
        )
    else:
        lines.append("No scored trial in the current logs flips between the composite and bits per byte.")
        lines.append("")
    lines.append("## Kept files")
    lines.append("")
    lines.append("The file on disk is the last composite keep. Its bits per byte can be worse than the best bits per byte in the table above, because a discarded trial can improve bits per byte without clearing the 0.01 composite threshold.")
    lines.append("")
    if kept_notes:
        for note in kept_notes:
            lines.append(note)
            lines.append("")
    else:
        lines.append("No scale has a scored trial yet.")
        lines.append("")
    lines.extend(final_architecture_lines())
    lines.extend(unchanged_lines(bundles))
    lines.extend(final_pretrain_lines(bundles))
    lines.extend(transfer_lines())
    return "\n".join(lines).rstrip() + "\n"


def final_pretrain_lines(bundles: list[tuple[dict[str, Any], list[dict[str, Any]]]]) -> list[str]:
    lines = [
        "## Full-data final train",
        "",
        "After search, each kept architecture is trained for one ordered pass over the 50M-token train shard, then scored on the full validation shard and every labeled example of the ten tasks. The search score used a 60-second budget and 64 questions per task. The table compares the last search keep with that full-data run when `scales/<name>/final/metrics.json` exists.",
        "",
        "| Scale | Search BPB | Final BPB | Search score | Final score | Search quiz | Final quiz | Final steps |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    any_final = False
    for scale, rows in bundles:
        keeps = [row for row in rows if row.get("status") == "keep"]
        if not keeps:
            continue
        keep = keeps[-1]
        path = scale_dir(scale) / "final" / "metrics.json"
        if not path.exists():
            lines.append(
                f"| {scale['name']} | {float(keep['bpb']):.3f} |  | {float(keep['score']):.3f} |  | "
                f"{100.0 * float(keep['mean_benchmark_acc']):.1f}% |  |  |"
            )
            continue
        any_final = True
        final = json.loads(path.read_text(encoding="utf-8"))
        lines.append(
            f"| {scale['name']} | {float(keep['bpb']):.3f} | {float(final['bpb']):.3f} | "
            f"{float(keep['score']):.3f} | {float(final['score']):.3f} | "
            f"{100.0 * float(keep['mean_benchmark_acc']):.1f}% | "
            f"{100.0 * float(final['mean_benchmark_acc']):.1f}% | "
            f"{int(final['training_steps'])} |"
        )
    lines.append("")
    if not any_final:
        lines.append("No full-data run has been written yet.")
        lines.append("")
    return lines


def unchanged_lines(bundles: list[tuple[dict[str, Any], list[dict[str, Any]]]]) -> list[str]:
    lines = [
        "## Unchanged trials",
        "",
        "The seed is fixed, and the budget is one minute of wall clock rather than a fixed step count. A scored trial is a repeat when its score, bits per byte, step count, and parameter count match an earlier scored trial at the same width. The same code can still produce a different score when that minute fits a different number of steps. Crashes are not included.",
        "",
        "| Scale | Scored | Distinct outcomes | Repeats |",
        "|---|---:|---:|---:|",
    ]
    for scale, rows in bundles:
        keys = [
            (row.get("score"), row.get("bpb"), row.get("training_steps"), row.get("parameter_count"))
            for row in rows
        ]
        distinct = len(set(keys))
        lines.append(f"| {scale['name']} | {len(rows)} | {distinct} | {len(keys) - distinct} |")
    lines.extend(
        [
            "",
            "Where a trial saved its source, that file can be compared with the kept architecture. Same steps, different score counts kept-architecture copies that share a learning rate, weight decay, and step count but not a score. Scales from before the source copy was added have no saved files.",
            "",
            "| Scale | Saved sources | Distinct files | Identical to kept | Step span | Same steps, different score |",
            "|---|---:|---:|---:|---|---:|",
        ]
    )
    for scale, rows in bundles:
        by_run = {row.get("run_id"): row for row in rows}
        folder = scale_dir(scale) / "artifacts"
        paths = sorted(folder.glob("*/source.py")) if folder.exists() else []
        arch_path = architecture_path(scale)
        arch = hashlib.sha256(arch_path.read_bytes()).hexdigest() if arch_path.exists() else ""
        digests = [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]
        grouped: dict[tuple[Any, Any, Any], set[Any]] = {}
        kept_steps: list[int] = []
        for path, digest in zip(paths, digests):
            if digest != arch:
                continue
            row = by_run.get(path.parent.name) or {}
            if row.get("training_steps") is not None:
                kept_steps.append(int(row["training_steps"]))
            key = (row.get("learning_rate"), row.get("weight_decay"), row.get("training_steps"))
            grouped.setdefault(key, set()).add(row.get("score"))
        conflicts = sum(1 for scores in grouped.values() if len(scores) > 1)
        identical = sum(1 for digest in digests if digest == arch)
        if not kept_steps:
            step_span = ""
        elif min(kept_steps) == max(kept_steps):
            step_span = str(min(kept_steps))
        else:
            step_span = f"{min(kept_steps)}-{max(kept_steps)}"
        lines.append(
            f"| {scale['name']} | {len(paths)} | {len(set(digests))} | {identical} | {step_span} | {conflicts} |"
        )
    lines.append("")
    return lines


def write_paper_appendix() -> None:
    records: dict[str, dict[str, Any]] = {}
    for scale in SCALES:
        path = ledger_path(scale)
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines()[1:]:
            parts = line.split("\t")
            if len(parts) < 6 or not parts[1].strip():
                continue
            arxiv_id = parts[1].strip()
            title = parts[2].strip().replace("|", "/")
            year = parts[4].strip() or "?"
            label = {"applied": "keep", "rejected": "discard"}.get(parts[5].strip(), parts[5].strip())
            record = records.setdefault(arxiv_id, {"title": title, "year": year, "scales": {}})
            if title and not record["title"]:
                record["title"] = title
            if year != "?" and record["year"] == "?":
                record["year"] = year
            record["scales"][scale["name"]] = label
    lines = [
        r"\section{Papers tried}",
        (
            "Every arXiv id in a scale ledger is listed once. "
            "A cell is a keep or a discard at that width, and blank when that width has not tried the paper. "
            r"The note for each id is under \texttt{research/\allowbreak{}papers/}. "
        ),
        r"\small",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{longtable}{@{}ll>{\raggedright\arraybackslash}p{2.4in}lllll@{}}",
        r"\toprule",
        r"arXiv & Year & Title & 10M & 50M & 100M & 150M & 200M \\",
        r"\midrule",
        r"\endhead",
    ]
    ordered = sorted(records, key=lambda arxiv_id: (records[arxiv_id]["year"], arxiv_id), reverse=True)
    for arxiv_id in ordered:
        record = records[arxiv_id]
        cells = [record["scales"].get(scale["name"], "") for scale in SCALES]
        lines.append(
            r"\href{https://arxiv.org/abs/"
            + arxiv_id
            + "}{"
            + arxiv_id
            + "} & "
            + _escape_tex(str(record["year"]))
            + " & "
            + _escape_tex(record["title"])
            + " & "
            + " & ".join(cells)
            + r" \\"
        )
    lines.extend([r"\bottomrule", r"\end{longtable}", r"\normalsize", ""])
    (ROOT / "research" / "appendix_papers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_report() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    titles = paper_titles()
    figure, axis = plt.subplots(figsize=(8, 4.5))
    pareto_notes: list[str] = ["scale\tpaper_id\ttitle\tbpb\tparameters\tidea"]
    bundles: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    for scale in SCALES:
        rows = [row for row in read_rows(scale) if row.get("bpb") is not None]
        bundles.append((scale, rows))
        if not rows:
            continue
        xs = [row["iteration"] for row in rows]
        ys = []
        best = None
        for row in rows:
            value = float(row["bpb"])
            best = value if best is None else min(best, value)
            ys.append(best)
        axis.plot(xs, ys, label=scale["name"])
        for row in rows:
            if row.get("status") == "keep" and row.get("paper_id"):
                title = titles.get(row["paper_id"], row["paper_id"])
                pareto_notes.append(
                    f"{scale['name']}\t{row['paper_id']}\t{title}\t{row['bpb']}\t{row.get('parameter_count')}\t{row.get('idea', '')[:80]}"
                )
    axis.set_xlabel("Iteration")
    axis.set_ylabel("Best validation bits per byte")
    axis.legend(frameon=False)
    axis.grid(True, color="#dddddd")
    figure.tight_layout()
    figure.savefig(FIGURE_DIR / "best_bpb_by_iteration.png", dpi=160)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 4.5))
    for scale, rows in bundles:
        kept = [row for row in rows if row.get("status") in {"baseline", "keep"}]
        if not kept:
            continue
        axis.scatter(
            [row.get("parameter_count") or scale["target"] for row in kept],
            [row["bpb"] for row in kept],
            label=scale["name"],
        )
        for row in kept:
            if row.get("paper_id"):
                label = short_title(titles.get(row["paper_id"], ""), row["paper_id"])
                axis.annotate(label, (row.get("parameter_count") or scale["target"], row["bpb"]), fontsize=7)
    axis.set_xlabel("Parameter count")
    axis.set_ylabel("Validation bits per byte")
    axis.legend(frameon=False)
    axis.grid(True, color="#dddddd")
    figure.tight_layout()
    figure.savefig(FIGURE_DIR / "pareto_bpb.png", dpi=160)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 4.5))
    for scale, rows in bundles:
        if not rows:
            continue
        xs = [row["iteration"] for row in rows]
        bench = [score_parts(row)[1] for row in rows]
        axis.plot(xs, bench, label=scale["name"])
    axis.set_xlabel("Iteration")
    axis.set_ylabel("Benchmark term, 2(1 - accuracy)")
    axis.legend(frameon=False)
    axis.grid(True, color="#dddddd")
    figure.tight_layout()
    figure.savefig(FIGURE_DIR / "score_bench_term.png", dpi=160)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 4.5))
    for scale, rows in bundles:
        if not rows:
            continue
        best = None
        xs = []
        ys = []
        for row in rows:
            value = float(row["score"])
            best = value if best is None else min(best, value)
            xs.append(row["iteration"])
            ys.append(best)
        axis.plot(xs, ys, label=scale["name"])
    axis.set_xlabel("Iteration")
    axis.set_ylabel("Best search score")
    axis.legend(frameon=False)
    axis.grid(True, color="#dddddd")
    figure.tight_layout()
    figure.savefig(FIGURE_DIR / "best_score_by_iteration.png", dpi=160)
    plt.close(figure)

    agreement_lines = ["scale\titeration\tphase\tlogged\tscore_keep\tbpb_keep\tagree\tbpb\tbench_term\tparam_term\tscore"]
    for scale, rows in bundles:
        for item in score_agreement(rows):
            agreement_lines.append(
                f"{scale['name']}\t{item['iteration']}\t{item['phase']}\t{item['logged']}\t{int(item['score_keep'])}\t{int(item['bpb_keep'])}\t{int(item['agree'])}\t{item['bpb']:.6f}\t{item['bench_term']:.6f}\t{item['param_term']:.6f}\t{item['score']:.6f}"
            )
    (FIGURE_DIR / "keeps.tsv").write_text("\n".join(pareto_notes) + "\n", encoding="utf-8")
    (FIGURE_DIR / "score_agreement.tsv").write_text("\n".join(agreement_lines) + "\n", encoding="utf-8")
    results = ROOT / "research" / "results.md"
    results.write_text(write_score_report(bundles), encoding="utf-8")
    (ROOT / "research" / "results_body.tex").write_text(markdown_to_tex(results.read_text(encoding="utf-8")), encoding="utf-8")
    write_section_bodies()
    write_paper_appendix()


def scale_test_trial(
    home: dict[str, Any],
    home_candidate: dict[str, Any],
    iteration: int,
    phase: str,
    paper_id: str,
    steps: int,
) -> None:
    """Train the model.py just evaluated at every other width for a fixed step count.

    The home trial has already run. This does not write the other scales' ledgers.
    """
    if steps < 1:
        return
    out_dir = scale_dir(home) / "scale-test"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "metrics.jsonl"
    done: set[tuple[int, str]] = set()
    if log_path.exists():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            previous = json.loads(line)
            if previous.get("status") != "crash":
                done.add((int(previous.get("iteration") or 0), str(previous.get("scale"))))
    for other in SCALES:
        if other["name"] == home["name"]:
            continue
        if (iteration, other["name"]) in done:
            print(f"[{home['name']}] scale-test {other['name']} already logged", flush=True)
            continue
        candidate = candidate_for(
            other,
            max_seq_len=home_candidate["max_seq_len"],
            learning_rate=home_candidate["learning_rate"],
            weight_decay=home_candidate["weight_decay"],
            batch_size=home_candidate["batch_size"],
            beta1=home_candidate["beta1"],
            beta2=home_candidate["beta2"],
            seed=home_candidate["seed"],
        )
        run_id = f"{home['name']}-i{iteration:03d}-at-{other['name']}"
        print(f"[{home['name']}] scale-test {other['name']} {steps} steps", flush=True)
        try:
            metrics = evaluate(
                out_dir / f"{run_id}-candidate.json",
                candidate,
                run_id,
                out_dir / "artifacts",
                max(float(steps) * 5.0, 600.0),
                "cuda",
                64,
                32,
                None,
                [paper_id] if paper_id else [],
                1337,
                max_steps=steps,
            )
        except Exception as error:
            crashed = {
                "home": home["name"],
                "iteration": iteration,
                "phase": phase,
                "paper_id": paper_id,
                "scale": other["name"],
                "status": "crash",
                "steps_requested": steps,
                "idea": str(error)[:300],
                "score": None,
            }
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(crashed) + "\n")
            print(f"[{home['name']}] scale-test {other['name']} crash {error}", flush=True)
            continue
        trained = metrics.get("candidate") or candidate
        trained_steps = int(metrics.get("training_steps") or 0)
        seq = int(trained.get("max_seq_len") or candidate["max_seq_len"])
        batch = int(trained.get("batch_size") or candidate["batch_size"])
        row = {
            "home": home["name"],
            "iteration": iteration,
            "phase": phase,
            "paper_id": paper_id,
            "scale": other["name"],
            "status": "ok",
            "steps_requested": steps,
            "target_parameters": other["target"],
            "score": metrics.get("score"),
            "bpb": metrics.get("bpb"),
            "validation_loss": metrics.get("validation_loss"),
            "mean_benchmark_acc": metrics.get("mean_benchmark_acc"),
            "task_accuracy": metrics.get("task_accuracy"),
            "parameter_count": metrics.get("parameter_count"),
            "training_seconds": metrics.get("training_seconds"),
            "training_steps": trained_steps,
            "tokens": trained_steps * batch * seq,
            "learning_rate": trained.get("learning_rate"),
            "weight_decay": trained.get("weight_decay"),
            "run_id": metrics.get("run_id"),
        }
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        print(
            f"[{home['name']}] scale-test {other['name']} score {row['score']} bpb {row['bpb']} steps {trained_steps}",
            flush=True,
        )



def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--budget-seconds", type=float, default=BUDGET_SECONDS)
    parser.add_argument("--scales", default=",".join(scale["name"] for scale in SCALES))
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument(
        "--scale-test",
        action="store_true",
        help="After each trial, train that same model at the other widths. Pair with --steps N for a fixed step count; without --steps, reuse the home trial's step count.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Fixed optimizer steps for --scale-test at every other width (e.g. --scale-test --steps 200).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Cap each search trial at this many optimizer steps (Study 2 fixed-step mode).",
    )
    parser.add_argument(
        "--reject-noop",
        action="store_true",
        help="Discard paper proposals whose source hash matches the current architecture without training.",
    )
    args = parser.parse_args()
    if args.report_only:
        write_report()
        return
    if args.steps is not None and not args.scale_test:
        raise SystemExit("--steps requires --scale-test")
    if args.steps is not None and args.steps < 1:
        raise SystemExit("--steps must be a positive step count")
    if args.max_steps is not None and args.max_steps < 1:
        raise SystemExit("--max-steps must be a positive step count")
    if args.max_steps is not None:
        # Wall-clock must cover the fixed step count on the largest width.
        args.budget_seconds = max(float(args.budget_seconds), float(args.max_steps) * 5.0, 600.0)
    if args.scale_test and args.steps is not None:
        args.budget_seconds = max(float(args.budget_seconds), float(args.steps) * 5.0, 600.0)
    original = SCALES_ROOT / "original_model.py"
    if not original.exists():
        shutil.copy2(MODEL_PATH, original)
    api_key = load_api_key()
    if not api_key:
        raise SystemExit("XAI_API_KEY is missing from .env")
    selected = {name.strip() for name in args.scales.split(",") if name.strip()}
    for scale in SCALES:
        if scale["name"] not in selected:
            continue
        run_scale(
            scale,
            args.iterations,
            args.budget_seconds,
            api_key,
            scale_test=args.scale_test,
            scale_test_steps=args.steps,
            max_steps=args.max_steps,
            reject_noop=args.reject_noop,
        )
    shutil.copy2(original, MODEL_PATH)
    write_report()


if __name__ == "__main__":
    main()
