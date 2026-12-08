"""Compare retrieval methods on the published HippoRAG 2 shared 2Wiki corpus."""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from hashlib import file_digest
from importlib.metadata import version
import json
from pathlib import Path
import pickle
import platform
import runpy
from string import Template
from time import perf_counter

import numpy as np
import requests

from repar.dense_index import DenseKnowledgeIndex, GENERAL_SOLVER_VERSIONS, ORDERED_V5_VERSIONS, load_encoder, query_vector
from repar.io import append_jsonl, digest, read_json, read_jsonl, write_json
from repar.model_support import BoundedLLMClient
from repar.retrieval import build_postings, rank_bm25
from repar.v4 import research
from repar.v4.memory import EvidenceMemory
from repar.v3.workflow import StructuredOutputError
from repar.v4.prior import REASONED_ANSWER_SCHEMA, REASONED_FORMAT, read_reasoned, revise_messages
from repar.v5 import answer_messages as general_answer_messages


METHODS = ("bm25", "dense", "repar")
DEPLOYMENT_PROPERTIES = ("model_path", "model_alias", "build_info", "total_slots",
                         "default_generation_settings", "chat_template")


def sha256(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load_library(config):
    path = Path(config["output"]) / "upstream" / config["corpus"]
    if sha256(path) != config["corpus_sha256"]:
        raise ValueError("Unexpected corpus revision")
    rows = read_json(path)
    if len(rows) != config["passage_count"] or len({r["title"] for r in rows}) != len(rows):
        raise ValueError("Unexpected corpus coverage")
    # Wikipedia articles have no shared natural order. Source order derives
    # from titles so the release's pooled question neighborhoods play no role.
    rows.sort(key=lambda r: (r["title"].casefold(), r["title"]))
    texts, spans, start = [], [], 0
    for i, row in enumerate(rows):
        text = row["title"] + "\n" + row["text"]
        end = start + len(text)
        spans.append({"id": i, "title": row["title"], "start": start, "end": end})
        texts.append(text)
        start = end + 2
    context = "\n\n".join(texts)
    boundaries = [(p["start"], spans[i + 1]["start"] if i + 1 < len(spans) else p["end"])
                  for i, p in enumerate(spans)]
    return context, spans, boundaries


def solver_config(config):
    solver = read_json(config["solver_config"])
    if reference := config.get("deployment_reference"):
        props = read_json(reference)["deployments"]["solver"]["props"]
        deployment = {"reference": reference, "props": props,
                      "context_per_slot": props["default_generation_settings"]["n_ctx"]}
    else:
        deployment = json.loads(Path(config["deployment_state"]).read_text(encoding="utf-8-sig"))
    solver.update(context_window=int(deployment["context_per_slot"]), deployment_id=config["experiment_id"],
                  index_version="embeddinggemma-tree-entity-source-spans-v1",
                  answer_evidence_tokens=config["evidence_tokens"])
    return solver, deployment


def prepare_library(config, solver, context, sources, boundaries):
    output = Path(config["output"])
    build_path, dense_path, graph_path = (output / name for name in ("indexes.json", "dense.pkl", "repar.pkl"))
    if build_path.is_file():
        done = read_json(build_path)
        if done["context_sha256"] != digest(context) or any(sha256(path) != done[path.name]
                                                            for path in (dense_path, graph_path)):
            raise ValueError("Frozen shared index differs from its manifest")
        return done
    started = perf_counter()
    index = DenseKnowledgeIndex(context, solver, source_spans=boundaries, build_graph=False)
    index.save(dense_path)
    print(f"DENSE INDEX {len(index.spans)} chunks", flush=True)
    index._build_graph()
    index.save(graph_path)
    write_json(output / "sources.json", sources)
    done = {
        "context_sha256": digest(context), "dense.pkl": sha256(dense_path), "repar.pkl": sha256(graph_path),
        "passages": len(sources), "chunks": len(index.spans), "body_embedding_tokens": sum(index.chunk_tokens),
        "wall_seconds": perf_counter() - started, "stats": index.stats,
    }
    write_json(build_path, done)
    print(f"SHARED INDEX {len(sources)} passages, {done['wall_seconds']:.1f} s", flush=True)
    return done


def load_cases(config, context, sources):
    path = Path(config["output"]) / "upstream" / config["questions"]
    if sha256(path) != config["questions_sha256"]:
        raise ValueError("Unexpected question revision")
    rows = read_json(path)
    if len(rows) != config["question_count"] or len({r["_id"] for r in rows}) != len(rows):
        raise ValueError("Unexpected question coverage")
    by_title = {p["title"]: p for p in sources}
    cases = {}
    for row in rows:
        texts = dict(row["context"])
        passages, sentences, invalid = set(), [], 0
        for title, sentence_id in row["supporting_facts"]:
            p = by_title[title]
            lines = texts[title]
            passage_start = p["start"] + len(title) + 1
            if context[passage_start:p["end"]] != " ".join(lines):
                raise ValueError(f"Gold text differs from corpus for {row['_id']}")
            passages.add(p["id"])
            if not 0 <= sentence_id < len(lines) or not lines[sentence_id].strip():
                invalid += 1
                continue
            start = passage_start + sum(len(t) + 1 for t in lines[:sentence_id])
            sentences.append((start, start + len(lines[sentence_id])))
        answer = row["answer"]
        answers = [answer] if isinstance(answer, str) else list(answer)
        answers.extend(row.get("answer_aliases", []))
        if not passages or not answers:
            raise ValueError(f"Missing benchmark annotations for {row['_id']}")
        cases[row["_id"]] = {"question": row["question"], "answers": list(dict.fromkeys(answers)),
                             "passages": sorted(passages), "sentences": sentences, "invalid_sentences": invalid}
    return cases


def load_template(config, *, include_prompt=True):
    root = Path(config["upstream_code"]) / "src/hipporag"
    template = root / "prompts/templates/rag_qa_musique.py"
    evaluator = root / "utils/eval_utils.py"
    prompt = runpy.run_path(str(template))["prompt_template"] if include_prompt else None
    files = (template, evaluator) if include_prompt else (evaluator,)
    return prompt, runpy.run_path(str(evaluator))["normalize_answer"], {path.as_posix(): sha256(path) for path in files}


def open_index(path, solver):
    with path.open("rb") as stream:
        index = pickle.load(stream)
    index.config = solver
    return index


def ranked_prefix(ranked, index, client, budget):
    blocks, records = [], []

    def measure(count):
        for i, score in ranked[len(records):count]:
            record = index.record(i, score)
            records.append(record)
            blocks.append(EvidenceMemory.block(record))
        text = "\n\n".join(blocks[:count])
        return len(client.tokenize(text)), text

    count, lower = min(32, len(ranked)), 0
    upper = None
    text, tokens = "", 0
    while count:
        length, candidate = measure(count)
        if length <= budget:
            lower, text, tokens = count, candidate, length
            if lower == len(ranked):
                break
            count = (lower + upper) // 2 if upper else min(2 * count, len(ranked))
        else:
            upper = count
            count = (lower + upper) // 2
        if count == lower:
            break
    return text, records[:lower], tokens


def answer_records(evidence, template, question):
    user = f"{evidence}\n\nQuestion: {question}\nThought: "
    return [{**m, "content": Template(m["content"]).substitute(prompt_user=user)}
            if m["content"] == "${prompt_user}" else m.copy() for m in template]


def parse_answer(response, *, ordered=False):
    if ordered:
        try:
            return read_reasoned(response, REASONED_ANSWER_SCHEMA, "repar_answer")["answer"].strip()
        except StructuredOutputError:
            return ""
    fields = response.split("Answer:")
    return fields[1].strip() if len(fields) > 1 else response


def final_messages(method, version, question, evidence, template, state, records=None):
    if version in GENERAL_SOLVER_VERSIONS:
        return general_answer_messages(question, evidence, state.get("direct_answer", ""), version=version,
                                       evidence_records=records, answer_fields=True)
    messages = answer_records(evidence, template, question)
    if method == "repar":
        draft = state.get("working_draft", state["direct_answer"])
        messages = revise_messages(messages, draft, version=version, draft_task=question)
        if version in ORDERED_V5_VERSIONS:
            messages[0]["content"] += "\n\n" + REASONED_FORMAT
    return messages


def predict(method, key, question, index, lexical, config, solver, template, output):
    path = output / method
    events = path / "events" / f"{key}.jsonl"
    if events.exists():
        events.replace(events.with_name(f"{key}.{events.stat().st_mtime_ns}.jsonl"))
    started = perf_counter()
    client = BoundedLLMClient(solver, path / "requests" / key, call_seconds=300,
                              journal=path / "http" / f"{key}.jsonl")
    final = BoundedLLMClient({**solver, "answer_sampling": {"temperature": config["final_temperature"]}},
                             client.cache_dir, call_seconds=300, journal=client.journal)
    result = {"id": key, "question": question, "context_sha256": index.context_hash}
    budget = config["evidence_tokens"]
    try:
        if method == "repar":
            work = research(question, index, client, solver, event_path=events, query_anchor=question)
            result.update(termination=work.termination, trace=work.trace, state=work.state)
            evidence, records = work.evidence, work.evidence_records
            tokens = len(client.tokenize(evidence)) if evidence else 0
        else:
            if method == "dense":
                scores = index.matrix @ query_vector(*index.encoder_settings(), question)
                ranks = [(int(i), float(scores[i])) for i in np.argsort(-scores, kind="stable")]
            else:
                ranks = rank_bm25(question, *lexical, len(index.spans))
            evidence, records, tokens = ranked_prefix(ranks, index, client, budget)
        if tokens > budget:
            raise ValueError(f"Evidence exceeds {budget} tokens for {method}/{key}: {tokens}")
        result.update(evidence=records, evidence_tokens=tokens, evidence_sha256=digest(evidence))
        version = solver["agent_version"]
        ordered = version in GENERAL_SOLVER_VERSIONS or (method == "repar" and version in ORDERED_V5_VERSIONS)
        messages = final_messages(method, version, question, evidence, template, result.get("state", {}), records)
        if method == "repar":
            append_jsonl(events, {"stage": "finalizing", "termination": work.termination})
        response = final.complete(messages, config["final_max_tokens"], tag=f"{method}_answer",
                                  schema=REASONED_ANSWER_SCHEMA if ordered else None, final=True)
        result.update(response=response, pred=parse_answer(response, ordered=ordered), calls=client.calls + final.calls,
                      seconds=perf_counter() - started)
        return result
    finally:
        client.session.close()
        final.session.close()


def evaluate(method, cases, config, solver, template, output, workers):
    path = output / method / "predictions.jsonl"
    previous = read_jsonl(path)
    seen = {r["id"] for r in previous}
    if len(seen) != len(previous) or not seen <= cases.keys():
        raise ValueError(f"Invalid existing predictions for {method}")
    if len(seen) == len(cases):
        return
    index = open_index(output / ("repar.pkl" if method == "repar" else "dense.pkl"), solver)
    lexical = None
    if method == "bm25":
        started = perf_counter()
        lexical = build_postings(index.texts)
        append_jsonl(output / method / "offline.jsonl", {"postings_seconds": perf_counter() - started})
    else:
        load_encoder(*index.encoder_settings())

    def solve(key, question):
        for attempt in range(2):
            try:
                return predict(method, key, question, index, lexical, config, solver, template, output)
            except requests.RequestException as exc:
                append_jsonl(output / method / "errors" / f"{key}.jsonl", {"error": str(exc)})
                if attempt:
                    raise

    started = perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        todo = iter((key, value["question"]) for key, value in cases.items() if key not in seen)
        pending = {pool.submit(solve, *case) for _, case in zip(range(workers), todo)}
        count = len(seen)
        while pending:
            ready, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in ready:
                append_jsonl(path, future.result())
                count += 1
                if count % 10 == 0 or count == len(cases):
                    print(f"{method} {count}/{len(cases)}", flush=True)
                if (case := next(todo, None)) is not None:
                    pending.add(pool.submit(solve, *case))
    append_jsonl(output / method / "elapsed.jsonl", {"seconds": perf_counter() - started,
                                                     "new_predictions": len(cases) - len(seen)})


def answer_scores(prediction, answers, normalize):
    pred = normalize(prediction)
    pred_tokens = pred.split()
    scores = []
    for gold in map(normalize, answers):
        gold_tokens = gold.split()
        common = sum((Counter(gold_tokens) & Counter(pred_tokens)).values())
        scores.append((pred == gold, (2 * common / (len(gold_tokens) + len(pred_tokens))) if common else 0))
    return max(em for em, _ in scores), max(f1 for _, f1 in scores)


def coverage(evidence, context, sources, starts, case):
    intervals = []
    touched = set()
    for record in sorted(evidence, key=lambda r: (r["start"], r["end"])):
        lo, hi = record["start"], record["end"]
        if not 0 <= lo < hi <= len(context) or context[lo:hi] != record["text"]:
            raise ValueError("Invalid evidence source interval")
        source = sources[bisect_right(starts, lo) - 1]
        if lo < source["end"]:
            touched.add(source["id"])
        if intervals and lo <= intervals[-1][1]:
            intervals[-1] = (intervals[-1][0], max(hi, intervals[-1][1]))
        else:
            intervals.append((lo, hi))
    gold = set(case["passages"])
    all_sentences = None if case["invalid_sentences"] else all(
        any(a <= lo and hi <= b for a, b in intervals) for lo, hi in case["sentences"])
    return len(gold & touched) / len(gold), gold <= touched, all_sentences


def summarize(config, solver, context, sources, cases, normalize, output, *, partial=False, methods=METHODS):
    summary, hashes = {}, {}
    context_hash = digest(context)
    starts = [p["start"] for p in sources]
    for method in methods:
        version = solver["agent_version"]
        ordered = version in GENERAL_SOLVER_VERSIONS or (method == "repar" and version in ORDERED_V5_VERSIONS)
        path = output / method / "predictions.jsonl"
        if partial and not path.is_file():
            continue
        rows = read_jsonl(path)
        ids = {row["id"] for row in rows}
        if len(rows) != len(ids) or not ids <= cases.keys() or (not partial and ids != cases.keys()):
            raise ValueError(f"Incomplete or duplicate coverage for {method}")
        if not rows:
            continue
        per_question, usage, tools, stops = [], Counter(), Counter(), Counter()
        for row in rows:
            key = row["id"]
            case = cases[key]
            if row["question"] != case["question"] or row["context_sha256"] != context_hash:
                raise ValueError(f"Input mismatch for {method}/{key}")
            text = "\n\n".join(EvidenceMemory.block(record) for record in row["evidence"])
            if digest(text) != row["evidence_sha256"] or row["evidence_tokens"] > config["evidence_tokens"]:
                raise ValueError(f"Evidence mismatch for {method}/{key}")
            for call in row["calls"]:
                saved = read_json(output / method / "requests" / key / f"{call['key']}.json")
                request, response = saved["request"], saved["response"]
                if (response != call["response"] or request["model"] != solver["model"]
                        or request["seed"] != solver["seed"]):
                    raise ValueError(f"Request mismatch for {method}/{key}")
                tokens = response["usage"]
                usage.update({name: tokens[name] for name in ("prompt_tokens", "completion_tokens", "total_tokens")})
                usage["server_cached_prompt_tokens"] += tokens.get("prompt_tokens_details", {}).get("cached_tokens", 0)
                usage["request_cache_hits"] += call["cached"]
                usage["calls"] += 1
                usage["control_repairs"] += "repair" in call["tag"]
            choice = response["choices"][0]
            if (request["max_tokens"] != config["final_max_tokens"]
                    or request["temperature"] != config["final_temperature"]
                    or (choice["message"].get("content") or "") != row["response"]
                    or parse_answer(row["response"], ordered=ordered) != row["pred"]
                    or (version not in GENERAL_SOLVER_VERSIONS and text not in request["messages"][-1]["content"])):
                raise ValueError(f"Final request mismatch for {method}/{key}")
            if version in GENERAL_SOLVER_VERSIONS and request["messages"] != final_messages(
                method, version, row["question"], text, None, row.get("state", {}), row["evidence"]
            ):
                raise ValueError(f"Unexpected final messages for {method}/{key}")
            usage["output_limits"] += choice["finish_reason"] == "length"
            if ordered:
                schema = request["response_format"]["json_schema"]["schema"]
                if schema != REASONED_ANSWER_SCHEMA or tuple(schema["properties"]) != ("reasoning", "answer"):
                    raise ValueError(f"Unexpected ordered final contract for {key}")
                usage["invalid_answer_format"] += not row["pred"]
            else:
                usage["no_answer_marker"] += "Answer:" not in row["response"]
            usage["empty_predictions"] += not row["pred"].strip()
            if method == "repar":
                stops[row["termination"]] += 1
                observed = set()
                events = read_jsonl(output / method / "events" / f"{key}.jsonl")
                if not events or events[0]["stage"] != "direct_answer" or events[-1]["stage"] != "finalizing":
                    raise ValueError(f"Incomplete events for {key}")
                if ordered:
                    usage["invalid_drafts"] += "error" in events[0]
                for event in events:
                    if event["stage"] == "observation":
                        observed.add(event["round"])
                        tools.update(action["name"] for action in event["executed"])
                        usage["invalid_tools"] += sum(action["observation"]["status"] == "invalid"
                                                      for action in event["executed"])
                    if event["stage"] == "reflection" and event["round"] not in observed:
                        raise ValueError(f"Reflection preceded observation for {key}")
                usage["without_tools"] += not observed
            recall, all_passages, all_sentences = coverage(row["evidence"], context, sources, starts, case)
            em, f1 = answer_scores(row["pred"], case["answers"], normalize)
            per_question.append({"id": key, "em": em, "f1": f1, "passage_recall": recall,
                                 "all_passages": all_passages, "all_sentences": all_sentences})
        sentence_values = [q["all_sentences"] for q in per_question if q["all_sentences"] is not None]
        summary[method] = {
            "count": len(rows), "expected": len(cases),
            **{key: round(100 * sum(q[key] for q in per_question) / len(rows), 4)
               for key in ("em", "f1", "passage_recall", "all_passages")},
            "sentence_label_count": len(sentence_values),
            "all_sentences": round(100 * sum(sentence_values) / len(sentence_values), 4) if sentence_values else None,
            "mean_evidence_tokens": round(sum(r["evidence_tokens"] for r in rows) / len(rows), 2),
            "usage": dict(usage), "tools": dict(tools), "terminations": dict(stops),
            "elapsed_seconds": sum(r["seconds"] for r in read_jsonl(output / method / "elapsed.jsonl")),
        }
        if not partial:
            hashes[method] = sha256(path)
            write_json(output / method / "scores.json", per_question)
    path = output / ("progress_scores.json" if partial else "summary.json")
    write_json(path, summary)
    if not partial:
        write_json(output / "audit.json", {"predictions_sha256": hashes, "summary_sha256": sha256(path),
                                            "protocol_sha256": sha256(output / "protocol.json")})
    print(json.dumps(summary, indent=2), flush=True)


def lock_protocol(config, config_path, solver, deployment, upstream, output, workers, context):
    props = requests.get(solver["base_url"] + "/props", timeout=15)
    props.raise_for_status()
    service = props.json()
    if (service["model_alias"] != solver["model"]
            or service["default_generation_settings"]["n_ctx"] != solver["context_window"]):
        raise ValueError("Configured inference service differs from deployment")
    if "reference" in deployment:
        for key in DEPLOYMENT_PROPERTIES:
            if service[key] != deployment["props"][key]:
                raise ValueError(f"Inference service differs from recorded deployment: {key}")
        deployment_identity = {"deployment_reference": deployment["reference"],
                               "deployment_reference_sha256": sha256(deployment["reference"]),
                               "deployment_verification": "Service properties; remote binary and weights are not hashed locally"}
    else:
        deployment_identity = {"deployment_arguments": deployment["arguments"],
                               "server_sha256": sha256(deployment["executable"]),
                               "model_sha256": sha256(deployment["model"])}
    path = output / "protocol.json"
    frozen = {
        "config": config, "config_sha256": sha256(config_path), "solver": solver, "workers": workers,
        "context_sha256": digest(context), "index_manifest_sha256": sha256(output / "indexes.json"),
        "upstream_files": upstream, **deployment_identity,
        "python": platform.python_version(), "server_props": service,
        "packages": {p: version(p) for p in ("torch", "sentence-transformers", "transformers", "spacy", "en-core-web-sm")},
        "core_sources": {file.as_posix(): sha256(file) for file in (
            [Path(__file__), *Path(__file__).resolve().parents[1].glob("*.py"),
             *Path(__file__).resolve().parents[1].joinpath("v4").glob("*.py")])},
    }
    if path.exists():
        if read_json(path) != frozen:
            raise ValueError("Frozen experiment conditions differ")
    else:
        write_json(path, frozen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--stage", choices=("all", "index", *METHODS, "summary", "repar-summary", "progress"), default="all")
    args = parser.parse_args()
    cfg = read_json(args.config)
    output = Path(cfg["output"])
    solver, deployment = solver_config(cfg)
    context, sources, boundaries = load_library(cfg)
    if args.stage in ("all", "index"):
        prepare_library(cfg, solver, context, sources, boundaries)
    if args.stage == "index":
        return
    cases = load_cases(cfg, context, sources)
    template, normalize, upstream = load_template(cfg, include_prompt=solver["agent_version"] not in GENERAL_SOLVER_VERSIONS)
    lock_protocol(cfg, args.config, solver, deployment, upstream, output, args.workers, context)
    if args.stage == "all" or args.stage in METHODS:
        for method in METHODS if args.stage == "all" else (args.stage,):
            evaluate(method, cases, cfg, solver, template, output, args.workers)
    if args.stage in ("all", "summary", "repar-summary", "progress"):
        methods = ("repar",) if args.stage == "repar-summary" else METHODS
        summarize(cfg, solver, context, sources, cases, normalize, output, partial=args.stage == "progress", methods=methods)


if __name__ == "__main__":
    main()
