"""Run RAPTOR on the frozen shared 2Wiki comparison."""
import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from importlib.metadata import version
import json
import os
from pathlib import Path
from time import perf_counter

import requests

from baselines.RaptorRAG import RaptorRetriever
from repar.benchmarks.hipporag2_shared import (
    answer_records, answer_scores, coverage, load_cases, load_library, load_template, open_index,
    parse_answer, sha256,
)
from repar.io import append_jsonl, digest, read_json, read_jsonl, write_json
from repar.model_support import BoundedLLMClient, SentenceEncoder


def token_usage(calls):
    totals = Counter()
    for call in calls:
        response = call["response"]
        usage = response["usage"]
        totals.update({k: usage[k] for k in ("prompt_tokens", "completion_tokens", "total_tokens")})
        totals["server_cached_prompt_tokens"] += usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)
        totals["request_cache_hits"] += call["cached"]
        totals["calls"] += 1
        totals["output_limits"] += response["choices"][0]["finish_reason"] == "length"
    return dict(totals)


def build(output, context, spans, encoder, solver, settings):
    path = output / "tree.pkl"
    manifest_path = output / "index.json"
    if manifest_path.is_file():
        manifest = read_json(manifest_path)
        if sha256(path) != manifest["tree_sha256"]:
            raise ValueError("Saved RAPTOR tree differs from its manifest")
        return RaptorRetriever.load(path, context, encoder, max_context_tokens=settings["max_context_tokens"]), manifest
    client = BoundedLLMClient(solver, output / "build_requests", call_seconds=300,
                              journal=output / "build_http.jsonl")
    started = perf_counter()
    try:
        index = RaptorRetriever(context, client, encoder, source_spans=spans, **settings)
        index.save(path)
    finally:
        client.session.close()
    manifest = {"tree_sha256": sha256(path), "seconds": perf_counter() - started,
                "stats": index.stats, "embedding_seconds": sum(r["seconds"] for r in encoder.calls),
                "usage": token_usage(client.calls)}
    write_json(manifest_path, manifest)
    print(json.dumps({"stage": "index", **manifest}), flush=True)
    return index, manifest


def blocks(records):
    return "\n\n".join(f"[{r['id']} {r['kind']}]\n{r['text']}" for r in records)


def predict(key, question, index, output, solver, template, limit, budget):
    client = BoundedLLMClient(solver, output / "requests" / key, call_seconds=300,
                              journal=output / "http" / f"{key}.jsonl")
    try:
        candidates = index.retrieve(question, len(index.tree.all_nodes))
        lo, hi = 0, len(candidates) + 1
        evidence, tokens = "", 0
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            text = blocks(candidates[:mid])
            count = len(client.tokenize(text))
            if count <= budget:
                lo, evidence, tokens = mid, text, count
            else:
                hi = mid
        response = client.complete(answer_records(evidence, template, question), limit, tag="raptor_answer")
        return {"id": key, "question": question, "evidence": candidates[:lo], "evidence_tokens": tokens,
                "response": response, "pred": parse_answer(response), "call": client.calls[-1]}
    finally:
        client.session.close()


def evaluate(cases, index, output, solver, template, limit, budget, workers):
    path = output / "predictions.jsonl"
    rows = read_jsonl(path)
    seen = {r["id"] for r in rows}
    if len(seen) != len(rows) or not seen <= cases.keys():
        raise ValueError("Invalid RAPTOR prediction coverage")
    if len(seen) == len(cases):
        return
    todo = iter((key, item["question"]) for key, item in cases.items() if key not in seen)
    count, started = len(seen), perf_counter()

    def solve(key, question):
        for attempt in range(2):
            try:
                return predict(key, question, index, output, solver, template, limit, budget)
            except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as exc:
                append_jsonl(output / "errors" / f"{key}.jsonl", {"error": str(exc)})
                if attempt or isinstance(exc, requests.HTTPError) and exc.response.status_code < 500:
                    raise

    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            active = {pool.submit(solve, *case) for _, case in zip(range(workers), todo)}
            while active:
                ready, active = wait(active, return_when=FIRST_COMPLETED)
                for future in ready:
                    append_jsonl(path, future.result())
                    count += 1
                    if count % 25 == 0 or count == len(cases):
                        print(f"raptor {count}/{len(cases)}", flush=True)
                    if (case := next(todo, None)) is not None:
                        active.add(pool.submit(solve, *case))
    finally:
        append_jsonl(output / "elapsed.jsonl", {"seconds": perf_counter() - started,
                                                 "new_predictions": count - len(seen)})


def summarize(cases, context, sources, output, template, normalize, request_defaults, budget, manifest):
    path = output / "predictions.jsonl"
    rows = read_jsonl(path)
    if len(rows) != len(cases) or {r["id"] for r in rows} != cases.keys():
        raise ValueError("Incomplete or duplicate RAPTOR predictions")
    starts = [p["start"] for p in sources]
    scores, node_kinds = [], Counter()
    for row in rows:
        key, call, evidence = row["id"], row["call"], row["evidence"]
        case = cases[key]
        saved = read_json(output / "requests" / key / f"{call['key']}.json")
        expected = {**request_defaults, "messages": answer_records(blocks(evidence), template, case["question"])}
        if (saved["request"] != expected or saved["response"] != call["response"]
                or row["question"] != case["question"] or not 0 <= row["evidence_tokens"] <= budget
                or (saved["response"]["choices"][0]["message"].get("content") or "") != row["response"]
                or parse_answer(row["response"]) != row["pred"]):
            raise ValueError(f"Unexpected RAPTOR request or result for {key}")
        raw = []
        for node in evidence:
            node_kinds[node["kind"]] += 1
            spans = node["source_spans"]
            if not spans or any(not 0 <= s["start"] < s["end"] <= len(context) for s in spans):
                raise ValueError(f"Invalid RAPTOR source spans for {key}")
            if node["kind"] == "source":
                if len(spans) != 1:
                    raise ValueError(f"Invalid source leaf for {key}")
                raw.append({**spans[0], "text": node["text"]})
        recall, all_passages, all_sentences = coverage(raw, context, sources, starts, case)
        em, f1 = answer_scores(row["pred"], case["answers"], normalize)
        scores.append({"id": key, "em": em, "f1": f1, "passage_recall": recall,
                       "all_passages": all_passages, "all_sentences": all_sentences})
    summary = {
        "count": len(rows), "expected": len(cases), "index": manifest,
        **{k: round(100 * sum(values) / len(values), 4) for k in
           ("em", "f1", "passage_recall", "all_passages", "all_sentences")
           if (values := [s[k] for s in scores if s[k] is not None])},
        "sentence_label_count": sum(s["all_sentences"] is not None for s in scores),
        "mean_evidence_tokens": round(sum(r["evidence_tokens"] for r in rows) / len(rows), 2),
        "node_kinds": dict(node_kinds), "usage": token_usage([r["call"] for r in rows]),
        "no_answer_marker": sum("Answer:" not in r["response"] for r in rows),
        "http_errors": sum(len(read_jsonl(path)) for path in (output / "errors").glob("*.jsonl")),
        "elapsed_seconds": sum(r["seconds"] for r in read_jsonl(output / "elapsed.jsonl")),
    }
    write_json(output / "scores.json", scores)
    write_json(output / "summary.json", summary)
    write_json(output / "audit.json", {name: sha256(output / name) for name in
                                       ("predictions.jsonl", "scores.json", "summary.json", "protocol.json", "index.json")})
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--index-only", action="store_true")
    args = parser.parse_args()
    parent, output = args.run, args.run / "raptor"
    prior_path = parent / "protocol.json"
    prior, audit = read_json(prior_path), read_json(parent / "audit.json")
    if sha256(prior_path) != audit["protocol_sha256"]:
        raise ValueError("Suite protocol differs from the archived audit")
    baseline_path = parent / "bm25" / "predictions.jsonl"
    if sha256(baseline_path) != audit["predictions_sha256"]["bm25"]:
        raise ValueError("BM25 predictions differ from the archived audit")
    with baseline_path.open(encoding="utf-8") as stream:
        baseline = json.loads(next(stream))
    sample = read_json(parent / "bm25" / "requests" / baseline["id"] / f"{baseline['calls'][-1]['key']}.json")
    defaults = {k: v for k, v in sample["request"].items() if k != "messages"}
    config = {**prior["config"], "output": str(parent)}
    context, sources, _ = load_library(config)
    template, normalize, upstream = load_template(config)
    if upstream != prior["upstream_files"] or digest(context) != prior["context_sha256"]:
        raise ValueError("The frozen dataset or answer template changed")
    index_manifest = parent / "indexes.json"
    if (sha256(index_manifest) != prior["index_manifest_sha256"]
            or sha256(parent / "dense.pkl") != read_json(index_manifest)["dense.pkl"]):
        raise ValueError("The frozen source chunk boundaries changed")
    deployment = json.loads(Path(config["deployment_state"]).read_text(encoding="utf-8-sig"))
    solver = prior["solver"]
    response = requests.get(solver["base_url"] + "/props", timeout=15)
    response.raise_for_status()
    live = response.json()
    if (any(live[k] != prior["server_props"][k] for k in
            ("model_alias", "total_slots", "default_generation_settings"))
            or deployment["arguments"] != prior["deployment_arguments"]
            or sha256(deployment["model"]) != prior["model_sha256"]
            or sha256(deployment["executable"]) != prior["server_sha256"]):
        raise ValueError("The actual model deployment differs from the shared comparison")
    encoder_path = Path("models/all-MiniLM-L6-v2")
    encoder = SentenceEncoder(encoder_path)
    settings = {"num_layers": 5, "summary_tokens": 100, "seed": solver["seed"],
                "max_context_tokens": 16000, "guard_small_clusters": True}
    solver = {**solver, "deployment_id": solver["deployment_id"] + "-raptor-minilm",
              "answer_sampling": {"temperature": defaults["temperature"]}}
    build_solver = {**solver, "answer_sampling": {}}
    protocol = {
        "original_protocol_sha256": audit["protocol_sha256"], "settings": settings,
        "request_defaults": defaults, "final_evidence_tokens": config["evidence_tokens"],
        "encoder": encoder.identity, "encoder_sha256": sha256(encoder_path / "download_manifest.json"),
        "build_solver": build_solver,
        "adapter_sha256": sha256(__file__), "raptor_sha256": sha256(Path(__file__).parents[1] / "pipeline.py"),
        "raptor_source_sha256": sha256(Path(__file__).parents[1] / "sources.json"),
        "thread_settings": {name: os.environ.get(name) for name in
                            ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS")},
        "packages": {n: version(n) for n in
                     ("torch", "sentence-transformers", "umap-learn", "scikit-learn", "numpy", "tiktoken")},
    }
    protocol_path = output / "protocol.json"
    if protocol_path.is_file():
        if read_json(protocol_path) != protocol:
            raise ValueError("RAPTOR settings differ from the frozen protocol")
    else:
        write_json(protocol_path, protocol)
    spans = open_index(parent / "dense.pkl", solver).spans
    index, manifest = build(output, context, spans, encoder, build_solver, settings)
    if not args.index_only:
        cases = load_cases(config, context, sources)
        evaluate(cases, index, output, solver, template, defaults["max_tokens"], config["evidence_tokens"], prior["workers"])
        summarize(cases, context, sources, output, template, normalize, defaults, config["evidence_tokens"], manifest)


if __name__ == "__main__":
    main()
