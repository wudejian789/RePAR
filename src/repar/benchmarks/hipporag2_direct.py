"""Add the closed-book direct baseline to a frozen shared 2Wiki comparison."""
import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import json
from pathlib import Path
from time import perf_counter

import requests

from repar.benchmarks.hipporag2_shared import (
    answer_records,
    answer_scores,
    load_template,
    parse_answer,
    sha256,
)
from repar.io import append_jsonl, read_json, read_jsonl, write_json
from repar.model_support import BoundedLLMClient


def predict(key, question, template, solver, output_limit, output):
    client = BoundedLLMClient(solver, output / "requests" / key, call_seconds=300,
                              journal=output / "http" / f"{key}.jsonl")
    try:
        messages = answer_records("", template, question)
        for attempt in range(2):
            try:
                raw = client.complete(messages, output_limit, tag="direct_answer")
                return {"id": key, "question": question, "response": raw, "pred": parse_answer(raw),
                        "call": client.calls[-1]}
            except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as exc:
                append_jsonl(output / "errors" / f"{key}.jsonl", {"error": str(exc)})
                if attempt or isinstance(exc, requests.HTTPError) and exc.response.status_code < 500:
                    raise
    finally:
        client.session.close()


def evaluate(questions, template, solver, limit, output, workers):
    path = output / "predictions.jsonl"
    rows = read_jsonl(path)
    seen = {row["id"] for row in rows}
    if len(seen) != len(rows) or not seen <= questions.keys():
        raise ValueError("Invalid existing direct predictions")
    if len(seen) == len(questions):
        return
    remaining = iter((key, question) for key, question in questions.items() if key not in seen)
    started = perf_counter()
    count = len(seen)
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            def submit(case):
                return pool.submit(predict, *case, template, solver, limit, output)

            active = {submit(case) for _, case in zip(range(workers), remaining)}
            while active:
                ready, active = wait(active, return_when=FIRST_COMPLETED)
                for future in ready:
                    append_jsonl(path, future.result())
                    count += 1
                    if count % 25 == 0 or count == len(questions):
                        print(f"direct {count}/{len(questions)}", flush=True)
                    if (case := next(remaining, None)) is not None:
                        active.add(submit(case))
    finally:
        append_jsonl(output / "elapsed.jsonl", {"seconds": perf_counter() - started,
                                                 "new_predictions": count - len(seen)})


def summarize(items, template, normalize, request_defaults, output):
    path = output / "predictions.jsonl"
    rows = read_jsonl(path)
    if len(rows) != len(items) or {r["id"] for r in rows} != items.keys():
        raise ValueError("Incomplete or duplicate direct predictions")
    scores, usage = [], Counter()
    for row in rows:
        key, call = row["id"], row["call"]
        item = items[key]
        question = item["question"]
        saved = read_json(output / "requests" / key / f"{call['key']}.json")
        expected = {**request_defaults, "messages": answer_records("", template, question)}
        response = saved["response"]
        choice = response["choices"][0]
        if (saved["request"] != expected or response != call["response"] or row["question"] != question
                or (choice["message"].get("content") or "") != row["response"]
                or parse_answer(row["response"]) != row["pred"]):
            raise ValueError(f"Unexpected actual request or answer for {key}")
        answer = item["answer"]
        answers = [answer] if isinstance(answer, str) else list(answer)
        answers.extend(item.get("answer_aliases", []))
        em, f1 = answer_scores(row["pred"], answers, normalize)
        scores.append({"id": key, "em": em, "f1": f1})
        tokens = response["usage"]
        usage.update({name: tokens[name] for name in ("prompt_tokens", "completion_tokens", "total_tokens")})
        usage["server_cached_prompt_tokens"] += tokens.get("prompt_tokens_details", {}).get("cached_tokens", 0)
        usage["request_cache_hits"] += call["cached"]
        usage["calls"] += 1
        usage["output_limits"] += choice["finish_reason"] == "length"
        usage["no_answer_marker"] += "Answer:" not in row["response"]
        usage["empty_predictions"] += not row["pred"].strip()
    summary = {
        "count": len(rows), "expected": len(items), "mean_evidence_tokens": 0,
        **{key: round(100 * sum(row[key] for row in scores) / len(rows), 4) for key in ("em", "f1")},
        "usage": dict(usage),
        "http_errors": sum(len(read_jsonl(path)) for path in (output / "errors").glob("*.jsonl")),
        "elapsed_seconds": sum(row["seconds"] for row in read_jsonl(output / "elapsed.jsonl")),
    }
    write_json(output / "scores.json", scores)
    write_json(output / "summary.json", summary)
    write_json(output / "audit.json", {name: sha256(output / name) for name in
                                       ("predictions.jsonl", "scores.json", "summary.json", "protocol.json")})
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Completed shared 2Wiki run directory")
    args = parser.parse_args()
    parent, output = args.run, args.run / "direct"
    prior_path = parent / "protocol.json"
    prior, audit = read_json(prior_path), read_json(parent / "audit.json")
    if sha256(prior_path) != audit["protocol_sha256"]:
        raise ValueError("The source comparison protocol differs from its audit")
    config = prior["config"]
    question_path = parent / "upstream" / config["questions"]
    if sha256(question_path) != config["questions_sha256"]:
        raise ValueError("Unexpected 2Wiki question revision")
    rows = read_json(question_path)
    items = {r["_id"]: r for r in rows}
    if len(rows) != len(items) or len(items) != config["question_count"]:
        raise ValueError("The published 2Wiki question set is incomplete")
    template, normalize, upstream = load_template(config)
    if upstream != prior["upstream_files"]:
        raise ValueError("The official prompt or answer normalizer differs from the source comparison")
    baseline_path = parent / "bm25" / "predictions.jsonl"
    if sha256(baseline_path) != audit["predictions_sha256"]["bm25"]:
        raise ValueError("The BM25 source predictions differ from their audit")
    with baseline_path.open(encoding="utf-8") as stream:
        baseline = json.loads(next(stream))
    sample = read_json(parent / "bm25" / "requests" / baseline["id"] / f"{baseline['calls'][-1]['key']}.json")
    defaults = {k: v for k, v in sample["request"].items() if k != "messages"}
    original_solver = prior["solver"]
    deployment = json.loads(Path(config["deployment_state"]).read_text(encoding="utf-8-sig"))
    if (deployment["arguments"] != prior["deployment_arguments"]
            or sha256(deployment["model"]) != prior["model_sha256"]
            or sha256(deployment["executable"]) != prior["server_sha256"]):
        raise ValueError("The model deployment differs from the source comparison")
    props = requests.get(original_solver["base_url"] + "/props", timeout=15)
    props.raise_for_status()
    live = props.json()
    for key in ("model_alias", "total_slots", "default_generation_settings"):
        if live[key] != prior["server_props"][key]:
            raise ValueError(f"Unexpected live inference service setting: {key}")
    solver = {**original_solver, "deployment_id": original_solver["deployment_id"] + "-direct",
              "answer_sampling": {"temperature": defaults["temperature"]}}
    condition = {"source_protocol_sha256": audit["protocol_sha256"], "data_sha256": config["questions_sha256"],
                 "request_defaults": defaults, "evidence_tokens": 0, "upstream": upstream,
                 "source_sha256": sha256(__file__)}
    protocol = output / "protocol.json"
    if protocol.is_file():
        if read_json(protocol) != condition:
            raise ValueError("The direct baseline settings differ from the frozen protocol")
    else:
        write_json(protocol, condition)
    evaluate({key: row["question"] for key, row in items.items()}, template, solver,
             defaults["max_tokens"], output, prior["workers"])
    summarize(items, template, normalize, defaults, output)


if __name__ == "__main__":
    main()
