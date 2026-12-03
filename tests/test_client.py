from repar.client import LLMClient


def test_same_answer_grammar_and_separate_controller_decoding(tmp_path):
    config = {"base_url": "http://unused", "model": "synthetic", "temperature": .1,
              "seed": 42, "enable_thinking": False,
              "answer_grammar": 'root ::= "The correct answer is (" [ABCD] ")"'}
    client = LLMClient(config, cache_dir=tmp_path)
    requests = []

    def fake_post(route, body):
        requests.append(body)
        return {"choices": [{"message": {"content": "The correct answer is (A)"}}]}

    client.post = fake_post
    for tag in ("direct", "bm25_answer", "repar_answer", "repar_tree_answer"):
        client.complete([{"role": "user", "content": tag}], tag=tag)
    client.complete([{"role": "user", "content": "controller"}], json_mode=True, tag="controller")
    assert all(r["grammar"] == config["answer_grammar"] for r in requests[:4])
    assert "grammar" not in requests[4]
    assert requests[4]["response_format"] == {"type": "json_object"}


def test_deployment_identity_separates_mtp_cache(tmp_path):
    config = {"base_url": "http://unused", "model": "same-weights", "temperature": .1,
              "seed": 42, "enable_thinking": False, "deployment_id": "mtp-off"}
    client = LLMClient(config, cache_dir=tmp_path)
    calls = []
    def fake_post(route, body):
        calls.append(body)
        return {"choices": [{"message": {"content": "A"}}]}
    client.post = fake_post
    messages = [{"role":"user","content":"same prompt"}]
    client.complete(messages)
    config["deployment_id"] = "mtp-on"
    client.complete(messages)
    client.complete(messages)
    assert len(calls) == 2
    assert calls[0] == calls[1]
    assert client.calls[-1]["cached"]


def test_explicit_answer_schema_uses_answer_sampling(tmp_path):
    config = {"base_url": "http://unused", "model": "synthetic", "temperature": .1, "seed": 42,
              "enable_thinking": False, "answer_sampling": {"temperature": 0},
              "control_sampling": {"temperature": .3}}
    client = LLMClient(config, cache_dir=tmp_path)
    requests = []

    def fake_post(route, body):
        requests.append(body)
        return {"choices": [{"message": {"content": '{"reasoning":"given","answer":"42"}'}}]}

    client.post = fake_post
    schema = {"type": "object", "properties": {"reasoning": {"type": "string"}, "answer": {"type": "string"}}}
    messages = [{"role": "user", "content": "Solve the task"}]
    client.complete(messages, schema=schema)
    client.complete(messages, json_mode=True, schema=schema)
    assert [body["temperature"] for body in requests] == [0, .3]
    assert all(body["response_format"]["json_schema"]["schema"] == schema for body in requests)


def test_final_sampling_is_opt_in_even_with_schema_or_grammar(tmp_path):
    dry = {"dry_multiplier": .8, "dry_base": 1.75, "dry_allowed_length": 5, "dry_penalty_last_n": 384}
    config = {"base_url": "http://unused", "model": "synthetic", "temperature": .1,
              "seed": 42, "enable_thinking": False, "final_sampling": dry}
    client = LLMClient(config, cache_dir=tmp_path)
    requests = []

    def fake_post(route, body):
        requests.append(body)
        return {"choices": [{"message": {"content": "Answer"}}]}

    client.post = fake_post
    messages = [{"role": "user", "content": "Solve the task"}]
    schema = {"type": "object", "properties": {"answer": {"type": "string"}}}
    client.complete(messages, schema=schema, tag="draft")
    client.complete(messages, schema=schema, tag="final", final=True)
    client.complete(messages, schema=schema, tag="final", final=True)
    assert client.calls[-1]["cached"]
    assert requests[1] == {**requests[0], **dry}
    control_messages = [{"role": "user", "content": "Plan how to solve the task"}]
    client.complete(control_messages, json_mode=True, schema=schema, tag="control")
    assert not dry.keys() & requests[2].keys()
    config["answer_grammar"] = 'root ::= "Answer"'
    client.complete(messages, final=True)
    assert requests[3]["grammar"] == config["answer_grammar"]
    assert {key: requests[3][key] for key in dry} == dry
