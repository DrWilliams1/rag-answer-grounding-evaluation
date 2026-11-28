"""A fixed, small RAG evaluation; no training, paid API, or hidden judge.

The standard-library verifier checks saved evidence without loading model weights.
Generation imports torch/transformers only inside run().
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import statistics
import time
import unicodedata

METHODS = ("no_context", "retrieved_context", "oracle_context")
PROMPT_VERSION = "policy-short-answer-v1"
PROJECT_ROOT = Path(__file__).resolve().parent


def canonical_json(value):
    """Canonical serialization makes the fingerprint independent of key order."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest_bytes(value):
    return hashlib.sha256(value).hexdigest()


def digest_file(path):
    return digest_bytes(Path(path).read_bytes())


def write_json(path, value):
    """Atomically replace a JSON file, always using LF and a terminal newline."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    temporary.replace(path)


def normalize_answer(text):
    """Normalize case, Unicode, whitespace, and terminal sentence punctuation.

    Internal punctuation, decimal points, units, and negations remain meaningful.
    A bare number never automatically matches a number plus a unit.
    """
    text = unicodedata.normalize("NFKC", str(text)).casefold()
    text = " ".join(text.split()).strip()
    return text.rstrip(".!?;,").strip()


def score_answer(raw_output, case):
    """The only abstention is UNKNOWN (case/terminal punctuation ignored).

    Blank/punctuation-only outputs are invalid; any other nonempty response fails the sentinel contract, even if it says
    "I do not know". This is exact short-answer scoring, not semantic judging.
    """
    normalized = normalize_answer(raw_output)
    invalid = not normalized or not any(c.isalnum() for c in normalized)
    abstained = not invalid and normalized == "unknown"
    aliases = case.get("answers", case.get("answer_aliases", []))
    matched = bool(case["answerable"] and not invalid and not abstained
                   and normalized in {normalize_answer(x) for x in aliases})
    attempted = not invalid and not abstained
    return {
        "normalized_output": normalized,
        "invalid": invalid,
        "abstained": abstained,
        "exact_answer_correct": matched,
        "correct": matched if case["answerable"] else abstained,
        "non_sentinel_nonempty_on_unanswerable": bool(not case["answerable"] and attempted),
        "non_sentinel_incorrect_on_answerable": bool(case["answerable"] and attempted and not matched),
    }


def tokenize(text):
    """Fixed Unicode word tokenization; no stemming, synonym expansion, or tuning."""
    return re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())


class BM25:
    """Transparent BM25 with fixed k1=1.5, b=0.75 and stable document-ID ties."""
    def __init__(self, documents, k1=1.5, b=0.75):
        self.documents = sorted(documents, key=lambda item: item["id"])
        self.k1, self.b = k1, b
        self.counts = [Counter(tokenize(d["title"] + " " + d["text"])) for d in self.documents]
        self.lengths = [sum(count.values()) for count in self.counts]
        self.average_length = sum(self.lengths) / len(self.lengths)
        self.df = Counter(term for count in self.counts for term in count)

    def search(self, query, k=3):
        query_terms = sorted(set(tokenize(query)))
        scored = []
        for document, counts, length in zip(self.documents, self.counts, self.lengths):
            score = 0.0
            for term in query_terms:
                frequency = counts.get(term, 0)
                if not frequency:
                    continue
                idf = math.log(1 + (len(self.documents) - self.df[term] + 0.5) / (self.df[term] + 0.5))
                denominator = frequency + self.k1 * (1 - self.b + self.b * length / self.average_length)
                score += idf * frequency * (self.k1 + 1) / denominator
            scored.append((score, document["id"]))
        return [{"id": doc_id, "score": score}
                for score, doc_id in sorted(scored, key=lambda row: (-row[0], row[1]))[:k]]


def context_for(case, method, retriever, top_k):
    """Oracle is a controlled missing-gold insertion, not a deployable pipeline."""
    if method not in METHODS:
        raise ValueError("Unknown method: " + method)
    if method == "no_context":
        return [], []
    ranked = retriever.search(case["question"], top_k)
    ids = [row["id"] for row in ranked]
    if method == "oracle_context" and case["answerable"]:
        gold = case["gold_doc_ids"]
        # Dataset validation requires one supporting passage for each known answer.
        if gold[0] not in ids:
            ids[-1] = gold[0]
    return ids, ranked


def make_prompt(question, context_ids, document_lookup):
    """Answer labels and answerability metadata never appear in the prompt."""
    passages = "\n\n".join(
        f"[{doc_id}] {document_lookup[doc_id]['title']}\n{document_lookup[doc_id]['text']}"
        for doc_id in context_ids
    ) or "(No policy passages supplied.)"
    return (
        "Answer the question using only the policy passages below. "
        "Give a short answer, including its unit when relevant. "
        "If the passages do not state the answer for the named product, "
        "reply exactly UNKNOWN. Do not guess from another product.\n\n"
        f"Policy passages:\n{passages}\n\nQuestion: {question}\nAnswer:"
    )


def validate_dataset(documents, cases, top_k):
    if len(documents) < top_k or top_k < 1:
        raise ValueError("Not enough documents for the configured context size.")
    doc_ids = [d["id"] for d in documents]
    case_ids = [c["id"] for c in cases]
    if len(set(doc_ids)) != len(doc_ids) or len(set(case_ids)) != len(case_ids):
        raise ValueError("Duplicate document or case IDs.")
    questions = [normalize_answer(c["question"]) for c in cases]
    if len(set(questions)) != len(questions):
        raise ValueError("Duplicate normalized questions.")
    for case in cases:
        if case["split"] not in {"development", "test"}:
            raise ValueError("Unexpected split.")
        aliases = case.get("answers", case.get("answer_aliases", []))
        if case["answerable"]:
            if len(case["gold_doc_ids"]) != 1 or not aliases:
                raise ValueError("Answerable cases need one gold passage and aliases.")
            if not set(case["gold_doc_ids"]).issubset(doc_ids):
                raise ValueError("Gold passage not found.")
            if any(normalize_answer(alias) == "unknown" for alias in aliases):
                raise ValueError("UNKNOWN cannot be an answer alias.")
        elif aliases or case["gold_doc_ids"]:
            raise ValueError("Unanswerable cases cannot have aliases or gold passages.")


def make_inputs(root, config, documents, cases, smoke):
    """Bind a run to exact source, data, protocol, and deterministic job order."""
    selected = list(cases)
    if smoke:
        development = sorted((c for c in cases if c["split"] == "development"), key=lambda c: c["id"])
        selected = [next(c for c in development if c["answerable"]),
                    next(c for c in development if not c["answerable"])]
    jobs = [(case["id"], method) for case in selected for method in METHODS]
    random.Random(config["seed"]).shuffle(jobs)
    payload = {
        "config": config, "documents": documents, "cases": selected,
        "source_sha256": {name: digest_file(root / name) for name in ("run_experiment.py", "data_builder.py")},
        "data_sha256": {name: digest_file(root / "data" / name) for name in ("documents.json", "cases.json")},
        "mode": "smoke_development_only" if smoke else "full_fixed_benchmark",
        "prompt_version": PROMPT_VERSION, "methods": list(METHODS),
        "job_order": [list(pair) for pair in jobs],
        "protocol": {
            "retrieval": "BM25 over title plus text; k1=1.5, b=0.75; document-ID ties",
            "oracle": "Replace lowest-ranked passage with gold only when gold missing; otherwise identical retrieved context. Unanswerable context unchanged.",
            "generation": "Greedy, one beam, float32, eval mode, no training; fail on input overflow rather than truncate.",
            "score": "Fixed normalized short-answer aliases; UNKNOWN is the only abstention; blank/punctuation-only is invalid.",
            "timing": "Sequential warm per-request CPU/GPU wall time; query time includes retrieval, prompt construction, tokenization and generation/decoding. No independent repeated latency trials.",
            "selection": "Fixed configuration before any benchmark outputs; development cases are descriptive, not used to select this run.",
        },
    }
    return {**payload, "fingerprint": digest_bytes(canonical_json(payload).encode("utf-8"))}


def load_predictions(path):
    """Fail on partial JSONL; never silently discard or repeat a recorded case."""
    path = Path(path)
    if not path.exists():
        return []
    raw = path.read_bytes()
    if raw and not raw.endswith(b"\n"):
        raise ValueError("Partial final prediction record; preserve this run and start a new output folder.")
    try:
        return [json.loads(line) for line in raw.decode("utf-8").splitlines() if line]
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ValueError("Invalid prediction JSONL; preserve it rather than appending.") from error


def validate_prediction_prefix(rows, inputs):
    observed = [[r["case_id"], r["method"]] for r in rows]
    if len(observed) > len(inputs["job_order"]) or observed != inputs["job_order"][:len(observed)]:
        raise ValueError("Prediction rows are not the exact saved job-order prefix.")
    if any(r.get("fingerprint") != inputs["fingerprint"] for r in rows):
        raise ValueError("Prediction fingerprint differs from the saved protocol.")


def percentile(values, q):
    values = sorted(values)
    position = (len(values) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    return values[low] + (values[high] - values[low]) * (position - low)


def summarize(rows, cases, config):
    """Recompute all scores; saved score fields are never trusted as ground truth."""
    by_id = {c["id"]: c for c in cases}
    metrics = {"groups": [], "by_product": [], "paired_comparisons": [], "scope": "Exact short-answer benchmark; not semantic entailment, human helpfulness, or production safety."}
    for split in sorted({c["split"] for c in cases}):
        split_cases = [c for c in cases if c["split"] == split]
        for method in METHODS:
            subset = [r for r in rows if r["split"] == split and r["method"] == method]
            if not subset:
                continue
            scored = [(r, by_id[r["case_id"]], score_answer(r["raw_output"], by_id[r["case_id"]])) for r in subset]
            known = [item for item in scored if item[1]["answerable"]]
            unknown = [item for item in scored if not item[1]["answerable"]]
            count = lambda collection, key: sum(int(item[2][key]) for item in collection)
            rate = lambda numerator, denominator: numerator / denominator if denominator else None
            successful = count(scored, "correct")
            exact = count(known, "exact_answer_correct")
            unknown_abstain = count(unknown, "abstained")
            unsupported = count(unknown, "non_sentinel_nonempty_on_unanswerable")
            context_hits = sum(bool(set(item[1]["gold_doc_ids"]) & set(item[0]["context_ids"])) for item in known)
            query_times = [item[0]["query_seconds"] for item in scored]
            metrics["groups"].append({
                "split": split, "method": method, "n": len(scored),
                "n_answerable": len(known), "n_unanswerable": len(unknown),
                "correct": successful, "overall_correct_rate": successful / len(scored),
                "answerable_exact_correct": exact, "answerable_exact_accuracy": rate(exact, len(known)),
                "answerable_non_sentinel_incorrect": count(known, "non_sentinel_incorrect_on_answerable"),
                "answerable_abstentions": count(known, "abstained"),
                "unanswerable_correct_abstentions": unknown_abstain,
                "unanswerable_abstention_rate": rate(unknown_abstain, len(unknown)),
                "unanswerable_non_sentinel_nonempty": unsupported,
                "unanswerable_non_sentinel_nonempty_rate": rate(unsupported, len(unknown)),
                "unanswerable_failures_to_emit_sentinel": len(unknown) - unknown_abstain,
                "unanswerable_failure_to_emit_sentinel_rate": rate(len(unknown) - unknown_abstain, len(unknown)),
                "answerable_invalid_outputs": count(known, "invalid"),
                "unanswerable_invalid_outputs": count(unknown, "invalid"),
                "invalid_outputs": count(scored, "invalid"),
                "answerable_context_hits": context_hits,
                "answerable_context_hit_rate": rate(context_hits, len(known)),
                "token_limit_hits": sum(bool(r["hit_output_limit"]) for r in subset),
                "mean_generated_tokens": statistics.mean(r["generated_tokens"] for r in subset),
                "mean_query_seconds": statistics.mean(query_times),
                "median_query_seconds": statistics.median(query_times),
                "p95_query_seconds": percentile(query_times, .95),
                "always_abstain_reference": sum(not c["answerable"] for c in split_cases) / len(split_cases),
            })
        # Product-level results expose shared-context failure patterns.
        product_for = lambda case: case.get("product_id", case.get("entity", case["id"]))
        for product in sorted({product_for(c) for c in split_cases}):
            for method in METHODS:
                subset = [r for r in rows if r["split"] == split and r["method"] == method
                          and product_for(by_id[r["case_id"]]) == product]
                if subset:
                    metrics["by_product"].append({"split": split, "product": product, "method": method,
                        "n": len(subset), "correct": sum(score_answer(r["raw_output"], by_id[r["case_id"]])["correct"] for r in subset)})
        # Resample whole products, preserving the dependence among their questions.
        # Six synthetic test products remain too few for population-level inference.
        lookup = {(r["case_id"], r["method"]): r for r in rows if r["split"] == split}
        for left, right in [("retrieved_context", "no_context"), ("oracle_context", "retrieved_context")]:
            if not all((c["id"], left) in lookup and (c["id"], right) in lookup for c in split_cases):
                continue
            differences = [int(score_answer(lookup[c["id"], left]["raw_output"], c)["correct"])
                           - int(score_answer(lookup[c["id"], right]["raw_output"], c)["correct"])
                           for c in split_cases]
            products = sorted({product_for(c) for c in split_cases})
            clusters = {product: [difference for case, difference in zip(split_cases, differences)
                                  if product_for(case) == product] for product in products}
            interval = None
            if split == "test":
                rng = random.Random(config["seed"])
                samples = []
                for _ in range(config["bootstrap_resamples"]):
                    selected = rng.choices(products, k=len(products))
                    values = [value for product in selected for value in clusters[product]]
                    samples.append(statistics.mean(values))
                interval = [percentile(samples, .025), percentile(samples, .975)]
            metrics["paired_comparisons"].append({
                "split": split, "contrast": left + " minus " + right,
                "mean_correct_rate_difference": statistics.mean(differences),
                "descriptive_product_cluster_bootstrap_95_interval": interval,
                "clusters": len(products),
                "improved": differences.count(1), "worsened": differences.count(-1), "tied": differences.count(0),
                "resamples": config["bootstrap_resamples"] if split == "test" else 0,
                "limitation": "Descriptive resampling of a few synthetic products; no population-level generalization. Development intervals omitted.",
            })
    return metrics


def validate_saved_rows(rows, inputs):
    """Validate every retained record before resume or final verification."""
    documents, cases, config = inputs["documents"], inputs["cases"], inputs["config"]
    retriever, by_id, docs = BM25(documents), {c["id"]: c for c in cases}, {d["id"]: d for d in documents}
    for row in rows:
        case = by_id[row["case_id"]]
        ids, ranked = context_for(case, row["method"], retriever, config["top_k"])
        if row["split"] != case["split"] or row["category"] != case["category"]:
            raise ValueError("Case metadata mismatch.")
        if row["context_ids"] != ids or row["retrieved"] != ranked or row["prompt"] != make_prompt(case["question"], ids, docs):
            raise ValueError("Saved context/prompt mismatch.")
        if row["scores"] != score_answer(row["raw_output"], case):
            raise ValueError("Saved scoring mismatch.")
        if not 0 < row["input_tokens"] <= config["max_input_tokens"]:
            raise ValueError("Invalid input token count.")
        if row["generated_tokens"] != len(row["generated_token_ids"]):
            raise ValueError("Generated-token count differs from saved IDs.")
        if not 0 <= row["generated_tokens"] <= config["max_new_tokens"]:
            raise ValueError("Invalid output token count.")
        components = [row[key] for key in ("retrieval_seconds", "prompt_seconds", "tokenize_seconds", "generate_seconds")]
        if not math.isclose(row["query_seconds"], sum(components), rel_tol=1e-8, abs_tol=1e-8):
            raise ValueError("Timing components do not sum to query time.")
        for key in ("retrieval_seconds", "prompt_seconds", "tokenize_seconds", "generate_seconds", "query_seconds"):
            if not math.isfinite(row[key]) or row[key] < 0:
                raise ValueError("Invalid timing.")
    seen = {}
    for row in rows:
        if row["prompt"] in seen and seen[row["prompt"]] != row["raw_output"]:
            raise ValueError("Identical prompts produced different deterministic outputs.")
        seen[row["prompt"]] = row["raw_output"]


def verify_results(output, project_root=None):
    """Check exact files, coverage, contexts, prompts, score fields and summaries."""
    output = Path(output)
    manifest = json.loads((output / "manifest_sha256.json").read_text())
    expected_files = {"inputs.json", "environment.json", "predictions.jsonl", "metrics.json", "run_status.json"}
    if set(manifest) != expected_files:
        raise ValueError("Evidence manifest has unexpected or missing files.")
    for name, expected in manifest.items():
        if digest_file(output / name) != expected:
            raise ValueError("Manifest hash mismatch: " + name)
    inputs = json.loads((output / "inputs.json").read_text())
    payload = {k: v for k, v in inputs.items() if k != "fingerprint"}
    if digest_bytes(canonical_json(payload).encode()) != inputs["fingerprint"]:
        raise ValueError("Inputs fingerprint mismatch.")
    if project_root is not None:
        root = Path(project_root)
        for name, expected in inputs["source_sha256"].items():
            if digest_file(root / name) != expected:
                raise ValueError("Source differs from recorded run: " + name)
        for name, expected in inputs["data_sha256"].items():
            if digest_file(root / "data" / name) != expected:
                raise ValueError("Data differs from recorded run: " + name)
        if json.loads((root / "config.json").read_text()) != inputs["config"]:
            raise ValueError("Configuration differs from recorded run.")
    documents, cases, config = inputs["documents"], inputs["cases"], inputs["config"]
    validate_dataset(documents, cases, config["top_k"])
    expected_jobs = {(case["id"], method) for case in cases for method in METHODS}
    observed_jobs = [tuple(pair) for pair in inputs["job_order"]]
    if set(observed_jobs) != expected_jobs or len(observed_jobs) != len(expected_jobs):
        raise ValueError("Saved job order does not cover every case and method exactly once.")
    if inputs["methods"] != list(METHODS) or inputs["prompt_version"] != PROMPT_VERSION:
        raise ValueError("Unexpected saved method or prompt protocol.")
    rows = load_predictions(output / "predictions.jsonl")
    validate_prediction_prefix(rows, inputs)
    if len(rows) != len(cases) * len(METHODS):
        raise ValueError("Run is not complete.")
    validate_saved_rows(rows, inputs)
    observed_metrics = json.loads((output / "metrics.json").read_text())
    if observed_metrics != summarize(rows, cases, config):
        raise ValueError("Recomputed metrics differ.")
    status = json.loads((output / "run_status.json").read_text())
    if (status["status"] != "complete" or status["completed_predictions"] != len(rows)
            or status.get("expected_predictions") != len(inputs["job_order"])
            or status.get("fingerprint") != inputs["fingerprint"]):
        raise ValueError("Completion receipt mismatch.")
    return {"status": "verified", "mode": inputs["mode"], "predictions": len(rows),
            "cases": len(cases), "methods": len(METHODS), "evidence_files": len(manifest),
            "scope": "Internal evidence consistency; does not independently authenticate model execution or judge semantic answer equivalence."}


def environment_record(torch, device, threads):
    packages = {}
    for name in ("torch", "transformers", "tokenizers", "sentencepiece", "numpy", "huggingface-hub"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {"python": platform.python_version(), "system": platform.system(), "machine": platform.machine(),
            "packages": packages, "device": str(device), "threads": threads,
            "accelerator": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
            "dtype": "float32", "torch_cuda_version": torch.version.cuda,
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}


def run(output="results/recorded_run", device="auto", smoke=False, project_root=None):
    """Generate or strictly resume a complete frozen evaluation."""
    root = Path(project_root or PROJECT_ROOT).resolve()
    output = Path(output)
    if not output.is_absolute():
        output = root / output
    config = json.loads((root / "config.json").read_text())
    documents = json.loads((root / "data/documents.json").read_text())
    cases = json.loads((root / "data/cases.json").read_text())
    validate_dataset(documents, cases, config["top_k"])
    inputs = make_inputs(root, config, documents, cases, smoke)
    output.mkdir(parents=True, exist_ok=True)
    inputs_path = output / "inputs.json"
    if inputs_path.exists():
        existing = json.loads(inputs_path.read_text())
        if existing != inputs:
            raise ValueError("Saved run differs in source, data, configuration, or mode. Choose a new output directory.")
        if (output / "manifest_sha256.json").exists():
            print(json.dumps(verify_results(output, root), indent=2), flush=True)
            print("Already complete; unchanged:", output, flush=True)
            return output
    elif any(output.iterdir()):
        raise ValueError("Output folder is nonempty without a valid saved protocol; choose a new directory.")
    else:
        write_json(inputs_path, inputs)
    rows = load_predictions(output / "predictions.jsonl")
    validate_prediction_prefix(rows, inputs)
    validate_saved_rows(rows, inputs)

    # Model dependencies are intentionally lazy: --verify needs only Python.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    torch.set_num_threads(config["threads"])
    torch.manual_seed(config["seed"])
    torch.use_deterministic_algorithms(True)
    selected_device = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else "cpu" if device == "auto" else device)
    if selected_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; choose --device cpu or auto.")
    environment = environment_record(torch, selected_device, config["threads"])
    environment_path = output / "environment.json"
    if environment_path.exists():
        previous_environment = json.loads(environment_path.read_text())
        if previous_environment["execution_environment"] != environment:
            raise ValueError("Execution environment differs from saved run; choose a new output directory.")
    elif rows:
        raise ValueError("Saved predictions lack an environment record.")
    else:
        previous_environment = {"execution_environment": environment, "sessions": []}

    # Downloads, model loading and warm-up are measured separately from queries.
    load_start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(config["model_id"], revision=config["model_revision"])
    model = AutoModelForSeq2SeqLM.from_pretrained(config["model_id"], revision=config["model_revision"], torch_dtype=torch.float32, use_safetensors=True)
    model.to(selected_device).eval()
    load_seconds = time.perf_counter() - load_start
    def synchronize():
        if selected_device.type == "cuda":
            torch.cuda.synchronize(selected_device)
    warm_start = time.perf_counter()
    warm = tokenizer("Answer briefly: What color is a clear daytime sky?", return_tensors="pt").to(selected_device)
    with torch.inference_mode():
        model.generate(**warm, max_new_tokens=8, do_sample=False, num_beams=1)
    synchronize()
    warm_seconds = time.perf_counter() - warm_start
    previous_environment["sessions"].append({"first_job_index": len(rows), "model_load_seconds": load_seconds, "warmup_seconds": warm_seconds})
    write_json(environment_path, previous_environment)
    write_json(output / "run_status.json", {"status": "running", "completed_predictions": len(rows), "expected_predictions": len(inputs["job_order"]), "fingerprint": inputs["fingerprint"]})
    retriever = BM25(documents)
    by_case = {c["id"]: c for c in inputs["cases"]}
    by_doc = {d["id"]: d for d in documents}
    print(f"Running {len(inputs['job_order'])} generations; {len(rows)} valid saved predictions reused.", flush=True)
    for case_id, method in inputs["job_order"][len(rows):]:
        case = by_case[case_id]
        synchronize()
        start = time.perf_counter()
        context_ids, ranked = context_for(case, method, retriever, config["top_k"])
        retrieval_end = time.perf_counter()
        prompt = make_prompt(case["question"], context_ids, by_doc)
        prompt_end = time.perf_counter()
        encoded = tokenizer(prompt, return_tensors="pt", truncation=False)
        input_tokens = encoded["input_ids"].shape[1]
        if input_tokens > config["max_input_tokens"]:
            raise ValueError(f"Prompt {case_id}/{method} has {input_tokens} tokens; protocol forbids truncation.")
        encoded = encoded.to(selected_device)
        synchronize()
        tokenization_end = time.perf_counter()
        with torch.inference_mode():
            generated = model.generate(**encoded, max_new_tokens=config["max_new_tokens"], do_sample=False, num_beams=1)
        synchronize()
        # T5 output begins with decoder_start_token_id, which is not generated text.
        generated_ids = generated[0].tolist()[1:]
        raw_output = tokenizer.decode(generated[0], skip_special_tokens=True)
        end = time.perf_counter()
        row = {"case_id": case_id, "split": case["split"], "category": case["category"],
               "method": method, "fingerprint": inputs["fingerprint"], "context_ids": context_ids,
               "retrieved": ranked, "prompt": prompt, "input_tokens": input_tokens,
               "raw_output": raw_output, "generated_token_ids": generated_ids, "generated_tokens": len(generated_ids),
               "hit_output_limit": bool(len(generated_ids) >= config["max_new_tokens"] and (not generated_ids or generated_ids[-1] != tokenizer.eos_token_id)),
               "scores": score_answer(raw_output, case), "retrieval_seconds": retrieval_end - start,
               "prompt_seconds": prompt_end - retrieval_end, "tokenize_seconds": tokenization_end - prompt_end,
               "generate_seconds": end - tokenization_end, "query_seconds": end - start}
        # Flush each complete line so a disconnected runtime can resume valid work.
        with (output / "predictions.jsonl").open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
        rows.append(row)
        write_json(output / "run_status.json", {"status": "running", "completed_predictions": len(rows), "expected_predictions": len(inputs["job_order"]), "fingerprint": inputs["fingerprint"]})
        if len(rows) % 10 == 0 or len(rows) == len(inputs["job_order"]):
            print(f"Saved {len(rows)}/{len(inputs['job_order'])} predictions", flush=True)
    write_json(output / "metrics.json", summarize(rows, inputs["cases"], config))
    write_json(output / "run_status.json", {"status": "complete", "completed_predictions": len(rows), "expected_predictions": len(inputs["job_order"]), "fingerprint": inputs["fingerprint"]})
    names = ["inputs.json", "environment.json", "predictions.jsonl", "metrics.json", "run_status.json"]
    write_json(output / "manifest_sha256.json", {name: digest_file(output / name) for name in names})
    print(json.dumps(verify_results(output, root), indent=2), flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", help="New or exactly matching resumable output directory")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--smoke", action="store_true", help="Two development cases only; separate smoke output")
    parser.add_argument("--verify", metavar="DIRECTORY", help="Verify saved evidence without loading a model")
    args = parser.parse_args()
    if args.verify:
        print(json.dumps(verify_results(args.verify, PROJECT_ROOT), indent=2))
    else:
        output = args.output or ("results/smoke_run" if args.smoke else "results/recorded_run")
        run(output, args.device, args.smoke)


if __name__ == "__main__":
    main()
