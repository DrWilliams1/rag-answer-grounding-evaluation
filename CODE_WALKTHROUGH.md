# Code walkthrough

This experiment asks whether supplying retrieved policy passages helps a small language model give correct short answers and decline questions those passages cannot answer. It separates document retrieval from answer generation so a failure can be traced to the supplied evidence, the model's response, or the scoring contract.

There is no model training, paid API, or second language model judging the answers. The main implementation is in [data_builder.py](data_builder.py) and [run_experiment.py](run_experiment.py); [config.json](config.json) fixes the model revision and evaluation settings.

## 1. Build a controlled document collection

`build_dataset()` creates 40 short passages and 80 questions about eight fictional products. Each product has ten possible policy fields but publishes only five. A question is answerable only when its product's requested field appears in the document collection. Otherwise, its expected response is `UNKNOWN`.

There are 20 development questions about two products and 60 test questions about six different products. Both splits contain equal numbers of answerable and unanswerable questions. Complementary product pairs also balance answerability within every policy field: each test field has three answerable and three unanswerable cases. This prevents a field such as warranty duration from always signaling that the model should answer or abstain.

The question products are disjoint across splits, but all 40 documents belong to the shared searchable corpus. Supplying test-product policies is intentional: a document assistant needs access to the policies it is asked about. Question templates and document structure are shared, so this is not a test of arbitrary customer language or unfamiliar policy formats.

`fact_for()` supplies a passage sentence, a canonical answer, and fixed equivalent short-answer aliases. Duration aliases retain their units; monetary aliases retain their currency. `validate_dataset()` checks IDs, split sizes, balance, and supporting-document references before any model output is generated. The dataset and accepted aliases should remain fixed when interpreting the recorded run.

## 2. Retrieve passages with BM25

`BM25` indexes each passage's title and text. `tokenize()` normalizes Unicode and case, then extracts word tokens. It does not add synonyms, stem words, or use embeddings.

BM25 rewards matching query terms that are informative within the collection, limits the benefit of repeating a term, and adjusts for document length. The implementation fixes `k1=1.5` and `b=0.75`. `search()` scores every document and returns the top three; document IDs break score ties consistently.

This is a transparent, inexpensive retrieval baseline. Its limitation is dependence on word overlap: a useful passage may rank poorly when a question uses different wording. Retrieving three passages also introduces distractors, including facts about other fields or products.

## 3. Change the context while holding the model fixed

`context_for()` constructs three conditions for every question:

| Condition | Passages supplied | Purpose |
|---|---|---|
| `no_context` | None | Observe responses when no policy evidence is supplied. |
| `retrieved_context` | BM25's top three | Evaluate the practical retrieval-and-answer pipeline. |
| `oracle_context` | The retrieved set, with its lowest-ranked passage replaced by the gold passage only when that passage is missing | Diagnose whether supplying missing evidence changes the answer. |

The oracle condition uses answer-key information and is not deployable. When retrieval already finds the gold passage, the oracle leaves the context and passage order unchanged. For unanswerable questions, it also leaves the retrieved context unchanged. This makes those prompts identical across the two conditions, which the verifier checks against their recorded outputs.

Oracle performance is a diagnostic, not a guaranteed upper bound. Inserting a passage changes the evidence available to the model, but the model can still ignore it, confuse it with another passage, or fail to follow the response format.

The diagnostic is informative about missing evidence only when retrieval actually misses a supporting passage. If every gold passage is already in the retrieved set, these two conditions duplicate one another and cannot measure the benefit of repairing retrieval misses.

`make_prompt()` asks the model to use only the supplied passages, return a short answer with units where relevant, and output exactly `UNKNOWN` when the requested product fact is absent. It does not expose answer aliases, answerability labels, or the expected answer. Passage IDs and full prompts are saved for inspection; the model is not asked to generate citations, and there is no citation-quality score.

## 4. Generate and save each response

`run()` loads `google/flan-t5-small` at the immutable revision in `config.json`. It uses float32 weights, evaluation mode, one beam, and greedy decoding. CPU execution is supported; the command-line device option also permits an available GPU. The actual hardware, packages, and settings are recorded with the run.

The input limit is 512 tokens. The runner stops if a prompt exceeds it instead of silently dropping passages through truncation. Responses have a 32-token generation budget, and output-limit hits are reported. A small budget can affect scores, so limit hits must be considered when explaining failures.

The full experiment contains 240 generations: 80 questions multiplied by three conditions. A fixed seed shuffles the job order, avoiding a schedule that always runs one entire method first. Development results are descriptive; this fixed run does not use them to select a model or tune a threshold. The separate smoke mode uses two development questions and produces six generations, not benchmark results.

Every prediction records its raw response, supplied passage IDs, retrieval scores, full prompt, token counts, timings, and computed scores. Model loading and warm-up are timed separately. Query time includes retrieval, prompt construction, tokenization, generation, and decoding. These are sequential observed timings, without repeated independent latency trials; different output lengths also affect comparisons.

## 5. Score answers without a hidden judge

`normalize_answer()` standardizes Unicode, case, whitespace, and terminal sentence punctuation. It retains meaningful internal punctuation, decimal points, units, and negation. `score_answer()` then applies the fixed contract:

- An answerable case passes only when the complete normalized response matches a listed alias.
- An unanswerable case passes only when the normalized response is `unknown`.
- Empty or punctuation-only responses are invalid, not successful abstentions.
- Every other response fails the fixed response contract when it does not match an answer alias or the required abstention token. Nonempty responses other than `UNKNOWN` are counted separately from invalid outputs.

For example, a response of `26 days.` can match the alias `26 days`; the bare number `26` cannot. A longer explanation that contains the right fact may still fail exact scoring. This is a reproducible short-answer test, not a semantic judgment of every possible paraphrase.

`non_sentinel_nonempty_on_unanswerable` flags a nonempty response other than the required `UNKNOWN` token when the requested fact is absent from the controlled corpus. This includes a response such as `I do not know`, even though a person would recognize it as abstention. The metric therefore measures failure to follow the exact response contract; it does not establish that every flagged response contains an unsupported factual claim. Empty or punctuation-only responses also fail to emit the sentinel, but remain in the separate invalid-output category. No automatic semantic hallucination judgment is made.

`summarize()` reports overall correctness alongside answerable-case accuracy, exact `UNKNOWN` compliance on unanswerable cases, other nonempty responses, invalid outputs, and supporting-passage hits. The denominators matter: test answer accuracy uses 30 answerable cases, abstention uses 30 unanswerable cases, and overall correctness uses all 60. Always returning `UNKNOWN` would score 50% overall on this balanced test, so overall correctness alone is insufficient.

## 6. Compare matched questions and preserve evidence

The paired comparisons measure retrieved context minus no context, and oracle context minus retrieved context. They count improved, worsened, and tied questions. For test intervals, the bootstrap resamples whole products with replacement, keeping each product's questions together. It uses 2,000 resamples with a fixed seed.

Clustering recognizes that questions about one product share facts and passages. However, six synthetic test products remain too few to support broad population claims. The intervals describe this benchmark's variation; they do not establish performance on a real support queue. Development intervals are omitted because that split contains only two products.

`make_inputs()` fingerprints the source, data, configuration, prompt version, and exact shuffled job order. Each complete prediction is appended and flushed after generation. Resuming requires a matching protocol and environment, with saved predictions forming the exact prefix of the original job order. The runner also rechecks those saved rows before loading the model. Partial or malformed records cause an error rather than being silently discarded.

On completion, `manifest_sha256.json` records hashes for the saved evidence files. `verify_results()` checks those hashes, prediction coverage, contexts, reconstructed prompts, score fields, and recomputed summaries. It can run without loading model weights:

```bash
python run_experiment.py --verify results/recorded_run
```

Verification establishes internal consistency of the exported evidence. It does not independently authenticate model execution or replace human assessment of useful business responses. Results should be reported only from a completed, verified run, with the strict scoring contract and synthetic scope kept visible.
