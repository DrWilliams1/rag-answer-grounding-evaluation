# RAG Answer Grounding: Answer or Abstain?

**Joe Williams · Portfolio project 6 · Completed CPU experiment**

Retrieval helped a small language model extract policy values, but did not make it reliably decline questions with missing information. This experiment separates finding evidence, producing an exact short answer, and following an abstention instruction.

[Executed, runnable notebook](RAG_Answer_Grounding_Evaluation.ipynb) · [Code walkthrough](CODE_WALKTHROUGH.md) · [Error analysis](ERROR_ANALYSIS.md) · [Business application](BUSINESS_CASE.md)

## Measured results

The test set contains **60 fictional support questions: 30 answerable and 30 unanswerable**, covering six products. The same frozen FLAN-T5-small model is evaluated under three fixed conditions.

| Condition | Exact short answers / 30 answerable | Required `UNKNOWN` / 30 unanswerable | Overall contract correctness / 60 |
|---|---:|---:|---:|
| No context | 0/30 (0%) | 3/30 (10%) | 3/60 (5%) |
| BM25 top-three passages | 21/30 (70%) | 0/30 (0%) | 21/60 (35%) |
| Gold-insertion diagnostic | 21/30 (70%) | 0/30 (0%) | 21/60 (35%) |

**The 70% figure measures exact answer format as well as content.** Inspection of the nine failed answerable outputs found five correct numbers missing their required units and four correct values with additional wording. Those nine failures do not establish nine incorrect policy facts. The original aliases and scores remain unchanged after testing; see the case-level error analysis.

All 30 unanswerable retrieval cases produced nonempty responses other than `UNKNOWN`. This is a literal failure of the specified response contract. The automated metric does not independently judge semantic refusal, entailment, or hallucination.

Always returning `UNKNOWN` would score **50% overall** on this deliberately balanced set, while answering none of the answerable questions. Retrieval's 35% therefore remains below that reference despite improving over the 5% no-context control. The no-context prompt also requires supplied evidence; it is not a general assessment of the model's background knowledge.

![Answer accuracy and abstention on the fixed test set](results_chart.png)

The dashed line is the 50% overall always-abstain reference. Each right-hand panel has a different 30-question denominator.

Retrieval improved overall contract correctness by **30 percentage points** over no context: 21 cases improved, three worsened, and 36 tied. The descriptive paired product-cluster bootstrap interval is **+23.3 to +40.0 points**, based on 2,000 resamples of six synthetic products. It does not establish performance across real organizations or a wider population.

## What this experiment isolates

- **No context:** the fixed instruction and question, with no policy passages.
- **Retrieved context:** BM25 selects three passages from the shared corpus.
- **Gold insertion:** if retrieval misses the supporting passage, replace its lowest-ranked passage with the reference passage. Unanswerable cases keep the retrieved context. This uses reference labels and is a diagnostic, not a deployment option.

BM25 retrieved the supporting passage for **all 30 answerable test questions**. Gold insertion consequently changed no test context; its prompts and outputs matched retrieval exactly. This dataset did not exercise retrieval-miss recovery. The extra condition checks consistency, not an independent gain.

The corpus has 40 short passages about eight fictional products. Each product publishes five of ten policy fields. The same fields are counterbalanced between answerable and unanswerable questions within each split. Two products supply 20 development questions; six different products supply 60 test questions. Question templates and the corpus are shared. Configuration and answer aliases were fixed before generation; development outputs were not used for model or prompt selection.

The model revision, decoding settings, data, source fingerprints, all **240 predictions**, and timings are saved under [results/recorded_run](results/recorded_run). No training or paid API is used. The model runs in float32 with greedy decoding and at most 32 new tokens. All prompts fit the 512-token input limit; no truncation or output-limit hits occurred.

Median warm CPU query times were **93.5 ms** without context, **119.0 ms** with retrieval, and **123.3 ms** for the identical-context diagnostic. These are sequential per-question measurements from one run, including retrieval, tokenization, and generation. They are not repeated load tests or production latency guarantees. Model loading and warm-up are recorded separately.

## Run and verify

Open the notebook in Colab or Jupyter and run its cells in order. It contains the readable source modules and recreates its working files, so there is no separate helper package to find. CPU is the default; GPU is optional. The first run downloads model weights. Save the generated ZIP and executed notebook before a temporary runtime disappears. The notebook creates an export link without starting an automatic browser download.

For a local run:

```bash
pip install -r requirements.txt
python run_experiment.py --device cpu --output results/new_run
```

To verify the published evidence using only Python's standard library:

```bash
python run_experiment.py --verify results/recorded_run
python -m unittest discover -s tests -v
```

Verification checks hashes, complete case/condition coverage, prompts, contexts, scores, paired comparisons, and identical-prompt consistency. It checks internal evidence consistency, not independent authentication of execution. A completed matching run is reused; incompatible source, configuration, data, or a partially written record is rejected rather than silently mixed.

All ten code cells executed successfully on CPU using sequential IPython execution, and eight contract tests passed. Hosted Colab execution was not performed here. See [validation.json](validation.json) for the tested environment and scope.

For business use, finding the right passage is only one acceptance criterion. This model and prompt need a separately evaluated response-format and abstention strategy before use in customer-facing decisions. A future experiment should use new test cases after any prompt changes. [Sources and license scope](ATTRIBUTION.md).
