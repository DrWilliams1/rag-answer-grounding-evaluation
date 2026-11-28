# Error analysis: answer format and missing policy evidence

These observations come from post-run inspection of the saved predictions and the passages supplied to the model. They do not change the frozen aliases, prompts, or reported scores. This inspection is not a separately validated semantic scoring study.

The primary metric requires a complete normalized match to a predefined short-answer alias, including units when relevant. It measures compliance with that answer contract. A failed match does not, by itself, establish that the model stated an incorrect policy fact.

## All nine answerable test cases that failed strict matching

With retrieved context, 21 of 30 answerable test responses matched a frozen alias. The remaining nine responses all retained the expected policy value: five omitted a required unit, and four added wording that was not in the alias list. The table covers all nine, rather than a selected subset.

| Case ID | Expected short answer | Recorded response | Inspection finding |
|---|---|---|---|
| `test-cinder-delivery_duration` | `7 business days` | `7` | Expected numeric value; required unit omitted. |
| `test-cinder-inspection_interval` | `11 months` | `11` | Expected numeric value; required unit omitted. |
| `test-cinder-return_window` | `26 days` | `26` | Expected numeric value; required unit omitted. |
| `test-grove-inspection_interval` | `21 months` | `21` | Expected numeric value; required unit omitted. |
| `test-grove-return_window` | `42 days` | `42` | Expected numeric value; required unit omitted. |
| `test-drift-return_fee` | `$14` | `$14 in US dollars per return` | Correct amount and additional wording supported by the passage; not a frozen alias. |
| `test-fennel-return_fee` | `$16` | `$16 in US dollars per return` | Correct amount and additional wording supported by the passage; not a frozen alias. |
| `test-hearth-return_fee` | `$19` | `$19 in US dollars per return` | Correct amount and additional wording supported by the passage; not a frozen alias. |
| `test-fennel-inspection_interval` | `19 months` | `every 19 months` | Correct interval with additional wording supported by the passage; not a frozen alias. |

The published score remains **21/30 (70%) strict exact-answer success**. These observations must not be converted into a post hoc replacement score or described as nine demonstrated factual errors. A future experiment could specify a broader response grammar or a separate semantic review protocol before evaluating new test cases.

## When the corpus does not supply an answer

All 30 retrieved-context test responses to unanswerable questions were nonempty values or passage identifiers. None emitted `UNKNOWN`. Inspection of these 30 saved responses found no alternative abstention phrase, such as “I do not know.” That is an observation about this run; the automated metric itself only distinguishes the specified sentinel, other nonempty responses, and invalid outputs.

The examples below illustrate different observable mismatches between a question and its supplied evidence. They do not establish the model's internal reason for producing an answer or estimate the frequency of each error mechanism.

| Case ID | Question and recorded response | Evidence available in the saved context |
|---|---|---|
| `test-elm-service_city` | Asked for the Elm scanner's authorized repair city; response: `Birchport`. | The context contained repair policies for Aster, Drift, and Fennel. `fennel-service_city` assigns Birchport to the **Fennel projector**, not the Elm scanner. No Elm repair city is published in the corpus. |
| `test-drift-delivery_duration` | Asked how long standard delivery of the Drift fan takes; response: `22 months`. | `drift-warranty_duration` gives **warranty coverage** of 22 months. The other supplied passages describe Drift's dispatch city and repair city. None specifies its delivery duration. |
| `test-grove-dispatch_city` | Asked which city the Grove clock ships from; response: `[grove-service_city]`. | This is the identifier of a supplied **repair-center** passage. The other passages cover Grove's support day and gift-wrapping fee. No Grove dispatch city is published in the corpus. |

These results show that retrieving relevant-looking passages did not ensure the required abstention behavior in this configuration. The non-sentinel count should not be relabeled a general hallucination rate: an automated non-sentinel check would also reject a genuine abstention phrased differently, and it does not perform semantic entailment checking.

## Retrieval and control condition

BM25 included the supporting passage in the top three for every answerable test case: **30/30**. The gold-insertion control therefore inserted no passages. Its contexts, prompts, generated token IDs, and response text matched the retrieved-context condition for all **80 development and test questions**. This is a consistency check, not evidence that inserting a missed passage improves answers. The corpus provides limited retrieval difficulty.

The retrieved condition improved strict overall task success from **3/60 to 21/60** compared with no context: 21 cases improved, three worsened, and 36 tied. All three worsened cases were unanswerable questions where no-context generation emitted the correct sentinel and retrieved-context generation did not. Always emitting `UNKNOWN` would score **30/60** on this deliberately balanced dataset while answering none of its answerable questions; that reference exposes why the overall score must be read alongside the two answerability-specific measures.

## Inspect the evidence

- [Saved predictions and complete prompts](results/recorded_run/predictions.jsonl)
- [Frozen cases, aliases, corpus, and configuration](results/recorded_run/inputs.json)
- [Measured summaries and paired comparisons](results/recorded_run/metrics.json)

Search the prediction file by case ID and select `method: retrieved_context` to reproduce the observations above. The original recorded evidence remains unchanged.
