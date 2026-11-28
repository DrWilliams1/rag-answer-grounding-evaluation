# Applying the experiment to business practice

A support team needs an assistant to answer questions from current policy documents and refer questions those documents cannot resolve. A plausible answer is not sufficient when a missing policy detail could lead to an incorrect customer commitment.

This notebook tests three distinct requirements: finding the relevant passage, returning the policy value in a usable format, and emitting an explicit abstention when the fact is absent. It uses invented policies rather than customer records or real business rules.

## What the recorded run supports

Retrieval found every required test passage. The model returned 21 of 30 answerable responses in the predefined short-answer format. The remaining nine retained the correct value but either omitted units or added wording, so formatting and factual-value assessment must be distinguished.

The larger operational problem was missing information: none of the 30 unanswerable retrieval cases produced the required `UNKNOWN` response. Better retrieval alone did not solve that failure in this fixed model/prompt configuration. The same small dataset is not enough to estimate real customer error rates.

## A practical next evaluation

Use representative, authorized policy documents and questions, including absent facts, similar product names, changing policies, and conflicting versions. Decide what the business considers an acceptable answer before scoring. Measure answer quality, unit correctness, evidence support, and referrals separately.

Compare any new formatting or abstention strategy on fresh held-out questions. Possible candidates include a constrained response format, a separate evidence-sufficiency check, and a review queue. This project has not tested those remedies and does not claim that they work.

Keep authoritative policy decisions in the existing approved workflow while evaluating draft assistance. Review whether the system reduces useful work after accounting for corrections, missed answers, and review time. Accuracy percentages alone do not establish savings or readiness for deployment.

## What this project demonstrates

The portfolio contribution is a reproducible evaluation with a simple baseline, visible reference labels, fixed inputs, raw outputs, error inspection, and measured trade-offs. It shows why a successful retrieval score can coexist with an unusable answer-or-abstain contract.
