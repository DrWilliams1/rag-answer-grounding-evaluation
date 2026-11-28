# Sources and license scope

This original portfolio experiment uses a fixed fictional support-policy corpus, a transparent BM25 retriever, and a frozen language model. It does not reproduce a classroom notebook or claim results from another project.

- Google, [FLAN-T5 small model card](https://huggingface.co/google/flan-t5-small), pinned to revision `0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab`. Model weights have the upstream Apache-2.0 license and are downloaded separately.
- Hugging Face, [Transformers T5 documentation](https://huggingface.co/docs/transformers/v4.57.1/model_doc/t5), for the tokenizer, sequence-to-sequence model interface, and generation API. The experiment pins Transformers 4.57.6.
- Manning, Raghavan, and Schütze, [Introduction to Information Retrieval: Okapi BM25](https://nlp.stanford.edu/IR-book/html/htmledition/okapi-bm25-a-non-binary-model-1.html), for lexical-retrieval background. This implementation uses positive smoothed inverse document frequency, fixed k1=1.5 and b=0.75, unique query terms, and document-ID tie breaking; its exact formula is visible in the code.
- Lewis et al., [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401), 2020, as background for retrieval-augmented generation. This project is a simple fixed retrieve-then-generate pipeline and does not replicate that paper's trained architecture or benchmarks.

The MIT license covers this repository's original code, documentation, and synthetic dataset. It does not relicense third-party libraries or model weights. There are no real customer records, private policy documents, or model weight files in the repository.
