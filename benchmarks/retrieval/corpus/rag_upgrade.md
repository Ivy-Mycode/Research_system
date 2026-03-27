# RAG Upgrade

## Query Rewrite
Query rewrite expands the original query with synonyms, entity terms, and constraint phrases. It helps recall documents that use different wording.

## Multi-Query Retrieval
Multi-query retrieval issues several search variants, merges the recalled candidates, and deduplicates repeated chunks before reranking.

## HyDE Expansion
HyDE builds a hypothetical answer paragraph to improve vector recall when the user query is too short or too abstract.

## Reranker
After recall, the reranker promotes candidates with better lexical overlap, stronger title match, and route coverage across vector and sparse retrieval.

## Evaluation Metrics
Offline retrieval evaluation tracks Recall@K, MRR, and nDCG on a fixed benchmark so the team can compare baseline, rewrite, and multi-query variants.
