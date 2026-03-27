# Retrieval Eval Report

## Setup
- Corpus: `/home/flj/projects/research-copilot/benchmarks/retrieval/corpus`
- Benchmark: `/home/flj/projects/research-copilot/benchmarks/retrieval/benchmark.jsonl`
- Runtime Dir: `/home/flj/projects/research-copilot/tmp/retrieval_eval_runtime`
- Top K: `8`
- Indexed Chunks: `30`

## Overall Metrics
| System | Recall@3 | Recall@5 | Recall@8 | MRR@8 | nDCG@8 | Cases |
|--------|----------|----------|----------|-------|--------|-------|
| baseline | 0.7000 | 0.8167 | 0.8500 | 0.6772 | 0.7116 | 30 |
| rewrite | 0.8167 | 0.9000 | 0.9000 | 0.7761 | 0.8094 | 30 |
| multi_query | 0.8500 | 0.9000 | 0.9000 | 0.7806 | 0.8131 | 30 |

## Breakdown By Tag
| Tag | System | Cases | Recall@8 | MRR@8 | nDCG@8 |
|-----|--------|-------|----------|-------|--------|
| change | baseline | 1 | 1.0000 | 0.2500 | 0.4307 |
| change | multi_query | 1 | 1.0000 | 1.0000 | 1.0000 |
| change | rewrite | 1 | 1.0000 | 1.0000 | 1.0000 |
| constraint | baseline | 2 | 0.2500 | 0.2500 | 0.1934 |
| constraint | multi_query | 2 | 0.5000 | 0.1667 | 0.2853 |
| constraint | rewrite | 2 | 0.5000 | 0.1667 | 0.2853 |
| definition | baseline | 2 | 1.0000 | 1.0000 | 1.0000 |
| definition | multi_query | 2 | 1.0000 | 1.0000 | 1.0000 |
| definition | rewrite | 2 | 1.0000 | 1.0000 | 1.0000 |
| eval | baseline | 1 | 1.0000 | 0.2000 | 0.3869 |
| eval | multi_query | 1 | 1.0000 | 0.5000 | 0.6309 |
| eval | rewrite | 1 | 1.0000 | 0.5000 | 0.6309 |
| finance | baseline | 6 | 0.8333 | 0.7000 | 0.7107 |
| finance | multi_query | 6 | 0.8333 | 0.8333 | 0.8333 |
| finance | rewrite | 6 | 0.8333 | 0.8333 | 0.8333 |
| growth | baseline | 1 | 1.0000 | 0.5000 | 0.6309 |
| growth | multi_query | 1 | 1.0000 | 1.0000 | 1.0000 |
| growth | rewrite | 1 | 1.0000 | 1.0000 | 1.0000 |
| handoff | baseline | 1 | 1.0000 | 1.0000 | 1.0000 |
| handoff | multi_query | 1 | 1.0000 | 1.0000 | 1.0000 |
| handoff | rewrite | 1 | 1.0000 | 1.0000 | 1.0000 |
| hyde | baseline | 1 | 1.0000 | 1.0000 | 1.0000 |
| hyde | multi_query | 1 | 1.0000 | 1.0000 | 1.0000 |
| hyde | rewrite | 1 | 1.0000 | 1.0000 | 1.0000 |
| incident | baseline | 1 | 1.0000 | 1.0000 | 1.0000 |
| incident | multi_query | 1 | 1.0000 | 1.0000 | 1.0000 |
| incident | rewrite | 1 | 1.0000 | 1.0000 | 1.0000 |
| international | baseline | 1 | 1.0000 | 0.1667 | 0.3562 |
| international | multi_query | 1 | 1.0000 | 1.0000 | 1.0000 |
| international | rewrite | 1 | 1.0000 | 1.0000 | 1.0000 |
| margin | baseline | 1 | 1.0000 | 1.0000 | 1.0000 |
| margin | multi_query | 1 | 1.0000 | 1.0000 | 1.0000 |
| margin | rewrite | 1 | 1.0000 | 1.0000 | 1.0000 |
| memory | baseline | 6 | 0.6667 | 0.5833 | 0.6052 |
| memory | multi_query | 6 | 0.8333 | 0.5139 | 0.5936 |
| memory | rewrite | 6 | 0.8333 | 0.4917 | 0.5747 |
| multi_query | baseline | 3 | 0.8333 | 0.8333 | 0.7547 |
| multi_query | multi_query | 3 | 1.0000 | 0.7778 | 0.8569 |
| multi_query | rewrite | 3 | 1.0000 | 0.7778 | 0.8569 |
| ops | baseline | 5 | 1.0000 | 0.8500 | 0.8861 |
| ops | multi_query | 5 | 1.0000 | 1.0000 | 1.0000 |
| ops | rewrite | 5 | 1.0000 | 1.0000 | 1.0000 |
| parser | baseline | 1 | 1.0000 | 0.5000 | 0.6309 |
| parser | multi_query | 1 | 1.0000 | 0.5000 | 0.6309 |
| parser | rewrite | 1 | 1.0000 | 0.5000 | 0.6309 |
| pdf | baseline | 2 | 0.7500 | 0.5000 | 0.5089 |
| pdf | multi_query | 2 | 1.0000 | 0.4167 | 0.6008 |
| pdf | rewrite | 2 | 1.0000 | 0.4167 | 0.6008 |
| postmortem | baseline | 1 | 1.0000 | 1.0000 | 1.0000 |
| postmortem | multi_query | 1 | 1.0000 | 1.0000 | 1.0000 |
| postmortem | rewrite | 1 | 1.0000 | 1.0000 | 1.0000 |
| pricing | baseline | 1 | 1.0000 | 1.0000 | 1.0000 |
| pricing | multi_query | 1 | 1.0000 | 1.0000 | 1.0000 |
| pricing | rewrite | 1 | 1.0000 | 1.0000 | 1.0000 |
| product | baseline | 5 | 1.0000 | 0.7333 | 0.7974 |
| product | multi_query | 5 | 1.0000 | 1.0000 | 1.0000 |
| product | rewrite | 5 | 1.0000 | 1.0000 | 1.0000 |
| profile | baseline | 1 | 0.0000 | 0.0000 | 0.0000 |
| profile | multi_query | 1 | 1.0000 | 0.2500 | 0.4307 |
| profile | rewrite | 1 | 1.0000 | 0.2500 | 0.4307 |
| rag | baseline | 7 | 0.8571 | 0.6000 | 0.6641 |
| rag | multi_query | 7 | 0.8571 | 0.7143 | 0.7517 |
| rag | rewrite | 7 | 0.8571 | 0.7143 | 0.7517 |
| rerank | baseline | 1 | 1.0000 | 0.5000 | 0.6309 |
| rerank | multi_query | 1 | 1.0000 | 1.0000 | 1.0000 |
| rerank | rewrite | 1 | 1.0000 | 1.0000 | 1.0000 |
| resume | baseline | 1 | 0.0000 | 0.0000 | 0.0000 |
| resume | multi_query | 1 | 0.0000 | 0.0000 | 0.0000 |
| resume | rewrite | 1 | 0.0000 | 0.0000 | 0.0000 |
| retention | baseline | 1 | 1.0000 | 1.0000 | 1.0000 |
| retention | multi_query | 1 | 1.0000 | 1.0000 | 1.0000 |
| retention | rewrite | 1 | 1.0000 | 1.0000 | 1.0000 |
| rewrite | baseline | 11 | 0.9091 | 0.9091 | 0.9091 |
| rewrite | multi_query | 11 | 0.9091 | 0.9091 | 0.9091 |
| rewrite | rewrite | 11 | 0.9091 | 0.9091 | 0.9091 |
| risk | baseline | 1 | 0.0000 | 0.0000 | 0.0000 |
| risk | multi_query | 1 | 0.0000 | 0.0000 | 0.0000 |
| risk | rewrite | 1 | 0.0000 | 0.0000 | 0.0000 |
| slo | baseline | 1 | 1.0000 | 1.0000 | 1.0000 |
| slo | multi_query | 1 | 1.0000 | 1.0000 | 1.0000 |
| slo | rewrite | 1 | 1.0000 | 1.0000 | 1.0000 |
| synonym | baseline | 4 | 1.0000 | 1.0000 | 1.0000 |
| synonym | multi_query | 4 | 1.0000 | 1.0000 | 1.0000 |
| synonym | rewrite | 4 | 1.0000 | 1.0000 | 1.0000 |
| task_query | baseline | 1 | 1.0000 | 1.0000 | 0.8772 |
| task_query | multi_query | 1 | 1.0000 | 1.0000 | 1.0000 |
| task_query | rewrite | 1 | 1.0000 | 1.0000 | 1.0000 |
| valuation | baseline | 1 | 1.0000 | 0.2000 | 0.3869 |
| valuation | multi_query | 1 | 1.0000 | 1.0000 | 1.0000 |
| valuation | rewrite | 1 | 1.0000 | 1.0000 | 1.0000 |
| workflow | baseline | 1 | 1.0000 | 1.0000 | 1.0000 |
| workflow | multi_query | 1 | 1.0000 | 0.3333 | 0.5000 |
| workflow | rewrite | 1 | 1.0000 | 0.2000 | 0.3869 |

## Query-Level Diff
| Case | Tags | Baseline Rank | Rewrite Rank | Multi Rank |
|------|------|---------------|--------------|------------|
| q001 | memory, definition | 1 | 1 | 1 |
| q002 | memory, synonym, rewrite | 1 | 1 | 1 |
| q003 | memory, workflow | 1 | 5 | 3 |
| q004 | memory, rag | 2 | 2 | 2 |
| q005 | memory, profile | miss | 4 | 4 |
| q006 | memory, resume | miss | miss | miss |
| q007 | rag, rewrite, definition | 1 | 1 | 1 |
| q008 | rag, rewrite, constraint | miss | miss | miss |
| q009 | rag, multi_query | 1 | 1 | 1 |
| q010 | rag, hyde, rewrite | 1 | 1 | 1 |
| q011 | rag, rerank | 2 | 1 | 1 |
| q012 | rag, eval | 5 | 2 | 2 |
| q013 | finance, synonym, rewrite | 1 | 1 | 1 |
| q014 | finance, synonym, rewrite | 1 | 1 | 1 |
| q015 | finance, margin | 1 | 1 | 1 |
| q016 | finance, valuation | 5 | 1 | 1 |
| q017 | finance, risk | miss | miss | miss |
| q018 | finance, task_query, multi_query | 1 | 1 | 1 |
| q019 | product, growth | 2 | 1 | 1 |
| q020 | product, synonym, rewrite | 1 | 1 | 1 |
| q021 | product, retention | 1 | 1 | 1 |
| q022 | product, pricing, rewrite | 1 | 1 | 1 |
| q023 | product, international | 6 | 1 | 1 |
| q024 | ops, incident, rewrite | 1 | 1 | 1 |
| q025 | ops, slo, rewrite | 1 | 1 | 1 |
| q026 | ops, change | 4 | 1 | 1 |
| q027 | ops, handoff, rewrite | 1 | 1 | 1 |
| q028 | ops, postmortem | 1 | 1 | 1 |
| q029 | pdf, parser | 2 | 2 | 2 |
| q030 | pdf, multi_query, constraint | 2 | 3 | 3 |

## Failure Cases
- `q005` `baseline` missed all gold chunks for query: 怎么记录用户偏好的语言和输出格式
- `q006` `baseline` missed all gold chunks for query: 任务挂起以后下一轮怎么继续
- `q008` `baseline` missed all gold chunks for query: 如何用同义词和约束条件扩展查询
- `q017` `baseline` missed all gold chunks for query: 财务分析里常见风险项有哪些
- `q006` `rewrite` missed all gold chunks for query: 任务挂起以后下一轮怎么继续
- `q008` `rewrite` missed all gold chunks for query: 如何用同义词和约束条件扩展查询
- `q017` `rewrite` missed all gold chunks for query: 财务分析里常见风险项有哪些
- `q006` `multi_query` missed all gold chunks for query: 任务挂起以后下一轮怎么继续
- `q008` `multi_query` missed all gold chunks for query: 如何用同义词和约束条件扩展查询
- `q017` `multi_query` missed all gold chunks for query: 财务分析里常见风险项有哪些
