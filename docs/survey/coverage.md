# Search scope and checks

**13 December 2026.** We wanted to find methods worth testing on control and manipulation. We scanned bibliographic metadata, searched public GitHub repositories, examined selected documentation and source files, and separately ran the evaluations linked from [the benchmark index](../../benchmarks/). These are different levels of evidence. Only an explicitly linked reproduction or experiment reports a measurement by this project.

[Findings](README.md) · [Snapshot](snapshot.json) · [Citations by source](links.json) · [GitHub query receipt](github.json) · [Screening counts](screen.json) · [Source pointers](projects.jsonl)

## arXiv

We streamed **3,294,281 records** from [Cornell’s arXiv metadata, version 316](https://www.kaggle.com/datasets/Cornell-University/arxiv/versions/316). The December 12 snapshot supplied titles, abstracts, categories, first submission dates and revision numbers. The latest first submission in the index is December 10. The [scan](../../tools/jepa_index.py) parses every record individually. It uses case-insensitive substring matching for JEPA and LeWorldModel, variants of LeWM, LeWAM, and phrases matching joint embedding prediction or joint embedding predictive, including hyphenated forms and plurals. This found **941 records**, with 457 matches in titles and a further 484 in abstracts. The search does not inspect the body of every paper.

| How the record entered the index | Additional IDs | Running total |
| --- | ---: | ---: |
| Title and abstract search via the arXiv API | 923 | 923 |
| Direct arXiv links in five public reading lists | 116 | 1,039 |
| Full metadata scan after removing both previous sets | 16 | **1,055** |

All 923 API IDs appear in the title and abstract scan. The lists contribute two additional keyword matches and 114 references that do not match these expressions. Those 114, including background methods, carry the `linked` flag. Secondary API requests for aliases were throttled, so we used the complete snapshot for the additional search. The [snapshot record](snapshot.json) stores the original query, the dataset fingerprint and all source revisions.

We extracted unique IDs from direct links to arXiv abstract, PDF and HTML pages in the pinned READMEs of [AbdelStark](https://github.com/AbdelStark/awesome-jepa/tree/8eadde1127994d01e8a22b7ea82c39e13a12267e), [AI in Transportation Lab](https://github.com/AI-in-Transportation-Lab/awesome-jepa/tree/a6a38af171498d944bef834841cc332e76c97341), [lockwo](https://github.com/lockwo/awesome-jepa/tree/a1b90d7cd19b8785592d3c02ce18445b6f8c2c52), [ADEPT](https://github.com/ADEPT-ORG/JEPA-Survey/tree/d596ed863549c6797f1d19b291c3d54d2efcfd48) and [Zhangtao167](https://github.com/Zhangtao167/Awesome-JEPA-Series/tree/29c92937daaddbfd99a450cc1dcc8682bdb912d0). There were 950 unique IDs across lists. The last list yielded no direct IDs under that extraction rule. Links inside other files, project pages and papers at other publishers can be missed.

The 16 additional hits illustrate what each search can miss. [UniJEPA](https://arxiv.org/abs/2510.10642v3), [AdaJEPA](https://arxiv.org/abs/2606.32026v1), [CriticJEPA](https://arxiv.org/abs/2611.32357v1), [ProbeShare](https://arxiv.org/abs/2611.24229v1) and [MeTAPlan](https://arxiv.org/abs/2612.03543v1) are useful for robotics. One [economic geography study](https://arxiv.org/abs/2411.08081v1) contains the place name Jepara. We kept the false positive to make the search reproducible. A title can introduce a method, criticize one, or describe a benchmark. Counts of hits cannot be read as counts of architectures.

## GitHub

We searched public repository metadata and indexed READMEs through GitHub’s repository search API. We used **94 queries** and **190 date intervals**. The terms included JEPA, the expanded phrase, LeWM, LeWorldModel, compound names found in the papers and selected spelling variants. One query explicitly included forks. We split large results by creation date from January 1, 2007 to December 13, 2026 and requested up to 100 results per page, sorted by stars. We narrowed several intervals after duplicate results. This reduces the effect of GitHub’s 1,000-result limit.

Across queries, there were **13,808 distinct IDs**. These include 2,628 forks and 11,180 other repositories. Six searches yielded fewer distinct IDs than GitHub advertised, a combined shortfall of 21 rows before cross-query deduplication. The [receipt](github.json) records the exact queries and date partitions. Each partition lists its start, end, reported count and distinct numeric IDs. The [summary](screen.json) lists each discrepancy. The index can change during pagination. Created dates do not freeze later edits.

### How files were chosen

We prioritized projects linked by the papers, official implementations, benchmark infrastructure and candidates with action, dynamics, robotics, control, prediction or contact terms in their metadata. We checked README and tree snapshots at **601 distinct public project names** after resolving redirects. Some additional requests failed or had no README. This was a relevance screen. Names alone frequently match unrelated software. The public [selection](projects.jsonl) includes 72 projects with full commit IDs, including the five community lists and project pages. For 64 repositories we also recorded 141 individual file pointers, including 125 Python files. Other pointers lead to configs, data descriptions, scripts and documentation. A file pointer records a retrieval for inspection. It does not mean every line was audited.

- `name` and `commit` identify a particular public tree. `readme` is the upstream path. `files` contains selected paths in that tree. A few repositories only provided a project description or website.
- `papers` connects arXiv IDs through README links, paper metadata or a specific paper and implementation pairing. Repositories often cite their baselines. A link alone does not establish official authorship. Reading-list links live separately in [links.json](links.json).
- `topics` are nonexclusive keyword matches on title and abstract for papers and on the README for projects. The [rules](../../tools/jepa_index.py) are public. In particular, “memory” can refer to computing resources and “action” can describe recognition. Reading-list pages are excluded from topic tagging.
- The paper index reproduces bibliographic fields and links. External abstracts, source files, datasets and model weights are not bundled by this survey. Their own terms apply. See the separate [license survey](../related-work.md).

## Verify or repeat

From the root on Python 3.11 or newer, verify both local receipts offline. To check all arXiv records independently, download the exact [version 316 ZIP](https://www.kaggle.com/datasets/Cornell-University/arxiv/versions/316) and provide its path. This processes the compressed file without extracting it. A changed or re-compressed archive is rejected.

```bash
python tools/jepa_index.py --check
python tools/jepa_queries.py
python tools/jepa_index.py --rebuild /path/to/arxiv.zip
```

To repeat the public GitHub queries with the GitHub CLI, use a separate cache. The tool pauses between requests, uses your normal GitHub rate limit and never loads third-party code. The output records the new query IDs. Expect different counts over time. An interval that grows beyond 1,000 results needs a new partition.

```bash
python tools/jepa_queries.py --repeat scratch/jepa-queries
```

The search cannot cover private, deleted or unindexed repositories, every fork, methods described only inside a full paper or implementations with no visible link to this family. It cannot establish novelty or a field-wide ranking.
