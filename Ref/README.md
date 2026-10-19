# Ref — local copies of the cited papers

The seven papers this work builds on, as downloaded PDFs. **The PDFs themselves are not
committed** (`.gitignore` excludes `Ref/*.pdf`): they are copyrighted by their publishers,
and binaries do not belong in the repository history. This file is committed so the folder
documents itself and the mapping stays reproducible.

Regenerate the folder with:

```bash
bash Ref/fetch.sh
```

## What is here

| File | Paper | Venue | Source |
|:---|:---|:---|:---|
| `osdi22-yu.pdf` | Orca: A Distributed Serving System for Transformer-Based Generative Models | OSDI'22, pp. 521–538 | [USENIX](https://www.usenix.org/system/files/osdi22-yu.pdf) |
| `2309.06180v1.pdf` | Efficient Memory Management for LLM Serving with PagedAttention (vLLM) | SOSP'23 | [arXiv:2309.06180](https://arxiv.org/abs/2309.06180) |
| `2403.02310v3.pdf` | Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve | OSDI'24 | [arXiv:2403.02310](https://arxiv.org/abs/2403.02310) |
| `osdi24-zhong-yinmin.pdf` | DistServe: Disaggregating Prefill and Decoding for Goodput-optimized LLM Serving | OSDI'24 | [USENIX](https://www.usenix.org/system/files/osdi24-zhong-yinmin.pdf) |
| `2311.18677v2.pdf` | Splitwise: Efficient Generative LLM Inference Using Phase Splitting | ISCA'24 · [DOI](https://doi.org/10.1109/ISCA59077.2024.00019) | [arXiv:2311.18677](https://arxiv.org/abs/2311.18677) |
| `2407.00079v5.pdf` | Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving | arXiv only | [arXiv:2407.00079](https://arxiv.org/abs/2407.00079) |
| `NeurIPS-2022-flashattention-*.pdf` | FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness | NeurIPS'22 | [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2022/hash/67d57c32e20fd0a7a302cb81d36e40d5-Abstract-Conference.html) |

## Verification notes

- **Orca has no arXiv version** — the USENIX PDF is the only source, and the page range
  (521–538) comes from its BibTeX entry.
- **Splitwise** is titled in lower case on arXiv ("…using phase splitting") and in title
  case in the ISCA proceedings ("…Using Phase Splitting"). Both are the same paper.
- **Mooncake** is a living preprint: v1 was June 2024, the copy here is v5. Cite the
  version you actually read.
- Author lists in `docs/PAPER.md` were checked against the arXiv abstract pages, not
  against Google Scholar's BibTeX export, which frequently abbreviates names incorrectly.
- DBLP is a good cross-check for page numbers but now sits behind a bot check
  (Anubis), so it needs a browser rather than a script.
