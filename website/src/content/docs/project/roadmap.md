---
title: Roadmap
description: What is planned after SrvDB 0.4, up to a stable 0.5 and 1.0.
---

Plans, not promises. Each item ships only with tests, docs and, for
performance work, a reproducible benchmark. Track progress in the
[milestones](https://github.com/Srinivas26k/srvdb/milestones) and vote on
ideas in [GitHub Discussions](https://github.com/Srinivas26k/srvdb/discussions).

## Done

- **0.3, trustworthy storage:** crash-safe `save()`, delete, upsert and
  compact, validated input, typed errors, thread safety, Apache-2.0.
- **0.4, retrieval:** RaBitQ 1, 2 and 4-bit quantization, filtered search,
  keyword and hybrid search, graph links, certified and deadline search,
  memory budgets, checksums, LangChain and LlamaIndex adapters, ARM wheels
  and an examples gallery.

## 0.4.1: fix the known weak spots

- PQ recall is low at the fixed sub-space count
  ([#95](https://github.com/Srinivas26k/srvdb/issues/95)).
- Hybrid search can rank exact keyword matches too low
  ([#94](https://github.com/Srinivas26k/srvdb/issues/94)).
- Publish the crash-consistency (VecCrash) and edge footprint results on
  this site.

## 0.5: stable

0.5 is the first release with compatibility promises:

- **Stable file format.** Databases written by 0.5 open in every later
  version, upgraded in place by a tested migration when needed.
- **Stable API.** The Python API and the main Rust API do not break
  without a deprecation period of at least one minor release.
- **Hardening:** fuzz testing of every file parser, a power-loss crash test
  in a virtual machine, and a written security policy.
- **Measured speed:** search latency and throughput benchmarks on an idle
  machine and on real ARM devices, published with the method and hardware.
- **Performance work** where the benchmarks show a gap: faster HNSW builds,
  a structured rotation for RaBitQ
  ([#53](https://github.com/Srinivas26k/srvdb/issues/53)) and faster open
  times.

## After 0.5

- Encryption at rest.
- Switching embedding models without re-embedding everything.
- Memory-mapped storage for very large databases on small devices.
- **1.0** once 0.5's promises have held across releases and real users.

## SrvDB Enterprise

The database itself stays open source under Apache-2.0. For companies that
need more, a commercial edition is planned: support with response times,
long-term-support releases, help with security and compliance reviews, and
add-ons built for their deployments. Interested? Email
[srinivasvarma764@gmail.com](mailto:srinivasvarma764@gmail.com?subject=SrvDB%20Enterprise).
