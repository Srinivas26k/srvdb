# SrvDB roadmap: 0.4.1 to 1.0

Status: proposed, 2026-11-30. Public summary:
`website/src/content/docs/project/roadmap.md`.

## Principles

- Every item ships with tests and docs; performance items ship with a
  committed benchmark (AGENTS.md sections 10 and 11).
- Scope stays embedded: no servers, GPU or distributed features (section 14).
- Open core: the database is Apache-2.0. The Enterprise edition is sold as
  support, long-term-support builds, compliance help and add-ons kept in a
  separate private repository. Nothing in this repository depends on it.

## Branches and milestones

| Version | Branch | Milestone | Theme |
| --- | --- | --- | --- |
| 0.4.1 | `release/0.4.1` | v0.4.1 | Fix known weak spots |
| 0.5.0 | `release/0.5` (cut after 0.4.1 ships) | v0.5.0 | Stable format and API |
| 0.6.0 | `release/0.6` | v0.6.0 | Encryption, model switch, mmap |
| 1.0.0 | `release/1.0` | v1.0.0 | Promises proven in use |

## 0.4.1: fix the known weak spots

| ID | Item | Issue | Owner agent | Done when |
| --- | --- | --- | --- | --- |
| P1 | PQ recall at the fixed dimension/8 sub-spaces | #95 | dsa-specialist | Test fails before the fix; recall@10 rerun on the social benchmark datasets and published |
| P2 | Hybrid search ranks exact keyword matches too low | #94 | backend-developer | Test with an exact-match query fails before the fix |
| P3 | VecCrash and edge footprint page on the website | new | docs-maintainer | Numbers read from the committed `results.json` files |
| P4 | Good-first issues #66, #67, #68 | existing | community | Left to contributors |

Patch release rules: no format change, no public API removal.

## 0.5: stable

### Compatibility promises (written first)

| ID | Item | Owner agent |
| --- | --- | --- |
| S1 | Format stability policy: 0.5 files open in every later version, with tested in-place migrations | regional-policy-writer, database-architect |
| S2 | API stability and deprecation policy (one minor release minimum) for Python and the main Rust API | regional-policy-writer |
| S3 | Public API audit: `#[non_exhaustive]`, `pub(crate)` where possible, docs on every item | backend-developer |
| S4 | Compatibility test suite: committed files from 0.2, 0.3 and 0.4 must open | qa-sdet |
| S5 | ADR recording the format freeze | database-architect |

### Hardening

| ID | Item | Owner agent |
| --- | --- | --- |
| H1 | cargo-fuzz targets for header, record, metadata, index and settings parsers; run in CI | appsec-engineer |
| H2 | Power-loss crash test in a virtual machine (covers missing fsyncs that `kill -9` cannot detect) | qa-sdet |
| H3 | SECURITY.md review and a documented durability guarantee per operation | regional-policy-writer |

### Measured speed

| ID | Item | Issue | Owner agent |
| --- | --- | --- | --- |
| M1 | Idle-machine latency and throughput comparison | #54 | qa-sdet |
| M2 | ARM measurements on a real device (old Android phone or Oracle Cloud Ampere) | new | qa-sdet |
| M3 | Faster HNSW build where M1 shows a gap | new | dsa-specialist |
| M4 | Structured (randomized Hadamard) rotation for RaBitQ | #53 | dsa-specialist |
| M5 | Release the GIL during search and batch search | new | frontend-developer |
| M6 | Open time: lazy index load | new | database-architect |

0.5 ships when S1 to S5 and H1 to H3 are done and M1 and M2 are
published. M3 to M6 ship only if their benchmark shows a gain.

## 0.6: after stable

- Encryption at rest (ADR first; reviewed crates only, section 9).
- Model switch without full re-embedding (orthogonal Procrustes map;
  measured against full re-embedding).
- Memory-mapped segments for databases larger than RAM on small devices.
- Memory consolidation for agent memory (idle-time merges; no model calls).

## 1.0

1.0 when the 0.5 promises have held for at least two minor releases with no
unplanned format or API break, and external users have run it in production.

## Open decisions

- Offline device sync (merge two database files) needs a ruling on
  AGENTS.md section 14 and an ADR before any work.
- Which Enterprise add-ons, if any, need hooks in the open-source core.
  Any hook must be generally useful and documented, never Enterprise-only.
