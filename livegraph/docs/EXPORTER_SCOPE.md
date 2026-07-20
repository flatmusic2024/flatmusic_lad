# Exporter scope

The manuscript's system-side P0 audit references an orchestration-assurance exporter, two JSON schemas, and three targeted test suites. Those sources are not included here.

They were excluded because the audited exporter modules are not a self-contained component: their import graph reaches the engine store, phase assembler, candidate registry, promotion state machine, model-safe serializer, contracts package, and several workflow modules. The available source snapshot also had no repository-level license. Copying only the six named modules and two schemas would therefore produce a misleading, non-runnable fragment with unclear redistribution terms.

The benchmark, SFT, GRPO, and endpoint-evaluation code in this repository is self-contained relative to its documented Python and model dependencies. Reproducing the exporter audit additionally requires a separately licensed OAE release and the frozen five-document P0 artifact corpus. Until those are published, the exporter result should be treated as provenance evidence rather than an independently runnable part of this repository.
