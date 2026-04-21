# ADR-001: Modularity via JSON contracts between stages

**Status:** Accepted
**Date:** 2026-04-21

## Context

The thesis proposes a modular architecture for document processing where the four stages (ingestion, OCR, normalization, semantic analysis) must be independently replaceable. There are several possible mechanisms to implement modularity at this granularity:

1. **In-process Python objects** — pass dataclass instances directly between functions.
2. **Message queues** — RabbitMQ/Kafka between stages for fully asynchronous execution.
3. **Microservices** — each stage as a separate HTTP service.
4. **JSON files on disk** — each stage reads and writes a file in a shared directory.

## Decision

We adopt **option 4: JSON files on disk, validated by JSON Schemas and typed by Pydantic models**.

Each stage produces one JSON document per input document, written under `data/intermediate/<run_id>/<stage>/<document_id>.json`. The next stage reads that file as its input.

## Consequences

### Positive

- **Inspection for free.** At any point during development, the output of any stage can be opened in a text editor and read. This is invaluable when debugging a failing pipeline on a single document.
- **Isolated module execution.** Any stage can be re-run without re-executing the earlier stages, because its input is just a file on disk. This is the practical answer to the defense question *"how would I execute only the normalization module?"*: the command `python scripts/run_single_module.py --module normalization --input ocr_output.json` is enough.
- **Language independence for free.** If later we want to rewrite the OCR stage in Rust for performance, only the binary interface (reads `ingested.json`, writes `ocr_output.json`) needs to match. We chose not to depend on in-process Python objects specifically to preserve this option.
- **Traceability and reproducibility.** A run's full history is recoverable from disk. Combined with versioned config YAMLs, this gives Sculley et al.'s (2015) "configuration + data provenance" recommendation for free.
- **Schema validation.** JSON Schemas in `docs/schemas/` can validate inputs independently of the Python code.

### Negative

- **Disk I/O overhead.** For a 1000-document dataset (SROIE size), writing 4 intermediate files per document means 4000 JSON writes per run. Measured on SROIE this is negligible compared to the OCR runtime (Tesseract dominates).
- **Not suitable for high-throughput production.** A production deployment would likely replace the file-on-disk bus with a proper queue. That is acceptable: the thesis scope explicitly excludes production deployment, and the contracts themselves would not change — only the transport.
- **No streaming.** Each stage processes the full document before handing off. For the document sizes in scope this is not a limitation.

## Alternatives considered

- **Option 1** (in-process objects) was rejected because it makes stage isolation effectively impossible: re-running just the normalization requires keeping the OCR engine loaded in memory, which defeats the point of modularity.
- **Option 2** (message queues) introduces operational complexity (a broker to install, configure, monitor) that is disproportionate for a TFM.
- **Option 3** (microservices) has the same problem amplified: each service has its own lifecycle, deployment, ports, health checks.

JSON on disk gives the benefits of the heavier options without their operational cost. For a production system we would revisit this trade-off; for a TFM it is the right balance.

## References

- Parnas, D. L. (1972). On the criteria to be used in decomposing systems into modules. *Communications of the ACM*, 15(12).
- Hohpe, G., & Woolf, B. (2003). *Enterprise integration patterns*. Addison-Wesley. Pipes and Filters pattern.
- Sculley, D., et al. (2015). Hidden technical debt in machine learning systems. *NeurIPS 28*.
