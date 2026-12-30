# Project documentation

Maintain `reports/results.docx` as the living reference for this data tool. Whenever a task changes the tool's implementation, processing stages, verification parameters, result formats, storage paths, folder structure, commands, or development status, update the document before completing the task. Keep the current implemented behavior and proposed work clearly identified. Preserve the existing document structure and relevant historical context.

When a processing stage introduces new generated result or cache locations, update `delete_results.L0.py` to include them. Keep cleanup scoped to generated project outputs and caches.

Maintain each dataset's shared `layer0/metadata/<dataset_id>.json` as the pipeline evolves. Preserve confirmed source units and existing metadata, use local deterministic unit discovery, and pause measurement-specific QC for unresolved required units. Only manually entered unit metadata may be sent to the LLM for QC unit validation; all measurement computations and graphs run locally.

When adding a new runnable processing stage, update `run.py` and the documented execution sequence so the single-command pipeline remains current.
