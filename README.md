# CFD-Net v5.2 core workflow

## Workflow

1. Build the official candidate selection and query split.
2. Build case-factor tasks and obtain factor extraction results.
3. Construct Protocol-B factor pairs and obtain relation annotations.
4. Select optional arbitration cases, merge final relation labels, and build features/tensors.
5. Train Neural-Lite, Residual-Full, and relation-category ablations.
6. Export OOF scores, build the static fusion matrix, and analyze difficult cases.

## Layout

- Root Python files: shared LeCaRDv2 selection, factor construction, annotation, label processing, feature construction, and training implementations.
- `scripts/`: adapters, GPU entry points, OOF export, fusion, ablation, and difficult-case analysis.

## Important notes

- `build_qwen35b_relation_best_valid_v51.py`  the available best-valid Qwen-35B label QC step used by the Protocol-B pipeline.
- `run_*_gpu.sh` files expect the remote project directory, tensors, labels, and DELTA model assets described in the handoff documents. 
- No datasets, annotation outputs, model checkpoints, embedding caches, or API credentials are included.
