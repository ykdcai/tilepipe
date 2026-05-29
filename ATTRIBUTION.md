# Attribution

TilePipe is built on third-party open-source code. This file records what is
ours, what is vendored, and where the vendored code came from.

## TilePipe (our contribution)

Everything in `tilepipe/` is our own work, together with our modifications to
five vendored QuACK files (`quack/gemm.py`, `quack/gemm_sm100.py`,
`quack/gemm_tvm_ffi_utils.py`, `quack/cute_dsl_utils.py`, `quack/varlen_utils.py`).

Our contribution is exactly the set of commits after the vendoring baseline:

    git log --oneline <vendor-commit>..HEAD

Every commit in that range is authored by us. The complete diff of our work
against the vendored upstream is:

    git diff <vendor-commit> HEAD

## QuACK — vendored GEMM kernels

- **Upstream:** https://github.com/Dao-AILab/quack
- **Commit:**   `e8066f43e481a7987fd8298d7af4e1b4926a5a0c`
- **Version:**  0.5.0 (2026-05-29)
- **License:**  Apache-2.0
- **Authors:**  Tri Dao and QuACK contributors

The `quack/` directory is vendored from the upstream commit above. It provides
the CuTe-DSL GEMM kernels (SM80/SM90/SM100/SM120 backends) that TilePipe
extends with communication-overlapped epilogues; TilePipe itself targets SM90
and SM100.

Vendoring is squashed into a single commit, `Vendor GEMM kernel from quack`,
whose tree is byte-identical to upstream `e8066f4` except for the removal of 18
modules unrelated to the GEMM path. No upstream file was modified in that
commit, so the vendoring can be verified mechanically — a diff against upstream
contains deletions and nothing else:

    quack/_compile_worker.py       quack/rotary.py
    quack/broadcast_utils.py       quack/softmax_jax.py
    quack/complex.py               quack/sort/bitonic_sort.py
    quack/hadamard.py              quack/sort/generate_sorting_networks.py
    quack/jax_utils.py             quack/sort/sorting_networks.py
    quack/linear.py                quack/sort/utils.py
    quack/linear_cross_entropy.py  quack/tensor_spec.py
    quack/mlp.py                   quack/tensormap_manager.py
    quack/testing/fake_compat.py   quack/topk.py

QuACK's 718 upstream commits are squashed into that single baseline commit and
remain available in full at the upstream URL.

## NVIDIA CUTLASS — distributed examples

`examples/distributed/` contains verbatim copies of the official CuTe-DSL
distributed examples from NVIDIA CUTLASS, used as reference baselines for our
communication kernels. They were added by the commit
`[Copy] Nvidia CuteDSL official distributed examples` and are not our work.

- **Upstream:** https://github.com/NVIDIA/cutlass
- **License:**  BSD-3-Clause
- **Authors:**  NVIDIA Corporation

Our own files under that directory (`moe_comm.py`, `tilepipe*.py`) were later
moved to `tilepipe/`.

## License

This repository is licensed under Apache-2.0 (see `LICENSE`), inherited from
QuACK. NVIDIA CUTLASS material under `examples/distributed/` remains under
BSD-3-Clause.
