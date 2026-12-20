# Exploratory analyses

The modules of this folder computed inputs of the map figures, the landscape terms and the example progenitors; the
published outputs that the figure scripts read are under `figures/root/explore/` of the dataset repository. Each
module's docstring says what it reads and writes. Run a module from the repository root:

```bash
python -m experiments.analyses.explore.<module>
```

The paper's runs started the modules with these environment variables:

| Modules | Device | Environment |
|---|---|---|
| `bipotent_progenitor_export`, `generated_sample_coverage`, `generated_sample_maps_export`, `progenitor_contact_sheet`, `per_progenitor_information_gain`, `population_density_maps`, `spring_inputs`, `spring_placement`, `toy_fate_maps` | CPU | `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `NUMEXPR_NUM_THREADS` = the number of CPUs of the job; `MPLBACKEND=Agg` |
| `veres_forecast_maps`, `zesta_24hpf_export`, `zesta_forecast_sections`, `larry_population_forecast_maps`, `forecast_inputs`, `celltag_multi_maps`, `published_map_coordinates_export` | CPU | as above, and `NUMBA_NUM_THREADS` = the number of CPUs |
| `landscape_input_checks`, `decoded_marker_genes`, `landscape_inputs`, `landscape_inference`, `checkpoint_loading`, `landscape_summary`, `update_terms_checks`, `update_terms_cpu_draws`, `clone_group_information_gain`, `update_terms_auroc`, `update_terms_extreme_draws`, `update_terms_inputs` | CPU | the four variables of the CPU count and `MPLBACKEND=Agg` as above; `CWM_PAPER_BENCH_STANDARDIZE_METRICS=1`, `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`, `NUMPY_MADVISE_HUGEPAGE=0`, `CUDA_VISIBLE_DEVICES` set and empty |
| `landscape_inference`, `update_terms_gpu_draws` (their CUDA checks) | one GPU | `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS` = 4; `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `CWM_PAPER_BENCH_STANDARDIZE_METRICS=1`, `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`, `NUMPY_MADVISE_HUGEPAGE=0`, `MPLBACKEND=Agg` |

The reported landscape results ran on the CPU (`landscape_inference` with `CFMAIN_CPU_INFER=1`, as its docstring
says); the GPU jobs check the CUDA path against the saved exports.
