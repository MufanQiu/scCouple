# Step of the figure replay (figures/README.md).
# Extended Data Fig. 2: draws panel d.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/edR/ed3m_common_v2.R"))
density_panel("larry", c(4, 6), c(-4.9, -1.5), log10(c(1e-4, 1e-3, 1e-2)), c("0.0001", "0.001", "0.01"), Sys.getenv("D_NAME", "ed3_d_v2"))
