# Step of the figure replay (figures/README.md).
# Extended Data Fig. 2: draws panel c.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/edR/ed3m_common_v2.R"))
density_panel("veres", c(1, 4, 7), c(-3.8, -1.0), log10(c(0.001, 0.01, 0.1)), c("0.001", "0.01", "0.1"), Sys.getenv("C_NAME", "ed3_c_v2"))
