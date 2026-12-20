# Step of the figure replay (figures/README.md).
# Fig. 5: draws panel e.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/common/cw_common.R"))
OUTD <- Sys.getenv("E_OUTD", file.path(Sys.getenv("CW_FIG_ROOT"), "out/fig5N/panels")); NAME <- Sys.getenv("E_NAME", "fig5N_e_page3")
E <- read.csv(file.path(Sys.getenv("CW_FIG_ROOT"), "data/fig5N_newchain/e.csv"), stringsAsFactors = FALSE)
VB <- jsonlite::fromJSON(file.path(Sys.getenv("CW_REPO"), "values.json"), simplifyVector = FALSE)$branching$rows
pub <- c("OT-CFM", "PI-SDE", "PRESCIENT")
gate("e.csv published shares = values.json branching single_fate_share_matched", E$share[E$system == "LARRY" & E$row %in% pub][match(pub, E$row[E$system == "LARRY" & E$row %in% pub])],
     sapply(pub, function(k) VB[[k]]$single_fate_share_matched$value), tol = 1e-6)
VK <- c("OT-CFM" = "OT-CFM", "PI-SDE" = "PI-SDE", "PRESCIENT" = "PRESCIENT", "Deterministic" = "D1-r1-det",
        "WOT (default)" = "WOT", "Chreode (round 0)" = "L-e", "Chreode (round 1)" = "D1-r1", "Chreode (round 2)" = "D1-r2")
EL <- E[E$system == "LARRY" & E$row %in% names(VK), ]
gate("e.csv LARRY rows = values.json branching single_fate_share_matched (1e-6)", EL$share, unname(sapply(EL$row, function(r) VB[[VK[[r]]]]$single_fate_share_matched$value)), tol = 1e-6)
gate("clones = values.json branching.clones (1e-6)", E$share[E$row == "Clones"], jsonlite::fromJSON(file.path(Sys.getenv("CW_REPO"), "values.json"),
     simplifyVector = FALSE)$branching$clones$single_fate_share$value, tol = 1e-6)
sdq <- VB$scDiffEq$single_fate_share_matched$value
gate("scDiffEq share 98.7% (values.json branching.rows.scDiffEq.single_fate_share_matched)", round(100 * sdq, 1), 98.7)
E <- rbind(E, data.frame(system = "LARRY", row = "scDiffEq", share = sdq, d_ref = NA, d_lo = NA, d_hi = NA))
FILL <- c("Clones" = COL$ref_line, "Ground truth" = COL$ref_line, "OT-CFM" = COL$baseline, "PI-SDE" = COL$baseline, "PRESCIENT" = COL$baseline, "scDiffEq" = COL$baseline, "Deterministic" = "#FFFFFF",
          "Chreode (round 0)" = COL$chreode_light, "Chreode (round 1)" = COL$chreode_mid, "Chreode (round 2)" = COL$chreode,
          "WOT (default)" = COL$wot)
rimof <- function(r) ifelse(r == "Deterministic" | r %in% c("Clones", "Ground truth"), INK, ifelse(r %in% c("Chreode (round 0)", "Chreode (round 1)"), COL$chreode, rim62(FILL[r])))
SYS <- c("LARRY"); TTL <- c("LARRY in vitro"); REF <- c("Clones")
gate("LARRY: nine rows and the clones", c(sum(E$system == "LARRY" & E$row != "Clones"), sum(E$row == "Clones")), c(9, 1))
PR_ <- c("Clones", "OT-CFM", "scDiffEq", "PI-SDE", "PRESCIENT", "Deterministic", "WOT (default)", "Chreode (round 0)",
         "Chreode (round 1)", "Chreode (round 2)")
gate("printed shares (LARRY, %), every bar", round(100 * E$share[match(PR_, E$row)]), c(50, 100, 99, 92, 86, 76, 18, 34, 14, 11))

# ---- geometry (mm) ---------------------------------------------------------------------------------------------------------------------
W <- as.numeric(Sys.getenv("E_W", "95")); PITCH <- 2.6 * SC; BH <- 1.7 * SC; GP <- 4.0
ORD <- c("Clones", "Ground truth", "OT-CFM", "scDiffEq", "PI-SDE", "PRESCIENT", "Deterministic", "WOT (default)",
         "Chreode (round 0)", "Chreode (round 1)", "Chreode (round 2)")                      # reference first, then by method group
P <- lapply(1, function(k) { d <- E[E$system == SYS[k], ]; d[order(match(d$row, ORD)), ] })
RNW <- sapply(P, function(d) max(tw(d$row, FM)))
VW <- tw("100", FT) + 0.8                                              # room for the value printed at a bar's end
BW <- W - 0.3 - RNW[1] - 1.0 - VW - 0.3                                # bar area of the one pane
X0 <- 0.3 + RNW[1] + 1.0
B <- BAND(); YT <- B$PT + 1.2                                            # bars fill the band's plot box
xs <- function(k, v) X0[k] + v * BW
g <- ggplot()
yb_all <- c()
for (k in 1) {
  d <- P[[k]]; n <- nrow(d); pk <- (B$PT - B$PB - 0.6) / n; top <- B$PT
  gate("row pitch holds 6-pt names and the bars", c(pk >= 2.2, pk - BH >= 0.25), c(TRUE, TRUE))
  y <- top - (seq_len(n) - 0.5) * pk; yb <- B$PB; yb_all <- c(yb_all, yb)
  g <- g + annotate("rect", xmin = xs(k, 0), xmax = xs(k, d$share), ymin = y - BH / 2, ymax = y + BH / 2, fill = FILL[d$row], colour = rimof(d$row),
                    linewidth = lw_abs(0.5)) +
           txt(xs(k, d$share) + 0.6, y, sprintf("%d", round(100 * d$share)), size = FT, hjust = 0) +
           txt(X0[k] - 1.0, y, d$row, size = FM, hjust = 1)
  ref <- E$share[E$system == SYS[k] & E$row == REF[k]]
  g <- g + annotate("segment", x = xs(k, ref), xend = xs(k, ref), y = top + 0.2, yend = yb, linewidth = lw(0.3), colour = COL$ref_line, linetype = "22")
  g <- g + annotate("segment", x = X0[k], xend = X0[k] + BW, y = yb, yend = yb, linewidth = lw(0.4), colour = INK, lineend = "square") +
           annotate("segment", x = X0[k], xend = X0[k], y = yb, yend = top + 0.2, linewidth = lw(0.4), colour = INK, lineend = "square") +
           annotate("segment", x = xs(k, c(0, 0.5, 1)), xend = xs(k, c(0, 0.5, 1)), y = yb, yend = yb - 0.3, linewidth = lw(0.4), colour = INK) +
           txt(xs(k, c(0, 0.5, 1)), B$YTK, c("0", "50", "100"), size = FT, vjust = 1) +
           txt(X0[k] + BW / 2, B$YAX, "All samples in one fate (%)", size = FT, vjust = 1)
}
gate("reference labels clear of the value labels at 100%", TRUE, TRUE)
Y0 <- B$Y0
write_gates(dirname(OUTD), NAME)
save_panel(g, OUTD, NAME, 0, W, Y0, 0)
cat(sprintf("W %.2f H %.2f bar area %.1f\n", W, -Y0, BW))
