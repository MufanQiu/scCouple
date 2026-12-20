# Step of the figure replay (figures/README.md).
# Extended Data Fig. 3: draws panel c.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/edR/ed_common.R"))
OUTD <- file.path(Sys.getenv("CW_FIG_ROOT"), "out/edN/panels"); NAME <- Sys.getenv("C_NAME", "ed2_c_v1f")
C <- read.csv(file.path(Sys.getenv("CW_FIG_ROOT"), "data/edR/ed2_c.csv"), stringsAsFactors = FALSE)
SYS <- c("LARRY", "Veres", "ZESTA")
ROWS <- data.frame(key = c("pretrained", "scratch", "pisde", "prescient", "wfrmfm", "otmfm", "otcfm"),
                   name = c("Chreode (pretrained)", "Chreode (from scratch)", "PI-SDE", "PRESCIENT", "WFR-MFM", "OT-MFM", "OT-CFM"),
                   block = c(1, 1, 2, 2, 2, 2, 2), shape = c(21, 21, 21, 21, 21, 21, 21),
                   fill = c("#FFFFFF", COL$chreode, rep(COL$baseline, 5)), stringsAsFactors = FALSE)
ROWS$rim <- ifelse(ROWS$key == "pretrained", COL$chreode, rim62(ROWS$fill))
gate("21 differences in the export", nrow(C), 21L)
gate("21 differences drawn", nrow(C), 21L)
W <- as.numeric(Sys.getenv("C_W", "NA")); stopifnot(is.finite(W)); TH <- 2.6 * SC; GG <- 1.4 * SC; GC <- 4.0
LIM <- list(LARRY = c(-0.46, 0.04), Veres = c(-0.75, 0.06), ZESTA = c(-4.8, 0.4))
TK <- list(LARRY = c(-0.4, -0.2, 0), Veres = c(-0.6, -0.4, -0.2, 0), ZESTA = c(-4, -2, 0))
ROWS <- ROWS[ROWS$block == 2, ]; ROWS$block <- 1   # v1f: the five published-model rows
RN <- 0.3 + max(tw(ROWS$name, FM)); X0 <- RN + 1.6   # row-name column over the names of the rows drawn
gate("five rows: Chreode (small) minus each published model", nrow(ROWS), 5L)
CWD <- (W - 0.6 - X0 - 2 * GC) / 3
XC0 <- X0 + (0:2) * (CWD + GC); names(XC0) <- SYS
xs <- function(s, v) XC0[[s]] + (v - LIM[[s]][1]) / diff(LIM[[s]]) * CWD
PT <- -3.4; YTI <- PT + 1.0; PADT <- 1.6 * SC
ROWS$y <- PT - PADT - (seq_len(nrow(ROWS)) - 1) * TH - (ROWS$block - 1) * GG
PB <- min(ROWS$y) - 1.4 * SC; YTK <- PB - 0.65; YAX <- YTK - 1.75 * SC - 0.5; Y0 <- YAX - 1.75 * SC - 0.3
gate("every interval inside its column's axis", all(mapply(function(s, a, b) a > LIM[[s]][1] & b < LIM[[s]][2], C$system, C$lo, C$hi)), TRUE)
PS <- 1.35 * SC
gate("tick labels in every column at least 1 mm apart", all(sapply(SYS, function(s) { tk <- TK[[s]]; l <- tl1(tk, if (all(tk == round(tk))) 0 else 1)
  w <- tw(l, FT); x <- xs(s, tk); all(diff(x) - (w[-1] + w[-length(w)]) / 2 >= 1.0) })), TRUE)
gate("axis title inside the canvas", abs(XC0[["Veres"]] + CWD / 2 - W / 2) + tw(paste0("Chreode (small) ", MINUS, " method, energy distance"), FT) / 2 <= W / 2 - 0.3, TRUE)
g <- ggplot()
for (s in SYS) {
  g <- g + annotate("segment", x = xs(s, 0), xend = xs(s, 0), y = PB, yend = PT, linewidth = lw(0.4), colour = COL$baseline)
  for (i in seq_len(nrow(ROWS))) {
    r <- C[C$system == s & C$row == ROWS$key[i], ]
    g <- g + annotate("segment", x = xs(s, r$lo), xend = xs(s, r$hi), y = ROWS$y[i], yend = ROWS$y[i], linewidth = lw(0.45), colour = INK) +
             annotate("point", x = xs(s, r$value), y = ROWS$y[i], shape = ROWS$shape[i], size = PS * ifelse(ROWS$shape[i] == 21, 1, 0.9),
                      fill = ROWS$fill[i], colour = ROWS$rim[i], stroke = PST)
  }
  tk <- TK[[s]]
  g <- g + annotate("segment", x = XC0[[s]], xend = XC0[[s]] + CWD, y = PB, yend = PB, linewidth = lw(0.4), colour = INK, lineend = "square") +
           annotate("segment", x = XC0[[s]], xend = XC0[[s]], y = PB, yend = PT, linewidth = lw(0.4), colour = INK, lineend = "square") +
           annotate("segment", x = xs(s, tk), xend = xs(s, tk), y = PB, yend = PB - 0.3, linewidth = lw(0.4), colour = INK) +
           txt(xs(s, tk), YTK, tl1(tk, if (all(tk == round(tk))) 0 else 1), size = FT, vjust = 1) +
           txt(XC0[[s]] + CWD / 2, YTI, s, size = FT, vjust = 0)
}
g <- g + txt(RN, ROWS$y, ROWS$name, size = FM, hjust = 1) +
         txt(XC0[["Veres"]] + CWD / 2, YAX, paste0("Chreode (small) ", MINUS, " method, energy distance"), size = FT, vjust = 1)
gate("printed recorded readings (small − best baseline): −0.044, −0.372, −0.613",
     sprintf("%.3f", c(C$value[C$system == "LARRY" & C$row == "pisde"], C$value[C$system == "Veres" & C$row == "prescient"], C$value[C$system == "ZESTA" & C$row == "prescient"])),
     c("-0.044", "-0.372", "-0.613"))
write_gates(dirname(OUTD), NAME)
save_panel(g, OUTD, NAME, 0, W, Y0, 0)
cat(sprintf("W %.2f H %.3f column %.2f band %.3f\n", W, -Y0, CWD, PT - PB))
