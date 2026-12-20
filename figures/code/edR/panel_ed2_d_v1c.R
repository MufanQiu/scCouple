# Step of the figure replay (figures/README.md).
# Extended Data Fig. 3: draws panel d.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/edR/ed_common.R"))
OUTD <- file.path(Sys.getenv("CW_FIG_ROOT"), "out/edR/panels"); NAME <- Sys.getenv("D_NAME", "ed2_d_v1c")
D <- read.csv(file.path(Sys.getenv("CW_FIG_ROOT"), "data/edR/ed2_d.csv"), stringsAsFactors = FALSE)
KEY_TITLES <- list(c("Ratio to", "training", "cells"), "Rank")          # every key title of the page (one key geometry, as panel a)
ROWS <- data.frame(key = c("pretrained", "scratch", "pisde", "prescient", "wfrmfm", "otmfm", "otcfm", "previous", "next", "midpoint"),
                   name = c("Chreode (pretrained)", "Chreode (from scratch)", "PI-SDE", "PRESCIENT", "WFR-MFM", "OT-MFM", "OT-CFM",
                            "Previous time point", "Next time point", "OT midpoint"), block = c(1, 1, 2, 2, 2, 2, 2, 3, 3, 3), stringsAsFactors = FALSE)
SYS <- list(list("LARRY", "LARRY (day)", c(4, 6)), list("Veres", "Veres (day)", 1:7), list("ZESTA", "ZESTA (hpf)", c(5.25, 10, 12, 18, 24)))
gate("14 folds, 134 values", c(nrow(unique(D[, c("system", "time")])), nrow(D)), c(14, 134))
gate("rank 1 per row (as [D7])", sapply(ROWS$key, function(r) sum(D$row == r & D$rank == 1)), c(1, 6, 0, 1, 1, 2, 0, 1, 1, 1))
W <- 180; TH <- 2.6 * SC; GG <- 1.6 * SC; HL <- 0.25; GB <- 1.5
RN <- 0.3 + max(tw(ROWS$name, FM)); X0 <- RN + 1.2
xk <- W - KEY_W(); TW <- (xk - 1.0 - X0 - 2 * GB) / 14
COLS <- do.call(rbind, lapply(seq_along(SYS), function(b) data.frame(system = SYS[[b]][[1]], time = SYS[[b]][[3]], block = b)))
COLS$x <- X0 + (seq_len(nrow(COLS)) - 1) * TW + (COLS$block - 1) * GB
YH1 <- -0.3; YR <- YH1 - 1.75 * SC - 0.4; YH2 <- YR - 0.5 - 1.75 * SC; YT <- YH2 - 0.5
ROWS$ytop <- YT - (seq_len(nrow(ROWS)) - 1) * TH - (ROWS$block - 1) * GG
TOP3 <- c(COL$fate2[6], COL$fate2[5], tint(COL$fate2[5], 0.5))
fillv <- function(k) if (k <= 3) TOP3[k] else "#FFFFFF"
lum <- function(h) { v <- grDevices::col2rgb(h) / 255; 0.2126 * v[1, ] + 0.7152 * v[2, ] + 0.0722 * v[3, ] }
f3 <- function(v) formatC(v, digits = 3, format = "fg", flag = "#")
g <- ggplot(); nt <- 0
for (j in seq_len(nrow(COLS))) {
  for (i in seq_len(nrow(ROWS))) {
    e <- D[D$system == COLS$system[j] & D$time == COLS$time[j] & D$row == ROWS$key[i], ]
    if (nrow(e) == 1) { f <- fillv(e$rank); lab <- f3(e$value); nt <- nt + 1 } else { f <- "#FFFFFF"; lab <- "–" }
    g <- g + annotate("rect", xmin = COLS$x[j] + HL / 2, xmax = COLS$x[j] + TW - HL / 2, ymin = ROWS$ytop[i] - TH + HL / 2, ymax = ROWS$ytop[i] - HL / 2, fill = f, colour = NA) +
             txt(COLS$x[j] + TW / 2, ROWS$ytop[i] - TH / 2, lab, size = FT, colour = if (lum(f) < 0.45) "#FFFFFF" else INK)
  }
  g <- g + txt(COLS$x[j] + TW / 2, YH2, format(COLS$time[j], drop0trailing = TRUE), size = FT, vjust = 0)
}
gate("134 tiles drawn, 6 blanks", c(nt, nrow(COLS) * nrow(ROWS) - nt), c(134, 6))
gate("printed values fit their tiles", max(tw(f3(D$value), FT)) <= TW - 0.6, TRUE)
V <- jsonlite::fromJSON(file.path(Sys.getenv("CW_REPO"), "values.json"), simplifyVector = FALSE)
RK <- c(pretrained = "PT-SL-s2xe+", scratch = "E-S-s2xe", pisde = "pisde", wfrmfm = "wfrmfm", otmfm = "otmfm", otcfm = "otcfm", previous = "replay_prev", `next` = "replay_next", midpoint = "ot_midpoint")
SB <- c(LARRY = "weinreb", Veres = "veres", ZESTA = "zesta")
recd <- function(r) { f <- V$heldout$folds[[sprintf("%s:%s", SB[[r$system]], format(r$time, drop0trailing = TRUE))]]
  k <- if (r$row == "prescient") grep("^prescient", names(f$methods), value = TRUE) else RK[[r$row]]; stopifnot(length(k) == 1)
  c(f$methods[[k]]$energy$value, f$ranks$energy[[k]]) }
RV <- t(sapply(seq_len(nrow(D)), function(i) recd(D[i, ])))
gate("all 134 printed values = values.json heldout (3 significant digits)", f3(D$value), f3(RV[, 1]))
gate("all 134 tile ranks = values.json heldout ranks.energy", D$rank, RV[, 2])
for (b in seq_along(SYS)) {
  cc <- COLS[COLS$block == b, ]; xa <- min(cc$x); xb <- max(cc$x) + TW
  g <- g + txt((xa + xb) / 2, YH1, SYS[[b]][[2]], size = FT, vjust = 1) +
           annotate("segment", x = xa + 0.3, xend = xb - 0.3, y = YR, yend = YR, linewidth = lw(0.3), colour = RULE)
}
g <- g + txt(RN, ROWS$ytop - TH / 2, ROWS$name, size = FM, hjust = 1)
YB <- min(ROWS$ytop) - TH
xc <- xk + 0.3 + key_half(); g <- g + txt(xc, YT, "Rank", size = FK, hjust = 0.5, vjust = 1)
for (k in 1:3) { yk <- YT - KEY_LP() - KEY_GAP - (k - 1) * TH
  g <- g + annotate("rect", xmin = xc - KEY_BW / 2 - 0.6, xmax = xc + KEY_BW / 2 - 0.6, ymin = yk - TH + HL, ymax = yk - HL, fill = TOP3[k], colour = NA) +
           txt(xc + KEY_BW / 2 - 0.6 + 0.6, yk - TH / 2, as.character(k), size = FK, hjust = 0) }
gate("rank key inside the key column and the tiles' height", xc + KEY_BW / 2 + tw("3", FK) <= W + 1e-6 & YT - KEY_LP() - KEY_GAP - 3 * TH >= YB, TRUE)
gate("coloured tiles: 3 per fold (42)", sum(D$rank <= 3), 42L)
Y0 <- YB - 0.6
write_gates(dirname(OUTD), NAME)
save_panel(g, OUTD, NAME, 0, W, Y0, 0)
cat(sprintf("W %.1f H %.1f names %.1f tile %.2f\n", W, -Y0, RN, TW))
