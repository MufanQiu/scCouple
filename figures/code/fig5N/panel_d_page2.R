# Step of the figure replay (figures/README.md).
# Fig. 5: draws panel d.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/common/cw_common.R"))
suppressPackageStartupMessages(library(scattermore))
OUTD <- Sys.getenv("D_OUTD", file.path(Sys.getenv("CW_FIG_ROOT"), "out/fig5N/panels")); NAME <- Sys.getenv("D_NAME", "fig5N_d_page2")
DN <- file.path(Sys.getenv("CW_FIG_ROOT"), "data/fig5N_newchain")
T <- read.csv(file.path(DN, "m5d_top.csv"), stringsAsFactors = FALSE)
BG <- read.csv(file.path(DN, "d_bg.csv"))
T0 <- read.csv(file.path(Sys.getenv("CW_FIG_ROOT"), "data/fig4R/d_top.csv"), stringsAsFactors = FALSE)
BG0 <- read.csv(file.path(Sys.getenv("CW_FIG_ROOT"), "data/fig4R/d_bg.csv"))
E7 <- read.csv(file.path(Sys.getenv("CW_FIG_ROOT"), "data/edR/ed7_a.csv"), stringsAsFactors = FALSE); E7 <- E7[E7$clone == 4141, ]
same <- function(a, b) { a <- a[order(a$x, a$y), c("x", "y", "group")]; b <- b[order(b$x, b$y), c("x", "y", "group")]
  nrow(a) == nrow(b) && all(abs(a$x - b$x) < 1e-6) && all(abs(a$y - b$y) < 1e-6) && all(ifelse(is.na(a$group), "", a$group) == ifelse(is.na(b$group), "", b$group)) }
gate("unchanged sets = page1's inputs: relatives, progenitor, round 0, OT-CFM (d_top.csv); PRESCIENT, PI-SDE (ed7_a clone 4141)",
     c(same(T[T$set == "relatives", ], T0[T0$set == "relatives", ]), same(T[T$set == "progenitor", ], T0[T0$set == "progenitor", ]),
       same(T[T$set == "round 0", ], T0[T0$set == "round 0", ]), same(T[T$set == "OT-CFM", ], T0[T0$set == "OT-CFM", ]),
       same(T[T$set == "PRESCIENT", ], E7[E7$set == "PRESCIENT", ]), same(T[T$set == "PI-SDE", ], E7[E7$set == "PI-SDE", ])), rep(TRUE, 6))
gate("background positions = page1's d_bg.csv", nrow(BG) == nrow(BG0) && all(BG$x == BG0$x) && all(BG$y == BG0$y), TRUE)
gate("changed sets round 1 and deterministic = the new chain's data/fig4R/d_top.csv (fig4R/export_fig4R_v2.py)", c(same(T[T$set == "round 1", ], T0[T0$set == "round 1", ]),
     same(T[T$set == "deterministic landscape", ], T0[T0$set == "deterministic landscape", ])), c(TRUE, TRUE))
SETS <- c("relatives", "round 0", "round 1", "deterministic landscape", "PRESCIENT", "PI-SDE", "OT-CFM")
TITLES <- c("Clonal relatives", "Chreode (round 0)", "Chreode (round 1)", "Deterministic", "PRESCIENT", "PI-SDE", "OT-CFM")
GRP <- c("Neutrophil", "Monocyte", "Undifferentiated", "Other"); GCOL <- c(COL$neu, COL$mo, "#A7A6A8", "#5E5D61")
cnt <- t(sapply(SETS, function(s) table(factor(T$group[T$set == s], levels = GRP))))
gate("relatives 18/5/3/0", unname(cnt["relatives", ]), c(18, 5, 3, 0))
gate("round 1 samples 15/6/35/8", unname(cnt["round 1", ]), c(15, 6, 35, 8))
EX <- jsonlite::fromJSON(file.path(Sys.getenv("CW_REPO"), "values.json"), simplifyVector = FALSE)$examples$fig4e_bipotent_rank1_day6
exv <- function(part, k) { v <- EX[[part]]$classes[[k]]$value; if (is.null(v)) 0 else v }
gate("values.json example: clone 4141, 64 samples per row; round 1 = D1-r1-L3, deterministic = D1-r1-det-L3",
     c(EX$clone, EX$samples_per_row, EX$round1$row, EX$deterministic$row), c("4141", "64", "D1-r1-L3", "D1-r1-det-L3"))
gate("class counts = values.json example (round 1 N/M/U/Baso-Mast-Eos; deterministic; relatives)",
     c(unname(cnt["round 1", ]), unname(cnt["deterministic landscape", ]), unname(cnt["relatives", ])),
     c(exv("round1", "Neutrophil"), exv("round1", "Monocyte"), exv("round1", "Undifferentiated"), exv("round1", "Baso/Mast/Eos"),
       exv("deterministic", "Neutrophil"), exv("deterministic", "Monocyte"), exv("deterministic", "Undifferentiated"), 0,
       exv("relatives", "Neutrophil"), exv("relatives", "Monocyte"), exv("relatives", "Undifferentiated"), 0))
gate("values.json round 1 classes: only these four (Other = Baso/Mast/Eos)", sort(names(EX$round1$classes)), sort(c("Neutrophil", "Monocyte", "Undifferentiated", "Baso/Mast/Eos")))
gate("round 0 samples 15/0/49/0", unname(cnt["round 0", ]), c(15, 0, 49, 0))
gate("deterministic, OT-CFM, PRESCIENT, PI-SDE: all 64 undifferentiated", c(cnt["deterministic landscape", 3], cnt["OT-CFM", 3], cnt["PRESCIENT", 3], cnt["PI-SDE", 3]), c(64, 64, 64, 64))
uniq <- sapply(SETS, function(s) nrow(unique(T[T$set == s, c("x", "y")])))
gate("different cells reached: 26 relatives; 21, 64, 36; PRESCIENT 8, PI-SDE 6; OT-CFM 1", unname(uniq), c(26, 21, 64, 36, 8, 6, 1))
PE <- read.csv(file.path(DN, "fig4A/owner_exports/fig4e-s2xe_fig4e-points.csv"), stringsAsFactors = FALSE)
PE <- PE[PE$example == "bipotent-rank1" & PE$day == 6, ]
gate("unique cells and sample counts = the record's fig4e-points export (round 1 D1-r1, deterministic D1-r1-det, relatives)",
     c(uniq[c("round 1", "deterministic landscape", "relatives")], sum(PE$method == "D1-r1"), sum(PE$method == "D1-r1-det")),
     c(length(unique(PE$row[PE$method == "D1-r1"])), length(unique(PE$row[PE$method == "D1-r1-det"])), length(unique(PE$row[PE$layer == "relative"])), 64, 64))
PROG <- T[T$set == "progenitor", ]

# ---- geometry (mm) ---------------------------------------------------------------------------------------------------------------------
XR <- c(-2000, 3060); YR <- c(-2270, 800)                              # the same frame in every map: all points inside with a margin
gate("every point inside the frame", all(T$x > XR[1] & T$x < XR[2] & T$y > YR[1] & T$y < YR[2]), TRUE)
W <- as.numeric(Sys.getenv("D_W", "85")); MG <- 1.5; X0 <- 0.3; NM <- length(SETS); NC <- 4; NR <- 2   # 4 + 3 grid, key in the eighth cell
MW <- (W - 2 * X0 - (NC - 1) * MG) / NC; MH <- MW * diff(YR) / diff(XR)
TOP <- -as.numeric(Sys.getenv("BAND_T", "3.4")); RG <- as.numeric(Sys.getenv("D_RG", "1.0"))   # map top of row 1 on the row's band top (c's plot top)
RP <- MH + 0.6 + 1.75 * SC + RG + (3.4 - 1.0) * SC / 1.2 + 1.0                # row pitch: map, count line, gap, title line of the next row
YTr <- TOP - (0:(NR - 1)) * RP                                                # map top per grid row
cr <- function(j) c((j - 1) %/% NC + 1, (j - 1) %% NC + 1)                    # grid row and column of map j (reading order)
mx <- function(j, x) X0 + (cr(j)[2] - 1) * (MW + MG) + (x - XR[1]) / diff(XR) * MW
my <- function(j, y) YTr[cr(j)[1]] - MH + (y - YR[1]) / diff(YR) * MH
YN <- YTr - MH - 0.6; Y0 <- YN[NR] - 1.75 * SC - 0.3
inb <- BG$x > XR[1] & BG$x < XR[2] & BG$y > YR[1] & BG$y < YR[2]
BGall <- do.call(rbind, lapply(1:NM, function(j) data.frame(x = mx(j, BG$x[inb]), y = my(j, BG$y[inb]))))
g <- ggplot() + geom_scattermore(data = BGall, aes(x, y), colour = COL$map_bg, pointsize = 2.2,
                                 pixels = c(round(W / 25.4 * 600), round(-Y0 / 25.4 * 600)), interpolate = FALSE)
PST <- 0.25 / (ggplot2::.stroke / 2 * 0.75); PS <- 0.95
set.seed(1)
for (j in 1:NM) {
  d <- T[T$set == SETS[j], ]; d <- d[sample(nrow(d)), ]
  f <- GCOL[match(d$group, GRP)]
  g <- g + annotate("point", x = mx(j, d$x), y = my(j, d$y), shape = 21, size = PS, fill = f, colour = rim62(f), stroke = PST)
  g <- g + annotate("point", x = mx(j, PROG$x), y = my(j, PROG$y), shape = 21, size = 1.9, fill = NA, colour = INK, stroke = 0.5 / (ggplot2::.stroke / 2 * 0.75))
  xc <- X0 + (cr(j)[2] - 1) * (MW + MG) + MW / 2; r <- cr(j)[1]
  g <- g + txt(xc, YTr[r] + 1.0, TITLES[j], size = FT, vjust = 0) +
           txt(xc, YN[r], if (j == 1) sprintf("%d relatives", uniq[j]) else sprintf("%d unique", uniq[j]), size = FT, vjust = 1)
}
# categorical key in the free eighth cell: one column of five items, the block centred on the cell's map area
labs <- c(GRP, "Progenitor"); GK <- 0.6; DW <- 1.4; KP <- 2.2 * SC
wk <- DW + GK + max(tw(labs, FK)); kx <- X0 + (NC - 1) * (MW + MG) + MW / 2 - wk / 2
ky <- YTr[NR] - MH / 2 + (length(labs) - 1) * KP / 2 - (0:(length(labs) - 1)) * KP
for (q in seq_along(labs)) {
  if (q <= 4) g <- g + annotate("point", x = kx + DW / 2, y = ky[q], shape = 21, size = PS * 1.3, fill = GCOL[q], colour = rim62(GCOL[q]), stroke = PST)
  else g <- g + annotate("point", x = kx + DW / 2, y = ky[q], shape = 21, size = 1.9, fill = NA, colour = INK, stroke = 0.5 / (ggplot2::.stroke / 2 * 0.75))
  g <- g + txt(kx + DW + GK, ky[q], labs[q], size = FK, hjust = 0)
}
gate("map titles fit their maps", all(tw(TITLES, FT) <= MW + MG - 0.2), TRUE)
gate("key fits the eighth cell (width; height within the map area)", c(wk <= MW, (length(labs) - 1) * KP + 1.75 * SC <= MH + 0.6 + 1.75 * SC), c(TRUE, TRUE))
write_gates(dirname(OUTD), NAME)
save_panel(g, OUTD, NAME, 0, W, Y0, 0)
cat(sprintf("W %.2f H %.2f map %.2f x %.2f pitch %.2f\n", W, -Y0, MW, MH, RP))
