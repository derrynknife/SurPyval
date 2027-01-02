import SurpyvalProofs.CountTactics

/-!
# The strips of the 200 units, part B

Strips of shapes for `CountOf200.lean`. A program chose the numbers. Nothing of it is believed: `dyadic_interval` and `norm_num` check each number, and Lean's kernel their work. It takes some minutes.
-/

open Real Set

namespace Surpyval

lemma q2_01 : ∀ b ∈ Icc ((137 / 1000) : ℝ) (7 / 50), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-2983 / 1000)) (c := (-45721 / 100000)) (m := (277 / 2000)) (h := (3 / 2000)) (t := (2 / 625)) (s₁ := (39 / 1250)) (s₂ := (157 / 5000))
    (k₁ := (91 / 5)) (k₂ := (183 / 10)) (K := 679) (C := (3437 / 100)) (d := (16409 / 2500)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inr (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q2_02 : ∀ b ∈ Icc ((7 / 50) : ℝ) (721 / 5000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-361 / 125)) (c := (-23527 / 50000)) (m := (1421 / 10000)) (h := (21 / 10000)) (t := (4 / 625)) (s₁ := (629 / 10000)) (s₂ := (127 / 2000))
    (k₁ := 26) (k₂ := (131 / 5)) (K := (6611 / 10)) (C := (5853 / 100)) (d := (3463 / 400)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inr (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q2_03 : ∀ b ∈ Icc ((721 / 5000) : ℝ) (469 / 3125), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-1381 / 500)) (c := (-12219 / 25000)) (m := (7357 / 50000)) (h := (147 / 50000)) (t := (13 / 1000)) (s₁ := (16 / 125)) (s₂ := (131 / 1000))
    (k₁ := (188 / 5)) (k₂ := 38) (K := 645) (C := (1043 / 10)) (d := (5651 / 500)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inr (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q2_04 : ∀ b ∈ Icc ((469 / 3125) : ℝ) (15831 / 100000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-2597 / 1000)) (c := (-51361 / 100000)) (m := (30839 / 200000)) (h := (823 / 200000)) (t := (13 / 500)) (s₁ := (13 / 50)) (s₂ := (271 / 1000))
    (k₁ := (276 / 5)) (k₂ := (557 / 10)) (K := (6387 / 10)) (C := (1917 / 10)) (d := (1812 / 125)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inr (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q2_05 : ∀ b ∈ Icc ((15831 / 100000) : ℝ) (16753 / 100000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-603 / 250)) (c := (-54293 / 100000)) (m := (4073 / 25000)) (h := (461 / 100000)) (t := (33 / 1000)) (s₁ := (169 / 500)) (s₂ := (89 / 250))
    (k₁ := (327 / 5)) (k₂ := (657 / 10)) (K := (2988 / 5)) (C := (1192 / 5)) (d := (8861 / 500)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inr (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q2_06 : ∀ b ∈ Icc ((16753 / 100000) : ℝ) (707 / 4000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-56 / 25)) (c := (-14293 / 25000)) (m := (8607 / 50000)) (h := (461 / 100000)) (t := (33 / 1000)) (s₁ := (87 / 250)) (s₂ := (46 / 125))
    (k₁ := (344 / 5)) (k₂ := (344 / 5)) (K := (5373 / 10)) (C := (1193 / 5)) (d := (2547 / 125)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inr (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q2_07 : ∀ b ∈ Icc ((707 / 4000) : ℝ) (4677 / 25000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-2083 / 1000)) (c := (-59949 / 100000)) (m := (36383 / 200000)) (h := (1033 / 200000)) (t := (21 / 500)) (s₁ := (57 / 125)) (s₂ := (489 / 1000))
    (k₁ := (809 / 10)) (k₂ := (403 / 5)) (K := (5203 / 10)) (C := 299) (d := (1123 / 50)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inr (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q2_08 : ∀ b ∈ Icc ((4677 / 25000) : ℝ) (19741 / 100000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-389 / 200)) (c := (-1954 / 3125)) (m := (38449 / 200000)) (h := (1033 / 200000)) (t := (21 / 500)) (s₁ := (237 / 500)) (s₂ := (51 / 100))
    (k₁ := (421 / 5)) (k₂ := (167 / 2)) (K := (945 / 2)) (C := (1493 / 5)) (d := (23959 / 1000)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inr (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q2_09 : ∀ b ∈ Icc ((19741 / 100000) : ℝ) (10449 / 50000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-1831 / 1000)) (c := (-64779 / 100000)) (m := (40639 / 200000)) (h := (1157 / 200000)) (t := (51 / 1000)) (s₁ := (299 / 500)) (s₂ := (327 / 500))
    (k₁ := (487 / 5)) (k₂ := 96) (K := (2356 / 5)) (C := (1788 / 5)) (d := (3109 / 125)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inr (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q2_10 : ∀ b ∈ Icc ((10449 / 50000) : ℝ) (4411 / 20000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-1743 / 1000)) (c := (-13323 / 20000)) (m := (42953 / 200000)) (h := (1157 / 200000)) (t := (1 / 20)) (s₁ := (617 / 1000)) (s₂ := (27 / 40))
    (k₁ := (991 / 10)) (k₂ := (487 / 5)) (K := (2132 / 5)) (C := (3471 / 10)) (d := (25189 / 1000)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inr (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q2_11 : ∀ b ∈ Icc ((4411 / 20000) : ℝ) (5773 / 25000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-1691 / 1000)) (c := (-33879 / 50000)) (m := (45147 / 200000)) (h := (1037 / 200000)) (t := (19 / 500)) (s₁ := (249 / 500)) (s₂ := (267 / 500))
    (k₁ := (443 / 5)) (k₂ := (871 / 10)) (K := (845 / 2)) (C := (2681 / 10)) (d := (2497 / 100)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inr (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q2_12 : ∀ b ∈ Icc ((5773 / 25000) : ℝ) (24129 / 100000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-1667 / 1000)) (c := (-6831 / 10000)) (m := (47221 / 200000)) (h := (1037 / 200000)) (t := (9 / 250)) (s₁ := (497 / 1000)) (s₂ := (133 / 250))
    (k₁ := (439 / 5)) (k₂ := (431 / 5)) (K := (4519 / 10)) (C := (1263 / 5)) (d := (3046 / 125)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inr (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q2_13 : ∀ b ∈ Icc ((24129 / 100000) : ℝ) (25291 / 100000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-833 / 500)) (c := (-17083 / 25000)) (m := (2471 / 10000)) (h := (581 / 100000)) (t := (21 / 500)) (s₁ := (609 / 1000)) (s₂ := (33 / 50))
    (k₁ := (969 / 10)) (k₂ := (473 / 5)) (K := (5161 / 10)) (C := (1421 / 5)) (d := (23377 / 1000)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inr (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q2_14 : ∀ b ∈ Icc ((25291 / 100000) : ℝ) (26453 / 100000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-1689 / 1000)) (c := (-16937 / 25000)) (m := (1617 / 6250)) (h := (581 / 100000)) (t := (19 / 500)) (s₁ := (587 / 1000)) (s₂ := (631 / 1000))
    (k₁ := (937 / 10)) (k₂ := (913 / 10)) (K := (2619 / 5)) (C := (1277 / 5)) (d := (5501 / 250)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inr (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q2_15 : ∀ b ∈ Icc ((26453 / 100000) : ℝ) (5551 / 20000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-1737 / 1000)) (c := (-33237 / 50000)) (m := (847 / 3125)) (h := (651 / 100000)) (t := (21 / 500)) (s₁ := (689 / 1000)) (s₂ := (747 / 1000))
    (k₁ := 101) (k₂ := (195 / 2)) (K := (5657 / 10)) (C := (1358 / 5)) (d := (2532 / 125)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inr (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q2_16 : ∀ b ∈ Icc ((5551 / 20000) : ℝ) (29057 / 100000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-226 / 125)) (c := (-64501 / 100000)) (m := (14203 / 50000)) (h := (651 / 100000)) (t := (37 / 1000)) (s₁ := (163 / 250)) (s₂ := (701 / 1000))
    (k₁ := (473 / 5)) (k₂ := (183 / 2)) (K := (1099 / 2)) (C := 236) (d := (18161 / 1000)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inr (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q2_17 : ∀ b ∈ Icc ((29057 / 100000) : ℝ) (6103 / 20000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-1901 / 1000)) (c := (-30897 / 50000)) (m := (14893 / 50000)) (h := (729 / 100000)) (t := (1 / 25)) (s₁ := (189 / 250)) (s₂ := (817 / 1000))
    (k₁ := (989 / 10)) (k₂ := 95) (K := 566) (C := (1212 / 5)) (d := (7873 / 500)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inr (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q2_18 : ∀ b ∈ Icc ((6103 / 20000) : ℝ) (31973 / 100000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-1007 / 500)) (c := (-11669 / 20000)) (m := (7811 / 25000)) (h := (729 / 100000)) (t := (17 / 500)) (s₁ := (87 / 125)) (s₂ := (743 / 1000))
    (k₁ := (903 / 10)) (k₂ := (867 / 10)) (K := (1057 / 2)) (C := (2033 / 10)) (d := (13063 / 1000)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inr (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q2_19 : ∀ b ∈ Icc ((31973 / 100000) : ℝ) (33279 / 100000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-213 / 100)) (c := (-683 / 1250)) (m := (16313 / 50000)) (h := (653 / 100000)) (t := (3 / 125)) (s₁ := (531 / 1000)) (s₂ := (139 / 250))
    (k₁ := (366 / 5)) (k₂ := (353 / 5)) (K := 458) (C := (1473 / 10)) (d := (5233 / 500)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inr (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q2_20 : ∀ b ∈ Icc ((33279 / 100000) : ℝ) (6917 / 20000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-2243 / 1000)) (c := (-50879 / 100000)) (m := (8483 / 25000)) (h := (653 / 100000)) (t := (1 / 50)) (s₁ := (473 / 1000)) (s₂ := (491 / 1000))
    (k₁ := (333 / 5)) (k₂ := (643 / 10)) (K := (2122 / 5)) (C := (1241 / 10)) (d := (80181 / 10000)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inr (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q2_21 : ∀ b ∈ Icc ((6917 / 20000) : ℝ) (9 / 25), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-2361 / 1000)) (c := (-9359 / 20000)) (m := (14117 / 40000)) (h := (283 / 40000)) (t := (1 / 50)) (s₁ := (503 / 1000)) (s₂ := (261 / 500))
    (k₁ := (328 / 5)) (k₂ := (631 / 10)) (K := (2036 / 5)) (C := (1193 / 10)) (d := (3448 / 625)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inr (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q2_22 : ∀ b ∈ Icc ((9 / 25) : ℝ) (73 / 200), ∀ T, Flat b T → NoTop b T := by
  have h := no_top (p := (-611 / 250)) (c := (-43827 / 100000)) (m := (29 / 80)) (h := (1 / 400)) (t := (11 / 5000)) (s₁ := (147 / 2500)) (s₂ := (147 / 2500))
    (k₁ := (104 / 5)) (k₂ := (103 / 5)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (by on_band)
  norm_num at h ⊢
  exact h

lemma q2_23 : ∀ b ∈ Icc ((73 / 200) : ℝ) (93 / 250), ∀ T, Flat b T → NoTop b T := by
  have h := no_top (p := (-312 / 125)) (c := (-20963 / 50000)) (m := (737 / 2000)) (h := (7 / 2000)) (t := (41 / 10000)) (s₁ := (14 / 125)) (s₂ := (14 / 125))
    (k₁ := 28) (k₂ := (138 / 5)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (by on_band)
  norm_num at h ⊢
  exact h

lemma q2_24 : ∀ b ∈ Icc ((93 / 250) : ℝ) (1187 / 3125), ∀ T, Flat b T → NoTop b T := by
  have h := no_top (p := (-1279 / 500)) (c := (-19809 / 50000)) (m := (4699 / 12500)) (h := (49 / 12500)) (t := (47 / 10000)) (s₁ := (33 / 250)) (s₂ := (133 / 1000))
    (k₁ := (297 / 10)) (k₂ := (146 / 5)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (by on_band)
  norm_num at h ⊢
  exact h

lemma q2_25 : ∀ b ∈ Icc ((1187 / 3125) : ℝ) (2423 / 6250), ∀ T, Flat b T → NoTop b T := by
  have h := no_top (p := (-2623 / 1000)) (c := (-743 / 2000)) (m := (4797 / 12500)) (h := (49 / 12500)) (t := (43 / 10000)) (s₁ := (1 / 8)) (s₂ := (1 / 8))
    (k₁ := 28) (k₂ := (55 / 2)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (by on_band)
  norm_num at h ⊢
  exact h

lemma q2_26 : ∀ b ∈ Icc ((2423 / 6250) : ℝ) (19823 / 50000), ∀ T, Flat b T → NoTop b T := by
  have h := no_top (p := (-269 / 100)) (c := (-34551 / 100000)) (m := (39207 / 100000)) (h := (439 / 100000)) (t := (49 / 10000)) (s₁ := (73 / 500)) (s₂ := (37 / 250))
    (k₁ := (148 / 5)) (k₂ := 29) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (by on_band)
  norm_num at h ⊢
  exact h

lemma q2_27 : ∀ b ∈ Icc ((19823 / 50000) : ℝ) (10131 / 25000), ∀ T, Flat b T → NoTop b T := by
  have h := no_top (p := (-2759 / 1000)) (c := (-6363 / 20000)) (m := (8017 / 20000)) (h := (439 / 100000)) (t := (11 / 2500)) (s₁ := (17 / 125)) (s₂ := (137 / 1000))
    (k₁ := (277 / 10)) (k₂ := (271 / 10)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (by on_band)
  norm_num at h ⊢
  exact h

lemma q2_28 : ∀ b ∈ Icc ((10131 / 25000) : ℝ) (41 / 100), ∀ T, Flat b T → NoTop b T := by
  have h := no_top (p := (-2811 / 1000)) (c := (-29713 / 100000)) (m := (20381 / 50000)) (h := (119 / 50000)) (t := (3 / 2500)) (s₁ := (19 / 500)) (s₂ := (383 / 10000))
    (k₁ := (141 / 10)) (k₂ := (139 / 10)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (by on_band)
  norm_num at h ⊢
  exact h

lemma q2_29 : ∀ b ∈ Icc ((41 / 100) : ℝ) (413 / 1000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-71 / 25)) (c := (-1141 / 4000)) (m := (823 / 2000)) (h := (3 / 2000)) (t := (23 / 50000)) (s₁ := (73 / 5000)) (s₂ := (149 / 10000))
    (k₁ := (857 / 100)) (k₂ := (849 / 100)) (K := (819 / 5)) (C := (4751 / 500)) (d := (9847 / 2500)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q2_30 : ∀ b ∈ Icc ((413 / 1000) : ℝ) (1043 / 2500), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-1433 / 500)) (c := (-27451 / 100000)) (m := (4151 / 10000)) (h := (21 / 10000)) (t := (43 / 50000)) (s₁ := (281 / 10000)) (s₂ := (7 / 250))
    (k₁ := (59 / 5)) (k₂ := (117 / 10)) (K := (848 / 5)) (C := (1343 / 100)) (d := (22141 / 5000)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q2_31 : ∀ b ∈ Icc ((1043 / 2500) : ℝ) (10577 / 25000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-1451 / 500)) (c := (-25947 / 100000)) (m := (21007 / 50000)) (h := (147 / 50000)) (t := (1 / 625)) (s₁ := (33 / 625)) (s₂ := (533 / 10000))
    (k₁ := (159 / 10)) (k₂ := (157 / 10)) (K := (1767 / 10)) (C := 19) (d := (50931 / 10000)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q2_32 : ∀ b ∈ Icc ((10577 / 25000) : ℝ) (43131 / 100000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-369 / 125)) (c := (-23829 / 100000)) (m := (85439 / 200000)) (h := (823 / 200000)) (t := (3 / 1000)) (s₁ := (101 / 1000)) (s₂ := (51 / 500))
    (k₁ := (213 / 10)) (k₂ := (209 / 10)) (K := (369 / 2)) (C := (674 / 25)) (d := (748 / 125)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q2_33 : ∀ b ∈ Icc ((43131 / 100000) : ℝ) (44283 / 100000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-1509 / 500)) (c := (-10489 / 50000)) (m := (43707 / 100000)) (h := (18 / 3125)) (t := (13 / 2500)) (s₁ := (9 / 50)) (s₂ := (91 / 500))
    (k₁ := (281 / 10)) (k₂ := (273 / 10)) (K := (1921 / 10)) (C := (3743 / 100)) (d := (35759 / 5000)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q2_34 : ∀ b ∈ Icc ((44283 / 100000) : ℝ) (5737 / 12500), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-1553 / 500)) (c := (-1067 / 6250)) (m := (90179 / 200000)) (h := (1613 / 200000)) (t := (9 / 1000)) (s₁ := (81 / 250)) (s₂ := (41 / 125))
    (k₁ := (181 / 5)) (k₂ := (347 / 10)) (K := (1973 / 10)) (C := (5147 / 100)) (d := (86307 / 10000)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q2_35 : ∀ b ∈ Icc ((5737 / 12500) : ℝ) (24077 / 50000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-3219 / 1000)) (c := (-11869 / 100000)) (m := (1881 / 4000)) (h := (1129 / 100000)) (t := (3 / 200)) (s₁ := (563 / 1000)) (s₂ := (23 / 40))
    (k₁ := (453 / 10)) (k₂ := (85 / 2)) (K := (1967 / 10)) (C := (6887 / 100)) (d := (2599 / 250)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q2_36 : ∀ b ∈ Icc ((24077 / 50000) : ℝ) (10263 / 20000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-3357 / 1000)) (c := (-5199 / 100000)) (m := (99469 / 200000)) (h := (3161 / 200000)) (t := (3 / 125)) (s₁ := (947 / 1000)) (s₂ := (39 / 40))
    (k₁ := (547 / 10)) (k₂ := (248 / 5)) (K := (373 / 2)) (C := (355 / 4)) (d := (1229 / 100)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q2_37 : ∀ b ∈ Icc ((10263 / 20000) : ℝ) (2787 / 5000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-879 / 250)) (c := (1499 / 50000)) (m := (21411 / 40000)) (h := (177 / 8000)) (t := (9 / 250)) (s₁ := (149 / 100)) (s₂ := (31 / 20))
    (k₁ := (317 / 5)) (k₂ := (276 / 5)) (K := 164) (C := (1091 / 10)) (d := (13897 / 1000)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q2_38 : ∀ b ∈ Icc ((2787 / 5000) : ℝ) (12387 / 20000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-3677 / 1000)) (c := (6007 / 50000)) (m := (4707 / 8000)) (h := (1239 / 40000)) (t := (53 / 1000)) (s₁ := (57 / 25)) (s₂ := (237 / 100))
    (k₁ := (351 / 5)) (k₂ := (302 / 5)) (K := (263 / 2)) (C := (649 / 5)) (d := (1802 / 125)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q2_39 : ∀ b ∈ Icc ((12387 / 20000) : ℝ) (68873 / 100000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-3797 / 1000)) (c := (777 / 4000)) (m := (16351 / 25000)) (h := (3469 / 100000)) (t := (51 / 1000)) (s₁ := (111 / 50)) (s₂ := (113 / 50))
    (k₁ := (117 / 2)) (k₂ := 54) (K := (1353 / 10)) (C := (537 / 5)) (d := (13003 / 1000)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q2_40 : ∀ b ∈ Icc ((68873 / 100000) : ℝ) (75811 / 100000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-3849 / 1000)) (c := (22967 / 100000)) (m := (36171 / 50000)) (h := (3469 / 100000)) (t := (43 / 1000)) (s₁ := (9 / 5)) (s₂ := (9 / 5))
    (k₁ := (228 / 5)) (k₂ := (224 / 5)) (K := (1297 / 10)) (C := (8001 / 100)) (d := (2001 / 200)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q2_41 : ∀ b ∈ Icc ((75811 / 100000) : ℝ) (82027 / 100000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-769 / 200)) (c := (22639 / 100000)) (m := (78919 / 100000)) (h := (777 / 25000)) (t := (31 / 1000)) (s₁ := (6 / 5)) (s₂ := (119 / 100))
    (k₁ := (176 / 5)) (k₂ := (69 / 2)) (K := (1151 / 10)) (C := (1109 / 20)) (d := (32427 / 5000)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q2_42 : ∀ b ∈ Icc ((82027 / 100000) : ℝ) (87 / 100), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-3811 / 1000)) (c := (2481 / 12500)) (m := (169027 / 200000)) (h := (4973 / 200000)) (t := (1 / 50)) (s₁ := (707 / 1000)) (s₂ := (351 / 500))
    (k₁ := (251 / 10)) (k₂ := (49 / 2)) (K := (9717 / 100)) (C := (918 / 25)) (d := (6683 / 2000)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q2_43 : ∀ b ∈ Icc ((87 / 100) : ℝ) (22 / 25), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-473 / 125)) (c := (17523 / 100000)) (m := (7 / 8)) (h := (1 / 200)) (t := (77 / 100000)) (s₁ := (16 / 625)) (s₂ := (16 / 625))
    (k₁ := (451 / 100)) (k₂ := (449 / 100)) (K := (6277 / 100)) (C := (4917 / 1000)) (d := (671 / 400)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

/-- No peak on these. -/
lemma quiet2 : ∀ b ∈ Icc ((137 / 1000) : ℝ) (22 / 25), ∀ T, Flat b T → NoTop b T := by
  intro b hb T hF
  rcases le_or_gt b (7 / 50) with h0 | h0
  · exact absurd hF (q2_01 b ⟨hb.1, h0⟩ T)
  rcases le_or_gt b (721 / 5000) with h1 | h1
  · exact absurd hF (q2_02 b ⟨h0.le, h1⟩ T)
  rcases le_or_gt b (469 / 3125) with h2 | h2
  · exact absurd hF (q2_03 b ⟨h1.le, h2⟩ T)
  rcases le_or_gt b (15831 / 100000) with h3 | h3
  · exact absurd hF (q2_04 b ⟨h2.le, h3⟩ T)
  rcases le_or_gt b (16753 / 100000) with h4 | h4
  · exact absurd hF (q2_05 b ⟨h3.le, h4⟩ T)
  rcases le_or_gt b (707 / 4000) with h5 | h5
  · exact absurd hF (q2_06 b ⟨h4.le, h5⟩ T)
  rcases le_or_gt b (4677 / 25000) with h6 | h6
  · exact absurd hF (q2_07 b ⟨h5.le, h6⟩ T)
  rcases le_or_gt b (19741 / 100000) with h7 | h7
  · exact absurd hF (q2_08 b ⟨h6.le, h7⟩ T)
  rcases le_or_gt b (10449 / 50000) with h8 | h8
  · exact absurd hF (q2_09 b ⟨h7.le, h8⟩ T)
  rcases le_or_gt b (4411 / 20000) with h9 | h9
  · exact absurd hF (q2_10 b ⟨h8.le, h9⟩ T)
  rcases le_or_gt b (5773 / 25000) with h10 | h10
  · exact absurd hF (q2_11 b ⟨h9.le, h10⟩ T)
  rcases le_or_gt b (24129 / 100000) with h11 | h11
  · exact absurd hF (q2_12 b ⟨h10.le, h11⟩ T)
  rcases le_or_gt b (25291 / 100000) with h12 | h12
  · exact absurd hF (q2_13 b ⟨h11.le, h12⟩ T)
  rcases le_or_gt b (26453 / 100000) with h13 | h13
  · exact absurd hF (q2_14 b ⟨h12.le, h13⟩ T)
  rcases le_or_gt b (5551 / 20000) with h14 | h14
  · exact absurd hF (q2_15 b ⟨h13.le, h14⟩ T)
  rcases le_or_gt b (29057 / 100000) with h15 | h15
  · exact absurd hF (q2_16 b ⟨h14.le, h15⟩ T)
  rcases le_or_gt b (6103 / 20000) with h16 | h16
  · exact absurd hF (q2_17 b ⟨h15.le, h16⟩ T)
  rcases le_or_gt b (31973 / 100000) with h17 | h17
  · exact absurd hF (q2_18 b ⟨h16.le, h17⟩ T)
  rcases le_or_gt b (33279 / 100000) with h18 | h18
  · exact absurd hF (q2_19 b ⟨h17.le, h18⟩ T)
  rcases le_or_gt b (6917 / 20000) with h19 | h19
  · exact absurd hF (q2_20 b ⟨h18.le, h19⟩ T)
  rcases le_or_gt b (9 / 25) with h20 | h20
  · exact absurd hF (q2_21 b ⟨h19.le, h20⟩ T)
  rcases le_or_gt b (73 / 200) with h21 | h21
  · exact q2_22 b ⟨h20.le, h21⟩ T hF
  rcases le_or_gt b (93 / 250) with h22 | h22
  · exact q2_23 b ⟨h21.le, h22⟩ T hF
  rcases le_or_gt b (1187 / 3125) with h23 | h23
  · exact q2_24 b ⟨h22.le, h23⟩ T hF
  rcases le_or_gt b (2423 / 6250) with h24 | h24
  · exact q2_25 b ⟨h23.le, h24⟩ T hF
  rcases le_or_gt b (19823 / 50000) with h25 | h25
  · exact q2_26 b ⟨h24.le, h25⟩ T hF
  rcases le_or_gt b (10131 / 25000) with h26 | h26
  · exact q2_27 b ⟨h25.le, h26⟩ T hF
  rcases le_or_gt b (41 / 100) with h27 | h27
  · exact q2_28 b ⟨h26.le, h27⟩ T hF
  rcases le_or_gt b (413 / 1000) with h28 | h28
  · exact absurd hF (q2_29 b ⟨h27.le, h28⟩ T)
  rcases le_or_gt b (1043 / 2500) with h29 | h29
  · exact absurd hF (q2_30 b ⟨h28.le, h29⟩ T)
  rcases le_or_gt b (10577 / 25000) with h30 | h30
  · exact absurd hF (q2_31 b ⟨h29.le, h30⟩ T)
  rcases le_or_gt b (43131 / 100000) with h31 | h31
  · exact absurd hF (q2_32 b ⟨h30.le, h31⟩ T)
  rcases le_or_gt b (44283 / 100000) with h32 | h32
  · exact absurd hF (q2_33 b ⟨h31.le, h32⟩ T)
  rcases le_or_gt b (5737 / 12500) with h33 | h33
  · exact absurd hF (q2_34 b ⟨h32.le, h33⟩ T)
  rcases le_or_gt b (24077 / 50000) with h34 | h34
  · exact absurd hF (q2_35 b ⟨h33.le, h34⟩ T)
  rcases le_or_gt b (10263 / 20000) with h35 | h35
  · exact absurd hF (q2_36 b ⟨h34.le, h35⟩ T)
  rcases le_or_gt b (2787 / 5000) with h36 | h36
  · exact absurd hF (q2_37 b ⟨h35.le, h36⟩ T)
  rcases le_or_gt b (12387 / 20000) with h37 | h37
  · exact absurd hF (q2_38 b ⟨h36.le, h37⟩ T)
  rcases le_or_gt b (68873 / 100000) with h38 | h38
  · exact absurd hF (q2_39 b ⟨h37.le, h38⟩ T)
  rcases le_or_gt b (75811 / 100000) with h39 | h39
  · exact absurd hF (q2_40 b ⟨h38.le, h39⟩ T)
  rcases le_or_gt b (82027 / 100000) with h40 | h40
  · exact absurd hF (q2_41 b ⟨h39.le, h40⟩ T)
  rcases le_or_gt b (87 / 100) with h41 | h41
  · exact absurd hF (q2_42 b ⟨h40.le, h41⟩ T)
  exact absurd hF (q2_43 b ⟨h41.le, hb.2⟩ T)

end Surpyval
