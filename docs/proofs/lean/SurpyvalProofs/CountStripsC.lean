import SurpyvalProofs.CountTactics

/-!
# The strips of the 200 units, part C

Strips of shapes for `CountOf200.lean`. A program chose the numbers. Nothing of it is believed: `dyadic_interval` and `norm_num` check each number, and Lean's kernel their work. It takes some minutes.
-/

open Real Set

namespace Surpyval

lemma q3_01 : ∀ b ∈ Icc ((93 / 100) : ℝ) (117 / 125), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-1857 / 500)) (c := (699 / 6250)) (m := (933 / 1000)) (h := (3 / 1000)) (t := (7 / 25000)) (s₁ := (411 / 50000)) (s₂ := (26 / 3125))
    (k₁ := (241 / 100)) (k₂ := (241 / 100)) (K := (5613 / 100)) (C := (318 / 125)) (d := (7221 / 5000)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inr (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q3_02 : ∀ b ∈ Icc ((117 / 125) : ℝ) (2361 / 2500), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-463 / 125)) (c := (10247 / 100000)) (m := (4701 / 5000)) (h := (21 / 5000)) (t := (11 / 20000)) (s₁ := (161 / 10000)) (s₂ := (79 / 5000))
    (k₁ := (167 / 50)) (k₂ := (167 / 50)) (K := (5713 / 100)) (C := (899 / 250)) (d := (9091 / 5000)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inr (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q3_03 : ∀ b ∈ Icc ((2361 / 2500) : ℝ) (2988 / 3125), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-3689 / 1000)) (c := (883 / 10000)) (m := (23757 / 25000)) (h := (147 / 25000)) (t := (11 / 10000)) (s₁ := (39 / 1250)) (s₂ := (313 / 10000))
    (k₁ := (461 / 100)) (k₂ := (23 / 5)) (K := (5843 / 100)) (C := (1279 / 250)) (d := (292 / 125)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inr (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q3_04 : ∀ b ∈ Icc ((2988 / 3125) : ℝ) (48631 / 50000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-1833 / 500)) (c := (1657 / 25000)) (m := (96439 / 100000)) (h := (823 / 100000)) (t := (11 / 5000)) (s₁ := (121 / 2000)) (s₂ := (151 / 2500))
    (k₁ := (127 / 20)) (k₂ := (313 / 50)) (K := (1501 / 25)) (C := (918 / 125)) (d := (30487 / 10000)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inr (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q3_05 : ∀ b ∈ Icc ((48631 / 50000) : ℝ) (49783 / 50000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-454 / 125)) (c := (663 / 20000)) (m := (49207 / 50000)) (h := (36 / 3125)) (t := (43 / 10000)) (s₁ := (14 / 125)) (s₂ := (14 / 125))
    (k₁ := (173 / 20)) (k₂ := (847 / 100)) (K := (6193 / 100)) (C := (1053 / 100)) (d := (8043 / 2000)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inr (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q3_06 : ∀ b ∈ Icc ((49783 / 50000) : ℝ) (12849 / 12500), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-1789 / 500)) (c := (-83 / 4000)) (m := (101179 / 100000)) (h := (1613 / 100000)) (t := (21 / 2500)) (s₁ := (41 / 200)) (s₂ := (51 / 250))
    (k₁ := (117 / 10)) (k₂ := (113 / 10)) (K := (6391 / 100)) (C := (303 / 20)) (d := (13327 / 2500)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inr (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q3_07 : ∀ b ∈ Icc ((12849 / 12500) : ℝ) (26827 / 25000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-3487 / 1000)) (c := (-11463 / 100000)) (m := (2101 / 2000)) (h := (1129 / 50000)) (t := (17 / 1000)) (s₁ := (47 / 125)) (s₂ := (371 / 1000))
    (k₁ := (157 / 10)) (k₂ := (29 / 2)) (K := (1636 / 25)) (C := (2207 / 100)) (d := (70509 / 10000)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inr (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q3_08 : ∀ b ∈ Icc ((26827 / 25000) : ℝ) (11363 / 10000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-1659 / 500)) (c := (-297 / 1000)) (m := (110469 / 100000)) (h := (3161 / 100000)) (t := (7 / 200)) (s₁ := (331 / 500)) (s₂ := (161 / 250))
    (k₁ := (209 / 10)) (k₂ := (87 / 5)) (K := (3281 / 50)) (C := 33) (d := (5754 / 625)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inr (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q3_09 : ∀ b ∈ Icc ((11363 / 10000) : ℝ) (122481 / 100000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-739 / 250)) (c := (-71181 / 100000)) (m := (236111 / 200000)) (h := (8851 / 200000)) (t := (11 / 100)) (s₁ := (41 / 25)) (s₂ := (38 / 25))
    (k₁ := (169 / 5)) (k₂ := (187 / 10)) (K := (1642 / 25)) (C := (7519 / 100)) (d := (11613 / 1000)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inr (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q3_10 : ∀ b ∈ Icc ((122481 / 100000) : ℝ) (130411 / 100000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-569 / 250)) (c := (-77271 / 50000)) (m := (63223 / 50000)) (h := (793 / 20000)) (t := (13 / 100)) (s₁ := (69 / 50)) (s₂ := (133 / 100))
    (k₁ := (168 / 5)) (k₂ := (72 / 5)) (K := (5291 / 100)) (C := (7429 / 100)) (d := (1311 / 100)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inr (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q3_11 : ∀ b ∈ Icc ((130411 / 100000) : ℝ) (27351 / 20000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-1569 / 1000)) (c := (-246403 / 100000)) (m := (133583 / 100000)) (h := (793 / 25000)) (t := (13 / 100)) (s₁ := (21 / 20)) (s₂ := (57 / 50))
    (k₁ := (287 / 10)) (k₂ := 17) (K := (881 / 20)) (C := (803 / 10)) (d := (3261 / 250)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inr (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q3_12 : ∀ b ∈ Icc ((27351 / 20000) : ℝ) (143099 / 100000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-243 / 200)) (c := (-294621 / 100000)) (m := (139927 / 100000)) (h := (793 / 25000)) (t := (11 / 100)) (s₁ := (33 / 40)) (s₂ := (473 / 500))
    (k₁ := (253 / 10)) (k₂ := (111 / 5)) (K := (3319 / 50)) (C := (3807 / 50)) (d := (6023 / 500)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inr (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q3_13 : ∀ b ∈ Icc ((143099 / 100000) : ℝ) (9299 / 6250), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-227 / 200)) (c := (-305979 / 100000)) (m := (291883 / 200000)) (h := (1137 / 40000)) (t := (43 / 500)) (s₁ := (677 / 1000)) (s₂ := (771 / 1000))
    (k₁ := (231 / 10)) (k₂ := (104 / 5)) (K := (267 / 4)) (C := (3143 / 50)) (d := (5363 / 500)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inr (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q3_14 : ∀ b ∈ Icc ((9299 / 6250) : ℝ) (154469 / 100000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-143 / 125)) (c := (-15231 / 5000)) (m := (303253 / 200000)) (h := (1137 / 40000)) (t := (77 / 1000)) (s₁ := (327 / 500)) (s₂ := (37 / 50))
    (k₁ := (112 / 5)) (k₂ := (101 / 5)) (K := (1644 / 25)) (C := (1418 / 25)) (d := (93751 / 10000)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inr (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q3_15 : ∀ b ∈ Icc ((154469 / 100000) : ℝ) (40209 / 25000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-119 / 100)) (c := (-74373 / 25000)) (m := (63061 / 40000)) (h := (6367 / 200000)) (t := (41 / 500)) (s₁ := (151 / 200)) (s₂ := (867 / 1000))
    (k₁ := (118 / 5)) (k₂ := (104 / 5)) (K := (6653 / 100)) (C := (1466 / 25)) (d := (39569 / 5000)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inr (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q3_16 : ∀ b ∈ Icc ((40209 / 25000) : ℝ) (167203 / 100000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-1267 / 1000)) (c := (-142547 / 50000)) (m := (328039 / 200000)) (h := (6367 / 200000)) (t := (13 / 200)) (s₁ := (671 / 1000)) (s₂ := (751 / 1000))
    (k₁ := (104 / 5)) (k₂ := (183 / 10)) (K := (237 / 4)) (C := (4571 / 100)) (d := (31949 / 5000)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inr (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q3_17 : ∀ b ∈ Icc ((167203 / 100000) : ℝ) (87167 / 50000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-1369 / 1000)) (c := (-26801 / 10000)) (m := (341537 / 200000)) (h := (7131 / 200000)) (t := (31 / 500)) (s₁ := (179 / 250)) (s₂ := (4 / 5))
    (k₁ := (199 / 10)) (k₂ := (171 / 10)) (K := (5403 / 100)) (C := (4103 / 100)) (d := (9707 / 2000)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inr (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q3_18 : ∀ b ∈ Icc ((87167 / 50000) : ℝ) (36293 / 20000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-1487 / 1000)) (c := (-49487 / 20000)) (m := (355799 / 200000)) (h := (7131 / 200000)) (t := (11 / 250)) (s₁ := (29 / 50)) (s₂ := (157 / 250))
    (k₁ := (159 / 10)) (k₂ := (68 / 5)) (K := (4363 / 100)) (C := (1417 / 50)) (d := (33737 / 10000)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inr (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q3_19 : ∀ b ∈ Icc ((36293 / 20000) : ℝ) (37 / 20), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-63 / 40)) (c := (-231547 / 100000)) (m := (73293 / 40000)) (h := (707 / 40000)) (t := (79 / 10000)) (s₁ := (29 / 250)) (s₂ := (59 / 500))
    (k₁ := (599 / 100)) (k₂ := (557 / 100)) (K := (662 / 25)) (C := (7773 / 1000)) (d := (11937 / 5000)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inr (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q3_20 : ∀ b ∈ Icc ((37 / 20) : ℝ) (189 / 100), ∀ T, Flat b T → NoTop b T := by
  have h := no_top (p := (-327 / 200)) (c := (-5511 / 2500)) (m := (187 / 100)) (h := (1 / 50)) (t := (21 / 2500)) (s₁ := (131 / 1000)) (s₂ := (133 / 1000))
    (k₁ := (119 / 20)) (k₂ := (11 / 2)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (by on_band)
  norm_num at h ⊢
  exact h

lemma q3_21 : ∀ b ∈ Icc ((189 / 100) : ℝ) (973 / 500), ∀ T, Flat b T → NoTop b T := by
  have h := no_top (p := (-1707 / 1000)) (c := (-41361 / 20000)) (m := (959 / 500)) (h := (7 / 250)) (t := (13 / 1000)) (s₁ := (27 / 125)) (s₂ := (221 / 1000))
    (k₁ := (717 / 100)) (k₂ := (161 / 25)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (by on_band)
  norm_num at h ⊢
  exact h

lemma q3_22 : ∀ b ∈ Icc ((973 / 500) : ℝ) (5061 / 2500), ∀ T, Flat b T → NoTop b T := by
  have h := no_top (p := (-899 / 500)) (c := (-189051 / 100000)) (m := (4963 / 2500)) (h := (49 / 1250)) (t := (19 / 1000)) (s₁ := (171 / 500)) (s₂ := (353 / 1000))
    (k₁ := (809 / 100)) (k₂ := (349 / 50)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (by on_band)
  norm_num at h ⊢
  exact h

lemma q3_23 : ∀ b ∈ Icc ((5061 / 2500) : ℝ) (211221 / 100000), ∀ T, Flat b T → NoTop b T := by
  have h := no_top (p := (-1893 / 1000)) (c := (-10613 / 6250)) (m := (413661 / 200000)) (h := (8781 / 200000)) (t := (2 / 125)) (s₁ := (63 / 200)) (s₂ := (323 / 1000))
    (k₁ := (329 / 50)) (k₂ := (571 / 100)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (by on_band)
  norm_num at h ⊢
  exact h

lemma q3_24 : ∀ b ∈ Icc ((211221 / 100000) : ℝ) (11 / 5), ∀ T, Flat b T → NoTop b T := by
  have h := no_top (p := (-1973 / 1000)) (c := (-6117 / 4000)) (m := (431221 / 200000)) (h := (8779 / 200000)) (t := (11 / 1000)) (s₁ := (117 / 500)) (s₂ := (119 / 500))
    (k₁ := (229 / 50)) (k₂ := (407 / 100)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (by on_band)
  norm_num at h ⊢
  exact h

lemma q3_25 : ∀ b ∈ Icc ((11 / 5) : ℝ) (441 / 200), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-251 / 125)) (c := (-145299 / 100000)) (m := (881 / 400)) (h := (1 / 400)) (t := (13 / 500000)) (s₁ := (151 / 250000)) (s₂ := (551 / 1000000))
    (k₁ := (47 / 250)) (k₂ := (187 / 1000)) (K := (121 / 25)) (C := (237 / 1250)) (d := (373 / 250)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q3_26 : ∀ b ∈ Icc ((441 / 200) : ℝ) (553 / 250), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-503 / 250)) (c := (-144417 / 100000)) (m := (4417 / 2000)) (h := (7 / 2000)) (t := (47 / 1000000)) (s₁ := (113 / 100000)) (s₂ := (959 / 1000000))
    (k₁ := (253 / 1000)) (k₂ := (63 / 250)) (K := (191 / 40)) (C := (2563 / 10000)) (d := (15193 / 10000)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q3_27 : ∀ b ∈ Icc ((553 / 250) : ℝ) (11109 / 5000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-1009 / 500)) (c := (-143089 / 100000)) (m := (22169 / 10000)) (h := (49 / 10000)) (t := (89 / 1000000)) (s₁ := (51 / 25000)) (s₂ := (97 / 50000))
    (k₁ := (351 / 1000)) (k₂ := (87 / 250)) (K := (2341 / 500)) (C := (3571 / 10000)) (d := (15561 / 10000)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q3_28 : ∀ b ∈ Icc ((11109 / 5000) : ℝ) (6986 / 3125), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-81 / 40)) (c := (-141533 / 100000)) (m := (111433 / 50000)) (h := (343 / 50000)) (t := (1 / 6250)) (s₁ := (367 / 100000)) (s₂ := (71 / 20000))
    (k₁ := (453 / 1000)) (k₂ := (449 / 1000)) (K := (1137 / 250)) (C := (4649 / 10000)) (d := (321 / 200)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q3_29 : ∀ b ∈ Icc ((6986 / 3125) : ℝ) (225473 / 100000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-407 / 200)) (c := (-4353 / 3125)) (m := (17961 / 8000)) (h := (1921 / 200000)) (t := (29 / 100000)) (s₁ := (13 / 2000)) (s₂ := (671 / 100000))
    (k₁ := (119 / 200)) (k₂ := (587 / 1000)) (K := (4353 / 1000)) (C := (1539 / 2500)) (d := (4171 / 2500)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q3_30 : ∀ b ∈ Icc ((225473 / 100000) : ℝ) (114081 / 50000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-2049 / 1000)) (c := (-68069 / 50000)) (m := (90727 / 40000)) (h := (2689 / 200000)) (t := (53 / 100000)) (s₁ := (123 / 10000)) (s₂ := (121 / 10000))
    (k₁ := (98 / 125)) (k₂ := (77 / 100)) (K := (1017 / 250)) (C := (8197 / 10000)) (d := (17477 / 10000)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q3_31 : ∀ b ∈ Icc ((114081 / 50000) : ℝ) (231927 / 100000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-1033 / 500)) (c := (-66127 / 50000)) (m := (460089 / 200000)) (h := (753 / 40000)) (t := (9 / 10000)) (s₁ := (21 / 1000)) (s₂ := (211 / 10000))
    (k₁ := (489 / 500)) (k₂ := (239 / 250)) (K := (3663 / 1000)) (C := (207 / 200)) (d := (3683 / 2000)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q3_32 : ∀ b ∈ Icc ((231927 / 100000) : ℝ) (118599 / 50000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-1043 / 500)) (c := (-12761 / 10000)) (m := (3753 / 1600)) (h := (5271 / 200000)) (t := (3 / 2000)) (s₁ := (179 / 5000)) (s₂ := (179 / 5000))
    (k₁ := (29 / 25)) (k₂ := (28 / 25)) (K := (1551 / 500)) (C := (1239 / 1000)) (d := (19429 / 10000)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q3_33 : ∀ b ∈ Icc ((118599 / 50000) : ℝ) (244577 / 100000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-211 / 100)) (c := (-121909 / 100000)) (m := (19271 / 8000)) (h := (7379 / 200000)) (t := (23 / 10000)) (s₁ := (7 / 125)) (s₂ := (7 / 125))
    (k₁ := (131 / 100)) (k₂ := (127 / 100)) (K := (1179 / 500)) (C := (178 / 125)) (d := (20351 / 10000)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q3_34 : ∀ b ∈ Icc ((244577 / 100000) : ℝ) (63727 / 25000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-1067 / 500)) (c := (-116027 / 100000)) (m := (99897 / 40000)) (h := (10331 / 200000)) (t := (2 / 625)) (s₁ := (159 / 2000)) (s₂ := (199 / 2500))
    (k₁ := (34 / 25)) (k₂ := (131 / 100)) (K := (733 / 500)) (C := (187 / 125)) (d := (2089 / 1000)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q3_35 : ∀ b ∈ Icc ((63727 / 25000) : ℝ) (269371 / 100000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-431 / 200)) (c := (-55331 / 50000)) (m := (524279 / 200000)) (h := (14463 / 200000)) (t := (21 / 5000)) (s₁ := (21 / 200)) (s₂ := (53 / 500))
    (k₁ := (13 / 10)) (k₂ := (63 / 50)) (K := (1243 / 1000)) (C := (727 / 500)) (d := (10329 / 5000)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q3_36 : ∀ b ∈ Icc ((269371 / 100000) : ℝ) (14 / 5), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-2167 / 1000)) (c := (-53723 / 50000)) (m := (549371 / 200000)) (h := (10629 / 200000)) (t := (1 / 625)) (s₁ := (203 / 5000)) (s₂ := (203 / 5000))
    (k₁ := (163 / 250)) (k₂ := (647 / 1000)) (K := (629 / 500)) (C := (7041 / 10000)) (d := (4939 / 2500)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q3_37 : ∀ b ∈ Icc ((14 / 5) : ℝ) (31 / 10), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-2179 / 1000)) (c := (-10403 / 10000)) (m := (59 / 20)) (h := (3 / 20)) (t := (11 / 1000)) (s₁ := (139 / 500)) (s₂ := (281 / 1000))
    (k₁ := (153 / 100)) (k₂ := (38 / 25)) (K := (191 / 100)) (C := (1873 / 1000)) (d := (8837 / 5000)) (by norm_num) (use_rate_ge (by steep_mid) (by near_num)) (use_rate_le (by steep_mid) (by near_num)) (fun b hb => use_moves (by steep_all) (by near_all)) (fun b hb => use_moves (by steep_all) (by near_all))
    (by norm_num) (by norm_num) (Or.inl (use_slope_ge (by steep_mid) (by near_num))) (fun b hb => use_bend (by steep_all) (by near_all)) (fun b hb u hu => use_moves (by steep_all) (by near_all)) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q3_38 : ∀ b ∈ Icc ((31 / 10) : ℝ) (88 / 25), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-439 / 200)) (c := (-4951 / 5000)) (m := (331 / 100)) (h := (21 / 100)) (t := (9 / 500)) (s₁ := (453 / 1000)) (s₂ := (461 / 1000))
    (k₁ := (9 / 5)) (k₂ := (91 / 50)) (K := (2199 / 1000)) (C := (2317 / 1000)) (d := (3353 / 2500)) (by norm_num) (use_rate_ge (by steep_mid) (by near_num)) (use_rate_le (by steep_mid) (by near_num)) (fun b hb => use_moves (by steep_all) (by near_all)) (fun b hb => use_moves (by steep_all) (by near_all))
    (by norm_num) (by norm_num) (Or.inl (use_slope_ge (by steep_mid) (by near_num))) (fun b hb => use_bend (by steep_all) (by near_all)) (fun b hb u hu => use_moves (by steep_all) (by near_all)) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q3_39 : ∀ b ∈ Icc ((88 / 25) : ℝ) (2494 / 625), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-277 / 125)) (c := (-45807 / 50000)) (m := (2347 / 625)) (h := (147 / 625)) (t := (21 / 1000)) (s₁ := (527 / 1000)) (s₂ := (269 / 500))
    (k₁ := (187 / 100)) (k₂ := (19 / 10)) (K := (1099 / 500)) (C := (1211 / 500)) (d := (81403 / 100000)) (by norm_num) (use_rate_ge (by steep_mid) (by near_num)) (use_rate_le (by steep_mid) (by near_num)) (fun b hb => use_moves (by steep_all) (by near_all)) (fun b hb => use_moves (by steep_all) (by near_all))
    (by norm_num) (by norm_num) (Or.inl (use_slope_ge (by steep_mid) (by near_num))) (fun b hb => use_bend (by steep_all) (by near_all)) (fun b hb u hu => use_moves (by steep_all) (by near_all)) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q3_40 : ∀ b ∈ Icc ((2494 / 625) : ℝ) (43 / 10), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-279 / 125)) (c := (-17061 / 20000)) (m := (10363 / 2500)) (h := (387 / 2500)) (t := (39 / 5000)) (s₁ := (49 / 250)) (s₂ := (99 / 500))
    (k₁ := (111 / 100)) (k₂ := (111 / 100)) (K := (827 / 500)) (C := (639 / 500)) (d := (19797 / 50000)) (by norm_num) (use_rate_ge (by steep_mid) (by near_num)) (use_rate_le (by steep_mid) (by near_num)) (fun b hb => use_moves (by steep_all) (by near_all)) (fun b hb => use_moves (by steep_all) (by near_all))
    (by norm_num) (by norm_num) (Or.inl (use_slope_ge (by steep_mid) (by near_num))) (fun b hb => use_bend (by steep_all) (by near_all)) (fun b hb u hu => use_moves (by steep_all) (by near_all)) (by norm_num)
  norm_num at h ⊢
  exact h

/-- No peak on these. -/
lemma quiet3 : ∀ b ∈ Icc ((93 / 100) : ℝ) (43 / 10), ∀ T, Flat b T → NoTop b T := by
  intro b hb T hF
  rcases le_or_gt b (117 / 125) with h0 | h0
  · exact absurd hF (q3_01 b ⟨hb.1, h0⟩ T)
  rcases le_or_gt b (2361 / 2500) with h1 | h1
  · exact absurd hF (q3_02 b ⟨h0.le, h1⟩ T)
  rcases le_or_gt b (2988 / 3125) with h2 | h2
  · exact absurd hF (q3_03 b ⟨h1.le, h2⟩ T)
  rcases le_or_gt b (48631 / 50000) with h3 | h3
  · exact absurd hF (q3_04 b ⟨h2.le, h3⟩ T)
  rcases le_or_gt b (49783 / 50000) with h4 | h4
  · exact absurd hF (q3_05 b ⟨h3.le, h4⟩ T)
  rcases le_or_gt b (12849 / 12500) with h5 | h5
  · exact absurd hF (q3_06 b ⟨h4.le, h5⟩ T)
  rcases le_or_gt b (26827 / 25000) with h6 | h6
  · exact absurd hF (q3_07 b ⟨h5.le, h6⟩ T)
  rcases le_or_gt b (11363 / 10000) with h7 | h7
  · exact absurd hF (q3_08 b ⟨h6.le, h7⟩ T)
  rcases le_or_gt b (122481 / 100000) with h8 | h8
  · exact absurd hF (q3_09 b ⟨h7.le, h8⟩ T)
  rcases le_or_gt b (130411 / 100000) with h9 | h9
  · exact absurd hF (q3_10 b ⟨h8.le, h9⟩ T)
  rcases le_or_gt b (27351 / 20000) with h10 | h10
  · exact absurd hF (q3_11 b ⟨h9.le, h10⟩ T)
  rcases le_or_gt b (143099 / 100000) with h11 | h11
  · exact absurd hF (q3_12 b ⟨h10.le, h11⟩ T)
  rcases le_or_gt b (9299 / 6250) with h12 | h12
  · exact absurd hF (q3_13 b ⟨h11.le, h12⟩ T)
  rcases le_or_gt b (154469 / 100000) with h13 | h13
  · exact absurd hF (q3_14 b ⟨h12.le, h13⟩ T)
  rcases le_or_gt b (40209 / 25000) with h14 | h14
  · exact absurd hF (q3_15 b ⟨h13.le, h14⟩ T)
  rcases le_or_gt b (167203 / 100000) with h15 | h15
  · exact absurd hF (q3_16 b ⟨h14.le, h15⟩ T)
  rcases le_or_gt b (87167 / 50000) with h16 | h16
  · exact absurd hF (q3_17 b ⟨h15.le, h16⟩ T)
  rcases le_or_gt b (36293 / 20000) with h17 | h17
  · exact absurd hF (q3_18 b ⟨h16.le, h17⟩ T)
  rcases le_or_gt b (37 / 20) with h18 | h18
  · exact absurd hF (q3_19 b ⟨h17.le, h18⟩ T)
  rcases le_or_gt b (189 / 100) with h19 | h19
  · exact q3_20 b ⟨h18.le, h19⟩ T hF
  rcases le_or_gt b (973 / 500) with h20 | h20
  · exact q3_21 b ⟨h19.le, h20⟩ T hF
  rcases le_or_gt b (5061 / 2500) with h21 | h21
  · exact q3_22 b ⟨h20.le, h21⟩ T hF
  rcases le_or_gt b (211221 / 100000) with h22 | h22
  · exact q3_23 b ⟨h21.le, h22⟩ T hF
  rcases le_or_gt b (11 / 5) with h23 | h23
  · exact q3_24 b ⟨h22.le, h23⟩ T hF
  rcases le_or_gt b (441 / 200) with h24 | h24
  · exact absurd hF (q3_25 b ⟨h23.le, h24⟩ T)
  rcases le_or_gt b (553 / 250) with h25 | h25
  · exact absurd hF (q3_26 b ⟨h24.le, h25⟩ T)
  rcases le_or_gt b (11109 / 5000) with h26 | h26
  · exact absurd hF (q3_27 b ⟨h25.le, h26⟩ T)
  rcases le_or_gt b (6986 / 3125) with h27 | h27
  · exact absurd hF (q3_28 b ⟨h26.le, h27⟩ T)
  rcases le_or_gt b (225473 / 100000) with h28 | h28
  · exact absurd hF (q3_29 b ⟨h27.le, h28⟩ T)
  rcases le_or_gt b (114081 / 50000) with h29 | h29
  · exact absurd hF (q3_30 b ⟨h28.le, h29⟩ T)
  rcases le_or_gt b (231927 / 100000) with h30 | h30
  · exact absurd hF (q3_31 b ⟨h29.le, h30⟩ T)
  rcases le_or_gt b (118599 / 50000) with h31 | h31
  · exact absurd hF (q3_32 b ⟨h30.le, h31⟩ T)
  rcases le_or_gt b (244577 / 100000) with h32 | h32
  · exact absurd hF (q3_33 b ⟨h31.le, h32⟩ T)
  rcases le_or_gt b (63727 / 25000) with h33 | h33
  · exact absurd hF (q3_34 b ⟨h32.le, h33⟩ T)
  rcases le_or_gt b (269371 / 100000) with h34 | h34
  · exact absurd hF (q3_35 b ⟨h33.le, h34⟩ T)
  rcases le_or_gt b (14 / 5) with h35 | h35
  · exact absurd hF (q3_36 b ⟨h34.le, h35⟩ T)
  rcases le_or_gt b (31 / 10) with h36 | h36
  · exact absurd hF (q3_37 b ⟨h35.le, h36⟩ T)
  rcases le_or_gt b (88 / 25) with h37 | h37
  · exact absurd hF (q3_38 b ⟨h36.le, h37⟩ T)
  rcases le_or_gt b (2494 / 625) with h38 | h38
  · exact absurd hF (q3_39 b ⟨h37.le, h38⟩ T)
  exact absurd hF (q3_40 b ⟨h38.le, hb.2⟩ T)

end Surpyval
