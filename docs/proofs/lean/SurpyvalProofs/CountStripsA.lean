import SurpyvalProofs.CountTactics

/-!
# The strips of the 200 units, part A

Strips of shapes for `CountOf200.lean`. A program chose the numbers. Nothing of it is believed: `dyadic_interval` and `norm_num` check each number, and Lean's kernel their work. It takes some minutes.
-/

open Real Set

namespace Surpyval

lemma q1_01 : ∀ b ∈ Icc ((1 / 100) : ℝ) (1033 / 100000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-1363 / 125)) (c := (-639 / 100000)) (m := (2033 / 200000)) (h := (33 / 200000)) (t := (3 / 250)) (s₁ := (239 / 2500)) (s₂ := (97 / 1000))
    (k₁ := 477) (k₂ := 477) (K := 207800) (C := 26070) (d := (8284 / 5)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q1_02 : ∀ b ∈ Icc ((1033 / 100000) : ℝ) (533 / 50000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-2171 / 200)) (c := (-69 / 10000)) (m := (2099 / 200000)) (h := (33 / 200000)) (t := (11 / 1000)) (s₁ := (877 / 10000)) (s₂ := (889 / 10000))
    (k₁ := 443) (k₂ := 443) (K := 193900) (C := 16110) (d := (15983 / 10)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q1_03 : ∀ b ∈ Icc ((533 / 50000) : ℝ) (1103 / 100000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-10803 / 1000)) (c := (-149 / 20000)) (m := (2169 / 200000)) (h := (37 / 200000)) (t := (13 / 1000)) (s₁ := (103 / 1000)) (s₂ := (21 / 200))
    (k₁ := 465) (k₂ := 465) (K := 183300) (C := 26470) (d := (15403 / 10)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q1_04 : ∀ b ∈ Icc ((1103 / 100000) : ℝ) (57 / 5000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-10749 / 1000)) (c := (-161 / 20000)) (m := (2243 / 200000)) (h := (37 / 200000)) (t := (3 / 250)) (s₁ := (957 / 10000)) (s₂ := (971 / 10000))
    (k₁ := 430) (k₂ := 430) (K := 170400) (C := 16320) (d := (14829 / 10)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q1_05 : ∀ b ∈ Icc ((57 / 5000) : ℝ) (591 / 50000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-2673 / 250)) (c := (-87 / 10000)) (m := (1161 / 100000)) (h := (21 / 100000)) (t := (7 / 500)) (s₁ := (111 / 1000)) (s₂ := (113 / 1000))
    (k₁ := 455) (k₂ := 455) (K := 160800) (C := 25870) (d := (7128 / 5)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q1_06 : ∀ b ∈ Icc ((591 / 50000) : ℝ) (153 / 12500), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-1329 / 125)) (c := (-941 / 100000)) (m := (1203 / 100000)) (h := (21 / 100000)) (t := (13 / 1000)) (s₁ := (103 / 1000)) (s₂ := (21 / 200))
    (k₁ := 419) (k₂ := 419) (K := 148800) (C := 15970) (d := (13689 / 10)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q1_07 : ∀ b ∈ Icc ((153 / 12500) : ℝ) (1271 / 100000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-10569 / 1000)) (c := (-509 / 50000)) (m := (499 / 40000)) (h := (47 / 200000)) (t := (3 / 200)) (s₁ := (119 / 1000)) (s₂ := (121 / 1000))
    (k₁ := 434) (k₂ := 434) (K := 139700) (C := 24020) (d := 1313) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q1_08 : ∀ b ∈ Icc ((1271 / 100000) : ℝ) (659 / 50000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-10503 / 1000)) (c := (-551 / 50000)) (m := (2589 / 200000)) (h := (47 / 200000)) (t := (7 / 500)) (s₁ := (111 / 1000)) (s₂ := (113 / 1000))
    (k₁ := 398) (k₂ := 398) (K := 128800) (C := 14990) (d := (6291 / 5)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q1_09 : ∀ b ∈ Icc ((659 / 50000) : ℝ) (1371 / 100000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-5217 / 500)) (c := (-1193 / 100000)) (m := (2689 / 200000)) (h := (53 / 200000)) (t := (2 / 125)) (s₁ := (127 / 1000)) (s₂ := (13 / 100))
    (k₁ := 414) (k₂ := 415) (K := 120600) (C := 21550) (d := (12041 / 10)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q1_10 : ∀ b ∈ Icc ((1371 / 100000) : ℝ) (89 / 6250), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-10361 / 1000)) (c := (-1293 / 100000)) (m := (559 / 40000)) (h := (53 / 200000)) (t := (3 / 200)) (s₁ := (119 / 1000)) (s₂ := (61 / 500))
    (k₁ := 378) (k₂ := 378) (K := 110800) (C := 13650) (d := 1151) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q1_11 : ∀ b ∈ Icc ((89 / 6250) : ℝ) (1483 / 100000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-2057 / 200)) (c := (-1401 / 100000)) (m := (2907 / 200000)) (h := (59 / 200000)) (t := (17 / 1000)) (s₁ := (27 / 200)) (s₂ := (69 / 500))
    (k₁ := 387) (k₂ := 387) (K := 103200) (C := 18580) (d := (5496 / 5)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q1_12 : ∀ b ∈ Icc ((1483 / 100000) : ℝ) (771 / 50000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-10207 / 1000)) (c := (-1517 / 100000)) (m := (121 / 8000)) (h := (59 / 200000)) (t := (3 / 200)) (s₁ := (119 / 1000)) (s₂ := (61 / 500))
    (k₁ := 352) (k₂ := 352) (K := 94500) (C := 9829) (d := (5244 / 5)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q1_13 : ∀ b ∈ Icc ((771 / 50000) : ℝ) (201 / 12500), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-81 / 8)) (c := (-411 / 25000)) (m := (63 / 4000)) (h := (33 / 100000)) (t := (17 / 1000)) (s₁ := (27 / 200)) (s₂ := (69 / 500))
    (k₁ := 360) (k₂ := 361) (K := 87860) (C := 12680) (d := (99957 / 100)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q1_14 : ∀ b ∈ Icc ((201 / 12500) : ℝ) (837 / 50000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-10039 / 1000)) (c := (-891 / 50000)) (m := (1641 / 100000)) (h := (33 / 100000)) (t := (2 / 125)) (s₁ := (127 / 1000)) (s₂ := (13 / 100))
    (k₁ := 327) (k₂ := 327) (K := 80230) (C := 8636) (d := (95167 / 100)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q1_15 : ∀ b ∈ Icc ((837 / 50000) : ℝ) (437 / 25000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-199 / 20)) (c := (-1931 / 100000)) (m := (1711 / 100000)) (h := (37 / 100000)) (t := (9 / 500)) (s₁ := (143 / 1000)) (s₂ := (147 / 1000))
    (k₁ := 334) (k₂ := 334) (K := 74400) (C := 10710) (d := (18099 / 20)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q1_16 : ∀ b ∈ Icc ((437 / 25000) : ℝ) (911 / 50000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-9857 / 1000)) (c := (-1047 / 50000)) (m := (357 / 20000)) (h := (37 / 100000)) (t := (2 / 125)) (s₁ := (16 / 125)) (s₂ := (13 / 100))
    (k₁ := 301) (k₂ := 302) (K := 67730) (C := 6344) (d := (42979 / 50)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q1_17 : ∀ b ∈ Icc ((911 / 50000) : ℝ) (381 / 20000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-244 / 25)) (c := (-227 / 10000)) (m := (3727 / 200000)) (h := (83 / 200000)) (t := (19 / 1000)) (s₁ := (151 / 1000)) (s₂ := (31 / 200))
    (k₁ := 307) (k₂ := 308) (K := 62620) (C := 8888) (d := (16309 / 20)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q1_18 : ∀ b ∈ Icc ((381 / 20000) : ℝ) (497 / 25000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-9659 / 1000)) (c := (-2463 / 100000)) (m := (3893 / 200000)) (h := (83 / 200000)) (t := (17 / 1000)) (s₁ := (17 / 125)) (s₂ := (139 / 1000))
    (k₁ := 276) (k₂ := 277) (K := 56820) (C := 5452) (d := (7727 / 10)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q1_19 : ∀ b ∈ Icc ((497 / 25000) : ℝ) (2081 / 100000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-4777 / 500)) (c := (-167 / 6250)) (m := (4069 / 200000)) (h := (93 / 200000)) (t := (19 / 1000)) (s₁ := (19 / 125)) (s₂ := (31 / 200))
    (k₁ := 280) (k₂ := 280) (K := 52370) (C := 6302) (d := (2925 / 4)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q1_20 : ∀ b ∈ Icc ((2081 / 100000) : ℝ) (1087 / 50000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-1889 / 200)) (c := (-2899 / 100000)) (m := (851 / 40000)) (h := (93 / 200000)) (t := (17 / 1000)) (s₁ := (17 / 125)) (s₂ := (139 / 1000))
    (k₁ := 251) (k₂ := 251) (K := 47400) (C := 4067) (d := (34561 / 50)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q1_21 : ∀ b ∈ Icc ((1087 / 50000) : ℝ) (1139 / 50000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-9333 / 1000)) (c := (-1571 / 50000)) (m := (1113 / 50000)) (h := (13 / 25000)) (t := (19 / 1000)) (s₁ := (19 / 125)) (s₂ := (39 / 250))
    (k₁ := 253) (k₂ := 253) (K := 43550) (C := 4579) (d := (16313 / 25)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q1_22 : ∀ b ∈ Icc ((1139 / 50000) : ℝ) (1191 / 50000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-1152 / 125)) (c := (-3409 / 100000)) (m := (233 / 10000)) (h := (13 / 25000)) (t := (17 / 1000)) (s₁ := (17 / 125)) (s₂ := (139 / 1000))
    (k₁ := 225) (k₂ := 226) (K := 39320) (C := 3077) (d := (15382 / 25)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q1_23 : ∀ b ∈ Icc ((1191 / 50000) : ℝ) (79 / 3125), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-9079 / 1000)) (c := (-3737 / 100000)) (m := (491 / 20000)) (h := (73 / 100000)) (t := (3 / 100)) (s₁ := (239 / 1000)) (s₂ := (31 / 125))
    (k₁ := 285) (k₂ := 286) (K := 36930) (C := 14780) (d := (57477 / 100)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q1_24 : ∀ b ∈ Icc ((79 / 3125) : ℝ) (2691 / 100000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-4457 / 500)) (c := (-2077 / 50000)) (m := (5219 / 200000)) (h := (163 / 200000)) (t := (4 / 125)) (s₁ := (51 / 200)) (s₂ := (133 / 500))
    (k₁ := 275) (k₂ := 275) (K := 32750) (C := 14310) (d := (53017 / 100)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q1_25 : ∀ b ∈ Icc ((2691 / 100000) : ℝ) (1427 / 50000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-4373 / 500)) (c := (-2303 / 50000)) (m := (1109 / 40000)) (h := (163 / 200000)) (t := (27 / 1000)) (s₁ := (27 / 125)) (s₂ := (28 / 125))
    (k₁ := 235) (k₂ := 235) (K := 28460) (C := 5443) (d := (24431 / 50)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q1_26 : ∀ b ∈ Icc ((1427 / 50000) : ℝ) (759 / 25000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-8573 / 1000)) (c := (-5101 / 100000)) (m := (589 / 20000)) (h := (91 / 100000)) (t := (29 / 1000)) (s₁ := (29 / 125)) (s₂ := (241 / 1000))
    (k₁ := 226) (k₂ := 227) (K := 25250) (C := 5335) (d := (44977 / 100)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q1_27 : ∀ b ∈ Icc ((759 / 25000) : ℝ) (1609 / 50000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-8397 / 1000)) (c := (-1127 / 20000)) (m := (3127 / 100000)) (h := (91 / 100000)) (t := (1 / 40)) (s₁ := (201 / 1000)) (s₂ := (26 / 125))
    (k₁ := 193) (k₂ := 193) (K := 21980) (C := 2881) (d := (20677 / 50)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q1_28 : ∀ b ∈ Icc ((1609 / 50000) : ℝ) (1711 / 50000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-1027 / 125)) (c := (-3109 / 50000)) (m := (83 / 2500)) (h := (51 / 50000)) (t := (27 / 1000)) (s₁ := (217 / 1000)) (s₂ := (9 / 40))
    (k₁ := 186) (k₂ := 186) (K := 19500) (C := 2837) (d := (18979 / 50)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q1_29 : ∀ b ∈ Icc ((1711 / 50000) : ℝ) (1813 / 50000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-1004 / 125)) (c := (-214 / 3125)) (m := (881 / 25000)) (h := (51 / 50000)) (t := (23 / 1000)) (s₁ := (93 / 500)) (s₂ := (191 / 1000))
    (k₁ := 158) (k₂ := 159) (K := 16990) (C := 1704) (d := (17393 / 50)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q1_30 : ∀ b ∈ Icc ((1813 / 50000) : ℝ) (489 / 12500), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-7819 / 1000)) (c := (-953 / 12500)) (m := (3769 / 100000)) (h := (143 / 100000)) (t := (19 / 500)) (s₁ := (61 / 200)) (s₂ := (321 / 1000))
    (k₁ := 189) (k₂ := 190) (K := 15380) (C := 4582) (d := (7861 / 25)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q1_31 : ∀ b ∈ Icc ((489 / 12500) : ℝ) (529 / 12500), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-7567 / 1000)) (c := (-2153 / 25000)) (m := (509 / 12500)) (h := (1 / 625)) (t := (39 / 1000)) (s₁ := (157 / 500)) (s₂ := (33 / 100))
    (k₁ := 171) (k₂ := 172) (K := 13060) (C := 3611) (d := (6972 / 25)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q1_32 : ∀ b ∈ Icc ((529 / 12500) : ℝ) (569 / 12500), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-3657 / 500)) (c := (-4841 / 50000)) (m := (549 / 12500)) (h := (1 / 625)) (t := (31 / 1000)) (s₁ := (63 / 250)) (s₂ := (131 / 500))
    (k₁ := 138) (k₂ := 139) (K := 10890) (C := 1611) (d := (12343 / 50)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q1_33 : ∀ b ∈ Icc ((569 / 12500) : ℝ) (1 / 20), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-7027 / 1000)) (c := (-10997 / 100000)) (m := (597 / 12500)) (h := (7 / 3125)) (t := (6 / 125)) (s₁ := (387 / 1000)) (s₂ := (103 / 250))
    (k₁ := 154) (k₂ := 155) (K := 9452) (C := 3606) (d := (4287 / 20)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q1_34 : ∀ b ∈ Icc ((1 / 20) : ℝ) (2751 / 50000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-6693 / 1000)) (c := (-12671 / 100000)) (m := (5251 / 100000)) (h := (251 / 100000)) (t := (9 / 200)) (s₁ := (183 / 500)) (s₂ := (97 / 250))
    (k₁ := 130) (k₂ := 131) (K := 7638) (C := 2079) (d := (3621 / 20)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q1_35 : ∀ b ∈ Icc ((2751 / 50000) : ℝ) (1501 / 25000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-1591 / 250)) (c := (-14481 / 100000)) (m := (5753 / 100000)) (h := (251 / 100000)) (t := (17 / 500)) (s₁ := (7 / 25)) (s₂ := (293 / 1000))
    (k₁ := (482 / 5)) (k₂ := (488 / 5)) (K := 6093) (C := (4473 / 5)) (d := (7609 / 50)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q1_36 : ∀ b ∈ Icc ((1501 / 25000) : ℝ) (6707 / 100000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-5997 / 1000)) (c := (-16701 / 100000)) (m := (12711 / 200000)) (h := (703 / 200000)) (t := (6 / 125)) (s₁ := (197 / 500)) (s₂ := (21 / 50))
    (k₁ := (983 / 10)) (k₂ := 101) (K := 5017) (C := 1283) (d := (2479 / 20)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q1_37 : ∀ b ∈ Icc ((6707 / 100000) : ℝ) (3747 / 50000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-5579 / 1000)) (c := (-19511 / 100000)) (m := (14201 / 200000)) (h := (787 / 200000)) (t := (1 / 25)) (s₁ := (333 / 1000)) (s₂ := (44 / 125))
    (k₁ := (374 / 5)) (k₂ := (382 / 5)) (K := 3840) (C := (3407 / 5)) (d := (9619 / 100)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q1_38 : ∀ b ∈ Icc ((3747 / 50000) : ℝ) (8281 / 100000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-647 / 125)) (c := (-22529 / 100000)) (m := (631 / 8000)) (h := (787 / 200000)) (t := (4 / 125)) (s₁ := (271 / 1000)) (s₂ := (283 / 1000))
    (k₁ := (603 / 10)) (k₂ := (308 / 5)) (K := 2991) (C := (811 / 2)) (d := (731 / 10)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q1_39 : ∀ b ∈ Icc ((8281 / 100000) : ℝ) (9383 / 100000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-947 / 200)) (c := (-6553 / 25000)) (m := (276 / 3125)) (h := (551 / 100000)) (t := (53 / 1000)) (s₁ := (449 / 1000)) (s₂ := (483 / 1000))
    (k₁ := (361 / 5)) (k₂ := (372 / 5)) (K := 2411) (C := (3427 / 5)) (d := (51459 / 1000)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q1_40 : ∀ b ∈ Icc ((9383 / 100000) : ℝ) (1037 / 10000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-537 / 125)) (c := (-6063 / 20000)) (m := (19753 / 200000)) (h := (987 / 200000)) (t := (37 / 1000)) (s₁ := (161 / 500)) (s₂ := (17 / 50))
    (k₁ := (288 / 5)) (k₂ := (591 / 10)) (K := 1814) (C := (1773 / 5)) (d := (1653 / 50)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q1_41 : ∀ b ∈ Icc ((1037 / 10000) : ℝ) (11357 / 100000), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-3921 / 1000)) (c := (-34201 / 100000)) (m := (21727 / 200000)) (h := (987 / 200000)) (t := (7 / 200)) (s₁ := (311 / 1000)) (s₂ := (327 / 1000))
    (k₁ := (551 / 10)) (k₂ := (113 / 2)) (K := 1447) (C := (1504 / 5)) (d := (9777 / 500)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q1_42 : ∀ b ∈ Icc ((11357 / 100000) : ℝ) (3 / 25), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-3637 / 1000)) (c := (-187 / 500)) (m := (23357 / 200000)) (h := (643 / 200000)) (t := (3 / 200)) (s₁ := (137 / 1000)) (s₂ := (7 / 50))
    (k₁ := (357 / 10)) (k₂ := (363 / 10)) (K := 1146) (C := (1227 / 10)) (d := (5279 / 500)) (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (Or.inl (by at_mid)) (by on_all) (by on_band) (by norm_num)
  norm_num at h ⊢
  exact h

/-- No peak on these. -/
lemma quiet1 : ∀ b ∈ Icc ((1 / 100) : ℝ) (3 / 25), ∀ T, Flat b T → NoTop b T := by
  intro b hb T hF
  rcases le_or_gt b (1033 / 100000) with h0 | h0
  · exact absurd hF (q1_01 b ⟨hb.1, h0⟩ T)
  rcases le_or_gt b (533 / 50000) with h1 | h1
  · exact absurd hF (q1_02 b ⟨h0.le, h1⟩ T)
  rcases le_or_gt b (1103 / 100000) with h2 | h2
  · exact absurd hF (q1_03 b ⟨h1.le, h2⟩ T)
  rcases le_or_gt b (57 / 5000) with h3 | h3
  · exact absurd hF (q1_04 b ⟨h2.le, h3⟩ T)
  rcases le_or_gt b (591 / 50000) with h4 | h4
  · exact absurd hF (q1_05 b ⟨h3.le, h4⟩ T)
  rcases le_or_gt b (153 / 12500) with h5 | h5
  · exact absurd hF (q1_06 b ⟨h4.le, h5⟩ T)
  rcases le_or_gt b (1271 / 100000) with h6 | h6
  · exact absurd hF (q1_07 b ⟨h5.le, h6⟩ T)
  rcases le_or_gt b (659 / 50000) with h7 | h7
  · exact absurd hF (q1_08 b ⟨h6.le, h7⟩ T)
  rcases le_or_gt b (1371 / 100000) with h8 | h8
  · exact absurd hF (q1_09 b ⟨h7.le, h8⟩ T)
  rcases le_or_gt b (89 / 6250) with h9 | h9
  · exact absurd hF (q1_10 b ⟨h8.le, h9⟩ T)
  rcases le_or_gt b (1483 / 100000) with h10 | h10
  · exact absurd hF (q1_11 b ⟨h9.le, h10⟩ T)
  rcases le_or_gt b (771 / 50000) with h11 | h11
  · exact absurd hF (q1_12 b ⟨h10.le, h11⟩ T)
  rcases le_or_gt b (201 / 12500) with h12 | h12
  · exact absurd hF (q1_13 b ⟨h11.le, h12⟩ T)
  rcases le_or_gt b (837 / 50000) with h13 | h13
  · exact absurd hF (q1_14 b ⟨h12.le, h13⟩ T)
  rcases le_or_gt b (437 / 25000) with h14 | h14
  · exact absurd hF (q1_15 b ⟨h13.le, h14⟩ T)
  rcases le_or_gt b (911 / 50000) with h15 | h15
  · exact absurd hF (q1_16 b ⟨h14.le, h15⟩ T)
  rcases le_or_gt b (381 / 20000) with h16 | h16
  · exact absurd hF (q1_17 b ⟨h15.le, h16⟩ T)
  rcases le_or_gt b (497 / 25000) with h17 | h17
  · exact absurd hF (q1_18 b ⟨h16.le, h17⟩ T)
  rcases le_or_gt b (2081 / 100000) with h18 | h18
  · exact absurd hF (q1_19 b ⟨h17.le, h18⟩ T)
  rcases le_or_gt b (1087 / 50000) with h19 | h19
  · exact absurd hF (q1_20 b ⟨h18.le, h19⟩ T)
  rcases le_or_gt b (1139 / 50000) with h20 | h20
  · exact absurd hF (q1_21 b ⟨h19.le, h20⟩ T)
  rcases le_or_gt b (1191 / 50000) with h21 | h21
  · exact absurd hF (q1_22 b ⟨h20.le, h21⟩ T)
  rcases le_or_gt b (79 / 3125) with h22 | h22
  · exact absurd hF (q1_23 b ⟨h21.le, h22⟩ T)
  rcases le_or_gt b (2691 / 100000) with h23 | h23
  · exact absurd hF (q1_24 b ⟨h22.le, h23⟩ T)
  rcases le_or_gt b (1427 / 50000) with h24 | h24
  · exact absurd hF (q1_25 b ⟨h23.le, h24⟩ T)
  rcases le_or_gt b (759 / 25000) with h25 | h25
  · exact absurd hF (q1_26 b ⟨h24.le, h25⟩ T)
  rcases le_or_gt b (1609 / 50000) with h26 | h26
  · exact absurd hF (q1_27 b ⟨h25.le, h26⟩ T)
  rcases le_or_gt b (1711 / 50000) with h27 | h27
  · exact absurd hF (q1_28 b ⟨h26.le, h27⟩ T)
  rcases le_or_gt b (1813 / 50000) with h28 | h28
  · exact absurd hF (q1_29 b ⟨h27.le, h28⟩ T)
  rcases le_or_gt b (489 / 12500) with h29 | h29
  · exact absurd hF (q1_30 b ⟨h28.le, h29⟩ T)
  rcases le_or_gt b (529 / 12500) with h30 | h30
  · exact absurd hF (q1_31 b ⟨h29.le, h30⟩ T)
  rcases le_or_gt b (569 / 12500) with h31 | h31
  · exact absurd hF (q1_32 b ⟨h30.le, h31⟩ T)
  rcases le_or_gt b (1 / 20) with h32 | h32
  · exact absurd hF (q1_33 b ⟨h31.le, h32⟩ T)
  rcases le_or_gt b (2751 / 50000) with h33 | h33
  · exact absurd hF (q1_34 b ⟨h32.le, h33⟩ T)
  rcases le_or_gt b (1501 / 25000) with h34 | h34
  · exact absurd hF (q1_35 b ⟨h33.le, h34⟩ T)
  rcases le_or_gt b (6707 / 100000) with h35 | h35
  · exact absurd hF (q1_36 b ⟨h34.le, h35⟩ T)
  rcases le_or_gt b (3747 / 50000) with h36 | h36
  · exact absurd hF (q1_37 b ⟨h35.le, h36⟩ T)
  rcases le_or_gt b (8281 / 100000) with h37 | h37
  · exact absurd hF (q1_38 b ⟨h36.le, h37⟩ T)
  rcases le_or_gt b (9383 / 100000) with h38 | h38
  · exact absurd hF (q1_39 b ⟨h37.le, h38⟩ T)
  rcases le_or_gt b (1037 / 10000) with h39 | h39
  · exact absurd hF (q1_40 b ⟨h38.le, h39⟩ T)
  rcases le_or_gt b (11357 / 100000) with h40 | h40
  · exact absurd hF (q1_41 b ⟨h39.le, h40⟩ T)
  exact absurd hF (q1_42 b ⟨h40.le, hb.2⟩ T)

lemma z1_1 : ∀ b ∈ Icc ((3 / 25) : ℝ) (12147 / 100000), (0 < rateSlopeOn ((-407 / 125) : ℝ) ((-21037 / 50000) - (3 / 1000)) b ∧ rateSlopeOn ((-407 / 125) : ℝ) ((-21037 / 50000) + (3 / 1000)) b < 0) ∧
    ∀ u ∈ Icc (-(3 / 1000) : ℝ) (3 / 1000), lineBend ((-407 / 125) : ℝ) ((-21037 / 50000) + u) b < 0 ∧
      rateSlopeMoves ((-407 / 125) : ℝ) ((-21037 / 50000) + u) b ^ 2 < lineBend ((-407 / 125) : ℝ) ((-21037 / 50000) + u) b * rateBends ((-407 / 125) : ℝ) ((-21037 / 50000) + u) b := by
  intro b hb
  refine ⟨edges (p := (-407 / 125)) (c := (-21037 / 50000)) (m := (24147 / 200000)) (h := (147 / 200000)) (t := (3 / 1000)) (s₁ := (373 / 10000)) (s₂ := (187 / 10000))
    (k₁ := (113 / 10)) (k₂ := (57 / 5))
    (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (by norm_num at hb ⊢; exact hb), fun u hu => ?_⟩
  exact dips (A := 814) (E := (111 / 50)) (C := (279 / 10)) (by norm_num) (by norm_num) (by band_num) (by band_num) (by band_num) (by norm_num)

lemma z1_2 : ∀ b ∈ Icc ((12147 / 100000) : ℝ) (12323 / 100000), (0 < rateSlopeOn ((-407 / 125) : ℝ) ((-21037 / 50000) - (3 / 1000)) b ∧ rateSlopeOn ((-407 / 125) : ℝ) ((-21037 / 50000) + (3 / 1000)) b < 0) ∧
    ∀ u ∈ Icc (-(3 / 1000) : ℝ) (3 / 1000), lineBend ((-407 / 125) : ℝ) ((-21037 / 50000) + u) b < 0 ∧
      rateSlopeMoves ((-407 / 125) : ℝ) ((-21037 / 50000) + u) b ^ 2 < lineBend ((-407 / 125) : ℝ) ((-21037 / 50000) + u) b * rateBends ((-407 / 125) : ℝ) ((-21037 / 50000) + u) b := by
  intro b hb
  refine ⟨edges (p := (-407 / 125)) (c := (-21037 / 50000)) (m := (2447 / 20000)) (h := (11 / 12500)) (t := (3 / 1000)) (s₁ := (341 / 10000)) (s₂ := (111 / 5000))
    (k₁ := (25 / 2)) (k₂ := (63 / 5))
    (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (by norm_num at hb ⊢; exact hb), fun u hu => ?_⟩
  exact dips (A := 775) (E := (183 / 100)) (C := (289 / 10)) (by norm_num) (by norm_num) (by band_num) (by band_num) (by band_num) (by norm_num)

lemma z1_3 : ∀ b ∈ Icc ((12323 / 100000) : ℝ) (6267 / 50000), (0 < rateSlopeOn ((-407 / 125) : ℝ) ((-21037 / 50000) - (3 / 1000)) b ∧ rateSlopeOn ((-407 / 125) : ℝ) ((-21037 / 50000) + (3 / 1000)) b < 0) ∧
    ∀ u ∈ Icc (-(3 / 1000) : ℝ) (3 / 1000), lineBend ((-407 / 125) : ℝ) ((-21037 / 50000) + u) b < 0 ∧
      rateSlopeMoves ((-407 / 125) : ℝ) ((-21037 / 50000) + u) b ^ 2 < lineBend ((-407 / 125) : ℝ) ((-21037 / 50000) + u) b * rateBends ((-407 / 125) : ℝ) ((-21037 / 50000) + u) b := by
  intro b hb
  refine ⟨edges (p := (-407 / 125)) (c := (-21037 / 50000)) (m := (24857 / 200000)) (h := (211 / 200000)) (t := (3 / 1000)) (s₁ := (311 / 10000)) (s₂ := (127 / 5000))
    (k₁ := (69 / 5)) (k₂ := 14)
    (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (by norm_num at hb ⊢; exact hb), fun u hu => ?_⟩
  exact dips (A := 732) (E := (27 / 20)) (C := 30) (by norm_num) (by norm_num) (by band_num) (by band_num) (by band_num) (by norm_num)

lemma z1_4 : ∀ b ∈ Icc ((6267 / 50000) : ℝ) (12711 / 100000), (0 < rateSlopeOn ((-407 / 125) : ℝ) ((-21037 / 50000) - (3 / 1000)) b ∧ rateSlopeOn ((-407 / 125) : ℝ) ((-21037 / 50000) + (3 / 1000)) b < 0) ∧
    ∀ u ∈ Icc (-(3 / 1000) : ℝ) (3 / 1000), lineBend ((-407 / 125) : ℝ) ((-21037 / 50000) + u) b < 0 ∧
      rateSlopeMoves ((-407 / 125) : ℝ) ((-21037 / 50000) + u) b ^ 2 < lineBend ((-407 / 125) : ℝ) ((-21037 / 50000) + u) b * rateBends ((-407 / 125) : ℝ) ((-21037 / 50000) + u) b := by
  intro b hb
  refine ⟨edges (p := (-407 / 125)) (c := (-21037 / 50000)) (m := (5049 / 40000)) (h := (177 / 200000)) (t := (3 / 1000)) (s₁ := (293 / 10000)) (s₂ := (11 / 400))
    (k₁ := (111 / 10)) (k₂ := (56 / 5))
    (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (by norm_num at hb ⊢; exact hb), fun u hu => ?_⟩
  exact dips (A := 705) (E := (99 / 50)) (C := 27) (by norm_num) (by norm_num) (by band_num) (by band_num) (by band_num) (by norm_num)

lemma z1_5 : ∀ b ∈ Icc ((12711 / 100000) : ℝ) (12923 / 100000), (0 < rateSlopeOn ((-407 / 125) : ℝ) ((-21037 / 50000) - (3 / 1000)) b ∧ rateSlopeOn ((-407 / 125) : ℝ) ((-21037 / 50000) + (3 / 1000)) b < 0) ∧
    ∀ u ∈ Icc (-(3 / 1000) : ℝ) (3 / 1000), lineBend ((-407 / 125) : ℝ) ((-21037 / 50000) + u) b < 0 ∧
      rateSlopeMoves ((-407 / 125) : ℝ) ((-21037 / 50000) + u) b ^ 2 < lineBend ((-407 / 125) : ℝ) ((-21037 / 50000) + u) b * rateBends ((-407 / 125) : ℝ) ((-21037 / 50000) + u) b := by
  intro b hb
  refine ⟨edges (p := (-407 / 125)) (c := (-21037 / 50000)) (m := (12817 / 100000)) (h := (53 / 50000)) (t := (3 / 1000)) (s₁ := (57 / 2000)) (s₂ := (143 / 5000))
    (k₁ := (62 / 5)) (k₂ := (63 / 5))
    (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (by norm_num at hb ⊢; exact hb), fun u hu => ?_⟩
  exact dips (A := 665) (E := (151 / 100)) (C := (281 / 10)) (by norm_num) (by norm_num) (by band_num) (by band_num) (by band_num) (by norm_num)

lemma z1_6 : ∀ b ∈ Icc ((12923 / 100000) : ℝ) (13101 / 100000), (0 < rateSlopeOn ((-407 / 125) : ℝ) ((-21037 / 50000) - (3 / 1000)) b ∧ rateSlopeOn ((-407 / 125) : ℝ) ((-21037 / 50000) + (3 / 1000)) b < 0) ∧
    ∀ u ∈ Icc (-(3 / 1000) : ℝ) (3 / 1000), lineBend ((-407 / 125) : ℝ) ((-21037 / 50000) + u) b < 0 ∧
      rateSlopeMoves ((-407 / 125) : ℝ) ((-21037 / 50000) + u) b ^ 2 < lineBend ((-407 / 125) : ℝ) ((-21037 / 50000) + u) b * rateBends ((-407 / 125) : ℝ) ((-21037 / 50000) + u) b := by
  intro b hb
  refine ⟨edges (p := (-407 / 125)) (c := (-21037 / 50000)) (m := (3253 / 25000)) (h := (89 / 100000)) (t := (3 / 1000)) (s₁ := (18 / 625)) (s₂ := (57 / 2000))
    (k₁ := (53 / 5)) (k₂ := (52 / 5))
    (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (by norm_num at hb ⊢; exact hb), fun u hu => ?_⟩
  exact dips (A := 641) (E := (53 / 25)) (C := (127 / 5)) (by norm_num) (by norm_num) (by band_num) (by band_num) (by band_num) (by norm_num)

lemma z1_7 : ∀ b ∈ Icc ((13101 / 100000) : ℝ) (2663 / 20000), (0 < rateSlopeOn ((-407 / 125) : ℝ) ((-21037 / 50000) - (3 / 1000)) b ∧ rateSlopeOn ((-407 / 125) : ℝ) ((-21037 / 50000) + (3 / 1000)) b < 0) ∧
    ∀ u ∈ Icc (-(3 / 1000) : ℝ) (3 / 1000), lineBend ((-407 / 125) : ℝ) ((-21037 / 50000) + u) b < 0 ∧
      rateSlopeMoves ((-407 / 125) : ℝ) ((-21037 / 50000) + u) b ^ 2 < lineBend ((-407 / 125) : ℝ) ((-21037 / 50000) + u) b * rateBends ((-407 / 125) : ℝ) ((-21037 / 50000) + u) b := by
  intro b hb
  refine ⟨edges (p := (-407 / 125)) (c := (-21037 / 50000)) (m := (1651 / 12500)) (h := (107 / 100000)) (t := (3 / 1000)) (s₁ := (151 / 5000)) (s₂ := (137 / 5000))
    (k₁ := 13) (k₂ := (129 / 10))
    (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (by norm_num at hb ⊢; exact hb), fun u hu => ?_⟩
  exact dips (A := 603) (E := (41 / 25)) (C := (138 / 5)) (by norm_num) (by norm_num) (by band_num) (by band_num) (by band_num) (by norm_num)

lemma z1_8 : ∀ b ∈ Icc ((2663 / 20000) : ℝ) (2699 / 20000), (0 < rateSlopeOn ((-407 / 125) : ℝ) ((-21037 / 50000) - (3 / 1000)) b ∧ rateSlopeOn ((-407 / 125) : ℝ) ((-21037 / 50000) + (3 / 1000)) b < 0) ∧
    ∀ u ∈ Icc (-(3 / 1000) : ℝ) (3 / 1000), lineBend ((-407 / 125) : ℝ) ((-21037 / 50000) + u) b < 0 ∧
      rateSlopeMoves ((-407 / 125) : ℝ) ((-21037 / 50000) + u) b ^ 2 < lineBend ((-407 / 125) : ℝ) ((-21037 / 50000) + u) b * rateBends ((-407 / 125) : ℝ) ((-21037 / 50000) + u) b := by
  intro b hb
  refine ⟨edges (p := (-407 / 125)) (c := (-21037 / 50000)) (m := (2681 / 20000)) (h := (9 / 10000)) (t := (3 / 1000)) (s₁ := (327 / 10000)) (s₂ := (63 / 2500))
    (k₁ := (23 / 2)) (k₂ := (57 / 5))
    (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (by norm_num at hb ⊢; exact hb), fun u hu => ?_⟩
  exact dips (A := 581) (E := (9 / 4)) (C := (259 / 10)) (by norm_num) (by norm_num) (by band_num) (by band_num) (by band_num) (by norm_num)

lemma z1_9 : ∀ b ∈ Icc ((2699 / 20000) : ℝ) (137 / 1000), (0 < rateSlopeOn ((-407 / 125) : ℝ) ((-21037 / 50000) - (3 / 1000)) b ∧ rateSlopeOn ((-407 / 125) : ℝ) ((-21037 / 50000) + (3 / 1000)) b < 0) ∧
    ∀ u ∈ Icc (-(3 / 1000) : ℝ) (3 / 1000), lineBend ((-407 / 125) : ℝ) ((-21037 / 50000) + u) b < 0 ∧
      rateSlopeMoves ((-407 / 125) : ℝ) ((-21037 / 50000) + u) b ^ 2 < lineBend ((-407 / 125) : ℝ) ((-21037 / 50000) + u) b * rateBends ((-407 / 125) : ℝ) ((-21037 / 50000) + u) b := by
  intro b hb
  refine ⟨edges (p := (-407 / 125)) (c := (-21037 / 50000)) (m := (5439 / 40000)) (h := (41 / 40000)) (t := (3 / 1000)) (s₁ := (361 / 10000)) (s₂ := (11 / 500))
    (k₁ := (133 / 10)) (k₂ := (66 / 5))
    (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (by norm_num at hb ⊢; exact hb), fun u hu => ?_⟩
  exact dips (A := 549) (E := (97 / 50)) (C := (55 / 2)) (by norm_num) (by norm_num) (by band_num) (by band_num) (by band_num) (by norm_num)

/-- One peak at most on these. -/
lemma single1 {b b' T T' : ℝ} (hb : b ∈ Icc ((3 / 25) : ℝ) (137 / 1000)) (hb' : b' ∈ Icc ((3 / 25) : ℝ) (137 / 1000)) (h : Flat b T) (h' : Flat b' T') : b = b' ∧ T = T' := by
  have all : ∀ b ∈ Icc ((3 / 25) : ℝ) (137 / 1000), (0 < rateSlopeOn ((-407 / 125) : ℝ) ((-21037 / 50000) - (3 / 1000)) b ∧ rateSlopeOn ((-407 / 125) : ℝ) ((-21037 / 50000) + (3 / 1000)) b < 0) ∧
      ∀ u ∈ Icc (-(3 / 1000) : ℝ) (3 / 1000), lineBend ((-407 / 125) : ℝ) ((-21037 / 50000) + u) b < 0 ∧
        rateSlopeMoves ((-407 / 125) : ℝ) ((-21037 / 50000) + u) b ^ 2 < lineBend ((-407 / 125) : ℝ) ((-21037 / 50000) + u) b * rateBends ((-407 / 125) : ℝ) ((-21037 / 50000) + u) b := by
    intro b hb
    rcases le_or_gt b (12147 / 100000) with h0 | h0
    · exact z1_1 b ⟨hb.1, h0⟩
    rcases le_or_gt b (12323 / 100000) with h1 | h1
    · exact z1_2 b ⟨h0.le, h1⟩
    rcases le_or_gt b (6267 / 50000) with h2 | h2
    · exact z1_3 b ⟨h1.le, h2⟩
    rcases le_or_gt b (12711 / 100000) with h3 | h3
    · exact z1_4 b ⟨h2.le, h3⟩
    rcases le_or_gt b (12923 / 100000) with h4 | h4
    · exact z1_5 b ⟨h3.le, h4⟩
    rcases le_or_gt b (13101 / 100000) with h5 | h5
    · exact z1_6 b ⟨h4.le, h5⟩
    rcases le_or_gt b (2663 / 20000) with h6 | h6
    · exact z1_7 b ⟨h5.le, h6⟩
    rcases le_or_gt b (2699 / 20000) with h7 | h7
    · exact z1_8 b ⟨h6.le, h7⟩
    exact z1_9 b ⟨h7.le, hb.2⟩
  exact one_flat (convex_Icc _ _) (fun b hb => lt_of_lt_of_le (by norm_num) hb.1) (fun b hb => (all b hb).1) (fun b hb => (all b hb).2) hb hb' h h'

lemma z2_1 : ∀ b ∈ Icc ((22 / 25) : ℝ) (91 / 100), (0 < rateSlopeOn ((-15 / 4) : ℝ) ((7247 / 50000) - (1 / 100)) b ∧ rateSlopeOn ((-15 / 4) : ℝ) ((7247 / 50000) + (1 / 100)) b < 0) ∧
    ∀ u ∈ Icc (-(1 / 100) : ℝ) (1 / 100), lineBend ((-15 / 4) : ℝ) ((7247 / 50000) + u) b < 0 ∧
      rateSlopeMoves ((-15 / 4) : ℝ) ((7247 / 50000) + u) b ^ 2 < lineBend ((-15 / 4) : ℝ) ((7247 / 50000) + u) b * rateBends ((-15 / 4) : ℝ) ((7247 / 50000) + u) b := by
  intro b hb
  refine ⟨edges (p := (-15 / 4)) (c := (7247 / 50000)) (m := (179 / 200)) (h := (3 / 200)) (t := (1 / 100)) (s₁ := (323 / 1000)) (s₂ := (317 / 1000))
    (k₁ := (141 / 10)) (k₂ := 13)
    (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (by norm_num at hb ⊢; exact hb), fun u hu => ?_⟩
  exact dips (A := (51 / 2)) (E := 19) (C := (193 / 10)) (by norm_num) (by norm_num) (by band_num) (by band_num) (by band_num) (by norm_num)

lemma z2_2 : ∀ b ∈ Icc ((91 / 100) : ℝ) (93 / 100), (0 < rateSlopeOn ((-15 / 4) : ℝ) ((7247 / 50000) - (1 / 100)) b ∧ rateSlopeOn ((-15 / 4) : ℝ) ((7247 / 50000) + (1 / 100)) b < 0) ∧
    ∀ u ∈ Icc (-(1 / 100) : ℝ) (1 / 100), lineBend ((-15 / 4) : ℝ) ((7247 / 50000) + u) b < 0 ∧
      rateSlopeMoves ((-15 / 4) : ℝ) ((7247 / 50000) + u) b ^ 2 < lineBend ((-15 / 4) : ℝ) ((7247 / 50000) + u) b * rateBends ((-15 / 4) : ℝ) ((7247 / 50000) + u) b := by
  intro b hb
  refine ⟨edges (p := (-15 / 4)) (c := (7247 / 50000)) (m := (23 / 25)) (h := (1 / 100)) (t := (1 / 100)) (s₁ := (77 / 250)) (s₂ := (299 / 1000))
    (k₁ := (839 / 100)) (k₂ := (467 / 50))
    (by norm_num) (by at_mid) (by at_mid) (by on_all) (by on_all)
    (by norm_num) (by norm_num) (by norm_num at hb ⊢; exact hb), fun u hu => ?_⟩
  exact dips (A := (159 / 5)) (E := (102 / 5)) (C := (143 / 10)) (by norm_num) (by norm_num) (by band_num) (by band_num) (by band_num) (by norm_num)

/-- One peak at most on these. -/
lemma single2 {b b' T T' : ℝ} (hb : b ∈ Icc ((22 / 25) : ℝ) (93 / 100)) (hb' : b' ∈ Icc ((22 / 25) : ℝ) (93 / 100)) (h : Flat b T) (h' : Flat b' T') : b = b' ∧ T = T' := by
  have all : ∀ b ∈ Icc ((22 / 25) : ℝ) (93 / 100), (0 < rateSlopeOn ((-15 / 4) : ℝ) ((7247 / 50000) - (1 / 100)) b ∧ rateSlopeOn ((-15 / 4) : ℝ) ((7247 / 50000) + (1 / 100)) b < 0) ∧
      ∀ u ∈ Icc (-(1 / 100) : ℝ) (1 / 100), lineBend ((-15 / 4) : ℝ) ((7247 / 50000) + u) b < 0 ∧
        rateSlopeMoves ((-15 / 4) : ℝ) ((7247 / 50000) + u) b ^ 2 < lineBend ((-15 / 4) : ℝ) ((7247 / 50000) + u) b * rateBends ((-15 / 4) : ℝ) ((7247 / 50000) + u) b := by
    intro b hb
    rcases le_or_gt b (91 / 100) with h0 | h0
    · exact z2_1 b ⟨hb.1, h0⟩
    exact z2_2 b ⟨h0.le, hb.2⟩
  exact one_flat (convex_Icc _ _) (fun b hb => lt_of_lt_of_le (by norm_num) hb.1) (fun b hb => (all b hb).1) (fun b hb => (all b hb).2) hb hb' h h'

end Surpyval
