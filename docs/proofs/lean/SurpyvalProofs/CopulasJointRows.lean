import SurpyvalProofs.CopulasJointLaws

/-!
# Step 3 of Theorem 14: one row

`docs/proofs/copulas.rst`, Theorem 14. For each family the distance `δ` of the two probabilities and the
number `E` of the table of step 2, as functions of the two places `z₁`, `z₂`, and the bound of step 3:
`max (1, δ^(-r)) φ φ e^E ≤ C min (|z₁ - z₂|, 1)^(-r) (p₁ p₂)^κ` for every `0 ≤ r < 2`.
-/

open Real Set Filter Topology

namespace Surpyval.CopulasJoint

open FirstPageLaw FirstPageMembers

/-- The two densities times `e^E`. -/
noncomputable def weightOf (L : Law) (E : ℝ → ℝ → ℝ) (z₁ z₂ : ℝ) : ℝ := L.φ z₁ * L.φ z₂ * exp (E z₁ z₂)

/-- The product of the two smaller chances. -/
noncomputable def pairSide (L : Law) (z₁ z₂ : ℝ) : ℝ := side L z₁ * side L z₂

lemma pairSide_pos (L : Law) (z₁ z₂ : ℝ) : 0 < pairSide L z₁ z₂ := mul_pos (side_pos L _) (side_pos L _)

lemma pairSide_le (L : Law) (z₁ z₂ : ℝ) : pairSide L z₁ z₂ ≤ 1 := by
  have := side_half L z₁; have := side_half L z₂
  have := (side_pos L z₁).le; have := (side_pos L z₂).le
  unfold pairSide; nlinarith

/-- What is shown for each family, for `z₁ ≤ z₂`: one of two cases. -/
structure Raw (L : Law) (d E : ℝ → ℝ → ℝ) : Prop where
  symm : ∀ z₁ z₂, d z₁ z₂ = d z₂ z₁ ∧ E z₁ z₂ = E z₂ z₁
  cases : ∀ e ∈ Ioc (0 : ℝ) (1 / 4), ∃ c > 0, ∃ C > 0, ∀ z₁ z₂, z₁ ≤ z₂ →
    weightOf L E z₁ z₂ ≤ C * pairSide L z₁ z₂ ^ (1 / 4 : ℝ) ∧
    (z₁ < z₂ → (c * min (z₂ - z₁) 1 * pairSide L z₁ z₂ ^ (1 / 2 : ℝ) ≤ d z₁ z₂ ∧
        weightOf L E z₁ z₂ ≤ C * pairSide L z₁ z₂ ^ (1 - e)) ∨
      c * min (z₂ - z₁) 1 * pairSide L z₁ z₂ ^ (1 / 32 : ℝ) ≤ d z₁ z₂)

lemma combine {c C a b r M q d X k : ℝ} (hc : 0 < c) (hC : 0 < C) (hr : 0 ≤ r) (q0 : 0 < q) (q1 : q ≤ 1)
    (M0 : 0 < M) (hd : c * M * q ^ a ≤ d) (hX : X ≤ C * q ^ b) (hk : k ≤ b - r * a) :
    d ^ (-r) * X ≤ c ^ (-r) * C * M ^ (-r) * q ^ k := by
  have qa := rpow_pos_of_pos q0 a
  have D : 0 < c * M * q ^ a := by positivity
  have h1 : d ^ (-r) ≤ (c * M * q ^ a) ^ (-r) := rpow_le_rpow_of_nonpos D hd (by linarith)
  have h2 : (c * M * q ^ a) ^ (-r) = c ^ (-r) * M ^ (-r) * q ^ (a * -r) := by
    rw [mul_rpow (by positivity) qa.le, mul_rpow hc.le M0.le, ← rpow_mul q0.le]
  have pc := rpow_pos_of_pos hc (-r)
  have pM := rpow_pos_of_pos M0 (-r)
  have pq := rpow_pos_of_pos q0 (a * -r)
  have pd := rpow_pos_of_pos (D.trans_le hd) (-r)
  calc d ^ (-r) * X ≤ d ^ (-r) * (C * q ^ b) := mul_le_mul_of_nonneg_left hX pd.le
    _ ≤ c ^ (-r) * M ^ (-r) * q ^ (a * -r) * (C * q ^ b) := by
        rw [← h2]; exact mul_le_mul_of_nonneg_right h1 (by have := rpow_pos_of_pos q0 b; positivity)
    _ = c ^ (-r) * C * M ^ (-r) * q ^ (a * -r + b) := by rw [rpow_add q0]; ring
    _ ≤ _ := mul_le_mul_of_nonneg_left (rpow_le_rpow_of_exponent_ge q0 q1 (by linarith)) (by positivity)

/-- **Step 3** of Theorem 14, in the form that step 4 uses. -/
structure StepThree (L : Law) (d E : ℝ → ℝ → ℝ) : Prop where
  every : ∃ C > 0, ∃ k > 0, ∀ z₁ z₂, weightOf L E z₁ z₂ ≤ C * pairSide L z₁ z₂ ^ (k : ℝ)
  apart : ∀ r ∈ Ico (0 : ℝ) 2, ∃ C > 0, ∃ k > 0, ∀ z₁ z₂, z₁ ≠ z₂ → 0 < d z₁ z₂ ∧
    d z₁ z₂ ^ (-r) * weightOf L E z₁ z₂ ≤ C * min |z₁ - z₂| 1 ^ (-r) * pairSide L z₁ z₂ ^ (k : ℝ)

theorem Raw.three {L : Law} {d E : ℝ → ℝ → ℝ} (h : Raw L d E) : StepThree L d E := by
  have sw : ∀ z₁ z₂, weightOf L E z₁ z₂ = weightOf L E z₂ z₁ ∧ pairSide L z₁ z₂ = pairSide L z₂ z₁ := by
    intro z₁ z₂
    constructor
    · unfold weightOf; rw [(h.symm z₁ z₂).2]; ring
    · unfold pairSide; ring
  constructor
  · obtain ⟨c, -, C, C0, H⟩ := h.cases (1 / 4) ⟨by norm_num, le_rfl⟩
    refine ⟨C, C0, 1 / 4, by norm_num, fun z₁ z₂ => ?_⟩
    rcases le_total z₁ z₂ with k | k
    · exact (H z₁ z₂ k).1
    · rw [(sw z₁ z₂).1, (sw z₁ z₂).2]; exact (H z₂ z₁ k).1
  · intro r hr
    obtain ⟨c, c0, C, C0, H⟩ := h.cases ((2 - r) / 8) ⟨by linarith [hr.2], by linarith [hr.1]⟩
    refine ⟨c ^ (-r) * C, mul_pos (rpow_pos_of_pos c0 _) C0, (2 - r) / 16, by linarith [hr.2], ?_⟩
    have one : ∀ z₁ z₂, z₁ < z₂ → 0 < d z₁ z₂ ∧ d z₁ z₂ ^ (-r) * weightOf L E z₁ z₂
        ≤ c ^ (-r) * C * min (z₂ - z₁) 1 ^ (-r) * pairSide L z₁ z₂ ^ ((2 - r) / 16) := by
      intro z₁ z₂ k
      have q0 := pairSide_pos L z₁ z₂
      have q1 := pairSide_le L z₁ z₂
      have M0 : 0 < min (z₂ - z₁) 1 := lt_min (by linarith) one_pos
      obtain ⟨h1, h2⟩ := H z₁ z₂ k.le
      rcases h2 k with ⟨a, b⟩ | a
      · refine ⟨lt_of_lt_of_le ?_ a, combine c0 C0 hr.1 q0 q1 M0 a b ?_⟩
        · have := rpow_pos_of_pos q0 (1 / 2); positivity
        · nlinarith [hr.1, hr.2]
      · refine ⟨lt_of_lt_of_le ?_ a, combine c0 C0 hr.1 q0 q1 M0 a h1 ?_⟩
        · have := rpow_pos_of_pos q0 (1 / 32); positivity
        · nlinarith [hr.1, hr.2]
    intro z₁ z₂ hne
    rcases lt_or_gt_of_ne hne with k | k
    · rw [abs_sub_comm, abs_of_pos (by linarith)]; exact one z₁ z₂ k
    · rw [(sw z₁ z₂).1, (sw z₁ z₂).2, (h.symm z₁ z₂).1, abs_of_pos (by linarith)]; exact one z₂ z₁ k

/-! ## The Clayton -/

noncomputable def claytonD (L : Law) (z₁ z₂ : ℝ) : ℝ := |log (L.F z₁) - log (L.F z₂)|
noncomputable def claytonE (L : Law) (z₁ z₂ : ℝ) : ℝ := -log (max (L.F z₁) (L.F z₂))

/-- The larger of two numbers is at least the root of their product. -/
lemma root_le {x y : ℝ} (hx : 0 < x) (hy : 0 < y) (h : y ≤ x) : (x * y) ^ (1 / 2 : ℝ) ≤ x := by
  rw [← sqrt_eq_rpow, sqrt_le_left hx.le]; nlinarith

lemma quarter {x y e : ℝ} (hx : 0 < x) (hxy : x ≤ y) (hy : y ≤ 1) (he : 0 < e) (h4 : e ≤ 1 / 4) :
    x ^ (1 - e) * y ^ (-e) ≤ (x * y) ^ (1 / 4 : ℝ) := by
  have y0 : 0 < y := hx.trans_le hxy
  have a := rpow_pos_of_pos hx (1 - 2 * e)
  have b : x ^ e * y ^ (-e) ≤ 1 := by
    rw [rpow_neg y0.le, ← div_eq_mul_inv, div_le_one (rpow_pos_of_pos y0 e)]
    exact rpow_le_rpow hx.le hxy he.le
  calc x ^ (1 - e) * y ^ (-e) = x ^ (1 - 2 * e) * (x ^ e * y ^ (-e)) := by
        rw [← mul_assoc, ← rpow_add hx]; congr 2; ring
    _ ≤ x ^ (1 - 2 * e) * 1 := mul_le_mul_of_nonneg_left b a.le
    _ ≤ x ^ (1 / 2 : ℝ) := by
        rw [mul_one]; exact rpow_le_rpow_of_exponent_ge hx (hxy.trans hy) (by linarith)
    _ = x ^ (1 / 4 : ℝ) * x ^ (1 / 4 : ℝ) := by rw [← rpow_add hx]; norm_num
    _ ≤ x ^ (1 / 4 : ℝ) * y ^ (1 / 4 : ℝ) := mul_le_mul_of_nonneg_left
        (rpow_le_rpow hx.le hxy (by norm_num)) (rpow_pos_of_pos hx _).le
    _ = _ := (mul_rpow hx.le y0.le).symm

lemma dens_pair {L : Law} (h : Tame L) {e : ℝ} (he : e ∈ Ioc (0 : ℝ) (1 / 4)) :
    ∃ C > 0, ∀ z₁ z₂, L.φ z₁ * L.φ z₂ ≤ C * pairSide L z₁ z₂ ^ (1 - e) := by
  obtain ⟨C, C0, hC⟩ := h.side (e := e) ⟨he.1, by linarith [he.2]⟩
  refine ⟨C * C, by positivity, fun z₁ z₂ => ?_⟩
  have p1 := rpow_pos_of_pos (side_pos L z₁) (1 - e)
  calc L.φ z₁ * L.φ z₂ ≤ C * side L z₁ ^ (1 - e) * (C * side L z₂ ^ (1 - e)) :=
        mul_le_mul (hC z₁) (hC z₂) (L.φ_pos _).le (by positivity)
    _ = _ := by rw [pairSide, mul_rpow (side_pos L z₁).le (side_pos L z₂).le]; ring

lemma to_quarter {q e : ℝ} (q0 : 0 < q) (q1 : q ≤ 1) (he : e ≤ 1 / 4) : q ^ (1 - e) ≤ q ^ (1 / 4 : ℝ) :=
  rpow_le_rpow_of_exponent_ge q0 q1 (by linarith)

/-- `φ φ / max (u, v)` is at most a power of the product. -/
lemma over_larger {L : Law} (h : Tame L) {e : ℝ} (he : e ∈ Ioc (0 : ℝ) (1 / 4)) :
    ∃ C > 0, ∀ z₁ z₂, z₁ ≤ z₂ → L.φ z₁ * L.φ z₂ / L.F z₂ ≤ C * pairSide L z₁ z₂ ^ (1 / 4 : ℝ) := by
  obtain ⟨C, C0, hC⟩ := dens_pair h he
  obtain ⟨D, D0, hD⟩ := h e ⟨he.1, by linarith [he.2]⟩
  refine ⟨2 * C + D * D, by positivity, fun z₁ z₂ h12 => ?_⟩
  have q0 := pairSide_pos L z₁ z₂
  have P := rpow_pos_of_pos q0 (1 / 4)
  have f1 := L.F_pos z₁
  have f2 := L.F_pos z₂
  have m := L.F_mono.monotone h12
  rcases le_or_gt (1 / 2) (L.F z₂) with k | k
  · have a : L.φ z₁ * L.φ z₂ / L.F z₂ ≤ 2 * (L.φ z₁ * L.φ z₂) := by
      rw [div_le_iff₀ f2]; nlinarith [mul_pos (L.φ_pos z₁) (L.φ_pos z₂)]
    have b := (hC z₁ z₂).trans (mul_le_mul_of_nonneg_left (to_quarter q0 (pairSide_le L _ _) he.2) C0.le)
    nlinarith [mul_pos D0 D0]
  · have s1 : side L z₁ = L.F z₁ := min_eq_left (by linarith)
    have s2 : side L z₂ = L.F z₂ := min_eq_left (by linarith)
    have a1 := rpow_pos_of_pos f1 (1 - e)
    have a2 := rpow_pos_of_pos f2 (1 - e)
    have e2 : L.F z₂ ^ (1 - e) / L.F z₂ = L.F z₂ ^ (-e) := by
      rw [div_eq_iff f2.ne', ← rpow_add_one f2.ne']; congr 1; ring
    have := quarter f1 m (L.F_lt_one z₂).le he.1 he.2
    have DD := mul_pos D0 D0
    calc L.φ z₁ * L.φ z₂ / L.F z₂ ≤ D * L.F z₁ ^ (1 - e) * (D * L.F z₂ ^ (1 - e)) / L.F z₂ :=
          div_le_div_of_nonneg_right (mul_le_mul (hD z₁).1 (hD z₂).1 (L.φ_pos _).le (by positivity)) f2.le
      _ = D * D * (L.F z₁ ^ (1 - e) * (L.F z₂ ^ (1 - e) / L.F z₂)) := by ring
      _ ≤ D * D * pairSide L z₁ z₂ ^ (1 / 4 : ℝ) := by
          rw [e2, pairSide, s1, s2]; exact mul_le_mul_of_nonneg_left this DD.le
      _ ≤ _ := mul_le_mul_of_nonneg_right (by linarith) P.le

lemma expE {x : ℝ} (hx : 0 < x) : exp (-log x) = 1 / x := by rw [exp_neg, exp_log hx, one_div]

/-- Both in the upper half: the distance of the two chances themselves. -/
lemma upper_gap (L : Law) {m : ℝ} (hm : L.F m = 1 / 2) : ∃ k > 0, ∀ z₁ z₂, m ≤ z₁ → z₁ < z₂ →
    k * min (z₂ - z₁) 1 * pairSide L z₁ z₂ ^ (1 / 2 : ℝ) ≤ L.F z₂ - L.F z₁ := by
  obtain ⟨k, k0, h⟩ := gap_high L m
  refine ⟨k, k0, fun z₁ z₂ h1 h12 => le_trans ?_ (h z₁ z₂ h1 h12)⟩
  have m1 := L.F_mono.monotone h1
  have m2 := L.F_mono h12
  rw [hm] at m1
  have s1 : side L z₁ = 1 - L.F z₁ := min_eq_right (by linarith)
  have s2 : side L z₂ = 1 - L.F z₂ := min_eq_right (by linarith)
  have r := root_le (side_pos L z₁) (side_pos L z₂) (by rw [s1, s2]; linarith)
  have M0 : 0 ≤ min (z₂ - z₁) 1 := le_min (by linarith) zero_le_one
  rw [← pairSide] at r
  rw [← s1]
  calc k * min (z₂ - z₁) 1 * pairSide L z₁ z₂ ^ (1 / 2 : ℝ) ≤ k * min (z₂ - z₁) 1 * side L z₁ :=
        mul_le_mul_of_nonneg_left r (by positivity)
    _ = _ := by ring

theorem clayton_raw {L : Law} (h : Tame L) : Raw L (claytonD L) (claytonE L) := by
  refine ⟨fun z₁ z₂ => ⟨abs_sub_comm _ _, by unfold claytonE; rw [max_comm]⟩, fun e he => ?_⟩
  obtain ⟨m, hm⟩ := median L
  obtain ⟨C, C0, hC⟩ := dens_pair h he
  obtain ⟨D, D0, hD⟩ := over_larger h he
  obtain ⟨k, k0, hk⟩ := upper_gap L hm
  obtain ⟨j, j0, hj⟩ := low_ratio L (m + 1)
  refine ⟨min k j, lt_min k0 j0, 2 * C + D, by positivity, fun z₁ z₂ h12 => ?_⟩
  have q0 := pairSide_pos L z₁ z₂
  have q1 := pairSide_le L z₁ z₂
  have f1 := L.F_pos z₁
  have f2 := L.F_pos z₂
  have mo := L.F_mono.monotone h12
  have we : weightOf L (claytonE L) z₁ z₂ = L.φ z₁ * L.φ z₂ / L.F z₂ := by
    rw [weightOf, claytonE, max_eq_right mo, expE f2]; ring
  have P := rpow_pos_of_pos q0 (1 / 4)
  refine ⟨?_, fun lt => ?_⟩
  · rw [we]; refine (hD z₁ z₂ h12).trans (mul_le_mul_of_nonneg_right (by linarith) P.le)
  have M0 : 0 < min (z₂ - z₁) 1 := lt_min (by linarith) one_pos
  have dd : claytonD L z₁ z₂ = log (L.F z₂) - log (L.F z₁) := by
    rw [claytonD, abs_sub_comm, abs_of_nonneg (sub_nonneg.mpr (log_le_log f1 mo))]
  rcases le_total m z₁ with a | a
  · left
    have m1 := L.F_mono.monotone a
    rw [hm] at m1
    constructor
    · rw [dd]
      have l : L.F z₂ - L.F z₁ ≤ log (L.F z₂) - log (L.F z₁) := by
        have := log_le_sub_one_of_pos (div_pos f1 f2)
        rw [log_div f1.ne' f2.ne'] at this
        have : L.F z₂ - L.F z₁ ≤ 1 - L.F z₁ / L.F z₂ := by
          have t : 1 - L.F z₁ / L.F z₂ = (L.F z₂ - L.F z₁) / L.F z₂ := by field_simp
          rw [t, le_div_iff₀ f2]; nlinarith [L.F_lt_one z₂]
        linarith
      refine le_trans ?_ ((hk z₁ z₂ a lt).trans l)
      have := rpow_pos_of_pos q0 (1 / 2)
      exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right (min_le_left _ _) M0.le) this.le
    · rw [we]
      have := rpow_pos_of_pos q0 (1 - e)
      have b : L.φ z₁ * L.φ z₂ / L.F z₂ ≤ 2 * (L.φ z₁ * L.φ z₂) := by
        rw [div_le_iff₀ f2]; nlinarith [mul_pos (L.φ_pos z₁) (L.φ_pos z₂)]
      nlinarith [hC z₁ z₂]
  · right
    rw [dd]
    have d : ∀ z, HasDerivAt (fun z => log (L.F z)) (L.φ z / L.F z) z := fun z =>
      (L.hasDeriv_F z).log (L.F_pos z).ne'
    have mon : Monotone fun z => log (L.F z) := fun x y hxy => log_le_log (L.F_pos x) (L.F_mono.monotone hxy)
    have := rise_from (k := j) d mon lt fun z hz => by
      rw [le_div_iff₀ (L.F_pos z)]; exact hj z (by linarith [hz.2.trans (min_le_right z₂ (z₁ + 1))])
    refine le_trans ?_ this
    have r1 : pairSide L z₁ z₂ ^ (1 / 32 : ℝ) ≤ 1 := rpow_le_one q0.le q1 (by norm_num)
    have r0 := rpow_pos_of_pos q0 (1 / 32)
    calc _ ≤ j * min (z₂ - z₁) 1 * 1 := mul_le_mul (mul_le_mul_of_nonneg_right (min_le_right _ _) M0.le) r1
          r0.le (by positivity)
      _ = _ := mul_one _

/-! ## The Joe: the Clayton of the mirrored law -/

/-- `Raw` for a law from that for its mirror image. -/
theorem Raw.of_mirror {L : Law} {d E : ℝ → ℝ → ℝ} (h : Raw L.mirror d E) :
    Raw L (fun z₁ z₂ => d (-z₁) (-z₂)) fun z₁ z₂ => E (-z₁) (-z₂) := by
  refine ⟨fun z₁ z₂ => h.symm _ _, fun e he => ?_⟩
  obtain ⟨c, c0, C, C0, H⟩ := h.cases e he
  refine ⟨c, c0, C, C0, fun z₁ z₂ h12 => ?_⟩
  have w : weightOf L.mirror E (-z₂) (-z₁) = weightOf L (fun z₁ z₂ => E (-z₁) (-z₂)) z₁ z₂ := by
    simp only [weightOf, mirror_φ, (h.symm (-z₂) (-z₁)).2]; ring
  have q : pairSide L.mirror (-z₂) (-z₁) = pairSide L z₁ z₂ := by
    simp only [pairSide, side_mirror]; ring
  have s : -z₁ - -z₂ = z₂ - z₁ := by ring
  have := H (-z₂) (-z₁) (by linarith)
  rw [w, q, s, (h.symm (-z₂) (-z₁)).1] at this
  exact ⟨this.1, fun lt => this.2 (by linarith)⟩

/-! ## The Frank, `θ ≥ 0` -/

noncomputable def frankD (L : Law) (z₁ z₂ : ℝ) : ℝ := |L.F z₁ - L.F z₂|

theorem frank_raw {L : Law} (h : Tame L) : Raw L (frankD L) fun _ _ => 0 := by
  refine ⟨fun z₁ z₂ => ⟨abs_sub_comm _ _, rfl⟩, fun e he => ?_⟩
  obtain ⟨m, hm⟩ := median L
  obtain ⟨C, C0, hC⟩ := dens_pair h he
  obtain ⟨k, k0, hk⟩ := upper_gap L hm
  obtain ⟨k', k0', hk'⟩ := upper_gap L.mirror (m := -m) (by rw [mirror_F, hm]; norm_num)
  obtain ⟨m0, hm0, best⟩ := (isCompact_Icc (a := m - 1) (b := m + 1)).exists_isMinOn
    ⟨m, by linarith, by linarith⟩ L.continuous_φ.continuousOn
  set j := L.φ m0 with hj
  have j0 : 0 < j := L.φ_pos m0
  have low : ∀ z ∈ Icc (m - 1) (m + 1), j ≤ L.φ z := fun z hz => best hz
  refine ⟨min (min k k') j, lt_min (lt_min k0 k0') j0, C, C0, fun z₁ z₂ h12 => ?_⟩
  have q0 := pairSide_pos L z₁ z₂
  have q1 := pairSide_le L z₁ z₂
  have mo := L.F_mono.monotone h12
  have we : weightOf L (fun _ _ => 0) z₁ z₂ = L.φ z₁ * L.φ z₂ := by rw [weightOf, exp_zero, mul_one]
  refine ⟨?_, fun lt => ?_⟩
  · rw [we]; exact (hC z₁ z₂).trans (mul_le_mul_of_nonneg_left (to_quarter q0 q1 he.2) C0.le)
  have M0 : 0 < min (z₂ - z₁) 1 := lt_min (by linarith) one_pos
  have dd : frankD L z₁ z₂ = L.F z₂ - L.F z₁ := by
    rw [frankD, abs_sub_comm, abs_of_nonneg (by linarith)]
  have r2 := rpow_pos_of_pos q0 (1 / 2)
  rcases le_total m z₁ with a | a
  · left
    rw [dd, we]
    refine ⟨le_trans ?_ (hk z₁ z₂ a lt), hC z₁ z₂⟩
    exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right
      ((min_le_left _ _).trans (min_le_left _ _)) M0.le) r2.le
  rcases le_total z₂ m with b | b
  · left
    rw [dd, we]
    have := hk' (-z₂) (-z₁) (by linarith) (by linarith)
    have q : pairSide L.mirror (-z₂) (-z₁) = pairSide L z₁ z₂ := by simp only [pairSide, side_mirror]; ring
    rw [mirror_F, mirror_F, q, show -z₁ - -z₂ = z₂ - z₁ by ring] at this
    refine ⟨le_trans ?_ (this.trans (by linarith)), hC z₁ z₂⟩
    exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right
      ((min_le_left _ _).trans (min_le_right _ _)) M0.le) r2.le
  · right
    rw [dd]
    have base : j * min (z₂ - z₁) 1 ≤ L.F z₂ - L.F z₁ := by
      rcases le_total z₂ (m + 1) with c | c
      · exact rise_to L.hasDeriv_F L.F_mono.monotone lt fun z hz =>
          low z ⟨by linarith [(le_max_right z₁ (z₂ - 1)).trans hz.1], hz.2.trans c⟩
      · have := rise_from (k := j) (z₁ := m) (z₂ := z₂) L.hasDeriv_F L.F_mono.monotone (by linarith)
          fun z hz => low z ⟨by linarith [hz.1], hz.2.trans (min_le_right _ _)⟩
        rw [min_eq_right (by linarith), mul_one] at this
        have := L.F_mono.monotone a
        have := min_le_right (z₂ - z₁) 1
        nlinarith
    refine le_trans ?_ base
    have r1 : pairSide L z₁ z₂ ^ (1 / 32 : ℝ) ≤ 1 := rpow_le_one q0.le q1 (by norm_num)
    have r0 := rpow_pos_of_pos q0 (1 / 32)
    calc _ ≤ j * min (z₂ - z₁) 1 * 1 := mul_le_mul (mul_le_mul_of_nonneg_right (min_le_right _ _) M0.le) r1
          r0.le (by positivity)
      _ = _ := mul_one _

end Surpyval.CopulasJoint
