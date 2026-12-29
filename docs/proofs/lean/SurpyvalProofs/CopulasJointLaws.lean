import SurpyvalProofs.FirstPageMembers

/-!
# What Theorem 14 needs of the four laws

`docs/proofs/copulas.rst`, Theorem 14, steps 1 and 3. `side L z` is the smaller of the chances below and
above `z`. In the place of the logs of the page stand powers `p^(-ε)` for every `ε > 0`, which is all that
the page uses of them.
-/

open Real Set Filter Topology

namespace Surpyval.CopulasJoint

open FirstPageLaw FirstPageMembers

variable (L : Law)

/-- The smaller of the chances below and above. -/
noncomputable def side (z : ℝ) : ℝ := min (L.F z) (1 - L.F z)

lemma side_pos (z : ℝ) : 0 < side L z := lt_min (L.F_pos z) (by linarith [L.F_lt_one z])

lemma side_half (z : ℝ) : side L z ≤ 1 / 2 := by
  unfold side
  rcases le_total (L.F z) (1 / 2) with h | h
  · exact (min_le_left _ _).trans h
  · exact (min_le_right _ _).trans (by linarith)

lemma side_mirror (z : ℝ) : side L.mirror (-z) = side L z := by
  simp only [side, Law.mirror, neg_neg]
  rw [min_comm]; congr 1; ring

lemma mirror_F (z : ℝ) : L.mirror.F (-z) = 1 - L.F z := by simp [Law.mirror]
lemma mirror_φ (z : ℝ) : L.mirror.φ (-z) = L.φ z := by simp [Law.mirror, Law.φ]

/-- The median. -/
lemma median : ∃ m, L.F m = 1 / 2 := by
  obtain ⟨a, ha⟩ := (L.bot.eventually_lt_const (show (0 : ℝ) < 1 / 2 by norm_num)).exists
  obtain ⟨b, hb⟩ := (L.top.eventually_const_lt (show (1 / 2 : ℝ) < 1 by norm_num)).exists
  have hab : a ≤ b := (L.F_mono.lt_iff_lt.mp (ha.trans hb)).le
  obtain ⟨m, -, hm⟩ := intermediate_value_Icc hab L.continuous_F.continuousOn ⟨ha.le, hb.le⟩
  exact ⟨m, hm⟩

/-! ## Step 1 -/

/-- The density over the chance below falls: up to any point it is above a number. -/
lemma low_ratio (M : ℝ) : ∃ k > 0, ∀ z ≤ M, k * L.F z ≤ L.φ z := by
  have anti : Antitone fun z => L.φ z / L.F z := by
    refine antitone_of_hasDerivAt_nonpos (f' := fun z => (L.φ z * L.h' z * L.F z - L.φ z * L.φ z) / L.F z ^ 2)
      (fun z => (L.hasDeriv_φ z).fun_div (L.hasDeriv_F z) (L.F_pos z).ne') fun z => ?_
    refine div_nonpos_of_nonpos_of_nonneg ?_ (sq_nonneg _)
    have := mul_lt_mul_of_pos_left (L.rise_bot z) (L.φ_pos z)
    nlinarith
  refine ⟨L.φ M / L.F M, div_pos (L.φ_pos M) (L.F_pos M), fun z hz => ?_⟩
  have := anti hz
  exact (le_div_iff₀ (L.F_pos z)).mp this

/-- And over the chance above, from any point on. -/
lemma high_ratio (M : ℝ) : ∃ k > 0, ∀ z ≥ M, k * (1 - L.F z) ≤ L.φ z := by
  obtain ⟨k, k0, h⟩ := low_ratio L.mirror (-M)
  refine ⟨k, k0, fun z hz => ?_⟩
  have := h (-z) (by linarith)
  rwa [mirror_F, mirror_φ] at this

/-- `κ p ≤ φ`. -/
lemma side_le_dens : ∃ k > 0, ∀ z, k * side L z ≤ L.φ z := by
  obtain ⟨k, k0, h⟩ := low_ratio L 0
  obtain ⟨j, j0, h'⟩ := high_ratio L 0
  refine ⟨min k j, lt_min k0 j0, fun z => ?_⟩
  have p := (side_pos L z).le
  rcases le_total z 0 with hz | hz
  · exact (mul_le_mul (min_le_left _ _) (min_le_left _ _) p k0.le).trans (h z hz)
  · exact (mul_le_mul (min_le_right _ _) (min_le_right _ _) p j0.le).trans (h' z hz)

/-- `p ≤ A e^(-B |z|)`. -/
lemma side_tail : ∃ A > 0, ∃ B > 0, ∀ z, side L z ≤ A * exp (-(B * |z|)) := by
  obtain ⟨A, B, hA, hB, h⟩ := L.density_tails
  refine ⟨A / B, by positivity, B, hB, fun z => ?_⟩
  rcases le_total z 0 with hz | hz
  · rw [abs_of_nonpos hz]
    refine (min_le_left _ _).trans ((L.F_tail hB h hz).trans (le_of_eq ?_))
    ring_nf
  · rw [abs_of_nonneg hz]
    have := L.mirror.F_tail hB (A := A) (fun w => by simpa [Law.mirror, Law.φ] using h (-w))
      (show -z ≤ 0 by linarith)
    rw [mirror_F] at this
    refine (min_le_right _ _).trans (this.trans (le_of_eq ?_))
    ring_nf

/-- The other half of step 1: the density is at most any power below 1 of the chance on either side. -/
def Tame : Prop := ∀ e ∈ Ioo (0 : ℝ) 1, ∃ C > 0, ∀ z, L.φ z ≤ C * L.F z ^ (1 - e) ∧ L.φ z ≤ C * (1 - L.F z) ^ (1 - e)

variable {L}

lemma Tame.mirror (h : Tame L) : Tame L.mirror := fun e he => by
  obtain ⟨C, C0, hC⟩ := h e he
  refine ⟨C, C0, fun z => ?_⟩
  have := hC (-z)
  have f := mirror_F L (-z)
  have g := mirror_φ L (-z)
  rw [neg_neg] at f g
  rw [f, g, sub_sub_cancel]
  exact ⟨this.2, this.1⟩

lemma Tame.side (h : Tame L) {e : ℝ} (he : e ∈ Ioo (0 : ℝ) 1) :
    ∃ C > 0, ∀ z, L.φ z ≤ C * CopulasJoint.side L z ^ (1 - e) := by
  obtain ⟨C, C0, hC⟩ := h e he
  refine ⟨C, C0, fun z => ?_⟩
  unfold CopulasJoint.side
  rcases min_choice (L.F z) (1 - L.F z) with k | k <;> rw [k]
  · exact (hC z).1
  · exact (hC z).2

/-- It is enough to have it on the side where the chance is small. -/
lemma tame_of {L : Law} (low : ∀ e ∈ Ioo (0 : ℝ) 1, ∃ C > 0, ∃ M, ∀ z ≤ M, L.φ z ≤ C * L.F z ^ (1 - e))
    (high : ∀ e ∈ Ioo (0 : ℝ) 1, ∃ C > 0, ∃ M, ∀ z ≥ M, L.φ z ≤ C * (1 - L.F z) ^ (1 - e)) : Tame L := by
  obtain ⟨A, B, A0, B0, hA⟩ := L.density_tails
  have top : ∀ z, L.φ z ≤ A := fun z => (hA z).trans (by
    refine mul_le_of_le_one_right A0.le (exp_le_one_iff.mpr ?_)
    nlinarith [abs_nonneg z])
  intro e he
  have e1 : 0 < 1 - e := by linarith [he.2]
  obtain ⟨C, C0, M, h⟩ := low e he
  obtain ⟨D, D0, N, h'⟩ := high e he
  have a0 := rpow_pos_of_pos (L.F_pos M) (1 - e)
  have b1 : 0 < 1 - L.F N := by linarith [L.F_lt_one N]
  have b0 := rpow_pos_of_pos b1 (1 - e)
  refine ⟨max C (A / L.F M ^ (1 - e)) + max D (A / (1 - L.F N) ^ (1 - e)), by positivity, fun z => ⟨?_, ?_⟩⟩
  · have p := (rpow_pos_of_pos (L.F_pos z) (1 - e)).le
    have w : L.φ z ≤ max C (A / L.F M ^ (1 - e)) * L.F z ^ (1 - e) := by
      rcases le_total z M with hz | hz
      · exact (h z hz).trans (mul_le_mul_of_nonneg_right (le_max_left _ _) p)
      · refine (top z).trans ?_
        have mono := rpow_le_rpow (L.F_pos M).le (L.F_mono.monotone hz) e1.le
        calc A = A / L.F M ^ (1 - e) * L.F M ^ (1 - e) := by field_simp
          _ ≤ _ := mul_le_mul (le_max_right _ _) mono a0.le (by positivity)
    exact w.trans (mul_le_mul_of_nonneg_right (by linarith [D0.le.trans (le_max_left D (A / (1 - L.F N) ^ (1 - e)))]) p)
  · have p := (rpow_pos_of_pos (show 0 < 1 - L.F z by linarith [L.F_lt_one z]) (1 - e)).le
    have w : L.φ z ≤ max D (A / (1 - L.F N) ^ (1 - e)) * (1 - L.F z) ^ (1 - e) := by
      rcases le_total N z with hz | hz
      · exact (h' z hz).trans (mul_le_mul_of_nonneg_right (le_max_left _ _) p)
      · refine (top z).trans ?_
        have mono := rpow_le_rpow b1.le (sub_le_sub_left (L.F_mono.monotone hz) 1) e1.le
        calc A = A / (1 - L.F N) ^ (1 - e) * (1 - L.F N) ^ (1 - e) := by field_simp
          _ ≤ _ := mul_le_mul (le_max_right _ _) mono b0.le (by positivity)
    exact w.trans (mul_le_mul_of_nonneg_right (by linarith [C0.le.trans (le_max_left C (A / L.F M ^ (1 - e)))]) p)

/-- If the density is at most the chance times `1 + log (1 / chance)`, as on the page. -/
lemma power_of_log {e x : ℝ} (he : e ∈ Ioo (0 : ℝ) 1) (hx : 0 < x) (hx1 : x ≤ 1) :
    x * (1 + -log x) ≤ (1 + 1 / e) * x ^ (1 - e) := by
  have p := rpow_pos_of_pos hx (-e)
  have l : -log x ≤ 1 / e * x ^ (-e) := by
    have := log_le_sub_one_of_pos p
    rw [log_rpow hx] at this
    rw [one_div, ← div_eq_inv_mul, le_div_iff₀ he.1]; linarith
  have one : 1 ≤ x ^ (-e) := one_le_rpow_of_pos_of_le_one_of_nonpos hx hx1 (by linarith [he.1])
  have s : x ^ (1 - e) = x * x ^ (-e) := by rw [sub_eq_add_neg, rpow_add hx, rpow_one]
  rw [s]
  calc x * (1 + -log x) ≤ x * (x ^ (-e) + 1 / e * x ^ (-e)) := mul_le_mul_of_nonneg_left (by linarith) hx.le
    _ = _ := by ring

/-- The normal law's left tail: `φ z ≤ C F z^(1 - e)`. The chance below `z` holds the stretch of length 1
before it. -/
lemma normal_low (e : ℝ) (he : e ∈ Ioo (0 : ℝ) 1) :
    ∃ C > 0, ∀ z ≤ (0 : ℝ), normal.φ z ≤ C * normal.F z ^ (1 - e) := by
  -- `F z ≥ φ (z - 1)`
  have low : ∀ z ≤ (0 : ℝ), normal.φ (z - 1) ≤ normal.F z := fun z hz => by
    obtain ⟨c, hc, h⟩ := exists_hasDerivAt_eq_slope normal.F normal.φ (show z - 1 < z by linarith)
      normal.continuous_F.continuousOn fun x _ => normal.hasDeriv_F x
    rw [sub_sub_cancel, div_one] at h
    have mono : normal.φ (z - 1) ≤ normal.φ c := by
      refine exp_le_exp.mpr (sub_le_sub_right ?_ _)
      nlinarith [hc.1, hc.2]
    linarith [normal.F_pos (z - 1)]
  have e0 := he.1
  have e1 : 0 < 1 - e := by linarith [he.2]
  set K := log (√(2 * π)) with hK
  refine ⟨exp ((1 - e) * (1 / 2) + (1 - e) ^ 2 / (2 * e) - e * K), exp_pos _, fun z hz => ?_⟩
  have m := rpow_le_rpow (normal.φ_pos _).le (low z hz) e1.le
  refine le_trans ?_ (mul_le_mul_of_nonneg_left m (exp_pos _).le)
  have r : normal.φ (z - 1) ^ (1 - e) = exp ((-(z - 1) ^ 2 / 2 - K) * (1 - e)) := by
    rw [exp_mul]; rfl
  rw [r, ← exp_add]
  refine exp_le_exp.mpr ?_
  change -z ^ 2 / 2 - K ≤ _
  -- `e z²/2 + (1 - e) z + (1 - e)² / (2 e) ≥ 0`
  have sq : 0 ≤ (e * z + (1 - e)) ^ 2 / (2 * e) := by positivity
  have ex : (e * z + (1 - e)) ^ 2 / (2 * e) = e * z ^ 2 / 2 + (1 - e) * z + (1 - e) ^ 2 / (2 * e) := by
    field_simp; ring
  rw [ex] at sq
  nlinarith

lemma normal_sym (z : ℝ) : normal.F (-z) = 1 - normal.F z := by
  change area (-z) / allArea = 1 - area z / allArea
  rw [area_neg]; have := allArea_pos.ne'; field_simp

lemma normal_even (z : ℝ) : normal.φ (-z) = normal.φ z := by
  change exp (-(-z) ^ 2 / 2 - _) = exp (-z ^ 2 / 2 - _); rw [neg_sq]

theorem normal_tame : Tame normal := by
  refine tame_of (fun e he => ?_) fun e he => ?_
  · obtain ⟨C, C0, h⟩ := normal_low e he; exact ⟨C, C0, 0, h⟩
  · obtain ⟨C, C0, h⟩ := normal_low e he
    refine ⟨C, C0, 0, fun z hz => ?_⟩
    have := h (-z) (by linarith)
    rwa [normal_sym, normal_even] at this

lemma logistic_eq (z : ℝ) : logistic.F z = exp z / (1 + exp z) ∧ logistic.φ z = logistic.F z * (1 - logistic.F z) := by
  have p : 0 < 1 + exp z := by positivity
  have f : logistic.F z = exp z / (1 + exp z) := by
    change LS.logisF 0 1 z = _
    rw [LS.logisF]; simp only [sub_zero, div_one, exp_neg]
    have := exp_pos z
    field_simp; ring
  refine ⟨f, ?_⟩
  change exp (z - 2 * log (1 + exp z)) = _
  rw [f, exp_sub, two_mul, exp_add, exp_log p]
  field_simp; ring

theorem logistic_tame : Tame logistic := fun e he => by
  refine ⟨1, one_pos, fun z => ?_⟩
  have f0 := logistic.F_pos z
  have f1 := logistic.F_lt_one z
  have key : ∀ x : ℝ, 0 < x → x ≤ 1 → x ≤ x ^ (1 - e) := fun x h0 h1 => by
    nth_rewrite 1 [← rpow_one x]
    exact rpow_le_rpow_of_exponent_ge h0 h1 (by linarith [he.1])
  rw [(logistic_eq z).2, one_mul, one_mul]
  constructor
  · exact (mul_le_of_le_one_right f0.le (by linarith)).trans (key _ f0 f1.le)
  · exact (mul_le_of_le_one_left (by linarith) f1.le).trans (key _ (by linarith) (by linarith))

theorem smallest_tame : Tame smallest := by
  have φe : ∀ z, smallest.φ z = exp z * exp (-exp z) := fun z => by
    change exp (z - exp z) = _; rw [sub_eq_add_neg, exp_add]
  have Fe : ∀ z, smallest.F z = 1 - exp (-exp z) := fun z => rfl
  refine tame_of (fun e he => ⟨1, one_pos, 0, fun z _ => ?_⟩) fun e he => ⟨1 + 1 / e, by
    have := he.1; positivity, 0, fun z _ => ?_⟩
  · -- `x e^(-x) ≤ 1 - e^(-x)`
    have f0 := smallest.F_pos z
    have le : smallest.φ z ≤ smallest.F z := by
      rw [φe, Fe]
      have := add_one_le_exp (exp z)
      have q := exp_pos (-exp z)
      have o : exp (exp z) * exp (-exp z) = 1 := by rw [← exp_add]; simp
      nlinarith [mul_le_mul_of_nonneg_right this q.le]
    rw [one_mul]
    refine le.trans ?_
    nth_rewrite 1 [← rpow_one (smallest.F z)]
    exact rpow_le_rpow_of_exponent_ge f0 (smallest.F_lt_one z).le (by linarith [he.1])
  · have x0 := exp_pos (-exp z)
    have x1 : exp (-exp z) ≤ 1 := exp_le_one_iff.mpr (by linarith [exp_pos z])
    have := power_of_log he x0 x1
    rw [log_exp, neg_neg] at this
    rw [φe, Fe, sub_sub_cancel]
    nlinarith

theorem largest_tame : Tame largest := by
  have := smallest_tame.mirror
  intro e he
  obtain ⟨C, C0, h⟩ := this e he
  refine ⟨C, C0, fun z => ?_⟩
  have f : largest.F z = smallest.mirror.F z := by
    change exp (-exp (-z)) = 1 - (1 - exp (-exp (-z))); ring
  have g : largest.φ z = smallest.mirror.φ z := rfl
  rw [f, g]; exact h z

/-! ## Two places -/

variable (L)

/-- Both chances in the upper half: they differ by a share of the larger of the two chances above. -/
lemma gap_high (M : ℝ) : ∃ k > 0, ∀ z₁ z₂, M ≤ z₁ → z₁ < z₂ →
    k * (1 - L.F z₁) * min (z₂ - z₁) 1 ≤ L.F z₂ - L.F z₁ := by
  obtain ⟨j, j0, h⟩ := high_ratio L M
  -- `(1 - F) e^(j z)` falls
  have anti : ∀ z₁ z₂, M ≤ z₁ → z₁ ≤ z₂ → (1 - L.F z₂) * exp (j * z₂) ≤ (1 - L.F z₁) * exp (j * z₁) := by
    have : AntitoneOn (fun z => (1 - L.F z) * exp (j * z)) (Ici M) := by
      have d : ∀ z, HasDerivAt (fun z => (1 - L.F z) * exp (j * z))
          ((j * (1 - L.F z) - L.φ z) * exp (j * z)) z := fun z => by
        refine (((L.hasDeriv_F z).const_sub 1).fun_mul (((hasDerivAt_id z).const_mul j).exp)).congr_deriv ?_
        simp only [id]; ring
      refine antitoneOn_of_deriv_nonpos (convex_Ici M)
        (fun z _ => (d z).continuousAt.continuousWithinAt)
        (fun z _ => (d z).differentiableAt.differentiableWithinAt) fun z hz => ?_
      rw [interior_Ici] at hz
      rw [(d z).deriv]
      exact mul_nonpos_of_nonpos_of_nonneg (by linarith [h z (le_of_lt hz)]) (exp_pos _).le
    exact fun z₁ z₂ h1 h2 => this h1 (h1.trans h2) h2
  refine ⟨1 - exp (-j), by have := exp_lt_one_iff.mpr (neg_lt_zero.mpr j0); linarith, fun z₁ z₂ h1 h2 => ?_⟩
  have a := anti z₁ z₂ h1 h2.le
  have p1 : 0 < 1 - L.F z₁ := by linarith [L.F_lt_one z₁]
  have b : 1 - L.F z₂ ≤ (1 - L.F z₁) * exp (-(j * (z₂ - z₁))) := by
    have e : exp (-(j * (z₂ - z₁))) = exp (j * z₁) / exp (j * z₂) := by rw [← exp_sub]; congr 1; ring
    rw [e, mul_div_assoc', le_div_iff₀ (exp_pos _)]; exact a
  -- `1 - e^(-j x) ≥ (1 - e^(-j)) x` for `x ≤ 1`
  have c : (1 - exp (-j)) * min (z₂ - z₁) 1 ≤ 1 - exp (-(j * (z₂ - z₁))) := by
    set x := min (z₂ - z₁) 1 with hx
    have x0 : 0 ≤ x := le_min (by linarith) zero_le_one
    have x1 : x ≤ 1 := min_le_right _ _
    have cv := convexOn_exp.2 (mem_univ (-j)) (mem_univ 0) x0 (show 0 ≤ 1 - x by linarith) (by ring)
    simp only [smul_eq_mul, mul_zero, add_zero, exp_zero, mul_one] at cv
    have m : exp (-(j * (z₂ - z₁))) ≤ exp (x * -j) := exp_le_exp.mpr (by nlinarith [min_le_left (z₂ - z₁) 1])
    linarith
  nlinarith [mul_le_mul_of_nonneg_left c p1.le]

/-- A function that rises at least as fast as `k` between `z₁` and `z₁ + 1`. -/
lemma rise_from {T w : ℝ → ℝ} (hT : ∀ z, HasDerivAt T (w z) z) (mono : Monotone T) {k z₁ z₂ : ℝ}
    (h12 : z₁ < z₂) (h : ∀ z ∈ Icc z₁ (min z₂ (z₁ + 1)), k ≤ w z) :
    k * min (z₂ - z₁) 1 ≤ T z₂ - T z₁ := by
  have lt : z₁ < min z₂ (z₁ + 1) := lt_min h12 (by linarith)
  obtain ⟨c, hc, e⟩ := exists_hasDerivAt_eq_slope T w lt
    (fun x _ => (hT x).continuousAt.continuousWithinAt) fun x _ => hT x
  have l : min z₂ (z₁ + 1) - z₁ = min (z₂ - z₁) 1 := by
    rw [← min_sub_sub_right]; congr 1; ring
  have p : 0 < min (z₂ - z₁) 1 := lt_min (by linarith) one_pos
  rw [l, eq_div_iff p.ne'] at e
  have := mul_le_mul_of_nonneg_right (h c ⟨hc.1.le, hc.2.le⟩) p.le
  have := mono (min_le_left z₂ (z₁ + 1))
  linarith

/-- The same between `z₂ - 1` and `z₂`. -/
lemma rise_to {T w : ℝ → ℝ} (hT : ∀ z, HasDerivAt T (w z) z) (mono : Monotone T) {k z₁ z₂ : ℝ}
    (h12 : z₁ < z₂) (h : ∀ z ∈ Icc (max z₁ (z₂ - 1)) z₂, k ≤ w z) :
    k * min (z₂ - z₁) 1 ≤ T z₂ - T z₁ := by
  have lt : max z₁ (z₂ - 1) < z₂ := max_lt h12 (by linarith)
  obtain ⟨c, hc, e⟩ := exists_hasDerivAt_eq_slope T w lt
    (fun x _ => (hT x).continuousAt.continuousWithinAt) fun x _ => hT x
  have l : z₂ - max z₁ (z₂ - 1) = min (z₂ - z₁) 1 := by
    rcases le_total z₁ (z₂ - 1) with a | a
    · rw [max_eq_right a, min_eq_right (by linarith)]; ring
    · rw [max_eq_left a, min_eq_left (by linarith)]
  have p : 0 < min (z₂ - z₁) 1 := lt_min (by linarith) one_pos
  rw [l, eq_div_iff p.ne'] at e
  have := mul_le_mul_of_nonneg_right (h c ⟨hc.1.le, hc.2.le⟩) p.le
  have := mono (le_max_left z₁ (z₂ - 1))
  linarith

end Surpyval.CopulasJoint
