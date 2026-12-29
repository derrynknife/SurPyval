import SurpyvalProofs.GeneralBest
import SurpyvalProofs.GeneralLogConcave

/-!
# Failures and running units on a line of the parameters

A law with a strictly log-concave density on a log scale, rows whose place on it is `w = ℓ t + o`, linear in the parameters `t` but for a
known `o`, and the log of a scale `β t` added for each failure (or none, where the scale is known). `HasDirection` says that there is a way to
go on which no failure moves, no running row rises, and the scale or some running row gains. `g1_line_best_iff`: there is a highest point exactly
when there is none. `line_unique`, `line_no_other_peak`, `line_no_other_flat`: it is the only one, and there is no other peak and no other
place with a slope of 0. `g1_line_ceiling`: tangents at any places bound the whole.

It is used for `docs/proofs/repair.rst`, Theorems 1 and 2 (`RepairG1`), and is said of no page here.
-/

open Finset Real Filter Topology

namespace Surpyval.RepairLine

open GeneralBest GeneralLogConcave

/-! ## The law -/

section Law

variable {F g ψ : ℝ → ℝ}

/-- The slope of the log of the density is above 0 somewhere: else the density would not add up. -/
lemma exists_rise (h : LogConcaveLaw F g ψ) : ∃ z, 0 < ψ z := by
  by_contra hno
  push Not at hno
  have anti : Antitone g := antitone_of_deriv_nonpos (fun z => (h.slope z).differentiableAt) fun z => by
    rw [(h.slope z).deriv]; exact mul_nonpos_of_nonneg_of_nonpos (h.pos z).le (hno z)
  have grow : ∀ M : ℝ, 0 < M → M * g 0 ≤ 1 := fun M hM => by
    obtain ⟨c, hc, e⟩ := exists_hasDerivAt_eq_slope F g (show -M < 0 by linarith)
      (fun x _ => (h.density x).continuousAt.continuousWithinAt) fun x _ => h.density x
    have h1 := anti hc.2.le
    rw [e, le_div_iff₀ (by linarith)] at h1
    linarith [h.F_pos (-M), h.F_lt_one 0]
  have h0 := h.pos 0
  have := grow (2 / g 0) (by positivity)
  rw [div_mul_cancel₀ _ h0.ne'] at this
  linarith

/-- The log of the density falls at least as a line on both sides, ... -/
lemma density_falls (h : LogConcaveLaw F g ψ) : ∃ B > 0, ∃ C, ∀ w, log (g w) ≤ C - B * |w| := by
  obtain ⟨z₁, h1⟩ := exists_rise h
  obtain ⟨z₂, h2⟩ := exists_rise h.flip
  have tangent : ∀ z w, log (g w) ≤ log (g z) + ψ z * (w - z) := fun z w => by
    have d : HasDerivAt (fun t : ℝ => log (g (z + t • (w - z)))) (ψ z * (w - z)) 0 := by
      have e : HasDerivAt (fun t : ℝ => z + t • (w - z)) (w - z) 0 := by simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (w - z)).const_add z
      have d1 : HasDerivAt (fun z => log (g z)) (ψ z) (z + (0 : ℝ) • (w - z)) := by
        rw [zero_smul, add_zero]
        exact ((h.slope z).log (h.pos z).ne').congr_deriv (by have := (h.pos z).ne'; field_simp)
      exact d1.comp (0 : ℝ) e
    exact le_tangent h.log_density_concave (Set.mem_univ z) (Set.mem_univ w) d
  set B := min (ψ z₁) (-ψ (-z₂))
  have hB : 0 < B := lt_min h1 h2
  refine ⟨B, hB, max (log (g z₁) - ψ z₁ * z₁) (log (g (-z₂)) - ψ (-z₂) * -z₂), fun w => ?_⟩
  rcases le_total w 0 with hw | hw
  · rw [abs_of_nonpos hw]
    have h3 := mul_le_mul_of_nonneg_right (min_le_left (ψ z₁) (-ψ (-z₂))) (neg_nonneg.2 hw)
    linarith [tangent z₁ w, le_max_left (log (g z₁) - ψ z₁ * z₁) (log (g (-z₂)) - ψ (-z₂) * -z₂)]
  · rw [abs_of_nonneg hw]
    have h3 := mul_le_mul_of_nonneg_right (min_le_right (ψ z₁) (-ψ (-z₂))) hw
    linarith [tangent (-z₂) w, le_max_right (log (g z₁) - ψ z₁ * z₁) (log (g (-z₂)) - ψ (-z₂) * -z₂)]

lemma above_pos (h : LogConcaveLaw F g ψ) (w : ℝ) : 0 < 1 - F w := sub_pos.2 (h.F_lt_one w)

/-- ... and so does the log of the chance to be above, on the right. -/
lemma above_falls (h : LogConcaveLaw F g ψ) : ∃ B > 0, ∃ C, ∀ w, log (1 - F w) ≤ C - B * max w 0 := by
  have h0 := above_pos h 0
  refine ⟨g 0 / (1 - F 0), div_pos (h.pos 0) h0, 0, fun w => ?_⟩
  have neg : ∀ w, log (1 - F w) ≤ 0 := fun w => log_nonpos (above_pos h w).le (by linarith [h.F_pos w])
  rcases le_total w 0 with hw | hw
  · rw [max_eq_right hw]; simpa using neg w
  · rw [max_eq_left hw]
    have d : HasDerivAt (fun t : ℝ => log (1 - F (0 + t • (w - 0)))) (-(g 0 / (1 - F 0)) * w) 0 := by
      have e : HasDerivAt (fun t : ℝ => 0 + t • (w - 0)) w 0 := by simpa using (hasDerivAt_id (0 : ℝ)).mul_const w
      have d1 : HasDerivAt (fun z => log (1 - F z)) (-(g 0 / (1 - F 0))) (0 + (0 : ℝ) • (w - 0)) := by
        rw [zero_smul, add_zero]
        exact (((h.density 0).const_sub 1).log h0.ne').congr_deriv (by ring)
      exact d1.comp (0 : ℝ) e
    have := le_tangent h.log_above_concave (Set.mem_univ 0) (Set.mem_univ w) d
    linarith [neg 0]

lemma above_strictAnti (h : LogConcaveLaw F g ψ) : StrictAnti fun w => log (1 - F w) := fun _ w hlt =>
  log_lt_log (above_pos h w) (by linarith [h.strictMono hlt])

end Law

/-! ## The rows -/

variable {ι E : Type*} [Fintype ι] [NormedAddCommGroup E] [NormedSpace ℝ E] [FiniteDimensional ℝ E]

/-- Rows on a line of the parameters. -/
structure Rows (ι E : Type*) [NormedAddCommGroup E] [NormedSpace ℝ E] where
  fail : ι → Bool
  /-- a row's place is `ℓ t + o` -/
  ℓ : ι → E →L[ℝ] ℝ
  o : ι → ℝ
  /-- the parameter whose log each failure adds -/
  β : E →L[ℝ] ℝ
  /-- whether it is known, and adds nothing -/
  known : Bool

/-- What is asked of them. -/
structure Rows.Legal (D : Rows ι E) : Prop where
  known_zero : D.known = true → D.β = 0
  some_fail : ∃ r, D.fail r = true
  /-- no direction leaves the scale and every row where they are -/
  span : ∀ e, D.β e = 0 → (∀ r, D.ℓ r e = 0) → e = 0

/-- The parameters: the scale above 0, if it is not known. -/
def Rows.Dom (D : Rows ι E) : Set E := {t | D.known = true ∨ 0 < D.β t}

/-- The log-likelihood, but for a constant. -/
noncomputable def lik (F g : ℝ → ℝ) (D : Rows ι E) (t : E) : ℝ :=
  ∑ r, if D.fail r then (if D.known then 0 else log (D.β t)) + log (g (D.ℓ r t + D.o r)) else log (1 - F (D.ℓ r t + D.o r))

/-- A direction as in Theorem 1 of repair.rst. -/
def HasDirection (D : Rows ι E) : Prop :=
  ∃ e, 0 ≤ D.β e ∧ (∀ r, D.fail r = true → D.ℓ r e = 0) ∧ (∀ r, D.fail r = false → D.ℓ r e ≤ 0) ∧
    (0 < D.β e ∨ ∃ r, D.fail r = false ∧ D.ℓ r e < 0)

variable {F g ψ : ℝ → ℝ} {D : Rows ι E}

omit [Fintype ι] [FiniteDimensional ℝ E] in
lemma dom_convex : Convex ℝ D.Dom := by
  intro x hx y hy a b ha hb hab
  rcases hx with h | hx
  · exact Or.inl h
  rcases hy with h | hy
  · exact Or.inl h
  refine Or.inr ?_
  rw [map_add, map_smul, map_smul, smul_eq_mul, smul_eq_mul]
  rcases ha.eq_or_lt with rfl | ha
  · obtain rfl : b = 1 := by linarith
    simpa using hy
  · exact add_pos_of_pos_of_nonneg (mul_pos ha hx) (mul_nonneg hb hy.le)

omit [Fintype ι] [FiniteDimensional ℝ E] in
lemma dom_open : IsOpen D.Dom := by
  by_cases h : D.known = true
  · have : D.Dom = Set.univ := Set.eq_univ_of_forall fun t => Or.inl h
    rw [this]; exact isOpen_univ
  · have : D.Dom = {t | 0 < D.β t} := Set.ext fun t => ⟨fun ht => ht.resolve_left h, Or.inr⟩
    rw [this]; exact isOpen_lt continuous_const D.β.continuous

omit [FiniteDimensional ℝ E] in
/-- The log-likelihood is strictly concave. -/
theorem lik_strictConcave (h : LogConcaveLaw F g ψ) (hs : StrictAnti ψ) (hD : D.Legal) : StrictConcaveOn ℝ D.Dom (lik F g D) := by
  refine ⟨dom_convex, fun x hx y hy hne a b ha hb hab => ?_⟩
  set d := h.log_density_strictConcave hs
  set k := h.log_above_strictConcave hs
  have place : ∀ r, D.ℓ r (a • x + b • y) + D.o r = a • (D.ℓ r x + D.o r) + b • (D.ℓ r y + D.o r) := fun r => by
    simp only [map_add, map_smul, smul_eq_mul]
    linear_combination (-(D.o r)) * hab
  -- the log of the scale
  have scale : D.known = false → a • log (D.β x) + b • log (D.β y) ≤ log (D.β (a • x + b • y)) ∧
      (D.β x ≠ D.β y → a • log (D.β x) + b • log (D.β y) < log (D.β (a • x + b • y))) := fun hk => by
    have h1 : 0 < D.β x := hx.resolve_left (by simp [hk])
    have h2 : 0 < D.β y := hy.resolve_left (by simp [hk])
    rw [map_add, map_smul, map_smul]
    exact ⟨strictConcaveOn_log_Ioi.concaveOn.2 h1 h2 ha.le hb.le hab, fun hne => strictConcaveOn_log_Ioi.2 h1 h2 hne ha hb hab⟩
  -- one row, and when it is strictly above
  have row : ∀ r, a • (if D.fail r then (if D.known then 0 else log (D.β x)) + log (g (D.ℓ r x + D.o r)) else log (1 - F (D.ℓ r x + D.o r))) +
      b • (if D.fail r then (if D.known then 0 else log (D.β y)) + log (g (D.ℓ r y + D.o r)) else log (1 - F (D.ℓ r y + D.o r))) ≤
        (if D.fail r then (if D.known then 0 else log (D.β (a • x + b • y))) + log (g (D.ℓ r (a • x + b • y) + D.o r))
          else log (1 - F (D.ℓ r (a • x + b • y) + D.o r))) ∧
      (D.ℓ r x ≠ D.ℓ r y ∨ (D.fail r = true ∧ D.known = false ∧ D.β x ≠ D.β y) →
        a • (if D.fail r then (if D.known then 0 else log (D.β x)) + log (g (D.ℓ r x + D.o r)) else log (1 - F (D.ℓ r x + D.o r))) +
        b • (if D.fail r then (if D.known then 0 else log (D.β y)) + log (g (D.ℓ r y + D.o r)) else log (1 - F (D.ℓ r y + D.o r))) <
          (if D.fail r then (if D.known then 0 else log (D.β (a • x + b • y))) + log (g (D.ℓ r (a • x + b • y) + D.o r))
            else log (1 - F (D.ℓ r (a • x + b • y) + D.o r)))) := fun r => by
    rw [place r]
    have d1 := d.concaveOn.2 (Set.mem_univ (D.ℓ r x + D.o r)) (Set.mem_univ (D.ℓ r y + D.o r)) ha.le hb.le hab
    have k1 := k.concaveOn.2 (Set.mem_univ (D.ℓ r x + D.o r)) (Set.mem_univ (D.ℓ r y + D.o r)) ha.le hb.le hab
    have d2 : D.ℓ r x ≠ D.ℓ r y → _ := fun hne => d.2 (Set.mem_univ (D.ℓ r x + D.o r)) (Set.mem_univ (D.ℓ r y + D.o r))
      (fun e => hne (add_right_cancel e)) ha hb hab
    have k2 : D.ℓ r x ≠ D.ℓ r y → _ := fun hne => k.2 (Set.mem_univ (D.ℓ r x + D.o r)) (Set.mem_univ (D.ℓ r y + D.o r))
      (fun e => hne (add_right_cancel e)) ha hb hab
    simp only [smul_eq_mul] at d1 k1 d2 k2 scale ⊢
    cases hf : D.fail r
    · simp only [Bool.false_eq_true, ite_false, false_and, or_false]
      exact ⟨k1, k2⟩
    · cases hk : D.known
      · obtain ⟨s1, s2⟩ := scale hk
        simp only [ite_true, Bool.false_eq_true, ite_false, true_and]
        refine ⟨by linarith, fun h3 => ?_⟩
        rcases h3 with h3 | h3
        · linarith [d2 h3]
        · linarith [s2 h3]
      · simp only [ite_true, Bool.true_eq_false, false_and, and_false, or_false, zero_add]
        exact ⟨d1, d2⟩
  have strict : ∃ r, D.ℓ r x ≠ D.ℓ r y ∨ (D.fail r = true ∧ D.known = false ∧ D.β x ≠ D.β y) := by
    by_contra hno
    push Not at hno
    obtain ⟨r₀, hr₀⟩ := hD.some_fail
    have hβ : D.β x = D.β y := by
      cases hk : D.known
      · exact (hno r₀).2 hr₀ hk
      · rw [hD.known_zero hk]; rfl
    refine hne (sub_eq_zero.1 (hD.span (x - y) (by rw [map_sub, hβ, sub_self]) fun r => by rw [map_sub, (hno r).1, sub_self]))
  obtain ⟨r, hr⟩ := strict
  rw [lik, lik, lik, smul_sum, smul_sum, ← sum_add_distrib]
  exact sum_lt_sum (fun r _ => (row r).1) ⟨r, mem_univ r, (row r).2 hr⟩

/-! ## Far out -/

/-- What of a direction moves the likelihood. -/
noncomputable def moved (D : Rows ι E) (e : E) : ℝ :=
  max (-(D.β e)) 0 + ∑ r, if D.fail r then |D.ℓ r e| else max (D.ℓ r e) 0

omit [FiniteDimensional ℝ E] in
lemma moved_pos (hD : D.Legal) (hno : ¬HasDirection D) {e : E} (he : e ≠ 0) : 0 < moved D e := by
  have t0 : ∀ r, 0 ≤ if D.fail r then |D.ℓ r e| else max (D.ℓ r e) 0 := fun r => by split_ifs <;> simp
  have s0 := sum_nonneg fun r (_ : r ∈ (univ : Finset ι)) => t0 r
  refine lt_of_le_of_ne (add_nonneg (le_max_right _ _) s0) fun h0 => ?_
  have h1 : max (-(D.β e)) 0 = 0 := le_antisymm (by rw [moved] at h0; linarith) (le_max_right _ _)
  have h2 : ∑ r, (if D.fail r then |D.ℓ r e| else max (D.ℓ r e) 0) = 0 := by rw [moved, h1, zero_add] at h0; exact h0.symm
  have h3 := (sum_eq_zero_iff_of_nonneg fun r _ => t0 r).1 h2
  have b0 : 0 ≤ D.β e := by have := max_eq_right_iff.1 h1; linarith
  have f0 : ∀ r, D.fail r = true → D.ℓ r e = 0 := fun r hr => by
    have := h3 r (mem_univ r); rw [ite_eq_left hr] at this; exact abs_eq_zero.1 this
  have r0 : ∀ r, D.fail r = false → D.ℓ r e ≤ 0 := fun r hr => by
    have := h3 r (mem_univ r); rw [ite_eq_right (by simp [hr])] at this; exact max_eq_right_iff.1 this
  refine he (hD.span e ?_ fun r => ?_)
  · by_contra h4
    exact hno ⟨e, b0, f0, r0, Or.inl (lt_of_le_of_ne b0 (Ne.symm h4))⟩
  · cases hf : D.fail r
    · by_contra h4
      exact hno ⟨e, b0, f0, r0, Or.inr ⟨r, hf, lt_of_le_of_ne (r0 r hf) h4⟩⟩
    · exact f0 r hf

lemma exists_moved (hD : D.Legal) (hno : ¬HasDirection D) : ∃ κ > 0, ∀ e, κ * ‖e‖ ≤ moved D e := by
  have hc : Continuous (moved D) := by
    unfold moved
    refine Continuous.add (D.β.continuous.neg.max continuous_const) (continuous_finsetSum _ fun r _ => ?_)
    cases D.fail r
    · simpa using (D.ℓ r).continuous.max continuous_const
    · simpa using (D.ℓ r).continuous.abs
  have scale : ∀ c : ℝ, 0 ≤ c → ∀ e, moved D (c • e) = c * moved D e := fun c hc e => by
    rw [moved, moved, mul_add, mul_sum, mul_max_of_nonneg _ _ hc, mul_zero]
    simp only [map_smul, smul_eq_mul]
    congr 1
    · congr 1; ring
    · refine sum_congr rfl fun r _ => ?_
      split_ifs
      · rw [abs_mul, abs_of_nonneg hc]
      · rw [mul_max_of_nonneg _ _ hc, mul_zero]
  rcases (Metric.sphere (0 : E) 1).eq_empty_or_nonempty with he | hne
  · refine ⟨1, one_pos, fun e => ?_⟩
    rcases eq_or_ne e 0 with rfl | h0
    · simp [moved]
    · exact absurd (show ‖e‖⁻¹ • e ∈ Metric.sphere (0 : E) 1 by simp [norm_smul, h0]) (he ▸ Set.notMem_empty _)
  · obtain ⟨u, hu, hmin⟩ := (isCompact_sphere _ _).exists_isMinOn hne hc.continuousOn
    have u0 : u ≠ 0 := fun u0 => by simp [u0] at hu
    refine ⟨moved D u, moved_pos hD hno u0, fun e => ?_⟩
    rcases eq_or_ne e 0 with rfl | h0
    · simp [moved]
    · have h1 : moved D u ≤ moved D (‖e‖⁻¹ • e) := isMinOn_iff.1 hmin _ (by simp [norm_smul, h0])
      rw [scale _ (by positivity)] at h1
      have := norm_pos_iff.2 h0
      calc moved D u * ‖e‖ ≤ ‖e‖⁻¹ * moved D e * ‖e‖ := by gcongr
        _ = moved D e := by field_simp

/-- Without such a direction, the places as good as `M` are in a closed and bounded part of the parameters. -/
theorem line_bounded (h : LogConcaveLaw F g ψ) (hD : D.Legal) (hno : ¬HasDirection D) (M : ℝ) :
    ∃ R, ∃ ε > 0, ∀ t ∈ D.Dom, M ≤ lik F g D t → ‖t‖ ≤ R ∧ (D.known = false → ε ≤ D.β t) := by
  obtain ⟨κ, hκ, hfar⟩ := exists_moved hD hno
  obtain ⟨B₁, hB1, C₁, hC1⟩ := density_falls h
  obtain ⟨B₂, hB2, C₂, hC2⟩ := above_falls h
  set B := min B₁ B₂
  have hB : 0 < B := lt_min hB1 hB2
  obtain ⟨r₀, hr₀⟩ := hD.some_fail
  set N : ℝ := (#{r | D.fail r = true} : ℝ)
  have hN : 0 < N := by simp only [N]; exact_mod_cast card_pos.2 ⟨r₀, by simp [hr₀]⟩
  set O := ∑ r, |D.o r|
  set C := Fintype.card ι * (|C₁| + |C₂| + B * O)
  have hO : ∀ r, |D.o r| ≤ O := fun r => single_le_sum (f := fun r => |D.o r|) (fun r _ => abs_nonneg _) (mem_univ r)
  -- the rows take off what the direction moves
  have upper : ∀ t ∈ D.Dom, lik F g D t ≤ N * (if D.known then 0 else log (D.β t)) + C - B * κ * ‖t‖ := fun t ht => by
    have row : ∀ r, (if D.fail r then (if D.known then 0 else log (D.β t)) + log (g (D.ℓ r t + D.o r)) else log (1 - F (D.ℓ r t + D.o r))) ≤
        (if D.fail r = true then (if D.known then 0 else log (D.β t)) else 0) + (|C₁| + |C₂| + B * O) -
          B * (if D.fail r then |D.ℓ r t| else max (D.ℓ r t) 0) := fun r => by
      have hBO := mul_le_mul_of_nonneg_left (hO r) hB.le
      cases hf : D.fail r
      · simp only [Bool.false_eq_true, ite_false, zero_add]
        have h1 := hC2 (D.ℓ r t + D.o r)
        have h2 : max (D.ℓ r t) 0 ≤ max (D.ℓ r t + D.o r) 0 + |D.o r| := by
          refine max_le ?_ (add_nonneg (le_max_right _ _) (abs_nonneg _))
          linarith [le_max_left (D.ℓ r t + D.o r) 0, neg_abs_le (D.o r)]
        have h3 := mul_le_mul_of_nonneg_right (min_le_right B₁ B₂) (le_max_right (D.ℓ r t + D.o r) 0)
        have h4 := mul_le_mul_of_nonneg_left h2 hB.le
        linarith [le_abs_self C₂, abs_nonneg C₁]
      · simp only [ite_true]
        have h1 := hC1 (D.ℓ r t + D.o r)
        have h2 : |D.ℓ r t| ≤ |D.ℓ r t + D.o r| + |D.o r| := by
          have := abs_sub (D.ℓ r t + D.o r) (D.o r); rwa [add_sub_cancel_right] at this
        have h3 := mul_le_mul_of_nonneg_right (min_le_left B₁ B₂) (abs_nonneg (D.ℓ r t + D.o r))
        have h4 := mul_le_mul_of_nonneg_left h2 hB.le
        linarith [le_abs_self C₁, abs_nonneg C₂]
    have h1 := sum_le_sum fun r (_ : r ∈ (univ : Finset ι)) => row r
    rw [sum_sub_distrib, sum_add_distrib, ← mul_sum, sum_const, card_univ, nsmul_eq_mul, ← sum_filter, sum_const, nsmul_eq_mul] at h1
    have hβ : max (-(D.β t)) 0 = 0 := by
      refine max_eq_right (neg_nonpos.2 ?_)
      rcases ht with hk | hb
      · rw [hD.known_zero hk]; exact le_rfl
      · exact hb.le
    have h2 := hfar t
    rw [moved, hβ, zero_add] at h2
    have h3 := mul_le_mul_of_nonneg_left h2 hB.le
    rw [lik]
    linarith
  by_cases hk : D.known = true
  · refine ⟨(C - M) / (B * κ), 1, one_pos, fun t ht hM => ⟨?_, fun h => by simp [hk] at h⟩⟩
    have h1 := upper t ht
    rw [ite_eq_left hk, mul_zero, zero_add] at h1
    rw [le_div_iff₀ (by positivity)]
    linarith
  · -- the log of the scale rises more slowly than the rows fall
    set j := B * κ / (2 * N * (‖D.β‖ + 1))
    have hj : 0 < j := by positivity
    have slow : ∀ t ∈ D.Dom, log (D.β t) ≤ B * κ / (2 * N) * ‖t‖ + (-log j - 1) := fun t ht => by
      have hb : 0 < D.β t := ht.resolve_left hk
      have h1 := add_one_le_exp (log (D.β t) + log j)
      rw [exp_add, exp_log hb, exp_log hj] at h1
      have h2 : D.β t ≤ (‖D.β‖ + 1) * ‖t‖ := by
        have := (le_abs_self _).trans (D.β.le_opNorm t)
        nlinarith [norm_nonneg t]
      have h3 := mul_le_mul_of_nonneg_right h2 hj.le
      have h4 : (‖D.β‖ + 1) * ‖t‖ * j = B * κ / (2 * N) * ‖t‖ := by simp only [j]; field_simp
      linarith
    set R := (C + N * (-log j - 1) - M) / (B * κ / 2)
    refine ⟨R, exp ((M - C) / N), exp_pos _, fun t ht hM => ⟨?_, fun _ => ?_⟩⟩
    · have h1 := upper t ht
      rw [ite_eq_right hk] at h1
      have h2 := mul_le_mul_of_nonneg_left (slow t ht) hN.le
      have h3 : N * (B * κ / (2 * N) * ‖t‖) = B * κ / 2 * ‖t‖ := by field_simp
      rw [le_div_iff₀ (by positivity)]
      linarith
    · have hb : 0 < D.β t := ht.resolve_left hk
      have h1 := upper t ht
      rw [ite_eq_right hk] at h1
      rw [← le_log_iff_exp_le hb, div_le_iff₀ hN]
      have := mul_nonneg (mul_pos hB hκ).le (norm_nonneg t)
      linarith

omit [FiniteDimensional ℝ E] in
lemma lik_continuousOn (h : LogConcaveLaw F g ψ) : ContinuousOn (lik F g D) D.Dom := by
  have hg : Continuous g := continuous_iff_continuousAt.2 fun z => (h.slope z).continuousAt
  have hF : Continuous F := continuous_iff_continuousAt.2 fun z => (h.density z).continuousAt
  have cs : ContinuousOn (fun t => if D.known then (0 : ℝ) else log (D.β t)) D.Dom := by
    by_cases hk : D.known = true
    · have : (fun t => if D.known then (0 : ℝ) else log (D.β t)) = fun _ => 0 := by simp [hk]
      rw [this]; exact continuousOn_const
    · have : (fun t => if D.known then (0 : ℝ) else log (D.β t)) = fun t => log (D.β t) := by simp [hk]
      rw [this]; exact D.β.continuous.continuousOn.log fun t ht => (ht.resolve_left hk).ne'
  refine continuousOn_finsetSum _ fun r _ => ?_
  have c : Continuous fun t => D.ℓ r t + D.o r := by fun_prop
  cases D.fail r
  · simp only [Bool.false_eq_true, ite_false]
    exact ((continuous_const.sub (hF.comp c)).log fun t => (above_pos h _).ne').continuousOn
  · simp only [ite_true]
    exact cs.add ((hg.comp c).log fun t => (h.pos _).ne').continuousOn

/-- There is a highest place exactly when there is no direction as in `HasDirection`. -/
theorem g1_line_best_iff (h : LogConcaveLaw F g ψ) (hD : D.Legal) (hne : D.Dom.Nonempty) :
    (∃ t, Highest (lik F g D) D.Dom t) ↔ ¬HasDirection D := by
  constructor
  · rintro ⟨t, ht, hbest⟩ ⟨e, b0, f0, r0, hgain⟩
    have hin : t + e ∈ D.Dom := by
      rcases ht with hk | hb
      · exact Or.inl hk
      · exact Or.inr (by rw [map_add]; linarith)
    refine absurd (hbest _ hin) (not_le.2 ?_)
    have anti := above_strictAnti h
    have row : ∀ r, (if D.fail r then (if D.known then 0 else log (D.β t)) + log (g (D.ℓ r t + D.o r)) else log (1 - F (D.ℓ r t + D.o r))) ≤
        (if D.fail r then (if D.known then 0 else log (D.β (t + e))) + log (g (D.ℓ r (t + e) + D.o r))
          else log (1 - F (D.ℓ r (t + e) + D.o r))) := fun r => by
      cases hf : D.fail r
      · simp only [Bool.false_eq_true, ite_false]
        exact anti.antitone (by rw [map_add]; linarith [r0 r hf])
      · simp only [ite_true]
        rw [map_add (D.ℓ r), f0 r hf, add_zero]
        refine add_le_add_left ?_ _
        split_ifs with hk
        · exact le_rfl
        · exact log_le_log (ht.resolve_left hk) (by rw [map_add]; linarith)
    rcases hgain with hg | ⟨r, hf, hlt⟩
    · obtain ⟨r₀, hr₀⟩ := hD.some_fail
      have hk : ¬D.known = true := fun hk => by rw [hD.known_zero hk] at hg; exact absurd hg (lt_irrefl _)
      refine sum_lt_sum (fun r _ => row r) ⟨r₀, mem_univ _, ?_⟩
      rw [ite_eq_left hr₀, ite_eq_left hr₀, ite_eq_right hk, ite_eq_right hk, map_add (D.ℓ r₀), f0 r₀ hr₀, add_zero]
      exact add_lt_add_left (log_lt_log (ht.resolve_left hk) (by rw [map_add]; linarith)) _
    · refine sum_lt_sum (fun r _ => row r) ⟨r, mem_univ _, ?_⟩
      rw [ite_eq_right (by simp [hf]), ite_eq_right (by simp [hf])]
      exact anti (by rw [map_add]; linarith)
  · intro hno
    obtain ⟨t₀, ht₀⟩ := hne
    obtain ⟨R, ε, hε, hb⟩ := line_bounded h hD hno (lik F g D t₀)
    set K : Set E := Metric.closedBall 0 R ∩ {t | D.known = true ∨ ε ≤ D.β t}
    have hcl : IsClosed {t | D.known = true ∨ ε ≤ D.β t} := by
      by_cases hk : D.known = true
      · simp [hk]
      · have : {t | D.known = true ∨ ε ≤ D.β t} = {t | ε ≤ D.β t} := Set.ext fun t => ⟨fun h => h.resolve_left hk, Or.inr⟩
        rw [this]; exact isClosed_le continuous_const D.β.continuous
    have hKd : K ⊆ D.Dom := fun t ht => ht.2.imp id fun h => hε.trans_le h
    refine exists_highest_of_bounded ((isCompact_closedBall _ _).inter_right hcl) hKd ((lik_continuousOn h).mono hKd) ht₀ fun t ht hM => ?_
    obtain ⟨h1, h2⟩ := hb t ht hM
    refine ⟨by simpa using h1, ?_⟩
    cases hk : D.known
    · exact Or.inr (h2 hk)
    · exact Or.inl rfl

omit [FiniteDimensional ℝ E] in
/-- It is the only one, ... -/
theorem line_unique (h : LogConcaveLaw F g ψ) (hs : StrictAnti ψ) (hD : D.Legal) {t t' : E} (ht : Highest (lik F g D) D.Dom t)
    (ht' : Highest (lik F g D) D.Dom t') : t = t' := highest_unique (lik_strictConcave h hs hD) ht ht'

omit [FiniteDimensional ℝ E] in
/-- ... there is no other peak, ... -/
theorem line_no_other_peak (h : LogConcaveLaw F g ψ) (hs : StrictAnti ψ) (hD : D.Legal) {t : E} (ht : IsTopOf (lik F g D) D.Dom t) :
    Highest (lik F g D) D.Dom t := highest_of_top (lik_strictConcave h hs hD).concaveOn ht

omit [FiniteDimensional ℝ E] in
/-- ... and no other place with a slope of 0. -/
theorem line_no_other_flat (h : LogConcaveLaw F g ψ) (hs : StrictAnti ψ) (hD : D.Legal) {t : E} (ht : t ∈ D.Dom)
    (h0 : HasFDerivAt (lik F g D) (0 : E →L[ℝ] ℝ) t) : Highest (lik F g D) D.Dom t := by
  refine highest_of_flat (lik_strictConcave h hs hD).concaveOn ht fun y _ => ?_
  have e : HasDerivAt (fun s : ℝ => t + s • (y - t)) (y - t) 0 := by simpa using ((hasDerivAt_id (0 : ℝ)).smul_const (y - t)).const_add t
  have h1 : HasFDerivAt (lik F g D) (0 : E →L[ℝ] ℝ) (t + (0 : ℝ) • (y - t)) := by simpa using h0
  have h2 := h1.comp_hasDerivAt (0 : ℝ) e
  rw [show (0 : E →L[ℝ] ℝ) (y - t) = 0 from rfl] at h2
  exact h2

omit [FiniteDimensional ℝ E] in
/-- Tangents at places `t i` with weights whose slopes add up to 0 bound the whole. -/
theorem g1_line_ceiling (h : LogConcaveLaw F g ψ) (hs : StrictAnti ψ) (hD : D.Legal) {κ : Type*} (s : Finset κ) {ω : κ → ℝ} {t : κ → E}
    {m : κ → E →L[ℝ] ℝ} (hω : ∀ i ∈ s, 0 ≤ ω i) (h1 : ∑ i ∈ s, ω i = 1) (ht : ∀ i ∈ s, t i ∈ D.Dom)
    (hm : ∀ i ∈ s, HasFDerivAt (lik F g D) (m i) (t i)) (h0 : ∑ i ∈ s, ω i • m i = 0) {x : E} (hx : x ∈ D.Dom) :
    lik F g D x ≤ ∑ i ∈ s, ω i * (lik F g D (t i) - m i (t i)) := by
  have each : ∀ i ∈ s, lik F g D x ≤ lik F g D (t i) + m i (x - t i) := fun i hi => by
    refine le_tangent (lik_strictConcave h hs hD).concaveOn (ht i hi) hx ?_
    have e : HasDerivAt (fun s : ℝ => t i + s • (x - t i)) (x - t i) 0 := by
      simpa using ((hasDerivAt_id (0 : ℝ)).smul_const (x - t i)).const_add (t i)
    have h2 : HasFDerivAt (lik F g D) (m i) (t i + (0 : ℝ) • (x - t i)) := by simpa using hm i hi
    exact h2.comp_hasDerivAt (0 : ℝ) e
  have h2 := sum_le_sum fun i hi => mul_le_mul_of_nonneg_left (each i hi) (hω i hi)
  rw [← sum_mul, h1, one_mul] at h2
  refine h2.trans (le_of_eq ?_)
  have h3 : ∑ i ∈ s, ω i * m i x = 0 := by
    have := congrArg (fun f : E →L[ℝ] ℝ => f x) h0
    simpa using this
  have e : ∀ i ∈ s, ω i * (lik F g D (t i) + m i (x - t i)) = ω i * (lik F g D (t i) - m i (t i)) + ω i * m i x := fun i _ => by
    rw [map_sub]; ring
  rw [sum_congr rfl e, sum_add_distrib, h3, add_zero]

end Surpyval.RepairLine
