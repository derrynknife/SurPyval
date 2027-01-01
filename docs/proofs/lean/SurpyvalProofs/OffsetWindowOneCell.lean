import SurpyvalProofs.OffsetWindowSettled

/-!
# The best Weibull with an offset in windows: one cell with numbers

An example for Theorems 11d (a) and 11e (b) of `docs/proofs/offsets_mixtures.rst`, and `settled_cell`: all that they ask holds for a cell with two sides, and the ceiling is a number.

One unit failed at the age `-1`, in no window (`m = 0`, `u = 1`). The cell has `1/4 ≤ s ≤ 1/2` and `b = s + e`, `1 ≤ e ≤ 2`. With the plane `P = -b y(-1; s)` the function is `log x + log b - log (1 - s) - x`.
`cell_with_numbers` is the ceiling, `log (5/3) + 11/24`.
-/

open Real Set Filter Topology

namespace Surpyval.OffsetWindow.OneCell

/-- One unit that failed at `-1`, in no window. -/
noncomputable def rows : Fin 1 → WindowRow := fun _ => ⟨⊥, .exact (-1), ⊤, 1⟩

/-- The cell: `s` from `1/4` to `1/2`, and `b = s + e`, `e` from 1 to 2. -/
noncomputable def c : WindowCell := ⟨0, 1, Icc (1 / 4, 1) (1 / 2, 2), fun ω => ω.1 + ω.2, 1 / 4, ∅⟩

/-- No age is held. -/
def V : Fin 1 → Set ℝ := fun _ => ∅

lemma plain (i : Fin 1) : c.holding (V i) = c := rfl

/-- The plane. -/
noncomputable def P : ℝ × ℝ → ℝ := fun ω => -((ω.1 + ω.2) * farAge ω.1 (-1))

lemma inΩ {ω : ℝ × ℝ} (h : ω ∈ Icc ((1 / 4, 1) : ℝ × ℝ) (1 / 2, 2)) : 1 / 4 ≤ ω.1 ∧ ω.1 ≤ 1 / 2 ∧ 1 ≤ ω.2 ∧ ω.2 ≤ 2 := ⟨h.1.1, h.2.1, h.1.2, h.2.2⟩
lemma age (t : ℝ) : c.age t = t := by simp [WindowCell.age, c]
lemma good : c.Good := ⟨one_pos, convex_Icc _ _, contDiff_fst.add contDiff_snd, by norm_num [c], fun ω h => (inΩ h).1,
  fun ω h => by have := inΩ h; change 0 < ω.1 + ω.2; linarith, fun ω h => by have := inΩ h; change ω.1 ≤ ω.1 + ω.2; linarith⟩
lemma legal : ∀ i, (rows i).Legal := fun _ => ⟨one_pos, WithBot.bot_lt_coe _, le_top⟩
lemma ahead {ω : ℝ × ℝ} (h : ω ∈ Icc ((1 / 4, 1) : ℝ × ℝ) (1 / 2, 2)) : 0 < 1 + ω.1 * (-1) := by have := inΩ h; linarith
lemma fits : ∀ i, (c.holding (V i)).Fits (rows i) := fun _ _ _ ht => absurd ht WithTop.top_ne_coe
lemma clear : ∀ i, (c.holding (V i)).Clear (rows i) := fun _ t ht ⟨ω, hω, h⟩ => by
  rw [plain, age] at h
  rcases ht with h1 | h1 | h1 | ⟨q, h1⟩
  · exact absurd h1 WithBot.bot_ne_coe
  · obtain rfl := WithTop.coe_injective h1; exact absurd (ahead hω) (not_lt.mpr h)
  · exact absurd h1 WithTop.top_ne_coe
  · cases h1
lemma first : FirstKnown rows (-1) := ⟨fun _ => le_rfl, 0, rfl⟩

lemma gap : ¬ c.LeavesGap (⊥ : WithBot ℝ) (-1) := by rintro (h | ⟨t, h, -⟩) <;> exact h

lemma phi (ω : ℝ × ℝ) : (c.toSum V P rows).φ ω = log (ω.1 + ω.2) - log (1 - ω.1) := by
  have e := mul_farAge ω.1 (-1)
  have hV : ((-1 : ℝ)) ∉ c.V := fun h => h
  have hd : c.dens (-1) ω = log (ω.1 + ω.2) + ω.2 * farAge ω.1 (-1) := by
    unfold WindowCell.dens
    rw [ite_eq_right hV, age]
    change log (ω.1 + ω.2) + (ω.1 + ω.2 - ω.1) * _ = _
    ring
  have : (c.toSum V P rows).φ ω = 1 * (P ω + c.dens (-1) ω) := by
    change ∑ i : Fin 1, c.noScale P (rows i) ω = _
    rw [Fin.sum_univ_one]; rfl
  rw [this, hd, show 1 - ω.1 = 1 + ω.1 * (-1) by ring, ← e, P]
  ring

lemma zeta (j : Fin 1 × ScaleKind) {ω : ℝ × ℝ} (h : ω ∈ Icc ((1 / 4, 1) : ℝ × ℝ) (1 / 2, 2)) : (c.toSum V P rows).ζ j ω = 0 := by
  obtain ⟨i, k⟩ := j
  cases k with
  | alive =>
    have e : c.stretch (rows i) .alive = some (.zero, .own (-1)) := by simp [WindowCell.stretch, rows, gap]
    simp only [WindowCell.toSum, plain, e, WindowCell.val, age, sub_zero]
    rw [passPow_ahead _ (ahead h), log_exp]; simp [P, c]
  | found => rfl
  | window => rfl

lemma bend (ω : ℝ × ℝ) : (c.toSum V P rows).S ω = 1 + -exp ((c.toSum V P rows).ζ (0, .alive) ω) := by
  have e : c.stretch (rows 0) .alive = some (.zero, .own (-1)) := by simp [WindowCell.stretch, rows, gap]
  have e2 : c.stretch (rows 0) .found = none := rfl
  have e3 : c.stretch (rows 0) .window = none := rfl
  have hN : (c.toSum V P rows).N = 1 := by simp [WindowCell.toSum, exactCount, rows, WindowRow.exactWeight]
  have n1 : (c.toSum V P rows).n (0, .alive) = 1 := by simp only [WindowCell.toSum, plain, e]; rfl
  have n2 : (c.toSum V P rows).n (0, .found) = 0 := by simp only [WindowCell.toSum, plain, e2]
  have n3 : (c.toSum V P rows).n (0, .window) = 0 := by simp only [WindowCell.toSum, plain, e3]
  rw [CellSum.S, hN, Fintype.sum_prod_type, Fin.sum_univ_one, WindowCell.sum_kinds, n1, n2, n3]
  change 1 + (1 * -exp _ + 0 * _ + 0 * _) = _
  ring

lemma value {ω : ℝ × ℝ} (h : ω ∈ Icc ((1 / 4, 1) : ℝ × ℝ) (1 / 2, 2)) (x : ℝ) : (c.toSum V P rows).f ω x = log x + (log (ω.1 + ω.2) - log (1 - ω.1)) - x := by
  have e : c.stretch (rows 0) .alive = some (.zero, .own (-1)) := by simp [WindowCell.stretch, rows, gap]
  have e2 : c.stretch (rows 0) .found = none := rfl
  have e3 : c.stretch (rows 0) .window = none := rfl
  have hN : (c.toSum V P rows).N = 1 := by simp [WindowCell.toSum, exactCount, rows, WindowRow.exactWeight]
  have hz : ∀ j, exp ((c.toSum V P rows).ζ j ω) = 1 := fun j => by rw [zeta j h, exp_zero]
  have n1 : (c.toSum V P rows).n (0, .alive) = 1 := by simp only [WindowCell.toSum, plain, e]; rfl
  have n2 : (c.toSum V P rows).n (0, .found) = 0 := by simp only [WindowCell.toSum, plain, e2]
  have n3 : (c.toSum V P rows).n (0, .window) = 0 := by simp only [WindowCell.toSum, plain, e3]
  rw [CellSum.f, hN, phi ω, Fintype.sum_prod_type, Fin.sum_univ_one, WindowCell.sum_kinds, n1, n2, n3, hz]
  change 1 * log x + _ + (1 * -(x * 1) + 0 * _ + 0 * _) = _
  ring

/-- The gradient of the part without a scale, `log b - log (1 - s)`. -/
noncomputable def φ' (ω : ℝ × ℝ) : ℝ × ℝ →L[ℝ] ℝ :=
  (1 / (ω.1 + ω.2)) • (ContinuousLinearMap.fst ℝ ℝ ℝ + ContinuousLinearMap.snd ℝ ℝ ℝ) + (1 / (1 - ω.1)) • ContinuousLinearMap.fst ℝ ℝ ℝ

/-- **The ceiling of this cell on the log-likelihood**, by Theorems 11e (b) and 11d (a) and `settled_cell`. -/
theorem cell_with_numbers : ∀ p ∈ cell_of c, 0 < p.1 → p.1 < lastPlace 0 1 (-1) → p.1 ≤ p.2 → ∀ a,
    chartWindow rows 0 1 p.1 a p.2 ≤ log (5 / 3) + 11 / 24 := by
  have lo : ((1 / 4, 1) : ℝ × ℝ) ∈ Icc ((1 / 4, 1) : ℝ × ℝ) (1 / 2, 2) := by constructor <;> constructor <;> norm_num
  have known : ∃ ω ∈ c.Ω, ∀ i, c.KnownAt (rows i) ω := ⟨_, lo, fun i t ht => by obtain rfl := WithTop.coe_injective ht; rw [age]; exact ahead lo⟩
  refine settled_cell good legal fits clear (e0 := -1) (by norm_num [c]) first (P := P) ?_
  have hS : ∀ ω ∈ Icc ((1 / 4, 1) : ℝ × ℝ) (1 / 2, 2), (c.toSum V P rows).S ω = 0 := fun ω h => by rw [bend, zeta _ h]; simp
  have hF0 : (c.toSum V P rows).F (1 / 4, 1) = log (5 / 4) - log (3 / 4) - 1 := by rw [CellSum.F, value lo]; norm_num
  have gφ : GradOn (Icc (1 / 4, 1) (1 / 2, 2)) (c.toSum V P rows).φ φ' := by
    constructor
    · intro ω h
      have k := inΩ h
      have h1 : ContinuousAt (fun ω : ℝ × ℝ => 1 / (ω.1 + ω.2)) ω := by
        have g : ContinuousAt (fun ω : ℝ × ℝ => ω.1 + ω.2) ω := by fun_prop
        exact continuousAt_const.div g (by change ω.1 + ω.2 ≠ 0; linarith)
      have h2 : ContinuousAt (fun ω : ℝ × ℝ => 1 / (1 - ω.1)) ω := by
        have g : ContinuousAt (fun ω : ℝ × ℝ => 1 - ω.1) ω := by fun_prop
        exact continuousAt_const.div g (by change 1 - ω.1 ≠ 0; linarith)
      exact ((h1.smul continuousAt_const).add (h2.smul continuousAt_const)).continuousWithinAt
    · intro ω h
      have k := inΩ h
      have h1 : HasFDerivAt (fun ω : ℝ × ℝ => ω.1 + ω.2) (ContinuousLinearMap.fst ℝ ℝ ℝ + ContinuousLinearMap.snd ℝ ℝ ℝ) ω := hasFDerivAt_fst.add hasFDerivAt_snd
      have h2 : HasFDerivAt (fun ω : ℝ × ℝ => 1 - ω.1) (-ContinuousLinearMap.fst ℝ ℝ ℝ) ω := hasFDerivAt_fst.const_sub 1
      have h3 := ((h1.log (by linarith : ω.1 + ω.2 ≠ 0)).sub (h2.log (by linarith : 1 - ω.1 ≠ 0))).hasFDerivWithinAt (s := Icc ((1 / 4, 1) : ℝ × ℝ) (1 / 2, 2))
      refine (h3.congr (fun ω' _ => phi ω') (phi ω)).congr_fderiv ?_
      rw [φ', one_div, one_div]; simp [sub_eq_add_neg]
  have gζ : ∀ j, GradOn (Icc (1 / 4, 1) (1 / 2, 2)) ((c.toSum V P rows).ζ j) fun _ => 0 := fun j =>
    ⟨continuousOn_const, fun ω h => (hasFDerivWithinAt_const (0:ℝ) ω _).congr (fun ω' h' => zeta j h') (zeta j h)⟩
  have hcurve : ∀ ω ∈ Icc ((1 / 4, 1) : ℝ × ℝ) (1 / 2, 2), ∀ x, 0 < x → |x - 1| ≤ 1 / 2 → (4 / 9 : ℝ) ≤ -deriv (deriv ((c.toSum V P rows).f ω)) x := fun ω h x hx hx1 => by
    have e : (c.toSum V P rows).f ω = fun x => log x + (log (ω.1 + ω.2) - log (1 - ω.1)) - x := funext (value h)
    have d1 : ∀ y : ℝ, 0 < y → HasDerivAt ((c.toSum V P rows).f ω) (y⁻¹ - 1) y := fun y hy => by
      rw [e]; exact ((hasDerivAt_log hy.ne').add_const _).sub (hasDerivAt_id y)
    have d2 : deriv ((c.toSum V P rows).f ω) =ᶠ[𝓝 x] fun y => y⁻¹ - 1 := by filter_upwards [Ioi_mem_nhds hx] with y hy using (d1 y hy).deriv
    rw [d2.deriv_eq, ((hasDerivAt_inv hx.ne').sub_const 1).deriv, neg_neg, inv_eq_one_div, le_div_iff₀ (by positivity)]
    have := abs_le.mp hx1
    nlinarith
  have hK : (c.toSum V P rows).BendsWithin (Icc (1 / 4, 1) (1 / 2, 2)) (1 / 4, 1) {(4, 0, 0)} := by
    intro ω h
    refine ⟨∅, fun t ht _ => ?_⟩
    have k := inΩ h
    set δ := ω - (1 / 4, 1) with hδ
    have seg : ∀ u ∈ Ioo (0:ℝ) 1, ((1 / 4, 1) : ℝ × ℝ) + u • δ ∈ Icc ((1 / 4, 1) : ℝ × ℝ) (1 / 2, 2) := fun u hu => seg_mem (convex_Icc _ _) lo h (Ioo_subset_Icc_self hu)
    have eF : ∀ u ∈ Ioo (0:ℝ) 1, (c.toSum V P rows).F ((1 / 4, 1) + u • δ) = log (5 / 4 + u * (δ.1 + δ.2)) - log (3 / 4 - u * δ.1) - 1 := fun u hu => by
      rw [CellSum.F, value (seg u hu), log_one]; simp only [Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul]
      rw [show (1:ℝ) / 4 + u * δ.1 + (1 + u * δ.2) = 5 / 4 + u * (δ.1 + δ.2) by ring, show (1:ℝ) - (1 / 4 + u * δ.1) = 3 / 4 - u * δ.1 by ring]; ring
    have p1 : ∀ u ∈ Ioo (0:ℝ) 1, 0 < 5 / 4 + u * (δ.1 + δ.2) := fun u hu => by
      have := inΩ (seg u hu); simp only [Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul] at this; linarith
    have p2 : ∀ u ∈ Ioo (0:ℝ) 1, 1 / 2 ≤ 3 / 4 - u * δ.1 := fun u hu => by
      have := inΩ (seg u hu); simp only [Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul] at this; linarith
    have l1 : ∀ u : ℝ, HasDerivAt (fun u : ℝ => 5 / 4 + u * (δ.1 + δ.2)) (δ.1 + δ.2) u := fun u => by simpa using ((hasDerivAt_id u).mul_const (δ.1 + δ.2)).const_add (5 / 4)
    have l2 : ∀ u : ℝ, HasDerivAt (fun u : ℝ => 3 / 4 - u * δ.1) (-δ.1) u := fun u => by simpa using ((hasDerivAt_id u).mul_const δ.1).const_sub (3 / 4)
    have d1 : ∀ u ∈ Ioo (0:ℝ) 1, deriv (fun u : ℝ => (c.toSum V P rows).F ((1 / 4, 1) + u • δ)) u = (δ.1 + δ.2) / (5 / 4 + u * (δ.1 + δ.2)) - -δ.1 / (3 / 4 - u * δ.1) := fun u hu => by
      have h1 := (((l1 u).log (p1 u hu).ne').sub ((l2 u).log (by linarith [p2 u hu] : 3 / 4 - u * δ.1 ≠ 0))).sub_const 1
      refine (h1.congr_of_eventuallyEq ?_).deriv
      filter_upwards [Ioo_mem_nhds hu.1 hu.2] with v hv using eF v hv
    have q2 := p2 t ht
    have h2 := ((hasDerivAt_const t (δ.1 + δ.2)).div (l1 t) (p1 t ht).ne').sub ((hasDerivAt_const t (-δ.1)).div (l2 t) (by linarith : 3 / 4 - t * δ.1 ≠ 0))
    refine ⟨_, h2.congr_of_eventuallyEq ?_, _, rfl, ?_⟩
    · filter_upwards [Ioo_mem_nhds ht.1 ht.2] with v hv using d1 v hv
    · have h3 : δ.1 ^ 2 / (3 / 4 - t * δ.1) ^ 2 ≤ 4 * δ.1 ^ 2 := by
        rw [div_le_iff₀ (by positivity)]
        have : 1 / 4 ≤ (3 / 4 - t * δ.1) ^ 2 := by nlinarith
        nlinarith [sq_nonneg δ.1]
      have h4 : 0 ≤ (δ.1 + δ.2) ^ 2 / (5 / 4 + t * (δ.1 + δ.2)) ^ 2 := by positivity
      simp only [quadForm, zero_mul, mul_zero, add_zero, zero_sub]
      have e1 : -((δ.1 + δ.2) * (δ.1 + δ.2)) / (5 / 4 + t * (δ.1 + δ.2)) ^ 2 = -((δ.1 + δ.2) ^ 2 / (5 / 4 + t * (δ.1 + δ.2)) ^ 2) := by ring
      have e2 : -(-δ.1 * -δ.1) / (3 / 4 - t * δ.1) ^ 2 = -(δ.1 ^ 2 / (3 / 4 - t * δ.1) ^ 2) := by ring
      rw [e1, e2]; linarith
  have key := cell_ceiling (c := c.toSum V P rows) (lo := (1 / 4, 1)) (hi := (1 / 2, 2)) (ω0 := (1 / 4, 1)) (φ' := φ') (ζ' := fun _ _ => 0) (𝒦 := {(4, 0, 0)}) (κ₁ := 0) (κ₂ := 0)
    (μ := 4 / 9) (ρ := 1 / 2) (C := 4 / 3 + 1 / 8) (fun ω h => WindowCell.changed_concave good legal fits clear known P h) gφ gζ lo hK (fun ω _ => by simp [CellSum.gradS]) (by norm_num) hcurve
    (.inl fun ω h => by rw [hS ω h]; norm_num) (fun ω h K hKm => by
      obtain rfl := hKm
      have k := inΩ h
      rw [hS _ lo]
      simp [CellSum.gradF, φ', quadForm]
      nlinarith [mul_nonneg (sub_nonneg.mpr k.1) (sub_nonneg.mpr k.2.1)])
  have e : log (5 / 4) - log (3 / 4) - 1 + (4 / 3 + 1 / 8) = log (5 / 3) + 11 / 24 := by
    rw [← log_div (by norm_num) (by norm_num)]; norm_num; ring
  rw [hF0, e] at key
  exact key

end Surpyval.OffsetWindow.OneCell
