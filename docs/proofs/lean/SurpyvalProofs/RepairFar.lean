import SurpyvalProofs.RepairHand

/-!
# Imperfect repair: outside the box, the coefficient and the extreme shapes (`docs/proofs/repair.rst`, under Theorem 13, and "The height of the
edges")
-/

open Finset Real

namespace Surpyval.RepairFar

open RepairRows Rows RepairProfile RepairCells RepairTail GeneralBest

/-! ## The coefficient -/

/-- **Theorem 13** of repair.rst, "The coefficient `g`": the likelihood in the coefficient is `C + g N z̄ - N log ∑ e ^ (g z_i) E_i`. With each `E_i`
anywhere between `lo i` and `hi i`, if at `far` the mean of `z - z̄` is not below 0 for the choice that makes it the lowest, nothing is higher beyond. -/
theorem outside_coefficient {κ : Type*} [Fintype κ] {z E lo hi : κ → ℝ} {zb N C far g : ℝ} (hN : 0 ≤ N) (h0 : ∀ i, 0 ≤ lo i)
    (h1 : ∀ i, lo i ≤ E i) (h2 : ∀ i, E i ≤ hi i) (hE : ∃ i, 0 < E i)
    (hpull : 0 ≤ ∑ i, (if 0 < z i - zb then lo i else hi i) * (exp (far * (z i - zb)) * (z i - zb))) (hg : far ≤ g) :
    C + g * (N * zb) - N * log (∑ i, exp (g * z i) * E i) ≤ C + far * (N * zb) - N * log (∑ i, exp (far * z i) * E i) := by
  have E0 : ∀ i, 0 ≤ E i := fun i => (h0 i).trans (h1 i)
  set W : ℝ → ℝ := fun g => ∑ i, exp (g * (z i - zb)) * E i
  have hW : ∀ g, 0 < W g := fun g => by
    obtain ⟨i, hi⟩ := hE
    exact sum_pos' (fun i _ => mul_nonneg (exp_pos _).le (E0 i)) ⟨i, mem_univ i, mul_pos (exp_pos _) hi⟩
  -- `g z̄` taken out
  have form : ∀ g, C + g * (N * zb) - N * log (∑ i, exp (g * z i) * E i) = C - N * log (W g) := fun g => by
    have e : ∑ i, exp (g * z i) * E i = exp (g * zb) * W g := by
      rw [mul_sum]; exact sum_congr rfl fun i _ => by rw [← mul_assoc, ← exp_add]; congr 2; ring
    rw [e, log_mul (exp_pos _).ne' (hW g).ne', log_exp]; ring
  rw [form, form]
  have pull : 0 ≤ ∑ i, E i * (exp (far * (z i - zb)) * (z i - zb)) := by
    refine hpull.trans (sum_le_sum fun i _ => ?_)
    have he := (exp_pos (far * (z i - zb))).le
    split_ifs with hz
    · exact mul_le_mul_of_nonneg_right (h1 i) (mul_nonneg he hz.le)
    · exact mul_le_mul_of_nonpos_right (h2 i) (mul_nonpos_of_nonneg_of_nonpos he (not_lt.1 hz))
  have rise : W far ≤ W g := by
    have h3 : W far + (g - far) * ∑ i, E i * (exp (far * (z i - zb)) * (z i - zb)) ≤ W g := by
      simp only [W]
      rw [mul_sum, ← sum_add_distrib]
      refine sum_le_sum fun i _ => ?_
      have h4 := mul_le_mul_of_nonneg_left (add_one_le_exp ((g - far) * (z i - zb))) (mul_nonneg (exp_pos (far * (z i - zb))).le (E0 i))
      have h5 : exp (far * (z i - zb)) * E i * exp ((g - far) * (z i - zb)) = exp (g * (z i - zb)) * E i := by
        rw [mul_right_comm, ← exp_add]; congr 2; ring
      rw [h5] at h4
      linarith
    linarith [mul_nonneg (sub_nonneg.2 hg) pull]
  exact sub_le_sub_left (mul_le_mul_of_nonneg_left (log_le_log (hW far) rise) hN) C

/-- **Theorem 13** of repair.rst, "The coefficient `g`": the same on the other side, `g ≤ -far`. -/
theorem outside_coefficient_below {κ : Type*} [Fintype κ] {z E lo hi : κ → ℝ} {zb N C far g : ℝ} (hN : 0 ≤ N) (h0 : ∀ i, 0 ≤ lo i)
    (h1 : ∀ i, lo i ≤ E i) (h2 : ∀ i, E i ≤ hi i) (hE : ∃ i, 0 < E i)
    (hpull : 0 ≤ ∑ i, (if 0 < -(z i - zb) then lo i else hi i) * (exp (far * -(z i - zb)) * -(z i - zb))) (hg : g ≤ -far) :
    C + g * (N * zb) - N * log (∑ i, exp (g * z i) * E i) ≤ C + -far * (N * zb) - N * log (∑ i, exp (-far * z i) * E i) := by
  have := outside_coefficient (z := fun i => -z i) (zb := -zb) (C := C) (g := -g) hN h0 h1 h2 hE
    (by simpa only [neg_sub_neg, neg_sub] using hpull) (le_neg_of_le_neg hg)
  simpa only [neg_mul_neg, mul_neg, neg_mul, neg_neg] using this

/-! ## Kijima and ARA, extreme shapes -/

variable {ι γ : Type*} [Fintype ι] [Fintype γ] [DecidableEq γ] {p : ℕ} {S : Rows ι p} {G : ι → γ}

/-- `P` is below its tangent in the shape. -/
lemma profile_le_tangent [Nonempty γ] (h : S.Legal) (hG : GoodGroups S G) {q b₀ b : ℝ} (hq : 0 ≤ q) (hb₀ : 0 < b₀) (hb : 0 < b) :
    profile S G q b ≤ profile S G q b₀ + bend S G q b₀ * (b - b₀) := by
  have h3 : HasDerivAt (fun t : ℝ => b₀ + t • (b - b₀)) (b - b₀) 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (b - b₀)).const_add b₀
  have h5 : HasDerivAt (profile S G q) (bend S G q b₀) (b₀ + (0 : ℝ) • (b - b₀)) := by
    rw [zero_smul, add_zero]; exact (profile_slope h hG hq hb₀).1
  have line : HasDerivAt (fun t : ℝ => profile S G q (b₀ + t • (b - b₀))) (bend S G q b₀ * (b - b₀)) 0 :=
    HasDerivAt.comp (h₂ := profile S G q) (h := fun t : ℝ => b₀ + t • (b - b₀)) (0 : ℝ) h5 h3
  exact le_tangent (profile_strictConcave h hG hq).concaveOn (Set.mem_Ioi.2 hb₀) (Set.mem_Ioi.2 hb) line

/-- **Theorem 13** of repair.rst, "Kijima and ARA, extreme `b`": if at a shape `b₁` `P` is at most `V'` and does not rise, at every repair of `K`, every
likelihood at a larger shape is at most `V'`; the covariates' values are the groups, each with a scale of its own. -/
theorem outside_large_shape [Nonempty γ] (h : S.Legal) (hG : GoodGroups S G) {K : Set ℝ} (hK : ∀ q ∈ K, 0 ≤ q) {b₁ V' : ℝ} (hb₁ : 0 < b₁)
    (hV : ∀ q ∈ K, profile S G q b₁ ≤ V' ∧ bend S G q b₁ ≤ 0) {q b : ℝ} (hq : q ∈ K) (hb : b₁ ≤ b) {θ : ℝ × (Fin p → ℝ)} {η : γ → ℝ}
    (hη : ∀ r, eta S θ r = η (G r)) : S.logLik q b θ ≤ V' := by
  have hb0 := hb₁.trans_le hb
  rw [logLik_eq_scaled q b θ hη]
  refine (scaled_le_profile h hG (hK q hq) hb0 η).trans ((profile_le_tangent h hG (hK q hq) hb₁ hb0).trans ?_)
  linarith [(hV q hq).1, mul_nonpos_of_nonpos_of_nonneg (hV q hq).2 (sub_nonneg.2 hb)]

/-- **Theorem 13** of repair.rst, "Kijima and ARA, extreme `b`": the same below a shape at which `P` does not fall. -/
theorem outside_small_shape [Nonempty γ] (h : S.Legal) (hG : GoodGroups S G) {K : Set ℝ} (hK : ∀ q ∈ K, 0 ≤ q) {b₁ V' : ℝ} (hb₁ : 0 < b₁)
    (hV : ∀ q ∈ K, profile S G q b₁ ≤ V' ∧ 0 ≤ bend S G q b₁) {q b : ℝ} (hq : q ∈ K) (hb0 : 0 < b) (hb : b ≤ b₁) {θ : ℝ × (Fin p → ℝ)}
    {η : γ → ℝ} (hη : ∀ r, eta S θ r = η (G r)) : S.logLik q b θ ≤ V' := by
  rw [logLik_eq_scaled q b θ hη]
  refine (scaled_le_profile h hG (hK q hq) hb0 η).trans ((profile_le_tangent h hG (hK q hq) hb₁ hb0).trans ?_)
  linarith [(hV q hq).1, mul_nonpos_of_nonneg_of_nonpos (hV q hq).2 (sub_nonpos.2 hb)]

/-! ## The height of the edges -/

/-- A function below its tangents, at three places: at `c₀`, and at `c₀ ∓ d` where the slope points back. -/
lemma height_of_slopes {f f' : ℝ → ℝ} {D : Set ℝ} (htan : ∀ c₀ ∈ D, ∀ c ∈ D, f c ≤ f c₀ + f' c₀ * (c - c₀)) {c₀ d : ℝ} (hd : 0 ≤ d) (h0 : c₀ ∈ D)
    (h1 : c₀ - d ∈ D) (h2 : c₀ + d ∈ D) (up : 0 ≤ f' (c₀ - d)) (down : f' (c₀ + d) ≤ 0) : ∀ c ∈ D, f c ≤ f c₀ + |f' c₀| * d := by
  have near : ∀ c ∈ D, |c - c₀| ≤ d → f c ≤ f c₀ + |f' c₀| * d := fun c hc h => by
    have h3 : f' c₀ * (c - c₀) ≤ |f' c₀| * d := (le_abs_self _).trans (by rw [abs_mul]; exact mul_le_mul_of_nonneg_left h (abs_nonneg _))
    linarith [htan c₀ h0 c hc]
  intro c hc
  rcases le_total |c - c₀| d with h | h
  · exact near c hc h
  · rcases le_total c₀ c with hle | hle
    · rw [abs_of_nonneg (sub_nonneg.2 hle)] at h
      have h3 := mul_nonpos_of_nonpos_of_nonneg down (show 0 ≤ c - (c₀ + d) by linarith)
      have h4 := near _ h2 (by rw [add_sub_cancel_left, abs_of_nonneg hd])
      linarith [htan _ h2 c hc]
    · rw [abs_of_nonpos (sub_nonpos.2 hle)] at h
      have h3 := mul_nonpos_of_nonneg_of_nonpos up (show c - (c₀ - d) ≤ 0 by linarith)
      have h4 := near _ h1 (by rw [sub_sub_cancel_left, abs_neg, abs_of_nonneg hd])
      linarith [htan _ h1 c hc]

/-- **The height of the edges** of repair.rst, `q → ∞`: the value of `F(c)` at `c₀`, and its slope there times a distance at both ends of which the slope
points back, is no less than `B`: no likelihood of the edge is above it. -/
theorem edge_ceiling (h : S.Legal) (hG : GoodGroups S G) {c₀ d : ℝ} (hd : 0 ≤ d) (up : 0 ≤ tailF' S G (c₀ - d)) (down : tailF' S G (c₀ + d) ≤ 0)
    {θ : ℝ × (Fin p → ℝ)} {η : γ → ℝ} (hη : ∀ r, eta S θ r = η (G r)) (c : ℝ) :
    RepairKijima.edge S θ c ≤ tailF S G c₀ + |tailF' S G c₀| * d :=
  (edge_le_tailF h hG hη c).trans (height_of_slopes (D := Set.univ) (fun c₀ _ c _ => tailF_le_tangent h hG c₀ c) hd (Set.mem_univ _) (Set.mem_univ _)
    (Set.mem_univ _) up down c (Set.mem_univ _))

/-- **The height of the edges** of repair.rst: the same for a function of the shape, `P` at one repair (as `B'` is the highest value of that of the first
gaps alone). -/
theorem shape_ceiling [Nonempty γ] (h : S.Legal) (hG : GoodGroups S G) {q b₀ d : ℝ} (hq : 0 ≤ q) (hd : 0 ≤ d) (hb : 0 < b₀ - d)
    (up : 0 ≤ bend S G q (b₀ - d)) (down : bend S G q (b₀ + d) ≤ 0) {b : ℝ} (hb0 : 0 < b) :
    profile S G q b ≤ profile S G q b₀ + |bend S G q b₀| * d :=
  height_of_slopes (D := Set.Ioi 0) (fun _ h1 _ h2 => profile_le_tangent h hG hq h1 h2) hd (Set.mem_Ioi.2 (by linarith)) hb
    (Set.mem_Ioi.2 (by linarith)) up down b hb0

#print axioms outside_coefficient
#print axioms outside_coefficient_below
#print axioms outside_large_shape
#print axioms outside_small_shape
#print axioms edge_ceiling
#print axioms shape_ceiling

end Surpyval.RepairFar
