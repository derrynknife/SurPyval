import SurpyvalProofs.SpreadCeiling

/-!
# `Distributional`: a Normal or a LogNormal on failures alone

Theorem D6 of `docs/proofs/additive_distributional.rst` (`spread_normal_box`), with what stands before it and after it on the page: the highest log-likelihood at given coefficients of the spread (`spread_normal_curve`), and the bound far off
(`spread_normal_far`). Here the log of the spread is `g0 + w ⬝ᵥ g`, so `g` has the other sign than in `SpreadModel.lean`: one over the spread is `e ^ (-g0) e ^ (-w ⬝ᵥ g)`.

`Q` of the page is the least over the places `m` of `sumSq`. A theorem that speaks of a least value says here that a number which is not above `sumSq` at any place is not above it.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.SpreadNormal

open SpreadLaws SpreadModel SpreadBest

variable {ι : Type*} [Fintype ι] {p q : ℕ} {D : SpreadData ι p q}

/-- `sum κ (y - x ⬝ᵥ m) ^ 2`. -/
noncomputable def sumSq (D : SpreadData ι p q) (κ : ι → ℝ) (m : Fin p → ℝ) : ℝ := ∑ i, κ i * (D.y i - m ⬝ᵥ D.x i) ^ 2

/-- The weights at the coefficients `g`: `n e ^ (-2 w ⬝ᵥ g)`. -/
noncomputable def weights (D : SpreadData ι p q) (g : Fin q → ℝ) (i : ι) : ℝ := D.n i * exp (-2 * (g ⬝ᵥ D.w i))

/-- The laws of this part. -/
def IsNormal (L : SpreadLaw) : Prop := L = .normal ∨ L = .logNormal

/-- The log-likelihood is `R log b0 - b0 ^ 2 / 2` times the sum of squares, and a constant. -/
lemma normal_lik {L : SpreadLaw} (hL : IsNormal L) (hf : ∀ i, D.known i = .failed) (hc : Centred D) {b0 : ℝ} (hb : 0 < b0) (m : Fin p → ℝ) (g : Fin q → ℝ) :
    lik L D b0 m (-g) = D.R * log b0 - b0 ^ 2 / 2 * sumSq D (weights D g) m - D.R * log √(2 * π) := by
  have hg : ∀ z, L.g z = exp (-z ^ 2 / 2) / √(2 * π) := by rcases hL with rfl | rfl <;> exact fun _ => rfl
  have hs : 0 < √(2 * π) := by positivity
  rw [lik_centred L hc hb]
  have e : ∀ i, D.n i * L.add (D.known i) (D.b b0 (-g) i * (D.y i - m ⬝ᵥ D.x i)) = -(b0 ^ 2 / 2 * (weights D g i * (D.y i - m ⬝ᵥ D.x i) ^ 2)) - D.n i * log √(2 * π) := fun i => by
    rw [hf i, SpreadLaw.add, hg, log_div (exp_ne_zero _) hs.ne', log_exp]
    have : exp (-2 * (g ⬝ᵥ D.w i)) = exp (-(g ⬝ᵥ D.w i)) ^ 2 := by rw [← exp_natCast_mul]; congr 1; push_cast; ring
    simp only [SpreadData.b, weights, neg_dotProduct, this]; ring
  have hR : D.R = ∑ i, D.n i := by classical simp [SpreadData.R, hf]
  rw [Finset.sum_congr rfl fun i _ => e i, Finset.sum_sub_distrib, Finset.sum_neg_distrib, ← Finset.mul_sum, ← Finset.sum_mul, ← hR]
  unfold sumSq; ring

/-- Before **Theorem D6** of additive_distributional.rst. At the coefficients `g`, let `Q > 0` be the least sum of squares over the places. Then the highest log-likelihood over `b0` and the places is `-R / 2 (log (Q / R) + 1)`, and a constant: it is never
above it, and is it where `b0 ^ 2 = R / Q`. -/
theorem spread_normal_curve {L : SpreadLaw} (hL : IsNormal L) (hD : D.Legal) (hf : ∀ i, D.known i = .failed) (hc : Centred D) (g : Fin q → ℝ) {Q : ℝ} (hQ : 0 < Q) :
    ((∀ m, Q ≤ sumSq D (weights D g) m) → ∀ b0 m, 0 < b0 → lik L D b0 m (-g) ≤ -(D.R / 2) * (log (Q / D.R) + 1) - D.R * log √(2 * π)) ∧
      ∀ m, sumSq D (weights D g) m = Q → lik L D √(D.R / Q) m (-g) = -(D.R / 2) * (log (Q / D.R) + 1) - D.R * log √(2 * π) := by
  have hR := R_pos hD
  constructor
  · intro h b0 m hb
    rw [normal_lik hL hf hc hb]
    have h1 := log_line_le (R := D.R / 2) (a := Q / 2) (b := b0 ^ 2) (by linarith) (by linarith) (by positivity)
    have h2 := mul_le_mul_of_nonneg_left (h m) (show 0 ≤ b0 ^ 2 / 2 by positivity)
    have h3 : log (b0 ^ 2) = 2 * log b0 := by rw [log_pow]; push_cast; ring
    have h4 : log (D.R / 2 / (Q / 2)) = -log (Q / D.R) := by rw [← log_inv]; congr 1; field_simp
    rw [h3, h4] at h1
    linarith
  · intro m hm
    have hb : 0 < √(D.R / Q) := by positivity
    rw [normal_lik hL hf hc hb, hm, sq_sqrt (by positivity), log_sqrt (by positivity)]
    have h4 : log (D.R / Q) = -log (Q / D.R) := by rw [← log_inv, inv_div]
    rw [h4]; field_simp; ring

/-- **Theorem D6** of additive_distributional.rst. Over a box of `d` the least sum of squares at `g + d` is at least the least, over the corners, of that with the weights `κ (1 - 2 w ⬝ᵥ d)`: a number that is not above any of those is
not above it anywhere in the box. (The page asks that every `w ⬝ᵥ d` is at most one half in the box. Else a weight at a corner is below 0, and there may be no such number.) -/
theorem spread_normal_box (hD : D.Legal) (g : Fin q → ℝ) {ρ : Fin q → ℝ} {Q : ℝ} (hcorner : ∀ v : Fin q → ℝ, (∀ a, v a = -ρ a ∨ v a = ρ a) → ∀ m, Q ≤ sumSq D (fun i => weights D g i * (1 - 2 * (v ⬝ᵥ D.w i))) m) {d : Fin q → ℝ} (hd : ∀ a, |d a| ≤ ρ a) (m : Fin p → ℝ) :
    Q ≤ sumSq D (weights D (g + d)) m := by
  have hw : ∀ i, 0 < weights D g i := fun i => mul_pos (hD.n_pos i) (exp_pos _)
  -- at a place the sum with the lines for weights is a line in `d`
  let E : Set (Fin q → ℝ) := {v | Q ≤ sumSq D (fun i => weights D g i * (1 - 2 * (v ⬝ᵥ D.w i))) m}
  have hE : Convex ℝ E := by
    intro v hv v' hv' a b ha hb hab
    have hv : Q ≤ sumSq D (fun i => weights D g i * (1 - 2 * (v ⬝ᵥ D.w i))) m := hv
    have hv' : Q ≤ sumSq D (fun i => weights D g i * (1 - 2 * (v' ⬝ᵥ D.w i))) m := hv'
    have e : sumSq D (fun i => weights D g i * (1 - 2 * ((a • v + b • v') ⬝ᵥ D.w i))) m =
        a * sumSq D (fun i => weights D g i * (1 - 2 * (v ⬝ᵥ D.w i))) m + b * sumSq D (fun i => weights D g i * (1 - 2 * (v' ⬝ᵥ D.w i))) m := by
      unfold sumSq
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun i _ => ?_
      simp only [add_dotProduct, smul_dotProduct, smul_eq_mul]
      linear_combination (-(weights D g i * (D.y i - m ⬝ᵥ D.x i) ^ 2)) * hab
    show Q ≤ _
    rw [e]
    have e2 : Q = a * Q + b * Q := by rw [← add_mul, hab, one_mul]
    rw [e2]; exact add_le_add (mul_le_mul_of_nonneg_left hv ha) (mul_le_mul_of_nonneg_left hv' hb)
  have h1 : (univ.pi fun a => ({-ρ a, ρ a} : Set ℝ)) ⊆ E := fun v hv => hcorner v (fun a => hv a (mem_univ a)) m
  have h2 := convexHull_min h1 hE
  rw [convexHull_pi] at h2
  have h3 : d ∈ E := h2 fun a _ => by
    show d a ∈ convexHull ℝ ({-ρ a, ρ a} : Set ℝ)
    rw [convexHull_pair, segment_eq_Icc (by linarith [(abs_nonneg (d a)).trans (hd a)])]
    exact abs_le.1 (hd a)
  refine le_trans (show Q ≤ sumSq D (fun i => weights D g i * (1 - 2 * (d ⬝ᵥ D.w i))) m from h3) (Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_right ?_ (sq_nonneg _))
  have h4 : weights D (g + d) i = weights D g i * exp (-2 * (d ⬝ᵥ D.w i)) := by
    simp only [weights, add_dotProduct, mul_add, exp_add]; ring
  rw [h4]
  exact mul_le_mul_of_nonneg_left (by linarith [add_one_le_exp (-2 * (d ⬝ᵥ D.w i))]) (hw i).le

/-- After **Theorem D6** of additive_distributional.rst: far off. If the failures `S` have `w ⬝ᵥ d ≤ -ε`, and no place makes their sum of squares less than `Q > 0`, then at `g = r d` the log-likelihood is at most `-R / 2 (log (Q / R) + 1) - R r ε`, and the constant. -/
theorem spread_normal_far {L : SpreadLaw} (hL : IsNormal L) (hD : D.Legal) (hf : ∀ i, D.known i = .failed) (hc : Centred D) {S : Finset ι} {d : Fin q → ℝ} {ε Q r : ℝ} (hQ : 0 < Q) (hr : 0 ≤ r)
    (hS : ∀ i ∈ S, d ⬝ᵥ D.w i ≤ -ε) (hSQ : ∀ m : Fin p → ℝ, Q ≤ ∑ i ∈ S, D.n i * (D.y i - m ⬝ᵥ D.x i) ^ 2) {b0 : ℝ} (hb : 0 < b0) (m : Fin p → ℝ) :
    lik L D b0 m (-(r • d)) ≤ -(D.R / 2) * (log (Q / D.R) + 1) - D.R * r * ε - D.R * log √(2 * π) := by
  have hR := R_pos hD
  have h1 : ∀ m, exp (2 * r * ε) * Q ≤ sumSq D (weights D (r • d)) m := fun m => by
    calc exp (2 * r * ε) * Q ≤ exp (2 * r * ε) * ∑ i ∈ S, D.n i * (D.y i - m ⬝ᵥ D.x i) ^ 2 := mul_le_mul_of_nonneg_left (hSQ m) (exp_pos _).le
      _ ≤ ∑ i ∈ S, weights D (r • d) i * (D.y i - m ⬝ᵥ D.x i) ^ 2 := by
        rw [Finset.mul_sum]
        refine Finset.sum_le_sum fun i hi => ?_
        have h2 : exp (2 * r * ε) ≤ exp (-2 * ((r • d) ⬝ᵥ D.w i)) := by
          rw [exp_le_exp, smul_dotProduct, smul_eq_mul]; nlinarith [mul_le_mul_of_nonneg_left (hS i hi) hr]
        have h3 := mul_le_mul_of_nonneg_right h2 (mul_nonneg (hD.n_pos i).le (sq_nonneg (D.y i - m ⬝ᵥ D.x i)))
        simp only [weights]; linarith
      _ ≤ _ := Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ S) fun i _ _ => mul_nonneg (mul_nonneg (hD.n_pos i).le (exp_pos _).le) (sq_nonneg _)
  have h2 := (spread_normal_curve hL hD hf hc (r • d) (Q := exp (2 * r * ε) * Q) (by positivity)).1 h1 b0 m hb
  have h3 : log (exp (2 * r * ε) * Q / D.R) = 2 * r * ε + log (Q / D.R) := by rw [mul_div_assoc, log_mul (exp_ne_zero _) (by positivity), log_exp]
  rw [h3] at h2
  linarith

end Surpyval.SpreadNormal

#print axioms Surpyval.SpreadNormal.spread_normal_curve
#print axioms Surpyval.SpreadNormal.spread_normal_box
#print axioms Surpyval.SpreadNormal.spread_normal_far
