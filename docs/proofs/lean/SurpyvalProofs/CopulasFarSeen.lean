import SurpyvalProofs.CopulasFar
import SurpyvalProofs.CopulasBounds

/-!
# Past the last point: rows seen in two series or more, and the Gaussian

`docs/proofs/copulas.rst`, after Theorem 5, "Past `x_m`". The sum of the right sides of Lemma 1 is
concave, so it falls from any point at which its slope is not above 0. The Gaussian is in
`η = artanh ρ ≥ 0`.
-/

open Set Filter Topology

namespace Surpyval.CopulasFarSeen

open CopulasRows CopulasBounds

/-- A concave function does not rise past a point at which its slope is not above 0. -/
lemma concave_slope {f : ℝ → ℝ} {S : Set ℝ} (h : ConcaveOn ℝ S f) {x y d : ℝ} (hx : x ∈ S) (hy : y ∈ S)
    (hxy : x ≤ y) (hd : HasDerivAt f d x) (h0 : d ≤ 0) : f y ≤ f x := by
  rcases hxy.eq_or_lt with rfl | hxy
  · exact le_rfl
  have := h.slope_le_of_hasDerivAt hx hy hxy hd
  rw [slope_def_field, div_le_iff₀ (by linarith)] at this
  nlinarith

/-- A row seen in two series or more: the smallest probability, or for the Joe and the Frank too the
one that the others are at least, the others, and the weight. -/
structure Dense where
  u0 : ℝ
  l : List ℝ
  n : ℝ

def Dense.Legal (q : Dense) : Prop :=
  q.u0 ∈ Ioo (0 : ℝ) 1 ∧ (∀ v ∈ q.l, q.u0 ≤ v ∧ v < 1) ∧ 0 < q.n

/-- The log-likelihood of these rows. -/
noncomputable def lik (rows : List Dense) (G : Gen) : ℝ := (rows.map fun q => q.n * logDen G q.u0 q.l).sum

/-- The sum of bounds on them. -/
noncomputable def total (B : Dense → ℝ → ℝ) (rows : List Dense) (θ : ℝ) : ℝ :=
  (rows.map fun q => q.n * B q θ).sum

lemma total_concave {B : Dense → ℝ → ℝ} {S : Set ℝ} (hS : Convex ℝ S) {rows : List Dense}
    (h : ∀ q ∈ rows, q.Legal) (hB : ∀ q, q.Legal → ConcaveOn ℝ S (B q)) :
    ConcaveOn ℝ S (total B rows) := by
  induction rows with
  | nil => exact (concaveOn_const (0 : ℝ) hS).congr fun θ _ => by simp [total]
  | cons q rows ih =>
    have hq := h q List.mem_cons_self
    have := ((hB q hq).smul hq.2.2.le).add (ih fun p hp => h p (List.mem_cons_of_mem _ hp))
    refine this.congr fun θ _ => ?_
    simp [total]

/-- **Past the last point** of copulas.rst, rows seen in two series or more: where the slope of the
sum of the bounds is not above 0 at `x`, the log-likelihood is at most that sum at `x`, from there
on. -/
theorem dense_far {G : ℝ → Gen} {B : Dense → ℝ → ℝ} {S : Set ℝ} (hS : Convex ℝ S)
    (hB : ∀ q, q.Legal → ConcaveOn ℝ S (B q))
    (le : ∀ θ ∈ S, ∀ q : Dense, q.Legal → logDen (G θ) q.u0 q.l ≤ B q θ)
    {rows : List Dense} (h : ∀ q ∈ rows, q.Legal) {x d : ℝ} (hx : x ∈ S)
    (hd : HasDerivAt (total B rows) d x) (h0 : d ≤ 0) :
    ∀ θ ∈ S, x ≤ θ → lik rows (G θ) ≤ total B rows x := fun θ hθ hxθ =>
  (List.sum_le_sum fun q hq =>
    mul_le_mul_of_nonneg_left (le θ hθ q (h q hq)) (h q hq).2.2.le).trans
    (concave_slope (total_concave hS h hB) hx hθ hxθ hd h0)

/-! ## The four families -/

/-- The right sides of Lemma 1. -/
noncomputable def claytonSide (q : Dense) (θ : ℝ) : ℝ :=
  ∑ i ∈ Finset.range (q.l.length + 1), Real.log (1 + i * θ)
    - θ * (q.l.map fun v => -Real.log q.u0 - -Real.log v).sum + (q.l.map fun v => -Real.log v).sum

noncomputable def gumbelSide (q : Dense) (θ : ℝ) : ℝ :=
  ∑ i ∈ Finset.range q.l.length, Real.log ((i + 1 : ℝ) * θ - 1 + (q.l.length + 1) * -Real.log q.u0)
    - (θ - 1) * (q.l.map fun v => Real.log (-Real.log q.u0) - Real.log (-Real.log v)).sum
    - q.l.length * Real.log (-Real.log q.u0) + (q.l.map fun v => -Real.log v).sum

noncomputable def joeSide (q : Dense) (θ : ℝ) : ℝ :=
  Real.log q.l.length.factorial + q.l.length * Real.log θ
    - (θ - 1) * (q.l.map fun v => -Real.log (1 - v) - -Real.log (1 - q.u0)).sum
    + q.l.length * -Real.log (1 - q.u0)

noncomputable def frankSide (q : Dense) (θ : ℝ) : ℝ :=
  Real.log q.l.length.factorial + q.l.length * Real.log (θ / (1 - Real.exp (-θ)))
    - θ * (q.l.map fun v => v - q.u0).sum

/-- The Clayton. -/
theorem clayton_far {rows : List Dense} (h : ∀ q ∈ rows, q.Legal) {x d : ℝ} (hx : 0 < x)
    (hd : HasDerivAt (total claytonSide rows) d x) (h0 : d ≤ 0) :
    ∀ θ, x ≤ θ → lik rows (clayton θ) ≤ total claytonSide rows x := fun θ hθ =>
  dense_far (S := Ioi 0) (convex_Ioi 0)
    (fun _ _ => (clayton_right_concave _ _ _).subset Ioi_subset_Ici_self (convex_Ioi 0))
    (fun _ hθ _ hq => clayton_density hθ hq.1 hq.2.1) h hx hd h0 θ (mem_Ioi.mpr (hx.trans_le hθ)) hθ

/-- The Gumbel. -/
theorem gumbel_far {rows : List Dense} (h : ∀ q ∈ rows, q.Legal) {x d : ℝ} (hx : 1 ≤ x)
    (hd : HasDerivAt (total gumbelSide rows) d x) (h0 : d ≤ 0) :
    ∀ θ, x ≤ θ → lik rows (gumbel θ) ≤ total gumbelSide rows x := fun θ hθ =>
  dense_far (S := Ici 1) (convex_Ici 1)
    (fun q hq => by
      have p : 0 < (q.l.length + 1 : ℝ) * -Real.log q.u0 :=
        mul_pos (by positivity) (neg_pos.mpr (Real.log_neg hq.1.1 hq.1.2))
      refine (gumbel_right_concave q.l.length
        (q.l.map fun v => Real.log (-Real.log q.u0) - Real.log (-Real.log v)).sum _ (q.l.length * Real.log (-Real.log q.u0)
        - (q.l.map fun v => -Real.log v).sum) p).congr fun θ _ => ?_
      simp only [gumbelSide]; ring)
    (fun _ hθ _ hq => gumbel_density hθ hq.1 hq.2.1) h hx hd h0 θ (mem_Ici.mpr (hx.trans hθ)) hθ

/-- The Joe. -/
theorem joe_far {rows : List Dense} (h : ∀ q ∈ rows, q.Legal) {x d : ℝ} (hx : 1 ≤ x)
    (hd : HasDerivAt (total joeSide rows) d x) (h0 : d ≤ 0) :
    ∀ θ, x ≤ θ → lik rows (joe θ) ≤ total joeSide rows x := fun θ hθ =>
  dense_far (S := Ici 1) (convex_Ici 1) (fun _ _ => joe_right_concave _ _ _ _)
    (fun _ hθ _ hq => joe_density hθ hq.1 hq.2.1) h hx hd h0 θ (mem_Ici.mpr (hx.trans hθ)) hθ

/-- The Frank. -/
theorem frank_far {rows : List Dense} (h : ∀ q ∈ rows, q.Legal) {x d : ℝ} (hx : 0 < x)
    (hd : HasDerivAt (total frankSide rows) d x) (h0 : d ≤ 0) :
    ∀ θ, x ≤ θ → lik rows (frank θ) ≤ total frankSide rows x := fun θ hθ =>
  dense_far (S := Ioi 0) (convex_Ioi 0) (fun _ _ => frank_right_concave _ _ _)
    (fun _ hθ _ hq => frank_density hθ hq.1 hq.2.1) h hx hd h0 θ (mem_Ioi.mpr (hx.trans_le hθ)) hθ

/-! ## Two series: what the code takes for the Gumbel and the Frank -/

/-- The mean of logs is at most the log of the mean (weights that need not sum to 1). -/
lemma mean_log {rows : List Dense} (hn : ∀ q ∈ rows, q.Legal) (hr : rows ≠ []) {f : Dense → ℝ}
    (hf : ∀ q ∈ rows, 0 < f q) : (rows.map fun q => q.n * Real.log (f q)).sum
      ≤ (rows.map Dense.n).sum
        * Real.log ((rows.map fun q => q.n * f q).sum / (rows.map Dense.n).sum) := by
  have pos : ∀ {g : Dense → ℝ}, (∀ q ∈ rows, 0 < g q) → 0 < (rows.map g).sum := fun {g} hg =>
    List.sum_pos _ (fun x hx => by obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hx; exact hg q hq)
      (by simpa using hr)
  have N := pos fun q hq => (hn q hq).2.2
  have M := pos fun q hq => mul_pos (hn q hq).2.2 (hf q hq)
  set m := (rows.map fun q => q.n * f q).sum / (rows.map Dense.n).sum with hm
  have m0 : 0 < m := div_pos M N
  have one : ∀ q ∈ rows, q.n * Real.log (f q) ≤ q.n * f q * m⁻¹ + q.n * (Real.log m - 1) :=
    fun q hq => by
      have := Real.log_le_sub_one_of_pos (div_pos (hf q hq) m0)
      rw [Real.log_div (hf q hq).ne' m0.ne'] at this
      have := mul_le_mul_of_nonneg_left this (hn q hq).2.2.le
      rw [div_eq_mul_inv] at this; linarith
  refine (List.sum_le_sum one).trans (le_of_eq ?_)
  have split : ∀ l : List Dense, (l.map fun q => q.n * f q * m⁻¹ + q.n * (Real.log m - 1)).sum
      = (l.map fun q => q.n * f q).sum * m⁻¹ + (l.map Dense.n).sum * (Real.log m - 1) := by
    intro l
    induction l with
    | nil => simp
    | cons q l ih => simp only [List.map_cons, List.sum_cons, ih]; ring
  rw [split, hm, inv_div, ← hm]
  have := M.ne'
  have := N.ne'
  field_simp
  ring

/-- `1 / (1 - e^(-θ)) ≤ 1 / (1 - e^(-θ/2))^2`: what the code takes for the Frank of two series is no
lower. -/
lemma frank_two_side {θ : ℝ} (h : 0 < θ) : Real.log (θ / (1 - Real.exp (-θ)))
    ≤ Real.log θ - 2 * Real.log (1 - Real.exp (-(θ / 2))) := by
  have p : Real.exp (-(θ / 2)) < 1 := exp_below_one (by linarith)
  have z := Real.exp_pos (-(θ / 2))
  have e : Real.exp (-θ) = Real.exp (-(θ / 2)) ^ 2 := by rw [← Real.exp_natCast_mul]; congr 1; push_cast; ring
  have q : 0 < 1 - Real.exp (-θ) := by rw [e]; nlinarith
  rw [Real.log_div h.ne' q.ne', ← Real.log_rpow (by linarith), sub_le_sub_iff_left]
  refine Real.log_le_log (Real.rpow_pos_of_pos (by linarith) _) ?_
  rw [e, show (2 : ℝ) = ((2 : ℕ) : ℝ) by norm_num, Real.rpow_natCast]
  nlinarith

/-- And its sum does not rise from `x` on where `n / x ≤ d`. -/
lemma frank_two_falls {n d x θ : ℝ} (hn : 0 ≤ n) (hx : 0 < x) (h : n / x ≤ d) (hθ : x ≤ θ) :
    n * (Real.log θ - 2 * Real.log (1 - Real.exp (-(θ / 2)))) - θ * d
      ≤ n * (Real.log x - 2 * Real.log (1 - Real.exp (-(x / 2)))) - x * d := by
  have h1 := Real.log_le_sub_one_of_pos (div_pos (hx.trans_le hθ) hx)
  rw [Real.log_div (hx.trans_le hθ).ne' hx.ne'] at h1
  have h2 : Real.log (1 - Real.exp (-(x / 2))) ≤ Real.log (1 - Real.exp (-(θ / 2))) := by
    refine Real.log_le_log (by linarith [exp_below_one (show -(x / 2) < 0 by linarith)]) ?_
    have := Real.exp_le_exp.mpr (show -(θ / 2) ≤ -(x / 2) by linarith)
    linarith
  have h3 : n * (θ / x - 1) ≤ d * (θ - x) := by
    have := mul_le_mul_of_nonneg_right h (sub_nonneg.mpr hθ)
    refine le_trans (le_of_eq ?_) this
    field_simp
  nlinarith [mul_le_mul_of_nonneg_left h1 hn, mul_le_mul_of_nonneg_left h2 hn]

end Surpyval.CopulasFarSeen

#print axioms Surpyval.CopulasFarSeen.dense_far
#print axioms Surpyval.CopulasFarSeen.clayton_far
#print axioms Surpyval.CopulasFarSeen.gumbel_far
#print axioms Surpyval.CopulasFarSeen.joe_far
#print axioms Surpyval.CopulasFarSeen.frank_far
#print axioms Surpyval.CopulasFarSeen.mean_log
#print axioms Surpyval.CopulasFarSeen.frank_two_side
#print axioms Surpyval.CopulasFarSeen.frank_two_falls
