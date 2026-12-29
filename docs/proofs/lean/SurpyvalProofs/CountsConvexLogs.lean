import SurpyvalProofs.CountsWindowNegBin

/-!
# Sums and products of functions whose logs are convex

The log of a sum of exponentials of linear functions is convex. Said of functions that may be 0 somewhere: `LogConv K f` is `f(s x + t y) ≤ f(x)^s f(y)^t` on the convex set `K`. Used for Theorems 18 and 28 of `docs/proofs/counts.rst`.
-/

open Real Set Filter Topology

namespace Surpyval.CountsConvexLogs

variable {V : Type*} [AddCommGroup V] [Module ℝ V] {K : Set V} {f g : V → ℝ}

/-- `f ≥ 0`, and between two points it is at most the weighted geometric mean of its values there. -/
structure LogConv (K : Set V) (f : V → ℝ) : Prop where
  convex : Convex ℝ K
  nonneg : ∀ x ∈ K, 0 ≤ f x
  mean : ∀ x ∈ K, ∀ y ∈ K, ∀ s t : ℝ, 0 < s → 0 < t → s + t = 1 → f (s • x + t • y) ≤ f x ^ s * f y ^ t

lemma LogConv.subset {K' : Set V} (h : LogConv K f) (hK : Convex ℝ K') (hs : K' ⊆ K) : LogConv K' f :=
  ⟨hK, fun x hx => h.nonneg x (hs hx), fun x hx y hy => h.mean x (hs hx) y (hs hy)⟩

/-- Where `f > 0` its log is convex. -/
lemma LogConv.log (h : LogConv K f) (pos : ∀ x ∈ K, 0 < f x) : ConvexOn ℝ K fun x => log (f x) := by
  refine ⟨h.convex, fun x hx y hy s t hs ht hst => ?_⟩
  rcases hs.eq_or_lt with rfl | hs
  · rw [zero_add] at hst; subst hst; simp
  rcases ht.eq_or_lt with rfl | ht
  · rw [add_zero] at hst; subst hst; simp
  have h1 := h.mean x hx y hy s t hs ht hst
  have p := pos _ (h.convex hx hy hs.le ht.le hst)
  have := log_le_log p h1
  rwa [log_mul (rpow_pos_of_pos (pos x hx) _).ne' (rpow_pos_of_pos (pos y hy) _).ne', log_rpow (pos x hx), log_rpow (pos y hy)] at this

lemma logConv_const (hK : Convex ℝ K) {c : ℝ} (hc : 0 ≤ c) : LogConv K fun _ => c := by
  refine ⟨hK, fun _ _ => hc, fun x _ y _ s t hs ht hst => ?_⟩
  rcases hc.eq_or_lt with rfl | hc
  · rw [zero_rpow hs.ne', zero_mul]
  · rw [← rpow_add hc, hst, rpow_one]

/-- The exponential of a linear function. -/
lemma logConv_exp (hK : Convex ℝ K) (L : V →ₗ[ℝ] ℝ) : LogConv K fun x => exp (L x) := by
  refine ⟨hK, fun _ _ => (exp_pos _).le, fun x _ y _ s t _ _ _ => le_of_eq ?_⟩
  rw [← exp_mul, ← exp_mul, ← exp_add, map_add, map_smul, map_smul, smul_eq_mul, smul_eq_mul]; congr 1; ring

lemma LogConv.mul (hf : LogConv K f) (hg : LogConv K g) : LogConv K fun x => f x * g x := by
  refine ⟨hf.convex, fun x hx => mul_nonneg (hf.nonneg x hx) (hg.nonneg x hx), fun x hx y hy s t hs ht hst => ?_⟩
  have hz := hf.convex hx hy hs.le ht.le hst
  rw [mul_rpow (hf.nonneg x hx) (hg.nonneg x hx), mul_rpow (hf.nonneg y hy) (hg.nonneg y hy)]
  calc f (s • x + t • y) * g (s • x + t • y) ≤ (f x ^ s * f y ^ t) * (g x ^ s * g y ^ t) :=
        mul_le_mul (hf.mean x hx y hy s t hs ht hst) (hg.mean x hx y hy s t hs ht hst) (hg.nonneg _ hz) (mul_nonneg (rpow_nonneg (hf.nonneg x hx) _) (rpow_nonneg (hf.nonneg y hy) _))
    _ = _ := by ring

variable {ι : Type*}

/-- Hölder's inequality for a finite sum, with weights. -/
lemma holder (F : Finset ι) {p q : ι → ℝ} (hp : ∀ i ∈ F, 0 ≤ p i) (hq : ∀ i ∈ F, 0 ≤ q i) {s t : ℝ} (hs : 0 < s) (ht : 0 < t) (hst : s + t = 1) : ∑ i ∈ F, p i ^ s * q i ^ t ≤ (∑ i ∈ F, p i) ^ s * (∑ i ∈ F, q i) ^ t := by
  have c : (1 / s).HolderConjugate (1 / t) := by
    rw [Real.holderConjugate_iff]
    refine ⟨by rw [lt_div_iff₀ hs]; linarith, by simp [hst]⟩
  have h := Real.inner_le_Lp_mul_Lq_of_nonneg F c (f := fun i => p i ^ s) (g := fun i => q i ^ t) (fun i hi => rpow_nonneg (hp i hi) _) fun i hi => rpow_nonneg (hq i hi) _
  have e1 : ∑ i ∈ F, (p i ^ s) ^ (1 / s) = ∑ i ∈ F, p i := Finset.sum_congr rfl fun i hi => by rw [← rpow_mul (hp i hi), mul_one_div_cancel hs.ne', rpow_one]
  have e2 : ∑ i ∈ F, (q i ^ t) ^ (1 / t) = ∑ i ∈ F, q i := Finset.sum_congr rfl fun i hi => by rw [← rpow_mul (hq i hi), mul_one_div_cancel ht.ne', rpow_one]
  rwa [e1, e2, one_div_one_div, one_div_one_div] at h

lemma logConv_sum (hK : Convex ℝ K) {F : Finset ι} {f : ι → V → ℝ} (h : ∀ i ∈ F, LogConv K (f i)) : LogConv K fun x => ∑ i ∈ F, f i x := by
  refine ⟨hK, fun x hx => Finset.sum_nonneg fun i hi => (h i hi).nonneg x hx, fun x hx y hy s t hs ht hst => ?_⟩
  exact (Finset.sum_le_sum fun i hi => (h i hi).mean x hx y hy s t hs ht hst).trans (holder F (fun i hi => (h i hi).nonneg x hx) (fun i hi => (h i hi).nonneg y hy) hs ht hst)

lemma LogConv.add (hf : LogConv K f) (hg : LogConv K g) : LogConv K fun x => f x + g x := by
  have := logConv_sum hf.convex (F := Finset.univ) (f := ![f, g]) fun i _ => by fin_cases i <;> [exact hf; exact hg]
  simpa [Fin.sum_univ_two] using this

lemma logConv_prod (hK : Convex ℝ K) {F : Finset ι} {f : ι → V → ℝ} (h : ∀ i ∈ F, LogConv K (f i)) : LogConv K fun x => ∏ i ∈ F, f i x := by
  classical
  induction F using Finset.induction_on with
  | empty => simpa using logConv_const hK zero_le_one
  | insert a F ha ih =>
    simp only [Finset.prod_insert ha]
    exact (h a (Finset.mem_insert_self _ _)).mul (ih fun i hi => h i (Finset.mem_insert_of_mem hi))

lemma logConv_tsum (hK : Convex ℝ K) {f : ℕ → V → ℝ} (h : ∀ i, LogConv K (f i)) (hs : ∀ x ∈ K, Summable fun i => f i x) : LogConv K fun x => ∑' i, f i x := by
  refine ⟨hK, fun x hx => tsum_nonneg fun i => (h i).nonneg x hx, fun x hx y hy s t hs' ht hst => ?_⟩
  have hz := hK hx hy hs'.le ht.le hst
  refine Real.tsum_le_of_sum_range_le (fun i => (h i).nonneg _ hz) fun n => ?_
  refine ((logConv_sum hK (F := Finset.range n) fun i _ => h i).mean x hx y hy s t hs' ht hst).trans ?_
  have p1 := (hs x hx).sum_le_tsum (Finset.range n) fun i _ => (h i).nonneg x hx
  have p2 := (hs y hy).sum_le_tsum (Finset.range n) fun i _ => (h i).nonneg y hy
  have n1 := Finset.sum_nonneg (s := Finset.range n) fun i _ => (h i).nonneg x hx
  have n2 := Finset.sum_nonneg (s := Finset.range n) fun i _ => (h i).nonneg y hy
  exact mul_le_mul (rpow_le_rpow n1 p1 hs'.le) (rpow_le_rpow n2 p2 ht.le) (rpow_nonneg n2 _) (rpow_nonneg (n1.trans p1) _)

/-- A convex function on a rectangle is at most its value at some corner. -/
lemma corner_highest {u0 u1 v0 v1 : ℝ} {h : ℝ × ℝ → ℝ} (hc : ConvexOn ℝ (Icc u0 u1 ×ˢ Icc v0 v1) h) {M : ℝ} (h00 : h (u0, v0) ≤ M) (h01 : h (u0, v1) ≤ M) (h10 : h (u1, v0) ≤ M) (h11 : h (u1, v1) ≤ M) {x : ℝ × ℝ} (hx : x ∈ Icc u0 u1 ×ˢ Icc v0 v1) : h x ≤ M := by
  obtain ⟨⟨a1, a2⟩, b1, b2⟩ := hx
  have hu : u0 ≤ u1 := a1.trans a2
  have hv : v0 ≤ v1 := b1.trans b2
  have side : ∀ u ∈ Icc u0 u1, h (u, v0) ≤ M → h (u, v1) ≤ M → h (u, x.2) ≤ M := fun u hu' l1 l2 => by
    have c : ConvexOn ℝ (Icc v0 v1) fun v => h (u, v) := by
      refine ⟨convex_Icc _ _, fun p hp q hq s t hs ht hst => ?_⟩
      have := hc.2 (x := (u, p)) ⟨hu', hp⟩ (y := (u, q)) ⟨hu', hq⟩ hs ht hst
      have e : s • (u, p) + t • (u, q) = (u, s • p + t • q) := Prod.ext (by simp only [Prod.smul_mk, Prod.mk_add_mk, smul_eq_mul]; rw [← add_mul, hst, one_mul]) rfl
      rwa [e] at this
    exact (c.le_max_of_mem_Icc (left_mem_Icc.mpr hv) (right_mem_Icc.mpr hv) ⟨b1, b2⟩).trans (max_le l1 l2)
  have c : ConvexOn ℝ (Icc u0 u1) fun u => h (u, x.2) := by
    refine ⟨convex_Icc _ _, fun p hp q hq s t hs ht hst => ?_⟩
    have := hc.2 (x := (p, x.2)) ⟨hp, b1, b2⟩ (y := (q, x.2)) ⟨hq, b1, b2⟩ hs ht hst
    have e : s • (p, x.2) + t • (q, x.2) = (s • p + t • q, x.2) := Prod.ext rfl (by simp only [Prod.smul_mk, Prod.mk_add_mk, smul_eq_mul]; rw [← add_mul, hst, one_mul])
    rwa [e] at this
  exact (c.le_max_of_mem_Icc (left_mem_Icc.mpr hu) (right_mem_Icc.mpr hu) ⟨a1, a2⟩).trans (max_le (side u0 (left_mem_Icc.mpr hu) h00 h01) (side u1 (right_mem_Icc.mpr hu) h10 h11))

end Surpyval.CountsConvexLogs
