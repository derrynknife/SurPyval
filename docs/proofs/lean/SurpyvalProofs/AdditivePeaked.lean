import SurpyvalProofs.AdditiveMoreLaws

/-!
# Additive hazards: laws whose density gathers at an age

For the section "More baselines" of Theorem A1 of `docs/proofs/additive_distributional.rst`: the Gamma, the Beta and the InverseGaussian, whose densities gather at `A` and are below their exponential tangents. The page takes the limits from Chebyshev, a central limit theorem and
Stirling's formula. Here all of them come from tangents: next to `A`, at `p < A < q`, the slope of the log of the density is of the size `σ` and of both signs, and `σ` goes to infinity while `σ (q - A)` and `σ (A - p)` stay between two bounds (`Peaked`). Then the chance to be above `A` stays between two
numbers inside `(0, 1)`, the hazard at `A` is at least of the size `σ`, and the chance to be on the wrong side of another age falls as `e ^ (- σ ·)` (`peaked_gathers`).

The baselines are changed after a last age `m`, that of the data: the hazard goes on as it is at `m` (`onward`). So a law that ends, as the Beta, needs no word of its own.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.AdditivePeaked

open Surpyval.AdditiveDefinitions Surpyval.AdditiveIntervals Surpyval.AdditiveMoreLaws

/-- The baseline of a law with the density `f`, times any number. -/
noncomputable def densBase (f : ℝ → ℝ) : Base where
  haz x := f x / ∫ u in Ioi x, f u
  cum x := -log ((∫ u in Ioi x, f u) / ∫ u in Ioi 0, f u)

open Classical in
/-- A baseline that goes on after `m` with the hazard that it has there. -/
noncomputable def onward (B : Base) (m : ℝ) : Base where
  haz x := if x ≤ m then B.haz x else B.haz m
  cum x := if x ≤ m then B.cum x else B.cum m + (x - m) * B.haz m

/-- The density `f` gathers at `A`: up to the age `m` its log has the slope `ψ`, and lies below its tangents, everywhere; and at `p < A < q` that slope is of the size `σ` and of both signs. -/
structure Peaked (f ψ : ℝ → ℝ) (A m p q σ k K : ℝ) : Prop where
  nonneg : ∀ u > 0, 0 ≤ f u
  int : IntegrableOn f (Ioi 0)
  pos : ∀ t, 0 < t → t ≤ m → 0 < f t
  slope : ∀ t, 0 < t → t ≤ m → HasDerivAt f (f t * ψ t) t
  below : ∀ t, 0 < t → t ≤ m → ∀ u > 0, f u ≤ f t * exp (ψ t * (u - t))
  p_pos : 0 < p
  p_lt : p < A
  lt_q : A < q
  q_le : q ≤ m
  σ_pos : 0 < σ
  left : σ ≤ ψ p
  right : ψ q ≤ -σ
  size : ∀ u, p ≤ u → u ≤ q → |ψ u| ≤ K * σ
  wide_left : k ≤ σ * (A - p) ∧ σ * (A - p) ≤ K
  wide_right : k ≤ σ * (q - A) ∧ σ * (q - A) ≤ K

section One

variable {f ψ : ℝ → ℝ} {A m p q σ k K : ℝ}

/-- The integral of an exponential from `x` on. -/
lemma tail_exp {c ψ t : ℝ} (hψ : ψ < 0) (x : ℝ) : IntegrableOn (fun u => c * exp (ψ * (u - t))) (Ioi x) ∧ ∫ u in Ioi x, c * exp (ψ * (u - t)) = c * exp (ψ * (x - t)) / -ψ := by
  have e : ∀ u, c * exp (ψ * (u - t)) = c * exp (-(ψ * t)) * exp (ψ * u) := fun u => by rw [mul_assoc, ← exp_add]; congr 2; ring
  simp only [e]
  refine ⟨(integrableOn_exp_mul_Ioi hψ x).const_mul _, ?_⟩
  rw [integral_const_mul, integral_exp_mul_Ioi hψ, neg_div, ← div_neg]; ring

/-- And up to `x`. -/
lemma head_exp {c ψ t : ℝ} (hψ : 0 < ψ) (x : ℝ) : IntegrableOn (fun u => c * exp (ψ * (u - t))) (Iic x) ∧ ∫ u in Iic x, c * exp (ψ * (u - t)) = c * exp (ψ * (x - t)) / ψ := by
  have e : ∀ u, c * exp (ψ * (u - t)) = c * exp (-(ψ * t)) * exp (ψ * u) := fun u => by rw [mul_assoc, ← exp_add]; congr 2; ring
  simp only [e]
  refine ⟨(integrableOn_exp_mul_Iic hψ x).const_mul _, ?_⟩
  rw [integral_const_mul, integral_exp_mul_Iic hψ]; ring

namespace Peaked

variable (h : Peaked f ψ A m p q σ k K)
include h

lemma A_pos : 0 < A := h.p_pos.trans h.p_lt
lemma A_lt : A < m := h.lt_q.trans_le h.q_le
lemma q_pos : 0 < q := h.A_pos.trans h.lt_q

lemma nonneg_ae (x : ℝ) (hx : 0 ≤ x) : 0 ≤ᵐ[volume.restrict (Ioi x)] f := by
  filter_upwards [ae_restrict_mem measurableSet_Ioi] with u hu using h.nonneg u (hx.trans_lt hu)

lemma int_from {x : ℝ} (hx : 0 ≤ x) : IntegrableOn f (Ioi x) := h.int.mono_set (Ioi_subset_Ioi hx)

/-- What is above an age is at most what the tangent at `t` has there. -/
lemma above_le {t x : ℝ} (ht : 0 < t) (htm : t ≤ m) (hψ : ψ t < 0) (hx : 0 ≤ x) : ∫ u in Ioi x, f u ≤ f t * exp (ψ t * (x - t)) / -ψ t := by
  obtain ⟨h1, h2⟩ := tail_exp (c := f t) (t := t) hψ x
  rw [← h2]
  exact setIntegral_mono_on (h.int_from hx) h1 measurableSet_Ioi fun u hu => h.below t ht htm u (hx.trans_lt hu)

/-- What is between 0 and an age, too. -/
lemma up_to_le {t x : ℝ} (ht : 0 < t) (htm : t ≤ m) (hψ : 0 < ψ t) : ∫ u in Ioc 0 x, f u ≤ f t * exp (ψ t * (x - t)) / ψ t := by
  obtain ⟨h1, h2⟩ := head_exp (c := f t) (t := t) hψ x
  rw [← h2]
  refine (setIntegral_mono_on (h.int.mono_set Ioc_subset_Ioi_self) (h1.mono_set Ioc_subset_Iic_self) measurableSet_Ioc fun u hu => h.below t ht htm u hu.1).trans ?_
  refine setIntegral_mono_set h1 (Eventually.of_forall fun u => ?_) (Eventually.of_forall fun u hu => hu.2)
  exact mul_nonneg (h.pos t ht htm).le (exp_pos _).le

lemma split {x : ℝ} (hx : 0 ≤ x) : ∫ u in Ioi 0, f u = (∫ u in Ioc 0 x, f u) + ∫ u in Ioi x, f u := by
  rw [← setIntegral_union (Ioc_disjoint_Ioi le_rfl) measurableSet_Ioi (h.int.mono_set Ioc_subset_Ioi_self) (h.int_from hx), Ioc_union_Ioi_eq_Ioi hx]

lemma K_pos : 0 < K * σ := by
  have := h.size p le_rfl (h.p_lt.trans h.lt_q).le
  have := h.left; have := h.σ_pos; have := le_abs_self (ψ p); linarith

lemma K_nonneg : 0 ≤ K := by have := h.K_pos; have := h.σ_pos; by_contra hn; nlinarith [not_le.1 hn]

/-- On the window the density is at least a share of that at `A`. -/
lemma window_ge {u : ℝ} (h1 : p ≤ u) (h2 : u ≤ q) : f A * exp (-(K * K)) ≤ f u := by
  have hu : 0 < u := h.p_pos.trans_le h1
  have hum := h2.trans h.q_le
  have a1 := h.below u hu hum A h.A_pos
  have a2 : ψ u * (A - u) ≤ K * K := by
    have b1 : ψ u * (A - u) ≤ |ψ u| * |A - u| := by rw [← abs_mul]; exact le_abs_self _
    have b2 : σ * |A - u| ≤ K := by
      rcases abs_cases (A - u) with ⟨c, _⟩ | ⟨c, _⟩ <;> rw [c]
      · exact (mul_le_mul_of_nonneg_left (by linarith) h.σ_pos.le).trans h.wide_left.2
      · exact (mul_le_mul_of_nonneg_left (by linarith) h.σ_pos.le).trans h.wide_right.2
    have b3 := mul_le_mul_of_nonneg_right (h.size u h1 h2) (abs_nonneg (A - u))
    have b4 := mul_le_mul_of_nonneg_left b2 h.K_nonneg
    linarith
  have a3 := a1.trans (mul_le_mul_of_nonneg_left (exp_le_exp.2 a2) (h.pos u hu hum).le)
  rw [exp_neg, ← div_eq_mul_inv, div_le_iff₀ (exp_pos _)]; exact a3

/-- At the ends of the window it is at most a number times that at `A`. -/
lemma window_le {u : ℝ} (h1 : p ≤ u) (h2 : u ≤ q) : f u ≤ f A * exp (K * K) := by
  refine (h.below A h.A_pos h.A_lt.le u (h.p_pos.trans_le h1)).trans (mul_le_mul_of_nonneg_left (exp_le_exp.2 ?_) (h.pos A h.A_pos h.A_lt.le).le)
  have b1 : ψ A * (u - A) ≤ |ψ A| * |u - A| := by rw [← abs_mul]; exact le_abs_self _
  have b2 : σ * |u - A| ≤ K := by
    rcases abs_cases (u - A) with ⟨c, _⟩ | ⟨c, _⟩ <;> rw [c]
    · exact (mul_le_mul_of_nonneg_left (by linarith) h.σ_pos.le).trans h.wide_right.2
    · exact (mul_le_mul_of_nonneg_left (by linarith) h.σ_pos.le).trans h.wide_left.2
  have b3 := mul_le_mul_of_nonneg_right (h.size A h.p_lt.le h.lt_q.le) (abs_nonneg (u - A))
  have b4 := mul_le_mul_of_nonneg_left b2 h.K_nonneg
  linarith

/-- An interval of the window has at least its length times that share. -/
lemma window_int {a b : ℝ} (ha : p ≤ a) (hb : b ≤ q) (hab : a ≤ b) : (b - a) * (f A * exp (-(K * K))) ≤ ∫ u in Ioc a b, f u := by
  have h1 : ∫ _ in Ioc a b, f A * exp (-(K * K)) ≤ ∫ u in Ioc a b, f u :=
    setIntegral_mono_on (integrableOn_const (by simp)) (h.int.mono_set fun u hu => (h.p_pos.trans_le ha).trans hu.1) measurableSet_Ioc fun u hu => h.window_ge (ha.trans hu.1.le) (hu.2.trans hb)
  rwa [setIntegral_const, smul_eq_mul, Real.volume_real_Ioc_of_le hab] at h1

lemma above_pos {x : ℝ} (hx : 0 ≤ x) (hxm : x < m) : 0 < ∫ u in Ioi x, f u := by
  refine (setIntegral_pos_iff_support_of_nonneg_ae (h.nonneg_ae x hx) (h.int_from hx)).2 ?_
  refine lt_of_lt_of_le ?_ (measure_mono (show Ioo x m ⊆ Function.support f ∩ Ioi x from fun u hu => ⟨(h.pos u (hx.trans_lt hu.1) hu.2.le).ne', hu.1⟩))
  rw [Real.volume_Ioo]; exact ENNReal.ofReal_pos.2 (by linarith)

/-- (the page's bounds) The chances above and up to `A` are both at least a number that does not depend on the law. -/
lemma shares : k * exp (-(K * K)) * f A ≤ σ * ∫ u in Ioi A, f u ∧ k * exp (-(K * K)) * f A ≤ σ * ∫ u in Ioc 0 A, f u ∧
    σ * ∫ u in Ioi A, f u ≤ exp (K * K) * exp (K * K) * f A ∧ σ * ∫ u in Ioc 0 A, f u ≤ exp (K * K) * exp (K * K) * f A := by
  have hfA := h.pos A h.A_pos h.A_lt.le
  have hσ := h.σ_pos
  have hc : 0 < f A * exp (-(K * K)) := by positivity
  refine ⟨?_, ?_, ?_, ?_⟩
  · have h1 := h.window_int h.p_lt.le le_rfl h.lt_q.le
    have h2 : ∫ u in Ioc A q, f u ≤ ∫ u in Ioi A, f u := setIntegral_mono_set (h.int_from h.A_pos.le) (h.nonneg_ae A h.A_pos.le) (Eventually.of_forall fun u hu => hu.1)
    have h3 := mul_le_mul_of_nonneg_left (h1.trans h2) hσ.le
    have h4 := mul_le_mul_of_nonneg_right h.wide_right.1 hc.le
    linarith
  · have h1 := h.window_int le_rfl h.lt_q.le h.p_lt.le
    have h2 : ∫ u in Ioc p A, f u ≤ ∫ u in Ioc 0 A, f u := by
      refine setIntegral_mono_set (h.int.mono_set Ioc_subset_Ioi_self) ?_ (Eventually.of_forall fun u hu => ⟨h.p_pos.trans hu.1, hu.2⟩)
      filter_upwards [ae_restrict_mem measurableSet_Ioc] with u hu using h.nonneg u hu.1
    have h3 := mul_le_mul_of_nonneg_left (h1.trans h2) hσ.le
    have h4 := mul_le_mul_of_nonneg_right h.wide_left.1 hc.le
    linarith
  · have hψ : ψ q < 0 := by linarith [h.right]
    have h1 := h.above_le h.q_pos h.q_le hψ h.A_pos.le
    have h2 : exp (ψ q * (A - q)) ≤ exp (K * K) := exp_le_exp.2 (by
      have a1 := h.size q (h.p_lt.trans h.lt_q).le le_rfl
      rw [abs_of_neg hψ] at a1
      have a2 := mul_le_mul_of_nonneg_right a1 (sub_pos.2 h.lt_q).le
      have a3 := mul_le_mul_of_nonneg_left h.wide_right.2 h.K_nonneg
      linarith)
    have h3 := mul_le_mul (h.window_le (h.p_lt.trans h.lt_q).le le_rfl) h2 (exp_pos _).le (by positivity)
    have h4 : σ * (f q * exp (ψ q * (A - q)) / -ψ q) ≤ f q * exp (ψ q * (A - q)) := by
      rw [mul_div_assoc', div_le_iff₀ (by linarith), mul_comm σ]
      exact mul_le_mul_of_nonneg_left (by linarith [h.right]) (mul_nonneg (h.pos q h.q_pos h.q_le).le (exp_pos _).le)
    have h5 := mul_le_mul_of_nonneg_left h1 hσ.le
    linarith
  · have hψ : 0 < ψ p := by linarith [h.left]
    have hpm : p ≤ m := (h.p_lt.trans h.A_lt).le
    have h1 := h.up_to_le (x := A) h.p_pos hpm hψ
    have h2 : exp (ψ p * (A - p)) ≤ exp (K * K) := exp_le_exp.2 (by
      have a1 := h.size p le_rfl (h.p_lt.trans h.lt_q).le
      rw [abs_of_pos hψ] at a1
      have a2 := mul_le_mul_of_nonneg_right a1 (sub_pos.2 h.p_lt).le
      have a3 := mul_le_mul_of_nonneg_left h.wide_left.2 h.K_nonneg
      linarith)
    have h3 := mul_le_mul (h.window_le le_rfl (h.p_lt.trans h.lt_q).le) h2 (exp_pos _).le (by positivity)
    have h4 : σ * (f p * exp (ψ p * (A - p)) / ψ p) ≤ f p * exp (ψ p * (A - p)) := by
      rw [mul_div_assoc', div_le_iff₀ hψ, mul_comm σ]
      exact mul_le_mul_of_nonneg_left h.left (mul_nonneg (h.pos p h.p_pos hpm).le (exp_pos _).le)
    have h5 := mul_le_mul_of_nonneg_left h1 hσ.le
    linarith

/-- Past `q` the chance falls as an exponential, and before `p`. -/
lemma far {x : ℝ} (hk : 0 < k) : (q ≤ x → k * exp (-(K * K)) * ∫ u in Ioi x, f u ≤ exp (K * K) * exp (K - σ * (x - A)) * ∫ u in Ioi 0, f u) ∧
    (0 < x → x ≤ p → k * exp (-(K * K)) * ∫ u in Ioc 0 x, f u ≤ exp (K * K) * exp (K - σ * (A - x)) * ∫ u in Ioi 0, f u) := by
  have hσ := h.σ_pos
  have hfA := h.pos A h.A_pos h.A_lt.le
  obtain ⟨s1, s2, -, -⟩ := h.shares
  have hc : 0 < k * exp (-(K * K)) := by positivity
  have hsp := h.split h.A_pos.le
  have n1 : 0 ≤ ∫ u in Ioc 0 A, f u := setIntegral_nonneg measurableSet_Ioc fun u hu => h.nonneg u hu.1
  have hT : k * exp (-(K * K)) * f A ≤ σ * ∫ u in Ioi 0, f u := by rw [hsp, mul_add]; linarith [mul_nonneg hσ.le n1]
  constructor
  · intro hx
    have hψ : ψ q < 0 := by linarith [h.right]
    have h1 := h.above_le h.q_pos h.q_le hψ (h.q_pos.le.trans hx)
    have h2 : exp (ψ q * (x - q)) ≤ exp (K - σ * (x - A)) := exp_le_exp.2 (by
      have a1 := mul_le_mul_of_nonneg_right h.right (sub_nonneg.2 hx)
      linarith [h.wide_right.2])
    have h3 := mul_le_mul (h.window_le (h.p_lt.trans h.lt_q).le le_rfl) h2 (exp_pos _).le (by positivity)
    have h4 : σ * (f q * exp (ψ q * (x - q)) / -ψ q) ≤ f q * exp (ψ q * (x - q)) := by
      rw [mul_div_assoc', div_le_iff₀ (by linarith), mul_comm σ]
      exact mul_le_mul_of_nonneg_left (by linarith [h.right]) (mul_nonneg (h.pos q h.q_pos h.q_le).le (exp_pos _).le)
    have h5 := mul_le_mul_of_nonneg_left h1 hσ.le
    have h6 := mul_le_mul_of_nonneg_left (h5.trans (h4.trans h3)) hc.le
    have h7 := mul_le_mul_of_nonneg_left hT (show 0 ≤ exp (K * K) * exp (K - σ * (x - A)) by positivity)
    refine le_of_mul_le_mul_left ?_ hσ
    linarith
  · intro hx0 hx
    have hψ : 0 < ψ p := by linarith [h.left]
    have hpm : p ≤ m := (h.p_lt.trans h.A_lt).le
    have h1 := h.up_to_le (x := x) h.p_pos hpm hψ
    have h2 : exp (ψ p * (x - p)) ≤ exp (K - σ * (A - x)) := exp_le_exp.2 (by
      have a1 := mul_le_mul_of_nonneg_right h.left (sub_nonneg.2 hx)
      linarith [h.wide_left.2])
    have h3 := mul_le_mul (h.window_le le_rfl (h.p_lt.trans h.lt_q).le) h2 (exp_pos _).le (by positivity)
    have h4 : σ * (f p * exp (ψ p * (x - p)) / ψ p) ≤ f p * exp (ψ p * (x - p)) := by
      rw [mul_div_assoc', div_le_iff₀ hψ, mul_comm σ]
      exact mul_le_mul_of_nonneg_left h.left (mul_nonneg (h.pos p h.p_pos hpm).le (exp_pos _).le)
    have h5 := mul_le_mul_of_nonneg_left h1 hσ.le
    have h6 := mul_le_mul_of_nonneg_left (h5.trans (h4.trans h3)) hc.le
    have h7 := mul_le_mul_of_nonneg_left hT (show 0 ≤ exp (K * K) * exp (K - σ * (A - x)) by positivity)
    refine le_of_mul_le_mul_left ?_ hσ
    linarith

/-- The slope of the chance to be above. -/
lemma above_slope {x : ℝ} (hx : 0 < x) (hxm : x ≤ m) : HasDerivAt (fun x => ∫ u in Ioi x, f u) (-f x) x := by
  have hd := (h.slope x hx hxm).continuousAt
  have h1 : ∀ᶠ y in 𝓝 x, ∫ u in Ioi y, f u = (∫ u in Ioi 0, f u) - ∫ u in (0 : ℝ)..y, f u := by
    filter_upwards [lt_mem_nhds hx] with y hy
    rw [intervalIntegral.integral_of_le hy.le, h.split hy.le]; ring
  have h2 : IntervalIntegrable f volume 0 x := (intervalIntegrable_iff_integrableOn_Ioc_of_le hx.le).2 (h.int.mono_set Ioc_subset_Ioi_self)
  have h3 : StronglyMeasurableAtFilter f (𝓝 x) := ⟨Ioi 0, Ioi_mem_nhds hx, h.int.aestronglyMeasurable⟩
  have h4 := (intervalIntegral.integral_hasDerivAt_right h2 h3 hd).const_sub (∫ u in Ioi 0, f u)
  exact h4.congr_of_eventuallyEq h1

lemma base_slope {x : ℝ} (hx : 0 < x) (hxm : x < m) : HasDerivAt (densBase f).cum ((densBase f).haz x) x := by
  have hS := h.above_pos hx.le hxm
  have hT := h.above_pos le_rfl (h.A_pos.trans h.A_lt)
  have h1 := (((h.above_slope hx hxm.le).div_const (∫ u in Ioi 0, f u)).log (div_pos hS hT).ne').neg
  refine h1.congr_deriv ?_
  simp only [densBase]; field_simp

/-- **Lemma A1**, for these laws: up to `m` the hazard rises. -/
lemma rises : MonotoneOn (densBase f).haz (Ioo 0 m) := by
  have hd : ∀ x ∈ Ioo 0 m, HasDerivAt (densBase f).haz ((densBase f).haz x * (ψ x + (densBase f).haz x)) x := fun x hx => by
    have hS := h.above_pos hx.1.le hx.2
    refine ((h.slope x hx.1 hx.2.le).div (h.above_slope hx.1 hx.2.le) hS.ne').congr_deriv ?_
    simp only [densBase]; field_simp; ring
  refine monotoneOn_of_deriv_nonneg (convex_Ioo 0 m) (fun x hx => (hd x hx).continuousAt.continuousWithinAt) (fun x hx => (hd x (interior_subset hx)).differentiableAt.differentiableWithinAt) fun x hx => ?_
  have hx := interior_subset hx
  have hS := h.above_pos hx.1.le hx.2
  have hf := h.pos x hx.1 hx.2.le
  rw [(hd x hx).deriv]
  have hz : 0 ≤ (densBase f).haz x := (div_pos hf hS).le
  refine mul_nonneg hz ?_
  rcases le_or_gt 0 (ψ x) with h0 | h0
  · linarith
  · have h1 := h.above_le hx.1 hx.2.le h0 hx.1.le
    rw [sub_self, mul_zero, exp_zero, mul_one, le_div_iff₀ (by linarith)] at h1
    have : -ψ x ≤ (densBase f).haz x := by simp only [densBase]; rw [le_div_iff₀ hS]; linarith
    linarith

end Peaked

end One

/-! ## Going on after the last age -/

lemma onward_le (B : Base) {m x : ℝ} (hx : x ≤ m) : (onward B m).haz x = B.haz x ∧ (onward B m).cum x = B.cum x := by simp [onward, hx]

lemma onward_slope {B : Base} {m x : ℝ} (hx : 0 < x) (hs : ∀ x, 0 < x → x ≤ m → HasDerivAt B.cum (B.haz x) x) : HasDerivAt (onward B m).cum ((onward B m).haz x) x := by
  have hline : ∀ x, HasDerivAt (fun x => B.cum m + (x - m) * B.haz m) (B.haz m) x := fun x => by
    simpa using (((hasDerivAt_id x).sub_const m).mul_const (B.haz m)).const_add (B.cum m)
  rcases lt_trichotomy x m with h | h | h
  · rw [(onward_le B h.le).1]
    refine (hs x hx h.le).congr_of_eventuallyEq ?_
    filter_upwards [gt_mem_nhds h] with y hy using (onward_le B hy.le).2
  · subst h
    rw [(onward_le B le_rfl).1, ← hasDerivWithinAt_univ, ← Iic_union_Ici (a := x)]
    refine HasDerivWithinAt.union ?_ ?_
    · exact (hs x hx le_rfl).hasDerivWithinAt.congr (fun y hy => (onward_le B hy).2) (onward_le B le_rfl).2
    · refine (hline x).hasDerivWithinAt.congr (fun y hy => ?_) (by simp [onward])
      rcases (show x ≤ y from hy).eq_or_lt with rfl | hy
      · simp [onward]
      · simp [onward, not_le.2 hy]
  · have : (onward B m).haz x = B.haz m := by simp [onward, not_le.2 h]
    rw [this]
    refine (hline x).congr_of_eventuallyEq ?_
    filter_upwards [lt_mem_nhds h] with y hy
    simp [onward, not_le.2 hy]

/-- **More baselines** of additive_distributional.rst. A path of densities that gather at `A`, with `σ → ∞` and the same `k` and `K` all along, is one of baselines that gather there evenly, along some part of the path; each is changed only after the age `m`. -/
theorem peaked_gathers {f ψ : ℝ → ℝ → ℝ} {p q σ : ℝ → ℝ} {A m k K : ℝ} (hk : 0 < k) (hσ : Tendsto σ atTop atTop) (h : ∀ᶠ s in atTop, ∃ m' > m, Peaked (f s) (ψ s) A m' (p s) (q s) (σ s) k K) (hAm : A < m) :
    ∃ U : Ultrafilter ℝ, (U : Filter ℝ) ≤ atTop ∧ GathersEvenly U (fun s => onward (densBase (f s)) m) A fun _ => True := by
  have hA : 0 < A := by obtain ⟨s, m', -, hs⟩ := h.exists; exact hs.A_pos
  have hm : 0 < m := hA.trans hAm
  set η := k * exp (-(K * K)) with hη
  have hη0 : 0 < η := by positivity
  set Λ := exp (K * K) * exp (K * K) with hΛ
  have hΛ0 : 0 < Λ := by positivity
  -- the chances above, over the whole
  let S : ℝ → ℝ → ℝ := fun s x => (∫ u in Ioi x, f s u) / ∫ u in Ioi 0, f s u
  have hS : ∀ᶠ s in atTop, (∀ x, 0 ≤ x → x ≤ m → 0 < S s x ∧ S s x ≤ 1) ∧ η / (2 * Λ) ≤ S s A ∧ S s A ≤ 1 - η / (2 * Λ) ∧ σ s / Λ ≤ (densBase (f s)).haz A := by
    filter_upwards [h] with s hs
    obtain ⟨m', hm', hs⟩ := hs
    have hT := hs.above_pos le_rfl (hm.trans hm')
    have hSA := hs.above_pos hA.le (hAm.trans hm')
    obtain ⟨s1, s2, s3, s4⟩ := hs.shares
    have hsp := hs.split hA.le
    have hσ0 := hs.σ_pos
    have hfA := hs.pos A hA hs.A_lt.le
    have hT2 : σ s * ∫ u in Ioi 0, f s u ≤ 2 * Λ * f s A := by rw [hsp, mul_add]; linarith
    have key : ∀ I : ℝ, η * f s A ≤ σ s * I → η / (2 * Λ) * ∫ u in Ioi 0, f s u ≤ I := fun I hI => by
      refine le_of_mul_le_mul_left ?_ hσ0
      have := mul_le_mul_of_nonneg_left hT2 (show 0 ≤ η / (2 * Λ) by positivity)
      have e : η / (2 * Λ) * (2 * Λ * f s A) = η * f s A := by field_simp
      rw [e] at this; linarith
    refine ⟨fun x hx hxm => ⟨div_pos (hs.above_pos hx (hxm.trans_lt hm')) hT, (div_le_one hT).2 ?_⟩, ?_, ?_, ?_⟩
    · exact setIntegral_mono_set hs.int (hs.nonneg_ae 0 le_rfl) (Eventually.of_forall fun u hu => hx.trans_lt hu)
    · rw [le_div_iff₀ hT]; exact key _ s1
    · have := key _ s2
      rw [div_le_iff₀ hT]; linarith
    · simp only [densBase]; rw [div_le_div_iff₀ hΛ0 hSA]; linarith
  -- a part of the path along which the chance above `A` has a limit
  let U : Ultrafilter ℝ := Ultrafilter.of atTop
  have hU : (U : Filter ℝ) ≤ atTop := Ultrafilter.of_le _
  set a := η / (2 * Λ) with ha
  have ha0 : 0 < a := by positivity
  obtain ⟨c, hc, hcl⟩ := (isCompact_Icc (a := a) (b := 1 - a)).ultrafilter_le_nhds (U.map fun s => S s A) (by
    rw [Ultrafilter.coe_map, le_principal_iff]; exact hU (hS.mono fun s hs => ⟨hs.2.1, hs.2.2.1⟩))
  have hcl : Tendsto (fun s => S s A) U (𝓝 c) := hcl
  have hc0 : 0 < c := ha0.trans_le hc.1
  have hc1 : c < 1 := by linarith [hc.2]
  have hfar : ∀ x, Tendsto (fun s => exp (K * K) * exp (K - σ s * x) / η) atTop (𝓝 0) ∨ x ≤ 0 := fun x => by
    rcases le_or_gt x 0 with hx | hx
    · exact Or.inr hx
    · left
      have h1 : Tendsto (fun s => K - σ s * x) atTop atBot := tendsto_atBot_add_const_left _ K (tendsto_neg_atTop_atBot.comp (hσ.atTop_mul_const hx))
      have := ((tendsto_exp_atBot.comp h1).const_mul (exp (K * K))).div_const η
      simpa using this
  have hafter : ∀ x, A < x → x ≤ m → Tendsto (fun s => S s x) atTop (𝓝 0) := fun x hx hxm => by
    refine squeeze_zero' (hS.mono fun s hs => (hs.1 x (hA.trans hx).le hxm).1.le) ?_ ((hfar (x - A)).resolve_right (by linarith))
    filter_upwards [h, (hσ.atTop_mul_const (sub_pos.2 hx)).eventually_ge_atTop K] with s hs h2
    obtain ⟨m', hm', hs⟩ := hs
    have hT := hs.above_pos le_rfl (hm.trans hm')
    have hqx : q s ≤ x := by
      have := hs.wide_right.2; have := hs.σ_pos
      have : σ s * (q s - A) ≤ σ s * (x - A) := by linarith
      have := le_of_mul_le_mul_left this hs.σ_pos; linarith
    have h3 := (hs.far (x := x) hk).1 hqx
    rw [div_le_div_iff₀ hT hη0]; linarith
  have hbefore : ∀ x, 0 < x → x < A → Tendsto (fun s => S s x) atTop (𝓝 1) := fun x hx0 hx => by
    have h1 : Tendsto (fun s => 1 - S s x) atTop (𝓝 0) := by
      refine squeeze_zero' (hS.mono fun s hs => sub_nonneg.2 (hs.1 x hx0.le (hx.trans hAm).le).2) ?_ ((hfar (A - x)).resolve_right (by linarith))
      filter_upwards [h, (hσ.atTop_mul_const (sub_pos.2 hx)).eventually_ge_atTop K] with s hs h2
      obtain ⟨m', hm', hs⟩ := hs
      have hT := hs.above_pos le_rfl (hm.trans hm')
      have hpx : x ≤ p s := by
        have := hs.wide_left.2
        have : σ s * (A - p s) ≤ σ s * (A - x) := by linarith
        have := le_of_mul_le_mul_left this hs.σ_pos; linarith
      have h3 := (hs.far (x := x) hk).2 hx0 hpx
      have e : 1 - S s x = (∫ u in Ioc 0 x, f s u) / ∫ u in Ioi 0, f s u := by
        simp only [S]; rw [eq_div_iff hT.ne', sub_mul, div_mul_cancel₀ _ hT.ne', hs.split hx0.le]; ring
      rw [e, div_le_div_iff₀ hT hη0]; linarith
    simpa using h1.const_sub 1
  -- the five things
  have hslope : ∀ᶠ s in atTop, ∀ x, 0 < x → x ≤ m → HasDerivAt (densBase (f s)).cum ((densBase (f s)).haz x) x := h.mono fun s ⟨m', hm', hs⟩ x hx hxm => hs.base_slope hx (hxm.trans_lt hm')
  have hrise : ∀ᶠ s in atTop, MonotoneOn (densBase (f s)).haz (Ioc 0 m) := h.mono fun s ⟨m', hm', hs⟩ => hs.rises.mono fun x hx => ⟨hx.1, hx.2.trans_lt hm'⟩
  have hhaz : ∀ᶠ s in atTop, ∀ x, 0 < x → x ≤ m → 0 ≤ (densBase (f s)).haz x := h.mono fun s ⟨m', hm', hs⟩ x hx hxm =>
    div_nonneg (hs.nonneg x hx) (hs.above_pos hx.le (hxm.trans_lt hm')).le
  have hcum : ∀ᶠ s in atTop, ∀ x, 0 ≤ x → x ≤ m → 0 ≤ (densBase (f s)).cum x := hS.mono fun s hs x hx hxm => neg_nonneg.2 (log_nonpos (hs.1 x hx hxm).1.le (hs.1 x hx hxm).2)
  have hinf : ∀ x, A < x → x ≤ m → Tendsto (fun s => (densBase (f s)).cum x) atTop atTop := fun x hx hxm => by
    have h1 : Tendsto (fun s => S s x) atTop (𝓝[>] 0) := tendsto_nhdsWithin_iff.2 ⟨hafter x hx hxm, hS.mono fun s hs => (hs.1 x (hA.trans hx).le hxm).1⟩
    exact tendsto_neg_atBot_atTop.comp (tendsto_log_nhdsGT_zero.comp h1)
  refine ⟨U, hU, evenly_of_rising hA ?_ ?_ ?_ ?_ (fun x hx hxA => ?_) ⟨-log c, neg_pos.2 (log_neg hc0 hc1), ?_⟩ ?_ fun x hx => ?_⟩
  · filter_upwards [hU hhaz] with s hs x hx
    simp only [onward]; split_ifs with hxm
    exacts [hs x hx hxm, hs m hm le_rfl]
  · filter_upwards [hU hhaz, hU hcum] with s h1 h2 x hx
    simp only [onward]; split_ifs with hxm
    · exact h2 x hx hxm
    · exact add_nonneg (h2 m hm.le le_rfl) (mul_nonneg (by linarith) (h1 m hm le_rfl))
  · filter_upwards [hU hslope] with s hs x hx using onward_slope hx hs
  · filter_upwards [hU hrise] with s hs x hx y hy hxy
    have hx0 := hA.trans_le hx
    simp only [onward]
    split_ifs with h1 h2 h2
    · exact hs ⟨hx0, h1⟩ ⟨hA.trans_le hy, h2⟩ hxy
    · exact hs ⟨hx0, h1⟩ ⟨hm, le_rfl⟩ h1
    · exact absurd (hxy.trans h2) h1
    · exact le_rfl
  · have h1 := ((hbefore x hx hxA).log one_ne_zero).neg
    rw [log_one, neg_zero] at h1
    exact (h1.mono_left hU).congr fun s => ((onward_le _ (hxA.trans hAm).le).2).symm
  · exact (hcl.log hc0.ne').neg.congr fun s => ((onward_le _ hAm.le).2).symm
  · refine Tendsto.congr (fun s => ((onward_le (densBase (f s)) hAm.le).1).symm) ?_
    exact (tendsto_atTop_mono' _ (hS.mono fun s hs => hs.2.2.2) (hσ.atTop_div_const hΛ0)).mono_left hU
  · rcases le_or_gt x m with hxm | hxm
    · exact ((hinf x hx hxm).mono_left hU).congr fun s => ((onward_le _ hxm).2).symm
    · refine tendsto_atTop_mono' _ ?_ ((hinf m hAm le_rfl).mono_left hU)
      filter_upwards [hU hhaz] with s hs
      simp only [onward, not_le.2 hxm, ite_false]
      linarith [mul_nonneg (sub_pos.2 hxm).le (hs m hm le_rfl)]

end Surpyval.AdditivePeaked

#print axioms Surpyval.AdditivePeaked.peaked_gathers
