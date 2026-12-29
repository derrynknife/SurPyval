import SurpyvalProofs.GrowthChangeBest

/-!
# A change at a time in `YamadaDelayedS` and `RayleighDefects`: the model

`docs/proofs/growth.rst`, the second half of "A change at a time". On the model's clock the rate is `v e^(-v ^ K / K)`, `K = 1` for `YamadaDelayedS` and 2 for `RayleighDefects`; the clock runs at the pace `b` up to `τ` and at `c` after it.

`riseL r b c τ` is `P` with `r` in the place of `1 / K` (`rising_change_model`). Only `r b ^ K` and the ratio of the paces matter (`rise_rescale`), so the clock can be made to end at 1, as on the page: `riseQ r p τ` is the page's `P(r, p)` with what depends on `τ` alone (`rise_page_form`), and the models are the places with `r > 0` (`rise_places`).
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GrowthChangeRising

open GrowthRates GrowthChangeModel GrowthChangeBest

variable {ι : Type*} [Fintype ι] {D : OneSystem ι}

/-- `v e^(-r v ^ K)`. -/
noncomputable def wv (K : ℕ) (r v : ℝ) : ℝ := v * exp (-(r * v ^ K))

lemma wv_cont (K : ℕ) (r : ℝ) : Continuous (wv K r) := by unfold wv; fun_prop
lemma wv_pos (K : ℕ) (r : ℝ) {v : ℝ} (hv : 0 < v) : 0 < wv K r v := mul_pos hv (exp_pos _)

/-- Where the clock is at the time `x` after the change. -/
def vl (b c τ x : ℝ) : ℝ := b * τ + c * (x - τ)

/-- The rate, to a scale, with a failure at `τ` before the change; and with the change just before `τ`. -/
noncomputable def pacedK (K : ℕ) (r b c τ t : ℝ) : ℝ := if t ≤ τ then b * wv K r (b * t) else c * wv K r (vl b c τ t)
noncomputable def pacedKL (K : ℕ) (r b c τ t : ℝ) : ℝ := if t < τ then b * wv K r (b * t) else c * wv K r (vl b c τ t)

/-- The rates of the package without a change. -/
lemma rising_rates (t : ℝ) : (∀ a b, a * b ^ 2 * t * exp (-b * t) = a * (b * wv 1 1 (b * t))) ∧ ∀ A c, 0 < c → A * t / c ^ 2 * exp (-t ^ 2 / (2 * c ^ 2)) = A * (1 / c * wv 2 (1 / 2) (1 / c * t)) := by
  constructor
  · intro a b; unfold wv; rw [one_mul, pow_one, ← neg_mul]; ring
  · intro A c hc
    have : -(1 / 2 * (1 / c * t) ^ 2) = -t ^ 2 / (2 * c ^ 2) := by field_simp
    unfold wv; rw [this]; field_simp

lemma pacedK_int (K : ℕ) (r : ℝ) {b c τ s T : ℝ} (h1 : s ≤ τ) (h2 : τ ≤ T) : (∫ t in s..T, pacedK K r b c τ t) = ∫ v in (b * s)..(vl b c τ T), wv K r v ∧ (∫ t in s..T, pacedKL K r b c τ t) = ∫ v in (b * s)..(vl b c τ T), wv K r v := by
  have cw := wv_cont K r
  have c1 : Continuous fun t => b * wv K r (b * t) := by unfold wv; fun_prop
  have c2 : Continuous fun t => c * wv K r (vl b c τ t) := by unfold wv vl; fun_prop
  have i1 : ∫ t in s..τ, b * wv K r (b * t) = ∫ v in (b * s)..(b * τ), wv K r v := by
    rw [intervalIntegral.integral_const_mul]; exact intervalIntegral.mul_integral_comp_mul_left (f := wv K r) b
  have i2 : ∫ t in τ..T, c * wv K r (vl b c τ t) = ∫ v in (b * τ)..(vl b c τ T), wv K r v := by
    have e : ∀ t, vl b c τ t = c * t + (b * τ - c * τ) := fun t => by unfold vl; ring
    simp only [e]
    rw [intervalIntegral.integral_const_mul, intervalIntegral.mul_integral_comp_mul_add (f := wv K r) c]
    congr 1; ring
  have a1 : ∀ f : ℝ → ℝ, (∀ t, t < τ → f t = b * wv K r (b * t)) → (∀ t, τ < t → f t = c * wv K r (vl b c τ t)) → ∫ t in s..T, f t = ∫ v in (b * s)..(vl b c τ T), wv K r v := fun f f1 f2 => by
    have e1 : ∀ᵐ t, t ∈ uIoc s τ → f t = b * wv K r (b * t) := by
      filter_upwards [measure_eq_zero_iff_ae_notMem.1 (volume_singleton (a := τ))] with t ht hm
      rw [uIoc_of_le h1] at hm; exact f1 t (lt_of_le_of_ne hm.2 ht)
    have e2 : ∀ᵐ t, t ∈ uIoc τ T → f t = c * wv K r (vl b c τ t) := Eventually.of_forall fun t hm => by
      rw [uIoc_of_le h2] at hm; exact f2 t hm.1
    have j1 : IntervalIntegrable f volume s τ := (c1.intervalIntegrable _ _).congr_ae ((ae_restrict_iff' measurableSet_uIoc).2 (e1.mono fun t ht hm => (ht hm).symm))
    have j2 : IntervalIntegrable f volume τ T := (c2.intervalIntegrable _ _).congr_ae ((ae_restrict_iff' measurableSet_uIoc).2 (e2.mono fun t ht hm => (ht hm).symm))
    rw [← intervalIntegral.integral_add_adjacent_intervals j1 j2, intervalIntegral.integral_congr_ae e1, intervalIntegral.integral_congr_ae e2, i1, i2]
    exact intervalIntegral.integral_add_adjacent_intervals (cw.intervalIntegrable _ _) (cw.intervalIntegrable _ _)
  exact ⟨a1 _ (fun t ht => ite_eq_left ht.le) fun t ht => ite_eq_right (not_le.2 ht), a1 _ (fun t ht => ite_eq_left ht) fun t ht => ite_eq_right (not_lt.2 ht.le)⟩

open Classical in
/-- `P` with the failures of `E` before the change. -/
noncomputable def riseL (K : ℕ) (D : OneSystem ι) (E : Finset ι) (r b c τ : ℝ) : ℝ :=
  ∑ i ∈ E, D.m i * (log b + log (b * D.x i) - r * (b * D.x i) ^ K) + ∑ i ∈ Eᶜ, D.m i * (log c + log (vl b c τ (D.x i)) - r * vl b c τ (D.x i) ^ K) - D.N * log (∫ v in (b * D.s)..(vl b c τ D.T), wv K r v)

section
variable (h : D.Legal) (hx : ∀ i, 0 < D.x i) {b c τ : ℝ} (hb : 0 < b) (hc : 0 < c) (h1 : D.s < τ) (h2 : τ < D.T)
include h hx hb hc h1 h2

lemma vl_pos {x : ℝ} (hx : τ ≤ x) : 0 < vl b c τ x := by
  have : 0 < τ := h.s_nonneg.trans_lt h1
  unfold vl; exact add_pos_of_pos_of_nonneg (mul_pos hb this) (mul_nonneg hc.le (sub_nonneg.2 hx))

lemma whole_pos (K : ℕ) (r : ℝ) : 0 < ∫ v in (b * D.s)..(vl b c τ D.T), wv K r v := by
  have a : b * D.s < vl b c τ D.T := by
    unfold vl; have := mul_lt_mul_of_pos_left h1 hb; have := mul_pos hc (sub_pos.2 h2); linarith
  exact intervalIntegral.intervalIntegral_pos_of_pos_on ((wv_cont K r).intervalIntegrable _ _) (fun v hv => wv_pos K r ((mul_nonneg hb.le h.s_nonneg).trans_lt hv.1)) a

lemma split_rise (K : ℕ) (r : ℝ) {E : Finset ι} {f : ℝ → ℝ} (hE : ∀ i ∉ E, τ ≤ D.x i) (f1 : ∀ i ∈ E, f (D.x i) = b * wv K r (b * D.x i)) (f2 : ∀ i ∉ E, f (D.x i) = c * wv K r (vl b c τ (D.x i)))
    (I : ∫ t in D.s..D.T, f t = ∫ v in (b * D.s)..(vl b c τ D.T), wv K r v) : D.hist.Finite f ∧ profile D.hist f = riseL K D E r b c τ := by
  classical
  have G : D.hist.G f = ∫ v in (b * D.s)..(vl b c τ D.T), wv K r v := by unfold History.G; simp only [OneSystem.hist, Finset.univ_unique, Finset.sum_singleton]; exact I
  have fp : ∀ i, 0 < f (D.x i) := fun i => by
    by_cases hi : i ∈ E
    · rw [f1 i hi]; exact mul_pos hb (wv_pos K r (mul_pos hb (hx i)))
    · rw [f2 i hi]; exact mul_pos hc (wv_pos K r (vl_pos h hx hb hc h1 h2 (hE i hi)))
  refine ⟨⟨fp, fun k => k.elim, by rw [G]; exact whole_pos h hx hb hc h1 h2 K r⟩, ?_⟩
  have S : ∑ i, D.m i * log (f (D.x i)) = ∑ i ∈ E, D.m i * (log b + log (b * D.x i) - r * (b * D.x i) ^ K) + ∑ i ∈ Eᶜ, D.m i * (log c + log (vl b c τ (D.x i)) - r * vl b c τ (D.x i) ^ K) := by
    rw [← Finset.sum_add_sum_compl E]
    congr 1
    · refine Finset.sum_congr rfl fun i hi => ?_
      rw [f1 i hi]; unfold wv
      rw [log_mul hb.ne' (mul_pos (mul_pos hb (hx i)) (exp_pos _)).ne', log_mul (mul_pos hb (hx i)).ne' (exp_pos _).ne', log_exp]; ring
    · refine Finset.sum_congr rfl fun i hi => ?_
      have hi := Finset.mem_compl.1 hi
      have p := vl_pos h hx hb hc h1 h2 (hE i hi)
      rw [f2 i hi]; unfold wv
      rw [log_mul hc.ne' (mul_pos p (exp_pos _)).ne', log_mul p.ne' (exp_pos _).ne', log_exp]; ring
  have P : profile D.hist f = ∑ i, D.m i * log (f (D.x i)) - D.N * log (∫ v in (b * D.s)..(vl b c τ D.T), wv K r v) := by unfold profile; rw [hist_N, G]; simp [OneSystem.hist]
  rw [P, S]; unfold riseL; congr

/-- `P` of the model with a change at `τ`, and just before it. -/
theorem rising_change_model (K : ℕ) (r : ℝ) : (D.hist.Finite (pacedK K r b c τ) ∧ profile D.hist (pacedK K r b c τ) = riseL K D (upTo D τ) r b c τ) ∧ (D.hist.Finite (pacedKL K r b c τ) ∧ profile D.hist (pacedKL K r b c τ) = riseL K D (before D τ) r b c τ) := by
  obtain ⟨i1, i2⟩ := pacedK_int K r (b := b) (c := c) h1.le h2.le
  have n1 : ∀ i, i ∉ upTo D τ → ¬D.x i ≤ τ := fun i hi l => hi (Finset.mem_filter.2 ⟨Finset.mem_univ i, l⟩)
  have n2 : ∀ i, i ∉ before D τ → ¬D.x i < τ := fun i hi l => hi (Finset.mem_filter.2 ⟨Finset.mem_univ i, l⟩)
  exact ⟨split_rise h hx hb hc h1 h2 K r (fun i hi => (not_le.1 (n1 i hi)).le) (fun i hi => ite_eq_left (Finset.mem_filter.1 hi).2) (fun i hi => ite_eq_right (n1 i hi)) i1,
    split_rise h hx hb hc h1 h2 K r (fun i hi => not_lt.1 (n2 i hi)) (fun i hi => ite_eq_left (Finset.mem_filter.1 hi).2) (fun i hi => ite_eq_right (n2 i hi)) i2⟩

/-- Only `r b ^ K` and the ratio of the paces matter. -/
lemma rise_rescale (K : ℕ) (r : ℝ) {E : Finset ι} (hE : ∀ i ∉ E, τ ≤ D.x i) {l : ℝ} (hl : 0 < l) : riseL K D E r (l * b) (l * c) τ = riseL K D E (r * l ^ K) b c τ := by
  classical
  have e : ∀ x, vl (l * b) (l * c) τ x = l * vl b c τ x := fun x => by unfold vl; ring
  have I : ∫ v in (l * b * D.s)..(vl (l * b) (l * c) τ D.T), wv K r v = l ^ 2 * ∫ v in (b * D.s)..(vl b c τ D.T), wv K (r * l ^ K) v := by
    rw [e, mul_assoc, ← intervalIntegral.mul_integral_comp_mul_left (f := wv K r) l]
    have : ∀ v, wv K r (l * v) = l * wv K (r * l ^ K) v := fun v => by unfold wv; rw [mul_pow, ← mul_assoc r]; ring
    simp only [this]; rw [intervalIntegral.integral_const_mul]; ring
  have p := whole_pos h hx hb hc h1 h2 K (r * l ^ K)
  unfold riseL
  rw [I, log_mul (by positivity) p.ne', log_pow]
  have s1 : ∑ i ∈ E, D.m i * (log (l * b) + log (l * b * D.x i) - r * (l * b * D.x i) ^ K) = 2 * log l * ∑ i ∈ E, D.m i + ∑ i ∈ E, D.m i * (log b + log (b * D.x i) - r * l ^ K * (b * D.x i) ^ K) := by
    rw [Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [mul_assoc l, log_mul hl.ne' hb.ne', log_mul hl.ne' (mul_pos hb (hx i)).ne', mul_pow l]; ring
  have s2 : ∑ i ∈ Eᶜ, D.m i * (log (l * c) + log (vl (l * b) (l * c) τ (D.x i)) - r * vl (l * b) (l * c) τ (D.x i) ^ K) = 2 * log l * ∑ i ∈ Eᶜ, D.m i + ∑ i ∈ Eᶜ, D.m i * (log c + log (vl b c τ (D.x i)) - r * l ^ K * vl b c τ (D.x i) ^ K) := by
    rw [Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i hi => ?_
    have q := vl_pos h hx hb hc h1 h2 (hE i (Finset.mem_compl.1 hi))
    rw [e, log_mul hl.ne' hc.ne', log_mul hl.ne' q.ne', mul_pow l]; ring
  rw [s1, s2]
  have n : D.N = ∑ i ∈ E, D.m i + ∑ i ∈ Eᶜ, D.m i := (Finset.sum_add_sum_compl E D.m).symm
  rw [n]; push_cast; ring
end

/-! ## The page's coordinates -/

/-- The page's `P(r, p)`, with what depends on `τ` alone: the clock ends at 1. -/
noncomputable def riseQ (K : ℕ) (D : OneSystem ι) (E : Finset ι) (τ r p : ℝ) : ℝ := riseL K D E r ((1 - p) / τ) (p / (D.T - τ)) τ

/-- A failure's place on that clock, before the change and after it. -/
noncomputable def z1 (τ p x : ℝ) : ℝ := (1 - p) * x / τ
noncomputable def z2 (D : OneSystem ι) (τ p x : ℝ) : ℝ := 1 - p + p * (x - τ) / (D.T - τ)

section
variable (h : D.Legal) (hx : ∀ i, 0 < D.x i) {τ : ℝ} (h1 : D.s < τ) (h2 : τ < D.T)
include h hx h1 h2

lemma vl_unit (p x : ℝ) : vl ((1 - p) / τ) (p / (D.T - τ)) τ x = z2 D τ p x ∧ vl ((1 - p) / τ) (p / (D.T - τ)) τ D.T = 1 := by
  have a : τ ≠ 0 := (h.s_nonneg.trans_lt h1).ne'
  have b : D.T - τ ≠ 0 := (sub_pos.2 h2).ne'
  constructor
  · unfold vl z2; field_simp
  · unfold vl; field_simp; ring

open Classical in
/-- The page's `P(r, p)`, written out. -/
theorem rise_page_form (K : ℕ) (E : Finset ι) (r : ℝ) {p : ℝ} (hp : p ∈ Ioo (0:ℝ) 1) :
    riseQ K D E τ r p = 2 * D.many E * log (1 - p) + D.many Eᶜ * log p + ∑ i ∈ Eᶜ, D.m i * log (z2 D τ p (D.x i)) - r * (∑ i ∈ E, D.m i * z1 τ p (D.x i) ^ K + ∑ i ∈ Eᶜ, D.m i * z2 D τ p (D.x i) ^ K) - D.N * log (∫ v in ((1 - p) * D.s / τ)..1, wv K r v)
      + (∑ i ∈ E, D.m i * log (D.x i) - 2 * D.many E * log τ - D.many Eᶜ * log (D.T - τ)) := by
  have t0 := h.s_nonneg.trans_lt h1
  have t1 := sub_pos.2 h2
  have q := sub_pos.2 hp.2
  unfold riseQ riseL
  rw [(vl_unit h hx h1 h2 p D.T).2, show (1 - p) / τ * D.s = (1 - p) * D.s / τ by ring]
  have s1 : ∑ i ∈ E, D.m i * (log ((1 - p) / τ) + log ((1 - p) / τ * D.x i) - r * ((1 - p) / τ * D.x i) ^ K) = 2 * D.many E * log (1 - p) + ∑ i ∈ E, D.m i * log (D.x i) - 2 * D.many E * log τ - r * ∑ i ∈ E, D.m i * z1 τ p (D.x i) ^ K := by
    have : ∀ i ∈ E, D.m i * (log ((1 - p) / τ) + log ((1 - p) / τ * D.x i) - r * ((1 - p) / τ * D.x i) ^ K) = D.m i * (2 * log (1 - p) - 2 * log τ) + D.m i * log (D.x i) - r * (D.m i * z1 τ p (D.x i) ^ K) := fun i _ => by
      rw [log_mul (div_pos q t0).ne' (hx i).ne', log_div q.ne' t0.ne', show (1 - p) / τ * D.x i = z1 τ p (D.x i) by unfold z1; ring]; ring
    rw [Finset.sum_congr rfl this, Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.mul_sum]; unfold OneSystem.many; ring
  have s2 : ∑ i ∈ Eᶜ, D.m i * (log (p / (D.T - τ)) + log (vl ((1 - p) / τ) (p / (D.T - τ)) τ (D.x i)) - r * vl ((1 - p) / τ) (p / (D.T - τ)) τ (D.x i) ^ K) = D.many Eᶜ * log p + ∑ i ∈ Eᶜ, D.m i * log (z2 D τ p (D.x i)) - D.many Eᶜ * log (D.T - τ) - r * ∑ i ∈ Eᶜ, D.m i * z2 D τ p (D.x i) ^ K := by
    have : ∀ i ∈ Eᶜ, D.m i * (log (p / (D.T - τ)) + log (vl ((1 - p) / τ) (p / (D.T - τ)) τ (D.x i)) - r * vl ((1 - p) / τ) (p / (D.T - τ)) τ (D.x i) ^ K) = D.m i * (log p - log (D.T - τ)) + D.m i * log (z2 D τ p (D.x i)) - r * (D.m i * z2 D τ p (D.x i) ^ K) := fun i _ => by
      rw [(vl_unit h hx h1 h2 p (D.x i)).1, log_div hp.1.ne' t1.ne']; ring
    rw [Finset.sum_congr rfl this, Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.mul_sum]; unfold OneSystem.many; ring
  rw [s1, s2]; ring

/-- Any two paces are a place `(r, p)`: with `ρ = b τ + c (T - τ)`, `p = c (T - τ) / ρ` and `r ρ ^ K`. -/
theorem rise_places (K : ℕ) (r : ℝ) {E : Finset ι} (hE : ∀ i ∉ E, τ ≤ D.x i) {b c : ℝ} (hb : 0 < b) (hc : 0 < c) :
    let ρ := vl b c τ D.T
    c * (D.T - τ) / ρ ∈ Ioo (0:ℝ) 1 ∧ 0 < ρ ∧ riseL K D E r b c τ = riseQ K D E τ (r * ρ ^ K) (c * (D.T - τ) / ρ) := by
  intro ρ
  have t0 := h.s_nonneg.trans_lt h1
  have t1 := sub_pos.2 h2
  have e : ρ = b * τ + c * (D.T - τ) := rfl
  have a1 := mul_pos hb t0
  have a2 := mul_pos hc t1
  have r0 : 0 < ρ := by rw [e]; linarith
  have p : c * (D.T - τ) / ρ ∈ Ioo (0:ℝ) 1 := ⟨div_pos a2 r0, by rw [div_lt_one r0, e]; linarith⟩
  refine ⟨p, r0, ?_⟩
  have q : 1 - c * (D.T - τ) / ρ = b * τ / ρ := by rw [eq_div_iff r0.ne', sub_mul, div_mul_cancel₀ _ r0.ne', e]; ring
  have eb : ρ * ((1 - c * (D.T - τ) / ρ) / τ) = b := by rw [q]; field_simp
  have ec : ρ * (c * (D.T - τ) / ρ / (D.T - τ)) = c := by field_simp
  have := rise_rescale h hx (b := (1 - c * (D.T - τ) / ρ) / τ) (c := c * (D.T - τ) / ρ / (D.T - τ)) (div_pos (by rw [q]; positivity) t0) (div_pos p.1 t1) h1 h2 K r hE r0
  rw [eb, ec] at this
  exact this
end

end Surpyval.GrowthChangeRising

#print axioms Surpyval.GrowthChangeRising.rising_change_model
#print axioms Surpyval.GrowthChangeRising.rise_page_form
#print axioms Surpyval.GrowthChangeRising.rise_places
