import SurpyvalProofs.GrowthInflectionShares

/-!
# `InflectionS`: ceilings beyond the covered parts of the charts

Theorem 11 of `docs/proofs/growth.rst`: steep curves (`growth_steep`, and `growth_steep_falls`), late curves (`growth_late`) and early curves (`growth_early`).

`o i` and `ok k` are the stretches that the events are in. A failure at the time 0 has no bound in part 1 (the page's `c` is infinite there), so failures are after 0; what was counted from 0 adds nothing to it.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GrowthInflectionBeyond

open GrowthRates GrowthInflectionCurve GrowthInflectionModel GrowthInflectionShares GrowthNear

variable {ι κ σ : Type*} [Fintype ι] [Fintype κ] [Fintype σ] {D : History ι κ σ}

/-! ## Part 1: steep curves -/

/-- The sum in the page's bound, for one place `ν` of the peak. -/
noncomputable def steepTop (D : History ι κ σ) (o : ι → σ) (ok : κ → σ) (b ν : ℝ) : ℝ :=
  ∑ i, D.w i * (log b + log (ci b (D.x i) (D.e (o i) - D.a (o i))) - b * off (D.x i) (D.x i) (clip (D.a (o i)) (D.e (o i)) ν)) +
    ∑ k, D.n k * (if D.l k = 0 then 0 else min 0 (log (ci b (D.l k) (D.e (ok k) - D.a (ok k))) - b * off (D.l k) (D.r k) (clip (D.a (ok k)) (D.e (ok k)) ν)))

/-- Each event is in the stretch that it is said to be in. -/
structure Own (D : History ι κ σ) (o : ι → σ) (ok : κ → σ) : Prop where
  x : ∀ i, D.a (o i) ≤ D.x i ∧ D.x i ≤ D.e (o i)
  k : ∀ k, D.a (ok k) ≤ D.l k ∧ D.r k ≤ D.e (ok k)

lemma infl_pos {b ψ t : ℝ} (hb : 0 < b) (hψ : -1 < ψ) (ht : 0 ≤ t) : 0 < infl b ψ t :=
  div_pos (mul_pos (mul_pos hb (by linarith)) (exp_pos _)) (pow_pos (denom_pos hb hψ ht) 2)

/-- What a curve expects between two times. -/
lemma infl_int {b ψ l r : ℝ} (hb : 0 < b) (hψ : -1 < ψ) (hl : 0 ≤ l) (hr : l ≤ r) :
    IntervalIntegrable (infl b ψ) volume l r ∧ ∫ t in l..r, infl b ψ t = (1 + ψ) * (exp (-(b * l)) - exp (-(b * r))) / ((1 + ψ * exp (-(b * l))) * (1 + ψ * exp (-(b * r)))) := by
  have c : ContinuousOn (infl b ψ) (uIcc l r) := by
    rw [uIcc_of_le hr]
    have c1 : Continuous fun t => 1 + ψ * exp (-(b * t)) := by fun_prop
    have c2 : Continuous fun t => b * (1 + ψ) * exp (-(b * t)) := by fun_prop
    have c3 : Continuous fun t => (1 + ψ * exp (-(b * t))) ^ 2 := c1.pow 2
    exact c2.continuousOn.div c3.continuousOn fun t ht => (pow_pos (denom_pos hb hψ (hl.trans ht.1)) 2).ne'
  refine ⟨c.intervalIntegrable, ?_⟩
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (f := fun t => 1 * (1 - exp (-b * t)) / (1 + ψ * exp (-b * t))) (fun t ht => ?_) c.intervalIntegrable]
  · have h1 := (denom_pos hb hψ hl).ne'
    have h2 := (denom_pos hb hψ (hl.trans hr)).ne'
    simp only [neg_mul]
    generalize exp (-(b * l)) = u at *
    generalize exp (-(b * r)) = v at *
    rw [div_sub_div _ _ h2 h1, mul_comm (1 + ψ * v)]; congr 1 <;> ring
  · rw [uIcc_of_le hr] at ht
    simpa using inflection_count (a := 1) hb hψ (hl.trans ht.1)

lemma infl_finite (h : D.Legal) {b ψ : ℝ} (hb : 0 < b) (hψ : -1 < ψ) : D.Finite (infl b ψ) ∧ ∀ j, 0 < ∫ t in (D.a j)..(D.e j), infl b ψ t := by
  have := some_stretch h
  have p : ∀ l r, 0 ≤ l → l < r → 0 < ∫ t in l..r, infl b ψ t := fun l r hl hr =>
    intervalIntegral.intervalIntegral_pos_of_pos_on (infl_int hb hψ hl hr.le).1 (fun t ht => infl_pos hb hψ (hl.trans ht.1.le)) hr
  have q : ∀ j, 0 < ∫ t in (D.a j)..(D.e j), infl b ψ t := fun j => p _ _ (h.a_nonneg j) (h.a_lt j)
  refine ⟨⟨fun i => infl_pos hb hψ ?_, fun k => p _ _ (h.l_nonneg k) (h.l_lt k), Finset.sum_pos (fun j _ => q j) Finset.univ_nonempty⟩, q⟩
  obtain ⟨j, h1, -⟩ := h.x_in i; exact (h.a_nonneg j).trans h1

section
variable {b ψ a e : ℝ} (hb : 0 < b) (h1 : -1 < ψ) (h0 : ψ ≤ 0) (ha : 0 ≤ a) (h : a < e)
include hb h1 h0 ha h

/-- `1 - q e^(-b t)` rises with the time. -/
lemma den_mono {s t : ℝ} (hst : s ≤ t) : 1 + ψ * exp (-(b * s)) ≤ 1 + ψ * exp (-(b * t)) := by
  have : exp (-(b * t)) ≤ exp (-(b * s)) := exp_le_exp.2 (by have := mul_le_mul_of_nonneg_left hst hb.le; linarith)
  have := mul_le_mul_of_nonpos_left this h0
  linarith

lemma low_factor {x y : ℝ} (hx : 0 < x) (hax : a ≤ x) (hxy : x ≤ y) :
    (1 + ψ * exp (-(b * a))) * (1 + ψ * exp (-(b * e))) / ((1 + ψ * exp (-(b * x))) * (1 + ψ * exp (-(b * y)))) ≤ 1 / (1 - exp (-(b * x))) := by
  have p := gone hb hx
  have dx := denom_pos hb h1 hx.le
  have dy := denom_pos hb h1 (hx.le.trans hxy)
  have da := denom_pos hb h1 ha
  have de := denom_pos hb h1 (ha.trans h.le)
  have m1 := den_mono hb h1 h0 ha h hax
  have m2 := den_mono hb h1 h0 ha h hxy
  have e1 : 1 + ψ * exp (-(b * e)) ≤ 1 := by have := mul_nonpos_of_nonpos_of_nonneg h0 (exp_pos (-(b * e))).le; linarith
  have x1 : 1 - exp (-(b * x)) ≤ 1 + ψ * exp (-(b * x)) := by have := mul_le_mul_of_nonneg_right h1.le (exp_pos (-(b * x))).le; linarith
  rw [div_le_div_iff₀ (mul_pos dx dy) p, one_mul]
  calc _ ≤ (1 + ψ * exp (-(b * x))) * 1 * (1 - exp (-(b * x))) := mul_le_mul_of_nonneg_right (mul_le_mul m1 e1 de.le dx.le) p.le
    _ ≤ _ := by rw [mul_one]; exact mul_le_mul_of_nonneg_left (x1.trans m2) dx.le

lemma low_failure {x : ℝ} (hx : 0 < x) (hax : a ≤ x) : log (infl b ψ x / ∫ t in a..e, infl b ψ t) ≤ log b + log (ci b x (e - a)) - b * off x x a := by
  have dx := denom_pos hb h1 hx.le
  have da := denom_pos hb h1 ha
  have de := denom_pos hb h1 (ha.trans h.le)
  have g := gone' hb (sub_pos.2 h)
  have ww : 0 < 1 - exp (-(b * (e - a))) := gone hb (sub_pos.2 h)
  have wle : 1 - exp (-(b * (e - a) / 2)) ≤ 1 - exp (-(b * (e - a))) := by
    have : exp (-(b * (e - a))) ≤ exp (-(b * (e - a) / 2)) := exp_le_exp.2 (by have := mul_pos hb (sub_pos.2 h); linarith)
    linarith
  have c := ci_pos (l := x) hb (sub_pos.2 h)
  have s1 : (1 + ψ) ≠ 0 := by linarith
  have ex : exp (-(b * x)) = exp (-(b * a)) * exp (-(b * (x - a))) := by rw [← exp_add]; ring_nf
  have ee : exp (-(b * e)) = exp (-(b * a)) * exp (-(b * (e - a))) := by rw [← exp_add]; ring_nf
  have q : infl b ψ x / ∫ t in a..e, infl b ψ t ≤ b * ci b x (e - a) * exp (-(b * off x x a)) := by
    rw [off_point, abs_of_nonneg (sub_nonneg.2 hax)]
    have e1 : infl b ψ x / ∫ t in a..e, infl b ψ t = b * ((1 + ψ * exp (-(b * a))) * (1 + ψ * exp (-(b * e))) / ((1 + ψ * exp (-(b * x))) * (1 + ψ * exp (-(b * x)))) / (1 - exp (-(b * (e - a))))) * exp (-(b * (x - a))) := by
      rw [(infl_int hb h1 ha h.le).2]
      have e3 : exp (-(b * a)) - exp (-(b * e)) = exp (-(b * a)) * (1 - exp (-(b * (e - a)))) := by rw [ee]; ring
      unfold infl
      rw [e3]; nth_rw 1 [ex]
      have := ww.ne'
      have := exp_pos (-(b * a))
      field_simp
    rw [e1]
    refine mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left ?_ hb.le) (exp_pos _).le
    exact div_le_div₀ ((by norm_num : (0:ℝ) ≤ 4).trans (le_max_left _ _)) ((low_factor hb h1 h0 ha h hx hax le_rfl).trans (le_max_right _ _)) g wle
  have I : 0 < infl b ψ x / ∫ t in a..e, infl b ψ t := div_pos (infl_pos hb h1 hx.le) (intervalIntegral.intervalIntegral_pos_of_pos_on (infl_int hb h1 ha h.le).1 (fun t ht => infl_pos hb h1 (ha.trans ht.1.le)) h)
  refine (log_le_log I q).trans (le_of_eq ?_)
  rw [log_mul (mul_pos hb c).ne' (exp_pos _).ne', log_mul hb.ne' c.ne', log_exp]; ring

lemma low_count {l r : ℝ} (hl : 0 ≤ l) (hal : a ≤ l) (hlr : l < r) (hre : r ≤ e) : log ((∫ t in l..r, infl b ψ t) / ∫ t in a..e, infl b ψ t) ≤ if l = 0 then 0 else min 0 (log (ci b l (e - a)) - b * off l r a) := by
  have Ip : ∀ l r, 0 ≤ l → l < r → 0 < ∫ t in l..r, infl b ψ t := fun l r hl hr =>
    intervalIntegral.intervalIntegral_pos_of_pos_on (infl_int hb h1 hl hr.le).1 (fun t ht => infl_pos hb h1 (hl.trans ht.1.le)) hr
  have I := div_pos (Ip l r hl hlr) (Ip a e ha h)
  have one : (∫ t in l..r, infl b ψ t) / ∫ t in a..e, infl b ψ t ≤ 1 := share_le_one hb h (infl_int hb h1 ha h.le).1 (fun t ht => (infl_pos hb h1 (ha.trans ht.1)).le) (Ip a e ha h) hlr hal hre
  split_ifs with z
  · exact log_nonpos I.le one
  have hl' : 0 < l := lt_of_le_of_ne hl (Ne.symm z)
  refine le_min (log_nonpos I.le one) ?_
  have dl := denom_pos hb h1 hl
  have dr := denom_pos hb h1 (hl.trans hlr.le)
  have da := denom_pos hb h1 ha
  have de := denom_pos hb h1 (ha.trans h.le)
  have g := gone' hb (sub_pos.2 h)
  have ww : 0 < 1 - exp (-(b * (e - a))) := gone hb (sub_pos.2 h)
  have wle : 1 - exp (-(b * (e - a) / 2)) ≤ 1 - exp (-(b * (e - a))) := by
    have : exp (-(b * (e - a))) ≤ exp (-(b * (e - a) / 2)) := exp_le_exp.2 (by have := mul_pos hb (sub_pos.2 h); linarith)
    linarith
  have c := ci_pos (l := l) hb (sub_pos.2 h)
  have s1 : 0 < 1 + ψ := by linarith
  have ee : exp (-(b * e)) = exp (-(b * a)) * exp (-(b * (e - a))) := by rw [← exp_add]; ring_nf
  have ex : exp (-(b * l)) = exp (-(b * a)) * exp (-(b * (l - a))) := by rw [← exp_add]; ring_nf
  have o : off l r a = l - a := by unfold off; rw [max_eq_left (by linarith : a - r ≤ l - a), max_eq_right (by linarith)]
  have q : (∫ t in l..r, infl b ψ t) / ∫ t in a..e, infl b ψ t ≤ ci b l (e - a) * exp (-(b * off l r a)) := by
    rw [o]
    have e3 : exp (-(b * a)) - exp (-(b * e)) = exp (-(b * a)) * (1 - exp (-(b * (e - a)))) := by rw [ee]; ring
    have pa := exp_pos (-(b * a))
    calc (∫ t in l..r, infl b ψ t) / ∫ t in a..e, infl b ψ t
        = (exp (-(b * l)) - exp (-(b * r))) / exp (-(b * a)) * ((1 + ψ * exp (-(b * a))) * (1 + ψ * exp (-(b * e))) / ((1 + ψ * exp (-(b * l))) * (1 + ψ * exp (-(b * r)))) / (1 - exp (-(b * (e - a))))) := by
          rw [(infl_int hb h1 ha h.le).2, (infl_int hb h1 hl hlr.le).2, e3]
          have := ww.ne'
          field_simp
      _ ≤ exp (-(b * (l - a))) * ci b l (e - a) := by
          refine mul_le_mul ?_ (div_le_div₀ ((by norm_num : (0:ℝ) ≤ 4).trans (le_max_left _ _)) ((low_factor hb h1 h0 ha h hl' hal hlr.le).trans (le_max_right _ _)) g wle) (by positivity) (exp_pos _).le
          rw [div_le_iff₀ pa, ex]; have := exp_pos (-(b * r)); linarith
      _ = _ := mul_comm _ _
  refine (log_le_log I q).trans (le_of_eq ?_)
  rw [log_mul c.ne' (exp_pos _).ne', log_exp]; ring
end

/-- **Theorem 11 (1)** of growth.rst: a curve with this `b` has a `P` of at most the sum of the page at some `ν`. -/
theorem growth_steep (h : D.Legal) {o : ι → σ} {ok : κ → σ} (ho : Own D o ok) (hx : ∀ i, 0 < D.x i) {b ψ : ℝ} (hb : 0 < b) (hψ : -1 < ψ) : ∃ ν, profile D (infl b ψ) ≤ steepTop D o ok b ν := by
  rcases le_or_gt ψ 0 with l | l
  · obtain ⟨f, q⟩ := infl_finite h hb hψ
    refine ⟨0, profile_le_shares h f q o ok (fun i => ?_) fun k => ?_⟩
    · rw [clip_early (h.a_nonneg _)]; exact low_failure hb hψ l (h.a_nonneg _) (h.a_lt _) (hx i) (ho.x i).1
    · rw [clip_early (h.a_nonneg _)]; exact low_count hb hψ l (h.a_nonneg _) (h.a_lt _) (h.l_nonneg k) (ho.k k).1 (h.l_lt k) (ho.k k).2
  · have := some_stretch h
    set ν := log ψ / b
    have q : ∀ j, 0 < ∫ t in (D.a j)..(D.e j), peakAt b ν t := fun j => peakAt_own_pos hb (h.a_lt j)
    have f : D.Finite (peakAt b ν) := ⟨fun i => peakAt_pos _ _ _, fun k => peakAt_own_pos hb (h.l_lt k), Finset.sum_pos (fun j _ => q j) Finset.univ_nonempty⟩
    have e : infl b ψ = fun t => b * (1 + ψ) / (4 * ψ) * peakAt b ν t := funext fun t => infl_peakAt hb l
    refine ⟨ν, ?_⟩
    rw [e, growth_profile_scale f (by positivity)]
    refine profile_le_shares h f q o ok (fun i => peakAt_failure hb (h.a_lt _) (ho.x i)) fun k => ?_
    have := peakAt_count (ν := ν) hb (h.a_lt (ok k)) (h.l_lt k) (ho.k k).1 (ho.k k).2
    split_ifs
    · exact this.trans (min_le_left _ _)
    · exact this

lemma ci_falls {b b' l w : ℝ} (hb : 0 < b) (hbb : b ≤ b') (hl : 0 < l) (hw : 0 < w) : ci b' l w ≤ ci b l w := by
  have m : ∀ u, 0 ≤ u → 1 - exp (-(b * u)) ≤ 1 - exp (-(b' * u)) := fun u hu => by
    have : exp (-(b' * u)) ≤ exp (-(b * u)) := exp_le_exp.2 (by have := mul_le_mul_of_nonneg_right hbb hu; linarith)
    linarith
  have m2 := m (w / 2) (by linarith)
  rw [show b * (w / 2) = b * w / 2 by ring, show b' * (w / 2) = b' * w / 2 by ring] at m2
  exact div_le_div₀ (le_max_of_le_left (by norm_num)) (max_le_max le_rfl (one_div_le_one_div_of_le (gone hb hl) (m l hl.le))) (gone' hb hw) m2

/-- **Theorem 11 (1)** of growth.rst: at each `ν` the sum does not rise with `b` from `B` on, if `B` times the least sum of the distances of the failures is at least their number. -/
theorem growth_steep_falls (h : D.Legal) {o : ι → σ} {ok : κ → σ} (hx : ∀ i, 0 < D.x i) {B b ν : ℝ} (hB : 0 < B) (hb : B ≤ b)
    (hd : ∑ i, D.w i ≤ B * ∑ i, D.w i * off (D.x i) (D.x i) (clip (D.a (o i)) (D.e (o i)) ν)) : steepTop D o ok b ν ≤ steepTop D o ok B ν := by
  have hb0 := hB.trans_le hb
  have lc : ∀ l w, 0 < l → 0 < w → log (ci b l w) ≤ log (ci B l w) := fun l w hl hw => log_le_log (ci_pos hb0 hw) (ci_falls hB hb hl hw)
  unfold steepTop
  refine add_le_add ?_ (Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left ?_ (h.n_pos k).le)
  · set d := fun i => off (D.x i) (D.x i) (clip (D.a (o i)) (D.e (o i)) ν)
    have lb : log b ≤ log B + (b - B) / B := by
      have := log_le_sub_one_of_pos (div_pos hb0 hB)
      rw [log_div hb0.ne' hB.ne'] at this
      have e : b / B - 1 = (b - B) / B := by field_simp
      linarith
    have s : ∑ i, D.w i * (log b + log (ci b (D.x i) (D.e (o i) - D.a (o i))) - b * d i) ≤ ∑ i, (D.w i * (log B + log (ci B (D.x i) (D.e (o i) - D.a (o i))) - B * d i) + (b - B) / B * (D.w i - B * (D.w i * d i))) :=
      Finset.sum_le_sum fun i _ => by
        have := mul_le_mul_of_nonneg_left (add_le_add lb (lc (D.x i) _ (hx i) (sub_pos.2 (h.a_lt (o i))))) (h.w_pos i).le
        have e : (b - B) / B * (D.w i - B * (D.w i * d i)) = D.w i * ((b - B) / B) - D.w i * ((b - B) * d i) := by field_simp
        rw [e]; linarith
    refine s.trans ?_
    rw [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_sub_distrib, ← Finset.mul_sum]
    have : (b - B) / B * (∑ i, D.w i - B * ∑ i, D.w i * d i) ≤ 0 := mul_nonpos_of_nonneg_of_nonpos (div_nonneg (sub_nonneg.2 hb) hB.le) (sub_nonpos.2 hd)
    linarith
  · split_ifs with z
    · exact le_rfl
    · have o0 : 0 ≤ off (D.l k) (D.r k) (clip (D.a (ok k)) (D.e (ok k)) ν) := le_max_left _ _
      have := lc (D.l k) (D.e (ok k) - D.a (ok k)) (lt_of_le_of_ne (h.l_nonneg k) (Ne.symm z)) (sub_pos.2 (h.a_lt _))
      exact min_le_min le_rfl (by have := mul_le_mul_of_nonneg_right hb o0; linarith)

/-! ## Part 2: late curves -/

/-- If one rate is between another and a part `q` of it wherever something was watched, its `P` is at most that of the other plus `N log (1 / q)`. -/
lemma profile_squeeze (h : D.Legal) {f g : ℝ → ℝ} {q : ℝ} (hq : 0 < q) (hf : D.Finite f) (hg : D.Finite g)
    (hx : ∀ i, f (D.x i) ≤ g (D.x i)) (hk : ∀ k, ∫ t in (D.l k)..(D.r k), f t ≤ ∫ t in (D.l k)..(D.r k), g t) (hj : ∀ j, q * ∫ t in (D.a j)..(D.e j), g t ≤ ∫ t in (D.a j)..(D.e j), f t) : profile D f ≤ profile D g - D.N * log q := by
  have a := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => mul_le_mul_of_nonneg_left (log_le_log (hf.at_x i) (hx i)) (h.w_pos i).le
  have b := Finset.sum_le_sum fun k (_ : k ∈ Finset.univ) => mul_le_mul_of_nonneg_left (log_le_log (hf.over_k k) (hk k)) (h.n_pos k).le
  have c : q * D.G g ≤ D.G f := by unfold History.G; rw [Finset.mul_sum]; exact Finset.sum_le_sum fun j _ => hj j
  have d := mul_le_mul_of_nonneg_left (log_le_log (mul_pos hq hg.over_all) c) h.N_pos.le
  rw [log_mul hq.ne' hg.over_all.ne'] at d
  unfold profile; linarith

/-- **Theorem 11 (2)** of growth.rst: where `m ≥ b + M`, with the times over the last one, `P` is at most that of the rate `e^(b t)` plus `2 N log(1 + e^(-M))`. -/
theorem growth_late (h : D.Legal) (he : ∀ j, D.e j ≤ 1) {b m M : ℝ} (hb : 0 ≤ b) (hm : b + M ≤ m) : profile D (late b m) ≤ profile D (fun t => exp (b * t)) + 2 * D.N * log (1 + exp (-M)) := by
  have := some_stretch h
  have pM := exp_pos (-M)
  have em := exp_pos m
  have cl : Continuous (late b m) := by unfold late; exact Continuous.div (g := fun t => (exp (b * t) + exp m) ^ 2) (by fun_prop) (by fun_prop) fun t => (pow_pos (add_pos (exp_pos _) (exp_pos _)) 2).ne'
  have cg : Continuous fun t : ℝ => exp (b * t) := by fun_prop
  have lp : ∀ t, 0 < late b m t := fun t => div_pos (exp_pos _) (pow_pos (add_pos (exp_pos _) (exp_pos _)) 2)
  set f := fun t => exp m ^ 2 * late b m t with ef
  have cf : Continuous f := continuous_const.mul cl
  have fp : ∀ t, 0 < f t := fun t => mul_pos (pow_pos em 2) (lp t)
  have f1 : ∀ t, f t ≤ exp (b * t) := fun t => by
    have := exp_pos (b * t)
    simp only [ef, late]
    rw [mul_div_assoc', div_le_iff₀ (by positivity), mul_comm]
    exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ em.le (by linarith) 2) this.le
  have f2 : ∀ t, t ≤ 1 → ((1 + exp (-M)) ^ 2)⁻¹ * exp (b * t) ≤ f t := fun t ht => by
    have p := exp_pos (b * t)
    have : exp (b * t) ≤ exp m * exp (-M) := by rw [← exp_add]; exact exp_le_exp.2 (by nlinarith)
    simp only [ef, late]
    rw [mul_div_assoc', inv_mul_eq_div, div_le_div_iff₀ (by positivity) (by positivity)]
    calc _ ≤ exp (b * t) * (exp m * (1 + exp (-M))) ^ 2 := mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (by linarith) 2) p.le
      _ = _ := by ring
  have fin : ∀ g : ℝ → ℝ, Continuous g → (∀ t, 0 < g t) → D.Finite g := fun g hc hp =>
    ⟨fun i => hp _, fun k => intervalIntegral.intervalIntegral_pos_of_pos (hc.intervalIntegrable _ _) hp (h.l_lt k), Finset.sum_pos (fun j _ => intervalIntegral.intervalIntegral_pos_of_pos (hc.intervalIntegrable _ _) hp (h.a_lt j)) Finset.univ_nonempty⟩
  rw [← growth_profile_scale (fin _ cl lp) (pow_pos em 2)]
  refine (profile_squeeze h (q := ((1 + exp (-M)) ^ 2)⁻¹) (by positivity) (fin f cf fp) (fin _ cg fun t => exp_pos _) (fun i => f1 _) (fun k => intervalIntegral.integral_mono_on (h.l_lt k).le (cf.intervalIntegrable _ _) (cg.intervalIntegrable _ _) fun t _ => f1 t) fun j => ?_).trans (le_of_eq ?_)
  · rw [← intervalIntegral.integral_const_mul]
    exact intervalIntegral.integral_mono_on (h.a_lt j).le ((cg.const_mul _).intervalIntegrable _ _) (cf.intervalIntegrable _ _) fun t ht => f2 t (ht.2.trans (he j))
  · rw [log_inv, log_pow]; push_cast; ring

/-! ## Part 3: early curves -/

lemma cc_mono {β β' u : ℝ} (hb : β ≤ β') (hu : 0 ≤ u) : cc β u ≤ cc β' u := by
  unfold cc
  exact cosh_le_cosh.2 (by rw [abs_of_nonneg (by positivity), abs_of_nonneg (by positivity)]; exact mul_le_mul_of_nonneg_right (sqrt_le_sqrt hb) hu)

/-- `√β coth(√β u)` rises with `β`. -/
lemma coth_mono {β β' u : ℝ} (h0 : 0 ≤ β) (hb : β ≤ β') (hu : 0 < u) : cc β u / ss β u ≤ cc β' u / ss β' u := by
  have key : ∀ β, 0 ≤ β → ss β u / cc β u = ∫ t in (0:ℝ)..u, 1 / cc β t ^ 2 := fun β hβ => by
    have := share_integral hβ 1 0 hu.le fun t _ => by simpa using one_pos.trans_le (one_le_cc β t)
    simpa [cc_zero, ss_zero] using this.symm
  have cd : ∀ β, 0 ≤ β → Continuous fun t => 1 / cc β t ^ 2 := fun β _ => by
    unfold cc; exact Continuous.div (g := fun t => cosh (√β * t) ^ 2) (by fun_prop) (by fun_prop) fun t => (pow_pos (cosh_pos _) 2).ne'
  have le : ss β' u / cc β' u ≤ ss β u / cc β u := by
    rw [key β h0, key β' (h0.trans hb)]
    refine intervalIntegral.integral_mono_on hu.le ((cd _ (h0.trans hb)).intervalIntegrable _ _) ((cd _ h0).intervalIntegrable _ _) fun t ht => ?_
    have p := one_pos.trans_le (one_le_cc β t)
    exact one_div_le_one_div_of_le (pow_pos p 2) (pow_le_pow_left₀ p.le (cc_mono hb ht.1) 2)
  have p := one_pos.trans_le (one_le_cc β u)
  have p' := one_pos.trans_le (one_le_cc β' u)
  have q := ss_pos β hu
  have q' := ss_pos β' hu
  rw [div_le_div_iff₀ p' p] at le
  rw [div_le_div_iff₀ q q']; linarith

lemma early_int {β τ l r : ℝ} (hβ : 0 ≤ β) (hτ : 0 ≤ τ) (hl : 0 ≤ l) (hr : l ≤ r) : IntervalIntegrable (fun t => 1 / yy β τ t ^ 2) volume l r := by
  refine ContinuousOn.intervalIntegrable ?_
  rw [uIcc_of_le hr]
  exact ContinuousOn.div (g := fun t => yy β τ t ^ 2) continuousOn_const (fun t _ => ((yy_slope hβ τ t).continuousAt.pow 2).continuousWithinAt) fun t ht => (pow_pos (yy_pos hτ (hl.trans ht.1)) 2).ne'

lemma early_from0 {β τ r : ℝ} (hβ : 0 ≤ β) (hτ : 0 ≤ τ) (hr : 0 ≤ r) : ∫ t in (0:ℝ)..r, 1 / yy β τ t ^ 2 = ss β r / yy β τ r := by
  rw [growth_curve_integral hβ hτ le_rfl hr, yy_zero, one_mul, sub_zero]

lemma tau_le {β τ t : ℝ} (hτ : 0 ≤ τ) (ht : 0 ≤ t) : τ * t ≤ yy β τ t := by
  have := mul_le_mul_of_nonneg_left (le_ss β ht) hτ; have := one_le_cc β t; unfold yy; linarith

/-- What an early curve expects from 0 to `r`. -/
lemma early_count0 {β τ r : ℝ} (hβ : 0 ≤ β) (hτ : 0 < τ) (hr : 0 < r) : log (∫ t in (0:ℝ)..r, 1 / yy β τ t ^ 2) ≤ -log τ := by
  have y := yy_pos (β := β) hτ.le hr.le
  rw [early_from0 hβ hτ.le hr.le, ← log_inv]
  refine log_le_log (div_pos (ss_pos β hr) y) ?_
  rw [div_le_iff₀ y, inv_mul_eq_div, le_div_iff₀ hτ]
  have := one_le_cc β r; unfold yy; linarith

/-- And between two later times. -/
lemma early_count {β τ l r : ℝ} (hβ : 0 ≤ β) (hτ : 0 < τ) (hl : 0 < l) (hr : l < r) : log (∫ t in l..r, 1 / yy β τ t ^ 2) ≤ log (1 / l - 1 / r) - 2 * log τ := by
  have gap : 0 < 1 / l - 1 / r := sub_pos.2 (one_div_lt_one_div_of_lt hl hr)
  have cp : Continuous fun t : ℝ => (τ * t) ^ 2 := by fun_prop
  have c : ContinuousOn (fun t : ℝ => 1 / (τ * t) ^ 2) (uIcc l r) := by
    rw [uIcc_of_le hr.le]
    exact continuousOn_const.div cp.continuousOn fun t ht => (pow_pos (mul_pos hτ (hl.trans_le ht.1)) 2).ne'
  have ii : ∫ t in l..r, 1 / (τ * t) ^ 2 = (1 / l - 1 / r) / τ ^ 2 := by
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (f := fun t => -(t⁻¹ / τ ^ 2)) (fun t ht => ?_) c.intervalIntegrable]
    · ring
    · rw [uIcc_of_le hr.le] at ht
      have := (hl.trans_le ht.1).ne'
      refine (((hasDerivAt_inv this).div_const _).neg).congr_deriv ?_; field_simp
  have le : ∫ t in l..r, 1 / yy β τ t ^ 2 ≤ (1 / l - 1 / r) / τ ^ 2 := by
    rw [← ii]
    refine intervalIntegral.integral_mono_on hr.le (early_int hβ hτ.le hl.le hr.le) c.intervalIntegrable fun t ht => ?_
    have ht0 := hl.trans_le ht.1
    exact one_div_le_one_div_of_le (pow_pos (mul_pos hτ ht0) 2) (pow_le_pow_left₀ (mul_pos hτ ht0).le (tau_le hτ.le ht0.le) 2)
  have pos : 0 < ∫ t in l..r, 1 / yy β τ t ^ 2 := intervalIntegral.intervalIntegral_pos_of_pos_on (early_int hβ hτ.le hl.le hr.le) (fun t ht => one_div_pos.2 (pow_pos (yy_pos hτ.le (hl.trans ht.1).le) 2)) hr
  have := log_le_log pos le
  rw [log_div gap.ne' (by positivity), log_pow] at this; push_cast at this; exact this

/-- What an early curve expects over all, if some systems were watched from 0. -/
lemma early_all (h : D.Legal) (ha : ∃ j, D.a j = 0) {e : ℝ} (he : 0 < e) (hej : ∀ j, D.a j = 0 → e ≤ D.e j) {β β₁ τ S : ℝ} (hβ : 0 ≤ β) (hβ₁ : β ≤ β₁) (hS : 0 < S) (hτ : S ≤ τ) :
    -log (D.G fun t => 1 / yy β τ t ^ 2) ≤ log τ + log (1 + cc β₁ e / ss β₁ e / S) - log (from0J D) := by
  classical
  have hτ0 := hS.trans_le hτ
  set q := cc β e / ss β e with eq
  have hs := ss_pos β he
  have hc := one_pos.trans_le (one_le_cc β e)
  have hq : 0 < q := div_pos hc hs
  have J0 : 0 < from0J D := by obtain ⟨j, hj⟩ := ha; exact Finset.card_pos.2 ⟨j, by simp [hj]⟩
  have J1 : (0:ℝ) < from0J D := by exact_mod_cast J0
  have one : ∀ j, D.a j = 0 → 1 / (τ + q) ≤ ∫ t in (D.a j)..(D.e j), 1 / yy β τ t ^ 2 := fun j hj => by
    have : 1 / (τ + q) = ∫ t in (0:ℝ)..e, 1 / yy β τ t ^ 2 := by
      have y := (yy_pos (β := β) hτ0.le he.le).ne'
      rw [early_from0 hβ hτ0.le he.le, eq, div_eq_div_iff (by positivity) y]; unfold yy; field_simp; ring
    rw [this, hj]
    refine intervalIntegral.integral_mono_interval le_rfl he.le (hej j hj) ?_ (early_int hβ hτ0.le le_rfl (he.le.trans (hej j hj)))
    filter_upwards [ae_restrict_mem measurableSet_Ioc] with t ht using one_div_nonneg.2 (sq_nonneg _)
  have G : from0J D * (1 / (τ + q)) ≤ D.G fun t => 1 / yy β τ t ^ 2 := by
    unfold History.G from0J
    rw [← nsmul_eq_mul]
    refine (Finset.card_nsmul_le_sum _ (fun j => ∫ t in (D.a j)..(D.e j), 1 / yy β τ t ^ 2) _ fun j hj => one j (Finset.mem_filter.1 hj).2).trans ?_
    refine Finset.sum_le_sum_of_subset_of_nonneg (Finset.filter_subset _ _) fun j _ _ => ?_
    exact intervalIntegral.integral_nonneg (h.a_lt j).le fun t _ => one_div_nonneg.2 (sq_nonneg _)
  have G' := log_le_log (mul_pos J1 (one_div_pos.2 (add_pos hτ0 hq))) G
  rw [log_mul J1.ne' (one_div_pos.2 (add_pos hτ0 hq)).ne', one_div, log_inv] at G'
  have q1 := coth_mono hβ hβ₁ he
  have hq1 : 0 < cc β₁ e / ss β₁ e := hq.trans_le q1
  have G3 : log (τ + q) ≤ log τ + log (1 + cc β₁ e / ss β₁ e / S) := by
    have p1 : 0 < 1 + cc β₁ e / ss β₁ e / S := add_pos one_pos (div_pos hq1 hS)
    rw [← log_mul hτ0.ne' p1.ne']
    refine log_le_log (add_pos hτ0 hq) ?_
    have : q ≤ τ * (cc β₁ e / ss β₁ e / S) := by
      rw [mul_div_assoc', le_div_iff₀ hS]
      calc q * S ≤ cc β₁ e / ss β₁ e * τ := mul_le_mul q1 hτ hS.le hq1.le
        _ = _ := mul_comm _ _
    linarith
  linarith

open Classical in
/-- The events that are not counted from 0. -/
noncomputable def notFrom0N (D : History ι κ σ) : ℝ := ∑ i, D.w i + ∑ k, if D.l k = 0 then 0 else D.n k

open Classical in
/-- The bound of the page. -/
noncomputable def earlyTail (D : History ι κ σ) (e β₁ S : ℝ) : ℝ :=
  -(2 * ∑ i, D.w i * log (D.x i)) + (∑ k, if D.l k = 0 then 0 else D.n k * log (1 / D.l k - 1 / D.r k)) + D.N * log (1 + cc β₁ e / ss β₁ e / S) - D.N * log (from0J D) - notFrom0N D * log S

/-- **Theorem 11 (3)** of growth.rst: some systems were watched from 0, each at least up to `e`; then where `τ ≥ S` and `β ≤ β₁`, `P` is at most `earlyTail`. (`cc β₁ e / ss β₁ e` is `√β₁ coth(√β₁ e)`.) -/
theorem growth_early (h : D.Legal) (hx : ∀ i, 0 < D.x i) (ha : ∃ j, D.a j = 0) {e : ℝ} (he : 0 < e) (hej : ∀ j, D.a j = 0 → e ≤ D.e j) {β β₁ τ S : ℝ} (hβ : 0 ≤ β) (hβ₁ : β ≤ β₁) (hS : 0 < S) (hτ : S ≤ τ) :
    profile D (early 0 β τ) ≤ earlyTail D e β₁ S := by
  classical
  have hτ0 := hS.trans_le hτ
  obtain ⟨f, -⟩ := early_profile h (s := 0) ⟨le_rfl, h.a_nonneg⟩ hβ hτ0.le
  have E : early 0 β τ = fun t => 1 / yy β τ t ^ 2 := by unfold early; simp
  rw [E] at f ⊢
  -- the failures
  have t1 : ∀ i, D.w i * log (1 / yy β τ (D.x i) ^ 2) ≤ D.w i * (-(2 * log τ) - 2 * log (D.x i)) := fun i => by
    refine mul_le_mul_of_nonneg_left ?_ (h.w_pos i).le
    have := log_le_log (mul_pos hτ0 (hx i)) (tau_le (β := β) hτ0.le (hx i).le)
    rw [log_mul hτ0.ne' (hx i).ne'] at this
    rw [one_div, log_inv, log_pow]; push_cast; linarith
  -- the counts
  have t2 : ∀ k, D.n k * log (∫ t in (D.l k)..(D.r k), 1 / yy β τ t ^ 2) ≤ -(D.n k * log τ) - (if D.l k = 0 then 0 else D.n k) * log τ + if D.l k = 0 then 0 else D.n k * log (1 / D.l k - 1 / D.r k) := fun k => by
    have hr := (h.l_nonneg k).trans_lt (h.l_lt k)
    split_ifs with z
    · have := mul_le_mul_of_nonneg_left (early_count0 hβ hτ0 hr) (h.n_pos k).le
      rw [z]; linarith
    · have := mul_le_mul_of_nonneg_left (early_count hβ hτ0 (lt_of_le_of_ne (h.l_nonneg k) (Ne.symm z)) (h.l_lt k)) (h.n_pos k).le
      linarith
  have hN := mul_le_mul_of_nonneg_left (early_all h ha he hej hβ hβ₁ hS hτ) h.N_pos.le
  have s1 := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => t1 i
  have s2 := Finset.sum_le_sum fun k (_ : k ∈ Finset.univ) => t2 k
  have hN' : 0 ≤ notFrom0N D := add_nonneg (Finset.sum_nonneg fun i _ => (h.w_pos i).le) (Finset.sum_nonneg fun k _ => by split_ifs; exacts [le_rfl, (h.n_pos k).le])
  have last := mul_le_mul_of_nonneg_left (log_le_log hS hτ) hN'
  simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.sum_neg_distrib, mul_sub, ← Finset.sum_mul, mul_neg] at s1 s2
  have e2 : ∑ i, D.w i * (2 * log (D.x i)) = 2 * ∑ i, D.w i * log (D.x i) := by rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by ring
  rw [e2] at s1
  unfold profile earlyTail
  unfold notFrom0N at last ⊢
  have eN : D.N = ∑ i, D.w i + ∑ k, D.n k := rfl
  rw [eN] at hN ⊢
  linarith

end Surpyval.GrowthInflectionBeyond

#print axioms Surpyval.GrowthInflectionBeyond.growth_steep
#print axioms Surpyval.GrowthInflectionBeyond.growth_steep_falls
#print axioms Surpyval.GrowthInflectionBeyond.growth_late
#print axioms Surpyval.GrowthInflectionBeyond.growth_early
