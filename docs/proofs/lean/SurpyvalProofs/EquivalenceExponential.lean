import Mathlib

/-!
# Two clocks with an Exponential life

`docs/proofs/equivalence_ageing.rst`, Theorems 4 and 4a. `u` is the rate by the first clock and `v = k u` that by the second, so the cumulative hazard at the readings `(h, s)` is `u h + v s`.
-/

open Real Set Filter Topology

namespace Surpyval.EquivalenceExponential

/-- The cumulative hazard at the readings `r = (h, s)`, for the rates `x = (u, v)`. -/
def haz (x r : ℝ × ℝ) : ℝ := x.1 * r.1 + x.2 * r.2

/-- What is known of a unit, by the readings of its two clocks. -/
inductive Known where
  | failedAt (r : ℝ × ℝ)
  | running (r : ℝ × ℝ)
  | failedBy (r : ℝ × ℝ)
  | failedBetween (l r : ℝ × ℝ)

/-- What it adds: the log of the density (but for terms without the parameters) or of the chance. -/
noncomputable def Known.val (x : ℝ × ℝ) : Known → ℝ
  | .failedAt r => log (haz x r) - haz x r
  | .running r => -haz x r
  | .failedBy r => log (1 - exp (-haz x r))
  | .failedBetween l r => -haz x l + log (1 - exp (-(haz x r - haz x l)))

/-- The reading, or the width of the interval, whose hazard a log is taken of. -/
def Known.logOf : Known → Option (ℝ × ℝ)
  | .failedAt r => some r
  | .running _ => none
  | .failedBy r => some r
  | .failedBetween l r => some (r - l)

variable {ι : Type*} [Fintype ι]

/-- The log-likelihood: rows with weights, each unit under watch from its own readings `e i` (`(0, 0)` for one watched from the start). A unit found failed after a late entry failed between the two. -/
noncomputable def ell (n : ι → ℝ) (d : ι → Known) (e : ι → ℝ × ℝ) (x : ℝ × ℝ) : ℝ := ∑ i, n i * ((d i).val x + haz x (e i))

/-- The rates at which the data have a likelihood above 0: neither is below 0, and every hazard whose log is taken is above 0. -/
def Dom (d : ι → Known) : Set (ℝ × ℝ) := {x | 0 ≤ x.1 ∧ 0 ≤ x.2 ∧ ∀ i r, (d i).logOf = some r → 0 < haz x r}

lemma haz_combo (x y r : ℝ × ℝ) (a b : ℝ) : haz (a • x + b • y) r = a * haz x r + b * haz y r := by
  simp only [haz, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul]; ring

lemma haz_sub (x l r : ℝ × ℝ) : haz x (r - l) = haz x r - haz x l := by simp only [haz, Prod.fst_sub, Prod.snd_sub]; ring

lemma convex_dom (d : ι → Known) : Convex ℝ (Dom d) := by
  intro x hx y hy a b ha hb hab
  refine ⟨?_, ?_, fun i r hr => ?_⟩
  · have := mul_nonneg ha hx.1; have := mul_nonneg hb hy.1
    simp only [Prod.fst_add, Prod.smul_fst, smul_eq_mul]; linarith
  · have := mul_nonneg ha hx.2.1; have := mul_nonneg hb hy.2.1
    simp only [Prod.snd_add, Prod.smul_snd, smul_eq_mul]; linarith
  · rw [haz_combo]
    have h1 := hx.2.2 i r hr
    have h2 := hy.2.2 i r hr
    rcases ha.eq_or_lt with rfl | h
    · rw [zero_add] at hab; subst hab; linarith
    · have := mul_pos h h1; have := mul_nonneg hb h2.le; linarith

/-- `log (1 - e^(-c))` is strictly concave above 0. -/
lemma chance_concave : StrictConcaveOn ℝ (Ioi 0) fun c => log (1 - exp (-c)) := by
  have pos : ∀ c ∈ Ioi (0 : ℝ), 0 < 1 - exp (-c) := fun c (hc : 0 < c) => by
    rw [sub_pos, exp_lt_one_iff]; linarith
  have d1 : ∀ c ∈ Ioi (0 : ℝ), HasDerivAt (fun c => log (1 - exp (-c))) (1 / (exp c - 1)) c := fun c hc => by
    have h := (((hasDerivAt_neg c).exp).const_sub 1).log (pos c hc).ne'
    refine h.congr_deriv ?_
    have h1 := pos c hc
    have h2 : exp c - 1 ≠ 0 := by have : 1 < exp c := one_lt_exp_iff.2 hc
                                  linarith
    rw [div_eq_div_iff h1.ne' h2]
    have : exp (-c) * exp c = 1 := by rw [← exp_add]; simp
    linear_combination this
  refine StrictAntiOn.strictConcaveOn_of_deriv (convex_Ioi 0) (fun c hc => (d1 c hc).continuousAt.continuousWithinAt) ?_
  rw [interior_Ioi]
  intro x hx y hy hxy
  rw [(d1 x hx).deriv, (d1 y hy).deriv]
  have h1 : 1 < exp x := one_lt_exp_iff.2 hx
  have h2 : exp x < exp y := exp_lt_exp.2 hxy
  exact one_div_lt_one_div_of_lt (by linarith) (by linarith)

/-- Along a line every row bends down, strictly where the hazard whose log it takes changes. -/
lemma val_concave (k : Known) {x y : ℝ × ℝ} (hx : ∀ r, k.logOf = some r → 0 < haz x r) (hy : ∀ r, k.logOf = some r → 0 < haz y r) {a b : ℝ} (ha : 0 < a) (hb : 0 < b)
    (hab : a + b = 1) :
    a * k.val x + b * k.val y ≤ k.val (a • x + b • y) ∧
      ((∃ r, k.logOf = some r ∧ haz x r ≠ haz y r) → a * k.val x + b * k.val y < k.val (a • x + b • y)) := by
  have two : ∀ {f : ℝ → ℝ}, StrictConcaveOn ℝ (Ioi 0) f → ∀ {p q : ℝ}, 0 < p → 0 < q → a * f p + b * f q ≤ f (a * p + b * q) ∧ (p ≠ q → a * f p + b * f q < f (a * p + b * q)) :=
    fun hf p q hp hq => ⟨by simpa using hf.concaveOn.2 (mem_Ioi.2 hp) (mem_Ioi.2 hq) ha.le hb.le hab, fun h => by simpa using hf.2 (mem_Ioi.2 hp) (mem_Ioi.2 hq) h ha hb hab⟩
  cases k with
  | failedAt r =>
    obtain ⟨h1, h2⟩ := two strictConcaveOn_log_Ioi (hx r rfl) (hy r rfl)
    simp only [Known.val, Known.logOf, haz_combo]
    refine ⟨by linarith, ?_⟩
    rintro ⟨r', e, hne⟩
    obtain rfl : r = r' := by simpa using e
    linarith [h2 hne]
  | running r =>
    simp only [Known.val, Known.logOf, haz_combo]
    exact ⟨by linarith, fun ⟨r', e, _⟩ => by simp at e⟩
  | failedBy r =>
    obtain ⟨h1, h2⟩ := two chance_concave (hx r rfl) (hy r rfl)
    simp only [Known.val, Known.logOf, haz_combo]
    refine ⟨h1, ?_⟩
    rintro ⟨r', e, hne⟩
    obtain rfl : r = r' := by simpa using e
    exact h2 hne
  | failedBetween l r =>
    have px := hx _ rfl
    have py := hy _ rfl
    obtain ⟨h1, h2⟩ := two chance_concave px py
    simp only [haz_sub] at h1 h2
    have e0 : a * haz x r + b * haz y r - (a * haz x l + b * haz y l) = a * (haz x r - haz x l) + b * (haz y r - haz y l) := by ring
    simp only [Known.val, Known.logOf, haz_combo, e0]
    refine ⟨by linarith, ?_⟩
    rintro ⟨r', e, hne⟩
    obtain rfl : r - l = r' := by simpa using e
    rw [haz_sub, haz_sub] at hne
    linarith [h2 hne]

/-- **Theorem 4** of equivalence_ageing.rst (Exponential): the log-likelihood is concave in the two rates, for any censoring and late entry. If the readings of two failures (or units found failed, or widths of intervals) are not in one proportion, it is strictly
concave; and then a point near which nothing is higher is the one best answer. -/
theorem two_clocks_exponential {n : ι → ℝ} (hn : ∀ i, 0 < n i) (d : ι → Known) (e : ι → ℝ × ℝ) :
    ConcaveOn ℝ (Dom d) (ell n d e) ∧
      ((∃ i j p q, (d i).logOf = some p ∧ (d j).logOf = some q ∧ p.1 * q.2 ≠ p.2 * q.1) →
        StrictConcaveOn ℝ (Dom d) (ell n d e) ∧
        ∀ x ∈ Dom d, IsLocalMaxOn (ell n d e) (Dom d) x → ∀ y ∈ Dom d, y ≠ x → ell n d e y < ell n d e x) := by
  have combo : ∀ {x y : ℝ × ℝ}, x ∈ Dom d → y ∈ Dom d → ∀ {a b : ℝ}, 0 < a → 0 < b → a + b = 1 →
      a * ell n d e x + b * ell n d e y ≤ ell n d e (a • x + b • y) ∧
        ((∃ i r, (d i).logOf = some r ∧ haz x r ≠ haz y r) → a * ell n d e x + b * ell n d e y < ell n d e (a • x + b • y)) := by
    intro x y hx hy a b ha hb hab
    have each := fun i => val_concave (d i) (hx.2.2 i) (hy.2.2 i) ha hb hab
    have e1 : a * ell n d e x + b * ell n d e y = ∑ i, n i * (a * (d i).val x + b * (d i).val y + haz (a • x + b • y) (e i)) := by
      simp only [ell, haz_combo]
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun i _ => by ring
    rw [e1, ell]
    constructor
    · exact Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (by linarith [(each i).1]) (hn i).le
    · rintro ⟨i, r, hr, hne⟩
      exact Finset.sum_lt_sum (fun i _ => mul_le_mul_of_nonneg_left (by linarith [(each i).1]) (hn i).le)
        ⟨i, Finset.mem_univ i, mul_lt_mul_of_pos_left (by linarith [(each i).2 ⟨r, hr, hne⟩]) (hn i)⟩
  refine ⟨⟨convex_dom d, fun x hx y hy a b ha hb hab => ?_⟩, fun ⟨i, j, p, q, hp, hq, hpq⟩ => ?_⟩
  · rcases ha.eq_or_lt with rfl | ha'
    · rw [zero_add] at hab; subst hab; simp
    rcases hb.eq_or_lt with rfl | hb'
    · rw [add_zero] at hab; subst hab; simp
    exact (combo hx hy ha' hb' hab).1
  · have strict : StrictConcaveOn ℝ (Dom d) (ell n d e) := by
      refine ⟨convex_dom d, fun x hx y hy hxy a b ha hb hab => (combo hx hy ha hb hab).2 ?_⟩
      by_contra h
      push Not at h
      have h1 := h i p hp
      have h2 := h j q hq
      -- two readings in different proportions fix the rates
      simp only [haz] at h1 h2
      refine hxy (Prod.ext ?_ ?_)
      · have : (x.1 - y.1) * (p.1 * q.2 - p.2 * q.1) = 0 := by linear_combination q.2 * h1 - p.2 * h2
        exact sub_eq_zero.1 ((mul_eq_zero.1 this).resolve_right (sub_ne_zero.2 hpq))
      · have : (x.2 - y.2) * (p.1 * q.2 - p.2 * q.1) = 0 := by linear_combination p.1 * h2 - q.1 * h1
        exact sub_eq_zero.1 ((mul_eq_zero.1 this).resolve_right (sub_ne_zero.2 hpq))
    refine ⟨strict, fun x hx hloc y hy hyx => ?_⟩
    have hmax := IsMaxOn.of_isLocalMaxOn_of_concaveOn hx hloc strict.concaveOn
    have hle : ell n d e y ≤ ell n d e x := hmax hy
    rcases hle.lt_or_eq with h | h
    · exact h
    · -- the middle of two best ones would be better
      have hm := strict.2 hx hy (Ne.symm hyx) (by norm_num : (0 : ℝ) < 1 / 2) (by norm_num : (0 : ℝ) < 1 / 2) (by norm_num)
      have hin := strict.1 hx hy (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num)
      have : ell n d e ((1 / 2 : ℝ) • x + (1 / 2 : ℝ) • y) ≤ ell n d e x := hmax hin
      simp only [smul_eq_mul] at hm
      linarith

/-! ## All in one proportion -/

/-- **Theorem 4a** of equivalence_ageing.rst (all in one proportion). Let the readings of the failures and of the units found failed, and the widths of the intervals, all be multiples `m i` (above 0) of one `(h₀, s₀)`, and let `(H, Z)` be the total by weight of the readings of the
failures and the units running and of the starts of the intervals, less those at entry. The model has `u > 0` and `k = v / u ≥ 0`.

If `Z h₀ > H s₀` a best answer has `k = 0`; if `Z h₀ < H s₀` there is none, for `s₀ > 0`; if they are equal every `k` is equally good. -/
theorem two_clocks_one_proportion {n : ι → ℝ} (d : ι → Known) (e : ι → ℝ × ℝ) {h0 s0 : ℝ} (hh : 0 ≤ h0) (hs : 0 ≤ s0) (hpos : 0 < h0 ∨ 0 < s0) (m : ι → ℝ)
    (hm : ∀ i r, (d i).logOf = some r → 0 < m i ∧ r = (m i * h0, m i * s0)) (T : ℝ × ℝ)
    (hT : T = ∑ i, n i • ((match d i with | .failedAt r => r | .running r => r | .failedBy _ => 0 | .failedBetween l _ => l) - e i)) :
    let Model : Set (ℝ × ℝ) := {x | 0 < x.1 ∧ 0 ≤ x.2}
    let Best : ℝ × ℝ → Prop := fun x => x ∈ Model ∧ ∀ y ∈ Model, 0 < haz y (h0, s0) → ell n d e y ≤ ell n d e x
    (T.1 * s0 < T.2 * h0 → ∀ x, 0 < haz x (h0, s0) → Best x → x.2 = 0) ∧
    (T.2 * h0 < T.1 * s0 → ∀ x, 0 < haz x (h0, s0) → ¬Best x) ∧
    (0 < h0 → T.2 * h0 = T.1 * s0 → ∀ x ∈ Model, 0 < haz x (h0, s0) → ∀ k, 0 ≤ k → ∃ u, 0 < u ∧ ell n d e (u, k * u) = ell n d e x) := by
  intro Model Best
  -- the log-likelihood is a function of the hazard at `(h₀, s₀)`, less a linear part
  have key : ∀ x y : ℝ × ℝ, haz x (h0, s0) = haz y (h0, s0) → ell n d e x + haz x T = ell n d e y + haz y T := by
    intro x y hxy
    have e1 : ∀ x : ℝ × ℝ, haz x T = ∑ i, n i * (haz x (match d i with | .failedAt r => r | .running r => r | .failedBy _ => 0 | .failedBetween l _ => l) - haz x (e i)) := fun x => by
      rw [hT]
      simp only [haz, Prod.fst_sum, Prod.snd_sum, Prod.smul_fst, Prod.smul_snd, Prod.fst_sub, Prod.snd_sub, smul_eq_mul, Finset.mul_sum]
      rw [← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun i _ => by ring
    rw [e1 x, e1 y, ell, ell, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    have same : ∀ r, (d i).logOf = some r → haz x r = haz y r := fun r hr => by
      rw [(hm i r hr).2]
      have : ∀ x : ℝ × ℝ, haz x (m i * h0, m i * s0) = m i * haz x (h0, s0) := fun x => by simp only [haz]; ring
      rw [this, this, hxy]
    have goal : (d i).val x + haz x (match d i with | .failedAt r => r | .running r => r | .failedBy _ => 0 | .failedBetween l _ => l) =
        (d i).val y + haz y (match d i with | .failedAt r => r | .running r => r | .failedBy _ => 0 | .failedBetween l _ => l) := by
      cases hd : d i with
      | failedAt r => simp only [Known.val]; rw [same r (by rw [hd]; rfl)]
      | running r => simp only [Known.val]; ring
      | failedBy r => simp only [Known.val]; rw [same r (by rw [hd]; rfl)]; simp [haz]
      | failedBetween l r =>
        have := same (r - l) (by rw [hd]; rfl)
        rw [haz_sub, haz_sub] at this
        simp only [Known.val]; rw [this]; ring
    linear_combination (n i) * goal
  refine ⟨fun hlt x hx hb => ?_, fun hlt x hx hb => ?_, fun hh0 heq x hxm hx k hk => ?_⟩
  · -- move all to the first clock
    by_contra hne
    have x2 : 0 < x.2 := lt_of_le_of_ne hb.1.2 (Ne.symm hne)
    rcases hh.eq_or_lt with h | h
    · -- `h₀ = 0`: then `T.1 s₀ < 0`, and more of the first clock is better
      subst h
      have hs0 : 0 < s0 := hpos.resolve_left (lt_irrefl 0)
      have hT1 : T.1 < 0 := by by_contra hc; have := mul_nonneg (not_lt.1 hc) hs0.le; linarith
      have h1 := key (x.1 + 1, x.2) x (by simp only [haz]; ring)
      have h2 := hb.2 (x.1 + 1, x.2) ⟨by have := hb.1.1; simp only; linarith, hb.1.2⟩ (by simp only [haz] at hx ⊢; linarith)
      simp only [haz] at h1; nlinarith
    · have h1 := key (x.1 + x.2 * s0 / h0, 0) x (by simp only [haz]; field_simp; ring)
      have hin : 0 < x.1 + x.2 * s0 / h0 := by have := hb.1.1; positivity
      have h2 := hb.2 (x.1 + x.2 * s0 / h0, 0) ⟨hin, le_rfl⟩ (by simp only [haz]; have := mul_pos hin h; linarith)
      simp only [haz] at h1
      have h3 : x.2 * s0 / h0 * T.1 < x.2 * T.2 := by
        rw [div_mul_eq_mul_div, div_lt_iff₀ h]; nlinarith
      nlinarith
  · -- more of the second clock is better
    rcases hs.eq_or_lt with h | h
    · subst h
      have hh0 : 0 < h0 := hpos.resolve_right (lt_irrefl 0)
      have hT2 : T.2 < 0 := by by_contra hc; have := mul_nonneg (not_lt.1 hc) hh0.le; linarith
      have h1 := key (x.1, x.2 + 1) x (by simp only [haz]; ring)
      have h2 := hb.2 (x.1, x.2 + 1) ⟨hb.1.1, by have := hb.1.2; simp only; linarith⟩ (by simp only [haz] at hx ⊢; linarith)
      simp only [haz] at h1; nlinarith
    · have h1 := key (x.1 / 2, x.2 + x.1 / 2 * h0 / s0) x (by simp only [haz]; field_simp; ring)
      have hx1 := hb.1.1
      have h2 := hb.2 (x.1 / 2, x.2 + x.1 / 2 * h0 / s0) ⟨by simp only; linarith, by have := hb.1.2; simp only; positivity⟩
        (by have : haz (x.1 / 2, x.2 + x.1 / 2 * h0 / s0) (h0, s0) = haz x (h0, s0) := by simp only [haz]; field_simp; ring
            rw [this]; exact hx)
      simp only [haz] at h1
      have h3 : x.1 / 2 * h0 / s0 * T.2 < x.1 / 2 * T.1 := by
        rw [div_mul_eq_mul_div, div_lt_iff₀ h]; nlinarith
      nlinarith
  · have hd : 0 < h0 + k * s0 := by positivity
    refine ⟨haz x (h0, s0) / (h0 + k * s0), by positivity, ?_⟩
    have h1 := key (haz x (h0, s0) / (h0 + k * s0), k * (haz x (h0, s0) / (h0 + k * s0))) x (by simp only [haz]; field_simp)
    have h2 : haz (haz x (h0, s0) / (h0 + k * s0), k * (haz x (h0, s0) / (h0 + k * s0))) T = haz x T := by
      have e2 : T.2 = T.1 * s0 / h0 := by rw [eq_div_iff hh0.ne']; exact heq
      simp only [haz]; rw [e2]; field_simp
    rw [h2] at h1; linarith

end Surpyval.EquivalenceExponential

#print axioms Surpyval.EquivalenceExponential.two_clocks_exponential
#print axioms Surpyval.EquivalenceExponential.two_clocks_one_proportion
