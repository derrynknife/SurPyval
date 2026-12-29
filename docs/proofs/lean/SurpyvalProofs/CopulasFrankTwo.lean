import SurpyvalProofs.CopulasBest
import SurpyvalProofs.CopulasTwoEnds
import SurpyvalProofs.CopulasAMH
import SurpyvalProofs.CopulasGiven

/-!
# The Frank copula of two series, over all `θ`

`docs/proofs/copulas.rst`, Theorem 1 with its corollary. For two series `θ` can be below 0. The Frank
with `-θ` is that with `θ`, one series turned, so its other end is perfect dependence for the rows
turned.
-/

open Set Filter Topology

namespace Surpyval.CopulasFrankTwo

open CopulasRows CopulasTwoEnds
open CopulasAMH (Side)

/-! ## The formulas, for `θ` of either sign -/

/-- The copula. -/
noncomputable def cop (t u v : ℝ) : ℝ :=
  -Real.log (1 - (1 - Real.exp (-(t * u))) * (1 - Real.exp (-(t * v))) / (1 - Real.exp (-t))) / t

/-- `y + z - y z - E`, with `y = e^(-θ u)`, `z = e^(-θ v)` and `E = e^(-θ)`. -/
noncomputable def low (t u v : ℝ) : ℝ := Real.exp (-(t * u)) + Real.exp (-(t * v))
  - Real.exp (-(t * u)) * Real.exp (-(t * v)) - Real.exp (-t)

/-- The chance that the second is at most `v`, given the first at `u`. -/
noncomputable def giv (t u v : ℝ) : ℝ :=
  Real.exp (-(t * u)) * (1 - Real.exp (-(t * v))) / low t u v

/-- The density. -/
noncomputable def den (t u v : ℝ) : ℝ :=
  t * (1 - Real.exp (-t)) * (Real.exp (-(t * u)) * Real.exp (-(t * v))) / low t u v ^ 2

/-- The length of what is said of one series, at independence: 1 for a series seen. -/
noncomputable def width : Side → ℝ
  | .seen _ => 1
  | .range a b => b - a

/-- The likelihood of a row for `θ ≠ 0`. -/
noncomputable def off (t : ℝ) : Side → Side → ℝ
  | .seen u, .seen v => den t u v
  | .seen u, .range a b => giv t u b - giv t u a
  | .range a b, .seen v => giv t v b - giv t v a
  | .range a b, .range c d => cop t b d - cop t b c - (cop t a d - cop t a c)

/-- The likelihood of a row for any `θ`. -/
noncomputable def like (t : ℝ) (s q : Side) : ℝ :=
  if t = 0 then width s * width q else off t s q

lemma like_off {t : ℝ} (h : t ≠ 0) (s q : Side) : like t s q = off t s q := ite_eq_right h

/-- What is said of a series, read from its other end. -/
def turn : Side → Side
  | .seen u => .seen (1 - u)
  | .range a b => .range (1 - b) (1 - a)

/-- The row of two series as one of `CopulasRows`. -/
def told : Side → Side → Says
  | .seen u, .seen v => ⟨[u, v], []⟩
  | .seen u, .range a b => ⟨[u], [(a, b)]⟩
  | .range a b, .seen v => ⟨[v], [(a, b)]⟩
  | .range a b, .range c d => ⟨[], [(a, b), (c, d)]⟩

lemma told_legal {s q : Side} (hs : s.Legal) (hq : q.Legal) : (told s q).Legal := by
  cases s <;> cases q <;> simp only [told, Says.Legal, CopulasRows.Legal] <;>
    simp only [Side.Legal] at hs hq <;> simp_all [Ioo]

lemma turn_legal {s : Side} (h : s.Legal) : (turn s).Legal := by
  cases s with
  | seen u => exact ⟨by linarith [h.2], by linarith [h.1]⟩
  | range a b => exact ⟨by linarith [h.2.2], by linarith [h.2.1], by linarith [h.1]⟩

lemma low_pos {t u v : ℝ} (h : 0 < t) (hu : u ∈ Icc (0 : ℝ) 1) (hv : v ∈ Icc (0 : ℝ) 1) :
    0 < low t u v := by
  have y := Real.exp_pos (-(t * u))
  have y1 : Real.exp (-(t * u)) ≤ 1 := Real.exp_le_one_iff.mpr (by nlinarith [hu.1])
  have E1 := exp_below_one (neg_lt_zero.mpr h)
  have E2 : Real.exp (-t) ≤ Real.exp (-(t * v)) := Real.exp_le_exp.mpr (by nlinarith [hv.2])
  have z1 : Real.exp (-(t * v)) ≤ 1 := Real.exp_le_one_iff.mpr (by nlinarith [hv.1])
  have e : low t u v = Real.exp (-(t * u)) * (1 - Real.exp (-(t * v)))
      + (Real.exp (-(t * v)) - Real.exp (-t)) := by unfold low; ring
  rw [e]
  rcases z1.eq_or_lt with h1 | h1
  · rw [h1]; nlinarith
  · have := mul_pos y (sub_pos.mpr h1); linarith

/-! ## For `θ > 0` it is the Frank of `CopulasRows` -/

lemma exp_tau {t u v : ℝ} (h : 0 < t) (hu : 0 < u) (hv : 0 < v) :
    (1 - Real.exp (-t)) * Real.exp (-((frank t).tau u + (frank t).tau v))
      = (1 - Real.exp (-(t * u))) * (1 - Real.exp (-(t * v))) / (1 - Real.exp (-t)) := by
  have G0 : 0 < 1 - Real.exp (-t) := by linarith [exp_below_one (neg_lt_zero.mpr h)]
  have gu : 0 < 1 - Real.exp (-(t * u)) := by
    linarith [exp_below_one (neg_lt_zero.mpr (mul_pos h hu))]
  have gv : 0 < 1 - Real.exp (-(t * v)) := by
    linarith [exp_below_one (neg_lt_zero.mpr (mul_pos h hv))]
  simp only [frank]
  rw [neg_add, neg_neg, neg_neg, Real.exp_add, Real.exp_log (div_pos gu G0),
    Real.exp_log (div_pos gv G0)]
  field_simp

lemma one_sub_p {t u v : ℝ} (h : 0 < t) :
    1 - (1 - Real.exp (-(t * u))) * (1 - Real.exp (-(t * v))) / (1 - Real.exp (-t))
      = low t u v / (1 - Real.exp (-t)) := by
  have G0 : 1 - Real.exp (-t) ≠ 0 := by linarith [exp_below_one (neg_lt_zero.mpr h)]
  unfold low; field_simp; ring

lemma cop_eq {t u v : ℝ} (h : 0 < t) (hu : 0 < u) (hv : 0 < v) :
    (frank t).D 0 ((frank t).tau u + (frank t).tau v) = cop t u v := by
  change -Real.log (1 - (1 - Real.exp (-t)) * Real.exp (-((frank t).tau u + (frank t).tau v))) / t = _
  rw [exp_tau h hu hv, cop]

lemma giv_eq {t u v : ℝ} (h : 0 < t) (hu : u ∈ Ioo (0 : ℝ) 1) (hv : v ∈ Ioc (0 : ℝ) 1) :
    (frank t).g u * (frank t).D 1 ((frank t).tau u + (frank t).tau v) = giv t u v := by
  have G0 : 1 - Real.exp (-t) ≠ 0 := by linarith [exp_below_one (neg_lt_zero.mpr h)]
  have gu : 1 - Real.exp (-(t * u)) ≠ 0 := by
    linarith [exp_below_one (neg_lt_zero.mpr (mul_pos h hu.1))]
  have L := (low_pos h (Ioo_subset_Icc_self hu) (Ioc_subset_Icc_self hv)).ne'
  change t * Real.exp (-(t * u)) / (1 - Real.exp (-(t * u)))
    * ((joePoly 0 0).eval ((1 - Real.exp (-t)) * Real.exp (-((frank t).tau u + (frank t).tau v))
      / (1 - (1 - Real.exp (-t)) * Real.exp (-((frank t).tau u + (frank t).tau v)))) / t) = _
  rw [exp_tau h hu.1 hv.1, one_sub_p h, joePoly, Polynomial.eval_X, giv, div_div_div_cancel_right₀ G0]
  have := h.ne'
  field_simp

lemma den_eq {t u v : ℝ} (h : 0 < t) (hu : u ∈ Ioo (0 : ℝ) 1) (hv : v ∈ Ioo (0 : ℝ) 1) :
    (frank t).g u * (frank t).g v * (frank t).D 2 ((frank t).tau u + (frank t).tau v)
      = den t u v := by
  have G0 : 1 - Real.exp (-t) ≠ 0 := by linarith [exp_below_one (neg_lt_zero.mpr h)]
  have gu : 1 - Real.exp (-(t * u)) ≠ 0 := by
    linarith [exp_below_one (neg_lt_zero.mpr (mul_pos h hu.1))]
  have gv : 1 - Real.exp (-(t * v)) ≠ 0 := by
    linarith [exp_below_one (neg_lt_zero.mpr (mul_pos h hv.1))]
  have L := (low_pos h (Ioo_subset_Icc_self hu) (Ioo_subset_Icc_self hv)).ne'
  change t * Real.exp (-(t * u)) / (1 - Real.exp (-(t * u)))
    * (t * Real.exp (-(t * v)) / (1 - Real.exp (-(t * v))))
    * ((joePoly 0 1).eval ((1 - Real.exp (-t)) * Real.exp (-((frank t).tau u + (frank t).tau v))
      / (1 - (1 - Real.exp (-t)) * Real.exp (-((frank t).tau u + (frank t).tau v)))) / t) = _
  have P : ∀ z : ℝ, (joePoly 0 1).eval z = z * (1 + z) := fun z => by simp [joePoly]
  rw [P, exp_tau h hu.1 hv.1, one_sub_p h, div_div_div_cancel_right₀ G0]
  have k : 1 + (1 - Real.exp (-(t * u))) * (1 - Real.exp (-(t * v))) / low t u v
      = (1 - Real.exp (-t)) / low t u v := by
    rw [eq_div_iff L, add_mul, one_mul, div_mul_cancel₀ _ L]; unfold low; ring
  rw [k, den]
  have := h.ne'
  field_simp

lemma cop_zero_left (t v : ℝ) : cop t 0 v = 0 := by simp [cop]
lemma cop_zero_right (t u : ℝ) : cop t u 0 = 0 := by simp [cop]
lemma giv_zero (t u : ℝ) : giv t u 0 = 0 := by simp [giv]

/-- For `θ > 0` the likelihood is that of the generator. -/
theorem like_pos_side {t : ℝ} (h : 0 < t) {s q : Side} (hs : s.Legal) (hq : q.Legal) :
    like t s q = (frank t).like (told s q) := by
  have one : ∀ u ∈ Ioo (0 : ℝ) 1, ∀ a b : ℝ, 0 ≤ a → a < b → b ≤ 1 →
      giv t u b - giv t u a = (frank t).like ⟨[u], [(a, b)]⟩ := by
    intro u hu a b ha hab hb
    rw [← giv_eq h hu ⟨ha.trans_lt hab, hb⟩]
    rcases ha.eq_or_lt with e | e
    · subst e; simp [Gen.like, rng, giv_zero]
    · rw [← giv_eq h hu ⟨e, hab.le.trans hb⟩]
      simp [Gen.like, rng, e.ne']; ring
  rw [like_off h.ne']
  cases s with
  | seen u => cases q with
    | seen v =>
      simp only [told, off]
      rw [← den_eq h hs hq]; simp [Gen.like, rng]
    | range a b => exact one u hs a b hq.1 hq.2.1 hq.2.2
  | range a b => cases q with
    | seen v => exact one v hq a b hs.1 hs.2.1 hs.2.2
    | range c d =>
      have hb : 0 < b := hs.1.trans_lt hs.2.1
      have hd : 0 < d := hq.1.trans_lt hq.2.1
      simp only [told, off]
      rw [← cop_eq h hb hd]
      rcases hs.1.eq_or_lt with ea | ea <;> rcases hq.1.eq_or_lt with ec | ec
      · subst ea; subst ec
        simp [Gen.like, rng, cop_zero_left, cop_zero_right]
      · subst ea
        rw [← cop_eq h hb ec]
        simp [Gen.like, rng, cop_zero_left, ec.ne']
      · subst ec
        rw [← cop_eq h ea hd]
        simp [Gen.like, rng, cop_zero_right, ea.ne']
      · rw [← cop_eq h hb ec, ← cop_eq h ea hd, ← cop_eq h ea ec]
        simp [Gen.like, rng, ea.ne', ec.ne']

/-! ## `-θ` is `θ` with one series turned -/

section Turned

variable {t u v : ℝ}

lemma exp_turn (t v : ℝ) : Real.exp (-(-t * v)) = Real.exp (-(t * (1 - v))) / Real.exp (-t) := by
  rw [← Real.exp_sub]; congr 1; ring

lemma exp_flip (t u : ℝ) : Real.exp (-(-t * u)) = (Real.exp (-(t * u)))⁻¹ := by
  rw [← Real.exp_neg]; congr 1; ring

lemma exp_flip' (t : ℝ) : Real.exp (- -t) = (Real.exp (-t))⁻¹ := by rw [← Real.exp_neg]

lemma low_turn (t u v : ℝ) : low (-t) u v
    = -(low t u (1 - v) / (Real.exp (-(t * u)) * Real.exp (-t))) := by
  unfold low
  rw [exp_turn t v, exp_flip t u, exp_flip' t]
  have := (Real.exp_pos (-(t * u))).ne'
  have := (Real.exp_pos (-t)).ne'
  field_simp
  ring

lemma one_sub_ne (h : 0 < t) : 1 - Real.exp (-t) ≠ 0 := by
  linarith [exp_below_one (neg_lt_zero.mpr h)]

lemma cop_turn (h : 0 < t) (hu : u ∈ Icc (0 : ℝ) 1) (hv : v ∈ Icc (0 : ℝ) 1) :
    cop (-t) u v = u - cop t u (1 - v) := by
  have L := low_pos h hu (v := 1 - v) ⟨by linarith [hv.2], by linarith [hv.1]⟩
  have G := one_sub_ne h
  have G0 : 0 < 1 - Real.exp (-t) := by linarith [exp_below_one (neg_lt_zero.mpr h)]
  have y := Real.exp_pos (-(t * u))
  have E := Real.exp_pos (-t)
  have e : 1 - (1 - Real.exp (-(-t * u))) * (1 - Real.exp (-(-t * v))) / (1 - Real.exp (- -t))
      = low t u (1 - v) / (1 - Real.exp (-t)) / Real.exp (-(t * u)) := by
    rw [exp_turn t v, exp_flip t u, exp_flip' t]
    have k : 1 - (Real.exp (-t))⁻¹ ≠ 0 := by
      intro h0
      have : (Real.exp (-t))⁻¹ = 1 := by linarith
      rw [inv_eq_one] at this
      exact G (by rw [this]; ring)
    have k' : Real.exp (-t) - 1 ≠ 0 := fun h0 => G (by linarith)
    unfold low
    have := y.ne'
    have := E.ne'
    rw [show 1 - (Real.exp (-t))⁻¹ = (Real.exp (-t) - 1) / Real.exp (-t) by field_simp,
      show 1 - Real.exp (-t) = -(Real.exp (-t) - 1) by ring]
    field_simp
    ring
  unfold cop
  rw [e, one_sub_p h, Real.log_div (div_pos L G0).ne' y.ne', Real.log_exp]
  have := h.ne'
  field_simp
  ring

lemma giv_turn (h : 0 < t) (hu : u ∈ Icc (0 : ℝ) 1) (hv : v ∈ Icc (0 : ℝ) 1) :
    giv (-t) u v = 1 - giv t u (1 - v) := by
  have L := (low_pos h hu (v := 1 - v) ⟨by linarith [hv.2], by linarith [hv.1]⟩).ne'
  unfold giv
  rw [low_turn, exp_turn t v, exp_flip t u, eq_sub_iff_add_eq]
  have := (Real.exp_pos (-(t * u))).ne'
  have := (Real.exp_pos (-t)).ne'
  field_simp
  unfold low
  ring

lemma giv_turn' (h : 0 < t) (hu : u ∈ Icc (0 : ℝ) 1) (hv : v ∈ Icc (0 : ℝ) 1) :
    giv (-t) u v = giv t (1 - u) v := by
  have hu' : 1 - u ∈ Icc (0 : ℝ) 1 := ⟨by linarith [hu.2], by linarith [hu.1]⟩
  have L := (low_pos h hu' hv).ne'
  have s : low (-t) u v = -(low t (1 - u) v / (Real.exp (-(t * v)) * Real.exp (-t))) := by
    have a : ∀ a b : ℝ, low t a b = low t b a := fun a b => by unfold low; ring
    have b : low (-t) u v = low (-t) v u := by unfold low; ring
    rw [b, low_turn, a]
  unfold giv
  rw [s, exp_turn t u, exp_flip t v]
  have := (Real.exp_pos (-(t * v))).ne'
  have := (Real.exp_pos (-t)).ne'
  field_simp
  ring

lemma den_turn (h : 0 < t) (hu : u ∈ Icc (0 : ℝ) 1) (hv : v ∈ Icc (0 : ℝ) 1) :
    den (-t) u v = den t u (1 - v) := by
  have L := (low_pos h hu (v := 1 - v) ⟨by linarith [hv.2], by linarith [hv.1]⟩).ne'
  unfold den
  rw [low_turn, exp_turn t v, exp_flip t u, exp_flip' t]
  have := (Real.exp_pos (-(t * u))).ne'
  have := (Real.exp_pos (-t)).ne'
  field_simp
  ring

end Turned

/-- **The Frank with `-θ` is that with `θ`, the second series turned.** -/
theorem like_turned {t : ℝ} (h : 0 ≤ t) {s q : Side} (hs : s.Legal) (hq : q.Legal) :
    like (-t) s q = like t s (turn q) := by
  rcases h.eq_or_lt with h | h
  · subst h
    simp only [like, neg_zero, ite_true]
    cases q <;> simp [turn, width]
  have cl : ∀ {a : ℝ}, 0 < a ∧ a < 1 → a ∈ Icc (0 : ℝ) 1 := fun h => ⟨h.1.le, h.2.le⟩
  rw [like_off (neg_ne_zero.mpr h.ne'), like_off h.ne']
  cases s with
  | seen u => cases q with
    | seen v => exact den_turn h (cl hs) (cl hq)
    | range a b =>
      simp only [turn, off]
      rw [giv_turn h (cl hs) ⟨hq.1.trans hq.2.1.le, hq.2.2⟩,
        giv_turn h (cl hs) ⟨hq.1, hq.2.1.le.trans hq.2.2⟩]
      ring
  | range a b =>
    have ma : a ∈ Icc (0 : ℝ) 1 := ⟨hs.1, hs.2.1.le.trans hs.2.2⟩
    have mb : b ∈ Icc (0 : ℝ) 1 := ⟨hs.1.trans hs.2.1.le, hs.2.2⟩
    cases q with
    | seen v =>
      simp only [turn, off]
      rw [giv_turn' h (cl hq) mb, giv_turn' h (cl hq) ma]
    | range c d =>
      have mc : c ∈ Icc (0 : ℝ) 1 := ⟨hq.1, hq.2.1.le.trans hq.2.2⟩
      have md : d ∈ Icc (0 : ℝ) 1 := ⟨hq.1.trans hq.2.1.le, hq.2.2⟩
      simp only [turn, off]
      rw [cop_turn h mb md, cop_turn h mb mc, cop_turn h ma md, cop_turn h ma mc]
      ring

/-- At independence the likelihood is the product of the lengths. -/
lemma like_indep {s q : Side} (hs : s.Legal) (hq : q.Legal) :
    indep.like (told s q) = width s * width q := by
  have e : ∀ x y : ℝ, 0 < x → 0 < y → Real.exp (-(-Real.log x + -Real.log y)) = x * y := by
    intro x y hx hy
    rw [neg_add, neg_neg, neg_neg, Real.exp_add, Real.exp_log hx, Real.exp_log hy]
  have one : ∀ u ∈ Ioo (0 : ℝ) 1, ∀ a b : ℝ, 0 ≤ a → a < b →
      indep.like ⟨[u], [(a, b)]⟩ = b - a := by
    intro u hu a b ha hab
    have hb := ha.trans_lt hab
    have := hu.1.ne'
    rcases ha.eq_or_lt with h | h
    · subst h
      simp only [Gen.like, rng, indep, List.map_cons, List.map_nil, List.prod_cons, List.prod_nil,
        List.sum_cons, List.sum_nil, add_zero, mul_one, ite_true, sub_zero]
      rw [e _ _ hu.1 hb]; field_simp
    · simp only [Gen.like, rng, indep, List.map_cons, List.map_nil, List.prod_cons, List.prod_nil,
        List.sum_cons, List.sum_nil, add_zero, mul_one, h.ne', ite_false]
      rw [e _ _ hu.1 hb, e _ _ hu.1 h]; field_simp
  cases s with
  | seen u => cases q with
    | seen v =>
      have := hs.1.ne'
      have := hq.1.ne'
      simp only [told, Gen.like, rng, indep, List.map_cons, List.map_nil, List.prod_cons,
        List.prod_nil, List.sum_cons, List.sum_nil, add_zero, mul_one, width]
      rw [e _ _ hs.1 hq.1]; field_simp
    | range a b => simp only [told, width, one_mul]; exact one u hs a b hq.1 hq.2.1
  | range a b => cases q with
    | seen v => simp only [told, width, mul_one]; exact one v hq a b hs.1 hs.2.1
    | range c d =>
      have hb := hs.1.trans_lt hs.2.1
      have hd := hq.1.trans_lt hq.2.1
      simp only [told, Gen.like, rng, indep, List.map_nil, List.prod_nil, List.sum_nil, zero_add,
        one_mul, width]
      rw [e _ _ hb hd]
      rcases hs.1.eq_or_lt with ea | ea <;> rcases hq.1.eq_or_lt with ec | ec
      · subst ea; subst ec; simp
      · subst ea
        simp only [ec.ne', ite_true, ite_false]
        rw [e _ _ hb ec]; ring
      · subst ec
        simp only [ea.ne', ite_true, ite_false]
        rw [e _ _ ea hd]; ring
      · simp only [ea.ne', ec.ne', ite_false]
        rw [e _ _ hb ec, e _ _ ea hd, e _ _ ea ec]; ring

/-- For `θ ≥ 0` the likelihood is that of the family of `CopulasBest.lean`. -/
theorem like_right {t : ℝ} (h : 0 ≤ t) {s q : Side} (hs : s.Legal) (hq : q.Legal) :
    like t s q = (frankAll t).like (told s q) := by
  rcases h.eq_or_lt with h | h
  · subst h
    simp only [like, frankAll, ite_true]
    exact (like_indep hs hq).symm
  · rw [frankAll, ite_eq_right h.ne']; exact like_pos_side h hs hq

/-! ## Theorem 1 -/

/-- A row of two series, with its count or weight. -/
structure Pair where
  one : Side
  two : Side
  n : ℝ

def Pair.Legal (r : Pair) : Prop := r.one.Legal ∧ r.two.Legal ∧ 0 < r.n

/-- The log-likelihood at any `θ`. -/
noncomputable def pairLik (rows : List Pair) (t : ℝ) : ℝ :=
  (rows.map fun r => r.n * Real.log (like t r.one r.two)).sum

/-- The rows as they are seen towards `u = v`, and towards `u + v = 1`. -/
def ahead (rows : List Pair) : List Row := rows.map fun r => ⟨told r.one r.two, r.n⟩
def back (rows : List Pair) : List Row := rows.map fun r => ⟨told r.one (turn r.two), r.n⟩

lemma ahead_legal {rows : List Pair} (h : ∀ r ∈ rows, r.Legal) : ∀ r ∈ ahead rows, r.Legal := by
  intro x hx
  obtain ⟨r, hr, rfl⟩ := List.mem_map.mp hx
  exact ⟨told_legal (h r hr).1 (h r hr).2.1, (h r hr).2.2⟩

lemma back_legal {rows : List Pair} (h : ∀ r ∈ rows, r.Legal) : ∀ r ∈ back rows, r.Legal := by
  intro x hx
  obtain ⟨r, hr, rfl⟩ := List.mem_map.mp hx
  exact ⟨told_legal (h r hr).1 (turn_legal (h r hr).2.1), (h r hr).2.2⟩

lemma lik_ahead {rows : List Pair} (h : ∀ r ∈ rows, r.Legal) {t : ℝ} (ht : 0 ≤ t) :
    pairLik rows t = logLik (ahead rows) (frankAll t) := by
  simp only [pairLik, logLik, ahead, List.map_map]
  congr 1
  refine List.map_congr_left fun r hr => ?_
  simp only [Function.comp, like_right ht (h r hr).1 (h r hr).2.1]

lemma lik_back {rows : List Pair} (h : ∀ r ∈ rows, r.Legal) {t : ℝ} (ht : 0 ≤ t) :
    pairLik rows (-t) = logLik (back rows) (frankAll t) := by
  simp only [pairLik, logLik, back, List.map_map]
  congr 1
  refine List.map_congr_left fun r hr => ?_
  simp only [Function.comp]
  rw [like_turned ht (h r hr).1 (h r hr).2.1, like_right ht (h r hr).1 (turn_legal (h r hr).2.1)]

lemma pairLik_cont {rows : List Pair} (h : ∀ r ∈ rows, r.Legal) : Continuous (pairLik rows) := by
  have c1 : ContinuousOn (pairLik rows) (Ici 0) :=
    (frank_family.cont (ahead_legal h)).congr fun t ht => lik_ahead h ht
  have c2 : ContinuousOn (pairLik rows) (Iic 0) := by
    have := (frank_family.cont (back_legal h)).comp (t := Ici (0 : ℝ)) (s := Iic (0 : ℝ))
      (f := fun t => -t) continuous_neg.continuousOn fun t ht => by
        simp only [mem_Iic, mem_Ici] at ht ⊢; linarith
    refine this.congr fun t ht => ?_
    have := lik_back h (t := -t) (by simp only [mem_Iic] at ht; linarith)
    rw [neg_neg] at this
    exact this
  rw [← continuousOn_univ, ← Iic_union_Ici (a := (0 : ℝ))]
  exact c2.union_of_isClosed c1 isClosed_Iic isClosed_Ici

/-- The limit at perfect dependence of rows as `Theorem 1` has it. -/
def IsEnd (rows : List Row) (B : EReal) : Prop :=
  ((∃ r ∈ rows, ∀ p, ¬r.told.Can p) → B = ⊥) ∧ ((∀ r ∈ rows, ∃ p, r.told.Can p) →
    (0 < powerSum rows → B = ⊤) ∧ (powerSum rows < 0 → B = ⊥) ∧
      (powerSum rows = 0 → B ≠ ⊥ ∧ B ≠ ⊤))

lemma family_end {G : ℝ → Gen} {γ : ℝ → ℝ} (hG : Runs G γ) {rows : List Row}
    (hr : ∀ r ∈ rows, r.Legal) :
    ∃ B : EReal, Tendsto (fun t => (logLik rows (G t) : EReal)) atTop (𝓝 B) ∧ IsEnd rows B := by
  by_cases h : ∃ r ∈ rows, ∀ p, ¬r.told.Can p
  · refine ⟨⊥, EReal.tendsto_coe_nhds_bot_iff.mpr (ruled_out hG hr h), fun _ => rfl, fun h' => ?_⟩
    obtain ⟨r, hr, ho⟩ := h
    obtain ⟨p, hp⟩ := h' r hr
    exact absurd hp (ho p)
  have h' : ∀ r ∈ rows, ∃ p, r.told.Can p := by push Not at h; exact h
  rcases lt_trichotomy (powerSum rows) 0 with s | s | s
  · exact ⟨⊥, EReal.tendsto_coe_nhds_bot_iff.mpr (power_down hG hr h' s), fun _ => rfl, fun _ =>
      ⟨fun h => absurd h (not_lt.mpr s.le), fun _ => rfl, fun h => absurd h s.ne⟩⟩
  · obtain ⟨c, hc⟩ := power_none hG hr h' s
    exact ⟨(c : EReal), (continuous_coe_real_ereal.tendsto c).comp hc, fun o => absurd o h,
      fun _ => ⟨fun h => absurd h (by simp [s]), fun h => absurd h (by simp [s]),
      fun _ => ⟨EReal.coe_ne_bot c, EReal.coe_ne_top c⟩⟩⟩
  · exact ⟨⊤, EReal.tendsto_coe_nhds_top_iff.mpr (power_up hG hr h' s), fun o => absurd o h,
      fun _ => ⟨fun _ => rfl, fun h => absurd h (not_lt.mpr s.le), fun h => absurd h s.ne'⟩⟩

/-- **Theorem 1** of copulas.rst, whole, for the Frank of two series, over all `θ`. There is a limit
at each end, minus or plus infinity or a number as the rows say; those of the end `θ → -∞` with the
second series turned. There is a best answer exactly if some `θ` is at least as good as both. -/
theorem frank_two_best_iff {rows : List Pair} (h : ∀ r ∈ rows, r.Legal) :
    ∃ B B' : EReal, IsEnd (ahead rows) B ∧ IsEnd (back rows) B' ∧
      Tendsto (fun t => (pairLik rows t : EReal)) atTop (𝓝 B) ∧
      Tendsto (fun t => (pairLik rows t : EReal)) atBot (𝓝 B') ∧
      ((∃ t, ∀ s, pairLik rows s ≤ pairLik rows t) ↔ ∃ t, max B' B ≤ pairLik rows t) := by
  obtain ⟨B, t1, e1⟩ := family_end frank_family.runs (ahead_legal h)
  obtain ⟨B', t2, e2⟩ := family_end frank_family.runs (back_legal h)
  have t1' : Tendsto (fun t => (pairLik rows t : EReal)) atTop (𝓝 B) :=
    t1.congr' (by filter_upwards [eventually_ge_atTop 0] with t ht; rw [lik_ahead h ht])
  have t2' : Tendsto (fun t => (pairLik rows t : EReal)) atBot (𝓝 B') := by
    refine (t2.comp tendsto_neg_atBot_atTop).congr' ?_
    filter_upwards [eventually_le_atBot 0] with t ht
    have := lik_back h (t := -t) (by linarith)
    simp only [Function.comp]
    rw [← this, neg_neg]
  refine ⟨B, B', e1, e2, t1', t2', ?_⟩
  have := two_ends (I := univ) (pairLik_cont h).continuousOn (by simp) (by simp) cover_line t2' t1'
  simpa using this

/-! ### Case (c) -/

/-- A row seen in no series is less likely than its first range alone, if another says something. -/
lemma like_lt_width {G : Gen} (hG : G.Good) {a b : ℝ} {r : List (ℝ × ℝ)}
    (hr : CopulasRows.Legal ((a, b) :: r)) (o : ∃ p ∈ r, p ≠ (0, 1)) :
    G.like ⟨[], (a, b) :: r⟩ < b - a := by
  obtain ⟨h1, h2, h3⟩ := hr.head
  simp only at h1 h2 h3
  have pos : ∀ k ≥ 0, ∀ t > 0, 0 < G.D k t := fun k _ => hG.pos k
  have hl := hr.tail
  have hb : b ∈ Ioc (0 : ℝ) 1 := ⟨h1.trans_lt h2, h3⟩
  have anti : StrictAntiOn (fun t => G.D 0 t - rng G.D G.tau 0 r t) (Ici 0) := by
    refine strictAntiOn_of_deriv_neg (convex_Ici 0) (hG.cont.sub (hG.rng_cont _ hl))
      fun t ht => ?_
    rw [interior_Ici] at ht
    rw [((hG.chain 0 t ht).fun_sub (rng_slope hG.chain hG.falls 0 _ hl t ht)).deriv]
    linarith [rng_lt hG.chain hG.falls pos hl o 1 ht]
  have tb := hG.falls.nonneg hb
  simp only [Gen.like, List.map_nil, List.prod_nil, List.length_nil, List.sum_nil, one_mul, rng,
    zero_add]
  split_ifs with a0
  · -- a range from 0: far out the difference falls to 0 or more
    rw [a0, sub_zero, sub_zero]
    have lt := anti (mem_Ici.mpr tb) (mem_Ici.mpr (by linarith : (0 : ℝ) ≤ G.tau b + 1))
      (by linarith)
    have le := rng_le hG.chain hG.falls pos r hl (Nat.zero_le 0) (G.tau b + 1) (by linarith)
    simp only [hG.inv b hb] at lt
    linarith
  · have ha : a ∈ Ioc (0 : ℝ) 1 := ⟨lt_of_le_of_ne h1 (Ne.symm a0), (h2.trans_le h3).le⟩
    have ta := hG.falls.nonneg ha
    have lt := anti (mem_Ici.mpr tb) (mem_Ici.mpr ta) (hG.falls.anti ha hb h2)
    simp only [hG.inv a ha, hG.inv b hb] at lt
    linarith

/-- With one series seen, a range that says something makes the likelihood less than 1. -/
lemma like_lt_one {G : Gen} (hG : G.Good) {u : ℝ} (hu : u ∈ Ioo (0 : ℝ) 1) {r : List (ℝ × ℝ)}
    (hr : CopulasRows.Legal r) (o : ∃ p ∈ r, p ≠ (0, 1)) : G.like ⟨[u], r⟩ < 1 := by
  have pos : ∀ k ≥ 0, ∀ t > 0, 0 < G.D k t := fun k _ => hG.pos k
  have lt := rng_lt hG.chain hG.falls pos hr o 1 (hG.falls.pos hu)
  have := mul_lt_mul_of_pos_left lt (hG.gpos u hu)
  rw [CopulasGiven.whole hG hu] at this
  simpa [Gen.like] using this

/-- What says something says something turned. -/
lemma turn_says {a b : ℝ} (h : (a, b) ≠ ((0, 1) : ℝ × ℝ)) : (1 - b, 1 - a) ≠ ((0, 1) : ℝ × ℝ) := by
  intro e
  obtain ⟨e1, e2⟩ := Prod.mk.inj e
  exact h (Prod.ext (by simp only; linarith) (by simp only; linarith))

/-- Rows of the kinds of `Below` stay below their limit at every `θ`, of either sign. -/
lemma pair_below {s q : Side} (hs : s.Legal) (hq : q.Legal) {B : ℝ} (h : Below (told s q) B)
    (t : ℝ) : like t s q < B := by
  -- it is enough for `θ ≥ 0`, of the row and of the row turned
  have good : ∀ t ≥ 0, (frankAll t).Good := fun t ht => frank_family.good t ht
  rcases le_total 0 t with ht | ht
  · rw [like_right ht hs hq]; exact below_limit (good t ht) (told_legal hs hq) h
  have ht' : 0 ≤ -t := by linarith
  have e := like_turned ht' hs hq
  rw [neg_neg] at e
  rw [e, like_right ht' hs (turn_legal hq)]
  have g := good (-t) ht'
  set G := frankAll (-t)
  have l := told_legal hs (turn_legal hq)
  -- two that say something, of a row of two ranges
  have both : ∀ {x y : ℝ × ℝ}, (∃ p q rest, [x, y].Perm (p :: q :: rest) ∧ p ≠ (0, 1) ∧ q ≠ (0, 1)) →
      x ≠ (0, 1) ∧ y ≠ (0, 1) := by
    intro x y h
    have h1 := other_says h x
    have h2 := other_says h y
    simp only [List.erase_cons_head, List.mem_singleton, exists_eq_left] at h1
    refine ⟨?_, h1⟩
    by_cases exy : x = y
    · rw [exy]; exact h1
    · obtain ⟨z, hz, hz'⟩ := h2
      have : [x, y].erase y = [x] := by
        rw [List.erase_cons_tail (by simpa using exy)]; simp
      rw [this, List.mem_singleton] at hz
      rwa [hz] at hz'
  cases s with
  | seen u => cases q with
    | seen v => simp only [told] at h; cases h
    | range a b =>
      simp only [told] at h
      cases h with
      | one _ _ _ h2 =>
        obtain ⟨p, hp, hne⟩ := h2
        rw [List.mem_singleton] at hp; subst hp
        exact like_lt_one g hs l.2 ⟨_, List.mem_singleton.mpr rfl, turn_says hne⟩
  | range a b => cases q with
    | seen v =>
      simp only [told] at h
      cases h with
      | one _ _ _ h2 =>
        obtain ⟨p, hp, hne⟩ := h2
        rw [List.mem_singleton] at hp; subst hp
        exact like_lt_one g (turn_legal hq) l.2 ⟨_, List.mem_singleton.mpr rfl, hne⟩
    | range c d =>
      simp only [told, turn] at h l ⊢
      -- below the length of each of the two
      have w : (a, b) ≠ (0, 1) → (c, d) ≠ (0, 1) →
          G.like ⟨[], [(a, b), (1 - d, 1 - c)]⟩ < b - a ∧
          G.like ⟨[], [(a, b), (1 - d, 1 - c)]⟩ < d - c := by
        intro h1 h2
        refine ⟨like_lt_width g l.2 ⟨_, List.mem_singleton.mpr rfl, turn_says h2⟩, ?_⟩
        have sw : G.like ⟨[], [(a, b), (1 - d, 1 - c)]⟩ = G.like ⟨[], [(1 - d, 1 - c), (a, b)]⟩ := by
          simp only [Gen.like]; rw [rng_perm (List.Perm.swap _ _ _)]
        rw [sw]
        have := like_lt_width g (a := 1 - d) (b := 1 - c) (r := [(a, b)])
          (fun p hp => l.2 p (by simp at hp ⊢; tauto)) ⟨_, List.mem_singleton.mpr rfl, h1⟩
        linarith
      cases h with
      | low _ h1 h2 =>
        obtain ⟨n1, n2⟩ := both h2
        obtain ⟨w1, w2⟩ := w n1 n2
        have ea : a = 0 := h1 (a, b) (by simp)
        have ec : c = 0 := h1 (c, d) (by simp)
        have : upper 1 [(a, b), (c, d)] = min b (min d 1) := rfl
        rw [this, min_eq_left hq.2.2]
        exact lt_min (by linarith) (by linarith)
      | high _ h1 h2 =>
        obtain ⟨n1, n2⟩ := both h2
        obtain ⟨w1, w2⟩ := w n1 n2
        have eb : b = 1 := h1 (a, b) (by simp)
        have ed : d = 1 := h1 (c, d) (by simp)
        have : lower [(a, b), (c, d)] = max a (max c 0) := rfl
        rw [this, max_eq_left hq.1]
        rcases max_choice a c with e | e <;> rw [e] <;> linarith

lemma turn_turn (s : Side) : turn (turn s) = s := by cases s <;> simp [turn]

/-- **Theorem 1 (c)** of copulas.rst for the Frank of two series: rows of the kinds of `Below`,
towards `u = v`, or towards `u + v = 1` with the second series turned. There is no best answer. -/
theorem frank_two_none {rows : List Pair} (h : ∀ r ∈ rows, r.Legal) (h0 : rows ≠ [])
    (hb : (∀ r ∈ ahead rows, ∃ B, Below r.told B) ∨ ∀ r ∈ back rows, ∃ B, Below r.told B) :
    ¬∃ t, ∀ s, pairLik rows s ≤ pairLik rows t := by
  -- the first case, for any rows
  have first : ∀ rows : List Pair, (∀ r ∈ rows, r.Legal) → rows ≠ [] →
      (∀ r ∈ ahead rows, ∃ B, Below r.told B) → ¬∃ t, ∀ s, pairLik rows s ≤ pairLik rows t := by
    intro rows h h0 hb
    have sum : ∃ L, Tendsto (pairLik rows) atTop (𝓝 L) ∧
        ∀ t, pairLik rows t ≤ L ∧ (rows ≠ [] → pairLik rows t < L) := by
      clear h0
      induction rows with
      | nil => exact ⟨0, by
          have : pairLik [] = fun _ => 0 := by funext t; simp [pairLik]
          rw [this]; exact tendsto_const_nhds, fun t => by simp [pairLik]⟩
      | cons r rows ih =>
        obtain ⟨L, l1, l2⟩ := ih (fun q hq => h q (List.mem_cons_of_mem _ hq))
          fun q hq => hb q (List.mem_cons_of_mem _ hq)
        obtain ⟨g1, g2, g3⟩ := h r List.mem_cons_self
        obtain ⟨B, hB⟩ := hb ⟨told r.one r.two, r.n⟩ List.mem_cons_self
        obtain ⟨B0, lim⟩ := below_tends frank_family.runs (told_legal g1 g2) hB
        have lim' : Tendsto (fun t => like t r.one r.two) atTop (𝓝 B) :=
          lim.congr' (by filter_upwards [eventually_ge_atTop 0] with t ht; rw [like_right ht g1 g2])
        have lt : ∀ t, pairLik (r :: rows) t < r.n * Real.log B + L := by
          intro t
          have pos : 0 < like t r.one r.two := by
            rcases le_total 0 t with ht | ht
            · rw [like_right ht g1 g2]
              exact (frank_family.good t ht).like_pos (told_legal g1 g2)
            · have ht' : 0 ≤ -t := by linarith
              have e := like_turned ht' g1 g2
              rw [neg_neg] at e
              rw [e, like_right ht' g1 (turn_legal g2)]
              exact (frank_family.good _ ht').like_pos (told_legal g1 (turn_legal g2))
          have a := Real.log_lt_log pos (pair_below g1 g2 hB t)
          have b := (l2 t).1
          simp only [pairLik, List.map_cons, List.sum_cons] at b ⊢
          nlinarith
        refine ⟨r.n * Real.log B + L, ?_, fun t => ⟨(lt t).le, fun _ => lt t⟩⟩
        have := ((lim'.log B0.ne').const_mul r.n).add l1
        refine this.congr fun t => ?_
        simp [pairLik]
    obtain ⟨L, l1, l2⟩ := sum
    rintro ⟨t, ht⟩
    exact absurd ((l2 t).2 h0) (not_lt.mpr (le_of_tendsto l1 (Eventually.of_forall ht)))
  rcases hb with hb | hb
  · exact first rows h h0 hb
  · -- the rows turned, at `-θ`
    set rows' : List Pair := rows.map fun r => ⟨r.one, turn r.two, r.n⟩ with hr'
    have h' : ∀ r ∈ rows', r.Legal := by
      intro x hx
      obtain ⟨r, hr, rfl⟩ := List.mem_map.mp hx
      exact ⟨(h r hr).1, turn_legal (h r hr).2.1, (h r hr).2.2⟩
    have eq : ∀ t, pairLik rows' t = pairLik rows (-t) := by
      intro t
      simp only [pairLik, hr', List.map_map]
      congr 1
      refine List.map_congr_left fun r hr => ?_
      simp only [Function.comp]
      rcases le_total 0 t with ht | ht
      · rw [like_turned ht (h r hr).1 (h r hr).2.1]
      · have := like_turned (t := -t) (by linarith) (h r hr).1 (turn_legal (h r hr).2.1)
        rw [neg_neg, turn_turn] at this
        rw [this]
    have := first rows' h' (by simpa [hr'] using h0) (by
      intro x hx
      obtain ⟨y, hy, rfl⟩ := List.mem_map.mp hx
      obtain ⟨r, hr, rfl⟩ := List.mem_map.mp hy
      exact hb ⟨told r.one (turn r.two), r.n⟩ (List.mem_map.mpr ⟨r, hr, rfl⟩))
    rintro ⟨t, ht⟩
    refine this ⟨-t, fun s => ?_⟩
    rw [eq, eq, neg_neg]; exact ht (-s)

/-- **Corollary** of Theorem 1 of copulas.rst for the Frank of two series: every row is seen in both.
There is a best answer exactly if some row has `u ≠ v` and some row, the same or another, has
`u + v ≠ 1`. -/
theorem frank_two_best_iff_seen {I : List (ℝ × ℝ × ℝ)} (hI : ∀ q ∈ I, q.1 ∈ Ioo (0 : ℝ) 1 ∧
    q.2.1 ∈ Ioo (0 : ℝ) 1 ∧ 0 < q.2.2) (h0 : I ≠ []) :
    (∃ t, ∀ s, pairLik (I.map fun q => ⟨.seen q.1, .seen q.2.1, q.2.2⟩) s
        ≤ pairLik (I.map fun q => ⟨.seen q.1, .seen q.2.1, q.2.2⟩) t) ↔
      (∃ q ∈ I, q.1 ≠ q.2.1) ∧ ∃ q ∈ I, q.1 + q.2.1 ≠ 1 := by
  set rows : List Pair := I.map fun q => ⟨.seen q.1, .seen q.2.1, q.2.2⟩ with hrows
  have legal : ∀ r ∈ rows, r.Legal := by
    intro x hx
    obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hx
    exact ⟨(hI q hq).1, (hI q hq).2.1, (hI q hq).2.2⟩
  -- any rows seen in two series: the limit is infinity or minus infinity
  have dich : ∀ (R : List Row) (f : ℝ × ℝ × ℝ → ℝ × ℝ), (R = I.map fun q =>
      ⟨⟨[(f q).1, (f q).2], []⟩, q.2.2⟩) → ∀ B, IsEnd R B →
        ((∃ q ∈ I, (f q).1 ≠ (f q).2) → B = ⊥) ∧ ((¬∃ q ∈ I, (f q).1 ≠ (f q).2) → B = ⊤) := by
    rintro R f rfl B e
    have can : ∀ x y : ℝ, (∃ p, (⟨[x, y], []⟩ : Says).Can p) ↔ x = y := by
      intro x y
      constructor
      · rintro ⟨p, h1, -⟩
        exact (h1 x (by simp)).trans (h1 y (by simp)).symm
      · rintro rfl; exact ⟨x, by simp, fun _ h => by simp at h⟩
    constructor
    · rintro ⟨q, hq, hne⟩
      refine e.1 ⟨_, List.mem_map.mpr ⟨q, hq, rfl⟩, ?_⟩
      exact not_exists.mp fun h => hne ((can _ _).mp h)
    · intro hn
      push Not at hn
      refine (e.2 fun r hr => ?_).1 ?_
      · obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hr
        exact (can _ _).mpr (hn q hq)
      · refine List.sum_pos _ (fun x hx => ?_) (by simpa using h0)
        simp only [List.map_map, List.mem_map] at hx
        obtain ⟨q, hq, rfl⟩ := hx
        have := (hI q hq).2.2
        simp only [Function.comp, Says.power]
        norm_num
        exact this
  obtain ⟨B, B', e, e', -, -, iff⟩ := frank_two_best_iff legal
  rw [iff]
  have d1 := dich (ahead rows) (fun q => (q.1, q.2.1))
    (by simp only [ahead, hrows, List.map_map]; rfl) B e
  have d2 := dich (back rows) (fun q => (q.1, 1 - q.2.1))
    (by simp only [back, hrows, List.map_map]; rfl) B' e'
  simp only at d1 d2
  have k : (∃ q ∈ I, q.1 ≠ 1 - q.2.1) ↔ ∃ q ∈ I, q.1 + q.2.1 ≠ 1 :=
    exists_congr fun q => and_congr_right fun _ => not_congr
      ⟨fun h => by linarith, fun h => by linarith⟩
  rw [k] at d2
  constructor
  · rintro ⟨t, h⟩
    have fin : (pairLik rows t : EReal) < ⊤ := EReal.coe_lt_top _
    constructor
    · by_contra hn
      rw [d1.2 hn] at h; exact absurd ((le_max_right _ _).trans h) (not_le.mpr fin)
    · by_contra hn
      rw [d2.2 hn] at h; exact absurd ((le_max_left _ _).trans h) (not_le.mpr fin)
  · rintro ⟨h1, h2⟩
    exact ⟨0, by rw [d1.1 h1, d2.1 h2, max_self]; exact bot_le⟩

end Surpyval.CopulasFrankTwo

#print axioms Surpyval.CopulasFrankTwo.like_pos_side
#print axioms Surpyval.CopulasFrankTwo.like_turned
#print axioms Surpyval.CopulasFrankTwo.frank_two_best_iff
#print axioms Surpyval.CopulasFrankTwo.frank_two_none
#print axioms Surpyval.CopulasFrankTwo.frank_two_best_iff_seen
