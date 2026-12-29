import SurpyvalProofs.CopulasStudent
import SurpyvalProofs.CopulasAMH

/-!
# When the Student-t copula of two series has no best answer

`docs/proofs/copulas.rst`, Theorem 9 (a), for any rows with any windows: the weight of the tied rows
is above that of the rows that `u = v` rules out and of those whose ranges share one point only.
-/

open Set Filter Topology MeasureTheory

namespace Surpyval.CopulasStudent

open CopulasGauss (Score Out Shares power inside inside_nonneg inside_le measurable_inside near_one far)
open CopulasAMH (Side)

variable {nu : ℝ}

/-! ## Every kind of row from below -/

lemma real_between {c d : EReal} (h : c < d) : ∃ p q : ℝ, p < q ∧ c ≤ p ∧ (q : EReal) ≤ d := by
  obtain ⟨p, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.mp h
  obtain ⟨q, h3, h4⟩ := EReal.lt_iff_exists_real_btwn.mp h2
  exact ⟨p, q, EReal.coe_lt_coe_iff.mp h3, h1.le, h4.le⟩

lemma abs_box {p q x M : ℝ} (hM : |p| + |q| ≤ M) (hx : x ∈ Icc p q) : |x| ≤ M := by
  rw [abs_le]
  have := neg_abs_le p
  have := le_abs_self q
  have := abs_nonneg p
  have := abs_nonneg q
  constructor <;> linarith [hx.1, hx.2]

/-- A box inside both ranges, on which the density given the first score is at least `m`. -/
lemma box_low (h : 0 < nu) {r : ℝ} (hr : r ∈ Ioo (-1 : ℝ) 1) {a b c d : EReal} {p q p' q' m M : ℝ}
    (hpq : p ≤ q) (hpq' : p' ≤ q') (hm : 0 ≤ m) (h1 : a ≤ p) (h2 : (q : EReal) ≤ b) (h3 : c ≤ p')
    (h4 : (q' : EReal) ≤ d) (hM : ∀ x ∈ Ioo p q, |x| ≤ M)
    (hb : ∀ x ∈ Ioo p q, ∀ y ∈ Ioo p' q', m ≤ next nu r x y) :
    dens nu M * (m * (q' - p')) * (q - p) ≤ like nu r (.range a b) (.range c d) := by
  have i := both_integrable h hr a b c d
  have : ∫ x, inside a b x * dens nu x * chance nu r x c d
      = ∫ x, inside a b x * (dens nu x * chance nu r x c d) := by
    congr 1; funext x; ring
  rw [like, this]
  refine stretch_low (fun x => mul_nonneg (dens_pos h x).le (chance_nonneg h hr x c d))
    (i.congr (Eventually.of_forall fun x => by ring)) hpq h1 h2 fun x hx => ?_
  have c1 : m * (q' - p') ≤ chance nu r x c d :=
    stretch_low (fun y => (next_pos h hr x y).le) (part_integrable h hr x c d) hpq' h3 h4
      (hb x hx)
  have M0 : 0 ≤ M := (abs_nonneg x).trans (hM x hx)
  have d1 : dens nu M ≤ dens nu x := by
    refine dens_anti h ?_
    rw [← sq_abs x]; exact pow_le_pow_left₀ (abs_nonneg _) (hM x hx) 2
  exact mul_le_mul d1 c1 (mul_nonneg hm (by linarith)) (dens_pos h x).le

/-- Any row at all: at least a number times `√(1 - r²)^(nu + 1)`. -/
lemma any_low (h : 0 < nu) {s t : Score} (hs : s.Legal) (ht : t.Legal) :
    ∃ g > 0, ∀ r ∈ Ioo (1 / 2 : ℝ) 1, g * e r ^ (nu + 1) ≤ like nu r s t := by
  have hr' : ∀ r ∈ Ioo (1 / 2 : ℝ) 1, r ∈ Ioo (-1 : ℝ) 1 := fun r hr => ⟨by linarith [hr.1], hr.2⟩
  have single : ∀ (x : ℝ) (c d : EReal), c < d → ∃ g > 0, ∀ r ∈ Ioo (1 / 2 : ℝ) 1,
      g * e r ^ (nu + 1) ≤ chance nu r x c d := by
    intro x c d hcd
    obtain ⟨p, q, hpq, h1, h2⟩ := real_between hcd
    obtain ⟨g, hg, low⟩ := next_low h (M := |x| + (|p| + |q|) + 1) (by positivity)
    refine ⟨g * (q - p), mul_pos hg (by linarith), fun r hr => ?_⟩
    have : _ ≤ chance nu r x c d := stretch_low (fun y => (next_pos h (hr' r hr) x y).le)
      (part_integrable h (hr' r hr) x c d) hpq.le h1 h2 (m := g * e r ^ (nu + 1)) fun y hy =>
        (low r hr x y (by linarith [abs_nonneg p, abs_nonneg q])
          (abs_box (by linarith [abs_nonneg x]) (Ioo_subset_Icc_self hy))).2
    linarith
  cases s with
  | «at» a => cases t with
    | «at» b =>
      obtain ⟨g, hg, low⟩ := next_low h (M := |a| + |b| + 1) (by positivity)
      refine ⟨g / dens nu b, div_pos hg (dens_pos h b), fun r hr => ?_⟩
      rw [like, div_mul_eq_mul_div]
      exact div_le_div_of_nonneg_right (low r hr a b (by linarith [abs_nonneg b])
        (by linarith [abs_nonneg a])).2 (dens_pos h b).le
    | range c d => exact single a c d ht
  | range a b => cases t with
    | «at» c => exact single c a b hs
    | range c d =>
      obtain ⟨p, q, hpq, h1, h2⟩ := real_between hs
      obtain ⟨p', q', hpq', h3, h4⟩ := real_between ht
      set M := |p| + |q| + (|p'| + |q'|) + 1 with hM
      obtain ⟨g, hg, low⟩ := next_low h (M := M) (by positivity)
      refine ⟨dens nu M * (g * (q' - p')) * (q - p), mul_pos (mul_pos (dens_pos h _)
        (mul_pos hg (by linarith))) (by linarith), fun r hr => ?_⟩
      have e0 := Real.rpow_nonneg (CopulasGauss.spread_pos (hr' r hr)).le (nu + 1)
      have m1 : ∀ x ∈ Ioo p q, |x| ≤ M := fun x hx =>
        abs_box (by rw [hM]; linarith [abs_nonneg p', abs_nonneg q']) (Ioo_subset_Icc_self hx)
      have m2 : ∀ y ∈ Ioo p' q', |y| ≤ M := fun y hy =>
        abs_box (by rw [hM]; linarith [abs_nonneg p, abs_nonneg q]) (Ioo_subset_Icc_self hy)
      have := box_low h (hr' r hr) hpq.le hpq'.le (m := g * e r ^ (nu + 1)) (mul_nonneg hg.le e0)
        h1 h2 h3 h4 m1 fun x hx y hy => (low r hr x y (m1 x hx) (m2 y hy)).2
      linarith

/-- A row that is not ruled out: at least a number times `√(1 - r²)` to minus its power. -/
lemma goes_low (h : 0 < nu) {s t : Score} (hs : s.Legal) (ht : t.Legal) (ho : ¬Out s t) :
    ∃ g > 0, ∀ r ∈ Ioo (1 / 2 : ℝ) 1, g * e r ^ (-power s t) ≤ like nu r s t := by
  have hr' : ∀ r ∈ Ioo (1 / 2 : ℝ) 1, r ∈ Ioo (-1 : ℝ) 1 := fun r hr => ⟨by linarith [hr.1], hr.2⟩
  have e0 : ∀ r ∈ Ioo (1 / 2 : ℝ) 1, 0 < e r := fun r hr => CopulasGauss.spread_pos (hr' r hr)
  have e1 : ∀ r ∈ Ioo (1 / 2 : ℝ) 1, e r ≤ 1 := fun r hr => by
    nlinarith [CopulasGauss.spread_sq (hr' r hr), sq_nonneg r, e0 r hr]
  simp only [Out, not_forall, not_not] at ho
  obtain ⟨w, w1, w2⟩ := ho
  -- a score in a range, at an end or not
  have single : ∀ (x : ℝ) (c d : EReal), c < d → c ≤ x → (x : EReal) ≤ d → ∃ g > 0,
      ∀ r ∈ Ioo (1 / 2 : ℝ) 1, g ≤ chance nu r x c d := by
    intro x c d hcd h1 h2
    rcases h2.lt_or_eq with h2 | h2
    · -- a stretch just above
      obtain ⟨q, q1, q2⟩ := EReal.lt_iff_exists_real_btwn.mp h2
      have q1 : x < q := EReal.coe_lt_coe_iff.mp q1
      set m := min 1 (q - x) with hm
      have m0 : 0 < m := lt_min one_pos (by linarith)
      obtain ⟨g, hg, low⟩ := next_low h (M := |x| + 1) (by positivity)
      refine ⟨g * m, mul_pos hg m0, fun r hr => ?_⟩
      have p0 := e0 r hr
      have me : m * e r ≤ q - x := (mul_le_of_le_one_right m0.le (e1 r hr)).trans (min_le_right _ _)
      have me1 : m * e r ≤ e r := mul_le_of_le_one_left p0.le (min_le_left _ _)
      have := stretch_low (fun y => (next_pos h (hr' r hr) x y).le)
        (part_integrable h (hr' r hr) x c d) (p := x) (q := x + m * e r) (m := g / e r)
        (by nlinarith) h1 ((EReal.coe_le_coe_iff.mpr (by linarith)).trans q2.le) fun y hy => by
          have a1 : |y - x| ≤ e r := by rw [abs_le]; constructor <;> linarith [hy.1, hy.2]
          refine (low r hr x y (by linarith) ?_).1 a1
          have := abs_sub_abs_le_abs_sub y x
          linarith [e1 r hr]
      have k : g / e r * (x + m * e r - x) = g * m := by field_simp; ring
      rwa [k] at this
    · -- a stretch just below
      have h1' : c < x := by rw [h2]; exact hcd
      obtain ⟨q, q1, q2⟩ := EReal.lt_iff_exists_real_btwn.mp h1'
      have q2 : q < x := EReal.coe_lt_coe_iff.mp q2
      set m := min 1 (x - q) with hm
      have m0 : 0 < m := lt_min one_pos (by linarith)
      obtain ⟨g, hg, low⟩ := next_low h (M := |x| + 1) (by positivity)
      refine ⟨g * m, mul_pos hg m0, fun r hr => ?_⟩
      have p0 := e0 r hr
      have me : m * e r ≤ x - q := (mul_le_of_le_one_right m0.le (e1 r hr)).trans (min_le_right _ _)
      have me1 : m * e r ≤ e r := mul_le_of_le_one_left p0.le (min_le_left _ _)
      have := stretch_low (fun y => (next_pos h (hr' r hr) x y).le)
        (part_integrable h (hr' r hr) x c d) (p := x - m * e r) (q := x) (m := g / e r)
        (by nlinarith) (q1.le.trans (EReal.coe_le_coe_iff.mpr (by linarith))) h2.le fun y hy => by
          have a1 : |y - x| ≤ e r := by rw [abs_le]; constructor <;> linarith [hy.1, hy.2]
          refine (low r hr x y (by linarith) ?_).1 a1
          have := abs_sub_abs_le_abs_sub y x
          linarith [e1 r hr]
      have k : g / e r * (x - (x - m * e r)) = g * m := by field_simp; ring
      rwa [k] at this
  cases s with
  | «at» a => cases t with
    | «at» b =>
      have eab : b = a := EReal.coe_eq_coe_iff.mp (w2.trans w1.symm)
      subst eab
      obtain ⟨g, hg, low⟩ := next_low h (M := |b| + 1) (by positivity)
      refine ⟨g / dens nu b, div_pos hg (dens_pos h b), fun r hr => ?_⟩
      have := (low r hr b b (by linarith) (by linarith)).1 (by simpa using (e0 r hr).le)
      rw [like, power, Real.rpow_neg_one, div_mul_eq_mul_div, ← div_eq_mul_inv]
      exact div_le_div_of_nonneg_right this (dens_pos h b).le
    | range c d =>
      rw [← w1] at w2
      obtain ⟨g, hg, low⟩ := single a c d ht w2.1 w2.2
      exact ⟨g, hg, fun r hr => by simpa [power, like] using low r hr⟩
  | range a b => cases t with
    | «at» c =>
      rw [← w2] at w1
      obtain ⟨g, hg, low⟩ := single c a b hs w1.1 w1.2
      exact ⟨g, hg, fun r hr => by simpa [power, like] using low r hr⟩
    | range c d =>
      by_cases hsh : Shares a b c d
      · -- a stretch in both ranges
        obtain ⟨p, q, hpq, h1, h2⟩ := real_between hsh
        set m := min 1 ((q - p) / 2) with hm
        have m0 : 0 < m := lt_min one_pos (by linarith)
        set M := |p| + |q| + 1 with hM
        obtain ⟨g, hg, low⟩ := next_low h (M := M) (by positivity)
        refine ⟨dens nu M * (g * m) * ((q - p) / 2), mul_pos (mul_pos (dens_pos h _)
          (mul_pos hg m0)) (by linarith), fun r hr => ?_⟩
        have p0 := e0 r hr
        have pw : power (.range a b) (.range c d) = 0 := by simp [power, hsh]
        rw [pw, neg_zero, Real.rpow_zero, mul_one, like]
        have i := both_integrable h (hr' r hr) a b c d
        have : ∫ x, inside a b x * dens nu x * chance nu r x c d
            = ∫ x, inside a b x * (dens nu x * chance nu r x c d) := by
          congr 1; funext x; ring
        rw [this]
        have len : (q - p) / 2 = (p + q) / 2 - p := by ring
        rw [len]
        refine stretch_low (fun x => mul_nonneg (dens_pos h x).le (chance_nonneg h (hr' r hr) x c d))
          (i.congr (Eventually.of_forall fun x => by ring)) (by linarith)
          ((le_max_left a c).trans h1)
          ((EReal.coe_le_coe_iff.mpr (show (p + q) / 2 ≤ q by linarith)).trans
            (h2.trans (min_le_left b d))) fun x hx => ?_
        have Mx : |x| ≤ M := abs_box (p := p) (q := q) (by rw [hM]; linarith)
          ⟨hx.1.le, by linarith [hx.2]⟩
        have me1 : m * e r ≤ e r := mul_le_of_le_one_left p0.le (min_le_left _ _)
        have me2 : m * e r ≤ (q - p) / 2 :=
          (mul_le_of_le_one_right m0.le (e1 r hr)).trans (min_le_right _ _)
        have c1 := stretch_low (fun y => (next_pos h (hr' r hr) x y).le)
          (part_integrable h (hr' r hr) x c d) (p := x) (q := x + m * e r) (m := g / e r)
          (by nlinarith) (((le_max_right a c).trans h1).trans (EReal.coe_le_coe_iff.mpr hx.1.le))
          ((EReal.coe_le_coe_iff.mpr (by linarith [hx.2])).trans (h2.trans (min_le_right b d)))
          fun y hy => by
            have a1 : |y - x| ≤ e r := by rw [abs_le]; constructor <;> linarith [hy.1, hy.2]
            exact (low r hr x y Mx (abs_box (p := p) (q := q) (by rw [hM]; linarith)
              ⟨by linarith [hx.1, hy.1], by linarith [hx.2, hy.2]⟩)).1 a1
        have k : g / e r * (x + m * e r - x) = g * m := by field_simp; ring
        rw [k] at c1
        have d1 : dens nu M ≤ dens nu x := by
          refine dens_anti h ?_
          rw [← sq_abs x]; exact pow_le_pow_left₀ (abs_nonneg _) Mx 2
        exact mul_le_mul d1 c1 (mul_pos hg m0).le (dens_pos h x).le
      · -- a corner, `√(1 - r²) / 2` wide each way
        have pw : power (.range a b) (.range c d) = -1 := by simp [power, hsh]
        have hle : min b d ≤ max a c := not_lt.mp hsh
        have p1 : max a c ≤ w := max_le w1.1 w2.1
        have p2 : w ≤ min b d := le_min w1.2 w2.2
        have x1 : max a c = w := le_antisymm p1 (p2.trans hle)
        have x2 : min b d = w := le_antisymm (hle.trans p1) p2
        have hs : a < b := hs
        have ht : c < d := ht
        -- the two boxes, from the room on each side of a score
        have corner : ∀ {a b c d : EReal} (z : ℝ) (up : Bool),
            (if up then (c < z ∧ d = z ∧ a = z ∧ (z : EReal) < b)
              else (a < z ∧ b = z ∧ c = z ∧ (z : EReal) < d)) →
            ∃ g > 0, ∀ r ∈ Ioo (1 / 2 : ℝ) 1, g * e r ≤ like nu r (.range a b) (.range c d) := by
          intro a b c d z up hz
          obtain ⟨p, q, hp, hq, box⟩ : ∃ p q : ℝ, p < z ∧ z < q ∧
              (if up then c ≤ p ∧ (q : EReal) ≤ b else a ≤ p ∧ (q : EReal) ≤ d) := by
            cases up with
            | true =>
              simp only [ite_true] at hz
              obtain ⟨p, p1, p2⟩ := EReal.lt_iff_exists_real_btwn.mp hz.1
              obtain ⟨q, q1, q2⟩ := EReal.lt_iff_exists_real_btwn.mp hz.2.2.2
              exact ⟨p, q, EReal.coe_lt_coe_iff.mp p2, EReal.coe_lt_coe_iff.mp q1,
                by simpa using ⟨p1.le, q2.le⟩⟩
            | false =>
              simp only [Bool.false_eq_true, ite_false] at hz
              obtain ⟨p, p1, p2⟩ := EReal.lt_iff_exists_real_btwn.mp hz.1
              obtain ⟨q, q1, q2⟩ := EReal.lt_iff_exists_real_btwn.mp hz.2.2.2
              exact ⟨p, q, EReal.coe_lt_coe_iff.mp p2, EReal.coe_lt_coe_iff.mp q1,
                by simpa using ⟨p1.le, q2.le⟩⟩
          set m := min 1 (min (z - p) (q - z)) with hm
          have m0 : 0 < m := lt_min one_pos (lt_min (by linarith) (by linarith))
          set M := |z| + 1 with hM
          obtain ⟨g, hg, low⟩ := next_low h (M := M) (by positivity)
          refine ⟨dens nu M * (g * (m / 2)) * (m / 2), by
            have := dens_pos h M; positivity, fun r hr => ?_⟩
          have p0 := e0 r hr
          set t := m * e r / 2 with ht'
          have t0 : 0 < t := by positivity
          have t1 : 2 * t ≤ e r := by
            rw [ht']; linarith [mul_le_of_le_one_left p0.le (min_le_left 1 (min (z - p) (q - z)))]
          have t2 : t ≤ m := by
            rw [ht']; linarith [mul_le_of_le_one_right m0.le (e1 r hr)]
          have t3 : t ≤ z - p := t2.trans ((min_le_right _ _).trans (min_le_left _ _))
          have t4 : t ≤ q - z := t2.trans ((min_le_right _ _).trans (min_le_right _ _))
          have big : ∀ x : ℝ, |x - z| ≤ e r → |x| ≤ M := fun x hx => by
            have := abs_sub_abs_le_abs_sub x z
            rw [hM]; linarith [e1 r hr]
          have val : dens nu M * (g / e r * t) * t = dens nu M * (g * (m / 2)) * (m / 2) * e r := by
            rw [ht']; field_simp
          rw [← val]
          have ge0 : 0 ≤ g / e r := (div_pos hg p0).le
          cases up with
          | true =>
            simp only [ite_true] at hz box
            obtain ⟨-, rfl, rfl, -⟩ := hz
            have := box_low h (hr' r hr) (a := (z : EReal)) (b := b) (c := c) (d := (z : EReal))
              (p := z) (q := z + t) (p' := z - t) (q' := z) (m := g / e r) (M := M) (by linarith)
              (by linarith) ge0 le_rfl ((EReal.coe_le_coe_iff.mpr (by linarith)).trans box.2)
              (box.1.trans (EReal.coe_le_coe_iff.mpr (by linarith))) le_rfl
              (fun x hx => big x (by rw [abs_le]; constructor <;> linarith [hx.1, hx.2]))
              fun x hx y hy => (low r hr x y
                (big x (by rw [abs_le]; constructor <;> linarith [hx.1, hx.2]))
                (big y (by rw [abs_le]; constructor <;> linarith [hy.1, hy.2]))).1
                (by rw [abs_le]; constructor <;> linarith [hx.1, hx.2, hy.1, hy.2])
            simpa using this
          | false =>
            simp only [Bool.false_eq_true, ite_false] at hz box
            obtain ⟨-, rfl, rfl, -⟩ := hz
            have := box_low h (hr' r hr) (a := a) (b := (z : EReal)) (c := (z : EReal)) (d := d)
              (p := z - t) (q := z) (p' := z) (q' := z + t) (m := g / e r) (M := M) (by linarith)
              (by linarith) ge0 (box.1.trans (EReal.coe_le_coe_iff.mpr (by linarith))) le_rfl
              le_rfl ((EReal.coe_le_coe_iff.mpr (by linarith)).trans box.2)
              (fun x hx => big x (by rw [abs_le]; constructor <;> linarith [hx.1, hx.2]))
              fun x hx y hy => (low r hr x y
                (big x (by rw [abs_le]; constructor <;> linarith [hx.1, hx.2]))
                (big y (by rw [abs_le]; constructor <;> linarith [hy.1, hy.2]))).1
                (by rw [abs_le]; constructor <;> linarith [hx.1, hx.2, hy.1, hy.2])
            simpa using this
        rw [pw]
        simp only [neg_neg, Real.rpow_one]
        rcases le_total a c with hac | hac
        · rw [max_eq_right hac] at x1
          have hb : b = w := by
            rcases min_choice b d with h | h
            · rw [← h, x2]
            · rw [h] at x2; exact absurd (x1.trans x2.symm) ht.ne
          have n1 : w ≠ ⊥ := by rw [← hb]; exact (bot_le.trans_lt hs).ne'
          have n2 : w ≠ ⊤ := by rw [← x1]; exact (ht.trans_le le_top).ne
          lift w to ℝ using ⟨n2, n1⟩
          exact corner w false (by simpa using ⟨hb ▸ hs, hb, x1, x1 ▸ ht⟩)
        · rw [max_eq_left hac] at x1
          have hd : d = w := by
            rcases min_choice b d with h | h
            · rw [h] at x2; exact absurd (x1.trans x2.symm) hs.ne
            · rw [← h, x2]
          have n1 : w ≠ ⊥ := by rw [← hd]; exact (bot_le.trans_lt ht).ne'
          have n2 : w ≠ ⊤ := by rw [← x1]; exact (hs.trans_le le_top).ne
          lift w to ℝ using ⟨n2, n1⟩
          exact corner w true (by simpa using ⟨hd ▸ ht, hd, x1, x1 ▸ hs⟩)

end Surpyval.CopulasStudent
