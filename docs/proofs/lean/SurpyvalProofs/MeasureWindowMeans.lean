import SurpyvalProofs.MeasureWindowCrossing

/-!
# The means of a law given a window, and two laws whose chances cross once

For Theorem 37 of `docs/proofs/other_measures.rst` (section "Units seen through windows", `how="MOM"`). A window `(a, b]` has `0 ≤ a < b`, with `b = ⊤` for one without an end
(`window`), and `meanPower h k a b` is `E[X ^ k | a < X ≤ b]` for the density `h`: the integral of `x ^ k h` over the window over that of `h`.

* `meanPower_eq`: this is the integral over the ages `u > 0` of `k u ^ (k - 1)` times the chance to be alive at `u` given the window, for a law that fits (`Fits`: the density is
  the slope of `F`, and the integrals exist).
* `meanPower_lt`: of two laws with `F` and `G` as chances to have failed, `G` has the lower means of the powers in every window if the slopes of `G` against `F` fall throughout.
* `sum_square_lt`: let the slopes rise up to some age and fall after it, and let the windows be finitely many, with weights above 0, of any two of which one starts no later and
  ends no later than the other. If the weighted sums of the means are the same under both laws, then that of the mean squares is lower under `G`.

The step about the order of the windows is in `MeasureWindowCrossing.lean`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.MeasureWindowMeans

open MeasureWindowCrossing (Turns above Ordered)

set_option linter.unusedSectionVars false
set_option autoImplicit false

/-! ## The law given its window -/

/-- The window `(a, b]`, with `b = ⊤` for one without an end. -/
def window (a : ℝ) (b : WithTop ℝ) : Set ℝ := {x | a < x ∧ (x : WithTop ℝ) ≤ b}

/-- `E[X ^ k | a < X ≤ b]` for the density `h`: the integral of `x ^ k h` over the window, over the chance of the window. -/
noncomputable def meanPower (h : ℝ → ℝ) (k : ℕ) (a : ℝ) (b : WithTop ℝ) : ℝ := (∫ x in window a b, x ^ k * h x) / ∫ x in window a b, h x

lemma window_top (a : ℝ) : window a ⊤ = Ioi a := by ext x; simp [window]
lemma window_coe (a b : ℝ) : window a (b : WithTop ℝ) = Ioc a b := by ext x; simp [window]

lemma window_meas (a : ℝ) (b : WithTop ℝ) : MeasurableSet (window a b) := by
  induction b using WithTop.recTopCoe with
  | top => rw [window_top]; exact measurableSet_Ioi
  | coe b => rw [window_coe]; exact measurableSet_Ioc

/-- The chance to be alive at the age `u` given the window, for a law whose chance to have failed by an age is `F`, up to a number that is added and one that is multiplied. -/
noncomputable def alive (F : WithTop ℝ → ℝ) (a : ℝ) (b : WithTop ℝ) (u : ℝ) : ℝ :=
  if u ≤ a then 1 else if b ≤ u then 0 else (F b - F u) / (F b - F a)

/-- What the formula for the mean needs of a law in a window. -/
structure Fits (F : WithTop ℝ → ℝ) (h : ℝ → ℝ) (k : ℕ) (a : ℝ) (b : WithTop ℝ) : Prop where
  start : 0 ≤ a
  lt : (a : WithTop ℝ) < b
  cont : ContinuousOn (fun x : ℝ => F x) {x : ℝ | a ≤ x ∧ (x : WithTop ℝ) ≤ b}
  deriv : ∀ x : ℝ, a < x → (x : WithTop ℝ) < b → HasDerivAt (fun x : ℝ => F x) (h x) x
  dens : IntegrableOn (fun x => x ^ k * h x) (window a b)
  rest : IntegrableOn (fun x : ℝ => k * x ^ (k - 1) * (F b - F x)) (window a b)
  far : b = ⊤ → Tendsto (fun x : ℝ => x ^ k * (F ⊤ - F x)) atTop (𝓝 0)

section Parts

variable {F : WithTop ℝ → ℝ} {h : ℝ → ℝ} {k : ℕ} {a : ℝ} {b : WithTop ℝ}

/-- Integration by parts over a window. -/
lemma Fits.parts (H : Fits F h k a b) : ∫ x in window a b, x ^ k * h x = a ^ k * (F b - F a) + ∫ x in window a b, k * x ^ (k - 1) * (F b - F x) := by
  obtain ⟨h0, hl, hc, hd, i1, i2, hf⟩ := H
  have der : ∀ x : ℝ, a < x → (x : WithTop ℝ) < b → HasDerivAt (fun x : ℝ => -(x ^ k * (F b - F x))) (x ^ k * h x - k * x ^ (k - 1) * (F b - F x)) x := fun x h1 h2 => by
    have := ((hasDerivAt_pow k x).mul ((hd x h1 h2).const_sub (F b))).neg
    refine this.congr_deriv ?_
    ring
  have key : ∫ x in window a b, (x ^ k * h x - k * x ^ (k - 1) * (F b - F x)) = a ^ k * (F b - F a) := by
    induction b using WithTop.recTopCoe with
    | top =>
      rw [window_top] at *
      have c0 : ContinuousOn (fun x : ℝ => F x) (Ici a) := hc.mono fun x hx => ⟨hx, le_top⟩
      rw [integral_Ioi_of_hasDerivAt_of_tendsto (f := fun x : ℝ => -(x ^ k * (F ⊤ - F x))) (m := 0) ?_ (fun x hx => der x hx (WithTop.coe_lt_top x)) (i1.sub i2)
        (by simpa using (hf rfl).neg)]
      · ring
      · exact ((continuous_pow k).continuousOn.mul (continuousOn_const.sub c0)).neg a self_mem_Ici
    | coe b =>
      have hl := WithTop.coe_lt_coe.mp hl
      rw [window_coe] at *
      have c0 : ContinuousOn (fun x : ℝ => F x) (Icc a b) := hc.mono fun x hx => ⟨hx.1, WithTop.coe_le_coe.mpr hx.2⟩
      rw [← intervalIntegral.integral_of_le hl.le, intervalIntegral.integral_eq_sub_of_hasDerivAt_of_le hl.le (f := fun x : ℝ => -(x ^ k * (F b - F x)))
        (((continuous_pow k).continuousOn.mul (continuousOn_const.sub c0)).neg) (fun x hx => der x hx.1 (WithTop.coe_lt_coe.mpr hx.2))
        ((intervalIntegrable_iff_integrableOn_Ioc_of_le hl.le).mpr (i1.sub i2))]
      ring
  rw [← key, integral_sub i1 i2]
  ring

/-- The chance to outlive, over the window and before it. -/
lemma alive_split (hk : 1 ≤ k) (h0 : 0 ≤ a) (hi : IntegrableOn (fun x : ℝ => k * x ^ (k - 1) * (F b - F x)) (window a b)) (hl : (a : WithTop ℝ) < b) :
    IntegrableOn (fun u => k * u ^ (k - 1) * alive F a b u) (Ioi 0) ∧
      ∫ u in Ioi 0, k * u ^ (k - 1) * alive F a b u = a ^ k + (∫ x in window a b, k * x ^ (k - 1) * (F b - F x)) / (F b - F a) := by
  have e1 : EqOn (fun u : ℝ => k * u ^ (k - 1) * alive F a b u) (fun u => k * u ^ (k - 1)) (Ioc 0 a) := fun u hu => by
    simp only [alive, ite_eq_left hu.2, mul_one]
  have e2 : EqOn (fun u : ℝ => k * u ^ (k - 1) * alive F a b u) (fun u => k * u ^ (k - 1) * (F b - F u) / (F b - F a)) (window a b) := fun u hu => by
    simp only [alive, ite_eq_right (not_le.mpr hu.1)]
    split_ifs with hb
    · rw [le_antisymm hb hu.2]; simp
    · ring
  have e3 : EqOn (fun u : ℝ => k * u ^ (k - 1) * alive F a b u) (fun _ => 0) {u : ℝ | b < u} := fun u hu => by
    have hu : b < u := hu
    have : ¬u ≤ a := not_le.mpr (WithTop.coe_lt_coe.mp (hl.trans hu))
    simp only [alive, ite_eq_right this, ite_eq_left hu.le, mul_zero]
  have m3 : MeasurableSet {u : ℝ | b < u} := by
    have : {u : ℝ | b < u} = (Iic a ∪ window a b)ᶜ := by
      ext u
      simp only [mem_ofPred_eq, mem_compl_iff, mem_union, mem_Iic, window, not_or, not_and, not_le]
      exact ⟨fun h => ⟨WithTop.coe_lt_coe.mp (hl.trans h), fun _ => h⟩, fun h => h.2 h.1⟩
    rw [this]; exact (measurableSet_Iic.union (window_meas a b)).compl
  have split : Ioi (0 : ℝ) = Ioc 0 a ∪ (window a b ∪ {u : ℝ | b < u}) := by
    ext u
    simp only [mem_Ioi, mem_union, mem_Ioc, window, mem_ofPred_eq]
    constructor
    · intro hu
      rcases le_or_gt u a with h | h
      · exact Or.inl ⟨hu, h⟩
      · rcases le_or_gt (u : WithTop ℝ) b with h' | h'
        · exact Or.inr (Or.inl ⟨h, h'⟩)
        · exact Or.inr (Or.inr h')
    · rintro (h | h | h)
      · exact h.1
      · exact h0.trans_lt h.1
      · exact h0.trans_lt (WithTop.coe_lt_coe.mp (hl.trans h))
  have i1 : IntegrableOn (fun u : ℝ => k * u ^ (k - 1) * alive F a b u) (Ioc 0 a) :=
    (((continuous_const.mul (continuous_pow (k - 1))).integrableOn_Icc (a := (0 : ℝ)) (b := a)).mono_set Ioc_subset_Icc_self).congr_fun e1.symm measurableSet_Ioc
  have i2 : IntegrableOn (fun u : ℝ => k * u ^ (k - 1) * alive F a b u) (window a b) :=
    IntegrableOn.congr_fun (f := fun u : ℝ => k * u ^ (k - 1) * (F b - F u) / (F b - F a)) (Integrable.div_const hi _) e2.symm (window_meas a b)
  have i3 : IntegrableOn (fun u : ℝ => k * u ^ (k - 1) * alive F a b u) {u : ℝ | b < u} := integrableOn_zero.congr_fun e3.symm m3
  have d1 : Disjoint (window a b) {u : ℝ | b < u} := Set.disjoint_left.mpr fun u h h' => not_lt.mpr h.2 h'
  have d2 : Disjoint (Ioc 0 a) (window a b ∪ {u : ℝ | b < u}) := Set.disjoint_left.mpr fun u h h' => by
    rcases h' with h' | h'
    · exact not_lt.mpr h.2 h'.1
    · exact not_lt.mpr h.2 (WithTop.coe_lt_coe.mp (hl.trans h'))
  refine ⟨by rw [split]; exact i1.union (i2.union i3), ?_⟩
  rw [split, setIntegral_union d2 ((window_meas a b).union m3) i1 (i2.union i3), setIntegral_union d1 m3 i2 i3, setIntegral_congr_fun measurableSet_Ioc e1,
    setIntegral_congr_fun (window_meas a b) e2, setIntegral_congr_fun m3 e3, integral_zero, add_zero, integral_div, ← intervalIntegral.integral_of_le h0,
    intervalIntegral.integral_const_mul, integral_pow]
  have : ((k - 1 : ℕ) : ℝ) + 1 = k := by rw [Nat.cast_sub hk]; simp
  have hk' : (k : ℝ) ≠ 0 := by positivity
  rw [Nat.sub_add_cancel hk, zero_pow (by omega), this]
  field_simp
  ring

/-- **The mean of a power by the chance to be alive**: `E[X ^ k] = ∫ k u ^ (k - 1) P(X > u) du` over the ages above 0, given the window. -/
theorem meanPower_eq (hk : 1 ≤ k) (H : Fits F h k a b) (H0 : Fits F h 0 a b) (hF : F a < F b) :
    meanPower h k a b = ∫ u in Ioi 0, k * u ^ (k - 1) * alive F a b u ∧ IntegrableOn (fun u => k * u ^ (k - 1) * alive F a b u) (Ioi 0) := by
  obtain ⟨i, e⟩ := alive_split hk H.start H.rest H.lt
  refine ⟨?_, i⟩
  have t := H0.parts
  simp only [pow_zero, one_mul, Nat.cast_zero, zero_mul, integral_zero, add_zero] at t
  have := (sub_pos.mpr hF).ne'
  rw [meanPower, H.parts, t, e]
  field_simp

end Parts

/-! ## Two laws -/

/-- The points from age 0 to infinity. -/
abbrev Point := Ici (0 : WithTop ℝ)

/-- An age as a point (0 for a number below 0). -/
noncomputable def pt (u : ℝ) : Point := ⟨((max u 0 : ℝ) : WithTop ℝ), WithTop.coe_le_coe.mpr (le_max_right u 0)⟩

lemma pt_coe {u : ℝ} (h : 0 ≤ u) : (pt u : WithTop ℝ) = u := by
  change ((max u 0 : ℝ) : WithTop ℝ) = u
  rw [max_eq_left h]

/-- The start and the end of a window as points. -/
def endPt {a : ℝ} {b : WithTop ℝ} (h0 : 0 ≤ a) (h : (a : WithTop ℝ) < b) : Point := ⟨b, (WithTop.coe_le_coe.mpr h0).trans h.le⟩

lemma pt_lt {u v : ℝ} (hu : 0 ≤ u) (huv : u < v) : pt u < pt v := by
  refine Subtype.coe_lt_coe.mp ?_
  rw [pt_coe hu, pt_coe (hu.trans huv.le)]; exact WithTop.coe_lt_coe.mpr huv

section Two

variable {F G : WithTop ℝ → ℝ}

/-- Given a window, the chance to be alive at `u` under `G` less that under `F`, by the height of `G` over its chord. -/
lemma alive_sub {a u : ℝ} {b : WithTop ℝ} (h0 : 0 ≤ a) (h : (a : WithTop ℝ) < b) (hF : F a < F b) (hG : G a < G b) (hu : 0 < u) :
    alive G a b u - alive F a b u = -(above (fun t : Point => F t) (fun t : Point => G t) (pt a) (endPt h0 h) (pt u) / (G b - G a)) := by
  have p1 := (sub_pos.mpr hF).ne'
  have p2 := (sub_pos.mpr hG).ne'
  have ea := pt_coe h0
  have eu := pt_coe hu.le
  by_cases k : a < u ∧ (u : WithTop ℝ) < b
  · have k' : pt a < pt u ∧ pt u < endPt h0 h := ⟨pt_lt h0 k.1, Subtype.coe_lt_coe.mp (by rw [eu]; exact k.2)⟩
    rw [above, ite_eq_left k', MeasureWindowCrossing.slope, alive, alive, ite_eq_right (not_le.mpr k.1), ite_eq_right (not_le.mpr k.2), ite_eq_right (not_le.mpr k.1), ite_eq_right (not_le.mpr k.2)]
    simp only [ea, eu, endPt]
    field_simp
    ring
  · have k' : ¬(pt a < pt u ∧ pt u < endPt h0 h) := fun q => k (by
      have q1 := Subtype.coe_lt_coe.mpr q.1
      have q2 := Subtype.coe_lt_coe.mpr q.2
      rw [ea, eu] at q1; rw [eu] at q2
      exact ⟨WithTop.coe_lt_coe.mp q1, q2⟩)
    rw [above, ite_eq_right k', alive, alive]
    by_cases k1 : u ≤ a
    · rw [ite_eq_left k1, ite_eq_left k1]; simp
    · have k2 : b ≤ u := not_lt.mp fun q => k ⟨not_le.mp k1, q⟩
      rw [ite_eq_right k1, ite_eq_right k1, ite_eq_left k2, ite_eq_left k2]; simp

end Two

/-! ## Integrals of a function that changes its sign once -/

lemma integral_pos_of {f : ℝ → ℝ} (hf : ∀ u, 0 < u → 0 ≤ f u) (hi : IntegrableOn f (Ioi 0)) {c d t : ℝ} (h0 : 0 ≤ c) (hcd : c < d)
    (hne : ∀ u ∈ Ioo c d, u ≠ t → f u ≠ 0) : 0 < ∫ u in Ioi 0, f u := by
  rw [setIntegral_pos_iff_support_of_nonneg_ae ((ae_restrict_iff' measurableSet_Ioi).mpr (Eventually.of_forall hf)) hi]
  have hs : Ioo c d \ {t} ⊆ Function.support f ∩ Ioi 0 := fun u hu => ⟨hne u hu.1 hu.2, h0.trans_lt hu.1.1⟩
  refine lt_of_lt_of_le ?_ (measure_mono hs)
  rw [measure_sdiff_null (measure_singleton t), Real.volume_Ioo]
  exact ENNReal.ofReal_pos.mpr (sub_pos.mpr hcd)

/-- If `g` has the integral 0, is not below 0 before it is not above 0, and is not 0 throughout, then `∫ 2 u g(u) du < 0`. -/
lemma integral_crossing {g : ℝ → ℝ} (i0 : IntegrableOn g (Ioi 0)) (i1 : IntegrableOn (fun u => 2 * u * g u) (Ioi 0)) (h0 : ∫ u in Ioi 0, g u = 0)
    (cross : ∀ u v, 0 < u → u ≤ v → g u < 0 → g v ≤ 0) {c d : ℝ} (hc : 0 ≤ c) (hcd : c < d) (hne : ∀ u ∈ Ioo c d, g u ≠ 0) :
    ∫ u in Ioi 0, 2 * u * g u < 0 := by
  by_cases hS : ∃ u, 0 < u ∧ g u < 0
  · set S := {u | 0 < u ∧ g u < 0} with hSd
    have bd : BddBelow S := ⟨0, fun u hu => hu.1.le⟩
    set t := sInf S
    have before : ∀ u, 0 < u → u < t → 0 ≤ g u := fun u hu hut => not_lt.mp fun k => not_lt.mpr (csInf_le bd ⟨hu, k⟩) hut
    have after : ∀ u, t < u → g u ≤ 0 := fun u hut => by
      obtain ⟨v, hv, hvu⟩ := exists_lt_of_csInf_lt (s := S) hS hut
      exact cross v u hv.1 hvu.le hv.2
    have pos : 0 < ∫ u in Ioi 0, (2 * t * g u - 2 * u * g u) := by
      refine integral_pos_of (t := t) (fun u hu => ?_) ((i0.const_mul (2 * t)).sub i1) hc hcd fun u hu hut => ?_
      · rcases lt_trichotomy u t with k | k | k
        · nlinarith [mul_nonneg (sub_pos.mpr k).le (before u hu k)]
        · rw [k]; simp
        · nlinarith [mul_nonneg (sub_pos.mpr k).le (neg_nonneg.mpr (after u k))]
      · rw [show 2 * t * g u - 2 * u * g u = 2 * (t - u) * g u by ring]
        exact mul_ne_zero (mul_ne_zero two_ne_zero (sub_ne_zero.mpr (Ne.symm hut))) (hne u hu)
    rw [integral_sub (i0.const_mul (2 * t)) i1, integral_const_mul, h0] at pos
    linarith
  · have := integral_pos_of (t := c - 1) (fun u hu => not_lt.mp fun k => hS ⟨u, hu, k⟩) i0 hc hcd fun u hu _ => hne u hu
    exact absurd h0 this.ne'

/-! ## The means of a power under two laws -/

section Compare

variable {F G : WithTop ℝ → ℝ} {f g : ℝ → ℝ}

/-- In one window: if the slopes of `G` against `F` fall throughout, `G` has the lower means of powers. -/
theorem meanPower_lt {a : ℝ} {b : WithTop ℝ} {k : ℕ} (hk : 1 ≤ k) (H : Turns (fun t : Point => F t) (fun t : Point => G t) (pt 0))
    (HF : Fits F f k a b) (HF0 : Fits F f 0 a b) (HG : Fits G g k a b) (HG0 : Fits G g 0 a b) (hF : F a < F b) (hG : G a < G b) :
    meanPower g k a b < meanPower f k a b := by
  obtain ⟨e1, i1⟩ := meanPower_eq hk HF HF0 hF
  obtain ⟨e2, i2⟩ := meanPower_eq hk HG HG0 hG
  have h0 := HF.start
  have hl := HF.lt
  obtain ⟨d, hd, hd'⟩ : ∃ d : ℝ, a < d ∧ (d : WithTop ℝ) < b := by
    obtain ⟨d, h1, h2⟩ := exists_between hl
    lift d to ℝ using (h2.trans_le le_top).ne
    exact ⟨d, WithTop.coe_lt_coe.mp h1, h2⟩
  have hp := sub_pos.mpr hG
  have hp0 : pt 0 ≤ pt a := by
    rcases h0.eq_or_lt with e | l
    · rw [e]
    · exact (pt_lt le_rfl l).le
  have pos : 0 < ∫ u in Ioi 0, (k * u ^ (k - 1) * alive F a b u - k * u ^ (k - 1) * alive G a b u) := by
    refine integral_pos_of (t := a) (fun u hu => ?_) (i1.sub i2) h0 hd fun u hu _ => ?_
    · rw [← mul_sub, ← neg_sub, alive_sub h0 hl hF hG hu, neg_neg]
      exact mul_nonneg (by positivity) (div_nonneg (MeasureWindowCrossing.above_nonneg H hp0) hp.le)
    · have hu0 := h0.trans_lt hu.1
      rw [← mul_sub, ← neg_sub, alive_sub h0 hl hF hG hu0, neg_neg]
      have : 0 < above (fun t : Point => F t) (fun t : Point => G t) (pt a) (endPt h0 hl) (pt u) :=
        MeasureWindowCrossing.above_pos H hp0 (pt_lt h0 hu.1) (Subtype.coe_lt_coe.mp (by rw [pt_coe hu0.le]; exact (WithTop.coe_lt_coe.mpr hu.2).trans hd'))
      have hk' : (0 : ℝ) < k := by exact_mod_cast hk
      positivity
  rw [integral_sub i1 i2] at pos
  rw [e1, e2]; linarith

variable {ι : Type*} [Fintype ι] {a : ι → ℝ} {b : ι → WithTop ℝ} {n : ι → ℝ}

/-- **Windows with an order**: if the slopes of `G` against `F` rise up to some age `M` and fall after it, and the sums of the means are the same, then `G` has the lower sum of
the mean squares. -/
theorem sum_square_lt [Nonempty ι] {M : ℝ} (hM : 0 ≤ M) (H : Turns (fun t : Point => F t) (fun t : Point => G t) (pt M)) (hn : ∀ i, 0 < n i)
    (ho : ∀ i j, (a i ≤ a j ∧ b i ≤ b j) ∨ (a j ≤ a i ∧ b j ≤ b i))
    (HF : ∀ i, ∀ k ≤ 2, Fits F f k (a i) (b i)) (HG : ∀ i, ∀ k ≤ 2, Fits G g k (a i) (b i)) (hF : ∀ i, F (a i) < F (b i)) (hG : ∀ i, G (a i) < G (b i))
    (h1 : ∑ i, n i * meanPower f 1 (a i) (b i) = ∑ i, n i * meanPower g 1 (a i) (b i)) :
    ∑ i, n i * meanPower g 2 (a i) (b i) < ∑ i, n i * meanPower f 2 (a i) (b i) := by
  have h0 : ∀ i, 0 ≤ a i := fun i => (HF i 0 (by norm_num)).start
  have hl : ∀ i, (a i : WithTop ℝ) < b i := fun i => (HF i 0 (by norm_num)).lt
  have eF : ∀ i, ∀ k, 1 ≤ k → k ≤ 2 → _ := fun i k hk hk' => meanPower_eq hk (HF i k hk') (HF i 0 (by norm_num)) (hF i)
  have eG : ∀ i, ∀ k, 1 ≤ k → k ≤ 2 → _ := fun i k hk hk' => meanPower_eq hk (HG i k hk') (HG i 0 (by norm_num)) (hG i)
  set A : ι → Point := fun i => pt (a i)
  set B : ι → Point := fun i => endPt (h0 i) (hl i)
  set w : ι → ℝ := fun i => n i / (G (b i) - G (a i))
  have hw : ∀ i, 0 < w i := fun i => div_pos (hn i) (sub_pos.mpr (hG i))
  have mono : ∀ {x y : ℝ}, 0 ≤ x → x ≤ y → pt x ≤ pt y := fun {x y} hx hxy => by
    rcases hxy.eq_or_lt with e | l
    · rw [e]
    · exact (pt_lt hx l).le
  have ho' : Ordered A B := fun i j => (ho i j).imp (fun q => ⟨mono (h0 i) q.1, q.2⟩) (fun q => ⟨mono (h0 j) q.1, q.2⟩)
  set S : ℝ → ℝ := fun u => ∑ i, w i * above (fun t : Point => F t) (fun t : Point => G t) (A i) (B i) (pt u)
  have inside : ∀ i (u : ℝ), a i < u → (u : WithTop ℝ) < b i → A i < pt u ∧ pt u < B i := fun i u q1 q2 =>
    ⟨pt_lt (h0 i) q1, Subtype.coe_lt_coe.mp (by rw [pt_coe ((h0 i).trans q1.le)]; exact q2)⟩
  have inside' : ∀ i (u : ℝ), 0 ≤ u → A i < pt u ∧ pt u < B i → a i < u ∧ (u : WithTop ℝ) < b i := fun i u hu q => by
    have q1 := Subtype.coe_lt_coe.mpr q.1
    have q2 := Subtype.coe_lt_coe.mpr q.2
    rw [pt_coe (h0 i), pt_coe hu] at q1; rw [pt_coe hu] at q2
    exact ⟨WithTop.coe_lt_coe.mp q1, q2⟩
  have room : ∀ {x : ℝ} {y : WithTop ℝ}, (x : WithTop ℝ) < y → ∃ d : ℝ, x < d ∧ (d : WithTop ℝ) < y := fun {x y} hxy => by
    obtain ⟨d, h1, h2⟩ := exists_between hxy
    lift d to ℝ using (h2.trans_le le_top).ne
    exact ⟨d, WithTop.coe_lt_coe.mp h1, h2⟩
  have point : ∀ u, 0 < u → ∑ i, n i * (alive G (a i) (b i) u - alive F (a i) (b i) u) = -S u := fun u hu => by
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [alive_sub (h0 i) (hl i) (hF i) (hG i) hu]; simp only [w, A, B]; ring
  have diff : ∀ k : ℕ, 1 ≤ k → k ≤ 2 → IntegrableOn (fun u => k * u ^ (k - 1) * -S u) (Ioi 0) ∧
      ∑ i, n i * meanPower g k (a i) (b i) - ∑ i, n i * meanPower f k (a i) (b i) = ∫ u in Ioi 0, k * u ^ (k - 1) * -S u := fun k hk hk' => by
    have i1 : ∀ i, IntegrableOn (fun u => n i * (k * u ^ (k - 1) * alive G (a i) (b i) u - k * u ^ (k - 1) * alive F (a i) (b i) u)) (Ioi 0) := fun i =>
      Integrable.const_mul ((eG i k hk hk').2.sub (eF i k hk hk').2) (n i)
    have e : EqOn (fun u => ∑ i, n i * (k * u ^ (k - 1) * alive G (a i) (b i) u - k * u ^ (k - 1) * alive F (a i) (b i) u)) (fun u => k * u ^ (k - 1) * -S u) (Ioi 0) :=
      fun u hu => by
        simp only
        rw [← point u hu, Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by ring
    refine ⟨IntegrableOn.congr_fun (integrable_finsetSum _ fun i _ => i1 i) e measurableSet_Ioi, ?_⟩
    rw [← setIntegral_congr_fun measurableSet_Ioi e, integral_finsetSum _ fun i _ => i1 i, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [integral_const_mul, integral_sub (eG i k hk hk').2 (eF i k hk hk').2, ← (eG i k hk hk').1, ← (eF i k hk hk').1]; ring
  obtain ⟨j1, d1⟩ := diff 1 le_rfl (by norm_num)
  obtain ⟨j2, d2⟩ := diff 2 (by norm_num) le_rfl
  have cross : ∀ u v, 0 < u → u ≤ v → -S u < 0 → -S v ≤ 0 := fun u v hu huv h =>
    neg_nonpos.mpr (MeasureWindowCrossing.sum_above_crosses H ho' hw (mono hu.le huv) (neg_lt_zero.mp h))
  have up : ∀ u, M < u → 0 ≤ S M → ∀ i, a i < u → (u : WithTop ℝ) < b i → -S u ≠ 0 := fun u hu hS i q1 q2 =>
    neg_ne_zero.mpr ((MeasureWindowCrossing.sum_above_after H ho' hw le_rfl (pt_lt hM hu) hS).2 ⟨i, inside i u q1 q2⟩).ne'
  have down : ∀ u, 0 ≤ u → u < M → S M ≤ 0 → ∀ i, a i < u → (u : WithTop ℝ) < b i → -S u ≠ 0 := fun u h hu hS i q1 q2 =>
    neg_ne_zero.mpr ((MeasureWindowCrossing.sum_above_before H ho' hw le_rfl (pt_lt h hu) hS).2 ⟨i, inside i u q1 q2⟩).ne
  obtain ⟨c, d, hc, hcd, hne⟩ : ∃ c d : ℝ, 0 ≤ c ∧ c < d ∧ ∀ u ∈ Ioo c d, -S u ≠ 0 := by
    by_cases hS : S M = 0
    · obtain ⟨i⟩ := ‹Nonempty ι›
      obtain ⟨d, k1, k2⟩ := room (hl i)
      rcases le_or_gt M (a i) with k | k
      · exact ⟨a i, d, h0 i, k1, fun u hu => up u (k.trans_lt hu.1) hS.ge i hu.1 ((WithTop.coe_lt_coe.mpr hu.2).trans k2)⟩
      · exact ⟨a i, min d M, h0 i, lt_min k1 k, fun u hu => down u ((h0 i).trans hu.1.le) (hu.2.trans_le (min_le_right _ _)) hS.le i hu.1
          ((WithTop.coe_lt_coe.mpr (hu.2.trans_le (min_le_left _ _))).trans k2)⟩
    · obtain ⟨i, -, hi⟩ := Finset.exists_ne_zero_of_sum_ne_zero hS
      have hi := inside' i M hM (by by_contra k; exact hi (by rw [MeasureWindowCrossing.above_outside k, mul_zero]))
      rcases lt_or_gt_of_ne hS with k | k
      · exact ⟨a i, M, h0 i, hi.1, fun u hu => down u ((h0 i).trans hu.1.le) hu.2 k.le i hu.1 ((WithTop.coe_lt_coe.mpr hu.2).trans hi.2)⟩
      · obtain ⟨d, k1, k2⟩ := room hi.2
        exact ⟨M, d, hM, k1, fun u hu => up u hu.1 k.le i (hi.1.trans hu.1) ((WithTop.coe_lt_coe.mpr hu.2).trans k2)⟩
  simp only [Nat.cast_one, Nat.sub_self, pow_zero, mul_one, one_mul] at j1 d1
  simp only [Nat.cast_ofNat, Nat.add_one_sub_one, pow_one] at j2 d2
  have := integral_crossing j1 j2 (by rw [← d1, h1, sub_self]) cross hc hcd hne
  rw [← d2] at this
  linarith

end Compare

end Surpyval.MeasureWindowMeans

#print axioms Surpyval.MeasureWindowMeans.meanPower_eq
#print axioms Surpyval.MeasureWindowMeans.meanPower_lt
#print axioms Surpyval.MeasureWindowMeans.sum_square_lt
