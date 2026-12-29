import SurpyvalProofs.TruncatedTilt
import SurpyvalProofs.TruncatedMembers
import SurpyvalProofs.TruncatedLemmas

/-!
# The members of the Gamma, the Beta and the InverseGaussian

What Theorems 13 and 14 of `docs/proofs/truncated.rst` need of the density `exp ψ`, `ψ = u A - v C + w`. `Slopes`: `A` and `C` rise, `A` ever more slowly and `C` ever faster, one of the two strictly, and `w` is a
line. `Shape` adds that `w` does not rise, and over which stretches `exp ψ` has a finite integral.

* `far_right`, `far_left`: what a row can have of its window where the density falls fast before it, or rises fast after it;
* `steep_somewhere`: where `u + v` is large the density rises fast at the first of any two times, or falls fast at the second;
* `tilt_gain`: what a failure at a known time can gain.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.TruncatedTiltMembers

open TruncatedDefinitions TruncatedTilt TruncatedLemmas

structure Slopes (T : Tilt) where
  A' : ℝ → ℝ
  C' : ℝ → ℝ
  /-- the slope of `w` -/
  w' : ℝ
  derivA : ∀ y, HasDerivAt T.A (A' y) y
  derivC : ∀ y, HasDerivAt T.C (C' y) y
  line : ∀ y, T.w y = w' * y
  posA : ∀ y, 0 < A' y
  posC : ∀ y, 0 < C' y
  fallsA : Antitone A'
  risesC : Monotone C'
  strict : StrictAnti A' ∨ StrictMono C'
  contA' : Continuous A'
  contC' : Continuous C'

structure Shape (T : Tilt) extends Slopes T where
  notRising : w' ≤ 0
  /-- no trouble at infinity with `v > 0` -/
  finiteR : ∀ θ : ℝ × ℝ, 0 ≤ θ.1 → 0 < θ.2 → ∀ l : ℝ, θ ∈ T.Finite l ⊤
  /-- and none at minus infinity with `u > 0` -/
  finiteL : ∀ θ : ℝ × ℝ, 0 < θ.1 → 0 ≤ θ.2 → ∀ r : ℝ, θ ∈ T.Finite ⊥ r
  /-- where `w` falls, none at infinity at all -/
  finiteR' : w' < 0 → ∀ θ : ℝ × ℝ, 0 ≤ θ.1 → 0 ≤ θ.2 → ∀ l : ℝ, θ ∈ T.Finite l ⊤

variable {T : Tilt} {θ : ℝ × ℝ}

/-! ## Integrals over stretches -/

lemma finite_mono {p q p' q' : EReal} (h : θ ∈ T.Finite p q) (h1 : p ≤ p') (h2 : q' ≤ q) : θ ∈ T.Finite p' q' :=
  IntegrableOn.mono_set h fun _ hy => ⟨h1.trans_lt hy.1, hy.2.trans_le h2⟩

lemma finite_real (T : Tilt) (θ : ℝ × ℝ) (p q : ℝ) : θ ∈ T.Finite p q := by
  have : IntegrableOn (fun y => exp (T.psi θ y)) (Icc p q) := (continuous_exp.comp (T.cont_psi θ)).integrableOn_Icc
  exact this.mono_set fun y hy => ⟨(EReal.coe_lt_coe_iff.mp hy.1).le, (EReal.coe_lt_coe_iff.mp hy.2).le⟩

/-- One time makes no difference. -/
lemma but_one {s t : Set ℝ} (x : ℝ) (h : ∀ y, y ≠ x → (y ∈ s ↔ y ∈ t)) : s =ᵐ[volume] t := by
  filter_upwards [compl_mem_ae_iff.mpr (measure_singleton (μ := volume) x)] with y hy
  exact h y hy

lemma coe_ne {q : EReal} {y : ℝ} (h : y ≠ q.toReal) : (y : EReal) ≠ q := fun e => h (by rw [← e, EReal.toReal_coe])

lemma stretch_between (p q : EReal) : (stretch p q : Set ℝ) =ᵐ[volume] TruncatedLemmas.between p q := by
  have h1 : (stretch p q : Set ℝ) =ᵐ[volume] {y : ℝ | p ≤ y ∧ (y : EReal) < q} := but_one p.toReal fun y hy =>
    ⟨fun h => ⟨h.1.le, h.2⟩, fun h => ⟨lt_of_le_of_ne h.1 (coe_ne hy).symm, h.2⟩⟩
  exact h1.trans (but_one q.toReal fun y hy => ⟨fun h => ⟨h.1, h.2.le⟩, fun h => ⟨h.1, lt_of_le_of_ne h.2 (coe_ne hy)⟩⟩)

lemma mass_between (θ : ℝ × ℝ) (p q : EReal) : T.mass θ p q = ∫ y in TruncatedLemmas.between p q, exp (T.psi θ y) := setIntegral_congr_set (stretch_between p q)

lemma finite_between {p q : EReal} (h : θ ∈ T.Finite p q) : IntegrableOn (fun y => exp (T.psi θ y)) (TruncatedLemmas.between p q) :=
  (integrableOn_congr_set_ae (stretch_between p q)).mp h

lemma mass_split {p q r : EReal} (h1 : p ≤ q) (h2 : q ≤ r) (h : θ ∈ T.Finite p r) : T.mass θ p q + T.mass θ q r = T.mass θ p r := by
  have e : (stretch p r : Set ℝ) =ᵐ[volume] stretch p q ∪ stretch q r := but_one q.toReal fun y hy => by
    constructor
    · intro h
      rcases lt_or_gt_of_ne (coe_ne hy) with h' | h'
      · exact .inl ⟨h.1, h'⟩
      · exact .inr ⟨h', h.2⟩
    · rintro (h | h)
      · exact ⟨h.1, h.2.trans_le h2⟩
      · exact ⟨h1.trans_lt h.1, h.2⟩
  have d : Disjoint (stretch p q) (stretch q r) := Set.disjoint_left.mpr fun y h h' => absurd (h.2.trans h'.1) (lt_irrefl _)
  unfold Tilt.mass
  rw [setIntegral_congr_set e, setIntegral_union d (isOpen_stretch q r).measurableSet (finite_mono h le_rfl h2) (finite_mono h h1 le_rfl)]

lemma mass_nonneg (θ : ℝ × ℝ) (p q : EReal) : 0 ≤ T.mass θ p q := setIntegral_nonneg (isOpen_stretch p q).measurableSet fun _ _ => (exp_pos _).le

lemma mass_mono {p q p' q' : EReal} (h1 : p ≤ p') (h2 : q' ≤ q) (h : θ ∈ T.Finite p q) : T.mass θ p' q' ≤ T.mass θ p q :=
  setIntegral_mono_set h (.of_forall fun _ => (exp_pos _).le) (.of_forall fun _ hy => ⟨h1.trans_lt hy.1, hy.2.trans_le h2⟩)

/-! ## The mirror image -/

/-- The mirror image; its two parameters change places. -/
def _root_.Surpyval.TruncatedTilt.Tilt.flip (T : Tilt) : Tilt :=
  ⟨fun y => -T.C (-y), fun y => -T.A (-y), fun y => T.w (-y), (T.contC.comp continuous_neg).neg, (T.contA.comp continuous_neg).neg, T.contw.comp continuous_neg⟩

lemma psi_flip (T : Tilt) (θ : ℝ × ℝ) (y : ℝ) : T.flip.psi θ.swap y = T.psi θ (-y) := by simp only [Tilt.psi, Tilt.flip, Prod.fst_swap, Prod.snd_swap]; ring

lemma stretch_neg (p q : EReal) (y : ℝ) : -y ∈ stretch p q ↔ y ∈ stretch (-q) (-p) := by
  simp only [stretch, mem_ofPred_eq, EReal.coe_neg]
  rw [EReal.lt_neg_comm, EReal.neg_lt_comm]; exact and_comm

lemma mass_flip (T : Tilt) (θ : ℝ × ℝ) (p q : EReal) : T.flip.mass θ.swap (-q) (-p) = T.mass θ p q := by
  unfold Tilt.mass
  rw [← integral_indicator (isOpen_stretch _ _).measurableSet, ← integral_indicator (isOpen_stretch _ _).measurableSet, ← integral_neg_eq_self]
  congr 1; funext y
  have h := stretch_neg (-q) (-p) y
  simp only [neg_neg] at h
  by_cases hy : y ∈ stretch p q
  · rw [indicator_of_mem hy, indicator_of_mem (h.mpr hy), psi_flip, neg_neg]
  · rw [indicator_of_notMem hy, indicator_of_notMem fun k => hy (h.mp k)]

lemma indicator_flip (T : Tilt) (θ : ℝ × ℝ) (p q : EReal) (y : ℝ) :
    (stretch (-q) (-p)).indicator (fun y => exp (T.flip.psi θ.swap y)) (-y) = (stretch p q).indicator (fun y => exp (T.psi θ y)) y := by
  have h := stretch_neg (-q) (-p) y
  simp only [neg_neg] at h
  by_cases hy : y ∈ stretch p q
  · rw [indicator_of_mem hy, indicator_of_mem (h.mpr hy), psi_flip, neg_neg]
  · rw [indicator_of_notMem hy, indicator_of_notMem fun k => hy (h.mp k)]

lemma finite_flip {p q : EReal} : θ.swap ∈ T.flip.Finite (-q) (-p) ↔ θ ∈ T.Finite p q := by
  change IntegrableOn (fun y => exp (T.flip.psi θ.swap y)) (stretch (-q) (-p)) volume ↔ IntegrableOn (fun y => exp (T.psi θ y)) (stretch p q) volume
  rw [← integrable_indicator_iff (isOpen_stretch _ _).measurableSet, ← integrable_indicator_iff (isOpen_stretch _ _).measurableSet]
  constructor
  · intro h
    refine h.comp_neg.congr (.of_forall fun y => indicator_flip T θ p q y)
  · intro h
    refine h.comp_neg.congr (.of_forall fun y => ?_)
    have := indicator_flip T θ p q (-y)
    rw [neg_neg] at this; exact this.symm

def Slopes.flip (h : Slopes T) : Slopes T.flip where
  A' y := h.C' (-y)
  C' y := h.A' (-y)
  w' := -h.w'
  derivA y := (((h.derivC (-y)).comp y (hasDerivAt_neg y)).neg).congr_deriv (by ring)
  derivC y := (((h.derivA (-y)).comp y (hasDerivAt_neg y)).neg).congr_deriv (by ring)
  line y := by simp only [Tilt.flip, h.line]; ring
  posA y := h.posC _
  posC y := h.posA _
  fallsA _ _ hxy := h.risesC (neg_le_neg hxy)
  risesC _ _ hxy := h.fallsA (neg_le_neg hxy)
  strict := h.strict.symm.imp (fun k _ _ hxy => k (neg_lt_neg hxy)) fun k _ _ hxy => k (neg_lt_neg hxy)
  contA' := h.contC'.comp continuous_neg
  contC' := h.contA'.comp continuous_neg

/-! ## The slope -/

/-- The slope of the log of the density. -/
def Slopes.slope (h : Slopes T) (θ : ℝ × ℝ) (y : ℝ) : ℝ := θ.1 * h.A' y - θ.2 * h.C' y + h.w'

lemma Slopes.slope_flip (h : Slopes T) (θ : ℝ × ℝ) (y : ℝ) : h.flip.slope θ.swap y = -h.slope θ (-y) := by simp only [Slopes.slope, Slopes.flip, Prod.fst_swap, Prod.snd_swap]; ring

lemma Slopes.deriv_psi (h : Slopes T) (θ : ℝ × ℝ) (y : ℝ) : HasDerivAt (T.psi θ) (h.slope θ y) y := by
  have e : T.w = fun y => h.w' * y := funext h.line
  have hw : HasDerivAt T.w h.w' y := by rw [e]; simpa using (hasDerivAt_id y).const_mul h.w'
  exact (((h.derivA y).const_mul θ.1).sub ((h.derivC y).const_mul θ.2)).add hw

/-- The parameters, the two edges and the corner included. -/
def Corner : Set (ℝ × ℝ) := {θ | 0 ≤ θ.1 ∧ 0 ≤ θ.2}

lemma swap_corner (h : θ ∈ Corner) : θ.swap ∈ Corner := ⟨h.2, h.1⟩

lemma Slopes.slope_anti (h : Slopes T) (hθ : θ ∈ Corner) : Antitone (h.slope θ) := fun x y hxy => by
  have := mul_le_mul_of_nonneg_left (h.fallsA hxy) hθ.1
  have := mul_le_mul_of_nonneg_left (h.risesC hxy) hθ.2
  unfold Slopes.slope; linarith

/-- The log of the density changes at most by the slope at the earlier of two times. -/
lemma Slopes.psi_le (h : Slopes T) (hθ : θ ∈ Corner) {x y : ℝ} (hxy : x ≤ y) : T.psi θ y - T.psi θ x ≤ h.slope θ x * (y - x) ∧ h.slope θ y * (y - x) ≤ T.psi θ y - T.psi θ x := by
  rcases hxy.eq_or_lt with rfl | hxy
  · simp
  · obtain ⟨c, hc, e⟩ := exists_hasDerivAt_eq_slope (T.psi θ) (h.slope θ) hxy (T.cont_psi θ).continuousOn fun x _ => h.deriv_psi θ x
    have h1 := h.slope_anti hθ hc.1.le
    have h2 := h.slope_anti hθ hc.2.le
    have hp : 0 < y - x := by linarith
    rw [e, div_le_iff₀ hp] at h1
    rw [e, le_div_iff₀ hp] at h2
    exact ⟨h1, h2⟩

/-- **Where the density falls fast before a row**: `c` before `p`, in the window. -/
lemma far_right (h : Slopes T) (hθ : θ ∈ Corner) {l r : EReal} (hi : θ ∈ T.Finite l r) {c R : ℝ} (hR : 0 ≤ R) (hs : h.slope θ c ≤ -R) (hl : l ≤ c) {p : ℝ} (hp : c < p) :
    (∀ q ≤ r, T.mass θ p q ≤ exp (-(R * (p - c))) * T.mass θ l r) ∧ ((p : EReal) ≤ r → exp (T.psi θ p) ≤ 2 / (p - c) * exp (-(R * (p - c) / 2)) * T.mass θ l r) := by
  have falls : ∀ x y : ℝ, c ≤ x → x ≤ y → (y : EReal) ≤ r → exp (T.psi θ y) ≤ exp (-(R * (y - x))) * exp (T.psi θ x) := fun x y hx hxy _ => by
    rw [← exp_add, exp_le_exp]
    have h1 := (h.psi_le hθ hxy).1
    have h2 := mul_le_mul_of_nonneg_right ((h.slope_anti hθ hx).trans hs) (sub_nonneg.mpr hxy)
    linarith
  simp only [mass_between]
  exact ⟨fun q hq => range_far_out (fun _ => (exp_pos _).le) (finite_between hi) hl falls hp hq, fun hr => known_far_out (fun _ => (exp_pos _).le) (finite_between hi) hl hR falls hp hr⟩

/-- **Where it rises fast after a row**: `c` after `q`, in the window. -/
lemma far_left (h : Slopes T) (hθ : θ ∈ Corner) {l r : EReal} (hi : θ ∈ T.Finite l r) {c R : ℝ} (hR : 0 ≤ R) (hs : R ≤ h.slope θ c) (hr : (c : EReal) ≤ r) {q : ℝ} (hq : q < c) :
    (∀ p, l ≤ p → T.mass θ p q ≤ exp (-(R * (c - q))) * T.mass θ l r) ∧ (l ≤ q → exp (T.psi θ q) ≤ 2 / (c - q) * exp (-(R * (c - q) / 2)) * T.mass θ l r) := by
  obtain ⟨h1, h2⟩ := far_right h.flip (swap_corner hθ) (finite_flip.mpr hi) (c := -c) (p := -q) hR (by rw [h.slope_flip, neg_neg]; linarith)
    (by rw [EReal.coe_neg]; exact EReal.neg_le_neg_iff.mpr hr) (neg_lt_neg hq)
  rw [mass_flip, psi_flip, neg_neg, show -q - -c = c - q by ring] at *
  refine ⟨fun p hp => ?_, fun hl => h2 (by rw [EReal.coe_neg]; exact EReal.neg_le_neg_iff.mpr hl)⟩
  have := h1 (-p) (EReal.neg_le_neg_iff.mpr hp)
  rwa [EReal.coe_neg, mass_flip] at this

/-- **Steep somewhere**: with `u + v` large the density rises fast at the first of two times, or falls fast at the second. -/
lemma Slopes.steep_somewhere (h : Slopes T) {x y : ℝ} (hxy : x < y) : ∃ κ, 0 < κ ∧ ∀ θ ∈ Corner, κ * (θ.1 + θ.2) - |h.w'| ≤ h.slope θ x ∨ h.slope θ y ≤ -(κ * (θ.1 + θ.2) - |h.w'|) := by
  -- the greater of the two on `u + v = 1`
  let g : ℝ → ℝ := fun u => max (u * h.A' x - (1 - u) * h.C' x) (-(u * h.A' y - (1 - u) * h.C' y))
  have gc : Continuous g := by fun_prop
  have gp : ∀ u ∈ Icc (0 : ℝ) 1, 0 < g u := fun u hu => by
    by_contra hc
    obtain ⟨h1, h2⟩ := max_le_iff.mp (not_lt.mp hc)
    have a1 := h.fallsA hxy.le
    have a2 := h.risesC hxy.le
    have p1 := h.posA x
    have p2 := h.posC y
    have b1 := mul_le_mul_of_nonneg_left a1 hu.1
    have b2 := mul_le_mul_of_nonneg_left a2 (sub_nonneg.mpr hu.2)
    rcases h.strict with s | s
    · have s := s hxy
      rcases hu.1.eq_or_lt with e | e
      · rw [← e] at h2; linarith
      · nlinarith [mul_pos e (sub_pos.mpr s)]
    · have s := s hxy
      rcases (sub_nonneg.mpr hu.2).eq_or_lt with e | e
      · have : u = 1 := by linarith
        rw [this] at h1; linarith
      · nlinarith [mul_pos e (sub_pos.mpr s)]
  obtain ⟨u0, hu0, hmin⟩ := (isCompact_Icc (a := (0 : ℝ)) (b := 1)).exists_isMinOn ⟨0, le_rfl, zero_le_one⟩ gc.continuousOn
  refine ⟨g u0, gp u0 hu0, fun θ hθ => ?_⟩
  have w1 := le_abs_self h.w'
  have w2 := neg_abs_le h.w'
  rcases (add_nonneg hθ.1 hθ.2).eq_or_lt with e | e
  · have e1 : θ.1 = 0 := by linarith [hθ.1, hθ.2]
    have e2 : θ.2 = 0 := by linarith [hθ.1, hθ.2]
    left; unfold Slopes.slope; rw [e1, e2]; linarith
  · have m := isMinOn_iff.mp hmin (θ.1 / (θ.1 + θ.2)) ⟨div_nonneg hθ.1 e.le, (div_le_one e).mpr (by linarith [hθ.2])⟩
    have e2 : 1 - θ.1 / (θ.1 + θ.2) = θ.2 / (θ.1 + θ.2) := by field_simp; ring
    simp only [g] at m ⊢
    rw [e2] at m
    rcases le_max_iff.mp m with m | m
    · left
      have : (θ.1 / (θ.1 + θ.2) * h.A' x - θ.2 / (θ.1 + θ.2) * h.C' x) * (θ.1 + θ.2) = θ.1 * h.A' x - θ.2 * h.C' x := by field_simp
      have k := mul_le_mul_of_nonneg_right m e.le
      rw [this] at k; unfold Slopes.slope; linarith
    · right
      have : -(θ.1 / (θ.1 + θ.2) * h.A' y - θ.2 / (θ.1 + θ.2) * h.C' y) * (θ.1 + θ.2) = -(θ.1 * h.A' y - θ.2 * h.C' y) := by field_simp
      have k := mul_le_mul_of_nonneg_right m e.le
      rw [this] at k; unfold Slopes.slope; linarith

/-- The slope is at most a line in `u + v`, near any time. -/
lemma Slopes.slope_bound (h : Slopes T) (x y : ℝ) : ∃ K, 0 < K ∧ ∀ θ ∈ Corner, ∀ z ∈ Icc x y, |h.slope θ z| ≤ K * (1 + θ.1 + θ.2) := by
  refine ⟨|h.w'| + h.A' x + h.C' y, by have := h.posA x; have := h.posC y; positivity, fun θ hθ z hz => ?_⟩
  obtain ⟨u0, v0⟩ := hθ
  have a1 := h.fallsA hz.1
  have a2 := h.risesC hz.2
  have p1 := h.posA z
  have p2 := h.posC z
  have p3 := h.posA x
  have p4 := h.posC y
  have w1 := le_abs_self h.w'
  have w2 := neg_abs_le h.w'
  have b1 := mul_le_mul_of_nonneg_left a1 u0
  have b2 := mul_le_mul_of_nonneg_left a2 v0
  have w0 := abs_nonneg h.w'
  have e : (|h.w'| + h.A' x + h.C' y) * (1 + θ.1 + θ.2) = |h.w'| + θ.1 * h.A' x + θ.2 * h.C' y + (h.A' x + h.C' y + |h.w'| * (θ.1 + θ.2) + θ.2 * h.A' x + θ.1 * h.C' y) := by ring
  have e0 : 0 ≤ h.A' x + h.C' y + |h.w'| * (θ.1 + θ.2) + θ.2 * h.A' x + θ.1 * h.C' y := by positivity
  have q1 := mul_nonneg u0 p1.le
  have q2 := mul_nonneg v0 p2.le
  rw [e]; unfold Slopes.slope
  exact abs_le.mpr ⟨by linarith, by linarith⟩

/-- **What a failure at a known time gains** is at most the log of a line in `u + v`, wherever it is in its window. -/
lemma tilt_gain (h : Slopes T) {l r : EReal} {y : ℝ} (hl : l < y) (hr : (y : EReal) ≤ r) : ∃ K, 0 < K ∧ ∀ θ ∈ Corner, θ ∈ T.Finite l r → exp (T.psi θ y) ≤ K * (1 + θ.1 + θ.2) * T.mass θ l r := by
  obtain ⟨x, hx, hxy⟩ := EReal.lt_iff_exists_real_btwn.mp hl
  have hxy := EReal.coe_lt_coe_iff.mp hxy
  obtain ⟨K, hK, hs⟩ := h.slope_bound x y
  have d0 : 0 < y - x := by linarith
  refine ⟨exp 1 * (K + 1 / (y - x)), by positivity, fun θ hθ hi => ?_⟩
  have S0 : 0 < 1 + θ.1 + θ.2 := by linarith [hθ.1, hθ.2]
  -- a stretch of that length before it
  set d := 1 / ((K + 1 / (y - x)) * (1 + θ.1 + θ.2)) with hd
  have dp : 0 < d := by positivity
  have d1 : d ≤ y - x := by
    rw [hd, div_le_iff₀ (by positivity)]
    have : (y - x) * ((K + 1 / (y - x)) * (1 + θ.1 + θ.2)) = (1 + θ.1 + θ.2) + (y - x) * K * (1 + θ.1 + θ.2) := by field_simp; ring
    rw [this]
    have : 0 ≤ (y - x) * K * (1 + θ.1 + θ.2) := by positivity
    linarith [hθ.1, hθ.2]
  have d2 : K * (1 + θ.1 + θ.2) * d ≤ 1 := by
    rw [hd, mul_one_div, div_le_one (by positivity)]
    have : 0 ≤ 1 / (y - x) * (1 + θ.1 + θ.2) := by positivity
    linarith
  have := beside_a_stretch (f := fun y => exp (T.psi θ y)) (C := 1) (y := y) (u := y - d) (fun _ => (exp_pos _).le) (finite_between hi) dp
    (fun z hz => ⟨hx.le.trans (EReal.coe_le_coe_iff.mpr (by linarith [hz.1])), (EReal.coe_le_coe_iff.mpr (by linarith [hz.2])).trans hr⟩) fun z hz => by
      have hz2 : z ≤ y := by linarith [hz.2]
      rw [← exp_add, exp_le_exp]
      have k1 := (h.psi_le hθ hz2).1
      have k2 := (abs_le.mp (hs θ hθ z ⟨by linarith [hz.1], hz2⟩)).2
      have k3 : h.slope θ z * (y - z) ≤ K * (1 + θ.1 + θ.2) * d := by
        have : 0 ≤ y - z := by linarith
        calc _ ≤ K * (1 + θ.1 + θ.2) * (y - z) := mul_le_mul_of_nonneg_right k2 this
          _ ≤ _ := mul_le_mul_of_nonneg_left (by linarith [hz.1]) (by positivity)
      linarith
  rw [← mass_between] at this
  refine this.trans (le_of_eq ?_)
  rw [hd]; field_simp

end Surpyval.TruncatedTiltMembers
