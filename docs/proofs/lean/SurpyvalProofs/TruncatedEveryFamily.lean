import SurpyvalProofs.TruncatedTwoPeaks
import SurpyvalProofs.TruncatedSaundersLimits
import SurpyvalProofs.TruncatedGompertz
import SurpyvalProofs.TruncatedManyPeaks

/-!
# Two peaks for the families

For **Theorem 9a** of `docs/proofs/truncated.rst`: from the steepness and the place back to the parameters (`two_peaks_of_scaled`); the laws of a place and a spread, `law_two_peaks`; the Gompertz, `gompertz_two_peaks`; and the BirnbaumSaunders, `saunders_two_peaks`.
The Gamma, the Beta and the InverseGaussian, and the whole, are in `TruncatedEveryFamilyTilts.lean`.
-/

open Real Set Filter Topology

namespace Surpyval.TruncatedEveryFamily

open TruncatedDefinitions TruncatedTwoScales TruncatedTwoPeaks

/-- The rows make sense. -/
lemma threeRows_legal {t : ℝ} {e₀ : EReal} {d e M w : ℝ} (hd : 0 < d) (he : 0 < e) (h0 : e₀ < ((t - e : ℝ) : EReal)) (hM : 0 < M) (hw : 0 < w) (hw1 : w < 1) (i) : (threeRows t e₀ d e M w i).Legal := by
  have ht : e₀ < t := h0.trans (EReal.coe_lt_coe_iff.mpr (by linarith))
  fin_cases i
  · exact ⟨one_pos, EReal.coe_lt_coe_iff.mpr (by linarith), le_top⟩
  · exact ⟨mul_pos hM hw, le_rfl, h0, le_top⟩
  · exact ⟨mul_pos hM (sub_pos.mpr hw1), ht.le, EReal.coe_lt_top t, le_rfl⟩

/-- **The data of Theorem 9a**: an exact failure seen from a late start, units found failed, and units still running, in windows without an upper limit. -/
def ThreeKinds (D : Fin 3 → LineRow) : Prop :=
  (∀ i, (D i).Legal ∧ (D i).r = ⊤) ∧ (∃ y l : ℝ, (D 0).seen = .at y ∧ (D 0).l = l) ∧ (∃ q : ℝ, (D 1).seen = .within (D 1).l q) ∧ ∃ p : ℝ, (D 2).seen = .within p ⊤

lemma threeRows_kinds {t : ℝ} {e₀ : EReal} {d e M w : ℝ} (hd : 0 < d) (he : 0 < e) (h0 : e₀ < ((t - e : ℝ) : EReal)) (hM : 0 < M) (hw : 0 < w) (hw1 : w < 1) : ThreeKinds (threeRows t e₀ d e M w) :=
  ⟨fun i => ⟨threeRows_legal hd he h0 hM hw hw1 i, by fin_cases i <;> rfl⟩, ⟨t, t - d, rfl, rfl⟩, ⟨t - e, rfl⟩, ⟨t, rfl⟩⟩

/-- **From the steepness and the place back to the parameters** `x`, by `σ`, with the way back `b`. -/
lemma two_peaks_of_scaled {X : Type*} [TopologicalSpace X] {f : X → ℝ} {T : ℝ × ℝ → ℝ} {σ : X → ℝ × ℝ} {b : ℝ × ℝ → X} {O : Set X} {A : Set (ℝ × ℝ)} (hO : IsOpen O) (hσ : ContinuousOn σ O) (hb : ContinuousOn b A)
    (h1 : ∀ p ∈ A, σ (b p) = p) (h2 : ∀ x, σ x ∈ A → x ∈ O ∧ b (σ x) = x ∧ f x = T (σ x)) {a₁ b₁ l₁ h₁ a₂ b₂ l₂ h₂ : ℝ} (s1 : Box a₁ b₁ l₁ h₁ ⊆ A) (s2 : Box a₂ b₂ l₂ h₂ ⊆ A) (hlt : b₁ < a₂)
    (p1 : PeakIn T (InBox' a₁ b₁ l₁ h₁) (Box a₁ b₁ l₁ h₁)) (p2 : PeakIn T (InBox' a₂ b₂ l₂ h₂) (Box a₂ b₂ l₂ h₂)) : TwoPeaks f := by
  have one : ∀ a c l h, Box a c l h ⊆ A → PeakIn T (InBox' a c l h) (Box a c l h) → PeakIn f (σ ⁻¹' InBox' a c l h) (σ ⁻¹' Box a c l h) := fun a c l h s hp => by
    obtain ⟨q1, q2, q3, p, hp, hmax⟩ := hp
    have im : σ ⁻¹' Box a c l h = b '' Box a c l h := by
      ext x; constructor
      · intro hx; exact ⟨σ x, hx, (h2 x (s hx)).2.1⟩
      · rintro ⟨p, hp, rfl⟩; rw [mem_preimage, h1 p (s hp)]; exact hp
    refine ⟨?_, ?_, preimage_mono q3, b p, ?_, fun x hx => ?_⟩
    · have : σ ⁻¹' InBox' a c l h = O ∩ σ ⁻¹' InBox' a c l h := (inter_eq_right.mpr fun x hx => (h2 x (s (q3 hx))).1).symm
      rw [this]; exact hσ.isOpen_inter_preimage hO q1
    · rw [im]; exact q2.image_of_continuousOn (hb.mono s)
    · rw [mem_preimage, h1 p (s (q3 hp))]; exact hp
    · have e : f (b p) = T p := by
        have := (h2 (b p) (by rw [h1 p (s (q3 hp))]; exact s (q3 hp))).2.2
        rwa [h1 p (s (q3 hp))] at this
      rw [e, (h2 x (s hx)).2.2]; exact hmax (σ x) hx
  refine ⟨_, _, _, _, ?_, one _ _ _ _ s1 p1, one _ _ _ _ s2 p2⟩
  refine Set.disjoint_left.mpr fun x hx hx' => ?_
  have := hx.1.2; have := hx'.1.1; linarith

/-- The region of `Scaled.fair`. -/
def Steepness (S R : ℝ) : Set (ℝ × ℝ) := {p | S ≤ p.1 ∧ |p.2| ≤ R}

lemma box_sub {S R a b l h : ℝ} (h1 : S ≤ a) (h2 : -R ≤ l) (h3 : h ≤ R) : Box a b l h ⊆ Steepness S R := fun _ hp => ⟨h1.trans hp.1.1, abs_le.mpr ⟨h2.trans hp.2.1, hp.2.2.trans h3⟩⟩

/-- The same for parameters in a part of the plane, `P`: `σ` takes them to the steepness and the place, `v` takes those back. -/
lemma two_peaks_in {P : ℝ × ℝ → Prop} {f : {θ : ℝ × ℝ // P θ} → ℝ} {T : ℝ × ℝ → ℝ} {σ v : ℝ × ℝ → ℝ × ℝ} {O : Set (ℝ × ℝ)} {S R : ℝ} (hO : IsOpen O) (hσ : ContinuousOn σ O) (hv : ContinuousOn v (Steepness S R)) (x₀ : {θ : ℝ × ℝ // P θ})
    (h1 : ∀ p ∈ Steepness S R, P (v p) ∧ σ (v p) = p) (h2 : ∀ x : {θ : ℝ × ℝ // P θ}, σ x ∈ Steepness S R → (x : ℝ × ℝ) ∈ O ∧ v (σ x) = x ∧ f x = T (σ x))
    (hp : ∃ a₁ b₁ l₁ h₁ a₂ b₂ l₂ h₂, S ≤ a₁ ∧ b₁ < a₂ ∧ -R ≤ l₁ ∧ h₁ ≤ R ∧ -R ≤ l₂ ∧ h₂ ≤ R ∧ PeakIn T (InBox' a₁ b₁ l₁ h₁) (Box a₁ b₁ l₁ h₁) ∧ PeakIn T (InBox' a₂ b₂ l₂ h₂) (Box a₂ b₂ l₂ h₂)) : TwoPeaks f := by
  classical
  obtain ⟨a₁, b₁, l₁, h₁, a₂, b₂, l₂, h₂, c1, c2, c3, c4, c5, c6, p1, p2⟩ := hp
  have a12 : a₁ ≤ b₁ := by obtain ⟨-, -, -, p, hp, -⟩ := p1; exact (hp.1.1.trans hp.1.2).le
  let b : ℝ × ℝ → {θ : ℝ × ℝ // P θ} := fun q => if h : P (v q) then ⟨v q, h⟩ else x₀
  have eb : ∀ q ∈ Steepness S R, (b q : ℝ × ℝ) = v q := fun q hq => by simp only [b, dif_pos (h1 q hq).1]
  refine two_peaks_of_scaled (σ := fun x : {θ : ℝ × ℝ // P θ} => σ x) (b := b) (O := Subtype.val ⁻¹' O) (A := Steepness S R) (hO.preimage continuous_subtype_val) (hσ.comp continuous_subtype_val.continuousOn fun x hx => hx) ?_
    (fun q hq => by simp only [eb q hq]; exact (h1 q hq).2) (fun x hx => ⟨(h2 x hx).1, Subtype.ext (by rw [eb _ hx]; exact (h2 x hx).2.1), (h2 x hx).2.2⟩) (box_sub c1 c3 c4) (box_sub ((c1.trans a12).trans c2.le) c5 c6) c2 p1 p2
  exact (Topology.IsInducing.subtypeVal.continuousOn_iff).mpr (hv.congr fun q hq => eb q hq)

/-! ## A law of a place and a spread -/

section
variable {L : Law}

/-- With the steepness `s` and the place `ζ` at `t`: `a = s`, `b = ζ - s t`. -/
lemma law_scaled {t : ℝ} {e₀ : EReal} (h0 : e₀ < t) : Scaled L t e₀ (fun p => L.upTo p.1 (p.2 - p.1 * t)) (fun p => L.dens p.1 (p.2 - p.1 * t) t) where
  before := h0
  near u s ζ x z y hs hζ hx := by
    refine ((L.cont_F.tendsto _).comp (hζ.add hx)).congr' ?_
    filter_upwards [hs.eventually_gt_atTop 0] with k hk
    simp only [Function.comp_apply, Law.upTo_coe]; congr 1; field_simp; ring
  dens u s ζ z hs hζ := by
    refine ((L.cont.tendsto _).comp hζ).congr' ?_
    filter_upwards [hs.eventually_gt_atTop 0] with k hk
    simp only [Function.comp_apply, Law.dens]
    rw [show s k * t + (ζ k - s k * t) = ζ k by ring]; field_simp
  start u s ζ z hs hζ := by
    induction e₀ with
    | bot => exact tendsto_const_nhds
    | top => exact absurd h0 not_top_lt
    | coe x =>
      have hx : x - t < 0 := sub_neg.mpr (EReal.coe_lt_coe_iff.mp h0)
      refine (L.low.comp ((hs.atTop_mul_const_of_neg hx).atBot_add hζ)).congr fun k => ?_
      simp only [Function.comp_apply, Law.upTo_coe]; congr 1; ring
  fair R := by
    refine ⟨1, one_pos, fun p hp _ => ⟨L.upTo_strictMono (by linarith) _, le_rfl, rfl, L.dens_pos (by linarith) _ _⟩, fun e => ?_, ?_⟩
    · induction e with
      | bot => exact continuousOn_const
      | top => exact continuousOn_const
      | coe x => exact (L.cont_F.comp (by fun_prop : Continuous fun p : ℝ × ℝ => p.1 * x + (p.2 - p.1 * t))).continuousOn
    · exact (continuous_fst.mul (L.cont.comp (by fun_prop : Continuous fun p : ℝ × ℝ => p.1 * t + (p.2 - p.1 * t)))).continuousOn

lemma law_three (t : ℝ) (e₀ : EReal) (d e M w a b : ℝ) : L.lik (threeRows t e₀ d e M w) a b = threeLik t e₀ d e M w (L.upTo a b) (L.dens a b t) := by
  unfold Law.lik; rw [Fin.sum_univ_three]
  simp only [threeRows, Law.add, Law.seen, Law.chance, threeLik, one_mul, show L.upTo a b ⊤ = 1 from rfl]

/-- The members, by `a` and `b`. -/
abbrev Members : Type := {p : ℝ × ℝ // 0 < p.1}

/-- **Theorem 9a for the laws of a place and a spread.** -/
theorem law_two_peaks (h : L.Steep) {C : ℝ} (hC : ∀ z, L.f z ≤ C) : ∃ D, ThreeKinds D ∧ TwoPeaks fun p : Members => L.lik D p.1.1 p.1.2 := by
  obtain ⟨R, -, hR⟩ := two_scales (law_scaled (L := L) (t := 0) (EReal.bot_lt_coe 0)) h hC
  obtain ⟨d, e, M, w, d0, -, e0, he, M0, w0, w1, a₁, b₁, l₁, h₁, a₂, b₂, l₂, h₂, c1, c2, c3, c4, c5, c6, p1, p2⟩ := hR 1 1 one_pos
  refine ⟨threeRows 0 ⊥ d e M w, threeRows_kinds d0 e0 he M0 w0 w1, ?_⟩
  refine two_peaks_in (σ := fun p => (p.1, p.1 * 0 + p.2)) (v := fun q => (q.1, q.2 - q.1 * 0)) (O := univ) (S := 1) (R := R) isOpen_univ (Continuous.continuousOn (by fun_prop)) (Continuous.continuousOn (by fun_prop)) ⟨(1, 0), one_pos⟩
    (fun q hq => ⟨by linarith [hq.1], by simp⟩) (fun x _ => ⟨mem_univ _, by simp, ?_⟩) ⟨a₁, b₁, l₁, h₁, a₂, b₂, l₂, h₂, c1, c2, c3, c4, c5, c6, p1, p2⟩
  simp only; rw [law_three]; congr 1 <;> simp

lemma normal_bounded (z : ℝ) : normal.f z ≤ 1 := by
  change bell z / allArea ≤ 1
  have h1 : 1 ≤ allArea := by rw [allArea_eq]; exact one_le_sqrt.mpr (by nlinarith [pi_gt_three])
  rw [div_le_one allArea_pos]
  exact (exp_le_one_iff.mpr (by have := sq_nonneg z; linarith)).trans h1

lemma mul_exp_le {y : ℝ} (hy : 0 < y) : y * exp (-y) ≤ 1 := by
  rw [exp_neg, ← div_eq_mul_inv, div_le_one (exp_pos _)]; linarith [add_one_le_exp y]

lemma families_bounded : ∀ (F : Family) z, F.law.f z ≤ 1
  | .normal, z => normal_bounded z
  | .logistic, z => (TruncatedManyPeaks.f_le z).1.trans (by norm_num)
  | .smallest, z => mul_exp_le (exp_pos z)
  | .largest, z => mul_exp_le (exp_pos (-z))

end

/-! ## The Gompertz -/

/-- The Gompertz with `shape > 0` is the smallest value's law, seen from the age 0 on. -/
theorem gompertz_two_peaks : ∃ D, ThreeKinds D ∧ TruncatedGomp.Aged D ∧ TwoPeaks fun θ : TruncatedGompLimits.Gomp => TruncatedGomp.gompLine D θ.1.1 θ.1.2 := by
  have h0 : (0 : EReal) < ((1 : ℝ) : EReal) := by exact_mod_cast one_pos
  obtain ⟨R, -, hR⟩ := two_scales (law_scaled (L := smallest) (t := 1) h0) TruncatedGather.smallest_steep (families_bounded .smallest)
  obtain ⟨d, e, M, w, d0, d1, e0, he, M0, w0, w1, hp⟩ := hR 1 1 one_pos
  have legal := threeRows_legal d0 e0 he M0 w0 w1
  have aged : TruncatedGomp.Aged (threeRows 1 0 d e M w) := fun i => by
    fin_cases i
    · exact EReal.coe_nonneg.mpr (by linarith)
    · exact le_rfl
    · exact le_rfl
  refine ⟨threeRows 1 0 d e M w, threeRows_kinds d0 e0 he M0 w0 w1, aged, ?_⟩
  refine two_peaks_in (σ := fun p => (p.1, p.1 * 1 + log (p.2 / p.1))) (v := fun q => (q.1, q.1 * exp (q.2 - q.1 * 1))) (O := TruncatedTiltLaws.Inside) (S := 1) (R := R) TruncatedTiltLaws.isOpen_inner ?_
    (Continuous.continuousOn (by fun_prop)) ⟨(1, 1), one_pos⟩ (fun q hq => ?_) (fun x hx => ?_) hp
  · refine continuousOn_fst.prodMk ((continuousOn_fst.mul continuousOn_const).add (ContinuousOn.log (continuousOn_snd.div continuousOn_fst fun p hp => hp.1.ne') fun p hp => (div_pos hp.2 hp.1).ne'))
  · have q0 : 0 < q.1 := by linarith [hq.1]
    refine ⟨mul_pos q0 (exp_pos _), ?_⟩
    ext
    · rfl
    · simp only [mul_div_cancel_left₀ _ q0.ne', log_exp]; ring
  · have x0 : 0 < x.1.1 := by have : 1 ≤ x.1.1 := hx.1; linarith
    have x1 : 0 < x.1.2 := x.2
    have e1 : exp (log (x.1.2 / x.1.1)) = x.1.2 / x.1.1 := exp_log (div_pos x1 x0)
    refine ⟨⟨x0, x1⟩, ?_, ?_⟩
    · ext
      · rfl
      · simp only [add_sub_cancel_left, e1]; field_simp
    · have := TruncatedGomp.gomp_smallest (D := threeRows 1 0 d e M w) legal aged x0 (log (x.1.2 / x.1.1))
      rw [e1, mul_div_cancel₀ _ x0.ne'] at this
      change TruncatedGomp.gompLine (threeRows 1 0 d e M w) x.1.1 x.1.2 = threeLik 1 0 d e M w (smallest.upTo x.1.1 (x.1.1 * 1 + log (x.1.2 / x.1.1) - x.1.1 * 1)) (smallest.dens x.1.1 (x.1.1 * 1 + log (x.1.2 / x.1.1) - x.1.1 * 1) 1)
      rw [add_sub_cancel_left, ← law_three]; exact this.symm

/-! ## The BirnbaumSaunders -/

open TruncatedPlanes TruncatedSaunders TruncatedSaundersLimits TruncatedTiltLaws in
/-- With `u = s`, `v = s - ζ` the age 1 is at the place `ζ`. -/
lemma saunders_scaled : Scaled normal 0 ⊥ (fun p => saundersUpTo (p.1, p.1 - p.2)) (fun p => normal.f (place (p.1, p.1 - p.2) 0) * placeSlope (p.1, p.1 - p.2) 0) where
  before := EReal.bot_lt_coe 0
  near u s ζ x z y hs hζ hx := by
    have at' : ∀ k, place (s k, s k - ζ k) (0 + x k / s k) = s k * (exp (x k / s k / 2) - 1) - s k * (exp (-(x k / s k / 2)) - 1) + ζ k * exp (-(x k / s k / 2)) := fun k => by simp only [place, zero_add]; ring
    have small : Tendsto (fun k => x k / s k / 2) u (𝓝 0) := by have := (hx.div_atTop hs).div_const 2; simpa using this
    -- `s (exp (h) - 1)` tends to `y / 2` where `s h` does
    have lin : ∀ h : ℕ → ℝ, ∀ c, Tendsto h u (𝓝 0) → Tendsto (fun k => s k * h k) u (𝓝 c) → Tendsto (fun k => s k * (exp (h k) - 1)) u (𝓝 c) := fun h c h1 h2 => by
      have ds : ContinuousAt (dslope exp 0) 0 := continuousAt_dslope_same.mpr (Real.differentiable_exp 0)
      have d0 : dslope exp 0 0 = 1 := by rw [dslope_same, Real.deriv_exp, exp_zero]
      have := h2.mul (ds.tendsto.comp h1)
      rw [d0, mul_one] at this
      refine this.congr fun k => ?_
      have s := sub_smul_dslope exp 0 (h k)
      rw [sub_zero, smul_eq_mul, exp_zero] at s
      simp only [Function.comp_apply]; rw [mul_assoc, s]
    have half : Tendsto (fun k => s k * (x k / s k / 2)) u (𝓝 (y / 2)) := by
      refine (hx.div_const 2).congr' ?_
      filter_upwards [hs.eventually_gt_atTop 0] with k hk; field_simp
    have a := lin _ _ small half
    have b := lin (fun k => -(x k / s k / 2)) (-(y / 2)) (by simpa using small.neg) (by simpa only [mul_neg] using half.neg)
    have c := hζ.mul ((continuous_exp.tendsto _).comp (show Tendsto (fun k => -(x k / s k / 2)) u (𝓝 0) by simpa using small.neg))
    rw [exp_zero, mul_one] at c
    have := (a.sub b).add c
    have e : y / 2 - -(y / 2) + z = z + y := by ring
    rw [e] at this
    refine ((normal.cont_F.tendsto _).comp this).congr fun k => ?_
    simp only [Function.comp_apply, saundersUpTo_coe, at']
  dens u s ζ z hs hζ := by
    have e : ∀ k, place (s k, s k - ζ k) 0 = ζ k := fun k => by simp [place]
    have e' : ∀ k, placeSlope (s k, s k - ζ k) 0 = s k - ζ k / 2 := fun k => by simp [placeSlope]; ring
    have := ((normal.cont.tendsto _).comp hζ).mul (((hζ.div_const 2).div_atTop hs).const_sub 1)
    rw [sub_zero, mul_one] at this
    refine this.congr' ?_
    filter_upwards [hs.eventually_gt_atTop 0] with k hk
    simp only [Function.comp_apply, e, e']; field_simp
  start _ _ _ _ _ _ := tendsto_const_nhds
  fair R := by
    refine ⟨|R| + 1, by positivity, fun p hp hr => ?_, fun e => ?_, ?_⟩
    · have h1 : 0 < p.1 := by have := abs_nonneg R; linarith
      have h2 : 0 < p.1 - p.2 := by have := le_abs_self p.2; have := le_abs_self R; linarith
      have q : (p.1, p.1 - p.2) ∈ Quadrant := inside_quadrant ⟨h1, h2⟩
      exact ⟨(saunders_member q).mono, le_rfl, rfl, (saunders_member q).dens_pos 0⟩
    · exact ((upTo_cont e).comp (by fun_prop : Continuous fun p : ℝ × ℝ => (p.1, p.1 - p.2))).continuousOn
    · exact (((normal.cont.comp (place_cont 0)).mul (placeSlope_cont 0)).comp (by fun_prop : Continuous fun p : ℝ × ℝ => (p.1, p.1 - p.2))).continuousOn

open TruncatedPlanes TruncatedSaunders TruncatedSaundersLimits TruncatedTiltLaws in
theorem saunders_two_peaks : ∃ D, ThreeKinds D ∧ TwoPeaks fun θ : Inside => saundersLik D θ := by
  obtain ⟨R, R0, hR⟩ := two_scales saunders_scaled TruncatedGather.normal_steep normal_bounded
  obtain ⟨d, e, M, w, d0, -, e0, he, M0, w0, w1, hp⟩ := hR (R + 1) 1 one_pos
  refine ⟨threeRows 0 ⊥ d e M w, threeRows_kinds d0 e0 he M0 w0 w1, ?_⟩
  refine two_peaks_in (σ := fun p => (p.1, p.1 - p.2)) (v := fun q => (q.1, q.1 - q.2)) (O := univ) (S := R + 1) (R := R) isOpen_univ (Continuous.continuousOn (by fun_prop)) (Continuous.continuousOn (by fun_prop)) ⟨(1, 1), one_pos, one_pos⟩
    (fun q hq => ⟨⟨by linarith [hq.1], by have := (abs_le.mp hq.2).2; have := hq.1; dsimp only; linarith⟩, by simp⟩) (fun x _ => ⟨mem_univ _, by simp, ?_⟩) hp
  simp only [sub_sub_cancel, saundersLik]
  rw [Fin.sum_univ_three]
  simp only [threeRows, saundersSeen, saundersChance, threeLik, one_mul, saundersUpTo_top]

end Surpyval.TruncatedEveryFamily
