import SurpyvalProofs.CopulasJointEnds

/-!
# Theorem 14 for any copula with the bounds of steps 2 and 3

`docs/proofs/copulas.rst`, Theorem 14.
-/

open Real Set Filter Topology

namespace Surpyval.CopulasJoint

open FirstPageLaw
open CopulasGauss (Score)

variable {L : Law} {d E : ℝ → ℝ → ℝ} {I : Type*} [Fintype I]

lemma ownLog_cont (L : Law) (q : Score) :
    ContinuousOn (fun p : ℝ × ℝ => ownLog L p.1 p.2 q) {p | 0 < p.2} := by
  cases q with
  | «at» y =>
    simp only [ownLog]
    have z : ContinuousOn (fun p : ℝ × ℝ => (y - p.1) / p.2) {p | 0 < p.2} :=
      ContinuousOn.div (continuous_const.sub continuous_fst).continuousOn continuous_snd.continuousOn
        fun p hp => ne_of_gt hp
    exact ((L.continuous_φ.comp_continuousOn z).log fun p _ => (L.φ_pos _).ne').sub
      (ContinuousOn.log continuous_snd.continuousOn fun p hp => ne_of_gt hp)
  | range a b => exact continuousOn_const

lemma Joint.ell_cont (J : Joint L d E) {one two : I → Score} (h1 : ∀ i, (one i).Legal)
    (h2 : ∀ i, (two i).Legal) (n : I → ℝ) : ContinuousOn (J.ell one two n) J.Dom := by
  unfold Joint.ell
  refine continuousOn_finsetSum _ fun i _ => continuousOn_const.mul ?_
  have a : ContinuousOn (fun p : Par => log (J.lik p.2.2.2.2 (put p.1 p.2.1 (one i))
      (put p.2.2.1 p.2.2.2.1 (two i)))) J.Dom :=
    (J.cont _ _ (h1 i) (h2 i)).log fun p hp =>
      (J.pos _ hp.2.2 _ _ (put_legal hp.1 (h1 i)) (put_legal hp.2.1 (h2 i))).ne'
  have b : ContinuousOn (fun p : Par => ownLog L p.1 p.2.1 (one i)) J.Dom :=
    (ownLog_cont L (one i)).comp (f := fun p : Par => (p.1, p.2.1)) (by fun_prop) fun p hp => hp.1
  have c : ContinuousOn (fun p : Par => ownLog L p.2.2.1 p.2.2.2.1 (two i)) J.Dom :=
    (ownLog_cont L (two i)).comp (f := fun p : Par => (p.2.2.1, p.2.2.2.1)) (by fun_prop) fun p hp => hp.2.1
  exact (a.add b).add c

/-- What step 5 finds: a log-likelihood that is bounded by these two for every parameter has all points at
least as good as `b` within bounds. -/
lemma Joint.bounds (J : Joint L d E) {one two : I → Score} (h1 : ∀ i, (one i).Legal)
    (h2 : ∀ i, (two i).Legal) {n : I → ℝ} (hn : ∀ i, 0 < n i)
    (line : ∀ Q ⊆ bothRows one two, OnLine (fun i => spot (one i)) (fun i => spot (two i)) Q →
      2 * ∑ i ∈ Q, n i < ∑ i ∈ bothRows one two, n i) (b : ℝ) :
    ∃ e > 0, ∃ M T : ℝ, ∀ p ∈ J.Dom, b ≤ J.ell one two n p →
      (e ≤ p.2.1 ∧ p.2.1 ≤ M) ∧ (e ≤ p.2.2.2.1 ∧ p.2.2.2.1 ≤ M) ∧ |p.1| ≤ M ∧ |p.2.2.1| ≤ M ∧
        J.far p.2.2.2.2 ≤ T := by
  classical
  set B := bothRows one two with hB
  set x : I → ℝ := fun i => spot (one i) with hx
  set y : I → ℝ := fun i => spot (two i) with hy
  set N := ∑ i ∈ B, n i with hN
  have N0 : 0 < N := by
    have := line ∅ (Finset.empty_subset _) ⟨1, 0, 0, Or.inl one_ne_zero, fun i hi => by simp at hi⟩
    simpa using this
  have B0 : B.Nonempty := by
    by_contra h
    rw [Finset.not_nonempty_iff_eq_empty] at h
    rw [hN, h, Finset.sum_empty] at N0; exact lt_irrefl _ N0
  obtain ⟨i₀, hi₀⟩ := B0
  -- two different ages in each series
  have dx : ∃ i ∈ B, ∃ j ∈ B, x i ≠ x j := by
    by_contra h
    push Not at h
    have := line B le_rfl ⟨1, 0, -x i₀, Or.inl one_ne_zero, fun i hi => by rw [h i hi i₀ hi₀]; ring⟩
    linarith
  have dy : ∃ i ∈ B, ∃ j ∈ B, y i ≠ y j := by
    by_contra h
    push Not at h
    have := line B le_rfl ⟨0, 1, -y i₀, Or.inr one_ne_zero, fun i hi => by rw [h i hi i₀ hi₀]; ring⟩
    linarith
  obtain ⟨i, hi, j, hj, hij⟩ := dx
  obtain ⟨i', hi', j', hj', hij'⟩ := dy
  obtain ⟨c₁, c₁0, sp1⟩ := spread_out hn hi hj hij
  obtain ⟨c₂, c₂0, sp2⟩ := spread_out hn hi' hj' hij'
  obtain ⟨C₁, k, k0, above⟩ := J.above h1 h2 hn
  obtain ⟨C₂, l, l0, four⟩ := step_four hn line J k0
  obtain ⟨⟨C₃, k₃, k₃0, w3⟩, -⟩ := J.three.logs
  obtain ⟨ca, ca0, ap⟩ := J.apart
  obtain ⟨eh, eh0, hv⟩ := heavy hn line
  set N₁ := soleWeight one two one n
  set N₂ := soleWeight one two two n
  have N10 : 0 ≤ N₁ := soleWeight_nonneg hn
  have N20 : 0 ≤ N₂ := soleWeight_nonneg hn
  set c := min c₁ c₂
  have c0 : 0 < c := lt_min c₁0 c₂0
  obtain ⟨e, he, small⟩ := small_scale (K := 2 * N + N₁ + N₂) (c := l * c) (by positivity) (by positivity)
    (b - C₁ - C₂)
  have e1 := log_nonpos he.1.le he.2
  set D := C₁ + C₂ + (N + N₁ + N₂) * -log e - b with hD
  set M₀ := exp (D / N) with hM₀
  set W₀ := (D + N * -log e) / l with hW₀
  set R := ∑ i ∈ B, |W₀| / n i with hR
  have R0 : 0 ≤ R := Finset.sum_nonneg fun i _ => div_nonneg (abs_nonneg _) (hn i).le
  -- the density is above a number on the places that are left
  obtain ⟨z₀, -, zmin⟩ := (isCompact_Icc (a := -R) (b := R)).exists_isMinOn ⟨0, by linarith, R0⟩
    L.continuous_φ.continuousOn
  set f₀ := L.φ z₀
  have f00 : 0 < f₀ := L.φ_pos z₀
  obtain ⟨iₘ, hiₘ, nmin⟩ := Finset.exists_min_image B n ⟨i₀, hi₀⟩
  set d₀ := ca * (f₀ * (eh * (1 / M₀))) with hd₀
  have M00 : 0 < M₀ := exp_pos _
  have d00 : 0 < d₀ := by positivity
  set κ := k * (n iₘ * d₀) with hκ
  have κ0 : 0 < κ := by have := hn iₘ; positivity
  obtain ⟨C₅, h5⟩ := best_far N0.le (half_pos κ0)
  set T := 2 * (C₁ + N * C₃ + (2 * N + N₁ + N₂) * -log e + C₅ - b) / κ with hT
  refine ⟨e, he.1, M₀ + |x i₀| + |y i₀| + M₀ * R, T, fun p hp hb => ?_⟩
  obtain ⟨s1, s2, tp⟩ := hp
  have up := above p ⟨s1, s2, tp⟩
  have fr := four p.2.2.2.2 tp p.1 p.2.1 p.2.2.1 p.2.2.2.1 s1 s2
  set z₁ : I → ℝ := fun i => (x i - p.1) / p.2.1 with hz₁
  set z₂ : I → ℝ := fun i => (y i - p.2.2.1) / p.2.2.2.1 with hz₂
  set W := ∑ i ∈ B, n i * (|z₁ i| + |z₂ i|) with hW
  have Wn : ∀ i ∈ B, n i * (|z₁ i| + |z₂ i|) ≤ W := fun i hi =>
    Finset.single_le_sum (f := fun i => n i * (|z₁ i| + |z₂ i|))
      (fun i _ => mul_nonneg (hn i).le (by positivity)) hi
  have W0 : 0 ≤ W := Finset.sum_nonneg fun i _ => mul_nonneg (hn i).le (by positivity)
  have m0 : 0 < min p.2.1 p.2.2.2.1 := lt_min s1 s2
  -- the smaller scale spreads the places
  have Ws : c / min p.2.1 p.2.2.2.1 ≤ W := by
    have w1 : ∑ i ∈ B, n i * |z₁ i| ≤ W := Finset.sum_le_sum fun i _ =>
      mul_le_mul_of_nonneg_left (le_add_of_nonneg_right (abs_nonneg _)) (hn i).le
    have w2 : ∑ i ∈ B, n i * |z₂ i| ≤ W := Finset.sum_le_sum fun i _ =>
      mul_le_mul_of_nonneg_left (le_add_of_nonneg_left (abs_nonneg _)) (hn i).le
    rcases min_choice p.2.1 p.2.2.2.1 with h | h <;> rw [h]
    · exact (div_le_div_of_nonneg_right (min_le_left _ _) s1.le).trans ((sp1 p.1 p.2.1 s1).trans w1)
    · exact (div_le_div_of_nonneg_right (min_le_right _ _) s2.le).trans ((sp2 p.2.2.1 p.2.2.2.1 s2).trans w2)
  obtain ⟨sc1, sc2⟩ := scales N0.le N10 N20 s1 s2
  have main : b ≤ C₁ + C₂ + (N * lift (max (1 / p.2.1) (1 / p.2.2.2.1)) - N * (log p.2.1 + log p.2.2.2.1)
      - N₁ * log p.2.1 - N₂ * log p.2.2.2.1) - l * W := by linarith
  -- the scales are not small
  have low : e ≤ min p.2.1 p.2.2.2.1 := by
    by_contra h
    push Not at h
    have a := sc1 (h.le.trans he.2)
    have q := small _ ⟨m0, h⟩
    have r := mul_le_mul_of_nonneg_left Ws l0.le
    have r' : l * c / min p.2.1 p.2.2.2.1 = l * (c / min p.2.1 p.2.2.2.1) := by ring
    linarith
  have main2 := sc2 e he low
  have mx : 0 < max p.2.1 p.2.2.2.1 := lt_max_of_lt_left s1
  have lW := mul_nonneg l0.le W0
  have high : max p.2.1 p.2.2.2.1 ≤ M₀ := by
    rw [← log_le_iff_le_exp mx, le_div_iff₀ N0]; linarith
  have lmx : log e ≤ log (max p.2.1 p.2.2.2.1) :=
    log_le_log he.1 (low.trans ((min_le_left _ _).trans (le_max_left _ _)))
  have WW : W ≤ W₀ := by
    rw [hW₀, le_div_iff₀ l0]
    have := mul_le_mul_of_nonneg_left lmx N0.le
    linarith
  -- the places
  have zR : ∀ i ∈ B, |z₁ i| ≤ R ∧ |z₂ i| ≤ R := fun i hi => by
    have a := (Wn i hi).trans (WW.trans (le_abs_self W₀))
    have q : |W₀| / n i ≤ R := Finset.single_le_sum (f := fun i => |W₀| / n i)
      (fun i _ => div_nonneg (abs_nonneg _) (hn i).le) hi
    have r : |z₁ i| + |z₂ i| ≤ |W₀| / n i := by rw [le_div_iff₀ (hn i)]; linarith
    constructor <;> linarith [abs_nonneg (z₁ i), abs_nonneg (z₂ i)]
  have sM1 : p.2.1 ≤ M₀ := (le_max_left _ _).trans high
  have sM2 : p.2.2.2.1 ≤ M₀ := (le_max_right _ _).trans high
  have MR : 0 ≤ M₀ * R := by positivity
  refine ⟨⟨low.trans (min_le_left _ _), by linarith [abs_nonneg (x i₀), abs_nonneg (y i₀)]⟩,
    ⟨low.trans (min_le_right _ _), by linarith [abs_nonneg (x i₀), abs_nonneg (y i₀)]⟩, ?_, ?_, ?_⟩
  · have a : p.1 = x i₀ - p.2.1 * z₁ i₀ := by rw [hz₁]; field_simp; ring
    have : |p.2.1 * z₁ i₀| ≤ M₀ * R := by
      rw [abs_mul, abs_of_pos s1]; exact mul_le_mul sM1 (zR i₀ hi₀).1 (abs_nonneg _) M00.le
    calc |p.1| = |x i₀ - p.2.1 * z₁ i₀| := by rw [← a]
      _ ≤ |x i₀| + |p.2.1 * z₁ i₀| := abs_sub _ _
      _ ≤ _ := by linarith [abs_nonneg (y i₀)]
  · have a : p.2.2.1 = y i₀ - p.2.2.2.1 * z₂ i₀ := by rw [hz₂]; field_simp; ring
    have : |p.2.2.2.1 * z₂ i₀| ≤ M₀ * R := by
      rw [abs_mul, abs_of_pos s2]; exact mul_le_mul sM2 (zR i₀ hi₀).2 (abs_nonneg _) M00.le
    calc |p.2.2.1| = |y i₀ - p.2.2.2.1 * z₂ i₀| := by rw [← a]
      _ ≤ |y i₀| + |p.2.2.2.1 * z₂ i₀| := abs_sub _ _
      _ ≤ _ := by linarith [abs_nonneg (x i₀)]
  · -- the copula's number: some row is away from the line `u = v`
    obtain ⟨Q, QB, -, ⟨i₁, hi₁⟩, away⟩ := hv p.1 p.2.1 p.2.2.1 p.2.2.2.1 s1 s2
    have hi₁B := QB hi₁
    have t0 := J.far_nonneg _ tp
    set t := J.far p.2.2.2.2
    have dn : ∀ a a', 0 ≤ d a a' := fun a a' => le_trans (by positivity) (ap a a')
    have dd : d₀ ≤ d (z₁ i₁) (z₂ i₁) := by
      have a := away i₁ hi₁
      have q : 1 / M₀ ≤ max (1 / p.2.1) (1 / p.2.2.2.1) :=
        (one_div_le_one_div_of_le s1 sM1).trans (le_max_left _ _)
      have r : eh * (1 / M₀) ≤ |z₁ i₁ - z₂ i₁| := (mul_le_mul_of_nonneg_left q eh0.le).trans a
      -- the mean value theorem
      have mv : f₀ * |z₁ i₁ - z₂ i₁| ≤ |L.F (z₁ i₁) - L.F (z₂ i₁)| := by
        have one : ∀ a a', a ∈ Icc (-R) R → a' ∈ Icc (-R) R → a < a' → f₀ * (a' - a) ≤ L.F a' - L.F a := by
          intro a a' ha ha' lt
          obtain ⟨z, hz, eq⟩ := exists_hasDerivAt_eq_slope L.F L.φ lt L.continuous_F.continuousOn
            fun u _ => L.hasDeriv_F u
          have := zmin (show z ∈ Icc (-R) R from ⟨ha.1.trans hz.1.le, hz.2.le.trans ha'.2⟩)
          rw [eq_div_iff (by linarith)] at eq
          rw [← eq]; exact mul_le_mul_of_nonneg_right this (by linarith)
        have m1 := abs_le.mp (zR i₁ hi₁B).1
        have m2 := abs_le.mp (zR i₁ hi₁B).2
        rcases lt_trichotomy (z₁ i₁) (z₂ i₁) with h | h | h
        · have := one _ _ m1 m2 h
          rw [abs_sub_comm, abs_of_pos (by linarith), abs_sub_comm, abs_of_pos (sub_pos.mpr (L.F_mono h))]
          exact this
        · rw [h]; simp
        · have := one _ _ m2 m1 h
          rw [abs_of_pos (by linarith), abs_of_pos (sub_pos.mpr (L.F_mono h))]; exact this
      calc d₀ ≤ ca * (f₀ * |z₁ i₁ - z₂ i₁|) :=
            mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left r f00.le) ca0.le
        _ ≤ ca * |L.F (z₁ i₁) - L.F (z₂ i₁)| := mul_le_mul_of_nonneg_left mv ca0.le
        _ ≤ _ := ap _ _
    -- all rows
    have all : ∑ i ∈ B, n i * (log (1 + t) - k * t * d (z₁ i) (z₂ i) + log (weightOf L E (z₁ i) (z₂ i)))
        ≤ N * log (1 + t) + N * C₃ - κ * t := by
      have a : ∑ i ∈ B, n i * (log (1 + t) - k * t * d (z₁ i) (z₂ i) + log (weightOf L E (z₁ i) (z₂ i)))
          ≤ ∑ i ∈ B, (n i * (log (1 + t) + C₃) - k * t * (n i * d (z₁ i) (z₂ i))) := by
        refine Finset.sum_le_sum fun i _ => ?_
        have q := w3 (z₁ i) (z₂ i)
        have q' : log (weightOf L E (z₁ i) (z₂ i)) ≤ C₃ := by
          have : 0 ≤ k₃ * (|z₁ i| + |z₂ i|) := by positivity
          linarith
        have := mul_le_mul_of_nonneg_left q' (hn i).le
        linarith
      rw [Finset.sum_sub_distrib, ← Finset.sum_mul, ← Finset.mul_sum] at a
      have q : n iₘ * d₀ ≤ ∑ i ∈ B, n i * d (z₁ i) (z₂ i) :=
        (mul_le_mul (nmin i₁ hi₁B) dd d00.le (hn i₁).le).trans
          (Finset.single_le_sum (f := fun i => n i * d (z₁ i) (z₂ i))
            (fun i _ => mul_nonneg (hn i).le (dn _ _)) hi₁B)
      have r := mul_le_mul_of_nonneg_left q (mul_nonneg k0.le t0)
      have : κ * t = k * t * (n iₘ * d₀) := by rw [hκ]; ring
      rw [this]
      linarith
    have l1 : log e ≤ log p.2.1 := log_le_log he.1 (low.trans (min_le_left _ _))
    have l2 : log e ≤ log p.2.2.2.1 := log_le_log he.1 (low.trans (min_le_right _ _))
    have a1 := mul_le_mul_of_nonneg_left (add_le_add l1 l2) N0.le
    have a2 := mul_le_mul_of_nonneg_left l1 N10
    have a3 := mul_le_mul_of_nonneg_left l2 N20
    have five := h5 t t0 1 one_pos
    have l3 : lift 1 = 0 := by simp [lift]
    rw [l3, mul_zero, add_zero, mul_one] at five
    rw [hT, le_div_iff₀ κ0]
    linarith

/-- **Theorem 14** of copulas.rst for any copula with the bounds of steps 2 and 3: if the rows seen in
both series on any one line of the plane of the two ages weigh less than half of all seen in both, there is
a best answer over the margins and the copula together. -/
theorem Joint.best (J : Joint L d E) {one two : I → Score} (h1 : ∀ i, (one i).Legal)
    (h2 : ∀ i, (two i).Legal) {n : I → ℝ} (hn : ∀ i, 0 < n i)
    (line : ∀ Q ⊆ bothRows one two, OnLine (fun i => spot (one i)) (fun i => spot (two i)) Q →
      2 * ∑ i ∈ Q, n i < ∑ i ∈ bothRows one two, n i) :
    ∃ p ∈ J.Dom, ∀ q ∈ J.Dom, J.ell one two n q ≤ J.ell one two n p := by
  obtain ⟨t₀, ht₀⟩ := J.some
  have p₀ : ((0, 1, 0, 1, t₀) : Par) ∈ J.Dom := ⟨one_pos, one_pos, ht₀⟩
  obtain ⟨e, e0, M, T, hb⟩ := J.bounds h1 h2 hn line (J.ell one two n (0, 1, 0, 1, t₀))
  let K : Set Par := Icc (-M) M ×ˢ Icc e M ×ˢ Icc (-M) M ×ˢ Icc e M ×ˢ {t | t ∈ J.Θ ∧ J.far t ≤ T}
  have cK : IsCompact K := isCompact_Icc.prod (isCompact_Icc.prod (isCompact_Icc.prod
    (isCompact_Icc.prod (J.near_compact T))))
  have sK : K ⊆ J.Dom := fun p hp =>
    ⟨e0.trans_le hp.2.1.1, e0.trans_le hp.2.2.2.1.1, hp.2.2.2.2.1⟩
  have inK : ∀ p ∈ J.Dom, J.ell one two n (0, 1, 0, 1, t₀) ≤ J.ell one two n p → p ∈ K := fun p hp h => by
    obtain ⟨a, b, c, d, f⟩ := hb p hp h
    exact ⟨abs_le.mp c, a, abs_le.mp d, b, hp.2.2, f⟩
  obtain ⟨p, hp, best⟩ := cK.exists_isMaxOn ⟨_, inK _ p₀ le_rfl⟩ ((J.ell_cont h1 h2 n).mono sK)
  refine ⟨p, sK hp, fun q hq => ?_⟩
  rcases le_total (J.ell one two n (0, 1, 0, 1, t₀)) (J.ell one two n q) with h | h
  · exact best (inK q hq h)
  · exact h.trans (best (inK _ p₀ le_rfl))

end Surpyval.CopulasJoint

#print axioms Surpyval.CopulasJoint.Joint.best
