import SurpyvalProofs.SolvedManyPeaksFar
import SurpyvalProofs.SolvedManyPeaksWeibull

/-!
# Theorem 1 of the page, for the rows of a Weibull

`docs/proofs/solved_many_peaks.rst`. The method of `SolvedManyPeaksMethod.lean` on the curve `ℓ*` of the rows (`SolvedManyPeaksCeiling.highest`), with
the ceilings beyond the ends of Lemma 5 (`lowerCeiling`, `upperCeiling`), and on the pieces any that do what the page says that Theorem 1 needs
(`PieceCeiling`): they are not below the curve on the piece, and as pieces shrink to a shape they tend to no more than the larger of the curve there and
`B^∞`. Those of Lemma 1 do (`second_order_serves`).

* `weibull_right`: when the method stops, `L - ε ≤ H ≤ L`, and no member has a log-likelihood above `H + ε`.
* `weibull_ends`: it does not go on without end.
-/

open Real Set Filter Topology

namespace Surpyval.SolvedManyPeaksRight

open SolvedManyPeaksMethod SolvedManyPeaksCeiling SolvedManyPeaksBest SolvedManyPeaksBend SolvedManyPeaksWeibull SolvedManyPeaksStart SolvedManyPeaksFar

variable {rows : List Row}

/-- What Theorem 1 needs of the ceiling `U x y` of the piece from `x` to `y`. `best` is `B^∞`. -/
structure PieceCeiling (rows : List Row) (U : ℝ → ℝ → ℝ) (best : EReal) : Prop where
  above : ∀ x y b, 0 < x → x ≤ b → b ≤ y → highest rows b ≤ U x y
  tends : ∀ b M, 0 < b → highest rows b ≤ M → best ≤ M → ∀ η > 0, ∃ δ > 0, ∀ x y, 0 < x → x < y → b - δ < x → y < b + δ → U x y ≤ M + η

/-- `C` is large enough for Lemma 1 on the piece from `x` to `y`. -/
def Enough (f : ℝ → ℝ) (x y C : ℝ) : Prop := 0 ≤ C ∧ ∀ m ∈ Icc x y, ∀ b ∈ Icc x y, |f b - (f m + deriv f m * (b - m))| ≤ C / 2 * (b - m) ^ 2

/-- The least such `C`. -/
noncomputable def least (f : ℝ → ℝ) (x y : ℝ) : ℝ := sInf {C | Enough f x y C}

/-- The ceiling of Lemma 1 for every piece: with the slope of the curve, and the least `C` for the piece. -/
noncomputable def secondOrder (rows : List Row) (x y : ℝ) : ℝ := ceiling (highest rows) (deriv (highest rows)) (least (highest rows) x y) x y

lemma enough_below {f : ℝ → ℝ} {x y C : ℝ} (h : Enough f x y C) {x' y' : ℝ} (hx : x ≤ x') (hy : y' ≤ y) : Enough f x' y' C :=
  ⟨h.1, fun m hm b hb => h.2 m ⟨hx.trans hm.1, hm.2.trans hy⟩ b ⟨hx.trans hb.1, hb.2.trans hy⟩⟩

lemma least_enough {f : ℝ → ℝ} {x y : ℝ} (h : ∃ C, Enough f x y C) : Enough f x y (least f x y) := by
  refine ⟨le_csInf h fun C hC => hC.1, fun m hm b hb => ?_⟩
  rcases eq_or_ne b m with e | e
  · subst e; simp
  · have hp : 0 < (b - m) ^ 2 / 2 := by have := sub_ne_zero.mpr e; positivity
    have : |f b - (f m + deriv f m * (b - m))| / ((b - m) ^ 2 / 2) ≤ least f x y := le_csInf h fun C hC => by
      rw [div_le_iff₀ hp]; linarith [hC.2 m hm b hb]
    rw [div_le_iff₀ hp] at this; linarith

lemma least_le {f : ℝ → ℝ} {x y C : ℝ} (h : Enough f x y C) : least f x y ≤ C := csInf_le ⟨0, fun _ hC => hC.1⟩ h

/-- The slope of Lemma 1 is that of the curve. -/
lemma slope_is {f d : ℝ → ℝ} {b₀ B C m : ℝ} (hf : ∀ m ∈ Icc b₀ B, ∀ b ∈ Icc b₀ B, |f b - (f m + d m * (b - m))| ≤ C / 2 * (b - m) ^ 2) (hm : m ∈ Ioo b₀ B) :
    deriv f m = d m := by
  refine HasDerivAt.deriv (hasDerivAt_iff_isLittleO.mpr ?_)
  have h₁ : (fun b => f b - f m - (b - m) • d m) =O[𝓝 m] fun b => (b - m) ^ 2 := by
    refine Asymptotics.IsBigO.of_bound (C / 2) ?_
    filter_upwards [Icc_mem_nhds hm.1 hm.2] with b hb
    rw [Real.norm_eq_abs, Real.norm_eq_abs, abs_of_nonneg (sq_nonneg (b - m))]
    refine le_trans (le_of_eq ?_) (hf m ⟨hm.1.le, hm.2.le⟩ b hb)
    congr 1; rw [smul_eq_mul]; ring
  refine h₁.trans_isLittleO ?_
  have : (fun b : ℝ => (b - m) ^ 2) =o[𝓝 (m - m + m)] fun b => b - m := by
    rw [sub_self, zero_add]
    refine Asymptotics.isLittleO_of_tendsto (fun x hx => by simp [hx]) ?_
    have : Tendsto (fun b : ℝ => b - m) (𝓝 m) (𝓝 0) := by
      have : Continuous fun b : ℝ => b - m := by fun_prop
      simpa using this.tendsto m
    refine this.congr fun b => ?_
    rcases eq_or_ne (b - m) 0 with e | e
    · simp [e]
    · field_simp
  simpa using this

lemma some_enough (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {x y : ℝ} (hx : 0 < x) : ∃ C, Enough (highest rows) x y C := by
  obtain ⟨C, t, -, hC, hf⟩ := lemma1_holds h hD (half_pos hx) (B := y + 1)
  refine ⟨C, hC, fun m hm b hb => ?_⟩
  have := hf m ⟨by linarith [hm.1], by linarith [hm.2]⟩ b ⟨by linarith [hb.1], by linarith [hb.2]⟩
  rwa [slope_is hf ⟨by linarith [hm.1], by linarith [hm.2]⟩]

lemma highest_smooth (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) : ContinuousOn (highest rows) (Ioi 0) := fun b hb => by
  have hb : 0 < b := hb
  obtain ⟨C, t, -, -, hf⟩ := lemma1_holds h hD (half_pos hb) (B := b + 1)
  exact ((continuous_of_near hf).continuousAt (Icc_mem_nhds (by linarith) (by linarith))).continuousWithinAt

/-- **The ceilings of Lemma 1 do what Theorem 1 needs**, whatever `B^∞` is. -/
theorem second_order_serves (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) (best : EReal) : PieceCeiling rows (secondOrder rows) best where
  above := fun x y b hx hxb hby => by
    have hE := least_enough (some_enough h hD hx (y := y))
    rcases (hxb.trans hby).eq_or_lt with e | e
    · subst e
      obtain rfl := le_antisymm hby hxb
      simp [secondOrder, ceiling]
    · exact (ceiling_at (fun b hb => hE.2 _ ⟨by linarith, by linarith⟩ b hb) hE.1 e).1 b ⟨hxb, hby⟩
  tends := fun b M hb hM _ η hη => by
    obtain ⟨C, hC⟩ := some_enough h hD (half_pos hb) (y := b + 1)
    have hc := ((highest_smooth h hD).continuousAt (Ioi_mem_nhds hb)).eventually (gt_mem_nhds (show highest rows b < M + η / 2 by linarith))
    obtain ⟨e, he, hnear⟩ := Metric.eventually_nhds_iff.mp hc
    have hsq : 0 < η / 2 / (C + 1) := by have := hC.1; positivity
    refine ⟨min (min e (b / 2)) (min 1 (η / 2 / (C + 1))), lt_min (lt_min he (half_pos hb)) (lt_min one_pos hsq), fun x y hx hxy h₁ h₂ => ?_⟩
    set δ := min (min e (b / 2)) (min 1 (η / 2 / (C + 1))) with hδ
    have d₁ : δ ≤ e := (min_le_left _ _).trans (min_le_left _ _)
    have d₂ : δ ≤ b / 2 := (min_le_left _ _).trans (min_le_right _ _)
    have d₃ : δ ≤ 1 := (min_le_right _ _).trans (min_le_left _ _)
    have d₄ : δ ≤ η / 2 / (C + 1) := (min_le_right _ _).trans (min_le_right _ _)
    have hE' : Enough (highest rows) x y C := enough_below hC (by linarith) (by linarith)
    have hE := least_enough ⟨C, hE'⟩
    refine ((ceiling_at (fun b hb => hE.2 _ ⟨by linarith, by linarith⟩ b hb) hE.1 hxy).2 (M + η / 2) fun z hz =>
      (hnear (by rw [Real.dist_eq, abs_lt]; constructor <;> linarith [hz.1, hz.2])).le).trans ?_
    have w₀ : 0 < (y - x) / 2 := by linarith
    have w₁ : (y - x) / 2 ≤ δ := by linarith
    have : least (highest rows) x y * ((y - x) / 2) ^ 2 ≤ η / 2 := by
      calc _ ≤ C * ((y - x) / 2) ^ 2 := mul_le_mul_of_nonneg_right (least_le hE') (sq_nonneg _)
        _ ≤ (C + 1) * ((y - x) / 2 * 1) := by
          have : ((y - x) / 2) ^ 2 ≤ (y - x) / 2 * 1 := by rw [sq]; exact mul_le_mul_of_nonneg_left (w₁.trans d₃) w₀.le
          have := hC.1
          exact mul_le_mul (by linarith) (by assumption) (sq_nonneg _) (by linarith)
        _ ≤ (C + 1) * (η / 2 / (C + 1)) := by
          have := hC.1
          exact mul_le_mul_of_nonneg_left (by linarith) (by linarith)
        _ = η / 2 := by have := hC.1; field_simp
    linarith

/-- The curve of the rows, with these ceilings and those of Lemma 5, is one for which the method is right and ends. -/
theorem rows_ceilings (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {U : ℝ → ℝ → ℝ} {best : EReal} (hU : PieceCeiling rows U best) :
    Ceilings (highest rows) U (lowerCeiling rows) (upperCeiling rows) best where
  smooth := highest_smooth h hD
  above := hU.above
  tends := hU.tends
  above₀ := fun _ _ hb hbv => lower_above h hb hbv
  above₁ := fun _ _ hv hvb => upper_above h hv hvb
  tends₀ := (lower_tends h hD).1
  tends₁ := (upper_tends h hD).1
  some₀ := (lower_tends h hD).2
  some₁ := (upper_tends h hD).2

/-- The log-likelihoods of all members. -/
def values (rows : List Row) : Set ℝ := {V | ∃ alpha b, 0 < alpha ∧ 0 < b ∧ V = logLik rows alpha b}

/-- `L` is the least upper bound of the log-likelihood and of `ℓ*`. -/
lemma same_bound (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {L : ℝ} : IsLUB (highest rows '' Ioi 0) L ↔ IsLUB (values rows) L := by
  suffices e : upperBounds (highest rows '' Ioi 0) = upperBounds (values rows) by unfold IsLUB; rw [e]
  ext M
  constructor
  · rintro hM _ ⟨alpha, b, ha, hb, rfl⟩
    exact (logLik_le_highest h hD ha hb).trans (hM ⟨b, hb, rfl⟩)
  · rintro hM _ ⟨b, hb, rfl⟩
    exact highest_le' fun alpha ha => hM ⟨alpha, b, ha, hb, rfl⟩

/-- The likelihood is bounded: `L` is a number. -/
theorem weibull_bounded (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) : ∃ L, IsLUB (values rows) L := by
  have hc := rows_ceilings h hD (second_order_serves h hD ⊥)
  exact ⟨_, (same_bound h hD).mp (isLUB_csSup ⟨_, 1, mem_Ioi.mpr one_pos, rfl⟩ (curve_bounded hc))⟩

/-- A limit of the likelihood along any members is not above `L`: so `B^∞ ≤ L`. -/
lemma limit_le {L : ℝ} (hL : IsLUB (values rows) L) {X : Type*} {F : Filter X} [F.NeBot] {alpha b : X → ℝ} (ha : ∀ i, 0 < alpha i) (hb : ∀ i, 0 < b i)
    {A : EReal} (hA : Tendsto (fun i => ((logLik rows (alpha i) (b i) : ℝ) : EReal)) F (𝓝 A)) : A ≤ L :=
  le_of_tendsto hA (Eventually.of_forall fun i => EReal.coe_le_coe_iff.mpr (hL.1 ⟨_, _, ha i, hb i, rfl⟩))

variable {U : ℝ → ℝ → ℝ} {best : EReal} {L ε : ℝ}

/-- **Theorem 1** of solved_many_peaks.rst for the rows of a Weibull with (D), that the method is right: when it stops, `L - ε ≤ H ≤ L`, and no member has
a log-likelihood above `H + ε`. -/
theorem weibull_right (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) (hU : PieceCeiling rows U best) (hL : IsLUB (values rows) L) (hbest : best ≤ L)
    (hε : 0 < ε) {s t : State} (hs : Begins (highest rows) best s) (hgo : Relation.ReflTransGen (Goes (highest rows) U (lowerCeiling rows) (upperCeiling rows) ε) s t)
    {H : ℝ} (hlook : Looked (highest rows) t H) (hstop : Stops U (lowerCeiling rows) (upperCeiling rows) ε t H) :
    L - ε ≤ H ∧ H ≤ L ∧ ∀ alpha b, 0 < alpha → 0 < b → logLik rows alpha b ≤ H + ε := by
  obtain ⟨h₁, h₂, h₃⟩ := method_right (rows_ceilings h hD hU) ((same_bound h hD).mpr hL) hbest hs hgo hlook hε hstop
  exact ⟨h₂, h₃, fun alpha b ha hb => (logLik_le_highest h hD ha hb).trans (h₁ b hb)⟩

/-- **Theorem 1** of solved_many_peaks.rst for the rows of a Weibull with (D), that the method stops: for every `ε > 0` there is no way for it to go on
without end, however the values that raise `H` besides are chosen. -/
theorem weibull_ends (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) (hU : PieceCeiling rows U best) (hL : IsLUB (values rows) L) (hbest : best ≤ L) (hε : 0 < ε) :
    ¬∃ s : ℕ → State, Begins (highest rows) best (s 0) ∧ ∀ n, Goes (highest rows) U (lowerCeiling rows) (upperCeiling rows) ε (s n) (s (n + 1)) :=
  method_ends (rows_ceilings h hD hU) ((same_bound h hD).mpr hL) hbest hε

end Surpyval.SolvedManyPeaksRight

#print axioms Surpyval.SolvedManyPeaksRight.second_order_serves
#print axioms Surpyval.SolvedManyPeaksRight.weibull_bounded
#print axioms Surpyval.SolvedManyPeaksRight.weibull_right
#print axioms Surpyval.SolvedManyPeaksRight.weibull_ends
