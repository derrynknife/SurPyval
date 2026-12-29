import SurpyvalProofs.LargerFamiliesPlace
import SurpyvalProofs.LargerFamiliesNoneOf

/-!
Theorems 1, 2, 4 and 5 of quick_shapes.rst: what shows that no member that the level allows has more than a number for the log of the chance to be alive at
an age, or of the chance to have failed; the same for the quantiles; and that the members with one shape that the level allows leave no value out.
-/

open Real Set MeasureTheory Filter Topology
open Surpyval.LargerFamiliesRows Surpyval.LargerFamiliesOneAge Surpyval.LargerFamiliesLaws Surpyval.LargerFamiliesOneSided Surpyval.LargerFamiliesPlace
open Surpyval.LargerFamiliesGamma Surpyval.LargerFamiliesExpoShape Surpyval.LargerFamiliesGammaLimits Surpyval.LargerFamiliesNoneOf

namespace Surpyval.QuickShapesBounds

/-- The chance to be alive at the age whose log is `t`, under the density `g` of the log of the age. -/
noncomputable def alive (g : ℝ → ℝ) (t : ℝ) : ℝ := ∫ y in Ici t, g y

/-- The chance to have failed by then. -/
noncomputable def failed (g : ℝ → ℝ) (t : ℝ) : ℝ := ∫ y in Iic t, g y

/-- The region: the members that are at least as likely as the level `h`. -/
def Region (M : Set (ℝ → ℝ)) (rows : List Row) (h : ℝ) : Set (ℝ → ℝ) := {g | g ∈ M ∧ h ≤ logLik rows g}

variable {M : Set (ℝ → ℝ)} {rows : List Row} {g : ℝ → ℝ} {h m t T C : ℝ}

/-- One more unit of the weight `m`, still running at `t`. -/
def withAlive (t m : ℝ) (rows : List Row) : List Row := ⟨.running t, m⟩ :: rows

/-- One more unit of the weight `m`, found failed at `t`. -/
def withFailed (t m : ℝ) (rows : List Row) : List Row := ⟨.failedBy t, m⟩ :: rows

lemma logLik_withAlive (g : ℝ → ℝ) : logLik (withAlive t m rows) g = logLik rows g + m * log (alive g t) := by
  simp only [logLik, withAlive, List.map_cons, List.sum_cons]; rw [add_comm]; rfl

lemma logLik_withFailed (g : ℝ → ℝ) : logLik (withFailed t m rows) g = logLik rows g + m * log (failed g t) := by
  simp only [logLik, withFailed, List.map_cons, List.sum_cons]; rw [add_comm]; rfl

/-! ## Theorem 1 -/

/-- **Theorem 1** of quick_shapes.rst. If no member has a log-likelihood above `C` on the rows and one more, a unit of the weight `m` still running at `t`,
then no member that the level allows has a log of the chance to be alive at `t` above `(C - h) / m`. -/
theorem families_alive_le (hm : 0 < m) (hC : ∀ g ∈ M, logLik (withAlive t m rows) g ≤ C) (hg : g ∈ Region M rows h) :
    log (alive g t) ≤ (C - h) / m := by
  have := hC g hg.1
  rw [logLik_withAlive] at this
  rw [le_div_iff₀ hm]; linarith [hg.2]

/-- **Theorem 1**, with "found failed at" for "still running at". -/
theorem families_failed_le (hm : 0 < m) (hC : ∀ g ∈ M, logLik (withFailed t m rows) g ≤ C) (hg : g ∈ Region M rows h) :
    log (failed g t) ≤ (C - h) / m := by
  have := hC g hg.1
  rw [logLik_withFailed] at this
  rw [le_div_iff₀ hm]; linarith [hg.2]

/-- Where `C` is no more than is needed: a member at the level that is the best one for the new rows has the end itself. -/
theorem families_alive_end (hm : 0 < m) (hh : logLik rows g = h) (hb : IsBest M (withAlive t m rows) g) {f : ℝ → ℝ}
    (hf : f ∈ Region M rows h) : log (alive f t) ≤ log (alive g t) := by
  have := families_alive_le hm hb.2 hf
  rw [logLik_withAlive, hh, add_sub_cancel_left, mul_div_cancel_left₀ _ hm.ne'] at this
  exact this

theorem families_failed_end (hm : 0 < m) (hh : logLik rows g = h) (hb : IsBest M (withFailed t m rows) g) {f : ℝ → ℝ}
    (hf : f ∈ Region M rows h) : log (failed f t) ≤ log (failed g t) := by
  have := families_failed_le hm hb.2 hf
  rw [logLik_withFailed, hh, add_sub_cancel_left, mul_div_cancel_left₀ _ hm.ne'] at this
  exact this

/-! ## Theorem 2 -/

/-- **Theorem 2** of quick_shapes.rst (shapes in parts), for any number `ψ` of a member. Let the members be covered by parts (`j` runs over any set), and for
each let there be an `m j ≥ 0` for which no member of the part has `ℓ + m ψ ≥ h + m T`. Then no member that the level allows has `ψ ≥ T`. -/
theorem families_in_parts {ι : Type*} {A : ι → Set (ℝ → ℝ)} (cover : ∀ g ∈ M, ∃ j, g ∈ A j) {ms : ι → ℝ} (hm : ∀ j, 0 ≤ ms j) (ψ : (ℝ → ℝ) → ℝ)
    (none : ∀ j, ∀ g ∈ M, g ∈ A j → logLik rows g + ms j * ψ g < h + ms j * T) (hg : g ∈ Region M rows h) : ψ g < T := by
  obtain ⟨j, hj⟩ := cover g hg.1
  by_contra! hT
  have := none j g hg.1 hj
  have := mul_le_mul_of_nonneg_left hT (hm j)
  linarith [hg.2]

/-- **Theorem 2** as it is used: with a number `C j` that no member of the part is above on the rows and one more, still running at `t`. -/
theorem families_alive_lt {ι : Type*} {A : ι → Set (ℝ → ℝ)} (cover : ∀ g ∈ M, ∃ j, g ∈ A j) {ms C : ι → ℝ} (hm : ∀ j, 0 ≤ ms j)
    (hC : ∀ j, ∀ g ∈ M, g ∈ A j → logLik (withAlive t (ms j) rows) g ≤ C j) (hT : ∀ j, C j < h + ms j * T) (hg : g ∈ Region M rows h) :
    log (alive g t) < T :=
  families_in_parts cover hm (fun g => log (alive g t)) (fun j g hgM hj => by rw [← logLik_withAlive]; exact (hC j g hgM hj).trans_lt (hT j)) hg

theorem families_failed_lt {ι : Type*} {A : ι → Set (ℝ → ℝ)} (cover : ∀ g ∈ M, ∃ j, g ∈ A j) {ms C : ι → ℝ} (hm : ∀ j, 0 ≤ ms j)
    (hC : ∀ j, ∀ g ∈ M, g ∈ A j → logLik (withFailed t (ms j) rows) g ≤ C j) (hT : ∀ j, C j < h + ms j * T) (hg : g ∈ Region M rows h) :
    log (failed g t) < T :=
  families_in_parts cover hm (fun g => log (failed g t)) (fun j g hgM hj => by rw [← logLik_withFailed]; exact (hC j g hgM hj).trans_lt (hT j)) hg

/-- The small shapes as one part (the GeneralizedGamma with `Q > 0`): where the best power law `P'` of the new rows is below `h + m T` there, and `k` is as
Theorem 7 of larger_families.rst asks, no member with that shape is at `h + m T`. -/
theorem ggamma_small_part {new : List Row} {c r lam C k H : ℝ} (L : LastLaw new c r lam)
    (hs : Small new c r lam eulerMascheroniConstant 1 (exp (-1)) C k) (hH : logLik new (powerLaw c r) < H) {ρ : ℝ} (hρ : 0 < ρ) (a : ℝ) :
    logLik new (ggamma (a / ρ) (√k / ρ) (1 / √k)) < H :=
  (ggamma_small_below L hs hρ a).trans hH

/-- The same for the ExpoWeibull with Theorem 12. -/
theorem expow_small_part {new : List Row} {c r lam C k H : ℝ} (L : LastLaw new c r lam)
    (hs : Small new c r lam 0 2 (2 * exp (-(1 / 2))) C k) (hH : logLik new (powerLaw c r) < H) {ρ : ℝ} (hρ : 0 < ρ) (a : ℝ) :
    logLik new (placed (efamily.dens k) ρ a) < H :=
  (expow_small_below L hs hρ a).trans hH

/-! ## Theorem 4 -/

lemma alive_eq (hM : Laws M) (hg : g ∈ M) (t : ℝ) : alive g t = 1 - failed g t := chance_after (hM.integrable g hg) (hM.one g hg) t

/-- The chance to have failed rises strictly. -/
lemma failed_strictMono (hM : Laws M) (hg : g ∈ M) : StrictMono (failed g) := by
  intro x y hxy
  have hi := hM.integrable g hg
  have h1 := setIntegral_union (Iic_disjoint_Ioc le_rfl) measurableSet_Ioc (hi.integrableOn (s := Iic x)) (hi.integrableOn (s := Ioc x y))
  rw [Iic_union_Ioc_eq_Iic hxy.le] at h1
  have h2 := chance_pos (hM.pos g hg) hi hxy (S := Ioc x y) fun z hz => ⟨hz.1, hz.2.le⟩
  simp only [failed]; linarith

/-- Each share is reached at one age: the quantile. -/
theorem families_quantile (hc : LogConcaveLaws M) (hM : Laws M) (hg : g ∈ M) {p : ℝ} (hp : 0 < p) (hp1 : p < 1) : ∃! q, failed g q = p := by
  obtain ⟨ψ, law, -⟩ := hc g hg
  have up : Tendsto (failed g) atTop (𝓝 1) := law.high
  have down : Tendsto (failed g) atBot (𝓝 0) := law.low
  have cont : Continuous (failed g) := continuous_iff_continuousAt.2 fun z => (law.density z).continuousAt
  obtain ⟨a, ha⟩ := (down.eventually_lt_const hp).exists
  obtain ⟨b, hb⟩ := (up.eventually_const_lt hp1).exists
  have hab : a ≤ b := (failed_strictMono hM hg).le_iff_le.1 (ha.trans hb).le
  obtain ⟨q, -, hq⟩ := intermediate_value_Icc hab cont.continuousOn ⟨ha.le, hb.le⟩
  exact ⟨q, hq, fun q' hq' => (failed_strictMono hM hg).injective (hq'.trans hq.symm)⟩

/-- **Theorem 4** of quick_shapes.rst: if no member that the level allows has a chance to be alive at `t` of `1 - p` or more, the age by which the share `p`
has failed is before `t` in all of them. -/
theorem families_quantile_lt (hM : Laws M) {p : ℝ} (hno : ∀ g ∈ Region M rows h, alive g t < 1 - p) (hg : g ∈ Region M rows h) {q : ℝ}
    (hq : failed g q = p) : q < t := by
  have := hno g hg
  rw [alive_eq hM hg.1] at this
  exact (failed_strictMono hM hg.1).lt_iff_lt.1 (by linarith)

/-- **Theorem 4**, the other end: if none has a chance to have failed by `t` of `p` or more, that age is after `t` in all. -/
theorem families_quantile_gt (hM : Laws M) {p : ℝ} (hno : ∀ g ∈ Region M rows h, failed g t < p) (hg : g ∈ Region M rows h) {q : ℝ}
    (hq : failed g q = p) : t < q :=
  (failed_strictMono hM hg.1).lt_iff_lt.1 (by linarith [hno g hg])

/-! ## Theorem 5 -/

/-- **Theorem 5** of quick_shapes.rst. Let two members that the level allows have the same shape (`d` is the law of that shape, unplaced). Then every value
between their chances to have failed by `t` is that of a member with that shape that the level allows. (And so it is with the chances to be alive,
which are 1 less these.) -/
theorem families_no_gap (hc : LogConcaveLaws M) (hM : Laws M) (hl : ∀ row ∈ rows, row.Legal) {d : ℝ → ℝ} (hd : d ∈ M) {p q : ℝ × ℝ} (hp : p ∈ Places)
    (hq : q ∈ Places) (h1 : h ≤ logLik rows (placed d p.1 p.2)) (h2 : h ≤ logLik rows (placed d q.1 q.2)) {x : ℝ}
    (hx : x ∈ uIcc (failed (placed d p.1 p.2) t) (failed (placed d q.1 q.2) t)) :
    ∃ w ∈ Places, placed d w.1 w.2 ∈ Region M rows h ∧ failed (placed d w.1 w.2) t = x := by
  obtain ⟨ψ, law, hψ⟩ := hc d hd
  have conc := (families_place_concave law hψ (fun _ => rfl) (hM.integrable d hd) (hM.one d hd) hl).1
  let w : ℝ → ℝ × ℝ := fun s => (1 - s) • p + s • q
  have inP : ∀ s ∈ Icc (0 : ℝ) 1, w s ∈ Places := fun s hs => convex_places hp hq (by linarith [hs.2]) hs.1 (by ring)
  have form : ∀ s ∈ Icc (0 : ℝ) 1, failed (placed d (w s).1 (w s).2) t = failed d ((w s).1 * t - (w s).2) := fun s hs =>
    upto_placed d (inP s hs) _ _
  have cw : Continuous w := by fun_prop
  have cont : ContinuousOn (fun s => failed (placed d (w s).1 (w s).2) t) (uIcc 0 1) := by
    rw [uIcc_of_le zero_le_one]
    have c1 : Continuous (failed d) := continuous_iff_continuousAt.2 fun z => (law.density z).continuousAt
    have c2 : Continuous fun s => failed d ((w s).1 * t - (w s).2) := c1.comp (((continuous_fst.comp cw).mul_const t).sub (continuous_snd.comp cw))
    exact c2.continuousOn.congr form
  have e0 : w 0 = p := by simp [w]
  have e1 : w 1 = q := by simp [w]
  have sub := intermediate_value_uIcc cont
  simp only [e0, e1] at sub
  obtain ⟨s, hs, hsx⟩ := sub hx
  rw [uIcc_of_le zero_le_one] at hs
  refine ⟨w s, inP s hs, ⟨hM.placed d hd _ _ (inP s hs), ?_⟩, hsx⟩
  have := conc.2 hp hq (show 0 ≤ 1 - s by linarith [hs.2]) hs.1 (by ring)
  simp only [smul_eq_mul] at this
  refine le_trans ?_ this
  have a1 := mul_le_mul_of_nonneg_left h1 (show 0 ≤ 1 - s by linarith [hs.2])
  have a2 := mul_le_mul_of_nonneg_left h2 hs.1
  linarith

/-- **Theorem 5** for the quantiles: every age between the ages by which the two have lost the share `u` is that of a member with the same shape that the level
allows. -/
theorem families_no_gap_quantile (hc : LogConcaveLaws M) (hM : Laws M) (hl : ∀ row ∈ rows, row.Legal) {d : ℝ → ℝ} (hd : d ∈ M) {p q : ℝ × ℝ}
    (hp : p ∈ Places) (hq : q ∈ Places) (h1 : h ≤ logLik rows (placed d p.1 p.2)) (h2 : h ≤ logLik rows (placed d q.1 q.2)) {x₁ x₂ x u : ℝ}
    (e1 : failed (placed d p.1 p.2) x₁ = u) (e2 : failed (placed d q.1 q.2) x₂ = u) (hx : x ∈ uIcc x₁ x₂) :
    ∃ w ∈ Places, placed d w.1 w.2 ∈ Region M rows h ∧ failed (placed d w.1 w.2) x = u := by
  have m1 := (failed_strictMono hM (hM.placed d hd _ p.2 hp)).monotone
  have m2 := (failed_strictMono hM (hM.placed d hd _ q.2 hq)).monotone
  refine families_no_gap hc hM hl hd hp hq h1 h2 (mem_uIcc.2 ?_)
  rcases mem_uIcc.1 hx with ⟨a, b⟩ | ⟨a, b⟩
  · exact Or.inr ⟨(m2 b).trans e2.le, e1.symm.le.trans (m1 a)⟩
  · exact Or.inl ⟨(m1 b).trans e1.le, e2.symm.le.trans (m2 a)⟩

end Surpyval.QuickShapesBounds

#print axioms Surpyval.QuickShapesBounds.families_alive_le
#print axioms Surpyval.QuickShapesBounds.families_failed_le
#print axioms Surpyval.QuickShapesBounds.families_in_parts
#print axioms Surpyval.QuickShapesBounds.families_quantile
#print axioms Surpyval.QuickShapesBounds.families_quantile_lt
#print axioms Surpyval.QuickShapesBounds.families_quantile_gt
#print axioms Surpyval.QuickShapesBounds.families_no_gap
#print axioms Surpyval.QuickShapesBounds.families_no_gap_quantile
