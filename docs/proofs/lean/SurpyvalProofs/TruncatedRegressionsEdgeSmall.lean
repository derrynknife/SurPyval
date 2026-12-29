import SurpyvalProofs.TruncatedRegressionsClimb
import SurpyvalProofs.TruncatedRegressionsHeld

/-!
# The smallest value's law with late entry: exactly when there is a best answer

Theorem 11 (a) of `docs/proofs/truncated_regressions.rst`, its sentence on an Exponential, and what Theorem 13 takes of it. Rows are exact failures and units still running, in windows without an
upper end. In the coordinates `(k, b)` with `log b` in the constant the log-likelihood goes on to `b = 0`, to the laws whose hazard is constant in `v`, if every unit came late.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.TruncatedRegressions

open GeneralLogConcave FirstPageClimb

/-! ## A concave function that falls in every direction, and may have an edge -/

section general
variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [FiniteDimensional ℝ E] {W : Set E} {G : E → ℝ}

/-- The points of `W` at which a concave function is at least `c` are a closed and bounded set, if (`up`) near a point of `W` it is not much higher than there, and near a point outside `W` below any
number, and (`falls`) it falls to minus infinity from `θ1` along every direction in which `W` runs off (`D` holds the directions of the points of `W`, and their limits). -/
lemma concave_level_compact (hG : ConcaveOn ℝ W G) {θ1 : E} (h1 : θ1 ∈ W) (up : ∀ θ0 Y, (θ0 ∈ W → G θ0 < Y) → ∀ᶠ θ in 𝓝 θ0, θ ∈ W → G θ < Y) {D : Set E} (hD : IsClosed D)
    (cone : ∀ θ ∈ W, ∀ r : ℝ, 0 ≤ r → r • θ ∈ D) (falls : ∀ d ∈ D, d ≠ 0 → Tendsto (fun t : ℝ => G (θ1 + t • d)) atTop atBot) (c : ℝ) : IsCompact {θ | θ ∈ W ∧ c ≤ G θ} := by
  rw [isCompact_iff_ultrafilter_le_nhds]
  intro U hU
  have mem : ∀ᶠ θ in (U : Filter E), θ ∈ W ∧ c ≤ G θ := le_principal_iff.1 hU
  rcases limit_or_far U with ⟨θ0, h0⟩ | ⟨far, d, hd, hlim⟩
  · have hW : θ0 ∈ W := by
      by_contra hn
      obtain ⟨θ, a, b⟩ := ((Eventually.filter_mono h0 (up θ0 c fun h => absurd h hn)).and mem).exists
      exact absurd b.2 (not_le.2 (a b.1))
    refine ⟨θ0, ⟨hW, ?_⟩, h0⟩
    by_contra hn
    obtain ⟨θ, a, b⟩ := ((Eventually.filter_mono h0 (up θ0 c fun _ => not_le.1 hn)).and mem).exists
    exact absurd b.2 (not_le.2 (a b.1))
  · exfalso
    have dD : d ∈ D := hD.mem_of_tendsto hlim (mem.mono fun θ hθ => cone θ hθ.1 _ (inv_nonneg.2 (norm_nonneg _)))
    have fl := falls d dD fun e => by simp [e] at hd
    set m := min c (G θ1) with hm
    obtain ⟨t, a, t0⟩ := ((fl.eventually_lt_atBot m).and (eventually_ge_atTop 0)).exists
    have p1 : Tendsto (fun θ : E => (1 - t * ‖θ‖⁻¹) • θ1 + (t * ‖θ‖⁻¹) • θ) U (𝓝 (θ1 + t • d)) := by
      have k0 : Tendsto (fun θ : E => t * ‖θ‖⁻¹) U (𝓝 (t * 0)) := (tendsto_inv_atTop_zero.comp far).const_mul t
      rw [mul_zero] at k0
      have k1 := ((k0.const_sub 1).smul_const θ1).add (hlim.const_smul t)
      simp only [sub_zero, one_smul, smul_smul] at k1
      exact k1
    have ev := p1.eventually (up (θ1 + t • d) m fun _ => a)
    obtain ⟨θ, b1, b2, b3⟩ := (ev.and (mem.and (far.eventually_ge_atTop (max 1 t)))).exists
    have f0 : 0 < ‖θ‖ := one_pos.trans_le ((le_max_left _ _).trans b3)
    have l0 : 0 ≤ t * ‖θ‖⁻¹ := mul_nonneg t0 (inv_nonneg.2 f0.le)
    have l1 : t * ‖θ‖⁻¹ ≤ 1 := by rw [mul_inv_le_iff₀ f0, one_mul]; exact (le_max_right _ _).trans b3
    have con := hG.2 h1 b2.1 (sub_nonneg.2 l1) l0 (sub_add_cancel 1 _)
    have g := hG.1 h1 b2.1 (sub_nonneg.2 l1) l0 (sub_add_cancel 1 _)
    have low : m ≤ (1 - t * ‖θ‖⁻¹) • G θ1 + (t * ‖θ‖⁻¹) • G θ := by
      simp only [smul_eq_mul]
      have := mul_le_mul_of_nonneg_left (min_le_right c (G θ1)) (sub_nonneg.2 l1)
      have := mul_le_mul_of_nonneg_left ((min_le_left c (G θ1)).trans b2.2) l0
      rw [← hm] at *; linarith
    exact absurd (low.trans con) (not_le.2 (b1 g))

omit [NormedSpace ℝ E] [FiniteDimensional ℝ E] in
/-- There is a highest point of the level set, and it is highest in `W`. -/
lemma highest_of_levels (up : ∀ θ0 Y, (θ0 ∈ W → G θ0 < Y) → ∀ᶠ θ in 𝓝 θ0, θ ∈ W → G θ < Y) {S : Set E} (hS : S ⊆ W) {θ1 : E} (h1 : θ1 ∈ S) (hK : IsCompact {θ | θ ∈ S ∧ G θ1 ≤ G θ}) :
    ∃ θ ∈ S, ∀ θ' ∈ S, G θ' ≤ G θ := by
  have u : UpperSemicontinuousOn G {θ | θ ∈ S ∧ G θ1 ≤ G θ} := fun θ hθ Y hY => by
    filter_upwards [(up θ Y fun _ => hY).filter_mono nhdsWithin_le_nhds, self_mem_nhdsWithin] with θ' a b using a (hS b.1)
  obtain ⟨θm, ⟨m1, m2⟩, hmax⟩ := u.exists_isMaxOn (⟨θ1, h1, le_rfl⟩ : {θ | θ ∈ S ∧ G θ1 ≤ G θ}.Nonempty) hK
  refine ⟨θm, m1, fun θ hθ => ?_⟩
  rcases le_total (G θ1) (G θ) with h | h
  · exact hmax (⟨hθ, h⟩ : θ ∈ {θ | θ ∈ S ∧ G θ1 ≤ G θ})
  · exact h.trans m2

end general

/-! ## The rows -/

/-- The last age at which the unit is known to have been alive (or failed). -/
noncomputable def lastAge (row : LineRow) : ℝ := match row.seen with | .at s => s | .within s _ => s.toReal

/-- 1 for an exact failure, 0 for a unit still running. -/
noncomputable def didFail (row : LineRow) : ℝ := match row.seen with | .at _ => 1 | .within _ _ => 0

/-- What a row adds: `μ + b s` for a failure, less the hazard run through. -/
noncomputable def ranRow (row : LineRow) (q : ℝ × ℝ) : ℝ := didFail row * (q.1 + q.2 * lastAge row) - hazIn q.1 q.2 row.l (lastAge row)

lemma last_facts {row : LineRow} (hr : row.Legal) (hsay : row.Says) (hf : Followed row) :
    row.l < lastAge row ∧ (didFail row = 0 ∨ didFail row = 1) ∧ (∀ μ b : ℝ, 0 < b → smallRow row μ b = ranRow row (μ, b)) ∧
      row.StartsInside ∧ (row.EndsInside ↔ didFail row = 1) ∧ (∀ t : ℝ, Agrees row t ↔ lastAge row ≤ t ∧ (didFail row = 1 → t ≤ lastAge row)) := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hr1, ⟨s, hs⟩ | ⟨s, hs⟩⟩ := hf
  · simp only at hr1 hs
    subst hr1 hs
    refine ⟨hr.2.1, Or.inr rfl, fun μ b _ => by simp [smallRow, ranRow, lastAge, didFail], trivial, by simp [LineRow.EndsInside, didFail], fun t => ?_⟩
    simp [Agrees, lastAge, didFail]
  · simp only at hr1 hs
    subst hr1 hs
    have hl : l < (s : EReal) := by simpa [LineRow.Says] using hsay
    refine ⟨by simpa [lastAge] using hl, Or.inl rfl, fun μ b hb => ?_, hl, by simp [LineRow.EndsInside, didFail], fun t => ?_⟩
    · simp only [smallRow, ranRow, lastAge, didFail, EReal.toReal_coe]
      rw [hazIn_eq hl hb]; simp
    · simp [Agrees, lastAge, didFail, hl]

lemma last_real {l : EReal} {s : ℝ} (h : l < s) (hl : l ≠ ⊥) : ∃ a : ℝ, l = a ∧ a < s := by
  induction l with
  | bot => exact absurd rfl hl
  | top => exact absurd h (not_lt.2 le_top)
  | coe a => exact ⟨a, rfl, EReal.coe_lt_coe_iff.1 h⟩

section rows
variable {ι : Type*} [Fintype ι] {p : ℕ} {rows : ι → LineRow} {x : ι → Fin p → ℝ}

/-- Where the log-likelihood is a number: `b > 0`, or `b = 0` if every unit came late. -/
def LateGoes (rows : ι → LineRow) (p : ℕ) : Set ((Fin p → ℝ) × ℝ) := {θ | 0 ≤ θ.2 ∧ (θ.2 = 0 → ∀ i, (rows i).l ≠ ⊥)}

/-- The log-likelihood in these coordinates; at `b = 0` the laws have the hazard `e^μ`, constant in `v`. -/
noncomputable def lateSum (rows : ι → LineRow) (x : ι → Fin p → ℝ) (θ : (Fin p → ℝ) × ℝ) : ℝ := ∑ i, (rows i).n * ranRow (rows i) (atRow (x i) θ)

omit [Fintype ι] in
lemma pos_late {θ : (Fin p → ℝ) × ℝ} (h : 0 < θ.2) : θ ∈ LateGoes rows p := ⟨h.le, fun e => absurd e h.ne'⟩

omit [Fintype ι] in
lemma lateGoes_convex : Convex ℝ (LateGoes rows p) := fun θ h θ' h' s t hs ht hst => by
  have a := mul_nonneg hs h.1
  have b := mul_nonneg ht h'.1
  refine ⟨by simp only [Prod.snd_add, Prod.smul_snd, smul_eq_mul]; linarith, fun e => ?_⟩
  simp only [Prod.snd_add, Prod.smul_snd, smul_eq_mul] at e
  rcases hs.eq_or_lt with hs | hs
  · have ht1 : t = 1 := by linarith
    refine h'.2 ?_
    rw [← hs, ht1] at e; linarith
  · refine h.2 ?_
    have : s * θ.2 = 0 := by linarith
    exact (mul_eq_zero.1 this).resolve_left hs.ne'

variable (hr : ∀ i, (rows i).Legal) (hsay : ∀ i, (rows i).Says) (hf : ∀ i, Followed (rows i))
include hr hsay hf

/-- For `b > 0` it is the log-likelihood. -/
lemma lateSum_eq {o : Fin p → ℝ} (ho : ∀ i, x i ⬝ᵥ o = 1) {θ : (Fin p → ℝ) × ℝ} (hθ : 0 < θ.2) : lateSum rows x θ = lawLik smallF smallDens rows x (outOfConstant o θ) := by
  rw [← smallSum_eq hr ho hθ]
  exact Finset.sum_congr rfl fun i _ => by rw [← (last_facts (hr i) (hsay i) (hf i)).2.2.1 _ _ (show 0 < (atRow (x i) θ).2 from hθ)]

lemma late_strict [Nonempty ι] (hrank : LawFullRank x) : StrictConcaveOn ℝ (LateGoes rows p) (lateSum rows x) := by
  refine ⟨lateGoes_convex, fun θ h θ' h' hne s t h0 h1 hst => ?_⟩
  have each : ∀ i, (atRow (x i) θ ≠ atRow (x i) θ' → s * ranRow (rows i) (atRow (x i) θ) + t * ranRow (rows i) (atRow (x i) θ') < ranRow (rows i) (atRow (x i) (s • θ + t • θ'))) ∧
      s * ranRow (rows i) (atRow (x i) θ) + t * ranRow (rows i) (atRow (x i) θ') ≤ ranRow (rows i) (atRow (x i) (s • θ + t • θ')) := fun i => by
    have hl := (last_facts (hr i) (hsay i) (hf i)).1
    -- the numbers of the shape at which the row is one
    obtain ⟨S, cv, m1, m2⟩ : ∃ S : Set ℝ, StrictConvexOn ℝ S (JE (rows i).l (lastAge (rows i))) ∧ θ.2 ∈ S ∧ θ'.2 ∈ S := by
      by_cases hb : (rows i).l = ⊥
      · have pos : ∀ {θ : (Fin p → ℝ) × ℝ}, θ ∈ LateGoes rows p → 0 < θ.2 := fun {θ} h => lt_of_le_of_ne h.1 fun e => h.2 e.symm i hb
        exact ⟨Ioi 0, JE_strict hl, pos h, pos h'⟩
      · obtain ⟨a, ha, has⟩ := last_real hl hb
        exact ⟨univ, by rw [ha]; exact J_convex has, mem_univ _, mem_univ _⟩
    have hz := hazard_strict cv
    have T := (lin_concave hz.1 (didFail (rows i)) (lastAge (rows i))).sub_strictConvexOn hz
    rw [atRow_mix]
    exact ⟨fun hn => T.2 (show (atRow (x i) θ).2 ∈ S from m1) (show (atRow (x i) θ').2 ∈ S from m2) hn h0 h1 hst,
      T.concaveOn.2 (show (atRow (x i) θ).2 ∈ S from m1) (show (atRow (x i) θ').2 ∈ S from m2) h0.le h1.le hst⟩
  obtain ⟨i0, hi0⟩ := rows_differ hrank hne
  simp only [lateSum, smul_eq_mul, Finset.mul_sum]
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_lt_sum (fun i _ => ?_) ⟨i0, Finset.mem_univ _, ?_⟩
  · nlinarith [mul_le_mul_of_nonneg_left (each i).2 (hr i).1.le]
  · nlinarith [mul_lt_mul_of_pos_left ((each i0).1 hi0) (hr i0).1]

omit [Fintype ι] in
/-- The rows are continuous where they are numbers. -/
lemma ranRow_continuousAt (i : ι) {θ : (Fin p → ℝ) × ℝ} (h : (rows i).l = ⊥ → 0 < θ.2) : ContinuousAt (fun θ => ranRow (rows i) (atRow (x i) θ)) θ := by
  have hl := (last_facts (hr i) (hsay i) (hf i)).1
  have k : ContinuousAt (fun q : ℝ × ℝ => ranRow (rows i) q) (atRow (x i) θ) := by
    have c1 : Continuous fun q : ℝ × ℝ => didFail (rows i) * (q.1 + q.2 * lastAge (rows i)) := by fun_prop
    refine c1.continuousAt.sub ?_
    have c2 : ContinuousAt (JE (rows i).l (lastAge (rows i))) (atRow (x i) θ).2 := by
      by_cases hb : (rows i).l = ⊥
      · exact (JE_slope hl (h hb)).continuousAt
      · obtain ⟨a, ha, has⟩ := last_real hl hb
        rw [ha]; exact (J_continuous has).continuousAt
    exact (continuousAt_fst.add (ContinuousAt.comp (g := JE (rows i).l (lastAge (rows i))) c2 continuousAt_snd)).rexp
  exact ContinuousAt.comp (g := fun q : ℝ × ℝ => ranRow (rows i) q) k (param_continuous (x i)).continuousAt

/-- Towards the edge the log-likelihood falls to minus infinity if some unit was watched from the start, and is continuous if not. -/
lemma late_upper (θ0 : (Fin p → ℝ) × ℝ) {Y : ℝ} (hY : θ0 ∈ LateGoes rows p → lateSum rows x θ0 < Y) : ∀ᶠ θ in 𝓝 θ0, θ ∈ LateGoes rows p → lateSum rows x θ < Y := by
  classical
  rcases lt_trichotomy θ0.2 0 with h | h | h
  · filter_upwards [continuous_snd.continuousAt.eventually (gt_mem_nhds h)] with θ a b
    exact absurd b.1 (not_le.2 a)
  · by_cases hall : ∀ i, (rows i).l ≠ ⊥
    · have c : ContinuousAt (lateSum rows x) θ0 := tendsto_finsetSum _ fun i _ => (ranRow_continuousAt hr hsay hf i fun e => absurd e (hall i)).const_mul _
      filter_upwards [c.eventually (gt_mem_nhds (hY ⟨h.ge, fun _ => hall⟩))] with θ a _ using a
    · push Not at hall
      obtain ⟨j, hj⟩ := hall
      -- `u - e^u / b ≤ log b - 1`, and each row is at most a number
      have facts := fun i => last_facts (hr i) (hsay i) (hf i)
      have each : ∀ i, ∃ C : ℝ, ∀ᶠ θ in 𝓝 θ0, 0 < θ.2 → ranRow (rows i) (atRow (x i) θ) ≤ C := fun i => by
        have c : Continuous fun θ : (Fin p → ℝ) × ℝ => didFail (rows i) * ((atRow (x i) θ).1 + (atRow (x i) θ).2 * lastAge (rows i)) :=
          (by fun_prop : Continuous fun q : ℝ × ℝ => didFail (rows i) * (q.1 + q.2 * lastAge (rows i))).comp (param_continuous (x i))
        refine ⟨didFail (rows i) * ((atRow (x i) θ0).1 + (atRow (x i) θ0).2 * lastAge (rows i)) + 1, ?_⟩
        filter_upwards [c.continuousAt.eventually (gt_mem_nhds (lt_add_one _))] with θ a _
        have : 0 < hazIn (atRow (x i) θ).1 (atRow (x i) θ).2 (rows i).l (lastAge (rows i)) := exp_pos _
        show _ - _ ≤ _
        linarith
      choose C hC using each
      have nj := (hr j).1
      set S := ∑ i ∈ Finset.univ.erase j, (rows i).n * C i with hS
      -- the unit from the start
      have cz : Continuous fun θ : (Fin p → ℝ) × ℝ => (atRow (x j) θ).1 + (atRow (x j) θ).2 * lastAge (rows j) :=
        (by fun_prop : Continuous fun q : ℝ × ℝ => q.1 + q.2 * lastAge (rows j)).comp (param_continuous (x j))
      set z0 := (atRow (x j) θ0).1 + (atRow (x j) θ0).2 * lastAge (rows j) with hz0
      set K := |z0| + 1 - (Y - S) / (rows j).n + 1 with hK
      have small : ∀ᶠ θ : (Fin p → ℝ) × ℝ in 𝓝 θ0, θ.2 < exp (z0 - 1) / (|K| + 1) :=
        continuous_snd.continuousAt.eventually (gt_mem_nhds (by rw [h]; positivity))
      filter_upwards [eventually_all.2 hC, small, cz.continuousAt.eventually (gt_mem_nhds (lt_add_one z0)), cz.continuousAt.eventually (lt_mem_nhds (sub_one_lt z0))] with θ a1 a2 a3 a4 a5
      have b0 : 0 < θ.2 := lt_of_le_of_ne a5.1 fun e => a5.2 e.symm j hj
      rw [lateSum, ← Finset.add_sum_erase _ _ (Finset.mem_univ j)]
      have k1 : ∑ i ∈ Finset.univ.erase j, (rows i).n * ranRow (rows i) (atRow (x i) θ) ≤ S := Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (a1 i b0) (hr i).1.le
      have k2 : ranRow (rows j) (atRow (x j) θ) ≤ |z0| + 1 - (|K| + 1) := by
        have hz : hazIn (atRow (x j) θ).1 (atRow (x j) θ).2 (rows j).l (lastAge (rows j)) = exp ((atRow (x j) θ).1 + (atRow (x j) θ).2 * lastAge (rows j)) / θ.2 := by
          rw [hj, hazIn, JE_bot, ← add_sub_assoc, exp_sub, show (atRow (x j) θ).2 = θ.2 from rfl, exp_log b0]
        have big : |K| + 1 ≤ exp ((atRow (x j) θ).1 + (atRow (x j) θ).2 * lastAge (rows j)) / θ.2 := by
          rw [le_div_iff₀ b0]
          rw [lt_div_iff₀ (by positivity)] at a2
          have := exp_lt_exp.2 a4; linarith
        have fz : didFail (rows j) * ((atRow (x j) θ).1 + (atRow (x j) θ).2 * lastAge (rows j)) ≤ |z0| + 1 := by
          have := le_abs_self z0; have := abs_nonneg z0
          rcases (facts j).2.1 with e | e <;> rw [e] <;> linarith
        simp only [ranRow]; rw [hz]; linarith
      have k3 := mul_le_mul_of_nonneg_left k2 nj.le
      have k4 : (rows j).n * (|z0| + 1 - (|K| + 1)) ≤ (rows j).n * (|z0| + 1 - K) - (rows j).n := by nlinarith [le_abs_self K]
      have k5 : (rows j).n * (|z0| + 1 - K) = Y - S - (rows j).n := by rw [hK]; field_simp; ring
      linarith
  · have c : ContinuousAt (lateSum rows x) θ0 := tendsto_finsetSum _ fun i _ => (ranRow_continuousAt hr hsay hf i fun _ => h).const_mul _
    filter_upwards [c.eventually (gt_mem_nhds (hY (pos_late h)))] with θ a _ using a

/-- Along a direction `d` in which the log hazard at the last age of some row grows, or falls for a failure, the log-likelihood falls to minus infinity. -/
lemma late_falls {θ d : (Fin p → ℝ) × ℝ} (h : 0 < θ.2) (hd : 0 ≤ d.2)
    (hi : ∃ i, 0 < zAt (x i) (lastAge (rows i)) d ∨ (didFail (rows i) = 1 ∧ zAt (x i) (lastAge (rows i)) d < 0)) : Tendsto (fun t : ℝ => lateSum rows x (θ + t • d)) atTop atBot := by
  classical
  have facts := fun i => last_facts (hr i) (hsay i) (hf i)
  have line : ∀ i v (t : ℝ), (atRow (x i) (θ + t • d)).1 + (atRow (x i) (θ + t • d)).2 * v = zAt (x i) v θ + t * zAt (x i) v d := fun i v t => by
    have : zAt (x i) v (θ + t • d) = zAt (x i) v θ + t * zAt (x i) v d := by rw [map_add, map_smul, smul_eq_mul]
    rw [← this, zAt_apply]; rfl
  -- a row whose log hazard grows falls to minus infinity
  have grows : ∀ i, 0 < zAt (x i) (lastAge (rows i)) d → Tendsto (fun t : ℝ => ranRow (rows i) (atRow (x i) (θ + t • d))) atTop atBot := fun i hp => by
    have hl := (facts i).1
    set s := lastAge (rows i)
    -- a stretch before `s` on which it grows
    obtain ⟨w, w1, w2, w3⟩ : ∃ w : ℝ, (rows i).l < w ∧ w < s ∧ 0 < zAt (x i) w d := by
      have c : Continuous fun w : ℝ => zAt (x i) w d := by simp only [zAt_apply]; fun_prop
      have e1 : ∀ᶠ w in 𝓝[<] s, 0 < zAt (x i) w d := (c.continuousAt.eventually (lt_mem_nhds hp)).filter_mono nhdsWithin_le_nhds
      have e2 : ∀ᶠ w : ℝ in 𝓝[<] s, (rows i).l < w := (continuous_coe_real_ereal.continuousAt.eventually (lt_mem_nhds hl)).filter_mono nhdsWithin_le_nhds
      obtain ⟨w, a, b, c⟩ := (e1.and (e2.and self_mem_nhdsWithin)).exists
      exact ⟨w, b, c, a⟩
    set g := zAt (x i) w d
    set K := exp (zAt (x i) w θ) * (s - w) with hK
    have K0 : 0 < K := mul_pos (exp_pos _) (sub_pos.2 w2)
    -- the hazard is at least that of the stretch
    have low : ∀ t : ℝ, 0 ≤ t → K * exp (t * g) ≤ hazIn (atRow (x i) (θ + t • d)).1 (atRow (x i) (θ + t • d)).2 (rows i).l s := fun t ht => by
      have b0 : 0 < (atRow (x i) (θ + t • d)).2 := by
        show 0 < (θ + t • d).2
        simp only [Prod.snd_add, Prod.smul_snd, smul_eq_mul]; exact add_pos_of_pos_of_nonneg h (mul_nonneg ht hd)
      set μ := (atRow (x i) (θ + t • d)).1
      set b := (atRow (x i) (θ + t • d)).2
      have a1 : hazIn μ b w s ≤ hazIn μ b (rows i).l s := by
        rw [hazIn_eq hl b0, hazIn_eq (EReal.coe_lt_coe_iff.2 w2) b0]
        have : cumE μ b (rows i).l ≤ cumE μ b w := by
          by_cases hb : (rows i).l = ⊥
          · rw [hb, cumE_bot, cumE_coe]; positivity
          · obtain ⟨a, ha, haw⟩ := last_real w1 hb
            rw [ha, cumE_coe, cumE_coe]
            exact div_le_div_of_nonneg_right (exp_le_exp.2 (by nlinarith)) b0.le
        linarith
      refine le_trans ?_ a1
      rw [← hazOver_eq w2]
      have a2 : ∫ _v in w..s, exp (μ + b * w) ≤ ∫ v in w..s, exp (μ + b * v) :=
        intervalIntegral.integral_mono_on w2.le (by simp) ((by fun_prop : Continuous fun v => exp (μ + b * v)).intervalIntegrable _ _) fun v hv =>
          exp_le_exp.2 (by nlinarith [hv.1, mul_le_mul_of_nonneg_left hv.1 b0.le])
      rw [intervalIntegral.integral_const, smul_eq_mul, line i w t, exp_add] at a2
      refine le_trans (le_of_eq ?_) a2
      rw [hK]; ring
    -- `A + t B - K e^(t g)` falls
    have fall : Tendsto (fun t : ℝ => |zAt (x i) s θ| + t * |zAt (x i) s d| - K * exp (t * g)) atTop atBot := by
      set B := |zAt (x i) s d|
      have B0 : 0 ≤ B := abs_nonneg _
      have k : Tendsto (fun t : ℝ => |zAt (x i) s θ| + -(t * 1)) atTop atBot := tendsto_atBot_add_const_left _ _ (tendsto_neg_atTop_atBot.comp (tendsto_id.atTop_mul_const one_pos))
      refine tendsto_atBot_mono' _ ?_ k
      -- from some point on `K e^(t g) ≥ t (B + 1)`
      have big : ∀ᶠ t : ℝ in atTop, 2 * (B + 1) / (K * g ^ 2) ≤ t := eventually_ge_atTop _
      filter_upwards [big, eventually_gt_atTop 0] with t h1 h2
      rw [div_le_iff₀ (by positivity)] at h1
      have q := quadratic_le_exp_of_nonneg (show 0 ≤ t * g by positivity)
      have q2 : (t * g) ^ 2 / 2 ≤ exp (t * g) := by have : 0 ≤ t * g := by positivity
                                                    linarith
      have q3 := mul_le_mul_of_nonneg_left q2 K0.le
      have q4 := mul_le_mul_of_nonneg_left h1 h2.le
      nlinarith
    refine tendsto_atBot_mono' _ ?_ fall
    filter_upwards [eventually_ge_atTop 0] with t ht
    simp only [ranRow]
    rw [line i s t]
    refine sub_le_sub ?_ (low t ht)
    have a1 := le_abs_self (zAt (x i) s θ); have a2 := mul_le_mul_of_nonneg_left (le_abs_self (zAt (x i) s d)) ht
    have a3 := abs_nonneg (zAt (x i) s θ); have a4 := mul_nonneg ht (abs_nonneg (zAt (x i) s d))
    rcases (facts i).2.1 with e | e <;> rw [e] <;> linarith
  -- every row is at most a number
  have each : ∀ i, ∃ C : ℝ, ∀ᶠ t : ℝ in atTop, ranRow (rows i) (atRow (x i) (θ + t • d)) ≤ C := fun i => by
    rcases lt_or_ge 0 (zAt (x i) (lastAge (rows i)) d) with hp | hp
    · exact ⟨0, (grows i hp).eventually_le_atBot 0⟩
    · refine ⟨|zAt (x i) (lastAge (rows i)) θ|, ?_⟩
      filter_upwards [eventually_ge_atTop 0] with t ht
      have : 0 < hazIn (atRow (x i) (θ + t • d)).1 (atRow (x i) (θ + t • d)).2 (rows i).l (lastAge (rows i)) := exp_pos _
      simp only [ranRow]
      rw [line i _ t]
      have a1 := le_abs_self (zAt (x i) (lastAge (rows i)) θ); have a2 := mul_nonpos_of_nonneg_of_nonpos ht hp
      have a3 := abs_nonneg (zAt (x i) (lastAge (rows i)) θ)
      rcases (facts i).2.1 with e | e <;> rw [e] <;> linarith
  choose C hC using each
  obtain ⟨j, hj⟩ := hi
  have fj : Tendsto (fun t : ℝ => ranRow (rows j) (atRow (x j) (θ + t • d))) atTop atBot := by
    rcases hj with hj | ⟨e, hj⟩
    · exact grows j hj
    · have k : Tendsto (fun t : ℝ => zAt (x j) (lastAge (rows j)) θ + t * zAt (x j) (lastAge (rows j)) d) atTop atBot :=
        tendsto_atBot_add_const_left _ _ (tendsto_id.atTop_mul_const_of_neg hj)
      refine tendsto_atBot_mono (fun t => ?_) k
      have : 0 < hazIn (atRow (x j) (θ + t • d)).1 (atRow (x j) (θ + t • d)).2 (rows j).l (lastAge (rows j)) := exp_pos _
      simp only [ranRow]
      rw [line j _ t, e]; linarith
  have t1 : Tendsto (fun t : ℝ => (rows j).n * ranRow (rows j) (atRow (x j) (θ + t • d)) + ∑ i ∈ Finset.univ.erase j, (rows i).n * C i) atTop atBot :=
    tendsto_atBot_add_const_right _ _ (fj.const_mul_atBot (hr j).1)
  refine tendsto_atBot_mono' _ ?_ t1
  filter_upwards [eventually_all.2 hC] with t ht
  rw [lateSum, ← Finset.add_sum_erase _ _ (Finset.mem_univ j)]
  exact add_le_add le_rfl (Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (ht i) (hr i).1.le)

/-- With `b` still, 1 of Theorem 11 leaves no direction in which it does not fall. -/
lemma late_sideways (hrank : LawFullRank x) (h1 : ¬∃ κ, OneWay rows x κ ∧ ∃ i, x i ⬝ᵥ κ ≠ 0) {κ : Fin p → ℝ} (hκ : κ ≠ 0) :
    ∃ i, 0 < x i ⬝ᵥ κ ∨ (didFail (rows i) = 1 ∧ x i ⬝ᵥ κ < 0) := by
  by_contra hn
  push Not at hn
  refine h1 ⟨κ, fun i => ⟨fun _ => (hn i).1, fun he => (hn i).2 ((last_facts (hr i) (hsay i) (hf i)).2.2.2.2.1.1 he)⟩, ?_⟩
  by_contra hall
  push Not at hall
  exact hκ (hrank κ hall)

lemma late_direction (hrank : LawFullRank x) (h1 : ¬∃ κ, OneWay rows x κ ∧ ∃ i, x i ⬝ᵥ κ ≠ 0) (h2 : ¬∃ γ, RuleExplains rows x γ) {d : (Fin p → ℝ) × ℝ} (hd : 0 ≤ d.2) (hd0 : d ≠ 0) :
    ∃ i, 0 < zAt (x i) (lastAge (rows i)) d ∨ (didFail (rows i) = 1 ∧ zAt (x i) (lastAge (rows i)) d < 0) := by
  simp only [zAt_apply]
  rcases hd.eq_or_lt with e | e
  · obtain ⟨i, hi⟩ := late_sideways hr hsay hf hrank h1 (κ := d.1) fun h => hd0 (Prod.ext h e.symm)
    exact ⟨i, by rw [← e]; simpa using hi⟩
  · by_contra hn
    push Not at hn
    refine h2 ⟨-(d.2⁻¹ • d.1), fun i => ?_⟩
    have t : x i ⬝ᵥ (-(d.2⁻¹ • d.1)) = -(x i ⬝ᵥ d.1) / d.2 := by rw [dotProduct_neg, dotProduct_smul, smul_eq_mul]; ring
    rw [(last_facts (hr i) (hsay i) (hf i)).2.2.2.2.2, t]
    exact ⟨by rw [le_div_iff₀ e]; linarith [(hn i).1], fun h => by rw [div_le_iff₀ e]; linarith [(hn i).2 h]⟩

/-- **The points as good as a given one**, with the edge, are a closed and bounded set. -/
lemma late_level_compact [Nonempty ι] (hrank : LawFullRank x) (h1 : ¬∃ κ, OneWay rows x κ ∧ ∃ i, x i ⬝ᵥ κ ≠ 0) (h2 : ¬∃ γ, RuleExplains rows x γ) (c : ℝ) :
    IsCompact {θ | θ ∈ LateGoes rows p ∧ c ≤ lateSum rows x θ} :=
  concave_level_compact (late_strict hr hsay hf hrank).concaveOn (θ1 := (0, 1)) (pos_late one_pos) (fun _ _ h => late_upper hr hsay hf _ h) (D := {d | 0 ≤ d.2})
    (isClosed_le continuous_const continuous_snd) (fun _ hθ _ h => mul_nonneg h hθ.1)
    (fun _ hd h0 => late_falls hr hsay hf one_pos hd (late_direction hr hsay hf hrank h1 h2 hd h0)) c

end rows

#print axioms concave_level_compact
#print axioms late_strict
#print axioms late_level_compact

end Surpyval.TruncatedRegressions
