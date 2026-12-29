import SurpyvalProofs.RepairCells

/-!
# Imperfect repair: the slope of the best over the shapes (`docs/proofs/repair.rst`, Lemma 5)
-/

open Finset Real Filter Topology

namespace Surpyval.RepairEnvelope

open RepairAges RepairRows Rows GeneralBest RepairProfile RepairCells

variable {ι γ : Type*} [Fintype ι] [Fintype γ] [DecidableEq γ] {p : ℕ} {S : Rows ι p} {G : ι → γ}

/-- The slope of `P` in the repair without an integral. -/
noncomputable def slopeQ (S : Rows ι p) (G : ι → γ) (q b : ℝ) : ℝ :=
  ∑ g, ((b - 1) * ∑ r ∈ groupFails S G g, deriv (S.v r) q / S.u r q -
    #(groupFails S G g) * ((∑ r with G r = g, deriv (S.v r) q * (S.u r q ^ (b - 1) - S.v r q ^ (b - 1))) / groupJ S G g q b))

lemma slopeQ_eq (h : S.Legal) (hG : GoodGroups S G) {q b : ℝ} (hq : 0 < q) (hb : 0 < b)
    (hu : ∀ r, S.fail r = true → 0 < S.u r q) : slopeQ S G q b = (b - 1) * growth S G q b := by
  refine HasDerivAt.unique ?_ (profile_slope_repair h hG hq hb hu)
  refine HasDerivAt.fun_sum fun g _ => ?_
  have h1 : HasDerivAt (fun q => ∑ r ∈ groupFails S G g, log (S.u r q)) (∑ r ∈ groupFails S G g, deriv (S.v r) q / S.u r q) q :=
    HasDerivAt.fun_sum fun r hr => ((hasDeriv_v h r q).add_const (S.x r)).log (hu r (mem_filter.1 hr).2.2).ne'
  have h2 : HasDerivAt (fun q => groupJ S G g q b)
      (∑ r with G r = g, deriv (S.v r) q * (S.u r q ^ (b - 1) - S.v r q ^ (b - 1))) q := by
    refine HasDerivAt.fun_sum fun r _ => ?_
    rcases Nat.eq_zero_or_pos (S.d r) with h0 | h0
    · have : (fun q => S.J r q b) = fun _ => S.J r 0 b := funext fun q => by
        rw [Rows.J, Rows.J, Rows.u, Rows.u, (h.start r h0).2, (h.start r h0).2]
      rw [this, deriv_v_first h h0, zero_mul]; exact hasDerivAt_const _ _
    · have hv : 0 < S.v r q := (h.later r h0).1.pos h0 hq
      have hu : 0 < S.u r q := hv.trans_le (h.v_le_u r q)
      have d := hasDeriv_v h r q
      have du : HasDerivAt (S.u r) (deriv (S.v r) q) q := d.add_const _
      exact (((du.rpow_const (p := b) (Or.inl hu.ne')).sub (d.rpow_const (p := b) (Or.inl hv.ne'))).div_const b).congr_deriv (by
        field_simp)
  exact (((h1.const_mul (b - 1)).sub ((h2.log (hG.groupJ_pos h g hq.le hb).ne').const_mul (#(groupFails S G g) : ℝ))).add_const
    (#(groupFails S G g) * log #(groupFails S G g) : ℝ)).sub_const (#(groupFails S G g) : ℝ)

omit [Fintype ι] in
lemma continuous_deriv_v (h : S.Legal) (r : ι) : Continuous (deriv (S.v r)) := by
  rcases Nat.eq_zero_or_pos (S.d r) with h0 | h0
  · rw [funext (deriv_v_first h h0)]; exact continuous_const
  · obtain ⟨v', v'', h1, h2, -⟩ := (h.later r h0).1.repair_age_slopes
    rw [funext fun q => (h1 q).deriv]
    exact continuous_iff_continuousAt.2 fun q => (h2 q).continuousAt

lemma continuousAt_slopeQ (h : S.Legal) (hG : GoodGroups S G) (hx : ∀ r, 0 < S.x r) {q b : ℝ} (hq : 0 < q) (hb : 0 < b) :
    ContinuousAt (fun P : ℝ × ℝ => slopeQ S G P.1 P.2) (q, b) := by
  have hu : ∀ r, 0 < S.u r q := fun r => h.u_pos (hx r) hq.le
  have c1 : ∀ r, ContinuousAt (fun P : ℝ × ℝ => S.u r P.1) (q, b) := fun r => ((h.continuous_u r).comp continuous_fst).continuousAt
  have c2 : ∀ r, ContinuousAt (fun P : ℝ × ℝ => S.v r P.1) (q, b) := fun r => ((h.continuous_v r).comp continuous_fst).continuousAt
  have c3 : ∀ r, ContinuousAt (fun P : ℝ × ℝ => deriv (S.v r) P.1) (q, b) := fun r =>
    ((continuous_deriv_v h r).comp continuous_fst).continuousAt
  have c4 : ContinuousAt (fun P : ℝ × ℝ => P.2 - 1) (q, b) := by fun_prop
  have c5 : ∀ r, ContinuousAt (fun P : ℝ × ℝ => S.J r P.1 P.2) (q, b) := fun r =>
    (h.continuousOn_J r).continuousAt (prod_mem_nhds univ_mem (Ioi_mem_nhds hb))
  unfold slopeQ
  refine tendsto_finsetSum _ fun g _ => ContinuousAt.sub (c4.mul (tendsto_finsetSum _ fun r _ => (c3 r).div (c1 r) (hu r).ne'))
    (continuousAt_const.mul (ContinuousAt.div (tendsto_finsetSum _ fun r _ => ?_) (tendsto_finsetSum _ fun r _ => c5 r)
      (hG.groupJ_pos h g hq.le hb).ne'))
  rcases Nat.eq_zero_or_pos (S.d r) with h0 | h0
  · exact (continuousAt_const (x := (q, b)) (y := (0 : ℝ))).congr (Eventually.of_forall fun P => by
      show (0 : ℝ) = deriv (S.v r) P.1 * _
      rw [deriv_v_first h h0, zero_mul])
  · have hv : 0 < S.v r q := (h.later r h0).1.pos h0 hq
    exact (c3 r).mul (((c1 r).rpow c4 (Or.inl (hu r).ne')).sub ((c2 r).rpow c4 (Or.inl hv.ne')))

/-- The best shape moves without a jump. -/
theorem best_shape_continuous [Nonempty γ] (h : S.Legal) (hG : GoodGroups S G) (hx : ∀ r, 0 < S.x r) {bh : ℝ → ℝ} {U : Set ℝ}
    (hU : IsOpen U) (hU0 : ∀ q ∈ U, 0 < q) (hbh : ∀ q ∈ U, 0 < bh q ∧ ∀ b, 0 < b → profile S G q b ≤ profile S G q (bh q)) {q : ℝ} (hqU : q ∈ U) :
    ContinuousAt bh q := by
  have hq := hU0 q hqU
  rw [Metric.continuousAt_iff']
  intro ε hε
  obtain ⟨h0, h1⟩ := hbh q hqU
  set δ := min ε (bh q) / 2
  have hδ : 0 < δ := by positivity
  have hδ1 : δ < ε := by have := min_le_left ε (bh q); simp only [δ]; linarith
  have hδ2 : δ < bh q := by have := min_le_right ε (bh q); simp only [δ]; linarith
  have conc : ∀ {q : ℝ}, 0 ≤ q → StrictConcaveOn ℝ (Set.Ioi 0) (profile S G q) := fun hq => profile_strictConcave h hG hq
  have low : profile S G q (bh q - δ) < profile S G q (bh q) :=
    highest_lt (conc hq.le) (J := Set.Ioi 0) ⟨h0, fun b hb => h1 b hb⟩ (show 0 < bh q - δ by linarith) (by linarith)
  have high : profile S G q (bh q + δ) < profile S G q (bh q) :=
    highest_lt (conc hq.le) (J := Set.Ioi 0) ⟨h0, fun b hb => h1 b hb⟩ (show 0 < bh q + δ by linarith) (by linarith)
  have cont : ∀ b, 0 < b → ContinuousAt (fun q => profile S G q b) q := fun b hb =>
    (continuousOn_profile h hG (fun r _ => hx r) hb).continuousAt (Ici_mem_nhds hq)
  filter_upwards [(cont _ (by linarith)).eventually_lt (cont _ h0) low, (cont _ (by linarith)).eventually_lt (cont _ h0) high,
    hU.mem_nhds hqU] with q' h2 h3 h4U
  have h4 := hU0 q' h4U
  obtain ⟨h5, h6⟩ := hbh q' h4U
  have c := (conc (le_of_lt h4)).concaveOn
  -- beyond either side the value is below that at `bh q`
  have inside : bh q - δ < bh q' ∧ bh q' < bh q + δ := by
    constructor
    · by_contra h7
      have h7 := not_lt.1 h7
      have := c.min_le_of_mem_Icc (x := bh q') (y := bh q) (z := bh q - δ) h5 h0 ⟨h7, by linarith⟩
      rw [min_eq_right (h6 _ h0)] at this
      linarith
    · by_contra h7
      have h7 := not_lt.1 h7
      have := c.min_le_of_mem_Icc (x := bh q) (y := bh q') (z := bh q + δ) h0 h5 ⟨by linarith, h7⟩
      rw [min_eq_left (h6 _ h0)] at this
      linarith
  rw [Real.dist_eq, abs_lt]
  constructor <;> linarith [inside.1, inside.2]

/-- **Lemma 5** of repair.rst: with `bh q` the best shape at `q`, for the `q` of an open set `U` above 0 (such as all `q > 0`), `p q = P(q, bh q)` has
the slope `(bh q - 1) G(q, bh q)`. -/
theorem repair_envelope [Nonempty γ] (h : S.Legal) (hG : GoodGroups S G) (hx : ∀ r, 0 < S.x r) {bh : ℝ → ℝ} {U : Set ℝ}
    (hU : IsOpen U) (hU0 : ∀ q ∈ U, 0 < q) (hbh : ∀ q ∈ U, 0 < bh q ∧ ∀ b, 0 < b → profile S G q b ≤ profile S G q (bh q)) {q : ℝ} (hqU : q ∈ U) :
    HasDerivAt (fun q => profile S G q (bh q)) ((bh q - 1) * growth S G q (bh q)) q := by
  have hq := hU0 q hqU
  have hu : ∀ q, 0 < q → ∀ r, S.fail r = true → 0 < S.u r q := fun q hq r _ => h.u_pos (hx r) hq.le
  obtain ⟨h0, h1⟩ := hbh q hqU
  have hbc := best_shape_continuous h hG hx hU hU0 hbh hqU
  rw [← slopeQ_eq h hG hq h0 (hu q hq)]
  set m := slopeQ S G q (bh q)
  rw [hasDerivAt_iff_isLittleO, Asymptotics.isLittleO_iff]
  intro ε hε
  -- near by, the slope at any shape near the best is near `m`
  have near : ∀ᶠ P : ℝ × ℝ in 𝓝 (q, bh q), |slopeQ S G P.1 P.2 - m| < ε := by
    have := (continuousAt_slopeQ h hG hx hq h0)
    exact (Metric.continuousAt_iff'.1 this ε hε).mono fun P hP => by simpa [Real.dist_eq] using hP
  obtain ⟨ρ, hρ, hball⟩ := Metric.eventually_nhds_iff.1 near
  have hq1 : ∀ᶠ q' in 𝓝 q, dist q' q < min ρ q ∧ dist (bh q') (bh q) < ρ ∧ q' ∈ U :=
    (show ∀ᶠ q' in 𝓝 q, dist q' q < min ρ q from Metric.ball_mem_nhds q (lt_min hρ hq)).and ((Metric.continuousAt_iff'.1 hbc ρ hρ).and (hU.mem_nhds hqU))
  filter_upwards [hq1] with q' ⟨h2, h3, hq'U⟩
  have h2' := h2
  rw [Real.dist_eq, abs_lt] at h2
  have hq' : 0 < q' := by have := min_le_right ρ q; linarith
  obtain ⟨h5, h6⟩ := hbh q' hq'U
  -- along `q` at a shape near the best the gain is near `m (q' - q)`
  have two : ∀ b, 0 < b → dist b (bh q) < ρ → |profile S G q' b - profile S G q b - (q' - q) * m| ≤ ε * |q' - q| := fun b hb hbρ => by
    rcases eq_or_ne q' q with rfl | hne
    · simp
    have slope : ∀ s, 0 < s → HasDerivAt (fun q => profile S G q b) (slopeQ S G s b) s := fun s hs => by
      rw [slopeQ_eq h hG hs hb (hu s hs)]; exact profile_slope_repair h hG hs hb (hu s hs)
    have mvt : ∃ s, 0 < s ∧ |s - q| ≤ |q' - q| ∧ profile S G q' b - profile S G q b = slopeQ S G s b * (q' - q) := by
      rcases lt_or_gt_of_ne hne with hlt | hlt
      · obtain ⟨s, hs, e⟩ := exists_hasDerivAt_eq_slope (fun q => profile S G q b) (fun s => slopeQ S G s b) hlt
          (fun s hs => (slope s (hq'.trans_le hs.1)).continuousAt.continuousWithinAt) fun s hs => slope s (hq'.trans hs.1)
        refine ⟨s, hq'.trans hs.1, ?_, ?_⟩
        · rw [abs_of_nonpos (by linarith [hs.2]), abs_of_nonpos (by linarith)]; linarith [hs.1]
        · rw [eq_div_iff (by linarith)] at e; linarith
      · obtain ⟨s, hs, e⟩ := exists_hasDerivAt_eq_slope (fun q => profile S G q b) (fun s => slopeQ S G s b) hlt
          (fun s hs => (slope s (hq.trans_le hs.1)).continuousAt.continuousWithinAt) fun s hs => slope s (hq.trans hs.1)
        refine ⟨s, hq.trans hs.1, ?_, ?_⟩
        · rw [abs_of_nonneg (by linarith [hs.1]), abs_of_nonneg (by linarith)]; linarith [hs.2]
        · rw [eq_div_iff (by linarith)] at e; linarith
    obtain ⟨s, -, h7, e⟩ := mvt
    have h8 : dist (s, b) (q, bh q) < ρ := by
      rw [Prod.dist_eq, max_lt_iff]
      refine ⟨?_, hbρ⟩
      rw [Real.dist_eq]
      rw [Real.dist_eq] at h2'
      exact h7.trans_lt (h2'.trans_le (min_le_left _ _))
    have h9 := (hball h8).le
    rw [e, show slopeQ S G s b * (q' - q) - (q' - q) * m = (slopeQ S G s b - m) * (q' - q) by ring, abs_mul]
    exact mul_le_mul_of_nonneg_right h9 (abs_nonneg _)
  have low := abs_le.1 (two (bh q) h0 (by simpa using hρ))
  have high := abs_le.1 (two (bh q') h5 h3)
  rw [Real.norm_eq_abs, Real.norm_eq_abs, smul_eq_mul]
  exact abs_le.2 ⟨by linarith [h6 (bh q) h0], by linarith [h1 (bh q') h5]⟩

#print axioms repair_envelope
#print axioms best_shape_continuous

end Surpyval.RepairEnvelope
