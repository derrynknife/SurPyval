import SurpyvalProofs.TruncatedLimitsReached

/-!
# Late entry with a known hazard ratio: no highest point where the failures are early

**Theorem 21** of `docs/proofs/truncated.rst`, **its part on Theorem 7**. Every row is a failure at a known time or a unit still
running, no window has an upper limit and every unit entered at a finite time. For the Normal, the LogNormal, the Gumbel and the
Weibull with a known hazard ratio there is no highest point where the mean of the failures is not after the middle of the time
watched. With the ratio 1 it is that half of Theorem 7.

`below_flat`: every member is below the best constant hazard, as the hazard is strictly convex and its log concave.
`flat_near`: there are members as near to it as one likes.
-/

open Real Set Filter Topology

namespace Surpyval.TruncatedLateRatio

open TruncatedDefinitions TruncatedRates TruncatedLosses TruncatedLimits TruncatedLimitsRight

variable {ι : Type*} [Fintype ι] {D : ι → LineRow}

/-- Every row is a failure at a known time or a unit still running, in a window from a finite time without an upper limit. -/
def Late (D : ι → LineRow) : Prop := ∀ i, ∃ l p : ℝ, l < p ∧ 0 < (D i).n ∧ (D i).l = l ∧ (D i).r = ⊤ ∧ ((D i).seen = .at p ∨ (D i).seen = .within p ⊤)

/-- The time that is watched of a row, times its weight. -/
noncomputable def watched (row : LineRow) : ℝ := row.n * (row.starts.toReal - row.l.toReal)

open Classical in
/-- The weight of a failure. -/
noncomputable def failed (row : LineRow) : ℝ := if ∃ y, row.seen = .at y then row.n else 0

/-- The mean of the failures. -/
noncomputable def failMean (D : ι → LineRow) : ℝ := (∑ i, failed (D i) * (D i).starts.toReal) / ∑ i, failed (D i)

/-- The middle of the time watched: the mean of `v` over all stretches that are watched, by their weights. -/
noncomputable def middle (D : ι → LineRow) : ℝ := (∑ i, (D i).n * ∫ v in (D i).l.toReal..(D i).starts.toReal, v) / ∑ i, watched (D i)

/-- What is asked of the hazard: it lies above its tangents, and its log below its own. -/
def Bends (L : Law) : Prop := ∀ z0, ∃ s t : ℝ, 0 ≤ t ∧ (∀ z, z ≠ z0 → haz L z0 + s * (z - z0) < haz L z) ∧ ∀ z, log (haz L z) ≤ log (haz L z0) + t * (z - z0)

lemma smallest_bends : Bends smallest := fun z0 => by
  refine ⟨exp z0, 1, zero_le_one, fun z hz => ?_, fun z => ?_⟩
  · have := add_one_lt_exp (sub_ne_zero.mpr hz)
    rw [haz_smallest, haz_smallest]
    have e : exp z = exp z0 * exp (z - z0) := by rw [← exp_add]; congr 1; ring
    have := exp_pos z0
    rw [e]; nlinarith
  · rw [haz_smallest, haz_smallest, log_exp, log_exp]; linarith

lemma normal_bends : Bends normal := fun z0 => by
  refine ⟨hazN z0 * (hazN z0 - z0), hazN z0 - z0, (sub_pos.mpr (lt_hazN z0)).le, fun z hz => ?_, fun z => ?_⟩
  · rw [haz_normal, haz_normal]; exact (hazN_tangent z z0).2 hz
  · rw [haz_normal, haz_normal]; exact log_hazN_tangent z z0

/-- The log of the chance to live on falls by more than the hazard at `z0` and its slope say. -/
lemma falls_more {L : Law} {z0 s : ℝ} (hs : ∀ z, z ≠ z0 → haz L z0 + s * (z - z0) < haz L z) {a b M : ℝ} (ha : 0 < a) (hM : a * M + b = z0) {l p : ℝ} (hlp : l < p) :
    a * (haz L z0 * (p - l) + s * a * ((p ^ 2 - l ^ 2) / 2 - M * (p - l))) < rise L a b l p := by
  let g : ℝ → ℝ := fun v => -log (1 - L.F (a * v + b)) - a * (haz L z0 * v + s * a * (v ^ 2 / 2 - M * v))
  have d : ∀ v, HasDerivAt g (a * (haz L (a * v + b) - (haz L z0 + s * (a * v + b - z0)))) v := fun v => by
    have h1 : HasDerivAt (fun v => a * v + b) a v := by simpa using ((hasDerivAt_id v).const_mul a).add_const b
    have h2 := ((((L.deriv (a * v + b)).comp v h1).const_sub 1).log (sub_pos.mpr (L.F_lt_one (a * v + b))).ne').neg
    have h3 := (((hasDerivAt_id v).const_mul (haz L z0)).add ((((hasDerivAt_pow 2 v).div_const 2).sub ((hasDerivAt_id v).const_mul M)).const_mul (s * a))).const_mul a
    refine (h2.sub h3).congr_deriv ?_
    rw [← hM]; simp only [haz, Function.comp_apply]; push_cast; ring
  have c : Continuous g := continuous_iff_continuousAt.mpr fun v => (d v).continuousAt
  have dp : ∀ v, v ≠ M → 0 < deriv g v := fun v hv => by
    rw [(d v).deriv]
    refine mul_pos ha (sub_pos.mpr (hs _ fun e => hv ?_))
    rw [← hM] at e; exact mul_left_cancel₀ ha.ne' (by linarith)
  have m1 : StrictMonoOn g (Iic M) := strictMonoOn_of_deriv_pos (convex_Iic M) c.continuousOn fun v hv => dp v (by rw [interior_Iic] at hv; exact ne_of_lt hv)
  have m2 : StrictMonoOn g (Ici M) := strictMonoOn_of_deriv_pos (convex_Ici M) c.continuousOn fun v hv => dp v (by rw [interior_Ici] at hv; exact ne_of_gt hv)
  have := (m1.Iic_union_Ici m2) hlp
  simp only [g] at this
  unfold rise; linarith

lemma watched_pos (h : Late D) (i : ι) : 0 < watched (D i) := by
  obtain ⟨l, p, hlp, hn, hl, -, hs⟩ := h i
  have : (D i).starts = p := by rcases hs with e | e <;> simp [LineRow.starts, e]
  rw [watched, this, hl, EReal.toReal_coe, EReal.toReal_coe]; exact mul_pos hn (by linarith)

/-- What a row adds with the ratio `rho`. -/
lemma add_ratio {L : Law} {rho : ℝ} (hr : 0 < rho) {row : LineRow} {l p : ℝ} (hl : row.l = l) (hR : row.r = ⊤) (hs : row.seen = .at p ∨ row.seen = .within p ⊤) {a : ℝ} (ha : 0 < a) (b : ℝ) :
    (L.ratio rho hr).add a b row = failed row * log (rho * (a * haz L (a * p + b))) - row.n * (rho * rise L a b l p) := by
  have S : ∀ z, 0 < 1 - L.F z := fun z => sub_pos.mpr (L.F_lt_one z)
  have w : (L.ratio rho hr).chance a b l ⊤ = (1 - L.F (a * l + b)) ^ rho := by simp [Law.chance, Law.ratio]
  unfold Law.add
  rw [hl, hR, w, log_rpow (S _)]
  rcases hs with e | e
  · have f1 : failed row = row.n := ite_eq_left ⟨p, e⟩
    have e1 : (L.ratio rho hr).seen a b row.seen = rho * (a * haz L (a * p + b)) * (1 - L.F (a * p + b)) ^ rho := by
      rw [e]; simp only [Law.seen, Law.dens, Law.ratio, haz]; rw [rpow_sub_one (S _).ne']; ring
    rw [e1, log_mul (mul_pos hr (mul_pos ha (haz_pos _))).ne' (rpow_pos_of_pos (S _) _).ne', log_rpow (S _), f1]; unfold rise; ring
  · have f1 : failed row = 0 := ite_eq_right (by simp [e])
    have e1 : (L.ratio rho hr).seen a b row.seen = (1 - L.F (a * p + b)) ^ rho := by rw [e]; simp [Law.seen, Law.chance, Law.ratio]
    rw [e1, log_rpow (S _), f1]; unfold rise; ring

/-- The highest value of the constant hazards: `d log (d / T) - d`, `d` the weight of the failures and `T` the time watched. -/
noncomputable def bestConstant (D : ι → LineRow) : ℝ := (∑ i, failed (D i)) * log ((∑ i, failed (D i)) / ∑ i, watched (D i)) - ∑ i, failed (D i)

/-- **Every member is below the best constant hazard** where the mean of the failures is not after the middle of the time watched. -/
theorem below_flat {L : Law} (hB : Bends L) {rho : ℝ} (hr : 0 < rho) (h : Late D) (hf : 0 < ∑ i, failed (D i)) (hm : failMean D ≤ middle D) {a : ℝ} (ha : 0 < a) (b : ℝ) :
    (L.ratio rho hr).lik D a b < bestConstant D := by
  classical
  obtain ⟨j⟩ : Nonempty ι := by by_contra hc; rw [not_nonempty_iff] at hc; simp at hf
  have hw : 0 < ∑ i, watched (D i) := Finset.sum_pos (fun i _ => watched_pos h i) ⟨j, Finset.mem_univ j⟩
  set M := middle D with hM
  obtain ⟨s, t, ht, h1, h2⟩ := hB (a * M + b)
  set d := ∑ i, failed (D i) with hd
  set T := ∑ i, watched (D i) with hT
  set g := rho * (a * haz L (a * M + b)) with hg
  have g0 : 0 < g := mul_pos hr (mul_pos ha (haz_pos _))
  -- each row against the tangents at the middle
  have row : ∀ i, (L.ratio rho hr).add a b (D i) < failed (D i) * log g + t * a * (failed (D i) * (D i).starts.toReal - M * failed (D i)) - g * watched (D i) -
      rho * a * (s * a) * ((D i).n * (∫ v in (D i).l.toReal..(D i).starts.toReal, v) - M * watched (D i)) := fun i => by
    obtain ⟨l, p, hlp, hn, hl, hR, hs⟩ := h i
    have hp : (D i).starts = p := by rcases hs with e | e <;> simp [LineRow.starts, e]
    have f0 : 0 ≤ failed (D i) := by unfold failed; split_ifs; exacts [hn.le, le_rfl]
    rw [add_ratio hr hl hR hs ha, watched, hp, hl, EReal.toReal_coe, EReal.toReal_coe, integral_id]
    have k1 := falls_more h1 (b := b) ha rfl hlp
    have k2 := h2 (a * p + b)
    have e1 : ∀ x, log (rho * (a * haz L x)) = log rho + (log a + log (haz L x)) := fun x => by
      rw [log_mul hr.ne' (mul_pos ha (haz_pos _)).ne', log_mul ha.ne' (haz_pos _).ne']
    have k3 : log (rho * (a * haz L (a * p + b))) ≤ log g + t * a * (p - M) := by rw [hg, e1, e1]; linarith
    have k4 := mul_le_mul_of_nonneg_left k3 f0
    have k5 := mul_lt_mul_of_pos_left k1 (mul_pos hn hr)
    have e2 : g = rho * a * haz L (a * M + b) := by rw [hg]; ring
    refine lt_of_lt_of_eq (show _ < failed (D i) * (log g + t * a * (p - M)) - (D i).n * rho * (a * (haz L (a * M + b) * (p - l) + s * a * ((p ^ 2 - l ^ 2) / 2 - M * (p - l)))) by linarith) ?_
    rw [e2]; ring
  have total := Finset.sum_lt_sum_of_nonempty ⟨j, Finset.mem_univ j⟩ fun i (_ : i ∈ Finset.univ) => row i
  rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.mul_sum, ← Finset.mul_sum, ← Finset.mul_sum,
    Finset.sum_sub_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum, ← hd, ← hT] at total
  have m1 : ∑ i, (D i).n * (∫ v in (D i).l.toReal..(D i).starts.toReal, v) = M * T := by rw [hM, middle, div_mul_cancel₀ _ hw.ne']
  have m2 : ∑ i, failed (D i) * (D i).starts.toReal ≤ M * d := by rw [failMean, div_le_iff₀ hf] at hm; exact hm
  rw [m1, sub_self, mul_zero, sub_zero] at total
  have m3 : t * a * (∑ i, failed (D i) * (D i).starts.toReal - M * d) ≤ 0 := mul_nonpos_of_nonneg_of_nonpos (by positivity) (by linarith)
  -- the best constant hazard
  have k := log_le_sub_one_of_pos (show 0 < g / (d / T) by positivity)
  rw [log_div g0.ne' (by positivity)] at k
  have k' := mul_le_mul_of_nonneg_left k hf.le
  have e : d * (g / (d / T) - 1) = g * T - d := by field_simp
  unfold bestConstant Law.lik
  rw [← hd, ← hT]; linarith

/-- **There are members as near to it as one likes.** -/
theorem flat_near {L : Law} (hT : Tame L) (hS : Steady L) {rho : ℝ} (hr : 0 < rho) (h : Late D) (hf : 0 < ∑ i, failed (D i)) {y : ℝ} (hy : y < bestConstant D) :
    ∃ a b, 0 < a ∧ y < (L.ratio rho hr).lik D a b := by
  classical
  obtain ⟨j⟩ : Nonempty ι := by by_contra hc; rw [not_nonempty_iff] at hc; simp at hf
  have hw : 0 < ∑ i, watched (D i) := Finset.sum_pos (fun i _ => watched_pos h i) ⟨j, Finset.mem_univ j⟩
  set d := ∑ i, failed (D i) with hd
  set T := ∑ i, watched (D i) with hT'
  have hH : 0 < d / T := by positivity
  obtain ⟨a, b, -, hF⟩ := hS.exists_far hT (div_pos hH hr)
  have lim : ∀ i, Tendsto (fun k => (L.ratio rho hr).add (a k) (b k) (D i)) atTop (𝓝 (failed (D i) * log (d / T) - d / T * watched (D i))) := fun i => by
    obtain ⟨l, p, hlp, hn, hl, hR, hs⟩ := h i
    have hp : (D i).starts = p := by rcases hs with e | e <;> simp [LineRow.starts, e]
    have k1 := ((hF.rate p).const_mul rho).log (by rw [mul_div_cancel₀ _ hr.ne']; exact hH.ne')
    rw [mul_div_cancel₀ _ hr.ne'] at k1
    have k2 := ((rise_tends hT hF hlp.le).const_mul rho).const_mul (D i).n
    have := (k1.const_mul (failed (D i))).sub k2
    have e : (D i).n * (rho * (d / T / rho * (p - l))) = d / T * watched (D i) := by
      rw [watched, hp, hl, EReal.toReal_coe, EReal.toReal_coe]; field_simp
    rw [e] at this
    exact this.congr' (hF.pos.mono fun k hk => (add_ratio hr hl hR hs hk (b k)).symm)
  have sum := tendsto_finsetSum Finset.univ fun i _ => lim i
  rw [Finset.sum_sub_distrib, ← Finset.sum_mul, ← Finset.mul_sum, ← hd, ← hT', div_mul_cancel₀ _ hw.ne'] at sum
  obtain ⟨k, h1, h2⟩ := (hF.pos.and (sum.eventually (lt_mem_nhds hy))).exists
  exact ⟨_, _, h1, h2⟩

/-- **Theorem 21, its part on Theorem 7**, of truncated.rst. For the Normal and the LogNormal, the Gumbel and the Weibull with a known hazard ratio: there
is no highest point where the mean of the failures is not after the middle of the time watched. -/
theorem ratio_no_best_early {F : Family} (hF : F = .normal ∨ F = .smallest) {rho : ℝ} (hr : 0 < rho) (h : Late D) (hk : SomeKnown D) (hm : failMean D ≤ middle D) :
    ¬ (F.law.ratio rho hr).HasBest D := by
  have hB : Bends F.law := by rcases hF with rfl | rfl; exacts [normal_bends, smallest_bends]
  have hf : 0 < ∑ i, failed (D i) := by
    obtain ⟨i, y, e⟩ := hk
    have hn : ∀ i, 0 < (D i).n := fun i => by obtain ⟨l, p, -, hn, -⟩ := h i; exact hn
    exact Finset.sum_pos' (fun i _ => by unfold failed; split_ifs; exacts [(hn i).le, le_rfl]) ⟨i, Finset.mem_univ i, by rw [failed, ite_eq_left ⟨y, e⟩]; exact hn i⟩
  rintro ⟨a, b, ha, hb⟩
  obtain ⟨a', b', ha', h'⟩ := flat_near F.tame F.steady.1 hr h hf (below_flat hB hr h hf hm ha b)
  exact absurd (hb a' b' ha') (not_le.mpr h')

end Surpyval.TruncatedLateRatio

#print axioms Surpyval.TruncatedLateRatio.ratio_no_best_early
