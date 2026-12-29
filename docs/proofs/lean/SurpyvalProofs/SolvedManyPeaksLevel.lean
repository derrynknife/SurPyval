import SurpyvalProofs.SolvedManyPeaksMany
import SurpyvalProofs.SolvedManyPeaksRight
import SurpyvalProofs.StripKinds
import SurpyvalProofs.ManyPeaks

/-!
# Data with as many tops of about the same height as one likes

The second half of Theorem 2 (c) of `docs/proofs/solved_many_peaks.rst` (`level_tops`), and the theorem (`no_number_of_looks`).

The data are those of Theorem 8 of the counting page with the fractions `p₀ = 9 / 10`, `c = 1`, `d = 9` and `p = 1 / 2`. All units are looked at once, at the age 1. Of `10 N` without a
window `9 N` were found failed. And for `i = 0, ..., K - 1` there are `2 n` that are in the data only because they failed after the age `e ^ (- s)` and by `e ^ (9 s)`, with `s = R ^ (- i)`:
`n` of them were found failed.
-/

open Real Set Filter Topology

namespace Surpyval.SolvedManyPeaksLevel

open SolvedManyPeaksMethod SolvedManyPeaksLooks SolvedManyPeaksCeiling SolvedManyPeaksBest SolvedManyPeaksWeibull SolvedManyPeaksMany SolvedManyPeaksFar SolvedManyPeaksRight

/-! ## One window -/

/-- The chance to live past the age `e ^ s` at a shape 1, at the rate `lam`. -/
noncomputable def alive (s lam : ℝ) : ℝ := exp (-(exp s * lam))

/-- Of the units that fail in the window the share that fails by the age 1, at `b s = tau`. -/
noncomputable def part (tau lam : ℝ) : ℝ := (alive (-tau) lam - alive 0 lam) / (alive (-tau) lam - alive (9 * tau) lam)

/-- What a pair adds, one found failed and one not. -/
noncomputable def pair (tau lam : ℝ) : ℝ := log (part tau lam) + log (1 - part tau lam)

/-- The rate at which nine in ten failed by the age 1. -/
noncomputable def rate10 : ℝ := log 10

lemma rate10_pos : 0 < rate10 := log_pos (by norm_num)

lemma alive_anti {lam : ℝ} (hl : 0 < lam) : StrictAnti fun s => alive s lam := fun s t h => by
  unfold alive
  exact exp_lt_exp.mpr (neg_lt_neg (mul_lt_mul_of_pos_right (exp_lt_exp.mpr h) hl))

lemma part_in {tau lam : ℝ} (ht : 0 < tau) (hl : 0 < lam) : 0 < part tau lam ∧ part tau lam < 1 := by
  have h₁ := alive_anti hl (show -tau < 0 by linarith)
  have h₂ := alive_anti hl (show 0 < 9 * tau by linarith)
  simp only at h₁ h₂
  unfold part
  refine ⟨div_pos (by linarith) (by linarith), (div_lt_one (by linarith)).mpr (by linarith)⟩

lemma other_part {tau lam : ℝ} (ht : 0 < tau) (hl : 0 < lam) : 1 - part tau lam = (alive 0 lam - alive (9 * tau) lam) / (alive (-tau) lam - alive (9 * tau) lam) := by
  have h₁ := alive_anti hl (show -tau < 9 * tau by linarith)
  simp only at h₁
  unfold part
  rw [eq_div_iff (by linarith), sub_mul, div_mul_cancel₀ _ (by linarith)]; ring

/-- A pair never adds more than two units of even chances. -/
lemma pair_le {tau lam : ℝ} (ht : 0 < tau) (hl : 0 < lam) : pair tau lam ≤ log (1 / 4) := by
  obtain ⟨h₁, h₂⟩ := part_in ht hl
  unfold pair
  rw [← log_mul h₁.ne' (by linarith)]
  exact log_le_log (mul_pos h₁ (by linarith)) (by nlinarith [sq_nonneg (part tau lam - 1 / 2)])

lemma alive_smooth : Continuous fun x : ℝ × ℝ => alive x.1 x.2 := by unfold alive; fun_prop

/-- As the window closes on the age 1 the share goes to one tenth, whatever the rate near `rate10`. -/
lemma part_narrow : Tendsto (fun x : ℝ × ℝ => part x.1 x.2) (𝓝[>] 0 ×ˢ 𝓝 rate10) (𝓝 (1 / 10)) := by
  let D : ℝ × ℝ → ℝ := fun x => -(exp x.1 * x.2 * alive x.1 x.2)
  have Dc : Continuous D := by unfold D alive; fun_prop
  have dD : ∀ s lam, HasDerivAt (fun s => alive s lam) (D (s, lam)) s := fun s lam => by
    unfold alive
    refine (((hasDerivAt_exp s).mul_const lam).neg.exp).congr_deriv ?_
    simp only [D, alive, Pi.neg_apply]; ring
  have mean : ∀ x : ℝ × ℝ, ∃ y : ℝ × ℝ, 0 < x.1 → |y.1| ≤ 9 * x.1 ∧ |y.2| ≤ 9 * x.1 ∧ alive 0 x.2 - alive (-x.1) x.2 = x.1 * D (y.1, x.2) ∧
      alive (9 * x.1) x.2 - alive (-x.1) x.2 = 10 * x.1 * D (y.2, x.2) := fun x => by
    by_cases hx : 0 < x.1
    · obtain ⟨y₁, h₁, e₁⟩ := mean_step (convex_Icc (-x.1) 0) (fun s _ => dD s x.2) (a := -x.1) (b := 0) ⟨le_rfl, by linarith⟩ ⟨by linarith, le_rfl⟩
      obtain ⟨y₂, h₂, e₂⟩ := mean_step (convex_Icc (-x.1) (9 * x.1)) (fun s _ => dD s x.2) (a := -x.1) (b := 9 * x.1) ⟨le_rfl, by linarith⟩ ⟨by linarith, le_rfl⟩
      refine ⟨(y₁, y₂), fun _ => ⟨abs_le.mpr ⟨by linarith [h₁.1], by linarith [h₁.2]⟩, abs_le.mpr ⟨by linarith [h₂.1], by linarith [h₂.2]⟩, ?_, ?_⟩⟩
      · rw [e₁]; ring
      · rw [e₂]; ring
    · exact ⟨0, fun hc => absurd hc hx⟩
  choose y hy using mean
  have pos : ∀ᶠ x : ℝ × ℝ in 𝓝[>] 0 ×ˢ 𝓝 rate10, 0 < x.1 ∧ 0 < x.2 := (eventually_mem_nhdsWithin.prod_mk (lt_mem_nhds rate10_pos)).mono fun x hx => hx
  have fst0 : Tendsto (fun x : ℝ × ℝ => 9 * x.1) (𝓝[>] 0 ×ˢ 𝓝 rate10) (𝓝 0) := by
    simpa using ((tendsto_fst (f := 𝓝[>] (0:ℝ)) (g := 𝓝 rate10)).mono_right nhdsWithin_le_nhds).const_mul 9
  have snd : Tendsto (fun x : ℝ × ℝ => x.2) (𝓝[>] 0 ×ˢ 𝓝 rate10) (𝓝 rate10) := tendsto_snd
  have y1 : Tendsto (fun x => (y x).1) (𝓝[>] 0 ×ˢ 𝓝 rate10) (𝓝 0) := squeeze_zero_norm' (pos.mono fun x hx => (hy x hx.1).1) fst0
  have y2 : Tendsto (fun x => (y x).2) (𝓝[>] 0 ×ˢ 𝓝 rate10) (𝓝 0) := squeeze_zero_norm' (pos.mono fun x hx => (hy x hx.1).2.1) fst0
  have t1 := (Dc.tendsto (0, rate10)).comp (y1.prodMk_nhds snd)
  have t2 := (Dc.tendsto (0, rate10)).comp (y2.prodMk_nhds snd)
  have D0 : D (0, rate10) ≠ 0 := by
    simp only [D]
    have := rate10_pos
    have := exp_pos (-(exp 0 * rate10))
    unfold alive
    exact neg_ne_zero.mpr (by positivity)
  have t := t1.div (t2.const_mul 10) (mul_ne_zero (by norm_num) D0)
  have e : D (0, rate10) / (10 * D (0, rate10)) = 1 / 10 := by field_simp
  rw [e] at t
  refine t.congr' ?_
  filter_upwards [pos] with x ⟨hx, hl⟩
  obtain ⟨-, -, e₁, e₂⟩ := hy x hx
  have h₂ := alive_anti hl (show -x.1 < 9 * x.1 by linarith)
  simp only at h₂
  have n₂ : D ((y x).2, x.2) ≠ 0 := fun hc => by rw [hc, mul_zero] at e₂; linarith
  simp only [Function.comp, part, Pi.div_apply]
  rw [show alive (-x.1) x.2 - alive 0 x.2 = -(x.1 * D ((y x).1, x.2)) by linarith, show alive (-x.1) x.2 - alive (9 * x.1) x.2 = -(10 * x.1 * D ((y x).2, x.2)) by linarith]
  field_simp

lemma alive_rate10 : alive 0 rate10 = 1 / 10 := by
  unfold alive rate10; rw [exp_zero, one_mul, ← log_inv, exp_log (by norm_num)]; norm_num

/-- As it opens the share goes to nine tenths. -/
lemma part_wide : Tendsto (fun x : ℝ × ℝ => part x.1 x.2) (atTop ×ˢ 𝓝 rate10) (𝓝 (9 / 10)) := by
  have fst : Tendsto (fun x : ℝ × ℝ => x.1) (atTop ×ˢ 𝓝 rate10) atTop := tendsto_fst
  have snd : Tendsto (fun x : ℝ × ℝ => x.2) (atTop ×ˢ 𝓝 rate10) (𝓝 rate10) := tendsto_snd
  have a1 : Tendsto (fun x : ℝ × ℝ => alive (-x.1) x.2) (atTop ×ˢ 𝓝 rate10) (𝓝 1) := by
    have := ((tendsto_exp_neg_atTop_nhds_zero.comp fst).mul snd).neg
    rw [zero_mul, neg_zero] at this
    simpa [alive, Function.comp_def] using (continuous_exp.tendsto 0).comp this
  have a2 : Tendsto (fun x : ℝ × ℝ => alive (9 * x.1) x.2) (atTop ×ˢ 𝓝 rate10) (𝓝 0) := by
    have := (tendsto_exp_atTop.comp (fst.const_mul_atTop (show (0:ℝ) < 9 by norm_num))).atTop_mul_pos rate10_pos snd
    exact tendsto_exp_neg_atTop_nhds_zero.comp this
  have a0 : Tendsto (fun x : ℝ × ℝ => alive 0 x.2) (atTop ×ˢ 𝓝 rate10) (𝓝 (1 / 10)) := by
    rw [← alive_rate10]
    exact ((alive_smooth.comp (Continuous.prodMk_right (0:ℝ))).tendsto rate10).comp snd
  have t := (a1.sub a0).div (a1.sub a2) (by norm_num)
  have e : ((1:ℝ) - 1 / 10) / (1 - 0) = 9 / 10 := by norm_num
  rw [e] at t
  exact t

lemma pair_of_part {l : Filter (ℝ × ℝ)} {q : ℝ} (h : Tendsto (fun x : ℝ × ℝ => part x.1 x.2) l (𝓝 q)) (hq : 0 < q) (hq1 : q < 1) (e : q * (1 - q) = 9 / 100) :
    Tendsto (fun x : ℝ × ℝ => pair x.1 x.2) l (𝓝 (log (9 / 100))) := by
  have := (h.log hq.ne').add (((tendsto_const_nhds (x := (1:ℝ))).sub h).log (by linarith))
  rwa [← log_mul hq.ne' (by linarith), e] at this

/-- **A pair adds about `log 0.09` where its window is narrow, and where it is wide**, for all rates near `rate10` at once. -/
lemma pair_far {η : ℝ} (hη : 0 < η) : ∃ δ > 0, ∃ T > δ, ∃ r > 0, r < rate10 ∧ ∀ tau lam, 0 < tau → (tau ≤ δ ∨ T ≤ tau) → |lam - rate10| ≤ r → |pair tau lam - log (9 / 100)| ≤ η := by
  have n := Metric.tendsto_nhds.mp (pair_of_part part_narrow (by norm_num) (by norm_num) (by norm_num)) η hη
  have w := Metric.tendsto_nhds.mp (pair_of_part part_wide (by norm_num) (by norm_num) (by norm_num)) η hη
  obtain ⟨P, hP, Q, hQ, hn⟩ := eventually_prod_iff.mp n
  obtain ⟨P', hP', Q', hQ', hw⟩ := eventually_prod_iff.mp w
  obtain ⟨δ, hδ, hPδ⟩ := mem_nhdsGT_iff_exists_Ioo_subset.mp hP
  have hδ : 0 < δ := hδ
  obtain ⟨T, hT⟩ := eventually_atTop.mp hP'
  obtain ⟨r, hr, hQr⟩ := Metric.eventually_nhds_iff.mp (hQ.and hQ')
  refine ⟨δ / 2, half_pos hδ, max T δ, lt_max_of_lt_right (by linarith), min (r / 2) (rate10 / 2), lt_min (half_pos hr) (half_pos rate10_pos),
    (min_le_right _ _).trans_lt (by linarith [rate10_pos]), fun tau lam ht hh hl => ?_⟩
  have hl' := hQr (y := lam) (by rw [Real.dist_eq]; exact (hl.trans (min_le_left _ _)).trans_lt (by linarith))
  rcases hh with hh | hh
  · exact (hn (hPδ ⟨ht, by linarith⟩) hl'.1).le
  · exact (hw (hT tau ((le_max_left _ _).trans hh)) hl'.2).le

/-- Somewhere between the chances are even. -/
lemma pair_even : ∃ tau, 0 < tau ∧ pair tau rate10 = log (1 / 4) := by
  have hl := rate10_pos
  have n := part_narrow.comp ((tendsto_id (x := 𝓝[>] (0:ℝ))).prodMk (tendsto_const_nhds (x := rate10)))
  have w := part_wide.comp ((tendsto_id (x := atTop (α := ℝ))).prodMk (tendsto_const_nhds (x := rate10)))
  obtain ⟨x, hx, hx0⟩ := ((n.eventually (gt_mem_nhds (show (1:ℝ) / 10 < 1 / 2 by norm_num))).and self_mem_nhdsWithin).exists
  obtain ⟨y, hy, hy0⟩ := ((w.eventually (lt_mem_nhds (show (1:ℝ) / 2 < 9 / 10 by norm_num))).and (eventually_gt_atTop 0)).exists
  have cont : ContinuousOn (fun tau => part tau rate10) (Ioi 0) := fun tau ht => by
    have h₁ := alive_anti hl (show -tau < 9 * tau by linarith [mem_Ioi.mp ht])
    simp only at h₁
    have h₂ := sub_ne_zero.mpr h₁.ne'
    have c₁ : ContinuousAt (fun tau => alive (-tau) rate10) tau := by unfold alive; fun_prop
    have c₂ : ContinuousAt (fun tau => alive (9 * tau) rate10) tau := by unfold alive; fun_prop
    exact ((c₁.sub continuousAt_const).div (c₁.sub c₂) h₂).continuousWithinAt
  obtain ⟨tau, ht, e⟩ := isPreconnected_Ioi.intermediate_value hx0 hy0 cont ⟨le_of_lt hx, le_of_lt hy⟩
  refine ⟨tau, ht, ?_⟩
  simp only at e
  unfold pair
  rw [e, ← log_mul (by norm_num) (by norm_num)]; norm_num

/-! ## The units without a window -/

/-- What nine found failed at 1 and one still running add, at the rate `lam`. -/
noncomputable def open10 (lam : ℝ) : ℝ := 9 * log (1 - exp (-lam)) - lam

lemma exp_rate10 : exp (-rate10) = 1 / 10 := by unfold rate10; rw [← log_inv, exp_log (by norm_num)]; norm_num

lemma open10_risesFalls : RisesFalls open10 (Ioi 0) rate10 := by
  have d1 : ∀ r : ℝ, 0 < r → HasDerivAt open10 (9 * rateSlope 1 r - 1) r := by
    intro r hr
    have h1 := hasDeriv_logMass one_pos hr
    simp only [one_mul] at h1
    exact (h1.const_mul 9).sub (hasDerivAt_id r)
  refine StrictConcaveOn.risesFalls ?_ rate10_pos ?_
  · refine strictConcaveOn_of_deriv2_neg' (convex_Ioi 0) (fun r hr => (d1 r hr).continuousAt.continuousWithinAt) ?_
    intro r hr
    have hr : 0 < r := hr
    have e : deriv open10 =ᶠ[𝓝 r] fun r => 9 * rateSlope 1 r - 1 := by
      filter_upwards [Ioi_mem_nhds hr] with x hx using (d1 x hx).deriv
    have h := (((hasDeriv_rateSlope one_pos hr).const_mul 9).sub_const 1).deriv
    simp only [Function.iterate_succ, Function.iterate_zero, Function.comp, id]
    rw [e.deriv_eq, h]
    have hs : 0 < sinh (1 * r / 2) := sinh_pos_iff.mpr (by positivity)
    have : 0 < (1 / (2 * sinh (1 * r / 2))) ^ 2 := by positivity
    linarith
  · intro x hx
    have hx : 0 < x := hx
    have hy := one_sub_exp_pos hx
    have h1 := log_le_sub_one_of_pos (show 0 < (1 - exp (-x)) / (9 / 10) by positivity)
    have h2 := log_le_sub_one_of_pos (show 0 < exp (-x) / (1 / 10) by positivity)
    rw [log_div hy.ne' (by norm_num)] at h1
    rw [log_div (exp_ne_zero _) (by norm_num), log_exp] at h2
    have h3 : rate10 = - log (1 / 10) := by rw [rate10, ← log_inv]; norm_num
    unfold open10
    rw [exp_rate10, h3, show (1 : ℝ) - 1 / 10 = 9 / 10 by norm_num]
    linarith

/-- Off `rate10` they add less, by a number. -/
lemma open10_gap {r : ℝ} (hr : 0 < r) (hr1 : r < rate10) : ∃ m > 0, ∀ x, 0 < x → r ≤ |x - rate10| → open10 x ≤ open10 rate10 - m := by
  have hk := open10_risesFalls
  have h₁ := hk.lt (a' := rate10 - r) (by simp only [mem_Ioi]; linarith) (by linarith)
  have h₂ := hk.lt (a' := rate10 + r) (by simp only [mem_Ioi]; linarith [rate10_pos]) (by linarith)
  refine ⟨min (open10 rate10 - open10 (rate10 - r)) (open10 rate10 - open10 (rate10 + r)), lt_min (by linarith) (by linarith), fun x hx hd => ?_⟩
  have m₁ := min_le_left (open10 rate10 - open10 (rate10 - r)) (open10 rate10 - open10 (rate10 + r))
  have m₂ := min_le_right (open10 rate10 - open10 (rate10 - r)) (open10 rate10 - open10 (rate10 + r))
  rcases le_abs.mp hd with h | h
  · have := hk.2.2.antitoneOn (a := rate10 + r) (b := x) ⟨by simp only [mem_Ioi]; linarith, by simp only [mem_Ici]; linarith⟩ ⟨hx, by simp only [mem_Ici]; linarith⟩ (by linarith)
    linarith
  · have := hk.2.1.monotoneOn (a := x) (b := rate10 - r) ⟨hx, by simp only [mem_Iic]; linarith⟩ ⟨by simp only [mem_Ioi]; linarith, by simp only [mem_Iic]; linarith⟩ (by linarith)
    linarith

/-! ## The data -/

/-- The two rows of a window from `e ^ (- s)` to `e ^ (9 s)`. -/
noncomputable def pairRows (n : ℕ) (s : ℝ) : List Row :=
  [⟨.failedBy 1, exp (-s), (exp (9 * s) : ℝ), (n : ℝ)⟩, ⟨.running 1, exp (-s), (exp (9 * s) : ℝ), (n : ℝ)⟩]

/-- The data. -/
noncomputable def levelData (N n K : ℕ) (rho : ℝ) : List Row :=
  [⟨.failedBy 1, 0, ⊤, ((9 * N : ℕ) : ℝ)⟩, ⟨.running 1, 0, ⊤, (N : ℝ)⟩] ++ (List.range K).flatMap fun i => pairRows n (rho ^ i)

lemma mem_levelData {N n K : ℕ} {rho : ℝ} {row : Row} (h : row ∈ levelData N n K rho) :
    row = ⟨.failedBy 1, 0, ⊤, ((9 * N : ℕ) : ℝ)⟩ ∨ row = ⟨.running 1, 0, ⊤, (N : ℝ)⟩ ∨
      ∃ i : ℕ, row = ⟨.failedBy 1, exp (-(rho ^ i)), (exp (9 * rho ^ i) : ℝ), (n : ℝ)⟩ ∨ row = ⟨.running 1, exp (-(rho ^ i)), (exp (9 * rho ^ i) : ℝ), (n : ℝ)⟩ := by
  simp only [levelData, pairRows, List.mem_append, List.mem_cons, List.not_mem_nil, or_false, List.mem_flatMap] at h
  rcases h with (h | h) | ⟨i, -, h⟩
  · exact Or.inl h
  · exact Or.inr (Or.inl h)
  · exact Or.inr (Or.inr ⟨i, h⟩)

lemma levelData_legal {N n K : ℕ} {rho : ℝ} (hN : 0 < N) (hn : 0 < n) (hr : 0 < rho) : ∀ row ∈ levelData N n K rho, row.Legal := by
  intro row h
  have hN' : (0:ℝ) < N := Nat.cast_pos.mpr hN
  have hn' : (0:ℝ) < n := Nat.cast_pos.mpr hn
  rcases mem_levelData h with rfl | rfl | ⟨i, rfl | rfl⟩
  · exact ⟨by push_cast; positivity, le_rfl, one_pos, le_top⟩
  · exact ⟨hN', le_rfl, zero_le_one, WithTop.coe_lt_top _⟩
  all_goals
    have hs : 0 < rho ^ i := by positivity
    have h1 : exp (-(rho ^ i)) < 1 := by rw [exp_lt_one_iff]; linarith
    have h2 : 1 < exp (9 * rho ^ i) := by rw [one_lt_exp_iff]; positivity
  · exact ⟨hn', (exp_pos _).le, h1, WithTop.coe_le_coe.mpr h2.le⟩
  · exact ⟨hn', (exp_pos _).le, h1.le, WithTop.coe_lt_coe.mpr h2⟩

/-- With (D): the units still running at the age 1 and those found failed then. -/
lemma levelData_apart (N n K : ℕ) (rho : ℝ) : Apart (levelData N n K rho) := by
  refine ⟨1, 1, ⟨⟨.running 1, 0, ⊤, (N : ℝ)⟩, by simp [levelData], rfl, one_pos⟩, ⟨⟨.failedBy 1, 0, ⊤, ((9 * N : ℕ) : ℝ)⟩, by simp [levelData], rfl, WithTop.coe_lt_top _⟩, Or.inr ⟨rfl, ?_⟩⟩
  intro row h
  rcases mem_levelData h with rfl | rfl | ⟨i, rfl | rfl⟩ <;> rfl

lemma logLik_pairRows {b lam : ℝ} (hb : 0 < b) (hl : 0 < lam) (n : ℕ) {s : ℝ} (hs : 0 < s) : logLik (pairRows n s) (scaleAt b lam) b = n * pair (b * s) lam := by
  have ht : 0 < b * s := mul_pos hb hs
  have e₁ : surv (scaleAt b lam) b (exp (-s)) = alive (-(b * s)) lam := by rw [surv_exp hb hl, alive]; congr 4; ring
  have e₂ : surv (scaleAt b lam) b (exp (9 * s)) = alive (9 * (b * s)) lam := by rw [surv_exp hb hl, alive]; congr 4; ring
  have e₃ : surv (scaleAt b lam) b 1 = alive 0 lam := by rw [surv_one hb hl, alive, exp_zero, one_mul]
  have h₁ := alive_anti hl (show -(b * s) < 0 by linarith)
  have h₂ := alive_anti hl (show 0 < 9 * (b * s) by linarith)
  simp only at h₁ h₂
  simp only [logLik, pairRows, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Row.logLik, Row.seenChance, Row.windowChance, between, e₁, e₂, e₃]
  unfold pair
  rw [other_part ht hl, part, log_div (by linarith) (by linarith), log_div (by linarith) (by linarith)]; ring

/-- The log-likelihood of the data in the shape and the rate. -/
lemma lik_data {b lam rho : ℝ} (hb : 0 < b) (hl : 0 < lam) (hr : 0 < rho) (N n K : ℕ) :
    logLik (levelData N n K rho) (scaleAt b lam) b = N * open10 lam + n * ∑ i ∈ Finset.range K, pair (b * rho ^ i) lam := by
  have w : ∀ K : ℕ, logLik ((List.range K).flatMap fun i => pairRows n (rho ^ i)) (scaleAt b lam) b = n * ∑ i ∈ Finset.range K, pair (b * rho ^ i) lam := fun K => by
    induction K with
    | zero => simp [logLik]
    | succ K ih =>
      rw [List.range_succ, List.flatMap_append, logLik_append, ih, Finset.sum_range_succ]
      simp only [List.flatMap_cons, List.flatMap_nil, List.append_nil]
      rw [logLik_pairRows hb hl n (by positivity)]; ring
  rw [levelData, logLik_append, w]
  congr 1
  simp only [logLik, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Row.logLik, Row.seenChance, Row.windowChance, between, surv_one hb hl, surv_zero hb, log_one, log_exp, open10]
  push_cast; ring

/-- A sum of `K` numbers of which one at most is above `c`, and none above `C`. -/
lemma sum_one_high {F : ℕ → ℝ} {c C : ℝ} {K : ℕ} (hK : 0 < K) (hcC : c ≤ C) (all : ∀ i < K, F i ≤ C) (one : ∀ i j, i < j → j < K → F i ≤ c ∨ F j ≤ c) :
    ∑ i ∈ Finset.range K, F i ≤ (K - 1) * c + C := by
  by_cases h : ∃ i < K, c < F i
  · obtain ⟨i, hi, hc⟩ := h
    rw [← Finset.add_sum_erase _ _ (Finset.mem_range.mpr hi)]
    have : ∑ j ∈ (Finset.range K).erase i, F j ≤ ∑ j ∈ (Finset.range K).erase i, c := Finset.sum_le_sum fun j hj => by
      obtain ⟨hne, hj⟩ := Finset.mem_erase.mp hj
      have hj := Finset.mem_range.mp hj
      rcases lt_or_gt_of_ne hne with k | k
      · exact (one j i k hi).resolve_right (not_le.mpr hc)
      · exact (one i j k hj).resolve_left (not_le.mpr hc)
    rw [Finset.sum_const, Finset.card_erase_of_mem (Finset.mem_range.mpr hi), Finset.card_range, nsmul_eq_mul, Nat.cast_pred hK] at this
    linarith [all i hi]
  · push Not at h
    have : ∑ j ∈ Finset.range K, F j ≤ ∑ j ∈ Finset.range K, c := Finset.sum_le_sum fun j hj => h j (Finset.mem_range.mp hj)
    rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul] at this
    linarith

/-- **Data with `K` tops of about the same height**: for every `K` and `ε > 0` there are data, units looked at once with whole counts, and shapes `e 0 < a 0 < e 1 < a 1 < ... < e K`, such
that no `ℓ*` is above that at an `a i` by more than `ε`, and that at each `e j` is lower than each of them by more than `17 ε`. -/
theorem level_tops (K : ℕ) {ε : ℝ} (hε : 0 < ε) : ∃ rows : List Row, (∀ row ∈ rows, row.Legal) ∧ Apart rows ∧ (∀ row ∈ rows, ∃ n : ℕ, row.n = n) ∧
    (∀ row ∈ rows, row.seen = .failedBy 1 ∨ row.seen = .running 1) ∧ ∃ e a : ℕ → ℝ, 0 < e 0 ∧ (∀ i, e i < a i ∧ a i < e (i + 1)) ∧
      (∀ i < K, ∀ x, 0 < x → highest rows x ≤ highest rows (a i) + ε) ∧ ∀ i < K, ∀ j ≤ K, highest rows (e j) < highest rows (a i) - 17 * ε := by
  have whole : ∀ (N n : ℕ) (rho : ℝ), ∀ row ∈ levelData N n K rho, ∃ n : ℕ, row.n = n := fun N n rho row h => by
    rcases mem_levelData h with rfl | rfl | ⟨i, rfl | rfl⟩ <;> exact ⟨_, rfl⟩
  have once : ∀ (N n : ℕ) (rho : ℝ), ∀ row ∈ levelData N n K rho, row.seen = .failedBy 1 ∨ row.seen = .running 1 := fun N n rho row h => by
    rcases mem_levelData h with rfl | rfl | ⟨i, rfl | rfl⟩
    exacts [Or.inl rfl, Or.inr rfl, Or.inl rfl, Or.inr rfl]
  rcases Nat.eq_zero_or_pos K with rfl | hK
  · refine ⟨levelData 1 1 0 1, levelData_legal one_pos one_pos one_pos, levelData_apart _ _ _ _, whole _ _ _, once _ _ _, fun i => 2 * i + 1, fun i => 2 * i + 2, by norm_num, fun i => ?_,
      fun i hi => absurd hi (Nat.not_lt_zero i), fun i hi => absurd hi (Nat.not_lt_zero i)⟩
    push_cast; constructor <;> linarith
  have K1 : (1:ℝ) ≤ K := Nat.one_le_cast.mpr hK
  set S₀ := log (9 / 100 : ℝ) with hS₀
  set S₁ := log (1 / 4 : ℝ) with hS₁
  have hS : 0 < S₁ - S₀ := sub_pos.mpr (log_lt_log (by norm_num) (by norm_num))
  have S1neg : S₁ < 0 := log_neg (by norm_num) (by norm_num)
  -- the number of units in the windows
  obtain ⟨n, hn⟩ := exists_nat_gt (19 * ε / (S₁ - S₀))
  have hn' : (0:ℝ) < n := lt_trans (by positivity) hn
  have hn0 : 0 < n := Nat.cast_pos.mp hn'
  rw [div_lt_iff₀ hS] at hn
  set η := min (S₁ - S₀) (ε / (4 * (K * n))) with hη
  have η0 : 0 < η := lt_min hS (by positivity)
  have η1 : η ≤ S₁ - S₀ := min_le_left _ _
  have η2 : n * (K * η) ≤ ε / 4 := by
    have := min_le_right (S₁ - S₀) (ε / (4 * (K * n)))
    have := mul_le_mul_of_nonneg_left this (show (0:ℝ) ≤ K * n by positivity)
    calc n * (K * η) = K * n * η := by ring
      _ ≤ K * n * (ε / (4 * (K * n))) := this
      _ = ε / 4 := by field_simp
  obtain ⟨δ, hδ, T, hT, r, hr, hr1, far⟩ := pair_far η0
  obtain ⟨tau, htau, even⟩ := pair_even
  -- the scales, far apart
  set θ := min δ (tau / 2) with hθ
  have θ0 : 0 < θ := lt_min hδ (half_pos htau)
  have θ1 : θ ≤ δ := min_le_left _ _
  have θ2 : θ ≤ tau / 2 := min_le_right _ _
  have hT0 : 0 < T := hδ.trans hT
  set rho := θ / (2 * (T + tau + 1)) with hrho
  have rho0 : 0 < rho := by positivity
  have erho : rho * (2 * (T + tau + 1)) = θ := by rw [hrho]; field_simp
  have rT : rho * T < θ := by nlinarith
  have rt : rho * tau < θ := by nlinarith
  have r1 : rho < 1 := by nlinarith
  -- the units without a window
  obtain ⟨m, hm, gap⟩ := open10_gap hr hr1
  obtain ⟨N, hN⟩ := exists_nat_gt (n * (K * (-S₀) + K) / m + 1)
  have S0neg : S₀ < 0 := by linarith
  have hNbig : (n:ℝ) * (K * (-S₀)) ≤ N * m := by
    have h₁ : (n:ℝ) * (K * (-S₀) + K) / m < N := by linarith
    rw [div_lt_iff₀ hm] at h₁
    have : (0:ℝ) ≤ n * K := by positivity
    linarith
  have hN0 : 0 < N := by
    have : (0:ℝ) < N := by
      have : 0 ≤ (n:ℝ) * (K * (-S₀) + K) / m := div_nonneg (mul_nonneg hn'.le (by nlinarith)) hm.le
      linarith
    exact Nat.cast_pos.mp this
  have hN' : (0:ℝ) < N := Nat.cast_pos.mpr hN0
  set rows := levelData N n K rho with hrows
  have hL : ∀ row ∈ rows, row.Legal := levelData_legal hN0 hn0 rho0
  have hD : Apart rows := levelData_apart _ _ _ _
  have pr : ∀ i : ℕ, 0 < rho ^ i := fun i => by positivity
  -- what the pairs add at all rates near `rate10`, and what all add at the others
  have others : ∀ b lam, 0 < b → 0 < lam → r < |lam - rate10| → ∀ x, 0 < x → x = b → logLik rows (scaleAt x lam) x ≤ N * open10 rate10 + n * (K * S₀) := fun b lam hb hl hd x hx e => by
    subst e
    rw [hrows, lik_data hx hl rho0]
    have h₁ : ∑ i ∈ Finset.range K, pair (x * rho ^ i) lam ≤ 0 := Finset.sum_nonpos fun i _ => (pair_le (mul_pos hx (pr i)) hl).trans S1neg.le
    have h₂ := mul_le_mul_of_nonneg_left (gap lam hl hd.le) hN'.le
    have h₃ := mul_nonpos_of_nonneg_of_nonpos hn'.le h₁
    linarith
  have near_open : ∀ lam, 0 < lam → N * open10 lam ≤ N * open10 rate10 := fun lam hl => mul_le_mul_of_nonneg_left (open10_risesFalls.le (a' := lam) hl) hN'.le
  -- no member is above `E + ε / 4`
  set E := N * open10 rate10 + n * ((K - 1) * S₀ + S₁) with hE
  have upper : ∀ b, 0 < b → highest rows b ≤ E + ε / 4 := fun b hb => by
    refine highest_le' fun alpha ha => ?_
    have hl : 0 < alpha ^ (-b) := rpow_pos_of_pos ha _
    rw [← scaleAt_rate ha hb]
    set lam := alpha ^ (-b)
    by_cases hd : |lam - rate10| ≤ r
    · rw [hrows, lik_data hb hl rho0]
      have h₁ : ∑ i ∈ Finset.range K, pair (b * rho ^ i) lam ≤ (K - 1) * (S₀ + η) + S₁ := by
        refine sum_one_high hK (by linarith) (fun i _ => pair_le (mul_pos hb (pr i)) hl) fun i j hij _ => ?_
        by_cases c : T ≤ b * rho ^ i
        · exact Or.inl (by linarith [(abs_le.mp (far _ lam (mul_pos hb (pr i)) (Or.inr c) hd)).2])
        · refine Or.inr (by
            have small : b * rho ^ j ≤ δ := by
              have : rho ^ j ≤ rho ^ i * rho := by rw [← pow_succ]; exact pow_le_pow_of_le_one rho0.le r1.le hij
              calc b * rho ^ j ≤ b * (rho ^ i * rho) := mul_le_mul_of_nonneg_left this hb.le
                _ = rho * (b * rho ^ i) := by ring
                _ ≤ rho * T := mul_le_mul_of_nonneg_left (not_le.mp c).le rho0.le
                _ ≤ δ := rT.le.trans θ1
            linarith [(abs_le.mp (far _ lam (mul_pos hb (pr j)) (Or.inl small) hd)).2])
      have h₂ := mul_le_mul_of_nonneg_left h₁ hn'.le
      have h₃ := near_open lam hl
      have h₄ : (n:ℝ) * ((K - 1) * η) ≤ n * (K * η) := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right (by linarith) η0.le) hn'.le
      have h₅ : (n:ℝ) * ((K - 1) * (S₀ + η) + S₁) = n * ((K - 1) * S₀ + S₁) + n * ((K - 1) * η) := by ring
      linarith
    · have h₁ := others b lam hb hl (not_le.mp hd) b hb rfl
      have h₂ : (n:ℝ) * (K * S₀) ≤ n * ((K - 1) * S₀ + S₁) := mul_le_mul_of_nonneg_left (by linarith) hn'.le
      linarith
  refine ⟨rows, hL, hD, whole _ _ _, once _ _ _, fun j => θ / rho ^ j, fun j => tau / rho ^ j, by simpa using θ0, fun i => ⟨?_, ?_⟩, ?_⟩
  · exact div_lt_div_of_pos_right (by linarith) (pr i)
  · rw [div_lt_div_iff₀ (pr i) (pr (i + 1)), pow_succ]
    have := mul_lt_mul_of_pos_right rt (pr i)
    linarith
  -- the tops
  have apos : ∀ j : ℕ, 0 < tau / rho ^ j := fun j => div_pos htau (pr j)
  have tops : ∀ j < K, E - ε / 4 ≤ highest rows (tau / rho ^ j) := fun j hj => by
    refine le_trans ?_ (logLik_le_highest hL hD (scaleAt_pos rate10_pos) (apos j) (alpha := scaleAt (tau / rho ^ j) rate10))
    rw [hrows, lik_data (apos j) rate10_pos rho0]
    have h₁ : (K - 1) * (S₀ - η) + S₁ ≤ ∑ i ∈ Finset.range K, pair (tau / rho ^ j * rho ^ i) rate10 := by
      rw [← Finset.add_sum_erase _ _ (Finset.mem_range.mpr hj)]
      have e : pair (tau / rho ^ j * rho ^ j) rate10 = S₁ := by rw [div_mul_cancel₀ _ (pr j).ne', even]
      have : ∑ i ∈ (Finset.range K).erase j, (S₀ - η) ≤ ∑ i ∈ (Finset.range K).erase j, pair (tau / rho ^ j * rho ^ i) rate10 := Finset.sum_le_sum fun i hi => by
        obtain ⟨hne, -⟩ := Finset.mem_erase.mp hi
        have p := mul_pos (apos j) (pr i)
        have side : tau / rho ^ j * rho ^ i ≤ δ ∨ T ≤ tau / rho ^ j * rho ^ i := by
          rcases lt_or_gt_of_ne hne with k | k
          · refine Or.inr ?_
            have : rho ^ j ≤ rho ^ i * rho := by rw [← pow_succ]; exact pow_le_pow_of_le_one rho0.le r1.le k
            rw [div_mul_eq_mul_div, le_div_iff₀ (pr j)]
            calc T * rho ^ j ≤ T * (rho ^ i * rho) := mul_le_mul_of_nonneg_left this hT0.le
              _ = rho * T * rho ^ i := by ring
              _ ≤ tau * rho ^ i := mul_le_mul_of_nonneg_right (by linarith) (pr i).le
          · refine Or.inl ?_
            have : rho ^ i ≤ rho ^ j * rho := by rw [← pow_succ]; exact pow_le_pow_of_le_one rho0.le r1.le k
            rw [div_mul_eq_mul_div, div_le_iff₀ (pr j)]
            calc tau * rho ^ i ≤ tau * (rho ^ j * rho) := mul_le_mul_of_nonneg_left this htau.le
              _ = rho * tau * rho ^ j := by ring
              _ ≤ δ * rho ^ j := mul_le_mul_of_nonneg_right (by linarith) (pr j).le
        linarith [(abs_le.mp (far _ rate10 p side (by simpa using hr.le))).1]
      rw [Finset.sum_const, Finset.card_erase_of_mem (Finset.mem_range.mpr hj), Finset.card_range, nsmul_eq_mul, Nat.cast_pred hK] at this
      rw [e]; linarith
    have h₂ := mul_le_mul_of_nonneg_left h₁ hn'.le
    have h₄ : (n:ℝ) * ((K - 1) * η) ≤ n * (K * η) := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right (by linarith) η0.le) hn'.le
    have h₅ : (n:ℝ) * ((K - 1) * (S₀ - η) + S₁) = n * ((K - 1) * S₀ + S₁) - n * ((K - 1) * η) := by ring
    linarith
  -- the valleys
  have epos : ∀ j : ℕ, 0 < θ / rho ^ j := fun j => div_pos θ0 (pr j)
  have valleys : ∀ j : ℕ, highest rows (θ / rho ^ j) ≤ N * open10 rate10 + n * (K * S₀) + ε / 4 := fun j => by
    refine highest_le' fun alpha ha => ?_
    have hb := epos j
    have hl : 0 < alpha ^ (-(θ / rho ^ j)) := rpow_pos_of_pos ha _
    rw [← scaleAt_rate ha hb]
    set lam := alpha ^ (-(θ / rho ^ j))
    by_cases hd : |lam - rate10| ≤ r
    · rw [hrows, lik_data hb hl rho0]
      have h₁ : ∑ i ∈ Finset.range K, pair (θ / rho ^ j * rho ^ i) lam ≤ ∑ i ∈ Finset.range K, (S₀ + η) := Finset.sum_le_sum fun i _ => by
        have p := mul_pos hb (pr i)
        have side : θ / rho ^ j * rho ^ i ≤ δ ∨ T ≤ θ / rho ^ j * rho ^ i := by
          rcases lt_or_ge i j with k | k
          · refine Or.inr ?_
            have : rho ^ j ≤ rho ^ i * rho := by rw [← pow_succ]; exact pow_le_pow_of_le_one rho0.le r1.le k
            rw [div_mul_eq_mul_div, le_div_iff₀ (pr j)]
            calc T * rho ^ j ≤ T * (rho ^ i * rho) := mul_le_mul_of_nonneg_left this hT0.le
              _ = rho * T * rho ^ i := by ring
              _ ≤ θ * rho ^ i := mul_le_mul_of_nonneg_right rT.le (pr i).le
          · refine Or.inl ?_
            rw [div_mul_eq_mul_div, div_le_iff₀ (pr j)]
            exact mul_le_mul θ1 (pow_le_pow_of_le_one rho0.le r1.le k) (pr i).le hδ.le
        linarith [(abs_le.mp (far _ lam p side hd)).2]
      rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul] at h₁
      have h₂ := mul_le_mul_of_nonneg_left h₁ hn'.le
      have h₃ := near_open lam hl
      have h₅ : (n:ℝ) * (K * (S₀ + η)) = n * (K * S₀) + n * (K * η) := by ring
      linarith
    · have h₁ := others _ lam hb hl (not_le.mp hd) _ hb rfl
      linarith
  have drop : (n:ℝ) * ((K - 1) * S₀ + S₁) = n * (K * S₀) + n * (S₁ - S₀) := by ring
  refine ⟨fun i hi x hx => ?_, fun i hi j _ => ?_⟩
  · have := upper x hx; have := tops i hi; linarith
  · have := valleys j; have := tops i hi; linarith

/-- **Theorem 2 (c)** of solved_many_peaks.rst: no number of looks holds for all data. For every `K` and `ε > 0` there are data, units looked at once at the age 1 with whole counts, and a
stretch from `b₀` to `B`, such that the method with the ceilings of Lemma 1 (`OfLemma1`: with any `C` for each piece that Lemma 1 allows) looks at `K` pieces at least before it stops,
however the values that raise `H` besides are chosen. -/
theorem no_number_of_looks (K : ℕ) {ε : ℝ} (hε : 0 < ε) : ∃ rows : List Row, (∀ row ∈ rows, row.Legal) ∧ Apart rows ∧ (∀ row ∈ rows, ∃ n : ℕ, row.n = n) ∧
    (∀ row ∈ rows, row.seen = .failedBy 1 ∨ row.seen = .running 1) ∧ ∃ b₀ B : ℝ, 0 < b₀ ∧ b₀ < B ∧ ∀ (U : ℝ → ℝ → ℝ) (d : ℝ → ℝ) (L : ℝ) (s : ℕ → State) (N : ℕ) (H : ℝ),
      OfLemma1 (highest rows) d U b₀ B → IsLUB (values rows) L → Rounds (highest rows) U b₀ B L s N → H ≤ L → (∀ p ∈ kept U (s N) H, U p.1 p.2 ≤ H + ε) →
        K ≤ ∑ k ∈ Finset.range (N + 1), (s k).pieces.length := by
  obtain ⟨rows, hL, hD, hw, ho, e, a, e0, order, high, low⟩ := level_tops K hε
  have up : ∀ i j, i ≤ j → e i ≤ e j := fun i j hij => by
    induction j, hij using Nat.le_induction with
    | base => exact le_rfl
    | succ j _ ih => exact ih.trans ((order j).1.trans (order j).2).le
  have epos : ∀ i, 0 < e i := fun i => e0.trans_le (up 0 i (Nat.zero_le i))
  refine ⟨rows, hL, hD, hw, ho, e 0, e (K + 1), e0, ((order 0).1.trans (order 0).2).trans_le (up 1 _ (by omega)), fun U d L s N H hU hlub hR hH hstop => ?_⟩
  have lub := (same_bound hL hD).mpr hlub
  -- the highest shape of each strip
  have ex : ∀ i, ∃ t, i < K → t ∈ Ioo (e i) (e (i + 1)) ∧ (∀ x ∈ Icc (e i) (e (i + 1)), highest rows x ≤ highest rows t) := fun i => by
    by_cases hi : i < K
    · have hle := ((order i).1.trans (order i).2).le
      obtain ⟨t, ht, top⟩ := isCompact_Icc.exists_isMaxOn (nonempty_Icc.mpr hle) ((highest_smooth hL hD).mono fun x (hx : x ∈ Icc (e i) (e (i + 1))) => (epos i).trans_le hx.1)
      have ha : highest rows (a i) ≤ highest rows t := top ⟨(order i).1.le, (order i).2.le⟩
      refine ⟨t, fun _ => ⟨⟨lt_of_le_of_ne ht.1 fun c => ?_, lt_of_le_of_ne ht.2 fun c => ?_⟩, fun x hx => top hx⟩⟩
      · have := low i hi i hi.le; rw [c] at this; linarith
      · have := low i hi (i + 1) hi; rw [← c] at this; linarith
    · exact ⟨0, fun hc => absurd hc hi⟩
  choose t ht using ex
  obtain ⟨C, hC, -, near⟩ := hU (e 0) (e (K + 1)) le_rfl (((order 0).1.trans (order 0).2).trans_le (up 1 _ (by omega))) le_rfl
  have value : ∀ i < K, L - ε ≤ highest rows (t i) := fun i hi => by
    have h₁ : L ≤ highest rows (a i) + ε := lub.2 (by rintro _ ⟨x, hx, rfl⟩; exact high i hi x hx)
    linarith [(ht i hi).2 (a i) ⟨(order i).1.le, (order i).2.le⟩]
  refine looks_at_least (((order 0).1.trans (order 0).2).trans_le (up 1 _ (by omega))) hU hR hH hε hstop (t := t) (z := fun i => e (i + 1)) (fun i hi => ?_) fun i hi => ?_
  · obtain ⟨h₁, h₂⟩ := ht i hi
    have h₃ : t i ∈ Ioo (e 0) (e (K + 1)) := ⟨(up 0 i (Nat.zero_le i)).trans_lt h₁.1, h₁.2.trans_le (up _ _ (by omega))⟩
    refine ⟨⟨h₃.1.le, h₃.2.le⟩, ?_, value i hi⟩
    rw [← slope_is near h₃]
    exact IsLocalMax.deriv_eq_zero ((show ∀ᶠ x in 𝓝 (t i), x ∈ Icc (e i) (e (i + 1)) from Icc_mem_nhds h₁.1 h₁.2).mono fun x hx => h₂ x hx)
  · refine ⟨⟨(ht i (by omega)).1.2.le, (ht (i + 1) hi).1.1.le⟩, ?_⟩
    have h₁ := low i (by omega) (i + 1) (by omega)
    have h₂ : highest rows (a i) ≤ L := lub.1 ⟨a i, (epos i).trans (order i).1, rfl⟩
    linarith

end Surpyval.SolvedManyPeaksLevel

#print axioms Surpyval.SolvedManyPeaksLevel.level_tops
#print axioms Surpyval.SolvedManyPeaksLevel.no_number_of_looks
