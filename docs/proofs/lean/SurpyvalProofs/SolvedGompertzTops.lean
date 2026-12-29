import SurpyvalProofs.SolvedGompertzRanges
import SurpyvalProofs.SolvedGompertzLooks
import SurpyvalProofs.SolvedManyPeaksTops

/-!
# The stretches about the best shapes of a Gompertz

Theorem 2 of `docs/proofs/solved_gompertz.rst`, as far as it is Theorem 3 (b) of the first page. Where the best shapes are finitely many, each with a best rate above 0 and a second slope of `ℓ*` below 0, the pieces left lie
after finitely many rounds in short stretches about them that do not meet, each of the third kind with one peak (`gomp_tops`, with `GAlone`); on each a shape is as near and as high as its slope says; and Newton's steps that are
kept in the stretch go to the best shape (`gomp_newton`). Theorem 3 (c) is `same_height` in `SolvedManyPeaksNewton.lean`, for any curve. The proofs are those of `SolvedManyPeaksTops.lean`.
-/

open Real Set Filter Topology

namespace Surpyval.SolvedGompertzTops

open SolvedManyPeaksMethod (State kept mem_kept)
open SolvedManyPeaksLooks SolvedManyPeaksBest SolvedManyPeaksCeiling SolvedManyPeaksNewton
open SolvedGompertzCurve SolvedGompertzPieces SolvedGompertzStrips SolvedGompertzKinds SolvedGompertzRanges SolvedGompertzLooks

variable {rows : List Row}

/-- Near a shape with a best rate above 0 there are such rates. -/
lemma g_rates_near (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {a c₀ : ℝ} (h0 : gRateSum rows a (exp c₀) = 0) :
    ∃ δ > 0, ∃ K : ℝ → ℝ, K a = c₀ ∧ ∀ b, |b - a| < δ → gRateSum rows b (exp (K b)) = 0 := by
  obtain ⟨μ, hμ, f, hall⟩ := g_ranges_shrink h hD h0 0
  obtain ⟨δ, hδ, hall⟩ := hall 1 one_pos
  have rates : ∀ b, ∃ c, |b - a| < δ → gRateSum rows b (exp c) = 0 := fun b => by
    by_cases hb : |b - a| < δ
    · obtain ⟨c, s, -, -, -, hdata⟩ := hall b b b ⟨le_rfl, le_rfl⟩ (by linarith [(abs_lt.mp hb).1]) (by linarith [(abs_lt.mp hb).2])
      have hb' : b ∈ Icc b b := ⟨le_rfl, le_rfl⟩
      obtain ⟨x, -, x0, hx⟩ := g_rate_near h (lineK_pos c 0 b b) hμ hdata.below hdata.delta (hdata.small b hb') (hdata.steep b hb')
      exact ⟨log (x * lineK c 0 b b), fun _ => by rw [exp_log (mul_pos x0 (lineK_pos _ _ _ _))]; exact hx⟩
    · exact ⟨0, fun hc => absurd hc hb⟩
  choose K hK using rates
  classical
  refine ⟨δ, hδ, Function.update K a c₀, by simp, fun b hb => ?_⟩
  by_cases e : b = a
  · subst e; simpa using h0
  · rw [Function.update_of_ne e]; exact hK b hb

/-- The two slopes of `ℓ*` where the best rates are above 0. -/
lemma gHighest_slopes (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {a δ : ℝ} {K : ℝ → ℝ} (hK : ∀ b, |b - a| < δ → gRateSum rows b (exp (K b)) = 0) {b : ℝ}
    (hb : |b - a| < δ) : deriv (gHighest rows) b = gLineSum rows 0 b (exp (K b)) ∧ HasDerivAt (gHighest rows) (deriv (gHighest rows) b) b ∧
      HasDerivAt (deriv (gHighest rows)) (gCurveBend rows 0 b (exp (K b))) b := by
  have key : ∀ x, |x - a| < δ → HasDerivAt (gHighest rows) (gLineSum rows 0 x (exp (K x))) x ∧ HasDerivAt (fun b => gLineSum rows 0 b (exp (K b))) (gCurveBend rows 0 x (exp (K x))) x := fun x hx => by
    obtain ⟨e, he, hin⟩ : ∃ e > 0, ∀ y ∈ Icc (x - e) (x + e), |y - a| < δ := by
      refine ⟨(δ - |x - a|) / 2, by linarith, fun y hy => ?_⟩
      have : |y - x| ≤ (δ - |x - a|) / 2 := abs_le.mpr ⟨by linarith [hy.1], by linarith [hy.2]⟩
      calc |y - a| = |(y - x) + (x - a)| := by congr 1; ring
        _ ≤ |y - x| + |x - a| := abs_add_le _ _
        _ < δ := by linarith
    obtain ⟨d₁, d₂⟩ := g_curve_slopes h hD (φ := 0) (u := x - e) (v := x + e) (K := K) (fun b hb => (hK b (hin b hb))) (b := x) ⟨by linarith, by linarith⟩
      (gBendSum_pos h hD x (exp_pos _))
    refine ⟨d₁.congr_of_eventuallyEq ?_, d₂⟩
    filter_upwards [Icc_mem_nhds (show x - e < x by linarith) (show x < x + e by linarith)] with y hy
    exact gHighest_at h hD (exp_pos _) (hK y (hin y hy))
  have near : ∀ᶠ x in 𝓝 b, |x - a| < δ := (isOpen_lt (by fun_prop) continuous_const).mem_nhds hb
  refine ⟨(key b hb).1.deriv, by rw [(key b hb).1.deriv]; exact (key b hb).1, ?_⟩
  exact (key b hb).2.congr_of_eventuallyEq (near.mono fun x hx => (key x hx).1.deriv)

lemma g_near_curveBend (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {b c : ℝ} (φ : ℝ) :
    ContinuousAt (fun x : ℝ × ℝ => gCurveBend rows φ x.1 (exp x.2)) (b, c) :=
  (g_near_bends h φ).add (((g_near_moves h φ).pow 2).div (g_near_bendSum h) (gBendSum_pos h hD b (exp_pos _)).ne')

/-- **About a best shape** `t` with a best rate above 0 and a second slope below 0: on every stretch short enough the second slope of `ℓ*` is at most `-c`, and the stretch is of
the third kind, with a slope above 0 at its left end and below 0 at its right. -/
theorem g_top_stretch (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {t c₀ : ℝ} (h0 : gRateSum rows t (exp c₀) = 0) (h1 : gLineSum rows 0 t (exp c₀) = 0)
    (h2 : gCurveBend rows 0 t (exp c₀) < 0) : ∃ c > 0, ∃ r₀ > 0, ∃ g' : ℝ → ℝ,
      (∀ b, |b - t| < r₀ → HasDerivAt (gHighest rows) (deriv (gHighest rows) b) b ∧ HasDerivAt (deriv (gHighest rows)) (g' b) b ∧ g' b ≤ -c) ∧ deriv (gHighest rows) t = 0 ∧
      ∀ r, 0 < r → r < r₀ → ∃ φ L R, GThirdKind rows φ (t - r) (t + r) L R ∧ 0 < L ∧ R < 0 := by
  obtain ⟨δ, hδ, K, hKt, hK⟩ := g_rates_near h hD h0
  have self : |t - t| < δ := by simpa using hδ
  have wide : ∀ b ∈ Icc (t - δ / 2) (t + δ / 2), |b - t| < δ := fun b hb => abs_lt.mpr ⟨by linarith [hb.1], by linarith [hb.2]⟩
  have Kc : ContinuousAt K t := (g_curve_continuous h hD (I := Icc (t - δ / 2) (t + δ / 2)) fun b hb => hK b (wide b hb)).continuousAt
    (Icc_mem_nhds (by linarith) (by linarith))
  have bc : ContinuousAt (fun b => gCurveBend rows 0 b (exp (K b))) t := by
    exact ContinuousAt.comp (f := fun b => (b, K b)) (x := t) (g_near_curveBend h hD 0) (continuousAt_id.prodMk Kc)
  set Q := gCurveBend rows 0 t (exp c₀) with hQ
  have low : ∀ᶠ b in 𝓝 t, gCurveBend rows 0 b (exp (K b)) < Q / 2 := bc.eventually (gt_mem_nhds (by simp only [hKt]; linarith))
  obtain ⟨δ₁, hδ₁, low⟩ := Metric.eventually_nhds_iff.mp low
  obtain ⟨φ, δ₂, hδ₂, third⟩ := g_third_near h hD h0 h2.ne
  set r₀ := min δ (min δ₁ δ₂) with hr₀
  have r1 : r₀ ≤ δ := min_le_left _ _
  have r2 : r₀ ≤ δ₁ := (min_le_right _ _).trans (min_le_left _ _)
  have r3 : r₀ ≤ δ₂ := (min_le_right _ _).trans (min_le_right _ _)
  have slopes : ∀ b, |b - t| < r₀ → HasDerivAt (gHighest rows) (deriv (gHighest rows) b) b ∧ HasDerivAt (deriv (gHighest rows)) (gCurveBend rows 0 b (exp (K b))) b ∧
      gCurveBend rows 0 b (exp (K b)) ≤ -(-Q / 2) := fun b hb => by
    obtain ⟨-, d₁, d₂⟩ := gHighest_slopes h hD hK (hb.trans_le r1)
    exact ⟨d₁, d₂, by have := low (y := b) (by rw [Real.dist_eq]; exact hb.trans_le r2); linarith⟩
  have zero : deriv (gHighest rows) t = 0 := by rw [(gHighest_slopes h hD hK self).1, hKt]; exact h1
  refine ⟨-Q / 2, by linarith, r₀, lt_min hδ (lt_min hδ₁ hδ₂), _, slopes, zero, fun r hr hrr => ?_⟩
  -- the slope at the two ends
  have inside : ∀ b ∈ Icc (t - r) (t + r), |b - t| < r₀ := fun b hb => abs_lt.mpr ⟨by linarith [hb.1], by linarith [hb.2]⟩
  have at_end : ∀ b ∈ Icc (t - r) (t + r), ∃ z ∈ Icc (t - r) (t + r), deriv (gHighest rows) b = (b - t) * gCurveBend rows 0 z (exp (K z)) := fun b hb => by
    obtain ⟨z, hz, e⟩ := mean_step (convex_Icc (t - r) (t + r)) (fun x hx => (slopes x (inside x hx)).2.1) (a := t) ⟨by linarith, by linarith⟩ hb
    exact ⟨z, hz, by rw [e, zero, zero_add]⟩
  have mu : t - r ∈ Icc (t - r) (t + r) := ⟨le_rfl, by linarith⟩
  have mv : t + r ∈ Icc (t - r) (t + r) := ⟨by linarith, le_rfl⟩
  have rate : ∀ {b k : ℝ}, |b - t| < δ → 0 < k → gRateSum rows b k = 0 → k = exp (K b) := fun {b k} hb hk e => by
    have s := g_best_rate h hD (hK b hb)
    rcases lt_trichotomy (log k) (K b) with c | c | c
    · have := s.2.1 _ c; rw [exp_log hk, e] at this; exact absurd this (lt_irrefl _)
    · rw [← c, exp_log hk]
    · have := s.2.2 _ c; rw [exp_log hk, e] at this; exact absurd this (lt_irrefl _)
  have line : ∀ {b k : ℝ}, |b - t| < δ → 0 < k → gRateSum rows b k = 0 → gLineSum rows φ b k = deriv (gHighest rows) b := fun {b k} hb hk e => by
    rw [g_line_same e φ 0, rate hb hk e, (gHighest_slopes h hD hK hb).1]
  have su : 0 < deriv (gHighest rows) (t - r) := by
    obtain ⟨z, hz, e⟩ := at_end _ mu
    have := (slopes z (inside z hz)).2.2
    rw [e]; nlinarith
  have sv : deriv (gHighest rows) (t + r) < 0 := by
    obtain ⟨z, hz, e⟩ := at_end _ mv
    have := (slopes z (inside z hz)).2.2
    rw [e]; nlinarith
  have iu := (inside _ mu).trans_le r1
  have iv := (inside _ mv).trans_le r1
  obtain ⟨L, R, hT⟩ := third (t - r) (t + r) (by linarith) (by linarith) (by linarith) (fun k hk e => by rw [line iu hk e]; exact su.ne') (fun k hk e => by rw [line iv hk e]; exact sv.ne)
  refine ⟨φ, L, R, hT, (g_third_is_curved h hD (by linarith) hT).2.mp ⟨fun k hk e => by rw [line iu hk e]; exact su, fun k hk e => by rw [line iv hk e]; exact sv⟩⟩

/-- What Theorem 3 (b) of the first page says of the stretch from `t - r` to `t + r` about the best shape `t`. -/
structure GAlone (rows : List Row) (t r c L : ℝ) : Prop where
  /-- it is of the third kind, with a peak -/
  third : ∃ φ l e, GThirdKind rows φ (t - r) (t + r) l e ∧ 0 < l ∧ e < 0
  /-- that peak is at `t`, and is the only one on it -/
  peak : ∃ κ, GPeak rows t κ ∧ ∀ b k, GPeak rows b k → b ∈ Icc (t - r) (t + r) → b = t ∧ k = κ
  /-- no other shape of it has the slope 0 -/
  slope : ∀ b ∈ Icc (t - r) (t + r), HasDerivAt (gHighest rows) (deriv (gHighest rows) b) b ∧ (0 ≤ deriv (gHighest rows) b → b ≤ t) ∧ (deriv (gHighest rows) b < 0 → t ≤ b) ∧
    (deriv (gHighest rows) b = 0 → b = t)
  /-- how far off a shape is, and how much lower -/
  near : ∀ b ∈ Icc (t - r) (t + r), |b - t| ≤ |deriv (gHighest rows) b| / c ∧ 0 ≤ L - gHighest rows b ∧ L - gHighest rows b ≤ deriv (gHighest rows) b ^ 2 / (2 * c)

lemma g_top_alone (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {t c₀ : ℝ} (h0 : gRateSum rows t (exp c₀) = 0) (h1 : gLineSum rows 0 t (exp c₀) = 0)
    (h2 : gCurveBend rows 0 t (exp c₀) < 0) : ∃ c > 0, ∃ r₀ > 0, ∀ c' r, 0 < c' → c' ≤ c → 0 < r → r < r₀ → GAlone rows t r c' (gHighest rows t) := by
  obtain ⟨c, hc, r₀, hr₀, g', slopes, zero, third⟩ := g_top_stretch h hD h0 h1 h2
  refine ⟨c, hc, r₀, hr₀, fun c' r hc' hcc hr hrr => ?_⟩
  have inside : ∀ b ∈ Icc (t - r) (t + r), |b - t| < r₀ := fun b hb => abs_lt.mpr ⟨by linarith [hb.1], by linarith [hb.2]⟩
  have mt : t ∈ Icc (t - r) (t + r) := ⟨by linarith, by linarith⟩
  have off := fun b (hb : b ∈ Icc (t - r) (t + r)) => off_by_slope (convex_Icc (t - r) (t + r)) (fun x hx => (slopes x (inside x hx)).1) (fun x hx => (slopes x (inside x hx)).2.1) hc'
    (fun x hx => by linarith [(slopes x (inside x hx)).2.2]) mt hb zero
  have sg : ∀ b ∈ Icc (t - r) (t + r), ∃ y < 0, deriv (gHighest rows) b = (b - t) * y := fun b hb => by
    obtain ⟨z, hz, e⟩ := mean_step (convex_Icc (t - r) (t + r)) (fun x hx => (slopes x (inside x hx)).2.1) mt hb
    exact ⟨g' z, by linarith [(slopes z (inside z hz)).2.2], by rw [e, zero, zero_add]⟩
  obtain ⟨φ, l, e, hT, hl, he⟩ := third r hr hrr
  have hC := g_third_is_curved h hD (by linarith) hT
  obtain ⟨beta, κ, hp, hb, only⟩ := (g_peaks_on_strip h hD hC.1).1 (hC.2.mpr ⟨hl, he⟩)
  have hbt : beta = t := by
    -- the slope is 0 at a peak
    obtain ⟨k0, f0, f1⟩ := g_peak_on_curve h hp 0
    have hb' : beta ∈ Icc (t - r) (t + r) := ⟨hb.1.le, hb.2.le⟩
    obtain ⟨δ, hδ, K, hKt, hK⟩ := g_rates_near h hD (c₀ := log κ) (by rw [exp_log k0]; exact f0)
    have := (gHighest_slopes h hD hK (b := beta) (by simpa using hδ)).1
    rw [hKt, exp_log k0, f1] at this
    obtain ⟨y, hy, e⟩ := sg beta hb'
    rw [this] at e
    have := (mul_eq_zero.mp e.symm).resolve_right hy.ne
    linarith
  subst hbt
  refine ⟨⟨φ, l, e, hT, hl, he⟩, ⟨κ, hp, only⟩, fun b hb => ?_, off⟩
  obtain ⟨y, hy, e⟩ := sg b hb
  refine ⟨(slopes b (inside b hb)).1, fun hp => ?_, fun hn => ?_, fun hz => ?_⟩
  · by_contra hc; rw [e] at hp; nlinarith [not_le.mp hc]
  · by_contra hc; rw [e] at hn; nlinarith [not_le.mp hc]
  · rw [e] at hz; have := (mul_eq_zero.mp hz).resolve_right hy.ne; linarith

variable {b₀ B C L : ℝ} {d : ℝ → ℝ} {s : ℕ → State}

/-- **Theorem 2** of solved_gompertz.rst, the stretches about the best shapes (Theorem 3 (b) of the first page), for the rows of a Gompertz with (D), with the ceilings of Lemma 1. The best shapes of the stretch are `tops`, all inside it, each
with a best rate above 0 (`e ^ c₀`) and a second slope of `ℓ*` below 0. Then there are `r` and `c` such that the stretches from `t - r` to `t + r` do not meet, each is as
`GAlone` says, and after finitely many rounds every piece left lies in one of them. -/
theorem gomp_tops (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) (hl : GLemma1 rows b₀ B C d) (hL : ∀ x, gHighest rows x ≤ L) (tops : Finset ℝ) (hne : tops.Nonempty)
    (inside : ∀ t ∈ tops, b₀ < t ∧ t < B) (best : ∀ t ∈ tops, gHighest rows t = L) (only : ∀ y, b₀ ≤ y → y ≤ B → gHighest rows y = L → y ∈ tops)
    (bend : ∀ t ∈ tops, ∃ c₀, gRateSum rows t (exp c₀) = 0 ∧ gCurveBend rows 0 t (exp c₀) < 0) (hR : ∀ K, Rounds (gHighest rows) (ceiling (gHighest rows) d C) b₀ B L s K) :
    ∃ r > 0, ∃ c > 0, (∀ t ∈ tops, b₀ < t - r ∧ t + r < B ∧ GAlone rows t r c L) ∧ (∀ t ∈ tops, ∀ t' ∈ tops, t ≠ t' → 2 * r < |t - t'|) ∧
      ∃ N, ∀ k ≥ N, ∀ p ∈ kept (ceiling (gHighest rows) d C) (s k) (s (k + 1)).H, ∃ t ∈ tops, t - r < p.1 ∧ p.2 < t + r := by
  have one : ∀ t ∈ tops, ∃ c > 0, ∃ r₀ > 0, ∀ c' r, 0 < c' → c' ≤ c → 0 < r → r < r₀ → GAlone rows t r c' L := fun t ht => by
    obtain ⟨c₀, h0, h2⟩ := bend t ht
    obtain ⟨δ, hδ, K, hKt, hK⟩ := g_rates_near h hD h0
    have ds := gHighest_slopes h hD hK (b := t) (by simpa using hδ)
    have : IsLocalMax (gHighest rows) t := Eventually.of_forall fun x => (hL x).trans (best t ht).ge
    have zero := this.hasDerivAt_eq_zero ds.2.1
    rw [ds.1, hKt] at zero
    have := g_top_alone h hD h0 zero h2
    rwa [best t ht] at this
  -- for `r` and `c` small enough all of it holds
  have ev : ∀ᶠ x in 𝓝[>] (0:ℝ), ∀ t ∈ tops, b₀ < t - x ∧ t + x < B ∧ GAlone rows t x x L := by
    refine (Finset.eventually_all tops).mpr fun t ht => ?_
    obtain ⟨c, hc, r₀, hr₀, hall⟩ := one t ht
    obtain ⟨i₁, i₂⟩ := inside t ht
    filter_upwards [Ioo_mem_nhdsGT (show (0:ℝ) < min (min c r₀) (min (t - b₀) (B - t)) from lt_min (lt_min hc hr₀) (lt_min (by linarith) (by linarith)))] with x hx
    have x1 := hx.2.trans_le ((min_le_left _ _).trans (min_le_left _ _))
    have x2 := hx.2.trans_le ((min_le_left _ _).trans (min_le_right _ _))
    have x3 := hx.2.trans_le ((min_le_right _ _).trans (min_le_left _ _))
    have x4 := hx.2.trans_le ((min_le_right _ _).trans (min_le_right _ _))
    exact ⟨by linarith, by linarith, hall x x hx.1 x1.le hx.1 x2⟩
  have ev₂ : ∀ᶠ x in 𝓝[>] (0:ℝ), ∀ t ∈ tops, ∀ t' ∈ tops, t ≠ t' → 2 * x < |t - t'| := by
    refine (Finset.eventually_all tops).mpr fun t _ => (Finset.eventually_all tops).mpr fun t' _ => ?_
    by_cases e : t = t'
    · exact Eventually.of_forall fun x hc => absurd e hc
    · filter_upwards [Ioo_mem_nhdsGT (show (0:ℝ) < |t - t'| / 2 from half_pos (abs_pos.mpr (sub_ne_zero.mpr e)))] with x hx _
      linarith [hx.2]
  obtain ⟨r, ⟨h₁, h₂⟩, hr⟩ := ((ev.and ev₂).and self_mem_nhdsWithin).exists
  have hr : 0 < r := hr
  refine ⟨r, hr, r, hr, h₁, h₂, ?_⟩
  obtain ⟨t₀, ht₀⟩ := hne
  obtain ⟨N, hN⟩ := (gomp_left_near_best hl hL (inside t₀ ht₀) (best t₀ ht₀) hR hr).1
  refine ⟨N, fun k hk p hp => ?_⟩
  have hab : b₀ < B := (inside t₀ ht₀).1.trans (inside t₀ ht₀).2
  have hpp : p.1 < p.2 := (mem_level hab ((((hR k).sub le_rfl).subset) (List.mem_of_mem_filter hp))).2.1
  have near : ∀ x, p.1 ≤ x → x ≤ p.2 → ∃ t ∈ tops, |x - t| < r := fun x hx hx' => by
    obtain ⟨y, y₁, y₂, y₃, y₄⟩ := hN k hk p hp x hx hx'
    exact ⟨y, only y y₁ y₂ y₃, y₄⟩
  obtain ⟨t, ht, e₁⟩ := near p.1 le_rfl hpp.le
  obtain ⟨t', ht', e₂⟩ := near p.2 hpp.le le_rfl
  have e₁ := abs_lt.mp e₁
  have e₂ := abs_lt.mp e₂
  by_cases e : t = t'
  · subst e; exact ⟨t, ht, by linarith [e₁.1], by linarith [e₂.2]⟩
  · exfalso
    have gap := h₂ t ht t' ht' e
    rcases lt_or_gt_of_ne e with lt | lt
    · rw [abs_of_neg (by linarith)] at gap
      obtain ⟨t'', ht'', e₃⟩ := near (t + r) (by linarith [e₁.2]) (by linarith [e₂.1])
      by_cases e' : t = t''
      · subst e'; rw [add_sub_cancel_left, abs_of_pos hr] at e₃; exact lt_irrefl _ e₃
      · have g := h₂ t ht t'' ht'' e'
        have e₃ := abs_lt.mp e₃
        rcases le_total 0 (t - t'') with c | c
        · rw [abs_of_nonneg c] at g; linarith [e₃.2]
        · rw [abs_of_nonpos c] at g; linarith [e₃.1]
    · rw [abs_of_pos (by linarith)] at gap
      linarith [e₁.1, e₂.2]

/-- **Theorem 2** of solved_gompertz.rst, Newton's steps (Theorem 3 (b) of the first page): on such a stretch, from any shape `y`, they go to the best shape, and so do the two ends of what is left of the
stretch, which is at least halved in each. `g'` may be any number in the place of the second slope. -/
theorem gomp_newton {t r c : ℝ} (hr : 0 < r) (hA : GAlone rows t r c L) (g' : ℝ → ℝ) (y : ℝ) :
    let p := fun n => (step (deriv (gHighest rows)) g')^[n] ((t - r, t + r), y)
    (∀ n, t ∈ Icc (p n).1.1 (p n).1.2 ∧ (p n).1.2 - (p n).1.1 ≤ 2 * r / 2 ^ n) ∧ Tendsto (fun n => (p n).1.1) atTop (𝓝 t) ∧ Tendsto (fun n => (p n).1.2) atTop (𝓝 t) ∧
      Tendsto (fun n => (p n).2) atTop (𝓝 t) := by
  have := newton_arrives (g := deriv (gHighest rows)) (g' := g') (u := t - r) (v := t + r) (t := t) ⟨by linarith, by linarith⟩
    (fun x hx => ⟨(hA.slope x hx).2.1, (hA.slope x hx).2.2.1⟩) y
  rw [show t + r - (t - r) = 2 * r by ring] at this
  exact this

end Surpyval.SolvedGompertzTops

#print axioms Surpyval.SolvedGompertzTops.g_top_stretch
#print axioms Surpyval.SolvedGompertzTops.gomp_tops
#print axioms Surpyval.SolvedGompertzTops.gomp_newton
