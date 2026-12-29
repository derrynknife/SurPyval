import SurpyvalProofs.SolvedManyPeaksSettled
import SurpyvalProofs.SolvedManyPeaksNewton
import SurpyvalProofs.SolvedManyPeaksWeibull

/-!
# Theorem 3 (b) of the page, for the rows of a Weibull

`docs/proofs/solved_many_peaks.rst`. Where the best shapes are finitely many, each with a best rate above 0 and a second slope of `ℓ*` below 0, the pieces left
lie after finitely many rounds in short stretches about them that do not meet, each of the third kind with one peak (`weibull_tops`); on each a shape is as near and
as high as its slope says; and Newton's steps that are kept in the stretch go to the best shape (`weibull_newton`).
-/

open Real Set Filter Topology

namespace Surpyval.SolvedManyPeaksTops

open SolvedManyPeaksMethod SolvedManyPeaksLooks SolvedManyPeaksBest SolvedManyPeaksCeiling SolvedManyPeaksRanges SolvedManyPeaksSettled SolvedManyPeaksNewton SolvedManyPeaksWeibull

variable {rows : List Row}

/-- Near a shape with a best rate above 0 there are such rates. -/
lemma rates_near (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {a c₀ : ℝ} (ha : 0 < a) (h0 : rateSum rows a (exp c₀) = 0) :
    ∃ δ > 0, ∃ K : ℝ → ℝ, K a = c₀ ∧ ∀ b, |b - a| < δ → 0 < b ∧ rateSum rows b (exp (K b)) = 0 := by
  obtain ⟨μ, hμ, f, hall⟩ := ranges_shrink h hD ha h0 0
  obtain ⟨δ, hδ, hall⟩ := hall 1 one_pos
  have rates : ∀ b, ∃ c, |b - a| < δ → 0 < b ∧ rateSum rows b (exp c) = 0 := fun b => by
    by_cases hb : |b - a| < δ
    · obtain ⟨c, s, -, -, -, hdata⟩ := hall b b b ⟨le_rfl, le_rfl⟩ (by linarith [(abs_lt.mp hb).1]) (by linarith [(abs_lt.mp hb).2])
      have hb' : b ∈ Icc b b := ⟨le_rfl, le_rfl⟩
      obtain ⟨x, -, x0, hx⟩ := rate_near h hdata.start (lineK_pos c 0 b b) hμ hdata.below hdata.delta (hdata.small b hb') (hdata.steep b hb')
      exact ⟨log (x * lineK c 0 b b), fun _ => ⟨hdata.start, by rw [exp_log (mul_pos x0 (lineK_pos _ _ _ _))]; exact hx⟩⟩
    · exact ⟨0, fun hc => absurd hc hb⟩
  choose K hK using rates
  classical
  refine ⟨δ, hδ, Function.update K a c₀, by simp, fun b hb => ?_⟩
  by_cases e : b = a
  · subst e; simpa using ⟨ha, h0⟩
  · rw [Function.update_of_ne e]; exact hK b hb

/-- The highest value at a shape is that at the rate whose slope is 0. -/
lemma highest_at (h : ∀ row ∈ rows, row.Legal) (hs : ∃ row ∈ rows, row.Says) {b c₀ : ℝ} (hb : 0 < b) (h0 : rateSum rows b (exp c₀) = 0) :
    highest rows b = sumRows rows fun row => row.valueAt b (exp c₀) := by
  refine IsLUB.sSup_eq ⟨?_, fun M hM => ?_⟩
  · rintro _ ⟨alpha, ha, rfl⟩
    change logLik rows alpha b ≤ _
    rw [value_at h ha hb]
    rcases eq_or_ne (log (b * alpha ^ (-b))) c₀ with e | e
    · rw [e]
    · exact ((best_rate h hs hb h0).1 _ e).le
  · refine hM ⟨scaleAt b (exp c₀ / b), scaleAt_pos (div_pos (exp_pos _) hb), ?_⟩
    exact logLik_sumRows h hb (exp_pos _)

/-- The two slopes of `ℓ*` where the best rates are above 0. -/
lemma highest_slopes (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {a δ : ℝ} {K : ℝ → ℝ} (hK : ∀ b, |b - a| < δ → 0 < b ∧ rateSum rows b (exp (K b)) = 0) {b : ℝ}
    (hb : |b - a| < δ) : deriv (highest rows) b = lineSum rows 0 b (exp (K b)) ∧ HasDerivAt (highest rows) (deriv (highest rows) b) b ∧
      HasDerivAt (deriv (highest rows)) (curveBend rows 0 b (exp (K b))) b := by
  have hs := apart_says hD
  have key : ∀ x, |x - a| < δ → HasDerivAt (highest rows) (lineSum rows 0 x (exp (K x))) x ∧ HasDerivAt (fun b => lineSum rows 0 b (exp (K b))) (curveBend rows 0 x (exp (K x))) x := fun x hx => by
    obtain ⟨e, he, hin⟩ : ∃ e > 0, ∀ y ∈ Icc (x - e) (x + e), |y - a| < δ := by
      refine ⟨(δ - |x - a|) / 2, by linarith, fun y hy => ?_⟩
      have : |y - x| ≤ (δ - |x - a|) / 2 := abs_le.mpr ⟨by linarith [hy.1], by linarith [hy.2]⟩
      calc |y - a| = |(y - x) + (x - a)| := by congr 1; ring
        _ ≤ |y - x| + |x - a| := abs_add_le _ _
        _ < δ := by linarith
    have u0 : 0 < x - e := (hK _ (hin _ ⟨le_rfl, by linarith⟩)).1
    obtain ⟨d₁, d₂⟩ := curve_slopes h hs (φ := 0) u0 (v := x + e) (K := K) (fun b hb => (hK b (hin b hb)).2) (b := x) ⟨by linarith, by linarith⟩
      (bendSum_pos h hD (hK x hx).1 (exp_pos _))
    refine ⟨d₁.congr_of_eventuallyEq ?_, d₂⟩
    filter_upwards [Icc_mem_nhds (show x - e < x by linarith) (show x < x + e by linarith)] with y hy
    exact highest_at h hs (hK y (hin y hy)).1 (hK y (hin y hy)).2
  have near : ∀ᶠ x in 𝓝 b, |x - a| < δ := (isOpen_lt (by fun_prop) continuous_const).mem_nhds hb
  refine ⟨(key b hb).1.deriv, by rw [(key b hb).1.deriv]; exact (key b hb).1, ?_⟩
  exact (key b hb).2.congr_of_eventuallyEq (near.mono fun x hx => (key x hx).1.deriv)

lemma near_curveBend (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {b c : ℝ} (hb : 0 < b) (φ : ℝ) :
    ContinuousAt (fun x : ℝ × ℝ => curveBend rows φ x.1 (exp x.2)) (b, c) :=
  (near_bends hb h φ).add (((near_moves hb h φ).pow 2).div (near_bendSum hb h) (bendSum_pos h hD hb (exp_pos _)).ne')

/-- **About a best shape** `t` with a best rate above 0 and a second slope below 0: on every stretch short enough the second slope of `ℓ*` is at most `-c`, and the stretch is of
the third kind, with a slope above 0 at its left end and below 0 at its right. -/
theorem top_stretch (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {t c₀ : ℝ} (ht : 0 < t) (h0 : rateSum rows t (exp c₀) = 0) (h1 : lineSum rows 0 t (exp c₀) = 0)
    (h2 : curveBend rows 0 t (exp c₀) < 0) : ∃ c > 0, ∃ r₀ > 0, ∃ g' : ℝ → ℝ,
      (∀ b, |b - t| < r₀ → 0 < b ∧ HasDerivAt (highest rows) (deriv (highest rows) b) b ∧ HasDerivAt (deriv (highest rows)) (g' b) b ∧ g' b ≤ -c) ∧ deriv (highest rows) t = 0 ∧
      ∀ r, 0 < r → r < r₀ → ∃ φ L R, ThirdKind rows φ (t - r) (t + r) L R ∧ 0 < L ∧ R < 0 := by
  have hs := apart_says hD
  obtain ⟨δ, hδ, K, hKt, hK⟩ := rates_near h hD ht h0
  have self : |t - t| < δ := by simpa using hδ
  have wide : ∀ b ∈ Icc (t - δ / 2) (t + δ / 2), |b - t| < δ := fun b hb => abs_lt.mpr ⟨by linarith [hb.1], by linarith [hb.2]⟩
  have Kc : ContinuousAt K t := (curve_continuous h hs (I := Icc (t - δ / 2) (t + δ / 2)) (fun b hb => (hK b (wide b hb)).1) fun b hb => (hK b (wide b hb)).2).continuousAt
    (Icc_mem_nhds (by linarith) (by linarith))
  have bc : ContinuousAt (fun b => curveBend rows 0 b (exp (K b))) t := by
    exact ContinuousAt.comp (f := fun b => (b, K b)) (x := t) (near_curveBend h hD ht 0) (continuousAt_id.prodMk Kc)
  set Q := curveBend rows 0 t (exp c₀) with hQ
  have low : ∀ᶠ b in 𝓝 t, curveBend rows 0 b (exp (K b)) < Q / 2 := bc.eventually (gt_mem_nhds (by simp only [hKt]; linarith))
  obtain ⟨δ₁, hδ₁, low⟩ := Metric.eventually_nhds_iff.mp low
  obtain ⟨φ, δ₂, hδ₂, third⟩ := third_near h hD ht h0 h2.ne
  set r₀ := min δ (min δ₁ δ₂) with hr₀
  have r1 : r₀ ≤ δ := min_le_left _ _
  have r2 : r₀ ≤ δ₁ := (min_le_right _ _).trans (min_le_left _ _)
  have r3 : r₀ ≤ δ₂ := (min_le_right _ _).trans (min_le_right _ _)
  have slopes : ∀ b, |b - t| < r₀ → 0 < b ∧ HasDerivAt (highest rows) (deriv (highest rows) b) b ∧ HasDerivAt (deriv (highest rows)) (curveBend rows 0 b (exp (K b))) b ∧
      curveBend rows 0 b (exp (K b)) ≤ -(-Q / 2) := fun b hb => by
    obtain ⟨-, d₁, d₂⟩ := highest_slopes h hD hK (hb.trans_le r1)
    exact ⟨(hK b (hb.trans_le r1)).1, d₁, d₂, by have := low (y := b) (by rw [Real.dist_eq]; exact hb.trans_le r2); linarith⟩
  have zero : deriv (highest rows) t = 0 := by rw [(highest_slopes h hD hK self).1, hKt]; exact h1
  refine ⟨-Q / 2, by linarith, r₀, lt_min hδ (lt_min hδ₁ hδ₂), _, slopes, zero, fun r hr hrr => ?_⟩
  -- the slope at the two ends
  have inside : ∀ b ∈ Icc (t - r) (t + r), |b - t| < r₀ := fun b hb => abs_lt.mpr ⟨by linarith [hb.1], by linarith [hb.2]⟩
  have at_end : ∀ b ∈ Icc (t - r) (t + r), ∃ z ∈ Icc (t - r) (t + r), deriv (highest rows) b = (b - t) * curveBend rows 0 z (exp (K z)) := fun b hb => by
    obtain ⟨z, hz, e⟩ := mean_step (convex_Icc (t - r) (t + r)) (fun x hx => (slopes x (inside x hx)).2.2.1) (a := t) ⟨by linarith, by linarith⟩ hb
    exact ⟨z, hz, by rw [e, zero, zero_add]⟩
  have mu : t - r ∈ Icc (t - r) (t + r) := ⟨le_rfl, by linarith⟩
  have mv : t + r ∈ Icc (t - r) (t + r) := ⟨by linarith, le_rfl⟩
  have rate : ∀ {b k : ℝ}, |b - t| < δ → 0 < k → rateSum rows b k = 0 → k = exp (K b) := fun {b k} hb hk e => by
    have s := best_rate h hs (hK b hb).1 (hK b hb).2
    rcases lt_trichotomy (log k) (K b) with c | c | c
    · have := s.2.1 _ c; rw [exp_log hk, e] at this; exact absurd this (lt_irrefl _)
    · rw [← c, exp_log hk]
    · have := s.2.2 _ c; rw [exp_log hk, e] at this; exact absurd this (lt_irrefl _)
  have line : ∀ {b k : ℝ}, |b - t| < δ → 0 < k → rateSum rows b k = 0 → lineSum rows φ b k = deriv (highest rows) b := fun {b k} hb hk e => by
    rw [line_same e φ 0, rate hb hk e, (highest_slopes h hD hK hb).1]
  have su : 0 < deriv (highest rows) (t - r) := by
    obtain ⟨z, hz, e⟩ := at_end _ mu
    have := (slopes z (inside z hz)).2.2.2
    rw [e]; nlinarith
  have sv : deriv (highest rows) (t + r) < 0 := by
    obtain ⟨z, hz, e⟩ := at_end _ mv
    have := (slopes z (inside z hz)).2.2.2
    rw [e]; nlinarith
  have iu := (inside _ mu).trans_le r1
  have iv := (inside _ mv).trans_le r1
  obtain ⟨L, R, hT⟩ := third (t - r) (t + r) (by linarith) (by linarith) (by linarith) (fun k hk e => by rw [line iu hk e]; exact su.ne') (fun k hk e => by rw [line iv hk e]; exact sv.ne)
  refine ⟨φ, L, R, hT, (third_is_curved h hs (by linarith) hT).2.mp ⟨fun k hk e => by rw [line iu hk e]; exact su, fun k hk e => by rw [line iv hk e]; exact sv⟩⟩

/-- What Theorem 3 (b) says of the stretch from `t - r` to `t + r` about the best shape `t`. -/
structure Alone (rows : List Row) (t r c L : ℝ) : Prop where
  /-- it is of the third kind, with a peak -/
  third : ∃ φ l e, ThirdKind rows φ (t - r) (t + r) l e ∧ 0 < l ∧ e < 0
  /-- that peak is at `t`, and is the only one on it -/
  peak : ∃ alpha, IsPeak rows alpha t ∧ ∀ a b, IsPeak rows a b → b ∈ Icc (t - r) (t + r) → a = alpha ∧ b = t
  /-- no other shape of it has the slope 0 -/
  slope : ∀ b ∈ Icc (t - r) (t + r), HasDerivAt (highest rows) (deriv (highest rows) b) b ∧ (0 ≤ deriv (highest rows) b → b ≤ t) ∧ (deriv (highest rows) b < 0 → t ≤ b) ∧
    (deriv (highest rows) b = 0 → b = t)
  /-- how far off a shape is, and how much lower -/
  near : ∀ b ∈ Icc (t - r) (t + r), |b - t| ≤ |deriv (highest rows) b| / c ∧ 0 ≤ L - highest rows b ∧ L - highest rows b ≤ deriv (highest rows) b ^ 2 / (2 * c)

lemma top_alone (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {t c₀ : ℝ} (ht : 0 < t) (h0 : rateSum rows t (exp c₀) = 0) (h1 : lineSum rows 0 t (exp c₀) = 0)
    (h2 : curveBend rows 0 t (exp c₀) < 0) : ∃ c > 0, ∃ r₀ > 0, ∀ c' r, 0 < c' → c' ≤ c → 0 < r → r < r₀ → Alone rows t r c' (highest rows t) := by
  have hs := apart_says hD
  obtain ⟨c, hc, r₀, hr₀, g', slopes, zero, third⟩ := top_stretch h hD ht h0 h1 h2
  refine ⟨c, hc, r₀, hr₀, fun c' r hc' hcc hr hrr => ?_⟩
  have inside : ∀ b ∈ Icc (t - r) (t + r), |b - t| < r₀ := fun b hb => abs_lt.mpr ⟨by linarith [hb.1], by linarith [hb.2]⟩
  have mt : t ∈ Icc (t - r) (t + r) := ⟨by linarith, by linarith⟩
  have off := fun b (hb : b ∈ Icc (t - r) (t + r)) => off_by_slope (convex_Icc (t - r) (t + r)) (fun x hx => (slopes x (inside x hx)).2.1) (fun x hx => (slopes x (inside x hx)).2.2.1) hc'
    (fun x hx => by linarith [(slopes x (inside x hx)).2.2.2]) mt hb zero
  have sg : ∀ b ∈ Icc (t - r) (t + r), ∃ y < 0, deriv (highest rows) b = (b - t) * y := fun b hb => by
    obtain ⟨z, hz, e⟩ := mean_step (convex_Icc (t - r) (t + r)) (fun x hx => (slopes x (inside x hx)).2.2.1) mt hb
    exact ⟨g' z, by linarith [(slopes z (inside z hz)).2.2.2], by rw [e, zero, zero_add]⟩
  obtain ⟨φ, l, e, hT, hl, he⟩ := third r hr hrr
  have hC := third_is_curved h hs (by linarith) hT
  obtain ⟨alpha, beta, hp, hb, only⟩ := (peaks_on_strip h hs hC.1).1 (hC.2.mpr ⟨hl, he⟩)
  have hbt : beta = t := by
    -- the slope is 0 at a peak
    obtain ⟨k0, f0, f1⟩ := peak_on_curve h hp 0
    have hb' : beta ∈ Icc (t - r) (t + r) := ⟨hb.1.le, hb.2.le⟩
    obtain ⟨δ, hδ, K, hKt, hK⟩ := rates_near h hD hp.2.1 (c₀ := log (beta * alpha ^ (-beta))) (by rw [exp_log k0]; exact f0)
    have := (highest_slopes h hD hK (b := beta) (by simpa using hδ)).1
    rw [hKt, exp_log k0, f1] at this
    obtain ⟨y, hy, e⟩ := sg beta hb'
    rw [this] at e
    have := (mul_eq_zero.mp e.symm).resolve_right hy.ne
    linarith
  subst hbt
  refine ⟨⟨φ, l, e, hT, hl, he⟩, ⟨alpha, hp, only⟩, fun b hb => ?_, off⟩
  obtain ⟨y, hy, e⟩ := sg b hb
  refine ⟨(slopes b (inside b hb)).2.1, fun hp => ?_, fun hn => ?_, fun hz => ?_⟩
  · by_contra hc; rw [e] at hp; nlinarith [not_le.mp hc]
  · by_contra hc; rw [e] at hn; nlinarith [not_le.mp hc]
  · rw [e] at hz; have := (mul_eq_zero.mp hz).resolve_right hy.ne; linarith

variable {b₀ B C L : ℝ} {d : ℝ → ℝ} {s : ℕ → State}

/-- **Theorem 3 (b)** of solved_many_peaks.rst, for the rows of a Weibull with (D), with the ceilings of Lemma 1. The best shapes of the stretch are `tops`, all inside it, each
with a best rate above 0 (`e ^ c₀`) and a second slope of `ℓ*` below 0. Then there are `r` and `c` such that the stretches from `t - r` to `t + r` do not meet, each is as
`Alone` says, and after finitely many rounds every piece left lies in one of them. -/
theorem weibull_tops (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) (hb₀ : 0 < b₀) (hl : Lemma1 rows b₀ B C d) (hL : ∀ x > 0, highest rows x ≤ L) (tops : Finset ℝ) (hne : tops.Nonempty)
    (inside : ∀ t ∈ tops, b₀ < t ∧ t < B) (best : ∀ t ∈ tops, highest rows t = L) (only : ∀ y, b₀ ≤ y → y ≤ B → highest rows y = L → y ∈ tops)
    (bend : ∀ t ∈ tops, ∃ c₀, rateSum rows t (exp c₀) = 0 ∧ curveBend rows 0 t (exp c₀) < 0) (hR : ∀ K, Rounds (highest rows) (ceiling (highest rows) d C) b₀ B L s K) :
    ∃ r > 0, ∃ c > 0, (∀ t ∈ tops, b₀ < t - r ∧ t + r < B ∧ Alone rows t r c L) ∧ (∀ t ∈ tops, ∀ t' ∈ tops, t ≠ t' → 2 * r < |t - t'|) ∧
      ∃ N, ∀ k ≥ N, ∀ p ∈ kept (ceiling (highest rows) d C) (s k) (s (k + 1)).H, ∃ t ∈ tops, t - r < p.1 ∧ p.2 < t + r := by
  have one : ∀ t ∈ tops, ∃ c > 0, ∃ r₀ > 0, ∀ c' r, 0 < c' → c' ≤ c → 0 < r → r < r₀ → Alone rows t r c' L := fun t ht => by
    have t0 := hb₀.trans (inside t ht).1
    obtain ⟨c₀, h0, h2⟩ := bend t ht
    obtain ⟨δ, hδ, K, hKt, hK⟩ := rates_near h hD t0 h0
    have ds := highest_slopes h hD hK (b := t) (by simpa using hδ)
    have : IsLocalMax (highest rows) t := (lt_mem_nhds t0).mono fun x hx => (hL x hx).trans (best t ht).ge
    have zero := this.hasDerivAt_eq_zero ds.2.1
    rw [ds.1, hKt] at zero
    have := top_alone h hD t0 h0 zero h2
    rwa [best t ht] at this
  -- for `r` and `c` small enough all of it holds
  have ev : ∀ᶠ x in 𝓝[>] (0:ℝ), ∀ t ∈ tops, b₀ < t - x ∧ t + x < B ∧ Alone rows t x x L := by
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
  obtain ⟨N, hN⟩ := (weibull_left_near_best hb₀ hl hL (inside t₀ ht₀) (best t₀ ht₀) hR hr).1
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

/-- **Theorem 3 (b)** of solved_many_peaks.rst, Newton's steps: on such a stretch, from any shape `y`, they go to the best shape, and so do the two ends of what is left of the
stretch, which is at least halved in each. `g'` may be any number in the place of the second slope. -/
theorem weibull_newton {t r c : ℝ} (hr : 0 < r) (hA : Alone rows t r c L) (g' : ℝ → ℝ) (y : ℝ) :
    let p := fun n => (step (deriv (highest rows)) g')^[n] ((t - r, t + r), y)
    (∀ n, t ∈ Icc (p n).1.1 (p n).1.2 ∧ (p n).1.2 - (p n).1.1 ≤ 2 * r / 2 ^ n) ∧ Tendsto (fun n => (p n).1.1) atTop (𝓝 t) ∧ Tendsto (fun n => (p n).1.2) atTop (𝓝 t) ∧
      Tendsto (fun n => (p n).2) atTop (𝓝 t) := by
  have := newton_arrives (g := deriv (highest rows)) (g' := g') (u := t - r) (v := t + r) (t := t) ⟨by linarith, by linarith⟩
    (fun x hx => ⟨(hA.slope x hx).2.1, (hA.slope x hx).2.2.1⟩) y
  rw [show t + r - (t - r) = 2 * r by ring] at this
  exact this

end Surpyval.SolvedManyPeaksTops

#print axioms Surpyval.SolvedManyPeaksTops.top_stretch
#print axioms Surpyval.SolvedManyPeaksTops.weibull_tops
#print axioms Surpyval.SolvedManyPeaksTops.weibull_newton
