import SurpyvalProofs.OffsetWindowChances
import SurpyvalProofs.OffsetWindowSmooth

/-!
# The best Weibull with an offset in windows: the corner

**Theorem 11g** of `docs/proofs/offsets_mixtures.rst`, in the page's coordinates: the laws with a small `b` and a small `s`.

* `chartTerm` is what a row adds to the log-likelihood at the point `(s, a, b)`, its weight apart.
* (a) `corner_exact_start`, `corner_exact_entry`, `corner_range` and `corner_range_le_zero` are the bounds of the rows, **`corner_sum`** is their sum, and **`corner_falls`** that the log-likelihood goes to minus infinity.
  It asks that the range that is watched from the start has an end `q`. **`corner_running`** is why: with a unit that still runs at `p`, without a window's end, the log-likelihood stays above a number.
* (b) `corner_multiplier` is the least `H(t)` at the hazard's own multiplier `κ = b e^a`, and **`corner_found_and_running`** the bound of the units that were found failed and those still running.
-/

open Real Set Filter Topology

namespace Surpyval.OffsetWindow

/-! ## The chart: order of the cumulative hazards -/

/-- What a row adds at the point `(s, a, b)` of the chart, its weight apart. -/
noncomputable def chartTerm (row : WindowRow) (m u s a b : ℝ) : ℝ :=
  row.term (fun t => chartHaz s a b ((t - m) / u)) fun t => chartCum s a b ((t - m) / u)

lemma chartWindow_sum {ι : Type*} [Fintype ι] (rows : ι → WindowRow) (m u s a b : ℝ) : chartWindow rows m u s a b = ∑ i, (rows i).n * chartTerm (rows i) m u s a b := rfl

section Order

variable {m u s a b : ℝ}

lemma chartCum_nonneg (s a b d : ℝ) : 0 ≤ chartCum s a b d := by rw [chartCum_scale]; exact mul_nonneg (exp_nonneg a) (passPow_nonneg _ _ _)

lemma chartCum_ahead {d : ℝ} (h : 0 < 1 + s * d) : chartCum s a b d = exp (a + b * farAge s d) := by rw [chartCum, ite_eq_left h]

lemma chartCum_past {d : ℝ} (h : 1 + s * d ≤ 0) : chartCum s a b d = 0 := by rw [chartCum, ite_eq_right (not_lt.mpr h)]

lemma chartCum_lt (hs : 0 ≤ s) (hb : 0 < b) {d d' : ℝ} (h : d < d') (h' : 0 < 1 + s * d') : chartCum s a b d < chartCum s a b d' := by
  rw [chartCum_scale, chartCum_scale]; exact mul_lt_mul_of_pos_left (passPow_lt hs hb h h') (exp_pos a)

lemma chartCum_le (hs : 0 ≤ s) (hb : 0 < b) {d d' : ℝ} (h : d ≤ d') : chartCum s a b d ≤ chartCum s a b d' := by
  rcases h.eq_or_lt with rfl | h
  · exact le_rfl
  rcases lt_or_ge 0 (1 + s * d') with h1 | h1
  · exact (chartCum_lt hs hb h h1).le
  · rw [chartCum_past (by nlinarith)]; exact chartCum_nonneg _ _ _ _

/-- The four numbers of a range are in order, if the offset is before `q`. -/
lemma chart_range_order (hu : 0 < u) (hs : 0 ≤ s) (hb : 0 < b) {row : WindowRow} (hr : row.Legal) {p : WithBot ℝ} {q : WithTop ℝ} (e : row.seen = .range p q)
    (hq : ∀ t : ℝ, q = t → 0 < 1 + s * ((t - m) / u)) :
    0 ≤ atStart (fun t => chartCum s a b ((t - m) / u)) row.l ∧
      atStart (fun t => chartCum s a b ((t - m) / u)) row.l ≤ atStart (fun t => chartCum s a b ((t - m) / u)) p ∧
      (atStart (fun t => chartCum s a b ((t - m) / u)) p : WithTop ℝ) < q.map (fun t => chartCum s a b ((t - m) / u)) ∧
      q.map (fun t => chartCum s a b ((t - m) / u)) ≤ row.r.map fun t => chartCum s a b ((t - m) / u) := by
  obtain ⟨-, h2⟩ := hr
  rw [e] at h2
  obtain ⟨hlp, hpq, hqr⟩ := h2
  have hd : ∀ t t' : ℝ, t ≤ t' → (t - m) / u ≤ (t' - m) / u := fun t t' h => (div_le_div_iff_of_pos_right hu).mpr (by linarith)
  have hd' : ∀ t t' : ℝ, t < t' → (t - m) / u < (t' - m) / u := fun t t' h => (div_lt_div_iff_of_pos_right hu).mpr (by linarith)
  refine ⟨?_, ?_, ?_, ?_⟩
  · cases row.l with
    | bot => exact le_rfl
    | coe t => exact chartCum_nonneg _ _ _ _
  · cases p with
    | bot => rw [le_bot_iff.mp hlp]
    | coe t =>
      cases hl : row.l with
      | bot => exact chartCum_nonneg _ _ _ _
      | coe t' => rw [hl] at hlp; exact chartCum_le hs hb (hd _ _ (WithBot.coe_le_coe.mp hlp))
  · cases q with
    | top => exact WithTop.coe_lt_top _
    | coe t =>
      refine WithTop.coe_lt_coe.mpr ?_
      cases p with
      | bot => change 0 < chartCum _ _ _ _; rw [chartCum_ahead (hq t rfl)]; exact exp_pos _
      | coe t' => exact chartCum_lt hs hb (hd' _ _ (hpq t' t rfl rfl)) (hq t rfl)
  · cases hr : row.r with
    | top => exact le_top
    | coe t =>
      cases q with
      | top => rw [hr] at hqr; simp at hqr
      | coe t' => rw [hr] at hqr; exact WithTop.coe_le_coe.mpr (chartCum_le hs hb (hd _ _ (WithTop.coe_le_coe.mp hqr)))

/-- So are those of an exact row. -/
lemma chart_exact_order (hu : 0 < u) (hs : 0 ≤ s) (hb : 0 < b) {row : WindowRow} (hr : row.Legal) {x : ℝ} (e : row.seen = .exact x) (hx : 0 < 1 + s * ((x - m) / u)) :
    0 ≤ atStart (fun t => chartCum s a b ((t - m) / u)) row.l ∧
      atStart (fun t => chartCum s a b ((t - m) / u)) row.l < chartCum s a b ((x - m) / u) ∧
      (chartCum s a b ((x - m) / u) : WithTop ℝ) ≤ row.r.map fun t => chartCum s a b ((t - m) / u) := by
  obtain ⟨-, h2⟩ := hr
  rw [e] at h2
  obtain ⟨hlx, hxr⟩ := h2
  have hd : ∀ t t' : ℝ, t ≤ t' → (t - m) / u ≤ (t' - m) / u := fun t t' h => (div_le_div_iff_of_pos_right hu).mpr (by linarith)
  have hd' : ∀ t t' : ℝ, t < t' → (t - m) / u < (t' - m) / u := fun t t' h => (div_lt_div_iff_of_pos_right hu).mpr (by linarith)
  refine ⟨?_, ?_, ?_⟩
  · cases row.l with
    | bot => exact le_rfl
    | coe t => exact chartCum_nonneg _ _ _ _
  · cases hl : row.l with
    | bot => change 0 < chartCum _ _ _ _; rw [chartCum_ahead hx]; exact exp_pos _
    | coe t => rw [hl] at hlx; exact chartCum_lt hs hb (hd' _ _ (WithBot.coe_lt_coe.mp hlx)) hx
  · cases hr : row.r with
    | top => exact le_top
    | coe t => rw [hr] at hxr; exact WithTop.coe_le_coe.mpr (chartCum_le hs hb (hd _ _ (WithTop.coe_le_coe.mp hxr)))

end Order

/-! ## An exact row -/

lemma log_etaOf {z : ℝ} (hz : 0 < z) : log (etaOf z) = log z - z - log (1 - exp (-z)) := by
  have h1 : 0 < 1 - exp (-z) := by rw [sub_pos, exp_lt_one_iff]; linarith
  have e : etaOf z = z * exp (-z) / (1 - exp (-z)) := by
    rw [etaOf, div_eq_div_iff (expm1_pos hz).ne' h1.ne']
    have h2 : exp (-z) * exp z = 1 := by rw [← exp_add]; simp
    linear_combination (-z) * h2
  rw [e, log_div (mul_pos hz (exp_pos _)).ne' h1.ne', log_mul hz.ne' (exp_ne_zero _), log_exp]; ring

lemma log_etaOf_neg {z : ℝ} (hz : 0 < z) : log (etaOf z) < 0 := log_neg (etaOf_pos hz) (etaOf_lt_one hz)

/-- `log ξ - ξ - log (1 - e^(-(R - L)))` with `ξ = X - L` is at most `log η(ξ)`, a number below `0`. -/
lemma exact_gap_le {X L : ℝ} {R : WithTop ℝ} (h : L < X) (hR : (X : WithTop ℝ) ≤ R) : log (X - L) - (X - L) - logWithin L R ≤ log (etaOf (X - L)) := by
  have hz : 0 < X - L := by linarith
  have h1 : logWithin L (X : WithTop ℝ) ≤ logWithin L R := logWithin_mono (WithTop.coe_lt_coe.mpr h) hR
  rw [logWithin_coe] at h1
  rw [log_etaOf hz]; linarith

lemma log_sub_le_neg_one {z : ℝ} (hz : 0 < z) : log z - z ≤ -1 := by linarith [log_le_sub_one_of_pos hz]

/-- The log hazard is `log b + log H - log (1 + s d)`. -/
lemma chartHaz_log {s a b d : ℝ} (h : 0 < 1 + s * d) : chartHaz s a b d = log b + log (chartCum s a b d) - log (1 + s * d) := by
  rw [chartHaz_far h, chartCum_ahead h, log_exp]; ring

/-- What an exact row adds, by the share `1 - e^(-b G)` of `H(x)` that is after the start of its window. -/
lemma exact_term_eq {m u s a b : ℝ} {row : WindowRow} {x : ℝ} (e : row.seen = .exact x) (hx : 0 < 1 + s * ((x - m) / u)) :
    chartTerm row m u s a b = log b - log (1 + s * ((x - m) / u)) + log (chartCum s a b ((x - m) / u)) -
      (chartCum s a b ((x - m) / u) - atStart (fun t => chartCum s a b ((t - m) / u)) row.l) -
      logWithin (atStart (fun t => chartCum s a b ((t - m) / u)) row.l) (row.r.map fun t => chartCum s a b ((t - m) / u)) := by
  simp only [chartTerm, WindowRow.term, e, exactTerm, chartHaz_log hx]; ring

section Corner

variable {m u s a b b₀ : ℝ} {row : WindowRow}

/-- **Theorem 11g (a)**: an exact row with `l = -∞` adds at most `log b₀ - log (1 + s d_x)`, and `1` less if `r = ∞`. -/
theorem corner_exact_start (hu : 0 < u) (hs : 0 ≤ s) (hb : 0 < b) (hbb : b ≤ b₀) (hr : row.Legal) (hl : row.l = ⊥) {x : ℝ} (e : row.seen = .exact x) (hx : 0 < 1 + s * ((x - m) / u)) :
    chartTerm row m u s a b ≤ log b₀ - log (1 + s * ((x - m) / u)) ∧ (row.r = ⊤ → chartTerm row m u s a b ≤ log b₀ - log (1 + s * ((x - m) / u)) - 1) := by
  obtain ⟨-, h1, h2⟩ := chart_exact_order (a := a) hu hs hb hr e hx
  rw [exact_term_eq e hx]
  rw [hl, atStart_bot] at h1 ⊢
  have h3 := log_le_log hb hbb
  have h4 := exact_gap_le h1 h2
  have h5 : 0 < chartCum s a b ((x - m) / u) - 0 := by linarith
  have h6 := log_etaOf_neg h5
  rw [sub_zero] at h4 h5 h6 ⊢
  refine ⟨by linarith, fun h => ?_⟩
  rw [h]
  have := log_sub_le_neg_one h5
  change _ - 0 ≤ _
  linarith

lemma ratio_le {v : ℝ} (hv : 0 < v) : v / (1 - exp (-v)) ≤ 1 + v := by
  have h1 : 0 < 1 - exp (-v) := by rw [sub_pos, exp_lt_one_iff]; linarith
  rw [div_le_iff₀ h1]
  have h2 : (1 + v) * exp (-v) ≤ 1 := by
    have h3 := add_one_le_exp v
    have h4 : exp v * exp (-v) = 1 := by rw [← exp_add]; simp
    nlinarith [exp_pos (-v)]
  linarith

/-- **Theorem 11g (a)**: an exact row with `l > -∞` adds at most `log (1 / (y(x) - y(l)) + b₀) - log (1 + s d_x)`. -/
theorem corner_exact_entry (hu : 0 < u) (hs : 0 ≤ s) (hb : 0 < b) (hbb : b ≤ b₀) (hr : row.Legal) {l : ℝ} (hl : row.l = l) {x : ℝ} (e : row.seen = .exact x) (hla : 0 < 1 + s * ((l - m) / u)) :
    farAge s ((l - m) / u) < farAge s ((x - m) / u) ∧
      chartTerm row m u s a b ≤ log (1 / (farAge s ((x - m) / u) - farAge s ((l - m) / u)) + b₀) - log (1 + s * ((x - m) / u)) := by
  have hlx : l < x := by
    have := hr.2
    rw [e, hl] at this; exact WithBot.coe_lt_coe.mp this.1
  have hd : (l - m) / u < (x - m) / u := (div_lt_div_iff_of_pos_right hu).mpr (by linarith)
  have hx : 0 < 1 + s * ((x - m) / u) := by nlinarith
  have hG := farAge_lt hs hla hd
  refine ⟨hG, ?_⟩
  obtain ⟨-, h1, h2⟩ := chart_exact_order (a := a) hu hs hb hr e hx
  rw [exact_term_eq e hx]
  rw [hl, atStart_coe] at h1 ⊢
  set G := farAge s ((x - m) / u) - farAge s ((l - m) / u) with hGdef
  have hG0 : 0 < G := by linarith
  have h4 := exact_gap_le h1 h2
  have h5 := log_etaOf_neg (sub_pos.mpr h1)
  have hv : 0 < b * G := mul_pos hb hG0
  have hp : 0 < 1 - exp (-(b * G)) := by rw [sub_pos, exp_lt_one_iff]; linarith
  -- the share after the start
  have h6 : log (chartCum s a b ((x - m) / u) - chartCum s a b ((l - m) / u)) = log (chartCum s a b ((x - m) / u)) + log (1 - exp (-(b * G))) := by
    have hX : 0 < chartCum s a b ((x - m) / u) := by rw [chartCum_ahead hx]; exact exp_pos _
    rw [← log_mul hX.ne' hp.ne']
    congr 1
    rw [mul_sub, mul_one, chartCum_ahead hx, chartCum_ahead hla, ← exp_add, hGdef]
    congr 2; ring
  have h7 : log b - log (1 - exp (-(b * G))) ≤ log (1 / G + b₀) := by
    rw [← log_div hb.ne' hp.ne']
    refine log_le_log (div_pos hb hp) ?_
    have e1 : b / (1 - exp (-(b * G))) = 1 / G * (b * G / (1 - exp (-(b * G)))) := by field_simp
    rw [e1]
    calc 1 / G * (b * G / (1 - exp (-(b * G)))) ≤ 1 / G * (1 + b * G) := mul_le_mul_of_nonneg_left (ratio_le hv) (by positivity)
      _ = 1 / G + b := by field_simp
      _ ≤ 1 / G + b₀ := by linarith
  linarith

/-- **Theorem 11g (a)**: a range with `l = -∞ < p` and an end `q` adds at most `log (e^(b₀ (y(q) - y(p))) - 1)`. -/
theorem corner_range (hu : 0 < u) (hs : 0 ≤ s) (hb : 0 < b) (hbb : b ≤ b₀) (hr : row.Legal) (hl : row.l = ⊥) {p q : ℝ} (e : row.seen = .range p q) (hp : 0 < 1 + s * ((p - m) / u)) :
    farAge s ((p - m) / u) < farAge s ((q - m) / u) ∧ chartTerm row m u s a b ≤ log (exp (b₀ * (farAge s ((q - m) / u) - farAge s ((p - m) / u))) - 1) := by
  have hpq : p < q := by
    have := hr.2
    rw [e] at this; exact this.2.1 p q rfl rfl
  have hd : (p - m) / u < (q - m) / u := (div_lt_div_iff_of_pos_right hu).mpr (by linarith)
  have hq : 0 < 1 + s * ((q - m) / u) := by nlinarith
  have hG := farAge_lt hs hp hd
  refine ⟨hG, ?_⟩
  obtain ⟨-, h1, h2, h3⟩ := chart_range_order (a := a) hu hs hb hr e (fun t h => by rw [← WithTop.coe_injective h]; exact hq)
  simp only [chartTerm, WindowRow.term, e]
  rw [rangeTerm_log h1 h2 h3]
  rw [hl, atStart_bot, atStart_coe] at h1 ⊢
  rw [atStart_coe] at h2
  have hP : 0 < chartCum s a b ((p - m) / u) := by rw [chartCum_ahead hp]; exact exp_pos _
  have hc := windowChance_pos h1 h2 h3
  refine log_le_log hc ?_
  set P := chartCum s a b ((p - m) / u) with hPdef
  set G := farAge s ((q - m) / u) - farAge s ((p - m) / u) with hGdef
  have hε : 0 < exp (b * G) - 1 := expm1_pos (mul_pos hb (by linarith))
  have hQ : chartCum s a b ((q - m) / u) = P + (exp (b * G) - 1) * P := by
    have : chartCum s a b ((q - m) / u) = exp (b * G) * P := by rw [hPdef, chartCum_ahead hq, chartCum_ahead hp, ← exp_add, hGdef]; congr 1; ring
    rw [this]; ring
  rw [WithTop.map_coe] at h2 h3 ⊢
  -- the window ends no sooner than the range
  have h4 : windowChance 0 P (chartCum s a b ((q - m) / u) : WithTop ℝ) (row.r.map fun t => chartCum s a b ((t - m) / u)) ≤
      (exp (-P) - exp (-chartCum s a b ((q - m) / u))) / (1 - exp (-P)) := by
    have f1 := fade_le h3
    have f2 := fade_lt h2
    rw [fade_coe] at f1 f2
    have f3 : exp (-P) < 1 := by rw [exp_lt_one_iff]; linarith
    rw [windowChance, neg_zero, exp_zero, fade_coe]
    exact div_le_div_of_nonneg_left (by linarith) (by linarith) (by linarith)
  refine h4.trans ?_
  have f3 : 0 < 1 - exp (-P) := by rw [sub_pos, exp_lt_one_iff]; linarith
  rw [div_le_iff₀ f3]
  set ε := exp (b * G) - 1 with hεdef
  have h5 : exp (-P) - exp (-chartCum s a b ((q - m) / u)) ≤ ε * (P * exp (-P)) := by
    rw [hQ]
    have h6 := (one_sub_exp_bounds (ε * P)).2
    have h7 : exp (-(P + ε * P)) = exp (-P) * exp (-(ε * P)) := by rw [← exp_add]; congr 1; ring
    rw [h7]
    nlinarith [exp_pos (-P)]
  have h8 := (one_sub_exp_bounds P).1
  have h9 : ε ≤ exp (b₀ * G) - 1 := by
    have : exp (b * G) ≤ exp (b₀ * G) := exp_le_exp.mpr (mul_le_mul_of_nonneg_right hbb (by linarith))
    linarith
  calc _ ≤ ε * (P * exp (-P)) := h5
    _ ≤ ε * (1 - exp (-P)) := mul_le_mul_of_nonneg_left h8 hε.le
    _ ≤ (exp (b₀ * G) - 1) * (1 - exp (-P)) := mul_le_mul_of_nonneg_right h9 f3.le

/-- **Theorem 11g (a)**: every range adds at most `0`. -/
theorem corner_range_le_zero (hu : 0 < u) (hs : 0 ≤ s) (hb : 0 < b) (hr : row.Legal) {p : WithBot ℝ} {q : WithTop ℝ} (e : row.seen = .range p q) (hq : ∀ t : ℝ, q = t → 0 < 1 + s * ((t - m) / u)) :
    chartTerm row m u s a b ≤ 0 := by
  obtain ⟨-, h1, h2, h3⟩ := chart_range_order (a := a) hu hs hb hr e hq
  simp only [chartTerm, WindowRow.term, e]
  exact rangeTerm_le_zero h1 h2 h3

/-! ## The log-likelihood in the corner -/

/-- `s → 0` from `0` on, and `b → 0` from above. -/
def toCorner : Filter (ℝ × ℝ) := 𝓝[≥] 0 ×ˢ 𝓝[>] 0

lemma corner_s : Tendsto (fun z : ℝ × ℝ => z.1) toCorner (𝓝 0) := tendsto_fst.mono_right nhdsWithin_le_nhds

lemma corner_b : Tendsto (fun z : ℝ × ℝ => z.2) toCorner (𝓝[>] 0) := tendsto_snd

lemma corner_signs : ∀ᶠ z in toCorner, 0 ≤ z.1 ∧ 0 < z.2 :=
  (tendsto_fst.eventually (self_mem_nhdsWithin : Ici (0:ℝ) ∈ 𝓝[≥] 0)).and (corner_b.eventually self_mem_nhdsWithin)

lemma corner_ahead (d : ℝ) : ∀ᶠ z in toCorner, 0 < 1 + z.1 * d := by
  have h : Tendsto (fun z : ℝ × ℝ => 1 + z.1 * d) toCorner (𝓝 1) := by simpa using (corner_s.mul_const d).const_add 1
  exact h.eventually (lt_mem_nhds one_pos)

lemma corner_age (d : ℝ) : Tendsto (fun z : ℝ × ℝ => farAge z.1 d) toCorner (𝓝 d) := by
  have h1 : ContinuousAt (fun s => farAge s d) 0 := (farAge_deriv (by simp)).continuousAt
  have h2 : Tendsto (fun s => farAge s d) (𝓝 0) (𝓝 d) := by simpa [ContinuousAt, farAge] using h1
  exact h2.comp corner_s

lemma corner_log (d : ℝ) : Tendsto (fun z : ℝ × ℝ => log (1 + z.1 * d)) toCorner (𝓝 0) := by
  have h : Tendsto (fun z : ℝ × ℝ => 1 + z.1 * d) toCorner (𝓝 1) := by simpa using (corner_s.mul_const d).const_add 1
  simpa using h.log one_ne_zero

/-- Each row stays below a number in the corner. -/
lemma corner_bounded (hu : 0 < u) (hr : row.Legal) : ∃ C, ∀ᶠ z in toCorner, ∀ a, chartTerm row m u z.1 a z.2 ≤ C := by
  cases e : row.seen with
  | range p q =>
    refine ⟨0, ?_⟩
    cases q with
    | top => filter_upwards [corner_signs] with z hz a using corner_range_le_zero hu hz.1 hz.2 hr e fun t h => absurd h WithTop.top_ne_coe
    | coe t =>
      filter_upwards [corner_signs, corner_ahead ((t - m) / u)] with z hz ht a
      exact corner_range_le_zero hu hz.1 hz.2 hr e fun t' h => by rw [← WithTop.coe_injective h]; exact ht
  | exact x =>
    cases hl : row.l with
    | bot =>
      refine ⟨1, ?_⟩
      filter_upwards [corner_signs, corner_ahead ((x - m) / u), (corner_log ((x - m) / u)).eventually (lt_mem_nhds (show (-1:ℝ) < 0 by norm_num)),
        corner_b.eventually (Ioo_mem_nhdsGT one_pos)] with z hz hx h1 h2 a
      have h3 := (corner_exact_start (a := a) hu hz.1 hz.2 le_rfl hr hl e hx).1
      have h4 := log_nonpos h2.1.le h2.2.le
      linarith
    | coe l =>
      have hd : (l - m) / u < (x - m) / u := by
        have := hr.2
        rw [e, hl] at this
        exact (div_lt_div_iff_of_pos_right hu).mpr (by linarith [WithBot.coe_lt_coe.mp this.1])
      have h1 : Tendsto (fun z : ℝ × ℝ => log (1 / (farAge z.1 ((x - m) / u) - farAge z.1 ((l - m) / u)) + z.2) - log (1 + z.1 * ((x - m) / u))) toCorner
          (𝓝 (log (1 / ((x - m) / u - (l - m) / u) + 0) - 0)) := by
        have h0 : 0 < (x - m) / u - (l - m) / u := by linarith
        refine ((((tendsto_const_nhds (x := (1:ℝ))).div ((corner_age _).sub (corner_age _)) h0.ne').add (corner_b.mono_right nhdsWithin_le_nhds)).log ?_).sub (corner_log _)
        rw [add_zero]; exact (div_pos one_pos h0).ne'
      refine ⟨log (1 / ((x - m) / u - (l - m) / u) + 0) - 0 + 1, ?_⟩
      filter_upwards [corner_signs, corner_ahead ((l - m) / u), h1.eventually (gt_mem_nhds (lt_add_one _))] with z hz hla h2 a
      exact (corner_exact_entry hu hz.1 hz.2 le_rfl hr hl e hla).2.trans h2.le

/-- The row is exact and watched from the start, or a range watched from the start that begins at a `p > -∞` and ends at a `q < ∞`. -/
def WindowRow.Falls (row : WindowRow) : Prop := row.l = ⊥ ∧ ((∃ x, row.seen = .exact x) ∨ ∃ p q : ℝ, row.seen = .range p q)

lemma corner_row_falls (hu : 0 < u) (hr : row.Legal) (hf : row.Falls) (K : ℝ) : ∀ᶠ z in toCorner, ∀ a, chartTerm row m u z.1 a z.2 ≤ K := by
  obtain ⟨hl, ⟨x, e⟩ | ⟨p, q, e⟩⟩ := hf
  · have h1 : Tendsto (fun z : ℝ × ℝ => log z.2) toCorner atBot := tendsto_log_nhdsGT_zero.comp corner_b
    filter_upwards [corner_signs, corner_ahead ((x - m) / u), (corner_log ((x - m) / u)).eventually (lt_mem_nhds (show (-1:ℝ) < 0 by norm_num)),
      h1.eventually (eventually_le_atBot (K - 1))] with z hz hx h1 h2 a
    have h3 := (corner_exact_start (a := a) hu hz.1 hz.2 le_rfl hr hl e hx).1
    linarith
  · have hpq : p < q := by
      have := hr.2
      rw [e] at this; exact this.2.1 p q rfl rfl
    have h1 : Tendsto (fun z : ℝ × ℝ => exp (z.2 * (farAge z.1 ((q - m) / u) - farAge z.1 ((p - m) / u))) - 1) toCorner (𝓝 0) := by
      have h2 := (((corner_b.mono_right nhdsWithin_le_nhds).mul ((corner_age ((q - m) / u)).sub (corner_age ((p - m) / u)))).rexp).sub_const 1
      simpa using h2
    have h3 : Tendsto (fun z : ℝ × ℝ => exp (z.2 * (farAge z.1 ((q - m) / u) - farAge z.1 ((p - m) / u))) - 1) toCorner (𝓝[>] 0) := by
      refine tendsto_nhdsWithin_iff.mpr ⟨h1, ?_⟩
      filter_upwards [corner_signs, corner_ahead ((p - m) / u)] with z hz hp
      have := farAge_lt hz.1 hp ((div_lt_div_iff_of_pos_right hu).mpr (by linarith) : (p - m) / u < (q - m) / u)
      exact expm1_pos (mul_pos hz.2 (by linarith))
    filter_upwards [corner_signs, corner_ahead ((p - m) / u), (tendsto_log_nhdsGT_zero.comp h3).eventually (eventually_le_atBot K)] with z hz hp h4 a
    exact (corner_range hu hz.1 hz.2 le_rfl hr hl e hp).2.trans h4

variable {ι : Type*} [Fintype ι]

open Classical in
/-- **The most that a row adds in the corner**, by Theorem 11g (a): the page's number of each of its four kinds, and for a range the lower of its number and `0`. -/
noncomputable def cornerTop (m u s b₀ : ℝ) (row : WindowRow) : ℝ :=
  match row.seen, row.l with
  | .exact x, ⊥ => log b₀ - log (1 + s * ((x - m) / u)) - if row.r = ⊤ then 1 else 0
  | .exact x, (l : ℝ) => log (1 / (farAge s ((x - m) / u) - farAge s ((l - m) / u)) + b₀) - log (1 + s * ((x - m) / u))
  | .range (p : ℝ) (q : ℝ), ⊥ => min 0 (log (exp (b₀ * (farAge s ((q - m) / u) - farAge s ((p - m) / u))) - 1))
  | .range _ _, _ => 0

/-- **Theorem 11g (a): the sum of these numbers is a ceiling** on the log-likelihood for every `b ≤ b₀` and every scale, at an offset that reaches none of the ages `l`, `x`, `p` and `q`. -/
theorem corner_sum (hu : 0 < u) {rows : ι → WindowRow} (hr : ∀ i, (rows i).Legal) (hs : 0 ≤ s) (hb : 0 < b) (hbb : b ≤ b₀)
    (ahead : ∀ i, ∀ t : ℝ, (rows i).l = t ∨ (rows i).known = t ∨ (∃ q, (rows i).seen = .range t q) → 0 < 1 + s * ((t - m) / u)) (a : ℝ) :
    chartWindow rows m u s a b ≤ ∑ i, (rows i).n * cornerTop m u s b₀ (rows i) := by
  rw [chartWindow_sum]
  refine Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left ?_ (hr i).1.le
  have A := ahead i
  have zero : ∀ p q, (rows i).seen = .range p q → chartTerm (rows i) m u s a b ≤ 0 := fun p q e => corner_range_le_zero hu hs hb (hr i) e fun t ht => A t (.inr (.inl (by rw [WindowRow.known, e, ht])))
  unfold cornerTop
  split
  · rename_i x e l
    obtain ⟨h1, h2⟩ := corner_exact_start (a := a) hu hs hb hbb (hr i) l e (A x (.inr (.inl (by rw [WindowRow.known, e]))))
    split_ifs with h
    · exact h2 h
    · simpa using h1
  · rename_i x l e hl
    exact (corner_exact_entry (a := a) hu hs hb hbb (hr i) hl e (A l (.inl hl))).2
  · rename_i p q e l
    exact le_min (zero _ _ e) (corner_range (a := a) hu hs hb hbb (hr i) l e (A p (.inr (.inr ⟨q, e⟩)))).2
  · rename_i p q _ _ e
    exact zero _ _ (by assumption)

/-- **Theorem 11g (a): with such a row the log-likelihood goes to minus infinity as `b₀ → 0` and `s₂ → 0`**, whatever the scale. The range has an end `q < ∞`, as the page asks;
`corner_running` is why it must. -/
theorem corner_falls (hu : 0 < u) {rows : ι → WindowRow} (hr : ∀ i, (rows i).Legal) (hf : ∃ i, (rows i).Falls) (m K : ℝ) :
    ∃ s₂ > 0, ∃ b₀ > 0, ∀ s ∈ Icc 0 s₂, ∀ b ∈ Ioc 0 b₀, ∀ a, chartWindow rows m u s a b ≤ K := by
  classical
  obtain ⟨i₀, hf⟩ := hf
  choose C hC using fun i => corner_bounded (m := m) hu (hr i)
  have hn := (hr i₀).1
  have h1 := corner_row_falls (m := m) hu (hr i₀) hf ((K - ∑ i ∈ Finset.univ.erase i₀, (rows i).n * C i) / (rows i₀).n)
  have h2 : ∀ᶠ z in toCorner, ∀ a, chartWindow rows m u z.1 a z.2 ≤ K := by
    filter_upwards [h1, eventually_all.mpr hC] with z h1 h2 a
    rw [chartWindow_sum, ← Finset.add_sum_erase _ _ (Finset.mem_univ i₀)]
    have h3 := mul_le_mul_of_nonneg_left (h1 a) hn.le
    have h4 : ∑ i ∈ Finset.univ.erase i₀, (rows i).n * chartTerm (rows i) m u z.1 a z.2 ≤ ∑ i ∈ Finset.univ.erase i₀, (rows i).n * C i :=
      Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (h2 i a) (hr i).1.le
    rw [mul_div_cancel₀ _ hn.ne'] at h3
    linarith
  obtain ⟨⟨s₂, b₀⟩, ⟨hs, hb⟩, h⟩ := (((nhdsGE_basis (0:ℝ)).prod (nhdsGT_basis (0:ℝ))).eventually_iff).mp h2
  refine ⟨s₂ / 2, half_pos hs, b₀ / 2, half_pos hb, fun s hs' b hb' a => h (x := (s, b)) ⟨⟨hs'.1, ?_⟩, ⟨hb'.1, ?_⟩⟩ a⟩
  · have := hs'.2; change s < s₂; linarith [show 0 < s₂ from hs]
  · have := hb'.2; change b < b₀; linarith [show 0 < b₀ from hb]

/-- **Why the range must have an end.** Of two units watched from the start without a window's end, one was found failed at `q` and one still runs at `p`. That one is a range with
`l = -∞ < p`, but the log-likelihood stays above one number however small `b₀` and `s₂` are. -/
theorem corner_running (q p m u : ℝ) :
    ∃ K, ∀ s₂ > 0, ∀ b₀ > 0, ∃ s ∈ Icc 0 s₂, ∃ b ∈ Ioc 0 b₀, ∃ a, K ≤ chartWindow ![(⟨⊥, .range ⊥ q, ⊤, 1⟩ : WindowRow), ⟨⊥, .range p ⊤, ⊤, 1⟩] m u s a b := by
  set dq := (q - m) / u with hdq
  set dp := (p - m) / u with hdp
  refine ⟨log (1 - exp (-exp (-|dq|))) - exp |dp|, fun s₂ hs b₀ hb => ⟨0, ⟨le_rfl, hs.le⟩, min b₀ 1, ⟨lt_min hb one_pos, min_le_left _ _⟩, 0, ?_⟩⟩
  have hb1 : 0 < min b₀ 1 := lt_min hb one_pos
  have hb2 : min b₀ 1 ≤ 1 := min_le_right _ _
  have e : ∀ d, chartCum 0 0 (min b₀ 1) d = exp (min b₀ 1 * d) := fun d => by rw [chartCum_ahead (by simp)]; simp [farAge]
  rw [chartWindow_sum, Fin.sum_univ_two]
  simp only [chartTerm, WindowRow.term, Matrix.cons_val_zero, Matrix.cons_val_one, rangeTerm, atStart_bot, atStart_coe, WithTop.map_coe, WithTop.map_top, logWithin_top, logWithin_coe, e, ← hdq, ← hdp]
  have h1 : -|dq| ≤ min b₀ 1 * dq := by
    have h2 := neg_abs_le dq
    have h3 := abs_nonneg dq
    nlinarith
  have h2 : min b₀ 1 * dp ≤ |dp| := by
    have h2 := le_abs_self dp
    have h3 := abs_nonneg dp
    nlinarith
  have h3 := exp_le_exp.mpr h1
  have h4 := exp_le_exp.mpr h2
  have h5 : log (1 - exp (-exp (-|dq|))) ≤ log (1 - exp (-exp (min b₀ 1 * dq))) := by
    refine log_le_log ?_ ?_
    · rw [sub_pos, exp_lt_one_iff]; linarith [exp_pos (-|dq|)]
    · have := exp_le_exp.mpr (neg_le_neg h3); linarith
  simp only [sub_zero, neg_zero, zero_add, one_mul, add_zero]
  linarith

/-! ## Theorem 11g (b) -/

omit [Fintype ι] in
/-- **Theorem 11g (b)**: with the hazard's own multiplier `κ`, `H = κ e^(b y) / b`, every `H(t)` is at least `κ e^(-b₀ max (-y(t), 0)) / b₀`. -/
theorem corner_multiplier {κ d : ℝ} (hκ : 0 < κ) (hb : 0 < b) (hbb : b ≤ b₀) (h : 0 < 1 + s * d) :
    chartCum s (log (κ / b)) b d = κ * exp (b * farAge s d) / b ∧ κ * exp (-(b₀ * max (-farAge s d) 0)) / b₀ ≤ chartCum s (log (κ / b)) b d := by
  have e : chartCum s (log (κ / b)) b d = κ * exp (b * farAge s d) / b := by rw [chartCum_ahead h, exp_add, exp_log (by positivity)]; ring
  refine ⟨e, ?_⟩
  rw [e]
  have h1 : -(b₀ * max (-farAge s d) 0) ≤ b * farAge s d := by
    have h2 := le_max_left (-farAge s d) 0
    have h3 := mul_le_mul_of_nonneg_right hbb (le_max_right (-farAge s d) 0)
    have h4 := mul_le_mul_of_nonneg_left h2 hb.le
    linarith
  exact div_le_div₀ (by positivity) (mul_le_mul_of_nonneg_left (exp_le_exp.mpr h1) hκ.le) hb hbb

/-- `n₁ log (1 - e^(-h)) - n₃ h` is greatest at `e^(-h) = n₃ / (n₁ + n₃)`. -/
lemma two_kinds {n₁ n₃ h : ℝ} (h1 : 0 < n₁) (h3 : 0 ≤ n₃) (hh : 0 < h) : n₁ * log (1 - exp (-h)) - n₃ * h ≤ n₁ * log (n₁ / (n₁ + n₃)) + n₃ * log (n₃ / (n₁ + n₃)) := by
  have hv : 0 < 1 - exp (-h) := by rw [sub_pos, exp_lt_one_iff]; linarith
  rcases h3.eq_or_lt with rfl | h3
  · have := log_nonpos hv.le (by linarith [exp_pos (-h)])
    simp only [add_zero, zero_mul, sub_zero, div_self h1.ne', log_one, mul_zero]
    nlinarith
  · have hN : 0 < n₁ + n₃ := by linarith
    have k1 := log_le_sub_one_of_pos (div_pos hv (div_pos h1 hN))
    have k3 := log_le_sub_one_of_pos (div_pos (exp_pos (-h)) (div_pos h3 hN))
    rw [log_div hv.ne' (div_pos h1 hN).ne'] at k1
    rw [log_div (exp_pos _).ne' (div_pos h3 hN).ne', log_exp] at k3
    have e1 : n₁ * ((1 - exp (-h)) / (n₁ / (n₁ + n₃)) - 1) + n₃ * (exp (-h) / (n₃ / (n₁ + n₃)) - 1) = 0 := by field_simp; ring
    have := mul_le_mul_of_nonneg_left k1 h1.le
    have := mul_le_mul_of_nonneg_left k3 h3.le
    linarith

omit [Fintype ι] in
/-- **Theorem 11g (b)**: what the ranges `(-∞, -∞, q, ∞)` (the rows of `A`, of the count `n₁`) and the units `(-∞, p, ∞, ∞)` (those of `B`, of the count `n₂`) add together. -/
theorem corner_found_and_running {rows : ι → WindowRow} (A B : Finset ι) (hA : ∀ i ∈ A, 0 < (rows i).n) (hB : ∀ i ∈ B, 0 < (rows i).n) (q p : ι → ℝ)
    (eA : ∀ i ∈ A, (rows i).l = ⊥ ∧ (rows i).seen = .range ⊥ (q i) ∧ (rows i).r = ⊤) (eB : ∀ i ∈ B, (rows i).l = ⊥ ∧ (rows i).seen = .range (p i) ⊤ ∧ (rows i).r = ⊤)
    (hb : 0 < b) (hbb : b ≤ b₀) {ybar : ℝ} (yA : ∀ i ∈ A, 0 < 1 + s * ((q i - m) / u) ∧ |farAge s ((q i - m) / u)| ≤ ybar)
    (yB : ∀ i ∈ B, 0 < 1 + s * ((p i - m) / u) ∧ |farAge s ((p i - m) / u)| ≤ ybar) {th : ℝ} (h1 : th < 1) {n₁ n₂ n₃ : ℝ} (e1 : n₁ = ∑ i ∈ A, (rows i).n)
    (e2 : n₂ = ∑ i ∈ B, (rows i).n) (e3 : n₃ = (1 - th) * n₂ * exp (-(2 * b₀ * ybar))) :
    ∑ i ∈ A, (rows i).n * chartTerm (rows i) m u s a b + ∑ i ∈ B, (rows i).n * chartTerm (rows i) m u s a b ≤
      n₁ * log (n₁ / (n₁ + n₃)) + n₃ * log (n₃ / (n₁ + n₃)) - th * ∑ i ∈ B, (rows i).n * chartCum s a b ((p i - m) / u) := by
  have tA : ∀ i ∈ A, chartTerm (rows i) m u s a b = log (1 - exp (-chartCum s a b ((q i - m) / u))) := fun i hi => by
    obtain ⟨k1, k2, k3⟩ := eA i hi
    simp [chartTerm, WindowRow.term, k1, k2, k3, rangeTerm]
  have tB : ∀ i ∈ B, chartTerm (rows i) m u s a b = -chartCum s a b ((p i - m) / u) := fun i hi => by
    obtain ⟨k1, k2, k3⟩ := eB i hi
    simp [chartTerm, WindowRow.term, k1, k2, k3, rangeTerm]
  rw [Finset.sum_congr rfl fun i hi => by rw [tA i hi], Finset.sum_congr (rfl : B = B) fun i hi => by rw [tB i hi]]
  have hn2 : 0 ≤ n₂ := by rw [e2]; exact Finset.sum_nonneg fun i hi => (hB i hi).le
  have hn3 : 0 ≤ n₃ := by rw [e3]; exact mul_nonneg (mul_nonneg (by linarith) hn2) (exp_nonneg _)
  have sB : ∑ i ∈ B, (rows i).n * -chartCum s a b ((p i - m) / u) = -((1 - th) * ∑ i ∈ B, (rows i).n * chartCum s a b ((p i - m) / u)) - th * ∑ i ∈ B, (rows i).n * chartCum s a b ((p i - m) / u) := by
    simp only [mul_neg, Finset.sum_neg_distrib]; ring
  rw [sB]
  rcases A.eq_empty_or_nonempty with rfl | hne
  · have h2 : 0 ≤ ∑ i ∈ B, (rows i).n * chartCum s a b ((p i - m) / u) := Finset.sum_nonneg fun i hi => mul_nonneg (hB i hi).le (chartCum_nonneg _ _ _ _)
    have h3 : n₃ * log (n₃ / (n₁ + n₃)) = 0 := by
      rw [e1, Finset.sum_empty, zero_add]
      rcases hn3.eq_or_lt with h | h
      · rw [← h, zero_mul]
      · rw [div_self h.ne', log_one, mul_zero]
    have h4 : n₁ = 0 := by rw [e1, Finset.sum_empty]
    rw [h3, h4, Finset.sum_empty]
    have := mul_nonneg (by linarith : 0 ≤ 1 - th) h2
    linarith
  · obtain ⟨j, hj, hmax⟩ := A.exists_max_image (fun i => chartCum s a b ((q i - m) / u)) hne
    set H₁ := chartCum s a b ((q j - m) / u) with hH
    have hH1 : 0 < H₁ := by rw [hH, chartCum_ahead (yA j hj).1]; exact exp_pos _
    have hn1 : 0 < n₁ := by rw [e1]; exact Finset.sum_pos hA hne
    have b1 : ∑ i ∈ A, (rows i).n * log (1 - exp (-chartCum s a b ((q i - m) / u))) ≤ n₁ * log (1 - exp (-H₁)) := by
      rw [e1, Finset.sum_mul]
      refine Finset.sum_le_sum fun i hi => mul_le_mul_of_nonneg_left (log_le_log ?_ ?_) (hA i hi).le
      · rw [sub_pos, exp_lt_one_iff, neg_lt_zero, chartCum_ahead (yA i hi).1]; exact exp_pos _
      · have := exp_le_exp.mpr (neg_le_neg (hmax i hi)); linarith
    have b2 : n₃ * H₁ ≤ (1 - th) * ∑ i ∈ B, (rows i).n * chartCum s a b ((p i - m) / u) := by
      have h2 : ∀ i ∈ B, exp (-(2 * b₀ * ybar)) * H₁ ≤ chartCum s a b ((p i - m) / u) := fun i hi => by
        rw [hH, chartCum_ahead (yA j hj).1, chartCum_ahead (yB i hi).1, ← exp_add, exp_le_exp]
        have k1 := (abs_le.mp (yA j hj).2).2
        have k2 := (abs_le.mp (yB i hi).2).1
        have k3 : 0 ≤ ybar := (abs_nonneg _).trans (yA j hj).2
        have k4 := mul_le_mul_of_nonneg_right hbb k3
        have k5 := mul_le_mul_of_nonneg_left k1 hb.le
        have k6 := mul_le_mul_of_nonneg_left k2 hb.le
        linarith
      rw [e3, e2, mul_assoc, mul_assoc]
      refine mul_le_mul_of_nonneg_left ?_ (by linarith)
      rw [Finset.sum_mul]
      exact Finset.sum_le_sum fun i hi => mul_le_mul_of_nonneg_left (h2 i hi) (hB i hi).le
    have b3 := two_kinds hn1 hn3 hH1
    linarith

end Corner

end Surpyval.OffsetWindow
