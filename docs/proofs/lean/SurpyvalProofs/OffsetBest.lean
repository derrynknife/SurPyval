import SurpyvalProofs.OffsetHazards

/-!
# The best Weibull with an offset and a shape of 1 or more

**Theorem 11a** of `docs/proofs/offsets_mixtures.rst`. Failures at known ages, units still running, units found failed by an age and
units that failed between two, each watched from the start or from an age of its own; no window has an end (`OffsetData`). The first unit
known to have failed did so at the known age `x1`, and some unit was seen alive at a later age, after it entered
(`OffsetRow.WatchedTo`). Then

* no Weibull with an offset below `x1` and a shape of 1 or more has a log-likelihood above a number that is at least that of every
  peak with a shape above 1, of every Exponential with an offset below `x1`, and of every Gumbel (`offset_guarantee`);
* where such a Weibull is above every Exponential and every Gumbel, by however little, there is a best one, and it is a peak
  (`offset_best_exists`);
* the log-likelihood of these Weibulls has an upper limit, and it is the highest of the three (`offset_upper_limit`);
* on failures at known ages and units still running the best Exponential is a formula (`offset_exponentials`, `offset_guarantee_followed`).

An Exponential with the offset `x1` itself is the limit of those with an earlier one, so it needs no word of its own. (If a unit is known to have
failed by `x1`, that Exponential gives it the chance `0`.)

The proof follows the page but for one step. The page bounds the likelihood in two charts, near the first failure and far from it;
here one bound does for both (`offset_bound`), with the log hazard `u` at an age `m` that no failure is later than, and
`z = (beta - 1) / (m - gamma)`: at most `R u - D z - A e^u / (2 + k z)`. So points above a number are bounded in `u` and `z`, and what is
left is an offset that comes to `x1` or runs off to minus infinity.
-/

open Real Set Filter Topology

namespace Surpyval

/-! ## The rows -/

/-- The weight of the row's failures at a known age. -/
def OffsetRow.failed (row : OffsetRow) : ℝ :=
  match row.seen with
  | .failedAt _ => row.n
  | _ => 0

/-- The unit was seen alive at the age `t`, later than it entered: `t` is its age at failure if that is known, its last age if it is
still running, or the start of the range in which it failed. -/
def OffsetRow.WatchedTo (t : ℝ) (row : OffsetRow) : Prop :=
  row.l < t ∧ (row.seen = .failedAt t ∨ row.seen = .running t ∨ ∃ b, row.seen = .failedBetween t b)

/-! ## Sums -/

section Sums

variable {X ι : Type*}

lemma sum_le_less {l : List ι} {f g : ι → ℝ} (h : ∀ i ∈ l, f i ≤ g i) {i : ι} (hi : i ∈ l) {e : ℝ} (he : f i ≤ g i - e) :
    (l.map f).sum ≤ (l.map g).sum - e := by
  induction l with
  | nil => exact absurd hi List.not_mem_nil
  | cons r l ih =>
    simp only [List.map_cons, List.sum_cons]
    rcases List.mem_cons.mp hi with rfl | h'
    · have := List.sum_le_sum fun j hj => h j (List.mem_cons_of_mem _ hj)
      linarith
    · have := ih (fun j hj => h j (List.mem_cons_of_mem _ hj)) h'
      linarith [h r List.mem_cons_self]

lemma sum_minus (l : List ι) (f g : ι → ℝ) : (l.map fun i => f i - g i).sum = (l.map f).sum - (l.map g).sum := by
  induction l with
  | nil => simp
  | cons r l ih => simp only [List.map_cons, List.sum_cons, ih]; ring

/-- Row by row no higher in the end, so the sum is no higher in the end. -/
lemma sum_compare {F : Filter X} {l : List ι} {f g : ι → X → ℝ} (h : ∀ i ∈ l, ∀ e > 0, ∀ᶠ p in F, f i p ≤ g i p + e) :
    ∀ e > 0, ∀ᶠ p in F, (l.map fun i => f i p).sum ≤ (l.map fun i => g i p).sum + e := by
  induction l with
  | nil => intro e he; exact Eventually.of_forall fun p => by simpa using he.le
  | cons r l ih =>
    intro e he
    filter_upwards [h r List.mem_cons_self (e / 2) (by positivity),
      ih (fun j hj => h j (List.mem_cons_of_mem _ hj)) (e / 2) (by positivity)] with p h1 h2
    simp only [List.map_cons, List.sum_cons]
    linarith

/-- One row falls without a limit, and the others are bounded above: so does the sum. -/
lemma sum_falls {F : Filter X} {l : List ι} {f : ι → X → ℝ} (h : ∀ i ∈ l, ∃ B, ∀ᶠ p in F, f i p ≤ B) {i : ι} (hi : i ∈ l)
    (hf : Tendsto (f i) F atBot) : Tendsto (fun p => (l.map fun i => f i p).sum) F atBot := by
  have bdd : ∀ l' : List ι, (∀ i ∈ l', ∃ B, ∀ᶠ p in F, f i p ≤ B) → ∃ B, ∀ᶠ p in F, (l'.map fun i => f i p).sum ≤ B := by
    intro l' h'
    induction l' with
    | nil => exact ⟨0, Eventually.of_forall fun p => by simp⟩
    | cons r l' ih =>
      obtain ⟨B, hB⟩ := ih fun j hj => h' j (List.mem_cons_of_mem _ hj)
      obtain ⟨C, hC⟩ := h' r List.mem_cons_self
      refine ⟨C + B, ?_⟩
      filter_upwards [hB, hC] with p h1 h2
      simp only [List.map_cons, List.sum_cons]; linarith
  induction l with
  | nil => exact absurd hi List.not_mem_nil
  | cons r l ih =>
    simp only [List.map_cons, List.sum_cons]
    rcases List.mem_cons.mp hi with rfl | h'
    · obtain ⟨B, hB⟩ := bdd l fun j hj => h j (List.mem_cons_of_mem _ hj)
      exact tendsto_atBot_add_right_of_ge' _ B hf hB
    · obtain ⟨B, hB⟩ := h r List.mem_cons_self
      exact tendsto_atBot_add_left_of_ge' _ B hB (ih (fun j hj => h j (List.mem_cons_of_mem _ hj)) h')

/-- Along an ultrafilter a bounded function has a limit. -/
lemma ultra_limit (U : Ultrafilter X) {f : X → ℝ} {a b : ℝ} (h : ∀ᶠ p in U, f p ∈ Icc a b) :
    ∃ y ∈ Icc a b, Tendsto f U (𝓝 y) := by
  have := isCompact_Icc.ultrafilter_le_nhds (U.map f) (by rw [le_principal_iff]; exact h)
  exact this

/-- And one without a lower bound runs off to minus infinity. -/
lemma ultra_atBot (U : Ultrafilter X) {f : X → ℝ} (h : ¬∃ b, ∀ᶠ p in U, b ≤ f p) : Tendsto f U atBot := by
  refine tendsto_atBot.mpr fun b => ?_
  have h1 : ¬∀ᶠ p in U, b ≤ f p := fun h' => h ⟨b, h'⟩
  exact (Ultrafilter.eventually_not.mpr h1).mono fun p hp => (not_le.mp hp).le

end Sums

/-! ## What a row adds at most -/

lemma log_age_share {gamma x m : ℝ} (hx : gamma < x) (hxm : x ≤ m) : log ((x - gamma) / (m - gamma)) ≤ 0 :=
  log_nonpos (div_nonneg (by linarith) (by linarith)) ((div_le_one (by linarith)).mpr (by linarith))

section Bounds

variable {row : OffsetRow} (h : row.Legal) {m gamma alpha beta : ℝ} (hg : row.After gamma) (hm : gamma < m) (ha : 0 < alpha)
  (hb : 1 ≤ beta) (hlast : ∀ x, row.seen = .failedAt x → x ≤ m)
include h hg hm ha hb hlast

/-- At most the weight of its failures times the log hazard at `m`, the latest age of a failure or a later one. -/
lemma value_le : row.value (fun t => hazAt t gamma alpha beta) (since (offsetCum gamma alpha beta) row.l) ≤
    row.failed * hazAt m gamma alpha beta := by
  have hb0 : 0 < beta := by linarith
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, h⟩ := h
  have hn : 0 < n := hn
  cases seen with
  | failedAt x =>
    have hx : gamma < x := WithTop.coe_lt_coe.mp hg
    have h1 := haz_pivot hm ha hb0 hx
    have h2 : (beta - 1) * log ((x - gamma) / (m - gamma)) ≤ 0 :=
      mul_nonpos_of_nonneg_of_nonpos (by linarith) (log_age_share hx (hlast x rfl))
    have h3 := since_nonneg ha hb0 (gamma := gamma) h.1.le
    exact mul_le_mul_of_nonneg_left (by simp only; linarith) hn.le
  | running x =>
    have h3 := since_nonneg ha hb0 (gamma := gamma) h.1
    simp only [OffsetRow.value, OffsetRow.failed, zero_mul]
    exact mul_nonpos_of_nonneg_of_nonpos hn.le (by linarith)
  | failedBy x =>
    have h3 := since_pos ha hb0 h.1 (WithTop.coe_lt_coe.mp hg : gamma < x)
    simp only [OffsetRow.value, OffsetRow.failed, zero_mul]
    have h4 : exp (-since (offsetCum gamma alpha beta) l x) < 1 := by rw [exp_lt_one_iff]; linarith
    exact mul_nonpos_of_nonneg_of_nonpos hn.le (log_nonpos (by linarith) (by linarith [exp_pos (-since (offsetCum gamma alpha beta) l x)]))
  | failedBetween a b =>
    have h3 := since_nonneg ha hb0 (gamma := gamma) h.1
    simp only [OffsetRow.value, OffsetRow.failed, zero_mul]
    have h4 : exp (-since (offsetCum gamma alpha beta) l b) < exp (-since (offsetCum gamma alpha beta) l a) :=
      exp_lt_exp.mpr (by unfold since; linarith [offsetCum_lt ha hb0 h.2.1 (WithTop.coe_lt_coe.mp hg : gamma < b)])
    have h5 : exp (-since (offsetCum gamma alpha beta) l a) ≤ 1 := by rw [exp_le_one_iff]; linarith
    exact mul_nonpos_of_nonneg_of_nonpos hn.le (log_nonpos (by linarith) (by linarith [exp_pos (-since (offsetCum gamma alpha beta) l b)]))

omit hb hlast in
/-- And the failures at `x` at most their weight times the log hazard there. -/
lemma value_failed {x : ℝ} (hb : 0 < beta) (hx : row.seen = .failedAt x) :
    row.value (fun t => hazAt t gamma alpha beta) (since (offsetCum gamma alpha beta) row.l) ≤
      row.failed * hazAt m gamma alpha beta - row.n * ((beta - 1) * log ((m - gamma) / (x - gamma))) := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain rfl : seen = .failedAt x := hx
  obtain ⟨hn, h⟩ := h
  have hn : 0 < n := hn
  have hx : gamma < x := WithTop.coe_lt_coe.mp hg
  have h1 := haz_pivot hm ha hb hx
  have h3 := since_nonneg ha hb (gamma := gamma) h.1.le
  have h4 : log ((x - gamma) / (m - gamma)) = -log ((m - gamma) / (x - gamma)) := by rw [← log_inv, inv_div]
  rw [h4] at h1
  simp only [OffsetRow.value, OffsetRow.failed]
  rw [← mul_sub]
  exact mul_le_mul_of_nonneg_left (by linarith) hn.le

omit hm in
/-- And a unit that was watched to `m` takes off the hazard summed up from its entry to `m`. -/
lemma value_watched (hw : row.WatchedTo m) : row.value (fun t => hazAt t gamma alpha beta) (since (offsetCum gamma alpha beta) row.l) ≤
    row.failed * hazAt m gamma alpha beta - row.n * since (offsetCum gamma alpha beta) row.l m := by
  have hb0 : 0 < beta := by linarith
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, h⟩ := h
  have hn : 0 < n := hn
  obtain ⟨hl, rfl | rfl | ⟨b, rfl⟩⟩ := hw
  · simp only [OffsetRow.value, OffsetRow.failed]; linarith
  · simp only [OffsetRow.value, OffsetRow.failed]; linarith
  · simp only [OffsetRow.value, OffsetRow.failed, zero_mul, zero_sub, ← mul_neg]
    refine mul_le_mul_of_nonneg_left ?_ hn.le
    have h4 : exp (-since (offsetCum gamma alpha beta) l b) < exp (-since (offsetCum gamma alpha beta) l m) :=
      exp_lt_exp.mpr (by unfold since; linarith [offsetCum_lt ha hb0 h.2.1 (WithTop.coe_lt_coe.mp hg : gamma < b)])
    refine (log_le_log (sub_pos.mpr h4) (sub_le_self _ (exp_pos _).le)).trans ?_
    rw [log_exp]

end Bounds

/-- The hazard summed up from the entry to `m` is at least that at `m` times the time watched, or its part that the shape leaves. -/
lemma since_ge {m gamma alpha beta k : ℝ} {l : WithBot ℝ} (hm : gamma < m) (ha : 0 < alpha) (hb : 1 ≤ beta) (hk : 0 < k)
    (hkm : k ≤ m - gamma) (hkl : ∀ p : ℝ, l = p → k ≤ m - p) :
    exp (hazAt m gamma alpha beta) * (k / (1 + beta * k / (m - gamma))) ≤ since (offsetCum gamma alpha beta) l m := by
  have hb0 : 0 < beta := by linarith
  have hw : 0 < m - gamma := by linarith
  -- the share of the time from the offset to `m` at which the unit entered
  obtain ⟨q, hq0, hq, e⟩ : ∃ q, 0 ≤ q ∧ k ≤ (m - gamma) * (1 - q) ∧ since (offsetCum gamma alpha beta) l m =
      exp (hazAt m gamma alpha beta) * ((m - gamma) / beta) * (1 - q ^ beta) := by
    have e1 : offsetCum gamma alpha beta m = exp (hazAt m gamma alpha beta) * ((m - gamma) / beta) := by
      rw [offsetCum_pivot hm ha hb0, max_eq_left hw.le, div_self hw.ne', one_rpow, mul_one]
    induction l with
    | bot =>
      refine ⟨0, le_rfl, by linarith, ?_⟩
      simp only [since, entryHaz]
      rw [e1, zero_rpow hb0.ne']; ring
    | coe l =>
      refine ⟨max (l - gamma) 0 / (m - gamma), div_nonneg (le_max_right _ _) hw.le, ?_, ?_⟩
      · rw [mul_sub, mul_div_cancel₀ _ hw.ne', mul_one]
        have := hkl l rfl
        rcases max_cases (l - gamma) 0 with ⟨h1, _⟩ | ⟨h1, _⟩ <;> rw [h1] <;> linarith
      · simp only [since, entryHaz]
        rw [e1, offsetCum_pivot hm ha hb0]; ring
  have hq1 : q < 1 := by
    by_contra hc
    nlinarith [mul_nonneg hw.le (sub_nonneg.mpr (not_lt.mp hc))]
  set y := beta * (1 - q) with hy
  have hy0 : 0 < y := mul_pos hb0 (by linarith)
  have h1 : q ^ beta ≤ (1 + y)⁻¹ := by
    calc q ^ beta ≤ exp (-(1 - q)) ^ beta := rpow_le_rpow hq0 (by linarith [add_one_le_exp (-(1 - q))]) hb0.le
      _ = (exp y)⁻¹ := by rw [← exp_mul, ← exp_neg]; congr 1; rw [hy]; ring
      _ ≤ (1 + y)⁻¹ := inv_anti₀ (by positivity) (by linarith [add_one_le_exp y])
  have h2 : beta * k / (m - gamma) ≤ y := by
    rw [div_le_iff₀ hw, hy]; nlinarith
  have h3 : 0 < beta * k / (m - gamma) := by positivity
  have h4 : beta * k / (m - gamma) / (1 + beta * k / (m - gamma)) ≤ 1 - q ^ beta := by
    refine le_trans ?_ (sub_le_sub_left h1 1)
    rw [div_le_iff₀ (by positivity), ← sub_nonneg]
    have : (1 - (1 + y)⁻¹) * (1 + beta * k / (m - gamma)) - beta * k / (m - gamma) = (y - beta * k / (m - gamma)) / (1 + y) := by
      field_simp; ring
    rw [this]; exact div_nonneg (by linarith) (by positivity)
  rw [e, mul_assoc]
  refine mul_le_mul_of_nonneg_left ?_ (exp_pos _).le
  calc k / (1 + beta * k / (m - gamma)) = (m - gamma) / beta * (beta * k / (m - gamma) / (1 + beta * k / (m - gamma))) := by
        field_simp
    _ ≤ _ := mul_le_mul_of_nonneg_left h4 (by positivity)

/-- The points at which the bound is above a number are bounded in both. -/
lemma bound_coercive {R D A k : ℝ} (hR : 0 < R) (hD : 0 < D) (hA : 0 < A) (hk : 0 < k) (c : ℝ) :
    ∃ B, ∀ u z, 0 ≤ z → c ≤ R * u - D * z - A * exp u / (2 + k * z) → u ∈ Icc (-B) B ∧ z ∈ Icc 0 B := by
  have tangent : ∀ {q : ℝ}, 0 < q → ∀ u, R * u - q * exp u ≤ R * log (R / q) - R := fun {q} hq u => by
    have k := log_le_sub_one_of_pos (x := q * exp u / R) (by positivity)
    rw [log_div (by positivity) hR.ne', log_mul hq.ne' (exp_ne_zero _), log_exp] at k
    rw [log_div hR.ne' hq.ne']
    have k2 := mul_le_mul_of_nonneg_left k hR.le
    have e : R * (q * exp u / R - 1) = q * exp u - R := by field_simp
    rw [e] at k2; linarith
  -- `R log (2 + k z)` is at most `D z / 2` and a constant
  obtain ⟨C, hC⟩ : ∃ C, ∀ z, 0 ≤ z → R * log (2 + k * z) ≤ D / 2 * z + C := by
    refine ⟨R * (2 * D / (2 * R * k) + log (2 * R * k / D)), fun z hz => ?_⟩
    have hs : 0 < D / (2 * R * k) := by positivity
    have k1 := log_le_sub_one_of_pos (x := D / (2 * R * k) * (2 + k * z)) (by positivity)
    rw [log_mul hs.ne' (by positivity)] at k1
    have k2 : log (D / (2 * R * k)) = -log (2 * R * k / D) := by rw [← log_inv, inv_div]
    rw [k2] at k1
    have k3 := mul_le_mul_of_nonneg_left k1 hR.le
    have e : R * (D / (2 * R * k) * (2 + k * z) - 1) = D / 2 * z + R * (2 * D / (2 * R * k)) - R := by field_simp; ring
    rw [e] at k3; linarith
  set C1 := R * log (2 * R / A) - R + C - c with hC1
  -- half of the exponential is used for the bound, half is left
  have key : ∀ u z, 0 ≤ z → c ≤ R * u - D * z - A * exp u / (2 + k * z) →
      D / 2 * z + A / (2 * (2 + k * z)) * exp u ≤ C1 := fun u z hz h => by
    have hs : 0 < 2 + k * z := by positivity
    have hq : 0 < A / (2 * (2 + k * z)) := by positivity
    have h1 := tangent hq u
    have e1 : A * exp u / (2 + k * z) = A / (2 * (2 + k * z)) * exp u + A / (2 * (2 + k * z)) * exp u := by field_simp; ring
    have e2 : log (R / (A / (2 * (2 + k * z)))) = log (2 * R / A) + log (2 + k * z) := by
      rw [← log_mul (by positivity) hs.ne']; congr 1; field_simp
    rw [e2, show R * (log (2 * R / A) + log (2 + k * z)) = R * log (2 * R / A) + R * log (2 + k * z) by ring] at h1
    rw [e1] at h
    linarith [hC z hz]
  set Z := 2 * C1 / D with hZ
  set E := C1 * (2 * (2 + k * |Z|)) / A with hE
  refine ⟨|Z| + |E| + |c / R|, fun u z hz h => ?_⟩
  have h0 := key u z hz h
  have hs : 0 < 2 + k * z := by positivity
  have h1 : z ≤ Z := by
    rw [hZ, le_div_iff₀ hD]
    have : 0 < A / (2 * (2 + k * z)) * exp u := by positivity
    linarith
  have hC1p : 0 ≤ C1 := le_trans (by positivity) h0
  have h2 : exp u ≤ E := by
    have h3 : A / (2 * (2 + k * z)) * exp u ≤ C1 := by linarith [mul_nonneg (by positivity : 0 ≤ D / 2) hz]
    have h4 : A * exp u ≤ C1 * (2 * (2 + k * z)) := by
      rw [div_mul_eq_mul_div, div_le_iff₀ (by positivity)] at h3; exact h3
    rw [hE, le_div_iff₀ hA, mul_comm]
    refine h4.trans (mul_le_mul_of_nonneg_left ?_ hC1p)
    have := mul_le_mul_of_nonneg_left (h1.trans (le_abs_self Z)) hk.le
    linarith
  have h5 : c / R ≤ u := by
    rw [div_le_iff₀ hR]
    have : 0 < A * exp u / (2 + k * z) := by positivity
    have := mul_nonneg hD.le hz
    linarith
  have h6 := add_one_le_exp u
  have := abs_nonneg Z; have := abs_nonneg E; have := abs_nonneg (c / R)
  have := le_abs_self Z; have := le_abs_self E; have := neg_abs_le (c / R)
  exact ⟨⟨by linarith, by linarith⟩, hz, by linarith⟩

/-! ## The offset comes to the first failure -/

/-- An Exponential's row, by the log hazard `u` that the Weibull has at one age. -/
noncomputable def OffsetRow.levelValue (u gamma : ℝ) (row : OffsetRow) : ℝ :=
  row.value (fun _ => u) (since (fun t => exp u * max (t - gamma) 0) row.l)

lemma level_sum {rows : List OffsetRow} {x1 : ℝ} (H : OffsetData rows x1) {u gamma : ℝ} (hg : gamma < x1) :
    (rows.map (OffsetRow.levelValue u gamma)).sum = lawLogLik rows (offsetExponential gamma (exp u)) := by
  unfold lawLogLik
  congr 1
  refine List.map_congr_left fun row hrow => ?_
  rw [exponential_value (H.legal row hrow) (H.noEnd row hrow) (H.after hg row hrow) (exp_pos u), log_exp]
  rfl

section Near

variable {F : Filter (ℝ × ℝ × ℝ)} {m x1 z0 U0 : ℝ} (hm : x1 < m) (ev : ∀ᶠ p in F, p.1 < x1 ∧ 0 < p.2.1 ∧ 1 ≤ p.2.2)
  (hg : Tendsto (fun p => p.1) F (𝓝 x1)) (hz : Tendsto (fun p => (p.2.2 - 1) / (m - p.1)) F (𝓝 z0))
  (hU : Tendsto (fun p => hazAt m p.1 p.2.1 p.2.2) F (𝓝 U0))

include hm ev hg hz in
/-- With shapes that stay away from 1 the first failures' term falls without a limit. -/
lemma near_steep (hz0 : 0 < z0) : Tendsto (fun p => (p.2.2 - 1) * log ((m - p.1) / (x1 - p.1))) F atTop := by
  have hW : Tendsto (fun p => m - p.1) F (𝓝 (m - x1)) := tendsto_const_nhds.sub hg
  have hw : 0 < m - x1 := by linarith
  have hb : Tendsto (fun p => p.2.2 - 1) F (𝓝 (z0 * (m - x1))) := by
    refine (hz.mul hW).congr' ?_
    filter_upwards [hW.eventually_const_lt hw] with p hp
    field_simp
  have hv : Tendsto (fun p => x1 - p.1) F (𝓝[>] 0) := by
    refine tendsto_nhdsWithin_iff.mpr ⟨?_, ev.mono fun p hp => sub_pos.mpr hp.1⟩
    simpa using (tendsto_const_nhds (x := x1)).sub hg
  have hq : Tendsto (fun p => (m - p.1) / (x1 - p.1)) F atTop := by
    simp only [div_eq_mul_inv]
    exact hW.pos_mul_atTop hw (tendsto_inv_nhdsGT_zero.comp hv)
  exact hb.pos_mul_atTop (by positivity) (tendsto_log_atTop.comp hq)

include hm ev hg hz hU in
/-- With the shape going to 1 the hazard tends to that of an Exponential from `x1`. -/
lemma near_cum (hz0 : z0 = 0) (t : ℝ) : Tendsto (fun p => offsetCum p.1 p.2.1 p.2.2 t) F (𝓝 (exp U0 * max (t - x1) 0)) := by
  have hW : Tendsto (fun p => m - p.1) F (𝓝 (m - x1)) := tendsto_const_nhds.sub hg
  have hw : 0 < m - x1 := by linarith
  have hb : Tendsto (fun p => p.2.2) F (𝓝 1) := by
    have := (hz.mul hW).add_const 1
    rw [hz0, zero_mul, zero_add] at this
    refine this.congr' ?_
    filter_upwards [hW.eventually_const_lt hw] with p hp
    field_simp; ring
  have k : Tendsto (fun p => max (t - p.1) 0 / (m - p.1)) F (𝓝 (max (t - x1) 0 / (m - x1))) :=
    ((tendsto_const_nhds.sub hg).max tendsto_const_nhds).div hW hw.ne'
  have := (hU.rexp.mul (hW.div hb one_ne_zero)).mul (k.rpow hb (Or.inr one_pos))
  rw [rpow_one] at this
  refine (this.congr' ?_).trans (le_of_eq ?_)
  · filter_upwards [ev] with p hp
    exact (offsetCum_pivot (by linarith) hp.2.1 (by linarith) t).symm
  · congr 1; field_simp

include hm ev hg hz hU in
/-- With the shape going to 1 no row stays above that of the Exponential with the same offset. Here both have the same limit, as a chance
above 0 is left. -/
lemma near_same (hz0 : z0 = 0) {row : OffsetRow} (h : row.Legal) (h1 : (x1 : WithTop ℝ) ≤ row.knownBy)
    (hlast : ∀ x, row.seen = .failedAt x → x ≤ m) (s1 : ∀ x, row.seen = .failedBy x → x1 < x)
    (s2 : ∀ a b, row.seen = .failedBetween a b → x1 < b) {e : ℝ} (he0 : 0 < e) : ∀ᶠ p in F,
      row.value (fun t => hazAt t p.1 p.2.1 p.2.2) (since (offsetCum p.1 p.2.1 p.2.2) row.l) ≤
        row.levelValue (hazAt m p.1 p.2.1 p.2.2) p.1 + e := by
  have he : ∀ t, Tendsto (fun p : ℝ × ℝ × ℝ => exp (hazAt m p.1 p.2.1 p.2.2) * max (t - p.1) 0) F
      (𝓝 (exp U0 * max (t - x1) 0)) := fun t => hU.rexp.mul ((tendsto_const_nhds.sub hg).max tendsto_const_nhds)
  have up : ∀ {s t : ℝ}, s < t → x1 < t → exp U0 * max (s - x1) 0 < exp U0 * max (t - x1) 0 := fun hs ht =>
    mul_lt_mul_of_pos_left (lt_max_of_lt_left (max_lt (by linarith) (by linarith))) (exp_pos _)
  have p1 : ∀ x, row.seen = .failedBy x → 0 < since (fun t => exp U0 * max (t - x1) 0) row.l x := fun x hx => by
    have hl := h.2
    rw [hx] at hl
    have hl := hl.1
    have := s1 x hx
    simp only [since]
    generalize row.l = l at hl ⊢
    induction l with
    | bot =>
      simp only [entryHaz, sub_zero]
      exact mul_pos (exp_pos _) (lt_max_of_lt_left (by linarith))
    | coe l => exact sub_pos.mpr (up (WithBot.coe_lt_coe.mp hl) this)
  have p2 : ∀ a b, row.seen = .failedBetween a b →
      since (fun t => exp U0 * max (t - x1) 0) row.l a < since (fun t => exp U0 * max (t - x1) 0) row.l b := fun a b hx => by
    have hl := h.2
    rw [hx] at hl
    exact sub_lt_sub_right (up hl.2.1 (s2 a b hx)) _
  have l1 := value_tendsto (F := F) (row := row) (g := fun p _ => hazAt m p.1 p.2.1 p.2.2) (g0 := fun _ => U0)
    (D := fun p => since (offsetCum p.1 p.2.1 p.2.2) row.l) (D0 := since (fun t => exp U0 * max (t - x1) 0) row.l) (fun _ _ => hU)
    (since_tendsto (near_cum hm ev hg hz hU hz0) row.l) p1 p2
  have l2 := value_tendsto (F := F) (row := row) (g := fun p _ => hazAt m p.1 p.2.1 p.2.2) (g0 := fun _ => U0)
    (D := fun p => since (fun t => exp (hazAt m p.1 p.2.1 p.2.2) * max (t - p.1) 0) row.l)
    (D0 := since (fun t => exp U0 * max (t - x1) 0) row.l) (fun _ _ => hU)
    (since_tendsto he row.l) p1 p2
  have l3 := l1.sub l2
  rw [sub_self] at l3
  filter_upwards [l3.eventually_lt_const he0, ev] with p hp hp'
  have k0 : row.value (fun t => hazAt t p.1 p.2.1 p.2.2) (since (offsetCum p.1 p.2.1 p.2.2) row.l) ≤
      row.value (fun _ => hazAt m p.1 p.2.1 p.2.2) (since (offsetCum p.1 p.2.1 p.2.2) row.l) := by
    unfold OffsetRow.value
    refine mul_le_mul_of_nonneg_left ?_ h.1.le
    split
    · next x hx =>
      have hgx : p.1 < x := by
        have := lt_of_lt_of_le (WithTop.coe_lt_coe.mpr hp'.1) h1
        rw [OffsetRow.knownBy, hx] at this; exact WithTop.coe_lt_coe.mp this
      have k1 := haz_pivot (by linarith : p.1 < m) hp'.2.1 (lt_of_lt_of_le one_pos hp'.2.2) hgx
      have k2 : (p.2.2 - 1) * log ((x - p.1) / (m - p.1)) ≤ 0 :=
        mul_nonpos_of_nonneg_of_nonpos (sub_nonneg.mpr hp'.2.2) (log_age_share hgx (hlast x hx))
      linarith
    all_goals exact le_rfl
  unfold OffsetRow.levelValue
  linarith

omit hg hU hz in
include hm ev in
/-- The hazard up to `x1` is no higher than that of the Exponential. -/
lemma near_edge : ∀ᶠ p in F, 0 < offsetCum p.1 p.2.1 p.2.2 x1 ∧
    offsetCum p.1 p.2.1 p.2.2 x1 ≤ exp (hazAt m p.1 p.2.1 p.2.2) * max (x1 - p.1) 0 := by
  filter_upwards [ev] with p hp
  have w1 : 0 < x1 - p.1 := by linarith
  have w2 : 0 < m - p.1 := by linarith
  have hb0 : 0 < p.2.2 := by linarith
  refine ⟨?_, ?_⟩
  · have := offsetCum_lt hp.2.1 hb0 hp.1 hp.1
    rwa [offsetCum_before hb0 le_rfl] at this
  rw [offsetCum_pivot (by linarith : p.1 < m) hp.2.1 hb0, max_eq_left w1.le, mul_assoc]
  refine mul_le_mul_of_nonneg_left ?_ (exp_pos _).le
  have k1 : ((x1 - p.1) / (m - p.1)) ^ p.2.2 ≤ (x1 - p.1) / (m - p.1) := by
    have := rpow_le_rpow_of_exponent_ge (div_pos w1 w2) ((div_le_one w2).mpr (by linarith)) hp.2.2
    rwa [rpow_one] at this
  calc (m - p.1) / p.2.2 * ((x1 - p.1) / (m - p.1)) ^ p.2.2 ≤ (m - p.1) / 1 * ((x1 - p.1) / (m - p.1)) := by
        gcongr; exact hp.2.2
    _ = x1 - p.1 := by field_simp

omit hm hU hz in
include hg in
lemma near_early {a : WithBot ℝ} (ha : a < x1) : ∀ᶠ p in F, a ≤ p.1 := by
  induction a with
  | bot => exact Eventually.of_forall fun p => bot_le
  | coe a => exact (hg.eventually_const_lt (WithBot.coe_lt_coe.mp ha)).mono fun p hp => WithBot.coe_le_coe.mpr hp.le

lemma entry_cum {a : WithBot ℝ} {gamma alpha beta : ℝ} (ha : a ≤ gamma) (hb : 0 < beta) : entryHaz (offsetCum gamma alpha beta) a = 0 := by
  induction a with
  | bot => rfl
  | coe a => exact offsetCum_before hb (WithBot.coe_le_coe.mp ha)

lemma entry_level {a : WithBot ℝ} {gamma : ℝ} (c : ℝ) (ha : a ≤ gamma) : entryHaz (fun t => c * max (t - gamma) 0) a = 0 := by
  induction a with
  | bot => rfl
  | coe a =>
    have := WithBot.coe_le_coe.mp ha
    simp only [entryHaz]; rw [max_eq_right (by linarith), mul_zero]

lemma chance_mono {n s t : ℝ} (hn : 0 < n) (hs : 0 < s) (hst : s ≤ t) :
    n * log (1 - exp (-s)) ≤ n * log (1 - exp (-t)) := by
  have : exp (-s) < 1 := by rw [exp_lt_one_iff]; linarith
  exact mul_le_mul_of_nonneg_left
    (log_le_log (by linarith) (sub_le_sub_left (exp_le_exp.mpr (neg_le_neg hst)) 1)) hn.le

include hm ev hg hz hU in
/-- With the shape going to 1 no row stays above that of the Exponential with the same offset. -/
lemma near_level (hz0 : z0 = 0) {row : OffsetRow} (h : row.Legal) (h1 : (x1 : WithTop ℝ) ≤ row.knownBy)
    (hlast : ∀ x, row.seen = .failedAt x → x ≤ m) {e : ℝ} (he0 : 0 < e) : ∀ᶠ p in F,
      row.value (fun t => hazAt t p.1 p.2.1 p.2.2) (since (offsetCum p.1 p.2.1 p.2.2) row.l) ≤
        row.levelValue (hazAt m p.1 p.2.1 p.2.2) p.1 + e := by
  have same := near_same hm ev hg hz hU hz0 h h1 hlast
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, h⟩ := h
  have hn : 0 < n := hn
  cases seen with
  | failedAt x => exact same (fun _ hx => nomatch hx) (fun _ _ hx => nomatch hx) he0
  | running x => exact same (fun _ hx => nomatch hx) (fun _ _ hx => nomatch hx) he0
  | failedBy x =>
    rcases (WithTop.coe_le_coe.mp h1 : x1 ≤ x).lt_or_eq with hx | rfl
    · exact same (fun y hy => by cases hy; exact hx) (fun _ _ hx => nomatch hx) he0
    · filter_upwards [near_early hg h.1, near_edge hm ev, ev] with p k1 k2 hp
      simp only [OffsetRow.levelValue, OffsetRow.value, since]
      rw [entry_cum k1 (by linarith), entry_level _ k1, sub_zero, sub_zero]
      linarith [chance_mono hn k2.1 k2.2]
  | failedBetween a b =>
    rcases (WithTop.coe_le_coe.mp h1 : x1 ≤ b).lt_or_eq with hx | rfl
    · exact same (fun _ hx => nomatch hx) (fun _ y hy => by cases hy; exact hx) he0
    · filter_upwards [near_early hg (WithBot.coe_lt_coe.mpr h.2.1), near_edge hm ev, ev] with p k1 k2 hp
      have k4 := WithBot.coe_le_coe.mp k1
      simp only [OffsetRow.levelValue, OffsetRow.value, since]
      rw [entry_cum (h.1.trans k1) (by linarith), entry_level _ (h.1.trans k1), offsetCum_before (by linarith) k4,
        max_eq_right (by linarith : a - p.1 ≤ 0)]
      simp only [mul_zero, sub_zero, neg_zero, exp_zero]
      linarith [chance_mono hn k2.1 k2.2]

end Near

/-! ## The offset runs off to minus infinity, with a hazard that is level in the end -/

section Level

variable {F : Filter (ℝ × ℝ × ℝ)} {m U0 : ℝ} (ev : ∀ᶠ p in F, 0 < p.2.1 ∧ 0 < p.2.2) (hg : Tendsto (fun p => p.1) F atBot)
  (hy : Tendsto (fun p => p.2.2 / (m - p.1)) F (𝓝 0)) (hU : Tendsto (fun p => hazAt m p.1 p.2.1 p.2.2) F (𝓝 U0))

include ev hg in
lemma level_rate : ∀ᶠ p in F, 0 < p.2.2 / (m - p.1) := by
  filter_upwards [ev, hg.eventually_lt_atBot m] with p hp h1
  exact div_pos hp.2 (by linarith)

include ev hg hy hU in
/-- The hazard summed up between two ages tends to that of an Exponential. -/
lemma level_cum (s t : ℝ) :
    Tendsto (fun p => offsetCum p.1 p.2.1 p.2.2 t - offsetCum p.1 p.2.1 p.2.2 s) F (𝓝 (exp U0 * (t - s))) := by
  have part : ∀ t, Tendsto (fun p => (p.2.2 / (m - p.1))⁻¹ * (exp (p.2.2 * log ((t - p.1) / (m - p.1))) - 1)) F (𝓝 (t - m)) := fun t => by
    have k0 := far_log (m := m) hg t
    have k1 := far_power hg hy t
    rw [zero_mul] at k1
    have k2 : Tendsto (fun p => |p.2.2 / (m - p.1)| * |(m - p.1) * log ((t - p.1) / (m - p.1))| ^ 2) F (𝓝 0) := by
      have := hy.abs.mul (k0.abs.pow 2)
      rwa [abs_zero, zero_mul] at this
    have k3 : Tendsto (fun p => (p.2.2 / (m - p.1))⁻¹ * (exp (p.2.2 * log ((t - p.1) / (m - p.1))) - 1) -
        (m - p.1) * log ((t - p.1) / (m - p.1))) F (𝓝 0) := by
      refine squeeze_zero_norm' ?_ k2
      have small := k1.abs.eventually_lt_const (u := 1) (by simp)
      filter_upwards [level_rate (m := m) ev hg, small, hg.eventually_lt_atBot m, ev] with p hp hs h1 h2
      have hw : 0 < m - p.1 := by linarith
      set q := p.2.2 / (m - p.1) with hq
      set c := (m - p.1) * log ((t - p.1) / (m - p.1)) with hc
      have e : p.2.2 * log ((t - p.1) / (m - p.1)) = q * c := by rw [hq, hc]; field_simp
      rw [e] at hs ⊢
      have k := abs_exp_sub_one_sub_id_le hs.le
      have e2 : q⁻¹ * (exp (q * c) - 1) - c = q⁻¹ * (exp (q * c) - 1 - q * c) := by field_simp
      rw [Real.norm_eq_abs, e2, abs_mul, abs_of_pos (inv_pos.mpr hp), abs_of_pos hp, sq_abs]
      calc q⁻¹ * |exp (q * c) - 1 - q * c| ≤ q⁻¹ * (q * c) ^ 2 := mul_le_mul_of_nonneg_left k (inv_pos.mpr hp).le
        _ = q * c ^ 2 := by field_simp
    have := k3.add k0
    simpa using this
  have := hU.rexp.mul ((part t).sub (part s))
  refine (this.congr' ?_).trans (le_of_eq (by congr 1; ring))
  filter_upwards [far_cum ev hg t, far_cum ev hg s] with p h1 h2
  rw [h1, h2]; ring

include ev hg hy hU in
/-- That from the offset has no limit. -/
lemma level_cum_all (t : ℝ) : Tendsto (fun p => offsetCum p.1 p.2.1 p.2.2 t) F atTop := by
  have k1 := far_power hg hy t
  rw [zero_mul] at k1
  have k2 : Tendsto (fun p => (p.2.2 / (m - p.1))⁻¹) F atTop :=
    tendsto_inv_nhdsGT_zero.comp (tendsto_nhdsWithin_iff.mpr ⟨hy, level_rate (m := m) ev hg⟩)
  have k3 := (hU.rexp.mul k1.rexp).pos_mul_atTop (by positivity) k2
  refine k3.congr' ((far_cum (m := m) ev hg t).mono fun p hp => ?_)
  simp only [hp]; ring

include ev hg hy hU in
/-- Row by row: no higher than an Exponential's in the end, or without a lower limit. -/
lemma level_row {row : OffsetRow} (h : row.Legal) :
    (∀ e > 0, ∀ᶠ p in F, row.value (fun t => hazAt t p.1 p.2.1 p.2.2) (since (offsetCum p.1 p.2.1 p.2.2) row.l) ≤
        row.levelValue (hazAt m p.1 p.2.1 p.2.2) p.1 + e) ∨
      Tendsto (fun p => row.value (fun t => hazAt t p.1 p.2.1 p.2.2) (since (offsetCum p.1 p.2.1 p.2.2) row.l)) F atBot := by
  have hh : ∀ t, Tendsto (fun p => hazAt t p.1 p.2.1 p.2.2) F (𝓝 U0) := fun t => by
    have := far_haz ev hg hy hU t
    rwa [zero_mul, add_zero] at this
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, h⟩ := h
  have hn : 0 < n := hn
  induction l with
  | coe l =>
    -- it came later than the offset: both have the same limit
    left
    intro e he0
    have p1 : ∀ x, seen = .failedBy x → 0 < exp U0 * (x - l) := fun x hx => by
      rw [hx] at h
      exact mul_pos (exp_pos _) (sub_pos.mpr (WithBot.coe_lt_coe.mp h.1))
    have p2 : ∀ a b, seen = .failedBetween a b → exp U0 * (a - l) < exp U0 * (b - l) := fun a b hx => by
      rw [hx] at h
      exact mul_lt_mul_of_pos_left (by linarith [h.2.1]) (exp_pos _)
    have l1 := value_tendsto (F := F) (row := ⟨seen, l, r, n⟩) (g := fun p t => hazAt t p.1 p.2.1 p.2.2) (g0 := fun _ => U0)
      (D := fun p => since (offsetCum p.1 p.2.1 p.2.2) l) (D0 := fun t => exp U0 * (t - l)) (fun t _ => hh t)
      (fun t => level_cum ev hg hy hU l t) p1 p2
    have l2 := value_tendsto (F := F) (row := ⟨seen, l, r, n⟩) (g := fun p _ => hazAt m p.1 p.2.1 p.2.2) (g0 := fun _ => U0)
      (D := fun p => since (fun t => exp (hazAt m p.1 p.2.1 p.2.2) * max (t - p.1) 0) l) (D0 := fun t => exp U0 * (t - l))
      (fun _ _ => hU) (fun t => by
        refine (hU.rexp.mul_const (t - l)).congr' ?_
        filter_upwards [hg.eventually_lt_atBot l, hg.eventually_lt_atBot t] with p h1 h2
        simp only [since, entryHaz]
        rw [max_eq_left (by linarith), max_eq_left (by linarith)]; ring) p1 p2
    have l3 := l1.sub l2
    rw [sub_self] at l3
    filter_upwards [l3.eventually_lt_const he0] with p hp
    unfold OffsetRow.levelValue
    linarith
  | bot =>
    have all := level_cum_all ev hg hy hU
    have ev0 : ∀ᶠ p in F, 0 < p.2.1 := ev.mono fun p hp => hp.1
    simp only [OffsetRow.levelValue, OffsetRow.value, since, entryHaz, sub_zero]
    cases seen with
    | failedAt x =>
      right
      refine Tendsto.const_mul_atBot hn ?_
      simp only [sub_eq_add_neg]
      exact (hh x).add_atBot (tendsto_neg_atTop_atBot.comp (all x))
    | running x =>
      right
      exact Tendsto.const_mul_atBot hn (tendsto_neg_atTop_atBot.comp (all x))
    | failedBy x =>
      left
      intro e he0
      have hE : Tendsto (fun p : ℝ × ℝ × ℝ => exp (hazAt m p.1 p.2.1 p.2.2) * max (x - p.1) 0) F atTop := by
        refine hU.rexp.pos_mul_atTop (exp_pos _) (tendsto_atTop_mono (fun p => le_max_left _ _) (far_time hg x))
      have k1 : Tendsto (fun p : ℝ × ℝ × ℝ => n * log (1 - exp (-(exp (hazAt m p.1 p.2.1 p.2.2) * max (x - p.1) 0)))) F (𝓝 0) := by
        have := (tendsto_const_nhds (x := (1:ℝ))).sub (tendsto_exp_neg_atTop_nhds_zero.comp hE)
        have := (this.log (by norm_num)).const_mul n
        simpa using this
      filter_upwards [k1.eventually_const_lt (show -e < 0 by linarith), ev0] with p hp h0
      have k2 : n * log (1 - exp (-offsetCum p.1 p.2.1 p.2.2 x)) ≤ 0 := by
        have k3 : exp (-offsetCum p.1 p.2.1 p.2.2 x) ≤ 1 := by rw [exp_le_one_iff]; linarith [offsetCum_nonneg (gamma := p.1) (beta := p.2.2) h0 x]
        exact mul_nonpos_of_nonneg_of_nonpos hn.le (log_nonpos (by linarith) (by linarith [exp_pos (-offsetCum p.1 p.2.1 p.2.2 x)]))
      linarith
    | failedBetween a b =>
      right
      refine Tendsto.const_mul_atBot hn ?_
      refine tendsto_atBot_mono' F ?_ (tendsto_neg_atTop_atBot.comp (all a))
      filter_upwards [ev, hg.eventually_lt_atBot b] with p hp h1
      have k1 : exp (-offsetCum p.1 p.2.1 p.2.2 b) < exp (-offsetCum p.1 p.2.1 p.2.2 a) := exp_lt_exp.mpr (by linarith [offsetCum_lt hp.1 hp.2 h.2.1 h1])
      refine (log_le_log (sub_pos.mpr k1) (sub_le_self _ (exp_pos _).le)).trans ?_
      rw [log_exp]; rfl

end Level

/-! ## The theorem -/

section Main

variable {rows : List OffsetRow} {x1 : ℝ} (H : OffsetData rows x1)

include H in
lemma offset_sum {gamma alpha beta : ℝ} (hg : gamma < x1) (ha : 0 < alpha) (hb : 0 < beta) : offsetLogLik rows gamma alpha beta =
    (rows.map fun row => row.value (fun t => hazAt t gamma alpha beta) (since (offsetCum gamma alpha beta) row.l)).sum := by
  unfold offsetLogLik lawLogLik
  congr 1
  exact List.map_congr_left fun row hrow => offset_value (H.legal row hrow) (H.noEnd row hrow) (H.after hg row hrow) ha hb

/-- An age beyond `x1` to which some unit was watched, and no failure later. -/
lemma latest_age (hx : ∃ row ∈ rows, row.seen = .failedAt x1) (hw : ∃ row ∈ rows, ∃ t, x1 < t ∧ row.WatchedTo t)
    (hl : ∀ row ∈ rows, row.Legal) :
    ∃ m, x1 < m ∧ (∃ row ∈ rows, row.WatchedTo m) ∧ ∀ row ∈ rows, ∀ x, row.seen = .failedAt x → x ≤ m := by
  have top : ∀ l : List OffsetRow, (∃ row ∈ l, ∃ x, row.seen = .failedAt x) →
      ∃ m, (∃ row ∈ l, row.seen = .failedAt m) ∧ ∀ row ∈ l, ∀ x, row.seen = .failedAt x → x ≤ m := by
    intro l
    induction l with
    | nil => rintro ⟨_, h, _⟩; exact absurd h List.not_mem_nil
    | cons r l ih =>
      intro _
      by_cases h : ∃ row ∈ l, ∃ x, row.seen = .failedAt x
      · obtain ⟨m, ⟨row, hrow, e⟩, hm⟩ := ih h
        by_cases h' : ∃ y, r.seen = .failedAt y ∧ m < y
        · obtain ⟨y, hy, hmy⟩ := h'
          refine ⟨y, ⟨r, List.mem_cons_self, hy⟩, fun row' hrow' x hx => ?_⟩
          rcases List.mem_cons.mp hrow' with rfl | h2
          · rw [hy] at hx; cases hx; exact le_rfl
          · exact (hm row' h2 x hx).trans hmy.le
        · refine ⟨m, ⟨row, List.mem_cons_of_mem _ hrow, e⟩, fun row' hrow' x hx => ?_⟩
          rcases List.mem_cons.mp hrow' with rfl | h2
          · exact not_lt.mp fun hc => h' ⟨x, hx, hc⟩
          · exact hm row' h2 x hx
      · rename_i h0
        obtain ⟨row, hrow, y, hy⟩ := h0
        have er : row = r := by
          rcases List.mem_cons.mp hrow with e | h2
          · exact e
          · exact absurd ⟨row, h2, y, hy⟩ h
        subst er
        refine ⟨y, ⟨row, List.mem_cons_self, hy⟩, fun row' hrow' x hx => ?_⟩
        rcases List.mem_cons.mp hrow' with rfl | h2
        · rw [hy] at hx; cases hx; exact le_rfl
        · exact absurd ⟨row', h2, x, hx⟩ h
  obtain ⟨r1, hr1, e1⟩ := hx
  obtain ⟨m, ⟨r2, hr2, e2⟩, hm⟩ := top rows ⟨r1, hr1, x1, e1⟩
  rcases (hm r1 hr1 x1 e1).lt_or_eq with h | rfl
  · refine ⟨m, h, ⟨r2, hr2, ?_, Or.inl e2⟩, hm⟩
    have := (hl r2 hr2).2
    rw [e2] at this; exact this.1
  · obtain ⟨r3, hr3, t, ht, hw⟩ := hw
    exact ⟨t, ht, ⟨r3, hr3, hw⟩, fun row hrow x hx => (hm row hrow x hx).trans ht.le⟩

include H in
/-- What bounds the log-likelihood: `u` is the log hazard at the age `m`, and `z` how much the shape is above 1, over the time from the
offset to `m`. -/
lemma offset_bound {m : ℝ} (hm : x1 < m) (hx : ∃ row ∈ rows, row.seen = .failedAt x1) (hw : ∃ row ∈ rows, row.WatchedTo m)
    (hlast : ∀ row ∈ rows, ∀ x, row.seen = .failedAt x → x ≤ m) :
    ∃ R D A k : ℝ, 0 < R ∧ 0 < D ∧ 0 < A ∧ 0 < k ∧ ∀ gamma alpha beta, gamma < x1 → 0 < alpha → 1 ≤ beta →
      offsetLogLik rows gamma alpha beta ≤ R * hazAt m gamma alpha beta - D * ((beta - 1) / (m - gamma)) -
        A * exp (hazAt m gamma alpha beta) / (2 + k * ((beta - 1) / (m - gamma))) := by
  obtain ⟨r1, hr1, e1⟩ := hx
  obtain ⟨r2, hr2, e2⟩ := hw
  have n1 := (H.legal r1 hr1).1
  have n2 := (H.legal r2 hr2).1
  obtain ⟨k, hk, hk1, hk2⟩ : ∃ k, 0 < k ∧ k ≤ m - x1 ∧ ∀ p : ℝ, r2.l = p → k ≤ m - p := by
    have hl := e2.1
    generalize r2.l = l at hl
    induction l with
    | bot => exact ⟨m - x1, by linarith, le_rfl, fun p hp => absurd hp (WithBot.bot_ne_coe)⟩
    | coe l =>
      have := WithBot.coe_lt_coe.mp hl
      refine ⟨min (m - x1) (m - l), lt_min (by linarith) (by linarith), min_le_left _ _, fun p hp => ?_⟩
      cases WithBot.coe_injective hp; exact min_le_right _ _
  have hf : ∀ row ∈ rows, 0 ≤ row.failed := fun row hrow => by
    unfold OffsetRow.failed; split
    · exact (H.legal row hrow).1.le
    · exact le_rfl
  have hR : 0 < (rows.map OffsetRow.failed).sum := by
    have := List.single_le_sum (l := rows.map OffsetRow.failed) (by simpa using hf) r1.failed (List.mem_map_of_mem hr1)
    have : r1.failed = r1.n := by unfold OffsetRow.failed; rw [e1]
    linarith
  refine ⟨_, r1.n * (m - x1) / 2, r2.n * k / 2, k, hR, by have := sub_pos.mpr hm; positivity, by positivity, hk,
    fun gamma alpha beta hg ha hb => ?_⟩
  have hb0 : 0 < beta := by linarith
  have hgm : gamma < m := by linarith
  have hw : 0 < m - gamma := by linarith
  have hv : 0 < x1 - gamma := by linarith
  set u := hazAt m gamma alpha beta with hu
  set z := (beta - 1) / (m - gamma) with hz
  have hz0 : 0 ≤ z := div_nonneg (by linarith) hw.le
  have every : ∀ row ∈ rows, row.value (fun t => hazAt t gamma alpha beta) (since (offsetCum gamma alpha beta) row.l) ≤ row.failed * u :=
    fun row hrow => value_le (H.legal row hrow) (H.after hg row hrow) hgm ha hb (hlast row hrow)
  have s1 := sum_le_less every hr1 (value_failed (H.legal r1 hr1) (H.after hg r1 hr1) hgm ha hb0 e1)
  have s2 := sum_le_less every hr2 (value_watched (H.legal r2 hr2) (H.after hg r2 hr2) ha hb (hlast r2 hr2) e2)
  rw [← offset_sum H hg ha hb0, List.sum_map_mul_right] at s1 s2
  -- the first failures
  have h1 : z * (m - x1) ≤ (beta - 1) * log ((m - gamma) / (x1 - gamma)) := by
    have h2 := one_sub_inv_le_log_of_pos (div_pos hw hv)
    rw [inv_div] at h2
    calc z * (m - x1) = (beta - 1) * (1 - (x1 - gamma) / (m - gamma)) := by rw [hz]; field_simp; ring
      _ ≤ _ := mul_le_mul_of_nonneg_left h2 (by linarith)
  -- the unit that was watched
  have h2 : exp u * (k / (2 + k * z)) ≤ since (offsetCum gamma alpha beta) r2.l m := by
    refine le_trans (mul_le_mul_of_nonneg_left ?_ (exp_pos _).le) (since_ge hgm ha hb hk (by linarith) hk2)
    have h3 : beta * k / (m - gamma) = k * z + k / (m - gamma) := by rw [hz]; field_simp; ring
    have h4 : k / (m - gamma) ≤ 1 := (div_le_one hw).mpr (by linarith)
    have h5 : 0 < k / (m - gamma) := by positivity
    rw [h3]
    have := mul_nonneg hk.le hz0
    exact div_le_div_of_nonneg_left hk.le (by positivity) (by linarith)
  have h3 := mul_le_mul_of_nonneg_left h1 n1.le
  have h4 := mul_le_mul_of_nonneg_left h2 n2.le
  have e3 : r2.n * k / 2 * exp u / (2 + k * z) = r2.n * (exp u * (k / (2 + k * z))) / 2 := by ring
  have e4 : r1.n * (m - x1) / 2 * z = r1.n * (z * (m - x1)) / 2 := by ring
  rw [e3, e4]
  linarith

section Escape

variable {F : Filter (ℝ × ℝ × ℝ)} [NeBot F] {m c d0 u0 z0 : ℝ} (hc : c < d0) (hm : x1 < m)
  (ev : ∀ᶠ p in F, p.1 < x1 ∧ 0 < p.2.1 ∧ 1 ≤ p.2.2) (above : ∀ᶠ p in F, d0 ≤ offsetLogLik rows p.1 p.2.1 p.2.2)
  (hexp : ∀ gamma rate, gamma < x1 → 0 < rate → lawLogLik rows (offsetExponential gamma rate) ≤ c)
  (hlast : ∀ row ∈ rows, ∀ x, row.seen = .failedAt x → x ≤ m)

include H hc ev above hexp in
/-- Points above `c` do not go where no row stays above that of an Exponential. -/
lemma no_compare (h : ∀ row ∈ rows, ∀ e > 0, ∀ᶠ p in F,
    row.value (fun t => hazAt t p.1 p.2.1 p.2.2) (since (offsetCum p.1 p.2.1 p.2.2) row.l) ≤
      row.levelValue (hazAt m p.1 p.2.1 p.2.2) p.1 + e) : False := by
  obtain ⟨p, h1, hp, h2⟩ := ((sum_compare h ((d0 - c) / 2) (by linarith)).and (ev.and above)).exists
  have h3 := level_sum H (u := hazAt m p.1 p.2.1 p.2.2) hp.1
  have h4 := hexp p.1 (exp (hazAt m p.1 p.2.1 p.2.2)) hp.1 (exp_pos _)
  rw [offset_sum H hp.1 hp.2.1 (by linarith)] at h2
  linarith

include H hm ev above hlast in
/-- Nor where one row falls without a limit, while the log hazard at `m` is bounded. -/
lemma no_fall (hu : Tendsto (fun p => hazAt m p.1 p.2.1 p.2.2) F (𝓝 u0)) {row : OffsetRow} (hrow : row ∈ rows)
    (h : Tendsto (fun p => row.value (fun t => hazAt t p.1 p.2.1 p.2.2) (since (offsetCum p.1 p.2.1 p.2.2) row.l)) F atBot) : False := by
  have each : ∀ row ∈ rows, ∃ B, ∀ᶠ p in F,
      row.value (fun t => hazAt t p.1 p.2.1 p.2.2) (since (offsetCum p.1 p.2.1 p.2.2) row.l) ≤ B := fun row hrow => by
    refine ⟨row.failed * u0 + 1, ?_⟩
    filter_upwards [ev, (hu.const_mul row.failed).eventually_lt_const (lt_add_one _)] with p hp hr
    exact (value_le (H.legal row hrow) (H.after hp.1 row hrow) (by linarith : p.1 < m) hp.2.1 hp.2.2 (hlast row hrow)).trans hr.le
  obtain ⟨p, h1, hp, h2⟩ := (((sum_falls each hrow h).eventually_lt_atBot d0).and (ev.and above)).exists
  rw [offset_sum H hp.1 hp.2.1 (by linarith)] at h2
  exact absurd h1 (not_lt.mpr h2)

variable (hu : Tendsto (fun p => hazAt m p.1 p.2.1 p.2.2) F (𝓝 u0)) (hz : Tendsto (fun p => (p.2.2 - 1) / (m - p.1)) F (𝓝 z0))
  (hz0 : 0 ≤ z0)

include H hc hm ev above hexp hlast hu hz hz0 in
/-- Points above `c` do not come to the first failure. -/
lemma not_near (hx : ∃ row ∈ rows, row.seen = .failedAt x1) (hg : Tendsto (fun p => p.1) F (𝓝 x1)) : False := by
  rcases hz0.eq_or_lt with h0 | h0
  · exact no_compare H hc ev above hexp fun row hrow e he =>
      near_level hm ev hg hz hu h0.symm (H.legal row hrow) (H.first row hrow) (hlast row hrow) he
  · obtain ⟨r1, hr1, e1⟩ := hx
    refine no_fall H hm ev above hlast hu hr1 ?_
    have h2 : Tendsto (fun p : ℝ × ℝ × ℝ => r1.failed * hazAt m p.1 p.2.1 p.2.2 -
        r1.n * ((p.2.2 - 1) * log ((m - p.1) / (x1 - p.1)))) F atBot := by
      simp only [sub_eq_add_neg _ (r1.n * _)]
      exact (hu.const_mul _).add_atBot (tendsto_neg_atTop_atBot.comp
        ((near_steep hm ev hg hz h0).const_mul_atTop (H.legal r1 hr1).1))
    refine tendsto_atBot_mono' _ ?_ h2
    filter_upwards [ev] with p hp
    exact value_failed (H.legal r1 hr1) (H.after hp.1 r1 hr1) (by linarith) hp.2.1 (by linarith) e1

include H hc hm ev above hexp hlast hu hz hz0 in
/-- Nor do they run off to minus infinity. -/
lemma not_far (hgum : ∀ mu sigma, 0 < sigma → lawLogLik rows (gumbel mu sigma) ≤ c) (hg : Tendsto (fun p => p.1) F atBot) :
    False := by
  have ev' : ∀ᶠ p in F, 0 < p.2.1 ∧ 0 < p.2.2 := ev.mono fun p hp => ⟨hp.2.1, by linarith⟩
  have hy : Tendsto (fun p : ℝ × ℝ × ℝ => p.2.2 / (m - p.1)) F (𝓝 z0) := by
    have := hz.add (tendsto_inv_atTop_zero.comp (far_time hg m))
    rw [add_zero] at this
    refine this.congr fun p => ?_
    simp only [Function.comp]
    rw [← one_div, ← add_div]; ring_nf
  rcases hz0.eq_or_lt with h0 | h0
  · rw [← h0] at hy
    refine no_compare H hc ev above hexp (m := m) fun row hrow => ?_
    rcases level_row ev' hg hy hu (H.legal row hrow) with h1 | h1
    · exact h1
    · exact (no_fall H hm ev above hlast hu hrow h1).elim
  · obtain ⟨p, h1, h2⟩ := (((gumbel_limit ev' hg hy hu h0 H).eventually_lt_const
      (lt_of_le_of_lt (hgum _ _ (by positivity)) hc)).and above).exists
    linarith

include H hc hm ev above hexp hlast hu hz hz0 in
/-- So if they are bounded in the log hazard at `m` and in how much the shape is above 1, they have a limit, which is one of them. -/
lemma limit_there {U : Ultrafilter (ℝ × ℝ × ℝ)} (hF : F = U) (hx : ∃ row ∈ rows, row.seen = .failedAt x1)
    (hgum : ∀ mu sigma, 0 < sigma → lawLogLik rows (gumbel mu sigma) ≤ c) :
    ∃ p : ℝ × ℝ × ℝ, ((p.1 < x1 ∧ 0 < p.2.1 ∧ 1 ≤ p.2.2) ∧ d0 ≤ offsetLogLik rows p.1 p.2.1 p.2.2) ∧ F ≤ 𝓝 p := by
  by_cases hlow : ∃ b, ∀ᶠ p in (U : Filter (ℝ × ℝ × ℝ)), b ≤ p.1
  · obtain ⟨b, hb⟩ := hlow
    obtain ⟨g1, hg1, hg⟩ := ultra_limit U (f := fun p => p.1) (a := b) (b := x1)
      (hb.and ((hF ▸ ev).mono fun p hp => hp.1.le))
    rw [← hF] at hg
    rcases hg1.2.lt_or_eq with hlt | rfl
    · have hW : Tendsto (fun p : ℝ × ℝ × ℝ => m - p.1) F (𝓝 (m - g1)) := tendsto_const_nhds.sub hg
      have hw1 : 0 < m - g1 := by linarith
      have hy : Tendsto (fun p : ℝ × ℝ × ℝ => p.2.2 / (m - p.1)) F (𝓝 (z0 + 1 / (m - g1))) := by
        refine (hz.add (tendsto_const_nhds.div hW hw1.ne')).congr fun p => ?_
        simp only [Pi.div_apply]
        rw [← add_div]; ring_nf
      have hb1 : 1 ≤ (z0 + 1 / (m - g1)) * (m - g1) := by
        rw [add_mul, one_div_mul_cancel hw1.ne']; have := mul_nonneg hz0 hw1.le; linarith
      have ev' : ∀ᶠ p in F, 0 < p.2.1 ∧ 0 < p.2.2 := ev.mono fun p hp => ⟨hp.2.1, by linarith⟩
      obtain ⟨a1, ha1, hU1⟩ := inside ev' hg (by linarith : g1 < m) hy (by positivity) hu
      refine ⟨_, ⟨⟨hlt, ha1, hb1⟩, ?_⟩, hU1⟩
      have hcont := (offset_continuous H (p := (g1, a1, (z0 + 1 / (m - g1)) * (m - g1)))
        ⟨hlt, ha1, lt_of_lt_of_le one_pos hb1⟩).mono_left hU1
      exact ge_of_tendsto hcont above
    · exact (not_near H hc hm ev above hexp hlast hu hz hz0 hx hg).elim
  · have hg := ultra_atBot U (f := fun p => p.1) hlow
    rw [← hF] at hg
    exact (not_far H hc hm ev above hexp hlast hu hz hz0 hgum hg).elim

end Escape

include H in
/-- The Weibulls with a shape of 1 or more that are above a number, itself above both limits, are a closed and bounded set. -/
lemma high_compact (hx : ∃ row ∈ rows, row.seen = .failedAt x1) (hw : ∃ row ∈ rows, ∃ t, x1 < t ∧ row.WatchedTo t) {c d0 : ℝ}
    (hexp : ∀ gamma rate, gamma < x1 → 0 < rate → lawLogLik rows (offsetExponential gamma rate) ≤ c)
    (hgum : ∀ mu sigma, 0 < sigma → lawLogLik rows (gumbel mu sigma) ≤ c) (hc : c < d0) :
    IsCompact {p : ℝ × ℝ × ℝ | (p.1 < x1 ∧ 0 < p.2.1 ∧ 1 ≤ p.2.2) ∧ d0 ≤ offsetLogLik rows p.1 p.2.1 p.2.2} := by
  obtain ⟨m, hm, hwm, hlast⟩ := latest_age hx hw H.legal
  obtain ⟨R, D, A, k, hR, hD, hA, hk, bound⟩ := offset_bound H hm hx hwm hlast
  obtain ⟨B, hB⟩ := bound_coercive hR hD hA hk d0
  rw [isCompact_iff_ultrafilter_le_nhds]
  intro U hU
  have inK := le_principal_iff.mp hU
  have ev : ∀ᶠ p in (U : Filter (ℝ × ℝ × ℝ)), p.1 < x1 ∧ 0 < p.2.1 ∧ 1 ≤ p.2.2 := Filter.mem_of_superset inK fun p hp => hp.1
  have above : ∀ᶠ p in (U : Filter (ℝ × ℝ × ℝ)), d0 ≤ offsetLogLik rows p.1 p.2.1 p.2.2 := Filter.mem_of_superset inK fun p hp => hp.2
  have range : ∀ᶠ p in (U : Filter (ℝ × ℝ × ℝ)), hazAt m p.1 p.2.1 p.2.2 ∈ Icc (-B) B ∧ (p.2.2 - 1) / (m - p.1) ∈ Icc 0 B := by
    filter_upwards [ev, above] with p hp h2
    exact hB _ _ (div_nonneg (by linarith) (by linarith)) (h2.trans (bound _ _ _ hp.1 hp.2.1 hp.2.2))
  obtain ⟨u0, -, hu⟩ := ultra_limit U (range.mono fun p hp => hp.1)
  obtain ⟨z0, hz0, hz⟩ := ultra_limit U (range.mono fun p hp => hp.2)
  exact limit_there H hc hm ev above hexp hlast hu hz hz0.1 rfl hx hgum

include H in
/-- **The best one exists where one is above both limits.** Let `c` be at least the log-likelihood of every Exponential with an
offset below `x1` and of every Gumbel, and let some Weibull with an offset below `x1` and a shape of 1 or more be above `c`. Then
there is a best of these Weibulls. Its shape is above 1, and it is a peak. -/
theorem offset_best_exists (hx : ∃ row ∈ rows, row.seen = .failedAt x1) (hw : ∃ row ∈ rows, ∃ t, x1 < t ∧ row.WatchedTo t) {c : ℝ}
    (hexp : ∀ gamma rate, gamma < x1 → 0 < rate → lawLogLik rows (offsetExponential gamma rate) ≤ c)
    (hgum : ∀ mu sigma, 0 < sigma → lawLogLik rows (gumbel mu sigma) ≤ c)
    {g0 a0 b0 : ℝ} (hg0 : g0 < x1) (ha0 : 0 < a0) (hb0 : 1 ≤ b0) (hc : c < offsetLogLik rows g0 a0 b0) :
    ∃ gamma alpha beta, gamma < x1 ∧ 1 < beta ∧ IsOffsetPeak rows gamma alpha beta ∧
      ∀ g a b, g < x1 → 0 < a → 1 ≤ b → offsetLogLik rows g a b ≤ offsetLogLik rows gamma alpha beta := by
  have comp := high_compact H hx hw hexp hgum hc
  obtain ⟨⟨g1, a1, b1⟩, ⟨⟨hg1, ha1, hb1⟩, hp⟩, best⟩ := comp.exists_isMaxOn (f := fun p => offsetLogLik rows p.1 p.2.1 p.2.2)
    ⟨(g0, a0, b0), ⟨hg0, ha0, hb0⟩, le_rfl⟩
    fun p hp => (offset_continuous H ⟨hp.1.1, hp.1.2.1, lt_of_lt_of_le one_pos hp.1.2.2⟩).continuousWithinAt
  simp only at hg1 ha1 hb1 hp
  have all : ∀ g a b, g < x1 → 0 < a → 1 ≤ b → offsetLogLik rows g a b ≤ offsetLogLik rows g1 a1 b1 := fun g a b h1 h2 h3 => by
    by_cases h : offsetLogLik rows g0 a0 b0 ≤ offsetLogLik rows g a b
    · exact best (a := (g, a, b)) ⟨⟨h1, h2, h3⟩, h⟩
    · exact (not_le.mp h).le.trans hp
  have hb2 : 1 < b1 := by
    refine lt_of_le_of_ne hb1 fun h => ?_
    subst h
    have h1 := hexp g1 (1 / a1) hg1 (by positivity)
    have h2 : lawLogLik rows (offsetExponential g1 (1 / a1)) = offsetLogLik rows g1 a1 1 := by
      unfold offsetLogLik lawLogLik
      congr 1
      refine List.map_congr_left fun row hrow => ?_
      rw [exponential_is_weibull (H.legal row hrow) (H.noEnd row hrow) (H.after hg1 row hrow) (by positivity), one_div_one_div]
    linarith
  refine ⟨g1, a1, b1, hg1, hb2, ⟨ha1, by linarith, ?_⟩, all⟩
  have o1 : ∀ᶠ q : ℝ × ℝ × ℝ in 𝓝 (g1, a1, b1), q.1 < x1 := continuousAt_fst.eventually (gt_mem_nhds hg1)
  have o2 : ∀ᶠ q : ℝ × ℝ × ℝ in 𝓝 (g1, a1, b1), 0 < q.2.1 :=
    (continuous_fst.comp continuous_snd).continuousAt.eventually (lt_mem_nhds ha1)
  have o3 : ∀ᶠ q : ℝ × ℝ × ℝ in 𝓝 (g1, a1, b1), 1 < q.2.2 :=
    (continuous_snd.comp continuous_snd).continuousAt.eventually (lt_mem_nhds hb2)
  filter_upwards [o1, o2, o3] with q h1 h2 h3 using all _ _ _ h1 h2 h3.le

end Main

/-- **The guarantee (Theorem 11a).** The data are failures at known ages, units still running, units found failed by an age and units that
failed between two. Each was watched from the start or from an age of its own (`l`), and no window has an end (`hr`). The first
unit known to have failed did so at the known age `x1` (`h1`, `hx`), and some unit was seen alive at a later age, after it entered (`hw`): it
failed later, was still running later, or its range starts later.

Let `c` be a number that is at least the log-likelihood of

* every peak with an offset below `x1` and a shape above 1,
* every Exponential with an offset below `x1`, and
* every Gumbel.

Then no Weibull with an offset below `x1` and a shape of 1 or more has a higher log-likelihood than `c`. -/
theorem offset_guarantee {rows : List OffsetRow} {x1 : ℝ} (h : ∀ row ∈ rows, row.Legal) (hr : ∀ row ∈ rows, row.r = ⊤)
    (h1 : ∀ row ∈ rows, (x1 : WithTop ℝ) ≤ row.knownBy) (hx : ∃ row ∈ rows, row.seen = .failedAt x1)
    (hw : ∃ row ∈ rows, ∃ t, x1 < t ∧ row.WatchedTo t) {c : ℝ}
    (hpeak : ∀ gamma alpha beta, gamma < x1 → 1 < beta → IsOffsetPeak rows gamma alpha beta → offsetLogLik rows gamma alpha beta ≤ c)
    (hexp : ∀ gamma rate, gamma < x1 → 0 < rate → lawLogLik rows (offsetExponential gamma rate) ≤ c)
    (hgum : ∀ mu sigma, 0 < sigma → lawLogLik rows (gumbel mu sigma) ≤ c) :
    ∀ gamma alpha beta, gamma < x1 → 0 < alpha → 1 ≤ beta → offsetLogLik rows gamma alpha beta ≤ c := by
  intro g a b hg ha hb
  by_contra hc
  obtain ⟨g1, a1, b1, hg1, hb1, hp, best⟩ := offset_best_exists ⟨h, hr, h1⟩ hx hw hexp hgum hg ha hb (not_le.mp hc)
  exact hc ((best g a b hg ha hb).trans (hpeak g1 a1 b1 hg1 hb1 hp))

/-- A Gumbel is the limit of Weibulls with an offset, on any rows without the end of a window. -/
lemma gumbel_le_of_weibulls {rows : List OffsetRow} {x1 : ℝ} (H : OffsetData rows x1) {c : ℝ} {b0 : ℝ}
    (hc : ∀ gamma alpha beta, gamma < x1 → 0 < alpha → b0 ≤ beta → offsetLogLik rows gamma alpha beta ≤ c) {mu sigma : ℝ}
    (hs : 0 < sigma) : lawLogLik rows (gumbel mu sigma) ≤ c := by
  set path : ℝ → ℝ × ℝ × ℝ := fun g => (g, mu - g, (mu - g) / sigma) with hpath
  have hfst : Tendsto (fun p : ℝ × ℝ × ℝ => p.1) (map path atBot) atBot := tendsto_map'_iff.mpr tendsto_id
  have low : ∀ᶠ g : ℝ in atBot, g < mu := eventually_lt_atBot mu
  have ev : ∀ᶠ p in map path atBot, 0 < p.2.1 ∧ 0 < p.2.2 := eventually_map.mpr (low.mono fun g hg =>
    ⟨sub_pos.mpr hg, div_pos (sub_pos.mpr hg) hs⟩)
  have hy : Tendsto (fun p : ℝ × ℝ × ℝ => p.2.2 / (mu - p.1)) (map path atBot) (𝓝 (1 / sigma)) := by
    refine tendsto_const_nhds.congr' (eventually_map.mpr (low.mono fun g hg => ?_))
    have : 0 < mu - g := sub_pos.mpr hg
    simp only [hpath]; field_simp
  have hU : Tendsto (fun p : ℝ × ℝ × ℝ => hazAt mu p.1 p.2.1 p.2.2) (map path atBot) (𝓝 (log (1 / sigma))) := by
    refine tendsto_const_nhds.congr' (eventually_map.mpr (low.mono fun g hg => ?_))
    have : 0 < mu - g := sub_pos.mpr hg
    simp only [hpath, hazAt]
    rw [div_self this.ne', one_rpow, mul_one]
    congr 1; field_simp
  have lim := gumbel_limit ev hfst hy hU (by positivity) H
  rw [sub_self, zero_div, sub_zero, one_div_one_div] at lim
  refine le_of_tendsto lim (eventually_map.mpr ?_)
  filter_upwards [low, eventually_lt_atBot x1, (tendsto_atTop_add_const_left atBot mu tendsto_neg_atBot_atTop).eventually_ge_atTop
    (b0 * sigma)] with g h1 h2 h3
  exact hc _ _ _ h2 (sub_pos.mpr h1) ((le_div_iff₀ hs).mpr h3)

/-- An Exponential is a Weibull with the shape 1. -/
lemma exponential_as_weibull {rows : List OffsetRow} {x1 : ℝ} (H : OffsetData rows x1) {gamma rate : ℝ} (hg : gamma < x1)
    (hρ : 0 < rate) : lawLogLik rows (offsetExponential gamma rate) = offsetLogLik rows gamma (1 / rate) 1 := by
  unfold offsetLogLik lawLogLik
  congr 1
  exact List.map_congr_left fun row hrow => exponential_is_weibull (H.legal row hrow) (H.noEnd row hrow) (H.after hg row hrow) hρ

/-- **Theorem 11a, in full.** On the data of `offset_guarantee` the log-likelihood of the Weibulls with an offset below `x1` and a
shape of 1 or more has an upper limit. And that is the highest of the three: a number is at least every one of these Weibulls
exactly if it is at least every peak with a shape above 1, every Exponential with an offset below `x1`, and every Gumbel. -/
theorem offset_upper_limit {rows : List OffsetRow} {x1 : ℝ} (h : ∀ row ∈ rows, row.Legal) (hr : ∀ row ∈ rows, row.r = ⊤)
    (h1 : ∀ row ∈ rows, (x1 : WithTop ℝ) ≤ row.knownBy) (hx : ∃ row ∈ rows, row.seen = .failedAt x1)
    (hw : ∃ row ∈ rows, ∃ t, x1 < t ∧ row.WatchedTo t) :
    (∃ c, ∀ gamma alpha beta, gamma < x1 → 0 < alpha → 1 ≤ beta → offsetLogLik rows gamma alpha beta ≤ c) ∧
      ∀ c, (∀ gamma alpha beta, gamma < x1 → 0 < alpha → 1 ≤ beta → offsetLogLik rows gamma alpha beta ≤ c) ↔
        (∀ gamma alpha beta, gamma < x1 → 1 < beta → IsOffsetPeak rows gamma alpha beta → offsetLogLik rows gamma alpha beta ≤ c) ∧
        (∀ gamma rate, gamma < x1 → 0 < rate → lawLogLik rows (offsetExponential gamma rate) ≤ c) ∧
        (∀ mu sigma, 0 < sigma → lawLogLik rows (gumbel mu sigma) ≤ c) := by
  have H : OffsetData rows x1 := ⟨h, hr, h1⟩
  refine ⟨?_, fun c => ⟨fun hc => ⟨?_, ?_, ?_⟩, fun ⟨h2, h3, h4⟩ => offset_guarantee h hr h1 hx hw h2 h3 h4⟩⟩
  · obtain ⟨m, hm, hwm, hlast⟩ := latest_age hx hw h
    obtain ⟨R, D, A, k, hR, hD, hA, hk, bound⟩ := offset_bound H hm hx hwm hlast
    obtain ⟨B, hB⟩ := bound_coercive hR hD hA hk 0
    refine ⟨|R * B|, fun gamma alpha beta hg ha hb => ?_⟩
    by_contra hc
    have h0 : 0 ≤ offsetLogLik rows gamma alpha beta := (abs_nonneg _).trans (not_le.mp hc).le
    have hz : 0 ≤ (beta - 1) / (m - gamma) := div_nonneg (by linarith) (by linarith)
    have hb1 := bound gamma alpha beta hg ha hb
    have hu := (hB _ _ hz (h0.trans hb1)).1.2
    have h2 := mul_le_mul_of_nonneg_left hu hR.le
    have h3 := mul_nonneg hD.le hz
    have h4 : 0 < A * exp (hazAt m gamma alpha beta) / (2 + k * ((beta - 1) / (m - gamma))) := by positivity
    exact hc (by linarith [le_abs_self (R * B)])
  · exact fun g a b hg hb hp => hc g a b hg hp.1 hb.le
  · intro g ρ hg hρ
    rw [exponential_as_weibull H hg hρ]
    exact hc g _ 1 hg (by positivity) le_rfl
  · exact fun mu sigma hs => gumbel_le_of_weibulls H hc hs

/-! ## Failures at known ages and units still running -/

/-- The time that the row's units were watched after `x1`, up to their last age; it is `0` for a range, which the next theorem does not have. -/
def OffsetRow.watchedAfter (x1 : ℝ) (row : OffsetRow) : ℝ :=
  match row.seen with
  | .failedAt x => row.n * since (fun t => max (t - x1) 0) row.l x
  | .running x => row.n * since (fun t => max (t - x1) 0) row.l x
  | _ => 0

/-- `R (log (R / S) - 1)`, with `R` the count of the failures and `S` the time that all units together were watched after `x1`. `offset_exponentials` says that this is the
most that an Exponential with an offset can reach on failures at known ages and units still running. -/
noncomputable def bestExponential (rows : List OffsetRow) (x1 : ℝ) : ℝ :=
  (rows.map OffsetRow.failed).sum *
    (log ((rows.map OffsetRow.failed).sum / (rows.map (OffsetRow.watchedAfter x1)).sum) - 1)

lemma since_scaled (c gamma : ℝ) (l : WithBot ℝ) (t : ℝ) :
    since (fun t => c * max (t - gamma) 0) l t = c * since (fun t => max (t - gamma) 0) l t := by
  unfold since
  induction l with
  | bot => simp [entryHaz]
  | coe l => simp only [entryHaz]; ring

/-- A later offset leaves less of the time watched. -/
lemma since_later {gamma x1 t : ℝ} {l : WithBot ℝ} (hg : gamma ≤ x1) (hl : l ≤ t) :
    since (fun t => max (t - x1) 0) l t ≤ since (fun t => max (t - gamma) 0) l t := by
  unfold since
  induction l with
  | bot => simp only [entryHaz, sub_zero]; exact max_le_max (by linarith) le_rfl
  | coe l =>
    have := WithBot.coe_le_coe.mp hl
    simp only [entryHaz]
    rcases max_cases (t - x1) 0 with ⟨h1, _⟩ | ⟨h1, _⟩ <;> rcases max_cases (t - gamma) 0 with ⟨h2, _⟩ | ⟨h2, _⟩ <;>
      rcases max_cases (l - x1) 0 with ⟨h3, _⟩ | ⟨h3, _⟩ <;> rcases max_cases (l - gamma) 0 with ⟨h4, _⟩ | ⟨h4, _⟩ <;>
      rw [h1, h2, h3, h4] <;> linarith

/-- The log-likelihood of an Exponential with the offset `x1`: `R log rate - S rate`. -/
lemma exponential_at_first {rows : List OffsetRow} {x1 : ℝ} (hr : ∀ row ∈ rows, row.r = ⊤)
    (hk : ∀ row ∈ rows, ∃ x, row.seen = .failedAt x ∨ row.seen = .running x) (h1 : ∀ row ∈ rows, ∀ x, row.seen = .failedAt x → x1 ≤ x)
    {rate : ℝ} (hq : 0 < rate) :
    lawLogLik rows (offsetExponential x1 rate) =
      (rows.map OffsetRow.failed).sum * log rate - (rows.map (OffsetRow.watchedAfter x1)).sum * rate := by
  rw [← List.sum_map_mul_right, ← List.sum_map_mul_right, ← sum_minus]
  unfold lawLogLik
  congr 1
  refine List.map_congr_left fun row hrow => ?_
  have hd : ∀ x, row.seen = .failedAt x → (offsetExponential x1 rate).df x = exp (log rate) * exp (-((fun t => rate * max (t - x1) 0) x)) := fun x e => by
    have := h1 row hrow x e
    simp only [offsetExponential, not_lt.mpr this, ite_false, exp_log hq, max_eq_left (sub_nonneg.mpr this)]
  have hs : ∀ t, (offsetExponential x1 rate).sf t = exp (-((fun t => rate * max (t - x1) 0) t)) := fun t => by
    simp only [offsetExponential]
    split_ifs with c
    · rw [max_eq_right (by linarith), mul_zero, neg_zero, exp_zero]
    · rw [max_eq_left (by linarith [not_lt.mp c])]
  obtain ⟨x, e⟩ := hk row hrow
  rw [logLik_hazard (g := fun _ => log rate) (H := fun t => rate * max (t - x1) 0) (hr row hrow) hs hd
    (fun y hy => by rcases e with e | e <;> rw [e] at hy <;> cases hy) (fun a b hy => by rcases e with e | e <;> rw [e] at hy <;> cases hy)]
  rcases e with e | e <;> unfold OffsetRow.value OffsetRow.failed OffsetRow.watchedAfter <;> rw [e] <;> simp only [since_scaled] <;> ring

/-- **The best Exponential on failures at known ages and units still running**, some of which may have entered late. None with an offset of `x1` or earlier is above
`bestExponential`, and one with the offset `x1` reaches it. -/
theorem offset_exponentials {rows : List OffsetRow} {x1 : ℝ} (h : ∀ row ∈ rows, row.Legal) (hr : ∀ row ∈ rows, row.r = ⊤)
    (hk : ∀ row ∈ rows, ∃ x, row.seen = .failedAt x ∨ row.seen = .running x) (h1 : ∀ row ∈ rows, ∀ x, row.seen = .failedAt x → x1 ≤ x)
    (hx : ∃ row ∈ rows, row.seen = .failedAt x1) (hw : ∃ row ∈ rows, ∃ t, x1 < t ∧ row.WatchedTo t) :
    (∀ gamma rate, gamma ≤ x1 → 0 < rate → lawLogLik rows (offsetExponential gamma rate) ≤ bestExponential rows x1) ∧
      ∃ rate, 0 < rate ∧ lawLogLik rows (offsetExponential x1 rate) = bestExponential rows x1 := by
  have hfirst : ∀ row ∈ rows, (x1 : WithTop ℝ) ≤ row.knownBy := fun row hrow => by
    obtain ⟨x, e | e⟩ := hk row hrow
    · unfold OffsetRow.knownBy; rw [e]; exact WithTop.coe_le_coe.mpr (h1 row hrow x e)
    · unfold OffsetRow.knownBy; rw [e]; simp only [hr row hrow]; exact le_top
  have H : OffsetData rows x1 := ⟨h, hr, hfirst⟩
  have hw0 : ∀ row ∈ rows, 0 ≤ row.watchedAfter x1 := fun row hrow => by
    have hl := h row hrow
    obtain ⟨x, e | e⟩ := hk row hrow
    all_goals
      have hl2 := hl.2
      rw [e] at hl2
      unfold OffsetRow.watchedAfter; rw [e]
      have := since_later (l := row.l) (t := x) (le_max_left x1 x) (by first | exact hl2.1.le | exact hl2.1)
      refine mul_nonneg hl.1.le (le_trans (le_of_eq ?_) this)
      unfold since
      generalize row.l = l at hl2
      induction l with
      | bot => simp [entryHaz]
      | coe l =>
        have h3 : l ≤ x := by first | exact (WithBot.coe_lt_coe.mp hl2.1).le | exact WithBot.coe_le_coe.mp hl2.1
        simp only [entryHaz]
        rw [max_eq_right (by linarith [le_max_right x1 x]), max_eq_right (by linarith [le_max_right x1 x]), sub_zero]
  set R := (rows.map OffsetRow.failed).sum with hR
  set S := (rows.map (OffsetRow.watchedAfter x1)).sum with hS
  have hRp : 0 < R := by
    obtain ⟨r1, hr1, e1⟩ := hx
    have := List.single_le_sum (l := rows.map OffsetRow.failed) (by
      intro y hy
      obtain ⟨row, hrow, rfl⟩ := List.mem_map.mp hy
      unfold OffsetRow.failed; split
      · exact (h row hrow).1.le
      · exact le_rfl) r1.failed (List.mem_map_of_mem hr1)
    have e : r1.failed = r1.n := by unfold OffsetRow.failed; rw [e1]
    have := (h r1 hr1).1
    linarith
  have hSp : 0 < S := by
    obtain ⟨r2, hr2, t, ht, hl, e⟩ := hw
    have h2 := List.single_le_sum (l := rows.map (OffsetRow.watchedAfter x1)) (by
      intro y hy
      obtain ⟨row, hrow, rfl⟩ := List.mem_map.mp hy
      exact hw0 row hrow) (r2.watchedAfter x1) (List.mem_map_of_mem hr2)
    refine lt_of_lt_of_le ?_ h2
    have h3 : 0 < since (fun t => max (t - x1) 0) r2.l t := by
      unfold since
      generalize r2.l = l at hl
      induction l with
      | bot => simp only [entryHaz, sub_zero]; exact lt_max_of_lt_left (by linarith)
      | coe l =>
        have := WithBot.coe_lt_coe.mp hl
        exact sub_pos.mpr (lt_max_of_lt_left (max_lt (by linarith) (by linarith)))
    have h4 := (h r2 hr2).1
    obtain ⟨x, e' | e'⟩ := hk r2 hr2
    · rcases e with e | e | ⟨b, e⟩ <;> rw [e'] at e <;> cases e
      unfold OffsetRow.watchedAfter; rw [e']; exact mul_pos h4 h3
    · rcases e with e | e | ⟨b, e⟩ <;> rw [e'] at e <;> cases e
      unfold OffsetRow.watchedAfter; rw [e']; exact mul_pos h4 h3
  refine ⟨fun gamma rate hg hρ => ?_, R / S, div_pos hRp hSp, ?_⟩
  · -- the Exponential is at most `R log rate - rate S`
    have each : lawLogLik rows (offsetExponential gamma rate) ≤ R * log rate - S * rate := by
      rcases hg.eq_or_lt with rfl | hg
      · exact (exponential_at_first hr hk h1 hρ).le
      rw [hR, hS, ← List.sum_map_mul_right, ← List.sum_map_mul_right, ← sum_minus]
      unfold lawLogLik
      refine List.sum_le_sum fun row hrow => ?_
      rw [exponential_value (h row hrow) (hr row hrow) (H.after hg row hrow) hρ]
      have hl := h row hrow
      have hl2 := hl.2
      obtain ⟨x, e | e⟩ := hk row hrow
      all_goals
        rw [e] at hl2
        have h2 := since_later (l := row.l) (t := x) hg.le (by first | exact hl2.1.le | exact hl2.1)
        have h3 := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left h2 hρ.le) hl.1.le
        unfold OffsetRow.value OffsetRow.failed OffsetRow.watchedAfter
        rw [e]
        simp only [since_scaled]
        linarith
    refine each.trans ?_
    have k := log_le_sub_one_of_pos (x := rate * S / R) (by positivity)
    rw [log_div (by positivity) hRp.ne', log_mul hρ.ne' hSp.ne'] at k
    have k2 := mul_le_mul_of_nonneg_left k hRp.le
    have e1 : R * (rate * S / R - 1) = S * rate - R := by field_simp
    rw [e1] at k2
    unfold bestExponential
    rw [← hR, ← hS, log_div hRp.ne' hSp.ne']
    linarith
  · rw [exponential_at_first hr hk h1 (div_pos hRp hSp), ← hR, ← hS]
    unfold bestExponential
    rw [← hR, ← hS]
    have : S * (R / S) = R := by field_simp
    rw [this]; ring

/-- **The guarantee on failures at known ages and units still running**, some of which may have entered late. The best Exponential is a formula then, `bestExponential`
(`offset_exponentials`). If a number is at least that, every peak with a shape above 1 and every Gumbel, no Weibull with an offset below the first failure `x1` and a
shape of 1 or more is above it. -/
theorem offset_guarantee_followed {rows : List OffsetRow} {x1 : ℝ} (h : ∀ row ∈ rows, row.Legal) (hr : ∀ row ∈ rows, row.r = ⊤)
    (hk : ∀ row ∈ rows, ∃ x, row.seen = .failedAt x ∨ row.seen = .running x) (h1 : ∀ row ∈ rows, ∀ x, row.seen = .failedAt x → x1 ≤ x)
    (hx : ∃ row ∈ rows, row.seen = .failedAt x1) (hw : ∃ row ∈ rows, ∃ t, x1 < t ∧ row.WatchedTo t) {c : ℝ}
    (hpeak : ∀ gamma alpha beta, gamma < x1 → 1 < beta → IsOffsetPeak rows gamma alpha beta → offsetLogLik rows gamma alpha beta ≤ c)
    (hexp : bestExponential rows x1 ≤ c)
    (hgum : ∀ mu sigma, 0 < sigma → lawLogLik rows (gumbel mu sigma) ≤ c) :
    ∀ gamma alpha beta, gamma < x1 → 0 < alpha → 1 ≤ beta → offsetLogLik rows gamma alpha beta ≤ c := by
  have hfirst : ∀ row ∈ rows, (x1 : WithTop ℝ) ≤ row.knownBy := fun row hrow => by
    obtain ⟨x, e | e⟩ := hk row hrow
    · unfold OffsetRow.knownBy; rw [e]; exact WithTop.coe_le_coe.mpr (h1 row hrow x e)
    · unfold OffsetRow.knownBy; rw [e]; simp only [hr row hrow]; exact le_top
  exact offset_guarantee h hr hfirst hx hw hpeak
    (fun gamma rate hg hρ => ((offset_exponentials h hr hk h1 hx hw).1 gamma rate hg.le hρ).trans hexp) hgum

/-- **Where all units were there from the start every peak has a shape above 1**: failures at known ages, at least one, and units still running. With a shape of 1 or less, a
later offset with the same scale and shape is better, up to the first failure. -/
theorem offset_peak_shape {rows : List OffsetRow} {x1 : ℝ} (h : ∀ row ∈ rows, row.Legal) (hr : ∀ row ∈ rows, row.r = ⊤)
    (hl : ∀ row ∈ rows, row.l = ⊥) (hk : ∀ row ∈ rows, ∃ x, row.seen = .failedAt x ∨ row.seen = .running x)
    (h1 : ∀ row ∈ rows, ∀ x, row.seen = .failedAt x → x1 ≤ x) (hx : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x)
    {gamma alpha beta : ℝ} (hg : gamma < x1) (hp : IsOffsetPeak rows gamma alpha beta) : 1 < beta := by
  obtain ⟨ha, hb, hp⟩ := hp
  by_contra hc
  have hc := not_lt.mp hc
  have H : OffsetData rows x1 := ⟨h, hr, fun row hrow => by
    obtain ⟨x, e | e⟩ := hk row hrow
    · unfold OffsetRow.knownBy; rw [e]; exact WithTop.coe_le_coe.mpr (h1 row hrow x e)
    · unfold OffsetRow.knownBy; rw [e]; simp only [hr row hrow]; exact le_top⟩
  have better : ∀ g, gamma < g → g < x1 → offsetLogLik rows gamma alpha beta < offsetLogLik rows g alpha beta := fun g h2 h3 => by
    have run : ∀ x, offsetCum g alpha beta x ≤ offsetCum gamma alpha beta x := fun x =>
      rpow_le_rpow (div_nonneg (le_max_right _ _) ha.le) ((div_le_div_iff_of_pos_right ha).mpr (max_le_max (by linarith) le_rfl)) hb.le
    have fail : ∀ x, x1 ≤ x → offsetCum g alpha beta x < offsetCum gamma alpha beta x := fun x hx => by
      unfold offsetCum
      rw [max_eq_left (by linarith), max_eq_left (by linarith)]
      exact rpow_lt_rpow (div_nonneg (by linarith) ha.le) ((div_lt_div_iff_of_pos_right ha).mpr (by linarith)) hb
    have haz : ∀ x, x1 ≤ x → hazAt x gamma alpha beta ≤ hazAt x g alpha beta := fun x hx => by
      have q1 : 0 < (x - g) / alpha := div_pos (by linarith) ha
      have q2 : 0 < (x - gamma) / alpha := div_pos (by linarith) ha
      refine log_le_log (by positivity) (mul_le_mul_of_nonneg_left ?_ (by positivity))
      exact rpow_le_rpow_of_nonpos q1 ((div_le_div_iff_of_pos_right ha).mpr (by linarith)) (by linarith)
    rw [offset_sum H hg ha hb, offset_sum H h3 ha hb]
    refine List.sum_lt_sum _ _ (fun row hrow => ?_) ?_
    · unfold OffsetRow.value
      refine mul_le_mul_of_nonneg_left ?_ (h row hrow).1.le
      obtain ⟨x, e | e⟩ := hk row hrow <;> rw [e, hl row hrow] <;> simp only [since, entryHaz, sub_zero]
      · linarith [run x, haz x (h1 row hrow x e)]
      · linarith [run x]
    · obtain ⟨row, hrow, x, e⟩ := hx
      refine ⟨row, hrow, ?_⟩
      unfold OffsetRow.value
      refine mul_lt_mul_of_pos_left ?_ (h row hrow).1
      rw [e, hl row hrow]; simp only [since, entryHaz, sub_zero]
      linarith [fail x (h1 row hrow x e), haz x (h1 row hrow x e)]
  have c : ContinuousAt (fun g : ℝ => (g, alpha, beta)) gamma := continuousAt_id.prodMk continuousAt_const
  obtain ⟨g, ⟨h2, h3⟩, h4⟩ := (((c.eventually hp).and (Iio_mem_nhds hg)).filter_mono nhdsWithin_le_nhds |>.and
    (self_mem_nhdsWithin (s := Ioi gamma))).exists
  exact absurd h2 (not_le.mpr (better g h4 h3))

end Surpyval

#print axioms Surpyval.offset_best_exists
#print axioms Surpyval.offset_guarantee
#print axioms Surpyval.offset_upper_limit
#print axioms Surpyval.offset_exponentials
#print axioms Surpyval.offset_guarantee_followed
#print axioms Surpyval.offset_peak_shape
