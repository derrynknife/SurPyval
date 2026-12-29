import SurpyvalProofs.OffsetsMixturesLogNormal

/-!
# The cover of all offsets: a passed unit, the corner, and what the cells say together

Theorems 9, 10 and 11 of `docs/proofs/offsets_mixtures.rst`. (Theorem 8, one cell, is in `OffsetsMixturesCell`.)
-/

open Real Set Filter Topology

namespace Surpyval.OffsetsMixturesCover

open FirstPageRows OffsetsMixturesNoBest OffsetsMixturesOffsetRows OffsetsMixturesHeld OffsetsMixturesProfile

/-! ## Theorem 9: a running unit that the offset passes -/

/-- The log of the hazard is below its tangent. -/
lemma haz_tangent (L : FirstPageLaw.Law) (hz : Antitone fun w => L.h' w + haz L w) (z Z : ℝ) :
    haz L z ≤ haz L Z * exp ((L.h' Z + haz L Z) * (z - Z)) := by
  have hd (w : ℝ) : HasDerivAt (fun w => log (haz L w)) (L.h' w + haz L w) w :=
    ((hasDeriv_haz L w).log (haz_pos L w).ne').congr_deriv (mul_div_cancel_left₀ _ (haz_pos L w).ne')
  have hc : ConcaveOn ℝ univ fun w => log (haz L w) := by
    refine AntitoneOn.concaveOn_of_deriv convex_univ (fun w _ => (hd w).continuousAt.continuousWithinAt)
      (fun w _ => (hd w).differentiableAt.differentiableWithinAt) fun x _ y _ hxy => ?_
    rw [(hd x).deriv, (hd y).deriv]; exact hz hxy
  have hl : HasDerivAt (fun t : ℝ => Z + t • (z - Z)) (z - Z) 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).smul_const (z - Z)).const_add Z
  have hd' : HasDerivAt (fun w => log (haz L w)) (L.h' Z + haz L Z) (Z + (0 : ℝ) • (z - Z)) := by simpa using hd Z
  have hcomp : HasDerivAt (fun t : ℝ => log (haz L (Z + t • (z - Z)))) ((L.h' Z + haz L Z) * (z - Z)) 0 :=
    HasDerivAt.comp (h₂ := fun w => log (haz L w)) (h := fun t : ℝ => Z + t • (z - Z)) (0 : ℝ) hd' hl
  have h1 := GeneralBest.le_tangent hc (mem_univ Z) (mem_univ z) hcomp
  rw [← exp_log (haz_pos L z), ← exp_log (haz_pos L Z), ← exp_add]
  rw [exp_log (haz_pos L Z)]
  exact exp_le_exp.mpr h1

/-- **Theorem 9** of offsets_mixtures.rst for a Weibull, a LogNormal and a LogLogistic (any law whose log hazard is concave). `w` is
the time to the age of a running unit, at most `W ≤ 1`, `y = c log w`, `z = a + b y`; `Z` is the most that `z` is, `κ = H'(Z) / H(Z)`
and `p = κ b_min c_min`. -/
theorem passed_unit (L : FirstPageLaw.Law) (hz : Antitone fun w => L.h' w + haz L w) {aMax bMin cMin W : ℝ} (hb0 : 0 < bMin)
    (hc0 : 0 < cMin) (hW1 : W ≤ 1) {a b c w : ℝ} (ha : a ≤ aMax) (hb : bMin ≤ b) (hc : cMin ≤ c) (hw : 0 < w) (hwW : w ≤ W) :
    let Z := aMax + bMin * (cMin * log W)
    let z := a + b * (c * log w)
    let p := (L.h' Z + haz L Z) * bMin * cMin
    z ≤ Z ∧ (∀ α β, 0 ≤ α → 0 ≤ β → haz L z * (α + β * |log w|) ≤ haz L Z * (α + β * (|log W| + 1 / (exp 1 * p)))) ∧
      (1 ≤ p → haz L z / w ≤ haz L Z / W) := by
  intro Z z p
  have hW : 0 < W := hw.trans_le hwW
  have l1 : log w ≤ log W := log_le_log hw hwW
  have l2 : log W ≤ 0 := log_nonpos hW.le hW1
  have hκ : 0 < L.h' Z + haz L Z := by
    have h := L.rise_top Z
    have hs := sub_pos.mpr (L.F_lt_one Z)
    have : L.h' Z + haz L Z = (L.h' Z * (1 - L.F Z) + L.φ Z) / (1 - L.F Z) := by simp only [haz]; field_simp
    rw [this]; exact div_pos (by linarith) hs
  have hp : 0 < p := mul_pos (mul_pos hκ hb0) hc0
  have hbc : bMin * cMin ≤ b * c := mul_le_mul hb hc hc0.le (hb0.le.trans hb)
  have gap : bMin * cMin * (log W - log w) ≤ Z - z := by
    have : b * c * -log w ≥ bMin * cMin * -log w := mul_le_mul_of_nonneg_right hbc (by linarith)
    simp only [Z, z]; nlinarith
  have hzZ : z ≤ Z := by
    have : 0 ≤ bMin * cMin * (log W - log w) := mul_nonneg (mul_pos hb0 hc0).le (by linarith)
    linarith
  -- `H(z) ≤ H(Z) e^(-p u)`, `u = log (W / w)`
  set u := log W - log w with hu
  have hu0 : 0 ≤ u := by linarith
  have key : haz L z ≤ haz L Z * exp (-(p * u)) := by
    refine (haz_tangent L hz z Z).trans (mul_le_mul_of_nonneg_left (exp_le_exp.mpr ?_) (haz_pos L Z).le)
    have := mul_le_mul_of_nonneg_left gap hκ.le
    simp only [p]; nlinarith
  have hHZ := haz_pos L Z
  refine ⟨hzZ, fun α β hα hβ => ?_, fun hp1 => ?_⟩
  · have e1 : |log w| = |log W| + u := by rw [abs_of_nonpos l2, abs_of_nonpos (l1.trans l2)]; ring
    have e2 : exp (-(p * u)) ≤ 1 := exp_le_one_iff.mpr (by nlinarith)
    have e3 : u * exp (-(p * u)) ≤ 1 / (exp 1 * p) := by
      have h1 := add_one_le_exp (p * u - 1)
      rw [sub_add_cancel, exp_sub] at h1
      have h2 : exp (p * u) * exp (-(p * u)) = 1 := by rw [← exp_add, add_neg_cancel, exp_zero]
      have h3 := mul_le_mul_of_nonneg_right h1 (exp_pos (-(p * u))).le
      have h4 : exp (p * u) / exp 1 * exp (-(p * u)) = 1 / exp 1 := by rw [div_mul_eq_mul_div, h2]
      rw [h4] at h3
      rw [← div_div, le_div_iff₀ hp]; linarith
    have h1 := mul_le_mul_of_nonneg_right key (show 0 ≤ α + β * |log w| by positivity)
    refine h1.trans ?_
    rw [mul_assoc]
    refine mul_le_mul_of_nonneg_left ?_ hHZ.le
    rw [e1]
    have h2 := mul_le_mul_of_nonneg_left e2 hα
    have h3 := mul_le_mul_of_nonneg_left e2 (mul_nonneg hβ (abs_nonneg (log W)))
    have h4 := mul_le_mul_of_nonneg_left e3 hβ
    nlinarith
  · rw [div_le_div_iff₀ hw hW]
    have h1 : exp (-(p * u)) * W ≤ w := by
      have h2 : exp (-(p * u)) ≤ exp (-u) := exp_le_exp.mpr (by nlinarith)
      have h3 : exp (-u) * W = w := by
        rw [hu, neg_sub, exp_sub, exp_log hw, exp_log hW]; field_simp
      calc exp (-(p * u)) * W ≤ exp (-u) * W := mul_le_mul_of_nonneg_right h2 hW.le
        _ = w := h3
    calc haz L z * W ≤ haz L Z * exp (-(p * u)) * W := mul_le_mul_of_nonneg_right key hW.le
      _ = haz L Z * (exp (-(p * u)) * W) := by ring
      _ ≤ haz L Z * w := mul_le_mul_of_nonneg_left h1 hHZ.le

/-- **Theorem 9**, its last sentence: with the parameters held the unit's term only rises as the offset comes in (`w`, the time to
its age, falls), and is 0 once it is passed. -/
theorem passed_unit_rises (L : FirstPageLaw.Law) {q : ℝ × ℝ} (hq : 0 < q.2) :
    (Antitone fun w => log (1 - byAge L w q)) ∧ ∀ w ≤ 0, log (1 - byAge L w q) = 0 := by
  refine ⟨fun w w' h => log_le_log (sub_pos.mpr (byAge_lt_one L _ _)) (sub_le_sub_left ?_ 1), fun w hw => by simp [byAge, hw]⟩
  rcases h.eq_or_lt with rfl | h
  · exact le_rfl
  · rcases le_or_gt w' 0 with h1 | h1
    · rw [byAge, byAge, ite_eq_left h1, ite_eq_left (h.le.trans h1)]
    · exact (byAge_lt L h h1 hq).le

/-! ## Theorem 10: the corner -/

/-- The distance of the offset from the first failure at the coordinate `e = 1 / q`. -/
noncomputable def dist (e : ℝ) : ℝ := exp (-(1 / e))

lemma dist_pos (e : ℝ) : 0 < dist e := exp_pos _

/-- `R` and `n₁` and the logs of the ages that the page names in its proof, row by row. -/
noncomputable def named (x₁ e : ℝ) (r : OffRow) : ℝ :=
  match r.seen with
  | .failedAt x => r.n * log e - r.n * log (x - x₁ + dist e)
  | _ => 0

/-- What a row adds in the corner chart, `y = e log w`, with the named terms left out. -/
noncomputable def cornerVal (L : FirstPageLaw.Law) (x₁ e : ℝ) (r : OffRow) (t : ℝ × ℝ) : ℝ :=
  r.n * match r.seen with
    | .failedAt x => log t.2 + L.h (t.2 * (e * log (x - x₁ + dist e)) - t.1)
    | .running x => log (1 - byAge L (x - x₁ + dist e) (t.1, t.2 * e))
    | .failedBy x => log (byAge L (x - x₁ + dist e) (t.1, t.2 * e))
    | .failedBetween u v => log (byAge L (v - x₁ + dist e) (t.1, t.2 * e) - byAge L (u - x₁ + dist e) (t.1, t.2 * e))

variable {L : FirstPageLaw.Law} {rows : List OffRow} {x₁ : ℝ}

/-- The likelihood of the family at the offset `x₁ - e^(-1/e)` and at `(a, b e)`: the chart's own and the named terms. -/
lemma corner_is {e : ℝ} (he : 0 < e) {t : ℝ × ℝ} (ht : 0 < t.2) : total L rows (x₁ - dist e) (t.1, t.2 * e) =
    (rows.map (named x₁ e)).sum + (rows.map fun r => cornerVal L x₁ e r t).sum := by
  unfold total
  induction rows with
  | nil => simp
  | cons r rs ih =>
    simp only [List.map_cons, List.sum_cons, ih]
    have : rowVal L r (x₁ - dist e) (t.1, t.2 * e) = named x₁ e r + cornerVal L x₁ e r t := by
      obtain ⟨seen, n⟩ := r
      have ew (x : ℝ) : x - (x₁ - dist e) = x - x₁ + dist e := by ring
      cases seen with
      | failedAt x =>
        simp only [rowVal, named, cornerVal, ew]
        rw [log_mul ht.ne' he.ne', show t.2 * e * log (x - x₁ + dist e) - t.1 = t.2 * (e * log (x - x₁ + dist e)) - t.1 by ring]; ring
      | running x => simp only [rowVal, named, cornerVal, ew, zero_add]
      | failedBy x => simp only [rowVal, named, cornerVal, ew, zero_add]
      | failedBetween u v => simp only [rowVal, named, cornerVal, ew, zero_add]
    rw [this]; ring

/-- The weight of the failures, and of those at `x₁`. -/
noncomputable def failures (r : OffRow) : ℝ := match r.seen with
  | .failedAt _ => r.n
  | _ => 0

open Classical in
noncomputable def atFirst (x₁ : ℝ) (r : OffRow) : ℝ := match r.seen with
  | .failedAt x => if x = x₁ then r.n else 0
  | _ => 0

lemma dist_slope {e : ℝ} (he : 0 < e) : HasDerivAt dist (dist e / e ^ 2) e := by
  have h1 : HasDerivAt (fun e : ℝ => -(1 / e)) (1 / e ^ 2) e := by
    have := ((hasDerivAt_const e (1 : ℝ)).div (hasDerivAt_id e) he.ne').neg
    exact this.congr_deriv (by simp only [id]; ring)
  exact h1.exp.congr_deriv (by rw [dist]; ring)

/-- The slope of the named terms is at most `(e R - n₁) / e²`. -/
lemma named_slope (hr : ∀ r ∈ rows, r.Fits x₁) {e : ℝ} (he : 0 < e) : ∃ s, HasDerivAt (fun e => (rows.map (named x₁ e)).sum) s e ∧
    s ≤ (e * (rows.map failures).sum - (rows.map (atFirst x₁)).sum) / e ^ 2 := by
  classical
  induction rows with
  | nil => exact ⟨0, by simpa using hasDerivAt_const e (0 : ℝ), by simp⟩
  | cons r rs ih =>
    obtain ⟨s, h1, h2⟩ := ih fun r h => hr r (List.mem_cons_of_mem _ h)
    obtain ⟨s', h3, h4⟩ : ∃ s', HasDerivAt (fun e => named x₁ e r) s' e ∧ s' ≤ (e * failures r - atFirst x₁ r) / e ^ 2 := by
      obtain ⟨hn, hf⟩ := hr r List.mem_cons_self
      obtain ⟨seen, n⟩ := r
      cases seen with
      | failedAt x =>
        have hx : x₁ ≤ x := hf
        have hn : 0 < n := hn
        have hw : 0 < x - x₁ + dist e := by have := dist_pos e; linarith
        have h5 : HasDerivAt (fun e => n * log e - n * log (x - x₁ + dist e)) (n * (1 / e) - n * (dist e / e ^ 2 / (x - x₁ + dist e))) e := by
          have a1 := (hasDerivAt_log he.ne').const_mul n
          have a2 := (((dist_slope he).const_add (x - x₁)).log hw.ne').const_mul n
          exact (a1.sub a2).congr_deriv (by rw [one_div])
        refine ⟨_, h5, ?_⟩
        simp only [failures, atFirst]
        rw [le_div_iff₀ (by positivity)]
        have e1 : (n * (1 / e) - n * (dist e / e ^ 2 / (x - x₁ + dist e))) * e ^ 2 = e * n - n * (dist e / (x - x₁ + dist e)) := by field_simp
        rw [e1]
        split_ifs with h6
        · rw [h6, sub_self, zero_add, div_self (dist_pos e).ne', mul_one]
        · have := mul_nonneg hn.le (div_nonneg (dist_pos e).le hw.le); linarith
      | running x => exact ⟨0, hasDerivAt_const e 0, by simp [failures, atFirst]⟩
      | failedBy x => exact ⟨0, hasDerivAt_const e 0, by simp [failures, atFirst]⟩
      | failedBetween u v => exact ⟨0, hasDerivAt_const e 0, by simp [failures, atFirst]⟩
    have h35 : HasDerivAt (fun e => named x₁ e r + (rs.map (named x₁ e)).sum) (s' + s) e := h3.add h1
    refine ⟨s' + s, by simpa only [List.map_cons, List.sum_cons] using h35, ?_⟩
    simp only [List.map_cons, List.sum_cons]
    have e2 : (e * (failures r + (rs.map failures).sum) - (atFirst x₁ r + (rs.map (atFirst x₁)).sum)) / e ^ 2 =
        (e * failures r - atFirst x₁ r) / e ^ 2 + (e * (rs.map failures).sum - (rs.map (atFirst x₁)).sum) / e ^ 2 := by ring
    rw [e2]; exact add_le_add h4 h2

/-- **Theorem 10** of offsets_mixtures.rst. `Q e` is the best value, over the chart's parameters, of the profile without the named
terms, and `A ≥ 0` is at least its slope for `0 < e ≤ e₁`. If `e₁ R - n₁ + e₁² A < 0` the best log-likelihood rises all the way from
`e₁` to the first failure: it is higher at `e` than at `e'` for `0 < e < e' ≤ e₁`. (`p` names the best parameters at each offset.) -/
theorem corner_rises (hr : ∀ r ∈ rows, r.Fits x₁) {p : ℝ → ℝ × ℝ} (hp : OneBest (total L rows) (Iio x₁) half p) {Q Q' : ℝ → ℝ} {e₁ A : ℝ}
    (hA : 0 ≤ A) (hQ : ∀ e, 0 < e → e ≤ e₁ → (∃ t ∈ half, (rows.map fun r => cornerVal L x₁ e r t).sum = Q e) ∧
      ∀ t ∈ half, (rows.map fun r => cornerVal L x₁ e r t).sum ≤ Q e)
    (hQ' : ∀ e, 0 < e → e ≤ e₁ → HasDerivWithinAt Q (Q' e) (Ioc 0 e₁) e ∧ Q' e ≤ A)
    (hcond : e₁ * (rows.map failures).sum - (rows.map (atFirst x₁)).sum + e₁ ^ 2 * A < 0) :
    ∀ e e', 0 < e → e < e' → e' ≤ e₁ →
      total L rows (x₁ - dist e') (p (x₁ - dist e')) < total L rows (x₁ - dist e) (p (x₁ - dist e)) := by
  -- the best value is `Q` and the named terms
  have val : ∀ e ∈ Ioc 0 e₁, total L rows (x₁ - dist e) (p (x₁ - dist e)) = (rows.map (named x₁ e)).sum + Q e := by
    intro e he
    have hγ : x₁ - dist e ∈ Iio x₁ := by have := dist_pos e; exact show x₁ - dist e < x₁ by linarith
    obtain ⟨⟨t, ht, hte⟩, hle⟩ := hQ e he.1 he.2
    have ht : 0 < t.2 := ht
    refine le_antisymm ?_ ?_
    · obtain ⟨hb, -⟩ := hp _ hγ
      set q := p (x₁ - dist e)
      have hb : 0 < q.2 := hb
      have hq2 : 0 < q.2 / e := div_pos hb he.1
      have e1 : (q.1, q.2 / e * e) = q := by rw [div_mul_cancel₀ _ he.1.ne']
      have := corner_is (L := L) (rows := rows) (x₁ := x₁) he.1 (t := (q.1, q.2 / e)) hq2
      simp only [e1] at this
      rw [this]
      have := hle (q.1, q.2 / e) hq2
      linarith
    · have h1 := corner_is (L := L) (rows := rows) (x₁ := x₁) he.1 ht
      have h2 := hp.le hγ (q := (t.1, t.2 * e)) (mul_pos ht he.1)
      rw [h1, hte] at h2; exact h2
  have hR : 0 ≤ (rows.map failures).sum := by
    refine List.sum_nonneg fun y hy => ?_
    obtain ⟨r, hrm, rfl⟩ := List.mem_map.mp hy
    unfold failures; split
    · exact (hr r hrm).1.le
    · exact le_rfl
  -- its slope is below 0
  set P : ℝ → ℝ := fun e => (rows.map (named x₁ e)).sum + Q e with hP
  choose! s hs1 hs2 using fun e (he : 0 < e) => named_slope hr he
  have hd : ∀ e ∈ Ioc 0 e₁, HasDerivWithinAt P (s e + Q' e) (Ioc 0 e₁) e := fun e he =>
    (hs1 e he.1).hasDerivWithinAt.add (hQ' e he.1 he.2).1
  have hneg : ∀ e ∈ Ioc 0 e₁, s e + Q' e < 0 := by
    intro e he
    have h1 := hs2 e he.1
    have h2 := (hQ' e he.1 he.2).2
    have he2 : 0 < e ^ 2 := pow_pos he.1 2
    have h3 : e * (rows.map failures).sum - (rows.map (atFirst x₁)).sum + e ^ 2 * A < 0 := by
      have a1 := mul_le_mul_of_nonneg_right he.2 hR
      have a2 := mul_le_mul_of_nonneg_right (pow_le_pow_left₀ he.1.le he.2 2) hA
      linarith
    have h4 : (e * (rows.map failures).sum - (rows.map (atFirst x₁)).sum) / e ^ 2 + A < 0 := by
      have : (e * (rows.map failures).sum - (rows.map (atFirst x₁)).sum) / e ^ 2 + A =
          (e * (rows.map failures).sum - (rows.map (atFirst x₁)).sum + e ^ 2 * A) / e ^ 2 := by
        rw [add_div _ (e ^ 2 * A), mul_div_cancel_left₀ _ he2.ne']
      rw [this]; exact div_neg_of_neg_of_pos h3 he2
    linarith
  have hanti : StrictAntiOn P (Ioc 0 e₁) :=
    strictAntiOn_of_hasDerivWithinAt_neg (convex_Ioc 0 e₁) (fun e he => (hd e he).continuousWithinAt)
      (fun e he => (hd e (interior_subset he)).mono interior_subset) fun e he => hneg e (interior_subset he)
  intro e e' he hee he'
  have m1 : e ∈ Ioc 0 e₁ := ⟨he, hee.le.trans he'⟩
  have m2 : e' ∈ Ioc 0 e₁ := ⟨he.trans hee, he'⟩
  rw [val e m1, val e' m2]
  exact hanti m1 m2 hee

/-! ## The far chart -/

/-- In the far chart, `s = 1 / v`, a row at the distance `d` from the first failure has `y = log(1 + s d) / s`, and `(a, b)` is that of
the family at the offset `x₁ - 1 / s` after a change of coordinates that depends on `s` only; `y` goes to `d` as `s` goes to 0. (The near
chart is the family itself at the offset `x₁ - e^(-q)`.) -/
theorem far_chart {s d : ℝ} (hs : 0 < s) (hd : 0 < 1 + s * d) (a b : ℝ) :
    b * log (d + 1 / s) - a = b * s * (log (1 + s * d) / s) - (a + b * log s) ∧
      Tendsto (fun s : ℝ => log (1 + s * d) / s) (𝓝[≠] 0) (𝓝 d) := by
  refine ⟨?_, ?_⟩
  · have e : d + 1 / s = (1 + s * d) / s := by field_simp; ring
    rw [e, log_div hd.ne' hs.ne']; field_simp; ring
  · have h1 : HasDerivAt (fun s : ℝ => log (1 + s * d)) d 0 := by
      have h2 : HasDerivAt (fun s : ℝ => 1 + s * d) d 0 := by simpa using ((hasDerivAt_id (0 : ℝ)).mul_const d).const_add 1
      simpa using h2.log (by simp)
    have h3 := hasDerivAt_iff_tendsto_slope.mp h1
    refine h3.congr fun s => ?_
    simp [slope_def_field]

/-! ## Theorem 11: the cells together -/

/-- What is known of a stretch from `a` to `b` of a coordinate of the offset, for the best value `P`. The numbers `σ` and `σ'` are the
slopes of `P` at its ends. Either `P` rises, or falls, all over it (its slope has a sign there; where the offset passes the age of
a running unit `P` need not have a slope); or `P` has a slope `p` that only falls, or only rises. -/
inductive Settled (P : ℝ → ℝ) (a b σ σ' : ℝ) : Prop
  | rises : 0 < σ → 0 < σ' → StrictMonoOn P (Icc a b) → Settled P a b σ σ'
  | falls : σ < 0 → σ' < 0 → StrictAntiOn P (Icc a b) → Settled P a b σ σ'
  | bends (p : ℝ → ℝ) : (∀ s ∈ Icc a b, HasDerivWithinAt P (p s) (Icc a b) s) → p a = σ → p b = σ' →
      (StrictAntiOn p (Icc a b) ∨ StrictMonoOn p (Icc a b)) → Settled P a b σ σ'

/-- A stretch with a rise at its start and a fall at its end has one top, and one with other signs has no local maximum inside. -/
lemma settled_tops {P : ℝ → ℝ} {a b σ σ' : ℝ} (hab : a < b) (h : Settled P a b σ σ') (h0 : σ ≠ 0) (h0' : σ' ≠ 0) :
    (0 < σ → σ' < 0 → ∃ c ∈ Ioo a b, StrictMonoOn P (Icc a c) ∧ StrictAntiOn P (Icc c b)) ∧
    (¬(0 < σ ∧ σ' < 0) → ∀ s ∈ Ioo a b, ¬IsLocalMax P s) := by
  have none_of_mono {T : ℝ → ℝ} {a b s : ℝ} (hs : s ∈ Ioo a b) (hm : StrictMonoOn T (Icc a b) ∨ StrictAntiOn T (Icc a b)) : ¬IsLocalMax T s := by
    intro hl
    rcases hm with hm | hm
    · have := (hl.filter_mono (nhdsWithin_le_nhds (s := Ioi s))).and (Ioo_mem_nhdsGT hs.2)
      obtain ⟨x, h1, h2, h3⟩ := this.exists
      exact absurd h1 (not_le.mpr (hm (Ioo_subset_Icc_self hs) ⟨hs.1.le.trans h2.le, h3.le⟩ h2))
    · have := (hl.filter_mono (nhdsWithin_le_nhds (s := Iio s))).and (Ioo_mem_nhdsLT hs.1)
      obtain ⟨x, h1, h2, h3⟩ := this.exists
      exact absurd h1 (not_le.mpr (hm ⟨h2.le, h3.le.trans hs.2.le⟩ (Ioo_subset_Icc_self hs) h3))
  cases h with
  | rises h1 h2 hm => exact ⟨fun _ h => absurd h2 (not_lt.mpr h.le), fun _ s hs => none_of_mono hs (Or.inl hm)⟩
  | falls h1 h2 hm => exact ⟨fun h _ => absurd h1 (not_lt.mpr h.le), fun _ s hs => none_of_mono hs (Or.inr hm)⟩
  | bends p hd ea eb hp =>
    have ma : a ∈ Icc a b := left_mem_Icc.mpr hab.le
    have mb : b ∈ Icc a b := right_mem_Icc.mpr hab.le
    have hcont : ContinuousOn P (Icc a b) := fun s hs => (hd s hs).continuousWithinAt
    have up {c d : ℝ} (hsub : Icc c d ⊆ Icc a b) (h : ∀ s ∈ Ioo c d, 0 < p s) : StrictMonoOn P (Icc c d) :=
      strictMonoOn_of_hasDerivWithinAt_pos (convex_Icc c d) (hcont.mono hsub)
        (fun s hs => (hd s (hsub (interior_subset hs))).mono (interior_subset.trans hsub)) fun s hs => h s (by rwa [interior_Icc] at hs)
    have down {c d : ℝ} (hsub : Icc c d ⊆ Icc a b) (h : ∀ s ∈ Ioo c d, p s < 0) : StrictAntiOn P (Icc c d) :=
      strictAntiOn_of_hasDerivWithinAt_neg (convex_Icc c d) (hcont.mono hsub)
        (fun s hs => (hd s (hsub (interior_subset hs))).mono (interior_subset.trans hsub)) fun s hs => h s (by rwa [interior_Icc] at hs)
    -- between two different signs the slope passes 0 (Darboux)
    have zero (h : (0 < σ ∧ σ' < 0) ∨ (σ < 0 ∧ 0 < σ')) : ∃ c ∈ Ioo a b, p c = 0 := by
      have hconv := (convex_Icc a b).image_hasDerivWithinAt hd
      rcases h with ⟨h1, h2⟩ | ⟨h1, h2⟩
      · have : (0 : ℝ) ∈ p '' Icc a b := hconv.ordConnected.out (mem_image_of_mem p mb) (mem_image_of_mem p ma) ⟨by rw [eb]; exact h2.le, by rw [ea]; exact h1.le⟩
        obtain ⟨c, hc, e⟩ := this
        exact ⟨c, ⟨lt_of_le_of_ne hc.1 fun h => h1.ne' (by rw [← ea, h, e]), lt_of_le_of_ne hc.2 fun h => h2.ne (by rw [← eb, ← h, e])⟩, e⟩
      · have : (0 : ℝ) ∈ p '' Icc a b := hconv.ordConnected.out (mem_image_of_mem p ma) (mem_image_of_mem p mb) ⟨by rw [ea]; exact h1.le, by rw [eb]; exact h2.le⟩
        obtain ⟨c, hc, e⟩ := this
        exact ⟨c, ⟨lt_of_le_of_ne hc.1 fun h => h1.ne (by rw [← ea, h, e]), lt_of_le_of_ne hc.2 fun h => h2.ne' (by rw [← eb, ← h, e])⟩, e⟩
    constructor
    · intro h1 h2
      obtain ⟨c, hc, e⟩ := zero (Or.inl ⟨h1, h2⟩)
      have hc' := Ioo_subset_Icc_self hc
      have hanti : StrictAntiOn p (Icc a b) := by
        rcases hp with hp | hp
        · exact hp
        · have := hp ma mb hab; rw [ea, eb] at this; linarith
      refine ⟨c, hc, up (Icc_subset_Icc_right hc.2.le) fun s hs => ?_, down (Icc_subset_Icc_left hc.1.le) fun s hs => ?_⟩
      · rw [← e]; exact hanti ⟨hs.1.le, hs.2.le.trans hc.2.le⟩ hc' hs.2
      · rw [← e]; exact hanti hc' ⟨hc.1.le.trans hs.1.le, hs.2.le⟩ hs.1
    · intro hn s hs
      rcases lt_or_gt_of_ne h0 with g1 | g1 <;> rcases lt_or_gt_of_ne h0' with g2 | g2
      · refine none_of_mono hs (Or.inr (down le_rfl fun x hx => ?_))
        have hx' := Ioo_subset_Icc_self hx
        rcases hp with hp | hp
        · exact (hp ma hx' hx.1).trans (by rw [ea]; exact g1)
        · exact (hp hx' mb hx.2).trans (by rw [eb]; exact g2)
      · -- a low place inside: `P` falls and then rises
        obtain ⟨c, hc, e⟩ := zero (Or.inr ⟨g1, g2⟩)
        have hc' := Ioo_subset_Icc_self hc
        have hmono : StrictMonoOn p (Icc a b) := by
          rcases hp with hp | hp
          · have := hp ma mb hab; rw [ea, eb] at this; linarith
          · exact hp
        have d1 := down (Icc_subset_Icc_right hc.2.le) fun x hx => (by rw [← e]; exact hmono ⟨hx.1.le, hx.2.le.trans hc.2.le⟩ hc' hx.2 : p x < 0)
        have d2 := up (Icc_subset_Icc_left hc.1.le) fun x hx => (by rw [← e]; exact hmono hc' ⟨hc.1.le.trans hx.1.le, hx.2.le⟩ hx.1 : 0 < p x)
        rcases lt_trichotomy s c with h | rfl | h
        · exact none_of_mono ⟨hs.1, h⟩ (Or.inr d1)
        · intro hl
          obtain ⟨x, h1, h2, h3⟩ := ((hl.filter_mono (nhdsWithin_le_nhds (s := Ioi s))).and (Ioo_mem_nhdsGT hs.2)).exists
          exact absurd h1 (not_le.mpr (d2 (left_mem_Icc.mpr hs.2.le) ⟨h2.le, h3.le⟩ h2))
        · exact none_of_mono ⟨h, hs.2⟩ (Or.inl d2)
      · exact absurd ⟨g1, g2⟩ hn
      · refine none_of_mono hs (Or.inl (up le_rfl fun x hx => ?_))
        have hx' := Ioo_subset_Icc_self hx
        rcases hp with hp | hp
        · exact lt_trans (by rw [eb]; exact g2) (hp hx' mb hx.2)
        · exact lt_trans (by rw [ea]; exact g1) (hp ma hx' hx.1)

/-- At an end of a stretch from which `P` rises into it, or up to which it falls, there are higher places next to it inside the stretch. -/
lemma settled_ends {P : ℝ → ℝ} {a b σ σ' : ℝ} (hab : a < b) (h : Settled P a b σ σ') :
    (0 < σ → ∃ᶠ x in 𝓝 a, P a < P x) ∧ (σ' < 0 → ∃ᶠ x in 𝓝 b, P b < P x) := by
  have ma : a ∈ Icc a b := left_mem_Icc.mpr hab.le
  have mb : b ∈ Icc a b := right_mem_Icc.mpr hab.le
  have right (h : ∀ᶠ x in 𝓝[>] a, P a < P x) : ∃ᶠ x in 𝓝 a, P a < P x := h.frequently.filter_mono nhdsWithin_le_nhds
  have left (h : ∀ᶠ x in 𝓝[<] b, P b < P x) : ∃ᶠ x in 𝓝 b, P b < P x := h.frequently.filter_mono nhdsWithin_le_nhds
  cases h with
  | rises h1 h2 hm =>
    refine ⟨fun _ => right ?_, fun h => absurd h2 (not_lt.mpr h.le)⟩
    filter_upwards [Ioo_mem_nhdsGT hab] with x hx using hm ma (Ioo_subset_Icc_self hx) hx.1
  | falls h1 h2 hm =>
    refine ⟨fun h => absurd h1 (not_lt.mpr h.le), fun _ => left ?_⟩
    filter_upwards [Ioo_mem_nhdsLT hab] with x hx using hm (Ioo_subset_Icc_self hx) mb hx.2
  | bends p hd ea eb hp =>
    refine ⟨fun h1 => right ?_, fun h1 => left ?_⟩
    · have d : HasDerivWithinAt P (p a) (Ioi a) a := (hd a ma).mono_of_mem_nhdsWithin (Icc_mem_nhdsGT hab)
      have t := (hasDerivWithinAt_iff_tendsto_slope' (fun h => lt_irrefl a h)).mp d
      filter_upwards [t.eventually (lt_mem_nhds (by rw [ea]; exact h1)), self_mem_nhdsWithin] with x h2 h3
      rw [slope_def_field, lt_div_iff₀ (sub_pos.mpr h3), zero_mul] at h2; linarith
    · have d : HasDerivWithinAt P (p b) (Iio b) b := (hd b mb).mono_of_mem_nhdsWithin (Icc_mem_nhdsLT hab)
      have t := (hasDerivWithinAt_iff_tendsto_slope' (fun h => lt_irrefl b h)).mp d
      filter_upwards [t.eventually (gt_mem_nhds (by rw [eb]; exact h1)), self_mem_nhdsWithin] with x h2 h3
      rw [slope_def_field, div_lt_iff_of_neg (sub_neg.mpr h3), zero_mul] at h2; linarith

/-- **Theorem 11** of offsets_mixtures.rst: every peak is known. The range from `a 0` to `a n` is cut into settled stretches at places
where the slope of `P` has the sign of `σ i`, from both sides (it need not have one slope there, as where a running unit is passed), none of them 0. Then a place inside the range is a local maximum exactly if it is the one top of a
stretch with `σ i > 0 > σ (i + 1)`; and each such stretch has exactly one. -/
theorem every_peak_known {P : ℝ → ℝ} {n : ℕ} {a σ : ℕ → ℝ} (ha : ∀ i < n, a i < a (i + 1))
    (hσ : ∀ i ≤ n, σ i ≠ 0)
    (hcell : ∀ i < n, Settled P (a i) (a (i + 1)) (σ i) (σ (i + 1))) :
    (∀ s ∈ Ioo (a 0) (a n), IsLocalMax P s → ∃ i < n, 0 < σ i ∧ σ (i + 1) < 0 ∧ s ∈ Ioo (a i) (a (i + 1))) ∧
      ∀ i < n, 0 < σ i → σ (i + 1) < 0 → ∃! c, c ∈ Ioo (a i) (a (i + 1)) ∧ IsLocalMax P c := by
  constructor
  · intro s hs hl
    -- the stretch of `s`
    have hex : ∃ i, i < n ∧ s ∈ Ioc (a i) (a (i + 1)) := by
      have h1 : ∃ i, s ≤ a i := ⟨n, hs.2.le⟩
      classical
      set j := Nat.find h1 with hj
      have h2 : s ≤ a j := Nat.find_spec h1
      have h3 : 0 < j := by
        rcases Nat.eq_zero_or_pos j with h0 | h0
        · rw [h0] at h2; exact absurd hs.1 (not_lt.mpr h2)
        · exact h0
      have h4 : j ≤ n := Nat.find_min' h1 hs.2.le
      refine ⟨j - 1, by omega, ?_, by rwa [Nat.sub_add_cancel h3]⟩
      exact not_le.mp (Nat.find_min h1 (show j - 1 < j by omega))
    obtain ⟨i, hi, hs1, hs2⟩ := hex
    rcases hs2.eq_or_lt with he | hlt
    · -- at a joint one of the two stretches has higher places next to it
      have hin : i + 1 < n := by
        rcases Nat.lt_or_ge (i + 1) n with h | h
        · exact h
        · have : i + 1 = n := by omega
          rw [this] at he; exact absurd hs.2 (by rw [he]; exact lt_irrefl _)
      rw [he] at hl
      rcases lt_or_gt_of_ne (hσ (i + 1) hin.le) with h | h
      · obtain ⟨x, h1, h2⟩ := (((settled_ends (ha i hi) (hcell i hi)).2 h).and_eventually hl).exists
        exact absurd h1 (not_lt.mpr h2)
      · obtain ⟨x, h1, h2⟩ := (((settled_ends (ha (i + 1) hin) (hcell (i + 1) hin)).1 h).and_eventually hl).exists
        exact absurd h1 (not_lt.mpr h2)
    · by_contra hcon
      push Not at hcon
      refine (settled_tops (ha i hi) (hcell i hi) (hσ i hi.le) (hσ (i + 1) hi)).2 (fun ⟨h1, h2⟩ => ?_) s ⟨hs1, hlt⟩ hl
      exact hcon i hi h1 h2 ⟨hs1, hlt⟩
  · intro i hi h1 h2
    obtain ⟨c, hc, hup, hdown⟩ := (settled_tops (ha i hi) (hcell i hi) (hσ i hi.le) (hσ (i + 1) hi)).1 h1 h2
    refine ⟨c, ⟨hc, ?_⟩, fun c' ⟨hc', hl⟩ => ?_⟩
    · filter_upwards [Ioo_mem_nhds hc.1 hc.2] with x hx
      rcases le_total x c with h | h
      · exact hup.monotoneOn ⟨hx.1.le, h⟩ (right_mem_Icc.mpr hc.1.le) h
      · exact hdown.antitoneOn (left_mem_Icc.mpr hc.2.le) ⟨h, hx.2.le⟩ h
    · rcases lt_trichotomy c' c with h | h | h
      · obtain ⟨x, g1, g2, g3⟩ := ((hl.filter_mono (nhdsWithin_le_nhds (s := Ioi c'))).and (Ioo_mem_nhdsGT h)).exists
        exact absurd g1 (not_le.mpr (hup ⟨hc'.1.le, h.le⟩ ⟨hc'.1.le.trans g2.le, g3.le⟩ g2))
      · exact h
      · obtain ⟨x, g1, g2, g3⟩ := ((hl.filter_mono (nhdsWithin_le_nhds (s := Iio c'))).and (Ioo_mem_nhdsLT h)).exists
        exact absurd g1 (not_le.mpr (hdown ⟨g2.le, g3.le.trans hc'.2.le⟩ ⟨h.le, hc'.2.le⟩ g3))

/-- A place where the slope is `g` is at most `g² / (2 B)` below any other of a stretch on which `P` curves down by `B` or more. -/
lemma top_near {P p : ℝ → ℝ} {a b B : ℝ} (hB : 0 < B) (hd : ∀ s ∈ Icc a b, HasDerivWithinAt P (p s) (Icc a b) s)
    (hp : ∀ s ∈ Icc a b, ∃ p₂, HasDerivWithinAt p p₂ (Icc a b) s ∧ p₂ ≤ -B) {s c : ℝ} (hs : s ∈ Icc a b) (hc : c ∈ Icc a b) :
    P c ≤ P s + p s ^ 2 / (2 * B) := by
  -- `P x - p(s) (x - s) + B (x - s)² / 2` is concave and flat at `s`
  have hsub : interior (Icc a b) ⊆ Icc a b := interior_subset
  let g : ℝ → ℝ := fun x => P x - p s * (x - s) + B * (x - s) ^ 2 / 2
  let g' : ℝ → ℝ := fun x => p x - p s + B * (x - s)
  have hg : ∀ x ∈ Icc a b, HasDerivWithinAt g (g' x) (Icc a b) x := fun x hx => by
    have h1 := ((hasDerivWithinAt_id x (Icc a b)).sub_const s).const_mul (p s)
    have h2 := ((((hasDerivWithinAt_id x (Icc a b)).sub_const s).pow 2).const_mul B).div_const 2
    exact (((hd x hx).sub h1).add h2).congr_deriv (by simp only [g', id]; push_cast; ring)
  choose! p₂ hp1 hp2 using hp
  have hg' : AntitoneOn g' (Icc a b) := by
    refine antitoneOn_of_hasDerivWithinAt_nonpos (f' := fun x => p₂ x + B) (convex_Icc a b) (fun x hx => ?_) (fun x hx => ?_) fun x hx => ?_
    · exact (((hp1 x hx).continuousWithinAt.sub continuousWithinAt_const).add (by fun_prop))
    · have h2 := ((hasDerivWithinAt_id x (interior (Icc a b))).sub_const s).const_mul B
      exact ((((hp1 x (hsub hx)).mono hsub).sub_const (p s)).add h2).congr_deriv (by ring)
    · have := hp2 x (hsub hx); linarith
  have h0 : g' s = 0 := by simp [g']
  have hle : g c ≤ g s := by
    rcases le_total s c with h | h
    · refine antitoneOn_of_hasDerivWithinAt_nonpos (f' := g') (convex_Icc s c) (fun x hx => ?_) (fun x hx => ?_) (fun x hx => ?_)
        (left_mem_Icc.mpr h) (right_mem_Icc.mpr h) h
      · exact (hg x ⟨hs.1.trans hx.1, hx.2.trans hc.2⟩).continuousWithinAt.mono (Icc_subset_Icc hs.1 hc.2)
      · have hx := interior_subset hx
        exact (hg x ⟨hs.1.trans hx.1, hx.2.trans hc.2⟩).mono (interior_subset.trans (Icc_subset_Icc hs.1 hc.2))
      · have hx := interior_subset hx
        rw [← h0]; exact hg' hs ⟨hs.1.trans hx.1, hx.2.trans hc.2⟩ hx.1
    · refine monotoneOn_of_hasDerivWithinAt_nonneg (f' := g') (convex_Icc c s) (fun x hx => ?_) (fun x hx => ?_) (fun x hx => ?_)
        (left_mem_Icc.mpr h) (right_mem_Icc.mpr h) h
      · exact (hg x ⟨hc.1.trans hx.1, hx.2.trans hs.2⟩).continuousWithinAt.mono (Icc_subset_Icc hc.1 hs.2)
      · have hx := interior_subset hx
        exact (hg x ⟨hc.1.trans hx.1, hx.2.trans hs.2⟩).mono (interior_subset.trans (Icc_subset_Icc hc.1 hs.2))
      · have hx := interior_subset hx
        rw [← h0]; exact hg' ⟨hc.1.trans hx.1, hx.2.trans hs.2⟩ hs hx.2
  have h1 : p s * (c - s) - B * (c - s) ^ 2 / 2 ≤ p s ^ 2 / (2 * B) := by
    rw [le_div_iff₀ (by positivity)]
    nlinarith [sq_nonneg (p s - B * (c - s))]
  simp only [g, sub_self, mul_zero, sub_zero] at hle
  have h2 : B * 0 ^ 2 / 2 = 0 := by ring
  rw [h2] at hle
  linarith

/-- **Theorem 11** of offsets_mixtures.rst: the gap. For each stretch `j` of `J` with a peak take a place `s j` in it, with the slope
`g j` of `P`, the least curve down `B j`, and a height `Lj j` with `P (s j) ≤ Lj j + f j² / (2 m j)` (Theorem 8). Then the fit is below
any of the peaks by at most the largest of `Lj j + g j² / (2 B j) + f j² / (2 m j)`, less its own height. -/
theorem below_highest_peak {P p : ℝ → ℝ} {J : Type*} [Fintype J] [Nonempty J] {a b s g B f m Lj : J → ℝ} {fit : ℝ}
    (hB : ∀ j, 0 < B j) (hd : ∀ j, ∀ x ∈ Icc (a j) (b j), HasDerivWithinAt P (p x) (Icc (a j) (b j)) x)
    (hp : ∀ j, ∀ x ∈ Icc (a j) (b j), ∃ p₂, HasDerivWithinAt p p₂ (Icc (a j) (b j)) x ∧ p₂ ≤ -B j)
    (hs : ∀ j, s j ∈ Icc (a j) (b j)) (hg : ∀ j, |p (s j)| ≤ g j) (hL : ∀ j, P (s j) ≤ Lj j + f j ^ 2 / (2 * m j)) (j : J) {c : ℝ}
    (hc : c ∈ Icc (a j) (b j)) :
    P c - fit ≤ (Finset.univ.sup' Finset.univ_nonempty fun j => Lj j + g j ^ 2 / (2 * B j) + f j ^ 2 / (2 * m j)) - fit := by
  have h1 := top_near (hB j) (hd j) (hp j) (hs j) hc
  have h2 : p (s j) ^ 2 / (2 * B j) ≤ g j ^ 2 / (2 * B j) := by
    have := hB j
    refine div_le_div_of_nonneg_right ?_ (by positivity)
    rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) (hg j) 2
  have h3 := Finset.le_sup' (fun j => Lj j + g j ^ 2 / (2 * B j) + f j ^ 2 / (2 * m j)) (Finset.mem_univ j)
  linarith [hL j]

end Surpyval.OffsetsMixturesCover

#print axioms Surpyval.OffsetsMixturesCover.passed_unit
#print axioms Surpyval.OffsetsMixturesCover.passed_unit_rises
#print axioms Surpyval.OffsetsMixturesCover.corner_rises
#print axioms Surpyval.OffsetsMixturesCover.far_chart
#print axioms Surpyval.OffsetsMixturesCover.every_peak_known
#print axioms Surpyval.OffsetsMixturesCover.below_highest_peak
