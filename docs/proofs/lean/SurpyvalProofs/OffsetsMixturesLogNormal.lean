import SurpyvalProofs.OffsetsMixturesOffsetRows

/-!
# A LogNormal's peak without a search

The statements (1), (2) and (3) of the section of that name in `docs/proofs/offsets_mixtures.rst`, on which the solved
LogNormal with an offset rests. The data are those of Theorem 5, on failures, units still running at any age, units found
failed and intervals, with the weights as they are, and no one age explains every row.

(1) `lognormal_offset_one_best`: at each offset before the first failure there is one best `(μ, σ)`, and
`lognormal_best_moves`: it moves continuously with the offset.
(2) `lognormal_profile_slope`: the slope of the best log-likelihood in the offset is `S(γ)` at the best `(μ, σ)`, at every
offset, also one that passes the age of a running unit; `lognormal_level`: `∑ n r = 0` there; `lognormal_slope_near`: so
`1 / w` can be replaced by `1 / w - 1 / (x₁ - γ)`.
(3) `lognormal_peak_between`: where the best log-likelihood rises at one offset and falls at a later one, the likelihood has a
peak in all three parameters between them.
-/

open Real Set Filter Topology

namespace Surpyval.OffsetsMixturesLogNormal

open OffsetsMixturesNoBest OffsetsMixturesLaws OffsetsMixturesHeld OffsetsMixturesOffsetRows OffsetsMixturesProfile FirstPageRows
open Surpyval.LS (seenChance)

/-! ## At a held offset: the rows of the first page -/

section
variable (L : FirstPageLaw.Law)

/-- One age `t` explains the row: the unit can have failed at `t`. -/
def Explains (t : ℝ) (r : OffRow) : Prop :=
  match r.seen with
  | .failedAt x => x = t
  | .running x => x ≤ t
  | .failedBy x => t ≤ x
  | .failedBetween a b => a ≤ t ∧ t ≤ b

/-- The time of an age on the log scale; the offset and what is before it is the lower end. -/
noncomputable def logEnd (w : ℝ) : EReal := if w ≤ 0 then ⊥ else (log w : ℝ)

/-- A row with the offset held at `γ`, in the form of the first page. A unit last seen running by the offset says nothing
and is left out. -/
noncomputable def rowAt (γ : ℝ) (r : OffRow) : List TimeRow :=
  match r.seen with
  | .failedAt x => [⟨.at (log (x - γ)), r.n⟩]
  | .running x => if x - γ ≤ 0 then [] else [⟨.within (log (x - γ) : ℝ) ⊤, r.n⟩]
  | .failedBy x => [⟨.within ⊥ (log (x - γ) : ℝ), r.n⟩]
  | .failedBetween a b => [⟨.within (logEnd (a - γ)) (log (b - γ) : ℝ), r.n⟩]

noncomputable def rowsAt (γ : ℝ) (rows : List OffRow) : List TimeRow := rows.flatMap (rowAt γ)

/-- What the exact failures add that no parameter changes at a held offset. -/
noncomputable def ages (γ : ℝ) (r : OffRow) : ℝ :=
  match r.seen with
  | .failedAt x => r.n * log (x - γ)
  | _ => 0

variable {rows : List OffRow} {x₁ γ : ℝ}

lemma rowAt_value {r : OffRow} (hr : r.Fits x₁) (hγ : γ < x₁) (p : ℝ × ℝ) :
    rowVal L r γ p = ((rowAt γ r).map (TimeRow.value L p.1 p.2)).sum - ages γ r := by
  obtain ⟨seen, n⟩ := r
  obtain ⟨-, hr⟩ := hr
  cases seen with
  | failedAt x => simp only [rowVal, rowAt, ages, TimeRow.value, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]; ring
  | running x =>
    simp only [rowVal, rowAt, ages]
    split_ifs with h
    · simp [byAge, h]
    · simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, TimeRow.value, place_coe, place_top,
        FirstPageLaw.Law.chance, FirstPageLaw.Law.Fe_top, FirstPageLaw.Law.Fe_coe, byAge_of_pos L (not_le.mp h), add_zero, sub_zero]
  | failedBy x =>
    have hx : x₁ < x := hr
    have h : 0 < x - γ := by linarith
    simp only [rowVal, rowAt, ages, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, TimeRow.value, place_coe, place_bot,
      FirstPageLaw.Law.chance, FirstPageLaw.Law.Fe_bot, FirstPageLaw.Law.Fe_coe, byAge_of_pos L h, add_zero, sub_zero]
  | failedBetween a b =>
    have h : 0 < b - γ := by linarith [hr.2]
    have e : L.Fe (place p.1 p.2 (logEnd (a - γ))) = byAge L (a - γ) p := by
      unfold logEnd byAge
      split_ifs
      · simp
      · rw [place_coe, FirstPageLaw.Law.Fe_coe]
    simp only [rowVal, rowAt, ages, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, TimeRow.value, place_coe,
      FirstPageLaw.Law.chance, e, FirstPageLaw.Law.Fe_coe, byAge_of_pos L h, add_zero, sub_zero]

/-- With the offset held the log-likelihood is that of the first page on the rows `rowsAt γ`, less what the ages add. -/
lemma total_eq (hr : ∀ r ∈ rows, r.Fits x₁) (hγ : γ < x₁) (p : ℝ × ℝ) :
    total L rows γ p = ell L (rowsAt γ rows) p - (rows.map (ages γ)).sum := by
  induction rows with
  | nil => simp [total, ell, rowsAt]
  | cons r rs ih =>
    have h1 := ih fun r h => hr r (by simp [h])
    have h2 := rowAt_value L (hr r (by simp)) hγ p
    simp only [total, ell, rowsAt] at h1 ⊢
    simp only [List.map_cons, List.sum_cons, List.flatMap_cons, List.map_append, List.sum_append]
    rw [h1, h2]; ring

lemma rowsAt_legal (hr : ∀ r ∈ rows, r.Fits x₁) : ∀ row ∈ rowsAt γ rows, row.Legal := by
  intro row h
  obtain ⟨r, hrm, h⟩ := List.mem_flatMap.mp h
  obtain ⟨hn, hf⟩ := hr r hrm
  obtain ⟨seen, n⟩ := r
  cases seen with
  | failedAt x => simp only [rowAt, List.mem_singleton] at h; subst h; exact ⟨hn, trivial⟩
  | running x =>
    simp only [rowAt] at h
    split_ifs at h with hx
    · simp at h
    · simp only [List.mem_singleton] at h; subst h
      exact ⟨hn, EReal.coe_lt_top _, by simp⟩
  | failedBy x =>
    simp only [rowAt, List.mem_singleton] at h; subst h
    exact ⟨hn, EReal.bot_lt_coe _, by simp⟩
  | failedBetween a b =>
    simp only [rowAt, List.mem_singleton] at h; subst h
    refine ⟨hn, ?_, by simp⟩
    simp only [logEnd]
    split_ifs with ha
    · exact EReal.bot_lt_coe _
    · exact EReal.coe_lt_coe_iff.mpr (log_lt_log (not_le.mp ha) (by linarith [hf.1]))

/-- Whether one age explains every row does not hang on the offset. -/
lemma not_explained (hr : ∀ r ∈ rows, r.Fits x₁) (h1 : ∃ r ∈ rows, r.seen = .failedAt x₁) (hγ : γ < x₁)
    (hn : ¬∃ t, ∀ r ∈ rows, Explains t r) : ¬∃ t : ℝ, ∀ row ∈ rowsAt γ rows, row.Explained t := by
  rintro ⟨t, ht⟩
  refine hn ⟨x₁, fun r hrm => ?_⟩
  have hall (row : TimeRow) (h : row ∈ rowAt γ r) : row.Explained t := ht row (List.mem_flatMap.mpr ⟨r, hrm, h⟩)
  -- the first failure says what `t` is
  have hx : 0 < x₁ - γ := by linarith
  have e : t = log (x₁ - γ) := by
    obtain ⟨r₁, hm, hs⟩ := h1
    have : (⟨.at (log (x₁ - γ)), r₁.n⟩ : TimeRow) ∈ rowsAt γ rows := List.mem_flatMap.mpr ⟨r₁, hm, by simp [rowAt, hs]⟩
    exact (ht _ this).symm
  obtain ⟨hn', hf⟩ := hr r hrm
  obtain ⟨seen, n⟩ := r
  cases seen with
  | failedAt x =>
    have h := hall ⟨.at (log (x - γ)), n⟩ (by simp [rowAt])
    have h : log (x - γ) = t := h
    have hx' : x₁ ≤ x := hf
    have : x - γ = x₁ - γ := log_injOn_pos (show 0 < x - γ by linarith) hx (h.trans e)
    change x = x₁; linarith
  | running x =>
    change x ≤ x₁
    rcases le_or_gt (x - γ) 0 with h0 | h0
    · linarith
    · have h := hall ⟨.within (log (x - γ) : ℝ) ⊤, n⟩ (by simp [rowAt, not_le.mpr h0])
      have h : log (x - γ) ≤ t := EReal.coe_le_coe_iff.mp h.1
      rw [e, log_le_log_iff h0 hx] at h; linarith
  | failedBy x => exact le_of_lt hf
  | failedBetween a b =>
    refine ⟨?_, le_of_lt hf.2⟩
    rcases le_or_gt (a - γ) 0 with h0 | h0
    · linarith
    · have h := hall ⟨.within (logEnd (a - γ)) (log (b - γ) : ℝ), n⟩ (by simp [rowAt])
      have h := h.1
      rw [logEnd, ite_eq_right (not_le.mpr h0), EReal.coe_le_coe_iff, e, log_le_log_iff h0 hx] at h; linarith

/-- For any law of the first page: at each offset before the first failure there is one best `(a, b)`. -/
theorem offset_one_best (hr : ∀ r ∈ rows, r.Fits x₁) (h1 : ∃ r ∈ rows, r.seen = .failedAt x₁)
    (hn : ¬∃ t, ∀ r ∈ rows, Explains t r) : ∃ p : ℝ → ℝ × ℝ, OneBest (total L rows) (Iio x₁) half p := by
  have key : ∀ γ : ℝ, ∃ p : ℝ × ℝ, γ < x₁ → p ∈ half ∧ ∀ q ∈ half, q ≠ p → total L rows γ q < total L rows γ p := by
    intro γ
    rcases le_or_gt x₁ γ with h | hγ
    · exact ⟨0, fun h' => absurd h' (not_lt.mpr h)⟩
    · have hb : ∃ row ∈ rowsAt γ rows, row.Bounded := by
        obtain ⟨r₁, hm, hs⟩ := h1
        exact ⟨⟨.at (log (x₁ - γ)), r₁.n⟩, List.mem_flatMap.mpr ⟨r₁, hm, by simp [rowAt, hs]⟩, trivial⟩
      obtain ⟨p, ⟨hp, htop⟩, hone⟩ := (FirstPageExists.first_one_best_iff (L := L) (rowsAt_legal hr) hb).mpr
        (not_explained hr h1 hγ hn)
      refine ⟨p, fun _ => ⟨hp, fun q hq hne => ?_⟩⟩
      rw [total_eq L hr hγ, total_eq L hr hγ, sub_lt_sub_iff_right]
      refine lt_of_le_of_ne (htop q hq) fun he => hne ?_
      exact hone q ⟨hq, fun q' hq' => he ▸ htop q' hq'⟩
  choose p hp using key
  exact ⟨p, fun γ hγ => hp γ hγ⟩

lemma total_concave (hr : ∀ r ∈ rows, r.Fits x₁) (hγ : γ < x₁) : ConcaveOn ℝ half (total L rows γ) := by
  have h := (first_concave L (rowsAt_legal (γ := γ) hr)).add_const (-(rows.map (ages γ)).sum)
  exact h.congr fun p _ => by rw [total_eq L hr hγ, sub_eq_add_neg]; rfl

end

/-! ## The LogNormal -/

/-- The normal law. -/
noncomputable def N : FirstPageLaw.Law := stdLaw .normal

/-- The normal density falls faster than any power of the age. -/
lemma normal_quick : Quick N := by
  intro p₀ hp
  have hA := allArea_pos
  set A := |p₀.1| + 1 with hAdef
  set c := p₀.2 / 2 with hc
  have hc0 : 0 < c := half_pos hp
  refine ⟨exp (2 * A / c + 2 / c ^ 2) * (2 * p₀.2) / allArea, ?_⟩
  have h1 : ∀ᶠ p : ℝ × ℝ in 𝓝 p₀, c < p.2 := (continuous_snd.tendsto p₀).eventually (lt_mem_nhds (half_lt_self hp))
  have h2 : ∀ᶠ p : ℝ × ℝ in 𝓝 p₀, p.2 < 2 * p₀.2 := (continuous_snd.tendsto p₀).eventually (gt_mem_nhds (by linarith [show 0 < p₀.2 from hp]))
  have h3 : ∀ᶠ p : ℝ × ℝ in 𝓝 p₀, |p.1| < A := (continuous_fst.abs.tendsto p₀).eventually (gt_mem_nhds (by simp [hAdef]))
  filter_upwards [h1, h2, h3] with p a1 a2 a3 w hw
  have hp2 : 0 < p.2 := hc0.trans a1
  set z := p.2 * log w - p.1 with hz
  have e : N.φ z = exp (-z ^ 2 / 2) / allArea := stdLaw_φ .normal z
  -- `-2 log w` is at most `z² / 2` and a constant
  have hq : -2 * log w ≤ z ^ 2 / 2 + (2 * A / c + 2 / c ^ 2) := by
    have h4 : -2 * log w = 2 * (-z - p.1) / p.2 := by rw [hz]; field_simp; ring
    have h5 : -z - p.1 ≤ |z| + A := by linarith [neg_abs_le z, neg_abs_le p.1]
    have h6 : 2 * (-z - p.1) / p.2 ≤ 2 * (|z| + A) / c := by
      have : 0 ≤ |z| + A := by positivity
      calc 2 * (-z - p.1) / p.2 ≤ 2 * (|z| + A) / p.2 := by gcongr
        _ ≤ 2 * (|z| + A) / c := by gcongr
    have h7 : 2 * |z| / c ≤ z ^ 2 / 2 + 2 / c ^ 2 := by
      have := sq_nonneg (|z| - 2 / c)
      have h8 : (|z| - 2 / c) ^ 2 = z ^ 2 - 2 * (2 * |z| / c) + 2 * (2 / c ^ 2) := by
        rw [sub_sq, sq_abs]; field_simp <;> ring
      linarith
    rw [h4]
    have : 2 * (|z| + A) / c = 2 * |z| / c + 2 * A / c := by ring
    linarith
  have h9 : exp (-z ^ 2 / 2) ≤ exp (2 * A / c + 2 / c ^ 2) * w ^ 2 := by
    have : w ^ 2 = exp (2 * log w) := by rw [mul_comm, exp_mul, exp_log hw]; norm_cast
    rw [this, ← exp_add]; exact exp_le_exp.2 (by linarith)
  rw [e, div_mul_eq_mul_div, div_div, div_le_iff₀ (mul_pos hA hw)]
  have h10 : exp (-z ^ 2 / 2) * p.2 ≤ exp (2 * A / c + 2 / c ^ 2) * w ^ 2 * (2 * p₀.2) :=
    mul_le_mul h9 a2.le hp2.le (by positivity)
  refine h10.trans (le_of_eq ?_)
  field_simp

lemma normal_slope_continuous : Continuous N.h' := continuous_neg

variable {rows : List OffRow} {x₁ : ℝ}

/-- `total` is the log-likelihood of the package's LogNormal, with `a = μ / σ` and `b = 1 / σ`. -/
lemma lognormal_total (hr : ∀ r ∈ rows, r.Fits x₁) {γ : ℝ} (hγ : γ < x₁) {mu sigma : ℝ} (hs : 0 < sigma) :
    offLik (lognF mu sigma) (lognf mu sigma) rows γ = total N rows γ (mu / sigma, 1 / sigma) := by
  have hF (w : ℝ) : lognF mu sigma w = byAge N w (mu / sigma, 1 / sigma) := by
    unfold lognF byAge
    split_ifs with h
    · rfl
    · change _ = area _ / allArea
      congr 2; ring
  have hA := allArea_pos
  unfold offLik total
  congr 1
  refine List.map_congr_left fun r hrm => ?_
  obtain ⟨-, hf⟩ := hr r hrm
  obtain ⟨seen, n⟩ := r
  cases seen with
  | failedAt x =>
    have hx : x₁ ≤ x := hf
    have hw : 0 < x - γ := by linarith
    have e : 1 / sigma * log (x - γ) - mu / sigma = (log (x - γ) - mu) / sigma := by ring
    have hh : N.h ((log (x - γ) - mu) / sigma) = log (bell ((log (x - γ) - mu) / sigma) / allArea) := rfl
    simp only [seenChance, rowVal, e, hh, lognf, ite_eq_right (not_le.mpr hw)]
    have hb := bell_pos ((log (x - γ) - mu) / sigma)
    rw [log_div hb.ne' (by positivity), log_div hb.ne' hA.ne', log_mul (by positivity) hA.ne', log_mul hs.ne' hw.ne', one_div, log_inv]
    ring
  | running x => simp only [seenChance, rowVal, hF]
  | failedBy x => simp only [seenChance, rowVal, hF]
  | failedBetween a b => simp only [seenChance, rowVal, hF]

/-- `r` of the page for each kind of row and `w` its age from the offset, put together: the sum over the ends of the row of
`r / w`. -/
noncomputable def ends (mu sigma γ : ℝ) (r : OffRow) (g : ℝ → ℝ) : ℝ :=
  let z := fun x => (log (x - γ) - mu) / sigma
  let P := fun x => lognF mu sigma (x - γ)
  let phi := fun x => if x - γ ≤ 0 then 0 else bell (z x) / allArea
  match r.seen with
  | .failedAt x => z x * g x
  | .running x => phi x / (1 - P x) * g x
  | .failedBy x => -phi x / P x * g x
  | .failedBetween a b => phi a / (P b - P a) * g a - phi b / (P b - P a) * g b

/-- `n / w` of a failure, and 0 for any other row. -/
noncomputable def early (γ : ℝ) (r : OffRow) : ℝ :=
  match r.seen with
  | .failedAt x => 1 / (x - γ)
  | _ => 0

/-- `S(γ)` of the page: the slope of the log-likelihood in the offset with `μ` and `σ` held. -/
noncomputable def pageSlope (rows : List OffRow) (γ mu sigma : ℝ) : ℝ :=
  (rows.map fun r => r.n * early γ r).sum + 1 / sigma * (rows.map fun r => r.n * ends mu sigma γ r fun x => 1 / (x - γ)).sum

lemma pageSlope_is (rows : List OffRow) (γ : ℝ) (mu sigma : ℝ) :
    pageSlope rows γ mu sigma = totalSlope N rows γ (mu / sigma, 1 / sigma) := by
  have hF (w : ℝ) : lognF mu sigma w = byAge N w (mu / sigma, 1 / sigma) := by
    unfold lognF byAge
    split_ifs with h
    · rfl
    · change _ = area _ / allArea
      congr 2; ring
  have hf (x : ℝ) : (if x - γ ≤ 0 then 0 else bell ((log (x - γ) - mu) / sigma) / allArea) * (1 / (x - γ)) * (1 / sigma) =
      atAge N (x - γ) (mu / sigma, 1 / sigma) := by
    unfold atAge
    split_ifs with h
    · simp
    · have e : 1 / sigma * log (x - γ) - mu / sigma = (log (x - γ) - mu) / sigma := by ring
      have : N.φ ((log (x - γ) - mu) / sigma) = bell ((log (x - γ) - mu) / sigma) / allArea := stdLaw_φ .normal _
      simp only [e, this]; ring
  unfold pageSlope totalSlope
  induction rows with
  | nil => simp
  | cons r rs ih =>
    simp only [List.map_cons, List.sum_cons]
    rw [← ih]
    have : r.n * early γ r + 1 / sigma * (r.n * ends mu sigma γ r fun x => 1 / (x - γ)) = rowSlope N r γ (mu / sigma, 1 / sigma) := by
      obtain ⟨seen, n⟩ := r
      cases seen with
      | failedAt x =>
        have e : N.h' (1 / sigma * log (x - γ) - mu / sigma) = -((log (x - γ) - mu) / sigma) := by
          change -(1 / sigma * log (x - γ) - mu / sigma) = _; ring
        simp only [early, ends, rowSlope, e]; ring
      | running x => simp only [early, ends, rowSlope, ← hF, ← hf]; ring
      | failedBy x => simp only [early, ends, rowSlope, ← hF, ← hf]; ring
      | failedBetween a b => simp only [early, ends, rowSlope, ← hF, ← hf]; ring
    rw [← this]; ring

/-- The best log-likelihood of the LogNormal at the offset `γ` is at `(m, s)`, and nowhere else. -/
def BestAt (rows : List OffRow) (γ : ℝ) (q : ℝ × ℝ) : Prop :=
  0 < q.2 ∧ ∀ mu sigma, 0 < sigma → (mu, sigma) ≠ q →
    offLik (lognF mu sigma) (lognf mu sigma) rows γ < offLik (lognF q.1 q.2) (lognf q.1 q.2) rows γ

lemma best_of_oneBest (hr : ∀ r ∈ rows, r.Fits x₁) {p : ℝ → ℝ × ℝ} (hp : OneBest (total N rows) (Iio x₁) half p) {γ : ℝ}
    (hγ : γ < x₁) : BestAt rows γ ((p γ).1 / (p γ).2, 1 / (p γ).2) := by
  obtain ⟨hb, h⟩ := hp γ hγ
  have hb : 0 < (p γ).2 := hb
  refine ⟨one_div_pos.mpr hb, fun mu sigma hs hne => ?_⟩
  have e : ((p γ).1 / (p γ).2 / (1 / (p γ).2), 1 / (1 / (p γ).2)) = p γ := by ext <;> simp [hb.ne']
  rw [lognormal_total hr hγ hs, lognormal_total hr hγ (one_div_pos.mpr hb), e]
  refine h _ (one_div_pos.mpr hs) fun he => hne ?_
  rw [← he]; ext <;> simp [hs.ne']

/-- **Statement (1)** of "A LogNormal's peak without a search" in offsets_mixtures.rst. At each offset before the first failure
there is one best `(μ, σ)`; and it moves continuously with the offset. -/
theorem lognormal_offset_one_best (hr : ∀ r ∈ rows, r.Fits x₁) (h1 : ∃ r ∈ rows, r.seen = .failedAt x₁)
    (hn : ¬∃ t, ∀ r ∈ rows, Explains t r) :
    ∃ m s : ℝ → ℝ, (∀ γ < x₁, BestAt rows γ (m γ, s γ)) ∧ ContinuousOn m (Iio x₁) ∧ ContinuousOn s (Iio x₁) := by
  obtain ⟨p, hp⟩ := offset_one_best N hr h1 hn
  have hpc := best_moves isOpen_Iio isOpen_half (total_continuous N hr) (fun γ hγ => total_concave N hr hγ) hp
  have h0 : ∀ γ ∈ Iio x₁, (p γ).2 ≠ 0 := fun γ hγ => (show 0 < (p γ).2 from (hp γ hγ).1).ne'
  exact ⟨fun γ => (p γ).1 / (p γ).2, fun γ => 1 / (p γ).2, fun γ hγ => best_of_oneBest hr hp hγ,
    (continuous_fst.comp_continuousOn hpc).div (continuous_snd.comp_continuousOn hpc) h0,
    continuousOn_const.div (continuous_snd.comp_continuousOn hpc) h0⟩

/-- The two ways to name the best answers are one. -/
lemma oneBest_of_best (hr : ∀ r ∈ rows, r.Fits x₁) {m s : ℝ → ℝ} (h : ∀ γ < x₁, BestAt rows γ (m γ, s γ)) :
    OneBest (total N rows) (Iio x₁) half fun γ => (m γ / s γ, 1 / s γ) := by
  intro γ hγ
  obtain ⟨hs, hb⟩ := h γ hγ
  have hs : 0 < s γ := hs
  refine ⟨one_div_pos.mpr hs, fun q hq hne => ?_⟩
  have hq2 : 0 < q.2 := hq
  have := hb (q.1 / q.2) (1 / q.2) (one_div_pos.mpr hq2) fun he => hne (by
    have e1 : q.1 / q.2 = m γ := congrArg Prod.fst he
    have e2 : 1 / q.2 = s γ := congrArg Prod.snd he
    ext
    · simp only [← e1, ← e2]; field_simp
    · simp only [← e2]; simp)
  rw [lognormal_total hr hγ (one_div_pos.mpr hq2), lognormal_total hr hγ hs] at this
  have e : (q.1 / q.2 / (1 / q.2), 1 / (1 / q.2)) = q := by ext <;> simp [hq2.ne']
  rwa [e] at this

/-- **Statement (2)**: the slope of the best log-likelihood in the offset is `S` at the best `(μ, σ)`, at every offset before
the first failure. -/
theorem lognormal_profile_slope (hr : ∀ r ∈ rows, r.Fits x₁) {m s : ℝ → ℝ} (h : ∀ γ < x₁, BestAt rows γ (m γ, s γ)) {γ : ℝ}
    (hγ : γ < x₁) : HasDerivAt (fun γ => offLik (lognF (m γ) (s γ)) (lognf (m γ) (s γ)) rows γ)
      (pageSlope rows γ (m γ) (s γ)) γ := by
  have hp := oneBest_of_best hr h
  have hpc := best_moves isOpen_Iio isOpen_half (total_continuous N hr) (fun γ hγ => total_concave N hr hγ) hp
  have := offset_profile_value_slope isOpen_Iio isOpen_half (fun γ hγ p hp => total_slope normal_quick hr hγ hp)
    (totalSlope_continuous normal_quick normal_slope_continuous hr) hp hpc hγ
  rw [pageSlope_is]
  refine this.congr_of_eventuallyEq ?_
  filter_upwards [Iio_mem_nhds hγ] with x hx
  exact lognormal_total hr hx (h x hx).1

/-- **Statement (3)**: where the best log-likelihood rises at `γ₁` and falls at a later `γ₂`, both before the first failure,
some offset between them has the best one of that stretch, and it is a peak of the likelihood in the offset, `μ` and `σ`
together. -/
theorem lognormal_peak_between (hr : ∀ r ∈ rows, r.Fits x₁) {m s : ℝ → ℝ} (h : ∀ γ < x₁, BestAt rows γ (m γ, s γ)) {γ₁ γ₂ : ℝ}
    (h12 : γ₁ < γ₂) (h2x : γ₂ < x₁) (h1 : 0 < pageSlope rows γ₁ (m γ₁) (s γ₁)) (h2 : pageSlope rows γ₂ (m γ₂) (s γ₂) < 0) :
    ∃ γ ∈ Ioo γ₁ γ₂, (∀ x ∈ Icc γ₁ γ₂, offLik (lognF (m x) (s x)) (lognf (m x) (s x)) rows x ≤
        offLik (lognF (m γ) (s γ)) (lognf (m γ) (s γ)) rows γ) ∧
      IsLocalMax (fun q : ℝ × (ℝ × ℝ) => offLik (lognF q.2.1 q.2.2) (lognf q.2.1 q.2.2) rows q.1) (γ, (m γ, s γ)) := by
  have hp := oneBest_of_best hr h
  have hsub : Icc γ₁ γ₂ ⊆ Iio x₁ := fun x hx => lt_of_le_of_lt hx.2 h2x
  rw [pageSlope_is] at h1 h2
  obtain ⟨γ, hγ, htop, hloc⟩ := peak_between isOpen_Iio isOpen_half (total_continuous N hr) (fun γ hγ => total_concave N hr hγ)
    (fun γ hγ p hp => total_slope normal_quick hr hγ hp) (totalSlope_continuous normal_quick normal_slope_continuous hr) hp h12
    hsub h1 h2
  have hγx : γ < x₁ := hsub (Ioo_subset_Icc_self hγ)
  refine ⟨γ, hγ, fun x hx => ?_, ?_⟩
  · rw [lognormal_total hr (hsub hx) (h x (hsub hx)).1, lognormal_total hr hγx (h γ hγx).1]
    exact htop x hx
  · have hs : 0 < s γ := (h γ hγx).1
    have hc : ContinuousAt (fun q : ℝ × (ℝ × ℝ) => (q.1, (q.2.1 / q.2.2, 1 / q.2.2))) (γ, (m γ, s γ)) := by
      have h0 : ((γ, (m γ, s γ)) : ℝ × (ℝ × ℝ)).2.2 ≠ 0 := hs.ne'
      exact continuousAt_fst.prodMk (ContinuousAt.prodMk (ContinuousAt.div (by fun_prop) (by fun_prop) h0)
        (ContinuousAt.div (by fun_prop) (by fun_prop) h0))
    have h3 := hc.eventually hloc
    have h4 : ∀ᶠ q : ℝ × (ℝ × ℝ) in 𝓝 (γ, (m γ, s γ)), 0 < q.2.2 := (continuous_snd.snd.tendsto _).eventually (lt_mem_nhds hs)
    have h5 : ∀ᶠ q : ℝ × (ℝ × ℝ) in 𝓝 (γ, (m γ, s γ)), q.1 < x₁ := (continuous_fst.tendsto _).eventually (gt_mem_nhds hγx)
    filter_upwards [h3, h4, h5] with q a1 a2 a3
    rw [lognormal_total hr a3 a2, lognormal_total hr hγx hs]
    exact a1

/-! ## The sum of the `r` is 0 at the best answer -/

/-- What a row adds has, in `a`, the slope `r` (for an interval `p₁ - p₂`). -/
lemma row_slope_place {r : OffRow} (hr : r.Fits x₁) {γ : ℝ} (hγ : γ < x₁) {mu sigma : ℝ} (hs : 0 < sigma) :
    HasDerivAt (fun a => rowVal N r γ (a, 1 / sigma)) (r.n * ends mu sigma γ r fun _ => 1) (mu / sigma) := by
  have hF (w : ℝ) : lognF mu sigma w = byAge N w (mu / sigma, 1 / sigma) := by
    unfold lognF byAge
    split_ifs with h
    · rfl
    · change _ = area _ / allArea
      congr 2; ring
  have e (x : ℝ) : 1 / sigma * log (x - γ) - mu / sigma = (log (x - γ) - mu) / sigma := by ring
  have back (x : ℝ) : HasDerivAt (fun a => byAge N (x - γ) (a, 1 / sigma))
      (-(if x - γ ≤ 0 then 0 else bell ((log (x - γ) - mu) / sigma) / allArea)) (mu / sigma) := by
    unfold byAge
    split_ifs with h
    · simpa using hasDerivAt_const (mu / sigma) (0 : ℝ)
    · have h1 := (N.hasDeriv_F (1 / sigma * log (x - γ) - mu / sigma)).comp (mu / sigma)
        ((hasDerivAt_id (mu / sigma)).const_sub (1 / sigma * log (x - γ)))
      refine h1.congr_deriv ?_
      have : N.φ ((log (x - γ) - mu) / sigma) = bell ((log (x - γ) - mu) / sigma) / allArea := stdLaw_φ .normal _
      rw [e, this]; ring
  obtain ⟨seen, n⟩ := r
  obtain ⟨-, hr⟩ := hr
  have hb : (0 : ℝ) < 1 / sigma := one_div_pos.mpr hs
  refine HasDerivAt.const_mul n ?_
  cases seen with
  | failedAt x =>
    have h1 := ((N.slope (1 / sigma * log (x - γ) - mu / sigma)).comp (mu / sigma)
      ((hasDerivAt_id (mu / sigma)).const_sub (1 / sigma * log (x - γ)))).const_add (log (1 / sigma))
    refine (h1.sub_const (log (x - γ))).congr_deriv ?_
    have e' : N.h' (1 / sigma * log (x - γ) - mu / sigma) = -((log (x - γ) - mu) / sigma) := by
      change -(1 / sigma * log (x - γ) - mu / sigma) = _; ring
    simp only [ends, e']; ring
  | running x =>
    refine (((back x).const_sub 1).log (sub_pos.mpr (byAge_lt_one N _ _)).ne').congr_deriv ?_
    simp only [ends, hF]; ring
  | failedBy x =>
    have hx : x₁ < x := hr
    refine ((back x).log (byAge_pos N (by linarith) _).ne').congr_deriv ?_
    simp only [ends, hF]; ring
  | failedBetween a b =>
    have h1 : a - γ < b - γ := by linarith [hr.1]
    have h2 : 0 < b - γ := by linarith [hr.2]
    refine (((back b).sub (back a)).log (sub_pos.mpr (byAge_lt N h1 h2 hb)).ne').congr_deriv ?_
    simp only [ends, hF, Pi.sub_apply]; ring

/-- **Statement (2)**, its second half: at the best `(μ, σ)` the sum of the `n r` is 0. -/
theorem lognormal_level (hr : ∀ r ∈ rows, r.Fits x₁) {γ : ℝ} (hγ : γ < x₁) {q : ℝ × ℝ} (hq : BestAt rows γ q) :
    (rows.map fun r => r.n * ends q.1 q.2 γ r fun _ => 1).sum = 0 := by
  obtain ⟨hs, hb⟩ := hq
  have hsum : HasDerivAt (fun a => total N rows γ (a, 1 / q.2)) (rows.map fun r => r.n * ends q.1 q.2 γ r fun _ => 1).sum
      (q.1 / q.2) := by
    clear hb
    unfold total
    induction rows with
    | nil => simpa using hasDerivAt_const (q.1 / q.2) (0 : ℝ)
    | cons r rs ih =>
      simp only [List.map_cons, List.sum_cons]
      exact (row_slope_place (hr r (by simp)) hγ hs).add (ih fun r h => hr r (by simp [h]))
  refine IsLocalMax.hasDerivAt_eq_zero (Eventually.of_forall fun a => ?_) hsum
  have e : (a, 1 / q.2) = (a * q.2 / q.2, 1 / q.2) := by rw [mul_div_cancel_right₀ _ hs.ne']
  change total N rows γ (a, 1 / q.2) ≤ total N rows γ (q.1 / q.2, 1 / q.2)
  rw [e, ← lognormal_total hr hγ hs, ← lognormal_total hr hγ hs]
  rcases eq_or_ne ((a * q.2, q.2) : ℝ × ℝ) q with h | h
  · have : a * q.2 = q.1 := congrArg Prod.fst h
    rw [this]
  · exact (hb _ _ hs h).le

lemma ends_sub (mu sigma γ c : ℝ) (r : OffRow) (g : ℝ → ℝ) :
    (ends mu sigma γ r fun x => g x - c) = ends mu sigma γ r g - c * ends mu sigma γ r fun _ => 1 := by
  obtain ⟨seen, n⟩ := r
  cases seen <;> simp only [ends] <;> ring

/-- **Statement (2)**, as the fit computes it: there `1 / w` can be replaced by `1 / w - 1 / (x₁ - γ)` in the second sum of
`S`. -/
theorem lognormal_slope_near (hr : ∀ r ∈ rows, r.Fits x₁) {γ : ℝ} (hγ : γ < x₁) {q : ℝ × ℝ} (hq : BestAt rows γ q) :
    pageSlope rows γ q.1 q.2 = (rows.map fun r => r.n * early γ r).sum +
      1 / q.2 * (rows.map fun r => r.n * ends q.1 q.2 γ r fun x => 1 / (x - γ) - 1 / (x₁ - γ)).sum := by
  have h0 := lognormal_level hr hγ hq
  have h1 : (rows.map fun r => r.n * ends q.1 q.2 γ r fun x => 1 / (x - γ) - 1 / (x₁ - γ)).sum =
      (rows.map fun r => r.n * ends q.1 q.2 γ r fun x => 1 / (x - γ)).sum -
        1 / (x₁ - γ) * (rows.map fun r => r.n * ends q.1 q.2 γ r fun _ => 1).sum := by
    simp only [ends_sub]
    clear h0 hr hq
    induction rows with
    | nil => simp
    | cons r rs ih => simp only [List.map_cons, List.sum_cons, ih]; ring
  rw [h1, h0, mul_zero, sub_zero]; rfl

end Surpyval.OffsetsMixturesLogNormal

#print axioms Surpyval.OffsetsMixturesLogNormal.lognormal_offset_one_best
#print axioms Surpyval.OffsetsMixturesLogNormal.lognormal_profile_slope
#print axioms Surpyval.OffsetsMixturesLogNormal.lognormal_peak_between
#print axioms Surpyval.OffsetsMixturesLogNormal.lognormal_level
#print axioms Surpyval.OffsetsMixturesLogNormal.lognormal_slope_near
