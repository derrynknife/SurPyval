import SurpyvalProofs.FirstPageRows

/-!
# When there is a best answer: Theorem 2

The page "Proofs That a Fit Has a Solution", Theorem 2: with a failure at a known age, or a range with two finite ends, there is
a highest point exactly if no single time explains every row, and there is only one.
-/

open Real Set Filter Topology

namespace Surpyval.FirstPageExists

open FirstPageLaw FirstPageRows

variable (L : Law)

/-! ## `ℓ` is continuous -/

lemma continuous_Fe_place (e : EReal) : Continuous fun p : ℝ × ℝ => L.Fe (place p.1 p.2 e) := by
  induction e with
  | bot => simpa using continuous_const
  | top => simpa using continuous_const
  | coe y =>
    simp only [place_coe, Law.Fe_coe]
    exact L.continuous_F.comp (by fun_prop)

lemma chance_place_pos {l r : EReal} (h : l < r) {p : ℝ × ℝ} (hp : p ∈ half) :
    0 < L.chance (place p.1 p.2 l) (place p.1 p.2 r) := L.chance_pos (place_mono hp h)

lemma continuousOn_value {row : TimeRow} (h : row.Legal) : ContinuousOn (fun p : ℝ × ℝ => row.value L p.1 p.2) half := by
  obtain ⟨seen, n⟩ := row
  obtain ⟨-, h⟩ := h
  refine continuousOn_const.mul ?_
  cases seen with
  | «at» y =>
    exact (continuous_snd.continuousOn.log fun p hp => ne_of_gt hp).add
      (L.continuous_h.comp (by fun_prop : Continuous fun p : ℝ × ℝ => p.2 * y - p.1)).continuousOn
  | within l r =>
    exact ((continuous_Fe_place L r).sub (continuous_Fe_place L l)).continuousOn.log
      fun p hp => (chance_place_pos L h.1 hp).ne'

lemma continuousOn_ell {rows : List TimeRow} (h : ∀ row ∈ rows, row.Legal) : ContinuousOn (ell L rows) half := by
  have e : ell L rows = fun p => ∑ i : Fin rows.length, rows[i].value L p.1 p.2 := funext (ell_eq L rows)
  rw [e]
  exact continuousOn_finsetSum _ fun i _ => continuousOn_value L (h _ (List.getElem_mem _))

/-- What such rows give Theorem 1. -/
lemma spread_of_bounded {rows : List TimeRow} (h : ∀ row ∈ rows, row.Legal) (hb : ∃ row ∈ rows, row.Bounded) :
    Spread rows := by
  obtain ⟨⟨seen, n⟩, hm, hr⟩ := hb
  have hl := h _ hm
  cases seen with
  | «at» y => exact Or.inl ⟨_, hm, y, rfl⟩
  | within l r =>
    obtain ⟨-, hlr, -⟩ := hl
    obtain ⟨h1, h2⟩ := hr
    lift l to ℝ using ⟨ne_top_of_lt hlr, h1⟩
    lift r to ℝ using ⟨h2, ne_bot_of_gt hlr⟩
    exact Or.inr ⟨_, hm, _, hm, l, r, Or.inl rfl, Or.inr rfl, (EReal.coe_lt_coe_iff.mp hlr).ne⟩

/-! ## If one time explains every row -/

/-- The step to `(a + s t, b + s)` loses nothing, and gains in a row with an end, or a failure, that is not `t`, and in a
failure. -/
lemma step_value {row : TimeRow} (h : row.Legal) {t : ℝ} (he : row.Explained t) {p : ℝ × ℝ} (hp : p ∈ half) {s : ℝ}
    (hs : 0 < s) : row.value L p.1 p.2 ≤ row.value L (p.1 + s * t) (p.2 + s) ∧
      ((row.Exact ∨ ∃ e, row.EndAt e ∧ e ≠ t) → row.value L p.1 p.2 < row.value L (p.1 + s * t) (p.2 + s)) := by
  obtain ⟨a, b⟩ := p
  obtain ⟨seen, n⟩ := row
  obtain ⟨hn, h⟩ := h
  have hn : 0 < n := hn
  have hp : 0 < b := hp
  suffices H : ∀ u w : ℝ, u ≤ w → n * u ≤ n * w ∧ (u < w → n * u < n * w) by
    cases seen with
    | «at» y =>
      obtain rfl : y = t := he
      have : log b + L.h (b * y - a) < log (b + s) + L.h ((b + s) * y - (a + s * y)) := by
        rw [show (b + s) * y - (a + s * y) = b * y - a by ring]
        linarith [log_lt_log hp (show b < b + s by linarith)]
      exact ⟨(H _ _ this.le).1, fun _ => (H _ _ this.le).2 this⟩
    | within l r =>
      obtain ⟨hlr, -⟩ := h
      obtain ⟨h1, h2⟩ := he
      have hc := chance_place_pos L hlr (show ((a, b) : ℝ × ℝ) ∈ half from hp)
      have lo : place (a + s * t) (b + s) l ≤ place a b l ∧ (∀ e : ℝ, l = e → e ≠ t → place (a + s * t) (b + s) l < place a b l) := by
        induction l with
        | bot => exact ⟨le_rfl, fun e he => absurd he (by simp)⟩
        | top => exact absurd hlr not_top_lt
        | coe l =>
          have h1 : l ≤ t := EReal.coe_le_coe_iff.mp h1
          refine ⟨EReal.coe_le_coe_iff.mpr (by nlinarith), fun e he hne => ?_⟩
          rw [EReal.coe_eq_coe_iff] at he
          have : l < t := lt_of_le_of_ne h1 (he ▸ hne)
          exact EReal.coe_lt_coe_iff.mpr (by nlinarith)
      have up : place a b r ≤ place (a + s * t) (b + s) r ∧ (∀ e : ℝ, r = e → e ≠ t → place a b r < place (a + s * t) (b + s) r) := by
        induction r with
        | top => exact ⟨le_rfl, fun e he => absurd he (by simp)⟩
        | bot => exact absurd hlr not_lt_bot
        | coe r =>
          have h2 : t ≤ r := EReal.coe_le_coe_iff.mp h2
          refine ⟨EReal.coe_le_coe_iff.mpr (by nlinarith), fun e he hne => ?_⟩
          rw [EReal.coe_eq_coe_iff] at he
          have : t < r := lt_of_le_of_ne h2 (fun x => hne (he ▸ x.symm))
          exact EReal.coe_lt_coe_iff.mpr (by nlinarith)
      have m1 := L.Fe_mono.monotone lo.1
      have m2 := L.Fe_mono.monotone up.1
      have key : L.chance (place a b l) (place a b r) ≤ L.chance (place (a + s * t) (b + s) l) (place (a + s * t) (b + s) r) := by
        unfold Law.chance; linarith
      refine ⟨(H _ _ (log_le_log hc key)).1, fun hx => (H _ _ (log_le_log hc key)).2 (log_lt_log hc ?_)⟩
      rcases hx with ⟨y, hy⟩ | ⟨e, he | he, hne⟩
      · exact absurd hy (by simp)
      · have := L.Fe_mono (lo.2 e he hne)
        unfold Law.chance; linarith
      · have := L.Fe_mono (up.2 e he hne)
        unfold Law.chance; linarith
  intro u w huw
  exact ⟨mul_le_mul_of_nonneg_left huw hn.le, fun hlt => mul_lt_mul_of_pos_left hlt hn⟩

/-- If a time explains every row, and some row is a failure or has an end at another time, no point is the highest. -/
lemma none_if_explained {rows : List TimeRow} (h : ∀ row ∈ rows, row.Legal) {t : ℝ} (he : ∀ row ∈ rows, row.Explained t)
    (hx : ∃ row ∈ rows, row.Exact ∨ ∃ e, row.EndAt e ∧ e ≠ t) {p : ℝ × ℝ} (hp : p ∈ half) {s : ℝ} (hs : 0 < s) :
    ell L rows p < ell L rows (p.1 + s * t, p.2 + s) := by
  simp only [ell_eq]
  obtain ⟨row, hm, hx⟩ := hx
  obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hm
  exact Finset.sum_lt_sum
    (fun i _ => (step_value L (h _ (List.getElem_mem _)) (he _ (List.getElem_mem _)) hp hs).1)
    ⟨⟨i, hi⟩, Finset.mem_univ _, (step_value L (h _ (List.getElem_mem _)) (he _ (List.getElem_mem _)) hp hs).2 hx⟩

/-! ## What a row can add at most -/

/-- The constants of Lemma 2, with the log of what is before the `e`. -/
structure Tails (A B C : ℝ) : Prop where
  A_pos : 0 < A
  B_pos : 0 < B
  C_nonneg : 0 ≤ C
  log_dens : ∀ w, L.h w ≤ C - B * |w|
  dens : ∀ w, L.φ w ≤ A
  log_chance : ∀ (p q : EReal) (D : ℝ), 0 ≤ D → p < q → (∀ w : ℝ, p < w → (w : EReal) < q → D ≤ |w|) →
    log (L.chance p q) ≤ C - B * D

lemma exists_tails : ∃ A B C, Tails L A B C := by
  obtain ⟨A, B, hA, hB, h1, h2⟩ := L.law_tails
  have hAB : 0 < 2 * A / B := by positivity
  refine ⟨A, B, max |log A| |log (2 * A / B)|, hA, hB, le_max_of_le_left (abs_nonneg _), fun w => ?_, fun w => ?_, ?_⟩
  · have := log_le_log (L.φ_pos w) (h1 w)
    rw [log_mul hA.ne' (exp_pos _).ne', log_exp, Law.φ, log_exp] at this
    have := (le_abs_self (log A)).trans (le_max_left |log A| |log (2 * A / B)|)
    linarith
  · refine (h1 w).trans (mul_le_of_le_one_right hA.le (exp_le_one_iff.mpr ?_))
    have := mul_nonneg hB.le (abs_nonneg w)
    linarith
  · intro p q D hD hpq hw
    have := log_le_log (L.chance_pos hpq) (h2 p q D hD hpq hw)
    rw [log_mul hAB.ne' (exp_pos _).ne', log_exp] at this
    have := (le_abs_self (log (2 * A / B))).trans (le_max_right |log A| |log (2 * A / B)|)
    linarith

variable {L}

/-- A row whose times are all at least `D` from 0 on the line of the law. -/
def Far (D : ℝ) (p : ℝ × ℝ) (row : TimeRow) : Prop :=
  match row.seen with
  | .at y => D ≤ |p.2 * y - p.1|
  | .within l r => ∀ w : ℝ, place p.1 p.2 l < w → (w : EReal) < place p.1 p.2 r → D ≤ |w|

lemma value_far {A B C : ℝ} (T : Tails L A B C) {row : TimeRow} (h : row.Legal) {p : ℝ × ℝ} (hp : p ∈ half) {D : ℝ} (hD : 0 ≤ D)
    (hf : Far D p row) : row.value L p.1 p.2 ≤ row.n * (C + max 0 (log p.2) - B * D) := by
  obtain ⟨seen, n⟩ := row
  obtain ⟨hn, h⟩ := h
  refine mul_le_mul_of_nonneg_left ?_ (le_of_lt hn)
  have h0 := le_max_left 0 (log p.2)
  have h1 := le_max_right 0 (log p.2)
  cases seen with
  | «at» y =>
    have := T.log_dens (p.2 * y - p.1)
    have := mul_le_mul_of_nonneg_left (show D ≤ |p.2 * y - p.1| from hf) T.B_pos.le
    simp only; linarith
  | within l r =>
    have := T.log_chance _ _ D hD (place_mono hp h.1) hf
    simp only; linarith

lemma value_le {A B C : ℝ} (T : Tails L A B C) {row : TimeRow} (h : row.Legal) {p : ℝ × ℝ} (hp : p ∈ half) :
    row.value L p.1 p.2 ≤ row.n * (C + max 0 (log p.2)) := by
  have := value_far T h hp le_rfl (by unfold Far; split <;> intros <;> exact abs_nonneg _)
  simpa using this

/-- One row and what the others can add at most. -/
lemma ell_le {A B C : ℝ} (T : Tails L A B C) {rows : List TimeRow} (h : ∀ row ∈ rows, row.Legal) {row : TimeRow} (hm : row ∈ rows)
    {p : ℝ × ℝ} (hp : p ∈ half) :
    ell L rows p ≤ row.value L p.1 p.2 + (rows.map TimeRow.n).sum * (C + max 0 (log p.2)) := by
  have hC : 0 ≤ C + max 0 (log p.2) := add_nonneg T.C_nonneg (le_max_left _ _)
  obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hm
  rw [ell_eq, ← Fin.sum_univ_fun_getElem rows TimeRow.n, Finset.sum_mul,
    ← Finset.add_sum_erase _ _ (Finset.mem_univ (⟨i, hi⟩ : Fin rows.length))]
  refine add_le_add le_rfl ((Finset.sum_le_sum fun j _ => value_le T (h _ (List.getElem_mem _)) hp).trans ?_)
  exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.erase_subset _ _)
    fun j _ _ => mul_nonneg (h _ (List.getElem_mem _)).1.le hC

/-- A failure at a known age, or a range with two finite ends, when the law flattens. -/
lemma value_flat {A B C : ℝ} (T : Tails L A B C) {row : TimeRow} (h : row.Legal) (hb : row.Bounded) :
    ∃ K : ℝ, 0 < K ∧ ∀ p ∈ half, row.value L p.1 p.2 ≤ row.n * log (K * p.2) := by
  obtain ⟨seen, n⟩ := row
  obtain ⟨hn, h⟩ := h
  cases seen with
  | «at» y =>
    refine ⟨A, T.A_pos, fun p hp => mul_le_mul_of_nonneg_left ?_ (le_of_lt hn)⟩
    have := log_le_log (L.φ_pos (p.2 * y - p.1)) (T.dens _)
    rw [Law.φ, log_exp] at this
    rw [log_mul T.A_pos.ne' (ne_of_gt hp)]
    simp only; linarith
  | within l r =>
    obtain ⟨hlr, -⟩ := h
    obtain ⟨h1, h2⟩ := hb
    lift l to ℝ using ⟨ne_top_of_lt hlr, h1⟩
    lift r to ℝ using ⟨h2, ne_bot_of_gt hlr⟩
    have hlr' : l < r := EReal.coe_lt_coe_iff.mp hlr
    refine ⟨A * (r - l), mul_pos T.A_pos (sub_pos.mpr hlr'), fun p hp => mul_le_mul_of_nonneg_left ?_ (le_of_lt hn)⟩
    refine log_le_log (chance_place_pos L hlr hp) ?_
    have hp : 0 < p.2 := hp
    have hlt : p.2 * l - p.1 < p.2 * r - p.1 := by nlinarith
    obtain ⟨c, -, e⟩ := exists_hasDerivAt_eq_slope L.F L.φ hlt L.continuous_F.continuousOn fun x _ => L.hasDeriv_F x
    rw [eq_div_iff (by linarith)] at e
    simp only [Law.chance, place_coe, Law.Fe_coe]
    rw [← e]
    have := mul_le_mul_of_nonneg_right (T.dens c) (show 0 ≤ p.2 * r - p.1 - (p.2 * l - p.1) by linarith)
    linarith

/-! ## If no time does, `ℓ` falls without end on every way out -/

/-- A line beats a logarithm. -/
lemma line_beats_log {k K c : ℝ} (hk : 0 < k) (hK : 0 ≤ K) :
    Tendsto (fun b : ℝ => c + K * max 0 (log b) - k * b) atTop atBot := by
  have e : 0 < k / (2 * (K + 1)) := by positivity
  have h : ∀ᶠ b : ℝ in atTop, c + K * max 0 (log b) - k * b ≤ (c + K * |log (k / (2 * (K + 1)))|) - k / 2 * b := by
    filter_upwards [eventually_ge_atTop (1 : ℝ)] with b hb
    have h1 := log_le_sub_one_of_pos (mul_pos e (by linarith : 0 < b))
    rw [log_mul e.ne' (by linarith)] at h1
    have h2 := neg_abs_le (log (k / (2 * (K + 1))))
    rw [max_eq_right (log_nonneg hb)]
    have h3 : log b ≤ k / (2 * (K + 1)) * b + |log (k / (2 * (K + 1)))| := by linarith
    have h4 := mul_le_mul_of_nonneg_left h3 hK
    have h5 : K * (k / (2 * (K + 1)) * b) ≤ k / 2 * b := by
      have : K * (k / (2 * (K + 1))) ≤ k / 2 := by
        rw [mul_div_assoc', div_le_div_iff₀ (by positivity) (by norm_num)]; nlinarith
      nlinarith
    nlinarith
  refine tendsto_atBot_mono' _ h ?_
  exact tendsto_atBot_add_const_left _ _ (tendsto_neg_atTop_atBot.comp (tendsto_id.const_mul_atTop (by positivity : 0 < k / 2)))

/-- If one row falls far enough, the points are not all as high as `c`. -/
private lemma no_escape {A B C : ℝ} (T : Tails L A B C) {rows : List TimeRow} (h : ∀ row ∈ rows, row.Legal) {row : TimeRow}
    (hm : row ∈ rows) {w : ℕ → ℝ × ℝ} (hw : ∀ k, w k ∈ half) {c : ℝ} (hc : ∀ k, c ≤ ell L rows (w k)) {g : ℕ → ℝ}
    (hg : ∀ᶠ k in atTop, row.value L (w k).1 (w k).2 ≤ g k)
    (ht : Tendsto (fun k => g k + (rows.map TimeRow.n).sum * (C + max 0 (log (w k).2))) atTop atBot) : False := by
  obtain ⟨k, h1, h2⟩ := (hg.and (ht.eventually (eventually_lt_atBot c))).exists
  have := ell_le T h hm (hw k)
  linarith [hc k]

private lemma weights_nonneg {rows : List TimeRow} (h : ∀ row ∈ rows, row.Legal) : 0 ≤ (rows.map TimeRow.n).sum :=
  List.sum_nonneg fun x hx => by
    obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hx
    exact (h row hr).1.le

/-- A row with bounded times is far off when the law moves away. -/
private lemma far_of_bounded {row : TimeRow} (h : row.Legal) (hb : row.Bounded) :
    ∃ R : ℝ, 0 ≤ R ∧ ∀ p ∈ half, Far (|p.1| - p.2 * R) p row := by
  obtain ⟨seen, n⟩ := row
  obtain ⟨-, h⟩ := h
  cases seen with
  | «at» y =>
    refine ⟨|y|, abs_nonneg _, fun p hp => ?_⟩
    have := abs_sub_abs_le_abs_sub p.1 (p.2 * y)
    rw [abs_mul, abs_of_pos (show 0 < p.2 from hp), abs_sub_comm] at this
    exact this
  | within l r =>
    obtain ⟨hlr, -⟩ := h
    obtain ⟨h1, h2⟩ := hb
    lift l to ℝ using ⟨ne_top_of_lt hlr, h1⟩
    lift r to ℝ using ⟨h2, ne_bot_of_gt hlr⟩
    refine ⟨max |l| |r|, le_max_of_le_left (abs_nonneg _), fun p hp w hw1 hw2 => ?_⟩
    have hp : 0 < p.2 := hp
    have w1 : p.2 * l - p.1 < w := EReal.coe_lt_coe_iff.mp hw1
    have w2 : w < p.2 * r - p.1 := EReal.coe_lt_coe_iff.mp hw2
    have k1 := mul_le_mul_of_nonneg_left ((neg_abs_le l).trans' (neg_le_neg (le_max_left |l| |r|))) hp.le
    have k2 := mul_le_mul_of_nonneg_left ((le_abs_self r).trans (le_max_right |l| |r|)) hp.le
    rcases abs_cases p.1 with ⟨e, -⟩ | ⟨e, -⟩ <;> rw [e]
    · have := neg_abs_le w; linarith
    · have := le_abs_self w; linarith

/-- A row whose range does not hold `m` is far off when the law gathers at `m`. -/
private lemma far_of_gather {row : TimeRow} (h : row.Legal) {m : EReal}
    (hm : match row.seen with
      | .at y => (y : EReal) ≠ m
      | .within l r => m < l ∨ r < m) {w : ℕ → ℝ × ℝ} (hw : ∀ k, w k ∈ half)
    (ht : Tendsto (fun k => (((w k).1 / (w k).2 : ℝ) : EReal)) atTop (𝓝 m)) :
    ∃ δ : ℝ, 0 < δ ∧ ∀ᶠ k in atTop, Far (δ * (w k).2) (w k) row := by
  -- a gap above, and one below
  have above : ∀ l : EReal, m < l → ∃ d d' : ℝ, d < d' ∧ (d' : EReal) < l ∧ ∀ᶠ k in atTop, (w k).1 < d * (w k).2 := by
    intro l hl
    obtain ⟨d, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.mp hl
    obtain ⟨d', h3, h4⟩ := EReal.lt_iff_exists_real_btwn.mp h2
    refine ⟨d, d', EReal.coe_lt_coe_iff.mp h3, h4, ?_⟩
    filter_upwards [ht.eventually (gt_mem_nhds h1)] with k hk
    exact (div_lt_iff₀ (hw k)).mp (EReal.coe_lt_coe_iff.mp hk)
  have below : ∀ r : EReal, r < m → ∃ d d' : ℝ, d < d' ∧ r < (d : EReal) ∧ ∀ᶠ k in atTop, d' * (w k).2 < (w k).1 := by
    intro r hr
    obtain ⟨d', h1, h2⟩ := EReal.lt_iff_exists_real_btwn.mp hr
    obtain ⟨d, h3, h4⟩ := EReal.lt_iff_exists_real_btwn.mp h1
    refine ⟨d, d', EReal.coe_lt_coe_iff.mp h4, h3, ?_⟩
    filter_upwards [ht.eventually (lt_mem_nhds h2)] with k hk
    exact (lt_div_iff₀ (hw k)).mp (EReal.coe_lt_coe_iff.mp hk)
  obtain ⟨seen, n⟩ := row
  obtain ⟨-, h⟩ := h
  cases seen with
  | «at» y =>
    rcases lt_or_gt_of_ne hm with hy | hy
    · obtain ⟨d, d', hd, h1, h2⟩ := below _ hy
      have h1 : y < d := EReal.coe_lt_coe_iff.mp h1
      refine ⟨d' - d, sub_pos.mpr hd, ?_⟩
      filter_upwards [h2] with k hk
      have hp : 0 < (w k).2 := hw k
      have := neg_abs_le ((w k).2 * y - (w k).1)
      show _ ≤ |(w k).2 * y - (w k).1|
      nlinarith
    · obtain ⟨d, d', hd, h1, h2⟩ := above _ hy
      have h1 : d' < y := EReal.coe_lt_coe_iff.mp h1
      refine ⟨d' - d, sub_pos.mpr hd, ?_⟩
      filter_upwards [h2] with k hk
      have hp : 0 < (w k).2 := hw k
      have := le_abs_self ((w k).2 * y - (w k).1)
      show _ ≤ |(w k).2 * y - (w k).1|
      nlinarith
  | within l r =>
    rcases hm with hy | hy
    · obtain ⟨d, d', hd, h1, h2⟩ := above _ hy
      refine ⟨d' - d, sub_pos.mpr hd, ?_⟩
      filter_upwards [h2] with k hk u hu _
      have hp : 0 < (w k).2 := hw k
      have := (place_mono (a := (w k).1) hp h1).trans hu
      have : (w k).2 * d' - (w k).1 < u := EReal.coe_lt_coe_iff.mp this
      have := le_abs_self u
      nlinarith
    · obtain ⟨d, d', hd, h1, h2⟩ := below _ hy
      refine ⟨d' - d, sub_pos.mpr hd, ?_⟩
      filter_upwards [h2] with k hk u _ hu
      have hp : 0 < (w k).2 := hw k
      have := hu.trans (place_mono (a := (w k).1) hp h1)
      have : u < (w k).2 * d - (w k).1 := EReal.coe_lt_coe_iff.mp this
      have := neg_abs_le u
      nlinarith

/-- The law gathers at a time that some row does not allow: then `ℓ` falls without end. -/
lemma no_gather {A B C : ℝ} (T : Tails L A B C) {rows : List TimeRow} (h : ∀ row ∈ rows, row.Legal) {m : EReal}
    (hr : ∃ row ∈ rows, match row.seen with
      | .at y => (y : EReal) ≠ m
      | .within l r => m < l ∨ r < m) {w : ℕ → ℝ × ℝ} (hw : ∀ k, w k ∈ half) {c : ℝ} (hc : ∀ k, c ≤ ell L rows (w k))
    (hb : Tendsto (fun k => (w k).2) atTop atTop)
    (ht : Tendsto (fun k => (((w k).1 / (w k).2 : ℝ) : EReal)) atTop (𝓝 m)) : False := by
  obtain ⟨row, hrow, hm⟩ := hr
  obtain ⟨δ, hδ, hf⟩ := far_of_gather (h row hrow) hm hw ht
  have hn := (h row hrow).1
  have hN := weights_nonneg h
  refine no_escape T h hrow hw hc (g := fun k => row.n * (C + max 0 (log (w k).2) - B * (δ * (w k).2))) ?_ ?_
  · filter_upwards [hf] with k hk
    exact value_far T (h row hrow) (hw k) (mul_nonneg hδ.le (le_of_lt (hw k))) hk
  · refine ((line_beats_log (k := row.n * B * δ) (K := row.n + (rows.map TimeRow.n).sum)
      (c := (row.n + (rows.map TimeRow.n).sum) * C) (mul_pos (mul_pos hn T.B_pos) hδ) (by positivity)).comp hb).congr fun k => ?_
    simp only [Function.comp]; ring

/-- **Theorem 2** of "Proofs That a Fit Has a Solution", the step on which its second half rests: if no time explains every row,
the points at which `ℓ` is at least `c` form a closed and bounded set, all of it at `b > 0`. -/
theorem first_level_compact {rows : List TimeRow} (h : ∀ row ∈ rows, row.Legal) (hb : ∃ row ∈ rows, row.Bounded)
    (hn : ¬∃ t : ℝ, ∀ row ∈ rows, row.Explained t) (c : ℝ) : IsCompact {p ∈ half | c ≤ ell L rows p} := by
  obtain ⟨A, B, C, T⟩ := exists_tails L
  obtain ⟨row, hrow, hbd⟩ := hb
  have hN := weights_nonneg h
  have hn0 := (h row hrow).1
  refine IsSeqCompact.isCompact fun u hu => ?_
  obtain ⟨⟨β, α, m⟩, -, ψ, hψ, ht⟩ := isCompact_univ.tendsto_subseq (x := fun k =>
    ((((u k).2 : ℝ) : EReal), (((u k).1 : ℝ) : EReal), (((u k).1 / (u k).2 : ℝ) : EReal))) fun _ => mem_univ _
  rw [nhds_prod_eq, nhds_prod_eq] at ht
  have t1 : Tendsto (fun k => (((u (ψ k)).2 : ℝ) : EReal)) atTop (𝓝 β) := tendsto_fst.comp ht
  have t2 : Tendsto (fun k => (((u (ψ k)).1 : ℝ) : EReal)) atTop (𝓝 α) := tendsto_fst.comp (tendsto_snd.comp ht)
  have t3 : Tendsto (fun k => (((u (ψ k)).1 / (u (ψ k)).2 : ℝ) : EReal)) atTop (𝓝 m) :=
    tendsto_snd.comp (tendsto_snd.comp ht)
  have hw : ∀ k, u (ψ k) ∈ half := fun k => (hu _).1
  have hc : ∀ k, c ≤ ell L rows (u (ψ k)) := fun k => (hu _).2
  have hβ : 0 ≤ β := ge_of_tendsto' t1 fun k => EReal.coe_nonneg.mpr (le_of_lt (hw k))
  induction β with
  | bot => exact absurd hβ (by simp)
  | top =>
    -- the law gathers at `m`
    exfalso
    refine no_gather T h (m := m) ?_ hw hc (EReal.tendsto_coe_nhds_top_iff.mp t1) t3
    induction m with
    | coe t =>
      by_contra! hall
      refine hn ⟨t, fun row' hr' => ?_⟩
      have := hall row' hr'
      obtain ⟨seen, n⟩ := row'
      cases seen with
      | «at» y => exact EReal.coe_eq_coe_iff.mp (not_not.mp this)
      | within l r => exact (not_or.mp this).imp not_lt.mp not_lt.mp
    | top =>
      refine ⟨row, hrow, ?_⟩
      obtain ⟨seen, n⟩ := row
      cases seen with
      | «at» y => exact EReal.coe_ne_top y
      | within l r => exact Or.inr (lt_top_iff_ne_top.mpr hbd.2)
    | bot =>
      refine ⟨row, hrow, ?_⟩
      obtain ⟨seen, n⟩ := row
      cases seen with
      | «at» y => exact EReal.coe_ne_bot y
      | within l r => exact Or.inl (bot_lt_iff_ne_bot.mpr hbd.1)
  | coe β =>
    have t1 : Tendsto (fun k => (u (ψ k)).2) atTop (𝓝 β) := EReal.tendsto_coe.mp t1
    have hβ : 0 ≤ β := EReal.coe_nonneg.mp hβ
    rcases hβ.eq_or_lt with rfl | hβ
    · -- the law flattens
      exfalso
      obtain ⟨K, hK, hv⟩ := value_flat T (h row hrow) hbd
      refine no_escape T h hrow hw hc (g := fun k => row.n * log (K * (u (ψ k)).2)) (Eventually.of_forall fun k => hv _ (hw k)) ?_
      have l1 : Tendsto (fun k => K * (u (ψ k)).2) atTop (𝓝[>] 0) := by
        refine tendsto_nhdsWithin_iff.mpr ⟨by simpa using t1.const_mul K, Eventually.of_forall fun k => mul_pos hK (hw k)⟩
      have l2 := (tendsto_log_nhdsGT_zero.comp l1).const_mul_atBot hn0
      refine (tendsto_atBot_add_const_right _ ((rows.map TimeRow.n).sum * C) l2).congr' ?_
      filter_upwards [t1.eventually (gt_mem_nhds zero_lt_one)] with k hk
      rw [max_eq_left (log_nonpos (le_of_lt (hw k)) hk.le), add_zero]; rfl
    · -- `b` stays
      have fin : ∀ s : Tendsto (fun k => |(u (ψ k)).1|) atTop atTop, False := by
        intro s
        obtain ⟨R, hR, hf⟩ := far_of_bounded (h row hrow) hbd
        have hD : Tendsto (fun k => |(u (ψ k)).1| - (u (ψ k)).2 * R) atTop atTop := by
          simpa [sub_eq_add_neg] using s.atTop_add (t1.mul_const R).neg
        have hlog : Tendsto (fun k => max 0 (log (u (ψ k)).2)) atTop (𝓝 (max 0 (log β))) :=
          tendsto_const_nhds.max (t1.log hβ.ne')
        refine no_escape T h hrow hw hc
          (g := fun k => row.n * (C + max 0 (log (u (ψ k)).2) - B * (|(u (ψ k)).1| - (u (ψ k)).2 * R))) ?_ ?_
        · filter_upwards [hD.eventually (eventually_ge_atTop 0)] with k hk
          exact value_far T (h row hrow) (hw k) hk (hf _ (hw k))
        · have a1 := (hD.const_mul_atTop (mul_pos hn0 T.B_pos))
          have a2 := ((hlog.const_add C).const_mul (row.n + (rows.map TimeRow.n).sum))
          refine (tendsto_neg_atTop_atBot.comp a1 |>.atBot_add a2).congr fun k => ?_
          simp only [Function.comp]; ring
      induction α with
      | top =>
        exact (fin (tendsto_abs_atTop_atTop.comp (EReal.tendsto_coe_nhds_top_iff.mp t2))).elim
      | bot =>
        exact (fin (tendsto_abs_atBot_atTop.comp (EReal.tendsto_coe_nhds_bot_iff.mp t2))).elim
      | coe α =>
        have t2 : Tendsto (fun k => (u (ψ k)).1) atTop (𝓝 α) := EReal.tendsto_coe.mp t2
        have t : Tendsto (u ∘ ψ) atTop (𝓝 (α, β)) := t2.prodMk_nhds t1
        have hin : ((α, β) : ℝ × ℝ) ∈ half := hβ
        refine ⟨(α, β), ⟨hin, ?_⟩, ψ, hψ, t⟩
        exact ge_of_tendsto' (((continuousOn_ell L h).continuousAt (isOpen_half.mem_nhds hin)).tendsto.comp t) hc

/-- **Theorem 2** of "Proofs That a Fit Has a Solution". Some row is a failure at a known age, or a range with two finite ends.
Then `ℓ` has a highest point exactly if no single time explains every row. -/
theorem first_best_iff {rows : List TimeRow} (h : ∀ row ∈ rows, row.Legal) (hb : ∃ row ∈ rows, row.Bounded) :
    (∃ p ∈ half, ∀ q ∈ half, ell L rows q ≤ ell L rows p) ↔ ¬∃ t : ℝ, ∀ row ∈ rows, row.Explained t := by
  constructor
  · rintro ⟨p, hp, htop⟩ ⟨t, ht⟩
    refine absurd (htop (p.1 + 1 * t, p.2 + 1) (show 0 < p.2 + 1 by linarith [show 0 < p.2 from hp]))
      (not_le.mpr (none_if_explained L h ht ?_ hp one_pos))
    obtain ⟨row, hm, hr⟩ := hb
    refine ⟨row, hm, ?_⟩
    have hl := h row hm
    obtain ⟨seen, n⟩ := row
    cases seen with
    | «at» y => exact Or.inl ⟨y, rfl⟩
    | within l r =>
      obtain ⟨-, hlr, -⟩ := hl
      obtain ⟨h1, h2⟩ := hr
      lift l to ℝ using ⟨ne_top_of_lt hlr, h1⟩
      lift r to ℝ using ⟨h2, ne_bot_of_gt hlr⟩
      have hlr := EReal.coe_lt_coe_iff.mp hlr
      rcases eq_or_ne l t with rfl | hne
      · exact Or.inr ⟨r, Or.inr rfl, hlr.ne'⟩
      · exact Or.inr ⟨l, Or.inl rfl, hne⟩
  · intro hn
    have h0 : ((0, 1) : ℝ × ℝ) ∈ half := show (0 : ℝ) < 1 from one_pos
    obtain ⟨p, ⟨hp, hpc⟩, hmax⟩ := (first_level_compact (L := L) h hb hn (ell L rows (0, 1))).exists_isMaxOn
      ⟨(0, 1), h0, le_rfl⟩ ((continuousOn_ell L h).mono fun p hp => hp.1)
    refine ⟨p, hp, fun q hq => ?_⟩
    rcases le_total (ell L rows (0, 1)) (ell L rows q) with hq' | hq'
    · exact hmax ⟨hq, hq'⟩
    · exact hq'.trans hpc

/-- **Theorem 2**, "there is only one": there is exactly one highest point if no time explains every row, and none if one does. -/
theorem first_one_best_iff {rows : List TimeRow} (h : ∀ row ∈ rows, row.Legal) (hb : ∃ row ∈ rows, row.Bounded) :
    (∃! p, p ∈ half ∧ ∀ q ∈ half, ell L rows q ≤ ell L rows p) ↔ ¬∃ t : ℝ, ∀ row ∈ rows, row.Explained t := by
  rw [← first_best_iff (L := L) h hb]
  constructor
  · rintro ⟨p, hp, -⟩
    exact ⟨p, hp⟩
  · rintro ⟨p, hp, ht⟩
    refine ⟨p, ⟨hp, ht⟩, fun q ⟨hq, hq'⟩ => ?_⟩
    by_contra hne
    have loc : IsLocalMax (ell L rows) p := by
      filter_upwards [isOpen_half.mem_nhds hp] with r hr using ht r hr
    exact absurd (hq' p hp) (not_le.mpr (first_only_peak L h (spread_of_bounded h hb) hp (Or.inl loc) q hq hne))

end Surpyval.FirstPageExists

#print axioms Surpyval.FirstPageExists.first_level_compact
#print axioms Surpyval.FirstPageExists.first_best_iff
#print axioms Surpyval.FirstPageExists.first_one_best_iff
