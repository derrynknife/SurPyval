import SurpyvalProofs.LateLastShape
import SurpyvalProofs.LateEnds
import SurpyvalProofs.LateSearch

/-!
# The cost of a Weibull with late entry

Theorem 3 of `docs/proofs/direct_method_its_cost.rst`: how many looks the search between two ends takes, and how many of Newton's steps come after it. The search and the ends are those of
`weibull_direct_late.rst` (`LateSearch.lean`, `LateEnds.lean`). What one look costs is in `DirectCostLateLook.lean`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.DirectCost

open Surpyval.LateLast

/-! ## Numbers -/

/-- The upper end: `c M ≤ 2 + log (K M / d)`, `d = M - a`, if `(c M - 1) e^(c M) - (c a - 1) e^(c a) = K ≥ 1`. -/
lemma upper_number {c M a K : ℝ} (hc : 0 < c) (ha : 0 ≤ a) (haM : a < M) (hK : 1 ≤ K) (h4 : psiOf (c * M) - psiOf (c * a) = K) :
    c * M ≤ 2 + log (K * M / (M - a)) := by
  have hM : 0 < M := ha.trans_lt haM
  have hd : 0 < M - a := by linarith
  have r1 : 1 ≤ K * M / (M - a) := by rw [le_div_iff₀ hd]; nlinarith
  by_cases h2 : c * M ≤ 2
  · linarith [log_nonneg r1]
  push Not at h2
  set v := c * M
  set w := min 1 (c * (M - a)) with hw
  have w0 : 0 < w := lt_min one_pos (mul_pos hc hd)
  have w1 : w ≤ 1 := min_le_left _ _
  have w2 : (M - a) / M ≤ w := by
    refine le_min ((div_le_one hM).mpr (by linarith)) ?_
    rw [div_le_iff₀ hM]
    have : c * (M - a) * M = v * (M - a) := by simp only [v]; ring
    rw [this]; nlinarith
  have k1 : psiOf (c * a) ≤ psiOf (v - w) := by
    have e : c * a ≤ v - w := by have : c * (M - a) = v - c * a := by simp only [v]; ring
                                 have := min_le_right 1 (c * (M - a)); linarith
    exact psiOf_up (Set.mem_Ici.mpr (by positivity)) (Set.mem_Ici.mpr (by linarith)) e
  have k2 : w * v * exp (v - w) ≤ psiOf v - psiOf (v - w) := by
    have e1 : exp v = exp (v - w) * exp w := by rw [← exp_add]; ring_nf
    have e2 := add_one_le_exp w
    unfold psiOf
    rw [e1]
    have : 0 ≤ (v - 1) * exp (v - w) * (exp w - (w + 1)) := mul_nonneg (mul_nonneg (by linarith) (exp_pos _).le) (by linarith)
    nlinarith
  have k3 : (M - a) / M * exp (v - 1) ≤ K := by
    calc (M - a) / M * exp (v - 1) ≤ w * exp (v - w) := mul_le_mul w2 (exp_le_exp.mpr (by linarith)) (exp_pos _).le w0.le
      _ ≤ w * v * exp (v - w) := by have := mul_pos w0 (exp_pos (v - w)); nlinarith
      _ ≤ K := by linarith
  have k4 : exp (v - 1) ≤ K * M / (M - a) := by
    rw [le_div_iff₀ hd]
    have := mul_le_mul_of_nonneg_right k3 hM.le
    have e : (M - a) / M * exp (v - 1) * M = exp (v - 1) * (M - a) := by field_simp
    linarith
  have := (le_log_iff_exp_le (by linarith)).mpr k4
  linarith

/-- There is such a `c`. -/
lemma upper_exists {M a K : ℝ} (ha : 0 ≤ a) (haM : a < M) (hK : 1 ≤ K) : ∃ c, 0 < c ∧ psiOf (c * M) - psiOf (c * a) = K := by
  have hM : 0 < M := ha.trans_lt haM
  have hd : 0 < M - a := by linarith
  have cont : Continuous fun c => psiOf (c * M) - psiOf (c * a) := by unfold psiOf; fun_prop
  set c1 := 1 / M + K / (M - a) with hc1
  have c0 : 0 < c1 := by positivity
  have big : K ≤ psiOf (c1 * M) - psiOf (c1 * a) := by
    have i1 : 1 ≤ c1 * M := by
      rw [hc1, add_mul, one_div, inv_mul_cancel₀ hM.ne']; have : 0 < K / (M - a) * M := by positivity
      linarith
    -- the function `v ↦ psiOf v` rises by at least `(v - u) v e^u`
    have k : (c1 * M - c1 * a) * (c1 * M) * exp (c1 * a) ≤ psiOf (c1 * M) - psiOf (c1 * a) := by
      have e1 : exp (c1 * M) = exp (c1 * a) * exp (c1 * M - c1 * a) := by rw [← exp_add]; ring_nf
      have e2 := add_one_le_exp (c1 * M - c1 * a)
      unfold psiOf
      rw [e1]
      have : 0 ≤ (c1 * M - 1) * exp (c1 * a) * (exp (c1 * M - c1 * a) - (c1 * M - c1 * a + 1)) := mul_nonneg (mul_nonneg (by linarith) (exp_pos _).le) (by linarith)
      nlinarith
    refine le_trans ?_ k
    have f1 : 1 ≤ exp (c1 * a) := one_le_exp (by positivity)
    have f2 : K ≤ c1 * M - c1 * a := by
      have : c1 * M - c1 * a = (M - a) / M + K := by rw [hc1]; field_simp
      rw [this]; linarith [div_pos hd hM]
    have f3 : K ≤ (c1 * M - c1 * a) * (c1 * M) := by nlinarith
    have := mul_le_mul f3 f1 zero_le_one (le_trans (by linarith) f3)
    linarith
  obtain ⟨c, hc, e⟩ := intermediate_value_Icc c0.le cont.continuousOn (show K ∈ Set.Icc _ _ from ⟨by simp; linarith, big⟩)
  refine ⟨c, lt_of_le_of_ne hc.1 fun h0 => ?_, e⟩
  rw [← h0] at e; simp at e; linarith

/-- The number of looks, units watched from the start: `ρ = R / M`, `T = N / n0`. -/
lemma looks_number_start {ρ S T X : ℝ} (hρ : 1 ≤ ρ) (hS : 2 ≤ S) (hT : 1 ≤ T) {L : ℝ} (hL : L ≤ log (1.17 * S * ρ * √T)) (hX : X ≤ (ρ * S + 6) * L / 0.214) :
    (2 * (⌈logb 2 (max 1 X)⌉₊ : ℝ) + 2) ≤ 13 + 2 * logb 2 ρ + 2 * logb 2 S + 2 * logb 2 (log (1.17 * S * ρ * √T)) := by
  have sT : 1 ≤ √T := by rw [Real.one_le_sqrt]; exact hT
  have p1 : 2 ≤ ρ * S := by nlinarith
  have p2 : 2 ≤ S * ρ * √T := by nlinarith
  set Λ := log (1.17 * S * ρ * √T) with hΛ
  have hΛ0 : 1 / 2 ≤ Λ := by
    have a1 : log 2 ≤ Λ := log_le_log (by norm_num) (by nlinarith)
    linarith [log_two_gt_d9]
  have hh : (⌈logb 2 (max 1 X)⌉₊ : ℝ) ≤ logb 2 (max 1 X) + 1 := (Nat.ceil_lt_add_one (logb_nonneg (by norm_num) (le_max_left _ _))).le
  have le : max 1 X ≤ 18.7 * (ρ * S * Λ) := by
    refine max_le (by nlinarith) (hX.trans ?_)
    rw [div_le_iff₀ (by norm_num)]
    have b1 : (ρ * S + 6) * L ≤ (ρ * S + 6) * Λ := mul_le_mul_of_nonneg_left hL (by linarith)
    have b2 : (ρ * S + 6) * Λ ≤ 4 * (ρ * S) * Λ := mul_le_mul_of_nonneg_right (by linarith) (by linarith)
    nlinarith [mul_pos (by linarith : 0 < ρ * S) (by linarith : 0 < Λ)]
  have lg : logb 2 (max 1 X) ≤ logb 2 18.7 + (logb 2 ρ + logb 2 S + logb 2 Λ) := by
    refine (logb_le_logb_of_le (by norm_num) (by positivity) le).trans (le_of_eq ?_)
    rw [logb_mul (by norm_num) (by positivity), logb_mul (by positivity) (by linarith), logb_mul (by linarith) (by linarith)]
  have n1 : 2 * logb 2 18.7 ≤ 9 := by
    have : 2 * logb 2 18.7 = logb 2 (18.7 ^ 2) := by rw [logb_pow]; norm_num
    rw [this, logb_le_iff_le_rpow (by norm_num) (by norm_num)]; norm_num
  linarith

/-- The same if all units entered late. -/
lemma looks_number_late {ρ S X : ℝ} (hρ : 1 ≤ ρ) (hS : 2 ≤ S) (hX : X ≤ 4.5 * (ρ * S)) :
    (2 * (⌈logb 2 (max 1 X)⌉₊ : ℝ) + 2) ≤ 9 + 2 * logb 2 ρ + 2 * logb 2 S := by
  have p1 : 2 ≤ ρ * S := by nlinarith
  have hh : (⌈logb 2 (max 1 X)⌉₊ : ℝ) ≤ logb 2 (max 1 X) + 1 := (Nat.ceil_lt_add_one (logb_nonneg (by norm_num) (le_max_left _ _))).le
  have lg : logb 2 (max 1 X) ≤ logb 2 4.5 + (logb 2 ρ + logb 2 S) := by
    refine (logb_le_logb_of_le (by norm_num) (by positivity) (max_le (by linarith) hX)).trans (le_of_eq ?_)
    rw [logb_mul (by norm_num) (by positivity), logb_mul (by linarith) (by linarith)]
  have n1 : 2 * logb 2 4.5 ≤ 5 := by
    have : 2 * logb 2 4.5 = logb 2 (4.5 ^ 2) := by rw [logb_pow]; norm_num
    rw [this, logb_le_iff_le_rpow (by norm_num) (by norm_num)]; norm_num
  linarith

/-- `2 ^ k ≥ X` for the whole number `k` that the search takes. -/
lemma enough_halvings (X : ℝ) : X ≤ 2 ^ ⌈logb 2 (max 1 X)⌉₊ := by
  have a1 : logb 2 (max 1 X) ≤ ⌈logb 2 (max 1 X)⌉₊ := Nat.le_ceil _
  rw [logb_le_iff_le_rpow (by norm_num) (by positivity), rpow_natCast] at a1
  exact (le_max_right _ _).trans a1

/-- The last steps: if `q` starts at 1/4 at most and is at most `0.73 q ^ 2` after each step, it is at most `ε` after this many. -/
lemma last_number {q : ℕ → ℝ} (h0 : 0 ≤ q 0) (h1 : q 0 ≤ 1 / 4) (hq : ∀ i, 0 ≤ q i → q i ≤ 1 / 4 → 0 ≤ q (i + 1) ∧ q (i + 1) ≤ 0.73 * q i ^ 2) {ε : ℝ} (hε : 0 < ε) :
    q ⌈logb 2 (max 1 (log (1.37 / ε) / 1.7))⌉₊ ≤ ε := by
  have all : ∀ i, 0 ≤ q i ∧ q i ≤ 1 / 4 ∧ 0.73 * q i ≤ 0.1825 ^ 2 ^ i := by
    intro i
    induction i with
    | zero => exact ⟨h0, h1, by norm_num; linarith⟩
    | succ i ih =>
      obtain ⟨a1, a2, a3⟩ := ih
      obtain ⟨b1, b2⟩ := hq i a1 a2
      refine ⟨b1, b2.trans (by nlinarith), ?_⟩
      have : (0.1825:ℝ) ^ 2 ^ (i + 1) = (0.1825 ^ 2 ^ i) ^ 2 := by rw [← pow_mul, pow_succ]
      rw [this]
      have := pow_le_pow_left₀ (by positivity) a3 2
      nlinarith
  set k := ⌈logb 2 (max 1 (log (1.37 / ε) / 1.7))⌉₊
  have k1 : log (1.37 / ε) / 1.7 ≤ 2 ^ k := enough_halvings _
  rw [div_le_iff₀ (by norm_num)] at k1
  have num : (1.7:ℝ) ≤ log (1 / 0.1825) := by
    rw [le_log_iff_exp_le (by norm_num)]
    refine le_of_pow_le_pow_left₀ (n := 10) (by norm_num) (by norm_num) ?_
    have : exp (1.7:ℝ) ^ 10 = exp 1 ^ 17 := by rw [← exp_natCast_mul, ← exp_natCast_mul]; norm_num
    rw [this]
    exact (pow_le_pow_left₀ (exp_pos _).le exp_one_lt_d9.le 17).trans (by norm_num)
  have k2 : (0.1825:ℝ) ^ 2 ^ k ≤ ε / 1.37 := by
    have a2 : (0.1825:ℝ) ^ 2 ^ k = exp (-((2:ℝ) ^ k * log (1 / 0.1825))) := by
      rw [← exp_log (show (0:ℝ) < 0.1825 by norm_num), ← exp_natCast_mul, exp_log (by norm_num), one_div, log_inv]; push_cast; ring_nf
    have a3 : log (1.37 / ε) = -log (ε / 1.37) := by rw [← log_inv, inv_div]
    rw [a2, ← le_log_iff_exp_le (by positivity)]
    have := mul_le_mul_of_nonneg_left num (show (0:ℝ) ≤ 2 ^ k by positivity)
    linarith
  have := (all k).2.2.trans k2
  rw [le_div_iff₀ (by norm_num)] at this
  nlinarith [(all k).1]

/-! ## The rows -/

section Rows

variable {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (hf : ∀ row ∈ rows, row.Followed) (hd : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x)

/-- The numbers of the page, on the log of the age: all finite entries and ends are between `al` and `L`, some unit ends at `L`, and `a`, counted from the failures' mean, is at least 0 and at least every entry of the
units that end at `L`, and is before `L`. So `R = L - al`, `M = L - meanLogAge rows`, and `d = M - a`. (The page takes the closest such numbers; any will do.) -/
structure Marks (rows : List Row) (al L a : ℝ) : Prop where
  within : Within rows al L
  top : ∃ row ∈ rows, row.l < row.last ∧ log row.last = L
  nonneg : 0 ≤ a
  entry : ∀ row ∈ rows, row.l < row.last → log row.last = L → row.l ≠ 0 → log row.l - meanLogAge rows ≤ a
  before : a < L - meanLogAge rows

/-- `S` of the page: `2 + log (N M / (n_M d))`. -/
noncomputable def lateS (rows : List Row) (L a : ℝ) : ℝ := 2 + log (unitsOf rows / unitsAt rows L * (L - meanLogAge rows) / (L - meanLogAge rows - a))

/-- `h` of the search, units watched from the start: `⌈log2 max(1, (R c + 6) log (c / l) / 0.214)⌉`. -/
noncomputable def halvingsStart (R c l : ℝ) : ℕ := ⌈logb 2 (max 1 ((R * c + 6) * (log c - log l) / 0.214))⌉₊
/-- And all late: `⌈log2 max(1, 4.5 R (c - l))⌉`. -/
noncomputable def halvingsLate (R c l : ℝ) : ℕ := ⌈logb 2 (max 1 (4.5 * R * (c - l)))⌉₊

/-- The lower end with units watched from the start. -/
noncomputable def lowerStart (rows : List Row) (al L : ℝ) : ℝ :=
  min (1 / (L - al)) (√(2 * unitsStart rows / (exp 1 * unitsOf rows)) / (L - meanLogAge rows))

include h in
lemma units_facts {al L a : ℝ} (E : Marks rows al L a) : 0 < unitsAt rows L ∧ unitsAt rows L ≤ unitsOf rows ∧ unitsStart rows ≤ unitsOf rows := by
  refine ⟨?_, List.sum_le_sum fun row hr => ?_, List.sum_le_sum fun row hr => ?_⟩
  · obtain ⟨row, hr, h1, h2⟩ := E.top
    have hn := (h row hr).1
    refine lt_of_lt_of_le hn ?_
    unfold unitsAt
    refine le_trans (le_of_eq (ite_eq_left ⟨h1, h2⟩).symm) (List.single_le_sum ?_ _ (List.mem_map.mpr ⟨row, hr, rfl⟩))
    intro y hy
    obtain ⟨row', hr', rfl⟩ := List.mem_map.mp hy
    split_ifs
    exacts [(h row' hr').1.le, le_rfl]
  · have hn := (h row hr).1.le
    split_ifs with h1 h2 h2
    exacts [le_rfl, absurd h1.1 h2, hn, le_rfl]
  · have hn := (h row hr).1.le
    split_ifs with h1 h2 h2
    exacts [le_rfl, absurd h1.1 h2, hn, le_rfl]

include h in
lemma unitsStart_pos (hf : ∀ row ∈ rows, row.Followed) (hs : SomeFromStart rows) : 0 < unitsStart rows := by
  obtain ⟨row, hr, h1, h2⟩ := hs
  obtain ⟨hn, -, -, hs', -⟩ := Row.ages (h row hr) (hf row hr)
  refine lt_of_lt_of_le hn ?_
  unfold unitsStart
  refine le_trans (le_of_eq (ite_eq_left ⟨hs'.mp h1, h2⟩).symm) (List.single_le_sum ?_ _ (List.mem_map.mpr ⟨row, hr, rfl⟩))
  intro y hy
  obtain ⟨row', hr', rfl⟩ := List.mem_map.mp hy
  split_ifs
  exacts [(h row' hr').1.le, le_rfl]

include h hf hd

/-- Data with a best shape have such numbers. -/
lemma marks_exist {a0 r : ℝ} (hbest : IsBest rows a0 r) : ∃ al L a, Marks rows al L a := by
  have hn : ¬OneAgeExplains rows := fun he => none_if_explained h hf hd he ⟨a0, r, hbest⟩
  obtain ⟨row0, hr0, hs0, hl0⟩ := watched_later h hf hd hn
  have fin : {row | row ∈ rows ∧ row.l < row.last}.Finite := (List.finite_toSet rows).subset fun _ h => h.1
  obtain ⟨top, ⟨ht, hts⟩, hmax⟩ := Set.exists_max_image {row | row ∈ rows ∧ row.l < row.last} (fun row => log row.last) fin
    ⟨row0, hr0, ((Row.ages (h row0 hr0) (hf row0 hr0)).2.2.2.1).mp hs0⟩
  have hM : meanLogAge rows < log top.last := hl0.trans_le (hmax row0 ⟨hr0, ((Row.ages (h row0 hr0) (hf row0 hr0)).2.2.2.1).mp hs0⟩)
  obtain ⟨al, M', -, hw⟩ := within_exists rows
  have entry : ∃ a, 0 ≤ a ∧ a < log top.last - meanLogAge rows ∧
      ∀ row ∈ rows, row.l < row.last → log row.last = log top.last → row.l ≠ 0 → log row.l - meanLogAge rows ≤ a := by
    have fin2 : {row | row ∈ rows ∧ row.l < row.last ∧ log row.last = log top.last ∧ row.l ≠ 0}.Finite := (List.finite_toSet rows).subset fun _ h => h.1
    rcases Set.eq_empty_or_nonempty {row | row ∈ rows ∧ row.l < row.last ∧ log row.last = log top.last ∧ row.l ≠ 0} with e | ne
    · exact ⟨0, le_rfl, by linarith, fun row h1 h2 h3 h4 => absurd (show row ∈ ({row | row ∈ rows ∧ row.l < row.last ∧ log row.last = log top.last ∧ row.l ≠ 0} : Set Row) from
        ⟨h1, h2, h3, h4⟩) (by rw [e]; exact fun h => h)⟩
    · obtain ⟨late, ⟨h1, h2, h3, h4⟩, hm⟩ := Set.exists_max_image _ (fun row => log row.l) fin2 ne
      refine ⟨max 0 (log late.l - meanLogAge rows), le_max_left _ _, max_lt (by linarith) ?_, fun row g1 g2 g3 g4 => ?_⟩
      · have hl : 0 < late.l := lt_of_le_of_ne (Row.ages (h late h1) (hf late h1)).2.1 (Ne.symm h4)
        have := log_lt_log hl h2
        rw [h3] at this; linarith
      · exact le_max_of_le_right (by linarith [hm row ⟨g1, g2, g3, g4⟩])
  obtain ⟨a, a0', a1, a2⟩ := entry
  exact ⟨al, log top.last, a, fun row hr hlt => ⟨hmax row ⟨hr, hlt⟩, (hw row hr hlt).2⟩, ⟨top, ht, hts, rfl⟩, a0', a2, a1⟩

/-- **The upper end**: `c M ≤ S`, and `b* ≤ c`. -/
theorem upper_end_small {a0 r : ℝ} (hbest : IsBest rows a0 r) {al L a c : ℝ} (E : Marks rows al L a) (hc : 0 < c)
    (h4 : psiOf (c * (L - meanLogAge rows)) - psiOf (c * a) = unitsOf rows / unitsAt rows L) : r ≤ c ∧ c * (L - meanLogAge rows) ≤ lateS rows L a := by
  obtain ⟨u1, u2, -⟩ := units_facts h E
  refine ⟨late_upper_end h hf hd hbest E.nonneg E.entry hc (by rw [h4]; field_simp; exact le_rfl), ?_⟩
  exact upper_number hc E.nonneg E.before ((one_le_div u1).mpr u2) h4

/-- **Theorem 3, units watched from the start: how many looks.** `c` is the root of (4), `l` the lower end, and the search is that of Theorem 4 of `weibull_direct_late.rst`, on the log of the shape: from any place
between the ends, with any proposals `P`. The look after `2 h + 1` others, the one with the number `2 h + 2`, has `q ≤ 1/4`, and that number is at most
`13 + 2 log2 (R / M) + 2 log2 S + 2 log2 log (1.17 S (R / M) √(N / n0))`. (That is for `J = 0`, the rule of Theorem 4 there. With that of Theorem 5, which the package has with `J = 10`, there are `J` more.) -/
theorem late_looks_start (hs : SomeFromStart rows) {a0 r : ℝ} (hbest : IsBest rows a0 r) {al L a c : ℝ} (E : Marks rows al L a) (hc : 0 < c)
    (h4 : psiOf (c * (L - meanLogAge rows)) - psiOf (c * a) = unitsOf rows / unitsAt rows L) {x0 : ℝ} (hx0 : x0 ∈ Set.Icc (log (lowerStart rows al L)) (log c)) (s : ℝ → ℝ) (J : ℕ) (P : ℕ → ℝ) :
    qStart rows al L (exp (hunt (fun x => lateF rows (exp x)) s J P (log (lowerStart rows al L)) (log c) x0 (2 * halvingsStart (L - al) c (lowerStart rows al L) + 1 + J)).x) ≤ 1 / 4 ∧
      (2 * (halvingsStart (L - al) c (lowerStart rows al L) : ℝ) + 2) ≤ 13 + 2 * logb 2 ((L - al) / (L - meanLogAge rows)) + 2 * logb 2 (lateS rows L a) +
        2 * logb 2 (log (1.17 * lateS rows L a * ((L - al) / (L - meanLogAge rows)) * √(unitsOf rows / unitsStart rows))) := by
  obtain ⟨u1, u2, u3⟩ := units_facts h E
  have u0 := unitsStart_pos h hf hs
  obtain ⟨m1, m2⟩ := mean_within h hf hd E.within
  obtain ⟨e1, e2⟩ := upper_end_small h hf hd hbest E hc h4
  have hM : 0 < L - meanLogAge rows := E.nonneg.trans_lt E.before
  have hR : 0 < L - al := by linarith
  have hN : 0 < unitsOf rows := u1.trans_le u2
  have hS : 2 ≤ lateS rows L a := by
    unfold lateS
    have hd' : 0 < L - meanLogAge rows - a := by linarith [E.before]
    have : 1 ≤ unitsOf rows / unitsAt rows L * (L - meanLogAge rows) / (L - meanLogAge rows - a) := by
      rw [le_div_iff₀ hd']
      have := (one_le_div u1).mpr u2
      nlinarith [E.nonneg]
    linarith [log_nonneg this]
  have hl0 : 0 < lowerStart rows al L := lt_min (by positivity) (by positivity)
  have hlr : lowerStart rows al L ≤ r := late_lower_end_page h hf hd hbest E.within hl0 (by linarith) (min_le_left _ _) (min_le_right _ _)
  have hρ : 1 ≤ (L - al) / (L - meanLogAge rows) := (one_le_div hM).mpr (by linarith)
  have hT : 1 ≤ unitsOf rows / unitsStart rows := (one_le_div u0).mpr u3
  constructor
  · have k := late_search_start h hf E.within hd (by linarith) hs hbest hl0 hlr e1 hx0 s J P (halvingsStart (L - al) c (lowerStart rows al L)) (enough_halvings _)
    exact k
  · set M := L - meanLogAge rows
    set R := L - al
    set S := lateS rows L a
    set T := unitsOf rows / unitsStart rows with hTd
    have sT : 1 ≤ √T := by rw [Real.one_le_sqrt]; exact hT
    have cR : c * R ≤ S * (R / M) := by
      have : c * R = c * M * (R / M) := by field_simp
      rw [this]; exact mul_le_mul_of_nonneg_right e2 (by positivity)
    have hρ0 : 0 < S * (R / M) := by positivity
    refine looks_number_start (L := log c - log (lowerStart rows al L)) hρ hS hT ?_ ?_
    · rw [← log_div hc.ne' hl0.ne']
      refine log_le_log (div_pos hc hl0) ?_
      rw [div_le_iff₀ hl0]
      unfold lowerStart
      rw [mul_min_of_nonneg _ _ (by positivity)]
      refine le_min ?_ ?_
      · rw [mul_one_div, le_div_iff₀ hR]
        nlinarith [mul_le_mul_of_nonneg_left sT hρ0.le]
      · rw [← mul_div_assoc, le_div_iff₀ hM]
        have e : √T * √(2 * unitsStart rows / (exp 1 * unitsOf rows)) = √(2 / exp 1) := by
          rw [← Real.sqrt_mul (by positivity)]; congr 1; rw [hTd]; field_simp
        have k : 1 / 1.17 ≤ √(2 / exp 1) := by
          refine Real.le_sqrt_of_sq_le ?_
          rw [le_div_iff₀ (exp_pos 1)]
          nlinarith [exp_one_lt_d9]
        have : 1.17 * S * (R / M) * √T * √(2 * unitsStart rows / (exp 1 * unitsOf rows)) = 1.17 * √(2 / exp 1) * (S * (R / M)) := by
          rw [← e]; ring
        rw [this]
        have k' : 1 ≤ 1.17 * √(2 / exp 1) := by rw [div_le_iff₀ (by norm_num)] at k; linarith
        have : S ≤ S * (R / M) := le_mul_of_one_le_right (by linarith) hρ
        nlinarith
    · have k : 0 ≤ log c - log (lowerStart rows al L) := by linarith [log_le_log hl0 (hlr.trans e1)]
      have : (R * c + 6) ≤ (R / M * S + 6) := by nlinarith
      gcongr

/-- **Theorem 3, all units late: how many looks**, at most `9 + 2 log2 (R / M) + 2 log2 S`. The search is on the shape itself, from the lower end `4 |F(0)| / R ^ 2`. -/
theorem late_looks_late (hlate : AllLate rows) {a0 r : ℝ} (hbest : IsBest rows a0 r) {al L a c : ℝ} (E : Marks rows al L a) (hc : 0 < c)
    (h4 : psiOf (c * (L - meanLogAge rows)) - psiOf (c * a) = unitsOf rows / unitsAt rows L) {x0 : ℝ} (hx0 : x0 ∈ Set.Icc (4 * |lateF rows 0| / (L - al) ^ 2) c) (s : ℝ → ℝ) (J : ℕ) (P : ℕ → ℝ) :
    qLate rows al L (hunt (lateF rows) s J P (4 * |lateF rows 0| / (L - al) ^ 2) c x0 (2 * halvingsLate (L - al) c (4 * |lateF rows 0| / (L - al) ^ 2) + 1 + J)).x ≤ 1 / 4 ∧
      (2 * (halvingsLate (L - al) c (4 * |lateF rows 0| / (L - al) ^ 2) : ℝ) + 2) ≤ 9 + 2 * logb 2 ((L - al) / (L - meanLogAge rows)) + 2 * logb 2 (lateS rows L a) := by
  obtain ⟨u1, u2, -⟩ := units_facts h E
  obtain ⟨m1, m2⟩ := mean_within h hf hd E.within
  obtain ⟨e1, e2⟩ := upper_end_small h hf hd hbest E hc h4
  have hM : 0 < L - meanLogAge rows := E.nonneg.trans_lt E.before
  have hR : 0 < L - al := by linarith
  have hS : 2 ≤ lateS rows L a := by
    unfold lateS
    have hd' : 0 < L - meanLogAge rows - a := by linarith [E.before]
    have : 1 ≤ unitsOf rows / unitsAt rows L * (L - meanLogAge rows) / (L - meanLogAge rows - a) := by
      rw [le_div_iff₀ hd']
      have := (one_le_div u1).mpr u2
      nlinarith [E.nonneg]
    linarith [log_nonneg this]
  have hlr := late_lower_end_late h hf hd hbest hlate E.within
  have hr := ((late_shape_iff h hf hd r).mp ⟨a0, hbest⟩).2
  constructor
  · exact late_search_late h hf E.within hd hlate hr hlr e1 hx0 s J P (halvingsLate (L - al) c (4 * |lateF rows 0| / (L - al) ^ 2)) (enough_halvings _)
  · refine looks_number_late ((one_le_div hM).mpr (by linarith)) hS ?_
    have hl0 : 0 ≤ 4 * |lateF rows 0| / (L - al) ^ 2 := by positivity
    have : (L - al) * c ≤ (L - al) / (L - meanLogAge rows) * lateS rows L a := by
      rw [div_mul_eq_mul_div, le_div_iff₀ hM]; nlinarith
    nlinarith

/-- One of Newton's steps, on the shape: one look. -/
noncomputable def lateNewton (rows : List Row) (b : ℝ) : ℝ := b - lateF rows b / tiltVar (watchMeasure rows) (fun x => x) b

omit hd in
/-- **Theorem 3, the last steps, units watched from the start**: from a place with `q ≤ 1/4`, `⌈log2 max(1, log(1.37 / ε) / 1.7)⌉` steps bring `q` to `ε` or below, and the shape is then within a share `0.24 ε` of the best. -/
theorem late_last_start (hd : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x) (hs : SomeFromStart rows) {al L : ℝ} (hw : Within rows al L) {b : ℝ} (hb : 0 < b)
    (hq : qStart rows al L b ≤ 1 / 4) {ε : ℝ} (hε : 0 < ε) :
    let b' := (lateNewton rows)^[⌈logb 2 (max 1 (log (1.37 / ε) / 1.7))⌉₊] b
    qStart rows al L b' ≤ ε ∧ ∃ a r, IsBest rows a r ∧ |b' - r| ≤ 0.24 * ε * r := by
  obtain ⟨m1, m2⟩ := mean_within h hf hd hw
  have haL : al ≤ L := m1.trans m2
  have sb := late_slowBend_start h hf hw haL hs
  have nonneg : ∀ b, 0 < b → 0 ≤ qStart rows al L b := fun b hb => div_nonneg (mul_nonneg (sb.kpos b hb).le (abs_nonneg _)) (sb.pos b hb).le
  have all : ∀ i, 0 < (lateNewton rows)^[i] b ∧ qStart rows al L ((lateNewton rows)^[i] b) ≤ 1 / 4 := by
    intro i
    induction i with
    | zero => exact ⟨hb, hq⟩
    | succ i ih =>
      rw [Function.iterate_succ_apply']
      obtain ⟨g1, g2⟩ := sb.step ih.1 ih.2
      refine ⟨g1, le_trans g2 ?_⟩
      have g3 : lookSize (lateF rows) (tiltVar (watchMeasure rows) fun x => x) (fun b => L - al + 6 / b) ((lateNewton rows)^[i] b) ≤ 1 / 4 := ih.2
      have g4 : 0 ≤ lookSize (lateF rows) (tiltVar (watchMeasure rows) fun x => x) (fun b => L - al + 6 / b) ((lateNewton rows)^[i] b) := nonneg _ ih.1
      nlinarith
  intro b'
  have k1 : qStart rows al L b' ≤ ε := last_number (q := fun i => qStart rows al L ((lateNewton rows)^[i] b)) (nonneg _ hb) hq (fun i _ _ => by
    refine ⟨nonneg _ (all (i + 1)).1, ?_⟩
    simp only [Function.iterate_succ_apply']
    exact (sb.step (all i).1 (all i).2).2) hε
  have hb' : 0 < b' := (all _).1
  have q4 : qStart rows al L b' ≤ 1 / 4 := (all _).2
  have q0 := nonneg b' hb'
  refine ⟨k1, ?_⟩
  obtain ⟨a, r, hbest, near⟩ := late_look_start h hf hw hd haL hs hb' (q4.trans (by norm_num))
  refine ⟨a, r, hbest, ?_⟩
  have near : |r - b'| ≤ -log (1 - qStart rows al L b') / (L - al + 6 / b') := near
  set q := qStart rows al L b'
  have l1 : -log (1 - q) ≤ 4 / 3 * q := by
    have p : 0 < 1 - q := by linarith
    have := one_sub_inv_le_log_of_pos p
    have e : (1 - q)⁻¹ - 1 = q / (1 - q) := by field_simp; ring
    have : q / (1 - q) ≤ 4 / 3 * q := by rw [div_le_iff₀ p]; nlinarith
    linarith
  have l2 : |r - b'| ≤ 2 / 9 * q * b' := by
    refine near.trans ?_
    have p6 : 0 < 6 / b' := by positivity
    calc _ ≤ 4 / 3 * q / (6 / b') := div_le_div₀ (by positivity) l1 p6 (by linarith)
      _ = _ := by field_simp; ring
  have l3 : b' ≤ 18 / 17 * r := by
    have := (abs_le.mp l2).1
    nlinarith
  have hr0 : 0 < r := by linarith
  rw [abs_sub_comm]
  refine l2.trans ?_
  calc 2 / 9 * q * b' ≤ 2 / 9 * q * (18 / 17 * r) := mul_le_mul_of_nonneg_left l3 (by positivity)
    _ ≤ 0.24 * q * r := by nlinarith [mul_nonneg q0 hr0.le]
    _ ≤ _ := by gcongr

omit hd in
/-- **Theorem 3, the last steps, all units late.** -/
theorem late_last_late (hd : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x) (hlate : AllLate rows) {al L : ℝ} (hw : Within rows al L) {b : ℝ}
    (hq : qLate rows al L b ≤ 1 / 4) {ε : ℝ} (hε : 0 < ε) :
    qLate rows al L ((lateNewton rows)^[⌈logb 2 (max 1 (log (1.37 / ε) / 1.7))⌉₊] b) ≤ ε := by
  have sb := late_slowBend_late h hf hw hd hlate
  have nonneg : ∀ b, 0 ≤ qLate rows al L b := fun b => div_nonneg (mul_nonneg (sb.kpos b (Set.mem_univ b)).le (abs_nonneg _)) (sb.pos b (Set.mem_univ b)).le
  refine last_number (q := fun i => qLate rows al L ((lateNewton rows)^[i] b)) (nonneg _) hq (fun i _ hi => ⟨nonneg _, ?_⟩) hε
  simp only [Function.iterate_succ_apply']
  exact (sb.step (Set.mem_univ _) hi).2

omit hf hd in
/-- There is a root `c` of (4). -/
theorem upper_end_exists {al L a : ℝ} (E : Marks rows al L a) : ∃ c, 0 < c ∧ psiOf (c * (L - meanLogAge rows)) - psiOf (c * a) = unitsOf rows / unitsAt rows L := by
  obtain ⟨u1, u2, -⟩ := units_facts h E
  exact upper_exists E.nonneg E.before ((one_le_div u1).mpr u2)

end Rows

/-! ## In doubles -/

/-- "The code beside the theorems": for at most `10^9` units, and ages that are doubles (so `R ≤ 1455`, and `M` and `d` at least `10^(-26)`), the limit of Theorem 3 with ten more looks is below 250. -/
theorem below_250 {R M d K T : ℝ} (hR : R ≤ 1455) (hMR : M ≤ R) (hM : 10 ^ (-26 : ℤ) ≤ M) (hd : 10 ^ (-26 : ℤ) ≤ d) (hdM : d ≤ M) (hK : 1 ≤ K) (hK' : K ≤ 10 ^ 9) (hT : 1 ≤ T) (hT' : T ≤ 10 ^ 9) :
    13 + 2 * logb 2 (R / M) + 2 * logb 2 (2 + log (K * M / d)) + 2 * logb 2 (log (1.17 * (2 + log (K * M / d)) * (R / M) * √T)) + 10 < 250 := by
  have p26 : (0:ℝ) < 10 ^ (-26 : ℤ) := by positivity
  have hM0 : 0 < M := p26.trans_le hM
  have hd0 : 0 < d := p26.trans_le hd
  have hR0 : 0 < R := hM0.trans_le hMR
  have big : ∀ y : ℝ, 10 ^ (-26 : ℤ) ≤ y → ∀ x : ℝ, x ≤ 1455 → x / y ≤ 1455 * 10 ^ 26 := fun y hy x hx => by
    rw [div_le_iff₀ (p26.trans_le hy)]
    calc x ≤ 1455 := hx
      _ = 1455 * 10 ^ 26 * 10 ^ (-26 : ℤ) := by norm_num
      _ ≤ _ := by gcongr
  have a1 := big M hM R hR
  have a2 := big d hd M (hMR.trans hR)
  have r1 : 1 ≤ R / M := (one_le_div hM0).mpr hMR
  have r2 : 1 ≤ M / d := (one_le_div hd0).mpr hdM
  have e1 : (2.718:ℝ) ≤ exp 1 := by linarith [exp_one_gt_d9]
  have e8 : (2978:ℝ) ≤ exp 1 ^ 8 := le_trans (by norm_num) (pow_le_pow_left₀ (by norm_num) e1 8)
  have lg : ∀ (k : ℕ) (x : ℝ), 0 < x → x < 2978 ^ k → log x < 8 * k := fun k x hx h => by
    rw [log_lt_iff_lt_exp hx, show (8:ℝ) * k = k * ((8:ℕ) * 1) by push_cast; ring, exp_natCast_mul, exp_natCast_mul]
    exact h.trans_le (pow_le_pow_left₀ (by norm_num) e8 k)
  have s1 : log (K * M / d) < 88 := by
    have : K * M / d ≤ 10 ^ 9 * (1455 * 10 ^ 26) := by
      rw [mul_div_assoc]; exact mul_le_mul hK' a2 (by linarith) (by norm_num)
    have t := lg 11 (K * M / d) (div_pos (mul_pos (by linarith) hM0) hd0) (this.trans_lt (by norm_num))
    norm_num at t ⊢; linarith
  have s0 : 0 ≤ log (K * M / d) := log_nonneg (by rw [mul_div_assoc]; exact one_le_mul_of_one_le_of_one_le hK r2)
  set S := 2 + log (K * M / d)
  have sT : √T ≤ 31623 := by rw [Real.sqrt_le_left (by norm_num)]; linarith
  have sT1 : 1 ≤ √T := by rw [Real.one_le_sqrt]; exact hT
  have m1 : 1.17 * S * (R / M) * √T ≤ 1.17 * 90 * (1455 * 10 ^ 26) * 31623 := by
    have : S ≤ 90 := by simp only [S]; linarith
    have : 0 ≤ S := by simp only [S]; linarith
    gcongr
  have m0 : 2 ≤ 1.17 * S * (R / M) * √T := by
    have h1 : 2 ≤ 1.17 * S := by simp only [S]; linarith
    have h2 : 2 ≤ 1.17 * S * (R / M) := by nlinarith
    nlinarith
  have s2 : log (1.17 * S * (R / M) * √T) < 100 := by
    have t := lg 12 (1.17 * S * (R / M) * √T) (by linarith) (m1.trans_lt (by norm_num))
    norm_num at t ⊢; linarith
  have s3 : 0 < log (1.17 * S * (R / M) * √T) := log_pos (by linarith)
  have two : ∀ (x : ℝ) (c : ℕ), 0 < x → x ^ 2 ≤ 2 ^ c → 2 * logb 2 x ≤ c := fun x c hx h => by
    have : 2 * logb 2 x = logb 2 (x ^ 2) := by rw [logb_pow]; norm_num
    rw [this, logb_le_iff_le_rpow (by norm_num) (by positivity), rpow_natCast]; exact h
  have b1 := two (R / M) 194 (by linarith) ((pow_le_pow_left₀ (by linarith) a1 2).trans (by norm_num))
  have b2 := two S 13 (by simp only [S]; linarith) ((pow_le_pow_left₀ (by simp only [S]; linarith) (show S ≤ 90 by simp only [S]; linarith) 2).trans (by norm_num))
  have b3 := two _ 14 s3 ((pow_le_pow_left₀ s3.le s2.le 2).trans (by norm_num))
  push_cast at b1 b2 b3
  linarith

/-- And five steps are enough for `ε = 10^(-16)`. -/
theorem five_steps : ⌈logb 2 (max 1 (log (1.37 / (10:ℝ) ^ (-16 : ℤ)) / 1.7))⌉₊ = 5 := by
  have e2 : log (1.37 / (10:ℝ) ^ (-16 : ℤ)) = log (1.37 * 10 ^ 16) := by congr 1; norm_num
  have l1 : 34 < log (1.37 * 10 ^ 16) := by
    rw [lt_log_iff_exp_lt (by norm_num), show (34:ℝ) = (34:ℕ) * 1 by norm_num, exp_natCast_mul]
    exact (pow_le_pow_left₀ (exp_pos _).le exp_one_lt_d9.le 34).trans_lt (by norm_num)
  have l2 : log (1.37 * 10 ^ 16) < 38 := by
    rw [log_lt_iff_lt_exp (by norm_num), show (38:ℝ) = (38:ℕ) * 1 by norm_num, exp_natCast_mul]
    exact lt_of_lt_of_le (by norm_num) (pow_le_pow_left₀ (by norm_num) (show (2.718:ℝ) ≤ exp 1 by linarith [exp_one_gt_d9]) 38)
  rw [e2, max_eq_right (by rw [le_div_iff₀ (by norm_num)]; linarith), Nat.ceil_eq_iff (by norm_num)]
  constructor
  · rw [lt_logb_iff_rpow_lt (by norm_num) (by positivity), lt_div_iff₀ (by norm_num)]; norm_num; linarith
  · rw [logb_le_iff_le_rpow (by norm_num) (by positivity), div_le_iff₀ (by norm_num)]; norm_num; linarith

end Surpyval.DirectCost

#print axioms Surpyval.DirectCost.marks_exist
#print axioms Surpyval.DirectCost.late_looks_start
#print axioms Surpyval.DirectCost.late_looks_late
#print axioms Surpyval.DirectCost.late_last_start
#print axioms Surpyval.DirectCost.late_last_late
#print axioms Surpyval.DirectCost.below_250
#print axioms Surpyval.DirectCost.five_steps
