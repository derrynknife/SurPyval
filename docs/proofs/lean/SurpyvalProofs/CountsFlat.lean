import SurpyvalProofs.CountsMembers

/-!
# Units that were only found failed or still running

**Theorem 2** of `docs/proofs/counts.rst`. Every row says that a unit had failed by its count `x`, or that it was still running then (`FoundOrRunning`; `Row.cut` is `x`). `shareFound` is the share of the weight that was found failed. The data are `Flat` if, at every count `x`, the rows cut at `x` or before have at
least that share.

* `flat_ceiling`: with flat data no law is likelier than `N_w`, `w = 1 - shareFound`; and one that is as likely has the chance `shareFound` to have failed at every cut.
* `flat_negBin_none`, `flat_betaGeo_none`: with two different cuts there is no best NegativeBinomial and no best BetaGeometric.
* `one_cut_negBin`, `one_cut_betaGeo`: with one cut there is a best one for every `r`, and for every `theta = 1 / (a + b)`.
-/

open Real Set Filter Topology

namespace Surpyval.CountsFlat

open CountsDefinitions CountsOneNumber CountsPoisson CountsLaws CountsMembers

variable {rows : List Row}

/-- Every row is of a unit found failed or still running. -/
def FoundOrRunning (rows : List Row) : Prop := ∀ r ∈ rows, r.StartsLate → ¬r.Ends

/-- The count at which the unit was looked at. -/
noncomputable def cut (r : Row) : ℕ := if r.b = ⊤ then r.s else r.b.toNat + 1

/-- The weight of the rows cut at `x` or before. -/
noncomputable def allBy (rows : List Row) (x : ℕ) : ℝ := (rows.map fun r => if cut r ≤ x then r.n else 0).sum

/-- The weight of those of them that were found failed. -/
noncomputable def foundBy (rows : List Row) (x : ℕ) : ℝ := (rows.map fun r => if cut r ≤ x ∧ r.b ≠ ⊤ then r.n else 0).sum

/-- The share of the weight that was found failed. -/
noncomputable def shareFound (rows : List Row) : ℝ := (rows.map fun r => if r.b = ⊤ then 0 else r.n).sum / (rows.map fun r => r.n).sum

/-- At every count, the rows cut there or before have at least that share found failed. -/
def Flat (rows : List Row) : Prop := ∀ x, shareFound rows * allBy rows x ≤ foundBy rows x

/-- The chance to have failed within `x` trials. -/
noncomputable def before (f : ℕ → ℝ) (x : ℕ) : ℝ := ∑ y ∈ Finset.range x, f y

/-- `δ - share` for a row. -/
noncomputable def lean (q : ℝ) (r : Row) : ℝ := (if r.b = ⊤ then 0 else 1) - q

lemma chance_cut (hf : FoundOrRunning rows) {r : Row} (m : r ∈ rows) (f : ℕ → ℝ) :
    chance f r.s r.b = if r.b = ⊤ then 1 - before f (cut r) else before f (cut r) := by
  by_cases hb : r.b = ⊤
  · rw [ite_eq_left hb, hb, chance_top]; simp [cut, hb, before]
  · have hs : r.s = 0 := by
      by_contra h0
      exact hf r m (by unfold Row.StartsLate; omega) (lt_top_iff_ne_top.2 hb)
    obtain ⟨b, e⟩ := ENat.ne_top_iff_exists.1 hb
    rw [ite_eq_right hb, hs]
    simp only [cut, before, ← e, chance_coe]
    simp only [ENat.natCast_ne_top, ite_false, ENat.toNat_natCast]
    congr 1; ext y; simp

lemma cut_pos (hr : PlainRows rows) {r : Row} (m : r ∈ rows) : 1 ≤ cut r := by
  unfold cut; split_ifs with h
  · have := tells_plain hr m; rw [h] at this; simpa using this
  · omega

lemma list_sum_comm (k : List Row) (A : Finset ℕ) (F : Row → ℕ → ℝ) : (k.map fun r => ∑ y ∈ A, F r y).sum = ∑ y ∈ A, (k.map fun r => F r y).sum := by
  induction k with
  | nil => simp
  | cons r k ih => simp only [List.map_cons, List.sum_cons, ih, Finset.sum_add_distrib]

/-- A bound for all cuts. -/
lemma cut_le (rows : List Row) : ∃ M, ∀ r ∈ rows, cut r ≤ M := by
  induction rows with
  | nil => exact ⟨0, by simp⟩
  | cons r k ih =>
    obtain ⟨M, hM⟩ := ih
    refine ⟨max M (cut r), fun q hq => ?_⟩
    rcases List.mem_cons.1 hq with rfl | hq
    · exact le_max_right _ _
    · exact (hM q hq).trans (le_max_left _ _)

variable {q : ℝ}

lemma sum_mul_left (k : List Row) (a : ℝ) (u : Row → ℝ) : (k.map fun r => a * u r).sum = a * (k.map u).sum := List.sum_map_mul_left k u a

lemma sum_sub' (k : List Row) (u v : Row → ℝ) : (k.map fun r => u r - v r).sum = (k.map u).sum - (k.map v).sum := by
  induction k with
  | nil => simp
  | cons r k ih => simp only [List.map_cons, List.sum_cons, ih]; ring

/-- The weights lean to neither side in all. -/
lemma lean_all (hr : PlainRows rows) (hne : rows ≠ []) : (rows.map fun r => r.n * lean (shareFound rows) r).sum = 0 := by
  have hu : 0 < (rows.map fun r => r.n).sum := List.sum_pos _ (by simpa using fun r m => (hr.legal r m).weight) (by simpa using hne)
  have e : ∀ r ∈ rows, r.n * lean (shareFound rows) r = (if r.b = ⊤ then 0 else r.n) - shareFound rows * r.n := by
    intro r _; unfold lean; split_ifs <;> ring
  rw [List.map_congr_left e, sum_sub', sum_mul_left, shareFound, div_mul_cancel₀ _ hu.ne', sub_self]

/-- The page's `G ≥ 0`: past any count the weights lean to the units still running. -/
lemma lean_after (hr : PlainRows rows) (hne : rows ≠ []) (hflat : Flat rows) (y : ℕ) : (rows.map fun r => if y < cut r then r.n * lean (shareFound rows) r else 0).sum ≤ 0 := by
  have e : ∀ r ∈ rows, (if y < cut r then r.n * lean (shareFound rows) r else 0) = r.n * lean (shareFound rows) r - ((if cut r ≤ y ∧ r.b ≠ ⊤ then r.n else 0) - shareFound rows * (if cut r ≤ y then r.n else 0)) := by
    intro r _
    by_cases h1 : cut r ≤ y <;> by_cases h2 : r.b = ⊤ <;> simp [lean, h1, h2, not_le.1, not_lt.2]
    all_goals ring
  rw [List.map_congr_left e, sum_sub', sum_sub', sum_mul_left, lean_all hr hne]
  have := hflat y
  unfold allBy foundBy at this
  linarith

/-- Summed over the rows, the chance to have failed leans to the units still running. -/
lemma lean_before {f : ℕ → ℝ} (h0 : ∀ y, 0 ≤ f y) (h : ∀ y, (rows.map fun r => if y < cut r then r.n * lean q r else 0).sum ≤ 0) : (rows.map fun r => r.n * lean q r * before f (cut r)).sum ≤ 0 := by
  obtain ⟨M, hM⟩ := cut_le rows
  have e : ∀ r ∈ rows, r.n * lean q r * before f (cut r) = ∑ y ∈ Finset.range M, f y * (if y < cut r then r.n * lean q r else 0) := by
    intro r m
    have : Finset.range (cut r) = (Finset.range M).filter fun y => y < cut r := by
      ext y; simp only [Finset.mem_range, Finset.mem_filter]; have := hM r m; omega
    rw [before, this, Finset.sum_filter, Finset.mul_sum]
    refine Finset.sum_congr rfl fun y _ => ?_
    split_ifs <;> ring
  rw [List.map_congr_left e, list_sum_comm]
  refine Finset.sum_nonpos fun y _ => ?_
  rw [sum_mul_left]
  exact mul_nonpos_of_nonneg_of_nonpos (h0 y) (h y)

/-- One row: the log is below its tangent at the share `q`. -/
lemma row_below (h0 : 0 < q) (h1 : q < 1) {F : ℝ} (hF : 0 < F) (hF1 : F < 1) {r : Row} (hn : 0 < r.n) :
    r.n * log (if r.b = ⊤ then 1 - F else F) ≤ r.n * log (if r.b = ⊤ then 1 - q else q) + (r.n * lean q r * F - q * (r.n * lean q r)) / (q * (1 - q)) ∧
      (F ≠ q → r.n * log (if r.b = ⊤ then 1 - F else F) < r.n * log (if r.b = ⊤ then 1 - q else q) + (r.n * lean q r * F - q * (r.n * lean q r)) / (q * (1 - q))) := by
  have q' : 0 < 1 - q := by linarith
  have key : ∀ {a c : ℝ}, 0 < a → 0 < c → log a ≤ log c + (a - c) / c ∧ (a ≠ c → log a < log c + (a - c) / c) := by
    intro a c ha hc
    have e : (a - c) / c = a / c - 1 := by field_simp
    have l : log a = log c + log (a / c) := by rw [log_div ha.ne' hc.ne']; ring
    rw [e, l]
    refine ⟨by linarith [log_le_sub_one_of_pos (div_pos ha hc)], fun hne => ?_⟩
    have := log_lt_sub_one_of_pos (div_pos ha hc) (by rwa [Ne, div_eq_one_iff_eq hc.ne'])
    linarith
  by_cases hb : r.b = ⊤
  · obtain ⟨k1, k2⟩ := key (show 0 < 1 - F by linarith) q'
    have e : (r.n * lean q r * F - q * (r.n * lean q r)) / (q * (1 - q)) = r.n * ((1 - F - (1 - q)) / (1 - q)) := by
      unfold lean; rw [ite_eq_left hb]; field_simp; ring
    rw [e, ite_eq_left hb, ite_eq_left hb, ← mul_add]
    exact ⟨mul_le_mul_of_nonneg_left k1 hn.le, fun hne => mul_lt_mul_of_pos_left (k2 fun h => hne (by linarith)) hn⟩
  · obtain ⟨k1, k2⟩ := key hF h0
    have e : (r.n * lean q r * F - q * (r.n * lean q r)) / (q * (1 - q)) = r.n * ((F - q) / q) := by
      unfold lean; rw [ite_eq_right hb]; field_simp
    rw [e, ite_eq_right hb, ite_eq_right hb, ← mul_add]
    exact ⟨mul_le_mul_of_nonneg_left k1 hn.le, fun hne => mul_lt_mul_of_pos_left (k2 hne) hn⟩

/-- The log-likelihood if every unit had the chance `q` to have failed when it was looked at. -/
noncomputable def level (rows : List Row) (q : ℝ) : ℝ := (rows.map fun r => r.n * log (if r.b = ⊤ then 1 - q else q)).sum

lemma before_mem {f : ℕ → ℝ} (hf : Law f) {x : ℕ} (hx : 1 ≤ x) : 0 < before f x ∧ before f x < 1 :=
  ⟨Finset.sum_pos (fun y _ => hf.pos y) ⟨0, Finset.mem_range.2 hx⟩, hf.sum_lt _⟩

lemma below_level (hr : PlainRows rows) (hfr : FoundOrRunning rows) (h0 : 0 < q) (h1 : q < 1) (hall : (rows.map fun r => r.n * lean q r).sum = 0) {f : ℕ → ℝ} (hf : Law f)
    (h : (rows.map fun r => r.n * lean q r * before f (cut r)).sum ≤ 0) : logLik rows f ≤ level rows q ∧ ((∃ r ∈ rows, before f (cut r) ≠ q) → logLik rows f < level rows q) := by
  have e : ∀ r ∈ rows, r.n * log (chance f r.s r.b) = r.n * log (if r.b = ⊤ then 1 - before f (cut r) else before f (cut r)) := fun r m => by rw [chance_cut hfr m]
  have tot : (rows.map fun r => r.n * log (if r.b = ⊤ then 1 - q else q) + (r.n * lean q r * before f (cut r) - q * (r.n * lean q r)) / (q * (1 - q))).sum ≤ level rows q := by
    have e2 : ∀ r ∈ rows, r.n * log (if r.b = ⊤ then 1 - q else q) + (r.n * lean q r * before f (cut r) - q * (r.n * lean q r)) / (q * (1 - q))
        = r.n * log (if r.b = ⊤ then 1 - q else q) - (-(1 / (q * (1 - q)))) * (r.n * lean q r * before f (cut r) - q * (r.n * lean q r)) := fun r _ => by ring
    rw [List.map_congr_left e2, sum_sub', sum_mul_left, sum_sub', sum_mul_left, hall]
    have : 0 < 1 / (q * (1 - q)) := by have : 0 < 1 - q := by linarith
                                       positivity
    unfold level; nlinarith
  have each := fun r m => row_below h0 h1 (before_mem hf (cut_pos hr m)).1 (before_mem hf (cut_pos hr m)).2 (hr.legal r m).weight
  rw [logLik_eq hr, List.map_congr_left e]
  refine ⟨(List.sum_le_sum fun r m => (each r m).1).trans tot, fun ⟨r, m, hne⟩ => lt_of_lt_of_le ?_ tot⟩
  exact List.sum_lt_sum _ _ (fun r m => (each r m).1) ⟨r, m, (each r m).2 hne⟩

lemma share_mem (hr : PlainRows rows) (he : EndsAndStarts rows) (hfr : FoundOrRunning rows) : 0 < shareFound rows ∧ shareFound rows < 1 := by
  obtain ⟨⟨r1, m1, e1⟩, r2, m2, e2⟩ := he
  have hu : 0 < (rows.map fun r => r.n).sum := List.sum_pos _ (by simpa using fun r m => (hr.legal r m).weight) (by simpa using List.ne_nil_of_mem m1)
  have h1 := List.sum_lt_sum (l := rows) (f := fun _ => (0:ℝ)) (g := fun r => if r.b = ⊤ then 0 else r.n) (fun r m => by split_ifs <;> simp [(hr.legal r m).weight.le])
    ⟨r1, m1, by simp [e1.ne, (hr.legal r1 m1).weight]⟩
  have hb : r2.b = ⊤ := by simpa [Row.Ends] using hfr r2 m2 e2
  have h2 := List.sum_lt_sum (l := rows) (f := fun r => if r.b = ⊤ then 0 else r.n) (g := fun r => r.n) (fun r m => by split_ifs <;> simp [(hr.legal r m).weight.le])
    ⟨r2, m2, by simp [hb, (hr.legal r2 m2).weight]⟩
  refine ⟨div_pos (by simpa using h1) hu, (div_lt_one hu).2 h2⟩

lemma level_eq (hr : PlainRows rows) (hfr : FoundOrRunning rows) (h0 : 0 < q) (h1 : q < 1) : lik rows (neverOr (1 - q)) = exp (level rows q) := by
  have hp : ∀ r ∈ rows, r.share (neverOr (1 - q)) = if r.b = ⊤ then 1 - q else q := by
    intro r m
    rw [share_eq_chance hr m, chance_neverOr]
    by_cases hb : r.b = ⊤
    · have := tells_plain hr m
      rw [hb] at this
      have hs : r.s ≠ 0 := by have : 1 ≤ r.s := by simpa using this
                              omega
      simp [hb, hs]
    · have hs : r.s = 0 := by
        by_contra h0
        exact hfr r m (by unfold Row.StartsLate; omega) (lt_top_iff_ne_top.2 hb)
      simp [hb, hs]
  have pos : ∀ r ∈ rows, 0 < r.share (neverOr (1 - q)) := fun r m => by rw [hp r m]; split_ifs <;> linarith
  rw [← exp_log (lik_pos pos), counts_log_lik pos]
  unfold logLik level
  rw [List.map_congr_left fun r m => by rw [hp r m]]

/-- With flat data no law is likelier than `N_w` with `w = 1 - shareFound`, and one that is as likely gives every row that share. -/
theorem flat_ceiling (hr : PlainRows rows) (hfr : FoundOrRunning rows) (he : EndsAndStarts rows) (hflat : Flat rows) {f : ℕ → ℝ} (hf : Law f) :
    lik rows f ≤ lik rows (neverOr (1 - shareFound rows)) ∧ ((∃ r ∈ rows, before f (cut r) ≠ shareFound rows) → lik rows f < lik rows (neverOr (1 - shareFound rows))) := by
  have hne : rows ≠ [] := by obtain ⟨⟨r, m, -⟩, -⟩ := he; exact List.ne_nil_of_mem m
  obtain ⟨h0, h1⟩ := share_mem hr he hfr
  obtain ⟨k1, k2⟩ := below_level hr hfr h0 h1 (lean_all hr hne) hf (lean_before (fun y => (hf.pos y).le) (lean_after hr hne hflat))
  rw [level_eq hr hfr h0 h1, ← exp_log (hf.lik_pos hr.legal), hf.log_lik hr.legal]
  exact ⟨exp_le_exp.2 k1, fun h => exp_lt_exp.2 (k2 h)⟩

/-- Rows at two counts or more. -/
def TwoCuts (rows : List Row) : Prop := ∃ r ∈ rows, ∃ r' ∈ rows, cut r < cut r'

lemma flat_below (hr : PlainRows rows) (hfr : FoundOrRunning rows) (he : EndsAndStarts rows) (hflat : Flat rows) (h2 : TwoCuts rows) {f : ℕ → ℝ} (hf : Law f) :
    lik rows f < lik rows (neverOr (1 - shareFound rows)) := by
  refine (flat_ceiling hr hfr he hflat hf).2 ?_
  obtain ⟨r, m, r', m', hlt⟩ := h2
  by_contra hall
  push Not at hall
  have h1 : before f (cut r) < before f (cut r') :=
    Finset.sum_lt_sum_of_subset (Finset.range_subset_range.2 hlt.le) (Finset.mem_range.2 hlt) (by simp) (hf.pos _) fun y _ _ => (hf.pos y).le
  rw [hall r m, hall r' m'] at h1
  exact lt_irrefl _ h1

/-- **Theorem 2** of counts.rst, the NegativeBinomial. With flat data at two counts or more no NegativeBinomial is a best answer. -/
theorem flat_negBin_none (hr : PlainRows rows) (hfr : FoundOrRunning rows) (he : EndsAndStarts rows) (hflat : Flat rows) (h2 : TwoCuts rows) :
    ¬∃ x, Highest (fun x : ℝ × ℝ => lik rows (negBin x.1 x.2)) NegSet x := by
  rintro ⟨x, hx, hm⟩
  obtain ⟨h0, h1⟩ := share_mem hr he hfr
  obtain ⟨k1, k2⟩ := negBin_to_neverOr (w := 1 - shareFound rows) (by linarith) (by linarith)
  obtain ⟨p, hp, hU⟩ := (((lik_tendsto hr k2).eventually (lt_mem_nhds (flat_below hr hfr he hflat h2 (negBin_law hx.1 hx.2.1 hx.2.2)))).and k1).exists
  exact absurd (hm _ hU) (not_le.2 hp)

/-- **Theorem 2** of counts.rst, the BetaGeometric. With flat data at two counts or more no BetaGeometric is a best answer. -/
theorem flat_betaGeo_none (hr : PlainRows rows) (hfr : FoundOrRunning rows) (he : EndsAndStarts rows) (hflat : Flat rows) (h2 : TwoCuts rows) :
    ¬∃ x, Highest (fun x : ℝ × ℝ => lik rows (betaGeo x.1 x.2)) BetaSet x := by
  rintro ⟨x, hx, hm⟩
  obtain ⟨h0, h1⟩ := share_mem hr he hfr
  have k2 := betaGeo_to_neverOr (1 - shareFound rows)
  obtain ⟨t, ht, hU⟩ := (((lik_tendsto hr k2).eventually (lt_mem_nhds (flat_below hr hfr he hflat h2 (betaGeo_law hx.1 hx.2.1 hx.2.2)))).and (eventually_gt_atTop 0)).exists
  exact absurd (hm (1 - (1 - shareFound rows), t) ⟨by simpa using h0, by simpa using h1, hU⟩) (not_le.2 ht)

/-! ## One cut -/

lemma one_cut_best (hr : PlainRows rows) (hfr : FoundOrRunning rows) (he : EndsAndStarts rows) {x : ℕ} (h1 : ∀ r ∈ rows, cut r = x) {f g : ℕ → ℝ} (hf : Law f) (hg : Law g) (hx : before g x = shareFound rows) :
    lik rows f ≤ lik rows g := by
  have hne : rows ≠ [] := by obtain ⟨⟨r, m, -⟩, -⟩ := he; exact List.ne_nil_of_mem m
  obtain ⟨q0, q1⟩ := share_mem hr he hfr
  have hz : (rows.map fun r => r.n * lean (shareFound rows) r * before f (cut r)).sum ≤ 0 := by
    have e : ∀ r ∈ rows, r.n * lean (shareFound rows) r * before f (cut r) = before f x * (r.n * lean (shareFound rows) r) := fun r m => by rw [h1 r m]; ring
    rw [List.map_congr_left e, sum_mul_left, lean_all hr hne, mul_zero]
  have k1 := (below_level hr hfr q0 q1 (lean_all hr hne) hf hz).1
  have k2 : logLik rows g = level rows (shareFound rows) := by
    rw [logLik_eq hr]; unfold level
    rw [List.map_congr_left fun r m => by rw [chance_cut hfr m, h1 r m, hx]]
  rw [← exp_log (hf.lik_pos hr.legal), ← exp_log (hg.lik_pos hr.legal), hf.log_lik hr.legal, hg.log_lik hr.legal, k2]
  exact exp_le_exp.2 k1

/-- A chance that runs from one side of `q` to the other passes it. -/
lemma passes_share {F : ℝ → ℝ} (hc : ContinuousOn F (Icc 0 1)) (h0 : F 0 = 0) (h1 : F 1 = 1) (q0 : 0 < q) (q1 : q < 1) : ∃ p ∈ Ioo (0:ℝ) 1, F p = q := by
  obtain ⟨p, hp, e⟩ := intermediate_value_Icc zero_le_one hc (show q ∈ Icc (F 0) (F 1) by rw [h0, h1]; exact ⟨q0.le, q1.le⟩)
  refine ⟨p, ⟨lt_of_le_of_ne hp.1 ?_, lt_of_le_of_ne hp.2 ?_⟩, e⟩
  · rintro rfl; linarith
  · rintro rfl; linarith

/-- **Theorem 2** of counts.rst, one count, the NegativeBinomial. With all rows at one count there is for every `r` a `p` with which it is a best answer: a whole curve is best. -/
theorem one_cut_negBin (hr : PlainRows rows) (hfr : FoundOrRunning rows) (he : EndsAndStarts rows) {x : ℕ} (h1 : ∀ r ∈ rows, cut r = x) :
    ∀ r, 0 < r → ∃ p, Highest (fun x : ℝ × ℝ => lik rows (negBin x.1 x.2)) NegSet (r, p) := by
  intro r h0
  obtain ⟨q0, q1⟩ := share_mem hr he hfr
  have hx : 1 ≤ x := by obtain ⟨⟨r, m, -⟩, -⟩ := he; rw [← h1 r m]; exact cut_pos hr m
  have cont : ContinuousOn (fun p => before (negBin r p) x) (Icc 0 1) := by
    unfold before negBin
    refine (continuous_finsetSum _ fun y _ => (continuous_id.rpow_const fun _ => Or.inr h0.le).mul (continuous_finsetProd _ fun j _ => ?_)).continuousOn
    fun_prop
  have z : before (negBin r 0) x = 0 := by simp [before, negBin, zero_rpow h0.ne']
  have o : before (negBin r 1) x = 1 := by
    have e : ∀ y ∈ Finset.range x, negBin r 1 y = if y = 0 then 1 else 0 := by
      intro y _; cases y with
      | zero => simp [negBin]
      | succ y => rw [negBin, Finset.prod_range_succ]; simp
    rw [before, Finset.sum_congr rfl e, Finset.sum_ite_eq']; simp; omega
  obtain ⟨p, hp, e⟩ := passes_share cont z o q0 q1
  exact ⟨p, ⟨h0, hp.1, hp.2⟩, fun y hy => one_cut_best hr hfr he h1 (negBin_law hy.1 hy.2.1 hy.2.2) (negBin_law h0 hp.1 hp.2) e⟩

/-- **Theorem 2** of counts.rst, one count, the BetaGeometric. With all rows at one count there is for every `theta = 1 / (a + b)` a `pi` with which it is a best answer. -/
theorem one_cut_betaGeo (hr : PlainRows rows) (hfr : FoundOrRunning rows) (he : EndsAndStarts rows) {x : ℕ} (h1 : ∀ r ∈ rows, cut r = x) :
    ∀ theta, 0 < theta → ∃ pi, Highest (fun x : ℝ × ℝ => lik rows (betaGeo x.1 x.2)) BetaSet (pi, theta) := by
  intro th h0
  obtain ⟨q0, q1⟩ := share_mem hr he hfr
  have hx : 1 ≤ x := by obtain ⟨⟨r, m, -⟩, -⟩ := he; rw [← h1 r m]; exact cut_pos hr m
  have hc : ∀ j, Continuous fun p => passes p th j := fun j => ((continuous_const.sub continuous_id).add continuous_const).div_const _
  have hF : (fun p => before (betaGeo p th) x) = fun p => 1 - ∏ j ∈ Finset.range x, passes p th j := funext fun p => sum_betaGeo p th x
  have cont : ContinuousOn (fun p => before (betaGeo p th) x) (Icc 0 1) := by
    rw [hF]; exact (continuous_const.sub (continuous_finsetProd _ fun j _ => hc j)).continuousOn
  have z : before (betaGeo 0 th) x = 0 := by
    unfold before
    rw [sum_betaGeo, Finset.prod_eq_one fun j _ => ?_, sub_self]
    have := one_sub_passes (pi := 0) h0.le j; simp at this; linarith
  have o : before (betaGeo 1 th) x = 1 := by
    unfold before
    rw [sum_betaGeo, Finset.prod_eq_zero (Finset.mem_range.2 hx) (by simp [passes]), sub_zero]
  obtain ⟨p, hp, e⟩ := passes_share cont z o q0 q1
  exact ⟨p, ⟨hp.1, hp.2, h0⟩, fun y hy => one_cut_best hr hfr he h1 (betaGeo_law hy.1 hy.2.1 hy.2.2) (betaGeo_law hp.1 hp.2 h0) e⟩

end Surpyval.CountsFlat

#print axioms Surpyval.CountsFlat.flat_ceiling
#print axioms Surpyval.CountsFlat.flat_negBin_none
#print axioms Surpyval.CountsFlat.flat_betaGeo_none
#print axioms Surpyval.CountsFlat.one_cut_negBin
#print axioms Surpyval.CountsFlat.one_cut_betaGeo
