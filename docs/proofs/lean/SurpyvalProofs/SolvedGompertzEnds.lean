import SurpyvalProofs.SolvedGompertzCeiling

/-!
# Lemma 2 of the page on the solved Gompertz: shapes far below 0

`docs/proofs/solved_gompertz.rst`. A ceiling for all Gompertz laws with a shape of at most `-B` (`fall_ceiling`), with any age `c`, and its limit as `B` grows (`fall_limit`): *failure at entry or never*, the page's `R` (`entryOrNever`).

The rows are of four kinds: `IsLater`, the page's `I`, known to have failed some time after the entry; `AtEntry`, the page's `F`, found failed with nothing known since the entry, in a window without an end; `Runs`, the page's `H`, still running some time after the entry, in such a window; and the others, which add 0 at most.
-/

open Real Set Filter Topology

namespace Surpyval.SolvedGompertzEnds

open SolvedGompertzRows SolvedGompertzCeiling SolvedManyPeaksRows

/-- `I`: known to have failed, and to have been running at an age after its entry. -/
def IsLater (row : Row) : Prop := row.l < row.aliveAt ∧ (row.exact = 1 ∨ row.goneBy ≠ ⊤)

/-- `F`: found failed, with nothing known since the entry, and no end of its window. -/
def AtEntry (row : Row) : Prop := row.aliveAt = row.l ∧ row.exact = 0 ∧ row.goneBy ≠ ⊤ ∧ row.r = ⊤

/-- `H`: still running after its entry, and no end of its window. -/
def Runs (row : Row) : Prop := row.l < row.aliveAt ∧ row.exact = 0 ∧ row.goneBy = ⊤

/-- What a row adds, by its stretches. -/
noncomputable def gVal (row : Row) (b k : ℝ) : ℝ :=
  row.n * (row.exact * (log k + b * row.aliveAt) - k * spanOf row.l row.aliveAt b + onEnd (fun q => log (1 - exp (-(k * spanOf row.aliveAt q b)))) row.goneBy -
    onEnd (fun r => log (1 - exp (-(k * spanOf row.l r b)))) row.r)

lemma gRow_val {row : Row} (h : row.Legal) (b : ℝ) {k : ℝ} (hk : 0 < k) : gRow b k row = gVal row b k := by
  have e := Row.valueAt_eq (stretched_legal b h) one_pos hk
  rw [show scaleAt 1 (k / 1) = 1 / k by unfold scaleAt; rw [div_one, div_one, rpow_neg_one, one_div]] at e
  rw [row_same h b hk, e]
  obtain ⟨e1, e2, e3, e4, e5, e6⟩ := stretched_parts b row
  unfold Row.valueAt gVal
  simp only [e1, e2, e3, e4, e5, e6, onEnd_age, span_haz]; ring

lemma gLik_val {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (b : ℝ) {k : ℝ} (hk : 0 < k) : gLik rows b k = (rows.map fun row => gVal row b k).sum := by
  unfold gLik; congr 1; exact List.map_congr_left fun row hr => gRow_val (h row hr) b hk

/-! ## The hazard to come, for a falling Gompertz -/

/-- The hazard to come from the age `x` on, for the shape `-β`. -/
noncomputable def toCome (β k x : ℝ) : ℝ := k * exp (-(β * x)) / β

lemma toCome_pos {β k : ℝ} (hβ : 0 < β) (hk : 0 < k) (x : ℝ) : 0 < toCome β k x := by unfold toCome; positivity

lemma toCome_moved {β : ℝ} (k x y : ℝ) : toCome β k y = toCome β k x * exp (-(β * (y - x))) := by
  unfold toCome
  rw [show -(β * y) = -(β * x) + -(β * (y - x)) by ring, exp_add]; ring

lemma span_toCome {β : ℝ} (hβ : 0 < β) (k p q : ℝ) : k * spanOf p q (-β) = toCome β k p - toCome β k q := by
  unfold spanOf grown toCome
  have : -β ≠ 0 := by linarith
  rw [ite_eq_right this, ite_eq_right this, neg_mul, neg_mul]
  field_simp; ring

lemma one_sub_exp_pos {z : ℝ} (hz : 0 < z) : 0 < 1 - exp (-z) := by have := exp_lt_one_iff.mpr (show -z < 0 by linarith); linarith

lemma loses {x : ℝ} (hx : 0 < x) : -x - log (1 - exp (-x)) = -log (exp x - 1) ∧ 0 < exp x - 1 := by
  have e : 1 - exp (-x) = exp (-x) * (exp x - 1) := by rw [mul_sub, ← exp_add]; simp
  have p : 0 < exp x - 1 := by have := add_one_lt_exp hx.ne'; linarith
  refine ⟨?_, p⟩
  rw [e, log_mul (exp_pos _).ne' p.ne', log_exp]; ring

lemma log_chance_mono {z w : ℝ} (hz : 0 < z) (h : z ≤ w) : log (1 - exp (-z)) ≤ log (1 - exp (-w)) :=
  log_le_log (one_sub_exp_pos hz) (by have := exp_le_exp.mpr (neg_le_neg h); linarith)

lemma log_chance_nonpos {z : ℝ} (hz : 0 < z) : log (1 - exp (-z)) ≤ 0 := log_nonpos (one_sub_exp_pos hz).le (by linarith [exp_pos (-z)])

lemma window_le {l q : ℝ} {r : WithTop ℝ} (hlq : l < q) (hq : (q : WithTop ℝ) ≤ r) (b : ℝ) {k : ℝ} (hk : 0 < k) : log (1 - exp (-(k * spanOf l q b))) ≤ onEnd (fun r => log (1 - exp (-(k * spanOf l r b)))) r := by
  induction r with
  | top => exact log_chance_nonpos (mul_pos hk (span_pos hlq b))
  | coe r =>
    refine log_chance_mono (mul_pos hk (span_pos hlq b)) (mul_le_mul_of_nonneg_left ?_ hk.le)
    unfold spanOf
    have := (grown_mono b).monotone (WithTop.coe_le_coe.mp hq)
    linarith

lemma onEnd_top (F : ℝ → ℝ) : onEnd F ⊤ = 0 := rfl

/-- The number for a row of `I` in `B`, with `d` its time since the entry. -/
noncomputable def laterBound (B : ℝ) (row : Row) : ℝ := row.n * (-(B * (row.aliveAt - row.l)) - log (1 - exp (-(B * (row.aliveAt - row.l)))) + row.exact * log B)

/-- **A row of** `I`. -/
lemma later_row {row : Row} (h : row.Legal) (hI : IsLater row) {B β k : ℝ} (hB : 0 < B) (hβ : B ≤ β) (hk : 0 < k) (hd : row.exact = 1 → 1 ≤ B * (row.aliveAt - row.l)) : gVal row (-β) k ≤ laterBound B row := by
  obtain ⟨hn, hl, hla, hag, hlr, hkind⟩ := row.parts h
  have b0 : 0 < β := hB.trans_le hβ
  unfold gVal laterBound
  refine mul_le_mul_of_nonneg_left ?_ hn.le
  set d := row.aliveAt - row.l with hdd
  have d0 : 0 < d := sub_pos.mpr hI.1
  set z := toCome β k row.l with hz
  have z0 : 0 < z := toCome_pos b0 hk _
  set κ := 1 - exp (-(β * d)) with hκ
  have κ0 : 0 < κ := one_sub_exp_pos (mul_pos b0 d0)
  have come : toCome β k row.aliveAt = z * exp (-(β * d)) := toCome_moved k row.l row.aliveAt
  have before : k * spanOf row.l row.aliveAt (-β) = z * κ := by rw [span_toCome b0, come]; ring
  -- the window holds the time before
  have win : log (1 - exp (-(z * κ))) ≤ onEnd (fun r => log (1 - exp (-(k * spanOf row.l r (-β))))) row.r := by
    rw [← before]
    refine window_le hI.1 ?_ _ hk
    rcases hkind with ⟨-, -, -⟩ | ⟨-, h2⟩
    · obtain ⟨seen, l, r, n⟩ := row
      cases seen <;> first | exact h.2.2.2 | exact (h.2.2.2).le | skip
      · exact absurd hI.1 (lt_irrefl _)
      · exact (WithTop.coe_le_coe.mpr h.2.2.2.1.le).trans h.2.2.2.2
    · exact (hag.le.trans h2)
  have zκ : 0 < z * κ := mul_pos z0 κ0
  -- `-x - log (1 - e^(-x)) ≤ -log x`
  have key : -(z * κ) - log (1 - exp (-(z * κ))) ≤ -log (z * κ) := by
    obtain ⟨e, p⟩ := loses zκ
    rw [e]
    exact neg_le_neg (log_le_log zκ (by linarith [add_one_le_exp (z * κ)]))
  have lz : log (z * κ) = log z + log κ := log_mul z0.ne' κ0.ne'
  -- the bound falls with `β`
  have fall : -(β * d) - log κ ≤ -(B * d) - log (1 - exp (-(B * d))) := by
    have h1 := mul_le_mul_of_nonneg_right hβ d0.le
    rw [hκ, (loses (mul_pos b0 d0)).1, (loses (mul_pos hB d0)).1]
    exact neg_le_neg (log_le_log (loses (mul_pos hB d0)).2 (by have := exp_le_exp.mpr h1; linarith))
  rcases hkind with ⟨h1, h2, -⟩ | ⟨h1, -⟩
  · -- an exact failure
    rw [h1, h2, before]
    simp only [onEnd_top, one_mul, add_zero]
    have e : log k + -β * row.aliveAt = log β + log z - β * d := by
      have : k * exp (-(β * row.aliveAt)) = β * (z * exp (-(β * d))) := by rw [← come]; unfold toCome; field_simp
      have h3 := congrArg log this
      rw [log_mul hk.ne' (exp_pos _).ne', log_exp, log_mul b0.ne' (mul_pos z0 (exp_pos _)).ne', log_mul z0.ne' (exp_pos _).ne', log_exp] at h3
      linarith
    have g : log β - β * d ≤ log B - B * d := by
      have h4 := hd h1
      have : log β - log B ≤ β / B - 1 := by rw [← log_div b0.ne' hB.ne']; exact log_le_sub_one_of_pos (by positivity)
      have : β / B - 1 ≤ (β - B) * d := by
        rw [div_sub_one hB.ne', div_le_iff₀ hB]
        have := mul_le_mul_of_nonneg_left h4 (sub_nonneg.mpr hβ); linarith
      linarith
    -- the size of `κ` falls the other way
    have hm : -log κ ≤ -log (1 - exp (-(B * d))) := neg_le_neg (log_chance_mono (mul_pos hB d0) (mul_le_mul_of_nonneg_right hβ d0.le))
    rw [e]; linarith
  · -- a range
    have hq : row.goneBy ≠ ⊤ := hI.2.resolve_left (by rw [h1]; norm_num)
    rw [h1, before]
    have range : onEnd (fun q => log (1 - exp (-(k * spanOf row.aliveAt q (-β))))) row.goneBy ≤ log z - β * d := by
      cases hg : row.goneBy with
      | top => exact absurd hg hq
      | coe q =>
        rw [hg] at hag
        have p := mul_pos hk (span_pos (WithTop.coe_lt_coe.mp hag) (-β))
        change log (1 - exp (-(k * spanOf row.aliveAt q (-β)))) ≤ _
        have h5 : k * spanOf row.aliveAt q (-β) ≤ z * exp (-(β * d)) := by rw [span_toCome b0, come]; linarith [toCome_pos b0 hk q]
        have h6 : 1 - exp (-(k * spanOf row.aliveAt q (-β))) ≤ k * spanOf row.aliveAt q (-β) := by linarith [add_one_le_exp (-(k * spanOf row.aliveAt q (-β)))]
        have := log_le_log (one_sub_exp_pos p) (h6.trans h5)
        rwa [log_mul z0.ne' (exp_pos _).ne', log_exp, ← sub_eq_add_neg] at this
    linarith

open Classical in
/-- What `F` and `H` add at most, by the hazard `Λ` to come from the age `c` on, for all shapes up to `-B`. -/
noncomputable def entryRow (B c Λ : ℝ) (row : Row) : ℝ :=
  if (AtEntry row ∧ c ≤ row.l) then (row.n * log (1 - exp (-(Λ * exp (-(B * (row.l - c))))))) else
  (if (Runs row ∧ row.l ≤ c) then (-(Λ * (row.n * (exp (B * (c - row.l)) * (1 - exp (-(B * (row.aliveAt - row.l)))))))) else 0)

/-- Any row adds 0 at most, but for an exact failure. -/
lemma row_nonpos {row : Row} (h : row.Legal) (he : row.exact = 0) (b : ℝ) {k : ℝ} (hk : 0 < k) : gVal row b k ≤ 0 := by
  obtain ⟨hn, hl, hla, hag, hlr, hkind⟩ := row.parts h
  have hgr : row.goneBy ≤ row.r := by rcases hkind with ⟨h1, -⟩ | ⟨-, h2⟩; exacts [absurd (h1.symm.trans he) one_ne_zero, h2]
  unfold gVal
  refine mul_nonpos_of_nonneg_of_nonpos hn.le ?_
  rw [he, zero_mul, zero_sub]
  have a0 : 0 ≤ k * spanOf row.l row.aliveAt b := mul_nonneg hk.le (span_nonneg hla b)
  cases hg : row.goneBy with
  | top =>
    rw [hg, top_le_iff] at hgr
    rw [hgr]; simp only [onEnd]; linarith
  | coe q =>
    rw [hg] at hag hgr
    have hq := WithTop.coe_lt_coe.mp hag
    have w := window_le (hla.trans_lt hq) hgr b hk
    -- to live to `aliveAt` and fail by `q` is less likely than to fail by `q`
    have p1 := mul_pos hk (span_pos hq b)
    have e : k * spanOf row.l q b = k * spanOf row.l row.aliveAt b + k * spanOf row.aliveAt q b := by unfold spanOf; ring
    have p2 : 0 < 1 - exp (-(k * spanOf row.l q b)) := one_sub_exp_pos (mul_pos hk (span_pos (hla.trans_lt hq) b))
    have k1 : exp (-(k * spanOf row.l row.aliveAt b)) * (1 - exp (-(k * spanOf row.aliveAt q b))) ≤ 1 - exp (-(k * spanOf row.l q b)) := by
      rw [e, neg_add, exp_add]
      have : exp (-(k * spanOf row.l row.aliveAt b)) ≤ 1 := exp_le_one_iff.mpr (by linarith)
      linarith
    have k2 := log_le_log (mul_pos (exp_pos _) (one_sub_exp_pos p1)) k1
    rw [log_mul (exp_pos _).ne' (one_sub_exp_pos p1).ne', log_exp] at k2
    change -(k * spanOf row.l row.aliveAt b) + log (1 - exp (-(k * spanOf row.aliveAt q b))) - _ ≤ 0
    linarith

/-- **A row of** `F` **or** `H`. -/
lemma entry_row {row : Row} (h : row.Legal) (hI : ¬IsLater row) {B β k : ℝ} (hB : 0 < B) (hβ : B ≤ β) (hk : 0 < k) (c : ℝ) : gVal row (-β) k ≤ entryRow B c (toCome β k c) row := by
  obtain ⟨hn, hl, hla, hag, hlr, hkind⟩ := row.parts h
  have b0 : 0 < β := hB.trans_le hβ
  have Λ0 := toCome_pos b0 hk c
  have he : row.exact = 0 := by rcases hkind with ⟨h1, -, h3⟩ | ⟨h1, -⟩; exacts [absurd ⟨h3, Or.inl h1⟩ hI, h1]
  unfold entryRow
  split_ifs with h1 h2
  · obtain ⟨⟨f1, -, f3, f4⟩, hc⟩ := h1
    unfold gVal
    refine mul_le_mul_of_nonneg_left ?_ hn.le
    rw [he, f1, f4]
    cases hg : row.goneBy with
    | top => exact absurd hg f3
    | coe q =>
      rw [hg, f1] at hag
      have p := mul_pos hk (span_pos (WithTop.coe_lt_coe.mp hag) (-β))
      have s0 : spanOf row.l row.l (-β) = 0 := sub_self _
      simp only [onEnd, s0]
      have h5 : k * spanOf row.l q (-β) ≤ toCome β k c * exp (-(B * (row.l - c))) := by
        rw [span_toCome b0, toCome_moved k c row.l]
        have := mul_le_mul_of_nonneg_left (exp_le_exp.mpr (neg_le_neg (mul_le_mul_of_nonneg_right hβ (sub_nonneg.mpr hc)))) Λ0.le
        linarith [toCome_pos b0 hk q]
      have := log_chance_mono p h5
      linarith
  · obtain ⟨⟨f1, -, f3⟩, hc⟩ := h2
    have f4 : row.r = ⊤ := by rcases hkind with ⟨h1, -⟩ | ⟨-, h2⟩; exacts [absurd (h1.symm.trans he) one_ne_zero, top_le_iff.mp (f3 ▸ h2)]
    unfold gVal
    rw [he, f3, f4]
    simp only [onEnd]
    have e : k * spanOf row.l row.aliveAt (-β) = toCome β k c * (exp (β * (c - row.l)) * (1 - exp (-(β * (row.aliveAt - row.l))))) := by
      rw [span_toCome b0, toCome_moved k row.l row.aliveAt, toCome_moved k c row.l, show -(β * (row.l - c)) = β * (c - row.l) by ring]; ring
    have g1 : exp (B * (c - row.l)) ≤ exp (β * (c - row.l)) := exp_le_exp.mpr (mul_le_mul_of_nonneg_right hβ (sub_nonneg.mpr hc))
    have d0 : 0 < row.aliveAt - row.l := sub_pos.mpr f1
    have g2 : 1 - exp (-(B * (row.aliveAt - row.l))) ≤ 1 - exp (-(β * (row.aliveAt - row.l))) := by
      have := exp_le_exp.mpr (neg_le_neg (mul_le_mul_of_nonneg_right hβ d0.le)); linarith
    have g3 := mul_le_mul g1 g2 (one_sub_exp_pos (mul_pos hB d0)).le (exp_pos _).le
    have g4 := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left g3 hn.le) Λ0.le
    rw [e]; linarith
  · exact row_nonpos h he _ hk

/-- The sum over `I`. -/
noncomputable def laterSum (rows : List Row) (B : ℝ) : ℝ := by classical exact (rows.map fun row => if IsLater row then laterBound B row else 0).sum

/-- The sum over `F` and `H` at the hazard to come `Λ`. -/
noncomputable def entrySum (rows : List Row) (B c Λ : ℝ) : ℝ := by classical exact (rows.map fun row => if IsLater row then 0 else entryRow B c Λ row).sum

/-- **Lemma 2, the ceiling** `E₂(B)`, for the exact failures long enough after their entry: the sum over `I`, and the highest value over `Λ` for the others. -/
theorem fall_ceiling {rows : List Row} (h : ∀ row ∈ rows, row.Legal) {B : ℝ} (hB : 0 < B) (hd : ∀ row ∈ rows, row.exact = 1 → 1 ≤ B * (row.aliveAt - row.l)) (c : ℝ) {V : ℝ} (hV : ∀ Λ, 0 < Λ → entrySum rows B c Λ ≤ V) {b k : ℝ} (hb : b ≤ -B) (hk : 0 < k) :
    gLik rows b k ≤ laterSum rows B + V := by
  classical
  obtain ⟨β, rfl⟩ : ∃ β, b = -β := ⟨-b, by ring⟩
  have hβ : B ≤ β := by linarith
  refine le_trans ?_ (add_le_add le_rfl (hV _ (toCome_pos (hB.trans_le hβ) hk c)))
  rw [gLik_val h _ hk]
  unfold laterSum entrySum
  rw [← List.sum_map_add]
  refine List.sum_le_sum fun row hr => ?_
  by_cases hI : IsLater row
  · rw [ite_eq_left hI, ite_eq_left hI, add_zero]; exact later_row (h row hr) hI hB hβ hk (hd row hr)
  · rw [ite_eq_right hI, ite_eq_right hI, zero_add]; exact entry_row (h row hr) hI hB hβ hk c

end Surpyval.SolvedGompertzEnds

#print axioms Surpyval.SolvedGompertzEnds.fall_ceiling
