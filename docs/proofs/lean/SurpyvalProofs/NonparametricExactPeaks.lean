import SurpyvalProofs.NonparametricSlopes

/-!
# Exact failures under any windows: every peak is a best answer, and a ceiling

Theorem 15 of `docs/proofs/nonparametric.rst`. The row `i` failed in the piece `x i`, in its window `W i`. In the first part the
windows are any sets of pieces, in no order. For the ceiling the pieces are `0, 1, ..., K` in their order.
-/

open Set Filter Topology Real

namespace Surpyval.NonparametricExactPeaks

open Surpyval.NP NonparametricSlopes

section AnyPieces

variable {ι κ : Type*} [Fintype ι] [Fintype κ] {x : ι → κ} {W : ι → Set κ} {n : ι → ℝ} {p p' : κ → ℝ}

/-- The support of a failure that is known: its piece alone. -/
def at_ (x : ι → κ) (i : ι) : Set κ := {x i}

open Classical in
/-- The page's `q_ik = p_k / p(W_i)`, for `k` in the window, and 0 outside it. -/
noncomputable def shareIn (W : ι → Set κ) (p : κ → ℝ) (i : ι) (k : κ) : ℝ := if k ∈ W i then p k / massOf p (W i) else 0

open Classical in
/-- The page's `d_k`: the failures in the piece `k`. -/
noncomputable def failuresAt (x : ι → κ) (n : ι → ℝ) (k : κ) : ℝ := ∑ i, if x i = k then n i else 0

omit [Fintype ι] in
lemma sum_shareIn (hW : ∀ i, 0 < massOf p (W i)) (i : ι) : ∑ k, shareIn W p i k = 1 := by
  classical
  have : ∑ k, shareIn W p i k = (∑ k, if k ∈ W i then p k else 0) / massOf p (W i) := by
    rw [Finset.sum_div]; exact Finset.sum_congr rfl fun k _ => by unfold shareIn; split_ifs <;> simp
  rw [this]; exact div_self (hW i).ne'

omit [Fintype ι] in
lemma mass_at (hxW : ∀ i, x i ∈ W i) (hp : ∀ k, 0 < p k) (i : ι) : 0 < massOf p (at_ x i) ∧ 0 < massOf p (W i) := by
  have h : 0 < massOf p (at_ x i) := by rw [at_, massOf_singleton]; exact hp _
  exact ⟨h, h.trans_le (massOf_mono (fun k => (hp k).le) (singleton_subset_iff.2 (hxW i)))⟩

/-- `sum_i n_i q_ik` is `d_k` less `p_k D_k`. -/
lemma sum_shareIn_rows (hp : ∀ k, 0 < p k) (k : κ) :
    failuresAt x n k - ∑ i, n i * shareIn W p i k = p k * pieceSlope (at_ x) W n p k := by
  classical
  rw [failuresAt, pieceSlope, mul_sub, Finset.mul_sum, Finset.mul_sum]
  congr 1
  · refine Finset.sum_congr rfl fun i _ => ?_
    by_cases h : x i = k
    · subst h
      rw [ite_eq_left rfl, ite_eq_left (show x i ∈ at_ x i from rfl), at_, massOf_singleton, mul_div_cancel₀ _ (hp _).ne']
    · rw [ite_eq_right h, ite_eq_right (show k ∉ at_ x i from fun h' => h (Eq.symm h')), mul_zero]
  · refine Finset.sum_congr rfl fun i _ => ?_
    unfold shareIn; split_ifs <;> ring

/-- **The ceiling behind Theorem 15** (Jensen): take any distributions `r i` on the windows, that put together give every piece its
failures. Then no masses are more likely than `exp (sum n_i sum_k r_ik log r_ik)`. -/
theorem exact_dual (hxW : ∀ i, x i ∈ W i) (hn : ∀ i, 0 < n i) (hp : ∀ k, 0 < p k) {r : ι → κ → ℝ} (h0 : ∀ i k, 0 ≤ r i k)
    (hr : ∀ i, ∀ k ∉ W i, r i k = 0) (h1 : ∀ i, ∑ k, r i k = 1) (hd : ∀ k, ∑ i, n i * r i k = failuresAt x n k) :
    log (pieceLik (at_ x) W n p) ≤ ∑ i, n i * ∑ k, r i k * log (r i k) := by
  classical
  rw [log_pieceLik_sub (fun i => (mass_at hxW hp i).1) fun i => (mass_at hxW hp i).2]
  have e1 : ∑ i, n i * log (massOf p (at_ x i)) = ∑ i, n i * ∑ k, r i k * log (p k) := by
    have a : ∑ i, n i * log (massOf p (at_ x i)) = ∑ k, failuresAt x n k * log (p k) := by
      simp only [failuresAt, Finset.sum_mul]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Finset.sum_eq_single (x i) (fun k _ hk => by rw [ite_eq_right (Ne.symm hk), zero_mul]) (fun h => absurd (Finset.mem_univ _) h),
        ite_eq_left rfl, at_, massOf_singleton]
    rw [a]
    simp only [← hd, Finset.sum_mul, Finset.mul_sum]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun k _ => by ring
  have e2 : ∑ i, n i * (log (massOf p (at_ x i)) - log (massOf p (W i))) = ∑ i, n i * ∑ k, r i k * (log (p k) - log (massOf p (W i))) := by
    simp only [mul_sub, Finset.sum_sub_distrib]
    rw [e1]; congr 1
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← Finset.sum_mul, h1, one_mul]
  rw [e2]
  refine Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left ?_ (hn i).le
  -- one row: `log t ≤ t - 1`
  have hWp := (mass_at hxW hp i).2
  have key : ∀ k, r i k * (log (p k) - log (massOf p (W i))) - r i k * log (r i k) ≤ shareIn W p i k - r i k := fun k => by
    by_cases hk : k ∈ W i
    · rw [shareIn, ite_eq_left hk]
      rcases (h0 i k).eq_or_lt with h | h
      · rw [← h]; simpa using (div_pos (hp k) hWp).le
      · have := log_le_sub_one_of_pos (div_pos (div_pos (hp k) hWp) h)
        rw [log_div (div_pos (hp k) hWp).ne' h.ne', log_div (hp k).ne' hWp.ne'] at this
        have := mul_le_mul_of_nonneg_left this h.le
        have e : r i k * (p k / massOf p (W i) / r i k - 1) = p k / massOf p (W i) - r i k := by field_simp
        rw [e] at this; linarith
    · rw [hr i k hk, shareIn, ite_eq_right hk]; simp
  have := Finset.sum_le_sum fun k (_ : k ∈ Finset.univ) => key k
  rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib, h1, sum_shareIn (fun i => (mass_at hxW hp i).2)] at this
  linarith

/-- What the ceiling is at the shares of the masses themselves. -/
lemma lik_of_shares (hxW : ∀ i, x i ∈ W i) (hp : ∀ k, 0 < p k) {r : ι → κ → ℝ}
    (hr : ∀ i, ∀ k ∉ W i, r i k = 0) (h1 : ∀ i, ∑ k, r i k = 1) (hd : ∀ k, ∑ i, n i * r i k = failuresAt x n k) :
    ∑ i, n i * ∑ k, r i k * log (shareIn W p i k) = log (pieceLik (at_ x) W n p) := by
  classical
  rw [log_pieceLik_sub (fun i => (mass_at hxW hp i).1) fun i => (mass_at hxW hp i).2]
  have a : ∑ i, n i * log (massOf p (at_ x i)) = ∑ i, n i * ∑ k, r i k * log (p k) := by
    have a : ∑ i, n i * log (massOf p (at_ x i)) = ∑ k, failuresAt x n k * log (p k) := by
      simp only [failuresAt, Finset.sum_mul]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Finset.sum_eq_single (x i) (fun k _ hk => by rw [ite_eq_right (Ne.symm hk), zero_mul]) (fun h => absurd (Finset.mem_univ _) h),
        ite_eq_left rfl, at_, massOf_singleton]
    rw [a]
    simp only [← hd, Finset.sum_mul, Finset.mul_sum]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun k _ => by ring
  have e : ∀ i, ∑ k, r i k * log (shareIn W p i k) = ∑ k, r i k * log (p k) - log (massOf p (W i)) := fun i => by
    have : ∀ k, r i k * log (shareIn W p i k) = r i k * log (p k) - r i k * log (massOf p (W i)) := fun k => by
      by_cases hk : k ∈ W i
      · rw [shareIn, ite_eq_left hk, log_div (hp k).ne' (mass_at hxW hp i).2.ne', mul_sub]
      · rw [hr i k hk]; simp
    rw [Finset.sum_congr rfl fun k _ => this k, Finset.sum_sub_distrib, ← Finset.sum_mul, h1, one_mul]
  simp only [e, mul_sub, Finset.sum_sub_distrib, a]

/-- Rivals that give some failure the chance 0 are out: every other allowed one has all masses above 0. -/
lemma pos_of_lik (hcov : ∀ k, ∃ i, x i = k) (hn : ∀ i, 0 < n i) (hp : ∀ k, 0 ≤ p k) (h : 0 < pieceLik (at_ x) W n p) (k : κ) : 0 < p k := by
  obtain ⟨i, rfl⟩ := hcov k
  have := support_pos hn hp h i
  rwa [at_, massOf_singleton] at this

/-- **Theorem 15**, first sentence, in its general form: masses at which every slope is 0 are a best answer. -/
theorem exact_flat_best (hxW : ∀ i, x i ∈ W i) (hcov : ∀ k, ∃ i, x i = k) (hn : ∀ i, 0 < n i) (hp : ∀ k, 0 < p k)
    (hD : ∀ k, pieceSlope (at_ x) W n p k = 0) : PieceBest (at_ x) W n p := by
  refine ⟨fun k => (hp k).le, fun i => (mass_at hxW hp i).2, fun q hq _ => ?_⟩
  have hSW : ∀ i, at_ x i ⊆ W i := fun i => singleton_subset_iff.2 (hxW i)
  have nn : 0 ≤ pieceLik (at_ x) W n q := Finset.prod_nonneg fun i _ => rpow_nonneg (ratio_mem hSW hq i).1 _
  have pp : 0 < pieceLik (at_ x) W n p := pieceLik_pos hSW (fun k => (hp k).le) fun i => (mass_at hxW hp i).1
  rcases nn.eq_or_lt with h0 | h0
  · rw [← h0]; exact pp.le
  have hq' := pos_of_lik hcov hn hq h0
  have r1 : ∀ i, ∀ k ∉ W i, shareIn W p i k = 0 := fun i k hk => ite_eq_right hk
  have r2 := sum_shareIn (W := W) (p := p) fun i => (mass_at hxW hp i).2
  have r3 : ∀ k, ∑ i, n i * shareIn W p i k = failuresAt x n k := fun k => by
    have := sum_shareIn_rows (x := x) (W := W) (n := n) hp k; rw [hD, mul_zero] at this; linarith
  have r0 : ∀ i k, 0 ≤ shareIn W p i k := fun i k => by
    unfold shareIn; split_ifs; exacts [(div_pos (hp k) (mass_at hxW hp i).2).le, le_rfl]
  have := exact_dual hxW hn hq' r0 r1 r2 r3
  rw [lik_of_shares hxW hp r1 r2 r3] at this
  exact (log_le_log_iff h0 pp).1 this

/-- **Theorem 15**, first sentence: *with exact failures, whatever the windows, every peak is a best answer.* (`x` onto the
pieces: the pieces kept are those in which some unit failed. A top is a point near which nothing is higher; every peak is one.) -/
theorem exact_top_best [Nonempty ι] (hxW : ∀ i, x i ∈ W i) (hcov : ∀ k, ∃ i, x i = k) (hn : ∀ i, 0 < n i)
    (h : IsTopOf (pieceLik (at_ x) W n) (Masses W) p) : PieceBest (at_ x) W n p := by
  have hSW : ∀ i, at_ x i ⊆ W i := fun i => singleton_subset_iff.2 (hxW i)
  obtain ⟨pos, hD⟩ := slope_nonpos_of_top hSW (fun i => singleton_nonempty _) hn h
  have hp : ∀ k, 0 < p k := fun k => by
    obtain ⟨i, rfl⟩ := hcov k; have := pos i; rwa [at_, massOf_singleton] at this
  refine exact_flat_best hxW hcov hn hp fun k => ?_
  exact (mul_eq_zero.1 (mul_slope_eq_zero h.1.1.1 pos h.1.2 hD k)).resolve_left (hp k).ne'

end AnyPieces

/-! ## The ceiling, with the pieces in order -/

section Ordered

variable {ι : Type*} [Fintype ι] {K : ℕ} {x : ι → Fin (K + 1)} {W : ι → Set (Fin (K + 1))} {n : ι → ℝ} {p p' : Fin (K + 1) → ℝ}

/-- The page's `phi_k`: what the failures up to `k` are more than the masses say. -/
noncomputable def missing (x : ι → Fin (K + 1)) (W : ι → Set (Fin (K + 1))) (n : ι → ℝ) (p : Fin (K + 1) → ℝ) (k : Fin (K + 1)) : ℝ :=
  ∑ j with j ≤ k, (failuresAt x n j - ∑ i, n i * shareIn W p i j)

omit [Fintype ι] in
/-- "Such a row exists, as in one block the windows, which are runs, overlap from end to end." -/
theorem exists_row_across (hW : ∀ i, (W i).OrdConnected)
    (hblock : ∀ a b : Fin (K + 1), Relation.ReflTransGen (fun a b => ∃ i, a ∈ W i ∧ b ∈ W i) a b) (k : Fin K) :
    ∃ i, k.castSucc ∈ W i ∧ k.succ ∈ W i := by
  by_contra hno
  push Not at hno
  have key : ∀ a b, Relation.ReflTransGen (fun a b => ∃ i, a ∈ W i ∧ b ∈ W i) a b → a ≤ k.castSucc → b ≤ k.castSucc := by
    intro a b h ha
    induction h with
    | refl => exact ha
    | tail _ h ih =>
      obtain ⟨i, h1, h2⟩ := h
      by_contra hb
      have hb : k.succ ≤ _ := Fin.castSucc_lt_iff_succ_le.1 (not_le.1 hb)
      have hlt : k.castSucc ≤ k.succ := Fin.castSucc_lt_succ.le
      exact hno i ((hW i).out h1 h2 ⟨ih, hlt.trans hb⟩) ((hW i).out h1 h2 ⟨ih.trans hlt, hb⟩)
  exact absurd (key _ _ (hblock k.castSucc k.succ) le_rfl) (not_le.2 Fin.castSucc_lt_succ)

/-! ### Moving a little from piece to piece -/

section Moves

variable {c : Fin K → ι} {phi : Fin K → ℝ} {f : Fin K → Fin (K + 1)}

open Classical in
/-- `phi k` is put to the piece `f k` in the row `c k`. -/
noncomputable def put (c : Fin K → ι) (f : Fin K → Fin (K + 1)) (phi : Fin K → ℝ) (i : ι) (j : Fin (K + 1)) : ℝ :=
  ∑ k, if c k = i ∧ f k = j then phi k else 0

omit [Fintype ι] in
lemma put_at (hf : Function.Injective f) (phi : Fin K → ℝ) (k : Fin K) : put c f phi (c k) (f k) = phi k := by
  classical
  rw [put, Finset.sum_eq_single k (fun l _ hl => ite_eq_right fun h => hl (hf h.2)) fun h => absurd (Finset.mem_univ k) h]
  simp

omit [Fintype ι] in
lemma put_cases (i : ι) (j : Fin (K + 1)) :
    (∃ k, c k = i ∧ f k = j) ∨ ∀ phi : Fin K → ℝ, put c f phi i j = 0 := by
  classical
  by_cases h : ∃ k, c k = i ∧ f k = j
  · exact .inl h
  · push Not at h
    exact .inr fun phi => Finset.sum_eq_zero fun k _ => ite_eq_right fun h' => h k h'.1 h'.2

omit [Fintype ι] in
lemma put_sq (hf : Function.Injective f) (i : ι) (j : Fin (K + 1)) : put c f phi i j ^ 2 = put c f (fun k => phi k ^ 2) i j := by
  rcases put_cases (c := c) (f := f) i j with ⟨k, rfl, rfl⟩ | h
  · rw [put_at hf, put_at hf]
  · rw [h, h]; ring

omit [Fintype ι] in
lemma sum_put_row (i : ι) : ∑ j, put c f phi i j = ∑ k, (open Classical in if c k = i then phi k else 0) := by
  classical
  unfold put
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun k _ => ?_
  by_cases h : c k = i <;> simp [h]

lemma sum_put_col (j : Fin (K + 1)) : ∑ i, put c f phi i j = ∑ k, (open Classical in if f k = j then phi k else 0) := by
  classical
  unfold put
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun k _ => ?_
  by_cases h : f k = j <;> simp [h]

lemma sum_put_mul (w : ι → Fin (K + 1) → ℝ) : ∑ i, ∑ j, put c f phi i j * w i j = ∑ k, phi k * w (c k) (f k) := by
  classical
  unfold put
  simp only [Finset.sum_mul]
  have : ∀ i, ∑ j, ∑ k, (if c k = i ∧ f k = j then phi k else 0) * w i j = ∑ k, ∑ j, (if c k = i ∧ f k = j then phi k else 0) * w i j :=
    fun i => Finset.sum_comm
  simp only [this]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [Finset.sum_eq_single (c k) (fun i _ hi => Finset.sum_eq_zero fun j _ => by rw [ite_eq_right fun h => hi h.1.symm, zero_mul])
    fun h => absurd (Finset.mem_univ _) h, Finset.sum_eq_single (f k) (fun j _ hj => by rw [ite_eq_right fun h => hj h.2.symm, zero_mul])
    fun h => absurd (Finset.mem_univ _) h]
  simp

end Moves

/-- What is missing at `j` is the difference of two neighbours of `phi`. -/
lemma missing_diff (e : Fin (K + 1) → ℝ) (h : ∑ j, e j = 0) (j : Fin (K + 1)) :
    ∑ k : Fin K, (if k.castSucc = j then ∑ l with l ≤ k.castSucc, e l else 0) -
      ∑ k : Fin K, (if k.succ = j then ∑ l with l ≤ k.castSucc, e l else 0) = e j := by
  have h1 : ∑ k : Fin K, (if k.castSucc = j then ∑ l with l ≤ k.castSucc, e l else 0) = ∑ l with l ≤ j, e l := by
    refine Fin.lastCases ?_ (fun m => ?_) j
    · rw [Finset.sum_eq_zero fun k _ => ite_eq_right (Fin.castSucc_lt_last k).ne]
      simp [Fin.le_last, h]
    · rw [Finset.sum_eq_single m (fun k _ hk => ite_eq_right fun h' => hk (Fin.castSucc_injective _ h')) fun h => absurd (Finset.mem_univ _) h]
      simp
  have h2 : ∑ k : Fin K, (if k.succ = j then ∑ l with l ≤ k.castSucc, e l else 0) = ∑ l with l < j, e l := by
    refine Fin.cases ?_ (fun m => ?_) j
    · rw [Finset.sum_eq_zero fun k _ => ite_eq_right (Fin.succ_ne_zero k)]
      simp
    · rw [Finset.sum_eq_single m (fun k _ hk => ite_eq_right fun h' => hk (Fin.succ_injective _ h')) fun h => absurd (Finset.mem_univ _) h,
        ite_eq_left rfl]
      refine Finset.sum_congr (Finset.ext fun l => ?_) fun _ _ => rfl
      simp only [Finset.mem_filter, Finset.mem_univ, true_and]
      rw [Fin.le_castSucc_iff]
  have h3 : Finset.univ.filter (· ≤ j) = insert j (Finset.univ.filter (· < j)) := by ext l; simp [le_iff_eq_or_lt]
  rw [h1, h2, h3, Finset.sum_insert (by simp)]; ring

/-- **Theorem 15**, the ceiling. Let every piece have some mass. For each piece `k` but the last let `c k` be a row whose window
holds `k` and `k + 1`, with `m_k = n / p(W)` of that row. If `|phi_k| ≤ m_k min(p_k, p_{k+1}) / 2` for every `k`, then no masses
have a log-likelihood that is higher by more than `sum_k (2 phi_k^2 / m_k) (1 / p_k + 1 / p_{k+1})`. (That there is such a row,
for windows that are runs and pieces in one block, is `exists_row_across`.) -/
theorem exact_ceiling (hxW : ∀ i, x i ∈ W i) (hcov : ∀ k, ∃ i, x i = k) (hn : ∀ i, 0 < n i) (hp : ∀ k, 0 < p k)
    (c : Fin K → ι) (hc : ∀ k, k.castSucc ∈ W (c k) ∧ k.succ ∈ W (c k))
    (hphi : ∀ k : Fin K, |missing x W n p k.castSucc| ≤ 1 / 2 * (n (c k) / massOf p (W (c k))) * min (p k.castSucc) (p k.succ))
    {p' : Fin (K + 1) → ℝ} (hp' : ∀ k, 0 ≤ p' k) (h' : 0 < pieceLik (at_ x) W n p') :
    log (pieceLik (at_ x) W n p') - log (pieceLik (at_ x) W n p) ≤
      ∑ k : Fin K, 2 * missing x W n p k.castSucc ^ 2 / (n (c k) / massOf p (W (c k))) * (1 / p k.castSucc + 1 / p k.succ) := by
  classical
  have hWp : ∀ i, 0 < massOf p (W i) := fun i => (mass_at hxW hp i).2
  set phi : Fin K → ℝ := fun k => missing x W n p k.castSucc with hphi_def
  set a := put c Fin.castSucc phi with ha
  set b := put c Fin.succ phi with hb
  have ic := Fin.castSucc_injective K
  have is := Fin.succ_injective K
  -- each move is at most half of what is there
  have small : ∀ (f : Fin K → Fin (K + 1)), Function.Injective f → (∀ k, f k ∈ W (c k)) → (∀ k, min (p k.castSucc) (p k.succ) ≤ p (f k)) →
      ∀ i j, |put c f phi i j| ≤ 1 / 2 * (n i * shareIn W p i j) := fun f hf hfW hfp i j => by
    rcases put_cases (c := c) (f := f) i j with ⟨k, rfl, rfl⟩ | h
    · rw [put_at hf, shareIn, ite_eq_left (hfW k)]
      refine (hphi k).trans ?_
      have := mul_le_mul_of_nonneg_left (hfp k) (show 0 ≤ 1 / 2 * (n (c k) / massOf p (W (c k))) by have := hn (c k); have := hWp (c k); positivity)
      refine this.trans (le_of_eq (by ring))
    · rw [h, abs_zero]
      have : 0 ≤ shareIn W p i j := by unfold shareIn; split_ifs; exacts [(div_pos (hp j) (hWp i)).le, le_rfl]
      have := hn i; positivity
  have sa := small Fin.castSucc ic (fun k => (hc k).1) fun k => min_le_left _ _
  have sb := small Fin.succ is (fun k => (hc k).2) fun k => min_le_right _ _
  have q0 : ∀ i j, j ∉ W i → shareIn W p i j = 0 := fun i j hj => ite_eq_right hj
  have qnn : ∀ i j, 0 ≤ shareIn W p i j := fun i j => by unfold shareIn; split_ifs; exacts [(div_pos (hp j) (hWp i)).le, le_rfl]
  let r : ι → Fin (K + 1) → ℝ := fun i j => shareIn W p i j + (a i j - b i j) / n i
  have r_out : ∀ i, ∀ j ∉ W i, r i j = 0 := fun i j hj => by
    have h1 := sa i j; have h2 := sb i j
    rw [q0 i j hj, mul_zero, mul_zero] at h1 h2
    have h1 := abs_eq_zero.1 (le_antisymm h1 (abs_nonneg _)); have h2 := abs_eq_zero.1 (le_antisymm h2 (abs_nonneg _))
    simp only [r, q0 i j hj, ha, hb, h1, h2]; simp
  have r_nn : ∀ i j, 0 ≤ r i j := fun i j => by
    have h1 := (abs_le.1 (sa i j)).1; have h2 := (abs_le.1 (sb i j)).2
    have : r i j = (n i * shareIn W p i j + (a i j - b i j)) / n i := by simp only [r]; have := (hn i).ne'; field_simp
    rw [this]; exact div_nonneg (by simp only [ha, hb]; linarith) (hn i).le
  have r_row0 : ∀ i, ∑ j, (a i j - b i j) = 0 := fun i => by
    rw [Finset.sum_sub_distrib, ha, hb, sum_put_row, sum_put_row, sub_self]
  have r_row : ∀ i, ∑ j, r i j = 1 := fun i => by
    simp only [r, Finset.sum_add_distrib, ← Finset.sum_div, r_row0]
    rw [sum_shareIn hWp]; simp
  have total : ∑ j, (failuresAt x n j - ∑ i, n i * shareIn W p i j) = 0 := by
    have t1 : ∑ j, failuresAt x n j = ∑ i, n i := by
      unfold failuresAt; rw [Finset.sum_comm]
      exact Finset.sum_congr rfl fun i _ => (Finset.sum_eq_single (x i) (fun j _ hj => ite_eq_right (Ne.symm hj))
        fun h => absurd (Finset.mem_univ _) h).trans (ite_eq_left rfl)
    have t2 : ∑ j, ∑ i, n i * shareIn W p i j = ∑ i, n i := by
      rw [Finset.sum_comm]; exact Finset.sum_congr rfl fun i _ => by rw [← Finset.mul_sum, sum_shareIn hWp, mul_one]
    rw [Finset.sum_sub_distrib, t1, t2, sub_self]
  have r_col : ∀ j, ∑ i, n i * r i j = failuresAt x n j := fun j => by
    have h1 : ∀ i, n i * r i j = n i * shareIn W p i j + (a i j - b i j) := fun i => by simp only [r]; have := (hn i).ne'; field_simp
    simp only [h1, Finset.sum_add_distrib, Finset.sum_sub_distrib]
    rw [ha, hb, sum_put_col, sum_put_col]
    have := missing_diff (fun j => failuresAt x n j - ∑ i, n i * shareIn W p i j) total j
    simp only [hphi_def, missing]
    linarith
  have up := exact_dual hxW hn (pos_of_lik hcov hn hp' h') r_nn r_out r_row r_col
  have eq := lik_of_shares (n := n) hxW hp r_out r_row r_col
  rw [← eq]
  -- row by row: a mean of logs of ratios is at most a sum of squares
  have term : ∀ i, ∑ j, r i j * log (r i j) - ∑ j, r i j * log (shareIn W p i j) ≤ ∑ j, ((a i j - b i j) / n i) ^ 2 / shareIn W p i j := fun i => by
    have key : ∀ j, r i j * log (r i j) - r i j * log (shareIn W p i j) ≤ ((a i j - b i j) / n i) ^ 2 / shareIn W p i j + (a i j - b i j) / n i := fun j => by
      by_cases hj : j ∈ W i
      · have qp : 0 < shareIn W p i j := by rw [shareIn, ite_eq_left hj]; exact div_pos (hp j) (hWp i)
        have hrq : r i j = shareIn W p i j + (a i j - b i j) / n i := rfl
        rcases (r_nn i j).eq_or_lt with h | h
        · have : (a i j - b i j) / n i = -shareIn W p i j := by linarith
          rw [← h, this, neg_sq, sq, mul_div_assoc, div_self qp.ne']; simp
        · have h1 := log_le_sub_one_of_pos (div_pos h qp)
          rw [log_div h.ne' qp.ne'] at h1
          have h2 := mul_le_mul_of_nonneg_left h1 h.le
          have e3 : r i j * (r i j / shareIn W p i j - 1) = ((a i j - b i j) / n i) ^ 2 / shareIn W p i j + (a i j - b i j) / n i := by
            rw [hrq]; generalize (a i j - b i j) / n i = t; field_simp; ring
          rw [e3, mul_sub] at h2; exact h2
      · have h1 := r_out i j hj
        have : (a i j - b i j) / n i = 0 := by have : r i j = shareIn W p i j + (a i j - b i j) / n i := rfl; rw [q0 i j hj, h1] at this; linarith
        rw [h1, this]; simp
    have := Finset.sum_le_sum fun j (_ : j ∈ Finset.univ) => key j
    rw [Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.sum_div, r_row0, zero_div, add_zero] at this
    exact this
  have h1 : ∑ i, n i * ∑ j, r i j * log (r i j) - ∑ i, n i * ∑ j, r i j * log (shareIn W p i j) ≤
      ∑ i, n i * ∑ j, ((a i j - b i j) / n i) ^ 2 / shareIn W p i j := by
    rw [← Finset.sum_sub_distrib]
    exact Finset.sum_le_sum fun i _ => by rw [← mul_sub]; exact mul_le_mul_of_nonneg_left (term i) (hn i).le
  have h2 : ∑ i, n i * ∑ j, ((a i j - b i j) / n i) ^ 2 / shareIn W p i j ≤
      ∑ i, ∑ j, (a i j ^ 2 * (2 / (n i * shareIn W p i j)) + b i j ^ 2 * (2 / (n i * shareIn W p i j))) := by
    refine Finset.sum_le_sum fun i _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun j _ => ?_
    have hni := hn i
    rcases (qnn i j).eq_or_lt with h | h
    · rw [← h]; simp
    · have e : n i * (((a i j - b i j) / n i) ^ 2 / shareIn W p i j) = (a i j - b i j) ^ 2 * (1 / (n i * shareIn W p i j)) := by field_simp
      have e2 : a i j ^ 2 * (2 / (n i * shareIn W p i j)) + b i j ^ 2 * (2 / (n i * shareIn W p i j)) =
          (2 * a i j ^ 2 + 2 * b i j ^ 2) * (1 / (n i * shareIn W p i j)) := by ring
      rw [e, e2]
      exact mul_le_mul_of_nonneg_right (by nlinarith [sq_nonneg (a i j + b i j)]) (by positivity)
  have h3 : ∑ i, ∑ j, (a i j ^ 2 * (2 / (n i * shareIn W p i j)) + b i j ^ 2 * (2 / (n i * shareIn W p i j))) =
      ∑ k : Fin K, 2 * phi k ^ 2 / (n (c k) / massOf p (W (c k))) * (1 / p k.castSucc + 1 / p k.succ) := by
    simp only [Finset.sum_add_distrib, ha, hb, put_sq ic, put_sq is]
    rw [sum_put_mul, sum_put_mul, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [shareIn, ite_eq_left (hc k).1, shareIn, ite_eq_left (hc k).2]
    have := (hn (c k)).ne'; have := (hWp (c k)).ne'; have := (hp k.castSucc).ne'; have := (hp k.succ).ne'
    field_simp
  linarith

#print axioms exact_dual
#print axioms exact_flat_best
#print axioms exact_top_best
#print axioms exists_row_across
#print axioms exact_ceiling

end Ordered

end Surpyval.NonparametricExactPeaks
