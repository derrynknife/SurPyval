import SurpyvalProofs.CountsRowBend
import SurpyvalProofs.CountsNegBinExists

/-!
# The NegativeBinomial below `r = 1`

Parts (ii) and (iii) of the proof of **Theorem 15a** of `docs/proofs/counts.rst`.

* (ii) `size_convex`: on `[r₀, r₁]` the log-likelihood at a given `p` bends down by at most the sum of `n ∑ 1 / (r₀ + j) ^ 2`, over `j < b`, the whole series for a unit still running (`sizeBend`).
* (iii) `nearBound rows r`: the page's bound near `r = 0`. `below_nearBound`: no member with a size up to `r ≤ 1` is above it, and so no `N_w`. `nearBound_reached`: when it comes under a level.
-/

open Real Set Filter Topology

namespace Surpyval.CountsNearZero

open CountsDefinitions CountsOneNumber CountsPoisson CountsLaws CountsMembers CountsNegBinExists CountsRowBend

variable {rows : List Row}

/-! ## (ii) -/

/-- The sum of `1 / (r₀ + j) ^ 2` over `j < b`. -/
noncomputable def lateSquares (r₀ : ℝ) : ℕ∞ → ℝ
  | ⊤ => ∑' j : ℕ, 1 / (r₀ + j) ^ 2
  | (b : ℕ) => ∑ j ∈ Finset.range b, 1 / (r₀ + j) ^ 2

/-- The page's `K` of (ii). -/
noncomputable def sizeBend (rows : List Row) (r₀ : ℝ) : ℝ := (rows.map fun r => r.n * lateSquares r₀ r.b).sum

lemma squares_summable {r₀ : ℝ} (h0 : 0 < r₀) : Summable fun j : ℕ => 1 / (r₀ + j) ^ 2 := by
  have h := (Real.summable_one_div_nat_add_rpow r₀ 2).2 (by norm_num)
  refine h.congr fun n => ?_
  have : 0 < r₀ + n := by positivity
  rw [add_comm, abs_of_pos this]; norm_cast

lemma size_smooth {p r₀ r₁ : ℝ} (h0 : 0 < r₀) (p0 : 0 < p) (p1 : p < 1) (b : ℕ) :
    Smooth (fun r y => negBin r p y) (fun r y => ∑ j ∈ Finset.range y, 1 / (r + j) + log p) (fun r y => ∑ j ∈ Finset.range y, -(1 / (r + j) ^ 2)) r₀ r₁ b := by
  refine ⟨Ioi 0, isOpen_Ioi, fun x hx => h0.trans_le hx.1, fun r hr y _ => ⟨(negBin_law hr p0 p1).pos y, ?_, ?_⟩⟩
  · have hr : 0 < r := hr
    have d : HasDerivAt (fun r => ∑ j ∈ Finset.range y, (log (r + j) - log ((j:ℝ) + 1)) + (r * log p + y * log (1 - p))) (∑ j ∈ Finset.range y, 1 / (r + j) + 1 * log p) r := by
      have l3 : HasDerivAt (fun r => ∑ j ∈ Finset.range y, (log (r + j) - log ((j:ℝ) + 1))) (∑ j ∈ Finset.range y, 1 / (r + j)) r :=
        HasDerivAt.fun_sum fun j _ => (((hasDerivAt_id r).add_const (j:ℝ)).log (by simp only [id]; positivity)).sub_const _
      exact l3.add (((hasDerivAt_id r).mul_const (log p)).add_const _)
    refine (d.congr_of_eventuallyEq ?_).congr_deriv (by rw [one_mul])
    filter_upwards [lt_mem_nhds hr] with z hz
    have q := sub_pos.2 p1
    rw [negBin_eq_front, log_mul (front_pos hz y).ne' (by positivity), log_mul (by positivity) (by positivity), log_rpow p0, log_pow, front, log_prod fun j _ => by positivity]
    congr 1
    exact Finset.sum_congr rfl fun j _ => log_div (by positivity) (by positivity)
  · have hr : 0 < r := hr
    have l3 : HasDerivAt (fun r => ∑ j ∈ Finset.range y, 1 / (r + (j:ℝ))) (∑ j ∈ Finset.range y, -(1 / (r + j) ^ 2)) r := HasDerivAt.fun_sum fun j _ => by
      have hj : r + (j:ℝ) ≠ 0 := by positivity
      have := ((hasDerivAt_const r (1:ℝ)).div ((hasDerivAt_id r).add_const (j:ℝ)) hj)
      refine this.congr_deriv ?_
      simp only [id]; field_simp; ring
    exact l3.add_const _

lemma sum_later {r₀ r : ℝ} (h0 : 0 < r₀) (h : r₀ ≤ r) {y b : ℕ} (hy : y ≤ b) : ∑ j ∈ Finset.range y, 1 / (r + j) ^ 2 ≤ ∑ j ∈ Finset.range b, 1 / (r₀ + j) ^ 2 := by
  refine (Finset.sum_le_sum fun j _ => ?_).trans (Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_subset_range.2 hy) fun j _ _ => by positivity)
  have hr : 0 < r := h0.trans_le h
  exact one_div_le_one_div_of_le (by positivity) (pow_le_pow_left₀ (by positivity) (by linarith) 2)

/-- Part (ii) of the proof of Theorem 15a: on `[r₀, r₁]`, at a given `p`, the log-likelihood with `K r² / 2` added is convex. -/
theorem size_convex (hr : PlainRows rows) {p r₀ r₁ K : ℝ} (h0 : 0 < r₀) (p0 : 0 < p) (p1 : p < 1) (hK : sizeBend rows r₀ ≤ K) : ConvexOn ℝ (Icc r₀ r₁) fun r => logLik rows (negBin r p) + K / 2 * r ^ 2 := by
  have law := fun {r : ℝ} (hr : r ∈ Icc r₀ r₁) => negBin_law (h0.trans_le hr.1) p0 p1
  have mean : ∀ {k : ℝ} {b : ℕ}, ∑ j ∈ Finset.range b, 1 / (r₀ + j) ^ 2 ≤ k → ∀ {s : ℕ}, ∀ x ∈ Icc r₀ r₁, -k * ∑ y ∈ Finset.Icc s b, negBin x p y ≤ ∑ y ∈ Finset.Icc s b, negBin x p y * ∑ j ∈ Finset.range y, -(1 / (x + j) ^ 2) := by
    intro k b hk s x hx
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun y hy => ?_
    have h1 := (sum_later h0 hx.1 (Finset.mem_Icc.1 hy).2).trans hk
    have h2 := ((law hx).pos y).le
    rw [Finset.sum_neg_distrib, mul_comm]
    exact mul_le_mul_of_nonneg_left (neg_le_neg h1) h2
  refine rows_convex hr (f := fun r => negBin r p) (κ := fun r => lateSquares r₀ r.b) (fun r m => ?_) hK
  have ho := (hr.legal r m).order
  generalize r.b = b at ho
  induction b with
  | top =>
    refine tail_convex (fun x hx => law hx) (fun b => size_smooth h0 p0 p1 b) fun b _ x hx => mean ?_ x hx
    exact (squares_summable h0).sum_le_tsum _ fun j _ => by positivity
  | coe b => exact row_convex (by exact_mod_cast ho) (size_smooth h0 p0 p1 b) (mean le_rfl)

/-! ## (iii) -/

/-- The rows of a kind, by weight: those that end and do not start late, and those that do not end. -/
noncomputable def endWeight (rows : List Row) : ℝ := (rows.map fun r => if r.b = ⊤ then 0 else if r.s = 0 then r.n else 0).sum
noncomputable def lateWeight (rows : List Row) : ℝ := (rows.map fun r => if r.b = ⊤ then r.n else 0).sum

/-- The largest end of the rows that end and do not start late. -/
noncomputable def largestEnd : List Row → ℕ
  | [] => 0
  | r :: k => max (if r.b = ⊤ then 0 else if r.s = 0 then r.b.toNat else 0) (largestEnd k)

/-- The logs of the bounds of the rows that start late and end. -/
noncomputable def bothLogs (rows : List Row) (r : ℝ) : ℝ := (rows.map fun q => if q.b = ⊤ then 0 else if q.s = 0 then 0 else q.n * log (min 1 (r * (q.b.toNat - q.s + 1)))).sum

/-- The page's best `w`. -/
noncomputable def bestW (rows : List Row) (r : ℝ) : ℝ := min 1 ((1 + r * largestEnd rows) * lateWeight rows / (endWeight rows + lateWeight rows))

/-- The page's bound near `r = 0`. -/
noncomputable def nearBound (rows : List Row) (r : ℝ) : ℝ := bothLogs rows r + (endWeight rows * log (1 + r * largestEnd rows - bestW rows r) + lateWeight rows * log (bestW rows r))

lemma mass_small {r p : ℝ} (h0 : 0 < r) (h1 : r ≤ 1) (p0 : 0 < p) (p1 : p < 1) {y : ℕ} (hy : 1 ≤ y) : negBin r p y ≤ r := by
  obtain ⟨y, rfl⟩ := Nat.exists_eq_add_of_le' hy
  have q := sub_pos.2 p1
  have a : ∏ j ∈ Finset.range (y + 1), ((r + (j:ℝ)) * (1 - p) / (j + 1)) ≤ r := by
    rw [Finset.prod_range_succ']
    have b : ∏ j ∈ Finset.range y, ((r + ((j + 1 : ℕ) : ℝ)) * (1 - p) / (((j + 1 : ℕ) : ℝ) + 1)) ≤ 1 := by
      refine Finset.prod_le_one₀ (fun j _ => by positivity) fun j _ => ?_
      rw [div_le_one (by positivity)]
      have : (0:ℝ) ≤ j := Nat.cast_nonneg j
      push_cast; nlinarith
    have c : (r + ((0 : ℕ) : ℝ)) * (1 - p) / (((0 : ℕ) : ℝ) + 1) ≤ r := by simp; nlinarith
    have d : 0 ≤ (r + ((0 : ℕ) : ℝ)) * (1 - p) / (((0 : ℕ) : ℝ) + 1) := by positivity
    calc _ ≤ 1 * r := mul_le_mul b c d zero_le_one
      _ = r := one_mul r
  have e : 0 ≤ ∏ j ∈ Finset.range (y + 1), ((r + (j:ℝ)) * (1 - p) / (j + 1)) := Finset.prod_nonneg fun j _ => by positivity
  calc negBin r p (y + 1) ≤ 1 * r := mul_le_mul (rpow_le_one p0.le p1.le h0.le) a e zero_le_one
    _ = r := one_mul r

lemma largest_ge {r : Row} (m : r ∈ rows) (hb : r.b ≠ ⊤) (hs : r.s = 0) : r.b.toNat ≤ largestEnd rows := by
  induction rows with
  | nil => simp at m
  | cons q k ih =>
    rcases List.mem_cons.1 m with rfl | m
    · refine le_trans ?_ (le_max_left _ _); simp [hb, hs]
    · exact (ih m).trans (le_max_right _ _)

lemma weights_nonneg (hr : ∀ r ∈ rows, r.Legal) : 0 ≤ endWeight rows ∧ 0 ≤ lateWeight rows := by
  constructor
  · refine List.sum_nonneg ?_
    simp only [List.mem_map, forall_exists_index, and_imp, forall_apply_eq_imp_iff₂]
    intro r m; split_ifs <;> simp [(hr r m).weight.le]
  · refine List.sum_nonneg ?_
    simp only [List.mem_map, forall_exists_index, and_imp, forall_apply_eq_imp_iff₂]
    intro r m; split_ifs <;> simp [(hr r m).weight.le]

/-- `E log (c - w) + L log w` is highest at `w = min 1 (c L / (E + L))`, for `0 < w < 1` and `c ≥ 1`. -/
lemma share_bound {E L c w : ℝ} (hE : 0 ≤ E) (hL : 0 ≤ L) (hc : 1 ≤ c) (h0 : 0 < w) (h1 : w < 1) :
    E * log (c - w) + L * log w ≤ E * log (c - min 1 (c * L / (E + L))) + L * log (min 1 (c * L / (E + L))) := by
  rcases hE.eq_or_lt with rfl | hE
  · rcases hL.eq_or_lt with rfl | hL
    · simp
    · have : c * L / (0 + L) = c := by rw [zero_add]; field_simp
      rw [this, min_eq_left hc]
      have := log_nonpos h0.le h1.le
      simp only [zero_mul, zero_add, log_one, mul_zero]
      exact mul_nonpos_of_nonneg_of_nonpos hL.le this
  rcases hL.eq_or_lt with rfl | hL
  · simp only [mul_zero, zero_div, add_zero, zero_mul]
    rw [min_eq_right zero_le_one, sub_zero]
    exact mul_le_mul_of_nonneg_left (log_le_log (by linarith) (by linarith)) hE.le
  -- the tangent at the best `w`
  have s : 0 < E + L := by positivity
  set v := min 1 (c * L / (E + L)) with hv
  have v0 : 0 < v := lt_min one_pos (by positivity)
  have hcv : 0 < c - v := by
    rcases min_choice 1 (c * L / (E + L)) with h | h
    · rw [← hv] at h
      have h2 : v ≤ c * L / (E + L) := min_le_right _ _
      rw [h, le_div_iff₀ s] at h2
      rw [h]; by_contra hn
      have : c = 1 := by linarith
      rw [this] at h2; linarith
    · rw [← hv] at h
      rw [h, sub_pos, div_lt_iff₀ s]; nlinarith
  have hcw : 0 < c - w := by linarith
  have t1 := log_le_sub_one_of_pos (div_pos hcw hcv)
  have t2 := log_le_sub_one_of_pos (div_pos h0 v0)
  rw [log_div hcw.ne' hcv.ne'] at t1
  rw [log_div h0.ne' v0.ne'] at t2
  have m1 := mul_le_mul_of_nonneg_left t1 hE.le
  have m2 := mul_le_mul_of_nonneg_left t2 hL.le
  have e : E * ((c - w) / (c - v) - 1) + L * (w / v - 1) = (w - v) * (L * c - (E + L) * v) / ((c - v) * v) := by field_simp; ring
  have g : (w - v) * (L * c - (E + L) * v) / ((c - v) * v) ≤ 0 := by
    refine div_nonpos_of_nonpos_of_nonneg ?_ (by positivity)
    rcases min_choice 1 (c * L / (E + L)) with h | h
    · rw [← hv] at h
      have h2 : v ≤ c * L / (E + L) := min_le_right _ _
      rw [h, le_div_iff₀ s] at h2
      rw [h]; exact mul_nonpos_of_nonpos_of_nonneg (by linarith) (by linarith)
    · rw [← hv] at h
      have : L * c - (E + L) * v = 0 := by rw [h]; field_simp; ring
      rw [this, mul_zero]
  linarith

/-- One row, with `w` the chance to pass the first trial. -/
lemma row_near {r r' p : ℝ} (h0 : 0 < r) (hrr : r ≤ r') (h1 : r ≤ 1) (p0 : 0 < p) (p1 : p < 1) (hr : PlainRows rows) {q : Row} (m : q ∈ rows) :
    q.n * log (chance (negBin r p) q.s q.b) ≤ (if q.b = ⊤ then 0 else if q.s = 0 then 0 else q.n * log (min 1 (r' * (q.b.toNat - q.s + 1)))) +
      (log (1 + r' * largestEnd rows - (1 - p ^ r)) * (if q.b = ⊤ then 0 else if q.s = 0 then q.n else 0) + log (1 - p ^ r) * (if q.b = ⊤ then q.n else 0)) := by
  have L := hr.legal q m
  have law := negBin_law h0 p0 p1
  have pos := law.chance_pos L.order
  have f0 : negBin r p 0 = p ^ r := by simp [negBin]
  by_cases hb : q.b = ⊤
  · have hs : 1 ≤ q.s := by have := tells_plain hr m; rw [hb] at this; simpa using this
    simp only [hb, ite_true, mul_zero, zero_add]
    rw [mul_comm]
    refine mul_le_mul_of_nonneg_right (log_le_log (by rw [← hb]; exact pos) ?_) L.weight.le
    have := Finset.single_le_sum (f := negBin r p) (fun y _ => (law.pos y).le) (Finset.mem_range.2 (show 0 < q.s by omega))
    rw [chance_top, ← f0]; linarith
  · obtain ⟨b, e⟩ := ENat.ne_top_iff_exists.1 hb
    have ho := L.order
    have big : (b : ℕ) = q.b.toNat := by rw [← e, ENat.toNat_natCast]
    rw [← e] at pos ho ⊢
    have hsb : q.s ≤ b := by exact_mod_cast ho
    have hb' : ((b : ℕ) : ℕ∞) ≠ ⊤ := ENat.natCast_ne_top b
    simp only [hb', ite_false, mul_zero, add_zero, ENat.toNat_natCast]
    have ones : ∀ s, 1 ≤ s → ∑ y ∈ Finset.Icc s b, negBin r p y ≤ (b + 1 - s : ℕ) * r := fun s hs => by
      refine (Finset.sum_le_card_nsmul _ _ r fun y hy => mass_small h0 h1 p0 p1 (hs.trans (Finset.mem_Icc.1 hy).1)).trans ?_
      rw [Nat.card_Icc, nsmul_eq_mul]
    by_cases hs : q.s = 0
    · simp only [hs, ite_true, zero_add]
      rw [mul_comm]
      refine mul_le_mul_of_nonneg_right (log_le_log (by rw [← hs]; exact pos) ?_) L.weight.le
      have h2 : Finset.Icc 0 b = insert 0 (Finset.Icc 1 b) := by ext; simp; omega
      rw [chance_coe, h2, Finset.sum_insert (by simp), f0]
      have h3 := ones 1 le_rfl
      rw [show b + 1 - 1 = b by omega] at h3
      have h4 : (b:ℝ) ≤ largestEnd rows := by
        have := largest_ge m hb hs; rw [← big] at this; exact_mod_cast this
      have h5 : (b:ℝ) * r ≤ r' * largestEnd rows := by
        rw [mul_comm]; exact mul_le_mul hrr h4 (Nat.cast_nonneg b) (h0.le.trans hrr)
      linarith
    · simp only [hs, ite_false, mul_zero, add_zero]
      refine mul_le_mul_of_nonneg_left (log_le_log pos (le_min (law.chance_lt_one (Or.inl (by omega))).le ?_)) L.weight.le
      rw [chance_coe]
      refine (ones q.s (by omega)).trans ?_
      rw [Nat.cast_sub (by omega)]
      push_cast
      rw [mul_comm, show (b:ℝ) - q.s + 1 = b + 1 - q.s by ring]
      have : (q.s:ℝ) ≤ b := by exact_mod_cast hsb
      exact mul_le_mul_of_nonneg_right hrr (by linarith)

/-- Part (iii) of the proof of Theorem 15a: no member with a size up to `r' ≤ 1` is above the bound at `r'`. -/
theorem below_nearBound (hr : PlainRows rows) {r r' p : ℝ} (h0 : 0 < r) (hrr : r ≤ r') (h1 : r' ≤ 1) (p0 : 0 < p) (p1 : p < 1) : logLik rows (negBin r p) ≤ nearBound rows r' := by
  have w0 : 0 < 1 - p ^ r := sub_pos.2 (rpow_lt_one p0.le p1 h0)
  have w1 : 1 - p ^ r < 1 := by linarith [rpow_pos_of_pos p0 r]
  obtain ⟨E, L⟩ := weights_nonneg hr.legal
  have c : 1 ≤ 1 + r' * largestEnd rows := by have : 0 ≤ r' * largestEnd rows := mul_nonneg (h0.le.trans hrr) (Nat.cast_nonneg _); linarith
  have key := share_bound E L c w0 w1
  rw [logLik_eq hr]
  refine (List.sum_le_sum fun q m => row_near h0 hrr (hrr.trans h1) p0 p1 hr m).trans ?_
  have split : ∀ (k : List Row) (u v z : Row → ℝ) (x y : ℝ), (k.map fun q => u q + (x * v q + y * z q)).sum = (k.map u).sum + ((k.map v).sum * x + (k.map z).sum * y) := by
    intro k u v z x y
    induction k with
    | nil => simp
    | cons q k ih => simp only [List.map_cons, List.sum_cons, ih]; ring
  rw [split]
  exact add_le_add le_rfl key

lemma split_sum (k : List Row) (u v : Row → ℝ) (x y : ℝ) : (k.map fun q => x * u q + y * v q).sum = x * (k.map u).sum + y * (k.map v).sum := by
  induction k with
  | nil => simp
  | cons q k ih => simp only [List.map_cons, List.sum_cons, ih]; ring

/-- Where the bound of (iii) is found: a member is above it at some `r' ≤ 1` if some row starts late and ends, and else if the member is above every `N_w`. -/
theorem nearBound_reached (hr : PlainRows rows) (he : EndsAndStarts rows) {c : ℝ} (h : (∃ q ∈ rows, q.StartsLate ∧ q.Ends) ∨ ∀ w ∈ Ioo (0:ℝ) 1, lik rows (neverOr w) < exp c) : ∃ r', 0 < r' ∧ r' ≤ 1 ∧ nearBound rows r' < c := by
  have small : ∀ᶠ r in 𝓝[>] (0:ℝ), r ∈ Ioo (0:ℝ) 1 := Ioo_mem_nhdsGT one_pos
  have id' : Tendsto (fun p : ℝ => p) (𝓝[>] 0) (𝓝 0) := tendsto_nhdsWithin_of_tendsto_nhds tendsto_id
  obtain ⟨E, L⟩ := weights_nonneg hr.legal
  suffices ∀ᶠ r in 𝓝[>] (0:ℝ), nearBound rows r < c by
    obtain ⟨r, h1, h2⟩ := (this.and small).exists
    exact ⟨r, h2.1, h2.2.le, h1⟩
  by_cases hq : ∃ q ∈ rows, q.StartsLate ∧ q.Ends
  · obtain ⟨q, m, hs, hb⟩ := hq
    have hs' : q.s ≠ 0 := by unfold Row.StartsLate at hs; omega
    have ho : q.s ≤ q.b.toNat := by
      have := (hr.legal q m).order
      rwa [← ENat.natCast_toNat hb.ne, Nat.cast_le] at this
    have width : (0:ℝ) < q.b.toNat - q.s + 1 := by have : (q.s:ℝ) ≤ q.b.toNat := by exact_mod_cast ho
                                                   linarith
    -- the log of that row goes to minus infinity, and the rest is bounded
    have l1 : Tendsto (fun r : ℝ => q.n * log (r * (q.b.toNat - q.s + 1)) + endWeight rows * log (1 + largestEnd rows)) (𝓝[>] 0) atBot := by
      refine tendsto_atBot_add_const_right _ _ (Tendsto.const_mul_atBot (hr.legal q m).weight (tendsto_log_nhdsGT_zero.comp (tendsto_nhdsWithin_iff.2 ⟨by simpa using id'.mul_const ((q.b.toNat:ℝ) - q.s + 1), small.mono fun r hr => mul_pos hr.1 width⟩)))
    filter_upwards [l1.eventually (eventually_lt_atBot c), small] with r h1 h2
    refine lt_of_le_of_lt ?_ h1
    have neg : ∀ q ∈ rows, (if q.b = ⊤ then 0 else if q.s = 0 then 0 else q.n * log (min 1 (r * (q.b.toNat - q.s + 1)))) ≤ 0 := fun q m => by
      split_ifs with a b
      · exact le_rfl
      · exact le_rfl
      · have ho : q.s ≤ q.b.toNat := by
          have := (hr.legal q m).order
          rwa [← ENat.natCast_toNat a, Nat.cast_le] at this
        have : (q.s:ℝ) ≤ q.b.toNat := by exact_mod_cast ho
        have p : 0 < min 1 (r * ((q.b.toNat:ℝ) - q.s + 1)) := lt_min one_pos (mul_pos h2.1 (by linarith))
        exact mul_nonpos_of_nonneg_of_nonpos (hr.legal q m).weight.le (log_nonpos p.le (min_le_left _ _))
    have b1 : bothLogs rows r ≤ q.n * log (r * (q.b.toNat - q.s + 1)) := by
      have one : ∀ k : List Row, (∀ q ∈ k, q ∈ rows) → q ∈ k → (k.map fun q => if q.b = ⊤ then 0 else if q.s = 0 then 0 else q.n * log (min 1 (r * (q.b.toNat - q.s + 1)))).sum ≤ if q.b = ⊤ then 0 else if q.s = 0 then 0 else q.n * log (min 1 (r * (q.b.toNat - q.s + 1))) := by
        intro k
        induction k with
        | nil => intro _ h; simp at h
        | cons p k ih =>
          intro hk hm
          simp only [List.map_cons, List.sum_cons]
          rcases List.mem_cons.1 hm with rfl | hm
          · have : (k.map fun q => if q.b = ⊤ then 0 else if q.s = 0 then 0 else q.n * log (min 1 (r * (q.b.toNat - q.s + 1)))).sum ≤ 0 :=
              (List.sum_le_sum (g := fun _ => (0:ℝ)) fun q hq => neg q (hk q (by simp [hq]))).trans (by simp)
            linarith
          · linarith [ih (fun q hq => hk q (by simp [hq])) hm, neg p (hk p (by simp))]
      refine (one rows (fun _ h => h) m).trans ?_
      rw [ite_eq_right hb.ne, ite_eq_right hs']
      exact mul_le_mul_of_nonneg_left (log_le_log (lt_min one_pos (mul_pos h2.1 width)) (min_le_right _ _)) (hr.legal q m).weight.le
    have B0 : (0:ℝ) ≤ largestEnd rows := Nat.cast_nonneg _
    have w0 : 0 ≤ bestW rows r := le_min zero_le_one (by have := h2.1; positivity)
    have w1 : bestW rows r ≤ 1 := min_le_left _ _
    have b2 : log (1 + r * largestEnd rows - bestW rows r) ≤ log (1 + largestEnd rows) := by
      have a : 0 ≤ 1 + r * largestEnd rows - bestW rows r := by have := mul_nonneg h2.1.le B0; linarith
      rcases a.eq_or_lt with a | a
      · rw [← a, log_zero]; exact log_nonneg (by linarith)
      · exact log_le_log a (by have := mul_le_mul_of_nonneg_right h2.2.le B0; linarith)
    have b3 := mul_nonpos_of_nonneg_of_nonpos L (log_nonpos w0 w1)
    have b4 := mul_le_mul_of_nonneg_left b2 E
    unfold nearBound; linarith
  · -- no such row: the bound tends to the best `N_w`
    have hN := h.resolve_left hq
    push Not at hq
    obtain ⟨⟨r1, m1, e1⟩, r2, m2, e2⟩ := he
    have s1 : r1.s = 0 := by by_contra hs; exact hq r1 m1 (by unfold Row.StartsLate; omega) e1
    have t2 : r2.b = ⊤ := by simpa [Row.Ends] using hq r2 m2 e2
    have E0 : 0 < endWeight rows := by
      have := List.sum_lt_sum (l := rows) (f := fun _ => (0:ℝ)) (g := fun r => if r.b = ⊤ then 0 else if r.s = 0 then r.n else 0) (fun r m => by split_ifs <;> simp [(hr.legal r m).weight.le]) ⟨r1, m1, by simp [e1.ne, s1, (hr.legal r1 m1).weight]⟩
      simpa [endWeight] using this
    have L0 : 0 < lateWeight rows := by
      have := List.sum_lt_sum (l := rows) (f := fun _ => (0:ℝ)) (g := fun r => if r.b = ⊤ then r.n else 0) (fun r m => by split_ifs <;> simp [(hr.legal r m).weight.le]) ⟨r2, m2, by simp [t2, (hr.legal r2 m2).weight]⟩
      simpa [lateWeight] using this
    set E' := endWeight rows
    set L' := lateWeight rows
    set w := L' / (E' + L') with hw
    have w0 : 0 < w := by positivity
    have w1 : w < 1 := by rw [hw, div_lt_one (by positivity)]; linarith
    have both0 : ∀ r, bothLogs rows r = 0 := fun r => by
      unfold bothLogs
      rw [List.map_congr_left (g := fun _ => (0:ℝ)) fun q m => ?_]
      · simp
      · by_cases hb : q.b = ⊤
        · simp [hb]
        · have : q.s = 0 := by by_contra hs; exact hq q m (by unfold Row.StartsLate; omega) (lt_top_iff_ne_top.2 hb)
          simp [this]
    have lw : Tendsto (bestW rows) (𝓝[>] 0) (𝓝 w) := by
      have h1 : Tendsto (fun r : ℝ => (1 + r * largestEnd rows) * L' / (E' + L')) (𝓝[>] 0) (𝓝 ((1 + 0 * largestEnd rows) * L' / (E' + L'))) := (((id'.mul_const _).const_add 1).mul_const _).div_const _
      rw [zero_mul, add_zero, one_mul] at h1
      have h2 := (tendsto_const_nhds (x := (1:ℝ))).min h1
      rwa [min_eq_right w1.le] at h2
    have l1 : Tendsto (nearBound rows) (𝓝[>] 0) (𝓝 (0 + (E' * log (1 + 0 * largestEnd rows - w) + L' * log w))) := by
      have : nearBound rows = fun r => 0 + (E' * log (1 + r * largestEnd rows - bestW rows r) + L' * log (bestW rows r)) := by ext r; rw [nearBound, both0]
      rw [this]
      exact (((((((id'.mul_const _).const_add 1).sub lw).log (by simp; linarith)).const_mul _)).add ((lw.log w0.ne').const_mul _)).const_add 0
    rw [zero_mul, add_zero, zero_add] at l1
    -- that limit is the log-likelihood of `N_w`
    have share : ∀ q ∈ rows, q.share (neverOr w) = if q.b = ⊤ then w else 1 - w := fun q m => by
      rw [share_eq_chance hr m, chance_neverOr]
      by_cases hb : q.b = ⊤
      · have : 1 ≤ q.s := by have := tells_plain hr m; rw [hb] at this; simpa using this
        simp [hb, show q.s ≠ 0 by omega]
      · have : q.s = 0 := by by_contra hs; exact hq q m (by unfold Row.StartsLate; omega) (lt_top_iff_ne_top.2 hb)
        simp [hb, this]
    have pos : ∀ q ∈ rows, 0 < q.share (neverOr w) := fun q m => by rw [share q m]; split_ifs <;> linarith
    have val : log (lik rows (neverOr w)) = E' * log (1 - w) + L' * log w := by
      rw [counts_log_lik pos]
      unfold logLik
      have e : ∀ q ∈ rows, q.n * log (q.share (neverOr w)) = log (1 - w) * (if q.b = ⊤ then 0 else if q.s = 0 then q.n else 0) + log w * (if q.b = ⊤ then q.n else 0) := fun q m => by
        rw [share q m]
        by_cases hb : q.b = ⊤
        · simp only [hb, ite_true]; ring
        · have : q.s = 0 := by by_contra hs; exact hq q m (by unfold Row.StartsLate; omega) (lt_top_iff_ne_top.2 hb)
          simp only [hb, this, ite_true, ite_false]; ring
      rw [List.map_congr_left e, split_sum]
      show log (1 - w) * E' + log w * L' = _; ring
    refine l1.eventually (gt_mem_nhds ?_)
    rw [← val, ← log_exp c]
    exact log_lt_log (lik_pos pos) (hN w ⟨w0, w1⟩)

end Surpyval.CountsNearZero
