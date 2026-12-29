import SurpyvalProofs.DegradationLimits

/-!
# Exponential and power paths of a unit

Theorem 14 of `degradation_joint.rst`: least squares of `a exp (c w)` to readings above 0 at `m ≥ 2` different `w` (the times for an
exponential path, their logs for a power path) has a best path, and at most `m (m - 1) / 2` peaks; two can be equally good.
-/

open Filter Topology Set Real

namespace Surpyval.DegradationExpPaths

open Surpyval.DegradationLimits

variable {ι : Type*} [Fintype ι]

/-- The sum of squares about the path `a exp (c w)`, at `(a, c)`. -/
noncomputable def expSquares (w y : ι → ℝ) (p : ℝ × ℝ) : ℝ := ∑ i, (y i - p.1 * exp (p.2 * w i)) ^ 2

/-- A *best path*: none has a smaller sum of squares. -/
def IsBestExp (w y : ι → ℝ) (p : ℝ × ℝ) : Prop := ∀ p', expSquares w y p ≤ expSquares w y p'

/-- The product of the readings and the path. -/
noncomputable def expP (w y : ι → ℝ) (c : ℝ) : ℝ := ∑ i, y i * exp (c * w i)

/-- That of the path with itself. -/
noncomputable def expR (w : ι → ℝ) (c : ℝ) : ℝ := ∑ i, exp (2 * c * w i)

/-- What the best `a` takes off the sum of the squares of the readings. -/
noncomputable def expG (w y : ι → ℝ) (c : ℝ) : ℝ := expP w y c ^ 2 / expR w c

variable {w y : ι → ℝ}

lemma expP_pos [Nonempty ι] (hy : ∀ i, 0 < y i) (c : ℝ) : 0 < expP w y c :=
  Finset.sum_pos (fun i _ => mul_pos (hy i) (exp_pos _)) Finset.univ_nonempty

lemma expR_pos [Nonempty ι] (c : ℝ) : 0 < expR w c := Finset.sum_pos (fun _ _ => exp_pos _) Finset.univ_nonempty

lemma expSquares_eq [Nonempty ι] (a c : ℝ) :
    expSquares w y (a, c) = (∑ i, y i ^ 2) - expG w y c + expR w c * (a - expP w y c / expR w c) ^ 2 := by
  have h1 : expSquares w y (a, c) = (∑ i, y i ^ 2) - 2 * a * expP w y c + a ^ 2 * expR w c := by
    unfold expSquares expP expR
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    have : exp (2 * c * w i) = exp (c * w i) ^ 2 := by rw [← exp_natCast_mul]; congr 1; push_cast; ring
    rw [this]; ring
  have := (expR_pos (w := w) c).ne'
  rw [h1]; unfold expG; field_simp; ring

/-! ## A best path -/

/-- With readings at two different `w` or more, `expG` is above its limit far out on the right. -/
lemma above_limit [Nonempty ι] (hy : ∀ i, 0 < y i) (hw : ∃ i j, w i ≠ w j) :
    ∃ l, Tendsto (expG w y) atTop (𝓝 l) ∧ ∃ c, l < expG w y c := by
  classical
  -- the last `w`, and the one before it
  obtain ⟨m, hm⟩ := Finite.exists_max w
  have hne : (Finset.univ.filter fun i => w i ≠ w m).Nonempty := by
    obtain ⟨i, j, hij⟩ := hw
    by_cases h : w i = w m
    · exact ⟨j, by simp; exact fun h' => hij (h.trans h'.symm)⟩
    · exact ⟨i, by simpa using h⟩
  obtain ⟨k, hk, hkmax⟩ := Finset.exists_max_image _ w hne
  have hkm : w k < w m := lt_of_le_of_ne (hm k) (Finset.mem_filter.1 hk).2
  have hrest : ∀ i, w i ≠ w m → w i ≤ w k := fun i hi => hkmax i (by simpa using hi)
  let δ := w m - w k
  have hδ : 0 < δ := sub_pos.2 hkm
  let A := Finset.univ.filter fun i => w i = w m
  let Y := ∑ i ∈ A, y i
  let N : ℝ := A.card
  have hmA : m ∈ A := by simp [A]
  have hY : 0 < Y := Finset.sum_pos (fun i _ => hy i) ⟨m, hmA⟩
  have hN : 0 < N := Nat.cast_pos.2 (Finset.card_pos.2 ⟨m, hmA⟩)
  -- the two sums, divided by the size of the last term
  let P1 : ℝ → ℝ := fun c => ∑ i, y i * exp (c * (w i - w m))
  let R1 : ℝ → ℝ := fun c => ∑ i, exp (2 * c * (w i - w m))
  have hG : ∀ c, expG w y c = P1 c ^ 2 / R1 c := by
    intro c
    have e1 : expP w y c = exp (c * w m) * P1 c := by
      simp only [expP, P1, Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [mul_left_comm, ← exp_add]; congr 2; ring
    have e2 : expR w c = exp (c * w m) ^ 2 * R1 c := by
      simp only [expR, R1, Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [← exp_natCast_mul, ← exp_add]; congr 1; push_cast; ring
    unfold expG
    rw [e1, e2, mul_pow, mul_div_mul_left _ _ (by positivity)]
  -- limits of the two sums
  have hterm : ∀ (b : ℝ), 0 < b → ∀ i, Tendsto (fun c : ℝ => exp (b * c * (w i - w m))) atTop
      (𝓝 (if w i = w m then 1 else 0)) := by
    intro b hb i
    by_cases h : w i = w m
    · simp [h]
    · rw [ite_eq_right h]
      have hneg : b * (w i - w m) < 0 := mul_neg_of_pos_of_neg hb (sub_neg.2 (lt_of_le_of_ne (hm i) h))
      refine (tendsto_exp_atBot.comp (tendsto_id.const_mul_atTop_of_neg hneg)).congr fun c => ?_
      simp only [Function.comp, id]; congr 1; ring
  have l1 : Tendsto P1 atTop (𝓝 Y) := by
    have : Tendsto P1 atTop (𝓝 (∑ i, y i * if w i = w m then 1 else 0)) :=
      tendsto_finsetSum _ fun i _ => by simpa using (hterm 1 one_pos i).const_mul (y i)
    simpa [Y, A, Finset.sum_filter] using this
  have l2 : Tendsto R1 atTop (𝓝 N) := by
    have : Tendsto R1 atTop (𝓝 (∑ i, if w i = w m then 1 else 0)) :=
      tendsto_finsetSum _ fun i _ => hterm 2 two_pos i
    simpa [N, A] using this
  refine ⟨Y ^ 2 / N, ((l1.pow 2).div l2 hN.ne').congr fun c => (hG c).symm, ?_⟩
  -- how far above
  have hε : Tendsto (fun c : ℝ => exp (-(c * δ))) atTop (𝓝 0) :=
    tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.atTop_mul_const hδ)
  let M : ℝ := Fintype.card ι
  have hM : 0 < M := Nat.cast_pos.2 Fintype.card_pos
  have hsmall := hε.eventually (gt_mem_nhds (show 0 < 2 * N * y k / (Y * M) by have := hy k; positivity))
  obtain ⟨c, hc0, hc⟩ := ((eventually_ge_atTop (0 : ℝ)).and hsmall).exists
  refine ⟨c, ?_⟩
  set ε := exp (-(c * δ)) with hεd
  have hε0 : 0 < ε := exp_pos _
  have hkA : k ∉ A := fun h => (Finset.mem_filter.1 hk).2 (Finset.mem_filter.1 h).2
  have b1 : Y + y k * ε ≤ P1 c := by
    have h1 : ∑ i ∈ insert k A, y i * exp (c * (w i - w m)) ≤ P1 c :=
      Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun i _ _ => (mul_pos (hy i) (exp_pos _)).le
    rw [Finset.sum_insert hkA] at h1
    have h2 : ∑ i ∈ A, y i * exp (c * (w i - w m)) = Y := Finset.sum_congr rfl fun i hi => by
      rw [(Finset.mem_filter.1 hi).2, sub_self, mul_zero, exp_zero, mul_one]
    have h3 : exp (c * (w k - w m)) = ε := by rw [hεd]; congr 1; simp only [δ]; ring
    rw [h2, h3] at h1; linarith
  have b2 : R1 c ≤ N + M * ε ^ 2 := by
    have h1 : ∀ i, exp (2 * c * (w i - w m)) ≤ (if w i = w m then 1 else 0) + ε ^ 2 := by
      intro i
      by_cases h : w i = w m
      · simp [h]; positivity
      · rw [ite_eq_right h, zero_add, hεd, ← exp_natCast_mul]
        refine exp_le_exp.2 ?_
        have := mul_le_mul_of_nonneg_left (hrest i h) hc0
        push_cast; simp only [δ]; linarith
    refine (Finset.sum_le_sum fun i _ => h1 i).trans (le_of_eq ?_)
    rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    simp [N, A, M]
  have hR1 : 0 < R1 c := Finset.sum_pos (fun _ _ => exp_pos _) Finset.univ_nonempty
  rw [hG, div_lt_div_iff₀ hN hR1]
  rw [lt_div_iff₀ (by positivity)] at hc
  have h4 : Y ^ 2 * R1 c ≤ Y ^ 2 * (N + M * ε ^ 2) := mul_le_mul_of_nonneg_left b2 (sq_nonneg _)
  have h5 : (Y + y k * ε) ^ 2 ≤ P1 c ^ 2 := pow_le_pow_left₀ (by have := hy k; positivity) b1 2
  have h6 : Y ^ 2 * (N + M * ε ^ 2) < (Y + y k * ε) ^ 2 * N := by
    have h7 := mul_lt_mul_of_pos_left hc (mul_pos hY hε0)
    have h8 : 0 ≤ (y k * ε) ^ 2 * N := by positivity
    nlinarith
  exact lt_of_le_of_lt h4 (h6.trans_le (mul_le_mul_of_nonneg_right h5 hN.le))

lemma expP_slope (c : ℝ) : HasDerivAt (expP w y) (∑ i, y i * (w i * exp (c * w i))) c := by
  unfold expP
  refine HasDerivAt.fun_sum fun i _ => ?_
  have := (((hasDerivAt_id' c).mul_const (w i)).exp).const_mul (y i)
  exact this.congr_deriv (by ring)

lemma expR_slope (c : ℝ) : HasDerivAt (expR w) (∑ i, 2 * w i * exp (2 * c * w i)) c := by
  unfold expR
  refine HasDerivAt.fun_sum fun i _ => ?_
  have := (((hasDerivAt_id' c).const_mul 2).mul_const (w i)).exp
  exact this.congr_deriv (by ring)

/-- The sum of exponentials whose sign the slope of `expG` has. -/
noncomputable def expH (w y : ι → ℝ) (c : ℝ) : ℝ :=
  ∑ p ∈ (Finset.univ : Finset (ι × ι)).filter (fun p => w p.1 ≠ w p.2), 2 * y p.1 * (w p.1 - w p.2) * exp ((w p.1 + 2 * w p.2) * c)

lemma expG_slope [Nonempty ι] (c : ℝ) : HasDerivAt (expG w y) (expP w y c * expH w y c / expR w c ^ 2) c := by
  have h := ((expP_slope (w := w) (y := y) c).fun_pow 2).fun_div (expR_slope (w := w) c) (expR_pos c).ne'
  refine h.congr_deriv ?_
  have e : expH w y c = 2 * (∑ i, y i * (w i * exp (c * w i))) * expR w c - expP w y c * ∑ i, 2 * w i * exp (2 * c * w i) := by
    unfold expH expR expP
    rw [Finset.sum_filter, mul_assoc 2, Finset.sum_mul_sum, Finset.sum_mul_sum, Finset.mul_sum, ← Finset.univ_product_univ,
      Finset.sum_product, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    have e1 : exp ((w i + 2 * w j) * c) = exp (c * w i) * exp (2 * c * w j) := by rw [← exp_add]; congr 1; ring
    by_cases hij : w i = w j
    · simp only [hij, ne_eq, not_true_eq_false, ite_false]; ring
    · simp only [ne_eq, hij, not_false_eq_true, ite_true, e1]; ring
  rw [e]
  push_cast
  ring

lemma expG_continuous [Nonempty ι] : Continuous (expG w y) :=
  continuous_iff_continuousAt.2 fun c => (expG_slope c).continuousAt

lemma expG_mirror (c : ℝ) : expG (fun i => -w i) y c = expG w y (-c) := by
  unfold expG expP expR
  have e1 : ∀ i, c * -w i = -c * w i := fun i => by ring
  have e2 : ∀ i, 2 * c * -w i = 2 * -c * w i := fun i => by ring
  simp only [e1, e2]

/-- `expG` has a highest value. -/
lemma expG_highest [Nonempty ι] (hy : ∀ i, 0 < y i) (hw : ∃ i j, w i ≠ w j) : ∃ c, ∀ c', expG w y c' ≤ expG w y c := by
  obtain ⟨l, hl, c₁, h1⟩ := above_limit hy hw
  obtain ⟨l', hl', c₂, h2⟩ := above_limit (w := fun i => -w i) hy
    (hw.imp fun i h => h.imp fun j h => fun h' => h (neg_injective h'))
  rw [expG_mirror] at h2
  have hl'' : Tendsto (expG w y) atBot (𝓝 l') := by
    refine (hl'.comp tendsto_neg_atBot_atTop).congr fun c => ?_
    simp only [Function.comp]; rw [expG_mirror, neg_neg]
  -- a place that is above both limits
  obtain ⟨c₀, h3, h4⟩ : ∃ c₀, l < expG w y c₀ ∧ l' < expG w y c₀ := by
    rcases le_total (expG w y c₁) (expG w y (-c₂)) with h | h
    · exact ⟨-c₂, h1.trans_le h, h2⟩
    · exact ⟨c₁, h1, h2.trans_le h⟩
  obtain ⟨u, hu⟩ := eventually_atTop.1 (hl.eventually (gt_mem_nhds h3))
  obtain ⟨v, hv⟩ := eventually_atBot.1 (hl''.eventually (gt_mem_nhds h4))
  have hmem : c₀ ∈ Icc v u := by
    constructor
    · by_contra h; exact lt_irrefl _ (hv c₀ (not_le.1 h).le)
    · by_contra h; exact lt_irrefl _ (hu c₀ (not_le.1 h).le)
  obtain ⟨c, _, hc⟩ := isCompact_Icc.exists_isMaxOn ⟨c₀, hmem⟩ (expG_continuous (w := w) (y := y)).continuousOn
  refine ⟨c, fun c' => ?_⟩
  by_cases h : c' ∈ Icc v u
  · exact hc h
  · have h0 : expG w y c₀ ≤ expG w y c := hc hmem
    rw [mem_Icc, not_and_or, not_le, not_le] at h
    rcases h with h | h
    · exact (hv c' h.le).le.trans h0
    · exact (hu c' h.le).le.trans h0

/-- The best path at the best `c`. -/
lemma best_at [Nonempty ι] {c : ℝ} (hc : ∀ c', expG w y c' ≤ expG w y c) : IsBestExp w y (expP w y c / expR w c, c) := by
  rintro ⟨a, c'⟩
  rw [expSquares_eq, expSquares_eq, sub_self]
  have := mul_nonneg (expR_pos (w := w) c').le (sq_nonneg (a - expP w y c' / expR w c'))
  have := hc c'
  linarith

/-- **Theorem 14 (a best path)** of degradation_joint.rst. With every reading above 0, at two different `w` or more, there is a best
path `a exp (c w)`. -/
theorem exp_path_best (hy : ∀ i, 0 < y i) (hw : ∃ i j, w i ≠ w j) : ∃ p, IsBestExp w y p := by
  have : Nonempty ι := ⟨hw.choose⟩
  obtain ⟨c, hc⟩ := expG_highest hy hw
  exact ⟨_, best_at hc⟩

/-! ## Peaks -/

/-- A sum of exponentials with rates in a set of `T` numbers, that is not 0 throughout, has at most `T - 1` zeros. -/
lemma sum_zeros {κ : Type*} (S : Finset κ) (r a : κ → ℝ) (T : Finset ℝ) (hT : ∀ k ∈ S, r k ∈ T)
    (hne : ∃ c, ∑ k ∈ S, a k * exp (r k * c) ≠ 0) (t : Finset ℝ) (ht : ∀ c ∈ t, ∑ k ∈ S, a k * exp (r k * c) = 0) :
    t.card ≤ T.card - 1 := by
  classical
  have group : ∀ c, ∑ k ∈ S, a k * exp (r k * c) = ∑ l ∈ T, (∑ k ∈ S with r k = l, a k) * exp (l * c) := by
    intro c
    rw [← Finset.sum_fiberwise_of_maps_to hT]
    refine Finset.sum_congr rfl fun l _ => ?_
    rw [Finset.sum_mul]
    exact Finset.sum_congr rfl fun k hk => by rw [(Finset.mem_filter.1 hk).2]
  refine exponentials_zeros T (fun l => l) (fun l => ∑ k ∈ S with r k = l, a k) (Function.injective_id.injOn) ?_ t fun c hc => ?_
  · by_contra hcon
    push Not at hcon
    obtain ⟨c, hc⟩ := hne
    refine hc ?_
    rw [group]; exact Finset.sum_eq_zero fun l hl => by rw [hcon l hl, zero_mul]
  · rw [← group]; exact ht c hc

/-- At a peak of the fit `a` is the best one, and `expG` has a peak. -/
lemma peak_of_fit [Nonempty ι] {p : ℝ × ℝ} (hp : IsLocalMin (expSquares w y) p) :
    p.1 = expP w y p.2 / expR w p.2 ∧ IsLocalMax (expG w y) p.2 := by
  obtain ⟨a, c⟩ := p
  have h1 : a = expP w y c / expR w c := by
    have hd : HasDerivAt (fun x : ℝ => expSquares w y (x, c)) (expR w c * (2 * (a - expP w y c / expR w c))) a := by
      simp only [expSquares_eq]
      have := ((((hasDerivAt_id' a).sub_const (expP w y c / expR w c)).fun_pow 2).const_mul (expR w c)).const_add
        ((∑ i, y i ^ 2) - expG w y c)
      exact this.congr_deriv (by push_cast; ring)
    have hl : IsLocalMin (fun x : ℝ => expSquares w y (x, c)) a := by
      have hc : ContinuousAt (fun x : ℝ => (x, c)) a := by fun_prop
      exact hc.eventually hp
    have h0 := hl.hasDerivAt_eq_zero hd
    have := (mul_eq_zero.1 h0).resolve_left (expR_pos c).ne'
    linarith
  refine ⟨h1, ?_⟩
  have hc : ContinuousAt (fun x : ℝ => (expP w y x / expR w x, x)) c :=
    (((expP_slope c).continuousAt).div (expR_slope c).continuousAt (expR_pos c).ne').prodMk continuousAt_id
  have h2 : ∀ᶠ p in 𝓝 (expP w y c / expR w c, c), expSquares w y (a, c) ≤ expSquares w y p := by rw [← h1]; exact hp
  filter_upwards [hc.eventually h2] with x hx
  rw [expSquares_eq, expSquares_eq, ← h1, sub_self, sub_self] at hx
  linarith

open Classical in
/-- **Theorem 14 (peaks)** of degradation_joint.rst. The fit has at most `m (m - 1) / 2` peaks, `m` the number of different `w`; so
one if `m = 2`. -/
theorem exp_path_peaks (hy : ∀ i, 0 < y i) (hw : ∃ i j, w i ≠ w j) (S : Finset (ℝ × ℝ))
    (hS : ∀ p ∈ S, IsLocalMin (expSquares w y) p) :
    2 * S.card ≤ (Finset.univ.image w).card * ((Finset.univ.image w).card - 1) := by
  have : Nonempty ι := ⟨hw.choose⟩
  set W := Finset.univ.image w with hW
  -- the peaks as values of `c`
  let X := S.image Prod.snd
  have hX : X.card = S.card := Finset.card_image_of_injOn fun p hp p' hp' h => by
    have h : p.2 = p'.2 := h
    exact Prod.ext (by rw [(peak_of_fit (hS p hp)).1, (peak_of_fit (hS p' hp')).1, h]) h
  -- the rates
  let T := W.offDiag.image fun p => p.1 + 2 * p.2
  have hTc : T.card ≤ W.card * (W.card - 1) := by
    refine Finset.card_image_le.trans (le_of_eq ?_)
    rw [Finset.offDiag_card, Nat.mul_sub, mul_one]
  have hT : ∀ p ∈ (Finset.univ : Finset (ι × ι)).filter (fun p => w p.1 ≠ w p.2), w p.1 + 2 * w p.2 ∈ T := fun p hp =>
    Finset.mem_image.2 ⟨(w p.1, w p.2), Finset.mem_offDiag.2 ⟨Finset.mem_image_of_mem _ (Finset.mem_univ _),
      Finset.mem_image_of_mem _ (Finset.mem_univ _), (Finset.mem_filter.1 hp).2⟩, rfl⟩
  have hne : ∃ c, expH w y c ≠ 0 := by
    by_contra hcon
    push Not at hcon
    have hz : ∀ c, HasDerivAt (expG w y) 0 c := fun c => (expG_slope c).congr_deriv (by rw [hcon, mul_zero, zero_div])
    have hconst := is_const_of_deriv_eq_zero (fun c => (hz c).differentiableAt) fun c => (hz c).deriv
    obtain ⟨l, hl, c, hc⟩ := above_limit hy hw
    have : Tendsto (expG w y) atTop (𝓝 (expG w y c)) := by
      refine tendsto_const_nhds.congr fun x => ?_
      exact hconst c x
    exact absurd (tendsto_nhds_unique hl this) hc.ne
  have hTpos : 0 < T.card := by
    obtain ⟨i, j, hij⟩ := hw
    exact Finset.card_pos.2 ⟨_, hT (i, j) (by simpa using hij)⟩
  have h2 := peaks_le (m := T.card - 1) (fun c => expG_slope (w := w) (y := y) c) (fun t ht => by
    refine sum_zeros _ (fun p : ι × ι => w p.1 + 2 * w p.2) (fun p => 2 * y p.1 * (w p.1 - w p.2)) T hT hne t fun c hc => ?_
    have h := ht c hc
    rw [div_eq_zero_iff] at h
    have h := h.resolve_right (pow_ne_zero 2 (expR_pos c).ne')
    exact (mul_eq_zero.1 h).resolve_left (expP_pos hy c).ne') X fun c hc => by
      obtain ⟨p, hp, rfl⟩ := Finset.mem_image.1 hc
      exact (peak_of_fit (hS p hp)).2
  rw [hX] at h2
  omega

/-- The readings of the example under Theorem 14. -/
noncomputable def yFive : Fin 5 → ℝ := ![1, 0.05, 0.05, 0.05, 1]
/-- Its times. -/
def xFive : Fin 5 → ℝ := ![1, 2, 3, 4, 5]

/-- **Theorem 14 (two that are equally good)** of degradation_joint.rst. On the readings 1, 0.05, 0.05, 0.05 and 1 at the times 1 to 5 there are
two best paths: one that rises, and the same seen from the other end. -/
theorem exp_path_two_best : ∃ a c : ℝ, 0 < c ∧ IsBestExp xFive yFive (a, c) ∧ IsBestExp xFive yFive (a * exp (6 * c), -c) := by
  have hy : ∀ i, 0 < yFive i := by intro i; fin_cases i <;> norm_num [yFive]
  have hw : ∃ i j, xFive i ≠ xFive j := ⟨0, 1, by simp [xFive]⟩
  -- the same from both ends
  have mirror : ∀ a c, expSquares xFive yFive (a * exp (6 * c), -c) = expSquares xFive yFive (a, c) := by
    intro a c
    have e : ∀ s t : ℝ, s + t = 6 → a * exp (6 * c) * exp (-c * s) = a * exp (c * t) := fun s t h => by
      rw [mul_assoc, ← exp_add]; congr 2; rw [← h]; ring
    unfold expSquares
    simp only [Fin.sum_univ_five, xFive, yFive, Matrix.cons_val]
    rw [e 1 5 (by norm_num), e 2 4 (by norm_num), e 3 3 (by norm_num), e 4 2 (by norm_num), e 5 1 (by norm_num)]
    ring
  obtain ⟨c, hc⟩ := expG_highest hy hw
  have hb := best_at hc
  -- `c = 0` is not the best
  have hc0 : c ≠ 0 := by
    rintro rfl
    obtain ⟨l, hl, c₁, h1⟩ := above_limit hy hw
    -- the limit is 1: the last reading alone
    have h0 : expG xFive yFive 0 < 1 := by
      unfold expG expP expR
      simp [Fin.sum_univ_five, yFive]; norm_num
    have hlim : Tendsto (expG xFive yFive) atTop (𝓝 1) := by
      have t : ∀ b : ℝ, 0 < b → Tendsto (fun c : ℝ => exp (-(c * b))) atTop (𝓝 0) := fun b hb =>
        tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.atTop_mul_const hb)
      have hP : Tendsto (fun c : ℝ => exp (-(c * 4)) + 0.05 * exp (-(c * 3)) + 0.05 * exp (-(c * 2)) + 0.05 * exp (-(c * 1)) + 1)
          atTop (𝓝 (0 + 0.05 * 0 + 0.05 * 0 + 0.05 * 0 + 1)) :=
        ((((t 4 (by norm_num)).add ((t 3 (by norm_num)).const_mul _)).add ((t 2 (by norm_num)).const_mul _)).add
          ((t 1 one_pos).const_mul _)).add_const 1
      have hR : Tendsto (fun c : ℝ => exp (-(c * 8)) + exp (-(c * 6)) + exp (-(c * 4)) + exp (-(c * 2)) + 1)
          atTop (𝓝 (0 + 0 + 0 + 0 + 1)) :=
        ((((t 8 (by norm_num)).add (t 6 (by norm_num))).add (t 4 (by norm_num))).add (t 2 (by norm_num))).add_const 1
      have hPR := (hP.pow 2).div hR (by norm_num)
      norm_num at hPR
      refine hPR.congr fun c => ?_
      unfold expG expP expR
      simp only [Fin.sum_univ_five, xFive, yFive, Matrix.cons_val]
      have e : ∀ s : ℝ, exp (c * s) = exp (c * 5) * exp (-(c * (5 - s))) := fun s => by rw [← exp_add]; congr 1; ring
      have e' : ∀ s : ℝ, exp (2 * c * s) = exp (c * 5) ^ 2 * exp (-(c * (2 * (5 - s)))) := fun s => by
        rw [← exp_natCast_mul, ← exp_add]; congr 1; push_cast; ring
      rw [e 1, e 2, e 3, e 4, e' 1, e' 2, e' 3, e' 4, e' 5]
      norm_num
      have := exp_pos (c * 5)
      field_simp
    have h2 := tendsto_nhds_unique hl hlim
    rw [h2] at h1
    exact absurd (hc c₁) (not_le.2 (h0.trans h1))
  have flip : ∀ {a c : ℝ}, IsBestExp xFive yFive (a, c) → IsBestExp xFive yFive (a * exp (6 * c), -c) := fun h p => by
    rw [mirror]; exact h p
  rcases lt_or_gt_of_ne hc0 with h | h
  · refine ⟨_, -c, by linarith, flip hb, ?_⟩
    rw [neg_neg, mul_assoc, ← exp_add]
    have : 6 * c + 6 * -c = 0 := by ring
    rw [this, exp_zero, mul_one]; exact hb
  · exact ⟨_, c, h, hb, flip hb⟩

/-! ## Power paths -/

/-- The sum of squares about the path `a x ^ c`. -/
noncomputable def powSquares (x y : ι → ℝ) (p : ℝ × ℝ) : ℝ := ∑ i, (y i - p.1 * x i ^ p.2) ^ 2

/-- With times above 0 it is that of an exponential path in `log x`. -/
lemma powSquares_eq {x : ι → ℝ} (hx : ∀ i, 0 < x i) : powSquares x y = expSquares (fun i => log (x i)) y := by
  funext p
  exact Finset.sum_congr rfl fun i _ => by rw [rpow_def_of_pos (hx i), mul_comm (log (x i))]

open Classical in
/-- **Theorem 14 (power paths)** of degradation_joint.rst. The same for `a x ^ c`, with times above 0: a best path, and at most
`m (m - 1) / 2` peaks, `m` the number of different times. -/
theorem power_path {x : ι → ℝ} (hx : ∀ i, 0 < x i) (hy : ∀ i, 0 < y i) (hd : ∃ i j, x i ≠ x j) :
    (∃ p, ∀ p', powSquares x y p ≤ powSquares x y p') ∧ ∀ S : Finset (ℝ × ℝ), (∀ p ∈ S, IsLocalMin (powSquares x y) p) →
      2 * S.card ≤ (Finset.univ.image x).card * ((Finset.univ.image x).card - 1) := by
  have hw : ∃ i j, log (x i) ≠ log (x j) :=
    hd.imp fun i h => h.imp fun j h => fun h' => h (log_injOn_pos (mem_Ioi.2 (hx i)) (mem_Ioi.2 (hx j)) h')
  have hcard : (Finset.univ.image fun i => log (x i)).card = (Finset.univ.image x).card := by
    have : (Finset.univ.image fun i => log (x i)) = (Finset.univ.image x).image log := by rw [Finset.image_image]; rfl
    rw [this]
    refine Finset.card_image_of_injOn fun a ha b hb h => ?_
    obtain ⟨i, _, rfl⟩ := Finset.mem_image.1 (Finset.mem_coe.1 ha)
    obtain ⟨j, _, rfl⟩ := Finset.mem_image.1 (Finset.mem_coe.1 hb)
    exact log_injOn_pos (mem_Ioi.2 (hx i)) (mem_Ioi.2 (hx j)) h
  rw [powSquares_eq hx, ← hcard]
  exact ⟨exp_path_best hy hw, exp_path_peaks hy hw⟩

end Surpyval.DegradationExpPaths

#print axioms Surpyval.DegradationExpPaths.exp_path_best
#print axioms Surpyval.DegradationExpPaths.exp_path_peaks
#print axioms Surpyval.DegradationExpPaths.exp_path_two_best
#print axioms Surpyval.DegradationExpPaths.power_path
