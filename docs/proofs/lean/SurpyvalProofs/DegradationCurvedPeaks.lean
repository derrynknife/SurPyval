import SurpyvalProofs.DegradationCurvedPaths

/-!
# Michaelis-Menten paths of a unit: how many peaks

Theorem 15 of `degradation_joint.rst`: at `m` different times above 0 the fit of `a x / (b + x)`, `b > 0`, has at most `2 m - 3` peaks, and
at most `(3 m - 4) / 2` if the readings are above 0. A *peak* is a place that is better than all others near it: there are
readings on which every `b` is as good, and none of those is a peak.
-/

open Filter Topology Set Real Polynomial

namespace Surpyval.DegradationCurvedPeaks

open Surpyval.DegradationLimits Surpyval.DegradationCurvedPaths

variable {ι : Type*} [Fintype ι] {x y : ι → ℝ}

/-- A peak of the fit: a smaller sum of squares than anywhere else near. -/
def IsFitPeak (S : ℝ × ℝ → ℝ) (p : ℝ × ℝ) : Prop := ∀ᶠ p' in 𝓝 p, p' ≠ p → S p < S p'

open Classical in
/-- `∏ (b + w)` over the times `w` other than `x i`. -/
noncomputable def polOf (x : ι → ℝ) (i : ι) : ℝ[X] := ∏ w ∈ (Finset.univ.image x).erase (x i), (X + C w)

/-- `y · v`, times `∏ (b + w)`. -/
noncomputable def polP (x y : ι → ℝ) : ℝ[X] := ∑ i, C (y i * x i) * polOf x i

/-- `v · v`, times its square. -/
noncomputable def polR (x : ι → ℝ) : ℝ[X] := ∑ i, C (x i ^ 2) * polOf x i ^ 2

/-- `2 P' R - P R'`. -/
noncomputable def polH (x y : ι → ℝ) : ℝ[X] := 2 * derivative (polP x y) * polR x - polP x y * derivative (polR x)

open Classical in
/-- The number of different times. -/
noncomputable def times (x : ι → ℝ) : ℕ := (Finset.univ.image x).card

lemma polOf_degree (x : ι → ℝ) (i : ι) : (polOf x i).natDegree ≤ times x - 1 := by
  classical
  unfold polOf times
  refine (natDegree_prod_le _ _).trans ?_
  refine (Finset.sum_le_sum (g := fun _ => 1) fun w _ => (natDegree_X_add_C w).le).trans (le_of_eq ?_)
  rw [Finset.sum_const, smul_eq_mul, mul_one]
  have : x i ∈ Finset.univ.image x := Finset.mem_image_of_mem _ (Finset.mem_univ _)
  convert Finset.card_erase_of_mem this

lemma polP_degree (x y : ι → ℝ) : (polP x y).natDegree ≤ times x - 1 :=
  natDegree_sum_le_of_forall_le _ _ fun i _ => (natDegree_C_mul_le _ _).trans (polOf_degree x i)

lemma polR_degree (x : ι → ℝ) : (polR x).natDegree ≤ 2 * (times x - 1) :=
  natDegree_sum_le_of_forall_le _ _ fun i _ => (natDegree_C_mul_le _ _).trans
    (natDegree_pow_le.trans (Nat.mul_le_mul_left 2 (polOf_degree x i)))

/-- The highest term cancels. -/
lemma top_cancels {A B : ℝ[X]} {n : ℕ} (hn : 1 ≤ n) (hA : A.natDegree ≤ n) (hB : B.natDegree ≤ 2 * n) :
    (2 * derivative A * B - A * derivative B).natDegree ≤ 3 * n - 2 := by
  have hA' : (derivative A).natDegree ≤ n - 1 := (natDegree_derivative_le A).trans (Nat.sub_le_sub_right hA 1)
  have hB' : (derivative B).natDegree ≤ 2 * n - 1 := (natDegree_derivative_le B).trans (Nat.sub_le_sub_right hB 1)
  have e : 2 * derivative A * B = C 2 * (derivative A * B) := by rw [mul_assoc]; congr 1
  rw [e, natDegree_le_iff_coeff_eq_zero]
  intro N hN
  rcases Nat.lt_or_ge (3 * n - 1) N with h | h
  · have h1 : (derivative A * B).coeff N = 0 :=
      coeff_eq_zero_of_natDegree_lt (natDegree_mul_le.trans_lt (by omega))
    have h2 : (A * derivative B).coeff N = 0 :=
      coeff_eq_zero_of_natDegree_lt (natDegree_mul_le.trans_lt (by omega))
    rw [coeff_sub, coeff_C_mul, h1, h2]; ring
  · obtain rfl : N = 3 * n - 1 := by omega
    have h1 : (derivative A * B).coeff (3 * n - 1) = (derivative A).coeff (n - 1) * B.coeff (2 * n) := by
      rw [show 3 * n - 1 = (n - 1) + 2 * n by omega]; exact coeff_mul_add_eq_of_natDegree_le hA' hB
    have h2 : (A * derivative B).coeff (3 * n - 1) = A.coeff n * (derivative B).coeff (2 * n - 1) := by
      rw [show 3 * n - 1 = n + (2 * n - 1) by omega]; exact coeff_mul_add_eq_of_natDegree_le hA hB'
    rw [coeff_sub, coeff_C_mul, h1, h2, coeff_derivative, coeff_derivative, Nat.sub_add_cancel hn,
      Nat.sub_add_cancel (by omega : 1 ≤ 2 * n), Nat.cast_sub hn, Nat.cast_sub (by omega : 1 ≤ 2 * n)]
    push_cast; ring

/-- The path in terms of the polynomials. -/
lemma mmG_pol (hx : ∀ i, 0 < x i) {b : ℝ} (hb : 0 < b) : mmG x y b = (polP x y).eval b ^ 2 / (polR x).eval b := by
  classical
  let Q := ∏ w ∈ Finset.univ.image x, (b + w)
  have hQ : 0 < Q := Finset.prod_pos fun w hw => by
    obtain ⟨i, _, rfl⟩ := Finset.mem_image.1 hw; have := hx i; linarith
  have each : ∀ i, x i * (polOf x i).eval b = Q * mmV x b i := by
    intro i
    have hi : x i ∈ Finset.univ.image x := Finset.mem_image_of_mem _ (Finset.mem_univ _)
    have h1 : (b + x i) * (polOf x i).eval b = Q := by
      unfold polOf
      rw [eval_prod]
      simp only [eval_add, eval_X, eval_C]
      convert Finset.mul_prod_erase (Finset.univ.image x) (fun w => b + w) hi
    have h2 : b + x i ≠ 0 := by have := hx i; positivity
    unfold mmV
    rw [← h1]; field_simp
  have eP : (polP x y).eval b = Q * ∑ i, y i * mmV x b i := by
    unfold polP
    rw [eval_finsetSum, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [eval_mul, eval_C, mul_assoc, each]; ring
  have eR : (polR x).eval b = Q ^ 2 * ∑ i, mmV x b i ^ 2 := by
    unfold polR
    rw [eval_finsetSum, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [eval_mul, eval_C, eval_pow, ← mul_pow, each]; ring
  unfold mmG
  rw [eP, eR, mul_pow, mul_div_mul_left _ _ (by positivity)]

lemma polR_pos [Nonempty ι] (hx : ∀ i, 0 < x i) {b : ℝ} (hb : 0 < b) : 0 < (polR x).eval b := by
  classical
  unfold polR
  rw [eval_finsetSum]
  refine Finset.sum_pos (fun i _ => ?_) Finset.univ_nonempty
  have : 0 < (polOf x i).eval b := by
    unfold polOf
    rw [eval_prod]
    refine Finset.prod_pos fun w hw => ?_
    obtain ⟨j, _, rfl⟩ := Finset.mem_image.1 (Finset.mem_of_mem_erase hw)
    have := hx j
    simp only [eval_add, eval_X, eval_C]; linarith
  rw [eval_mul, eval_C, eval_pow]
  have := hx i
  positivity

/-- The slope in `log b`. -/
lemma mmG_slope [Nonempty ι] (hx : ∀ i, 0 < x i) (s : ℝ) : HasDerivAt (fun s : ℝ => mmG x y (exp s))
    ((polP x y * polH x y).eval (exp s) * exp s / (polR x).eval (exp s) ^ 2) s := by
  have e : (fun s : ℝ => mmG x y (exp s)) = fun s => (polP x y).eval (exp s) ^ 2 / (polR x).eval (exp s) :=
    funext fun s => mmG_pol hx (exp_pos s)
  rw [e]
  have h1 := ((polP x y).hasDerivAt (exp s)).comp s (hasDerivAt_exp s)
  have h2 := ((polR x).hasDerivAt (exp s)).comp s (hasDerivAt_exp s)
  have h3 := (h1.fun_pow 2).fun_div h2 (polR_pos hx (exp_pos s)).ne'
  refine h3.congr_deriv ?_
  simp only [Function.comp, polH, eval_mul, eval_sub, eval_ofNat]
  push_cast
  ring

/-- At a peak of the fit with `b > 0` `a` is the best one, and `mmG` is higher than near it. -/
lemma mm_peak [Nonempty ι] (hx : ∀ i, 0 < x i) {p : ℝ × ℝ} (hb : 0 < p.2) (hp : IsFitPeak (mmSquares x y) p) :
    p.1 = (∑ i, y i * mmV x p.2 i) / (∑ i, mmV x p.2 i ^ 2) ∧ ∀ᶠ b in 𝓝 p.2, b ≠ p.2 → mmG x y b < mmG x y p.2 := by
  obtain ⟨a, b⟩ := p
  have hb : 0 < b := hb
  set A : ℝ → ℝ := fun b => (∑ i, y i * mmV x b i) / ∑ i, mmV x b i ^ 2 with hA
  have hR := mmV_sq_pos hx hb.le
  have h1 : a = A b := by
    by_contra hne
    -- a step towards the best `a` is better
    have hc : ContinuousAt (fun t : ℝ => (a + t * (A b - a), b)) 0 := by fun_prop
    have h2 : ∀ᶠ p' in 𝓝 (a + 0 * (A b - a), b), p' ≠ (a, b) → mmSquares x y (a, b) < mmSquares x y p' := by
      rw [zero_mul, add_zero]; exact hp
    obtain ⟨t, h3, ht⟩ := (((hc.eventually h2).filter_mono nhdsWithin_le_nhds).and (Ioo_mem_nhdsGT (zero_lt_one' ℝ))).exists
    have hd : A b - a ≠ 0 := sub_ne_zero.2 (Ne.symm hne)
    have h4 := h3 fun h => by
      have : t * (A b - a) = 0 := by have := congrArg Prod.fst h; simp only at this; linarith
      exact (mul_ne_zero ht.1.ne' hd) this
    rw [mmSquares_eq hx hb.le, mmSquares_eq hx hb.le] at h4
    have e : (a + t * (A b - a) - A b) ^ 2 = (1 - t) ^ 2 * (a - A b) ^ 2 := by ring
    rw [show (∑ i, y i * mmV x b i) / ∑ i, mmV x b i ^ 2 = A b from rfl, e] at h4
    have h5 : (1 - t) ^ 2 ≤ 1 := by nlinarith [ht.1, ht.2]
    have := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right h5 (sq_nonneg (a - A b))) hR.le
    linarith
  refine ⟨h1, ?_⟩
  have hvc : ∀ i, ContinuousAt (fun b => mmV x b i) b := fun i => by
    have : ContinuousAt (fun b : ℝ => b + x i) b := by fun_prop
    exact continuousAt_const.div this (add_pos hb (hx i)).ne'
  have hAc : ContinuousAt A b := ContinuousAt.div (tendsto_finsetSum _ fun i _ => (hvc i).const_mul (y i))
    (tendsto_finsetSum _ fun i _ => (hvc i).pow 2) hR.ne'
  have hc : ContinuousAt (fun b => (A b, b)) b := hAc.prodMk continuousAt_id
  have h2 : ∀ᶠ p' in 𝓝 (A b, b), p' ≠ (a, b) → mmSquares x y (a, b) < mmSquares x y p' := by rw [← h1]; exact hp
  filter_upwards [hc.eventually h2, lt_mem_nhds hb] with b' h3 hb' hne
  have h4 := h3 fun h => hne (congrArg Prod.snd h)
  rw [mmSquares_eq hx hb.le, mmSquares_eq hx (show 0 ≤ b' from le_of_lt hb')] at h4
  rw [show (∑ i, y i * mmV x b i) / ∑ i, mmV x b i ^ 2 = A b from rfl, ← h1,
    show (∑ i, y i * mmV x b' i) / ∑ i, mmV x b' i ^ 2 = A b' from rfl, sub_self, sub_self] at h4
  linarith

/-- The peaks, counted by the zeros of a polynomial. -/
lemma mm_peaks_count (hx : ∀ i, 0 < x i) (S : Finset (ℝ × ℝ))
    (hS : ∀ p ∈ S, 0 < p.2 ∧ IsFitPeak (mmSquares x y) p) (hne : S.Nonempty) {N : ℕ} {Q : ℝ[X]} (hQ : Q.natDegree ≤ N)
    (hzero : ∀ b, 0 < b → (polP x y * polH x y).eval b = 0 → Q.eval b = 0) (hQ0 : Q = 0 → polP x y * polH x y = 0) :
    2 * S.card ≤ N + 1 := by
  classical
  rcases isEmpty_or_nonempty ι with hι | hι
  · -- without readings nothing is a peak
    obtain ⟨p, hp⟩ := hne
    have h1 := (hS p hp).2
    have hc : ContinuousAt (fun t : ℝ => (p.1 + t, p.2)) 0 := by fun_prop
    have h2 : ∀ᶠ p' in 𝓝 (p.1 + 0, p.2), p' ≠ p → mmSquares x y p < mmSquares x y p' := by rw [add_zero]; exact h1
    obtain ⟨t, h3, ht⟩ := (((hc.eventually h2).filter_mono nhdsWithin_le_nhds).and (Ioo_mem_nhdsGT (zero_lt_one' ℝ))).exists
    have := h3 fun h => by have := congrArg Prod.fst h; simp at this; linarith [ht.1]
    simp [mmSquares] at this
  let X := S.image fun p => log p.2
  have hX : X.card = S.card := Finset.card_image_of_injOn fun p hp p' hp' h => by
    have h2 : p.2 = p'.2 := log_injOn_pos (mem_Ioi.2 (hS p hp).1) (mem_Ioi.2 (hS p' hp').1) h
    exact Prod.ext (by rw [(mm_peak hx (hS p hp).1 (hS p hp).2).1, (mm_peak hx (hS p' hp').1 (hS p' hp').2).1, h2]) h2
  have hhigh : ∀ s ∈ X, ∀ᶠ s' in 𝓝 s, s' ≠ s → mmG x y (exp s') < mmG x y (exp s) := by
    intro s hs
    obtain ⟨p, hp, rfl⟩ := Finset.mem_image.1 hs
    have h1 := (mm_peak hx (hS p hp).1 (hS p hp).2).2
    rw [← exp_log (hS p hp).1] at h1
    filter_upwards [continuous_exp.continuousAt.eventually h1] with s' h2 hne'
    have := h2 fun h => hne' (exp_injective h)
    simpa only [exp_log (hS p hp).1] using this
  have hQne : Q ≠ 0 := by
    intro h0
    have hz : ∀ s, HasDerivAt (fun s : ℝ => mmG x y (exp s)) 0 s := fun s =>
      (mmG_slope hx s).congr_deriv (by rw [hQ0 h0]; simp)
    have hconst := is_const_of_deriv_eq_zero (fun s => (hz s).differentiableAt) fun s => (hz s).deriv
    obtain ⟨p, hp⟩ := hne
    obtain ⟨s', h1, h2⟩ := (((hhigh _ (Finset.mem_image_of_mem _ hp)).filter_mono
      (nhdsWithin_le_nhds (s := {log p.2}ᶜ))).and self_mem_nhdsWithin).exists
    exact absurd (h1 h2) (by rw [hconst s' (log p.2)]; exact lt_irrefl _)
  have h2 := peaks_le (m := N) (fun s => mmG_slope (y := y) hx s) (fun t ht => by
    have h3 : t.image exp ⊆ Q.roots.toFinset := by
      intro b hb
      obtain ⟨s, hs, rfl⟩ := Finset.mem_image.1 hb
      rw [Multiset.mem_toFinset, mem_roots hQne]
      refine hzero _ (exp_pos s) ?_
      have h4 := ht s hs
      rw [div_eq_zero_iff] at h4
      have h4 := h4.resolve_right (pow_ne_zero 2 (polR_pos hx (exp_pos s)).ne')
      exact (mul_eq_zero.1 h4).resolve_right (exp_pos s).ne'
    calc t.card = (t.image exp).card := (Finset.card_image_of_injective _ exp_injective).symm
      _ ≤ Q.roots.toFinset.card := Finset.card_le_card h3
      _ ≤ Q.roots.card := Multiset.toFinset_card_le _
      _ ≤ Q.natDegree := card_roots' _
      _ ≤ N := hQ) X fun s hs => by
      filter_upwards [hhigh s hs] with s' h
      by_cases he : s' = s
      · rw [he]
      · exact (h he).le
  rwa [hX] at h2

lemma two_times_card (hd : ∃ i j, x i ≠ x j) : 2 ≤ times x := by
  classical
  obtain ⟨i, j, hij⟩ := hd
  unfold times
  have : ({x i, x j} : Finset ℝ) ⊆ Finset.univ.image x := by
    intro w hw
    rcases Finset.mem_insert.1 hw with rfl | hw
    · exact Finset.mem_image_of_mem _ (Finset.mem_univ _)
    · rw [Finset.mem_singleton.1 hw]; exact Finset.mem_image_of_mem _ (Finset.mem_univ _)
  calc 2 = ({x i, x j} : Finset ℝ).card := (Finset.card_pair hij).symm
    _ ≤ _ := by convert Finset.card_le_card this

/-- **Theorem 15 (Michaelis-Menten, peaks)** of degradation_joint.rst. At `m ≥ 2` different times above 0 the fit has at most
`2 m - 3` peaks with `b > 0`. -/
theorem mm_path_peaks (hx : ∀ i, 0 < x i) (hd : ∃ i j, x i ≠ x j) (S : Finset (ℝ × ℝ))
    (hS : ∀ p ∈ S, 0 < p.2 ∧ IsFitPeak (mmSquares x y) p) : S.card ≤ 2 * times x - 3 := by
  have hm := two_times_card hd
  rcases S.eq_empty_or_nonempty with rfl | hne
  · simp
  have hH : (polH x y).natDegree ≤ 3 * (times x - 1) - 2 := top_cancels (by omega) (polP_degree x y) (polR_degree x)
  have := mm_peaks_count (N := 4 * times x - 6) hx S hS hne (Q := polP x y * polH x y)
    (natDegree_mul_le.trans (by have := polP_degree x y; omega)) (fun _ _ h => h) fun h => h
  omega

/-- **Theorem 15 (Michaelis-Menten, peaks with readings above 0)** of degradation_joint.rst. If the readings are above 0 at most
`(3 m - 4) / 2`. -/
theorem mm_path_peaks_pos (hx : ∀ i, 0 < x i) (hd : ∃ i j, x i ≠ x j) (hy : ∀ i, 0 < y i) (S : Finset (ℝ × ℝ))
    (hS : ∀ p ∈ S, 0 < p.2 ∧ IsFitPeak (mmSquares x y) p) : 2 * S.card ≤ 3 * times x - 4 := by
  classical
  have hm := two_times_card hd
  rcases S.eq_empty_or_nonempty with rfl | hne
  · simp
  have hH : (polH x y).natDegree ≤ 3 * (times x - 1) - 2 := top_cancels (by omega) (polP_degree x y) (polR_degree x)
  have hι : Nonempty ι := ⟨hd.choose⟩
  have hP : ∀ b, 0 < b → 0 < (polP x y).eval b := by
    intro b hb
    unfold polP
    rw [eval_finsetSum]
    refine Finset.sum_pos (fun i _ => ?_) Finset.univ_nonempty
    have : 0 < (polOf x i).eval b := by
      unfold polOf
      rw [eval_prod]
      refine Finset.prod_pos fun w hw => ?_
      obtain ⟨j, _, rfl⟩ := Finset.mem_image.1 (Finset.mem_of_mem_erase hw)
      have := hx j
      simp only [eval_add, eval_X, eval_C]; linarith
    rw [eval_mul, eval_C]
    exact mul_pos (mul_pos (hy i) (hx i)) this
  have := mm_peaks_count (N := 3 * times x - 5) hx S hS hne (Q := polH x y) (by omega) (fun b hb h => by
    rw [eval_mul] at h
    exact (mul_eq_zero.1 h).resolve_left (hP b hb).ne') fun h => by rw [h, mul_zero]
  omega

end Surpyval.DegradationCurvedPeaks

#print axioms Surpyval.DegradationCurvedPeaks.mm_path_peaks
#print axioms Surpyval.DegradationCurvedPeaks.mm_path_peaks_pos
