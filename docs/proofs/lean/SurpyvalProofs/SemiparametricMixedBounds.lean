import SurpyvalProofs.SemiparametricMixed

/-!
# Enough for a best answer, with everything mixed: the bounds

For **Theorem 5** of `docs/proofs/semiparametric.rst`: what holds, with numbers that depend on the data alone, of all parameters at which the log-likelihood is at least `t`. The model is in `SemiparametricMixed.lean`, the theorem in `SemiparametricMixedBest.lean`.

* `past_ge`: "Hazards that were run through are bounded";
* `fail_ge`: "A failure has a hazard that is not small";
* `gap_ge`: the differences `β c ⬝ (z i - z k)` are bounded below;
* `cone_bounded`: "The coefficients are bounded", from condition 2; `line_bounded`: with one covariate;
* `quota_ge`, `window_ge`: hazards of steps with an entry after them, and the windows' chances.
-/

open Real Finset
open scoped Matrix

namespace Surpyval.SemiparametricMixed

variable {p m C : ℕ} {ι : Type*} [Fintype ι] {D : ι → MixRow p m C} {may : Fin m → Fin C → Prop}

/-- A failure without right truncation, in one of the steps and of one of the causes in `A`. -/
def Plain (r : MixRow p m C) (A : Finset (Fin m × Fin C)) : Prop := r.what = .failed A ∧ r.tau = none

/-- One number `e > 0` for all rows. -/
lemma least_part (hD : ∀ i, (D i).Legal) (t : ℝ) : ∃ e, 0 < e ∧ e ≤ 1 ∧ ∀ x, Fine D may x → t ≤ mixLik D x → ∀ i, e * (D i).window x ≤ (D i).seen x := by
  classical
  obtain ⟨e, h0, he⟩ : ∃ e : ℝ, 0 < e ∧ ∀ i, e ≤ exp (t / (D i).n) := by
    rcases isEmpty_or_nonempty ι with h | h
    · exact ⟨1, one_pos, fun i => (h.false i).elim⟩
    · obtain ⟨i, hi⟩ := Finite.exists_min fun i => exp (t / (D i).n)
      exact ⟨_, exp_pos _, hi⟩
  refine ⟨min e 1, lt_min h0 one_pos, min_le_right _ _, fun x hx ht i => ?_⟩
  exact (mul_le_mul_of_nonneg_right ((min_le_left _ _).trans (he i)) (hx.2 i).2.le).trans (part_ge hD hx ht i)

omit [Fintype ι] in
/-- *Hazards that were run through are bounded*, with right truncation too. -/
lemma past_ge {x : Par p m C} (hD : ∀ i, (D i).Legal) (hx : Fine D may x) {e : ℝ} (he : 0 < e) {i : ι} (hi : e * (D i).window x ≤ (D i).seen x) {j : Fin m} (hj : (D i).Ran j) : e / (1 + e) ≤ past x (D i).z j := by
  have h1 := seen_le_past hx.1 (hD i) hj
  have h2 := past_mem hx.1 (D i).z j
  rw [div_le_iff₀ (by linarith)]
  have h3 : 1 - past x (D i).z j ≤ (D i).window x := by
    unfold MixRow.window
    rcases ht : (D i).tau with _ | s
    · simp only; linarith
    · simp only
      have h4 := (hD i).2
      have h5 := hj.2
      rcases hw : (D i).what with stop | A
      · rw [hw] at h4; rw [ht] at h4; simp at h4
      · rw [hw] at h4 h5
        obtain ⟨q, hq⟩ := h4.1
        have h6 := (h4.2 q hq).2 s ht
        have h7 := h5 q hq
        linarith [upTo_le hx.1 (D i) hj.1 (show (j : ℕ) < s from lt_trans h7 h6)]
  nlinarith

omit [Fintype ι] in
/-- *A failure has a hazard that is not small*: in one of its steps, and of one of its causes. -/
lemma fail_ge {x : Par p m C} (hx : Fine D may x) {e : ℝ} (he : 0 < e) {i : ι} (hi : e * (D i).window x ≤ (D i).seen x) {A : Finset (Fin m × Fin C)} (hA : Plain (D i) A) : ∃ q ∈ A, e / (1 + m * C) ≤ fail x (D i).z q.1 q.2 := by
  classical
  by_contra hno
  push Not at hno
  have h1 : (D i).window x = 1 := by unfold MixRow.window; rw [hA.2]
  have h2 : (D i).seen x = ∑ q ∈ A, (D i).upTo x q.1 * fail x (D i).z q.1 q.2 := by unfold MixRow.seen; rw [hA.1]
  have pos : (0 : ℝ) < 1 + m * C := by positivity
  have h3 : (D i).seen x ≤ ∑ q ∈ A, e / (1 + m * C) := by
    rw [h2]
    refine sum_le_sum fun q hq => ?_
    have h4 := upTo_mem hx.1 (D i) q.1
    exact (mul_le_of_le_one_left (fail_nonneg hx.1 _ _ _) h4.2).trans (hno q hq).le
  have h5 : (A.card : ℝ) ≤ m * C := by
    have := A.card_le_univ
    simp only [Fintype.card_prod, Fintype.card_fin] at this
    exact_mod_cast this
  rw [sum_const, nsmul_eq_mul] at h3
  rw [h1, mul_one] at hi
  have h6 : (A.card : ℝ) * (e / (1 + m * C)) < e := by
    rw [mul_div_assoc', div_lt_iff₀ pos]; nlinarith
  linarith

omit [Fintype ι] in
/-- A hazard is at least the chance to fail. -/
lemma fail_le {x : Par p m C} (hx : Base D may x) (z : Fin p → ℝ) {j : Fin m} (hj : 0 < x.2.1 j) (c : Fin C) : fail x z j c ≤ x.2.2 j c * exp (x.1 c ⬝ᵥ z) * -log (x.2.1 j) := by
  have hE := ratio_pos hx z j
  have h1 : 1 - past x z j ≤ ratio x z j * -log (x.2.1 j) := by
    have : past x z j = exp (log (x.2.1 j) * ratio x z j) := by unfold past; rw [rpow_def_of_pos hj]
    rw [this]; linarith [add_one_le_exp (log (x.2.1 j) * ratio x z j)]
  have h0 : 0 ≤ x.2.2 j c * exp (x.1 c ⬝ᵥ z) := mul_nonneg (hx.2.1 j c) (exp_pos _).le
  calc fail x z j c ≤ x.2.2 j c * exp (x.1 c ⬝ᵥ z) / ratio x z j * (ratio x z j * -log (x.2.1 j)) := mul_le_mul_of_nonneg_left h1 (div_nonneg h0 hE.le)
    _ = _ := by field_simp

omit [Fintype ι] in
/-- A cause's hazard is at most that of all causes. -/
lemma le_past {x : Par p m C} (hx : Base D may x) (z : Fin p → ℝ) {j : Fin m} (hj : 0 < x.2.1 j) (c : Fin C) {b : ℝ} (hb : 0 < b) (h : b ≤ past x z j) : x.2.2 j c * exp (x.1 c ⬝ᵥ z) * -log (x.2.1 j) ≤ -log b := by
  have h1 : x.2.2 j c * exp (x.1 c ⬝ᵥ z) ≤ ratio x z j := single_le_sum (f := fun c => x.2.2 j c * exp (x.1 c ⬝ᵥ z)) (fun c _ => mul_nonneg (hx.2.1 j c) (exp_pos _).le) (mem_univ c)
  have h2 : 0 ≤ -log (x.2.1 j) := by linarith [log_nonpos (hx.1 j).1 (hx.1 j).2]
  have h3 : log b ≤ log (x.2.1 j) * ratio x z j := by
    have := log_le_log hb h
    rwa [past, log_rpow hj, mul_comm] at this
  nlinarith [mul_le_mul_of_nonneg_right h1 h2]

omit [Fintype ι] in
lemma quota_pos {x : Par p m C} (hx : Base D may x) {z : Fin p → ℝ} {j : Fin m} (h : 0 < past x z j) : 0 < x.2.1 j := by
  refine lt_of_le_of_ne (hx.1 j).1 fun h0 => ?_
  rw [past, ← h0, zero_rpow (ratio_pos hx z j).ne'] at h; exact lt_irrefl _ h

/-- The differences of the coefficients' terms are bounded below: between a failure of cause `c` and every unit that ran through one of its steps. -/
def Near (D : ι → MixRow p m C) (R : ℝ) (c : Fin C) (b : Fin p → ℝ) : Prop := ∀ i A, Plain (D i) A → (∀ q ∈ A, q.2 = c) → ∃ q ∈ A, ∀ k, (D k).Ran q.1 → -R ≤ b ⬝ᵥ ((D i).z - (D k).z)

omit [Fintype ι] in
lemma gap_ge {x : Par p m C} (hD : ∀ i, (D i).Legal) (hx : Fine D may x) {e : ℝ} (he : 0 < e) (hi : ∀ i, e * (D i).window x ≤ (D i).seen x) (c : Fin C) : Near D (-log (e / (1 + m * C) / -log (e / (1 + e)))) c (x.1 c) := by
  intro i A hA hc
  obtain ⟨q, hq, h1⟩ := fail_ge hx he (hi i) hA
  refine ⟨q, hq, fun k hk => ?_⟩
  have pos : (0 : ℝ) < 1 + m * C := by positivity
  have hb : 0 < e / (1 + e) := by positivity
  have h2 := past_ge hD hx he (hi k) hk
  have hq0 := quota_pos hx.1 (hb.trans_le h2)
  have h3 := fail_le hx.1 (D i).z hq0 q.2
  have h4 := le_past hx.1 (D k).z hq0 q.2 hb h2
  rw [hc q hq] at h1 h3 h4
  set a := x.2.2 q.1 c * -log (x.2.1 q.1)
  have h5 : e / (1 + m * C) ≤ a * exp (x.1 c ⬝ᵥ (D i).z) := by simp only [a]; linarith
  have h6 : a * exp (x.1 c ⬝ᵥ (D k).z) ≤ -log (e / (1 + e)) := by simp only [a]; linarith
  have e2 : 0 < e / (1 + m * C) := by positivity
  have ha : 0 < a := by
    by_contra hno; push Not at hno
    have := mul_nonpos_of_nonpos_of_nonneg hno (exp_pos (x.1 c ⬝ᵥ (D i).z)).le; linarith
  have hU : 0 < -log (e / (1 + e)) := (mul_pos ha (exp_pos _)).trans_le h6
  rw [neg_neg, dotProduct_sub, ← log_exp (x.1 c ⬝ᵥ (D i).z - x.1 c ⬝ᵥ (D k).z)]
  refine log_le_log (by positivity) ?_
  rw [exp_sub, div_le_div_iff₀ hU (exp_pos _)]
  have h7 := exp_pos (x.1 c ⬝ᵥ (D i).z)
  have h8 := exp_pos (x.1 c ⬝ᵥ (D k).z)
  calc e / (1 + m * C) * exp (x.1 c ⬝ᵥ (D k).z) ≤ a * exp (x.1 c ⬝ᵥ (D i).z) * exp (x.1 c ⬝ᵥ (D k).z) := mul_le_mul_of_nonneg_right h5 h8.le
    _ = exp (x.1 c ⬝ᵥ (D i).z) * (a * exp (x.1 c ⬝ᵥ (D k).z)) := by ring
    _ ≤ _ := mul_le_mul_of_nonneg_left h6 h7.le

/-- *The coefficients are bounded*: if `d = 0` is the only direction with `d ⬝ v ≥ 0` for all of finitely many `v`, then numbers below which no `b ⬝ v` falls bound `b`. -/
lemma cone_bounded (V : Finset (Fin p → ℝ)) (h : ∀ d : Fin p → ℝ, (∀ v ∈ V, 0 ≤ d ⬝ᵥ v) → d = 0) (R : ℝ) : ∃ B, ∀ b : Fin p → ℝ, (∀ v ∈ V, -R ≤ b ⬝ᵥ v) → ‖b‖ ≤ B := by
  classical
  set f : (Fin p → ℝ) → ℝ := fun d => ∑ v ∈ V, max 0 (-(d ⬝ᵥ v))
  have fc : Continuous f := by
    refine continuous_finsetSum _ fun v _ => continuous_const.max ?_
    have : Continuous fun d : Fin p → ℝ => d ⬝ᵥ v := continuous_finsetSum _ fun k _ => (continuous_apply k).mul continuous_const
    exact this.neg
  have f0 : ∀ d, 0 ≤ f d := fun d => sum_nonneg fun v _ => le_max_left _ _
  have key : ∃ κ, 0 < κ ∧ ∀ d : Fin p → ℝ, ‖d‖ = 1 → κ ≤ f d := by
    rcases (Metric.sphere (0 : Fin p → ℝ) 1).eq_empty_or_nonempty with he | hne
    · exact ⟨1, one_pos, fun d hd => absurd (show d ∈ Metric.sphere (0 : Fin p → ℝ) 1 by simpa using hd) (by rw [he]; exact Set.notMem_empty d)⟩
    · obtain ⟨d, hd, hmin⟩ := (isCompact_sphere (0 : Fin p → ℝ) 1).exists_isMinOn hne fc.continuousOn
      refine ⟨f d, lt_of_le_of_ne (f0 d) fun hz => ?_, fun d' hd' => hmin (by simpa using hd')⟩
      have hd1 : ‖d‖ = 1 := by simpa using hd
      have : d = 0 := h d fun v hv => by
        have := (sum_eq_zero_iff_of_nonneg fun v _ => le_max_left (0 : ℝ) (-(d ⬝ᵥ v))).1 hz.symm v hv
        have h2 := le_max_right (0 : ℝ) (-(d ⬝ᵥ v)); linarith
      rw [this, norm_zero] at hd1; exact zero_ne_one hd1
  obtain ⟨κ, hκ, hk⟩ := key
  refine ⟨V.card * max 0 R / κ, fun b hb => ?_⟩
  rcases eq_or_ne b 0 with h0 | h0
  · rw [h0, norm_zero]; positivity
  · have hn : 0 < ‖b‖ := norm_pos_iff.2 h0
    have h1 := hk (‖b‖⁻¹ • b) (by rw [norm_smul, norm_inv, norm_norm, inv_mul_cancel₀ hn.ne'])
    have h2 : f (‖b‖⁻¹ • b) = ‖b‖⁻¹ * f b := by
      simp only [f, mul_sum]
      refine sum_congr rfl fun v _ => ?_
      rw [smul_dotProduct, smul_eq_mul, mul_max_of_nonneg _ _ (inv_nonneg.2 hn.le), mul_zero, mul_neg]
    have h3 : f b ≤ V.card * max 0 R := by
      rw [← nsmul_eq_mul]
      exact sum_le_card_nsmul _ _ _ fun v hv => max_le_max le_rfl (by linarith [hb v hv])
    rw [h2, inv_mul_eq_div, le_div_iff₀ hn] at h1
    rw [le_div_iff₀ hκ]; linarith

/-- With one covariate: a failure with a strictly higher unit at each step, and one with a strictly lower one, bound the coefficient. -/
lemma line_bounded {D : ι → MixRow 1 m C} {c : Fin C} (hi : ∃ i A, Plain (D i) A ∧ (∀ q ∈ A, q.2 = c) ∧ ∀ q ∈ A, ∃ k, (D k).Ran q.1 ∧ (D i).z 0 < (D k).z 0)
    (lo : ∃ i A, Plain (D i) A ∧ (∀ q ∈ A, q.2 = c) ∧ ∀ q ∈ A, ∃ k, (D k).Ran q.1 ∧ (D k).z 0 < (D i).z 0) (R : ℝ) : ∃ B, ∀ b : Fin 1 → ℝ, Near D R c b → ‖b‖ ≤ B := by
  classical
  obtain ⟨i, A, hA, hc, h1⟩ := hi
  obtain ⟨i', A', hA', hc', h2⟩ := lo
  set s : ι → ι → ℝ := fun a k => if (D a).z 0 = (D k).z 0 then 0 else |R| / |(D a).z 0 - (D k).z 0|
  have s0 : ∀ a k, 0 ≤ s a k := fun a k => by simp only [s]; split_ifs <;> positivity
  have big : ∀ a k, s a k ≤ ∑ a, ∑ k, s a k := fun a k =>
    (single_le_sum (f := fun k => s a k) (fun k _ => s0 a k) (mem_univ k)).trans (single_le_sum (f := fun a => ∑ k, s a k) (fun a _ => sum_nonneg fun k _ => s0 a k) (mem_univ a))
  refine ⟨∑ a, ∑ k, s a k, fun b hb => ?_⟩
  rw [pi_norm_le_iff_of_nonneg (sum_nonneg fun a _ => sum_nonneg fun k _ => s0 a k)]
  intro l
  have hl : l = 0 := Subsingleton.elim _ _
  rw [hl, norm_eq_abs, abs_le]
  have dot : ∀ a k, b ⬝ᵥ ((D a).z - (D k).z) = b 0 * ((D a).z 0 - (D k).z 0) := fun a k => by simp [dotProduct]
  constructor
  · obtain ⟨q, hq, h3⟩ := hb i' A' hA' hc'
    obtain ⟨k, hk, h4⟩ := h2 q hq
    have h5 := h3 k hk
    rw [dot] at h5
    refine (neg_le_neg (big i' k)).trans ?_
    simp only [s, ite_eq_right h4.ne']
    rw [abs_of_pos (sub_pos.2 h4), ← neg_div, div_le_iff₀ (sub_pos.2 h4)]
    linarith [le_abs_self R]
  · obtain ⟨q, hq, h3⟩ := hb i A hA hc
    obtain ⟨k, hk, h4⟩ := h1 q hq
    have h5 := h3 k hk
    rw [dot] at h5
    refine le_trans ?_ (big i k)
    simp only [s, ite_eq_right h4.ne]
    rw [abs_of_neg (sub_neg.2 h4), le_div_iff₀ (by linarith)]
    linarith [le_abs_self R]

omit [Fintype ι] in
/-- Coefficients whose terms are at most `M` keep the hazard ratio between `exp (-M)` and `exp M`. -/
lemma ratio_ge {x : Par p m C} (hx : Base D may x) {z : Fin p → ℝ} {M : ℝ} (hM : ∀ c, |x.1 c ⬝ᵥ z| ≤ M) (j : Fin m) : exp (-M) ≤ ratio x z j ∧ ratio x z j ≤ exp M := by
  constructor
  · calc exp (-M) = ∑ c, x.2.2 j c * exp (-M) := by rw [← sum_mul, hx.2.2.1 j, one_mul]
      _ ≤ _ := sum_le_sum fun c _ => mul_le_mul_of_nonneg_left (exp_le_exp.2 (abs_le.1 (hM c)).1) (hx.2.1 j c)
  · calc ratio x z j ≤ ∑ c, x.2.2 j c * exp M := sum_le_sum fun c _ => mul_le_mul_of_nonneg_left (exp_le_exp.2 (abs_le.1 (hM c)).2) (hx.2.1 j c)
      _ = exp M := by rw [← sum_mul, hx.2.2.1 j, one_mul]

omit [Fintype ι] in
/-- The hazard of a step that was run through. -/
lemma quota_ge {x : Par p m C} (hx : Base D may x) {z : Fin p → ℝ} {M : ℝ} (hM : ∀ c, |x.1 c ⬝ᵥ z| ≤ M) {j : Fin m} {b : ℝ} (hb : 0 < b) (h : b ≤ past x z j) : b ^ exp M ≤ x.2.1 j := by
  have h0 := quota_pos hx (hb.trans_le h)
  have h1 : past x z j ≤ x.2.1 j ^ exp (-M) := rpow_le_rpow_of_exponent_ge h0 (hx.1 j).2 (ratio_ge hx hM j).1
  calc b ^ exp M ≤ (x.2.1 j ^ exp (-M)) ^ exp M := rpow_le_rpow hb.le (h.trans h1) (exp_pos _).le
    _ = x.2.1 j := by rw [← rpow_mul (hx.1 j).1, ← exp_add, neg_add_cancel, exp_zero, rpow_one]

omit [Fintype ι] in
/-- A window that holds the steps of a failure without right truncation has a chance that is not small. -/
lemma window_ge {x : Par p m C} (hx : Fine D may x) {M : ℝ} (hM : ∀ c i, |x.1 c ⬝ᵥ (D i).z| ≤ M) {e : ℝ} (he : 0 < e) (he1 : e ≤ 1) (hi : ∀ i, e * (D i).window x ≤ (D i).seen x)
    (h3 : ∀ i t, (D i).tau = some t → ∃ k A, Plain (D k) A ∧ ∀ q ∈ A, (D i).start ≤ q.1 ∧ (q.1 : ℕ) < t) (i : ι) : 1 - (1 - e / (1 + m * C)) ^ exp (-(2 * M)) ≤ (D i).window x := by
  have pos : (1 : ℝ) ≤ 1 + m * C := by have : (0 : ℝ) ≤ m * C := by positivity
                                       linarith
  have e2 : 0 < e / (1 + m * C) := by positivity
  have e3 : e / (1 + m * C) ≤ 1 := (div_le_one (by linarith)).2 (by linarith)
  unfold MixRow.window
  rcases ht : (D i).tau with _ | t
  · simp only; linarith [rpow_nonneg (show 0 ≤ 1 - e / (1 + m * C) by linarith) (exp (-(2 * M)))]
  · simp only
    obtain ⟨k, A, hA, hin⟩ := h3 i t ht
    obtain ⟨q, hq, h1⟩ := fail_ge hx he (hi k) hA
    have h2 : fail x (D k).z q.1 q.2 ≤ 1 - past x (D k).z q.1 := by
      rw [← fail_sum hx.1]; exact single_le_sum (f := fun c => fail x (D k).z q.1 c) (fun c _ => fail_nonneg hx.1 _ _ c) (mem_univ q.2)
    have h4 := upTo_le hx.1 (D i) (hin q hq).1 (hin q hq).2
    have h5 : exp (-(2 * M)) * ratio x (D k).z q.1 ≤ ratio x (D i).z q.1 := by
      calc _ ≤ exp (-(2 * M)) * exp M := mul_le_mul_of_nonneg_left (ratio_ge hx.1 (fun c => hM c k) q.1).2 (exp_pos _).le
        _ = exp (-M) := by rw [← exp_add]; ring_nf
        _ ≤ _ := (ratio_ge hx.1 (fun c => hM c i) q.1).1
    have h6 : past x (D i).z q.1 ≤ past x (D k).z q.1 ^ exp (-(2 * M)) := by
      have hr := hx.1.1 q.1
      have ho : 0 < exp (-(2 * M)) * ratio x (D k).z q.1 := mul_pos (exp_pos _) (ratio_pos hx.1 _ _)
      unfold past
      rw [← rpow_mul hr.1, mul_comm (ratio x (D k).z q.1)]
      exact rpow_le_rpow_of_exponent_ge' hr.1 hr.2 ho.le h5
    have h7 : past x (D k).z q.1 ^ exp (-(2 * M)) ≤ (1 - e / (1 + m * C)) ^ exp (-(2 * M)) := rpow_le_rpow (past_mem hx.1 _ _).1 (by linarith) (exp_pos _).le
    linarith

end Surpyval.SemiparametricMixed
