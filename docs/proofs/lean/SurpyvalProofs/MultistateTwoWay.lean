import SurpyvalProofs.MultistateWindows

/-!
# Two states, each left for the other, seen at visits

Theorems 9 and 10 of `docs/proofs/multistate.rst`, and Lemma 2 for shares that can be 0. The rates are `lam ≥ 0` from the first
state and `mu ≥ 0` from the second, `s = lam + mu`, `share = lam / s`, and `F = 1 - e^{-s t}` for a gap of length `t`. A gap
is a length with four counts. A rate can be 0, and a chance too: so what is compared is the likelihood itself, a product
of powers of chances (`0 ^ 0 = 1`), and not its log. Where no chance is 0 the one is highest where the other is.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology

namespace Surpyval.MultistateTwoWay

/-! ## Lemma 2, with shares and counts of 0 -/

section Shares

variable {ι : Type*} [Fintype ι]

/-- **Lemma 2** of multistate.rst for all shares `π_k ≥ 0` with a sum of at most 1, and counts that can be 0: `∏ π_k ^ D_k` is highest at
`D_k / D` and nowhere else. -/
theorem multistate_shares_product {D q : ι → ℝ} (hD : ∀ k, 0 ≤ D k) (hS : 0 < ∑ k, D k) (hq : ∀ k, 0 ≤ q k)
    (h1 : ∑ k, q k ≤ 1) :
    ∏ k, q k ^ D k ≤ ∏ k, (D k / ∑ j, D j) ^ D k ∧
      (q ≠ (fun k => D k / ∑ j, D j) → ∏ k, q k ^ D k < ∏ k, (D k / ∑ j, D j) ^ D k) := by
  classical
  set S := ∑ j, D j
  -- the shares as multiples of the best
  set z : ι → ℝ := fun k => q k / (D k / S)
  have hz : ∀ k ∈ Finset.univ, 0 ≤ z k := fun k _ => div_nonneg (hq k) (div_nonneg (hD k) hS.le)
  have hw : ∀ k ∈ Finset.univ, 0 ≤ D k / S := fun k _ => div_nonneg (hD k) hS.le
  have hw1 : ∑ k, D k / S = 1 := by rw [← Finset.sum_div, div_self hS.ne']
  have hterm : ∀ k, D k / S * z k = if D k = 0 then 0 else q k := fun k => by
    split_ifs with h
    · simp [h]
    · simp only [z]; field_simp
  have hmean : ∑ k, D k / S * z k ≤ 1 := by
    refine le_trans (Finset.sum_le_sum fun k _ => ?_) h1
    rw [hterm]; split_ifs
    · exact hq k
    · exact le_rfl
  have hG : 0 ≤ ∏ k, z k ^ (D k / S) := Finset.prod_nonneg fun k _ => rpow_nonneg (hz k (Finset.mem_univ k)) _
  have hB : 0 < ∏ k, (D k / S) ^ D k := Finset.prod_pos fun k _ => by
    rcases eq_or_lt_of_le (hD k) with h | h
    · simp [← h]
    · positivity
  have hfac : ∏ k, q k ^ D k = (∏ k, (D k / S) ^ D k) * (∏ k, z k ^ (D k / S)) ^ S := by
    rw [← finsetProd_rpow _ _ fun k _ => rpow_nonneg (hz k (Finset.mem_univ k)) _, ← Finset.prod_mul_distrib]
    refine Finset.prod_congr rfl fun k _ => ?_
    rcases eq_or_lt_of_le (hD k) with h | h
    · simp [← h]
    · rw [← rpow_mul (hz k (Finset.mem_univ k)), div_mul_cancel₀ _ hS.ne', ← mul_rpow (by positivity) (hz k (Finset.mem_univ k))]
      congr 1; simp only [z]; field_simp
  have hAG := geom_mean_le_arith_mean_weighted Finset.univ (fun k => D k / S) z hw hw1 hz
  constructor
  · rw [hfac]
    exact mul_le_of_le_one_right hB.le (rpow_le_one hG (hAG.trans hmean) hS.le)
  · intro hne
    rw [hfac]
    refine mul_lt_of_lt_one_right hB (rpow_lt_one hG ?_ hS)
    rcases eq_or_lt_of_le hmean with hm | hm
    swap
    · exact lt_of_le_of_lt hAG hm
    rw [← hm]
    refine lt_of_le_of_ne hAG fun he => hne ?_
    have h2 := (geom_mean_eq_arith_mean_weighted_iff_of_nonneg' Finset.univ (fun k => D k / S) z hw hw1 hz).mp he
    have h3 : ∀ k, D k ≠ 0 → q k = D k / S := fun k hk => by
      have h4 := h2 k (Finset.mem_univ k) (div_ne_zero hk hS.ne')
      rw [hm] at h4
      have h5 : D k / S ≠ 0 := div_ne_zero hk hS.ne'
      simp only [z] at h4
      rwa [div_eq_one_iff_eq h5] at h4
    -- the others add to nothing
    have h6 : ∑ k, (q k - D k / S * z k) ≤ 0 := by rw [Finset.sum_sub_distrib, hm]; linarith
    have h7 : ∀ k ∈ Finset.univ, 0 ≤ q k - D k / S * z k := fun k _ => by
      rw [hterm]; split_ifs
      · simpa using hq k
      · simp
    have h8 := (Finset.sum_eq_zero_iff_of_nonneg h7).mp (le_antisymm h6 (Finset.sum_nonneg h7))
    ext k
    by_cases hk : D k = 0
    · have := h8 k (Finset.mem_univ k)
      rw [hterm, ite_eq_left hk] at this
      rw [hk, zero_div]; linarith
    · exact h3 k hk

/-- Two shares: `p ^ a (1 - p) ^ b` is highest at `a / (a + b)` and nowhere else. -/
lemma two_shares {a b p : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (hab : 0 < a + b) (h0 : 0 ≤ p) (h1 : p ≤ 1) :
    p ^ a * (1 - p) ^ b ≤ (a / (a + b)) ^ a * (1 - a / (a + b)) ^ b ∧
      (p ≠ a / (a + b) → p ^ a * (1 - p) ^ b < (a / (a + b)) ^ a * (1 - a / (a + b)) ^ b) := by
  have h := multistate_shares_product (D := ![a, b]) (q := ![p, 1 - p])
    (by intro k; fin_cases k <;> simp [ha, hb]) (by simpa using hab) (by intro k; fin_cases k <;> simp [h0, h1])
    (by simp)
  have e : 1 - a / (a + b) = b / (a + b) := by field_simp; ring
  simp only [Fin.prod_univ_two, Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one] at h
  rw [e]
  refine ⟨h.1, fun hne => h.2 fun he => hne ?_⟩
  simpa using congrFun he 0

end Shares

/-! ## The data and the likelihood -/

/-- Gaps of one length `t`, and how many of them start and end in each of the two states. -/
structure Gaps where
  t : ℝ
  n11 : ℝ
  n12 : ℝ
  n21 : ℝ
  n22 : ℝ

def Gaps.Legal (g : Gaps) : Prop := 0 < g.t ∧ 0 ≤ g.n11 ∧ 0 ≤ g.n12 ∧ 0 ≤ g.n21 ∧ 0 ≤ g.n22

/-- The chances of a gap at the share `pi` of the first rate, where `y = e^{-s}`: `1 - pi F`, `pi F`, `(1 - pi) F` and `1 - (1 - pi) F` with
`F = 1 - y ^ t`. -/
noncomputable def Gaps.chance (g : Gaps) (y pi : ℝ) : ℝ :=
  (1 - pi * (1 - y ^ g.t)) ^ g.n11 * (pi * (1 - y ^ g.t)) ^ g.n12
    * ((1 - pi) * (1 - y ^ g.t)) ^ g.n21 * (1 - (1 - pi) * (1 - y ^ g.t)) ^ g.n22

variable {γ : Type*} [Fintype γ]

/-- The likelihood at `y = e^{-s}` and the share `pi`. -/
noncomputable def likAt (g : γ → Gaps) (y pi : ℝ) : ℝ := ∏ j, (g j).chance y pi

/-- The likelihood at the rates `lam` and `mu`. -/
noncomputable def lik (g : γ → Gaps) (lam mu : ℝ) : ℝ := likAt g (exp (-(lam + mu))) (lam / (lam + mu))

/-- Best rates: none are more likely. -/
def IsBest (g : γ → Gaps) (lam mu : ℝ) : Prop :=
  0 ≤ lam ∧ 0 ≤ mu ∧ ∀ l m, 0 ≤ l → 0 ≤ m → lik g l m ≤ lik g lam mu

/-- The numbers of gaps that end in the first state and in the second. -/
noncomputable def endFirst (g : γ → Gaps) : ℝ := ∑ j, ((g j).n11 + (g j).n21)
noncomputable def endSecond (g : γ → Gaps) : ℝ := ∑ j, ((g j).n12 + (g j).n22)

/-- `π̂`, the share of the gaps that end in the second state. -/
noncomputable def endShare (g : γ → Gaps) : ℝ := endSecond g / (endSecond g + endFirst g)

/-- `e^B`: the likelihood of visits that say nothing of the next, at that share. -/
noncomputable def expB (g : γ → Gaps) : ℝ := endShare g ^ endSecond g * (1 - endShare g) ^ endFirst g

/-! ### The chances -/

/-- The chance of the move from the first state over a gap `t`, by rates: `lam / s (1 - e^{-s t})`. -/
lemma power_of_exp (s t : ℝ) : exp (-s) ^ t = exp (-(s * t)) := by rw [← exp_mul]; ring_nf

lemma pow_mem {y t : ℝ} (hy : y ∈ Icc (0 : ℝ) 1) (ht : 0 < t) : y ^ t ∈ Icc (0 : ℝ) 1 :=
  ⟨rpow_nonneg hy.1 _, rpow_le_one hy.1 hy.2 ht.le⟩

lemma chance_nonneg {g : Gaps} (hg : g.Legal) {y pi : ℝ} (hy : y ∈ Icc (0 : ℝ) 1) (hp : pi ∈ Icc (0 : ℝ) 1) :
    0 ≤ g.chance y pi := by
  have hF := pow_mem hy hg.1
  have h1 : 0 ≤ 1 - y ^ g.t := by linarith [hF.2]
  have h2 : 1 - y ^ g.t ≤ 1 := by linarith [hF.1]
  have h3 : 0 ≤ 1 - pi := by linarith [hp.2]
  have h4 : 0 ≤ 1 - pi * (1 - y ^ g.t) := by nlinarith [hp.1, hp.2, mul_nonneg hp.1 h1]
  have h5 : 0 ≤ 1 - (1 - pi) * (1 - y ^ g.t) := by nlinarith [hp.1, hp.2, mul_nonneg h3 h1]
  have h6 := mul_nonneg hp.1 h1
  have h7 := mul_nonneg h3 h1
  unfold Gaps.chance; positivity

lemma likAt_nonneg {g : γ → Gaps} (hg : ∀ j, (g j).Legal) {y pi : ℝ} (hy : y ∈ Icc (0 : ℝ) 1) (hp : pi ∈ Icc (0 : ℝ) 1) :
    0 ≤ likAt g y pi := Finset.prod_nonneg fun j _ => chance_nonneg (hg j) hy hp

lemma chance_continuous {g : Gaps} (hg : g.Legal) : Continuous fun q : ℝ × ℝ => g.chance q.1 q.2 := by
  obtain ⟨ht, h1, h2, h3, h4⟩ := hg
  have hy : Continuous fun q : ℝ × ℝ => q.1 ^ g.t := (continuous_rpow_const ht.le).comp continuous_fst
  unfold Gaps.chance
  refine ((Continuous.mul ?_ ?_).mul ?_).mul ?_
  · exact (continuous_rpow_const h1).comp (by fun_prop)
  · exact (continuous_rpow_const h2).comp (by fun_prop)
  · exact (continuous_rpow_const h3).comp (by fun_prop)
  · exact (continuous_rpow_const h4).comp (by fun_prop)

lemma likAt_continuous {g : γ → Gaps} (hg : ∀ j, (g j).Legal) : Continuous fun q : ℝ × ℝ => likAt g q.1 q.2 :=
  continuous_finsetProd _ fun j _ => chance_continuous (hg j)

/-- Rates are the same as an `y = e^{-s}` in `(0, 1]` and a share. -/
lemma likAt_of_rates (g : γ → Gaps) {lam mu : ℝ} (hl : 0 ≤ lam) (hm : 0 ≤ mu) :
    lik g lam mu = likAt g (exp (-(lam + mu))) (lam / (lam + mu)) ∧ exp (-(lam + mu)) ∈ Ioc (0 : ℝ) 1 ∧
      lam / (lam + mu) ∈ Icc (0 : ℝ) 1 := by
  refine ⟨rfl, ⟨exp_pos _, exp_le_one_iff.mpr (by linarith)⟩, by positivity, ?_⟩
  rcases eq_or_lt_of_le (add_nonneg hl hm) with h | h
  · simp [← h]
  · rw [div_le_one h]; linarith

lemma rates_of_likAt {g : γ → Gaps} {y pi : ℝ} (hy : y ∈ Ioc (0 : ℝ) 1) (hp : pi ∈ Icc (0 : ℝ) 1) :
    ∃ lam mu, 0 ≤ lam ∧ 0 ≤ mu ∧ lik g lam mu = likAt g y pi := by
  have hs : 0 ≤ -log y := by linarith [log_nonpos hy.1.le hy.2]
  refine ⟨-log y * pi, -log y * (1 - pi), mul_nonneg hs hp.1, mul_nonneg hs (by linarith [hp.2]), ?_⟩
  have e : -log y * pi + -log y * (1 - pi) = -log y := by ring
  rw [lik, e, neg_neg, exp_log hy.1]
  rcases eq_or_lt_of_le hy.2 with h | h
  · subst h; simp [likAt, Gaps.chance]
  · have : -log y ≠ 0 := by linarith [log_neg hy.1 h]
    rw [mul_div_cancel_left₀ _ this]

/-- Without a memory (`s = ∞`) each gap has the chance of where it ends. -/
lemma likAt_zero {g : γ → Gaps} (hg : ∀ j, (g j).Legal) {pi : ℝ} (hp : pi ∈ Icc (0 : ℝ) 1) :
    likAt g 0 pi = pi ^ endSecond g * (1 - pi) ^ endFirst g := by
  have h3 : 0 ≤ 1 - pi := by linarith [hp.2]
  have hs : ∀ (f : γ → ℝ) (x : ℝ), 0 ≤ x → (∀ j, 0 ≤ f j) → x ^ (∑ j, f j) = ∏ j, x ^ f j := fun f x hx hf =>
    rpow_sum_of_nonneg hx fun j _ => hf j
  rw [endSecond, endFirst, hs _ _ hp.1 fun j => add_nonneg (hg j).2.2.1 (hg j).2.2.2.2,
    hs _ _ h3 fun j => add_nonneg (hg j).2.1 (hg j).2.2.2.1, ← Finset.prod_mul_distrib]
  refine Finset.prod_congr rfl fun j _ => ?_
  obtain ⟨ht, h11, h12, h21, h22⟩ := hg j
  rw [Gaps.chance, zero_rpow ht.ne', rpow_add_of_nonneg hp.1 h12 h22, rpow_add_of_nonneg h3 h11 h21]
  simp only [sub_zero, mul_one, sub_sub_cancel]
  ring

lemma endFirst_nonneg {g : γ → Gaps} (hg : ∀ j, (g j).Legal) : 0 ≤ endFirst g :=
  Finset.sum_nonneg fun j _ => add_nonneg (hg j).2.1 (hg j).2.2.2.1

lemma endSecond_nonneg {g : γ → Gaps} (hg : ∀ j, (g j).Legal) : 0 ≤ endSecond g :=
  Finset.sum_nonneg fun j _ => add_nonneg (hg j).2.2.1 (hg j).2.2.2.2

lemma endShare_mem {g : γ → Gaps} (hg : ∀ j, (g j).Legal) : endShare g ∈ Icc (0 : ℝ) 1 := by
  have h1 := endFirst_nonneg hg
  have h2 := endSecond_nonneg hg
  refine ⟨by unfold endShare; positivity, ?_⟩
  rcases eq_or_lt_of_le (add_nonneg h2 h1) with h | h
  · simp [endShare, ← h]
  · rw [endShare, div_le_one h]; linarith

/-- The limits for `s` without end are at most `e^B`, by Lemma 2. -/
lemma likAt_zero_le {g : γ → Gaps} (hg : ∀ j, (g j).Legal) {pi : ℝ} (hp : pi ∈ Icc (0 : ℝ) 1) :
    likAt g 0 pi ≤ expB g := by
  rw [likAt_zero hg hp]
  have h1 := endFirst_nonneg hg
  have h2 := endSecond_nonneg hg
  rcases eq_or_lt_of_le (add_nonneg h2 h1) with h | h
  · have e1 : endSecond g = 0 := by linarith
    have e2 : endFirst g = 0 := by linarith
    simp [expB, e1, e2]
  · exact (two_shares h2 h1 h hp.1 hp.2).1

/-- **Theorem 10 (a)** of multistate.rst. There are best rates exactly if some rates have `ℓ ≥ B`. -/
theorem two_way_best_iff {g : γ → Gaps} (hg : ∀ j, (g j).Legal) :
    (∃ lam mu, IsBest g lam mu) ↔ ∃ lam mu, 0 ≤ lam ∧ 0 ≤ mu ∧ expB g ≤ lik g lam mu := by
  have hc := likAt_continuous hg
  constructor
  · rintro ⟨lam, mu, hl, hm, hb⟩
    refine ⟨lam, mu, hl, hm, ?_⟩
    have hp := endShare_mem hg
    have h0 : expB g = likAt g 0 (endShare g) := (likAt_zero hg hp).symm
    have ht : Tendsto (fun y : ℝ => likAt g y (endShare g)) (𝓝[>] 0) (𝓝 (likAt g 0 (endShare g))) :=
      ((hc.comp (by fun_prop : Continuous fun y : ℝ => (y, endShare g))).tendsto 0).mono_left nhdsWithin_le_nhds
    rw [h0]
    refine le_of_tendsto ht ?_
    have h1 : ∀ᶠ y : ℝ in 𝓝[>] 0, y < 1 := nhdsWithin_le_nhds (Iio_mem_nhds one_pos)
    filter_upwards [self_mem_nhdsWithin, h1] with y hy hy1
    obtain ⟨l, m, hl', hm', he⟩ := rates_of_likAt (g := g) ⟨hy, hy1.le⟩ hp
    rw [← he]; exact hb l m hl' hm'
  · rintro ⟨l, m, hl, hm, hlm⟩
    obtain ⟨⟨y, pi⟩, hq, hmax⟩ := (isCompact_Icc.prod isCompact_Icc : IsCompact (Icc (0 : ℝ) 1 ×ˢ Icc (0 : ℝ) 1)).exists_isMaxOn
      ⟨(0, 0), by simp⟩ hc.continuousOn
    have hy : y ∈ Icc (0 : ℝ) 1 := hq.1
    have hp : pi ∈ Icc (0 : ℝ) 1 := hq.2
    have hall : ∀ l' m', 0 ≤ l' → 0 ≤ m' → lik g l' m' ≤ likAt g y pi := fun l' m' h1 h2 => by
      obtain ⟨he, h3, h4⟩ := likAt_of_rates g h1 h2
      rw [he]
      exact isMaxOn_iff.mp hmax (exp (-(l' + m')), l' / (l' + m')) ⟨⟨h3.1.le, h3.2⟩, h4⟩
    rcases eq_or_lt_of_le hy.1 with h | h
    · refine ⟨l, m, hl, hm, fun l' m' h1 h2 => (hall l' m' h1 h2).trans (le_trans ?_ hlm)⟩
      rw [← h]; exact likAt_zero_le hg hp
    · obtain ⟨lam, mu, h1, h2, he⟩ := rates_of_likAt (g := g) ⟨h, hy.2⟩ hp
      exact ⟨lam, mu, h1, h2, fun l' m' h3 h4 => (hall l' m' h3 h4).trans he.ge⟩

/-- **Theorem 10 (c)** of multistate.rst. If every gap ends in the same state and some unit moved, there are no best rates. -/
theorem two_way_none_same_end {g : γ → Gaps} (hg : ∀ j, (g j).Legal)
    (h : ((∀ j, (g j).n11 = 0 ∧ (g j).n21 = 0) ∧ ∃ j, 0 < (g j).n12) ∨
      ((∀ j, (g j).n12 = 0 ∧ (g j).n22 = 0) ∧ ∃ j, 0 < (g j).n21)) :
    ¬ ∃ lam mu, IsBest g lam mu := by
  rw [two_way_best_iff hg]
  rintro ⟨lam, mu, hl, hm, hle⟩
  refine absurd hle (not_le.mpr ?_)
  obtain ⟨he, hy, hp⟩ := likAt_of_rates g hl hm
  rw [he]
  set y := exp (-(lam + mu))
  set pi := lam / (lam + mu)
  have hy' : y ∈ Icc (0 : ℝ) 1 := ⟨hy.1.le, hy.2⟩
  have hF : ∀ j, 0 ≤ 1 - y ^ (g j).t ∧ 1 - y ^ (g j).t < 1 := fun j => by
    have := pow_mem hy' (hg j).1
    exact ⟨by linarith [this.2], by linarith [rpow_pos_of_pos hy.1 (g j).t]⟩
  have hp' : 0 ≤ 1 - pi := by linarith [hp.2]
  have mv : ∀ q ∈ Icc (0 : ℝ) 1, ∀ j, 0 ≤ q * (1 - y ^ (g j).t) ∧ q * (1 - y ^ (g j).t) < 1 := fun q hq j =>
    ⟨mul_nonneg hq.1 (hF j).1, by nlinarith [hq.1, hq.2, (hF j).1, (hF j).2]⟩
  have m1 := mv pi hp
  have m2 := mv (1 - pi) ⟨hp', by linarith [hp.1]⟩
  have hcle : ∀ j, (g j).chance y pi ≤ 1 := fun j => by
    obtain ⟨-, h1, h2, h3, h4⟩ := hg j
    unfold Gaps.chance
    have a1 := rpow_le_one (by linarith [(m1 j).2]) (by linarith [(m1 j).1] : 1 - pi * (1 - y ^ (g j).t) ≤ 1) h1
    have a2 := rpow_le_one (m1 j).1 (m1 j).2.le h2
    have a3 := rpow_le_one (m2 j).1 (m2 j).2.le h3
    have a4 := rpow_le_one (by linarith [(m2 j).2]) (by linarith [(m2 j).1] : 1 - (1 - pi) * (1 - y ^ (g j).t) ≤ 1) h4
    have b1 := rpow_nonneg (by linarith [(m1 j).2] : 0 ≤ 1 - pi * (1 - y ^ (g j).t)) (g j).n11
    have b2 := rpow_nonneg (m1 j).1 (g j).n12
    have b3 := rpow_nonneg (m2 j).1 (g j).n21
    have b4 := rpow_nonneg (by linarith [(m2 j).2] : 0 ≤ 1 - (1 - pi) * (1 - y ^ (g j).t)) (g j).n22
    have c1 := mul_nonneg b1 b2
    have c2 := (mul_le_mul a1 a2 b2 zero_le_one).trans (one_mul (1 : ℝ)).le
    have c3 := mul_nonneg c1 b3
    have c4 := (mul_le_mul c2 a3 b3 zero_le_one).trans (one_mul (1 : ℝ)).le
    exact (mul_le_mul c4 a4 b4 zero_le_one).trans (one_mul (1 : ℝ)).le
  have hB : expB g = 1 := by
    rcases h with ⟨h, j, hj⟩ | ⟨h, j, hj⟩
    · have e1 : endFirst g = 0 := Finset.sum_eq_zero fun j _ => by rw [(h j).1, (h j).2, add_zero]
      have e2 : 0 < endSecond g := Finset.sum_pos' (fun j _ => add_nonneg (hg j).2.2.1 (hg j).2.2.2.2)
        ⟨j, Finset.mem_univ j, by linarith [(hg j).2.2.2.2]⟩
      simp [expB, endShare, e1, div_self e2.ne']
    · have e1 : endSecond g = 0 := Finset.sum_eq_zero fun j _ => by rw [(h j).1, (h j).2, add_zero]
      simp [expB, endShare, e1]
  rw [hB]
  have hone : ∃ j, (g j).chance y pi < 1 := by
    rcases h with ⟨h, j, hj⟩ | ⟨h, j, hj⟩
    · refine ⟨j, ?_⟩
      obtain ⟨-, h1, h2, h3, h4⟩ := hg j
      unfold Gaps.chance
      rw [(h j).1, (h j).2, rpow_zero, rpow_zero, one_mul, mul_one]
      have a4 := rpow_le_one (by linarith [(m2 j).2]) (by linarith [(m2 j).1] : 1 - (1 - pi) * (1 - y ^ (g j).t) ≤ 1) h4
      have b4 := rpow_nonneg (by linarith [(m2 j).2] : 0 ≤ 1 - (1 - pi) * (1 - y ^ (g j).t)) (g j).n22
      have a2 := rpow_lt_one (m1 j).1 (m1 j).2 hj
      have b2 := rpow_nonneg (m1 j).1 (g j).n12
      nlinarith
    · refine ⟨j, ?_⟩
      obtain ⟨-, h1, h2, h3, h4⟩ := hg j
      unfold Gaps.chance
      rw [(h j).1, (h j).2, rpow_zero, rpow_zero, mul_one, mul_one]
      have a1 := rpow_le_one (by linarith [(m1 j).2]) (by linarith [(m1 j).1] : 1 - pi * (1 - y ^ (g j).t) ≤ 1) h1
      have b1 := rpow_nonneg (by linarith [(m1 j).2] : 0 ≤ 1 - pi * (1 - y ^ (g j).t)) (g j).n11
      have a3 := rpow_lt_one (m2 j).1 (m2 j).2 hj
      have b3 := rpow_nonneg (m2 j).1 (g j).n21
      nlinarith
  obtain ⟨j, hj⟩ := hone
  classical
  rw [likAt, ← Finset.mul_prod_erase _ _ (Finset.mem_univ j)]
  have h1 : ∏ i ∈ Finset.univ.erase j, (g i).chance y pi ≤ 1 :=
    Finset.prod_le_one₀ (fun i _ => chance_nonneg (hg i) hy' hp) fun i _ => hcle i
  have h2 : 0 ≤ ∏ i ∈ Finset.univ.erase j, (g i).chance y pi := Finset.prod_nonneg fun i _ => chance_nonneg (hg i) hy' hp
  nlinarith [chance_nonneg (hg j) hy' hp]

/-! ## Theorem 10 (b) -/

/-- The page's `c_t(π)`. -/
noncomputable def Gaps.odds (g : Gaps) (pi : ℝ) : ℝ :=
  g.n11 * (pi / (1 - pi)) + g.n22 * ((1 - pi) / pi) - g.n12 - g.n21

/-- What a gap adds to `ℓ - B` at the share `pi`, with `q = e^{-s t}`. -/
noncomputable def Gaps.gain (g : Gaps) (pi q : ℝ) : ℝ :=
  g.n11 * log (1 + q * (pi / (1 - pi))) + g.n22 * log (1 + q * ((1 - pi) / pi)) + (g.n12 + g.n21) * log (1 - q)

lemma chance_eq_gain {g : Gaps} (hg : g.Legal) {y pi : ℝ} (hy : y ∈ Ioo (0 : ℝ) 1) (hp : pi ∈ Ioo (0 : ℝ) 1) :
    g.chance y pi = g.chance 0 pi * exp (g.gain pi (y ^ g.t)) := by
  obtain ⟨hp0, hp1⟩ := hp
  have hq0 : 0 < y ^ g.t := rpow_pos_of_pos hy.1 _
  have hq1 : y ^ g.t < 1 := rpow_lt_one hy.1.le hy.2 hg.1
  have hp' : 0 < 1 - pi := by linarith
  set q := y ^ g.t
  have h1q : 0 < 1 - q := by linarith
  have a1 : 0 < 1 + q * (pi / (1 - pi)) := by positivity
  have a2 : 0 < 1 + q * ((1 - pi) / pi) := by positivity
  have e1 : 1 - pi * (1 - q) = (1 - pi) * (1 + q * (pi / (1 - pi))) := by field_simp; ring
  have e2 : 1 - (1 - pi) * (1 - q) = pi * (1 + q * ((1 - pi) / pi)) := by field_simp; ring
  have ex : exp (g.gain pi q) = (1 + q * (pi / (1 - pi))) ^ g.n11 * (1 + q * ((1 - pi) / pi)) ^ g.n22
      * ((1 - q) ^ g.n12 * (1 - q) ^ g.n21) := by
    rw [Gaps.gain, exp_add, exp_add, ← rpow_add h1q, rpow_def_of_pos a1, rpow_def_of_pos a2, rpow_def_of_pos h1q]
    simp only [mul_comm (log _)]
  rw [ex, Gaps.chance, Gaps.chance, e1, e2, zero_rpow hg.1.ne', mul_rpow hp'.le a1.le, mul_rpow hp0.le a2.le,
    mul_rpow hp0.le h1q.le, mul_rpow hp'.le h1q.le]
  simp only [sub_zero, mul_one, sub_sub_cancel]
  ring

lemma gain_slope (g : Gaps) {pi : ℝ} : HasDerivAt (g.gain pi) (g.odds pi) 0 := by
  have h : ∀ x : ℝ, HasDerivAt (fun q : ℝ => log (1 + q * x)) x 0 := fun x => by
    have h1 : HasDerivAt (fun q : ℝ => 1 + q * x) x 0 := by simpa using ((hasDerivAt_id (0 : ℝ)).mul_const x).const_add 1
    exact (h1.log (by simp)).congr_deriv (by simp)
  have h2 : HasDerivAt (fun q : ℝ => log (1 - q)) (-1) 0 := by
    have h1 : HasDerivAt (fun q : ℝ => 1 - q) (-1) 0 := by simpa using (hasDerivAt_id (0 : ℝ)).const_sub 1
    exact (h1.log (by simp)).congr_deriv (by simp)
  exact ((((h _).const_mul g.n11).add ((h _).const_mul g.n22)).add (h2.const_mul (g.n12 + g.n21))).congr_deriv (by
    rw [Gaps.odds]; ring)

/-- **Theorem 10 (b)** of multistate.rst. If `c > 0` for the shortest gap, at the share `π̂` of the gaps that end in the second state, there
are best rates. -/
theorem two_way_best_of_shortest {g : γ → Gaps} (hg : ∀ j, (g j).Legal) (h0 : 0 < endShare g) (h1 : endShare g < 1)
    {j₀ : γ} (hj : ∀ j, j ≠ j₀ → (g j₀).t < (g j).t) (hc : 0 < (g j₀).odds (endShare g)) :
    ∃ lam mu, IsBest g lam mu := by
  classical
  rw [two_way_best_iff hg]
  set pi := endShare g
  have hp : pi ∈ Icc (0 : ℝ) 1 := ⟨h0.le, h1.le⟩
  -- each gain over the power of the shortest gap
  have hq : ∀ j, Tendsto (fun y : ℝ => y ^ (g j).t) (𝓝[>] 0) (𝓝[≠] 0) := fun j => by
    refine tendsto_nhdsWithin_iff.mpr ⟨?_, ?_⟩
    · have := (continuous_rpow_const (hg j).1.le).tendsto (0 : ℝ)
      rw [zero_rpow (hg j).1.ne'] at this
      exact this.mono_left nhdsWithin_le_nhds
    · filter_upwards [self_mem_nhdsWithin] with y hy using (rpow_pos_of_pos hy _).ne'
  have hs : ∀ j, Tendsto (fun y : ℝ => (g j).gain pi (y ^ (g j).t) / y ^ (g j).t) (𝓝[>] 0) (𝓝 ((g j).odds pi)) := fun j => by
    have h := (gain_slope (g j) (pi := pi)).tendsto_slope_zero
    have e : (g j).gain pi 0 = 0 := by simp [Gaps.gain]
    refine (h.comp (hq j)).congr fun y => ?_
    simp only [Function.comp, zero_add, e, sub_zero, smul_eq_mul]
    rw [inv_mul_eq_div]
  have hr : ∀ j, Tendsto (fun y : ℝ => y ^ (g j).t / y ^ (g j₀).t) (𝓝[>] 0) (𝓝 (if j = j₀ then 1 else 0)) := fun j => by
    split_ifs with h
    · subst h
      refine tendsto_const_nhds.congr' ?_
      filter_upwards [self_mem_nhdsWithin] with y hy using (div_self (rpow_pos_of_pos hy _).ne').symm
    · have ht : 0 < (g j).t - (g j₀).t := sub_pos.mpr (hj j h)
      have := (continuous_rpow_const ht.le).tendsto (0 : ℝ)
      rw [zero_rpow ht.ne'] at this
      refine (this.mono_left nhdsWithin_le_nhds).congr' ?_
      filter_upwards [self_mem_nhdsWithin] with y hy using rpow_sub hy _ _
  have hsum : Tendsto (fun y : ℝ => ∑ j, (g j).gain pi (y ^ (g j).t) / y ^ (g j).t * (y ^ (g j).t / y ^ (g j₀).t))
      (𝓝[>] 0) (𝓝 ((g j₀).odds pi)) := by
    have := tendsto_finsetSum Finset.univ fun j _ => (hs j).mul (hr j)
    simpa using this
  have hsmall : ∀ᶠ y : ℝ in 𝓝[>] 0, y < 1 := nhdsWithin_le_nhds (Iio_mem_nhds one_pos)
  obtain ⟨y, ⟨hy0, hy1⟩, hy⟩ := (((eventually_mem_nhdsWithin).and hsmall).and (hsum.eventually (lt_mem_nhds hc))).exists
  have hy0 : 0 < y := hy0
  have hq0 : 0 < y ^ (g j₀).t := rpow_pos_of_pos hy0 _
  have hgain : 0 < ∑ j, (g j).gain pi (y ^ (g j).t) := by
    have e : ∑ j, (g j).gain pi (y ^ (g j).t) / y ^ (g j).t * (y ^ (g j).t / y ^ (g j₀).t)
        = (∑ j, (g j).gain pi (y ^ (g j).t)) / y ^ (g j₀).t := by
      rw [Finset.sum_div]
      exact Finset.sum_congr rfl fun j _ => by
        have := (rpow_pos_of_pos hy0 (g j).t).ne'
        field_simp
    rw [e] at hy
    exact (div_pos_iff_of_pos_right hq0).mp hy
  obtain ⟨lam, mu, hl, hm, he⟩ := rates_of_likAt (g := g) ⟨hy0, hy1.le⟩ hp
  refine ⟨lam, mu, hl, hm, ?_⟩
  have e0 : expB g = likAt g 0 pi := (likAt_zero hg hp).symm
  have e1 : likAt g y pi = likAt g 0 pi * exp (∑ j, (g j).gain pi (y ^ (g j).t)) := by
    rw [likAt, likAt, exp_sum, ← Finset.prod_mul_distrib]
    exact Finset.prod_congr rfl fun j _ => chance_eq_gain (hg j) ⟨hy0, hy1⟩ ⟨h0, h1⟩
  rw [he, e0, e1]
  exact le_mul_of_one_le_right (likAt_nonneg hg (by simp) hp) (one_le_exp hgain.le)

/-- **Theorem 10 (b)** of multistate.rst, for gaps of one length: `c > 0` is the condition of Theorem 9, that the share of the units in the first
state found in the second and that of those in the second found in the first add to less than 1. -/
theorem two_way_odds_one_length {g : Gaps} (h1 : 0 < g.n11 + g.n12) (h2 : 0 < g.n21 + g.n22)
    (e1 : 0 < g.n11 + g.n21) (e2 : 0 < g.n12 + g.n22) :
    0 < g.odds (endShare fun _ : Unit => g) ↔ g.n12 / (g.n11 + g.n12) + g.n21 / (g.n21 + g.n22) < 1 := by
  have hs : endShare (fun _ : Unit => g) = (g.n12 + g.n22) / ((g.n12 + g.n22) + (g.n11 + g.n21)) := by
    simp [endShare, endSecond, endFirst]
  have h3 : 1 - (g.n12 + g.n22) / ((g.n12 + g.n22) + (g.n11 + g.n21))
      = (g.n11 + g.n21) / ((g.n12 + g.n22) + (g.n11 + g.n21)) := by field_simp; ring
  have h4 : (g.n11 + g.n21) * (g.n12 + g.n22) * g.odds (endShare fun _ : Unit => g)
      = ((g.n11 + g.n21) + (g.n12 + g.n22)) * (g.n11 * g.n22 - g.n12 * g.n21) := by
    rw [hs, Gaps.odds, h3]; field_simp; ring
  have h5 : 0 < g.odds (endShare fun _ : Unit => g) ↔ 0 < g.n11 * g.n22 - g.n12 * g.n21 := by
    rw [← mul_pos_iff_of_pos_left (mul_pos e1 e2), h4, mul_pos_iff_of_pos_left (add_pos e1 e2)]
  rw [h5, div_add_div _ _ h1.ne' h2.ne', div_lt_one (mul_pos h1 h2)]
  constructor <;> intro h <;> nlinarith

/-! ## Theorem 9 -/

/-- A power of a sum is at least the product of the powers (weighted means). -/
lemma mean_pow {x z a b n : ℝ} (hx : 0 ≤ x) (hz : 0 ≤ z) (ha : 0 ≤ a) (hb : 0 ≤ b) (hab : a + b = 1) (hn : 0 ≤ n) :
    (x ^ n) ^ a * (z ^ n) ^ b ≤ (a * x + b * z) ^ n := by
  have h := geom_mean_le_arith_mean2_weighted ha hb hx hz hab
  calc (x ^ n) ^ a * (z ^ n) ^ b = (x ^ a * z ^ b) ^ n := by
        rw [mul_rpow (rpow_nonneg hx _) (rpow_nonneg hz _), ← rpow_mul hx, ← rpow_mul hz, ← rpow_mul hx, ← rpow_mul hz,
          mul_comm n a, mul_comm n b]
    _ ≤ _ := rpow_le_rpow (by positivity) h hn

/-- **Theorem 9 (a)** of multistate.rst. With `s` held `ℓ` is concave in `π`: the likelihood between two shares is at least the weighted
geometric mean of those at the two. -/
theorem two_way_share_concave {g : γ → Gaps} (hg : ∀ j, (g j).Legal) {y : ℝ} (hy : y ∈ Icc (0 : ℝ) 1) {p q a b : ℝ}
    (hp : p ∈ Icc (0 : ℝ) 1) (hq : q ∈ Icc (0 : ℝ) 1) (ha : 0 ≤ a) (hb : 0 ≤ b) (hab : a + b = 1) :
    likAt g y p ^ a * likAt g y q ^ b ≤ likAt g y (a * p + b * q) := by
  rw [likAt, likAt, likAt, ← finsetProd_rpow _ _ fun j _ => chance_nonneg (hg j) hy hp,
    ← finsetProd_rpow _ _ fun j _ => chance_nonneg (hg j) hy hq, ← Finset.prod_mul_distrib]
  refine Finset.prod_le_prod₀ (fun j _ => mul_nonneg (rpow_nonneg (chance_nonneg (hg j) hy hp) _)
    (rpow_nonneg (chance_nonneg (hg j) hy hq) _)) fun j _ => ?_
  obtain ⟨ht, h1, h2, h3, h4⟩ := hg j
  have hF := pow_mem hy ht
  set F := 1 - y ^ (g j).t with hFdef
  have f0 : 0 ≤ F := by linarith [hF.2]
  have f1 : F ≤ 1 := by linarith [hF.1]
  have nn : ∀ r ∈ Icc (0 : ℝ) 1, 0 ≤ 1 - r * F ∧ 0 ≤ r * F ∧ 0 ≤ (1 - r) * F ∧ 0 ≤ 1 - (1 - r) * F := fun r hr =>
    ⟨by nlinarith [hr.1, hr.2, mul_nonneg hr.1 f0], mul_nonneg hr.1 f0, mul_nonneg (by linarith [hr.2]) f0,
      by nlinarith [hr.1, hr.2, mul_nonneg hr.1 f0]⟩
  obtain ⟨p1, p2, p3, p4⟩ := nn p hp
  obtain ⟨q1, q2, q3, q4⟩ := nn q hq
  have m1 := mean_pow p1 q1 ha hb hab h1
  have m2 := mean_pow p2 q2 ha hb hab h2
  have m3 := mean_pow p3 q3 ha hb hab h3
  have m4 := mean_pow p4 q4 ha hb hab h4
  have e1 : a * (1 - p * F) + b * (1 - q * F) = 1 - (a * p + b * q) * F := by linear_combination hab
  have e2 : a * (p * F) + b * (q * F) = (a * p + b * q) * F := by ring
  have e3 : a * ((1 - p) * F) + b * ((1 - q) * F) = (1 - (a * p + b * q)) * F := by linear_combination F * hab
  have e4 : a * (1 - (1 - p) * F) + b * (1 - (1 - q) * F) = 1 - (1 - (a * p + b * q)) * F := by
    linear_combination (1 - F) * hab
  rw [e1] at m1; rw [e2] at m2; rw [e3] at m3; rw [e4] at m4
  have hcp : (g j).chance y p = (1 - p * F) ^ (g j).n11 * (p * F) ^ (g j).n12 * ((1 - p) * F) ^ (g j).n21
      * (1 - (1 - p) * F) ^ (g j).n22 := rfl
  have hcq : (g j).chance y q = (1 - q * F) ^ (g j).n11 * (q * F) ^ (g j).n12 * ((1 - q) * F) ^ (g j).n21
      * (1 - (1 - q) * F) ^ (g j).n22 := rfl
  have hcm : (g j).chance y (a * p + b * q) = (1 - (a * p + b * q) * F) ^ (g j).n11 * ((a * p + b * q) * F) ^ (g j).n12
      * ((1 - (a * p + b * q)) * F) ^ (g j).n21 * (1 - (1 - (a * p + b * q)) * F) ^ (g j).n22 := rfl
  have r : ∀ {x : ℝ}, 0 ≤ x → ∀ n : ℝ, 0 ≤ x ^ n := fun hx n => rpow_nonneg hx n
  rw [hcp, hcq, hcm, mul_rpow (mul_nonneg (mul_nonneg (r p1 _) (r p2 _)) (r p3 _)) (r p4 _),
    mul_rpow (mul_nonneg (r p1 _) (r p2 _)) (r p3 _), mul_rpow (r p1 _) (r p2 _),
    mul_rpow (mul_nonneg (mul_nonneg (r q1 _) (r q2 _)) (r q3 _)) (r q4 _),
    mul_rpow (mul_nonneg (r q1 _) (r q2 _)) (r q3 _), mul_rpow (r q1 _) (r q2 _)]
  have z : ∀ {x z : ℝ} (n : ℝ), 0 ≤ x → 0 ≤ z → 0 ≤ (x ^ n) ^ a * (z ^ n) ^ b := fun n hx hz =>
    mul_nonneg (r (r hx n) a) (r (r hz n) b)
  have M := mul_le_mul (mul_le_mul (mul_le_mul m1 m2 (z _ p2 q2) (le_trans (z _ p1 q1) m1)) m3 (z _ p3 q3)
    (mul_nonneg (le_trans (z _ p1 q1) m1) (le_trans (z _ p2 q2) m2))) m4 (z _ p4 q4)
    (mul_nonneg (mul_nonneg (le_trans (z _ p1 q1) m1) (le_trans (z _ p2 q2) m2)) (le_trans (z _ p3 q3) m3))
  refine le_trans (le_of_eq ?_) M
  ring

/-- `(lam, mu)` is a *top*: near it no rates are more likely. A peak is a top. -/
def IsTop (g : γ → Gaps) (lam mu : ℝ) : Prop :=
  0 ≤ lam ∧ 0 ≤ mu ∧ ∀ᶠ r : ℝ × ℝ in 𝓝 (lam, mu), 0 ≤ r.1 → 0 ≤ r.2 → lik g r.1 r.2 ≤ lik g lam mu

/-- The share `p` is a top with `s` held. -/
def IsShareTop (g : γ → Gaps) (y p : ℝ) : Prop :=
  p ∈ Icc (0 : ℝ) 1 ∧ 0 < likAt g y p ∧ ∀ᶠ r in 𝓝 p, r ∈ Icc (0 : ℝ) 1 → likAt g y r ≤ likAt g y p

/-- **Theorem 9 (a)** of multistate.rst, what follows: two tops with the same `s` are joined, by shares that are all as likely. -/
theorem two_way_tops_joined {g : γ → Gaps} (hg : ∀ j, (g j).Legal) {y : ℝ} (hy : y ∈ Icc (0 : ℝ) 1) {p q : ℝ}
    (hp : IsShareTop g y p) (hq : IsShareTop g y q) {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (hab : a + b = 1) :
    likAt g y (a * p + b * q) = likAt g y p := by
  -- a top is not below any other share
  have key : ∀ p, IsShareTop g y p → ∀ q ∈ Icc (0 : ℝ) 1, likAt g y q ≤ likAt g y p := by
    rintro p ⟨hp, hpos, htop⟩ q hq
    by_contra hlt
    push Not at hlt
    have hc : Tendsto (fun e : ℝ => (1 - e) * p + e * q) (𝓝[>] 0) (𝓝 p) := by
      have : Continuous fun e : ℝ => (1 - e) * p + e * q := by fun_prop
      simpa using (this.tendsto 0).mono_left nhdsWithin_le_nhds
    have hsmall : ∀ᶠ e : ℝ in 𝓝[>] 0, e < 1 := nhdsWithin_le_nhds (Iio_mem_nhds one_pos)
    obtain ⟨e, ⟨he0, he1⟩, he⟩ := (((eventually_mem_nhdsWithin).and hsmall).and (hc.eventually htop)).exists
    have he0 : 0 < e := he0
    have h1 := two_way_share_concave hg hy hp hq (by linarith : 0 ≤ 1 - e) he0.le (by ring)
    have hmem : (1 - e) * p + e * q ∈ Icc (0 : ℝ) 1 :=
      (convex_Icc (0 : ℝ) 1) hp hq (by linarith : 0 ≤ 1 - e) he0.le (by ring)
    have h2 : likAt g y p < likAt g y p ^ (1 - e) * likAt g y q ^ e := by
      calc likAt g y p = likAt g y p ^ (1 - e) * likAt g y p ^ e := by rw [← rpow_add hpos]; simp
        _ < _ := mul_lt_mul_of_pos_left (rpow_lt_rpow hpos.le hlt he0) (rpow_pos_of_pos hpos _)
    linarith [he hmem]
  have hpq : likAt g y q = likAt g y p := le_antisymm (key p hp q hq.1) (key q hq p hp.1)
  have hmem : a * p + b * q ∈ Icc (0 : ℝ) 1 := (convex_Icc (0 : ℝ) 1) hp.1 hq.1 ha hb hab
  refine le_antisymm (key p hp _ hmem) ?_
  have h1 := two_way_share_concave hg hy hp.1 hq.1 ha hb hab
  rwa [hpq, ← rpow_add hp.2.1, hab, rpow_one] at h1

end Surpyval.MultistateTwoWay

#print axioms Surpyval.MultistateTwoWay.multistate_shares_product
#print axioms Surpyval.MultistateTwoWay.two_way_best_iff
#print axioms Surpyval.MultistateTwoWay.two_way_none_same_end
#print axioms Surpyval.MultistateTwoWay.two_way_best_of_shortest
#print axioms Surpyval.MultistateTwoWay.two_way_odds_one_length
#print axioms Surpyval.MultistateTwoWay.two_way_share_concave
#print axioms Surpyval.MultistateTwoWay.two_way_tops_joined
