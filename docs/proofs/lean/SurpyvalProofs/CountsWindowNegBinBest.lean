import SurpyvalProofs.CountsWindowNegBin

/-!
# When there is a best NegativeBinomial in windows: the edge laws

Theorem 17 of `docs/proofs/counts.rst`. The edge laws are given by the chance that each row has under them in its window, as none of (b), (c) and (d) is one law of a count: what a unit does depends on when it entered.
-/

open Real Set Filter Topology

namespace Surpyval.CountsWindowNegBinBest

open CountsDefinitions CountsLaws CountsMembers CountsEdges CountsNegBinExists CountsWindows CountsWindowNegBin CountsOneNumber CountsPoisson

/-- The *log-series* law on `1, 2, …`. -/
noncomputable def logSeries (q : ℝ) (y : ℕ) : ℝ := if y = 0 then 0 else q ^ y / (y * -log (1 - q))

/-- (b): the log-series law in a window with `e ≥ 1`, and all of the mass at 0 in one with `e = 0`. -/
noncomputable def seriesShare (q : ℝ) (r : Row) : ℝ := if r.e = 0 then r.share (neverOr 0) else r.share (logSeries q)

/-- The chance of a row under masses `m` whose sum has no end: in a window with an end a share of them; in one without a row that does not end is certain, and one that ends has no chance. -/
noncomputable def heavyShare (m : ℕ → ℝ) (r : Row) : ℝ :=
  if r.d = ⊤ then (if r.b = ⊤ then 1 else 0) else (∑ y ∈ Finset.Icc r.s r.b.toNat, m y) / ∑ y ∈ Finset.Icc r.e r.d.toNat, m y

/-- (c): the laws with `q = 1`. Their masses are `∏ (a + j) / (j + 1)`, `j < y`. -/
noncomputable def ripeShare (a : ℝ) (r : Row) : ℝ := heavyShare (fun y => ∏ j ∈ Finset.range y, ((a + j) / (j + 1))) r

/-- (d): seen from the start in a window without an end a unit fails at its first trial, or with the chance `w` never; in one that ends it fails at the first; one that entered at `e ≥ 1` has masses in proportion to `1 / y` in a window that ends, and never fails in one that does not. -/
noncomputable def cornerShare (w : ℝ) (r : Row) : ℝ :=
  if r.e = 0 then (if r.d = ⊤ then r.share (neverOr w) else r.share (neverOr 0)) else heavyShare (fun y => 1 / (y : ℝ)) r

/-! ## What the limits are -/

/-- A law whose masses are, from the entry on, those of `a` and `q`. -/
lemma share_of_ratio {f : ℕ → ℝ} {a q : ℝ} (h : HasSum f 1) {r : Row} (hr : r.Legal) (he : f r.e ≠ 0) (hw : ∀ y, r.e ≤ y → f y = f r.e * wm a q r.e y) : r.share f = winShare a q r := by
  have ch : ∀ s, r.e ≤ s → ∀ b : ℕ∞, chance f s b = f r.e * mass a q r.e s b := fun s hs b => by
    induction b using ENat.recTopCoe with
    | top =>
      rw [chance_top_eq_tsum h, mass_top, ← tsum_mul_left]
      refine tsum_congr fun y => ?_
      rw [add_comm y s]; exact hw _ (by omega)
    | coe b => rw [chance_coe, mass_coe, Finset.mul_sum]; exact Finset.sum_congr rfl fun y hy => hw y (hs.trans (Finset.mem_Icc.mp hy).1)
  unfold Row.share winShare
  rw [ch _ hr.start, ch _ le_rfl, mul_div_mul_left _ _ he]

lemma poisson_ratio (m : ℝ) {e y : ℕ} (h : e ≤ y) : poisson m y = poisson m e * wm m 0 e y := by
  have e1 : ∀ n : ℕ, poisson m n = exp (-m) * ∏ j ∈ Finset.range n, ((m + 0 * j) / (j + 1)) := fun n => by rw [prod_poisson]; unfold poisson; ring
  rw [e1, e1, wm, mul_assoc, Finset.prod_range_mul_prod_Ico _ h]

lemma poisson_law {m : ℝ} (hm : 0 < m) : Law (poisson m) := by have := CountsLaws.Climber.law poisson_climber (log m); rwa [exp_log hm] at this

lemma poisson_share {m : ℝ} (hm : 0 < m) {r : Row} (hr : r.Legal) : r.share (poisson m) = winShare m 0 r :=
  share_of_ratio (poisson_law hm).one hr ((poisson_law hm).pos _).ne' fun _ h => poisson_ratio m h

lemma wm_series (q : ℝ) {e y : ℕ} (he : 1 ≤ e) (h : e ≤ y) : wm 0 q e y = q ^ (y - e) * e / y := by
  have he0 : (e : ℝ) ≠ 0 := by positivity
  induction y, h using Nat.le_induction with
  | base => rw [wm_self]; simp [he0]
  | succ y hy ih =>
    have hy0 : (y : ℝ) ≠ 0 := by have : 0 < y := by omega
                                 positivity
    have e1 : wm 0 q e (y + 1) = wm 0 q e y * ((0 + q * y) / (y + 1)) := by unfold wm; rw [Finset.prod_Ico_succ_top hy]
    rw [e1, ih, show y + 1 - e = (y - e) + 1 by omega, pow_succ]; push_cast; field_simp; ring

lemma logSeries_sum {q : ℝ} (h0 : 0 < q) (h1 : q < 1) : HasSum (logSeries q) 1 := by
  have hl : 0 < -log (1 - q) := neg_pos.mpr (log_neg (by linarith) (by linarith))
  have h := (Real.hasSum_pow_div_log_of_abs_lt_one (abs_lt.mpr ⟨by linarith, h1⟩)).div_const (-log (1 - q))
  rw [div_self hl.ne'] at h
  rw [← hasSum_nat_add_iff' 1]
  simp only [Finset.sum_range_one, logSeries, ite_true, sub_zero]
  refine h.congr_fun ?_ |> fun x => x
  intro n; simp only [Nat.succ_ne_zero, ite_false, div_div]; push_cast; rfl

lemma winShare_start (q : ℝ) {r : Row} (he : r.e = 0) : winShare 0 q r = r.share (neverOr 0) := by
  have w0 : ∀ y, wm 0 q 0 y = if y = 0 then 1 else 0 := fun y => by
    split_ifs with h
    · subst h; exact wm_self _ _ _
    · exact Finset.prod_eq_zero (Finset.mem_Ico.mpr ⟨le_rfl, Nat.pos_of_ne_zero h⟩) (by simp)
  have ms : ∀ s (b : ℕ∞), mass 0 q 0 s b = if s = 0 then 1 else 0 := fun s b => by
    induction b using ENat.recTopCoe with
    | top =>
      rw [mass_top]; simp only [w0]
      split_ifs with h
      · subst h; simp only [zero_add]; exact tsum_ite_eq 0 _
      · simp [h]
    | coe b =>
      rw [mass_coe]; simp only [w0]
      rw [Finset.sum_ite_eq']; simp only [Finset.mem_Icc, Nat.zero_le, and_true, Nat.le_zero]
  unfold winShare Row.share
  rw [he, ms, ms, chance_neverOr, chance_neverOr]
  simp only [ite_true, sub_zero, ite_self]

lemma series_eq {q : ℝ} (h0 : 0 < q) (h1 : q < 1) {r : Row} (hr : r.Legal) : seriesShare q r = winShare 0 q r := by
  unfold seriesShare
  split_ifs with he
  · exact (winShare_start q he).symm
  · have he1 : 1 ≤ r.e := Nat.one_le_iff_ne_zero.mpr he
    have hl : 0 < -log (1 - q) := neg_pos.mpr (log_neg (by linarith) (by linarith))
    have e0 : (0 : ℝ) < r.e := by exact_mod_cast he1
    refine share_of_ratio (logSeries_sum h0 h1) hr ?_ fun y hy => ?_
    · simp only [logSeries, he, ite_false]; positivity
    · have hy0 : y ≠ 0 := by omega
      have : (0 : ℝ) < y := by exact_mod_cast Nat.pos_of_ne_zero hy0
      rw [wm_series q he1 hy]
      simp only [logSeries, he, hy0, ite_false]
      rw [← Nat.add_sub_cancel' hy, pow_add, Nat.add_sub_cancel_left]; field_simp

section
variable {X : Type*} {l : Filter X} {A Q : X → ℝ} {a : ℝ}

lemma tail_split {a q : ℝ} (ha : 0 ≤ a) (hq : 0 ≤ q) (hq1 : q < 1) {e s : ℕ} (hes : e ≤ s) : mass a q e e ⊤ = (∑ y ∈ Finset.Ico e s, wm a q e y) + mass a q e s ⊤ := by
  have h := (tail_summable ha hq hq1 (le_refl e)).sum_add_tsum_nat_add (s - e)
  rw [mass_top, mass_top, ← h, Finset.sum_Ico_eq_sum_range]
  congr 1
  refine tsum_congr fun y => ?_
  congr 1; omega

/-- To `q = 1`, but where `a → 0` and the unit is seen from the start. -/
lemma winShare_ripe (hA : Tendsto A l (𝓝 a)) (hQ : Tendsto Q l (𝓝 1)) (hA0 : ∀ᶠ x in l, 0 ≤ A x) (hQ0 : ∀ᶠ x in l, 0 ≤ Q x ∧ Q x < 1) (ha : 0 ≤ a) {r : Row} (hr : r.Legal) (h : 1 ≤ r.e ∨ 0 < a) {m : ℕ → ℝ} (hm : ∀ y, r.e ≤ y → m y = m r.e * wm a 1 r.e y) (hm0 : m r.e ≠ 0) :
    Tendsto (fun x => winShare (A x) (Q x) r) l (𝓝 (heavyShare m r)) := by
  have far := tail_far hA hQ hA0 hQ0 ha h (le_refl r.e)
  obtain ⟨s, b, e, d, n⟩ := r
  have hes : e ≤ s := hr.start
  have hsb := hr.order
  have hbd := hr.stop
  simp only at h hm hm0 far hsb hbd ⊢
  unfold winShare heavyShare
  simp only
  induction d using ENat.recTopCoe with
  | top =>
    simp only [ite_true]
    induction b using ENat.recTopCoe with
    | top =>
      simp only [ite_true]
      have t : Tendsto (fun x => 1 - (∑ y ∈ Finset.Ico e s, wm (A x) (Q x) e y) / mass (A x) (Q x) e e ⊤) l (𝓝 1) := by
        have := ((tendsto_finsetSum (Finset.Ico e s) fun y _ => wm_tendsto hA hQ e y).div_atTop far).const_sub 1
        rwa [sub_zero] at this
      refine t.congr' ?_
      filter_upwards [hA0, hQ0] with x h1 h2
      have pos := zero_lt_one.trans_le (one_le_mass (e := e) h1 h2.1 h2.2 le_top)
      rw [eq_div_iff pos.ne', sub_mul, one_mul, div_mul_cancel₀ _ pos.ne', tail_split h1 h2.1 h2.2 hes]; ring
    | coe b =>
      rw [ite_eq_right (ENat.natCast_ne_top b)]
      exact (mass_tendsto_coe hA hQ e s b).div_atTop far
  | coe d =>
    rw [ite_eq_right (ENat.natCast_ne_top d)]
    induction b using ENat.recTopCoe with
    | top => exact absurd hbd (by simp)
    | coe b =>
      have hsb : s ≤ b := by exact_mod_cast hsb
      have hbd : b ≤ d := by exact_mod_cast hbd
      simp only [ENat.toNat_natCast]
      have e1 : ∀ s b, e ≤ s → ∑ y ∈ Finset.Icc s b, m y = m e * mass a 1 e s (b : ℕ∞) := fun s b hs => by
        rw [mass_coe, Finset.mul_sum]; exact Finset.sum_congr rfl fun y hy => hm y (hs.trans (Finset.mem_Icc.mp hy).1)
      rw [e1 s b hes, e1 e d le_rfl, mul_div_mul_left _ _ hm0]
      refine (mass_tendsto_coe hA hQ e s b).div (mass_tendsto_coe hA hQ e e d) (ne_of_gt (zero_lt_one.trans_le ?_))
      have := Finset.single_le_sum (f := wm a 1 e) (fun y _ => wm_nonneg ha zero_le_one _ _) (Finset.left_mem_Icc.mpr (by omega : e ≤ d))
      rwa [wm_self] at this

lemma ripe_masses {a : ℝ} {e y : ℕ} (h : e ≤ y) : ∏ j ∈ Finset.range y, ((a + j) / ((j : ℝ) + 1)) = (∏ j ∈ Finset.range e, ((a + j) / ((j : ℝ) + 1))) * wm a 1 e y := by
  unfold wm; simp only [one_mul]; rw [Finset.prod_range_mul_prod_Ico _ h]

lemma winShare_to_ripe (hA : Tendsto A l (𝓝 a)) (hQ : Tendsto Q l (𝓝 1)) (hA0 : ∀ᶠ x in l, 0 ≤ A x) (hQ0 : ∀ᶠ x in l, 0 ≤ Q x ∧ Q x < 1) (ha : 0 < a) {r : Row} (hr : r.Legal) :
    Tendsto (fun x => winShare (A x) (Q x) r) l (𝓝 (ripeShare a r)) :=
  winShare_ripe hA hQ hA0 hQ0 ha.le hr (Or.inr ha) (fun _ h => ripe_masses h) (Finset.prod_pos fun j _ => by positivity).ne'

/-- To `a = 0` and `q = 1`, along a way on which the chance to fail at the first trial has a limit. -/
lemma winShare_to_corner (hA : Tendsto A l (𝓝 0)) (hQ : Tendsto Q l (𝓝 1)) (hA0 : ∀ᶠ x in l, 0 ≤ A x) (hQ0 : ∀ᶠ x in l, 0 ≤ Q x ∧ Q x < 1) {w : ℝ} (hw : Tendsto (fun x => 1 / mass (A x) (Q x) 0 0 ⊤) l (𝓝 (1 - w))) {r : Row} (hr : r.Legal) :
    Tendsto (fun x => winShare (A x) (Q x) r) l (𝓝 (cornerShare w r)) := by
  unfold cornerShare
  split_ifs with he hd
  · -- from the start, without an end
    unfold winShare Row.share
    rw [he, hd, chance_neverOr, chance_neverOr]
    simp only [ite_true, div_one]
    have fin : ∀ F : Finset ℕ, Tendsto (fun x => ∑ y ∈ F, wm (A x) (Q x) 0 y) l (𝓝 (if 0 ∈ F then 1 else 0)) := fun F => by
      have t := tendsto_finsetSum F fun y _ => wm_tendsto hA hQ 0 y
      have e : ∑ y ∈ F, wm 0 1 0 y = if 0 ∈ F then 1 else 0 := by
        have w0 : ∀ y, wm 0 1 0 y = if y = 0 then 1 else 0 := fun y => by
          split_ifs with h
          · subst h; exact wm_self _ _ _
          · exact Finset.prod_eq_zero (Finset.mem_Ico.mpr ⟨le_rfl, Nat.pos_of_ne_zero h⟩) (by simp)
        simp only [w0, Finset.sum_ite_eq']
      rwa [e] at t
    have hsb := hr.order
    generalize r.b = b at hsb
    induction b using ENat.recTopCoe with
    | top =>
      simp only [ite_true]
      have t := ((fin (Finset.Ico 0 r.s)).mul hw).const_sub 1
      have e : 1 - (if 0 ∈ Finset.Ico 0 r.s then 1 else 0) * (1 - w) = if r.s = 0 then 1 else w := by
        rcases Nat.eq_zero_or_pos r.s with h | h
        · simp [h]
        · simp [h, h.ne']
      rw [e] at t
      refine t.congr' ?_
      filter_upwards [hA0, hQ0] with x h1 h2
      have pos := zero_lt_one.trans_le (one_le_mass (e := 0) (d := ⊤) h1 h2.1 h2.2 le_top)
      rw [eq_div_iff pos.ne', sub_mul, one_mul, mul_assoc, one_div, inv_mul_cancel₀ pos.ne', mul_one, tail_split h1 h2.1 h2.2 (Nat.zero_le r.s)]; ring
    | coe b =>
      have hsb : r.s ≤ b := by exact_mod_cast hsb
      simp only [ENat.natCast_ne_top, ite_false]
      have t := (fin (Finset.Icc r.s b)).mul hw
      have e : (if 0 ∈ Finset.Icc r.s b then 1 else 0) * (1 - w) = if r.s = 0 then 1 - w else 0 := by
        rcases Nat.eq_zero_or_pos r.s with h | h
        · simp [h]
        · simp [h.ne']
      rw [e] at t
      exact t.congr fun x => by rw [mass_coe]; ring
  · -- from the start, with an end
    rw [← winShare_start 1 he]
    unfold winShare
    obtain ⟨d, hde⟩ : ∃ d : ℕ, r.d = d := ⟨_, (ENat.natCast_toNat hd).symm⟩
    obtain ⟨b, hbe⟩ : ∃ b : ℕ, r.b = b := ⟨_, (ENat.natCast_toNat (ne_top_of_le_ne_top hd hr.stop)).symm⟩
    rw [hde, hbe, he]
    refine (mass_tendsto_coe hA hQ 0 r.s b).div (mass_tendsto_coe hA hQ 0 0 d) (ne_of_gt (zero_lt_one.trans_le ?_))
    have := Finset.single_le_sum (f := wm 0 1 0) (fun y _ => wm_nonneg le_rfl zero_le_one _ _) (Finset.left_mem_Icc.mpr (Nat.zero_le d))
    rwa [wm_self] at this
  · have he1 : 1 ≤ r.e := Nat.one_le_iff_ne_zero.mpr he
    have e0 : (r.e : ℝ) ≠ 0 := by positivity
    refine winShare_ripe hA hQ hA0 hQ0 le_rfl hr (Or.inl he1) (fun y hy => ?_) (one_div_ne_zero e0)
    have : (y : ℝ) ≠ 0 := by have : 0 < y := by omega
                             positivity
    rw [wm_series 1 he1 hy, one_pow]; field_simp

end

end Surpyval.CountsWindowNegBinBest
