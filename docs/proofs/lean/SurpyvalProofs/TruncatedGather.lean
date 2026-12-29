import SurpyvalProofs.TruncatedDefinitions

/-!
# A law that gathers at one time, seen through windows

For `docs/proofs/truncated.rst`, Theorems 3 and 4 and the half of Theorem 1 that says that `T` is reached.

`Law.Steep` is all that is asked of a law: below `0` its density is at least a fixed share of the chance to
have failed, and above `0` of the chance to live on. The four laws of the page have it (`Family.steep`), and
so has each of them with a known hazard ratio (`Law.Steep.ratio`) and its mirror image (`Law.Steep.flip`).

`range_tends`: with the time `c` at the place `z` of the law and `a → ∞`, a range that `c` explains tends to
the share `F z` of its window if it ends at `c` inside, to `1 - F z` if it starts there inside, and to the
whole of it otherwise.
-/

open Real Set Filter Topology

namespace Surpyval.TruncatedGather

open TruncatedDefinitions

/-- The density keeps up with the chance beyond it, on both sides of `0`. -/
structure _root_.Surpyval.TruncatedDefinitions.Law.Steep (L : Law) : Prop where
  left : ∃ k, 0 < k ∧ ∀ z ≤ 0, k * L.F z ≤ L.f z
  right : ∃ k, 0 < k ∧ ∀ z, 0 ≤ z → k * (1 - L.F z) ≤ L.f z

variable {L : Law}

lemma _root_.Surpyval.TruncatedDefinitions.Law.Steep.flip (h : L.Steep) : L.flip.Steep where
  left := by
    obtain ⟨k, hk, h⟩ := h.right
    exact ⟨k, hk, fun z hz => h (-z) (by linarith)⟩
  right := by
    obtain ⟨k, hk, h⟩ := h.left
    refine ⟨k, hk, fun z hz => ?_⟩
    have := h (-z) (by linarith)
    simpa [Law.flip] using this

/-- `1 - (1 - x) ^ rho` is at most `C x`, for `x` up to some number below `1`. -/
lemma one_sub_rpow_le {rho m : ℝ} (hr : 0 < rho) (hm : m < 1) :
    ∃ C, 0 < C ∧ ∀ x, 0 < x → x ≤ m → 1 - (1 - x) ^ rho ≤ C * x := by
  refine ⟨rho / (1 - m), by have : 0 < 1 - m := by linarith
                            positivity, fun x hx hxm => ?_⟩
  have h1 : 0 < 1 - x := by linarith
  have h2 : 0 < 1 - m := by linarith
  have h3 : 1 - (1 - x)⁻¹ ≤ log (1 - x) := one_sub_inv_le_log_of_pos h1
  have h4 : rho * log (1 - x) + 1 ≤ (1 - x) ^ rho := by
    rw [rpow_def_of_pos h1, mul_comm]; exact add_one_le_exp _
  have h5 : (1 - x)⁻¹ - 1 = x / (1 - x) := by field_simp; ring
  have h6 : x / (1 - x) ≤ x / (1 - m) := by gcongr
  have h7 : rho * -log (1 - x) ≤ rho * (x / (1 - m)) := by
    apply mul_le_mul_of_nonneg_left _ hr.le; linarith
  calc 1 - (1 - x) ^ rho ≤ rho * -log (1 - x) := by linarith
    _ ≤ rho * (x / (1 - m)) := h7
    _ = rho / (1 - m) * x := by ring

lemma _root_.Surpyval.TruncatedDefinitions.Law.Steep.ratio (h : L.Steep) {rho : ℝ} (hr : 0 < rho) : (L.ratio rho hr).Steep where
  left := by
    obtain ⟨k, hk, h⟩ := h.left
    obtain ⟨C, hC, hc⟩ := one_sub_rpow_le hr (L.F_lt_one 0)
    have h0 : 0 < 1 - L.F 0 := sub_pos.mpr (L.F_lt_one 0)
    -- the least that the power is before `0`
    obtain ⟨c, hcp, hcl⟩ : ∃ c, 0 < c ∧ ∀ z ≤ 0, c ≤ (1 - L.F z) ^ (rho - 1) := by
      refine ⟨min 1 ((1 - L.F 0) ^ (rho - 1)), lt_min one_pos (rpow_pos_of_pos h0 _), fun z hz => ?_⟩
      have h1 : 1 - L.F 0 ≤ 1 - L.F z := by have := L.mono.monotone hz; linarith
      have h2 : 1 - L.F z ≤ 1 := by have := L.F_pos z; linarith
      rcases le_total 0 (rho - 1) with h3 | h3
      · exact (min_le_right _ _).trans (rpow_le_rpow h0.le h1 h3)
      · exact (min_le_left _ _).trans (one_le_rpow_of_pos_of_le_one_of_nonpos (h0.trans_le h1) h2 h3)
    refine ⟨rho * k * c / C, by positivity, fun z hz => ?_⟩
    have h1 := hc (L.F z) (L.F_pos z) (L.mono.monotone hz)
    have h2 := hcl z hz
    have h3 := h z hz
    have h4 := L.F_pos z
    calc rho * k * c / C * (1 - (1 - L.F z) ^ rho) ≤ rho * k * c / C * (C * L.F z) := by gcongr
      _ = rho * (k * L.F z) * c := by field_simp
      _ ≤ rho * L.f z * (1 - L.F z) ^ (rho - 1) := by
        have := (L.pos z).le
        gcongr
  right := by
    obtain ⟨k, hk, h⟩ := h.right
    refine ⟨rho * k, by positivity, fun z hz => ?_⟩
    have h0 : 0 < 1 - L.F z := sub_pos.mpr (L.F_lt_one z)
    have h1 := h z hz
    change rho * k * (1 - (1 - (1 - L.F z) ^ rho)) ≤ rho * L.f z * (1 - L.F z) ^ (rho - 1)
    have e : (1 - L.F z) ^ rho = (1 - L.F z) * (1 - L.F z) ^ (rho - 1) := by
      rw [rpow_sub_one h0.ne']; field_simp
    rw [sub_sub_cancel, e]
    have h2 : 0 < (1 - L.F z) ^ (rho - 1) := rpow_pos_of_pos h0 _
    calc rho * k * ((1 - L.F z) * (1 - L.F z) ^ (rho - 1)) = rho * (k * (1 - L.F z)) * (1 - L.F z) ^ (rho - 1) := by ring
      _ ≤ _ := by gcongr

/-! ## The four laws -/

lemma normal_steep : normal.Steep := by
  have h : ∀ z, 0 ≤ z → hazN 0 * tailN z ≤ bell z := fun z hz => by
    have h1 := hazN_mono.monotone hz
    have h2 := tailN_pos z
    calc hazN 0 * tailN z ≤ hazN z * tailN z := by gcongr
      _ = bell z := by unfold hazN; field_simp
  have hA := allArea_pos
  refine ⟨⟨hazN 0, hazN_pos 0, fun z hz => ?_⟩, ⟨hazN 0, hazN_pos 0, fun z hz => ?_⟩⟩
  · have := h (-z) (by linarith)
    rw [← area_eq_tail, bell_neg] at this
    change hazN 0 * (area z / allArea) ≤ bell z / allArea
    rw [← mul_div_assoc]; gcongr
  · have := h z hz
    change hazN 0 * (1 - area z / allArea) ≤ bell z / allArea
    have e : 1 - area z / allArea = tailN z / allArea := by unfold tailN; field_simp
    rw [e, ← mul_div_assoc]; gcongr

lemma logistic_steep : logistic.Steep := by
  refine ⟨⟨1 / 2, by norm_num, fun z hz => ?_⟩, ⟨1 / 2, by norm_num, fun z hz => ?_⟩⟩
  · change 1 / 2 * (1 / (1 + exp (-z))) ≤ exp (-z) / (1 + exp (-z)) ^ 2
    have h : 1 ≤ exp (-z) := one_le_exp (by linarith)
    rw [div_mul_div_comm, div_le_div_iff₀ (by positivity) (by positivity)]
    nlinarith [exp_pos (-z)]
  · change 1 / 2 * (1 - 1 / (1 + exp (-z))) ≤ exp (-z) / (1 + exp (-z)) ^ 2
    have h : exp (-z) ≤ 1 := exp_le_one_iff.mpr (by linarith)
    have h0 := exp_pos (-z)
    have e : 1 - 1 / (1 + exp (-z)) = exp (-z) / (1 + exp (-z)) := by field_simp; ring
    rw [e, div_mul_div_comm, div_le_div_iff₀ (by positivity) (by positivity)]
    nlinarith [mul_pos h0 h0]

lemma smallest_steep : smallest.Steep := by
  refine ⟨⟨exp (-1), exp_pos _, fun z hz => ?_⟩, ⟨1, one_pos, fun z hz => ?_⟩⟩
  · change exp (-1) * (1 - exp (-exp z)) ≤ exp z * exp (-exp z)
    have h1 : exp z ≤ 1 := exp_le_one_iff.mpr hz
    have h2 : 1 - exp (-exp z) ≤ exp z := by have := add_one_le_exp (-exp z); linarith
    have h3 : exp (-1) ≤ exp (-exp z) := exp_le_exp.mpr (by linarith)
    have h4 := exp_pos z; have h5 := exp_pos (-1 : ℝ)
    calc exp (-1) * (1 - exp (-exp z)) ≤ exp (-1) * exp z := by gcongr
      _ ≤ exp (-exp z) * exp z := by gcongr
      _ = _ := mul_comm _ _
  · change 1 * (1 - (1 - exp (-exp z))) ≤ exp z * exp (-exp z)
    have h1 : 1 ≤ exp z := one_le_exp hz
    have := exp_pos (-exp z)
    nlinarith

lemma largest_steep : largest.Steep := by
  have h := smallest_steep.flip
  obtain ⟨⟨k, hk, h1⟩, ⟨k', hk', h2⟩⟩ := h
  refine ⟨⟨k, hk, fun z hz => ?_⟩, ⟨k', hk', fun z hz => ?_⟩⟩
  · simpa [Law.flip, smallest, largest] using h1 z hz
  · simpa [Law.flip, smallest, largest] using h2 z hz

/-- Each law of the page is steep. -/
lemma _root_.Surpyval.TruncatedDefinitions.Family.steep : ∀ F : Family, F.law.Steep
  | .normal => normal_steep
  | .logistic => logistic_steep
  | .smallest => smallest_steep
  | .largest => largest_steep

/-! ## Chances far from the place of the law -/

/-- `F` far below against `F` less far below. -/
lemma left_ratio (h : L.Steep) (z : ℝ) {x y : ℝ} (hx : 0 ≤ x) (hxy : x < y) :
    Tendsto (fun a : ℝ => L.F (z - a * y) / L.F (z - a * x)) atTop (𝓝 0) := by
  have far : Tendsto (fun a : ℝ => z - a * y) atTop atBot := by
    have : Tendsto (fun a : ℝ => a * y) atTop atTop := tendsto_id.atTop_mul_const (hx.trans_lt hxy)
    simpa [sub_eq_add_neg] using tendsto_atBot_add_const_left atTop z (tendsto_neg_atTop_atBot.comp this)
  rcases hx.eq_or_lt with rfl | hx
  · simpa using (L.low.comp far).div_const (L.F z)
  · obtain ⟨k, hk, h⟩ := h.left
    -- `F u exp (-k u)` rises up to `0`
    have mono : MonotoneOn (fun u => L.F u * exp (-(k * u))) (Iic 0) := by
      have d : ∀ u, HasDerivAt (fun u => L.F u * exp (-(k * u))) ((L.f u - k * L.F u) * exp (-(k * u))) u := fun u => by
        have h1 : HasDerivAt (fun u : ℝ => -(k * u)) (-k) u := by
          have := ((hasDerivAt_id u).const_mul k).neg
          rw [mul_one] at this; exact this
        refine ((L.deriv u).mul h1.exp).congr_deriv ?_
        ring
      refine monotoneOn_of_deriv_nonneg (convex_Iic 0) (fun u _ => (d u).continuousAt.continuousWithinAt)
        (fun u _ => (d u).differentiableAt.differentiableWithinAt) fun u hu => ?_
      rw [(d u).deriv]
      rw [interior_Iic] at hu
      exact mul_nonneg (sub_nonneg.mpr (h u hu.le)) (exp_pos _).le
    have fall : Tendsto (fun a : ℝ => exp (-(k * (y - x) * a))) atTop (𝓝 0) :=
      tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.const_mul_atTop (mul_pos hk (sub_pos.mpr hxy)))
    refine squeeze_zero' (Eventually.of_forall fun a => (div_pos (L.F_pos _) (L.F_pos _)).le) ?_ fall
    filter_upwards [eventually_ge_atTop (z / x), eventually_ge_atTop 0] with a ha ha0
    have h1 : z - a * x ≤ 0 := by have := (div_le_iff₀ hx).mp ha; linarith
    have h2 : z - a * y ≤ z - a * x := by nlinarith
    have h3 := mono (mem_Iic.mpr (h2.trans h1)) (mem_Iic.mpr h1) h2
    simp only at h3
    rw [div_le_iff₀ (L.F_pos _)]
    have e1 : exp (-(k * (y - x) * a)) = exp (k * (z - a * y)) * exp (-(k * (z - a * x))) := by rw [← exp_add]; congr 1; ring
    calc L.F (z - a * y) = L.F (z - a * y) * exp (-(k * (z - a * y))) * exp (k * (z - a * y)) := by
          rw [mul_assoc, ← exp_add]; simp
      _ ≤ L.F (z - a * x) * exp (-(k * (z - a * x))) * exp (k * (z - a * y)) := by gcongr
      _ = _ := by rw [e1]; ring

/-- The chance to live on far above against that less far above. -/
lemma right_ratio (h : L.Steep) (z : ℝ) {x y : ℝ} (hx : 0 ≤ x) (hxy : x < y) :
    Tendsto (fun a : ℝ => (1 - L.F (z + a * y)) / (1 - L.F (z + a * x))) atTop (𝓝 0) := by
  refine (left_ratio h.flip (-z) hx hxy).congr fun a => ?_
  simp only [Law.flip]
  congr 3 <;> ring_nf

/-! ## The chance up to an end -/

/-- The member with the time `c` at the place `z`. -/
def shift (z c a : ℝ) : ℝ := z - a * c

lemma upTo_shift (z c a x : ℝ) : L.upTo a (shift z c a) (x : EReal) = L.F (z + a * (x - c)) := by
  rw [Law.upTo_coe, shift]; congr 1; ring

lemma upTo_before (z : ℝ) {c : ℝ} {e : EReal} (h : e < c) :
    Tendsto (fun a => L.upTo a (shift z c a) e) atTop (𝓝 0) := by
  induction e with
  | bot => simp
  | top => exact absurd h not_top_lt
  | coe x =>
    have hx : x - c < 0 := sub_neg.mpr (EReal.coe_lt_coe_iff.mp h)
    simp only [upTo_shift]
    exact L.low.comp (tendsto_atBot_add_const_left _ z (tendsto_id.atTop_mul_const_of_neg hx))

lemma upTo_after (z : ℝ) {c : ℝ} {e : EReal} (h : (c : EReal) < e) :
    Tendsto (fun a => L.upTo a (shift z c a) e) atTop (𝓝 1) := by
  induction e with
  | bot => exact absurd h not_lt_bot
  | top => simp
  | coe x =>
    have hx : 0 < x - c := sub_pos.mpr (EReal.coe_lt_coe_iff.mp h)
    simp only [upTo_shift]
    exact L.high.comp (tendsto_atTop_add_const_left _ z (tendsto_id.atTop_mul_const hx))

lemma upTo_at (z c a : ℝ) : L.upTo a (shift z c a) (c : EReal) = L.F z := by
  rw [upTo_shift]; congr 1; ring

/-- `(x - e) / (y - e) ≤ x / y`. -/
lemma sub_div_sub_le {x y e : ℝ} (he : 0 ≤ e) (hxy : x ≤ y) (hey : e < y) : (x - e) / (y - e) ≤ x / y := by
  rw [div_le_div_iff₀ (by linarith) (by linarith)]
  nlinarith

/-- What is before a range that starts before `c` is nothing beside its window. -/
lemma before_tends (hL : L.Steep) (z : ℝ) {c : ℝ} {l p r : EReal} (h1 : l < p) (h2 : p < c) (h3 : p < r) :
    Tendsto (fun a => L.chance a (shift z c a) l p / L.chance a (shift z c a) l r) atTop (𝓝 0) := by
  -- compare with the nearer of `r` and `c`
  obtain ⟨m, hm, hmc, hmr⟩ : ∃ m : ℝ, p < m ∧ m ≤ c ∧ (m : EReal) ≤ r := by
    rcases le_total (c : EReal) r with h | h
    · exact ⟨c, h2, le_rfl, h⟩
    · induction r with
      | bot => exact absurd h3 not_lt_bot
      | top => exact absurd h (by simp)
      | coe r => exact ⟨r, h3, EReal.coe_le_coe_iff.mp h, le_rfl⟩
  induction p with
  | bot => exact absurd h1 not_lt_bot
  | top => exact absurd h2 not_top_lt
  | coe p =>
    have hpm : p < m := EReal.coe_lt_coe_iff.mp hm
    have key := left_ratio hL z (x := c - m) (y := c - p) (by linarith) (by linarith)
    refine squeeze_zero' ?_ ?_ key
    · filter_upwards [eventually_gt_atTop 0] with a ha
      exact div_nonneg (L.chance_pos ha _ h1).le (L.chance_pos ha _ (h1.trans h3)).le
    · filter_upwards [eventually_gt_atTop 0] with a ha
      have m1 := L.upTo_strictMono ha (shift z c a)
      have e1 : L.F (z - a * (c - p)) = L.upTo a (shift z c a) (p : EReal) := by rw [upTo_shift]; congr 1; ring
      have e2 : L.F (z - a * (c - m)) = L.upTo a (shift z c a) (m : EReal) := by rw [upTo_shift]; congr 1; ring
      rw [e1, e2]
      have h5 := m1.monotone hmr
      have h6 : 0 < L.upTo a (shift z c a) (m : EReal) := L.F_pos _
      calc L.chance a (shift z c a) l p / L.chance a (shift z c a) l r
          ≤ L.upTo a (shift z c a) p / L.upTo a (shift z c a) r :=
            sub_div_sub_le (L.upTo_nonneg _ _ _) (m1 h3).le (m1 (h1.trans h3))
        _ ≤ _ := by
          have := L.upTo_nonneg a (shift z c a) p
          gcongr

/-- What is after a range that ends after `c` is nothing beside its window. -/
lemma after_tends (hL : L.Steep) (z : ℝ) {c : ℝ} {l q r : EReal} (h1 : l < q) (h2 : (c : EReal) < q) (h3 : q < r) :
    Tendsto (fun a => L.chance a (shift z c a) q r / L.chance a (shift z c a) l r) atTop (𝓝 0) := by
  obtain ⟨m, hm, hmc, hml⟩ : ∃ m : ℝ, (m : EReal) < q ∧ c ≤ m ∧ l ≤ m := by
    rcases le_total l (c : EReal) with h | h
    · exact ⟨c, h2, le_rfl, h⟩
    · induction l with
      | bot => exact absurd h (by simp)
      | top => exact absurd h1 not_top_lt
      | coe l => exact ⟨l, h1, EReal.coe_le_coe_iff.mp h, le_rfl⟩
  induction q with
  | bot => exact absurd h1 not_lt_bot
  | top => exact absurd h3 not_top_lt
  | coe q =>
    have hmq : m < q := EReal.coe_lt_coe_iff.mp hm
    have key := right_ratio hL z (x := m - c) (y := q - c) (by linarith) (by linarith)
    refine squeeze_zero' ?_ ?_ key
    · filter_upwards [eventually_gt_atTop 0] with a ha
      exact div_nonneg (L.chance_pos ha _ h3).le (L.chance_pos ha _ (h1.trans h3)).le
    · filter_upwards [eventually_gt_atTop 0] with a ha
      have m1 := L.upTo_strictMono ha (shift z c a)
      rw [← upTo_shift z c a q, ← upTo_shift z c a m]
      have h5 := m1.monotone hml
      have h6 : L.upTo a (shift z c a) (m : EReal) < 1 := L.F_lt_one _
      have h7 := L.upTo_le_one a (shift z c a) r
      have h8 := L.upTo_le_one a (shift z c a) q
      have h9 := m1 h1
      have h10 := m1 h3
      have e : ∀ x y : EReal, L.chance a (shift z c a) x y = (1 - L.upTo a (shift z c a) x) - (1 - L.upTo a (shift z c a) y) := fun x y => by
        unfold Law.chance; ring
      rw [e, e]
      calc _ ≤ (1 - L.upTo a (shift z c a) q) / (1 - L.upTo a (shift z c a) l) :=
            sub_div_sub_le (by linarith) (by linarith) (by linarith)
        _ ≤ _ := by gcongr

/-! ## A range -/

open Classical in
/-- The share of its window that a range tends to, with `c` at the place `z`. -/
noncomputable def shareAt (L : Law) (z c : ℝ) (p q l r : EReal) : ℝ :=
  if q = c ∧ q < r then L.F z else if p = c ∧ l < p then 1 - L.F z else 1

lemma shareAt_pos (z c : ℝ) (p q l r : EReal) : 0 < shareAt L z c p q l r := by
  unfold shareAt; split_ifs
  · exact L.F_pos z
  · exact sub_pos.mpr (L.F_lt_one z)
  · exact one_pos

/-- **Gathering at a time that explains the range.** -/
lemma range_tends (hL : L.Steep) (z : ℝ) {c : ℝ} {p q l r : EReal} (h1 : l ≤ p) (h2 : p < q) (h3 : q ≤ r)
    (hs : l < p → p ≤ c) (he : q < r → (c : EReal) ≤ q) :
    Tendsto (fun a => L.chance a (shift z c a) p q / L.chance a (shift z c a) l r) atTop (𝓝 (shareAt L z c p q l r)) := by
  unfold shareAt
  split_ifs with a1 a2
  · -- it ends at `c`, inside
    obtain ⟨rfl, hr⟩ := a1
    have w : Tendsto (fun a => L.chance a (shift z c a) l r) atTop (𝓝 (1 - 0)) := (upTo_after z hr).sub (upTo_before z (h1.trans_lt h2))
    have v : Tendsto (fun a => L.chance a (shift z c a) p c) atTop (𝓝 (L.F z - 0)) := by
      refine Tendsto.sub ?_ (upTo_before z h2)
      simp only [upTo_at]; exact tendsto_const_nhds
    simpa [Pi.div_def] using v.div w (by norm_num)
  · -- it starts at `c`, inside
    obtain ⟨rfl, hl⟩ := a2
    have w : Tendsto (fun a => L.chance a (shift z c a) l r) atTop (𝓝 (1 - 0)) := (upTo_after z (h2.trans_le h3)).sub (upTo_before z hl)
    have v : Tendsto (fun a => L.chance a (shift z c a) c q) atTop (𝓝 (1 - L.F z)) := by
      refine (upTo_after z h2).sub ?_
      simp only [upTo_at]; exact tendsto_const_nhds
    simpa [Pi.div_def] using v.div w (by norm_num)
  · -- what is outside is nothing
    have hb : Tendsto (fun a => L.chance a (shift z c a) l p / L.chance a (shift z c a) l r) atTop (𝓝 0) := by
      rcases h1.eq_or_lt with rfl | hl
      · simp [Law.chance]
      · exact before_tends hL z hl (lt_of_le_of_ne (hs hl) fun e => a2 ⟨e, hl⟩) (h2.trans_le h3)
    have ha : Tendsto (fun a => L.chance a (shift z c a) q r / L.chance a (shift z c a) l r) atTop (𝓝 0) := by
      rcases h3.eq_or_lt with rfl | hr
      · simp [Law.chance]
      · exact after_tends hL z (h1.trans_lt h2) (lt_of_le_of_ne (he hr) fun e => a1 ⟨e.symm, hr⟩) hr
    have := (tendsto_const_nhds (x := (1 : ℝ)) (f := atTop)).sub (hb.add ha)
    simp only [add_zero, sub_zero] at this
    refine this.congr' ?_
    filter_upwards [eventually_gt_atTop 0] with a ha
    have hw := (L.chance_pos ha (shift z c a) ((h1.trans_lt h2).trans_le h3)).ne'
    field_simp
    unfold Law.chance; ring

/-- What the row adds then. -/
lemma add_range_tends (hL : L.Steep) (z : ℝ) {c : ℝ} {p q l r : EReal} (n : ℝ) (h1 : l ≤ p) (h2 : p < q) (h3 : q ≤ r)
    (hs : l < p → p ≤ c) (he : q < r → (c : EReal) ≤ q) :
    Tendsto (fun a => L.add a (shift z c a) ⟨.within p q, l, r, n⟩) atTop (𝓝 (n * log (shareAt L z c p q l r))) := by
  have := ((range_tends hL z h1 h2 h3 hs he).log (shareAt_pos z c p q l r).ne').const_mul n
  refine this.congr' ?_
  filter_upwards [eventually_gt_atTop 0] with a ha
  rw [log_div (L.chance_pos ha _ h2).ne' (L.chance_pos ha _ ((h1.trans_lt h2).trans_le h3)).ne']
  rfl

end Surpyval.TruncatedGather
