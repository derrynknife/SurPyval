import SurpyvalProofs.CountsNegBinExists

/-!
# The NegativeBinomial in windows: the masses measured from the entry

`docs/proofs/counts.rst`, "The NegativeBinomial in windows". With `a = r q` and `q = 1 - p` the mass at `y`, measured from that at the entry `e`, is `∏ (a + q j) / (j + 1)`, `j` from `e` to `y - 1`. These have a meaning at the edges too. Here is how the chance of a row in its window goes when `(a, q)` tends to an edge.
-/

open Real Set Filter Topology

namespace Surpyval.CountsWindows

open CountsDefinitions CountsLaws CountsMembers CountsNegBinExists

/-- `w_e(y)`, for `y ≥ e`. -/
noncomputable def wm (a q : ℝ) (e y : ℕ) : ℝ := ∏ j ∈ Finset.Ico e y, ((a + q * j) / (j + 1))

/-- The sum of the `w_e` from `s` to `b`. -/
noncomputable def mass (a q : ℝ) (e s : ℕ) : ℕ∞ → ℝ
  | ⊤ => ∑' y, wm a q e (s + y)
  | (b : ℕ) => ∑ y ∈ Finset.Icc s b, wm a q e y

lemma mass_top (a q : ℝ) (e s : ℕ) : mass a q e s ⊤ = ∑' y, wm a q e (s + y) := rfl
lemma mass_coe (a q : ℝ) (e s b : ℕ) : mass a q e s (b : ℕ∞) = ∑ y ∈ Finset.Icc s b, wm a q e y := rfl

/-- The chance of what a row says, given its window. -/
noncomputable def winShare (a q : ℝ) (r : Row) : ℝ := mass a q r.e r.s r.b / mass a q r.e r.e r.d

variable {a q a' q' : ℝ} {e s y : ℕ}

lemma wm_nonneg (ha : 0 ≤ a) (hq : 0 ≤ q) (e y : ℕ) : 0 ≤ wm a q e y := Finset.prod_nonneg fun j _ => by positivity

lemma wm_pos (ha : 0 < a) (hq : 0 ≤ q) (e y : ℕ) : 0 < wm a q e y := Finset.prod_pos fun j _ => by positivity

lemma wm_self (a q : ℝ) (e : ℕ) : wm a q e e = 1 := by simp [wm]

lemma wm_mono (ha : 0 ≤ a) (hq : 0 ≤ q) (h1 : a ≤ a') (h2 : q ≤ q') (e y : ℕ) : wm a q e y ≤ wm a' q' e y := by
  refine Finset.prod_le_prod₀ (fun j _ => by positivity) fun j _ => ?_
  gcongr

/-- The masses of a member are the `w_e` times that at the entry. -/
lemma member_mass (r p : ℝ) {e y : ℕ} (h : e ≤ y) : negBin r p y = negBin r p e * wm (r * (1 - p)) (1 - p) e y := by
  rw [negBin_eq_ratios, negBin_eq_ratios, wm, mul_assoc, Finset.prod_range_mul_prod_Ico _ h]

lemma member_tail {r p : ℝ} (h : Law (negBin r p)) (e s : ℕ) (hes : e ≤ s) : Summable (fun y => wm (r * (1 - p)) (1 - p) e (s + y)) ∧ chance (negBin r p) s ⊤ = negBin r p e * mass (r * (1 - p)) (1 - p) e s ⊤ := by
  have e1 : (fun y => negBin r p (y + s)) = fun y => negBin r p e * wm (r * (1 - p)) (1 - p) e (s + y) := by
    funext y; rw [add_comm y s]; exact member_mass r p (by omega)
  have h1 : Summable fun y => negBin r p (y + s) := (summable_nat_add_iff s).mpr h.one.summable
  rw [e1] at h1
  refine ⟨(summable_mul_left_iff (h.pos e).ne').mp h1, ?_⟩
  rw [chance_top_eq_tsum h.one, e1, tsum_mul_left]; rfl

lemma member_chance {r p : ℝ} (h : Law (negBin r p)) (e s : ℕ) (hes : e ≤ s) (b : ℕ∞) : chance (negBin r p) s b = negBin r p e * mass (r * (1 - p)) (1 - p) e s b := by
  induction b using ENat.recTopCoe with
  | top => exact (member_tail h e s hes).2
  | coe b =>
    rw [chance_coe]; unfold mass; rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun y hy => member_mass r p (hes.trans (Finset.mem_Icc.mp hy).1)

/-- **The page's form of the chance of a row** is that of `CountsDefinitions.lean`. -/
lemma member_share {r p : ℝ} (h : Law (negBin r p)) {row : Row} (hr : row.Legal) : row.share (negBin r p) = winShare (r * (1 - p)) (1 - p) row := by
  unfold Row.share winShare
  rw [member_chance h row.e row.s hr.start, member_chance h row.e row.e le_rfl, mul_div_mul_left _ _ (h.pos row.e).ne']

/-- For `a ≥ 0` and `0 ≤ q < 1` the sums without an end are finite. -/
lemma tail_summable (ha : 0 ≤ a) (hq : 0 ≤ q) (hq1 : q < 1) (hes : e ≤ s) : Summable fun y => wm a q e (s + y) := by
  obtain ⟨θ, h1, h2⟩ := exists_between hq1
  have hθ : 0 < θ := hq.trans_lt h1
  have hA : 0 < a + 1 := by linarith
  have hL := negBin_law (r := (a + 1) / θ) (p := 1 - θ) (by positivity) (by linarith) (by linarith)
  have := (member_tail hL e s hes).1
  rw [show (a + 1) / θ * (1 - (1 - θ)) = a + 1 by field_simp; ring, sub_sub_cancel] at this
  exact this.of_nonneg_of_le (fun y => wm_nonneg ha hq _ _) fun y => wm_mono ha hq (by linarith) h1.le _ _

lemma mass_nonneg (ha : 0 ≤ a) (hq : 0 ≤ q) (e s : ℕ) (b : ℕ∞) : 0 ≤ mass a q e s b := by
  induction b using ENat.recTopCoe with
  | top => exact tsum_nonneg fun y => wm_nonneg ha hq _ _
  | coe b => exact Finset.sum_nonneg fun y _ => wm_nonneg ha hq _ _

/-- The mass of a window is at least that of its first number, 1. -/
lemma one_le_mass (ha : 0 ≤ a) (hq : 0 ≤ q) (hq1 : q < 1) {d : ℕ∞} (hd : (e : ℕ∞) ≤ d) : 1 ≤ mass a q e e d := by
  induction d using ENat.recTopCoe with
  | top =>
    have := (tail_summable ha hq hq1 (le_refl e)).le_tsum 0 fun y _ => wm_nonneg ha hq _ _
    rwa [add_zero, wm_self] at this
  | coe d =>
    have hd : e ≤ d := by exact_mod_cast hd
    have := Finset.single_le_sum (f := wm a q e) (fun y _ => wm_nonneg ha hq _ _) (Finset.left_mem_Icc.mpr hd)
    rwa [wm_self] at this

section
variable {X : Type*} {l : Filter X} {A Q : X → ℝ}

lemma wm_tendsto (hA : Tendsto A l (𝓝 a)) (hQ : Tendsto Q l (𝓝 q)) (e y : ℕ) : Tendsto (fun x => wm (A x) (Q x) e y) l (𝓝 (wm a q e y)) :=
  tendsto_finsetProd _ fun _ _ => (hA.add (hQ.mul_const _)).div_const _

/-- **To a point with `a ≥ 0` and `0 ≤ q < 1` the sums converge.** -/
lemma mass_tendsto (hA : Tendsto A l (𝓝 a)) (hQ : Tendsto Q l (𝓝 q)) (hA0 : ∀ᶠ x in l, 0 ≤ A x) (hQ0 : ∀ᶠ x in l, 0 ≤ Q x) (ha : 0 ≤ a) (hq : 0 ≤ q) (hq1 : q < 1) (hes : e ≤ s) (b : ℕ∞) :
    Tendsto (fun x => mass (A x) (Q x) e s b) l (𝓝 (mass a q e s b)) := by
  induction b using ENat.recTopCoe with
  | top =>
    obtain ⟨θ, h1, h2⟩ := exists_between hq1
    refine tendsto_tsum_of_dominated_convergence (tail_summable (a := a + 1) (q := θ) (by linarith) (by linarith) h2 hes) (fun y => wm_tendsto hA hQ e (s + y)) ?_
    filter_upwards [hA0, hQ0, hA.eventually (Iio_mem_nhds (by linarith : a < a + 1)), hQ.eventually (Iio_mem_nhds h1)] with x h3 h4 h5 h6 y
    rw [Real.norm_of_nonneg (wm_nonneg h3 h4 _ _)]
    exact wm_mono h3 h4 (le_of_lt h5) (le_of_lt h6) _ _
  | coe b => exact tendsto_finsetSum _ fun y _ => wm_tendsto hA hQ e y

/-- Finite sums converge at `q = 1` too. -/
lemma mass_tendsto_coe (hA : Tendsto A l (𝓝 a)) (hQ : Tendsto Q l (𝓝 q)) (e s b : ℕ) : Tendsto (fun x => mass (A x) (Q x) e s (b : ℕ∞)) l (𝓝 (mass a q e s (b : ℕ∞))) :=
  tendsto_finsetSum _ fun y _ => wm_tendsto hA hQ e y

lemma winShare_tendsto (hA : Tendsto A l (𝓝 a)) (hQ : Tendsto Q l (𝓝 q)) (hA0 : ∀ᶠ x in l, 0 ≤ A x) (hQ0 : ∀ᶠ x in l, 0 ≤ Q x) (ha : 0 ≤ a) (hq : 0 ≤ q) (hq1 : q < 1) {r : Row} (hr : r.Legal) :
    Tendsto (fun x => winShare (A x) (Q x) r) l (𝓝 (winShare a q r)) :=
  (mass_tendsto hA hQ hA0 hQ0 ha hq hq1 hr.start r.b).div (mass_tendsto hA hQ hA0 hQ0 ha hq hq1 le_rfl r.d) (zero_lt_one.trans_le (one_le_mass ha hq hq1 (((Nat.cast_le.mpr hr.start).trans hr.order).trans hr.stop))).ne'

/-- At `q = 1` the masses are at least a number times `1 / (y + 1)`, but where `a = 0` and `e = 0`. -/
lemma wm_one_low (ha : 0 ≤ a) (h : 1 ≤ e ∨ 0 < a) : ∃ c : ℝ, 0 < c ∧ ∀ y, e ≤ y → c / (y + 1) ≤ wm a 1 e y := by
  rcases Nat.eq_zero_or_pos e with rfl | he
  · have ha : 0 < a := h.resolve_left (by norm_num)
    refine ⟨min a 1, lt_min ha one_pos, fun y _ => ?_⟩
    have h1 := min_le_left a 1
    have h2 := min_le_right a 1
    have h0 : 0 < min a 1 := lt_min ha one_pos
    induction y with
    | zero => simp [wm]
    | succ y ih =>
      have : wm a 1 0 (y + 1) = wm a 1 0 y * ((a + 1 * y) / (y + 1)) := by unfold wm; rw [Finset.prod_Ico_succ_top (Nat.zero_le y)]
      rw [this]
      rcases Nat.eq_zero_or_pos y with rfl | hy
      · simp only [wm, Finset.Ico_self, Finset.prod_empty]; push_cast; norm_num; linarith
      · have hy1 : (1 : ℝ) ≤ y := by exact_mod_cast hy
        have ih := ih (Nat.zero_le y)
        -- `(c / (y + 1)) (a + y) / (y + 1)` is not enough: use `a / y` in place of it
        have better : ∀ n : ℕ, 1 ≤ n → a / n ≤ wm a 1 0 n := fun n hn => by
          induction n, hn using Nat.le_induction with
          | base => simp [wm]
          | succ n hn ihn =>
            have e1 : wm a 1 0 (n + 1) = wm a 1 0 n * ((a + 1 * n) / (n + 1)) := by unfold wm; rw [Finset.prod_Ico_succ_top (Nat.zero_le n)]
            have hn0 : (0 : ℝ) < n := by exact_mod_cast hn
            rw [e1]
            calc a / ((n + 1 : ℕ) : ℝ) = a / n * (n / (n + 1)) := by push_cast; field_simp
              _ ≤ wm a 1 0 n * ((a + 1 * n) / (n + 1)) := by have := wm_nonneg ha.le zero_le_one 0 n; gcongr; linarith
        have h3 := better (y + 1) (by omega)
        rw [this] at h3
        refine le_trans ?_ h3
        push_cast
        gcongr
        linarith
  · refine ⟨1, one_pos, fun y hy => ?_⟩
    have he1 : (1 : ℝ) ≤ e := by exact_mod_cast he
    have key : ∀ n : ℕ, e ≤ n → (e : ℝ) / n ≤ wm a 1 e n := fun n hn => by
      induction n, hn using Nat.le_induction with
      | base => rw [wm_self, div_self (by positivity)]
      | succ n hn ihn =>
        have e1 : wm a 1 e (n + 1) = wm a 1 e n * ((a + 1 * n) / (n + 1)) := by unfold wm; rw [Finset.prod_Ico_succ_top hn]
        have hn0 : (0 : ℝ) < n := by exact_mod_cast he.trans_le hn
        rw [e1]
        calc (e : ℝ) / ((n + 1 : ℕ) : ℝ) = e / n * (n / (n + 1)) := by push_cast; field_simp
          _ ≤ wm a 1 e n * ((a + 1 * n) / (n + 1)) := by have := wm_nonneg ha zero_le_one e n; gcongr; linarith
    refine le_trans ?_ (key y hy)
    have : (0 : ℝ) < y := by exact_mod_cast he.trans_le hy
    rw [div_le_div_iff₀ (by positivity) this]; nlinarith

/-- The harmonic sums from any place grow without limit. -/
lemma harmonic_from (s : ℕ) : Tendsto (fun N : ℕ => ∑ y ∈ Finset.range N, 1 / (((s + y : ℕ) : ℝ) + 1)) atTop atTop := by
  have h := (tendsto_atTop_add_const_right atTop (-∑ i ∈ Finset.range s, 1 / ((i : ℝ) + 1)) (Real.tendsto_sum_range_one_div_nat_succ_atTop.comp (tendsto_add_atTop_nat s)))
  refine h.congr fun N => ?_
  simp only [Function.comp]
  rw [add_comm N s, Finset.sum_range_add]; ring

/-- **To `q = 1` a sum without an end grows without limit**, but where `a → 0` and the unit is seen from the start. -/
lemma tail_far (hA : Tendsto A l (𝓝 a)) (hQ : Tendsto Q l (𝓝 1)) (hA0 : ∀ᶠ x in l, 0 ≤ A x) (hQ0 : ∀ᶠ x in l, 0 ≤ Q x ∧ Q x < 1) (ha : 0 ≤ a) (h : 1 ≤ e ∨ 0 < a) (hes : e ≤ s) :
    Tendsto (fun x => mass (A x) (Q x) e s ⊤) l atTop := by
  obtain ⟨c, hc, low⟩ := wm_one_low ha h
  refine tendsto_atTop.mpr fun B => ?_
  obtain ⟨N, hN⟩ := (((harmonic_from s).const_mul_atTop hc).eventually_gt_atTop B).exists
  have h1 : B < ∑ y ∈ Finset.range N, wm a 1 e (s + y) := by
    refine hN.trans_le ?_
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun y _ => ?_
    rw [mul_one_div]; exact low _ (by omega)
  have h2 : Tendsto (fun x => ∑ y ∈ Finset.range N, wm (A x) (Q x) e (s + y)) l (𝓝 (∑ y ∈ Finset.range N, wm a 1 e (s + y))) := tendsto_finsetSum _ fun y _ => wm_tendsto hA hQ e (s + y)
  filter_upwards [h2.eventually (lt_mem_nhds h1), hA0, hQ0] with x h3 h4 h5
  exact h3.le.trans ((tail_summable h4 h5.1 h5.2 hes).sum_le_tsum _ fun y _ => wm_nonneg h4 h5.1 _ _)

/-- **To `a = ∞`** a row that leaves out the last number of its window has a chance that goes to 0. -/
lemma winShare_far (hA : Tendsto A l atTop) (hQ0 : ∀ᶠ x in l, 0 ≤ Q x ∧ Q x < 1) {r : Row} (hr : r.Legal) (hb : r.b < r.d) : Tendsto (fun x => winShare (A x) (Q x) r) l (𝓝 0) := by
  obtain ⟨b, hbe⟩ : ∃ b : ℕ, r.b = b := ⟨_, (ENat.natCast_toNat (ne_top_of_lt hb)).symm⟩
  have hsb : r.s ≤ b := by have := hr.order; rw [hbe] at this; exact_mod_cast this
  have up : Tendsto (fun x => ((b : ℝ) + 1) * ((b + 1) / A x)) l (𝓝 0) := by simpa using ((tendsto_const_nhds (x := (b : ℝ) + 1)).div_atTop hA).const_mul ((b : ℝ) + 1)
  refine squeeze_zero' ?_ ?_ up
  · filter_upwards [hA.eventually_ge_atTop 0, hQ0] with x h1 h2
    exact div_nonneg (mass_nonneg h1 h2.1 _ _ _) (mass_nonneg h1 h2.1 _ _ _)
  · filter_upwards [hA.eventually_ge_atTop ((b : ℝ) + 1), hQ0] with x h1 h2
    have h0 : 0 < A x := lt_of_lt_of_le (by positivity) h1
    have hd : (r.e : ℕ∞) ≤ r.d := ((Nat.cast_le.mpr hr.start).trans hr.order).trans hr.stop
    -- the next number has a mass that is as much larger
    have next : wm (A x) (Q x) r.e (b + 1) ≤ mass (A x) (Q x) r.e r.e r.d := by
      have hb1 : ((b + 1 : ℕ) : ℕ∞) ≤ r.d := by rw [hbe] at hb; exact_mod_cast Order.add_one_le_of_lt hb
      have he : r.e ≤ b + 1 := (hr.start.trans hsb).trans (Nat.le_succ b)
      generalize r.d = d at hb1
      induction d using ENat.recTopCoe with
      | top =>
        have := (tail_summable h0.le h2.1 h2.2 (le_refl r.e)).le_tsum (b + 1 - r.e) fun y _ => wm_nonneg h0.le h2.1 _ _
        rwa [Nat.add_sub_cancel' he] at this
      | coe d => exact Finset.single_le_sum (f := wm (A x) (Q x) r.e) (fun y _ => wm_nonneg h0.le h2.1 _ _) (Finset.mem_Icc.mpr ⟨he, by exact_mod_cast hb1⟩)
    have wp := wm_pos h0 h2.1 r.e (b + 1)
    have each : ∀ y ∈ Finset.Icc r.s b, wm (A x) (Q x) r.e y ≤ (b + 1) / A x * wm (A x) (Q x) r.e (b + 1) := fun y hy => by
      obtain ⟨y1, y2⟩ := Finset.mem_Icc.mp hy
      have hey := hr.start.trans y1
      have split : wm (A x) (Q x) r.e (b + 1) = wm (A x) (Q x) r.e y * ∏ j ∈ Finset.Ico y (b + 1), ((A x + Q x * j) / (j + 1)) := (Finset.prod_Ico_consecutive _ hey (by omega)).symm
      have big : A x / (b + 1) ≤ ∏ j ∈ Finset.Ico y (b + 1), ((A x + Q x * j) / (j + 1)) := by
        have fac : ∀ j ∈ Finset.Ico y (b + 1), A x / (b + 1) ≤ (A x + Q x * j) / (j + 1) := fun j hj => by
          have hj : (j : ℝ) ≤ b := by have := (Finset.mem_Ico.mp hj).2; exact_mod_cast Nat.lt_succ_iff.mp this
          have := h2.1
          gcongr
          nlinarith [(Nat.cast_nonneg j : (0 : ℝ) ≤ j)]
        have one : ∀ j ∈ Finset.Ico y (b + 1), 1 ≤ (A x + Q x * j) / (j + 1) := fun j hj => ((one_le_div (by positivity)).mpr h1).trans (fac j hj)
        have hm : y ∈ Finset.Ico y (b + 1) := Finset.mem_Ico.mpr ⟨le_rfl, by omega⟩
        rw [← Finset.mul_prod_erase _ _ hm]
        have : (1 : ℝ) ≤ ∏ j ∈ (Finset.Ico y (b + 1)).erase y, ((A x + Q x * j) / (j + 1)) := by
          calc (1 : ℝ) = ∏ j ∈ (Finset.Ico y (b + 1)).erase y, (1 : ℝ) := by simp
            _ ≤ _ := Finset.prod_le_prod₀ (fun _ _ => zero_le_one) fun j hj => one j (Finset.mem_of_mem_erase hj)
        calc A x / (b + 1) = A x / (b + 1) * 1 := (mul_one _).symm
          _ ≤ _ := mul_le_mul (fac y hm) this zero_le_one (by have := h2.1; positivity)
      rw [split]
      have h3 := wm_nonneg h0.le h2.1 r.e y
      calc wm (A x) (Q x) r.e y = (b + 1) / A x * (wm (A x) (Q x) r.e y * (A x / (b + 1))) := by field_simp
        _ ≤ _ := by gcongr
    unfold winShare
    rw [div_le_iff₀ (wp.trans_le next), hbe]
    change ∑ y ∈ Finset.Icc r.s b, _ ≤ _
    have cnt : ((Finset.Icc r.s b).card : ℝ) ≤ b + 1 := by rw [Nat.card_Icc]; exact_mod_cast Nat.sub_le _ _
    calc ∑ y ∈ Finset.Icc r.s b, wm (A x) (Q x) r.e y ≤ (Finset.Icc r.s b).card • ((b + 1) / A x * wm (A x) (Q x) r.e (b + 1)) := Finset.sum_le_card_nsmul _ _ _ each
      _ = (Finset.Icc r.s b).card * ((b + 1) / A x) * wm (A x) (Q x) r.e (b + 1) := by rw [nsmul_eq_mul]; ring
      _ ≤ (b + 1) * ((b + 1) / A x) * mass (A x) (Q x) r.e r.e r.d := by gcongr

end

end Surpyval.CountsWindows
