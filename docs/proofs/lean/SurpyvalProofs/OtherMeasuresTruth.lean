import SurpyvalProofs.OtherMeasuresSquaresFamilies

/-!
# Least squares: what fits is near the truth

`docs/proofs/other_measures.rst`, the second half of the proof of Theorem 33. There is no chance in this file. For each number of units `n` there are plotted ages `P n`, each with
a plotted chance `p n y`. If the truth fits them (`S / n` goes to 0 for it) and two stretches of ages apart hold some share of the points, then every choice of members that fit goes to the truth,
and from some `n` on there is a best answer. For the Exponential and the Rayleigh, whose line goes through the origin, one stretch is enough.
-/

open Set Filter Topology Real

namespace Surpyval.OtherMeasuresTruth

open Surpyval.DirectSpacingsLaw Surpyval.OtherMeasuresSquaresFamilies

/-- The sum of squares: each plotted age `y` has the weight 1 and the plotted chance `p y`. `F` gives the chances of failure of a member. -/
def squaresOver (P : Finset ℝ) (p F : ℝ → ℝ) : ℝ := ∑ y ∈ P, (F y - p y) ^ 2

/-- A best answer among the members `A` of a family with the chances `F θ`. -/
def BestOver {Θ : Type*} (A : Set Θ) (F : Θ → ℝ → ℝ) (P : Finset ℝ) (p : ℝ → ℝ) (θ : Θ) : Prop :=
  θ ∈ A ∧ ∀ θ' ∈ A, squaresOver P p (F θ) ≤ squaresOver P p (F θ')

lemma squaresOver_nonneg (P : Finset ℝ) (p F : ℝ → ℝ) : 0 ≤ squaresOver P p F := Finset.sum_nonneg fun _ _ => sq_nonneg _

/-! ## Chances that are near have places that are near -/

/-- `Φ` is continuous and rises, strictly about the places from `A` to `B`. -/
structure Climbs (Φ : ℝ → ℝ) (A B : ℝ) : Prop where
  cont : Continuous Φ
  mono : Monotone Φ
  strict : ∀ w ∈ Icc A B, ∀ ε > 0, Φ (w - ε) < Φ w ∧ Φ w < Φ (w + ε)

lemma follows {Φ : ℝ → ℝ} {A B : ℝ} (h : Climbs Φ A B) {z w : ℕ → ℝ} (hw : ∀ᶠ n in atTop, w n ∈ Icc A B) (hz : Tendsto (fun n => Φ (z n) - Φ (w n)) atTop (𝓝 0)) :
    Tendsto (fun n => z n - w n) atTop (𝓝 0) := by
  rcases (Icc A B).eq_empty_or_nonempty with e | ne
  · obtain ⟨n, hn⟩ := hw.exists; simp [e] at hn
  refine Metric.tendsto_nhds.2 fun ε hε => ?_
  have c1 : ContinuousOn (fun w => min (Φ w - Φ (w - ε)) (Φ (w + ε) - Φ w)) (Icc A B) := by
    have := h.cont; fun_prop
  obtain ⟨w0, hw0, least⟩ := isCompact_Icc.exists_isMinOn ne c1
  have pos : 0 < min (Φ w0 - Φ (w0 - ε)) (Φ (w0 + ε) - Φ w0) := lt_min (sub_pos.2 (h.strict w0 hw0 ε hε).1) (sub_pos.2 (h.strict w0 hw0 ε hε).2)
  filter_upwards [hw, Metric.tendsto_nhds.1 hz _ pos] with n hn hd
  rw [dist_zero_right, Real.norm_eq_abs] at hd ⊢
  have l := least hn
  simp only [mem_ofPred_eq] at l
  have a := (hd.trans_le (l.trans (min_le_left _ _)))
  have b := (hd.trans_le (l.trans (min_le_right _ _)))
  rw [abs_lt] at a b ⊢
  constructor
  · by_contra k
    have := h.mono (show z n ≤ w n - ε by linarith); linarith
  · by_contra k
    have := h.mono (show w n + ε ≤ z n by linarith); linarith

/-! ## An age in each stretch where the member is near the truth -/

variable {P : ℕ → Finset ℝ} {p : ℕ → ℝ → ℝ} {G : ℝ → ℝ}

/-- The stretch from `l` to `r` holds in the end a share of the points, as a share of `n`. -/
def Holds (P : ℕ → Finset ℝ) (l r : ℝ) : Prop := ∃ η : ℝ, 0 < η ∧ ∀ᶠ n : ℕ in atTop, η * n ≤ ((P n).filter (· ∈ Icc l r)).card

lemma near_in (fit : Tendsto (fun n => squaresOver (P n) (p n) G / n) atTop (𝓝 0)) {F : ℕ → ℝ → ℝ}
    (hF : Tendsto (fun n => squaresOver (P n) (p n) (F n) / n) atTop (𝓝 0)) {l r : ℝ} (h : Holds P l r) :
    ∃ x : ℕ → ℝ, (∀ᶠ n in atTop, x n ∈ Icc l r) ∧ Tendsto (fun n => F n (x n) - G (x n)) atTop (𝓝 0) := by
  obtain ⟨η, hη, h⟩ := h
  have ex : ∀ᶠ n : ℕ in atTop, ∃ x, x ∈ Icc l r ∧ (F n x - G x) ^ 2 ≤ 2 / η * (squaresOver (P n) (p n) (F n) / n + squaresOver (P n) (p n) G / n) := by
    filter_upwards [h, eventually_gt_atTop 0] with n hn n0
    have n0' : (0:ℝ) < n := by exact_mod_cast n0
    set Q := (P n).filter (· ∈ Icc l r) with hQ
    have ne : Q.Nonempty := by
      rw [← Finset.card_pos]; exact_mod_cast (mul_pos hη n0').trans_le hn
    set M := 2 / η * (squaresOver (P n) (p n) (F n) / n + squaresOver (P n) (p n) G / n) with hM
    have M0 : 0 ≤ M := by
      have := squaresOver_nonneg (P n) (p n) (F n); have := squaresOver_nonneg (P n) (p n) G; positivity
    have s1 : ∑ y ∈ Q, (F n y - G y) ^ 2 ≤ ∑ _y ∈ Q, M := by
      calc ∑ y ∈ Q, (F n y - G y) ^ 2 ≤ ∑ y ∈ P n, (F n y - G y) ^ 2 := Finset.sum_le_sum_of_subset_of_nonneg (Finset.filter_subset _ _) fun _ _ _ => sq_nonneg _
        _ ≤ ∑ y ∈ P n, (2 * (F n y - p n y) ^ 2 + 2 * (G y - p n y) ^ 2) := Finset.sum_le_sum fun y _ => by nlinarith [sq_nonneg ((F n y - p n y) + (G y - p n y))]
        _ = 2 * (squaresOver (P n) (p n) (F n) + squaresOver (P n) (p n) G) := by
          rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, mul_add]; rfl
        _ = η * n * M := by rw [hM]; field_simp
        _ ≤ Q.card * M := mul_le_mul_of_nonneg_right hn M0
        _ = _ := by rw [Finset.sum_const, nsmul_eq_mul]
    obtain ⟨x, hx, e⟩ := Finset.exists_le_of_sum_le ne s1
    exact ⟨x, (Finset.mem_filter.1 hx).2, e⟩
  obtain ⟨x, hx⟩ := ex.choice
  refine ⟨x, hx.mono fun n h => h.1, ?_⟩
  have z : Tendsto (fun n => 2 / η * (squaresOver (P n) (p n) (F n) / n + squaresOver (P n) (p n) G / n)) atTop (𝓝 0) := by
    simpa using (hF.add fit).const_mul (2 / η)
  have sq : Tendsto (fun n => (F n (x n) - G (x n)) ^ 2) atTop (𝓝 0) := squeeze_zero' (.of_forall fun n => sq_nonneg _) (hx.mono fun n h => h.2) z
  have := sq.sqrt
  simp only [sqrt_sq_eq_abs, sqrt_zero] at this
  exact (tendsto_zero_iff_abs_tendsto_zero _).2 this

/-- What is between two numbers, times what goes to 0. -/
lemma held_mul {x e : ℕ → ℝ} {l r : ℝ} (hx : ∀ᶠ n in atTop, x n ∈ Icc l r) (he : Tendsto e atTop (𝓝 0)) : Tendsto (fun n => x n * e n) atTop (𝓝 0) := by
  refine squeeze_zero_norm' (a := fun n => (|l| + |r|) * |e n|) ?_ (by simpa using he.abs.const_mul (|l| + |r|))
  filter_upwards [hx] with n h
  rw [norm_mul, Real.norm_eq_abs, Real.norm_eq_abs]
  refine mul_le_mul_of_nonneg_right (abs_le.2 ⟨?_, ?_⟩) (abs_nonneg _)
  · linarith [h.1, neg_abs_le l, abs_nonneg r]
  · linarith [h.2, le_abs_self r, abs_nonneg l]

/-! ## The seven families -/

/-- The members of a family with two numbers: the place `θ.1` and the spread `θ.2`. -/
noncomputable def placed (K : Law) (θ : ℝ × ℝ) (y : ℝ) : ℝ := K.F ((y - θ.1) / θ.2)
/-- The spread is above 0. -/
def Spread : Set (ℝ × ℝ) := {θ | 0 < θ.2}

lemma law_climbs (K : Law) (A B : ℝ) : Climbs K.F A B :=
  ⟨F_cont K, K.F_strictMono.monotone, fun _ _ _ h => ⟨K.F_strictMono (by linarith), K.F_strictMono (by linarith)⟩⟩

/-- If two stretches apart hold a share of the points, and the truth `(u, b)` fits, members that fit go to the truth. -/
theorem near_truth (K : Law) {u b : ℝ} (hb : 0 < b) (fit : Tendsto (fun n => squaresOver (P n) (p n) (placed K (u, b)) / n) atTop (𝓝 0))
    {l r l' r' : ℝ} (h : Holds P l r) (h' : Holds P l' r') (gap : r < l') {θ : ℕ → ℝ × ℝ} (hθ : ∀ᶠ n in atTop, θ n ∈ Spread)
    (hS : Tendsto (fun n => squaresOver (P n) (p n) (placed K (θ n)) / n) atTop (𝓝 0)) : Tendsto θ atTop (𝓝 (u, b)) := by
  obtain ⟨x, hx, ex⟩ := near_in fit hS h
  obtain ⟨x', hx', ex'⟩ := near_in fit hS h'
  have on : ∀ {x : ℕ → ℝ} {l r : ℝ}, (∀ᶠ n in atTop, x n ∈ Icc l r) → ∀ᶠ n in atTop, (x n - u) / b ∈ Icc ((l - u) / b) ((r - u) / b) := fun h =>
    h.mono fun n h => ⟨div_le_div_of_nonneg_right (by linarith [h.1]) hb.le, div_le_div_of_nonneg_right (by linarith [h.2]) hb.le⟩
  have t := follows (law_climbs K _ _) (on hx) (z := fun n => (x n - (θ n).1) / (θ n).2) ex
  have t' := follows (law_climbs K _ _) (on hx') (z := fun n => (x' n - (θ n).1) / (θ n).2) ex'
  -- the slope
  have s : Tendsto (fun n => 1 / (θ n).2 - 1 / b) atTop (𝓝 0) := by
    have d := t'.sub t
    rw [sub_zero] at d
    refine squeeze_zero_norm' (a := fun n => 1 / (l' - r) * |((x' n - (θ n).1) / (θ n).2 - (x' n - u) / b) - ((x n - (θ n).1) / (θ n).2 - (x n - u) / b)|) ?_ (by simpa using d.abs.const_mul (1 / (l' - r)))
    filter_upwards [hx, hx', hθ] with n a a' c
    have c' : 0 < (θ n).2 := c
    have e : ((x' n - (θ n).1) / (θ n).2 - (x' n - u) / b) - ((x n - (θ n).1) / (θ n).2 - (x n - u) / b) = (x' n - x n) * (1 / (θ n).2 - 1 / b) := by ring
    have g : l' - r ≤ x' n - x n := by linarith [a.2, a'.1]
    have g0 : 0 < l' - r := by linarith
    rw [e, abs_mul, abs_of_pos (g0.trans_le g), Real.norm_eq_abs, ← mul_assoc]
    refine le_mul_of_one_le_left (abs_nonneg _) ?_
    rw [one_div, ← div_eq_inv_mul, one_le_div g0]; exact g
  have s1 : Tendsto (fun n => (θ n).2) atTop (𝓝 b) := by
    have := (s.add_const (1 / b)).inv₀ (by rw [zero_add]; positivity)
    simpa using this
  -- the place
  have m : Tendsto (fun n => (θ n).1) atTop (𝓝 u) := by
    have a := held_mul (on hx) (e := fun n => b - (θ n).2) (by simpa using s1.const_sub b)
    have c := (a.sub (s1.mul t)).add_const u
    rw [mul_zero, sub_zero, zero_add] at c
    refine c.congr' ?_
    filter_upwards [hθ] with n k
    have k' : 0 < (θ n).2 := k
    field_simp; ring
  exact m.prodMk_nhds s1

/-! ## There is a best answer from some number of units on -/

/-- Any family whose members that fit go to the truth: there is a best answer in the end, and every choice of best answers goes to the truth. -/
theorem best_of_near {Θ : Type*} [PseudoMetricSpace Θ] [ProperSpace Θ] {A : Set Θ} (hA : IsOpen A) {F : Θ → ℝ → ℝ} (cont : ∀ y, ContinuousOn (fun θ => F θ y) A) {θ₀ : Θ} (h0 : θ₀ ∈ A)
    (fit : Tendsto (fun n => squaresOver (P n) (p n) (F θ₀) / n) atTop (𝓝 0))
    (near : ∀ θ : ℕ → Θ, (∀ᶠ n in atTop, θ n ∈ A) → Tendsto (fun n => squaresOver (P n) (p n) (F (θ n)) / n) atTop (𝓝 0) → Tendsto θ atTop (𝓝 θ₀)) :
    (∀ᶠ n in atTop, ∃ θ, BestOver A F (P n) (p n) θ) ∧ ∀ θ : ℕ → Θ, (∀ᶠ n in atTop, BestOver A F (P n) (p n) (θ n)) → Tendsto θ atTop (𝓝 θ₀) := by
  have low : ∀ θ : ℕ → Θ, (∀ᶠ n in atTop, squaresOver (P n) (p n) (F (θ n)) ≤ squaresOver (P n) (p n) (F θ₀)) → Tendsto (fun n => squaresOver (P n) (p n) (F (θ n)) / n) atTop (𝓝 0) := fun θ h =>
    squeeze_zero' (.of_forall fun n => div_nonneg (squaresOver_nonneg _ _ _) n.cast_nonneg) (h.mono fun n h => div_le_div_of_nonneg_right h n.cast_nonneg) fit
  refine ⟨?_, fun θ h => near θ (h.mono fun n h => h.1) (low θ (h.mono fun n h => h.2 _ h0))⟩
  obtain ⟨ρ, hρ, ball⟩ := Metric.nhds_basis_closedBall.mem_iff.1 (hA.mem_nhds h0)
  have inBall : ∀ n, ∃ θ ∈ Metric.closedBall θ₀ ρ, ∀ θ' ∈ Metric.closedBall θ₀ ρ, squaresOver (P n) (p n) (F θ) ≤ squaresOver (P n) (p n) (F θ') := fun n => by
    have c : ContinuousOn (fun θ => squaresOver (P n) (p n) (F θ)) (Metric.closedBall θ₀ ρ) :=
      continuousOn_finsetSum _ fun y _ => (((cont y).mono ball).sub continuousOn_const).pow 2
    obtain ⟨m, hm, least⟩ := (isCompact_closedBall θ₀ ρ).exists_isMinOn ⟨θ₀, Metric.mem_closedBall_self hρ.le⟩ c
    exact ⟨m, hm, fun θ' h => least h⟩
  -- where there is no best answer, a member outside the ball is at least as good as the truth
  have out : ∀ n, ∃ θ ∈ A, squaresOver (P n) (p n) (F θ) ≤ squaresOver (P n) (p n) (F θ₀) ∧ ((¬∃ θ, BestOver A F (P n) (p n) θ) → θ ∉ Metric.closedBall θ₀ ρ) := fun n => by
    by_cases e : ∃ θ, BestOver A F (P n) (p n) θ
    · exact ⟨θ₀, h0, le_rfl, fun k => absurd e k⟩
    · obtain ⟨m, hm, least⟩ := inBall n
      have : ∃ θ ∈ A, squaresOver (P n) (p n) (F θ) < squaresOver (P n) (p n) (F m) := by
        by_contra k; push Not at k; exact e ⟨m, ball hm, k⟩
      obtain ⟨θ, hθ, lt⟩ := this
      exact ⟨θ, hθ, lt.le.trans (least _ (Metric.mem_closedBall_self hρ.le)), fun _ k => absurd (least θ k) lt.not_ge⟩
  choose θ h1 h2 h3 using out
  filter_upwards [(near θ (.of_forall h1) (low θ (.of_forall h2))).eventually (Metric.closedBall_mem_nhds θ₀ hρ)] with n hn
  by_contra k; exact h3 n k hn

lemma spread_open : IsOpen Spread := isOpen_lt continuous_const continuous_snd
lemma placed_cont (K : Law) (y : ℝ) : ContinuousOn (fun θ => placed K θ y) Spread :=
  (F_cont K).comp_continuousOn ((continuousOn_const.sub continuous_fst.continuousOn).div continuous_snd.continuousOn fun _ h => ne_of_gt h)

/-! ## One number, through the origin -/

/-- The members of a family with the spread alone, the Exponential (`Φ z = 1 - e ^ (-z)` for `z > 0`) and the Rayleigh (`1 - e ^ (- z ^ 2 / 2)`). -/
noncomputable def stretched (Φ : ℝ → ℝ) (s y : ℝ) : ℝ := Φ (y / s)

/-- For them one stretch of ages above 0 is enough. -/
theorem near_truth_ray {Φ : ℝ → ℝ} {b l r : ℝ} (hb : 0 < b) (l0 : 0 < l) (hΦ : Climbs Φ (l / b) (r / b)) (fit : Tendsto (fun n => squaresOver (P n) (p n) (stretched Φ b) / n) atTop (𝓝 0))
    (h : Holds P l r) {s : ℕ → ℝ} (hS : Tendsto (fun n => squaresOver (P n) (p n) (stretched Φ (s n)) / n) atTop (𝓝 0)) : Tendsto s atTop (𝓝 b) := by
  obtain ⟨x, hx, ex⟩ := near_in fit hS h
  have t := follows hΦ (hx.mono fun n h => ⟨div_le_div_of_nonneg_right h.1 hb.le, div_le_div_of_nonneg_right h.2 hb.le⟩) (z := fun n => x n / s n) ex
  have d : Tendsto (fun n => 1 / s n - 1 / b) atTop (𝓝 0) := by
    refine squeeze_zero_norm' (a := fun n => 1 / l * |x n / s n - x n / b|) ?_ (by simpa using t.abs.const_mul (1 / l))
    filter_upwards [hx] with n a
    rw [show x n / s n - x n / b = x n * (1 / s n - 1 / b) by ring, abs_mul, abs_of_pos (l0.trans_le a.1), Real.norm_eq_abs, ← mul_assoc]
    refine le_mul_of_one_le_left (abs_nonneg _) ?_
    rw [one_div, ← div_eq_inv_mul, one_le_div l0]; exact a.1
  have := (d.add_const (1 / b)).inv₀ (by rw [zero_add]; positivity)
  simpa using this

end Surpyval.OtherMeasuresTruth

#print axioms Surpyval.OtherMeasuresTruth.near_truth
#print axioms Surpyval.OtherMeasuresTruth.best_of_near
#print axioms Surpyval.OtherMeasuresTruth.near_truth_ray
