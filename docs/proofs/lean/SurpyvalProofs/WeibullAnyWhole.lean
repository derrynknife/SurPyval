import SurpyvalProofs.WeibullAnyPasses
import SurpyvalProofs.WeibullAnySearch

/-!
# The whole: a search that ends with the best Weibull, Theorem 4

`docs/proofs/weibull_direct_any.rst`, Theorem 4. The search is `Search` of `WeibullAnySearch.lean`, for the log-likelihood `value rows` in `(b, φ)`. The ceilings are any with what the page has from `counting_peaks.rst`, Theorems 10 and 11 (`Ceilings`). A piece passes `Test` if both signs of the slope in `φ` are shown at
a distance `f` from a line, and Theorem 1 holds at the place in its middle, on the curve, with the least `ρ` that takes in the box about the line.
-/

open Real Set Filter Topology

namespace Surpyval.WeibullAnyWhole

open WeibullAnyNear WeibullAnyNewton WeibullAnyNumbers WeibullAnyStretch WeibullAnyThird WeibullAnyLook WeibullAnyPasses WeibullAnySearch

/-- The ceilings: of a piece of the shapes, of all shapes up to one, and of all from one on. -/
structure Ceilings (rows : List Row) (C : ℝ → ℝ → ℝ) (below above : ℝ → ℝ) : Prop where
  piece : ∀ u v, 0 < u → u < v → ∀ b ∈ Icc u v, ∀ φ, value rows (b, φ) ≤ C u v
  low : ∀ a, 0 < a → ∀ b, 0 < b → b ≤ a → ∀ φ, value rows (b, φ) ≤ below a
  high : ∀ a, 0 < a → ∀ b, a ≤ b → ∀ φ, value rows (b, φ) ≤ above a

/-- The ceiling of a piece is above the values on it by at most a constant times the square of its length, between any two ends. -/
def Close (rows : List Row) (C : ℝ → ℝ → ℝ) : Prop :=
  ∀ lo hi, 0 < lo → ∃ K, ∀ u v, lo ≤ u → u < v → v ≤ hi → ∃ y : ℝ × ℝ, y.1 ∈ Icc u v ∧ C u v ≤ value rows y + K * (v - u) ^ 2

/-- The box about the line `φ₀ + φ₁ (b - m)`, and the numbers `ρ` that take it in. -/
def Takes (rows : List Row) (u v φ₀ φ₁ f c : ℝ) (s : ℝ × ℝ) : Set ℝ :=
  {r | 2 * len (value rows) ((u + v) / 2, c) s ≤ r ∧ ∀ b ∈ Icc u v, ∀ φ, |φ - (φ₀ + φ₁ * (b - (u + v) / 2))| ≤ f → len (value rows) ((u + v) / 2, c) ((b, φ) - ((u + v) / 2, c)) ≤ r}

/-- The second test of a piece, and the peak `p` that it finds. -/
def Test (rows : List Row) (u v : ℝ) (p : ℝ × ℝ) : Prop :=
  ∃ (φ₀ φ₁ f c ρ : ℝ) (s : ℝ × ℝ), 0 ≤ f ∧
    (∀ b ∈ Icc u v, slope (value rows) (b, φ₀ + φ₁ * (b - (u + v) / 2) + f) (0, 1) < 0 ∧ 0 < slope (value rows) (b, φ₀ + φ₁ * (b - (u + v) / 2) - f) (0, 1)) ∧
    slope (value rows) ((u + v) / 2, c) (0, 1) = 0 ∧ StepAt (value rows) ((u + v) / 2, c) s ∧ IsLeast (Takes rows u v φ₀ φ₁ f c s) ρ ∧ Asked rows ((u + v) / 2, c) ρ ∧ Lam rows ((u + v) / 2, c) ρ * ρ ≤ 1 / 2 ∧
    p ∈ Ball (value rows) ((u + v) / 2, c) ρ ∧ slope (value rows) p = 0

section
variable {rows : List Row}

/-- The slope in `φ`. -/
lemma slope_phi (h : ∀ row ∈ rows, row.Legal) {x : ℝ × ℝ} (hx : x ∈ Shapes) : slope (value rows) x (0, 1) = rateSum rows x.1 (exp x.2) := by
  rw [(value_slopes h hx (0, 1)).1, rateSum]
  refine sumRows_congr fun row _ => ?_
  simp only [along1, Row.inRate, ge1, ze1, zOf]; simp

lemma value_phi (h : ∀ row ∈ rows, row.Legal) {b : ℝ} (hb : 0 < b) (φ : ℝ) : HasDerivAt (fun φ => value rows (b, φ)) (slope (value rows) (b, φ) (0, 1)) φ := by
  have a := (along (p := (b, φ)) (v := (0, 1)) (t := 0) shapes_open (value_smooth h) (by rw [at0]; exact hb)).1
  rw [at0] at a
  have c := HasDerivAt.comp_of_eq φ a ((hasDerivAt_id φ).sub_const φ) (by simp)
  rw [mul_one] at c
  refine c.congr_of_eventuallyEq (Eventually.of_forall fun s => ?_)
  simp only [Function.comp, id]
  congr 1; ext <;> simp

/-- Once the slope in `φ` is below 0 it stays so, and before a place where it is above 0 it is so. -/
lemma sign_on (h : ∀ row ∈ rows, row.Legal) {b : ℝ} (hb : 0 < b) {φ ψ : ℝ} (hle : φ ≤ ψ) : (slope (value rows) (b, φ) (0, 1) < 0 → slope (value rows) (b, ψ) (0, 1) < 0) ∧ (0 < slope (value rows) (b, ψ) (0, 1) → 0 < slope (value rows) (b, φ) (0, 1)) := by
  rw [slope_phi h (x := (b, φ)) hb, slope_phi h (x := (b, ψ)) hb]
  have e : ∀ c, (sumRows rows fun row => row.inRate b (exp c / b * b) / (exp c / b)) = rateSum rows b (exp c) / (exp c / b) := fun c => by
    rw [div_mul_cancel₀ _ hb.ne']
    unfold sumRows rateSum sumRows; simp only [div_eq_mul_inv]; rw [List.sum_map_mul_right]
  have pos : ∀ c, 0 < exp c / b := fun c => div_pos (exp_pos c) hb
  have a := slope_anti h hb (pos φ) (show exp φ / b ≤ exp ψ / b from div_le_div_of_nonneg_right (exp_le_exp.mpr hle) hb.le)
  rw [e, e] at a
  constructor
  · intro k
    have := a.trans_lt (div_neg_of_neg_of_pos k (pos φ))
    exact (div_neg_iff.mp this).elim (fun c => absurd c.2 (not_lt.mpr (pos ψ).le)) fun c => c.1
  · intro k
    have := (div_pos k (pos ψ)).trans_le a
    exact (div_pos_iff_of_pos_right (pos φ)).mp this

/-- **The test is right.** -/
lemma test_right (h : ∀ row ∈ rows, row.Legal) {u v : ℝ} (hu : 0 < u) {p : ℝ × ℝ} (ht : Test rows u v p) :
    0 < p.1 ∧ ∀ b ∈ Icc u v, ∀ φ, value rows (b, φ) ≤ value rows p ∧ (value rows (b, φ) = value rows p → (b, φ) = p) := by
  obtain ⟨φ₀, φ₁, f, c, ρ, s, f0, signs, -, hs, ⟨least, -⟩, ask, lam, hp, flat⟩ := ht
  have near := weibullAny_look ask hs least.1 lam
  obtain ⟨ps, hps, ⟨k1, k2, -, k4, k5⟩, -⟩ := weibullAny_near_enough near
  have e : p = ps := k2 p hp flat
  subst e
  have box : ∀ b ∈ Icc u v, ∀ φ, |φ - (φ₀ + φ₁ * (b - (u + v) / 2))| ≤ f → value rows (b, φ) ≤ value rows p ∧ (value rows (b, φ) = value rows p → (b, φ) = p) := fun b hb φ hφ => by
    have m : (b, φ) ∈ Ball (value rows) ((u + v) / 2, c) ρ := least.2 b hb φ hφ
    refine ⟨k4 _ m, fun e => ?_⟩
    refine k5.eq_of_isMaxOn (fun y hy => ?_) (fun y hy => k4 y hy) m hp
    have := k4 y hy; rw [← e] at this; exact this
  refine ⟨ask.in_shapes hp, fun b hb φ => ?_⟩
  have b0 : 0 < b := hu.trans_le hb.1
  obtain ⟨s1, s2⟩ := signs b hb
  set L := φ₀ + φ₁ * (b - (u + v) / 2)
  rcases le_or_gt |φ - L| f with k | k
  · exact box b hb φ k
  · -- beyond the box the value falls away from it
    rcases lt_abs.mp k with j | j
    · have m := box b hb (L + f) (by rw [add_sub_cancel_left, abs_of_nonneg f0])
      have anti : AntitoneOn (fun φ => value rows (b, φ)) (Ici (L + f)) :=
        antitoneOn_of_hasDerivWithinAt_nonpos (convex_Ici _) (fun φ _ => (value_phi h b0 φ).continuousAt.continuousWithinAt) (fun φ _ => (value_phi h b0 φ).hasDerivWithinAt)
          fun φ hφ => ((sign_on h b0 (interior_subset hφ)).1 s1).le
      have le := anti (mem_Ici.mpr le_rfl) (mem_Ici.mpr (show L + f ≤ φ by linarith)) (by linarith)
      refine ⟨le.trans m.1, fun e => ?_⟩
      have := m.2 (le_antisymm m.1 (by rw [← e]; exact le))
      rw [this, flat] at s1; exact absurd s1 (by simp)
    · have m := box b hb (L - f) (by rw [sub_sub_cancel_left, abs_neg, abs_of_nonneg f0])
      have mono : MonotoneOn (fun φ => value rows (b, φ)) (Iic (L - f)) :=
        monotoneOn_of_hasDerivWithinAt_nonneg (convex_Iic _) (fun φ _ => (value_phi h b0 φ).continuousAt.continuousWithinAt) (fun φ _ => (value_phi h b0 φ).hasDerivWithinAt)
          fun φ hφ => ((sign_on h b0 (interior_subset hφ)).2 s2).le
      have le := mono (mem_Iic.mpr (show φ ≤ L - f by linarith)) (mem_Iic.mpr le_rfl) (by linarith)
      refine ⟨le.trans m.1, fun e => ?_⟩
      have := m.2 (le_antisymm m.1 (by rw [← e]; exact le))
      rw [this, flat] at s2; exact absurd s2 (by simp)

lemma tools (h : ∀ row ∈ rows, row.Legal) {C : ℝ → ℝ → ℝ} {below above : ℝ → ℝ} (hC : Ceilings rows C below above) : Tools (value rows) C below above (Test rows) where
  piece := hC.piece
  low := hC.low
  high := hC.high
  test _ _ _ hu _ ht := test_right h hu ht

/-! ## Small pieces pass -/

/-- A row that says nothing adds nothing. -/
lemma silent_zero {row : Row} (hs : ¬row.Says) (h : row.Legal) (b k : ℝ) : row.valueAt b k = 0 := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | failedAt x => exact absurd trivial hs
  | running x =>
    have e : l = x := le_antisymm h.2.2.1 (not_lt.mp hs)
    simp [Row.valueAt, Row.exact, Row.aliveAt, Row.goneBy, e, hazSize]
  | failedBy x =>
    have e : (x : WithTop ℝ) = r := le_antisymm h.2.2.2 (not_lt.mp hs)
    simp [Row.valueAt, Row.exact, Row.aliveAt, Row.goneBy, ← e, hazSize]
  | failedBetween a c =>
    have hs := not_or.mp hs
    have e1 : l = a := le_antisymm h.2.2.1 (not_lt.mp hs.1)
    have e2 : (c : WithTop ℝ) = r := le_antisymm h.2.2.2.2 (not_lt.mp hs.2)
    simp [Row.valueAt, Row.exact, Row.aliveAt, Row.goneBy, e1, ← e2, hazSize]

/-- Where `J` is positive definite some row says something. -/
lemma some_says (h : ∀ row ∈ rows, row.Legal) {x : ℝ × ℝ} (hJ : ∀ v, v ≠ 0 → 0 < -bend (value rows) x v v) : ∃ row ∈ rows, row.Says := by
  by_contra hc
  push Not at hc
  have e : value rows = fun _ => 0 := by
    funext y
    unfold value
    rw [sumRows_congr (G := fun _ => 0) fun row hr => silent_zero (hc row hr) (h row hr) _ _]
    simp [sumRows]
  have := hJ (1, 0) (by simp)
  rw [e] at this
  simp [bend] at this

/-- Lengths near a place are at most a constant times those of the numbers. -/
lemma len_bound (h : ∀ row ∈ rows, row.Legal) {ps : ℝ × ℝ} (hps : ps ∈ Shapes) : ∃ c, 0 < c ∧ ∀ᶠ x in 𝓝 ps, ∀ w, len (value rows) x w ≤ c * ‖w‖ := by
  obtain ⟨c1, c2, c3, -⟩ := entries_cont h hps
  have cont := ((c1.abs.add (continuousAt_const (y := (2 : ℝ)) |>.mul c2.abs)).add c3.abs)
  set N := |jbb rows ps| + 2 * |jbf rows ps| + |jff rows ps| + 1
  have N0 : 0 < N := by positivity
  refine ⟨√N, sqrt_pos.mpr N0, ?_⟩
  filter_upwards [cont.eventually (gt_mem_nhds (lt_add_one _)), shapes_open.mem_nhds hps] with x hx xs w
  have w1 : |w.1| ≤ ‖w‖ := norm_fst_le w
  have w2 : |w.2| ≤ ‖w‖ := norm_snd_le w
  have k : -bend (value rows) x w w ≤ N * ‖w‖ ^ 2 := by
    rw [form_entries h xs]
    have a1 : jbb rows x * w.1 ^ 2 ≤ |jbb rows x| * ‖w‖ ^ 2 := by
      rw [← sq_abs w.1]; exact mul_le_mul (le_abs_self _) (pow_le_pow_left₀ (abs_nonneg _) w1 2) (by positivity) (abs_nonneg _)
    have a3 : jff rows x * w.2 ^ 2 ≤ |jff rows x| * ‖w‖ ^ 2 := by
      rw [← sq_abs w.2]; exact mul_le_mul (le_abs_self _) (pow_le_pow_left₀ (abs_nonneg _) w2 2) (by positivity) (abs_nonneg _)
    have a2 : 2 * jbf rows x * w.1 * w.2 ≤ 2 * |jbf rows x| * ‖w‖ ^ 2 := by
      have b : |w.1| * |w.2| ≤ ‖w‖ * ‖w‖ := mul_le_mul w1 w2 (abs_nonneg _) (norm_nonneg _)
      have b2 := mul_le_mul_of_nonneg_left b (abs_nonneg (jbf rows x))
      have b3 : jbf rows x * (w.1 * w.2) ≤ |jbf rows x| * (|w.1| * |w.2|) := by rw [← abs_mul, ← abs_mul]; exact le_abs_self _
      linarith
    have := mul_le_mul_of_nonneg_right hx.le (sq_nonneg ‖w‖)
    change (|jbb rows x| + 2 * |jbf rows x| + |jff rows x|) * ‖w‖ ^ 2 ≤ N * ‖w‖ ^ 2 at this
    linarith
  unfold len size
  refine sqrt_le_iff.mpr ⟨by positivity, ?_⟩
  rw [mul_pow, sq_sqrt N0.le]; exact k

/-- **Pieces next to a best shape pass the second test.** `K` is the curve. -/
lemma near_best (h : ∀ row ∈ rows, row.Legal) {K : ℝ → ℝ} (hK : ∀ b, 0 < b → rateSum rows b (exp (K b)) = 0) {b0 : ℝ} (hb : 0 < b0) (h0 : slope (value rows) (b0, K b0) = 0) (hJ : ∀ v, v ≠ 0 → 0 < -bend (value rows) (b0, K b0) v v) :
    ∃ δ, 0 < δ ∧ ∀ u v, 0 < u → u < v → |u - b0| < δ → |v - b0| < δ → ∃ p, Test rows u v p := by
  have hs := some_says h hJ
  obtain ⟨ρ₁, ρ0, pass⟩ := weibullAny_passes h (ps := (b0, K b0)) hb h0 hJ
  obtain ⟨c, c0, bound⟩ := len_bound h (ps := (b0, K b0)) hb
  have cont : ContinuousAt K b0 := (curve_continuous h hs (I := Ioi 0) (fun _ hb => hb) (fun b hb => hK b hb)).continuousAt (isOpen_Ioi.mem_nhds hb)
  have path : ContinuousAt (fun b => (b, K b)) b0 := continuousAt_id.prodMk cont
  set f := ρ₁ / c with hf
  have f0 : 0 < f := div_pos ρ0 c0
  have ev := (path.eventually (pass.and bound)).and ((cont.eventually (Metric.ball_mem_nhds _ (half_pos f0))))
  obtain ⟨δ, δ0, hδ⟩ := Metric.eventually_nhds_iff.mp ev
  refine ⟨min δ (f / 2), lt_min δ0 (by positivity), fun u v hu huv k1 k2 => ?_⟩
  have on : ∀ b ∈ Icc u v, |b - b0| < min δ (f / 2) := fun b hb => by
    rw [abs_lt] at k1 k2 ⊢; constructor <;> linarith [hb.1, hb.2]
  have mid : (u + v) / 2 ∈ Icc u v := ⟨by linarith, by linarith⟩
  set m := (u + v) / 2 with hm
  have m0 : 0 < m := hu.trans_le mid.1
  obtain ⟨⟨⟨s, hs1, hs2, hs3, -⟩, hlen⟩, hKm⟩ := hδ (show dist m b0 < δ from (on m mid).trans_le (min_le_left _ _))
  rw [Real.dist_eq] at hKm
  have curve : ∀ b ∈ Icc u v, |K b - K m| < f := fun b hb => by
    have a := (hδ (show dist b b0 < δ from (on b hb).trans_le (min_le_left _ _))).2
    rw [Real.dist_eq] at a
    rw [abs_lt] at a hKm ⊢; constructor <;> linarith
  -- the box is in the ball of `ρ₁`
  have take : ρ₁ ∈ Takes rows u v (K m) 0 f (K m) s := by
    refine ⟨hs2, fun b hb φ hφ => ?_⟩
    refine (hlen _).trans ?_
    have e : ‖((b, φ) - (m, K m) : ℝ × ℝ)‖ ≤ f := by
      refine max_le ?_ ?_
      · have a := on b hb; have a' := on m mid
        have := min_le_right δ (f / 2)
        show |b - m| ≤ f
        rw [abs_lt] at a a'; rw [abs_le]; constructor <;> linarith
      · rw [zero_mul, add_zero] at hφ; exact hφ
    calc c * ‖((b, φ) - (m, K m) : ℝ × ℝ)‖ ≤ c * f := mul_le_mul_of_nonneg_left e c0.le
      _ = ρ₁ := by rw [hf]; field_simp
  -- the least
  have closed : IsClosed (Takes rows u v (K m) 0 f (K m) s) := by
    have : Takes rows u v (K m) 0 f (K m) s = {r | 2 * len (value rows) (m, K m) s ≤ r} ∩ ⋂ b ∈ Icc u v, ⋂ φ, ⋂ (_ : |φ - (K m + 0 * (b - m))| ≤ f), {r | len (value rows) (m, K m) ((b, φ) - (m, K m)) ≤ r} := by
      ext r; simp only [Takes, mem_ofPred_eq, mem_inter_iff, mem_iInter]
      exact Iff.rfl
    rw [this]
    exact (isClosed_le continuous_const continuous_id).inter (isClosed_biInter fun b _ => isClosed_iInter fun φ => isClosed_iInter fun _ => isClosed_le continuous_const continuous_id)
  have bdd : BddBelow (Takes rows u v (K m) 0 f (K m) s) := ⟨2 * len (value rows) (m, K m) s, fun r hr => hr.1⟩
  have least := closed.isLeast_csInf ⟨_, take⟩ bdd
  set ρ := sInf (Takes rows u v (K m) 0 f (K m) s)
  have le1 : ρ ≤ ρ₁ := least.2 take
  have ask1 := (hs3 ρ₁ ρ0 hs2 le_rfl).1
  have pos : 0 < ρ := by
    have a := least.1.2 u ⟨le_rfl, huv.le⟩ (K m) (by simp [f0.le])
    refine lt_of_lt_of_le (size_pos ask1.product fun c => ?_) a
    have := congrArg Prod.fst c
    simp only [Prod.fst_sub, Prod.fst_zero] at this
    linarith
  obtain ⟨ask, near⟩ := hs3 ρ pos least.1.1 le1
  obtain ⟨p, hp, ⟨flat, -⟩, -⟩ := weibullAny_near_enough near
  refine ⟨p, K m, 0, f, K m, ρ, s, f0.le, fun b hb => ?_, ?_, hs1, least, ask, near.small, hp, flat⟩
  · have b1 : 0 < b := hu.trans_le hb.1
    have r := best_rate h hs b1 (hK b b1)
    have a := abs_lt.mp (curve b hb)
    rw [zero_mul, add_zero, slope_phi h (x := (b, _)) b1, slope_phi h (x := (b, _)) b1]
    exact ⟨r.2.2 _ (by simp only; linarith), r.2.1 _ (by simp only; linarith)⟩
  · show slope (value rows) (m, K m) (0, 1) = 0
    rw [slope_phi h (x := (m, K m)) m0]; exact hK m m0

/-- **What the end needs**, from the page's assumptions. -/
lemma small_pieces (h : ∀ row ∈ rows, row.Legal) {C : ℝ → ℝ → ℝ} (hC : Close rows C) {x : ℝ × ℝ} (hx : x ∈ Shapes) (best : ∀ y ∈ Shapes, value rows y ≤ value rows x)
    (every : ∀ b, 0 < b → ∃ φ, ∀ φ', value rows (b, φ') ≤ value rows (b, φ)) (hJ : ∀ y ∈ Shapes, (∀ z ∈ Shapes, value rows z ≤ value rows y) → ∀ v, v ≠ 0 → 0 < -bend (value rows) y v v) {lo hi : ℝ} (hlo : 0 < lo) :
    ∃ δ, 0 < δ ∧ ∀ u v, lo ≤ u → u < v → v ≤ hi → v - u < δ → C u v < value rows x ∨ ∃ p, Test rows u v p := by
  have hs := some_says h (hJ x hx best)
  -- the curve
  have ex : ∀ b, ∃ φ, 0 < b → (∀ φ', value rows (b, φ') ≤ value rows (b, φ)) := fun b => by
    by_cases hb : 0 < b
    · obtain ⟨φ, k⟩ := every b hb; exact ⟨φ, fun _ => k⟩
    · exact ⟨0, fun c => absurd c hb⟩
  choose K hK using ex
  have root : ∀ b, 0 < b → rateSum rows b (exp (K b)) = 0 := fun b hb => by
    have := IsLocalMax.hasDerivAt_eq_zero (Eventually.of_forall (hK b hb)) (value_phi h hb (K b))
    rwa [slope_phi h (x := (b, K b)) hb] at this
  have cont := curve_continuous h hs (I := Ioi 0) (fun _ hb => hb) (fun b hb => root b hb)
  by_contra hc
  push Not at hc
  choose u v hu huv hv short top none using fun n : ℕ => hc (1 / ((n : ℝ) + 1)) (by positivity)
  obtain ⟨M, hM⟩ := hC lo hi hlo
  choose y hy hy' using fun n => hM (u n) (v n) (hu n) (huv n) (hv n)
  obtain ⟨b0, hb0, φ, mono, lim⟩ := (isCompact_Icc (a := lo) (b := hi)).tendsto_subseq (fun n => ⟨hu n, (huv n).le.trans (hv n)⟩ : ∀ n, u n ∈ Icc lo hi)
  have b1 : 0 < b0 := hlo.trans_le hb0.1
  have z : Tendsto (fun n => 1 / (((φ n : ℕ) : ℝ) + 1)) atTop (𝓝 0) := tendsto_one_div_add_atTop_nhds_zero_nat.comp mono.tendsto_atTop
  have limv : Tendsto (fun n => v (φ n)) atTop (𝓝 b0) := by
    have a : Tendsto (fun n => u (φ n) + 1 / (((φ n : ℕ) : ℝ) + 1)) atTop (𝓝 (b0 + 0)) := lim.add z
    rw [add_zero] at a
    exact tendsto_of_tendsto_of_tendsto_of_le_of_le lim a (fun n => (huv (φ n)).le) fun n => by have := short (φ n); simp only; linarith
  have limy : Tendsto (fun n => (y (φ n)).1) atTop (𝓝 b0) := tendsto_of_tendsto_of_tendsto_of_le_of_le lim limv (fun n => (hy (φ n)).1) fun n => (hy (φ n)).2
  -- the limit is a best shape
  have val : ContinuousAt (fun b => value rows (b, K b)) b0 := by
    have a : ContinuousAt (value rows) (b0, K b0) := (value_smooth h).continuousOn.continuousAt (shapes_open.mem_nhds b1)
    exact ContinuousAt.comp (g := value rows) (f := fun b => (b, K b)) a (continuousAt_id.prodMk (cont.continuousAt (isOpen_Ioi.mem_nhds b1)))
  have lim2 : Tendsto (fun n => value rows ((y (φ n)).1, K (y (φ n)).1) + |M| * (1 / (((φ n : ℕ) : ℝ) + 1)) ^ 2) atTop (𝓝 (value rows (b0, K b0) + |M| * 0 ^ 2)) := (val.tendsto.comp limy).add ((z.pow 2).const_mul _)
  have ge : value rows x ≤ value rows (b0, K b0) := by
    have := ge_of_tendsto' lim2 fun n => by
      have pos : 0 < (y (φ n)).1 := (hlo.trans_le (hu (φ n))).trans_le (hy (φ n)).1
      have a := (top (φ n)).trans (hy' (φ n))
      have b := hK _ pos (y (φ n)).2
      have c : M * (v (φ n) - u (φ n)) ^ 2 ≤ |M| * (1 / (((φ n : ℕ) : ℝ) + 1)) ^ 2 :=
        mul_le_mul (le_abs_self M) (pow_le_pow_left₀ (sub_nonneg.mpr (huv (φ n)).le) (short (φ n)).le 2) (sq_nonneg _) (abs_nonneg M)
      exact a.trans (add_le_add b c)
    simpa using this
  have best0 : ∀ z ∈ Shapes, value rows z ≤ value rows (b0, K b0) := fun z hz => (best z hz).trans ge
  have flat : slope (value rows) (b0, K b0) = 0 := by
    have : IsLocalMax (value rows) (b0, K b0) := by filter_upwards [shapes_open.mem_nhds (show (b0, K b0) ∈ Shapes from b1)] with z hz using best0 z hz
    exact this.fderiv_eq_zero
  obtain ⟨δ, δ0, pass⟩ := near_best h root b1 flat (hJ _ b1 best0)
  have e1 := lim.eventually (Metric.ball_mem_nhds b0 δ0)
  have e2 := limv.eventually (Metric.ball_mem_nhds b0 δ0)
  obtain ⟨n, n1, n2⟩ := (e1.and e2).exists
  obtain ⟨p, hp⟩ := pass _ _ (hlo.trans_le (hu (φ n))) (huv (φ n)) (by simpa [Real.dist_eq] using n1) (by simpa [Real.dist_eq] using n2)
  exact none (φ n) p hp
end

/-- **Theorem 4** of weibull_direct_any.rst, *it is right when it ends*: if nothing is open after the `n`-th turn, the highest of the peaks found is the best Weibull, and every best one is among them. (The peaks are taken as found without an error.) -/
theorem weibullAny_search_right {rows : List Row} (h : ∀ row ∈ rows, row.Legal) {C : ℝ → ℝ → ℝ} {below above : ℝ → ℝ} (hC : Ceilings rows C below above) {S : ℕ → State} (hS : Search (value rows) C below above (Test rows) S) {n : ℕ} (hf : Finished (S n)) :
    (∃ p ∈ (S n).found, p ∈ Shapes ∧ ∀ x ∈ Shapes, value rows x ≤ value rows p) ∧ ∀ x ∈ Shapes, (∀ y ∈ Shapes, value rows y ≤ value rows x) → x ∈ (S n).found :=
  weibullAny_frame_right (tools h hC) hS hf

/-- **Theorem 4** of weibull_direct_any.rst, *it ends*: if the highest value is reached, at `x`; if the ceilings beyond the ends come below it far enough out; if at every shape some `φ` is best; if `J` is positive definite wherever the highest value is reached; and with ceilings of the pieces that are near enough
(`Close`), every search comes to its end. -/
theorem weibullAny_search_ends {rows : List Row} (h : ∀ row ∈ rows, row.Legal) {C : ℝ → ℝ → ℝ} {below above : ℝ → ℝ} (hC : Ceilings rows C below above) (hc : Close rows C) {x : ℝ × ℝ} (hx : x ∈ Shapes) (best : ∀ y ∈ Shapes, value rows y ≤ value rows x)
    (low : ∃ A, 0 < A ∧ ∀ a, 0 < a → a ≤ A → below a < value rows x) (high : ∃ A, ∀ a, A ≤ a → above a < value rows x) (every : ∀ b, 0 < b → ∃ φ, ∀ φ', value rows (b, φ') ≤ value rows (b, φ))
    (hJ : ∀ y ∈ Shapes, (∀ z ∈ Shapes, value rows z ≤ value rows y) → ∀ v, v ≠ 0 → 0 < -bend (value rows) y v v) {S : ℕ → State} (hS : Search (value rows) C below above (Test rows) S) : ∃ n, Finished (S n) :=
  weibullAny_frame_ends (tools h hC) ⟨hx, best, low, high, fun _ _ hlo => small_pieces h hc hx best every hJ hlo⟩ hS

end Surpyval.WeibullAnyWhole

#print axioms Surpyval.WeibullAnyWhole.weibullAny_search_right
#print axioms Surpyval.WeibullAnyWhole.weibullAny_search_ends
