import SurpyvalProofs.SolvedGompertzRight
import SurpyvalProofs.SolvedManyPeaksNewton

/-!
# Theorem 2 of the page on the solved Gompertz: how many looks, and where the best shape is

`docs/proofs/solved_gompertz.rst`. Theorems 2 (a), (b) and 3 of the page on several peaks, for a Gompertz, on any stretch of shapes from `b₀ < B` at whose ends the method stands, 0 in it or not, with the ceilings of Lemma 1.

* `gompertz_looks`: at most `1 + (B - b₀) √(6 C / ε)` looks. `gompertz_looks_peaks`: where the best shapes have a bend, they grow with the log of `1 / ε` only.
* `gompertz_left_near_best`: halved on, what is left comes as near as one likes to the best shapes.
* `gompertz_by_slope`: near a best shape with a bend the slope says how far off a shape is, and how much lower; `gompertz_newton`: Newton's steps that are kept in go to it.
-/

open Real Set Filter Topology

namespace Surpyval.SolvedGompertzRight

open SolvedGompertzRows SolvedGompertzCeiling SolvedGompertzMethod SolvedManyPeaksCeiling SolvedManyPeaksBest SolvedManyPeaksWeibull SolvedManyPeaksLooks SolvedManyPeaksNewton
open SolvedManyPeaksMethod (State mid halves kept Stops)

variable {rows : List Row}

/-- The curve on the stretch, and beyond it one that has every value: the counts of `SolvedManyPeaksLooks.lean` use the stretch only. -/
noncomputable def heldOn (f : ℝ → ℝ) (B x : ℝ) : ℝ := if x ≤ max B 0 then f x else log (x - max B 0)

lemma heldOn_in (f : ℝ → ℝ) {B x : ℝ} (h : x ≤ B) : heldOn f B x = f x := ite_eq_left (h.trans (le_max_left _ _))

lemma heldOn_all (f : ℝ → ℝ) (B V : ℝ) : ∃ x > 0, V = heldOn f B x := by
  have p := exp_pos V
  have m := le_max_right B 0
  refine ⟨max B 0 + exp V, by linarith, ?_⟩
  unfold heldOn
  rw [ite_eq_right (by linarith), add_sub_cancel_left, log_exp]

/-- Rounds of the method on a stretch at whose ends it stands: the ceilings beyond them are never above `H + ε`. -/
structure Stood (f : ℝ → ℝ) (U : ℝ → ℝ → ℝ) (E₀ E₁ : ℝ → EReal) (ε b₀ B L : ℝ) (s : ℕ → State) (K : ℕ) : Prop where
  lo : (s 0).lo = b₀
  hi : (s 0).hi = B
  one : (s 0).pieces = [(b₀, B)]
  low : (s 0).H ≤ L
  goes : ∀ k < K, Goes f U E₀ E₁ ε (s k) (s (k + 1))
  end₀ : ∀ k < K, E₀ b₀ ≤ (((s (k + 1)).H + ε : ℝ) : EReal)
  end₁ : ∀ k < K, E₁ B ≤ (((s (k + 1)).H + ε : ℝ) : EReal)

lemma Stood.rounds {f : ℝ → ℝ} {U : ℝ → ℝ → ℝ} {E₀ E₁ : ℝ → EReal} {ε b₀ B L : ℝ} {s : ℕ → State} {K : ℕ} (hab : b₀ < B) (h : Stood f U E₀ E₁ ε b₀ B L s K) (hL : ∀ b, f b ≤ L) :
    Rounds (heldOn f B) U b₀ B L s K ∧ ∀ k < K, ∃ p ∈ kept U (s k) (s (k + 1)).H, (s (k + 1)).H + ε < U p.1 p.2 := by
  have ends : ∀ k ≤ K, (s k).lo = b₀ ∧ (s k).hi = B ∧ (s k).H ≤ L ∧ ∀ p ∈ (s k).pieces, b₀ ≤ p.1 ∧ p.1 < p.2 ∧ p.2 ≤ B := by
    intro k
    induction k with
    | zero => exact fun _ => ⟨h.lo, h.hi, h.low, fun p hp => by rw [h.one, List.mem_singleton] at hp; subst hp; exact ⟨le_rfl, hab, le_rfl⟩⟩
    | succ k ih =>
      intro hk
      obtain ⟨i₀, i₁, i₂, i₃⟩ := ih (Nat.le_of_succ_le hk)
      have e₀ := h.end₀ k hk
      have e₁ := h.end₁ k hk
      obtain ⟨H', hl, -, e⟩ := h.goes k hk
      rw [e] at e₀ e₁ ⊢
      have n₀ : ¬((H' + ε : ℝ) : EReal) < E₀ (s k).lo := by rw [i₀]; exact not_lt.mpr e₀
      have n₁ : ¬((H' + ε : ℝ) : EReal) < E₁ (s k).hi := by rw [i₁]; exact not_lt.mpr e₁
      refine ⟨by simp only [next, ite_eq_right n₀]; exact i₀, by simp only [next, ite_eq_right n₁]; exact i₁, looked_low hL i₂ hl, fun q hq => ?_⟩
      rcases mem_next hq with ⟨hE, -⟩ | ⟨hE, -⟩ | ⟨p, hp, hq⟩
      · exact absurd hE n₀
      · exact absurd hE n₁
      · obtain ⟨j₀, j₁, j₂⟩ := i₃ p (SolvedManyPeaksMethod.mem_kept.mp hp).1
        obtain ⟨l₀, l₁, l₂, -⟩ := SolvedManyPeaksMethod.mem_halves j₁ hq
        exact ⟨j₀.trans l₀, l₁, l₂.trans j₂⟩
  refine ⟨⟨h.lo, h.hi, h.one, fun k hk => (ends k hk).2.2.1, fun k hk => ?_⟩, fun k hk => ?_⟩
  all_goals
    obtain ⟨i₀, i₁, -, i₃⟩ := ends k hk.le
    have e₀ := h.end₀ k hk
    have e₁ := h.end₁ k hk
    obtain ⟨H', hl, hno, e⟩ := h.goes k hk
    rw [e] at e₀ e₁ ⊢
    have n₀ : ¬((H' + ε : ℝ) : EReal) < E₀ (s k).lo := by rw [i₀]; exact not_lt.mpr e₀
    have n₁ : ¬((H' + ε : ℝ) : EReal) < E₁ (s k).hi := by rw [i₁]; exact not_lt.mpr e₁
  · refine ⟨H', ⟨hl.rises, fun p hp => ?_, Or.inr (heldOn_all f B H')⟩, rfl, by simp only [next, ite_eq_right n₀], by simp only [next, ite_eq_right n₁], by simp only [next, ite_eq_right n₀, ite_eq_right n₁, List.nil_append]⟩
    obtain ⟨-, j₁, j₂⟩ := i₃ p hp
    rw [heldOn_in f (show mid p ≤ B by unfold mid; linarith)]; exact hl.seen p hp
  · by_contra hall
    push Not at hall
    exact hno ⟨not_lt.mp n₀, not_lt.mp n₁, fun p hp => hall p hp⟩

variable {b₀ B C ε L b : ℝ} {d : ℝ → ℝ} {E₀ E₁ : ℝ → EReal} {s : ℕ → State} {K : ℕ}

/-- What Lemma 1 gives on a stretch (`near_tangent_gomp`): `C`, and the slope `d` at each shape. -/
structure GLemma1 (rows : List Row) (b₀ B C : ℝ) (d : ℝ → ℝ) : Prop where
  nonneg : 0 ≤ C
  near : ∀ m ∈ Icc b₀ B, ∀ b ∈ Icc b₀ B, |gHighest rows b - (gHighest rows m + d m * (b - m))| ≤ C / 2 * (b - m) ^ 2

/-- There are such numbers for any rows with (D), on any stretch. -/
theorem gomp_lemma1 (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) (b₀ B : ℝ) : ∃ C d, GLemma1 rows b₀ B C d := by
  obtain ⟨C, hC, t, -, hf⟩ := near_tangent_gomp h hD b₀ B
  exact ⟨C, _, hC, hf⟩

lemma held_order (hl : GLemma1 rows b₀ B C d) (hb : b₀ < b ∧ b < B) (htop : gHighest rows b = L) (hL : ∀ x, gHighest rows x ≤ L) (w : ℝ) :
    SecondOrder (heldOn (gHighest rows) B) (ceiling (gHighest rows) d C) b₀ B w C L b := by
  have S := second_order_of hl.near hl.nonneg hb htop (fun x _ => hL x) w
  have e : ∀ {x}, x ≤ B → heldOn (gHighest rows) B x = gHighest rows x := fun h => heldOn_in _ h
  exact ⟨S.smooth.congr fun x hx => e hx.2, fun x y c hx hxy hy h₀ h₁ => by rw [e (h₁.trans hy)]; exact S.above x y c hx hxy hy h₀ h₁,
    fun x y M hx hxy hy hw hM => S.tight x y M hx hxy hy hw fun c h₀ h₁ => by rw [← e (h₁.trans hy)]; exact hM c h₀ h₁, fun x h₀ h₁ hw => by rw [e h₁]; exact S.falls x h₀ h₁ hw,
    S.inside, by rw [e hb.2.le]; exact S.best, fun x h₀ h₁ => by rw [e h₁]; exact S.high x h₀ h₁⟩

/-- **Theorem 2 of solved_gompertz.rst, the number of looks**: on the stretch at which the ends stand, `K` rounds after which the method goes on, and the looks of the next, are at most `1 + (B - b₀) √(6 C / ε)` looks. -/
theorem gompertz_looks (hl : GLemma1 rows b₀ B C d) (hε : 0 < ε) (hL : ∀ x, gHighest rows x ≤ L) (hb : b₀ < b ∧ b < B) (htop : gHighest rows b = L)
    (h : Stood (gHighest rows) (ceiling (gHighest rows) d C) E₀ E₁ ε b₀ B L s K) : ∑ k ∈ Finset.range (K + 1), ((s k).pieces.length : ℝ) ≤ 1 + (B - b₀) * √(6 * C / ε) := by
  have hab := hb.1.trans hb.2
  obtain ⟨hr, hgo⟩ := h.rounds hab hL
  have key : ∀ w > 0, ∑ k ∈ Finset.range (K + 1), ((s k).pieces.length : ℝ) ≤ 1 + 2 * (B - b₀) / w + (B - b₀) * √(6 * C / ε) :=
    fun w hw => halved_looks hr (held_order hl hb htop hL w) hw hl.nonneg hε hgo
  have lim : Tendsto (fun w : ℝ => 1 + 2 * (B - b₀) / w + (B - b₀) * √(6 * C / ε)) atTop (𝓝 (1 + 0 + (B - b₀) * √(6 * C / ε))) :=
    ((tendsto_const_nhds.add (tendsto_const_nhds.div_atTop tendsto_id))).add tendsto_const_nhds
  have := ge_of_tendsto lim ((eventually_gt_atTop 0).mono key)
  linarith

/-- **Theorem 2, the looks where the best shapes have a bend**: they are had at the shapes `tops` only, each with a bend of at least `c` down to the distance `r`, and all else is lower by `η`. -/
theorem gompertz_looks_peaks (hl : GLemma1 rows b₀ B C d) {η c r : ℝ} (hε : 0 < ε) (hεη : ε ≤ η) (hc : 0 < c) (hL : ∀ x, gHighest rows x ≤ L) (hb : b₀ < b ∧ b < B) (htop : gHighest rows b = L) (tops : Finset ℝ)
    (hnear : ∀ t ∈ tops, ∀ x, b₀ ≤ x → x ≤ B → |x - t| ≤ r → gHighest rows x ≤ L - c / 2 * (x - t) ^ 2) (hfar : ∀ x, b₀ ≤ x → x ≤ B → (∀ t ∈ tops, r < |x - t|) → gHighest rows x ≤ L - η)
    (h : Stood (gHighest rows) (ceiling (gHighest rows) d C) E₀ E₁ ε b₀ B L s K) :
    ∑ k ∈ Finset.range (K + 1), ((s k).pieces.length : ℝ) ≤ 1 + (B - b₀) * √(6 * C / η) + 2 * tops.card * (√(3 * C / c) + 3) * (1 + 1 / 2 * Real.logb 2 (η / ε)) := by
  have hab := hb.1.trans hb.2
  obtain ⟨hr, hgo⟩ := h.rounds hab hL
  have key : ∀ w > 0, ∑ k ∈ Finset.range (K + 1), ((s k).pieces.length : ℝ) ≤ 1 + 2 * (B - b₀) / w + (B - b₀) * √(6 * C / η) + 2 * tops.card * (√(3 * C / c) + 3) * (1 + 1 / 2 * Real.logb 2 (η / ε)) :=
    fun w hw => halved_looks_peaks hr (held_order hl hb htop hL w) hw hl.nonneg hε hεη hc tops (fun t ht x h₀ h₁ hx => by rw [heldOn_in _ h₁]; exact hnear t ht x h₀ h₁ hx)
      (fun x h₀ h₁ hx => by rw [heldOn_in _ h₁]; exact hfar x h₀ h₁ hx) hgo
  have lim : Tendsto (fun w : ℝ => 1 + 2 * (B - b₀) / w + (B - b₀) * √(6 * C / η) + 2 * tops.card * (√(3 * C / c) + 3) * (1 + 1 / 2 * Real.logb 2 (η / ε))) atTop
      (𝓝 (1 + 0 + (B - b₀) * √(6 * C / η) + 2 * tops.card * (√(3 * C / c) + 3) * (1 + 1 / 2 * Real.logb 2 (η / ε)))) :=
    ((tendsto_const_nhds.add (tendsto_const_nhds.div_atTop tendsto_id)).add tendsto_const_nhds).add tendsto_const_nhds
  have := ge_of_tendsto lim ((eventually_gt_atTop 0).mono key)
  linarith

/-- **Theorem 2, where the best shape is**: halve on between ends that stand. Then all that is left comes as near as one likes to the shapes with the highest value; and if there is one, it is in a piece left and all pieces left are about it. -/
theorem gompertz_left_near_best (hl : GLemma1 rows b₀ B C d) (hL : ∀ x, gHighest rows x ≤ L) (hb : b₀ < b ∧ b < B) (htop : gHighest rows b = L) (hε : ∀ K, ∃ ε, Stood (gHighest rows) (ceiling (gHighest rows) d C) E₀ E₁ ε b₀ B L s K) {δ : ℝ} (hδ : 0 < δ) :
    (∃ N, ∀ k ≥ N, ∀ p ∈ kept (ceiling (gHighest rows) d C) (s k) (s (k + 1)).H, ∀ x, p.1 ≤ x → x ≤ p.2 → ∃ y, b₀ ≤ y ∧ y ≤ B ∧ gHighest rows y = L ∧ |x - y| < δ) ∧
    ((∀ y, b₀ ≤ y → y ≤ B → gHighest rows y = L → y = b) → ∃ N, ∀ k ≥ N, (∀ p ∈ kept (ceiling (gHighest rows) d C) (s k) (s (k + 1)).H, b - δ < p.1 ∧ p.2 < b + δ) ∧
        ∃ p ∈ kept (ceiling (gHighest rows) d C) (s k) (s (k + 1)).H, p.1 ≤ b ∧ b ≤ p.2) := by
  have hab := hb.1.trans hb.2
  have hr : ∀ K, Rounds (heldOn (gHighest rows) B) (ceiling (gHighest rows) d C) b₀ B L s K := fun K => by obtain ⟨ε, h⟩ := hε K; exact (h.rounds hab hL).1
  have hs := held_order hl hb htop hL 1
  constructor
  · obtain ⟨N, hN⟩ := left_near_best hr hs one_pos hl.nonneg hδ
    refine ⟨N, fun k hk p hp x h₀ h₁ => ?_⟩
    obtain ⟨y, y₀, y₁, y₂, y₃⟩ := hN k hk p hp x h₀ h₁
    exact ⟨y, y₀, y₁, by rwa [heldOn_in _ y₁] at y₂, y₃⟩
  · intro one
    exact left_near_one_best hr hs one_pos hl.nonneg (fun y y₀ y₁ e => one y y₀ y₁ (by rwa [heldOn_in _ y₁] at e)) hδ

/-- **Theorem 2, how far off**: on a stretch about a best shape `t` on which the second slope of `ℓ*` is at most `-c`, the slope at a shape says how far off it is, and how much lower. -/
theorem gompertz_by_slope {I : Set ℝ} (hI : Convex ℝ I) {g g' : ℝ → ℝ} (df : ∀ x ∈ I, HasDerivAt (gHighest rows) (g x) x) (dg : ∀ x ∈ I, HasDerivAt g (g' x) x) {c t x : ℝ} (hc : 0 < c) (bend : ∀ x ∈ I, g' x ≤ -c) (ht : t ∈ I) (hx : x ∈ I)
    (hio : I ∈ 𝓝 t) (best : ∀ y ∈ I, gHighest rows y ≤ gHighest rows t) : g t = 0 ∧ |x - t| ≤ |g x| / c ∧ 0 ≤ gHighest rows t - gHighest rows x ∧ gHighest rows t - gHighest rows x ≤ g x ^ 2 / (2 * c) := by
  have top : g t = 0 := (show IsLocalMax (gHighest rows) t from Filter.mem_of_superset hio best).hasDerivAt_eq_zero (df t ht)
  exact ⟨top, off_by_slope hI df dg hc bend ht hx top⟩

/-- **Theorem 2, Newton's steps**: on such a stretch, each step replaced by the middle where it would leave what is left, they go to the best shape, and what is left is at least halved in each. -/
theorem gompertz_newton {u v : ℝ} {g g' : ℝ → ℝ} (dg : ∀ x ∈ Icc u v, HasDerivAt g (g' x) x) (bend : ∀ x ∈ Icc u v, g' x < 0) {t : ℝ} (ht : t ∈ Icc u v) (top : g t = 0) (y : ℝ) :
    let p := fun n => (step g g')^[n] ((u, v), y)
    (∀ n, t ∈ Icc (p n).1.1 (p n).1.2 ∧ (p n).1.2 - (p n).1.1 ≤ (v - u) / 2 ^ n) ∧ Tendsto (fun n => (p n).1.1) atTop (𝓝 t) ∧ Tendsto (fun n => (p n).1.2) atTop (𝓝 t) ∧ Tendsto (fun n => (p n).2) atTop (𝓝 t) := by
  have anti : StrictAntiOn g (Icc u v) := strictAntiOn_of_deriv_neg (convex_Icc u v) (fun x hx => (dg x hx).continuousAt.continuousWithinAt) fun x hx => by
    rw [(dg x (interior_subset hx)).deriv]; exact bend x (interior_subset hx)
  refine newton_arrives ht (fun x hx => ⟨fun h0 => ?_, fun h0 => ?_⟩) y
  · rw [← top] at h0; exact (anti.le_iff_ge ht hx).mp h0
  · rw [← top] at h0; exact ((anti.lt_iff_gt hx ht).mp h0).le

end Surpyval.SolvedGompertzRight

#print axioms Surpyval.SolvedGompertzRight.gomp_lemma1
#print axioms Surpyval.SolvedGompertzRight.gompertz_looks
#print axioms Surpyval.SolvedGompertzRight.gompertz_looks_peaks
#print axioms Surpyval.SolvedGompertzRight.gompertz_left_near_best
#print axioms Surpyval.SolvedGompertzRight.gompertz_by_slope
#print axioms Surpyval.SolvedGompertzRight.gompertz_newton
