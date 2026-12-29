import SurpyvalProofs.CountsSoft

/-!
# The NegativeBinomial from the Poisson to `r = 1`

Part (i) of the proof of **Theorem 15a** of `docs/proofs/counts.rst`, in `θ = 1 / r` on a range `[θ₀, θ₁]` within `[0, 1]`, at a mean between `m₀` and `m₁`.

* `Falling f`, `past_start`: where `f (y + 1) / f y` does not rise, `y - s` given `y ≥ s` is no more likely to be large than `y` is; also with the counts cut off at some `b`.
* `thetaBend`: the page's `K` of (i).
* `theta_convex`: the log-likelihood with `K θ² / 2` added is convex.
-/

open Real Set Filter Topology

namespace Surpyval.CountsThetaBend

open CountsDefinitions CountsOneNumber CountsLaws CountsRowBend CountsSoft

/-! ## Counts past a start -/

/-- `f (y + 1) / f y` does not rise with `y`. -/
def Falling (f : ℕ → ℝ) : Prop := ∀ y z, y ≤ z → f (z + 1) * f y ≤ f (y + 1) * f z

variable {f : ℕ → ℝ}

lemma falling_pair (h : Falling f) (pos : ∀ y, 0 < f y) {l k : ℕ} (hlk : l ≤ k) (s : ℕ) : f (s + k) * f l ≤ f (s + l) * f k := by
  induction s with
  | zero => simp [mul_comm]
  | succ s ih =>
    have h1 := h (s + l) (s + k) (by omega)
    have h2 := mul_le_mul h1 ih (mul_pos (pos _) (pos _)).le (mul_pos (pos _) (pos _)).le
    have p := mul_pos (pos (s + k)) (pos (s + l))
    rw [show s + 1 + k = s + k + 1 by ring, show s + 1 + l = s + l + 1 by ring]
    refine le_of_mul_le_mul_right ?_ p
    linarith

/-- The share of the counts from `s` to `b` that are above `s + i` is at most the chance to be above `i`. -/
lemma share_past (h : Falling f) (hf : Law f) {s b : ℕ} (hsb : s ≤ b) (i : ℕ) : ∑ y ∈ Finset.Icc (s + i + 1) b, f y ≤ (∑ y ∈ Finset.Icc s b, f y) * chance f (i + 1) ⊤ := by
  rcases lt_or_ge b (s + i + 1) with hb | hb
  · rw [Finset.Icc_eq_empty (by omega), Finset.sum_empty]
    exact mul_nonneg (Finset.sum_nonneg fun y _ => (hf.pos y).le) (hf.chance_pos le_top).le
  -- the parts of the two sums
  set n := b - s with hn
  have e1 : ∑ y ∈ Finset.Icc (s + i + 1) b, f y = ∑ k ∈ Finset.Icc (i + 1) n, f (s + k) := by
    refine (Finset.sum_bij (fun k _ => s + k) (fun k hk => ?_) (fun a _ c _ h => by omega) (fun y hy => ?_) fun k _ => rfl).symm
    · simp only [Finset.mem_Icc] at hk ⊢; omega
    · simp only [Finset.mem_Icc] at hy; exact ⟨y - s, by simp only [Finset.mem_Icc]; omega, by omega⟩
  have e2 : ∑ y ∈ Finset.Icc s b, f y = ∑ l ∈ Finset.range (i + 1), f (s + l) + ∑ k ∈ Finset.Icc (i + 1) n, f (s + k) := by
    have : Finset.range (n + 1) = Finset.range (i + 1) ∪ Finset.Icc (i + 1) n := by ext; simp; omega
    rw [← Finset.sum_union (Finset.disjoint_left.2 fun x hx hy => by simp at hx hy; omega), ← this]
    refine (Finset.sum_bij (fun k _ => s + k) (fun k hk => ?_) (fun a _ c _ h => by omega) (fun y hy => ?_) fun k _ => rfl).symm
    · simp only [Finset.mem_Icc, Finset.mem_range] at hk ⊢; omega
    · simp only [Finset.mem_Icc] at hy; exact ⟨y - s, by simp only [Finset.mem_range]; omega, by omega⟩
  have cross : (∑ k ∈ Finset.Icc (i + 1) n, f (s + k)) * ∑ l ∈ Finset.range (i + 1), f l ≤ (∑ l ∈ Finset.range (i + 1), f (s + l)) * ∑ k ∈ Finset.Icc (i + 1) n, f k := by
    rw [Finset.sum_mul_sum, Finset.sum_mul_sum, Finset.sum_comm]
    refine Finset.sum_le_sum fun l hl => Finset.sum_le_sum fun k hk => falling_pair h hf.pos ?_ s
    simp only [Finset.mem_Icc, Finset.mem_range] at hl hk; omega
  have rest : ∑ k ∈ Finset.Icc (i + 1) n, f k ≤ 1 - ∑ l ∈ Finset.range (i + 1), f l := by
    have := hf.sum_lt (Finset.range (i + 1) ∪ Finset.Icc (i + 1) n)
    rw [Finset.sum_union (Finset.disjoint_left.2 fun x hx hy => by simp at hx hy; omega)] at this
    linarith
  rw [chance_top, e1, e2]
  have B0 : 0 ≤ ∑ l ∈ Finset.range (i + 1), f (s + l) := Finset.sum_nonneg fun y _ => (hf.pos _).le
  nlinarith [mul_le_mul_of_nonneg_left rest B0]

/-- Means of rising functions of `y - s`, over the counts from `s` to `b`, are at most those of `y` over all counts. -/
theorem past_start (h : Falling f) (hf : Law f) {s b : ℕ} (hsb : s ≤ b) {t U : ℕ → ℝ} (ht : ∀ i, 0 ≤ t i) (hU : ∀ y, ∑ i ∈ Finset.range y, t i ≤ U y) {V : ℝ} (hV : HasSum (fun y => U y * f y) V) :
    ∑ y ∈ Finset.Icc s b, f y * ∑ i ∈ Finset.range (y - s), t i ≤ V * ∑ y ∈ Finset.Icc s b, f y := by
  have S0 : 0 ≤ ∑ y ∈ Finset.Icc s b, f y := Finset.sum_nonneg fun y _ => (hf.pos y).le
  -- in the other order
  have e : ∑ y ∈ Finset.Icc s b, f y * ∑ i ∈ Finset.range (y - s), t i = ∑ i ∈ Finset.range (b - s), t i * ∑ y ∈ Finset.Icc (s + i + 1) b, f y := by
    simp only [Finset.mul_sum]
    rw [Finset.sum_comm' (t' := Finset.range (b - s)) (s' := fun i => Finset.Icc (s + i + 1) b) fun y i => by simp only [Finset.mem_Icc, Finset.mem_range]; omega]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun y _ => mul_comm _ _
  rw [e]
  have h1 : ∑ i ∈ Finset.range (b - s), t i * chance f (i + 1) ⊤ ≤ V := by
    have each : ∀ i, HasSum (fun y => if i < y then t i * f y else 0) (t i * chance f (i + 1) ⊤) := fun i => by
      have h2 := (chance_tail' hf (i + 1)).mul_left (t i)
      refine (hasSum_nat_add_iff' (i + 1)).1 ?_
      have z : ∑ y ∈ Finset.range (i + 1), (if i < y then t i * f y else 0) = 0 := Finset.sum_eq_zero fun y hy => by
        rw [ite_eq_right (by simp at hy; omega)]
      rw [z, sub_zero]
      refine h2.congr_fun fun y => ?_
      rw [ite_eq_left (by omega)]
    refine hasSum_le (fun y => ?_) (hasSum_sum fun i (_ : i ∈ Finset.range (b - s)) => each i) hV
    have h3 : ∑ i ∈ Finset.range (b - s), (if i < y then t i * f y else 0) ≤ (∑ i ∈ Finset.range y, t i) * f y := by
      rw [← Finset.sum_filter, Finset.sum_mul]
      refine Finset.sum_le_sum_of_subset_of_nonneg (fun i hi => ?_) fun i _ _ => mul_nonneg (ht i) (hf.pos y).le
      simp only [Finset.mem_filter] at hi; exact Finset.mem_range.2 hi.2
    exact h3.trans (mul_le_mul_of_nonneg_right (hU y) (hf.pos y).le)
  calc ∑ i ∈ Finset.range (b - s), t i * ∑ y ∈ Finset.Icc (s + i + 1) b, f y
      ≤ ∑ i ∈ Finset.range (b - s), t i * chance f (i + 1) ⊤ * ∑ y ∈ Finset.Icc s b, f y := Finset.sum_le_sum fun i _ => by
        have := mul_le_mul_of_nonneg_left (share_past h hf hsb i) (ht i)
        linarith
    _ = (∑ i ∈ Finset.range (b - s), t i * chance f (i + 1) ⊤) * ∑ y ∈ Finset.Icc s b, f y := by rw [Finset.sum_mul]
    _ ≤ _ := mul_le_mul_of_nonneg_right h1 S0
where
  chance_tail' {f : ℕ → ℝ} (hf : Law f) (s : ℕ) : HasSum (fun y => f (y + s)) (chance f s ⊤) := by
    rw [chance_top_eq_tsum hf.one]
    exact ((summable_nat_add_iff s).2 hf.one.summable).hasSum

/-! ## The page's `K` -/

variable {m θ θ₀ θ₁ m₀ m₁ : ℝ} {rows : List Row}

/-- One mass of `soft` from the one before. -/
lemma soft_ratio (hm : 0 < m) (h0 : 0 ≤ θ) (y : ℕ) : ((y:ℝ) + 1) * (1 + m * θ) * soft m θ (y + 1) = (1 + y * θ) * m * soft m θ y := by
  have a : 0 < 1 + m * θ := by positivity
  have b : 0 < 1 + (y:ℝ) * θ := by positivity
  have e : soft m θ (y + 1) = soft m θ y * ((1 + y * θ) * m / ((y + 1) * (1 + m * θ))) := by
    have c : 0 < (1 + y * θ) * m / (((y:ℝ) + 1) * (1 + m * θ)) := by positivity
    rw [← exp_log c, soft, soft, ← exp_add]
    congr 1
    rw [log_div (by positivity) (by positivity), log_mul b.ne' hm.ne', log_mul (by positivity) a.ne', Finset.sum_range_succ, Nat.factorial_succ]
    push_cast
    rw [log_mul (by positivity) (by positivity)]; ring
  rw [e]; field_simp

/-- With `r ≥ 1` the ratio of the masses does not rise. -/
lemma soft_falling (hm : 0 < m) (h0 : 0 ≤ θ) (h1 : θ ≤ 1) : Falling (soft m θ) := by
  intro y z hyz
  have pos := (soft_law hm h0).pos
  have a : 0 < 1 + m * θ := by positivity
  have hyz' : (y:ℝ) ≤ z := by exact_mod_cast hyz
  have e : ∀ y : ℕ, soft m θ (y + 1) = (1 + y * θ) / (y + 1) * (m / (1 + m * θ)) * soft m θ y := fun y => by
    have := soft_ratio hm h0 y
    have b : (y:ℝ) + 1 ≠ 0 := by positivity
    field_simp; linarith
  rw [e z, e y]
  have k : (1 + z * θ) / (z + 1) ≤ (1 + y * θ) / (y + 1) := by
    rw [div_le_div_iff₀ (by positivity) (by positivity)]
    have := mul_nonneg (sub_nonneg.2 hyz') (sub_nonneg.2 h1)
    nlinarith
  have p := mul_pos (pos y) (pos z)
  have q : 0 < m / (1 + m * θ) := by positivity
  have := mul_le_mul_of_nonneg_right k (mul_pos q p).le
  linarith

/-- `(j / (1 + j θ)) ^ 2`. -/
noncomputable def bit (θ : ℝ) (j : ℕ) : ℝ := (j / (1 + j * θ)) ^ 2

lemma bit_le (h0 : 0 ≤ θ₀) (h : θ₀ ≤ θ) (j : ℕ) : bit θ j ≤ bit θ₀ j := by
  have : 0 ≤ θ := h0.trans h
  have hj : (0:ℝ) ≤ j := Nat.cast_nonneg j
  exact pow_le_pow_left₀ (by positivity) (div_le_div_of_nonneg_left hj (by positivity) (by nlinarith)) 2

lemma bit_nonneg (θ : ℝ) (j : ℕ) : 0 ≤ bit θ j := sq_nonneg _

/-- The mean of `∑ (s + i) ^ 2` over `i < y`, for a `y` with the mean `m` and `θ`. -/
noncomputable def pastSquares (s : ℕ) (m θ : ℝ) : ℝ := s ^ 2 * m + s * (m ^ 2 * (1 + θ)) + 1 / 3 * (m ^ 3 * (1 + θ) * (1 + 2 * θ)) + 1 / 2 * (m ^ 2 * (1 + θ))

/-- What the trials from `s` on add in the mean, for a unit still running after `s`. -/
noncomputable def runningPast (s : ℕ) (θ₀ θ₁ m₁ : ℝ) : ℝ := if θ₀ = 0 then pastSquares s m₁ θ₁ else min (pastSquares s m₁ θ₁) (m₁ / θ₀ ^ 2)

/-- The page's `K` of (i) for one row, per unit. -/
noncomputable def rowBend (θ₀ θ₁ m₀ m₁ : ℝ) (r : Row) : ℝ :=
  (if r.b = ⊤ then ∑ j ∈ Finset.range r.s, bit θ₀ j + runningPast r.s θ₀ θ₁ m₁ else ∑ j ∈ Finset.range r.b.toNat, bit θ₀ j) - r.s * (m₀ / (1 + m₀ * θ₁)) ^ 2 + 2 * pull 2 3 m₁ θ₀

/-- The page's `K` of (i). -/
noncomputable def thetaBend (rows : List Row) (θ₀ θ₁ m₀ m₁ : ℝ) : ℝ := (rows.map fun r => r.n * rowBend θ₀ θ₁ m₀ m₁ r).sum

lemma squares_mean (s : ℕ) (hm : 0 < m) (h0 : 0 ≤ θ) : HasSum (fun y => (∑ i ∈ Finset.range y, ((s:ℝ) + i) ^ 2) * soft m θ y) (pastSquares s m θ) := by
  have h := (((soft_mean hm h0).mul_left ((s:ℝ) ^ 2)).add ((soft_two hm h0).mul_left (s:ℝ))).add ((soft_three hm h0).mul_left (1 / 3)) |>.add ((soft_two hm h0).mul_left (1 / 2))
  refine h.congr_fun fun y => ?_
  have e : ∑ i ∈ Finset.range y, ((s:ℝ) + i) ^ 2 = s ^ 2 * y + s * (y * (y - 1)) + 1 / 3 * (y * (y - 1) * (y - 2)) + 1 / 2 * (y * (y - 1)) := by
    induction y with
    | zero => simp
    | succ y ih => rw [Finset.sum_range_succ, ih]; push_cast; ring
  rw [e]; ring

lemma pastSquares_mono (s : ℕ) (hm : 0 < m) (hm1 : m ≤ m₁) (h0 : 0 ≤ θ) (h1 : θ ≤ θ₁) : pastSquares s m θ ≤ pastSquares s m₁ θ₁ := by
  unfold pastSquares
  have : 0 < m₁ := hm.trans_le hm1
  have : 0 ≤ θ₁ := h0.trans h1
  gcongr

/-- What the trials past `s` add, over the counts from `s` to any `b`. -/
lemma running_past {s b : ℕ} (hsb : s ≤ b) (hm : 0 < m) (hm1 : m ≤ m₁) (h0 : 0 ≤ θ₀) (h : θ₀ ≤ θ) (h1 : θ ≤ θ₁) (h2 : θ₁ ≤ 1) :
    ∑ y ∈ Finset.Icc s b, soft m θ y * ∑ i ∈ Finset.range (y - s), bit θ₀ (s + i) ≤ runningPast s θ₀ θ₁ m₁ * ∑ y ∈ Finset.Icc s b, soft m θ y := by
  have hθ := h0.trans h
  have law := soft_law hm hθ
  have fall := soft_falling hm hθ (h1.trans h2)
  have S0 : 0 ≤ ∑ y ∈ Finset.Icc s b, soft m θ y := Finset.sum_nonneg fun y _ => (law.pos y).le
  have a := past_start fall law hsb (t := fun i => bit θ₀ (s + i)) (U := fun y => ∑ i ∈ Finset.range y, ((s:ℝ) + i) ^ 2) (fun i => bit_nonneg _ _) (fun y => Finset.sum_le_sum fun i _ => by
    have hj : (0:ℝ) ≤ (s:ℝ) + i := by positivity
    unfold bit; push_cast
    exact pow_le_pow_left₀ (by positivity) (div_le_self hj (by have := mul_nonneg hj h0; linarith)) 2) (squares_mean s hm hθ)
  have a' := a.trans (mul_le_mul_of_nonneg_right (pastSquares_mono s hm hm1 hθ h1) S0)
  unfold runningPast
  split_ifs with hz
  · exact a'
  · have t0 : 0 < θ₀ := lt_of_le_of_ne h0 (Ne.symm hz)
    have b := past_start fall law hsb (t := fun i => bit θ₀ (s + i)) (U := fun y => 1 / θ₀ ^ 2 * y) (fun i => bit_nonneg _ _) (fun y => by
      have each : ∀ i ∈ Finset.range y, bit θ₀ (s + i) ≤ 1 / θ₀ ^ 2 := fun i _ => by
        rw [← one_div_pow]
        refine pow_le_pow_left₀ (by positivity) ?_ 2
        rw [div_le_div_iff₀ (by positivity) t0]; linarith
      have := Finset.sum_le_card_nsmul _ _ _ each
      rw [Finset.card_range, nsmul_eq_mul] at this; linarith) (((soft_mean hm hθ).mul_left (1 / θ₀ ^ 2)).congr_fun fun y => by ring)
    have b' : 1 / θ₀ ^ 2 * m ≤ m₁ / θ₀ ^ 2 := by rw [div_mul_eq_mul_div, one_mul]; exact div_le_div_of_nonneg_right hm1 (by positivity)
    rw [min_mul_of_nonneg _ _ S0]
    exact le_min a' (b.trans (mul_le_mul_of_nonneg_right b' S0))

/-- The part of `softBend` that is not the sum. -/
lemma rest_bend {s y : ℕ} (hy : s ≤ y) (hm : 0 < m) (hm0 : 0 ≤ m₀) (h01 : m₀ ≤ m) (hm1 : m ≤ m₁) (h0 : 0 ≤ θ₀) (h : θ₀ ≤ θ) (h1 : θ ≤ θ₁) :
    s * (m₀ / (1 + m₀ * θ₁)) ^ 2 - 2 * pull 2 3 m₁ θ₀ ≤ y * (m / (1 + m * θ)) ^ 2 - 2 * pull 2 3 m θ := by
  have hθ := h0.trans h
  have a := pull_le 2 3 hm.le hm1 h0 h
  have b : m₀ / (1 + m₀ * θ₁) ≤ m / (1 + m * θ) := by
    have : 0 ≤ θ₁ := hθ.trans h1
    rw [div_le_div_iff₀ (by positivity) (by positivity)]
    have := mul_le_mul_of_nonneg_left h1 (mul_nonneg hm0 hm.le)
    linarith
  have c : (m₀ / (1 + m₀ * θ₁)) ^ 2 ≤ (m / (1 + m * θ)) ^ 2 := pow_le_pow_left₀ (by have : 0 ≤ θ₁ := hθ.trans h1; positivity) b 2
  have d := mul_le_mul (show (s:ℝ) ≤ y by exact_mod_cast hy) c (sq_nonneg _) (Nat.cast_nonneg y)
  linarith

/-- Part (i) of the proof of Theorem 15a: on `[θ₀, θ₁]` within `[0, 1]`, at a mean between `m₀` and `m₁`, the log-likelihood with `K θ² / 2` added is convex. -/
theorem theta_convex (hr : PlainRows rows) {K : ℝ} (h0 : 0 ≤ θ₀) (h1 : θ₁ ≤ 1) (hm : 0 < m) (hm0 : 0 ≤ m₀) (h01 : m₀ ≤ m) (hm1 : m ≤ m₁) (hK : thetaBend rows θ₀ θ₁ m₀ m₁ ≤ K) :
    ConvexOn ℝ (Icc θ₀ θ₁) fun θ => logLik rows (soft m θ) + K / 2 * θ ^ 2 := by
  have law := fun {θ : ℝ} (hθ : θ ∈ Icc θ₀ θ₁) => soft_law hm (h0.trans hθ.1)
  refine rows_convex hr (f := fun θ => soft m θ) (κ := rowBend θ₀ θ₁ m₀ m₁) (fun r mr => ?_) hK
  have ho := (hr.legal r mr).order
  unfold rowBend
  set R := (r.s:ℝ) * (m₀ / (1 + m₀ * θ₁)) ^ 2
  set I := 2 * pull 2 3 m₁ θ₀
  by_cases hb : r.b = ⊤
  · rw [hb, ite_eq_left rfl]
    refine tail_convex (fun θ hθ => law hθ) (fun b => soft_smooth hm h0 b) fun b hsb θ hθ => ?_
    have past := running_past hsb hm hm1 h0 hθ.1 hθ.2 h1
    have each : ∀ y ∈ Finset.Icc r.s b, soft m θ y * (R - I - ∑ j ∈ Finset.range r.s, bit θ₀ j) - soft m θ y * ∑ i ∈ Finset.range (y - r.s), bit θ₀ (r.s + i) ≤ soft m θ y * softBend m θ y := fun y hy => by
      have hy := (Finset.mem_Icc.1 hy).1
      have e1 : ∑ j ∈ Finset.range y, bit θ j ≤ ∑ j ∈ Finset.range r.s, bit θ₀ j + ∑ i ∈ Finset.range (y - r.s), bit θ₀ (r.s + i) := by
        refine (Finset.sum_le_sum fun j _ => bit_le h0 hθ.1 j).trans (le_of_eq ?_)
        conv_lhs => rw [show y = r.s + (y - r.s) by omega]
        exact Finset.sum_range_add _ _ _
      have e2 := rest_bend hy hm hm0 h01 hm1 h0 hθ.1 hθ.2
      rw [← mul_sub]
      refine mul_le_mul_of_nonneg_left ?_ ((law hθ).pos y).le
      unfold softBend
      change _ ≤ -∑ j ∈ Finset.range y, bit θ j + _ - _
      linarith
    refine le_trans ?_ (Finset.sum_le_sum each)
    rw [Finset.sum_sub_distrib, ← Finset.sum_mul]
    linarith
  · obtain ⟨b, e⟩ := ENat.ne_top_iff_exists.1 hb
    rw [← e] at ho ⊢
    rw [ite_eq_right (ENat.natCast_ne_top b), ENat.toNat_natCast]
    refine row_convex (by exact_mod_cast ho) (soft_smooth hm h0 b) fun θ hθ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun y hy => ?_
    obtain ⟨hy, hyb⟩ := Finset.mem_Icc.1 hy
    have e1 : ∑ j ∈ Finset.range y, bit θ j ≤ ∑ j ∈ Finset.range b, bit θ₀ j :=
      (Finset.sum_le_sum fun j _ => bit_le h0 hθ.1 j).trans (Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_subset_range.2 hyb) fun j _ _ => bit_nonneg _ _)
    have e2 := rest_bend hy hm hm0 h01 hm1 h0 hθ.1 hθ.2
    rw [mul_comm]
    refine mul_le_mul_of_nonneg_left ?_ ((law hθ).pos y).le
    unfold softBend
    change _ ≤ -∑ j ∈ Finset.range y, bit θ j + _ - _
    linarith

end Surpyval.CountsThetaBend
