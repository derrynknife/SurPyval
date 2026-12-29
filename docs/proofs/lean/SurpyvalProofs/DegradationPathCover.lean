import SurpyvalProofs.DegradationAngleRates

/-!
# A unit's path is the best, but for a known gap

What the code does with Theorem 16 of `degradation_joint.rst`: it covers all `c` between two far places by cells, on each of which
the angle is at least that at the middle less `Λ` times half the length, and beyond them the angle is next to that of a limit of
the path. So no path of the model has a sum of squares below `|y|² sin² m`, `m` the least floor, and there is a best path.
-/

open Filter Topology Set Real InnerProductGeometry

namespace Surpyval.DegradationPathCover

open Surpyval.DegradationAngles Surpyval.DegradationAngleRates Surpyval.DegradationOffset Surpyval.DegradationCurvedPaths
open Surpyval.DegradationExpPaths

/-! ## Next to a limit -/

section Near

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

lemma lineAngle_nonneg (y v : E) : 0 ≤ lineAngle y v := arccos_nonneg _

lemma lineAngle_le (y v : E) : lineAngle y v ≤ π / 2 := arccos_le_pi_div_two.2 (by positivity)

/-- The line along `w` turns from that along `far` by no more than the arc sine of what `w` is off, over the length of `far`. -/
lemma near_limit (y : E) {w far : E} (hf : far ≠ 0) :
    |lineAngle y w - lineAngle y far| ≤ arcsin (‖far - w‖ / ‖far‖) := by
  have nf := norm_pos_iff.2 hf
  rcases le_or_gt 1 (‖far - w‖ / ‖far‖) with h | h
  · rw [arcsin_of_one_le h]
    have := lineAngle_nonneg y w
    have := lineAngle_nonneg y far
    have := lineAngle_le y w
    have := lineAngle_le y far
    rw [abs_le]; constructor <;> linarith
  · have h1 : ‖far - w‖ < ‖far‖ := (div_lt_one nf).1 h
    have hw : w ≠ 0 := by rintro rfl; simp at h1
    have h2 : 0 ≤ inner ℝ w far := by
      have h3 := norm_sub_sq_real far w
      have h4 : ‖far - w‖ ^ 2 ≤ ‖far‖ ^ 2 := pow_le_pow_left₀ (norm_nonneg _) h1.le 2
      rw [real_inner_comm]
      nlinarith [sq_nonneg ‖w‖]
    have h5 : angle w far ≤ π / 2 := by
      unfold angle; exact arccos_le_pi_div_two.2 (div_nonneg h2 (by positivity))
    have h6 := sin_angle_le hw hf 1
    rw [one_smul] at h6
    refine (lineAngle_sub_le y w far).trans ?_
    calc angle w far = arcsin (sin (angle w far)) :=
          (arcsin_sin (by linarith [angle_nonneg w far, pi_pos]) h5).symm
      _ ≤ _ := monotone_arcsin h6

end Near

variable {ι : Type*} [Fintype ι] {x y : ι → ℝ}

open Classical in
/-- The readings at the time `x m` alone. -/
noncomputable def alone (x : ι → ℝ) (m : ι) (i : ι) : ℝ := if x i = x m then 1 else 0

open Classical in
/-- The number of the others. -/
noncomputable def rest (x : ι → ℝ) (m : ι) : ℕ := (Finset.univ.filter fun i => x i ≠ x m).card

omit [Fintype ι] in
lemma alone_ne (m : ι) : vec (alone x m) ≠ 0 := vec_ne ⟨m, by simp [alone]⟩

/-- `exp (c (x - x m))` is off the readings at `x m` alone by no more than `δ` at each of the others. -/
lemma alone_near {c δ : ℝ} {m : ι} (hδ : 0 < δ) (h : ∀ i, x i ≠ x m → c * (x i - x m) ≤ log δ) :
    ‖vec fun i => alone x m i - exp (c * (x i - x m))‖ ≤ δ * √(rest x m) := by
  classical
  refine abs_le_of_sq_le_sq' ?_ (by positivity) |>.2
  rw [vec_norm_sq, mul_pow, sq_sqrt (Nat.cast_nonneg _)]
  have e : ∀ i, (alone x m i - exp (c * (x i - x m))) ^ 2 ≤ if x i ≠ x m then δ ^ 2 else 0 := by
    intro i
    by_cases hi : x i = x m
    · simp [alone, hi]
    · have h1 : exp (c * (x i - x m)) ≤ δ := by rw [← exp_log hδ]; exact exp_le_exp.2 (h i hi)
      simp only [alone, hi, ite_false, zero_sub, neg_sq, ne_eq, not_false_eq_true, ite_true]
      exact pow_le_pow_left₀ (exp_pos _).le h1 2
  refine (Finset.sum_le_sum fun i _ => e i).trans (le_of_eq ?_)
  rw [← Finset.sum_filter, Finset.sum_const, nsmul_eq_mul, rest]; ring

omit [Fintype ι] in
lemma exp_shift (c : ℝ) (m : ι) : (vec fun i => exp (c * x i)) = exp (c * x m) • vec fun i => exp (c * (x i - x m)) := by
  ext i; simp [← exp_add]; ring_nf

/-- **Under Theorem 16, the ends (exponential path)** of degradation_joint.rst. Where every reading at another time than `x m` has a
share of at most `δ`, the angle is that to the readings at `x m` alone but for `arcsin (δ sqrt k / |far|)`. `x m` is the last time
for a large `c` and the first for a small one. -/
theorem exp_path_end (y : ι → ℝ) {c δ : ℝ} {m : ι} (hδ : 0 < δ) (h : ∀ i, x i ≠ x m → c * (x i - x m) ≤ log δ) :
    |lineAngle (vec y) (vec fun i => exp (c * x i)) - lineAngle (vec y) (vec (alone x m))|
      ≤ arcsin (δ * √(rest x m) / ‖vec (alone x m)‖) := by
  rw [exp_shift c m, lineAngle_scaled _ _ (exp_pos _).ne']
  refine (near_limit (vec y) (alone_ne m)).trans (monotone_arcsin ?_)
  have e : vec (alone x m) - (vec fun i => exp (c * (x i - x m))) = vec fun i => alone x m i - exp (c * (x i - x m)) := rfl
  rw [e]
  exact div_le_div_of_nonneg_right (alone_near hδ h) (norm_nonneg _)

lemma about_sub (f g : ι → ℝ) : aboutMean (fun i => f i - g i) = fun i => aboutMean f i - aboutMean g i := by
  funext i; simp only [aboutMean, meanOf, Finset.sum_sub_distrib]; ring

lemma about_smul (r : ℝ) (f : ι → ℝ) : aboutMean (fun i => r * f i) = fun i => r * aboutMean f i := by
  funext i; simp only [aboutMean, meanOf, ← Finset.mul_sum]; ring

/-- **Under Theorem 16, the ends (offset exponential path)** of degradation_joint.rst. The same with the means taken out. -/
theorem offset_path_end [Nonempty ι] (hd : ∃ i j, x i ≠ x j) (y : ι → ℝ) {c δ : ℝ} (hc : c ≠ 0) {m : ι} (hδ : 0 < δ)
    (h : ∀ i, x i ≠ x m → c * (x i - x m) ≤ log δ) :
    |lineAngle (vec y) (vec (offV x c)) - lineAngle (vec y) (vec (aboutMean (alone x m)))|
      ≤ arcsin (δ * √(rest x m) / ‖vec (aboutMean (alone x m))‖) := by
  have hne : vec (aboutMean (alone x m)) ≠ 0 := fun h0 => by
    obtain ⟨i, j, hij⟩ := hd
    have hk : ∃ k, x k ≠ x m := by
      by_contra hcon; push Not at hcon; exact hij ((hcon i).trans (hcon j).symm)
    obtain ⟨k, hk⟩ := hk
    have h1 := about_pos (v := alone x m) ⟨k, m, by simp [alone, hk]⟩
    rw [← vec_norm_sq, h0] at h1; simp at h1
  have e1 : vec (offV x c) = exp (c * x m) • vec (aboutMean fun i => exp (c * (x i - x m))) := by
    unfold offV
    rw [ite_eq_right hc]
    have : (fun i => exp (c * x i)) = fun i => exp (c * x m) * exp (c * (x i - x m)) := by
      funext i; rw [← exp_add]; congr 1; ring
    rw [this, about_smul]; rfl
  rw [e1, lineAngle_scaled _ _ (exp_pos _).ne']
  refine (near_limit (vec y) hne).trans (monotone_arcsin ?_)
  have e : vec (aboutMean (alone x m)) - vec (aboutMean fun i => exp (c * (x i - x m)))
      = vec (aboutMean fun i => alone x m i - exp (c * (x i - x m))) := by rw [about_sub]; rfl
  rw [e]
  refine div_le_div_of_nonneg_right ((about_le _ 0).trans ?_) (norm_nonneg _)
  simp only [sub_zero]
  exact alone_near hδ h

/-- **Under Theorem 16, the ends (Michaelis-Menten path)** of degradation_joint.rst. With `b` at most `δ` times the first time the
angle is that to a constant but for `arcsin δ`. -/
theorem mm_path_end_low [Nonempty ι] (hx : ∀ i, 0 < x i) (y : ι → ℝ) {b δ : ℝ} (hb : 0 < b) (h : ∀ i, b ≤ δ * x i) :
    |lineAngle (vec y) (vec (mmV x b)) - lineAngle (vec y) (vec fun _ => 1)| ≤ arcsin δ := by
  obtain ⟨k⟩ := ‹Nonempty ι›
  have hδ : 0 ≤ δ := by
    by_contra hcon; have := h k; nlinarith [hx k, mul_neg_of_neg_of_pos (not_le.1 hcon) (hx k)]
  have hf : (vec fun _ : ι => (1 : ℝ)) ≠ 0 := vec_ne ⟨k, one_ne_zero⟩
  refine (near_limit (vec y) hf).trans (monotone_arcsin ?_)
  rw [div_le_iff₀ (norm_pos_iff.2 hf)]
  have e : (vec fun _ : ι => (1 : ℝ)) - vec (mmV x b) = vec fun i => 1 - mmV x b i := rfl
  rw [e]
  refine vec_le hδ fun i => ?_
  have hp : 0 < b + x i := add_pos hb (hx i)
  have e2 : 1 - mmV x b i = b / (b + x i) := by unfold mmV; field_simp; ring
  rw [e2, abs_one, mul_one, abs_of_pos (div_pos hb hp), div_le_iff₀ hp]
  nlinarith [h i, mul_nonneg hδ hb.le]

/-- With `b` at least `1 / δ` times the last time it is that to a line through 0 but for `arcsin δ`. -/
theorem mm_path_end_high [Nonempty ι] (hx : ∀ i, 0 < x i) (y : ι → ℝ) {b δ : ℝ} (hb : 0 < b) (h : ∀ i, x i ≤ δ * b) :
    |lineAngle (vec y) (vec (mmV x b)) - lineAngle (vec y) (vec x)| ≤ arcsin δ := by
  obtain ⟨k⟩ := ‹Nonempty ι›
  have hδ : 0 ≤ δ := by
    by_contra hcon; have := h k; nlinarith [hx k, mul_neg_of_neg_of_pos (not_le.1 hcon) hb]
  have hf : vec x ≠ 0 := vec_ne ⟨k, (hx k).ne'⟩
  rw [← lineAngle_scaled (vec y) (vec (mmV x b)) hb.ne']
  refine (near_limit (vec y) hf).trans (monotone_arcsin ?_)
  rw [div_le_iff₀ (norm_pos_iff.2 hf)]
  have e : vec x - b • vec (mmV x b) = vec fun i => x i - b * mmV x b i := rfl
  rw [e]
  refine vec_le hδ fun i => ?_
  have hp : 0 < b + x i := add_pos hb (hx i)
  have e2 : x i - b * mmV x b i = x i / (b + x i) * x i := by unfold mmV; field_simp; ring
  rw [e2, abs_mul]
  refine mul_le_mul_of_nonneg_right ?_ (abs_nonneg _)
  rw [abs_of_pos (div_pos (hx i) hp), div_le_iff₀ hp]
  nlinarith [h i, mul_nonneg hδ (hx i).le]

/-! ## The cover -/

/-- What the code has checked of the angle `θ`, which changes by at most `Λ` times what `c` does: cells that cover all `c` from `lo`
to `hi`, each with a floor of at least `m`; and beyond the two ends `θ` is off `A` and `A'` by at most `s` and `s'`, and these leave
at least `m` too. -/
structure Checked (θ : ℝ → ℝ) (Λ lo hi A s A' s' m : ℝ) (cells : Finset (ℝ × ℝ)) : Prop where
  turns : ∀ c c', |θ c - θ c'| ≤ Λ * |c - c'|
  low : ∀ c ≤ lo, |θ c - A| ≤ s
  high : ∀ c ≥ hi, |θ c - A'| ≤ s'
  cover : ∀ c ∈ Icc lo hi, ∃ p ∈ cells, p.1 ≤ c ∧ c ≤ p.2
  floor : ∀ p ∈ cells, m ≤ θ ((p.1 + p.2) / 2) - Λ * ((p.2 - p.1) / 2)
  lowEnd : m ≤ A - s
  highEnd : m ≤ A' - s'

/-- No angle is below `m`. -/
lemma Checked.all {θ : ℝ → ℝ} {Λ lo hi A s A' s' m : ℝ} {cells : Finset (ℝ × ℝ)}
    (h : Checked θ Λ lo hi A s A' s' m cells) (c : ℝ) : m ≤ θ c := by
  rcases le_total c lo with h1 | h1
  · have := (abs_le.1 (h.low c h1)).1; linarith [h.lowEnd]
  rcases le_total hi c with h2 | h2
  · have := (abs_le.1 (h.high c h2)).1; linarith [h.highEnd]
  obtain ⟨p, hp, h3, h4⟩ := h.cover c ⟨h1, h2⟩
  have h5 := (abs_le.1 (h.turns c ((p.1 + p.2) / 2))).1
  have hΛ : 0 ≤ Λ := by have := (abs_nonneg _).trans (h.turns 0 1); simpa using this
  have h6 : |c - (p.1 + p.2) / 2| ≤ (p.2 - p.1) / 2 := abs_le.2 ⟨by linarith, by linarith⟩
  have := mul_le_mul_of_nonneg_left h6 hΛ
  linarith [h.floor p hp]

/-- Where the ends are above the angle of some place there is a least angle. -/
lemma least_exists {θ : ℝ → ℝ} {Λ lo hi A s A' s' c₀ : ℝ} (ht : ∀ c c', |θ c - θ c'| ≤ Λ * |c - c'|)
    (hl : ∀ c ≤ lo, |θ c - A| ≤ s) (hh : ∀ c ≥ hi, |θ c - A'| ≤ s') (h1 : θ c₀ < A - s) (h2 : θ c₀ < A' - s') :
    ∃ c, ∀ c', θ c ≤ θ c' := by
  have hΛ : 0 ≤ Λ := by have := (abs_nonneg _).trans (ht 0 1); simpa using this
  have hcont : Continuous θ := by
    have : LipschitzWith ⟨Λ, hΛ⟩ θ := LipschitzWith.of_dist_le_mul fun a b => by
      rw [Real.dist_eq, Real.dist_eq]; exact ht a b
    exact this.continuous
  have far1 : ∀ c ≤ lo, θ c₀ < θ c := fun c hc => by have := (abs_le.1 (hl c hc)).1; linarith
  have far2 : ∀ c ≥ hi, θ c₀ < θ c := fun c hc => by have := (abs_le.1 (hh c hc)).1; linarith
  have hmem : c₀ ∈ Icc lo hi := by
    constructor
    · by_contra h; exact lt_irrefl _ (far1 c₀ (not_le.1 h).le)
    · by_contra h; exact lt_irrefl _ (far2 c₀ (not_le.1 h).le)
  obtain ⟨c, -, hmin⟩ := isCompact_Icc.exists_isMinOn ⟨c₀, hmem⟩ hcont.continuousOn
  refine ⟨c, fun c' => ?_⟩
  by_cases h : c' ∈ Icc lo hi
  · exact hmin h
  · have h3 : θ c ≤ θ c₀ := hmin hmem
    rcases not_and_or.1 h with h | h
    · exact h3.trans (far1 c' (not_le.1 h).le).le
    · exact h3.trans (far2 c' (not_le.1 h).le).le

/-- The squares are in the order of the angles. -/
lemma sin_sq_le {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (y : E) {v : E} {m : ℝ} (h0 : 0 ≤ m)
    (h : m ≤ lineAngle y v) : ‖y‖ ^ 2 * sin m ^ 2 ≤ ‖y‖ ^ 2 * sin (lineAngle y v) ^ 2 := by
  have h1 := lineAngle_le y v
  have h2 : sin m ≤ sin (lineAngle y v) := sin_le_sin_of_le_of_le_pi_div_two (by linarith [pi_pos]) h1 h
  have h3 : 0 ≤ sin m := sin_nonneg_of_nonneg_of_le_pi h0 (by linarith [pi_pos])
  gcongr

/-- **Under Theorem 16, the gap** of degradation_joint.rst. If no path has a sum of squares below `|y|² sin² m`, with `sin m > 0`, and the
fit's is `(here |y|)²`, no path has a log-likelihood (of `n` readings with normal noise of unknown spread, `-n / 2` times the log of the
sum of squares) more than `n log (here / sin m)` above the fit's: `Answer.short_by`. -/
theorem path_gap {n Y here m S S' : ℝ} (hn : 0 ≤ n) (hY : 0 < Y) (hh : 0 < here) (hm : 0 < sin m)
    (hS : S = (here * Y) ^ 2) (hS' : Y ^ 2 * sin m ^ 2 ≤ S') :
    -(n / 2) * log S' - -(n / 2) * log S ≤ n * log (here / sin m) := by
  have h1 : 0 < Y ^ 2 * sin m ^ 2 := by positivity
  have h2 := log_le_log h1 hS'
  rw [hS, log_div hh.ne' hm.ne']
  rw [← mul_pow, log_pow, log_mul hY.ne' hm.ne'] at h2
  rw [log_pow, log_mul hh.ne' hY.ne']
  push_cast at h2 ⊢
  nlinarith

/-! ## Each path -/

lemma exp_squares_vec (a c : ℝ) : expSquares x y (a, c) = ‖vec y - a • vec fun i => exp (c * x i)‖ ^ 2 := by
  have e : vec y - a • (vec fun i => exp (c * x i)) = vec fun i => y i - a * exp (c * x i) := rfl
  rw [e, vec_norm_sq]; rfl

/-- **Under Theorem 16, the cover (exponential path)** of degradation_joint.rst. Where the cells and the ends are checked with `m ≥ 0`,
no exponential path has a sum of squares below `|y|² sin² m`. -/
theorem exp_path_cover [Nonempty ι] (y : ι → ℝ) {Λ lo hi A s A' s' m : ℝ} {cells : Finset (ℝ × ℝ)} (h0 : 0 ≤ m)
    (h : Checked (fun c => lineAngle (vec y) (vec fun i => exp (c * x i))) Λ lo hi A s A' s' m cells) (p : ℝ × ℝ) :
    ‖vec y‖ ^ 2 * sin m ^ 2 ≤ expSquares x y p := by
  obtain ⟨a, c⟩ := p
  rw [exp_squares_vec]
  exact (sin_sq_le _ h0 (h.all c)).trans ((least_squares_angle (vec y) (vec_ne ⟨Classical.arbitrary ι, (exp_pos _).ne'⟩)).1 a)

/-- The same for a power path, with times above 0: it is an exponential path in `log x`. -/
theorem power_path_cover [Nonempty ι] (hx : ∀ i, 0 < x i) (y : ι → ℝ) {Λ lo hi A s A' s' m : ℝ} {cells : Finset (ℝ × ℝ)}
    (h0 : 0 ≤ m) (h : Checked (fun c => lineAngle (vec y) (vec fun i => exp (c * log (x i)))) Λ lo hi A s A' s' m cells)
    (p : ℝ × ℝ) : ‖vec y‖ ^ 2 * sin m ^ 2 ≤ powSquares x y p := by
  rw [powSquares_eq hx]; exact exp_path_cover y h0 h p

/-- Where both limits are farther than the path `p₀` there is a best exponential path, whatever the signs of the readings. -/
theorem exp_path_best_by_ends [Nonempty ι] (y : ι → ℝ) {Λ lo hi A s A' s' : ℝ} {p₀ : ℝ × ℝ}
    (ht : ∀ c c', |lineAngle (vec y) (vec fun i => exp (c * x i)) - lineAngle (vec y) (vec fun i => exp (c' * x i))| ≤ Λ * |c - c'|)
    (hl : ∀ c ≤ lo, |lineAngle (vec y) (vec fun i => exp (c * x i)) - A| ≤ s)
    (hh : ∀ c ≥ hi, |lineAngle (vec y) (vec fun i => exp (c * x i)) - A'| ≤ s')
    (h1 : lineAngle (vec y) (vec fun i => exp (p₀.2 * x i)) < A - s) (h2 : lineAngle (vec y) (vec fun i => exp (p₀.2 * x i)) < A' - s') :
    ∃ p, IsBestExp x y p := by
  obtain ⟨c, hc⟩ := least_exists ht hl hh h1 h2
  have hv : ∀ c, (vec fun i => exp (c * x i)) ≠ 0 := fun c => vec_ne ⟨Classical.arbitrary ι, (exp_pos _).ne'⟩
  obtain ⟨a, ha⟩ := (least_squares_angle (vec y) (hv c)).2
  refine ⟨(a, c), fun p' => ?_⟩
  obtain ⟨a', c'⟩ := p'
  rw [exp_squares_vec, exp_squares_vec, ha]
  exact (sin_sq_le _ (lineAngle_nonneg _ _) (hc c')).trans ((least_squares_angle (vec y) (hv c')).1 a')

lemma mm_squares_vec (a b : ℝ) : mmSquares x y (a, b) = ‖vec y - a • vec (mmV x b)‖ ^ 2 := by
  have e : vec y - a • vec (mmV x b) = vec fun i => y i - a * mmV x b i := rfl
  rw [e, vec_norm_sq]
  exact Finset.sum_congr rfl fun i _ => by simp only [mmV]; rw [mul_div_assoc]

/-- **Under Theorem 16, the cover (Michaelis-Menten path)** of degradation_joint.rst, `c = log b`: no such path with `b > 0` has a sum of
squares below `|y|² sin² m`. -/
theorem mm_path_cover [Nonempty ι] (hx : ∀ i, 0 < x i) (y : ι → ℝ) {Λ lo hi A s A' s' m : ℝ} {cells : Finset (ℝ × ℝ)}
    (h0 : 0 ≤ m) (h : Checked (fun c => lineAngle (vec y) (vec (mmV x (exp c)))) Λ lo hi A s A' s' m cells) (a : ℝ) {b : ℝ}
    (hb : 0 < b) : ‖vec y‖ ^ 2 * sin m ^ 2 ≤ mmSquares x y (a, b) := by
  rw [mm_squares_vec]
  have h1 := h.all (log b)
  simp only [exp_log hb] at h1
  exact (sin_sq_le _ h0 h1).trans
    ((least_squares_angle (vec y) (vec_ne ⟨Classical.arbitrary ι, (mmV_pos hx hb.le _).ne'⟩)).1 a)

/-- Where both limits are farther than some angle of the path there is a best Michaelis-Menten path with `b > 0`. -/
theorem mm_path_best_by_ends [Nonempty ι] (hx : ∀ i, 0 < x i) (y : ι → ℝ) {Λ lo hi A s A' s' c₀ : ℝ}
    (ht : ∀ c c', |lineAngle (vec y) (vec (mmV x (exp c))) - lineAngle (vec y) (vec (mmV x (exp c')))| ≤ Λ * |c - c'|)
    (hl : ∀ c ≤ lo, |lineAngle (vec y) (vec (mmV x (exp c))) - A| ≤ s)
    (hh : ∀ c ≥ hi, |lineAngle (vec y) (vec (mmV x (exp c))) - A'| ≤ s')
    (h1 : lineAngle (vec y) (vec (mmV x (exp c₀))) < A - s) (h2 : lineAngle (vec y) (vec (mmV x (exp c₀))) < A' - s') :
    ∃ a b, 0 < b ∧ ∀ a' b', 0 < b' → mmSquares x y (a, b) ≤ mmSquares x y (a', b') := by
  obtain ⟨c, hc⟩ := least_exists ht hl hh h1 h2
  have hv : ∀ b, 0 < b → vec (mmV x b) ≠ 0 := fun b hb => vec_ne ⟨Classical.arbitrary ι, (mmV_pos hx hb.le _).ne'⟩
  obtain ⟨a, ha⟩ := (least_squares_angle (vec y) (hv _ (exp_pos c))).2
  refine ⟨a, exp c, exp_pos c, fun a' b' hb' => ?_⟩
  rw [mm_squares_vec, mm_squares_vec, ha]
  have h3 := hc (log b')
  rw [exp_log hb'] at h3
  exact (sin_sq_le _ (lineAngle_nonneg _ _) h3).trans ((least_squares_angle (vec y) (hv b' hb')).1 a')

lemma off_squares_ge [Nonempty ι] (a b c : ℝ) (hc : c ≠ 0) :
    ‖vec (aboutMean y) - b • vec (offV x c)‖ ^ 2 ≤ offSquares x y (a, b, c) := by
  have e : vec (aboutMean y) - b • vec (offV x c) = vec (aboutMean fun i => y i - b * exp (c * x i)) := by
    rw [about_sub, about_smul]; unfold offV; rw [ite_eq_right hc]; rfl
  have h1 := pow_le_pow_left₀ (norm_nonneg _) (about_le (fun i => y i - b * exp (c * x i)) a) 2
  rw [e]
  refine h1.trans (le_of_eq ?_)
  rw [vec_norm_sq]
  exact Finset.sum_congr rfl fun i _ => by ring

/-- **Under Theorem 16, the cover (offset exponential path)** of degradation_joint.rst: with the means taken out, no such path with `c ≠ 0`
has a sum of squares below `|y|² sin² m`. -/
theorem offset_path_cover (hd : ∃ i j, x i ≠ x j) (y : ι → ℝ) {Λ lo hi A s A' s' m : ℝ} {cells : Finset (ℝ × ℝ)}
    (h0 : 0 ≤ m) (h : Checked (fun c => lineAngle (vec (aboutMean y)) (vec (offV x c))) Λ lo hi A s A' s' m cells) (a b : ℝ)
    {c : ℝ} (hc : c ≠ 0) : ‖vec (aboutMean y)‖ ^ 2 * sin m ^ 2 ≤ offSquares x y (a, b, c) := by
  have : Nonempty ι := ⟨hd.choose⟩
  exact ((sin_sq_le _ h0 (h.all c)).trans ((least_squares_angle _ (offV_ne hd c)).1 b)).trans (off_squares_ge a b c hc)

/-- Where both limits and the straight line are farther than some angle of the path there is a best offset exponential path. -/
theorem offset_path_best_by_ends (hd : ∃ i j, x i ≠ x j) (y : ι → ℝ) {Λ lo hi A s A' s' c₀ : ℝ}
    (ht : ∀ c c', |lineAngle (vec (aboutMean y)) (vec (offV x c)) - lineAngle (vec (aboutMean y)) (vec (offV x c'))| ≤ Λ * |c - c'|)
    (hl : ∀ c ≤ lo, |lineAngle (vec (aboutMean y)) (vec (offV x c)) - A| ≤ s)
    (hh : ∀ c ≥ hi, |lineAngle (vec (aboutMean y)) (vec (offV x c)) - A'| ≤ s')
    (h1 : lineAngle (vec (aboutMean y)) (vec (offV x c₀)) < A - s) (h2 : lineAngle (vec (aboutMean y)) (vec (offV x c₀)) < A' - s')
    (h3 : lineAngle (vec (aboutMean y)) (vec (offV x c₀)) < lineAngle (vec (aboutMean y)) (vec (aboutMean x))) :
    ∃ p, p.2.2 ≠ 0 ∧ ∀ p', p'.2.2 ≠ 0 → offSquares x y p ≤ offSquares x y p' := by
  have : Nonempty ι := ⟨hd.choose⟩
  obtain ⟨c, hc⟩ := least_exists ht hl hh h1 h2
  have hc0 : c ≠ 0 := by
    rintro rfl
    have h4 := hc c₀
    have e : offV x 0 = aboutMean x := by simp [offV]
    rw [e] at h4
    exact absurd h3 (not_lt.2 h4)
  obtain ⟨b, hb⟩ := (least_squares_angle (vec (aboutMean y)) (offV_ne hd c)).2
  let u : ι → ℝ := fun i => y i - b * exp (c * x i)
  refine ⟨(meanOf u, b, c), hc0, ?_⟩
  rintro ⟨a', b', c'⟩ hc'
  have e1 : offSquares x y (meanOf u, b, c) = ‖vec (aboutMean y) - b • vec (offV x c)‖ ^ 2 := by
    have e : vec (aboutMean y) - b • vec (offV x c) = vec (aboutMean u) := by
      rw [about_sub, about_smul]; unfold offV; rw [ite_eq_right hc0]; rfl
    rw [e, vec_norm_sq]
    exact Finset.sum_congr rfl fun i _ => by simp only [aboutMean, u]; ring
  rw [e1, hb]
  exact ((sin_sq_le _ (lineAngle_nonneg _ _) (hc c')).trans ((least_squares_angle _ (offV_ne hd c')).1 b')).trans
    (off_squares_ge a' b' c' hc')

/-- The angle of the line along a path is at most the arc sine of `here`, the root of its sum of squares over the length of `y`:
the code compares with that. -/
theorem angle_le_fitted {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {y v : E} (hy : y ≠ 0) (hv : v ≠ 0) (a : ℝ) :
    lineAngle y v ≤ arcsin (‖y - a • v‖ / ‖y‖) := by
  have ny := norm_pos_iff.2 hy
  have h1 := (least_squares_angle y hv).1 a
  rw [← mul_pow] at h1
  have h2 : ‖y‖ * sin (lineAngle y v) ≤ ‖y - a • v‖ := abs_le_of_sq_le_sq' h1 (norm_nonneg _) |>.2
  have h3 : sin (lineAngle y v) ≤ ‖y - a • v‖ / ‖y‖ := by rw [le_div_iff₀ ny]; linarith
  calc lineAngle y v = arcsin (sin (lineAngle y v)) :=
        (arcsin_sin (by linarith [lineAngle_nonneg y v, pi_pos]) (lineAngle_le y v)).symm
    _ ≤ _ := monotone_arcsin h3

end Surpyval.DegradationPathCover

#print axioms Surpyval.DegradationPathCover.exp_path_end
#print axioms Surpyval.DegradationPathCover.offset_path_end
#print axioms Surpyval.DegradationPathCover.mm_path_end_low
#print axioms Surpyval.DegradationPathCover.mm_path_end_high
#print axioms Surpyval.DegradationPathCover.path_gap
#print axioms Surpyval.DegradationPathCover.exp_path_cover
#print axioms Surpyval.DegradationPathCover.power_path_cover
#print axioms Surpyval.DegradationPathCover.mm_path_cover
#print axioms Surpyval.DegradationPathCover.offset_path_cover
#print axioms Surpyval.DegradationPathCover.exp_path_best_by_ends
#print axioms Surpyval.DegradationPathCover.mm_path_best_by_ends
#print axioms Surpyval.DegradationPathCover.offset_path_best_by_ends
