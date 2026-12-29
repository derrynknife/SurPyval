import SurpyvalProofs.GammaDirectNet

/-!
# One look, with what the sums can be off by

Corollary 2 of `docs/proofs/gamma_direct.rst`: Theorem 3 with the slopes that the sums give in the place of the true ones, `gamma_one_look_sums`; and the number `R` itself from its sums, `rowR_off`.

That the best answer is one is Theorem 19 of `docs/proofs/gamma_beta_gompertz.rst` (`GammaRunningTilts`).
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaDirectLookSums

open GammaDirectLaw GammaDirectDigamma GammaDirectScale GammaDirectSlopes GammaDirectRunning GammaDirectThird GammaDirectUnit GammaBetaGompertzExists GammaDirectLik GammaBetaGompertzTilts GammaDirectOff GammaDirectSums GammaDirectLook

variable {rows : List Row} {κ θ ε : ℝ}

/-- The means of a unit running at the log age `q` come from sums that are off by a share `ε` at most: from those beyond its age, where its chance is at most a half or next to it, or from those up to its age and the sum `S` for its chance, where it is at least a half or next to it. -/
def FromSums (ε q κ θ : ℝ) (m : Means) : Prop :=
  (chance q κ θ ≤ 0.5001 ∧ ∃ J, Near (Ioi q) ε 0 κ θ J ∧ m = Means.beyond J) ∨
  (0.4999 ≤ chance q κ θ ∧ ∃ J S, Near (Iic q) ε (1 / 10 ^ 20 / 2) κ θ J ∧ |S - chance q κ θ| ≤ ε * chance q κ θ ∧ m = Means.before κ J S)

/-- Which of the two is used is decided by the sums: `b` up to the age against half of the sum `w` over the whole net. -/
theorem half_by_sums {q b w : ℝ} (hb : |b - (1 - chance q κ θ)| ≤ 1 / 10 ^ 5) (hw : |w - 1| ≤ 1 / 10 ^ 5) : (b < w / 2 → 0.4999 ≤ chance q κ θ) ∧ (w / 2 ≤ b → chance q κ θ ≤ 0.5001) := by
  have := abs_le.1 hb
  have := abs_le.1 hw
  constructor <;> intro h <;> linarith

/-- What one row's first slope is by the sums: a failure needs none. -/
noncomputable def rowOneSum (M : Row → Means) (a b κ θ : ℝ) (row : Row) : ℝ :=
  match row.seen with
  | .failedAt x => gOne a b κ θ (log x)
  | .running _ => (M row).one κ a b
  | _ => 0

/-- The second slope. -/
noncomputable def rowTwoSum (M : Row → Means) (a b κ θ : ℝ) (row : Row) : ℝ :=
  match row.seen with
  | .failedAt x => gTwo a b κ θ (log x)
  | .running _ => (M row).two κ a b
  | _ => 0

/-- What the sums for a row can be off by: `ε R + 10⁻²⁰` for a unit still running, nothing for a failure. -/
noncomputable def rowOff (ε : ℝ) (R : Row → ℝ) (row : Row) : ℝ :=
  match row.seen with
  | .running _ => ε * R row + 1 / 10 ^ 20
  | _ => 0

/-- The slope of the log-likelihood by the sums. -/
noncomputable def sumOne (rows : List Row) (M : Row → Means) (a b κ θ : ℝ) : ℝ := (rows.map fun row => row.n * rowOneSum M a b κ θ row).sum
/-- Its second slope. -/
noncomputable def sumTwo (rows : List Row) (M : Row → Means) (a b κ θ : ℝ) : ℝ := (rows.map fun row => row.n * rowTwoSum M a b κ θ row).sum
/-- `ν`: `∑ w_j (ε R_j + 10⁻²⁰)` over the units still running. -/
noncomputable def sumOff (rows : List Row) (ε : ℝ) (R : Row → ℝ) : ℝ := (rows.map fun row => row.n * rowOff ε R row).sum
/-- `γ` by the sums. -/
noncomputable def sumLen (rows : List Row) (M : Row → Means) (κ θ : ℝ) : ℝ := √(sumOne rows M 1 0 κ θ ^ 2 / spread (exp κ) + sumOne rows M 0 1 κ θ ^ 2 / exp κ)

/-- One row. -/
lemma row_off (hε : 0 ≤ ε) (hε1 : ε ≤ 2 / 10 ^ 6) {row : Row} (h : row.Watched) {M : Row → Means} {R : Row → ℝ} (hR : rowR κ θ row ≤ R row) (hM : ∀ x, row.seen = .running x → FromSums ε (log x) κ θ (M row)) (a b : ℝ) :
    |rowOneSum M a b κ θ row - rowOne a b κ θ row| ≤ 75 * reach κ * rowOff ε R row * √(moveSq κ a b) ∧ |rowTwoSum M a b κ θ row - rowTwo a b κ θ row| ≤ 900 * reach κ ^ 2 * rowOff ε R row * moveSq κ a b := by
  obtain ⟨seen, l, r, n⟩ := row
  rcases h.2 with ⟨x, e⟩ | ⟨x, e⟩ <;> simp only at e <;> subst e
  · simp [rowOneSum, rowOne, rowTwoSum, rowTwo, rowOff]
  · simp only [rowR] at hR
    simp only [rowOneSum, rowOne, rowTwoSum, rowTwo, rowOff]
    rcases hM x rfl with ⟨hS, J, hJ, e⟩ | ⟨hS, J, S, hJ, hS', e⟩ <;> rw [e]
    · exact beyond_off hε hε1 hS hJ hR a b
    · exact before_off hε hε1 (by norm_num) le_rfl hS hJ hS' hR a b

/-- All of them. -/
lemma rows_off (hε : 0 ≤ ε) (hε1 : ε ≤ 2 / 10 ^ 6) (h : ∀ row ∈ rows, row.Watched) {M : Row → Means} {R : Row → ℝ} (hR : ∀ row ∈ rows, rowR κ θ row ≤ R row) (hM : ∀ row ∈ rows, ∀ x, row.seen = .running x → FromSums ε (log x) κ θ (M row)) (a b : ℝ) :
    |sumOne rows M a b κ θ - likOne rows a b κ θ| ≤ 75 * reach κ * sumOff rows ε R * √(moveSq κ a b) ∧ |sumTwo rows M a b κ θ - likTwo rows a b κ θ| ≤ 900 * reach κ ^ 2 * sumOff rows ε R * moveSq κ a b := by
  unfold sumOne sumTwo sumOff likOne likTwo
  induction rows with
  | nil => simp
  | cons row rest ih =>
    obtain ⟨i1, i2⟩ := ih (fun q hq => h q (by simp [hq])) (fun q hq => hR q (by simp [hq])) fun q hq => hM q (by simp [hq])
    have hn := (h row (by simp)).1.1.1
    obtain ⟨o1, o2⟩ := row_off hε hε1 (h row (by simp)) (hR row (by simp)) (hM row (by simp)) a b
    simp only [List.map_cons, List.sum_cons]
    have two : ∀ {x x' y y' e : ℝ}, |x - x'| ≤ e → row.n * x + y - (row.n * x' + y') = row.n * (x - x') + (y - y') := fun _ => by ring
    constructor
    · rw [two o1]
      refine (abs_add_le _ _).trans ?_
      rw [abs_mul, abs_of_pos hn]
      have := mul_le_mul_of_nonneg_left o1 hn.le
      linarith
    · rw [two o2]
      refine (abs_add_le _ _).trans ?_
      rw [abs_mul, abs_of_pos hn]
      have := mul_le_mul_of_nonneg_left o2 hn.le
      linarith

lemma sumOne_linear (rows : List Row) (M : Row → Means) (a b κ θ : ℝ) : sumOne rows M a b κ θ = a * sumOne rows M 1 0 κ θ + b * sumOne rows M 0 1 κ θ := by
  unfold sumOne
  induction rows with
  | nil => simp
  | cons row rest ih =>
    have e : rowOneSum M a b κ θ row = a * rowOneSum M 1 0 κ θ row + b * rowOneSum M 0 1 κ θ row := by
      obtain ⟨seen, l, r, n⟩ := row
      cases seen <;> simp only [rowOneSum]
      · exact gOne_linear ..
      · unfold Means.one; ring
      all_goals ring
    simp only [List.map_cons, List.sum_cons]; rw [ih, e]; ring

lemma moveSq_nonneg (κ a b : ℝ) : 0 ≤ moveSq κ a b := by have := spread_pos κ; unfold moveSq; positivity

/-- The true `γ` is not above the one by the sums and `75 q ν`. -/
theorem slopeLen_le (hε : 0 ≤ ε) (hε1 : ε ≤ 2 / 10 ^ 6) (h : ∀ row ∈ rows, row.Watched) {M : Row → Means} {R : Row → ℝ} (hR : ∀ row ∈ rows, rowR κ θ row ≤ R row) (hM : ∀ row ∈ rows, ∀ x, row.seen = .running x → FromSums ε (log x) κ θ (M row)) :
    slopeLen rows κ θ ≤ sumLen rows M κ θ + 75 * reach κ * sumOff rows ε R := by
  have hA := spread_pos κ
  have hk := exp_pos κ
  set X := likOne rows 1 0 κ θ with hX
  set Y := likOne rows 0 1 κ θ with hY
  set g := slopeLen rows κ θ with hg
  have g0 : 0 ≤ g := sqrt_nonneg _
  have gg : g ^ 2 = X ^ 2 / spread (exp κ) + Y ^ 2 / exp κ := sq_sqrt (by positivity)
  have s0 : 0 ≤ sumLen rows M κ θ := sqrt_nonneg _
  have ss : sumLen rows M κ θ ^ 2 = sumOne rows M 1 0 κ θ ^ 2 / spread (exp κ) + sumOne rows M 0 1 κ θ ^ 2 / exp κ := sq_sqrt (by positivity)
  -- along the slope itself
  set a := X / spread (exp κ) with ha
  set b := Y / exp κ with hb
  have m : moveSq κ a b = g ^ 2 := by rw [gg, ha, hb]; unfold moveSq; field_simp
  have t : likOne rows a b κ θ = g ^ 2 := by rw [likOne_linear, ← hX, ← hY, gg, ha, hb]; ring
  have o := (rows_off hε hε1 h hR hM a b).1
  rw [t, m, sqrt_sq g0] at o
  have c : sumOne rows M a b κ θ ≤ sumLen rows M κ θ * g := by
    refine le_of_sq_le_sq ?_ (by positivity)
    rw [sumOne_linear, mul_pow, ss, ← m]
    set P := sumOne rows M 1 0 κ θ
    set Q := sumOne rows M 0 1 κ θ
    have id : (P ^ 2 / spread (exp κ) + Q ^ 2 / exp κ) * moveSq κ a b - (a * P + b * Q) ^ 2 = (spread (exp κ) * a * Q - exp κ * b * P) ^ 2 / (spread (exp κ) * exp κ) := by unfold moveSq; field_simp; ring
    have : 0 ≤ (spread (exp κ) * a * Q - exp κ * b * P) ^ 2 / (spread (exp κ) * exp κ) := by positivity
    linarith
  have k := (abs_le.1 o).1
  have f : g * g ≤ (sumLen rows M κ θ + 75 * reach κ * sumOff rows ε R) * g := by nlinarith
  rcases g0.eq_or_lt with z | z
  · have o1 := (rows_off hε hε1 h hR hM 1 0).1
    have p : 0 < √(moveSq κ 1 0) := sqrt_pos.2 (by unfold moveSq; simpa using hA)
    have : 0 ≤ 75 * reach κ * sumOff rows ε R := nonneg_of_mul_nonneg_left ((abs_nonneg _).trans o1) p
    rw [← z]; linarith
  · exact le_of_mul_le_mul_right f z

/-- **Corollary 2** of gamma_direct.rst. Theorem 3 with what the sums give: `sumLen` is `γ` by the sums, `μ` a number that is at most the least eigenvalue of `H` by the sums, and `ν = ∑ w_j (ε R_j + 10⁻²⁰)` over the units still running. If with `γ' = γ + 75 q ν` and `μ' = μ - 900 q² ν > 0`
the number `5 γ' / μ'` is at most `1 / (500 q)` and `μ' / (2 Λ)`, there is a best answer, within that length, and the log-likelihood is higher there by at most `γ'² / μ'`. -/
theorem gamma_one_look_sums (h : ∀ row ∈ rows, row.Watched) (hf : ∃ row ∈ rows, IsFailure row) (hε : 0 ≤ ε) (hε1 : ε ≤ 2 / 10 ^ 6) {M : Row → Means} {R : Row → ℝ}
    (hR : ∀ row ∈ rows, rowR κ θ row ≤ R row) (hM : ∀ row ∈ rows, ∀ x, row.seen = .running x → FromSums ε (log x) κ θ (M row)) {μ γ' μ' : ℝ} (eig : ∀ a b, μ * moveSq κ a b ≤ -sumTwo rows M a b κ θ)
    (hγ : γ' = sumLen rows M κ θ + 75 * reach κ * sumOff rows ε R) (hμ : μ' = μ - 900 * reach κ ^ 2 * sumOff rows ε R) (pos : 0 < μ') (h1 : 5 * γ' / μ' ≤ 1 / (500 * reach κ))
    (h2 : 5 * γ' / μ' ≤ μ' / (2 * (1030 * reach κ ^ 3 * (rows.map fun row => row.n * R row).sum))) :
    ∃ z : ℝ × ℝ, (∀ p, p ≠ z → scaledLik rows p < scaledLik rows z) ∧ moveSq κ (z.1 - κ) (z.2 - θ) ≤ (5 * γ' / μ') ^ 2 ∧ scaledLik rows z ≤ scaledLik rows (κ, θ) + γ' ^ 2 / μ' := by
  have le : slopeLen rows κ θ ≤ γ' := by rw [hγ]; exact slopeLen_le hε hε1 h hR hM
  have g0 : 0 ≤ slopeLen rows κ θ := sqrt_nonneg _
  have q : 5 * slopeLen rows κ θ / μ' ≤ 5 * γ' / μ' := div_le_div_of_nonneg_right (by linarith) pos.le
  obtain ⟨z, z1, z2, z3⟩ := gamma_one_look h hf hR pos (fun a b => by
    have o := (abs_le.1 (rows_off hε hε1 h hR hM a b).2).1
    have := eig a b
    rw [hμ]; linarith) (q.trans h1) (q.trans h2)
  refine ⟨z, z1, z2.trans (pow_le_pow_left₀ (div_nonneg (by linarith) pos.le) q 2), z3.trans (add_le_add le_rfl (div_le_div_of_nonneg_right (pow_le_pow_left₀ g0 le 2) pos.le))⟩

/-! ## `R` from its sums -/

lemma exp_le_inv {y c : ℝ} (h : 1 ≤ c * (1 - y)) (hc : 0 < c) : exp y ≤ c := by
  have a := add_one_le_exp (-y)
  have b := exp_pos y
  have e : exp y * exp (-y) = 1 := by rw [← exp_add]; simp
  have : exp y * (1 - y) ≤ 1 := by rw [← e]; exact mul_le_mul_of_nonneg_left (by linarith) b.le
  have p : 0 < 1 - y := pos_of_mul_pos_right (by linarith : 0 < c * (1 - y)) hc.le
  exact le_of_mul_le_mul_right (this.trans h) p

/-- `e^{x + y} ≤ 1.0003 e^x` for a small `y`. -/
lemma exp_near {x y : ℝ} (h : y ≤ 0.00025) : exp (x + y) ≤ 1.0003 * exp x := by
  rw [exp_add, mul_comm]
  refine mul_le_mul_of_nonneg_right ?_ (exp_pos _).le
  exact exp_le_inv (by linarith) (by norm_num)

/-- A number `H / T e^{P / (100 T)}` by its sums is not below the true one by more than a share 0.001, where `P / T` is at most 700. -/
lemma ratio_off {T H P S' P' Ha : ℝ} (S : 0 < T) (H0 : 0 ≤ H) (p0 : 0 ≤ P) (hε : 0 ≤ ε) (hε1 : ε ≤ 2 / 10 ^ 6) (hS : |S' - T| ≤ ε * T) (hP : |P' - P| ≤ 3 * ε * P) (hH : |Ha - H| ≤ ε * H) (m : P / T ≤ 700) :
    H / T * exp (P / T / 100) ≤ 1.001 * (Ha / S' * exp (P' / S' / 100)) := by
  set E := P / T with hE
  have pE : P = E * T := by rw [hE]; field_simp
  rw [pE] at hP p0
  have E0 : 0 ≤ E := nonneg_of_mul_nonneg_left p0 S
  have a1 := abs_le.1 hS
  have a2 := abs_le.1 hH
  have εT : ε * T ≤ 2 / 10 ^ 6 * T := mul_le_mul_of_nonneg_right hε1 S.le
  have εH : ε * H ≤ 2 / 10 ^ 6 * H := mul_le_mul_of_nonneg_right hε1 H0
  have S0 : 0 < S' := by linarith
  have quot : H / T ≤ 1.00001 * (Ha / S') := by
    rw [mul_div_assoc', div_le_div_iff₀ S S0]
    have x1 : S' ≤ (1 + 2 / 10 ^ 6) * T := by linarith
    have x2 : (1 - 2 / 10 ^ 6) * H ≤ Ha := by linarith
    calc H * S' ≤ H * ((1 + 2 / 10 ^ 6) * T) := mul_le_mul_of_nonneg_left x1 H0
      _ ≤ 1.00001 * ((1 - 2 / 10 ^ 6) * H) * T := by have := mul_nonneg H0 S.le; linarith
      _ ≤ _ := by gcongr
  have d := quot_off (T := T) (X := E * T) (Th := S') (Xh := P') (x := 3 * ε * E) (y := ε) (M := E) S hS (by linarith) (by rw [abs_of_nonneg p0]) (by linarith)
  have e2 : E * T / T = E := mul_div_cancel_right₀ _ S.ne'
  rw [e2] at d
  have d1 := (abs_le.1 d).1
  have εE : ε * E ≤ 2 / 10 ^ 6 * 700 := mul_le_mul hε1 m E0 (by norm_num)
  have en : exp (E / 100) ≤ 1.0003 * exp (P' / S' / 100) := by
    refine le_trans (exp_le_exp.2 ?_) (exp_near (y := 0.0001) (by norm_num))
    linarith
  have q0 : 0 ≤ Ha / S' := div_nonneg (by linarith) S0.le
  calc _ ≤ 1.00001 * (Ha / S') * (1.0003 * exp (P' / S' / 100)) := mul_le_mul quot en (exp_pos _).le (by positivity)
    _ ≤ _ := by have := mul_nonneg q0 (exp_pos (P' / S' / 100)).le; linarith

/-- So `R₁`. -/
lemma rOne_off {q S' P' Ha : ℝ} (hε : 0 ≤ ε) (hε1 : ε ≤ 2 / 10 ^ 6) (hS : |S' - chance q κ θ| ≤ ε * chance q κ θ) (hP : |P' - cut q (size κ θ) κ θ| ≤ 3 * ε * cut q (size κ θ) κ θ)
    (hH : |Ha - cut q (heavy κ θ) κ θ| ≤ ε * cut q (heavy κ θ) κ θ) (m : mean q (size κ θ) κ θ ≤ 700) : rOne q κ θ ≤ 1.001 * (Ha / S' * exp (P' / S' / 100)) :=
  ratio_off (cut_pos q κ θ) (integral_nonneg fun τ => (mul_pos (heavy_pos _ _ _) (exp_pos _)).le) (integral_nonneg fun τ => (mul_pos (by linarith [size_one κ θ τ]) (exp_pos _)).le) hε hε1 hS hP hH m

/-- And `R₀`: the sums for `h` and `Π` over the whole net, and that for 1 from 0 on. -/
lemma rZero_off {S' P' Ha : ℝ} (hε : 0 ≤ ε) (hε1 : ε ≤ 2 / 10 ^ 6) (hS : |S' - chance θ κ θ| ≤ ε * chance θ κ θ) (hP : |P' - cutOn univ (size κ θ) κ θ| ≤ 3 * ε * cutOn univ (size κ θ) κ θ)
    (hH : |Ha - cutOn univ (heavy κ θ) κ θ| ≤ ε * cutOn univ (heavy κ θ) κ θ) (m : cutOn univ (size κ θ) κ θ / chance θ κ θ ≤ 700) : rZero κ θ ≤ 1.001 * (Ha / S' * exp (P' / S' / 100)) := by
  have S : 0 < chance θ κ θ := cut_pos θ κ θ
  have := ratio_off S (integral_nonneg fun τ => (mul_pos (heavy_pos _ _ _) (exp_pos _)).le) (integral_nonneg fun τ => (mul_pos (by linarith [size_one κ θ τ]) (exp_pos _)).le) hε hε1 hS hP hH m
  have e : cutOn univ (size κ θ) κ θ / (100 * chance θ κ θ) = cutOn univ (size κ θ) κ θ / chance θ κ θ / 100 := by field_simp
  unfold rZero; rw [e]; exact this

/-- And `R₂`, to `2 · 10⁻²⁰` besides, where the chance is at least 0.001. -/
lemma rTwo_off {q S' Hb : ℝ} (hε : 0 ≤ ε) (hε1 : ε ≤ 2 / 10 ^ 6) (hS : |S' - chance q κ θ| ≤ ε * chance q κ θ) (hH : |Hb - cutOn (Iic q) (heavy κ θ) κ θ| ≤ ε * cutOn (Iic q) (heavy κ θ) κ θ + 1 / 10 ^ 20)
    (m : 0.001 ≤ chance q κ θ) : rTwo q κ θ ≤ 1.001 * (exp (0.06 / S') / S' ^ 3 * Hb + 2 / 10 ^ 20) := by
  have S : 0 < chance q κ θ := cut_pos q κ θ
  have low : 1 - chance q κ θ ≤ cutOn (Iic q) (heavy κ θ) κ θ := by rw [← chance_before]; exact power_heavy _ (by norm_num) κ θ
  have H0 : 0 ≤ cutOn (Iic q) (heavy κ θ) κ θ := integral_nonneg fun τ => (mul_pos (heavy_pos _ _ _) (exp_pos _)).le
  unfold rTwo
  set T := chance q κ θ
  set H := cutOn (Iic q) (heavy κ θ) κ θ
  have a1 := abs_le.1 hS
  have a2 := abs_le.1 hH
  have εT : ε * T ≤ 2 / 10 ^ 6 * T := mul_le_mul_of_nonneg_right hε1 S.le
  have εH : ε * H ≤ 2 / 10 ^ 6 * H := mul_le_mul_of_nonneg_right hε1 H0
  have S0 : 0 < S' := by linarith
  have x1 : S' ≤ 1.000002 * T := by linarith
  have en : exp (0.06 / T) ≤ 1.0003 * exp (0.06 / S') := by
    refine le_trans (exp_le_exp.2 ?_) (exp_near (y := 0.00025) le_rfl)
    have : 0.06 / T - 0.06 / S' = 0.06 * (S' - T) / (T * S') := by field_simp
    have : 0.06 * (S' - T) / (T * S') ≤ 0.00025 := by
      rw [div_le_iff₀ (mul_pos S S0)]
      have : 0.00099 ≤ S' := by linarith
      have := mul_le_mul_of_nonneg_left this S.le
      linarith
    linarith
  have cube : 1 / T ^ 3 ≤ 1.00001 * (1 / S' ^ 3) := by
    rw [mul_one_div, div_le_div_iff₀ (by positivity) (by positivity), one_mul]
    calc S' ^ 3 ≤ (1.000002 * T) ^ 3 := pow_le_pow_left₀ S0.le x1 3
      _ = 1.000002 ^ 3 * T ^ 3 := mul_pow _ _ _
      _ ≤ _ := mul_le_mul_of_nonneg_right (by norm_num) (by positivity)
  have K0 : 0 < exp (0.06 / S') / S' ^ 3 := by positivity
  have K : exp (0.06 / T) / T ^ 3 ≤ 1.0004 * (exp (0.06 / S') / S' ^ 3) := by
    rw [div_eq_mul_one_div]
    calc _ ≤ 1.0003 * exp (0.06 / S') * (1.00001 * (1 / S' ^ 3)) := mul_le_mul en cube (by positivity) (by positivity)
      _ = 1.0003 * 1.00001 * (exp (0.06 / S') / S' ^ 3) := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_right (by norm_num) K0.le
  have x2 : (1 - 2 / 10 ^ 6) * H - 1 / 10 ^ 20 ≤ Hb := by linarith
  set k := exp (0.06 / S') / S' ^ 3 with hk
  rcases le_total T 0.9 with c | c
  · -- the integral is not small, so the rest is a share of it
    have h1 : 0.1 ≤ H := by linarith
    have x3 : H ≤ 1.0001 * Hb := by linarith
    calc _ ≤ 1.0004 * k * (1.0001 * Hb) := mul_le_mul K x3 H0 (by positivity)
      _ ≤ _ := by have := mul_nonneg K0.le (by linarith : 0 ≤ Hb); linarith
  · -- the factor is not large
    have k1 : k ≤ 1.6 := by
      have s1 : 0.89 ≤ S' := by linarith
      have e1 : exp (0.06 / S') ≤ 1.08 := by
        have : 0.06 / S' ≤ 0.068 := by rw [div_le_iff₀ S0]; linarith
        refine (exp_le_exp.2 this).trans ?_
        exact exp_le_inv (by norm_num) (by norm_num)
      have s3 : 0.7 ≤ S' ^ 3 := (by norm_num : (0.7 : ℝ) ≤ 0.89 ^ 3).trans (pow_le_pow_left₀ (by norm_num) s1 3)
      rw [hk, div_le_iff₀ (by positivity)]; linarith
    have x3 : H ≤ 1.0001 * (Hb + 1 / 10 ^ 20) := by linarith
    have x4 : 0 ≤ Hb + 1 / 10 ^ 20 := by linarith
    calc _ ≤ 1.0004 * k * (1.0001 * (Hb + 1 / 10 ^ 20)) := mul_le_mul K x3 H0 (by positivity)
      _ = 1.0004 * 1.0001 * (k * Hb + k * (1 / 10 ^ 20)) := by ring
      _ ≤ 1.0004 * 1.0001 * (k * Hb + 1.6 * (1 / 10 ^ 20)) := by gcongr
      _ ≤ 1.001 * (k * Hb + 2 / 10 ^ 20) := by
          have e : k * (Hb + 1 / 10 ^ 20) = k * Hb + k * (1 / 10 ^ 20) := by ring
          have : 0 ≤ k * (Hb + 1 / 10 ^ 20) := mul_nonneg K0.le x4
          have : k * (1 / 10 ^ 20) ≤ 1.6 * (1 / 10 ^ 20) := by gcongr
          linarith

/-- The smaller of any number `X` and `R₂`, from a sum `X'` for the first that is not too small by more than a share 0.001 and is at most `10³⁰`. -/
lemma smaller_off {q S' Hb X X' : ℝ} (hε : 0 ≤ ε) (hε1 : ε ≤ 2 / 10 ^ 6) (hS : |S' - chance q κ θ| ≤ ε * chance q κ θ) (hB : |Hb - cutOn (Iic q) (heavy κ θ) κ θ| ≤ ε * cutOn (Iic q) (heavy κ θ) κ θ + 1 / 10 ^ 20)
    (hX : X ≤ 1.001 * X') (big : X' ≤ 10 ^ 30) : min X (rTwo q κ θ) ≤ 1.001 * (min X' (exp (0.06 / S') / S' ^ 3 * Hb) + 1 / 10 ^ 15) := by
  rw [← min_add_add_right, mul_min_of_nonneg _ _ (by norm_num)]
  refine le_min ((min_le_left _ _).trans (hX.trans (by linarith))) ?_
  rcases le_total 0.001 (chance q κ θ) with c | c
  · exact (min_le_right _ _).trans ((rTwo_off hε hε1 hS hB c).trans (by linarith))
  · -- a chance as small as that: the second number is far above the first
    refine (min_le_left _ _).trans (hX.trans (mul_le_mul_of_nonneg_left (big.trans ?_) (by norm_num)))
    have S : 0 < chance q κ θ := cut_pos q κ θ
    have low : 1 - chance q κ θ ≤ cutOn (Iic q) (heavy κ θ) κ θ := by rw [← chance_before]; exact power_heavy _ (by norm_num) κ θ
    have a1 := abs_le.1 hS
    have a2 := abs_le.1 hB
    have εT : ε * chance q κ θ ≤ 2 / 10 ^ 6 * chance q κ θ := mul_le_mul_of_nonneg_right hε1 S.le
    have εH : ε * cutOn (Iic q) (heavy κ θ) κ θ ≤ 2 / 10 ^ 6 * cutOn (Iic q) (heavy κ θ) κ θ := mul_le_mul_of_nonneg_right hε1 (by linarith)
    have S0 : 0 < S' := by linarith
    have s1 : S' ≤ 0.00101 := by linarith
    have hb : 0.9 ≤ Hb := by linarith
    have e1 : (10 : ℝ) ^ 25 ≤ exp (0.06 / S') := by
      have : (59 : ℝ) ≤ 0.06 / S' := by rw [le_div_iff₀ S0]; linarith
      refine le_trans ?_ (exp_le_exp.2 this)
      have e : exp (59 : ℝ) = exp 1 ^ 59 := by rw [← exp_nat_mul]; norm_num
      rw [e]
      exact le_trans (by norm_num) (pow_le_pow_left₀ (by norm_num) exp_one_gt_d9.le 59)
    have s3 : S' ^ 3 ≤ 2 / 10 ^ 9 := (pow_le_pow_left₀ S0.le s1 3).trans (by norm_num)
    have : (10 : ℝ) ^ 31 * 2 ≤ exp (0.06 / S') / S' ^ 3 := by
      rw [le_div_iff₀ (by positivity)]
      calc (10 : ℝ) ^ 31 * 2 * S' ^ 3 ≤ 10 ^ 31 * 2 * (2 / 10 ^ 9) := by gcongr
        _ ≤ 10 ^ 25 := by norm_num
        _ ≤ _ := e1
    have : (10 : ℝ) ^ 31 * 2 * 0.9 ≤ exp (0.06 / S') / S' ^ 3 * Hb := mul_le_mul this hb (by norm_num) (by positivity)
    linarith

/-- **Corollary 2** of gamma_direct.rst, its last claim. The smaller of `R₁` and `R₂` is at most 1.001 times the smaller of the two by the sums, and `10⁻¹⁵` a unit besides (an age before the net has no sum, though its `R₂` is above 0). `P` is at most some 600 in a fit, so that the means of `Π` are below 700,
and `R₁` by the sums far below `10³⁰`. -/
theorem rowR_off {q S' P' Ha Hb : ℝ} (hε : 0 ≤ ε) (hε1 : ε ≤ 2 / 10 ^ 6) (hS : |S' - chance q κ θ| ≤ ε * chance q κ θ) (hP : |P' - cut q (size κ θ) κ θ| ≤ 3 * ε * cut q (size κ θ) κ θ)
    (hH : |Ha - cut q (heavy κ θ) κ θ| ≤ ε * cut q (heavy κ θ) κ θ) (hB : |Hb - cutOn (Iic q) (heavy κ θ) κ θ| ≤ ε * cutOn (Iic q) (heavy κ θ) κ θ + 1 / 10 ^ 20) (m : mean q (size κ θ) κ θ ≤ 700)
    (big : Ha / S' * exp (P' / S' / 100) ≤ 10 ^ 30) : min (rOne q κ θ) (rTwo q κ θ) ≤ 1.001 * (min (Ha / S' * exp (P' / S' / 100)) (exp (0.06 / S') / S' ^ 3 * Hb) + 1 / 10 ^ 15) :=
  smaller_off hε hε1 hS hB (rOne_off hε hε1 hS hP hH m) big

/-- **Corollary 2** of gamma_direct.rst, its last claim for the number of Corollary 1 that stands for a group of units: with `R₀` and `R₁` by their sums, `r₀` and `r₁`, `rLast` is at most 1.001 times the same of them, and `10⁻¹⁵` besides. -/
theorem rLast_off {q S' Hb r₀ r₁ : ℝ} (hε : 0 ≤ ε) (hε1 : ε ≤ 2 / 10 ^ 6) (hS : |S' - chance q κ θ| ≤ ε * chance q κ θ) (hB : |Hb - cutOn (Iic q) (heavy κ θ) κ θ| ≤ ε * cutOn (Iic q) (heavy κ θ) κ θ + 1 / 10 ^ 20)
    (h0 : rZero κ θ ≤ 1.001 * r₀) (h1 : θ < q → rOne q κ θ ≤ 1.001 * r₁) (big : (if θ < q then max r₀ r₁ else r₀) ≤ 10 ^ 30) :
    rLast q κ θ ≤ 1.001 * (min (if θ < q then max r₀ r₁ else r₀) (exp (0.06 / S') / S' ^ 3 * Hb) + 1 / 10 ^ 15) := by
  unfold rLast; rw [min_comm]
  refine smaller_off hε hε1 hS hB ?_ big
  split_ifs with h
  · rw [mul_max_of_nonneg _ _ (by norm_num)]; exact max_le_max h0 (h1 h)
  · exact h0

end Surpyval.GammaDirectLookSums

#print axioms Surpyval.GammaDirectLookSums.half_by_sums
#print axioms Surpyval.GammaDirectLookSums.gamma_one_look_sums
#print axioms Surpyval.GammaDirectLookSums.rowR_off
#print axioms Surpyval.GammaDirectLookSums.rLast_off
