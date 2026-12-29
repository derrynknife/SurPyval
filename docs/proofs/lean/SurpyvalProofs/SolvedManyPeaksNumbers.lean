import SurpyvalProofs.SolvedManyPeaksRate

/-!
# The numbers of Lemma 1

Lemma 2 of `docs/proofs/solved_many_peaks.rst`, for the rows of a Weibull with an exact failure in a window without an end:
`numbers_near_tangent`. The proof is the page's, with the plain bound 1 where the page has 0.42 for `γ`, which rests on a
computation; the numbers of the lemma are large enough for that.
-/

open Real Set Filter Topology

namespace Surpyval.SolvedManyPeaksNumbers

open SolvedManyPeaksRows SolvedManyPeaksBend SolvedManyPeaksBest SolvedManyPeaksCeiling SolvedManyPeaksRate

variable {rows : List Row} {row : Row} {b k : ℝ}

/-- The page's `N_X`: the weight of the exact failures whose window has no end. -/
noncomputable def openExact (rows : List Row) : ℝ := sumRows rows fun row => if row.r = ⊤ then row.n * row.exact else 0

/-- The ages are scaled as the page has them: the log of every finite end is at most 1/2 in size. The age 0 is the start of time. -/
def Scaled (rows : List Row) : Prop :=
  ∀ row ∈ rows, (row.l = 0 ∨ |log row.l| ≤ 1 / 2) ∧ (row.aliveAt = 0 ∨ |log row.aliveAt| ≤ 1 / 2) ∧
    (∀ q : ℝ, row.goneBy = q → |log q| ≤ 1 / 2) ∧ ∀ r : ℝ, row.r = r → |log r| ≤ 1 / 2

lemma power_between {p q : ℝ} (hp : 0 < p) (hpq : p < q) (hb : 0 < b) : log p ≤ ageMean p q b ∧ ageMean p q b ≤ log q := by
  have hq := hp.trans hpq
  have hz := hazSize_pos hp.le hpq hb
  have hlog := log_le_log hp hpq.le
  have c₁ : IntervalIntegrable (fun y => exp (b * y)) MeasureTheory.volume (log p) (log q) := (by fun_prop : Continuous fun y => exp (b * y)).intervalIntegrable _ _
  have c₂ : IntervalIntegrable (fun y => y * exp (b * y)) MeasureTheory.volume (log p) (log q) :=
    (by fun_prop : Continuous fun y => y * exp (b * y)).intervalIntegrable _ _
  have e₁ := hazSize_is hp hpq hb
  have e₂ := ageMean_is hp hpq hb
  constructor
  · have : ∫ y in (log p)..(log q), log p * exp (b * y) ≤ ∫ y in (log p)..(log q), y * exp (b * y) :=
      intervalIntegral.integral_mono_on hlog (c₁.const_mul _) c₂ fun y hy => mul_le_mul_of_nonneg_right hy.1 (exp_pos _).le
    rw [intervalIntegral.integral_const_mul, e₁, e₂] at this
    exact le_of_mul_le_mul_right this hz
  · have : ∫ y in (log p)..(log q), y * exp (b * y) ≤ ∫ y in (log p)..(log q), log q * exp (b * y) :=
      intervalIntegral.integral_mono_on hlog c₂ (c₁.const_mul _) fun y hy => mul_le_mul_of_nonneg_right hy.2 (exp_pos _).le
    rw [intervalIntegral.integral_const_mul, e₁, e₂] at this
    exact le_of_mul_le_mul_right this hz

/-- The mean of `y` in a stretch is at most `σ` in size and its variance at most `σ ^ 2`, `σ = 1/2 + 1/b₀`. -/
lemma mean_var_le {p q b₀ : ℝ} (hp : 0 ≤ p) (hpq : p < q) (hb₀ : 0 < b₀) (hb : b₀ ≤ b) (hp' : p = 0 ∨ |log p| ≤ 1 / 2) (hq' : |log q| ≤ 1 / 2) :
    |ageMean p q b| ≤ 1 / 2 + 1 / b₀ ∧ 0 ≤ ageVar p q b ∧ ageVar p q b ≤ (1 / 2 + 1 / b₀) ^ 2 := by
  have hb0 := hb₀.trans_le hb
  have i₁ : 1 / b ≤ 1 / b₀ := one_div_le_one_div_of_le hb₀ hb
  have i₂ : 0 < 1 / b := by positivity
  have i₃ : 0 < 1 / b₀ := by positivity
  obtain ⟨q₁, q₂⟩ := abs_le.mp hq'
  refine ⟨?_, ageVar_nonneg hp hpq hb0, ?_⟩
  · rcases hp.eq_or_lt with rfl | hp
    · rw [ageMean_start hpq hb0, abs_le]; constructor <;> linarith
    · obtain ⟨p₁, p₂⟩ := abs_le.mp (hp'.resolve_left hp.ne')
      obtain ⟨m₁, m₂⟩ := power_between hp hpq hb0
      rw [abs_le]; constructor <;> linarith
  · rcases hp.eq_or_lt with rfl | hp
    · rw [ageVar_start hb0, ← one_div_pow]
      exact pow_le_pow_left₀ i₂.le (by linarith) 2
    · obtain ⟨p₁, p₂⟩ := abs_le.mp (hp'.resolve_left hp.ne')
      refine (ageVar_le hp hpq hb0).trans ?_
      have h₀ : 0 ≤ log q - log p := sub_nonneg.mpr (log_le_log hp hpq.le)
      nlinarith

/-! ## The second slopes on the line -/

lemma eta_rest {z : ℝ} (hz : 0 < z) : |etaOf z * (1 - z - etaOf z)| ≤ 1 := by
  have h₁ := etaOf_pos hz
  have h₂ := etaOf_chiOf hz
  have h₃ := chiOf_nonneg hz
  have h₄ := restOf_neg hz
  rw [abs_of_nonpos (mul_nonpos_of_nonneg_of_nonpos h₁.le h₄.le)]
  nlinarith

lemma onEnd_abs {F : ℝ → ℝ} {c : ℝ} {q : WithTop ℝ} (h : ∀ x : ℝ, q = x → |F x| ≤ c) : |onEnd F q| ≤ c * onEnd (fun _ => 1) q := by
  induction q with
  | top => simp [onEnd]
  | coe q => simpa [onEnd] using h q rfl

/-- Of one row: the bounds of its part of `ℓ_bb` and of `ℓ_bφ` at a held rate. -/
lemma row_moves (h : row.Legal) (hs : (row.l = 0 ∨ |log row.l| ≤ 1 / 2) ∧ (row.aliveAt = 0 ∨ |log row.aliveAt| ≤ 1 / 2) ∧
    (∀ q : ℝ, row.goneBy = q → |log q| ≤ 1 / 2) ∧ ∀ r : ℝ, row.r = r → |log r| ≤ 1 / 2) {b₀ : ℝ} (hb₀ : 0 < b₀) (hb : b₀ ≤ b) (hk : 0 < k) :
    |row.bendsAlong 0 b k| ≤ 2 * (1 / 2 + 1 / b₀) ^ 2 * (row.n * (k * hazSize row.l row.aliveAt b) + 2 * (row.n * (row.exact + onEnd (fun _ => 1) row.goneBy))) ∧
      |row.inRateMoves 0 b k| ≤ (1 / 2 + 1 / b₀) * (row.n * (k * hazSize row.l row.aliveAt b) + 2 * (row.n * (row.exact + onEnd (fun _ => 1) row.goneBy))) := by
  obtain ⟨hn, hl, hla, hag, hlr, -⟩ := row.parts h
  obtain ⟨s₁, s₂, s₃, s₄⟩ := hs
  have hb0 := hb₀.trans_le hb
  set σ := 1 / 2 + 1 / b₀ with hσ'
  have hσ : 0 < σ := by positivity
  have alone := Row.alone_nonneg h
  have hex : 0 ≤ row.exact := by unfold Row.exact; split <;> norm_num
  set z₀ := k * hazSize row.l row.aliveAt b with hz₀'
  have hz₀ : 0 ≤ z₀ := by
    refine mul_nonneg hk.le (div_nonneg ?_ hb0.le)
    linarith [rpow_le_rpow hl hla hb0.le]
  -- before what is known
  have before₂ : |z₀ * ((0 + ageMean row.l row.aliveAt b) ^ 2 + ageVar row.l row.aliveAt b)| ≤ 2 * σ ^ 2 * z₀ ∧
      |z₀ * (0 + ageMean row.l row.aliveAt b)| ≤ σ * z₀ := by
    rcases hla.eq_or_lt with e | hlt
    · have : z₀ = 0 := by rw [hz₀', ← e]; simp [hazSize]
      rw [this]; simp
    · have ha : row.aliveAt ≠ 0 := (hl.trans_lt hlt).ne'
      obtain ⟨m₁, m₂, m₃⟩ := mean_var_le hl hlt hb₀ hb s₁ (s₂.resolve_left ha)
      have m₄ : ageMean row.l row.aliveAt b ^ 2 ≤ σ ^ 2 := by rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) m₁ 2
      rw [zero_add, abs_mul z₀, abs_mul z₀, abs_of_nonneg hz₀, abs_of_nonneg (by positivity : 0 ≤ ageMean row.l row.aliveAt b ^ 2 + ageVar row.l row.aliveAt b)]
      rw [← hσ'] at m₁ m₃
      constructor
      · have := mul_le_mul_of_nonneg_left (add_le_add m₄ m₃) hz₀
        linarith
      · have := mul_le_mul_of_nonneg_left m₁ hz₀
        linarith
  -- a stretch with an end
  have part : ∀ {p : ℝ} {q : ℝ}, 0 ≤ p → p < q → (p = 0 ∨ |log p| ≤ 1 / 2) → |log q| ≤ 1 / 2 →
      |bendPart (k * hazSize p q b) (0 + ageMean p q b) (ageVar p q b)| ≤ 2 * σ ^ 2 ∧
      |etaOf (k * hazSize p q b) * (1 - k * hazSize p q b - etaOf (k * hazSize p q b)) * (0 + ageMean p q b)| ≤ σ := by
    intro p q hp hpq hp' hq'
    have hz := mul_pos hk (hazSize_pos hp hpq hb0)
    obtain ⟨m₁, m₂, m₃⟩ := mean_var_le hp hpq hb₀ hb hp' hq'
    have m₄ : ageMean p q b ^ 2 ≤ σ ^ 2 := by rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) m₁ 2
    have e₁ := etaOf_pos hz
    have e₂ := etaOf_lt_one hz
    have e₃ := eta_rest hz
    rw [zero_add]
    constructor
    · unfold bendPart
      refine (abs_add_le _ _).trans ?_
      rw [abs_mul _ (ageMean p q b ^ 2), abs_mul, abs_of_pos e₁, abs_of_nonneg m₂, abs_of_nonneg (sq_nonneg (ageMean p q b))]
      have i₁ : etaOf (k * hazSize p q b) * ageVar p q b ≤ 1 * σ ^ 2 := mul_le_mul e₂.le m₃ m₂ zero_le_one
      have i₂ := mul_le_mul e₃ m₄ (sq_nonneg _) zero_le_one
      linarith
    · rw [abs_mul]
      have := mul_le_mul e₃ m₁ (abs_nonneg _) zero_le_one
      linarith
  have ha := hl.trans hla
  have g := fun (q : ℝ) (hq : row.goneBy = q) => part ha (WithTop.coe_lt_coe.mp (hq ▸ hag)) s₂ (s₃ q hq)
  have w := fun (r : ℝ) (hr : row.r = r) => part hl (WithTop.coe_lt_coe.mp (hr ▸ hlr)) s₁ (s₄ r hr)
  have g₁ := onEnd_abs fun q hq => (g q hq).1
  have g₂ := onEnd_abs fun q hq => (g q hq).2
  have w₁ := onEnd_abs fun r hr => (w r hr).1
  have w₂ := onEnd_abs fun r hr => (w r hr).2
  constructor
  · rw [Row.bendsAlong, abs_mul, abs_of_pos hn]
    have : ∀ A B C : ℝ, |(-A + B - C)| ≤ |A| + |B| + |C| := fun A B C => by
      refine (abs_sub _ _).trans (add_le_add ((abs_add_le _ _).trans ?_) le_rfl); rw [abs_neg]
    have h₁ := (this _ _ _).trans (add_le_add (add_le_add before₂.1 g₁) w₁)
    have h₂ : (0:ℝ) ≤ 2 * σ ^ 2 := by positivity
    have h₃ : 2 * σ ^ 2 * onEnd (fun _ => 1) row.r ≤ 2 * σ ^ 2 * (row.exact + onEnd (fun _ => 1) row.goneBy) :=
      mul_le_mul_of_nonneg_left (by linarith) h₂
    have h₄ : 0 ≤ 2 * σ ^ 2 * row.exact := mul_nonneg h₂ hex
    have := mul_le_mul_of_nonneg_left (h₁.trans (by linarith : _ ≤ 2 * σ ^ 2 * z₀ + 2 * σ ^ 2 * (2 * (row.exact + onEnd (fun _ => 1) row.goneBy)))) hn.le
    refine this.trans (le_of_eq ?_)
    ring
  · rw [Row.inRateMoves, abs_mul, abs_of_pos hn]
    have : ∀ A B C : ℝ, |(-A + B - C)| ≤ |A| + |B| + |C| := fun A B C => by
      refine (abs_sub _ _).trans (add_le_add ((abs_add_le _ _).trans ?_) le_rfl); rw [abs_neg]
    have h₁ := (this _ _ _).trans (add_le_add (add_le_add before₂.2 g₂) w₂)
    have h₃ : σ * onEnd (fun _ => 1) row.r ≤ σ * (row.exact + onEnd (fun _ => 1) row.goneBy) :=
      mul_le_mul_of_nonneg_left (by linarith) hσ.le
    have h₄ : 0 ≤ σ * row.exact := mul_nonneg hσ.le hex
    have := mul_le_mul_of_nonneg_left (h₁.trans (by linarith : _ ≤ σ * z₀ + σ * (2 * (row.exact + onEnd (fun _ => 1) row.goneBy)))) hn.le
    refine this.trans (le_of_eq ?_)
    ring

lemma abs_sumRows (rows : List Row) (F G : Row → ℝ) (h : ∀ row ∈ rows, |F row| ≤ G row) : |sumRows rows F| ≤ sumRows rows G := by
  induction rows with
  | nil => simp [sumRows]
  | cons r rows ih =>
    simp only [sumRows, List.map_cons, List.sum_cons] at ih ⊢
    exact (abs_add_le _ _).trans (add_le_add (h r List.mem_cons_self) (ih fun row hr => h row (List.mem_cons_of_mem _ hr)))

lemma sumRows_lin (rows : List Row) (F G : Row → ℝ) (a c : ℝ) :
    (sumRows rows fun row => a * (F row + c * G row)) = a * (sumRows rows F + c * sumRows rows G) := by
  induction rows with
  | nil => simp [sumRows]
  | cons r rows ih =>
    simp only [sumRows, List.map_cons, List.sum_cons] at ih ⊢
    rw [ih]; ring

lemma sumRows_factor (rows : List Row) (F : Row → ℝ) (c : ℝ) : (sumRows rows fun row => row.n * (c * F row)) = c * sumRows rows fun row => row.n * F row := by
  induction rows with
  | nil => simp [sumRows]
  | cons r rows ih =>
    simp only [sumRows, List.map_cons, List.sum_cons] at ih ⊢
    rw [ih]; ring

/-- `|ℓ_bb|` and `|ℓ_bφ|` at a held rate, from the hazards before what is known. -/
lemma moves_le (h : ∀ row ∈ rows, row.Legal) (hs : Scaled rows) {b₀ : ℝ} (hb₀ : 0 < b₀) (hb : b₀ ≤ b) (hk : 0 < k) :
    |sumRows rows fun row => row.bendsAlong 0 b k| ≤ 2 * (1 / 2 + 1 / b₀) ^ 2 * (k * before rows b + 2 * allFound rows) ∧
      |sumRows rows fun row => row.inRateMoves 0 b k| ≤ (1 / 2 + 1 / b₀) * (k * before rows b + 2 * allFound rows) := by
  have h₁ := abs_sumRows rows _ _ fun row hr => (row_moves (h row hr) (hs row hr) hb₀ hb hk).1
  have h₂ := abs_sumRows rows _ _ fun row hr => (row_moves (h row hr) (hs row hr) hb₀ hb hk).2
  rw [sumRows_lin rows (fun row => row.n * (k * hazSize row.l row.aliveAt b)) (fun row => row.n * (row.exact + onEnd (fun _ => 1) row.goneBy)),
    sumRows_factor rows (fun row => hazSize row.l row.aliveAt b) k] at h₁ h₂
  exact ⟨h₁, h₂⟩

/-- The hazards before what is known grow by a factor of at most `36/31` over a way of `1 / (7.2 σ)`. -/
lemma before_grows (h : ∀ row ∈ rows, row.Legal) (hs : Scaled rows) {b₀ m : ℝ} (hb₀ : 0 < b₀) (hb : b₀ ≤ b) (hm : b₀ ≤ m)
    (hbm : |b - m| * (1 / 2 + 1 / b₀) ≤ 5 / 36) : before rows b ≤ 36 / 31 * before rows m := by
  have e : 36 / 31 * before rows m = sumRows rows fun row => row.n * (36 / 31 * hazSize row.l row.aliveAt m) :=
    (sumRows_factor rows (fun row => hazSize row.l row.aliveAt m) (36 / 31)).symm
  rw [e, before]
  refine sumRows_le fun row hr => ?_
  obtain ⟨hn, hl, hla, -⟩ := row.parts (h row hr)
  obtain ⟨s₁, s₂, -⟩ := hs row hr
  refine mul_le_mul_of_nonneg_left ?_ hn.le
  rcases hla.eq_or_lt with e | hlt
  · rw [← e]; simp [hazSize]
  have hb0 := hb₀.trans_le hb
  have hm0 := hb₀.trans_le hm
  have hzb := hazSize_pos hl hlt hb0
  have hzm := hazSize_pos hl hlt hm0
  obtain ⟨x, hx, hlog⟩ := log_haz_from_middle (lo := min b m) (hi := max b m) (m := m) (c₀ := 0) (c₁ := 0) hl hlt (lt_min hb0 hm0)
    ⟨min_le_right _ _, le_max_right _ _⟩ (b := b) ⟨min_le_left _ _, le_max_left _ _⟩
  have hx0 : b₀ ≤ x := (le_min hb hm).trans hx.1
  have hmean := (mean_var_le hl hlt hb₀ hx0 s₁ (s₂.resolve_left (hl.trans_lt hlt).ne')).1
  have hl1 : lineK 0 0 m b = 1 := by simp [lineK]
  rw [hl1, exp_zero, one_mul, one_mul, zero_add] at hlog
  have h₁ : (b - m) * ageMean row.l row.aliveAt x ≤ 5 / 36 := by
    refine (le_abs_self _).trans ?_
    rw [abs_mul]
    exact (mul_le_mul_of_nonneg_left hmean (abs_nonneg _)).trans hbm
  have h₂ : exp (5 / 36) ≤ 36 / 31 := by
    have := add_one_le_exp (-(5 / 36 : ℝ))
    rw [exp_neg] at this
    have h₃ : (31 / 36 : ℝ) ≤ (exp (5 / 36))⁻¹ := by linarith
    have := inv_anti₀ (by norm_num) h₃
    rw [inv_inv] at this
    linarith
  calc hazSize row.l row.aliveAt b = exp (log (hazSize row.l row.aliveAt b)) := (exp_log hzb).symm
    _ ≤ exp (log (hazSize row.l row.aliveAt m) + 5 / 36) := exp_le_exp.mpr (by linarith)
    _ = hazSize row.l row.aliveAt m * exp (5 / 36) := by rw [exp_add, exp_log hzm]
    _ ≤ hazSize row.l row.aliveAt m * (36 / 31) := by gcongr
    _ = _ := mul_comm _ _

/-! ## What a better rate adds -/

/-- Minus the second slope in `x` is at least `N_X / x ^ 2` at every rate. -/
lemma bends_exact (h : ∀ row ∈ rows, row.Legal) (hb : 0 < b) (hk : 0 < k) {x : ℝ} (hx : 0 < x) :
    openExact rows ≤ sumRows rows fun row => row.bendsInRate b (x * k) := by
  refine sumRows_le fun row hr => ?_
  obtain ⟨hn, hl, hla, hag, hlr, hkind⟩ := row.parts (h row hr)
  have hxk : 0 < x * k := mul_pos hx hk
  have nn : 0 ≤ row.bendsInRate b (x * k) := by
    by_cases hf : Row.Found row
    · have := row_bend_least (h row hr) hf hb hk (f := |x - 1|) (most := onEnd (fun q => k * hazSize row.aliveAt q b) row.goneBy)
        (least := onEnd (fun r => k * hazSize row.l r b) row.r) hx le_rfl (fun q hq => by rw [hq]; exact le_rfl)
        (fun r hr' => by rw [hr']; exact ⟨mul_pos hk (hazSize_pos hl (WithTop.coe_lt_coe.mp (hr' ▸ hlr)) hb), le_rfl⟩)
      have h₁ := this.1.trans this.2
      have h₂ : 0 < x ^ 2 := by positivity
      by_contra hneg
      exact absurd h₁ (not_le.mpr (div_neg_of_neg_of_pos (not_le.mp hneg) h₂))
    · rw [Row.Found, not_or, not_not] at hf
      have hex : row.exact = 0 := by
        rcases hkind with ⟨h₁, -⟩ | ⟨h₁, -⟩
        · exact absurd h₁ hf.1
        · exact h₁
      have hr' : row.r = ⊤ := by
        rcases hkind with ⟨h₁, -⟩ | ⟨-, h₂⟩
        · exact absurd h₁ hf.1
        · exact top_le_iff.mp (hf.2 ▸ h₂)
      simp [Row.bendsInRate, hex, hf.2, hr', onEnd]
  split_ifs with hr'
  · rcases hkind with ⟨h₁, h₂, -⟩ | ⟨h₁, -⟩
    · simp [Row.bendsInRate, h₁, h₂, hr', onEnd]
    · rw [h₁, mul_zero]; exact nn
  · exact nn

/-- `-u - log (1 - u)` for a `u` of at most `98/223` in size. -/
lemma log_third {u : ℝ} (hu : |u| ≤ 49 / 111) : -u - log (1 - u) ≤ 1291 / 1000 * u ^ 2 := by
  have h₁ : |u| < 1 := by linarith
  have := abs_log_sub_add_sum_range_le h₁ 2
  norm_num [Finset.sum_range_succ] at this
  have h₂ := (abs_le.mp this).1
  have h₃ : |u| ^ 3 / (1 - |u|) ≤ 49 / 62 * u ^ 2 := by
    rw [div_le_iff₀ (by linarith), ← sq_abs u]
    nlinarith [sq_nonneg |u|, abs_nonneg u]
  linarith [sq_nonneg u]

/-- No rate gives more than `1.291 S ^ 2 / N_X` over the line, for a slope `S` there of at most `0.44 N_X` in size. -/
lemma gain_exact (h : ∀ row ∈ rows, row.Legal) (hb : 0 < b) (hk : 0 < k) (hX : 0 < openExact rows)
    (hS : |sumRows rows fun row => row.inRate b k| ≤ 49 / 111 * openExact rows) {x : ℝ} (hx : 0 < x) :
    (sumRows rows fun row => row.valueAt b (x * k)) ≤ (sumRows rows fun row => row.valueAt b k) +
      1291 / 1000 * (sumRows rows fun row => row.inRate b k) ^ 2 / openExact rows := by
  set N := openExact rows
  set S := sumRows rows fun row => row.inRate b k
  have d₁ : ∀ x, 0 < x → HasDerivAt (fun x => sumRows rows fun row => row.valueAt b (x * k)) (sumRows rows fun row => row.inRate b (x * k) / x) x :=
    fun x hx => hasDeriv_sumRows (F := fun row x => row.valueAt b (x * k)) (F' := fun row x => row.inRate b (x * k) / x)
      fun row hr => (Row.hasDeriv_rate (h row hr) hb hk hx).1
  have d₂ : ∀ x, 0 < x → HasDerivAt (fun x => sumRows rows fun row => row.inRate b (x * k) / x)
      (sumRows rows fun row => -(row.bendsInRate b (x * k) / x ^ 2)) x :=
    fun x hx => hasDeriv_sumRows (F := fun row x => row.inRate b (x * k) / x) (F' := fun row x => -(row.bendsInRate b (x * k) / x ^ 2))
      fun row hr => (Row.hasDeriv_rate (h row hr) hb hk hx).2
  have line := below_parabola (convex_Ioi 0) (mem_Ioi.mpr one_pos) (mem_Ioi.mpr hx) (K := 0)
    (G := fun x => (sumRows rows fun row => row.valueAt b (x * k)) - N * log x)
    (G' := fun x => (sumRows rows fun row => row.inRate b (x * k) / x) - N * x⁻¹)
    (fun x hx => (d₁ x hx).sub ((hasDerivAt_log (ne_of_gt hx)).const_mul N))
    (fun x hx => (d₂ x hx).sub ((hasDerivAt_inv (ne_of_gt hx)).const_mul N))
    (fun x hx => by
      have hx' : 0 < x := hx
      have h₁ := bends_exact h hb hk hx'
      have h₂ : (sumRows rows fun row => -(row.bendsInRate b (x * k) / x ^ 2)) = -((sumRows rows fun row => row.bendsInRate b (x * k)) / x ^ 2) := by
        rw [sumRows_neg]; congr 1; simp only [sumRows, div_eq_mul_inv]; rw [List.sum_map_mul_right]
      rw [h₂]
      have h₃ : N / x ^ 2 ≤ (sumRows rows fun row => row.bendsInRate b (x * k)) / x ^ 2 := by gcongr
      have h₄ : N * -(x ^ 2)⁻¹ = -(N / x ^ 2) := by ring
      rw [h₄]; linarith)
  simp only [one_mul, log_one, mul_zero, sub_zero, inv_one, mul_one, div_one, zero_mul, zero_div, add_zero] at line
  -- the highest of what is left
  set u := S / N
  have hSu : S = u * N := by rw [div_mul_cancel₀ _ hX.ne']
  have hu : |u| ≤ 49 / 111 := by rw [abs_div, abs_of_pos hX, div_le_iff₀ hX]; exact hS
  have hu1 : 0 < 1 - u := by linarith [(abs_le.mp hu).2]
  have hlog := log_le_sub_one_of_pos (mul_pos hu1 hx)
  rw [log_mul hu1.ne' hx.ne'] at hlog
  have h₅ := log_third hu
  have h₆ : N * (log x - (1 - u) * (x - 1)) ≤ N * (1291 / 1000 * u ^ 2) := mul_le_mul_of_nonneg_left (by linarith) hX.le
  have h₇ : 1291 / 1000 * S ^ 2 / N = N * (1291 / 1000 * u ^ 2) := by rw [hSu]; field_simp
  rw [h₇]
  have h₈ : (S - N) * (x - 1) = -(N * ((1 - u) * (x - 1))) := by rw [hSu]; ring
  change _ ≤ (sumRows rows fun row => row.valueAt b k) + (S - N) * (x - 1) at line
  rw [h₈] at line
  linarith

/-! ## Lemma 2 -/

lemma openExact_le (h : ∀ row ∈ rows, row.Legal) : openExact rows ≤ SolvedManyPeaksRows.openFound rows ∧ openExact rows ≤ allFound rows := by
  constructor
  · refine sumRows_le fun row hr => ?_
    have hn := (row.parts (h row hr)).1
    split_ifs with hr'
    · rw [Row.openFound, hr']
      have : 0 ≤ onEnd (fun _ => (1:ℝ)) row.goneBy := onEnd_nonneg fun _ _ => zero_le_one
      have e : onEnd (fun _ => (1:ℝ)) ⊤ = 0 := rfl
      exact mul_le_mul_of_nonneg_left (by rw [e]; linarith) hn.le
    · exact mul_nonneg hn.le (Row.alone_nonneg (h row hr))
  · refine sumRows_le fun row hr => ?_
    have hn := (row.parts (h row hr)).1
    have h₁ : 0 ≤ onEnd (fun _ => (1:ℝ)) row.goneBy := onEnd_nonneg fun _ _ => zero_le_one
    have h₂ : 0 ≤ row.exact := by unfold Row.exact; split <;> norm_num
    split_ifs with hr'
    · exact mul_le_mul_of_nonneg_left (by linarith) hn.le
    · positivity

/-- **Lemma 2** of solved_many_peaks.rst: with `N_X > 0` exact failures in windows without an end, and `σ = 1/2 + 1/b₀`, Lemma 1 holds
with `h₀ = N_X / (7.2 σ N_F)` and `C = σ ^ 2 N_F (9.5 + 26 N_F / N_X)`: at each `m ≥ b₀` there is a best rate `k > 0`, and for
all `b ≥ b₀` within `h₀` of `m` the highest value is within `C (b - m) ^ 2 / 2` of the tangent with the slope there. -/
theorem numbers_near_tangent (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) (hs : Scaled rows) (hX : 0 < openExact rows) {b₀ m : ℝ}
    (hb₀ : 0 < b₀) (hm : b₀ ≤ m) : ∃ k, 0 < k ∧ highest rows m = inTwo rows (m, k) ∧ ∀ b, b₀ ≤ b →
      |b - m| ≤ openExact rows / (7.2 * (1 / 2 + 1 / b₀) * allFound rows) →
      |highest rows b - (highest rows m + inShape (inTwo rows) (m, k) * (b - m))| ≤
        (1 / 2 + 1 / b₀) ^ 2 * allFound rows * (9.5 + 26 * (allFound rows / openExact rows)) / 2 * (b - m) ^ 2 := by
  set σ := 1 / 2 + 1 / b₀ with hσ'
  have hσ : 0 < σ := by positivity
  set X := openExact rows
  set F := allFound rows
  obtain ⟨hXO, hXF⟩ := openExact_le h
  have hF : 0 < F := hX.trans_le hXF
  have hm0 := hb₀.trans_le hm
  -- the best rate at `m`
  obtain ⟨lo, hi, hdom, -, hbest⟩ := rate_between h hD hm0 (B := m)
  obtain ⟨k, hk, -, top, hhigh⟩ := hbest m ⟨le_rfl, le_rfl⟩
  have hk0 : 0 < k := (hdom (show (m, k) ∈ Icc m m ×ˢ Icc lo hi from ⟨⟨le_rfl, le_rfl⟩, hk⟩)).2.resolve_left (hX.trans_le hXO).ne'
  have flat : (sumRows rows fun row => row.inRate m k) = 0 := by
    have hmax : IsLocalMax (fun k => inTwo rows (m, k)) k := by
      filter_upwards [Ioi_mem_nhds hk0] with x hx using top x hx
    rw [← inRate_rows h hm0 hk0, hmax.hasDerivAt_eq_zero (inTwo_deriv h (mem_domain hm0 hk0)).1, zero_mul]
  have hZ : k * before rows m ≤ F := by
    have := slope_le h hm0 hk0
    rw [inRate_rows h hm0 hk0, flat] at this
    linarith
  have value : ∀ b x, 0 < b → 0 < x → inTwo rows (b, x) = sumRows rows fun row => row.valueAt b x := fun b x hb hx => by
    rw [← inTwo_eq h hb hx, ← logLik_sumRows h hb hx]; rfl
  refine ⟨k, hk0, hhigh, fun b hb hbm => ?_⟩
  have hb0 := hb₀.trans_le hb
  have hbmσ : |b - m| * σ * F ≤ 5 / 36 * X := by
    rw [le_div_iff₀ (by positivity)] at hbm
    linarith
  have hbmσ' : |b - m| * σ ≤ 5 / 36 := by
    have : |b - m| * σ * F ≤ 5 / 36 * F := hbmσ.trans (by linarith)
    exact le_of_mul_le_mul_right this hF
  -- on the line the rate is held
  have near : ∀ x ∈ Icc (min b m) (max b m), b₀ ≤ x ∧ |x - m| ≤ |b - m| := by
    intro x hx
    refine ⟨(le_min hb hm).trans hx.1, ?_⟩
    rcases le_total b m with h' | h'
    · rw [min_eq_left h', max_eq_right h'] at hx
      rw [abs_of_nonpos (by linarith [hx.2]), abs_of_nonpos (by linarith)]; linarith [hx.1]
    · rw [min_eq_right h', max_eq_left h'] at hx
      rw [abs_of_nonneg (by linarith [hx.1]), abs_of_nonneg (by linarith)]; linarith [hx.2]
  have bounds : ∀ x ∈ Icc (min b m) (max b m), |sumRows rows fun row => row.bendsAlong 0 x k| ≤ 196 / 31 * σ ^ 2 * F ∧
      |sumRows rows fun row => row.inRateMoves 0 x k| ≤ 98 / 31 * σ * F := by
    intro x hx
    obtain ⟨n₁, n₂⟩ := near x hx
    have g₁ := before_grows h hs hb₀ n₁ hm ((mul_le_mul_of_nonneg_right n₂ hσ.le).trans hbmσ')
    have g₂ : k * before rows x ≤ 36 / 31 * F := by
      have := mul_le_mul_of_nonneg_left g₁ hk0.le
      linarith
    obtain ⟨h₁, h₂⟩ := moves_le h hs hb₀ n₁ hk0
    constructor
    · refine h₁.trans ?_
      calc 2 * σ ^ 2 * (k * before rows x + 2 * F) ≤ 2 * σ ^ 2 * (36 / 31 * F + 2 * F) := by gcongr
        _ = _ := by ring
    · refine h₂.trans ?_
      calc σ * (k * before rows x + 2 * F) ≤ σ * (36 / 31 * F + 2 * F) := by gcongr
        _ = _ := by ring
  have hmI : m ∈ Icc (min b m) (max b m) := ⟨min_le_right _ _, le_max_right _ _⟩
  have hbI : b ∈ Icc (min b m) (max b m) := ⟨min_le_left _ _, le_max_left _ _⟩
  have pos : ∀ x ∈ Icc (min b m) (max b m), 0 < x := fun x hx => hb₀.trans_le (near x hx).1
  have held : ∀ x, HasDerivAt (fun _ : ℝ => k) (k * 0) x := fun x => by simpa using hasDerivAt_const x k
  have d₁ : ∀ x ∈ Icc (min b m) (max b m), HasDerivAt (fun x => sumRows rows fun row => row.valueAt x k) (sumRows rows fun row => row.alongLine 0 x k) x :=
    fun x hx => hasDeriv_sumRows (F := fun row x => row.valueAt x k) (F' := fun row x => row.alongLine 0 x k)
      fun row hr => Row.hasDeriv_valueAt (k := fun _ => k) (h row hr) (held x) hk0 (pos x hx)
  have d₂ : ∀ x ∈ Icc (min b m) (max b m), HasDerivAt (fun x => sumRows rows fun row => row.alongLine 0 x k) (sumRows rows fun row => row.bendsAlong 0 x k) x :=
    fun x hx => hasDeriv_sumRows (F := fun row x => row.alongLine 0 x k) (F' := fun row x => row.bendsAlong 0 x k)
      fun row hr => Row.hasDeriv_alongLine (k := fun _ => k) (h row hr) (held x) hk0 (pos x hx)
  have d₃ : ∀ x ∈ Icc (min b m) (max b m), HasDerivAt (fun x => sumRows rows fun row => row.inRate x k) (sumRows rows fun row => row.inRateMoves 0 x k) x :=
    fun x hx => hasDeriv_sumRows (F := fun row x => row.inRate x k) (F' := fun row x => row.inRateMoves 0 x k)
      fun row hr => Row.hasDeriv_inRate (k := fun _ => k) (h row hr) (held x) hk0 (pos x hx)
  have slope : inShape (inTwo rows) (m, k) = sumRows rows fun row => row.alongLine 0 m k := by
    refine (hasDeriv_inShape (isOpen_domain rows) ((inTwo_smooth h).of_le one_le_two) (mem_domain hm0 hk0)).unique ?_
    refine (d₁ m hmI).congr_of_eventuallyEq ?_
    filter_upwards [Ioi_mem_nhds hm0] with x hx using value x k hx hk0
  have up := below_parabola (convex_Icc _ _) hmI hbI d₁ d₂ (fun x hx => (abs_le.mp (bounds x hx).1).2)
  have down := below_parabola (convex_Icc _ _) hmI hbI (fun x hx => (d₁ x hx).neg) (fun x hx => (d₂ x hx).neg) (K := 196 / 31 * σ ^ 2 * F)
    (fun x hx => by linarith [(abs_le.mp (bounds x hx).1).1])
  simp only [Pi.neg_apply] at down
  have hS : |sumRows rows fun row => row.inRate b k| ≤ 98 / 31 * σ * F * |b - m| := by
    have := moves_by d₃ (fun x hx => (bounds x hx).2) hmI hbI
    rwa [flat, sub_zero] at this
  -- what a better rate adds
  have gain : ∀ x, 0 < x → inTwo rows (b, x) ≤ (sumRows rows fun row => row.valueAt b k) + 1291 / 1000 * (98 / 31 * σ * F * |b - m|) ^ 2 / X := by
    intro x hx
    have g := gain_exact h hb0 hk0 hX (hS.trans (by linarith)) (div_pos hx hk0)
    rw [div_mul_cancel₀ _ hk0.ne'] at g
    rw [value b x hb0 hx]
    refine g.trans (add_le_add le_rfl ?_)
    have : (sumRows rows fun row => row.inRate b k) ^ 2 ≤ (98 / 31 * σ * F * |b - m|) ^ 2 := by
      rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) hS 2
    gcongr
  obtain ⟨lo', hi', hdom', -, hbest'⟩ := rate_between h hD hb0 (B := b)
  obtain ⟨t, ht, -, top', hhigh'⟩ := hbest' b ⟨le_rfl, le_rfl⟩
  have ht0 : 0 < t := (hdom' (show (b, t) ∈ Icc b b ×ˢ Icc lo' hi' from ⟨⟨le_rfl, le_rfl⟩, ht⟩)).2.resolve_left (hX.trans_le hXO).ne'
  have upper := gain t ht0
  have lower := top' k hk0
  rw [value b k hb0 hk0] at lower
  have e : 1291 / 1000 * (98 / 31 * σ * F * |b - m|) ^ 2 / X = 1291 / 1000 * (98 / 31) ^ 2 * (σ ^ 2 * F * (F / X)) * (b - m) ^ 2 := by
    rw [mul_pow, sq_abs]; field_simp
  rw [e] at upper
  have hsq := sq_nonneg (b - m)
  have hA : 0 ≤ σ ^ 2 * F * (b - m) ^ 2 := by positivity
  have hB : 0 ≤ σ ^ 2 * F * (F / X) * (b - m) ^ 2 := by positivity
  rw [hhigh, hhigh', slope, value m k hm0 hk0, abs_le]
  constructor
  · nlinarith
  · nlinarith

end Surpyval.SolvedManyPeaksNumbers

#print axioms Surpyval.SolvedManyPeaksNumbers.numbers_near_tangent
