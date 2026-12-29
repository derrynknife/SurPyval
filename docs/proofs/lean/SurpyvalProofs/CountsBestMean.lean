import SurpyvalProofs.CountsCeilingNegBin

/-!
# Narrower limits of the best mean over a short range

The remark in part (i) of the proof of **Theorem 15a** of `docs/proofs/counts.rst`. `meanIn f s b` is the mean count given that it is from `s` to `b`.

* `meanIn_rises`: it rises where every ratio `f (y + 1) / f y` does.
* `best_mean_below`, `best_mean_above`: over a range `[θ₀, θ₁]` every best mean is at most `M` if the means of the rows are below `M` on average with `r = 1 / θ₀` and `q / p = M θ₁`, that is with the mean `M θ₁ / θ₀`; and at least `M` if they are above it with `r = 1 / θ₁` and `q / p = M θ₀`.
-/

open Real Set Filter Topology

namespace Surpyval.CountsBestMean

open CountsDefinitions CountsOneNumber CountsLaws CountsRowBend CountsSoft CountsThetaBend CountsCeilingNegBin CountsPoissonGeometric

variable {rows : List Row} {f g : ℕ → ℝ} {m M θ θ₀ θ₁ : ℝ}

/-- The mean count, given that it is from `s` to `b`. -/
noncomputable def meanIn (f : ℕ → ℝ) (s : ℕ) : ℕ∞ → ℝ
  | ⊤ => (∑' y : ℕ, ((y + s : ℕ) : ℝ) * f (y + s)) / chance f s ⊤
  | (b : ℕ) => (∑ y ∈ Finset.Icc s b, (y:ℝ) * f y) / chance f s b

lemma sum_limit {h : ℕ → ℝ} (hs : Summable h) (s : ℕ) : Tendsto (fun b : ℕ => ∑ y ∈ Finset.Icc s b, h y) atTop (𝓝 (∑' y, h (y + s))) := by
  have h1 := (hs.hasSum.tendsto_sum_nat.comp (tendsto_add_atTop_nat 1)).sub_const (∑ y ∈ Finset.range s, h y)
  rw [← hs.sum_add_tsum_nat_add s, add_sub_cancel_left] at h1
  refine h1.congr' ?_
  filter_upwards [eventually_ge_atTop s] with b hb
  have e : Finset.Ico s (b + 1) = Finset.Icc s b := by ext; simp
  simp only [Function.comp]
  rw [← Finset.sum_range_add_sum_Ico _ (show s ≤ b + 1 by omega), add_sub_cancel_left, e]

lemma meanIn_limit (hf : Law f) (h1 : Summable fun y : ℕ => (y:ℝ) * f y) (s : ℕ) : Tendsto (fun b : ℕ => meanIn f s (b : ℕ∞)) atTop (𝓝 (meanIn f s ⊤)) :=
  (sum_limit h1 s).div (chance_limit hf.one s) (hf.chance_pos le_top).ne'

/-- The mean rises where every ratio of two masses does. -/
theorem meanIn_rises (hf : Law f) (hg : Law g) (hf1 : Summable fun y : ℕ => (y:ℝ) * f y) (hg1 : Summable fun y : ℕ => (y:ℝ) * g y) (h : ∀ y, f (y + 1) * g y ≤ g (y + 1) * f y) {s : ℕ} {b : ℕ∞} (hsb : (s : ℕ∞) ≤ b) : meanIn f s b ≤ meanIn g s b := by
  have pair : ∀ y z, y ≤ z → f z * g y ≤ g z * f y := by
    intro y z hyz
    induction z, hyz using Nat.le_induction with
    | base => rw [mul_comm]
    | succ z _ ih =>
      have h2 := mul_le_mul (h z) ih (mul_pos (hf.pos _) (hg.pos _)).le (mul_pos (hg.pos _) (hf.pos _)).le
      have p := mul_pos (hf.pos z) (hg.pos z)
      refine le_of_mul_le_mul_right ?_ p; linarith
  have fin : ∀ b : ℕ, s ≤ b → meanIn f s (b : ℕ∞) ≤ meanIn g s (b : ℕ∞) := fun b hb => by
    have hsb' : (s : ℕ∞) ≤ b := by exact_mod_cast hb
    show _ / _ ≤ _ / _
    rw [div_le_div_iff₀ (hf.chance_pos hsb') (hg.chance_pos hsb'), chance_coe, chance_coe]
    have key : 0 ≤ ∑ y ∈ Finset.Icc s b, ∑ z ∈ Finset.Icc s b, ((z:ℝ) - y) * (f y * g z - f z * g y) := Finset.sum_nonneg fun y _ => Finset.sum_nonneg fun z _ => by
      rcases le_total y z with hyz | hyz
      · have h1 := pair y z hyz
        exact mul_nonneg (sub_nonneg.2 (by exact_mod_cast hyz)) (by linarith)
      · have h1 := pair z y hyz
        exact mul_nonneg_of_nonpos_of_nonpos (sub_nonpos.2 (by exact_mod_cast hyz)) (by linarith)
    have e : ∑ y ∈ Finset.Icc s b, ∑ z ∈ Finset.Icc s b, ((z:ℝ) - y) * (f y * g z - f z * g y) = 2 * ((∑ y ∈ Finset.Icc s b, (y:ℝ) * g y) * ∑ y ∈ Finset.Icc s b, f y) - 2 * ((∑ y ∈ Finset.Icc s b, (y:ℝ) * f y) * ∑ y ∈ Finset.Icc s b, g y) := by
      have e1 : ∀ y z : ℕ, ((z:ℝ) - y) * (f y * g z - f z * g y) = f y * (z * g z) - z * f z * g y - y * f y * g z + f z * (y * g y) := fun y z => by ring
      simp only [e1, Finset.sum_add_distrib, Finset.sum_sub_distrib]
      rw [← Finset.sum_mul_sum, ← Finset.sum_mul_sum, Finset.sum_comm (f := fun y z : ℕ => (z:ℝ) * f z * g y), Finset.sum_comm (f := fun y z : ℕ => f z * ((y:ℝ) * g y)), ← Finset.sum_mul_sum, ← Finset.sum_mul_sum]
      ring
    rw [e] at key; linarith
  induction b with
  | top => exact le_of_tendsto_of_tendsto (meanIn_limit hf hf1 s) (meanIn_limit hg hg1 s) (eventually_atTop.2 ⟨s, fin⟩)
  | coe b => exact fin b (by exact_mod_cast hsb)

lemma soft_summable (hm : 0 < m) (h0 : 0 ≤ θ) : Summable fun y : ℕ => (y:ℝ) * soft m θ y := (soft_mean hm h0).summable

/-- The slope of the log of the chance of a row, by its mean count. -/
lemma slope_meanIn {F : ℝ → ℕ → ℝ} {t : ℝ} (hm : 0 < m) (h0 : 0 ≤ θ) (e : F t = soft m θ) {s : ℕ} {b : ℕ∞} (hsb : (s : ℕ∞) ≤ b) : logSlope F s b t = (1 + m * θ)⁻¹ * (meanIn (soft m θ) s b - m) := by
  have law := soft_law hm h0
  have fin : ∀ b : ℕ, s ≤ b → (s * soft m θ s - (b + 1) * soft m θ (b + 1)) / chance (soft m θ) s (b : ℕ∞) = (1 + m * θ)⁻¹ * (meanIn (soft m θ) s (b : ℕ∞) - m) := fun b h => by
    have p := law.chance_pos (s := s) (b := (b : ℕ∞)) (by exact_mod_cast h)
    have e1 : ∑ y ∈ Finset.Icc s b, soft m θ y * ((y:ℝ) - m) = ∑ y ∈ Finset.Icc s b, (y:ℝ) * soft m θ y - m * chance (soft m θ) s (b : ℕ∞) := by
      rw [chance_coe, Finset.mul_sum, ← Finset.sum_sub_distrib]; exact Finset.sum_congr rfl fun y _ => by ring
    rw [← telescoped _ h, Finset.sum_congr rfl fun y _ => soft_step hm h0 y, ← Finset.mul_sum, e1]
    show _ = _ * ((∑ y ∈ Finset.Icc s b, (y:ℝ) * soft m θ y) / _ - m)
    field_simp
  unfold logSlope
  induction b with
  | top =>
    have p := law.chance_pos (s := s) (b := ⊤) le_top
    rw [e]
    show s * F t s / _ = _
    rw [e]
    have z : Tendsto (fun b : ℕ => ((b:ℝ) + 1) * soft m θ (b + 1)) atTop (𝓝 0) := by
      have := (tendsto_add_atTop_iff_nat 1).2 (soft_summable hm h0).tendsto_atTop_zero
      refine this.congr fun b => ?_
      push_cast; ring
    have l1 := (z.const_sub (s * soft m θ s)).div (chance_limit law.one s) p.ne'
    rw [sub_zero] at l1
    refine tendsto_nhds_unique l1 (((meanIn_limit law (soft_summable hm h0) s).sub_const m).const_mul _ |>.congr' ?_)
    filter_upwards [eventually_ge_atTop s] with b hb
    exact (fin b hb).symm
  | coe b =>
    rw [e]
    show (s * F t s - (b + 1) * F t (b + 1)) / _ = _
    rw [e]; exact fin b (by exact_mod_cast hsb)

/-- The sum of `n` times the mean count of each row. -/
noncomputable def meansOver (rows : List Row) (f : ℕ → ℝ) : ℝ := (rows.map fun r => r.n * meanIn f r.s r.b).sum

lemma slope_total {F : ℝ → ℕ → ℝ} {t : ℝ} (hr : PlainRows rows) (hm : 0 < m) (h0 : 0 ≤ θ) (e : F t = soft m θ) : totalSlope rows F t = (1 + m * θ)⁻¹ * (meansOver rows (soft m θ) - m * units rows) := by
  unfold totalSlope meansOver units
  rw [List.map_congr_left fun r mr => by rw [slope_meanIn hm h0 e (hr.legal r mr).order] ]
  induction rows with
  | nil => simp
  | cons r k ih =>
    have := ih ⟨fun q hq => hr.legal q (by simp [hq]), fun q hq => hr.plain q (by simp [hq])⟩
    simp only [List.map_cons, List.sum_cons, this]; ring

/-- Where the slope at the mean `M` is below 0 the best mean is below `M`; and where above, above. -/
lemma best_by_slope (hr : PlainRows rows) (he : EndsAndStarts rows) (h0 : 0 ≤ θ) (hM : 0 < M) (hb : BestMean rows θ m) :
    (meansOver rows (soft M θ) < M * units rows → m < M) ∧ (M * units rows < meansOver rows (soft M θ) → M < m) := by
  obtain ⟨hm, hbest⟩ := hb
  obtain ⟨F, hF, c, e⟩ := soft_climber h0
  obtain ⟨t₀, -, h2, h3, -⟩ := climber_one_best hF hr he
  have et : log m + c = t₀ := by
    by_contra hne
    have a := h3 _ hne
    have b := hbest (exp (t₀ - c)) (exp_pos _)
    rw [e (t₀ - c), sub_add_cancel] at b
    rw [← e, exp_log hm] at a
    linarith
  have eM : F (log M + c) = soft M θ := by rw [← e, exp_log hM]
  have a' : 0 < (1 + M * θ)⁻¹ := by positivity
  have st := slope_total hr hM h0 eM
  have zero := (h2 t₀).2 rfl
  have anti : ∀ t t', t ≤ t' → totalSlope rows F t' ≤ totalSlope rows F t := fun t t' h => by
    refine List.sum_le_sum fun r mr => mul_le_mul_of_nonneg_left ?_ (hr.legal r mr).weight.le
    exact (logSlope_falls hF (hr.legal r mr).order (tells_plain hr mr)).antitone h
  constructor
  · intro h
    by_contra hn
    have := anti (log M + c) t₀ (by rw [← et]; have := log_le_log hM (not_lt.1 hn); linarith)
    rw [zero, st] at this
    exact absurd this (not_le.2 (mul_neg_of_pos_of_neg a' (by linarith)))
  · intro h
    by_contra hn
    have := anti t₀ (log M + c) (by rw [← et]; have := log_le_log hm (not_lt.1 hn); linarith)
    rw [zero, st] at this
    exact absurd this (not_le.2 (mul_pos a' (by linarith)))

/-- With a larger `r` and a larger `q / p` every ratio of two masses is larger. -/
lemma ratio_rises {m m' θ θ' : ℝ} (hm : 0 < m) (hm' : 0 < m') (h0 : 0 < θ') (h : θ' ≤ θ) (hq : m * θ ≤ m' * θ') (y : ℕ) : soft m θ (y + 1) * soft m' θ' y ≤ soft m' θ' (y + 1) * soft m θ y := by
  have hθ : 0 < θ := h0.trans_le h
  have p := mul_pos ((soft_law hm hθ.le).pos y) ((soft_law hm' h0.le).pos y)
  have e : ∀ {m θ : ℝ}, 0 < m → 0 < θ → soft m θ (y + 1) = (1 / θ + y) * (m * θ / (1 + m * θ)) / (y + 1) * soft m θ y := fun {m θ} hm h0 => by
    have := soft_ratio hm h0.le y
    have a : (y:ℝ) + 1 ≠ 0 := by positivity
    have b : 1 + m * θ ≠ 0 := by positivity
    field_simp; linear_combination this
  rw [e hm hθ, e hm' h0]
  have a : (1 / θ + y) * (m * θ / (1 + m * θ)) / (y + 1) ≤ (1 / θ' + y) * (m' * θ' / (1 + m' * θ')) / (y + 1) := by
    refine div_le_div_of_nonneg_right (mul_le_mul ?_ ?_ (by positivity) (by positivity)) (by positivity)
    · have := one_div_le_one_div_of_le h0 h; linarith
    · rw [div_le_div_iff₀ (by positivity) (by positivity)]; nlinarith
  have := mul_le_mul_of_nonneg_right a p.le
  linarith

lemma meansOver_rises (hr : PlainRows rows) {m m' θ θ' : ℝ} (hm : 0 < m) (hm' : 0 < m') (h0 : 0 < θ') (h : θ' ≤ θ) (hq : m * θ ≤ m' * θ') : meansOver rows (soft m θ) ≤ meansOver rows (soft m' θ') :=
  List.sum_le_sum fun r mr => mul_le_mul_of_nonneg_left (meanIn_rises (soft_law hm (h0.trans_le h).le) (soft_law hm' h0.le) (soft_summable hm (h0.trans_le h).le) (soft_summable hm' h0.le) (ratio_rises hm hm' h0 h hq) (hr.legal r mr).order) (hr.legal r mr).weight.le

/-- The page's narrower upper limit: if with `r = 1 / θ₀` and `q / p = M θ₁` the mean counts of the rows are below `M` on average, every best mean over `[θ₀, θ₁]` is below `M`. -/
theorem best_mean_below (hr : PlainRows rows) (he : EndsAndStarts rows) (h0 : 0 < θ₀) (hM : 0 < M) (h : meansOver rows (soft (M * θ₁ / θ₀) θ₀) < M * units rows) (hθ : θ ∈ Icc θ₀ θ₁) (hb : BestMean rows θ m) : m < M := by
  have t0 : 0 < θ := h0.trans_le hθ.1
  have t1 : 0 < θ₁ := t0.trans_le hθ.2
  refine (best_by_slope hr he t0.le hM hb).1 (lt_of_le_of_lt (meansOver_rises hr hM (by positivity) h0 hθ.1 ?_) h)
  rw [div_mul_cancel₀ _ h0.ne']; exact mul_le_mul_of_nonneg_left hθ.2 hM.le

/-- The page's narrower lower limit, the other way round. -/
theorem best_mean_above (hr : PlainRows rows) (he : EndsAndStarts rows) (h0 : 0 < θ₀) (hM : 0 < M) (h : M * units rows < meansOver rows (soft (M * θ₀ / θ₁) θ₁)) (hθ : θ ∈ Icc θ₀ θ₁) (hb : BestMean rows θ m) : M < m := by
  have t0 : 0 < θ := h0.trans_le hθ.1
  have t1 : 0 < θ₁ := t0.trans_le hθ.2
  refine (best_by_slope hr he t0.le hM hb).2 (lt_of_lt_of_le h (meansOver_rises hr (by positivity) hM t0 hθ.2 ?_))
  rw [div_mul_cancel₀ _ t1.ne']; exact mul_le_mul_of_nonneg_left hθ.1 hM.le

end Surpyval.CountsBestMean

#print axioms Surpyval.CountsBestMean.best_mean_below
#print axioms Surpyval.CountsBestMean.best_mean_above
