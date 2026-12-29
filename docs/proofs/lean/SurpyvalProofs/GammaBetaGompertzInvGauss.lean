import SurpyvalProofs.GammaBetaGompertzPassageRange
import SurpyvalProofs.GammaBetaGompertzSplit
import SurpyvalProofs.GeneralLogConcave
import SurpyvalProofs.GammaBetaGompertzSharper

/-!
# The rows of an InverseGaussian

`docs/proofs/gamma_beta_gompertz.rst`: the log-likelihood of an InverseGaussian in `v = √λ / μ` and `h = √λ`, also at `v = 0` (an infinite mean); what each row's term is concave with; and Theorem 7, case 4: with an exact failure, and otherwise exact failures and running units, there is no more than one flat point.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaBetaGompertzInvGauss

open GammaDirectLaw GammaBetaGompertzSharper DirectSpacingsLaw DirectSpacingsFit GammaBetaGompertzPassage GammaBetaGompertzPassageRange

/-- The density of an InverseGaussian at the age `x > 0` (`InverseGaussian.df`). -/
noncomputable def igDens (mu lam x : ℝ) : ℝ := √(lam / (2 * π * x ^ 3)) * exp (-(lam * (x - mu) ^ 2 / (2 * mu ^ 2 * x)))

/-- The chance to live longer than the age `x` (`InverseGaussian.sf`). -/
noncomputable def igSurv (mu lam x : ℝ) : ℝ := ∫ y in Ioi x, igDens mu lam y

/-- The log-likelihood of the rows (`InverseGaussian.log_likelihood_at([mu, lam])`). -/
noncomputable def igLogLik (rows : List Row) (mu lam : ℝ) : ℝ := lawLogLik (igDens mu lam) (igSurv mu lam) rows

/-- The ages between which a row that is a range failed. -/
noncomputable def lowEnd (row : Row) : ℝ := match row.seen with
  | .failedAt x => x
  | .running x => x
  | .failedBy _ => 0
  | .failedBetween a _ => a

noncomputable def highEnd (row : Row) : WithTop ℝ := match row.seen with
  | .failedAt x => x
  | .running _ => ⊤
  | .failedBy x => x
  | .failedBetween _ b => b

/-- What a row adds, in `v` and `h`. -/
noncomputable def part (row : Row) (v h : ℝ) : ℝ := match row.seen with
  | .failedAt x => log (pasDens v h x)
  | _ => log (cum (highEnd row) v h - cum (lowEnd row) v h)

/-- The log-likelihood in `v` and `h`. -/
noncomputable def pasLik (rows : List Row) (v h : ℝ) : ℝ := (rows.map fun row => row.n * part row v h).sum

/-- The density in the two pairs of parameters. -/
lemma igDens_eq {v h x : ℝ} (hv : 0 < v) (hh : 0 < h) (hx : 0 < x) : igDens (h / v) (h ^ 2) x = pasDens v h x := by
  have s := sqrt_pos.2 hx
  have r := sq_sqrt hx.le
  have p : 0 < √(2 * π) := by positivity
  unfold igDens pasDens
  rw [phi_form, ← mul_div_assoc, div_mul_eq_mul_div, div_div]
  have e1 : √(h ^ 2 / (2 * π * x ^ 3)) = h / (x * √x * √(2 * π)) := by
    rw [sqrt_div (sq_nonneg h), sqrt_sq hh.le, sqrt_mul (by positivity), show x ^ 3 = x ^ 2 * x by ring, sqrt_mul (sq_nonneg x), sqrt_sq hx.le]; ring
  have e2 : -(h ^ 2 * (x - h / v) ^ 2 / (2 * (h / v) ^ 2 * x)) = -(1 / 2) * lo v h x ^ 2 := by
    unfold lo; rw [div_pow (h - v * x), r]; field_simp; ring
  rw [e1, e2]; ring

lemma ends_of {row : Row} (h : row.Plain) (hx : ∀ x, row.seen ≠ .failedAt x) : 0 ≤ lowEnd row ∧ (lowEnd row : WithTop ℝ) < highEnd row ∧ (row.seen ≠ .running (lowEnd row) → highEnd row < ⊤) ∧ ((∃ x, row.seen = .running x) → 0 < lowEnd row) := by
  obtain ⟨⟨-, -, hl⟩, ⟨h0, h1⟩, hs⟩ := h
  obtain ⟨seen, l, r, n⟩ := row
  simp only at h0 h1; subst h0 h1
  cases seen with
  | failedAt x => exact absurd rfl (hx x)
  | running x => exact ⟨hl.1, WithTop.coe_lt_top _, fun h => absurd rfl h, fun _ => hs x rfl⟩
  | failedBy x => exact ⟨le_rfl, WithTop.coe_lt_coe.2 hl.1, fun _ => WithTop.coe_lt_top _, fun ⟨y, hy⟩ => by cases hy⟩
  | failedBetween a b => exact ⟨hl.1, WithTop.coe_lt_coe.2 hl.2.1, fun _ => WithTop.coe_lt_top _, fun ⟨y, hy⟩ => by cases hy⟩

lemma surv_eq {v h x : ℝ} (hv : 0 < v) (hh : 0 < h) (hx : 0 ≤ x) : igSurv (h / v) (h ^ 2) x = 1 - cum x v h := by
  have e : igSurv (h / v) (h ^ 2) x = rangeChance x ⊤ v h := by
    unfold igSurv rangeChance
    have : stretch x ⊤ = Ioi x := by ext y; simp [stretch]
    rw [this]; exact setIntegral_congr_fun measurableSet_Ioi fun y hy => igDens_eq hv hh (hx.trans_lt hy)
  rw [e, range_chance hv hh hx (WithTop.coe_lt_top _)]; rfl

/-- The package's log-likelihood is this one. -/
theorem ig_lik {rows : List Row} (h : ∀ row ∈ rows, row.Plain) {v k : ℝ} (hv : 0 < v) (hk : 0 < k) : igLogLik rows (k / v) (k ^ 2) = pasLik rows v k := by
  have s0 : igSurv (k / v) (k ^ 2) 0 = 1 := by
    rw [surv_eq hv hk le_rfl]; have : cum ((0 : ℝ) : WithTop ℝ) v k = 0 := ite_eq_left le_rfl
    rw [this, sub_zero]
  unfold igLogLik pasLik
  rw [lawLogLik_whole h s0]
  refine congrArg List.sum (List.map_congr_left fun row hr => ?_)
  congr 2
  obtain ⟨⟨hn, -, hl⟩, ⟨h0, h1⟩, hs⟩ := h row hr
  obtain ⟨seen, l, r, n⟩ := row
  simp only at h0 h1; subst h0 h1
  have z : cum ((0 : ℝ) : WithTop ℝ) v k = 0 := ite_eq_left le_rfl
  cases seen with
  | failedAt x => exact congrArg log (igDens_eq hv hk hl.1)
  | running x => exact congrArg log (surv_eq hv hk hl.1)
  | failedBy x =>
    refine congrArg log ?_
    change igSurv _ _ 0 - igSurv _ _ x = cum x v k - cum (0 : ℝ) v k
    rw [surv_eq hv hk le_rfl, surv_eq hv hk hl.1.le]; ring
  | failedBetween a b =>
    refine congrArg log ?_
    change igSurv _ _ a - igSurv _ _ b = cum b v k - cum a v k
    rw [surv_eq hv hk hl.1, surv_eq hv hk (hl.1.trans hl.2.1.le)]; ring

/-! ## A unit still running -/

/-- `log(1 - e^{-s w})` is concave in `(s, w)` together. -/
lemma double_concave {s w s' w' a b : ℝ} (hs : 0 < s) (hw : 0 < w) (hs' : 0 < s') (hw' : 0 < w') (ha : 0 < a) (hb : 0 < b) (hab : a + b = 1) :
    a * log (1 - exp (-(s * w))) + b * log (1 - exp (-(s' * w'))) ≤ log (1 - exp (-((a * s + b * s') * (a * w + b * w')))) := by
  have conc := GeneralLogConcave.sev_law.log_below_concave
  have m1 : a * log s + b * log s' ≤ log (a * s + b * s') := by
    have := strictConcaveOn_log_Ioi.concaveOn.2 (mem_Ioi.2 hs) (mem_Ioi.2 hs') ha.le hb.le hab; simpa using this
  have m2 : a * log w + b * log w' ≤ log (a * w + b * w') := by
    have := strictConcaveOn_log_Ioi.concaveOn.2 (mem_Ioi.2 hw) (mem_Ioi.2 hw') ha.le hb.le hab; simpa using this
  have h1 := conc.2 (mem_univ (log s + log w)) (mem_univ (log s' + log w')) ha.le hb.le hab
  simp only [smul_eq_mul, exp_add, exp_log hs, exp_log hw, exp_log hs', exp_log hw'] at h1
  rw [← exp_add] at h1
  refine h1.trans ?_
  have p1 : 0 < a * s + b * s' := by positivity
  have p2 : 0 < a * w + b * w' := by positivity
  have h2 : exp (a * (log s + log w) + b * (log s' + log w')) ≤ (a * s + b * s') * (a * w + b * w') := by
    rw [← le_log_iff_exp_le (mul_pos p1 p2), log_mul p1.ne' p2.ne']; linarith
  have h3 := exp_pos (a * (log s + log w) + b * (log s' + log w'))
  have h4 : exp (-exp (a * (log s + log w) + b * (log s' + log w'))) < 1 := exp_lt_one_iff.2 (by linarith)
  exact log_le_log (by linarith) (by have := exp_le_exp.2 (neg_le_neg h2); linarith)

/-- The exponent of the density of the places `s` that the path can be in at the age, given that it has not passed. -/
noncomputable def place (x : ℝ) (p : ℝ × ℝ) (s : ℝ) : ℝ := normal.h (s - lo p.1 p.2 x) + log (1 - exp (-(s * (2 * p.2 / √x))))

lemma place_exp {x : ℝ} (hx : 0 < x) {p : ℝ × ℝ} (hp : 0 < p.2) {s : ℝ} (hs : 0 < s) : exp (place x p s) = normal.phi (s - lo p.1 p.2 x) - exp (2 * p.1 * p.2) * normal.phi (s + hi p.1 p.2 x) := by
  have sx := sqrt_pos.2 hx
  have h0 : 0 < s * (2 * p.2 / √x) := by positivity
  have h1 : exp (-(s * (2 * p.2 / √x))) < 1 := exp_lt_one_iff.2 (by linarith)
  unfold place
  rw [exp_add, exp_log (by linarith), mul_sub, mul_one]
  change normal.phi _ - normal.phi _ * _ = _
  congr 1
  have r := sq_sqrt hx.le
  have key : exp (-(1 / 2) * (s - lo p.1 p.2 x) ^ 2) * exp (-(s * (2 * p.2 / √x))) = exp (2 * p.1 * p.2) * exp (-(1 / 2) * (s + hi p.1 p.2 x) ^ 2) := by
    rw [← exp_add, ← exp_add]; congr 1
    unfold lo hi; field_simp; rw [r]; ring
  rw [phi_form, phi_form, div_mul_eq_mul_div, key]; ring

/-- The chance to run past `x` as an integral over the place at `x`. -/
lemma run_form {x : ℝ} (hx : 0 < x) {p : ℝ × ℝ} (hp : 0 < p.2) : IntegrableOn (fun s => exp (place x p s)) (Ioi 0) ∧ 1 - pas p.1 p.2 x = ∫ s in Ioi 0, exp (place x p s) := by
  have i1 : Integrable fun s => normal.phi (s - lo p.1 p.2 x) := normal.integrable_phi.comp_sub_right _
  have i2 : Integrable fun s => exp (2 * p.1 * p.2) * normal.phi (s + hi p.1 p.2 x) := (normal.integrable_phi.comp_add_right _).const_mul _
  have e : EqOn (fun s => exp (place x p s)) (fun s => normal.phi (s - lo p.1 p.2 x) - exp (2 * p.1 * p.2) * normal.phi (s + hi p.1 p.2 x)) (Ioi 0) := fun s hs => place_exp hx hp hs
  refine ⟨(i1.sub i2).integrableOn.congr_fun e.symm measurableSet_Ioi, ?_⟩
  rw [setIntegral_congr_fun measurableSet_Ioi e, integral_sub i1.integrableOn i2.integrableOn, integral_const_mul]
  have s1 : ∫ s in Ioi (0 : ℝ), normal.phi (s - lo p.1 p.2 x) = normal.S (-lo p.1 p.2 x) := by
    have := (measurePreserving_sub_right volume (lo p.1 p.2 x)).setIntegral_preimage_emb (measurableEmbedding_subRight _) normal.phi (Ioi (-lo p.1 p.2 x))
    have q : (fun s => s - lo p.1 p.2 x) ⁻¹' Ioi (-lo p.1 p.2 x) = Ioi 0 := by ext s; simp
    rw [q] at this; exact this
  have s2 : ∫ s in Ioi (0 : ℝ), normal.phi (s + hi p.1 p.2 x) = normal.S (hi p.1 p.2 x) := by
    have := (measurePreserving_add_right volume (hi p.1 p.2 x)).setIntegral_preimage_emb (measurableEmbedding_addRight _) normal.phi (Ioi (hi p.1 p.2 x))
    have q : (fun s => s + hi p.1 p.2 x) ⁻¹' Ioi (hi p.1 p.2 x) = Ioi 0 := by ext s; simp
    rw [q] at this; exact this
  have s3 : normal.S (-lo p.1 p.2 x) = 1 - normal.S (lo p.1 p.2 x) := by
    have even : normal.mirror.phi = normal.phi := by funext w; rw [normal.mirror_phi, phi_form, phi_form]; congr 2; ring
    have : normal.S (-lo p.1 p.2 x) = normal.F (lo p.1 p.2 x) := by rw [normal.S_eq, neg_neg]; unfold Law.F; rw [even]
    rw [this]; linarith [normal.F_add_S (lo p.1 p.2 x)]
  rw [s1, s2, s3]; unfold pas direct turned; ring

lemma upHalf_convex : Convex ℝ {p : ℝ × ℝ | 0 < p.2} := (convex_Ioi (0 : ℝ)).linear_preimage (LinearMap.snd ℝ ℝ ℝ)

/-- The log of the chance to run past an age is concave in `(v, h)` together, for `h > 0` and any `v`. -/
theorem running_concave {x : ℝ} (hx : 0 < x) : ConcaveOn ℝ {p : ℝ × ℝ | 0 < p.2} fun p => log (1 - pas p.1 p.2 x) := by
  have sx := sqrt_pos.2 hx
  have h := GammaBetaGompertzSplit.log_mass_concave (P := ℝ × ℝ) upHalf_convex (Z := fun _ => Ioi (0 : ℝ)) (p := place x) (fun _ _ => isOpen_Ioi) (fun _ _ => ordConnected_Ioi) (fun _ _ => nonempty_Ioi) (fun p hp => ?_) (fun p hp => (run_form hx hp).1) ?_
  · exact h.congr fun p hp => by rw [(run_form hx hp).2]
  · refine ContinuousOn.add (Continuous.continuousOn ?_) (ContinuousOn.log (by fun_prop) fun s hs => ?_)
    · exact normal.smooth.continuous.comp (by fun_prop)
    · have hs : 0 < s := hs
      have hp : 0 < p.2 := hp
      have h0 : 0 < s * (2 * p.2 / √x) := by positivity
      have : exp (-(s * (2 * p.2 / √x))) < 1 := exp_lt_one_iff.2 (by linarith)
      exact (sub_pos.2 this).ne'
  · intro p hp q hq a b ha hb hab s hs t ht
    have hs : 0 < s := hs
    have ht : 0 < t := ht
    have hp : 0 < p.2 := hp
    have hq : 0 < q.2 := hq
    refine ⟨mem_Ioi.2 (by positivity), ?_⟩
    have h1 := double_concave hs (show 0 < 2 * p.2 / √x by positivity) ht (show 0 < 2 * q.2 / √x by positivity) ha hb hab
    have e1 : a * (2 * p.2 / √x) + b * (2 * q.2 / √x) = 2 * (a • p + b • q).2 / √x := by simp only [Prod.snd_add, Prod.smul_snd, smul_eq_mul]; ring
    rw [e1] at h1
    have e2 : a * s + b * t - lo (a • p + b • q).1 (a • p + b • q).2 x = a * (s - lo p.1 p.2 x) + b * (t - lo q.1 q.2 x) := by
      unfold lo; simp only [Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul]; ring
    have h2 : a * normal.h (s - lo p.1 p.2 x) + b * normal.h (t - lo q.1 q.2 x) ≤ normal.h (a * (s - lo p.1 p.2 x) + b * (t - lo q.1 q.2 x)) := by
      change a * (-(1 / 2) * (s - lo p.1 p.2 x) ^ 2 - log √(2 * π)) + b * (-(1 / 2) * (t - lo q.1 q.2 x) ^ 2 - log √(2 * π)) ≤ -(1 / 2) * (a * (s - lo p.1 p.2 x) + b * (t - lo q.1 q.2 x)) ^ 2 - log √(2 * π)
      generalize s - lo p.1 p.2 x = X
      generalize t - lo q.1 q.2 x = Y
      obtain rfl : b = 1 - a := by linarith
      nlinarith [mul_nonneg (mul_nonneg ha.le hb.le) (sq_nonneg (X - Y))]
    unfold place
    rw [e2]; linarith

/-! ## An exact failure -/

/-- An exact failure's term, `log h - (h - v x)² / 2 x` and a constant. -/
lemma exact_form {v h x : ℝ} (hh : 0 < h) (hx : 0 < x) : log (pasDens v h x) = log h - (h - v * x) ^ 2 / (2 * x) - (log (x * √x) + log (√(2 * π))) := by
  have s := sqrt_pos.2 hx
  have r := sq_sqrt hx.le
  have p : 0 < √(2 * π) := by positivity
  unfold pasDens
  rw [phi_form, log_mul (by positivity) (by positivity), log_div hh.ne' (by positivity), log_div (exp_pos _).ne' p.ne', log_exp]
  unfold lo; rw [div_pow, r]; ring

/-- It is strictly concave. -/
lemma exact_strict {x : ℝ} (hx : 0 < x) : StrictConcaveOn ℝ {p : ℝ × ℝ | 0 < p.2} fun p => log (pasDens p.1 p.2 x) := by
  refine ⟨upHalf_convex, fun p hp q hq hpq a b ha hb hab => ?_⟩
  have hp0 : 0 < p.2 := hp
  have hq0 : 0 < q.2 := hq
  have hm : 0 < (a • p + b • q).2 := upHalf_convex hp hq ha.le hb.le hab
  simp only [smul_eq_mul]
  rw [exact_form hp0 hx, exact_form hq0 hx, exact_form hm hx]
  generalize log (x * √x) + log √(2 * π) = C
  have e : (a • p + b • q).2 - (a • p + b • q).1 * x = a * (p.2 - p.1 * x) + b * (q.2 - q.1 * x) := by simp only [Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul]; ring
  rw [e]
  have sq : (a * (p.2 - p.1 * x) + b * (q.2 - q.1 * x)) ^ 2 = a * (p.2 - p.1 * x) ^ 2 + b * (q.2 - q.1 * x) ^ 2 - a * b * ((p.2 - p.1 * x) - (q.2 - q.1 * x)) ^ 2 := by
    obtain rfl : b = 1 - a := by linarith
    ring
  have key : ∀ U V W : ℝ, (a * U + b * V - a * b * W) / (2 * x) = a * (U / (2 * x)) + b * (V / (2 * x)) - a * b * W / (2 * x) := fun U V W => by ring
  rw [sq, key]
  have hC : C = a * C + b * C := by rw [← add_mul, hab, one_mul]
  have nn : 0 ≤ a * b * ((p.2 - p.1 * x) - (q.2 - q.1 * x)) ^ 2 / (2 * x) := by positivity
  by_cases h2 : p.2 = q.2
  · have h1 : p.1 ≠ q.1 := fun h1 => hpq (Prod.ext h1 h2)
    have d : (p.2 - p.1 * x) - (q.2 - q.1 * x) ≠ 0 := by
      rw [h2]; intro hc
      exact h1 (mul_right_cancel₀ hx.ne' (by linarith : p.1 * x = q.1 * x))
    have pos : 0 < a * b * ((p.2 - p.1 * x) - (q.2 - q.1 * x)) ^ 2 / (2 * x) := by positivity
    have e3 : (a • p + b • q).2 = q.2 := by simp only [Prod.snd_add, Prod.smul_snd, smul_eq_mul, h2]; rw [← add_mul, hab, one_mul]
    rw [e3]
    have e4 : a * log p.2 + b * log q.2 = log q.2 := by rw [h2, ← add_mul, hab, one_mul]
    linarith
  · have h3 := strictConcaveOn_log_Ioi.2 (mem_Ioi.2 hp0) (mem_Ioi.2 hq0) h2 ha hb hab
    have e3 : (a • p + b • q).2 = a • p.2 + b • q.2 := by simp
    rw [← e3] at h3
    simp only [smul_eq_mul] at h3
    linarith

/-! ## Theorem 7, case 4 -/

/-- Followed: a failure at a known age, or still running. -/
def Followed (row : Row) : Prop := (∃ x, row.seen = .failedAt x) ∨ ∃ x, row.seen = .running x

lemma cum_age {x : ℝ} (hx : 0 < x) (v h : ℝ) : cum (x : WithTop ℝ) v h = pas v h x := ite_eq_right (not_le.2 hx)

lemma part_followed {row : Row} (h : row.Plain) (hf : Followed row) : ConcaveOn ℝ {p : ℝ × ℝ | 0 < p.2} (fun p => part row p.1 p.2) ∧ ((∃ x, row.seen = .failedAt x) → StrictConcaveOn ℝ {p : ℝ × ℝ | 0 < p.2} fun p => part row p.1 p.2) := by
  obtain ⟨⟨-, hl0, hl⟩, -, hs⟩ := h
  obtain ⟨seen, l, r, n⟩ := row
  rcases hf with ⟨x, hx⟩ | ⟨x, hx⟩ <;> (simp only at hx; subst hx)
  · have st := exact_strict (lt_of_le_of_lt hl0 hl.1)
    exact ⟨st.concaveOn, fun _ => st⟩
  · have x0 : 0 < x := hs x rfl
    refine ⟨(running_concave x0).congr fun p _ => ?_, fun ⟨y, hy⟩ => by simp at hy⟩
    change _ = log (1 - cum x p.1 p.2)
    rw [cum_age x0]

/-- With an exact failure, and otherwise exact failures and running units, the log-likelihood is strictly concave in `(v, h)`, for `h > 0` and any `v`. -/
theorem followed_strict {rows : List Row} (h : ∀ row ∈ rows, row.Plain ∧ Followed row) (hf : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x) : StrictConcaveOn ℝ {p : ℝ × ℝ | 0 < p.2} fun p => pasLik rows p.1 p.2 := by
  refine ⟨upHalf_convex, fun p hp q hq hpq a b ha hb hab => ?_⟩
  obtain ⟨row, hr, hx⟩ := hf
  have := List.sum_lt_sum (l := rows) (fun r => a * (r.n * part r p.1 p.2) + b * (r.n * part r q.1 q.2)) (fun r => r.n * part r (a • p + b • q).1 (a • p + b • q).2) (fun r hr => ?_) ⟨row, hr, ?_⟩
  · rw [List.sum_map_add, List.sum_map_mul_left, List.sum_map_mul_left] at this
    exact this
  · have := mul_le_mul_of_nonneg_left ((part_followed (h r hr).1 (h r hr).2).1.2 hp hq ha.le hb.le hab) (h r hr).1.1.1.le
    simp only [smul_eq_mul] at this; linarith
  · have := mul_lt_mul_of_pos_left (((part_followed (h row hr).1 (h row hr).2).2 hx).2 hp hq hpq ha hb hab) (h row hr).1.1.1
    simp only [smul_eq_mul] at this; linarith

/-- Where a function is flat it is flat along every way through the place. -/
lemma flat_along {F : ℝ × ℝ → ℝ} {z z' : ℝ × ℝ} (flat : HasFDerivAt F (0 : ℝ × ℝ →L[ℝ] ℝ) z) {c : ℝ → ℝ × ℝ} (hc : HasDerivAt c z' 0) (h0 : c 0 = z) : HasDerivAt (fun t => F (c t)) 0 0 := by
  rw [← h0] at flat
  exact (HasFDerivAt.comp_hasDerivAt (0 : ℝ) flat hc).congr_deriv (show (0 : ℝ × ℝ →L[ℝ] ℝ) z' = (0 : ℝ) from rfl)

/-- A flat place in `(μ, λ)` is one in `(v, h) = (√λ / μ, √λ)`. -/
lemma flat_moves {F G : ℝ → ℝ → ℝ} (link : ∀ v k, 0 < v → 0 < k → F (k / v) (k ^ 2) = G v k) {m l : ℝ} (hm : 0 < m) (hl : 0 < l) (flat : HasFDerivAt (fun p : ℝ × ℝ => F p.1 p.2) (0 : ℝ × ℝ →L[ℝ] ℝ) (m, l)) (y : ℝ × ℝ) :
    HasDerivAt (fun t : ℝ => (fun p : ℝ × ℝ => G p.1 p.2) ((√l / m, √l) + t • (y - (√l / m, √l)))) 0 0 := by
  have s := sqrt_pos.2 hl
  set u := y.1 - √l / m with hu
  set w := y.2 - √l with hw
  have line : ∀ c d : ℝ, HasDerivAt (fun t : ℝ => c + t * d) d 0 := fun c d => by simpa using ((hasDerivAt_id (0 : ℝ)).mul_const d).const_add c
  have v0 : 0 < √l / m + 0 * u := by rw [zero_mul, add_zero]; exact div_pos s hm
  have k0 : 0 < √l + 0 * w := by rw [zero_mul, add_zero]; exact s
  have e0 : ((√l + 0 * w) / (√l / m + 0 * u), (√l + 0 * w) ^ 2) = ((m, l) : ℝ × ℝ) := by
    rw [zero_mul, zero_mul, add_zero, add_zero, sq_sqrt hl.le]; congr 1; field_simp
  have d := ((line √l w).div (line (√l / m) u) v0.ne').prodMk ((line √l w).pow 2)
  refine (flat_along flat d e0).congr_of_eventuallyEq ?_
  filter_upwards [(line (√l / m) u).continuousAt.eventually (lt_mem_nhds v0), (line √l w).continuousAt.eventually (lt_mem_nhds k0)] with t h1 h2
  have e1 : ((√l / m, √l) + t • (y - (√l / m, √l)) : ℝ × ℝ) = (√l / m + t * u, √l + t * w) := by ext1 <;> simp [hu, hw]
  simp only [e1]
  exact (link _ _ h1 h2).symm

lemma lower_of_level {F : ℝ × ℝ → ℝ} {J : Set (ℝ × ℝ)} (conc : StrictConcaveOn ℝ J F) {z w : ℝ × ℝ} (hz : z ∈ J) (level : ∀ y, HasDerivAt (fun t : ℝ => F (z + t • (y - z))) 0 0) (hw : w ∈ J) (hne : w ≠ z) : F w < F z :=
  GeneralBest.highest_lt conc (GeneralBest.highest_of_flat conc.concaveOn hz fun y _ => level y) hw hne

/-- **Theorem 7, case 4** of gamma_beta_gompertz.rst: an InverseGaussian with an exact failure, and otherwise exact failures and running units. Where the slope of the log-likelihood is zero in both parameters, every other InverseGaussian has a lower one: there is no more than one such point, and it is the best answer. -/
theorem invgauss_one_flat {rows : List Row} (h : ∀ row ∈ rows, row.Plain ∧ Followed row) (hf : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x) {mu lam : ℝ} (hm : 0 < mu) (hl : 0 < lam)
    (flat : HasFDerivAt (fun p : ℝ × ℝ => igLogLik rows p.1 p.2) (0 : ℝ × ℝ →L[ℝ] ℝ) (mu, lam)) {mu' lam' : ℝ} (hm' : 0 < mu') (hl' : 0 < lam') (hne : (mu', lam') ≠ (mu, lam)) : igLogLik rows mu' lam' < igLogLik rows mu lam := by
  have plain : ∀ row ∈ rows, row.Plain := fun row hr => (h row hr).1
  have pair : ∀ {m l : ℝ}, 0 < m → 0 < l → igLogLik rows m l = pasLik rows (√l / m) √l := fun {m l} hm hl => by
    have s := sqrt_pos.2 hl
    have e1 : √l / (√l / m) = m := by field_simp
    rw [← ig_lik plain (div_pos s hm) s, sq_sqrt hl.le, e1]
  have hC : Convex ℝ {p : ℝ × ℝ | 0 < p.1 ∧ 0 < p.2} := ((convex_Ioi (0 : ℝ)).linear_preimage (LinearMap.fst ℝ ℝ ℝ)).inter ((convex_Ioi (0 : ℝ)).linear_preimage (LinearMap.snd ℝ ℝ ℝ))
  have strict := (followed_strict h hf).subset (show {p : ℝ × ℝ | 0 < p.1 ∧ 0 < p.2} ⊆ _ from fun p hp => hp.2) hC
  have s := sqrt_pos.2 hl
  have s' := sqrt_pos.2 hl'
  have z : ((√lam / mu, √lam) : ℝ × ℝ) ∈ {p : ℝ × ℝ | 0 < p.1 ∧ 0 < p.2} := ⟨div_pos s hm, s⟩
  have z' : ((√lam' / mu', √lam') : ℝ × ℝ) ∈ {p : ℝ × ℝ | 0 < p.1 ∧ 0 < p.2} := ⟨div_pos s' hm', s'⟩
  rw [pair hm hl, pair hm' hl']
  have level := flat_moves (F := igLogLik rows) (G := pasLik rows) (fun v k hv hk => ig_lik plain hv hk) hm hl flat
  have ne : ((√lam' / mu', √lam') : ℝ × ℝ) ≠ (√lam / mu, √lam) := fun hc => hne ?_
  · have key := lower_of_level strict z level z' ne
    exact key
  have c1 : √lam' = √lam := congrArg Prod.snd hc
  have c2 : √lam' / mu' = √lam / mu := congrArg Prod.fst hc
  have c3 : lam' = lam := by rw [← sq_sqrt hl.le, ← sq_sqrt hl'.le, c1]
  rw [c1, div_eq_div_iff hm'.ne' hm.ne'] at c2
  have c4 : mu = mu' := mul_left_cancel₀ s.ne' c2
  rw [c3, c4]

end Surpyval.GammaBetaGompertzInvGauss

#print axioms Surpyval.GammaBetaGompertzInvGauss.running_concave
#print axioms Surpyval.GammaBetaGompertzInvGauss.invgauss_one_flat
