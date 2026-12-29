import SurpyvalProofs.FirstPageFamilies
import SurpyvalProofs.GeneralLogConcave
import SurpyvalProofs.LogisticEntry

/-!
# The families of the page: Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel, GumbelLEV and DiscreteWeibull

The page "Proofs That a Fit Has a Solution". Each family is a `Family` of `FirstPageFamilies.lean`, with the distribution
function, the density and the parameters that SurPyval has (`weibull_member` and so on). So each theorem `family_...` there
holds for each of them. For Theorems 2 and 3 that is written out below, family by family.
-/

open Real Set Filter Topology

namespace Surpyval.FirstPageMembers

open FirstPageLaw FirstPageRows FirstPageLooked FirstPageFamilies

/-! ## The four laws of the table -/

/-- The smallest extreme value (Weibull, Gumbel): `h w = w - e^w`. -/
noncomputable def smallest : Law where
  h w := w - exp w
  h' w := 1 - exp w
  F w := 1 - exp (-exp w)
  slope w := (hasDerivAt_id w).sub (hasDerivAt_exp w)
  falls _ _ h := sub_lt_sub_left (exp_lt_exp.mpr h) 1
  dens w := (((hasDerivAt_exp w).neg.exp).const_sub 1).congr_deriv (by
    rw [sub_eq_add_neg, exp_add]; simp only [Pi.neg_apply]; ring)
  bot := GeneralLogConcave.sev_law.low
  top := GeneralLogConcave.sev_law.high

/-- The largest extreme value (GumbelLEV): `h w = -w - e^(-w)`, the mirror image. -/
noncomputable def largest : Law where
  h w := -w - exp (-w)
  h' w := -1 + exp (-w)
  F w := exp (-exp (-w))
  slope w := by
    have := (hasDerivAt_neg w).sub (hasDerivAt_neg w).exp
    exact this.congr_deriv (by ring)
  falls _ _ h := add_lt_add_of_le_of_lt le_rfl (exp_lt_exp.mpr (neg_lt_neg h))
  dens w := ((hasDerivAt_neg w).exp.neg.exp).congr_deriv (by
    rw [sub_eq_add_neg, exp_add]; simp only [Pi.neg_apply]; ring)
  bot := by
    have t := (smallest.top.comp tendsto_neg_atBot_atTop).const_sub 1
    rw [sub_self] at t
    exact t.congr fun w => by simp [smallest]
  top := by
    have t := (smallest.bot.comp tendsto_neg_atTop_atBot).const_sub 1
    rw [sub_zero] at t
    exact t.congr fun w => by simp [smallest]

/-- The logistic law (LogLogistic, Logistic): `h w = w - 2 log (1 + e^w)`. -/
noncomputable def logistic : Law where
  h w := w - 2 * log (1 + exp w)
  h' w := 1 - 2 * (exp w / (1 + exp w))
  F := LS.logisF 0 1
  slope w := by
    have h1 : HasDerivAt (fun w => 1 + exp w) (exp w) w := (hasDerivAt_exp w).const_add 1
    exact (hasDerivAt_id w).sub ((h1.log (by positivity)).const_mul 2)
  falls u v h := by
    have : exp u / (1 + exp u) < exp v / (1 + exp v) := by
      rw [div_lt_div_iff₀ (by positivity) (by positivity)]
      nlinarith [exp_lt_exp.mpr h]
    simp only; linarith
  dens w := (LS.hasDeriv_logisF one_pos 0 w).congr_deriv (by
    have hp : 0 < 1 + exp w := by positivity
    have e : exp (w - 2 * log (1 + exp w)) = exp w / (1 + exp w) ^ 2 := by
      rw [exp_sub, two_mul, exp_add, exp_log hp, sq]
    rw [e, LS.logisDens]
    simp only [sub_zero, div_one, one_mul, exp_neg]
    have := exp_pos w
    field_simp
    ring)
  bot := (LS.logisF_ends one_pos 0).1
  top := (LS.logisF_ends one_pos 0).2

/-- The normal law (LogNormal, Normal): `h w = -w² / 2 - log √(2 π)`. -/
noncomputable def normal : Law where
  h w := -w ^ 2 / 2 - log (√(2 * π))
  h' w := -w
  F w := area w / allArea
  slope w := by
    refine (((hasDerivAt_pow 2 w).neg.div_const 2).sub_const _).congr_deriv ?_
    norm_num; ring
  falls _ _ h := neg_lt_neg h
  dens w := ((hasDeriv_area w).div_const allArea).congr_deriv (by
    rw [exp_sub, exp_log (by positivity), allArea_eq, bell])
  bot := by
    refine GeneralLogConcave.normal_law.low.congr fun w => ?_
    rw [MeasureTheory.integral_div, allArea_eq]; rfl
  top := by
    refine GeneralLogConcave.normal_law.high.congr fun w => ?_
    rw [MeasureTheory.integral_div, allArea_eq]; rfl

lemma smallest_second : ContDiff ℝ 2 smallest.h := contDiff_id.sub contDiff_exp
lemma largest_second : ContDiff ℝ 2 largest.h := contDiff_neg.sub (contDiff_exp.comp contDiff_neg)
lemma logistic_second : ContDiff ℝ 2 logistic.h :=
  contDiff_id.sub (contDiff_const.mul ((contDiff_const.add contDiff_exp).log fun w => by positivity))
lemma normal_second : ContDiff ℝ 2 normal.h := ((contDiff_id.pow 2).neg.div_const 2).sub contDiff_const

/-! ## The parameters -/

/-- `(μ, σ)`, with `σ > 0`. -/
def spreads : Set (ℝ × ℝ) := {θ | 0 < θ.2}

/-- `(a, b) = (μ / σ, 1 / σ)`; and back, `μ = a / b` and `σ = 1 / b`. -/
noncomputable def turn (θ : ℝ × ℝ) : ℝ × ℝ := (θ.1 / θ.2, 1 / θ.2)

/-- `(alpha, beta)`, both above 0. -/
def scales : Set (ℝ × ℝ) := {θ | 0 < θ.1 ∧ 0 < θ.2}

/-- `(a, b) = (beta log alpha, beta)`, as `μ = log alpha` and `σ = 1 / beta`. -/
noncomputable def ofScale (θ : ℝ × ℝ) : ℝ × ℝ := (θ.2 * log θ.1, θ.2)

/-- ... and back. -/
noncomputable def toScale (p : ℝ × ℝ) : ℝ × ℝ := (exp (p.1 / p.2), p.2)

/-- `(q, beta)`, with `0 < q < 1` and `beta > 0`. -/
def shares : Set (ℝ × ℝ) := {θ | (0 < θ.1 ∧ θ.1 < 1) ∧ 0 < θ.2}

/-- `(a, b) = (-log (-log q), beta)`. -/
noncomputable def ofShare (θ : ℝ × ℝ) : ℝ × ℝ := (-log (-log θ.1), θ.2)

/-- ... and back. -/
noncomputable def toShare (p : ℝ × ℝ) : ℝ × ℝ := (exp (-exp (-p.1)), p.2)

lemma turn_smooth : ContDiffOn ℝ 2 turn {θ : ℝ × ℝ | 0 < θ.2} := fun θ hθ => by
  have h : θ.2 ≠ 0 := ne_of_gt hθ
  exact ((contDiffAt_fst.div contDiffAt_snd h).prodMk (contDiffAt_const.div contDiffAt_snd h)).contDiffWithinAt

lemma turn_turn {θ : ℝ × ℝ} (h : 0 < θ.2) : turn (turn θ) = θ := by
  have := h.ne'
  ext <;> simp only [turn] <;> field_simp

/-- What is left to show for a family in `(μ, σ)`. -/
lemma of_spread {L : Law} {k : Clock} {F f : ℝ × ℝ → ℝ → ℝ} (h2 : ContDiff ℝ 2 L.h)
    (hF : ∀ m s : ℝ, 0 < s → ∀ x, k.Ok x → F (m, s) x = L.F ((k.at x - m) / s))
    (h0 : k = .log → ∀ m s : ℝ, 0 < s → F (m, s) 0 = 0)
    (hf : ∀ m s : ℝ, 0 < s → ∀ x, k.Ok x → f (m, s) x = L.φ ((k.at x - m) / s) / s * (if k = .log then 1 / x else 1)) :
    Family L k spreads turn turn F f where
  second := h2
  isOpen := isOpen_lt continuous_const continuous_snd
  smooth := turn_smooth
  smooth' := turn_smooth
  maps θ hθ := show 0 < 1 / θ.2 from one_div_pos.mpr hθ
  maps' p hp := show 0 < 1 / p.2 from one_div_pos.mpr hp
  left θ hθ := turn_turn hθ
  right p hp := turn_turn hp
  dist := by
    rintro ⟨m, s⟩ hs x hx
    rw [hF m s hs x hx]; congr 1; simp only [turn]; ring
  dist_zero := by rintro e ⟨m, s⟩ hs; exact h0 e m s hs
  dens := by
    rintro ⟨m, s⟩ hs x hx
    rw [hf m s hs x hx, show (turn (m, s)).2 * k.at x - (turn (m, s)).1 = (k.at x - m) / s by simp only [turn]; ring]
    simp only [turn]; ring

lemma ofScale_smooth : ContDiffOn ℝ 2 ofScale scales := fun _ hθ =>
  ((contDiffAt_snd.mul (contDiffAt_fst.log hθ.1.ne')).prodMk contDiffAt_snd).contDiffWithinAt

lemma toScale_smooth : ContDiffOn ℝ 2 toScale half := fun _ hp =>
  ((contDiffAt_fst.div contDiffAt_snd (ne_of_gt hp)).exp.prodMk contDiffAt_snd).contDiffWithinAt

/-- What is left to show for a family in `(alpha, beta)`. -/
lemma of_scale {L : Law} {F f : ℝ × ℝ → ℝ → ℝ} (h2 : ContDiff ℝ 2 L.h)
    (hF : ∀ a b : ℝ, 0 < a → 0 < b → ∀ x, 0 < x → F (a, b) x = L.F (b * log x - b * log a))
    (h0 : ∀ a b : ℝ, 0 < a → 0 < b → F (a, b) 0 = 0)
    (hf : ∀ a b : ℝ, 0 < a → 0 < b → ∀ x, 0 < x → f (a, b) x = b * L.φ (b * log x - b * log a) / x) :
    Family L .log scales ofScale toScale F f where
  second := h2
  isOpen := (isOpen_lt continuous_const continuous_fst).and (isOpen_lt continuous_const continuous_snd)
  smooth := ofScale_smooth
  smooth' := toScale_smooth
  maps θ hθ := hθ.2
  maps' p hp := ⟨exp_pos _, hp⟩
  left := by
    rintro ⟨a, b⟩ ⟨ha, hb⟩
    have hb' : b ≠ 0 := ne_of_gt hb
    simp only [ofScale, toScale]
    rw [mul_div_cancel_left₀ _ hb', exp_log ha]
  right := by
    rintro ⟨a, b⟩ hb
    have hb' : b ≠ 0 := ne_of_gt hb
    simp only [ofScale, toScale, log_exp]
    rw [mul_div_cancel₀ _ hb']
  dist := by rintro ⟨a, b⟩ ⟨ha, hb⟩ x hx; exact hF a b ha hb x hx
  dist_zero := by rintro - ⟨a, b⟩ ⟨ha, hb⟩; exact h0 a b ha hb
  dens := by
    rintro ⟨a, b⟩ ⟨ha, hb⟩ x hx
    rw [hf a b ha hb x hx, ite_eq_left rfl, mul_one_div]; rfl

/-- `(x / alpha) ^ beta` through the logs. -/
lemma ratio_rpow {a b x : ℝ} (ha : 0 < a) (hx : 0 < x) : (x / a) ^ b = exp (b * log x - b * log a) := by
  rw [rpow_def_of_pos (div_pos hx ha), log_div hx.ne' ha.ne']; congr 1; ring

lemma ratio_rpow_sub_one {a b x : ℝ} (ha : 0 < a) (hx : 0 < x) :
    b / a * (x / a) ^ (b - 1) = b * exp (b * log x - b * log a) / x := by
  rw [← ratio_rpow ha hx, rpow_sub_one (div_pos hx ha).ne']; field_simp

/-! ## The families -/

/-- `Weibull(alpha, beta)`: `S(x) = exp(-(x / alpha) ^ beta)`; `surv` and `dens` are those of `Definitions.lean`. -/
theorem weibull_member : Family smallest .log scales ofScale toScale (fun θ x => 1 - surv θ.1 θ.2 x)
    (fun θ x => dens θ.1 θ.2 x) := by
  refine of_scale smallest_second (fun a b ha hb x hx => ?_) (fun a b ha hb => ?_) fun a b ha hb x hx => ?_
  · simp only [surv, ratio_rpow ha hx, smallest]
  · simp only [surv, zero_div, zero_rpow hb.ne', neg_zero, exp_zero, sub_self]
  · simp only [dens, Law.φ, smallest]
    rw [ratio_rpow_sub_one ha hx, ratio_rpow ha hx, sub_eq_add_neg (b * log x - b * log a) (exp _), exp_add]; ring

/-- `LogLogistic(alpha, beta)`: `S(x) = 1 / (1 + (x / alpha) ^ beta)`. -/
theorem loglogistic_member : Family logistic .log scales ofScale toScale (fun θ x => 1 - llSurv θ.1 θ.2 x)
    (fun θ x => llDens θ.1 θ.2 x) := by
  refine of_scale logistic_second (fun a b ha hb x hx => ?_) (fun a b ha hb => ?_) fun a b ha hb x hx => ?_
  · simp only [llSurv, ratio_rpow ha hx, logistic, LS.logisF, sub_zero, div_one, exp_neg]
    have := exp_pos (b * log x - b * log a)
    field_simp; ring
  · simp [llSurv, zero_rpow hb.ne']
  · have hp : 0 < 1 + exp (b * log x - b * log a) := by positivity
    simp only [llDens, Law.φ, logistic]
    rw [ratio_rpow_sub_one ha hx, ratio_rpow ha hx, exp_sub (b * log x - b * log a), two_mul, exp_add, exp_log hp]; field_simp

/-- The chance of a LogNormal to have failed by `x`: that of a normal law at `log x`; 0 up to the age 0. -/
noncomputable def lognormalF (m s x : ℝ) : ℝ := if x ≤ 0 then 0 else normalChance m s ⊥ (log x : ℝ)

/-- `LogNormal(mu, sigma)`: `F(x) = Φ((log x - mu) / sigma)`, with the density of the normal law at `log x` over `x`. -/
theorem lognormal_member : Family normal .log spreads turn turn (fun θ x => lognormalF θ.1 θ.2 x)
    (fun θ x => normalDens θ.1 θ.2 (log x) / x) := by
  refine of_spread normal_second (fun m s hs x hx => ?_) (fun _ m s hs => ?_) fun m s hs x hx => ?_
  · have hx : 0 < x := hx
    simp only [lognormalF, ite_eq_right (not_le.mpr hx), normalChance, std_bot, std_coe, areaE_coe, areaE_bot, sub_zero, normal,
      Clock.at]
  · simp [lognormalF]
  · have hx : 0 < x := hx
    simp only [normalDens, Law.φ, normal, Clock.at, ite_true]
    rw [exp_sub, exp_log (by positivity), allArea_eq, bell]; field_simp

/-- `Normal(mu, sigma)`: `F(x) = Φ((x - mu) / sigma)`. -/
theorem normal_member : Family normal .age spreads turn turn (fun θ x => normalChance θ.1 θ.2 ⊥ x)
    (fun θ x => normalDens θ.1 θ.2 x) := by
  refine of_spread normal_second (fun m s hs x hx => ?_) (fun e => by cases e) fun m s hs x hx => ?_
  · simp only [normalChance, std_bot, std_coe, areaE_coe, areaE_bot, sub_zero, normal, Clock.at]
  · simp only [normalDens, Law.φ, normal, Clock.at]
    rw [exp_sub, exp_log (by positivity), allArea_eq, bell, ite_eq_right (by simp)]; field_simp

/-- `Logistic(mu, sigma)`: `F(x) = 1 / (1 + e^(-(x - mu) / sigma))`. -/
theorem logistic_member : Family logistic .age spreads turn turn (fun θ x => LS.logisF θ.1 θ.2 x)
    (fun θ x => LS.logisDens θ.1 θ.2 x) := by
  refine of_spread logistic_second (fun m s hs x hx => ?_) (fun e => by cases e) fun m s hs x hx => ?_
  · simp only [logistic, LS.logisF, sub_zero, div_one, Clock.at]
  · have hp : 0 < 1 + exp ((x - m) / s) := by positivity
    simp only [LS.logisDens, Law.φ, logistic, Clock.at]
    rw [exp_sub, two_mul, exp_add, exp_log hp, ite_eq_right (by simp), exp_neg]
    have := exp_pos ((x - m) / s)
    field_simp; ring

/-- The chance of a Gumbel to have failed by `x`, and its density. -/
noncomputable def gumbelF (m s x : ℝ) : ℝ := 1 - exp (-exp ((x - m) / s))
noncomputable def gumbelDens (m s x : ℝ) : ℝ := 1 / s * exp ((x - m) / s - exp ((x - m) / s))

/-- `Gumbel(mu, sigma)`, of the smallest value: `S(x) = exp(-e^((x - mu) / sigma))`. -/
theorem gumbel_member : Family smallest .age spreads turn turn (fun θ x => gumbelF θ.1 θ.2 x) (fun θ x => gumbelDens θ.1 θ.2 x) := by
  refine of_spread smallest_second (fun m s hs x hx => rfl) (fun e => by cases e) fun m s hs x hx => ?_
  simp only [gumbelDens, Law.φ, smallest, Clock.at]
  rw [ite_eq_right (by simp)]; ring

/-- The chance of a GumbelLEV to have failed by `x`, and its density. -/
noncomputable def levF (m s x : ℝ) : ℝ := exp (-exp (-(x - m) / s))
noncomputable def levDens (m s x : ℝ) : ℝ := 1 / s * exp (-(x - m) / s - exp (-(x - m) / s))

/-- `GumbelLEV(mu, sigma)`, of the largest value: `F(x) = exp(-e^(-(x - mu) / sigma))`. -/
theorem gumbellev_member : Family largest .age spreads turn turn (fun θ x => levF θ.1 θ.2 x) (fun θ x => levDens θ.1 θ.2 x) := by
  refine of_spread largest_second (fun m s hs x hx => ?_) (fun e => by cases e) fun m s hs x hx => ?_
  · simp only [levF, largest, Clock.at, neg_div]
  · simp only [levDens, Law.φ, largest, Clock.at, neg_div]
    rw [ite_eq_right (by simp)]; ring

/-! ### DiscreteWeibull -/

/-- The chance of a DiscreteWeibull to have failed by the count `x`: `1 - q ^ (x ^ beta)`. -/
noncomputable def dwF (q beta x : ℝ) : ℝ := 1 - q ^ x ^ beta

/-- What is known of a unit whose life is a count: a failure at the count `k` is one after `k - 1` and by `k`. -/
def Units.ofCount (u : Units) : Units :=
  ⟨match u.seen with
    | .failedAt x => .failedBetween (x - 1) x
    | s => s, u.n⟩

/-- `DiscreteWeibull(q, beta)`: `R(k) = q ^ (k ^ beta)`. (The density given here is that of the Weibull that goes with it. No row
of a DiscreteWeibull asks for it: see `discrete_lik`.) -/
theorem discreteweibull_member : Family smallest .log shares ofShare toShare (fun θ x => dwF θ.1 θ.2 x)
    (fun θ x => θ.2 * smallest.φ (θ.2 * log x - (ofShare θ).1) / x) where
  second := smallest_second
  isOpen := ((isOpen_lt continuous_const continuous_fst).and (isOpen_lt continuous_fst continuous_const)).and
    (isOpen_lt continuous_const continuous_snd)
  smooth := fun θ hθ => by
    have h1 : θ.1 ≠ 0 := hθ.1.1.ne'
    have h2 : -log θ.1 ≠ 0 := (neg_pos.mpr (log_neg hθ.1.1 hθ.1.2)).ne'
    exact ((((contDiffAt_fst.log h1).neg).log h2).neg.prodMk contDiffAt_snd).contDiffWithinAt
  smooth' := (((contDiff_fst.neg.exp).neg.exp).prodMk contDiff_snd).contDiffOn
  maps θ hθ := hθ.2
  maps' p hp := ⟨⟨exp_pos _, exp_lt_one_iff.mpr (neg_neg_of_pos (exp_pos _))⟩, hp⟩
  left := by
    rintro ⟨q, b⟩ ⟨⟨h1, h2⟩, hb⟩
    simp only [ofShare, toShare, neg_neg]
    rw [exp_log (neg_pos.mpr (log_neg h1 h2)), neg_neg, exp_log h1]
  right := by
    rintro ⟨a, b⟩ hb
    simp [ofShare, toShare]
  dist := by
    rintro ⟨q, b⟩ ⟨⟨h1, h2⟩, hb⟩ x hx
    have hx : 0 < x := hx
    have hl : 0 < -log q := neg_pos.mpr (log_neg h1 h2)
    simp only [dwF, smallest, ofShare, Clock.at]
    rw [rpow_def_of_pos h1, rpow_def_of_pos hx, sub_neg_eq_add, exp_add, exp_log hl, mul_comm (log x) b]
    congr 2; ring
  dist_zero := by
    rintro - ⟨q, b⟩ ⟨-, hb⟩
    simp only [dwF, zero_rpow (ne_of_gt hb), rpow_zero, sub_self]
  dens := by
    rintro θ hθ x hx
    rw [ite_eq_left rfl, mul_one_div]; rfl

/-- The log-likelihood of a DiscreteWeibull: a failure at the count `k` has the chance `q ^ ((k - 1) ^ beta) - q ^ (k ^ beta)`, and
the other rows are those of any law. It is that of the ranges. -/
theorem discrete_lik (units : List Units) (g : ℝ × ℝ → ℝ → ℝ) (θ : ℝ × ℝ) :
    (units.map fun u => u.n * log (LS.seenChance (dwF θ.1 θ.2) (fun x => θ.1 ^ (x - 1) ^ θ.2 - θ.1 ^ x ^ θ.2) u.seen)).sum
      = lik (fun θ x => dwF θ.1 θ.2 x) g (units.map Units.ofCount) θ := by
  rw [lik, List.map_map]
  congr 1
  refine List.map_congr_left fun u _ => ?_
  obtain ⟨seen, n⟩ := u
  cases seen <;> simp only [Function.comp, Units.ofCount, LS.seenChance, dwF]
  congr 2; ring

/-! ## Theorems 2 and 3, family by family -/

/-- There is one best answer: exactly one `θ` of the parameters `S` that no other is more likely than. -/
def OneBest (S : Set (ℝ × ℝ)) (g : ℝ × ℝ → ℝ) : Prop := ∃! θ, θ ∈ S ∧ ∀ θ' ∈ S, g θ' ≤ g θ

/-- The units found failed have the later mean time than those still running: the mean age, or for a law of the log the mean log
age, by weight. -/
def FoundLater (k : Clock) (units : List Units) : Prop := meanRunning (rowsOf k units) < meanFound (rowsOf k units)

section
variable {units : List Units}

/-- **Theorem 2** of "Proofs That a Fit Has a Solution", for the Weibull: with a failure at a known age, or a range with two finite
ends, there is one best answer exactly if no one age explains every row. -/
theorem weibull_page_best_iff (h : ∀ u ∈ units, u.Legal .log) (h2 : ∃ u ∈ units, u.TwoEnds .log) :
    OneBest scales (lik (fun θ x => 1 - surv θ.1 θ.2 x) (fun θ x => dens θ.1 θ.2 x) units) ↔ ¬OneAge .log units :=
  family_best_iff weibull_member h h2

/-- **Theorem 3**, for the Weibull: with units found failed and units still running only, there is one best answer exactly if no
one age explains every row and the units found failed have the later mean time. -/
theorem weibull_page_looked_iff (h : ∀ u ∈ units, u.Legal .log) (h2 : ∀ u ∈ units, u.OnlyLooked .log) :
    OneBest scales (lik (fun θ x => 1 - surv θ.1 θ.2 x) (fun θ x => dens θ.1 θ.2 x) units) ↔ ¬OneAge .log units ∧ FoundLater .log units :=
  family_looked_iff weibull_member h h2

/-- **Theorem 2** of "Proofs That a Fit Has a Solution", for the LogNormal: with a failure at a known age, or a range with two finite
ends, there is one best answer exactly if no one age explains every row. -/
theorem lognormal_page_best_iff (h : ∀ u ∈ units, u.Legal .log) (h2 : ∃ u ∈ units, u.TwoEnds .log) :
    OneBest spreads (lik (fun θ x => lognormalF θ.1 θ.2 x) (fun θ x => normalDens θ.1 θ.2 (log x) / x) units) ↔ ¬OneAge .log units :=
  family_best_iff lognormal_member h h2

/-- **Theorem 3**, for the LogNormal: with units found failed and units still running only, there is one best answer exactly if no
one age explains every row and the units found failed have the later mean time. -/
theorem lognormal_page_looked_iff (h : ∀ u ∈ units, u.Legal .log) (h2 : ∀ u ∈ units, u.OnlyLooked .log) :
    OneBest spreads (lik (fun θ x => lognormalF θ.1 θ.2 x) (fun θ x => normalDens θ.1 θ.2 (log x) / x) units) ↔ ¬OneAge .log units ∧ FoundLater .log units :=
  family_looked_iff lognormal_member h h2

/-- **Theorem 2** of "Proofs That a Fit Has a Solution", for the LogLogistic: with a failure at a known age, or a range with two finite
ends, there is one best answer exactly if no one age explains every row. -/
theorem loglogistic_page_best_iff (h : ∀ u ∈ units, u.Legal .log) (h2 : ∃ u ∈ units, u.TwoEnds .log) :
    OneBest scales (lik (fun θ x => 1 - llSurv θ.1 θ.2 x) (fun θ x => llDens θ.1 θ.2 x) units) ↔ ¬OneAge .log units :=
  family_best_iff loglogistic_member h h2

/-- **Theorem 3**, for the LogLogistic: with units found failed and units still running only, there is one best answer exactly if no
one age explains every row and the units found failed have the later mean time. -/
theorem loglogistic_page_looked_iff (h : ∀ u ∈ units, u.Legal .log) (h2 : ∀ u ∈ units, u.OnlyLooked .log) :
    OneBest scales (lik (fun θ x => 1 - llSurv θ.1 θ.2 x) (fun θ x => llDens θ.1 θ.2 x) units) ↔ ¬OneAge .log units ∧ FoundLater .log units :=
  family_looked_iff loglogistic_member h h2

/-- **Theorem 2** of "Proofs That a Fit Has a Solution", for the Normal: with a failure at a known age, or a range with two finite
ends, there is one best answer exactly if no one age explains every row. -/
theorem normal_page_best_iff (h : ∀ u ∈ units, u.Legal .age) (h2 : ∃ u ∈ units, u.TwoEnds .age) :
    OneBest spreads (lik (fun θ x => normalChance θ.1 θ.2 ⊥ x) (fun θ x => normalDens θ.1 θ.2 x) units) ↔ ¬OneAge .age units :=
  family_best_iff normal_member h h2

/-- **Theorem 3**, for the Normal: with units found failed and units still running only, there is one best answer exactly if no
one age explains every row and the units found failed have the later mean time. -/
theorem normal_page_looked_iff (h : ∀ u ∈ units, u.Legal .age) (h2 : ∀ u ∈ units, u.OnlyLooked .age) :
    OneBest spreads (lik (fun θ x => normalChance θ.1 θ.2 ⊥ x) (fun θ x => normalDens θ.1 θ.2 x) units) ↔ ¬OneAge .age units ∧ FoundLater .age units :=
  family_looked_iff normal_member h h2

/-- **Theorem 2** of "Proofs That a Fit Has a Solution", for the Logistic: with a failure at a known age, or a range with two finite
ends, there is one best answer exactly if no one age explains every row. -/
theorem logistic_page_best_iff (h : ∀ u ∈ units, u.Legal .age) (h2 : ∃ u ∈ units, u.TwoEnds .age) :
    OneBest spreads (lik (fun θ x => LS.logisF θ.1 θ.2 x) (fun θ x => LS.logisDens θ.1 θ.2 x) units) ↔ ¬OneAge .age units :=
  family_best_iff logistic_member h h2

/-- **Theorem 3**, for the Logistic: with units found failed and units still running only, there is one best answer exactly if no
one age explains every row and the units found failed have the later mean time. -/
theorem logistic_page_looked_iff (h : ∀ u ∈ units, u.Legal .age) (h2 : ∀ u ∈ units, u.OnlyLooked .age) :
    OneBest spreads (lik (fun θ x => LS.logisF θ.1 θ.2 x) (fun θ x => LS.logisDens θ.1 θ.2 x) units) ↔ ¬OneAge .age units ∧ FoundLater .age units :=
  family_looked_iff logistic_member h h2

/-- **Theorem 2** of "Proofs That a Fit Has a Solution", for the Gumbel: with a failure at a known age, or a range with two finite
ends, there is one best answer exactly if no one age explains every row. -/
theorem gumbel_page_best_iff (h : ∀ u ∈ units, u.Legal .age) (h2 : ∃ u ∈ units, u.TwoEnds .age) :
    OneBest spreads (lik (fun θ x => gumbelF θ.1 θ.2 x) (fun θ x => gumbelDens θ.1 θ.2 x) units) ↔ ¬OneAge .age units :=
  family_best_iff gumbel_member h h2

/-- **Theorem 3**, for the Gumbel: with units found failed and units still running only, there is one best answer exactly if no
one age explains every row and the units found failed have the later mean time. -/
theorem gumbel_page_looked_iff (h : ∀ u ∈ units, u.Legal .age) (h2 : ∀ u ∈ units, u.OnlyLooked .age) :
    OneBest spreads (lik (fun θ x => gumbelF θ.1 θ.2 x) (fun θ x => gumbelDens θ.1 θ.2 x) units) ↔ ¬OneAge .age units ∧ FoundLater .age units :=
  family_looked_iff gumbel_member h h2

/-- **Theorem 2** of "Proofs That a Fit Has a Solution", for the GumbelLEV: with a failure at a known age, or a range with two finite
ends, there is one best answer exactly if no one age explains every row. -/
theorem gumbellev_page_best_iff (h : ∀ u ∈ units, u.Legal .age) (h2 : ∃ u ∈ units, u.TwoEnds .age) :
    OneBest spreads (lik (fun θ x => levF θ.1 θ.2 x) (fun θ x => levDens θ.1 θ.2 x) units) ↔ ¬OneAge .age units :=
  family_best_iff gumbellev_member h h2

/-- **Theorem 3**, for the GumbelLEV: with units found failed and units still running only, there is one best answer exactly if no
one age explains every row and the units found failed have the later mean time. -/
theorem gumbellev_page_looked_iff (h : ∀ u ∈ units, u.Legal .age) (h2 : ∀ u ∈ units, u.OnlyLooked .age) :
    OneBest spreads (lik (fun θ x => levF θ.1 θ.2 x) (fun θ x => levDens θ.1 θ.2 x) units) ↔ ¬OneAge .age units ∧ FoundLater .age units :=
  family_looked_iff gumbellev_member h h2

/-- The log-likelihood of a DiscreteWeibull: a failure at the count `k` has the chance `q ^ ((k - 1) ^ beta) - q ^ (k ^ beta)`. -/
noncomputable def dwLik (units : List Units) (θ : ℝ × ℝ) : ℝ :=
  (units.map fun u => u.n * log (LS.seenChance (dwF θ.1 θ.2) (fun x => θ.1 ^ (x - 1) ^ θ.2 - θ.1 ^ x ^ θ.2) u.seen)).sum

/-- **Theorem 2**, for the DiscreteWeibull. A failure at the count `k` is a range from `k - 1` to `k` (`Units.ofCount`), so with a
failure at a count from 2 on, or a range that starts at 1 or later, there is one best answer exactly if no one age explains every
row. -/
theorem discreteweibull_page_best_iff (h : ∀ u ∈ units.map Units.ofCount, u.Legal .log)
    (h2 : ∃ u ∈ units.map Units.ofCount, u.TwoEnds .log) :
    OneBest shares (dwLik units) ↔ ¬OneAge .log (units.map Units.ofCount) := by
  rw [show dwLik units = _ from funext (discrete_lik units _)]
  exact family_best_iff discreteweibull_member h h2

/-- **Theorem 3**, for the DiscreteWeibull. A failure at the count 1 says "found failed at 1". -/
theorem discreteweibull_page_looked_iff (h : ∀ u ∈ units.map Units.ofCount, u.Legal .log)
    (h2 : ∀ u ∈ units.map Units.ofCount, u.OnlyLooked .log) :
    OneBest shares (dwLik units) ↔
      ¬OneAge .log (units.map Units.ofCount) ∧ FoundLater .log (units.map Units.ofCount) := by
  rw [show dwLik units = _ from funext (discrete_lik units _)]
  exact family_looked_iff discreteweibull_member h h2
end

end Surpyval.FirstPageMembers

#print axioms Surpyval.FirstPageMembers.weibull_page_best_iff
#print axioms Surpyval.FirstPageMembers.weibull_page_looked_iff
#print axioms Surpyval.FirstPageMembers.lognormal_page_best_iff
#print axioms Surpyval.FirstPageMembers.lognormal_page_looked_iff
#print axioms Surpyval.FirstPageMembers.loglogistic_page_best_iff
#print axioms Surpyval.FirstPageMembers.loglogistic_page_looked_iff
#print axioms Surpyval.FirstPageMembers.normal_page_best_iff
#print axioms Surpyval.FirstPageMembers.normal_page_looked_iff
#print axioms Surpyval.FirstPageMembers.logistic_page_best_iff
#print axioms Surpyval.FirstPageMembers.logistic_page_looked_iff
#print axioms Surpyval.FirstPageMembers.gumbel_page_best_iff
#print axioms Surpyval.FirstPageMembers.gumbel_page_looked_iff
#print axioms Surpyval.FirstPageMembers.gumbellev_page_best_iff
#print axioms Surpyval.FirstPageMembers.gumbellev_page_looked_iff
#print axioms Surpyval.FirstPageMembers.discrete_lik
#print axioms Surpyval.FirstPageMembers.discreteweibull_page_best_iff
#print axioms Surpyval.FirstPageMembers.discreteweibull_page_looked_iff
#print axioms Surpyval.FirstPageMembers.weibull_member
#print axioms Surpyval.FirstPageMembers.lognormal_member
#print axioms Surpyval.FirstPageMembers.loglogistic_member
#print axioms Surpyval.FirstPageMembers.normal_member
#print axioms Surpyval.FirstPageMembers.logistic_member
#print axioms Surpyval.FirstPageMembers.gumbel_member
#print axioms Surpyval.FirstPageMembers.gumbellev_member
#print axioms Surpyval.FirstPageMembers.discreteweibull_member
