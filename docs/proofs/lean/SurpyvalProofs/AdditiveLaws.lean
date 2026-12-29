import SurpyvalProofs.AdditiveDefinitions

/-!
# The six laws with a place and a spread: the facts that the page uses

The table of `additive_distributional.rst` (`Law.g_pos`, `Law.g_mono`, `Law.facts_logistic`, `Law.facts_normal`), and what happens as the spread goes to 0
with the place at an age `A`: `h_0` and `H_0` go to 0 before `A` (`Law.before`), `H_0` stays put at `A` and `h_0` goes to infinity
(`Law.at_place`), and after `A` both go to infinity, with `x h_0 / H_0` above a number that is above 1 (`Law.after`): for a LogLogistic if the age is below `e A`,
and for a LogNormal if it is below `e ^ 2 A` (`Law.Reaches`).
-/

open Real Set Filter Topology Matrix

namespace Surpyval.AdditiveDefinitions

namespace Law

/-! ## The table -/

lemma g_pos (L : Law) (z : ℝ) : 0 < L.g z := by
  have := tailN_pos z
  have := bell_pos z
  cases L <;> simp only [g] <;> positivity

lemma G_pos (L : Law) (z : ℝ) : 0 < L.G z := by
  have ha := allArea_pos
  have hn : 0 < -log (tailN z / allArea) := by
    have h1 : tailN z / allArea < 1 := by
      rw [div_lt_one ha]; unfold tailN; linarith [area_pos z]
    linarith [log_neg (div_pos (tailN_pos z) ha) h1]
  have hl : 0 < log (1 + exp z) := log_pos (by linarith [exp_pos z])
  cases L
  exacts [exp_pos z, exp_pos z, hl, hl, hn, hn]

lemma logis_eq (z : ℝ) : exp z / (1 + exp z) = 1 - 1 / (1 + exp z) := by
  have : 0 < 1 + exp z := by positivity
  field_simp; ring

lemma g_mono (L : Law) : StrictMono L.g := by
  have hl : StrictMono fun z => exp z / (1 + exp z) := fun a b hab => by
    simp only [logis_eq]
    have := exp_lt_exp.2 hab
    have := one_div_lt_one_div_of_lt (by positivity : 0 < 1 + exp a) (by linarith : 1 + exp a < 1 + exp b)
    linarith
  cases L
  exacts [exp_strictMono, exp_strictMono, hl, hl, hazN_mono, hazN_mono]

lemma G_mono (L : Law) : StrictMono L.G :=
  strictMono_of_deriv_pos fun z => by rw [(L.hasDeriv_G z).deriv]; exact L.g_pos z

lemma continuous_G (L : Law) : Continuous L.G := continuous_iff_continuousAt.mpr fun z => (L.hasDeriv_G z).continuousAt

lemma continuous_g (L : Law) : Continuous L.g := by
  have hl : Continuous fun z => exp z / (1 + exp z) := by
    refine continuous_exp.div (by fun_prop) fun z => by positivity
  cases L
  exacts [continuous_exp, continuous_exp, hl, hl, continuous_hazN, continuous_hazN]

/-- The table, for the LogLogistic and the Logistic. -/
lemma facts_logistic (z : ℝ) : exp z / (1 + exp z) ≤ 1 ∧ log (exp z / (1 + exp z)) ≤ z ∧ z ≤ log (1 + exp z) := by
  have h : 0 < 1 + exp z := by positivity
  have h3 : z ≤ log (1 + exp z) := by
    rw [le_log_iff_exp_le h]; linarith
  refine ⟨by rw [div_le_one h]; linarith, ?_, h3⟩
  rw [log_div (exp_ne_zero z) h.ne', log_exp]
  linarith [log_nonneg (by linarith [exp_pos z] : (1 : ℝ) ≤ 1 + exp z)]

lemma area_zero : area 0 = allArea / 2 := by
  have := area_neg 0
  rw [neg_zero] at this; linarith

lemma two_lt_allArea : 2 < allArea := by
  rw [allArea_eq]
  exact lt_sqrt_of_sq_lt (by nlinarith [pi_gt_three])

lemma hazN_zero_lt : hazN 0 < 1 := by
  have h := two_lt_allArea
  have h0 : bell 0 = 1 := by simp [bell]
  have : tailN 0 = allArea / 2 := by unfold tailN; rw [area_zero]; ring
  unfold hazN; rw [h0, this, div_lt_one (by linarith)]; linarith

/-- The tail of the bell curve is below half of it times the curve. -/
lemma tailN_le {z : ℝ} (hz : 0 ≤ z) : tailN z ≤ allArea / 2 * bell z := by
  have h0 : tailN 0 = allArea / 2 := by unfold tailN; rw [area_zero]; ring
  rcases hz.eq_or_lt with rfl | hz
  · rw [h0]; simp [bell]
  -- the cumulative hazard starts at that of 0 and its slope is above `z`
  have hd : ∀ x, HasDerivAt (fun x => cumN x - x ^ 2 / 2) (hazN x - x) x := fun x =>
    ((hasDeriv_cumN x).sub ((hasDerivAt_pow 2 x).div_const 2)).congr_deriv (by push_cast; ring)
  have hm : StrictMono fun x => cumN x - x ^ 2 / 2 :=
    strictMono_of_deriv_pos fun x => by rw [(hd x).deriv]; linarith [lt_hazN x]
  have h1 := (hm hz).le
  simp only [cumN, h0] at h1
  have h2 : log (tailN z) ≤ log (allArea / 2 * bell z) := by
    rw [log_mul (by linarith [allArea_pos]) (bell_pos z).ne', show log (bell z) = -z ^ 2 / 2 by simp [bell]]
    linarith
  exact (log_le_log_iff (tailN_pos z) (mul_pos (by linarith [allArea_pos]) (bell_pos z))).1 h2

/-- The table, for the LogNormal and the Normal. -/
lemma facts_normal (z : ℝ) : hazN z ≤ 1 + max z 0 ∧ (z ≤ 0 → log (hazN z) ≤ -z ^ 2 / 2) ∧ (0 ≤ z → z ^ 2 / 2 ≤ -log (tailN z / allArea)) := by
  have ha := allArea_pos
  refine ⟨?_, fun hz => ?_, fun hz => ?_⟩
  · rcases le_total z 0 with hz | hz
    · have := hazN_mono.monotone hz
      rw [max_eq_right hz]; linarith [hazN_zero_lt]
    · have hm : AntitoneOn (fun x => hazN x - x) (Ici 0) := by
        refine antitoneOn_of_deriv_nonpos (convex_Ici 0) (continuous_hazN.sub continuous_id).continuousOn
          (fun x _ => ((hasDeriv_hazN x).sub (hasDerivAt_id x)).differentiableAt.differentiableWithinAt) fun x _ => ?_
        have := ((hasDeriv_hazN x).sub (hasDerivAt_id x)).deriv
        have h2 := (hazN_slope x).2
        change deriv (hazN - id) x ≤ 0
        rw [this]; linarith
      have := hm (mem_Ici.2 le_rfl) (mem_Ici.2 hz) hz
      simp only [sub_zero] at this
      rw [max_eq_left hz]; linarith [hazN_zero_lt]
  · have h1 : 1 ≤ tailN z := by
      have : area z ≤ area 0 := area_strictMono.monotone hz
      rw [area_zero] at this
      unfold tailN; linarith [two_lt_allArea]
    have h2 : hazN z ≤ bell z := div_le_self (bell_pos z).le h1
    calc log (hazN z) ≤ log (bell z) := log_le_log (hazN_pos z) h2
      _ = -z ^ 2 / 2 := by simp [bell]
  · have h := tailN_le hz
    have h1 : tailN z / allArea ≤ bell z := by
      rw [div_le_iff₀ ha]
      nlinarith [mul_pos ha (bell_pos z)]
    have h2 := log_le_log (div_pos (tailN_pos z) ha) h1
    have : log (bell z) = -z ^ 2 / 2 := by simp [bell]
    rw [this] at h2; linarith

/-- `log g` is at most a line, which is the same for all: `log g z ≤ c + z / 1` for `z` below 0. -/
lemma log_g_le (L : Law) {z : ℝ} (hz : z ≤ 0) : log (L.g z) ≤ 1 + z := by
  have hn : log (hazN z) ≤ 1 + z := ((facts_normal z).2.1 hz).trans (by nlinarith [sq_nonneg (z + 1)])
  have hl : log (exp z / (1 + exp z)) ≤ 1 + z := by linarith [(facts_logistic z).2.1]
  have he : log (exp z) ≤ 1 + z := by rw [log_exp]; linarith
  cases L
  exacts [he, he, hl, hl, hn, hn]

/-- Below 0 the hazard is at most `e ^ (1 + z)`. -/
lemma g_le (L : Law) {z : ℝ} (hz : z ≤ 0) : L.g z ≤ exp (1 + z) := (log_le_iff_le_exp (L.g_pos z)).1 (L.log_g_le hz)

/-! ## Far to the left, and far to the right -/

lemma G_atBot (L : Law) : Tendsto L.G atBot (𝓝 0) := by
  have hl : Tendsto (fun z => log (1 + exp z)) atBot (𝓝 0) := by
    have := (tendsto_exp_atBot.const_add 1).log (by norm_num)
    simpa using this
  have hn : Tendsto (fun z => -log (tailN z / allArea)) atBot (𝓝 0) := by
    have h1 : Tendsto tailN atBot (𝓝 (allArea - 0)) := area_atBot.const_sub allArea
    have h2 := ((h1.div_const allArea).log (by rw [sub_zero, div_self allArea_pos.ne']; norm_num)).neg
    simpa [allArea_pos.ne'] using h2
  cases L
  exacts [tendsto_exp_atBot, tendsto_exp_atBot, hl, hl, hn, hn]

lemma G_atTop (L : Law) : Tendsto L.G atTop atTop := by
  have hl : Tendsto (fun z => log (1 + exp z)) atTop atTop := tendsto_atTop_mono (fun z => (facts_logistic z).2.2) tendsto_id
  have hn : Tendsto (fun z => -log (tailN z / allArea)) atTop atTop := by
    refine tendsto_atTop_mono' _ ?_ ((tendsto_pow_atTop (α := ℝ) two_ne_zero).atTop_div_const two_pos)
    filter_upwards [eventually_ge_atTop 0] with z hz using (facts_normal z).2.2 hz
  cases L
  exacts [tendsto_exp_atTop, tendsto_exp_atTop, hl, hl, hn, hn]

/-- An age `r` after `A` is one that the theorem reaches: any, but for a LogLogistic one below `e A`, and for a LogNormal one below `e ^ 2 A`. -/
def Reaches : Law → ℝ → ℝ → Prop
  | weibull, _, _ | gumbel, _, _ | logistic, _, _ | normal, _, _ => True
  | logLogistic, A, r => r < exp 1 * A
  | logNormal, A, r => r < exp 2 * A

/-- `z g / G` is in the end above any `κ` below 1, and for the normal law above any below 2; for `e ^ z` above any number. -/
lemma late_logistic {κ : ℝ} (h0 : 0 ≤ κ) (h : κ < 1) : ∀ᶠ z in atTop, κ * log (1 + exp z) ≤ z * (exp z / (1 + exp z)) := by
  filter_upwards [eventually_ge_atTop 0, eventually_ge_atTop ((κ + 1) / (1 - κ))] with z hz hz2
  have h1 : log (1 + exp z) ≤ z + 1 := by
    rw [log_le_iff_le_exp (by positivity), exp_add]
    nlinarith [add_one_le_exp (1 : ℝ), one_le_exp hz]
  have h2 : z - 1 ≤ z * (exp z / (1 + exp z)) := by
    have hp : 0 < 1 + exp z := by positivity
    rw [logis_eq, mul_sub, mul_one, mul_one_div]
    have : z / (1 + exp z) ≤ 1 := by rw [div_le_one hp]; linarith [add_one_le_exp z]
    linarith
  rw [div_le_iff₀ (by linarith)] at hz2
  nlinarith

lemma late_normal {κ : ℝ} (h0 : 0 ≤ κ) (h : κ < 2) : ∀ᶠ z in atTop, κ * -log (tailN z / allArea) ≤ z * hazN z := by
  set c := log allArea with hc
  have hlim : Tendsto (fun z : ℝ => z * ((1 - κ / 2) * z - 2 * κ) - κ * c) atTop atTop :=
    tendsto_atTop_add_const_right _ _ (tendsto_id.atTop_mul_atTop₀
      (tendsto_atTop_add_const_right _ _ (tendsto_id.const_mul_atTop (by linarith))))
  filter_upwards [eventually_ge_atTop 2, hlim.eventually_ge_atTop 0] with z hz h1
  have hz0 : 0 < z := by linarith
  have h2 := (tailN_far hz0).1
  have h3 : bell z * (1 / (2 * z)) ≤ tailN z := by
    refine le_trans (mul_le_mul_of_nonneg_left ?_ (bell_pos z).le) h2.le
    have h2' : 1 / z ^ 3 ≤ 1 / (2 * z) := one_div_le_one_div_of_le (by positivity) (by nlinarith [mul_self_nonneg (z - 2)])
    have : 1 / z = 1 / (2 * z) + 1 / (2 * z) := by field_simp; norm_num
    linarith
  have h4 : -(z ^ 2 / 2) - 2 * z ≤ log (tailN z) := by
    have e : log (bell z * (1 / (2 * z))) = -z ^ 2 / 2 - log (2 * z) := by
      rw [log_mul (bell_pos z).ne' (by positivity), one_div, log_inv, show log (bell z) = -z ^ 2 / 2 by simp [bell]]; ring
    have := log_le_log (mul_pos (bell_pos z) (by positivity)) h3
    rw [e] at this
    linarith [log_le_sub_one_of_pos (by positivity : 0 < 2 * z)]
  rw [log_div (tailN_pos z).ne' allArea_pos.ne', ← hc]
  have h5 : z * z ≤ z * hazN z := mul_le_mul_of_nonneg_left (lt_hazN z).le hz0.le
  nlinarith

lemma late_exp (κ : ℝ) : ∀ᶠ z in atTop, κ * exp z ≤ z * exp z := by
  filter_upwards [eventually_ge_atTop κ] with z hz using mul_le_mul_of_nonneg_right hz (exp_pos z).le

/-! ## The spread goes to 0 at the age `A` -/

lemma y_lt (L : Law) {a b : ℝ} (ha : 0 < a) (hab : a < b) : L.y a < L.y b := by
  have h := log_lt_log ha hab
  cases L
  exacts [h, hab, h, hab, h, hab]

lemma J_pos (L : Law) {x : ℝ} (hx : 0 < x) : 0 < L.J x := by
  cases L <;> simp only [J] <;> positivity

lemma base_haz_pos (L : Law) (m : ℝ) {s x : ℝ} (hs : 0 < s) (hx : 0 < x) : 0 < (L.base m s).haz x :=
  mul_pos (mul_pos hs (L.g_pos _)) (L.J_pos hx)

lemma base_cum_pos (L : Law) (m s x : ℝ) : 0 < (L.base m s).cum x := L.G_pos _

lemma before (L : Law) {A x : ℝ} (hx : 0 < x) (h : x < A) :
    Tendsto (fun s => (L.base (L.y A) s).cum x) atTop (𝓝 0) ∧ Tendsto (fun s => (L.base (L.y A) s).haz x) atTop (𝓝 0) := by
  have hd : 0 < L.y A - L.y x := sub_pos.2 (L.y_lt hx h)
  have ht : Tendsto (fun s : ℝ => s * (L.y x - L.y A)) atTop atBot :=
    tendsto_id.atTop_mul_const_of_neg (by linarith)
  refine ⟨L.G_atBot.comp ht, ?_⟩
  have h1 : Tendsto (fun s : ℝ => s * exp (-((L.y A - L.y x) * s))) atTop (𝓝 0) :=
    (tendsto_rpow_mul_exp_neg_mul_atTop_nhds_zero 1 _ hd).congr fun s => by rw [rpow_one, neg_mul]
  have h2 := (h1.const_mul (exp 1)).mul_const (L.J x)
  rw [mul_zero, zero_mul] at h2
  refine squeeze_zero' ?_ ?_ h2
  · filter_upwards [eventually_gt_atTop 0] with s hs using (L.base_haz_pos _ hs hx).le
  · filter_upwards [eventually_ge_atTop 0] with s hs
    have := L.g_le (z := s * (L.y x - L.y A)) (by nlinarith)
    simp only [base]
    refine mul_le_mul_of_nonneg_right ?_ (L.J_pos hx).le
    calc s * L.g (s * (L.y x - L.y A)) ≤ s * exp (1 + s * (L.y x - L.y A)) := mul_le_mul_of_nonneg_left this hs
      _ = _ := by rw [exp_add, show s * (L.y x - L.y A) = -((L.y A - L.y x) * s) by ring]; ring

lemma at_place (L : Law) {A : ℝ} (hA : 0 < A) :
    (∀ s, (L.base (L.y A) s).cum A = L.G 0) ∧ Tendsto (fun s => (L.base (L.y A) s).haz A) atTop atTop := by
  refine ⟨fun s => by simp [base], ?_⟩
  simp only [base, sub_self, mul_zero, mul_assoc]
  exact tendsto_id.atTop_mul_const (mul_pos (L.g_pos 0) (L.J_pos hA))

lemma after (L : Law) {A r : ℝ} (hA : 0 < A) (h : A < r) (hr : L.Reaches A r) :
    Tendsto (fun s => (L.base (L.y A) s).cum r) atTop atTop ∧
      ∃ κ > 1, ∀ᶠ s in atTop, κ * (L.base (L.y A) s).cum r ≤ r * (L.base (L.y A) s).haz r := by
  have h0 : 0 < r := hA.trans h
  set δ := L.y r - L.y A with hδ
  have hd : 0 < δ := sub_pos.2 (L.y_lt hA h)
  have ht : Tendsto (fun s : ℝ => s * δ) atTop atTop := tendsto_id.atTop_mul_const hd
  refine ⟨L.G_atTop.comp ht, ?_⟩
  -- what is needed of `z g / G`
  have key : ∀ q κ : ℝ, 1 < κ → κ * δ / (r * L.J r) ≤ q → (∀ᶠ z in atTop, q * L.G z ≤ z * L.g z) →
      ∃ κ > 1, ∀ᶠ s in atTop, κ * (L.base (L.y A) s).cum r ≤ r * (L.base (L.y A) s).haz r := by
    intro q κ hκ hq hz
    refine ⟨κ, hκ, ?_⟩
    filter_upwards [ht.eventually hz, eventually_gt_atTop 0] with s hs hs0
    have hJ : 0 < r * L.J r := mul_pos h0 (L.J_pos h0)
    have hG := L.G_pos (s * δ)
    simp only [base, ← hδ]
    have h1 := (mul_le_mul_of_nonneg_right hq hG.le).trans hs
    rw [div_mul_eq_mul_div, div_le_iff₀ hJ] at h1
    refine le_of_mul_le_mul_left ?_ hd
    calc δ * (κ * L.G (s * δ)) = κ * δ * L.G (s * δ) := by ring
      _ ≤ _ := h1
      _ = _ := by ring
  have hage : ∀ x : ℝ, r * 1 = r := fun _ => mul_one r
  have hlog : r * (1 / r) = 1 := by field_simp
  cases L with
  | weibull => exact key _ 2 (by norm_num) le_rfl (late_exp _)
  | gumbel => exact key _ 2 (by norm_num) le_rfl (late_exp _)
  | logistic =>
    simp only [y] at hδ
    have h1 : δ / r < 1 := by rw [div_lt_one h0]; linarith
    have h2 : 0 < δ / r := div_pos hd h0
    refine key ((1 + δ / r) / 2) ((1 + r / δ) / 2) ?_ (le_of_eq ?_) (late_logistic (by linarith) (by linarith))
    · have : 1 < r / δ := by rw [lt_div_iff₀ hd]; linarith
      linarith
    · simp only [J]; field_simp; ring
  | normal =>
    simp only [y] at hδ
    have h1 : δ / r < 1 := by rw [div_lt_one h0]; linarith
    have h2 : 0 < δ / r := div_pos hd h0
    refine key ((1 + δ / r) / 2) ((1 + r / δ) / 2) ?_ (le_of_eq ?_) (late_normal (by linarith) (by linarith))
    · have : 1 < r / δ := by rw [lt_div_iff₀ hd]; linarith
      linarith
    · simp only [J]; field_simp; ring
  | logLogistic =>
    have h1 : δ < 1 := by
      have := log_lt_log h0 hr
      rw [log_mul (exp_ne_zero _) hA.ne', log_exp] at this
      simp only [y] at hδ; linarith
    refine key ((1 + δ) / 2) ((1 + δ) / 2 / δ) ?_ (le_of_eq ?_) (late_logistic (by linarith) (by linarith))
    · rw [lt_div_iff₀ hd]; linarith
    · simp only [J, hlog]; field_simp
  | logNormal =>
    have h1 : δ < 2 := by
      have := log_lt_log h0 hr
      rw [log_mul (exp_ne_zero _) hA.ne', log_exp] at this
      simp only [y] at hδ; linarith
    refine key ((2 + δ) / 2) ((2 + δ) / 2 / δ) ?_ (le_of_eq ?_) (late_normal (by linarith) (by linarith))
    · rw [lt_div_iff₀ hd]; linarith
    · simp only [J, hlog]; field_simp

end Law

end Surpyval.AdditiveDefinitions

#print axioms Surpyval.AdditiveDefinitions.Law.after
