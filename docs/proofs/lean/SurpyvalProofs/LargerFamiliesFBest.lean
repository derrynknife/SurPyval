import SurpyvalProofs.LargerFamiliesFLimitLaws

/-!
**Theorems 1, 2 and 3** of larger_families.rst for the GeneralizedF.
-/

open Real Set MeasureTheory Filter Topology
open Surpyval.LargerFamiliesRows Surpyval.LargerFamiliesTypes Surpyval.LargerFamiliesOneAge Surpyval.LargerFamiliesLaws Surpyval.LargerFamiliesF
open Surpyval.LargerFamiliesFLaws Surpyval.LargerFamiliesDensity Surpyval.LargerFamiliesGammaLimits Surpyval.LargerFamiliesLimits
open Surpyval.LargerFamiliesFLimits Surpyval.LargerFamiliesGamma Surpyval.LargerFamiliesFLimitLaws Surpyval.LargerFamiliesOneSided
open Surpyval.LargerFamiliesMeans Surpyval.LargerFamiliesBounded

namespace Surpyval.LargerFamiliesFBest

variable {rows : List Row} {g : ℝ → ℝ}

/-! ## Members near each law at the edge -/

/-- The bells converge where their exponents do. -/
lemma bell_tendsto {as ps ls : ℕ → ℝ} (has : ∀ n, 0 < as n) (hps : ∀ n, 0 < ps n) (hps1 : ∀ n, ps n < 1) (hls : ∀ n, 0 < ls n) {E : ℝ → ℝ}
    (lim : ∀ w, ∀ ws : ℕ → ℝ, Tendsto ws atTop (𝓝 w) → Tendsto (fun n => exp (hb (as n) (ps n) (ls n * ws n))) atTop (𝓝 (E w)))
    (e1 : E 1 < 1) (e2 : E (-1) < 1) (hpos : 0 < ∫ w, E w) (w : ℝ) :
    Tendsto (fun n => bell (as n) (ps n) (ls n) w) atTop (𝓝 (E w / ∫ w, E w)) := by
  have conc : ∀ n, ConcaveOn ℝ univ fun w => hb (as n) (ps n) (ls n * w) := fun n => by
    refine ⟨convex_univ, fun x _ y _ s t hs ht hst => ?_⟩
    have := (hb_concave (has n) (hps n) (hps1 n)).2 (mem_univ (ls n * x)) (mem_univ (ls n * y)) hs ht hst
    simp only [smul_eq_mul] at this ⊢
    rwa [show ls n * (s * x + t * y) = s * (ls n * x) + t * (ls n * y) by ring]
  exact bells_tendsto (h := fun n w => hb (as n) (ps n) (ls n * w)) conc (fun n => by simp only [mul_zero, hb_zero])
    (fun n w => hb_nonpos (has n).le (hps n) (hps1 n) _) (fun n => (hb_integrable (has n) (hps n) (hps1 n)).comp_mul_left' (hls n).ne') countable_empty
    (fun w _ => lim w) one_pos (notMem_empty _) (notMem_empty _) e1 e2 hpos w (notMem_empty _) _ tendsto_const_nhds

lemma near_of_bells {as ps ls : ℕ → ℝ} (has : ∀ n, 0 < as n) (hps : ∀ n, 0 < ps n) (hps1 : ∀ n, ps n < 1) (hls : ∀ n, 0 < ls n) {d : ℝ → ℝ}
    (h : ∀ w, Tendsto (fun n => bell (as n) (ps n) (ls n) w) atTop (𝓝 (d w))) {R : ℝ} (hR : 0 < R) (A : ℝ) :
    ∃ s : ℕ → ℝ → ℝ, (∀ n, s n ∈ GF) ∧ ∀ y, Tendsto (fun n => s n y) atTop (𝓝 (placed d R A y)) :=
  ⟨fun n => placed (bell (as n) (ps n) (ls n)) R A, fun n => gf_laws.placed _ (bell_mem (hps n) (hps1 n) (has n) (hls n)) R A hR, fun _ => (h _).const_mul R⟩

/-- Members whose densities tend to that of a GeneralizedGamma, at every age. -/
theorem gf_near_gg (hg : g ∈ GG) : ∃ s : ℕ → ℝ → ℝ, (∀ n, s n ∈ GF) ∧ ∀ y, Tendsto (fun n => s n y) atTop (𝓝 (g y)) := by
  -- `Q > 0`
  have up : ∀ {mu sigma Q : ℝ}, 0 < sigma → 0 < Q → ∃ s : ℕ → ℝ → ℝ, (∀ n, s n ∈ GF) ∧ ∀ y, Tendsto (fun n => s n y) atTop (𝓝 (ggLaw mu sigma Q y)) := by
    intro mu sigma Q hs hQ
    set k := 1 / Q ^ 2 with hk
    have k0 : 0 < k := by positivity
    have sk : √k = 1 / Q := by rw [hk, sqrt_div zero_le_one, sqrt_one, sqrt_sq hQ.le]
    let ps : ℕ → ℝ := fun n => 1 / 2 * (1 / ((n : ℝ) + 1))
    have p0 : ∀ n, 0 < ps n := fun n => by positivity
    have p1 : ∀ n, ps n < 1 := fun n => by
      have : 1 / ((n : ℝ) + 1) ≤ 1 := by rw [div_le_one (by positivity)]; have : (0 : ℝ) ≤ n := Nat.cast_nonneg n; linarith
      simp only [ps]; linarith
    have pt : Tendsto ps atTop (𝓝 0) := by
      have := (tendsto_one_div_add_atTop_nhds_zero_nat (𝕜 := ℝ)).const_mul (1 / 2)
      rwa [mul_zero] at this
    obtain ⟨hpos, e, e'⟩ := shape_gamma k0
    have small : ∀ w : ℝ, w ≠ 0 → exp (k * (w - soft 0 (exp w - 1))) < 1 := fun w hw => by
      rw [exp_lt_one_iff, soft, ite_eq_left rfl]
      exact mul_neg_of_pos_of_neg k0 (by linarith [add_one_lt_exp hw])
    have b := bell_tendsto (as := fun _ => k) (ls := fun _ => 1) (fun _ => k0) p0 p1 (fun _ => one_pos) (E := fun w => exp (k * (w - soft 0 (exp w - 1))))
      (fun w ws hws => (continuous_exp.tendsto _).comp (by simp only [one_mul]; exact hb_steady p0 tendsto_const_nhds pt le_rfl one_pos hws))
      (small 1 one_ne_zero) (small (-1) (by norm_num)) hpos
    have b' : ∀ w, Tendsto (fun n => bell k (ps n) 1 w) atTop (𝓝 (ggLaw 0 (√k / k) (1 / √k) w)) := fun w => by
      rw [← e', ← e]; exact b w
    have hs' : 0 < √k / k := div_pos (sqrt_pos.2 k0) k0
    obtain ⟨s, h1, h2⟩ := near_of_bells (fun _ => k0) p0 p1 (fun _ => one_pos) b' (show 0 < √k / k / sigma by positivity) (mu * (√k / k / sigma))
    refine ⟨s, h1, fun y => ?_⟩
    have := h2 y
    rw [ggLaw_placed 0 _ hs' (by positivity)] at this
    have a1 : (0 + mu * (√k / k / sigma)) / (√k / k / sigma) = mu := by rw [zero_add, mul_div_cancel_right₀]; positivity
    have a2 : √k / k / (√k / k / sigma) = sigma := by have := hs'.ne'; field_simp
    have a3 : 1 / √k = Q := by rw [sk, one_div_one_div]
    rwa [a1, a2, a3] at this
  obtain ⟨mu, sigma, Q, hs, rfl⟩ := hg
  rcases lt_trichotomy Q 0 with hQ | rfl | hQ
  · obtain ⟨s, h1, h2⟩ := up (mu := -mu) hs (neg_pos.2 hQ)
    refine ⟨fun n y => s n (-y), fun n => gf_reversed (h1 n), fun y => ?_⟩
    have := h2 (-y)
    have e : ggLaw (-mu) sigma (-Q) (-y) = ggLaw mu sigma Q y := by
      rw [ggLaw, ggLaw, ite_eq_right (neg_ne_zero.2 hQ.ne), ite_eq_right hQ.ne, ggamma_reversed, neg_neg, neg_neg]
    rwa [e] at this
  · let as : ℕ → ℝ := fun n => (n : ℝ) + 1
    have a0 : ∀ n, 0 < as n := fun n => by positivity
    have at0 : Tendsto as atTop atTop := tendsto_atTop_add_const_right _ _ tendsto_natCast_atTop_atTop
    have h2 : (0 : ℝ) < 1 / 2 := by norm_num
    obtain ⟨hpos, e⟩ := shape_normal
    have small : ∀ c : ℝ, c ^ 2 = 1 → exp (-c ^ 2 / 2) < 1 := fun c hc => by rw [exp_lt_one_iff, hc]; norm_num
    have ls : ∀ n, 0 < 1 / √(as n * (1 - 1 / 2)) := fun n => by have := a0 n; positivity
    have b := bell_tendsto (ps := fun _ => 1 / 2) a0 (fun _ => h2) (fun _ => by norm_num) ls (E := fun w => exp (-w ^ 2 / 2))
      (fun w ws hws => (continuous_exp.tendsto _).comp (hb_normal a0 (fun _ => h2) (fun _ => le_rfl) at0 hws)) (small 1 (by norm_num))
      (small (-1) (by norm_num)) hpos
    have b' : ∀ w, Tendsto (fun n => bell (as n) (1 / 2) (1 / √(as n * (1 - 1 / 2))) w) atTop (𝓝 (ggLaw 0 1 0 w)) := fun w => by
      rw [← e]; exact b w
    obtain ⟨s, h1, h3⟩ := near_of_bells a0 (fun _ => h2) (fun _ => by norm_num) ls b' (one_div_pos.2 hs) (mu / sigma)
    refine ⟨s, h1, fun y => ?_⟩
    have := h3 y
    rw [ggLaw_placed 0 _ one_pos (one_div_pos.2 hs)] at this
    have a1 : (0 + mu / sigma) / (1 / sigma) = mu := by field_simp; ring
    rwa [a1, one_div_one_div] at this
  · exact up hs hQ

/-- In the log-likelihood. -/
lemma near_gg (h : ∀ row ∈ rows, row.Legal) (hg : g ∈ GG) {e : ℝ} (he : 0 < e) : ∃ f ∈ GF, logLik rows g - e < logLik rows f := by
  obtain ⟨s, h1, h2⟩ := gf_near_gg hg
  have hp : PossibleD rows g := fun row hr => lik_pos (gg_laws.pos g hg) (gg_laws.integrable g hg) (h row hr)
  obtain ⟨n, hn⟩ := ((logLik_tendsto (fun n => gf_density (h1 n)) (gg_density hg) h2 hp).eventually_const_lt
    (show logLik rows g - e < logLik rows g by linarith)).exists
  exact ⟨_, h1 n, hn⟩

lemma near_power (h : ∀ row ∈ rows, row.Legal) (m : ℝ) {r : ℝ} (hr : 0 < r) (hp : PossibleD rows (powerLaw m r)) {e : ℝ} (he : 0 < e) :
    ∃ f ∈ GF, logLik rows (powerLaw m r) - e < logLik rows f := by
  obtain ⟨s, hs, -, hlim⟩ := powerLaw_near m hr
  obtain ⟨n, hn⟩ := ((logLik_tendsto (fun n => gg_density (hs n)) (powerLaw_density m hr) hlim hp).eventually_const_lt
    (show logLik rows (powerLaw m r) - e / 2 < logLik rows (powerLaw m r) by linarith)).exists
  obtain ⟨f, hf, hlt⟩ := near_gg h (hs n) (half_pos he)
  exact ⟨f, hf, by linarith⟩

lemma near_pareto (h : ∀ row ∈ rows, row.Legal) (m : ℝ) {r : ℝ} (hr : 0 < r) (hp : PossibleD rows (paretoLaw m r)) {e : ℝ} (he : 0 < e) :
    ∃ f ∈ GF, logLik rows (paretoLaw m r) - e < logLik rows f := by
  obtain ⟨s, -, hs, hlim⟩ := powerLaw_near (-m) hr
  obtain ⟨n, hn⟩ := ((logLik_tendsto (fun n => gg_density (hs n)) (paretoLaw_density m hr) (fun y => by rw [paretoLaw_reversed]; exact hlim (-y))
    hp).eventually_const_lt (show logLik rows (paretoLaw m r) - e / 2 < logLik rows (paretoLaw m r) by linarith)).exists
  obtain ⟨f, hf, hlt⟩ := near_gg h (hs n) (half_pos he)
  exact ⟨f, hf, by linarith⟩

lemma near_tails (h : ∀ row ∈ rows, row.Legal) {r₁ r₂ : ℝ} (h1 : 0 < r₁) (h2 : 0 < r₂) (m : ℝ) {e : ℝ} (he : 0 < e) :
    ∃ f ∈ GF, logLik rows (twoTails r₁ r₂ m) - e < logLik rows f := by
  have hr : 0 < r₁ + r₂ := by linarith
  have hp : 0 < r₁ / (r₁ + r₂) := by positivity
  have hp1 : r₁ / (r₁ + r₂) < 1 := by rw [div_lt_one hr]; linarith
  have lim := genF_logLik_tendsto h hp hp1 hr ((r₁ + r₂) * m)
  have e1 : (r₁ + r₂) * (r₁ / (r₁ + r₂)) = r₁ := by field_simp
  have e2 : (r₁ + r₂) * (1 - r₁ / (r₁ + r₂)) = r₂ := by rw [mul_sub, e1]; ring
  have e3 : (r₁ + r₂) * m / (r₁ + r₂) = m := by field_simp
  rw [e1, e2, e3] at lim
  obtain ⟨s, hlt, hs⟩ := ((lim.eventually_const_lt (show logLik rows (twoTails r₁ r₂ m) - e < logLik rows (twoTails r₁ r₂ m) by linarith)).and
    self_mem_nhdsWithin).exists
  exact ⟨_, mem_gf hp hp1 hs hr _, hlt⟩

/-! ## The theorems -/

/-- `g` is at least as likely as every GeneralizedGamma, as every power law that stops at an age and every Pareto law that begins at one (among those under
which the data are possible), and as every law with two exponential tails. -/
def Beats (rows : List Row) (g : ℝ → ℝ) : Prop :=
  (∀ f ∈ GG, logLik rows f ≤ logLik rows g) ∧
    (∀ m r, 0 < r → (PossibleD rows (powerLaw m r) → logLik rows (powerLaw m r) ≤ logLik rows g) ∧
      (PossibleD rows (paretoLaw m r) → logLik rows (paretoLaw m r) ≤ logLik rows g)) ∧
    ∀ r₁ r₂ m, 0 < r₁ → 0 < r₂ → logLik rows (twoTails r₁ r₂ m) ≤ logLik rows g

lemma best_beats (h : ∀ row ∈ rows, row.Legal) (hb : IsBest GF rows g) : Beats rows g := by
  have key : ∀ {x : ℝ}, (∀ e > 0, ∃ f ∈ GF, x - e < logLik rows f) → x ≤ logLik rows g := fun hx => le_of_forall_pos_lt_add fun e he => by
    obtain ⟨f, hf, hlt⟩ := hx e he
    linarith [hb.2 f hf]
  exact ⟨fun f hf => key fun e he => near_gg h hf he,
    fun m r hr => ⟨fun hp => key fun e he => near_power h m hr hp he, fun hp => key fun e he => near_pareto h m hr hp he⟩,
    fun r₁ r₂ m h1 h2 => key fun e he => near_tails h h1 h2 m he⟩

lemma tails_side {r₁ r₂ : ℝ} (m y : ℝ) : SideAt (twoTails r₁ r₂ m) y := by
  refine sideAt_of_continuousAt (Continuous.continuousAt ?_)
  refine continuous_const.mul (continuous_exp.comp ?_)
  refine Continuous.if_le (by fun_prop) (by fun_prop) continuous_id continuous_const fun y hy => ?_
  have hy : y = m := hy
  rw [hy]; ring

/-- The log-likelihood under a law at the edge is that of its density. -/
lemma edge_cases {μ : Measure ℝ} (hμ : Edge μ) (hp : Possible rows μ) :
    (∃ f ∈ GG, limLogLik rows μ = logLik rows f) ∨
    (∃ m r, 0 < r ∧ (PossibleD rows (powerLaw m r) ∧ limLogLik rows μ = logLik rows (powerLaw m r) ∨
      PossibleD rows (paretoLaw m r) ∧ limLogLik rows μ = logLik rows (paretoLaw m r))) ∨
    ∃ r₁ r₂ m, 0 < r₁ ∧ 0 < r₂ ∧ limLogLik rows μ = logLik rows (twoTails r₁ r₂ m) := by
  rcases hμ with ⟨f, hf, e⟩ | ⟨m, r, hr, e | e⟩ | ⟨r₁, r₂, m, h1, h2, e⟩
  · obtain ⟨ψ, law, -⟩ := gg_logConcave f hf
    have hc : ∀ y, SideAt f y := fun y => sideAt_of_continuousAt (law.slope y).continuousAt
    exact Or.inl ⟨f, hf, by rw [e, limLogLik_density (gg_density hf) hc]⟩
  · refine Or.inr (Or.inl ⟨m, r, hr, Or.inl ⟨fun row hr' => ?_, by rw [e, limLogLik_density (powerLaw_density m hr) (powerLaw_side m hr)]⟩⟩)
    have := hp row hr'; rwa [e, limLik_density (powerLaw_density m hr) (powerLaw_side m hr)] at this
  · refine Or.inr (Or.inl ⟨m, r, hr, Or.inr ⟨fun row hr' => ?_, by rw [e, limLogLik_density (paretoLaw_density m hr) (paretoLaw_side m hr)]⟩⟩)
    have := hp row hr'; rwa [e, limLik_density (paretoLaw_density m hr) (paretoLaw_side m hr)] at this
  · exact Or.inr (Or.inr ⟨r₁, r₂, m, h1, h2, by rw [e, limLogLik_density (twoTails_density h1 h2 m) (tails_side m)]⟩)

lemma beats_edge {μ : Measure ℝ} (hμ : Edge μ) (hp : Possible rows μ) (hb : Beats rows g) : limLogLik rows μ ≤ logLik rows g := by
  rcases edge_cases hμ hp with ⟨f, hf, e⟩ | ⟨m, r, hr, ⟨hp, e⟩ | ⟨hp, e⟩⟩ | ⟨r₁, r₂, m, h1, h2, e⟩ <;> rw [e]
  · exact hb.1 f hf
  · exact (hb.2.1 m r hr).1 hp
  · exact (hb.2.1 m r hr).2 hp
  · exact hb.2.2 _ _ m h1 h2

lemma edge_near (h : ∀ row ∈ rows, row.Legal) {μ : Measure ℝ} (hμ : Edge μ) (hp : Possible rows μ) :
    ∀ e > 0, ∃ f ∈ GF, limLogLik rows μ - e < logLik rows f := by
  intro e he
  rcases edge_cases hμ hp with ⟨f, hf, e'⟩ | ⟨m, r, hr, ⟨hp, e'⟩ | ⟨hp, e'⟩⟩ | ⟨r₁, r₂, m, h1, h2, e'⟩ <;> rw [e']
  · exact near_gg h hf he
  · exact near_power h m hr hp he
  · exact near_pareto h m hr hp he
  · exact near_tails h h1 h2 m he

/-- **Theorem 1** of larger_families.rst for the `GeneralizedF`, whole. Let no age explain every row, and let some row be a failure at a known age or an
interval. There is a best answer if and only if some member is at least as likely as every GeneralizedGamma (the Normal, `Q = 0`, among them), as every power
law that stops at an age and every Pareto law that begins at one, among those under which the data are possible, and as every law with two exponential
tails. -/
theorem gf_best_iff (h : ∀ row ∈ rows, row.Legal) (hno : ¬∃ t, ∀ row ∈ rows, t ∈ row.known.range) (hnear : ∃ row ∈ rows, Near row.known) :
    (∃ g, IsBest GF rows g) ↔ ∃ g ∈ GF, Beats rows g := by
  constructor
  · rintro ⟨g, hb⟩; exact ⟨g, hb.1, best_beats h hb⟩
  · rintro ⟨g, hg, hb⟩
    obtain ⟨μ, hμ, hpos, hall⟩ := exists_limit gf_logConcave gf_laws ⟨g, hg⟩ h hno hnear
    rcases hμ with ⟨f, hf, e⟩ | hlim
    · obtain ⟨ψ, law, -⟩ := gf_logConcave f hf
      have hcont : Continuous f := continuous_iff_continuousAt.2 fun z => (law.slope z).continuousAt
      refine ⟨f, hf, fun k hk => (hall k hk).trans (le_of_eq ?_)⟩
      rw [e, limLogLik_member (gf_laws.pos f hf) (gf_laws.integrable f hf) hcont]
    · exact ⟨g, hg, fun k hk => (hall k hk).trans (beats_edge (gf_limit_laws hlim) hpos hb)⟩

/-- **Theorem 3** of larger_families.rst, first half, for the `GeneralizedF`: with one-sided rows, no age that explains them all, and those found failed not
older on the mean than those still running, there is no best answer. -/
theorem gf_no_best_one_sided (h : ∀ row ∈ rows, row.Legal) (hs : OneSided rows) (hno : ¬∃ t, ∀ row ∈ rows, t ∈ row.known.range)
    (hmean : sumFailed rows / foundFailed rows ≤ sumRunning rows / stillRunning rows) (g : ℝ → ℝ) : ¬IsBest GF rows g :=
  families_no_best_one_sided gf_logConcave gf_laws h hs hno hmean g

/-- **Theorem 3**, second half, for the `GeneralizedF`: with one-sided rows and no age that explains them all there is a best answer exactly when some member is
at least as likely as `V` and as every law at the edge. -/
theorem gf_best_iff_one_sided (h : ∀ row ∈ rows, row.Legal) (hs : OneSided rows) (hno : ¬∃ t, ∀ row ∈ rows, t ∈ row.known.range) :
    (∃ g, IsBest GF rows g) ↔ ∃ g ∈ GF, level rows ≤ logLik rows g ∧ Beats rows g := by
  have iff := families_best_iff_one_sided gf_logConcave gf_laws h hs hno fun μ hμ hp => edge_near h (gf_limit_laws hμ) hp
  constructor
  · intro hbest
    obtain ⟨g₁, h₁, hV, -⟩ := iff.1 hbest
    obtain ⟨g, hg, hb⟩ := hbest
    exact ⟨g, hg, hV.trans (hb _ h₁), best_beats h ⟨hg, hb⟩⟩
  · rintro ⟨g, hg, hV, hb⟩
    exact iff.2 ⟨g, hg, hV, fun μ hμ hp => beats_edge (gf_limit_laws hμ) hp hb⟩

/-- **Theorem 2** of larger_families.rst for the `GeneralizedF`, first part: some age explains every row and the rows gain from closeness to it: no best answer.
(The other parts are `families_best_of_one_age`, `families_curve_of_one_age` and `families_no_best_of_one_kind` with `gf_laws`.) -/
theorem gf_no_best_of_one_age (h : ∀ row ∈ rows, row.Legal) {t : ℝ} (ht : ∀ row ∈ rows, t ∈ row.known.range)
    (hgain : ∃ row ∈ rows, Gains t row.known) (g : ℝ → ℝ) : ¬IsBest GF rows g :=
  families_no_best_of_one_age gf_laws h ht hgain g

end Surpyval.LargerFamiliesFBest

#print axioms Surpyval.LargerFamiliesFBest.gf_near_gg
#print axioms Surpyval.LargerFamiliesFBest.gf_best_iff
#print axioms Surpyval.LargerFamiliesFBest.gf_no_best_one_sided
#print axioms Surpyval.LargerFamiliesFBest.gf_best_iff_one_sided
#print axioms Surpyval.LargerFamiliesFBest.gf_no_best_of_one_age
