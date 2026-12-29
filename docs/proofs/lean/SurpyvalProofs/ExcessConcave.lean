import SurpyvalProofs.ExcessNoBest
import SurpyvalProofs.AdditiveLinesGap

/-!
# `ExcessHazard`: data on which a function that is concave lies over the log-likelihood

Theorem E5 of `docs/proofs/additive_distributional.rst`. If every event outside the settled intervals has a population rate `p` of 0, or was watched in its interval for a time `T` with
`p T ≥ 1`, then `lid` (the page's `Q`) is concave (`excess_over_concave`), no value of the log-likelihood is above it (`excess_below_over`), and it is the log-likelihood with the
rates of the intervals `V` at 0, near every point at which their slopes at 0 are below 0 (`excess_over_is_it`). So planes tangent to that log-likelihood at such points are ceilings
(`excess_gap`).
-/

open Real Set Filter Topology Matrix

namespace Surpyval.ExcessConcave

open Surpyval.ExcessRates Surpyval.ExcessNoBest

/-! ## One event -/

/-- `log (p + e ^ η) - T e ^ η` is concave if `p = 0` or `p T ≥ 1`. -/
lemma event_concave {q T : ℝ} (hq : 0 ≤ q) (hT : 0 ≤ T) (h : q = 0 ∨ 1 ≤ q * T) : ConcaveOn ℝ univ fun η : ℝ => log (q + exp η) - T * exp η := by
  have hp : ∀ η : ℝ, 0 < q + exp η := fun η => by positivity
  have hd : ∀ η : ℝ, HasDerivAt (fun η : ℝ => log (q + exp η) - T * exp η) (1 - q / (q + exp η) - T * exp η) η := fun η => by
    refine ((((hasDerivAt_exp η).const_add q).log (hp η).ne').sub ((hasDerivAt_exp η).const_mul T)).congr_deriv ?_
    have := (hp η).ne'
    field_simp; ring
  have ha : Antitone (deriv fun η : ℝ => log (q + exp η) - T * exp η) := by
    intro x y hxy
    rw [(hd x).deriv, (hd y).deriv]
    have h1 := exp_le_exp.2 hxy
    have h2 : q / (q + exp x) - q / (q + exp y) ≤ T * (exp y - exp x) := by
      rcases h with rfl | h
      · simp only [zero_div, sub_self]; exact mul_nonneg hT (sub_nonneg.2 h1)
      · have hq0 : 0 < q := lt_of_le_of_ne hq fun e => by rw [← e, zero_mul] at h; linarith
        have hx := exp_pos x
        have hy := exp_pos y
        rw [div_sub_div _ _ (hp x).ne' (hp y).ne', div_le_iff₀ (mul_pos (hp x) (hp y))]
        have e : q * (q + exp y) - (q + exp x) * q = q * (exp y - exp x) := by ring
        rw [e]
        have h3 : q ≤ T * ((q + exp x) * (q + exp y)) := by
          have h4 : q * q ≤ (q + exp x) * (q + exp y) := by nlinarith [mul_pos hx hy, mul_pos hq0 hx, mul_pos hq0 hy]
          nlinarith [mul_le_mul_of_nonneg_left h4 hT, mul_le_mul_of_nonneg_left h hq]
        nlinarith [mul_le_mul_of_nonneg_right h3 (sub_nonneg.2 h1)]
    linarith
  exact ha.concaveOn_univ_of_deriv fun η => (hd η).differentiableAt

variable {ι κ : Type*} [Fintype ι] {p : ℕ} {D : ExData ι κ p}

/-- What the page asks of an interval's events: no population rate, or one times the time watched that is at least 1. -/
def Bends (D : ExData ι κ p) (k : κ) : Prop := ∀ i ∈ D.events k, D.pop i = 0 ∨ 1 ≤ D.pop i * D.time i k

/-- A concave function of a line in the parameters is concave. -/
lemma concave_line {f : ℝ → ℝ} (hf : ConcaveOn ℝ univ f) (z : Fin p → ℝ) : ConcaveOn ℝ univ fun q : ℝ × (Fin p → ℝ) => f (q.1 + q.2 ⬝ᵥ z) := by
  refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
  have := hf.2 (mem_univ (x.1 + x.2 ⬝ᵥ z)) (mem_univ (y.1 + y.2 ⬝ᵥ z)) ha hb hab
  simp only [smul_eq_mul, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, add_dotProduct, smul_dotProduct] at this ⊢
  rwa [show a * x.1 + b * y.1 + (a * (x.2 ⬝ᵥ z) + b * (y.2 ⬝ᵥ z)) = a * (x.1 + x.2 ⬝ᵥ z) + b * (y.1 + y.2 ⬝ᵥ z) by ring]

/-- An interval's part is concave in the log of its rate and the coefficients together. -/
lemma part_concave (hD : D.Legal) {k : κ} (hk : Bends D k) : ConcaveOn ℝ univ fun q : ℝ × (Fin p → ℝ) => D.partLik k (exp q.1) q.2 := by
  classical
  have e : (fun q : ℝ × (Fin p → ℝ) => D.partLik k (exp q.1) q.2) = fun q => ∑ i,
      D.n i * ((if i ∈ D.events k then log (D.pop i + exp (q.1 + q.2 ⬝ᵥ D.z i)) else 0) - D.time i k * exp (q.1 + q.2 ⬝ᵥ D.z i)) := by
    funext q
    simp only [ExData.partLik, ExData.r, mul_sub, Finset.sum_sub_distrib, mul_ite, mul_zero, Finset.sum_ite_mem, Finset.univ_inter, exp_add]
    rw [Finset.mul_sum]
    congr 1
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [e]
  have hi : ∀ i, ConcaveOn ℝ univ fun q : ℝ × (Fin p → ℝ) =>
      D.n i * ((if i ∈ D.events k then log (D.pop i + exp (q.1 + q.2 ⬝ᵥ D.z i)) else 0) - D.time i k * exp (q.1 + q.2 ⬝ᵥ D.z i)) := by
    intro i
    by_cases h : i ∈ D.events k
    · simp only [ite_eq_left h]
      exact (concave_line (event_concave (hD.pop_nonneg i) (hD.time_nonneg i k) (hk i h)) (D.z i)).smul (hD.n_pos i).le
    · simp only [ite_eq_right h, zero_sub]
      have h1 : ConcaveOn ℝ univ fun η : ℝ => -(D.time i k * exp η) := (convexOn_exp.smul (hD.time_nonneg i k)).neg
      exact (concave_line h1 (D.z i)).smul (hD.n_pos i).le
  refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
  simp only [smul_eq_mul, Finset.mul_sum]
  rw [← Finset.sum_add_distrib]
  exact Finset.sum_le_sum fun i _ => (hi i).2 (mem_univ x) (mem_univ y) ha hb hab

/-! ## The best rate of an interval -/

/-- The highest value of an interval's part over its rate. -/
noncomputable def top (D : ExData ι κ p) (k : κ) (β : Fin p → ℝ) : ℝ := sSup ((fun lam => D.partLik k lam β) '' {lam | D.PartFinite k lam β})

/-- It is reached (Lemma E1): at 0 exactly if the slope at 0 is not above 0. -/
lemma top_reached (hD : D.Legal) (k : κ) (β : Fin p → ℝ) : ∃ lam, D.PartFinite k lam β ∧ D.partLik k lam β = top D k β ∧
    (∀ lam', D.PartFinite k lam' β → D.partLik k lam' β ≤ top D k β) ∧ (lam = 0 ↔ ¬ D.Up k β) := by
  obtain ⟨lam, h1, h2, h3⟩ := (excess_rate_best hD k β).2
  have : IsGreatest ((fun lam => D.partLik k lam β) '' {lam | D.PartFinite k lam β}) (D.partLik k lam β) :=
    ⟨⟨lam, h1, rfl⟩, by rintro _ ⟨lam', h, rfl⟩; exact (h2 lam' h).1⟩
  have e : top D k β = D.partLik k lam β := this.csSup_eq
  exact ⟨lam, h1, e.symm, fun lam' h => by rw [e]; exact (h2 lam' h).1, h3⟩

/-- Rates above 0 come as near to an interval's value at any rate as wanted. -/
lemma near_rate {k : κ} {lam : ℝ} {β : Fin p → ℝ} (h : D.PartFinite k lam β) {ε : ℝ} (he : 0 < ε) :
    ∃ θ, D.partLik k lam β - ε < D.partLik k (exp θ) β := by
  rcases h.1.eq_or_lt with h0 | h0
  · have hc : ContinuousAt (fun x => D.partLik k x β) lam := by
      unfold ExData.partLik
      refine ContinuousAt.sub (tendsto_finsetSum _ fun i hi => ?_) (continuousAt_id.mul continuousAt_const)
      exact (((continuous_const.add (continuous_id.mul continuous_const)).continuousAt).log (h.2 i hi).ne').const_mul _
    have h1 : Tendsto (fun x => D.partLik k x β) (𝓝[>] lam) (𝓝 (D.partLik k lam β)) := hc.tendsto.mono_left nhdsWithin_le_nhds
    obtain ⟨x, hx, hx0⟩ := ((h1.eventually_const_lt (sub_lt_self _ he)).and (self_mem_nhdsWithin : Ioi lam ∈ 𝓝[>] lam)).exists
    have hx0 : lam < x := hx0
    exact ⟨log x, by rw [exp_log (by linarith)]; exact hx⟩
  · exact ⟨log lam, by rw [exp_log h0]; linarith⟩

lemma exp_finite (hD : D.Legal) (k : κ) (θ : ℝ) (β : Fin p → ℝ) : D.PartFinite k (exp θ) β :=
  ⟨(exp_pos _).le, fun i _ => add_pos_of_nonneg_of_pos (hD.pop_nonneg i) (mul_pos (exp_pos _) (r_pos _ _))⟩

/-- The highest value over the rate is concave in the coefficients. -/
lemma top_concave (hD : D.Legal) {k : κ} (hk : Bends D k) : ConcaveOn ℝ univ (top D k) := by
  refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
  refine le_of_forall_pos_le_add fun ε he => ?_
  obtain ⟨l1, f1, e1, -, -⟩ := top_reached hD k x
  obtain ⟨l2, f2, e2, -, -⟩ := top_reached hD k y
  obtain ⟨θ1, h1⟩ := near_rate f1 he
  obtain ⟨θ2, h2⟩ := near_rate f2 he
  obtain ⟨-, -, -, h3, -⟩ := top_reached hD k (a • x + b • y)
  have h4 := (part_concave hD hk).2 (mem_univ (θ1, x)) (mem_univ (θ2, y)) ha hb hab
  have h5 := h3 _ (exp_finite hD k (a * θ1 + b * θ2) _)
  simp only [smul_eq_mul, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd] at h4 ⊢
  rw [e1] at h1
  rw [e2] at h2
  have h6 := add_le_add (mul_le_mul_of_nonneg_left h1.le ha) (mul_le_mul_of_nonneg_left h2.le hb)
  have e : a * ε + b * ε = ε := by rw [← add_mul, hab, one_mul]
  linarith

/-! ## Theorem E5 -/

variable [Fintype κ] [DecidableEq κ]

/-- `Q` of the page: the intervals in `R` with the logs `θ` of their rates, and those in `V` each at its best rate. -/
noncomputable def lid (D : ExData ι κ p) (R V : Finset κ) (q : (κ → ℝ) × (Fin p → ℝ)) : ℝ := ∑ k ∈ R, D.partLik k (exp (q.1 k)) q.2 + ∑ k ∈ V, top D k q.2

/-- What the settled intervals add, with the rate 0: the same at every coefficient. -/
noncomputable def settledPart (D : ExData ι κ p) (R V : Finset κ) : ℝ := ∑ k ∈ (R ∪ V)ᶜ, D.partLik k 0 0

/-- **Theorem E5** of additive_distributional.rst, first claim. If every event in the intervals `R` and `V` has a population rate of 0, or one that makes at least 1 with the time watched, then
`Q` is concave in the logs of the rates and the coefficients. -/
theorem excess_over_concave (hD : D.Legal) {R V : Finset κ} (h : ∀ k ∈ R ∪ V, Bends D k) : ConcaveOn ℝ univ (lid D R V) := by
  refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
  unfold lid
  simp only [smul_eq_mul, mul_add, Finset.mul_sum]
  have h1 := Finset.sum_le_sum fun k (hk : k ∈ R) => (part_concave hD (h k (Finset.mem_union_left _ hk))).2 (mem_univ (x.1 k, x.2)) (mem_univ (y.1 k, y.2)) ha hb hab
  have h2 := Finset.sum_le_sum fun k (hk : k ∈ V) => (top_concave hD (h k (Finset.mem_union_right _ hk))).2 (mem_univ x.2) (mem_univ y.2) ha hb hab
  simp only [smul_eq_mul, Finset.sum_add_distrib, Prod.smul_mk, Prod.mk_add_mk] at h1 h2
  simp only [Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
  linarith

omit [DecidableEq κ] in
lemma split_sum [DecidableEq κ] {R V : Finset κ} (hRV : Disjoint R V) (f : κ → ℝ) : ∑ k, f k = ∑ k ∈ R, f k + ∑ k ∈ V, f k + ∑ k ∈ (R ∪ V)ᶜ, f k := by
  rw [← Finset.sum_union hRV, Finset.sum_add_sum_compl]

variable [DecidableEq (Fin p → ℝ)]

/-- **Theorem E5** of additive_distributional.rst, second claim. Let the intervals outside `R` and `V` be settled. Where the rates in `R` are above 0, the log-likelihood is at most `Q` and
what the settled intervals add; and any number that `Q` and that never pass, the log-likelihood never passes, at any rates and coefficients. -/
theorem excess_below_over (hD : D.Legal) {R V : Finset κ} (hRV : Disjoint R V) (hs : ∀ k, k ∉ R ∪ V → D.Settled k) :
    (∀ lam β, D.Finite lam β → (∀ k ∈ R, 0 < lam k) → D.logLik lam β ≤ lid D R V (fun k => log (lam k), β) + settledPart D R V) ∧
      ∀ M, (∀ q, lid D R V q + settledPart D R V ≤ M) → ∀ lam β, D.Finite lam β → D.logLik lam β ≤ M := by
  have hset : ∀ (lam : κ → ℝ) β, D.Finite lam β → ∑ k ∈ (R ∪ V)ᶜ, D.partLik k (lam k) β ≤ settledPart D R V := fun lam β hf =>
    Finset.sum_le_sum fun k hk => by
      refine ((excess_settled hD (hs k (Finset.mem_compl.1 hk)) β).2 _ (hf k)).1.trans (le_of_eq ?_)
      simp [ExData.partLik]
  have hV : ∀ (lam : κ → ℝ) β, D.Finite lam β → ∑ k ∈ V, D.partLik k (lam k) β ≤ ∑ k ∈ V, top D k β := fun lam β hf =>
    Finset.sum_le_sum fun k _ => (top_reached hD k β).choose_spec.2.2.1 _ (hf k)
  constructor
  · intro lam β hf hpos
    unfold ExData.logLik lid
    rw [split_sum hRV]
    have h1 : ∑ k ∈ R, D.partLik k (exp (log (lam k))) β = ∑ k ∈ R, D.partLik k (lam k) β := Finset.sum_congr rfl fun k hk => by rw [exp_log (hpos k hk)]
    simp only [h1]
    linarith [hset lam β hf, hV lam β hf]
  · intro M hM lam β hf
    refine le_of_forall_pos_le_add fun ε he => ?_
    have he' : 0 < ε / (R.card + 1) := by positivity
    choose θ hθ using fun k => near_rate (hf k) he'
    have h1 := hM (θ, β)
    unfold lid at h1
    unfold ExData.logLik
    rw [split_sum hRV]
    have h2 : ∑ k ∈ R, D.partLik k (lam k) β ≤ ∑ k ∈ R, D.partLik k (exp (θ k)) β + ε := by
      have h3 := Finset.sum_le_sum fun k (_ : k ∈ R) => (sub_lt_iff_lt_add.1 (hθ k)).le
      rw [Finset.sum_add_distrib, Finset.sum_const, nsmul_eq_mul] at h3
      have h4 : (R.card : ℝ) * (ε / (R.card + 1)) ≤ ε := by
        rw [mul_div_assoc', div_le_iff₀ (by positivity)]; nlinarith
      linarith
    simp only at h1
    linarith [hset lam β hf, hV lam β hf]

/-- The rates of the fit: `e ^ θ` in `R`, and 0 elsewhere. -/
noncomputable def fitRates (R : Finset κ) (θ : κ → ℝ) (k : κ) : ℝ := if k ∈ R then exp (θ k) else 0

omit [DecidableEq (Fin p → ℝ)] in
/-- **Theorem E5** of additive_distributional.rst, third claim. At coefficients at which every interval in `V` has a slope at 0 that is below 0 (and no event with a population rate of 0), `Q` and what
the settled intervals add is the log-likelihood with the rates in `V` at 0. It is so at every point near, so the slopes are the same too. -/
theorem excess_over_is_it (hD : D.Legal) {R V : Finset κ} (hRV : Disjoint R V) {q : (κ → ℝ) × (Fin p → ℝ)}
    (hV : ∀ k ∈ V, (∀ i ∈ D.events k, D.pop i ≠ 0) ∧ ∑ i ∈ D.events k, D.n i * D.r q.2 i / D.pop i - ∑ i, D.n i * D.time i k * D.r q.2 i < 0) :
    ∀ᶠ q' in 𝓝 q, lid D R V q' + settledPart D R V = D.logLik (fitRates R q'.1) q'.2 := by
  have hr : ∀ i, Continuous fun q : (κ → ℝ) × (Fin p → ℝ) => D.r q.2 i := fun i => continuous_exp.comp (continuous_snd.dotProduct continuous_const)
  have h1 : ∀ᶠ q' in 𝓝 q, ∀ k ∈ V, ∑ i ∈ D.events k, D.n i * D.r q'.2 i / D.pop i - ∑ i, D.n i * D.time i k * D.r q'.2 i < 0 := by
    refine (Finset.eventually_all _).2 fun k hk => ?_
    have hc : Continuous fun q' : (κ → ℝ) × (Fin p → ℝ) => ∑ i ∈ D.events k, D.n i * D.r q'.2 i / D.pop i - ∑ i, D.n i * D.time i k * D.r q'.2 i :=
      (continuous_finsetSum _ fun i _ => ((hr i).const_mul _).div_const _).sub (continuous_finsetSum _ fun i _ => (hr i).const_mul _)
    exact (hc.tendsto q).eventually_lt_const (hV k hk).2
  filter_upwards [h1] with q' hq'
  unfold lid ExData.logLik settledPart
  rw [split_sum hRV]
  have e1 : ∑ k ∈ R, D.partLik k (fitRates R q'.1 k) q'.2 = ∑ k ∈ R, D.partLik k (exp (q'.1 k)) q'.2 :=
    Finset.sum_congr rfl fun k hk => by rw [fitRates, ite_eq_left hk]
  have e2 : ∑ k ∈ V, D.partLik k (fitRates R q'.1 k) q'.2 = ∑ k ∈ V, top D k q'.2 := by
    refine Finset.sum_congr rfl fun k hk => ?_
    obtain ⟨lam, -, h3, -, h4⟩ := top_reached hD k q'.2
    have : ¬ D.Up k q'.2 := by
      rintro (⟨i, hi, h⟩ | h)
      · exact (hV k hk).1 i hi h
      · linarith [hq' k hk]
    rw [fitRates, ite_eq_right (Finset.disjoint_right.1 hRV hk), ← h3, h4.2 this]
  have e3 : ∑ k ∈ (R ∪ V)ᶜ, D.partLik k (fitRates R q'.1 k) q'.2 = ∑ k ∈ (R ∪ V)ᶜ, D.partLik k 0 0 := by
    refine Finset.sum_congr rfl fun k hk => ?_
    have : k ∉ R := fun h => Finset.mem_compl.1 hk (Finset.mem_union_left _ h)
    rw [fitRates, ite_eq_right this]; simp [ExData.partLik]
  rw [e1, e2, e3]

/-- **Theorem E5** of additive_distributional.rst, as the code uses it. Let every event in `R` and `V` be as above, and the other intervals be settled. Take points at which every interval in `V` has a slope
at 0 below 0, with the slopes `s j` of the log-likelihood there (with the rates in `V` at 0), and weights that add to 1 and make the slopes level. Then the log-likelihood is nowhere above the same
mix of the tangent planes. -/
theorem excess_gap (hD : D.Legal) {R V : Finset κ} (hRV : Disjoint R V) (hs : ∀ k, k ∉ R ∪ V → D.Settled k) (h : ∀ k ∈ R ∪ V, Bends D k)
    {J : Type*} [Fintype J] {q : J → (κ → ℝ) × (Fin p → ℝ)}
    (hV : ∀ j, ∀ k ∈ V, (∀ i ∈ D.events k, D.pop i ≠ 0) ∧ ∑ i ∈ D.events k, D.n i * D.r (q j).2 i / D.pop i - ∑ i, D.n i * D.time i k * D.r (q j).2 i < 0)
    {s : J → ((κ → ℝ) × (Fin p → ℝ)) →L[ℝ] ℝ} (hsl : ∀ j, HasFDerivAt (fun q => D.logLik (fitRates R q.1) q.2) (s j) (q j))
    {w : J → ℝ} (hw : ∀ j, 0 ≤ w j) (hw1 : ∑ j, w j = 1) (hlevel : ∑ j, w j • s j = 0) {lam : κ → ℝ} {β : Fin p → ℝ} (hf : D.Finite lam β) :
    D.logLik lam β ≤ ∑ j, w j * (D.logLik (fitRates R (q j).1) (q j).2 - s j (q j)) := by
  refine (excess_below_over hD hRV hs).2 _ (fun x => ?_) lam β hf
  have hc : ConcaveOn ℝ univ fun q => lid D R V q + settledPart D R V := (excess_over_concave hD h).add_const _
  have h1 : ∀ j, lid D R V x + settledPart D R V ≤ D.logLik (fitRates R (q j).1) (q j).2 + s j (x - q j) := fun j => by
    have h2 := excess_over_is_it hD hRV (hV j)
    have h3 := AdditiveLinesGap.below_tangent hc (mem_univ (q j)) (mem_univ x) ((hsl j).congr_of_eventuallyEq h2)
    simp only [h2.self_of_nhds] at h3
    exact h3
  calc lid D R V x + settledPart D R V = ∑ j, w j * (lid D R V x + settledPart D R V) := by rw [← Finset.sum_mul, hw1, one_mul]
    _ ≤ ∑ j, w j * (D.logLik (fitRates R (q j).1) (q j).2 + s j (x - q j)) := Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (h1 j) (hw j)
    _ = ∑ j, w j * (D.logLik (fitRates R (q j).1) (q j).2 - s j (q j)) + ∑ j, w j * s j x := by
      rw [← Finset.sum_add_distrib]; exact Finset.sum_congr rfl fun j _ => by rw [map_sub]; ring
    _ = _ := by
      have : ∑ j, w j * s j x = 0 := by
        have h4 := congrArg (fun φ : ((κ → ℝ) × (Fin p → ℝ)) →L[ℝ] ℝ => φ x) hlevel
        simpa using h4
      rw [this, add_zero]

end Surpyval.ExcessConcave

#print axioms Surpyval.ExcessConcave.excess_over_concave
#print axioms Surpyval.ExcessConcave.excess_below_over
#print axioms Surpyval.ExcessConcave.excess_over_is_it
#print axioms Surpyval.ExcessConcave.excess_gap
