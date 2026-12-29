import SurpyvalProofs.RecurrentFrailtyRegress

/-!
# Recurrent events with a log-normal frailty: the limit that the likelihood rises to

Theorem 21 of `recurrent_frailty.rst`: where every event is at the end of its cluster's watch, one at most to
a cluster, there is a best answer exactly if some point reaches the supremum `B` of the Normal regression of
the ends.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions hiding Data
open Surpyval.RecurrentFrailtyData Surpyval.RecurrentFrailtyBounded Surpyval.RecurrentFrailtyBest
open Surpyval.RecurrentFrailtyEnds Surpyval.RecurrentFrailtyLimit Surpyval.RecurrentFrailtyGumbel
open Surpyval.RecurrentFrailtyRegress

set_option linter.unusedSectionVars false

namespace Surpyval.RecurrentFrailtyNormalLimit

variable {κ ι γ F : Type*} [Fintype κ] [Fintype ι] [Fintype γ] [Fintype F] [DecidableEq γ]
  {d : Watch (ℝ × ℝ × (κ → ℝ)) ι γ F} {zc : γ → κ → ℝ} {V : γ → ℝ}

/-! ## The likelihood over the ends -/

lemma split (h : Ends d zc V) (φ : ℝ × ℝ × (κ → ℝ)) (μ : Measure ℝ) :
    d.logLik φ μ = ∑ f, (top zc V φ (d.group (d.at f)) + psi μ 1 (d.area φ (d.group (d.at f)))) +
      ∑ g with d.count g = 0, psi μ 0 (d.area φ g) := by
  have h1 : ∀ g, psi μ (d.count g) (d.area φ g) =
      d.count g * psi μ 1 (d.area φ g) + if d.count g = 0 then psi μ 0 (d.area φ g) else 0 := fun g => by
    have := h.one g
    interval_cases h2 : d.count g <;> simp
  have h3 : ∀ f, d.lin φ (d.at f) (d.v f) = top zc V φ (d.group (d.at f)) := fun f => by
    rw [lin_end h, h.event]; ring
  unfold Watch.logLik Watch.events
  simp only [h1, h3, Finset.sum_add_distrib]
  rw [← RecurrentFrailtyUnbounded.sum_count d fun g => psi μ 1 (d.area φ g), Finset.sum_filter]
  ring

/-- With the integrated intensities `exp (b t g)`, and `θ = (ρ b) ^ 2`. -/
lemma over_ends {b ρ : ℝ} (hb : 0 < b) (hρ : 0 < ρ) (t : γ → ℝ) (u : γ → ℝ) :
    ∑ f, (u (d.group (d.at f)) + psi (lognormalLaw ((ρ * b) ^ 2)) 1 (exp (b * t (d.group (d.at f))))) +
      ∑ g with d.count g = 0, psi (lognormalLaw ((ρ * b) ^ 2)) 0 (exp (b * t g)) =
    shape d (1 / b) ρ t + ∑ f, (u (d.group (d.at f)) - b * t (d.group (d.at f)) - log b) := by
  have h1 : ∀ t, psi (lognormalLaw ((ρ * b) ^ 2)) 1 (exp (b * t)) = log (avg nor (1 / b) ρ t / ρ) - b * t - log b :=
    fun t => by
      have h2 := congrArg log (mass_one hb hρ t)
      have h3 := (lognormalLaw_isFrailty ((ρ * b) ^ 2)).mass_pos 1 (exp_pos (b * t))
      rw [log_mul (exp_pos _).ne' h3.ne', log_exp, log_mul (by positivity)
        (div_pos (avg_pos nor_continuous nor_pos nor_le_one _ ρ t) hρ).ne', one_div, log_inv, ← one_div] at h2
      unfold psi; linarith
  have h4 : ∀ t, psi (lognormalLaw ((ρ * b) ^ 2)) 0 (exp (b * t)) = log (avg cum (1 / b) ρ t) := fun t => by
    rw [psi, mass_none hb hρ]
  simp only [h1, h4, shape, Finset.sum_add_distrib, Finset.sum_sub_distrib]
  ring

lemma lik_le (h : Ends d zc V) {φ : ℝ × ℝ × (κ → ℝ)} {b ρ : ℝ} (hb : 0 < b) (hρ : 0 < ρ)
    {t : γ → ℝ} (ht : ∀ g, exp (b * t g) ≤ d.area φ g) : d.logLik φ (lognormalLaw ((ρ * b) ^ 2)) ≤
      shape d (1 / b) ρ t + ∑ f, (top zc V φ (d.group (d.at f)) - b * t (d.group (d.at f)) - log b) := by
  rw [split h, ← over_ends hb hρ]
  have hμ := lognormalLaw_isFrailty ((ρ * b) ^ 2)
  have h1 : ∀ n g, psi (lognormalLaw ((ρ * b) ^ 2)) n (d.area φ g) ≤ psi (lognormalLaw ((ρ * b) ^ 2)) n (exp (b * t g)) :=
    fun n g => by
      rcases (ht g).eq_or_lt with h | h
      · rw [h]
      · exact (hμ.psi_lt n (exp_pos _) h).le
  exact add_le_add (Finset.sum_le_sum fun f _ => by linarith [h1 1 (d.group (d.at f))]) (Finset.sum_le_sum fun g _ => h1 0 g)

lemma le_lik (h : Ends d zc V) {φ : ℝ × ℝ × (κ → ℝ)} {b ρ : ℝ} (hb : 0 < b) (hρ : 0 < ρ)
    {t : γ → ℝ} (ht : ∀ g, d.area φ g ≤ exp (b * t g)) (hp : ∀ g, 0 < d.area φ g) :
    shape d (1 / b) ρ t + ∑ f, (top zc V φ (d.group (d.at f)) - b * t (d.group (d.at f)) - log b) ≤
      d.logLik φ (lognormalLaw ((ρ * b) ^ 2)) := by
  rw [split h, ← over_ends hb hρ]
  have hμ := lognormalLaw_isFrailty ((ρ * b) ^ 2)
  have h1 : ∀ n g, psi (lognormalLaw ((ρ * b) ^ 2)) n (exp (b * t g)) ≤ psi (lognormalLaw ((ρ * b) ^ 2)) n (d.area φ g) :=
    fun n g => by
      rcases (ht g).eq_or_lt with h | h
      · rw [h]
      · exact (hμ.psi_lt n (hp g) h).le
  exact add_le_add (Finset.sum_le_sum fun f _ => by linarith [h1 1 (d.group (d.at f))]) (Finset.sum_le_sum fun g _ => h1 0 g)

/-! ## Far out in the variance -/

/-- With a bounded slope the likelihood goes to `-∞` with the variance. -/
lemma flat_falls [Nonempty F] (h : Ends d zc V) {b₁ : ℝ} (hb₁ : 0 ≤ b₁) (M : ℝ) :
    ∃ Θ, ∀ θ, Θ ≤ θ → ∀ φ ∈ d.range, φ.2.1 ≤ b₁ → d.logLik φ (lognormalLaw θ) < M := by
  obtain ⟨l, hl⟩ := long_exists (d := d) (V := V)
  have hm : 0 < (Fintype.card F : ℝ) := by exact_mod_cast Fintype.card_pos
  set c := l * exp (-(b₁ * l)) with hc
  have hc0 : 0 < c := mul_pos hl.1 (exp_pos _)
  obtain ⟨U, hU1, hU2⟩ := FrailtyEnd.lognormal_flattens 1 le_rfl
  obtain ⟨Θ, hΘ⟩ := ((hU1.eventually_lt_atBot ((M + logEnds d V) / Fintype.card F + log c)).and hU2).exists_forall_of_atTop
  refine ⟨Θ, fun θ hθ φ hφ hb => ?_⟩
  obtain ⟨h1, h2⟩ := hΘ θ hθ
  have hμ := lognormalLaw_isFrailty θ
  have hA := area_flat h hφ hb₁ hb hl
  have hI : ∀ g, 0 < (ending d V g : ℝ) := fun g => one_pos.trans_le (ending_pos h g)
  have h3 : ∀ f, top zc V φ (d.group (d.at f)) + psi (lognormalLaw θ) 1 (d.area φ (d.group (d.at f))) ≤
      U θ - log c - log (ending d V (d.group (d.at f))) := fun f => by
    set g := d.group (d.at f)
    have hp : 0 < d.area φ g := area_pos_of_window d hφ _
    have h4 := h2 _ hp
    have h5 := log_le_log (by have := hI g; positivity) (hA g)
    rw [log_mul (hI g).ne' (by positivity), log_mul hc0.ne' (exp_pos _).ne', log_exp] at h5
    unfold chi at h4
    push_cast at h4
    linarith
  have h6 : ∀ g, psi (lognormalLaw θ) 0 (d.area φ g) ≤ 0 := fun g =>
    RecurrentFrailtyUnbounded.psi_zero_le hμ (area_nonneg d hφ g)
  have s1 := Finset.sum_le_sum fun f (_ : f ∈ Finset.univ) => h3 f
  have s2 := Finset.sum_nonpos fun g (_ : g ∈ Finset.univ.filter fun g => d.count g = 0) => h6 g
  rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul] at s1
  have h7 : Fintype.card F * (U θ - log c) < M + logEnds d V := by
    rw [← sub_lt_iff_lt_add, lt_div_iff₀ hm] at h1; linarith
  have e : ∑ f, log (ending d V (d.group (d.at f)) : ℝ) = logEnds d V := rfl
  rw [split h]; linarith

/-- Far out in the variance nothing is above `B` by more than any number above 0. -/
lemma normal_far_below [Nonempty F] (h : Ends d zc V) (hn : ∀ x, ¬ d.Direction x) {B : ℝ}
    (hB : ∀ η ρ, 0 < ρ → regress d zc V η ρ ≤ B) {ε : ℝ} (hε : 0 < ε) :
    ∃ Θ, 0 ≤ Θ ∧ ∀ θ, Θ ≤ θ → ∀ φ ∈ d.range, d.logLik φ (lognormalLaw θ) < B + ε := by
  have hm : 0 < (Fintype.card F : ℝ) := by exact_mod_cast Fintype.card_pos
  set m : ℝ := (Fintype.card F : ℝ)
  obtain ⟨l, hl⟩ := long_exists (d := d) (V := V)
  have hI := ending_pos h
  have hI0 : ∀ g, 0 < (ending d V g : ℝ) := fun g => one_pos.trans_le (hI g)
  set K := ∑ g, log (ending d V g) with hKdef
  have hK : ∀ g, log (ending d V g) ≤ K := fun g =>
    Finset.single_le_sum (f := fun g => log (ending d V g : ℝ)) (fun g _ => log_nonneg (hI g)) (Finset.mem_univ g)
  have hK0 : 0 ≤ K := Finset.sum_nonneg fun g _ => log_nonneg (hI g)
  obtain ⟨ε₁, R, hε₁, hreg⟩ := region h hn hK0 (B + logEnds d V + 3 * ε / 4)
  obtain ⟨q₀, hq₀, hnear⟩ := shape_near (d := d) (zc := zc) (V := V) hK0 hε₁ R (show 0 < ε / 4 by positivity)
  obtain ⟨b₁, hb₁, hδ⟩ : ∃ b₁, 0 < b₁ ∧ ∀ b, b₁ ≤ b → -(m * log (1 - exp (-(b * l)))) < ε / 4 := by
    have h1 : Tendsto (fun b : ℝ => -(m * log (1 - exp (-(b * l))))) atTop (𝓝 (-(m * log (1 - 0)))) := by
      have h2 : Tendsto (fun b : ℝ => exp (-(b * l))) atTop (𝓝 0) :=
        tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.atTop_mul_const hl.1)
      exact (((h2.const_sub 1).log (by norm_num)).const_mul m).neg
    rw [sub_zero, log_one, mul_zero, neg_zero] at h1
    obtain ⟨b₁, hb⟩ := (h1.eventually (gt_mem_nhds (show 0 < ε / 4 by positivity))).exists_forall_of_atTop
    exact ⟨max b₁ 1, by positivity, fun b hb' => hb b ((le_max_left _ _).trans hb')⟩
  set b₂ := max b₁ (max (2 / ε₁) (1 / q₀)) with hb₂
  have hb₂0 : 0 < b₂ := hb₁.trans_le (le_max_left _ _)
  obtain ⟨Θ, hΘ⟩ := flat_falls h hb₂0.le (B + ε)
  refine ⟨max Θ 1, by positivity, fun θ hθ φ hφ => ?_⟩
  have hθ0 : 0 < θ := one_pos.trans_le ((le_max_right _ _).trans hθ)
  rcases le_total φ.2.1 b₂ with hb | hb
  · exact hΘ θ ((le_max_left _ _).trans hθ) φ hφ hb
  by_contra hcon
  push Not at hcon
  obtain ⟨b, hbe⟩ : ∃ b, b = φ.2.1 := ⟨_, rfl⟩
  rw [← hbe] at hb
  have hb0 : 0 < b := hb₂0.trans_le hb
  have hd : 0 < 1 - exp (-(b * l)) := by
    have : exp (-(b * l)) < 1 := exp_lt_one_iff.2 (by have := mul_pos hb0 hl.1; linarith)
    linarith
  set δ := 1 - exp (-(b * l)) with hδd
  set ρ := √θ / b with hρd
  have hρ : 0 < ρ := div_pos (sqrt_pos.2 hθ0) hb0
  have hθe : θ = (ρ * b) ^ 2 := by rw [hρd, div_mul_cancel₀ _ hb0.ne', sq_sqrt hθ0.le]
  set η : ℝ × (κ → ℝ) := ((φ.1 + log δ - log b) / b, b⁻¹ • φ.2.2) with hη
  set t : γ → ℝ := fun g => place zc V g η + log (ending d V g) / b with ht
  have hbt : ∀ g, b * t g = top zc V φ g + log δ - log b + log (ending d V g) := fun g => by
    simp only [ht, place, hη, top, dotProduct_smul, smul_eq_mul, ← hbe]
    field_simp; ring
  have hA := area_rising h hφ (by rw [← hbe]; exact hb0) hl
  have hle : ∀ g, exp (b * t g) ≤ d.area φ g := fun g => by
    refine le_trans (le_of_eq ?_) (hA g)
    rw [hbt, exp_add, exp_sub, exp_add, exp_log hd, exp_log hb0, exp_log (hI0 g), ← hbe]; ring
  have h1 := lik_le h hb0 hρ hle
  rw [← hθe] at h1
  have h2 : ∑ f, (top zc V φ (d.group (d.at f)) - b * t (d.group (d.at f)) - log b) = -(m * log δ) - logEnds d V := by
    simp only [hbt]
    have : ∀ f, top zc V φ (d.group (d.at f)) - (top zc V φ (d.group (d.at f)) + log δ - log b +
        log (ending d V (d.group (d.at f)) : ℝ)) - log b = -log δ - log (ending d V (d.group (d.at f)) : ℝ) := fun f => by ring
    simp only [this]
    rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, logEnds]; ring
  rw [h2] at h1
  have h3 := hδ b ((le_max_left _ _).trans hb)
  have hq : 0 ≤ 1 / b := by positivity
  have hpl : ∀ g, |t g - place zc V g η| ≤ K * (1 / b) := fun g => by
    simp only [ht, add_sub_cancel_left]
    rw [abs_of_nonneg (div_nonneg (log_nonneg (hI g)) hb0.le), mul_one_div]
    gcongr; exact hK g
  obtain ⟨h4, h5⟩ := hreg (1 / b) ρ hq hρ η t hpl (by linarith)
  have h6 : 1 / b < ε₁ := by
    have : 2 / ε₁ ≤ b := ((le_max_left _ _).trans (le_max_right _ _)).trans hb
    rw [div_le_iff₀ hε₁] at this
    rw [div_lt_iff₀ hb0]; linarith
  have h7 : 1 / b ≤ q₀ := by
    have : 1 / q₀ ≤ b := ((le_max_right _ _).trans (le_max_right _ _)).trans hb
    rw [div_le_iff₀ hq₀] at this
    rw [div_le_iff₀ hb0]; linarith
  have h8 : ε₁ ≤ ρ := (le_max_iff.1 h4).resolve_left (not_le.2 h6)
  have h9 := (abs_le.1 (hnear (1 / b) ρ hq h7 h8 η t h5 hpl)).2
  have h10 := hB η ρ hρ
  rw [regress_eq] at h10
  linarith

/-! ## The limit is approached -/

/-- Each value of the regression is a limit of the likelihood. -/
lemma normal_near (h : Ends d zc V) (η : ℝ × (κ → ℝ)) {ρ : ℝ} (hρ : 0 < ρ) {ε : ℝ} (hε : 0 < ε) :
    ∃ φ ∈ d.range, ∃ θ, 0 ≤ θ ∧ regress d zc V η ρ - ε < d.logLik φ (lognormalLaw θ) := by
  classical
  have hI := ending_pos h
  set N := fun g (b : ℝ) => ∑ i with d.group i = g, exp (-(b * (V g - d.hi i))) with hN
  have hNcard : ∀ g b, 0 ≤ b → N g b ≤ Fintype.card ι := fun g b hb => by
    calc N g b ≤ ∑ i with d.group i = g, (1 : ℝ) := Finset.sum_le_sum fun i hi => by
          have h1 : d.group i = g := by simpa using hi
          have h2 := h.hi_le i
          rw [h1] at h2
          exact exp_le_one_iff.2 (by have := mul_nonneg hb (sub_nonneg.2 h2); linarith)
      _ ≤ _ := by
          rw [Finset.sum_const, nsmul_eq_mul, mul_one]
          exact_mod_cast Finset.card_le_univ _
  have hN1 : ∀ g b, 1 ≤ N g b := fun g b => by
    obtain ⟨i, h1, h2⟩ := h.last g
    have := Finset.single_le_sum (f := fun i => exp (-(b * (V g - d.hi i)))) (fun i _ => (exp_pos _).le)
      (show i ∈ Finset.univ.filter fun i => d.group i = g by simp [h1])
    simp only [h2, sub_self, mul_zero, neg_zero, exp_zero] at this
    exact this
  have hNlim : ∀ g, Tendsto (N g) atTop (𝓝 (ending d V g)) := fun g => by
    have h1 : (ending d V g : ℝ) = ∑ i with d.group i = g, if d.hi i = V g then (1 : ℝ) else 0 := by
      rw [Finset.sum_ite, Finset.sum_const_zero, add_zero, Finset.filter_filter]
      simp [ending]
    rw [h1]
    refine tendsto_finsetSum _ fun i hi => ?_
    have h2 : d.group i = g := by simpa using hi
    have h3 := h.hi_le i
    rw [h2] at h3
    split_ifs with h4
    · rw [h4]; simp
    · have h5 : 0 < V g - d.hi i := by have := lt_of_le_of_ne h3 h4; linarith
      exact tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.atTop_mul_const h5)
  have hlog : Tendsto (fun b => ∑ f, log (N (d.group (d.at f)) b)) atTop (𝓝 (logEnds d V)) :=
    tendsto_finsetSum _ fun f _ => (hNlim _).log (one_pos.trans_le (hI _)).ne'
  set K := |log (Fintype.card ι : ℝ)| with hK
  obtain ⟨q₀, hq₀, hnear⟩ := shape_near (d := d) (zc := zc) (V := V) (abs_nonneg (log (Fintype.card ι : ℝ))) hρ ‖η‖
    (show 0 < ε / 2 by positivity)
  obtain ⟨b, ⟨hb1, hb2⟩, hb3⟩ := (((eventually_ge_atTop (1 : ℝ)).and (eventually_ge_atTop (1 / q₀))).and
    (hlog.eventually (gt_mem_nhds (show logEnds d V < logEnds d V + ε / 2 by linarith)))).exists
  have hb0 : 0 < b := by linarith
  set φ : ℝ × ℝ × (κ → ℝ) := (b * η.1 + log b, b, b • η.2) with hφd
  have hφ : φ ∈ d.range := fun i _ => by rw [h.slope]; exact hb0
  have htop : ∀ g, top zc V φ g = b * place zc V g η + log b := fun g => by
    simp only [top, place, hφd, dotProduct_smul, smul_eq_mul]; ring
  set t : γ → ℝ := fun g => place zc V g η + log (N g b) / b with ht
  have hbt : ∀ g, b * t g = b * place zc V g η + log (N g b) := fun g => by
    simp only [ht]; field_simp
  have harea : ∀ g, d.area φ g ≤ exp (b * t g) := fun g => by
    have e1 : exp (b * t g) = exp (top zc V φ g) / b * N g b := by
      rw [hbt, htop, exp_add, exp_add, exp_log hb0, exp_log (one_pos.trans_le (hN1 g b))]; field_simp
    rw [e1, hN]
    unfold Watch.area
    simp only [Finset.mul_sum]
    refine Finset.sum_le_sum fun i hi => ?_
    have h1 : d.group i = g := by simpa using hi
    have h2 : d.piece φ i ≤ exp (d.lin φ i (d.hi i)) / b := by
      have hsub : d.stretch i ⊆ Iic (d.hi i) := by
        rcases hl : d.lo i with _ | p
        · rw [stretch_none d hl]
        · rw [stretch_some d hl]; exact Ioc_subset_Iic_self
      have he : (fun v => exp (d.lin φ i v)) = fun v => exp (d.level i φ) * exp (b * v) := by
        ext v; rw [Watch.lin, h.slope, exp_add]
      have h3 : exp (d.lin φ i (d.hi i)) = exp (d.level i φ) * exp (b * d.hi i) := congrFun he _
      unfold Watch.piece
      rw [he, h3]
      refine (setIntegral_mono_set ((integrableOn_exp_mul_Iic hb0 _).const_mul _)
        (ae_of_all _ fun v => by positivity) (ae_of_all _ hsub)).trans ?_
      rw [integral_const_mul, integral_exp_mul_Iic hb0, ← mul_div_assoc]
    refine h2.trans (le_of_eq ?_)
    rw [lin_end h, h1, div_mul_eq_mul_div, ← exp_add]
    congr 2
    show top zc V φ g + b * (d.hi i - V g) = _
    ring
  have hp : ∀ g, 0 < d.area φ g := fun g => by
    obtain ⟨i, rfl, -⟩ := h.last g; exact area_pos_of_window d hφ i
  refine ⟨φ, hφ, (ρ * b) ^ 2, by positivity, ?_⟩
  have h1 := le_lik h hb0 hρ harea hp
  have h2 : ∑ f, (top zc V φ (d.group (d.at f)) - b * t (d.group (d.at f)) - log b) =
      -∑ f, log (N (d.group (d.at f)) b) := by
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun f _ => ?_
    rw [htop, hbt]; ring
  rw [h2] at h1
  have h3 := hnear (1 / b) ρ (by positivity) (by
    rw [div_le_iff₀ hq₀] at hb2; rw [div_le_iff₀ hb0]; linarith) le_rfl η t le_rfl fun g => by
      simp only [ht, add_sub_cancel_left]
      have h4 := log_nonneg (hN1 g b)
      have h5 := log_le_log (one_pos.trans_le (hN1 g b)) (hNcard g b hb0.le)
      rw [abs_of_nonneg (div_nonneg h4 hb0.le), mul_one_div]
      gcongr; exact h5.trans (le_abs_self _)
  have h6 := (abs_le.1 h3).1
  rw [regress_eq]; linarith

/-! ## Theorem 21 -/

/-- The regression has a supremum. -/
lemma regress_bounded [Nonempty F] (h : Ends d zc V) (hn : ∀ x, ¬ d.Direction x) :
    ∃ B, ∀ η ρ, 0 < ρ → regress d zc V η ρ ≤ B := by
  obtain ⟨ε₁, R, hε₁, hreg⟩ := region h hn (le_refl (0 : ℝ)) 0
  obtain ⟨C, hC⟩ := shape_le (d := d) (zc := zc) (V := V) (le_refl (0 : ℝ))
  refine ⟨max 0 (C - Fintype.card F * log ε₁) - logEnds d V, fun η ρ hρ => ?_⟩
  rw [regress_eq]
  gcongr
  by_cases h0 : 0 ≤ shape d 0 ρ (fun g => place zc V g η)
  · have h1 := (hreg 0 ρ le_rfl hρ η _ (fun g => by simp) h0).1
    have h2 := hC 0 ρ le_rfl hρ η (fun g => place zc V g η) (fun g => by simp)
    have h3 := mul_le_mul_of_nonneg_left (log_le_log hε₁ h1) (Nat.cast_nonneg (Fintype.card F) : (0 : ℝ) ≤ _)
    have h4 : 0 ≤ miss d (fun g => place zc V g η) / (2 * max 0 ρ) :=
      div_nonneg (miss_nonneg _) (by have := le_max_left 0 ρ; positivity)
    exact le_trans (by linarith) (le_max_right _ _)
  · push Not at h0; exact h0.le.trans (le_max_left _ _)

/-- **Theorem 21** of recurrent_frailty.rst (log-normal, exact). Let there be no direction, let every event be
at the last `v` of its cluster, one at most to a cluster, and for a power law let something be watched from age
0. Then the regression `regress` of the ends has a supremum `B`, and there is a best answer if and only if the
likelihood is at least `B` at some point. -/
theorem recurrent_ends_lognormal_iff [Nonempty F] (h : Ends d zc V) (hn : ∀ x, ¬ d.Direction x) (hf : Fresh d)
    (hr : d.range.Nonempty) : ∃ B, IsLUB {r | ∃ η ρ, 0 < ρ ∧ r = regress d zc V η ρ} B ∧
      ((∃ φ θ, Best d lognormalLaw φ θ) ↔ ∃ φ ∈ d.range, ∃ θ, 0 ≤ θ ∧ B ≤ d.logLik φ (lognormalLaw θ)) := by
  obtain ⟨B₀, hB₀⟩ := regress_bounded h hn
  obtain ⟨B, hB⟩ := Real.exists_isLUB (s := {r | ∃ η ρ, 0 < ρ ∧ r = regress d zc V η ρ})
    ⟨_, 0, 1, one_pos, rfl⟩ ⟨B₀, by rintro _ ⟨η, ρ, hρ, rfl⟩; exact hB₀ η ρ hρ⟩
  have hB1 : ∀ η ρ, 0 < ρ → regress d zc V η ρ ≤ B := fun η ρ hρ => hB.1 ⟨η, ρ, hρ, rfl⟩
  refine ⟨B, hB, ?_, ?_⟩
  · rintro ⟨φ, θ, hφ, hθ, hb⟩
    refine ⟨φ, hφ, θ, hθ, hB.2 ?_⟩
    rintro _ ⟨η, ρ, hρ, rfl⟩
    refine le_of_forall_pos_lt_add fun ε hε => ?_
    obtain ⟨φ', hφ', θ', hθ', h1⟩ := normal_near h η hρ hε
    linarith [hb φ' hφ' θ' hθ']
  · rintro ⟨φ₀, hφ₀, θ₀, hθ₀, h0⟩
    by_cases hall : ∀ φ ∈ d.range, ∀ θ, 0 ≤ θ → d.logLik φ (lognormalLaw θ) ≤ B
    · exact ⟨φ₀, θ₀, hφ₀, hθ₀, fun φ hφ θ hθ => (hall φ hφ θ hθ).trans h0⟩
    · push Not at hall
      obtain ⟨φ₁, hφ₁, θ₁, hθ₁, h1⟩ := hall
      obtain ⟨Θ, hΘ, h2⟩ := normal_far_below h hn hB1 (sub_pos.2 h1)
      obtain ⟨C, c, hc, hT⟩ := FrailtyLognormal.lognormal_tails (max Θ θ₁) (Fintype.card F)
      obtain ⟨φ, hφ, θ, hθ, hb⟩ := recurrent_best_bounded d hn hf isClosed_univ (by simpa using hr)
        (isCompact_Icc (a := (0 : ℝ)) (b := max Θ θ₁)) ⟨0, le_rfl, by positivity⟩
        (fun θ _ => lognormalLaw_isFrailty θ) hc hT fun D H hH =>
          (FrailtyLognormal.lognormal_continuousOn D hH).mono fun _ h => h.1
      refine ⟨φ, θ, hφ.2, hθ.1, fun φ' hφ' θ' hθ' => ?_⟩
      rcases le_total θ' (max Θ θ₁) with h3 | h3
      · exact hb φ' ⟨trivial, hφ'⟩ θ' ⟨hθ', h3⟩
      · have h4 := h2 θ' ((le_max_left _ _).trans h3) φ' hφ'
        have h5 := hb φ₁ ⟨trivial, hφ₁⟩ θ₁ ⟨hθ₁, le_max_right _ _⟩
        linarith

end Surpyval.RecurrentFrailtyNormalLimit

#print axioms Surpyval.RecurrentFrailtyNormalLimit.recurrent_ends_lognormal_iff
