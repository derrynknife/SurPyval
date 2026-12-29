import SurpyvalProofs.RecurrentFrailtyEnds

/-!
# Recurrent events with a gamma frailty: the limit that the likelihood rises to

Theorem 20 of `recurrent_frailty.rst`: where every event is at the end of its cluster's watch, one at most
to a cluster, there is a best answer exactly if some point reaches the limit `B`.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions hiding Data
open Surpyval.RecurrentFrailtyData Surpyval.RecurrentFrailtyConcave Surpyval.RecurrentFrailtyBounded
open Surpyval.RecurrentFrailtyBest Surpyval.RecurrentFrailtyEnds

set_option linter.unusedSectionVars false

namespace Surpyval.RecurrentFrailtyLimit

variable {κ ι γ F : Type*} [Fintype κ] [Fintype ι] [Fintype γ] [Fintype F] [DecidableEq γ]
  {d : Watch (ℝ × ℝ × (κ → ℝ)) ι γ F} {zc : γ → κ → ℝ} {V : γ → ℝ}

/-! ## The integrated intensity from below -/

/-- Every window that ends at the last `v` of its cluster is at least `l` long. -/
def Long (d : Watch (ℝ × ℝ × (κ → ℝ)) ι γ F) (V : γ → ℝ) (l : ℝ) : Prop :=
  0 < l ∧ ∀ i, d.hi i = V (d.group i) → Ioc (V (d.group i) - l) (V (d.group i)) ⊆ d.stretch i

lemma long_exists : ∃ l, Long d V l := by
  choose p hp hs using stretch_part d
  rcases isEmpty_or_nonempty ι with h | h
  · exact ⟨1, one_pos, fun i => h.elim i⟩
  obtain ⟨i₀, -, hmin⟩ := Finset.exists_min_image Finset.univ (fun i => d.hi i - p i) Finset.univ_nonempty
  refine ⟨d.hi i₀ - p i₀, by linarith [hp i₀], fun i hi v hv => hs i ?_⟩
  have := hmin i (Finset.mem_univ i)
  rw [← hi] at hv
  exact ⟨by linarith [hv.1], hv.2⟩

/-- If each of the windows that end at the last `v` has at least `k`, the cluster has `I g` times `k`. -/
lemma ending_area {φ : ℝ × ℝ × (κ → ℝ)} (hφ : φ ∈ d.range) {g : γ} {k : ℝ}
    (hk : ∀ i, d.group i = g → d.hi i = V g → k ≤ d.piece φ i) : ending d V g * k ≤ d.area φ g := by
  classical
  have h1 : ending d V g * k = ∑ i with d.group i = g ∧ d.hi i = V g, k := by
    simp [ending]
  rw [h1]
  calc _ ≤ ∑ i with d.group i = g ∧ d.hi i = V g, d.piece φ i := Finset.sum_le_sum fun i hi => by
        have := (Finset.mem_filter.1 hi).2; exact hk i this.1 this.2
    _ ≤ _ := Finset.sum_le_sum_of_subset_of_nonneg (fun i hi => by
        have := (Finset.mem_filter.1 hi).2; simp [this.1]) fun i _ _ => (piece_pos d hφ i).le

/-- With a slope above 0. -/
lemma area_rising (h : Ends d zc V) {φ : ℝ × ℝ × (κ → ℝ)} (hφ : φ ∈ d.range) (hb : 0 < φ.2.1) {l : ℝ}
    (hl : Long d V l) (g : γ) :
    ending d V g * ((1 - exp (-(φ.2.1 * l))) / φ.2.1 * exp (top zc V φ g)) ≤ d.area φ g := by
  refine ending_area hφ fun i hg hi => ?_
  subst hg
  set b := φ.2.1 with hbd
  have hs := hl.2 i hi
  have e : (fun v => exp (d.lin φ i v)) = fun v => exp (top zc V φ (d.group i) - b * V (d.group i)) * exp (b * v) := by
    ext v; rw [lin_end h, ← exp_add, ← hbd]; ring_nf
  have h1 : ∫ v in Ioc (V (d.group i) - l) (V (d.group i)), exp (d.lin φ i v) ≤ d.piece φ i :=
    setIntegral_mono_set (piece_integrable d hφ i) (ae_of_all _ fun v => (exp_pos _).le) (ae_of_all _ hs)
  refine le_trans (le_of_eq ?_) h1
  have h2 : ∫ v in Ioc (V (d.group i) - l) (V (d.group i)), exp (b * v) =
      exp (b * V (d.group i)) / b - exp (b * (V (d.group i) - l)) / b := by
    have hdiff : Ioc (V (d.group i) - l) (V (d.group i)) = Iic (V (d.group i)) \ Iic (V (d.group i) - l) := by
      ext v; simp [and_comm]
    rw [hdiff, setIntegral_sdiff measurableSet_Iic (integrableOn_exp_mul_Iic hb _)
      (Iic_subset_Iic.2 (by linarith [hl.1])), integral_exp_mul_Iic hb, integral_exp_mul_Iic hb]
  rw [e, integral_const_mul, h2, exp_sub]
  have h3 : exp (b * (V (d.group i) - l)) = exp (b * V (d.group i)) * exp (-(b * l)) := by
    rw [← exp_add]; ring_nf
  rw [h3]; field_simp

/-- With a slope of at most `b₁`. -/
lemma area_flat (h : Ends d zc V) {φ : ℝ × ℝ × (κ → ℝ)} (hφ : φ ∈ d.range) {b₁ : ℝ} (hb₁ : 0 ≤ b₁)
    (hb : φ.2.1 ≤ b₁) {l : ℝ} (hl : Long d V l) (g : γ) :
    ending d V g * (l * exp (-(b₁ * l)) * exp (top zc V φ g)) ≤ d.area φ g := by
  refine ending_area hφ fun i hg hi => ?_
  subst hg
  have hs := hl.2 i hi
  calc l * exp (-(b₁ * l)) * exp (top zc V φ (d.group i)) =
        ∫ _v in Ioc (V (d.group i) - l) (V (d.group i)), exp (top zc V φ (d.group i) - b₁ * l) := by
        rw [show top zc V φ (d.group i) - b₁ * l = -(b₁ * l) + top zc V φ (d.group i) by ring, exp_add]
        simp [hl.1.le]; ring
    _ ≤ ∫ v in Ioc (V (d.group i) - l) (V (d.group i)), exp (d.lin φ i v) := by
        refine setIntegral_mono_on (by simp) ((piece_integrable d hφ i).mono_set hs) measurableSet_Ioc
          fun v hv => exp_le_exp.2 ?_
        rw [lin_end h]
        have h1 : v - V (d.group i) ≤ 0 := by linarith [hv.2]
        have h2 : -l ≤ v - V (d.group i) := by linarith [hv.1]
        nlinarith [mul_le_mul_of_nonpos_right hb h1, mul_le_mul_of_nonneg_left h2 hb₁]
    _ ≤ _ := setIntegral_mono_set (piece_integrable d hφ i) (ae_of_all _ fun v => (exp_pos _).le) (ae_of_all _ hs)

/-! ## The likelihood from above -/

/-- The first bound of Theorem 2, for these data. -/
lemma simple_ceiling (h : Ends d zc V) {φ : ℝ × ℝ × (κ → ℝ)} (hφ : φ ∈ d.range) {c θ : ℝ} (hc : 0 < c)
    (hθ : 0 < θ) (hA : ∀ g, ending d V g * (c * exp (top zc V φ g)) ≤ d.area φ g) :
    d.logLik φ (gammaLaw θ) ≤ -(Fintype.card F * log (θ * c)) - logEnds d V := by
  rw [gamma_split h hφ hθ]
  have h1 : 0 ≤ 1 / θ * ∑ g, log (1 + θ * d.area φ g) := mul_nonneg (by positivity)
    (Finset.sum_nonneg fun g _ => log_nonneg (by
      have := mul_nonneg hθ.le (area_nonneg d hφ g); linarith))
  have h2 : ∑ f, (top zc V φ (d.group (d.at f)) - log (1 + θ * d.area φ (d.group (d.at f)))) ≤
      ∑ f, (-log (θ * c) - log (ending d V (d.group (d.at f)))) := Finset.sum_le_sum fun f _ => by
    set g := d.group (d.at f)
    have hI : 0 < (ending d V g : ℝ) := one_pos.trans_le (ending_pos h g)
    have h3 : log (θ * c * ending d V g * exp (top zc V φ g)) ≤ log (1 + θ * d.area φ g) := by
      refine log_le_log (by positivity) ?_
      have := mul_le_mul_of_nonneg_left (hA g) hθ.le
      linarith
    rw [log_mul (by positivity) (exp_pos _).ne', log_mul (by positivity) hI.ne', log_exp] at h3
    linarith
  have h3 : ∑ f, (-log (θ * c) - log (ending d V (d.group (d.at f)) : ℝ)) =
      -(Fintype.card F * log (θ * c)) - logEnds d V := by
    rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, logEnds]; ring
  linarith

lemma peak_of_line {m T t : ℝ} (hm : 0 < m) (hT : 0 < T) (ht : 0 < t) :
    -(m * log t) - T / t ≤ -(m * log (T / m)) - m := by
  have h1 := log_le_sub_one_of_pos (show 0 < T / m / t by positivity)
  rw [log_div (by positivity) ht.ne'] at h1
  have h2 := mul_le_mul_of_nonneg_left h1 hm.le
  have h3 : m * (T / m / t - 1) = T / t - m := by field_simp
  linarith

/-- **Theorem 20, the last statement**, of recurrent_frailty.rst. If every window is from age 0 on a power
law and each cluster has one window at its end, the likelihood is below `B` wherever `θ ≥ 2 G`. -/
theorem recurrent_below_limit [Nonempty F] (h : Ends d zc V) (hn : ∀ x, ¬ d.Direction x)
    (hlo : ∀ i, d.lo i = none) (hI : ∀ g, ending d V g = 1) {φ : ℝ × ℝ × (κ → ℝ)} (hφ : φ ∈ d.range)
    {θ : ℝ} (hθ : 2 * (Fintype.card γ : ℝ) ≤ θ) : d.logLik φ (gammaLaw θ) < limit d zc V := by
  obtain ⟨f₀⟩ := ‹Nonempty F›
  have : Nonempty F := ⟨f₀⟩
  have hT := recurrent_least_pos h hn
  have hm : 0 < (Fintype.card F : ℝ) := by exact_mod_cast Fintype.card_pos
  have hmG := card_le h
  have hθ0 : 0 < θ := by linarith
  have hb : 0 < φ.2.1 := by
    have := (piece_none d hφ (hlo (d.at f₀))).1; rwa [h.slope] at this
  have hA : ∀ g, ending d V g * (1 / φ.2.1 * exp (top zc V φ g)) ≤ d.area φ g := fun g =>
    ending_area hφ fun i hg hi => by
      subst hg
      rw [(piece_none d hφ (hlo i)).2, h.slope, lin_end h, hi, sub_self, mul_zero, add_zero]
      exact le_of_eq (by ring)
  have h1 := recurrent_ends_ceiling h hφ hb (one_div_pos.2 hb) hA (K := 0) (fun g => by simp [hI]) hθ
  have h2 := peak_of_line hm hT (show 0 < θ / φ.2.1 by positivity)
  have h3 := ent_pos (p := Fintype.card F / θ) (by positivity) ((div_lt_one hθ0).2 (by linarith))
  have h4 : least d zc V / (θ / φ.2.1) = φ.2.1 * least d zc V / θ := by field_simp
  rw [h4] at h2
  rw [mul_one_div, mul_zero, sub_zero] at h1
  unfold limit
  linarith

/-- Far out in the variance nothing is above `B` by more than any number above 0. -/
lemma far_below [Nonempty F] (h : Ends d zc V) (hn : ∀ x, ¬ d.Direction x) {ε : ℝ} (hε : 0 < ε) :
    ∃ Θ, 0 ≤ Θ ∧ ∀ θ, Θ ≤ θ → ∀ φ ∈ d.range, d.logLik φ (gammaLaw θ) < limit d zc V + ε := by
  have hT := recurrent_least_pos h hn
  have hm : 0 < (Fintype.card F : ℝ) := by exact_mod_cast Fintype.card_pos
  have hmG := card_le h
  set G : ℝ := (Fintype.card γ : ℝ)
  set m : ℝ := (Fintype.card F : ℝ)
  obtain ⟨l, hl⟩ := long_exists (d := d) (V := V)
  set K := ∑ g, log (ending d V g) with hKdef
  have hK : ∀ g, log (ending d V g) ≤ K := fun g =>
    Finset.single_le_sum (f := fun g => log (ending d V g : ℝ)) (fun g _ => log_nonneg (ending_pos h g)) (Finset.mem_univ g)
  -- a slope from which on the short windows hardly matter
  obtain ⟨b₁, hb₁, hδ⟩ : ∃ b₁, 0 < b₁ ∧ ∀ b, b₁ ≤ b → -(m * log (1 - exp (-(b * l)))) < ε / 4 := by
    have h1 : Tendsto (fun b : ℝ => -(m * log (1 - exp (-(b * l))))) atTop (𝓝 (-(m * log (1 - 0)))) := by
      have h2 : Tendsto (fun b : ℝ => exp (-(b * l))) atTop (𝓝 0) :=
        tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.atTop_mul_const hl.1)
      exact (((h2.const_sub 1).log (by norm_num)).const_mul m).neg
    rw [sub_zero, log_one, mul_zero, neg_zero] at h1
    obtain ⟨b₁, hb⟩ := (h1.eventually (gt_mem_nhds (show 0 < ε / 4 by positivity))).exists_forall_of_atTop
    exact ⟨max b₁ 1, by positivity, fun b hb' => hb b ((le_max_left _ _).trans hb')⟩
  set c₁ := l * exp (-(b₁ * l)) with hc₁
  have hc₁0 : 0 < c₁ := mul_pos hl.1 (exp_pos _)
  have ev1 : ∀ᶠ θ in atTop, -(m * log (θ * c₁)) - logEnds d V < limit d zc V := by
    have h1 : Tendsto (fun θ : ℝ => log (θ * c₁)) atTop atTop :=
      tendsto_log_atTop.comp (tendsto_id.atTop_mul_const hc₁0)
    filter_upwards [h1.eventually_gt_atTop (-(limit d zc V + logEnds d V) / m)] with θ hθ
    rw [div_lt_iff₀ hm] at hθ; linarith
  have ev2 : ∀ᶠ θ in atTop, G * K / θ < ε / 4 :=
    (tendsto_id.const_div_atTop (G * K)).eventually (gt_mem_nhds (by positivity))
  obtain ⟨Θ, hΘ⟩ := ((ev1.and ev2).and (eventually_ge_atTop (2 * G))).exists_forall_of_atTop
  refine ⟨max Θ 1, by positivity, fun θ hθ φ hφ => ?_⟩
  obtain ⟨⟨h1, h2⟩, h3⟩ := hΘ θ ((le_max_left _ _).trans hθ)
  have hθ0 : 0 < θ := one_pos.trans_le ((le_max_right _ _).trans hθ)
  rcases le_total φ.2.1 b₁ with hb | hb
  · have := simple_ceiling h hφ hc₁0 hθ0 (area_flat h hφ hb₁.le hb hl)
    linarith
  · have hb0 : 0 < φ.2.1 := hb₁.trans_le hb
    have hd : 0 < 1 - exp (-(φ.2.1 * l)) := by
      have : exp (-(φ.2.1 * l)) < 1 := exp_lt_one_iff.2 (by have := mul_pos hb0 hl.1; linarith)
      linarith
    have h4 := recurrent_ends_ceiling h hφ hb0 (div_pos hd hb0) (area_rising h hφ hb0 hl) hK h3
    have h5 := peak_of_line hm hT (show 0 < θ / φ.2.1 by positivity)
    have h6 : least d zc V / (θ / φ.2.1) = φ.2.1 * least d zc V / θ := by field_simp
    have h7 : θ * ((1 - exp (-(φ.2.1 * l))) / φ.2.1) = θ / φ.2.1 * (1 - exp (-(φ.2.1 * l))) := by ring
    have h8 := hδ _ hb
    have h9 := ent_pos (p := m / θ) (by positivity) ((div_lt_one hθ0).2 (by linarith))
    rw [h7, log_mul (by positivity) hd.ne', sub_div] at h4
    rw [h6] at h5
    unfold limit
    linarith

/-! ## The limit is approached -/

lemma near_limit [Nonempty F] (h : Ends d zc V) (hn : ∀ x, ¬ d.Direction x) {ε : ℝ} (hε : 0 < ε) :
    ∃ φ ∈ d.range, ∃ θ, 0 ≤ θ ∧ limit d zc V - ε < d.logLik φ (gammaLaw θ) := by
  have hT := recurrent_least_pos h hn
  have hm : 0 < (Fintype.card F : ℝ) := by exact_mod_cast Fintype.card_pos
  set G : ℝ := (Fintype.card γ : ℝ) with hG
  set m : ℝ := (Fintype.card F : ℝ) with hmd
  set T := least d zc V with hTd
  have hG0 : 0 ≤ G := Nat.cast_nonneg _
  -- a point near the least total, above 0 at the events
  set δ := ε * T / (2 * m * (1 + G)) with hδ
  have hδ0 : 0 < δ := by positivity
  obtain ⟨η₀, hη₀, hnear⟩ := near_least (d := d) (zc := zc) (V := V) hδ0
  set η : ℝ × (κ → ℝ) := (η₀.1 + δ, η₀.2) with hη
  set s := fun g => place zc V g η with hs
  have hsf : ∀ f, 0 < s (d.group (d.at f)) := fun f => by
    have := hη₀ f
    simp only [hs, hη, place_raise]; linarith
  have htot : total zc V η ≤ T + δ + G * δ := (total_raise η₀ hδ0.le).trans (by linarith)
  -- the sum over the windows of a cluster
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
  have hN0 : ∀ g b, 0 ≤ N g b := fun g b => Finset.sum_nonneg fun i _ => (exp_pos _).le
  have hNlim : ∀ g, Tendsto (N g) atTop (𝓝 (ending d V g)) := fun g => by
    classical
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
  -- the lower bound and its limit
  set M := log (1 + T / m * Fintype.card ι) with hM
  set low := fun b : ℝ => -∑ f, log (exp (-(b * s (d.group (d.at f)))) + T / m * N (d.group (d.at f)) b) -
    ∑ g, (m / (b * T) * M + m / T * max (s g) 0) with hlow
  have hlowlim : Tendsto low atTop (𝓝 (-∑ f, log (0 + T / m * ending d V (d.group (d.at f))) -
      ∑ g, (0 + m / T * max (s g) 0))) := by
    have hI : ∀ g, 0 < (ending d V g : ℝ) := fun g => one_pos.trans_le (ending_pos h g)
    refine (tendsto_finsetSum _ fun f _ => ?_).neg.sub (tendsto_finsetSum _ fun g _ => ?_)
    · refine Tendsto.log ?_ (by have := hI (d.group (d.at f)); positivity)
      exact (tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.atTop_mul_const (hsf f))).add
        ((hNlim _).const_mul _)
    · refine Tendsto.add ?_ tendsto_const_nhds
      have h1 : Tendsto (fun b : ℝ => m / (b * T)) atTop (𝓝 0) :=
        (tendsto_id.atTop_mul_const hT).const_div_atTop m
      simpa using h1.mul_const M
  have hval : limit d zc V - ε < -∑ f, log (0 + T / m * ending d V (d.group (d.at f))) -
      ∑ g, (0 + m / T * max (s g) 0) := by
    have hI : ∀ g, 0 < (ending d V g : ℝ) := fun g => one_pos.trans_le (ending_pos h g)
    have h1 : ∑ f, log (0 + T / m * ending d V (d.group (d.at f))) = m * log (T / m) + logEnds d V := by
      have : ∀ f, log (0 + T / m * (ending d V (d.group (d.at f)) : ℝ)) =
          log (T / m) + log (ending d V (d.group (d.at f))) := fun f => by
        rw [zero_add, log_mul (by positivity) (hI _).ne']
      simp only [this]
      rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, logEnds]
    have h2 : ∑ g, (0 + m / T * max (s g) 0) = m / T * total zc V η := by
      simp only [zero_add, ← Finset.mul_sum]; rfl
    have h3 : m / T * total zc V η ≤ m / T * (T + δ + G * δ) :=
      mul_le_mul_of_nonneg_left htot (by positivity)
    have h4 : m / T * (T + δ + G * δ) = m + ε / 2 := by rw [hδ]; field_simp; ring
    rw [h1, h2]; unfold limit
    linarith
  obtain ⟨b, hb1, hb⟩ := ((eventually_ge_atTop (1 : ℝ)).and (hlowlim.eventually (lt_mem_nhds hval))).exists
  have hb0 : 0 < b := by linarith
  set φ : ℝ × ℝ × (κ → ℝ) := (b * η.1, b, b • η.2) with hφd
  have hφ : φ ∈ d.range := fun i _ => by rw [h.slope]; exact hb0
  have htop : ∀ g, top zc V φ g = b * s g := fun g => by
    simp only [top, hs, place, hφd, dotProduct_smul, smul_eq_mul]; ring
  have harea : ∀ g, d.area φ g ≤ exp (b * s g) / b * N g b := fun g => by
    unfold Watch.area
    rw [hN]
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
    rw [lin_end h, htop, h1, div_mul_eq_mul_div, ← exp_add]
    congr 2
    show b * s g + b * (d.hi i - V g) = _
    ring
  set θ := b * T / m with hθ
  have hθ0 : 0 < θ := by positivity
  have hθA : ∀ g, θ * d.area φ g ≤ T / m * N g b * exp (b * s g) := fun g => by
    calc _ ≤ θ * (exp (b * s g) / b * N g b) := mul_le_mul_of_nonneg_left (harea g) hθ0.le
      _ = _ := by rw [hθ]; field_simp
  have hA0 : ∀ g, 0 ≤ θ * d.area φ g := fun g => mul_nonneg hθ0.le (area_nonneg d hφ g)
  refine ⟨φ, hφ, θ, hθ0.le, hb.trans_le ?_⟩
  rw [gamma_split h hφ hθ0]
  have t1 : -∑ f, log (exp (-(b * s (d.group (d.at f)))) + T / m * N (d.group (d.at f)) b) ≤
      ∑ f, (top zc V φ (d.group (d.at f)) - log (1 + θ * d.area φ (d.group (d.at f)))) := by
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_le_sum fun f _ => ?_
    set g := d.group (d.at f)
    have h0 := mul_nonneg (show 0 ≤ T / m by positivity) (hN0 g b)
    have h1 : log (1 + θ * d.area φ g) ≤ log (exp (b * s g) * (exp (-(b * s g)) + T / m * N g b)) := by
      refine log_le_log (by linarith [hA0 g]) ?_
      rw [mul_add, ← exp_add, add_neg_cancel, exp_zero]; linarith [hθA g]
    rw [log_mul (exp_pos _).ne' (by have := exp_pos (-(b * s g)); positivity), log_exp] at h1
    rw [htop]; linarith
  have t2 : 1 / θ * ∑ g, log (1 + θ * d.area φ g) ≤ ∑ g, (m / (b * T) * M + m / T * max (s g) 0) := by
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun g _ => ?_
    have hx : 0 ≤ b * max (s g) 0 := mul_nonneg hb0.le (le_max_right _ _)
    have h1 : log (1 + θ * d.area φ g) ≤ M + b * max (s g) 0 := by
      rw [← log_exp (b * max (s g) 0), hM, ← log_mul (by positivity) (exp_pos _).ne']
      refine log_le_log (by linarith [hA0 g]) ?_
      have h2 : T / m * N g b * exp (b * s g) ≤ T / m * Fintype.card ι * exp (b * max (s g) 0) := by
        gcongr
        · exact hNcard g b hb0.le
        · exact le_max_left _ _
      have h3 := one_le_exp hx
      have h4 := hθA g
      linarith
    calc _ ≤ 1 / θ * (M + b * max (s g) 0) := mul_le_mul_of_nonneg_left h1 (by positivity)
      _ = _ := by rw [hθ]; field_simp
  simp only [hlow]
  linarith

/-- **Theorem 20** of recurrent_frailty.rst (gamma, exact). Let there be no direction, let every event be at
the last `v` of its cluster, one at most to a cluster, and for a power law let something be watched from age
0. There is a best answer if and only if the likelihood is at least `B` at some point. -/
theorem recurrent_ends_gamma_iff [Nonempty F] (h : Ends d zc V) (hn : ∀ x, ¬ d.Direction x) (hf : Fresh d)
    (hr : d.range.Nonempty) :
    (∃ φ θ, Best d gammaLaw φ θ) ↔ ∃ φ ∈ d.range, ∃ θ, 0 ≤ θ ∧ limit d zc V ≤ d.logLik φ (gammaLaw θ) := by
  constructor
  · rintro ⟨φ, θ, hφ, hθ, hb⟩
    refine ⟨φ, hφ, θ, hθ, le_of_forall_pos_lt_add fun ε hε => ?_⟩
    obtain ⟨φ', hφ', θ', hθ', h1⟩ := near_limit h hn hε
    linarith [hb φ' hφ' θ' hθ']
  · rintro ⟨φ₀, hφ₀, θ₀, hθ₀, h0⟩
    by_cases hall : ∀ φ ∈ d.range, ∀ θ, 0 ≤ θ → d.logLik φ (gammaLaw θ) ≤ limit d zc V
    · exact ⟨φ₀, θ₀, hφ₀, hθ₀, fun φ hφ θ hθ => (hall φ hφ θ hθ).trans h0⟩
    · push Not at hall
      obtain ⟨φ₁, hφ₁, θ₁, hθ₁, h1⟩ := hall
      obtain ⟨Θ, hΘ, h2⟩ := far_below h hn (sub_pos.2 h1)
      obtain ⟨C, c, hc, hT⟩ := FrailtyGamma.gamma_tails (max Θ θ₁) (Fintype.card F)
      obtain ⟨φ, hφ, θ, hθ, hb⟩ := recurrent_best_bounded d hn hf isClosed_univ (by simpa using hr)
        (isCompact_Icc (a := (0 : ℝ)) (b := max Θ θ₁)) ⟨0, le_rfl, by positivity⟩
        (fun θ h => gammaLaw_isFrailty h.1) hc hT fun D H hH =>
          (FrailtyGamma.gamma_continuousOn D hH).mono fun _ h => h.1
      refine ⟨φ, θ, hφ.2, hθ.1, fun φ' hφ' θ' hθ' => ?_⟩
      rcases le_total θ' (max Θ θ₁) with h3 | h3
      · exact hb φ' ⟨trivial, hφ'⟩ θ' ⟨hθ', h3⟩
      · have h4 := h2 θ' ((le_max_left _ _).trans h3) φ' hφ'
        have h5 := hb φ₁ ⟨trivial, hφ₁⟩ θ₁ ⟨hθ₁, le_max_right _ _⟩
        linarith

end Surpyval.RecurrentFrailtyLimit

#print axioms Surpyval.RecurrentFrailtyLimit.recurrent_below_limit
#print axioms Surpyval.RecurrentFrailtyLimit.recurrent_ends_gamma_iff
