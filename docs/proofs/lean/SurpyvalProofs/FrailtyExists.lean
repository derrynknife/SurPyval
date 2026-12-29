import SurpyvalProofs.FrailtyNone
import SurpyvalProofs.FrailtyTails

/-!
# Shared frailty: when there is a best answer, over a bounded range of the variance

Theorem 2 of `docs/proofs/frailty.rst`, for any set of laws with the bounds of Lemma 1.
-/

open MeasureTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions Surpyval.FrailtyNone Surpyval.FrailtyTails

namespace Surpyval.FrailtyExists

set_option linter.unusedSectionVars false

variable {κ ι γ F : Type*} [Fintype κ] [Fintype ι] [Fintype γ] [Fintype F] [DecidableEq γ]
  (d : Data κ ι γ F)

/-- A dot product with a point of size `r` is at most a constant times `r`. -/
lemma dot_le (a φ : κ → ℝ) : |a ⬝ᵥ φ| ≤ (∑ k, |a k|) * ‖φ‖ := by
  rw [Finset.sum_mul]
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun k _ => ?_)
  rw [abs_mul]
  exact mul_le_mul_of_nonneg_left (norm_le_pi_norm φ k) (abs_nonneg _)

lemma tendsto_log_ratio (C : ℝ) :
    Tendsto (fun r : ℝ => C * (1 + log (1 + r)) / r) atTop (𝓝 0) := by
  have h1 : Tendsto (fun r : ℝ => log (1 + r) / r) atTop (𝓝 0) := by
    have h := (isLittleO_log_id_atTop.comp_tendsto (tendsto_atTop_add_const_left atTop (1 : ℝ) tendsto_id))
    have h2 : (fun r : ℝ => 1 + r) =O[atTop] fun r => r := by
      refine Asymptotics.IsBigO.of_bound 2 ?_
      filter_upwards [eventually_ge_atTop 1] with r hr
      rw [Real.norm_of_nonneg (by linarith), Real.norm_of_nonneg (by linarith)]; linarith
    exact (h.trans_isBigO h2).tendsto_div_nhds_zero
  have h2 : Tendsto (fun r : ℝ => r⁻¹) atTop (𝓝 0) := tendsto_inv_atTop_zero
  have := (h2.add h1).const_mul C
  simp only [add_zero, mul_zero] at this
  refine this.congr fun r => ?_
  ring

/-- If no direction separates, parameters at which every atom is at most, and every failure at least,
of the order of the log of their size are bounded. -/
lemma bounded_of_log (hs : d.Spans) (hn : ∀ v, ¬ d.Separates v) (C : ℝ) :
    ∃ R, ∀ φ ∈ d.range, (∀ m, d.y m ⬝ᵥ φ ≤ C * (1 + log (1 + ‖φ‖))) →
      (∀ f, -(C * (1 + log (1 + ‖φ‖))) ≤ d.y (d.at f) ⬝ᵥ φ) → ‖φ‖ ≤ R := by
  by_contra hcon
  push Not at hcon
  choose φ hφ hm hf hR using fun n : ℕ => hcon n
  have hr : Tendsto (fun n => ‖φ n‖) atTop atTop :=
    tendsto_atTop_mono (fun n => (hR n).le) tendsto_natCast_atTop_atTop
  have hpos (n) : 0 < ‖φ n‖ := (Nat.cast_nonneg n).trans_lt (hR n)
  obtain ⟨v, hv, s, hs1, hlim⟩ := (isCompact_sphere (0 : κ → ℝ) 1).tendsto_subseq
    (x := fun n => ‖φ n‖⁻¹ • φ n) (fun n => by
      simp [norm_smul, (hpos n).ne'])
  have hv0 : v ≠ 0 := by rintro rfl; simp at hv
  have hdot (a : κ → ℝ) : Tendsto (fun n => (a ⬝ᵥ φ (s n)) / ‖φ (s n)‖) atTop (𝓝 (a ⬝ᵥ v)) := by
    have hc : Continuous fun x : κ → ℝ => a ⬝ᵥ x := by unfold dotProduct; fun_prop
    refine ((hc.tendsto v).comp hlim).congr fun n => ?_
    simp [dotProduct_smul, div_eq_inv_mul]
  have hlog : Tendsto (fun n => C * (1 + log (1 + ‖φ (s n)‖)) / ‖φ (s n)‖) atTop (𝓝 0) :=
    (tendsto_log_ratio C).comp (hr.comp hs1.tendsto_atTop)
  have h1 (m) : d.y m ⬝ᵥ v ≤ 0 := le_of_tendsto_of_tendsto' (hdot _) hlog fun n =>
    div_le_div_of_nonneg_right (hm _ m) (hpos _).le
  have h2 (f) : 0 ≤ d.y (d.at f) ⬝ᵥ v := by
    have := hlog.neg; rw [neg_zero] at this
    refine le_of_tendsto_of_tendsto' this (hdot _) fun n => ?_
    rw [← neg_div]; exact div_le_div_of_nonneg_right (hf _ f) (hpos _).le
  have h3 (k) (hk : d.IsShape k) : 0 ≤ v k := by
    refine ge_of_tendsto' ((tendsto_pi_nhds.mp hlim) k) fun n => ?_
    have := hφ (s n) k hk
    simp only [Function.comp, Pi.smul_apply, smul_eq_mul]; positivity
  have h4 : ∃ m, d.y m ⬝ᵥ v ≠ 0 := by
    by_contra h; push Not at h; exact hv0 (hs v h)
  obtain ⟨m, hm⟩ := h4
  exact hn v ⟨fun f => le_antisymm (h1 _) (h2 f), h1, h3, Or.inr ⟨m, lt_of_le_of_ne (h1 m) hm⟩⟩

/-- A term of a sum of terms that are at most `U` each is at least the sum less the others' bounds. -/
lemma term_ge {β : Type*} [Fintype β] {a : β → ℝ} {U S : ℝ} (hU : 0 ≤ U) (ha : ∀ b, a b ≤ U)
    (hS : S ≤ ∑ b, a b) (b : β) : S - Fintype.card β * U ≤ a b := by
  classical
  have h1 := Finset.add_sum_erase Finset.univ a (Finset.mem_univ b)
  have h2 : ∑ b' ∈ Finset.univ.erase b, a b' ≤ ∑ b' ∈ Finset.univ.erase b, U :=
    Finset.sum_le_sum fun b' _ => ha b'
  rw [Finset.sum_const, nsmul_eq_mul] at h2
  have h3 : ((Finset.univ.erase b).card : ℝ) ≤ Fintype.card β := by
    exact_mod_cast Finset.card_le_univ _
  nlinarith

/-- The sum over the failures of the log hazards of their groups. -/
lemma sum_count (φ : κ → ℝ) :
    ∑ f, log (d.hazard φ (d.group (d.at f))) = ∑ g, d.count g * log (d.hazard φ g) := by
  classical
  rw [← Finset.sum_fiberwise (s := Finset.univ) (g := fun f => d.group (d.at f))]
  refine Finset.sum_congr rfl fun g _ => ?_
  rw [Finset.sum_congr rfl (g := fun _ => log (d.hazard φ g))
    (fun f hf => by rw [(Finset.mem_filter.mp hf).2])]
  simp [Data.count]

/-- The bracket of a failure in the split form: its share of the hazard of its group. -/
noncomputable def share (φ : κ → ℝ) (f : F) : ℝ :=
  d.y (d.at f) ⬝ᵥ φ + d.o (d.at f) - log (d.hazard φ (d.group (d.at f)))

lemma share_nonpos (φ : κ → ℝ) (f : F) : share d φ f ≤ 0 := by
  have := log_le_log (atom_pos d φ (d.at f)) (atom_le_hazard d φ (d.at f))
  rw [Data.atom, log_exp] at this
  unfold share; linarith

/-- The split form of the log-likelihood, equation (split) of the page. -/
lemma logLik_split (φ : κ → ℝ) (μ : Measure ℝ) :
    d.logLik φ μ = ∑ f, (d.logShape φ f + share d φ f) + ∑ g, chi μ (d.count g) (d.hazard φ g)
      - ∑ f, d.o (d.at f) := by
  unfold Data.logLik Data.failures share chi
  rw [Finset.sum_add_distrib (f := fun g => psi μ _ _), ← sum_count]
  simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib]
  ring

lemma logShape_le {φ : κ → ℝ} (hφ : φ ∈ d.range) (f : F) : d.logShape φ f ≤ log (1 + ‖φ‖) := by
  unfold Data.logShape
  cases h : d.shape f with
  | none => simpa using log_nonneg (by linarith [norm_nonneg φ])
  | some k =>
    refine log_le_log (hφ k ⟨f, h⟩) ?_
    have := (le_abs_self _).trans (norm_le_pi_norm φ k); linarith

/-- With the bounds of Lemma 1, parameters with a log-likelihood of at least `-M` are bounded, and
their shapes are at least some number above 0. -/
lemma good_bounded (hs : d.Spans) (hn : ∀ v, ¬ d.Separates v) {C c : ℝ} (hc : 0 < c) (M : ℝ) :
    ∃ R δ : ℝ, 0 < δ ∧ ∀ φ ∈ d.range, ∀ μ, IsFrailty μ → Tails μ (Fintype.card F) C c →
      -M ≤ d.logLik φ μ → ‖φ‖ ≤ R ∧ ∀ k, d.IsShape k → δ ≤ φ k := by
  classical
  set N : ℝ := ((Fintype.card F : ℕ) : ℝ)
  set G : ℝ := ((Fintype.card γ : ℕ) : ℝ)
  set O := ∑ m, |d.o m|
  set C0 := |C|
  have hO (m) : |d.o m| ≤ O := Finset.single_le_sum (f := fun m => |d.o m|) (fun _ _ => abs_nonneg _) (Finset.mem_univ m)
  have hO0 : 0 ≤ O := Finset.sum_nonneg fun _ _ => abs_nonneg _
  set B := |M| + N * O + G * C0 with hB
  have hB0 : 0 ≤ B := by positivity
  -- every bracket and every `χ`
  have key : ∀ φ ∈ d.range, ∀ μ, IsFrailty μ → Tails μ (Fintype.card F) C c → -M ≤ d.logLik φ μ →
      (∀ f, -B - N * log (1 + ‖φ‖) ≤ d.logShape φ f + share d φ f) ∧
      (∀ g, -B - N * log (1 + ‖φ‖) ≤ chi μ (d.count g) (d.hazard φ g)) := by
    intro φ hφ μ hμ ht hM
    set l := log (1 + ‖φ‖)
    have hl : 0 ≤ l := log_nonneg (by linarith [norm_nonneg φ])
    have up1 (f) : d.logShape φ f + share d φ f ≤ l := by
      linarith [logShape_le d hφ f, share_nonpos d φ f]
    have up2 (g) : chi μ (d.count g) (d.hazard φ g) ≤ C0 := by
      rcases hazard_pos_or d φ g with h | ⟨h0, h⟩
      · by_cases hD : d.count g = 0
        · rw [hD]; have := ht.2 _ h
          have : 0 ≤ c * max (log (d.hazard φ g)) 0 := by positivity
          linarith [le_abs_self C]
        · have := ht.1 _ (Nat.one_le_iff_ne_zero.mpr hD) (Finset.card_le_univ _) _ h
          have : 0 ≤ c * |log (d.hazard φ g)| := by positivity
          linarith [le_abs_self C]
      · have hD : d.count g = 0 := by
          by_contra hD; exact absurd (h φ) (hazard_pos_of_count d φ hD).ne'
        have := hμ.prob
        rw [h φ, hD]; simp [chi, psi, mass, C0]
    have sum_o : -(N * O) ≤ ∑ f, d.o (d.at f) := by
      have : ∑ f : F, -O ≤ ∑ f, d.o (d.at f) :=
        Finset.sum_le_sum fun f _ => by linarith [neg_abs_le (d.o (d.at f)), hO (d.at f)]
      simpa [N] using this
    rw [logLik_split] at hM
    have s1 : ∑ f, (d.logShape φ f + share d φ f) ≤ N * l := by
      simpa [N] using Finset.sum_le_card_nsmul Finset.univ _ l fun f _ => up1 f
    have s2 : ∑ g, chi μ (d.count g) (d.hazard φ g) ≤ G * C0 := by
      simpa [G] using Finset.sum_le_card_nsmul Finset.univ _ C0 fun g _ => up2 g
    have hC0 : 0 ≤ G * C0 := by positivity
    have hMM := le_abs_self M
    constructor
    · intro f
      have := term_ge hl up1 (S := -|M| - N * O - G * C0) (by linarith) f
      linarith
    · intro g
      have := term_ge (abs_nonneg C) up2 (S := -|M| - N * O - N * l) (by linarith) g
      linarith
  -- the size of the parameters
  set A := (B + N + C0) / c + B + N + O + 1 with hA
  have hA0 : 0 ≤ A := by positivity
  obtain ⟨R, hR⟩ := bounded_of_log d hs hn (2 * A + 1)
  refine ⟨R, exp (-B - N * log (1 + |R|)), exp_pos _, fun φ hφ μ hμ ht hM => ?_⟩
  obtain ⟨k1, k2⟩ := key φ hφ μ hμ ht hM
  set l := log (1 + ‖φ‖)
  have hl : 0 ≤ l := log_nonneg (by linarith [norm_nonneg φ])
  have hN : 0 ≤ N := Nat.cast_nonneg _
  have hcc : c * ((B + N + C0) / c) = B + N + C0 := by field_simp
  have hq : 0 ≤ (B + N + C0) / c := by positivity
  have hq' : 0 ≤ (B + N + C0) / c * l := by positivity
  have hBl : 0 ≤ B * l := by positivity
  have hCl : 0 ≤ C0 * l := by positivity
  have hNl : 0 ≤ N * l := by positivity
  have hOl : 0 ≤ O * l := by positivity
  have b1 (g) (h : 0 < d.hazard φ g) : log (d.hazard φ g) ≤ (B + N + C0) / c * (1 + l) := by
    have h2 := k2 g
    have : c * log (d.hazard φ g) ≤ C0 + B + N * l := by
      by_cases hD : d.count g = 0
      · rw [hD] at h2
        have h3 := ht.2 _ h
        have := mul_le_mul_of_nonneg_left (le_max_left (log (d.hazard φ g)) 0) hc.le
        linarith [le_abs_self C]
      · have h3 := ht.1 _ (Nat.one_le_iff_ne_zero.mpr hD) (Finset.card_le_univ _) _ h
        have := mul_le_mul_of_nonneg_left (le_abs_self (log (d.hazard φ g))) hc.le
        linarith [le_abs_self C]
    refine le_of_mul_le_mul_left ?_ hc
    rw [← mul_assoc, hcc]; nlinarith
  have b2 (f) : -((B + N + C0) / c * (1 + l)) ≤ log (d.hazard φ (d.group (d.at f))) := by
    have h := hazard_pos_of_atom d φ (d.at f)
    have hD : d.count (d.group (d.at f)) ≠ 0 :=
      Finset.card_ne_zero.mpr ⟨f, by simp⟩
    have h2 := k2 (d.group (d.at f))
    have h3 := ht.1 _ (Nat.one_le_iff_ne_zero.mpr hD) (Finset.card_le_univ _) _ h
    have := mul_le_mul_of_nonneg_left (neg_abs_le (log (d.hazard φ (d.group (d.at f))))) hc.le
    refine le_of_mul_le_mul_left ?_ hc
    rw [mul_neg, ← mul_assoc, hcc]; nlinarith [le_abs_self C]
  have hle : ‖φ‖ ≤ R := by
    refine hR φ hφ (fun m => ?_) (fun f => ?_)
    · have h1 := log_le_log (atom_pos d φ m) (atom_le_hazard d φ m)
      rw [Data.atom, log_exp] at h1
      have h2 := b1 _ (hazard_pos_of_atom d φ m)
      have h3 := neg_abs_le (d.o m)
      have h4 := hO m
      nlinarith
    · have h1 := k1 f
      have h2 := b2 f
      have h3 := logShape_le d hφ f
      have h4 := le_abs_self (d.o (d.at f))
      have h5 := hO (d.at f)
      unfold share at h1
      nlinarith
  refine ⟨hle, fun k ⟨f, hk⟩ => ?_⟩
  have h1 := k1 f
  have h2 := share_nonpos d φ f
  have h3 : l ≤ log (1 + |R|) := log_le_log (by linarith [norm_nonneg φ]) (by linarith [le_abs_self R])
  have h4 : -B - N * log (1 + |R|) ≤ log (φ k) := by
    have : d.logShape φ f = log (φ k) := by simp [Data.logShape, hk]
    nlinarith
  exact (le_log_iff_exp_le (hφ k ⟨f, hk⟩)).mp h4

/-! ## There is a best answer -/

lemma continuous_dot (a : κ → ℝ) : Continuous fun φ : κ → ℝ => a ⬝ᵥ φ := by
  unfold dotProduct; fun_prop

lemma continuous_hazard (g : γ) : Continuous fun φ => d.hazard φ g := by
  unfold Data.hazard Data.atom
  exact continuous_finsetSum _ fun m _ => ((continuous_dot _).add continuous_const).rexp

lemma mass_lipschitz {μ : Measure ℝ} (hμ : IsFrailty μ) (D : ℕ) {h H H' : ℝ} (hh : 0 < h)
    (hH : h ≤ H) (hH' : h ≤ H') :
    |mass μ D H - mass μ D H'| ≤ (D + 1).factorial / h ^ (D + 1) * |H - H'| := by
  have := hμ.prob
  rw [mass, mass, ← integral_sub (hμ.integrable D (hh.trans_le hH)) (hμ.integrable D (hh.trans_le hH')),
    ← Real.norm_eq_abs]
  refine (norm_integral_le_of_norm_le_const (C := (D + 1).factorial / h ^ (D + 1) * |H - H'|) ?_).trans
    (by simp)
  filter_upwards [hμ.pos] with u hu
  have e : ∀ x ∈ Ici h, HasDerivWithinAt (fun x => u ^ D * exp (-(u * x)))
      (u ^ D * (exp (-(u * x)) * -u)) (Ici h) x := by
    intro x _
    refine (HasDerivAt.const_mul _ (HasDerivAt.exp ?_)).hasDerivWithinAt
    simpa using ((hasDerivAt_id' x).const_mul (-u)).congr_deriv (mul_one _) |>.congr_of_eventuallyEq
      (Eventually.of_forall fun y => by ring)
  have b : ∀ x ∈ Ici h, ‖u ^ D * (exp (-(u * x)) * -u)‖ ≤ (D + 1).factorial / h ^ (D + 1) := by
    intro x hx
    have h1 : exp (-(u * x)) ≤ exp (-(u * h)) :=
      exp_le_exp.mpr (neg_le_neg (mul_le_mul_of_nonneg_left hx hu.le))
    have h2 := pow_mul_exp_le (D + 1) hu.le hh
    have h3 : u ^ D * (exp (-(u * x)) * -u) = -(u ^ (D + 1) * exp (-(u * x))) := by ring
    rw [h3, norm_neg, Real.norm_of_nonneg (by positivity)]
    exact (mul_le_mul_of_nonneg_left h1 (by positivity)).trans h2
  simpa [Real.norm_eq_abs] using (convex_Ici h).norm_image_sub_le_of_norm_hasDerivWithin_le e b hH' hH

variable {T : Type*} [TopologicalSpace T] {law : T → Measure ℝ} {K : Set T}

/-- What a group adds is continuous in the law and the hazard together, if it is in the law. -/
lemma mass_continuousOn (hF : ∀ t ∈ K, IsFrailty (law t)) (D : ℕ)
    (hc : ∀ H, 0 < H → ContinuousOn (fun t => mass (law t) D H) K) :
    ContinuousOn (fun q : T × ℝ => mass (law q.1) D q.2) (K ×ˢ Ioi 0) := by
  rintro ⟨t, H⟩ ⟨ht, hH⟩
  have hH : 0 < H := hH
  set L : ℝ := (D + 1).factorial / (H / 2) ^ (D + 1)
  have h1 : Tendsto (fun q : T × ℝ => mass (law q.1) D H) (𝓝[K ×ˢ Ioi 0] (t, H))
      (𝓝 (mass (law t) D H)) :=
    ((hc H hH) t ht).tendsto.comp (tendsto_nhdsWithin_iff.mpr
      ⟨(continuous_fst.tendsto (t, H)).mono_left nhdsWithin_le_nhds, by
        filter_upwards [self_mem_nhdsWithin] with q hq using hq.1⟩)
  have h2 : Tendsto (fun q : T × ℝ => L * |q.2 - H|) (𝓝[K ×ˢ Ioi 0] (t, H)) (𝓝 0) := by
    have : Continuous fun q : T × ℝ => L * |q.2 - H| := by fun_prop
    simpa using (this.tendsto (t, H)).mono_left nhdsWithin_le_nhds
  have h3 : Tendsto (fun q : T × ℝ => mass (law q.1) D q.2 - mass (law q.1) D H)
      (𝓝[K ×ˢ Ioi 0] (t, H)) (𝓝 0) := by
    refine squeeze_zero_norm' ?_ h2
    have : ∀ᶠ q : T × ℝ in 𝓝[K ×ˢ Ioi 0] (t, H), H / 2 < q.2 :=
      nhdsWithin_le_nhds ((continuous_snd.tendsto (t, H)).eventually (lt_mem_nhds (by simp; linarith)))
    filter_upwards [this, self_mem_nhdsWithin] with q hq hqK
    exact mass_lipschitz (hF q.1 hqK.1) D (by positivity) hq.le (by linarith)
  have := h3.add h1
  simpa [ContinuousWithinAt] using this

lemma logLik_continuousOn (hF : ∀ t ∈ K, IsFrailty (law t))
    (hc : ∀ D H, 0 < H → ContinuousOn (fun t => mass (law t) D H) K) :
    ContinuousOn (fun q : (κ → ℝ) × T => d.logLik q.1 (law q.2)) (d.range ×ˢ K) := by
  unfold Data.logLik Data.failures
  refine ContinuousOn.add (continuousOn_finsetSum _ fun f _ => ContinuousOn.add ?_ ?_)
    (continuousOn_finsetSum _ fun g _ => ?_)
  · exact ((continuous_dot _).comp continuous_fst).continuousOn
  · cases h : d.shape f with
    | none => simpa [Data.logShape, h] using continuousOn_const
    | some k =>
      change ContinuousOn (fun q : (κ → ℝ) × T => log (q.1 k)) _
      refine ContinuousOn.log ((continuous_apply k).comp continuous_fst).continuousOn fun q hq => ?_
      exact (hq.1 k ⟨f, h⟩).ne'
  · by_cases hg : ∃ m, d.group m = g
    · obtain ⟨m, rfl⟩ := hg
      refine ContinuousOn.log ?_ fun q hq => ((hF q.2 hq.2).mass_pos _ (hazard_pos_of_atom d _ m)).ne'
      refine (mass_continuousOn hF (d.count (d.group m)) (hc _)).comp
        (f := fun q : (κ → ℝ) × T => (q.2, d.hazard q.1 (d.group m)))
        (continuous_snd.prodMk ((continuous_hazard d _).comp continuous_fst)).continuousOn
        fun q hq => ⟨hq.2, hazard_pos_of_atom d _ m⟩
    · push Not at hg
      have h0 (φ) : d.hazard φ g = 0 := by
        rcases hazard_pos_or d φ g with h | h
        · exact absurd h (by
            simp [Data.hazard, Finset.filter_eq_empty_iff.mpr (fun m _ => hg m)])
        · exact h.2 φ
      have hD : d.count g = 0 := by
        by_contra hD; exact absurd (h0 0) (hazard_pos_of_count d 0 hD).ne'
      refine (continuousOn_const (c := (0 : ℝ))).congr fun q hq => ?_
      have := (hF q.2 hq.2).prob
      simp [h0, hD, psi, mass]

/-- **Theorem 2** of `frailty.rst`, for any compact set `K` of laws with the bounds of Lemma 1 whose
group terms are continuous in the law: if no direction separates, the log-likelihood has a highest
point over all parameters and the laws of `K`. (With a `K` of one law that is the highest point at
one `θ`.) -/
theorem frailty_exists_best (hs : d.Spans) (hn : ∀ v, ¬ d.Separates v) (hK : IsCompact K) (hK0 : K.Nonempty)
    (hF : ∀ t ∈ K, IsFrailty (law t)) {C c : ℝ} (hc0 : 0 < c)
    (ht : ∀ t ∈ K, Tails (law t) (Fintype.card F) C c)
    (hc : ∀ D H, 0 < H → ContinuousOn (fun t => mass (law t) D H) K) :
    ∃ φ ∈ d.range, ∃ t ∈ K, ∀ φ' ∈ d.range, ∀ t' ∈ K,
      d.logLik φ' (law t') ≤ d.logLik φ (law t) := by
  obtain ⟨t₀, ht₀⟩ := hK0
  obtain ⟨φ₀, hφ₀⟩ : ∃ φ₀ : κ → ℝ, ∀ k, φ₀ k = 1 := ⟨fun _ => 1, fun _ => rfl⟩
  have h1 : φ₀ ∈ d.range := fun k _ => by rw [hφ₀]; exact one_pos
  obtain ⟨R, δ, hδ, hR⟩ := good_bounded d hs hn (C := C) hc0 (-d.logLik φ₀ (law t₀))
  obtain ⟨Q, hQe⟩ : ∃ Q : Set (κ → ℝ), ∀ φ, φ ∈ Q ↔ ‖φ‖ ≤ max R 1 ∧
      ∀ k, d.IsShape k → min δ 1 ≤ φ k := ⟨{φ | _}, fun _ => Iff.rfl⟩
  have hQ : IsCompact Q := by
    have : Q = Metric.closedBall 0 (max R 1) ∩ ⋂ k ∈ {k | d.IsShape k}, {φ | min δ 1 ≤ φ k} := by
      ext φ; rw [hQe]; simp
    rw [this]
    exact (isCompact_closedBall _ _).inter_right
      (isClosed_biInter fun k _ => isClosed_le continuous_const (continuous_apply k))
  have hQr : Q ⊆ d.range := fun φ hφ k hk => (lt_min hδ one_pos).trans_le (((hQe φ).mp hφ).2 k hk)
  have h1Q : φ₀ ∈ Q := by
    refine (hQe _).mpr ⟨?_, fun k _ => (hφ₀ k).symm ▸ min_le_right _ _⟩
    refine ((pi_norm_le_iff_of_nonneg zero_le_one).mpr fun k => ?_).trans (le_max_right _ _)
    rw [hφ₀]; simp
  have hcont := (logLik_continuousOn d hF hc).mono (prod_mono hQr (le_refl K))
  obtain ⟨q, hq, hbest⟩ := (hQ.prod hK).exists_isMaxOn ⟨(φ₀, t₀), h1Q, ht₀⟩ hcont
  have hb : ∀ φ' ∈ Q, ∀ t' ∈ K, d.logLik φ' (law t') ≤ d.logLik q.1 (law q.2) :=
    fun φ' h t' h' => isMaxOn_iff.mp hbest (φ', t') ⟨h, h'⟩
  refine ⟨q.1, hQr hq.1, q.2, hq.2, fun φ' hφ' t' ht' => ?_⟩
  rcases le_total (d.logLik φ' (law t')) (d.logLik φ₀ (law t₀)) with h | h
  · exact h.trans (hb _ h1Q _ ht₀)
  · obtain ⟨g1, g2⟩ := hR φ' hφ' _ (hF t' ht') (ht t' ht') (by rw [neg_neg]; exact h)
    exact hb _ ((hQe _).mpr ⟨g1.trans (le_max_left _ _), fun k hk => (min_le_left _ _).trans (g2 k hk)⟩)
      _ ht'

#print axioms frailty_exists_best

end Surpyval.FrailtyExists
