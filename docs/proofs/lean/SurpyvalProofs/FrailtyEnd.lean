import SurpyvalProofs.FrailtyGamma
import SurpyvalProofs.FrailtyLognormal

/-!
# Shared frailty: a variance without end

Lemma 2 and Theorem 3 of `docs/proofs/frailty.rst`, the latter for the gamma and the lognormal.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions Surpyval.FrailtyNone Surpyval.FrailtyTails Surpyval.FrailtyExists
  Surpyval.FrailtyGamma Surpyval.FrailtyLognormal

namespace Surpyval.FrailtyEnd

set_option linter.unusedSectionVars false

/-! ## Finite systems of linear inequalities -/

lemma dot_self_ge {κ : Type*} [Fintype κ] (w : κ → ℝ) : ‖w‖ ^ 2 ≤ w ⬝ᵥ w := by
  have h0 : 0 ≤ w ⬝ᵥ w := Finset.sum_nonneg fun k _ => mul_self_nonneg _
  have : ‖w‖ ≤ √(w ⬝ᵥ w) := by
    refine (pi_norm_le_iff_of_nonneg (sqrt_nonneg _)).mpr fun k => ?_
    rw [Real.norm_eq_abs, ← sqrt_sq_eq_abs]
    refine sqrt_le_sqrt ?_
    rw [sq]
    exact Finset.single_le_sum (f := fun k => w k * w k) (fun k _ => mul_self_nonneg _) (Finset.mem_univ k)
  calc ‖w‖ ^ 2 ≤ √(w ⬝ᵥ w) ^ 2 := by gcongr
    _ = _ := sq_sqrt h0

/-- A finite system of linear inequalities that can be met but for any `ε > 0` can be met. (What the
page takes from Farkas' lemma.) Of the solutions for `ε` take a shortest one. If those ran off as `ε`
goes to 0, a step back along the direction in which they do would give a shorter one. -/
theorem limit_system {κ β : Type*} [Fintype κ] [Finite β] (a : β → κ → ℝ) (b : β → ℝ)
    (h : ∀ ε > 0, ∃ w : κ → ℝ, ∀ i, b i - ε ≤ a i ⬝ᵥ w) : ∃ w : κ → ℝ, ∀ i, b i ≤ a i ⬝ᵥ w := by
  have hc (v : κ → ℝ) : Continuous fun w : κ → ℝ => v ⬝ᵥ w := continuous_dot v
  have hq : Continuous fun w : κ → ℝ => w ⬝ᵥ w := by unfold dotProduct; fun_prop
  -- a shortest one for each `ε`
  have short : ∀ ε > 0, ∃ w : κ → ℝ, (∀ i, b i - ε ≤ a i ⬝ᵥ w) ∧
      ∀ w' : κ → ℝ, (∀ i, b i - ε ≤ a i ⬝ᵥ w') → w ⬝ᵥ w ≤ w' ⬝ᵥ w' := by
    intro ε hε
    obtain ⟨w₀, h₀⟩ := h ε hε
    obtain ⟨S, hS⟩ : ∃ S : Set (κ → ℝ), ∀ w, w ∈ S ↔ (∀ i, b i - ε ≤ a i ⬝ᵥ w) ∧ w ⬝ᵥ w ≤ w₀ ⬝ᵥ w₀ :=
      ⟨{w | _}, fun _ => Iff.rfl⟩
    have hcl : IsClosed S := by
      have : S = (⋂ i, {w | b i - ε ≤ a i ⬝ᵥ w}) ∩ {w | w ⬝ᵥ w ≤ w₀ ⬝ᵥ w₀} := by
        ext w; rw [hS]; simp
      rw [this]
      exact (isClosed_iInter fun i => isClosed_le continuous_const (hc _)).inter
        (isClosed_le hq continuous_const)
    have hco : IsCompact S := by
      refine Metric.isCompact_of_isClosed_isBounded hcl
        (Metric.isBounded_closedBall (x := 0) (r := √(w₀ ⬝ᵥ w₀)) |>.subset fun w hw => ?_)
      rw [mem_closedBall_zero_iff]
      exact le_sqrt_of_sq_le ((dot_self_ge w).trans ((hS w).mp hw).2)
    obtain ⟨w, hw, hm⟩ := hco.exists_isMinOn ⟨w₀, (hS _).mpr ⟨h₀, le_rfl⟩⟩ hq.continuousOn
    refine ⟨w, ((hS w).mp hw).1, fun w' hw' => ?_⟩
    rcases le_total (w' ⬝ᵥ w') (w₀ ⬝ᵥ w₀) with h | h
    · exact isMinOn_iff.mp hm w' ((hS _).mpr ⟨hw', h⟩)
    · exact ((hS w).mp hw).2.trans h
  choose w hw hmin using fun n : ℕ => short (1 / (n + 1)) (by positivity)
  have hε : Tendsto (fun n : ℕ => 1 / ((n : ℝ) + 1)) atTop (𝓝 0) := tendsto_one_div_add_atTop_nhds_zero_nat
  by_cases hb : ∃ R, ∃ᶠ n in atTop, ‖w n‖ ≤ R
  · -- they stay bounded on a part: a limit meets the system
    obtain ⟨R, hR⟩ := hb
    obtain ⟨v, -, s, hs, hv⟩ := tendsto_subseq_of_frequently_bounded
      (Metric.isBounded_closedBall (x := (0 : κ → ℝ)) (r := R)) (hR.mono fun n hn => by simpa using hn)
    refine ⟨v, fun i => ?_⟩
    have h1 : Tendsto (fun n => b i - 1 / ((s n : ℝ) + 1)) atTop (𝓝 (b i)) := by
      simpa using (hε.comp hs.tendsto_atTop).const_sub (b i)
    exact le_of_tendsto_of_tendsto' h1 (((hc (a i)).tendsto v).comp hv) fun n => hw (s n) i
  · -- they run off
    exfalso
    push Not at hb
    have hr : Tendsto (fun n => ‖w n‖) atTop atTop :=
      tendsto_atTop.mpr fun R => (hb R).mono fun n hn => hn.le
    obtain ⟨v, hv, s, hs, hlim⟩ := (isCompact_closedBall (0 : κ → ℝ) 1).tendsto_subseq
      (x := fun n => ‖w n‖⁻¹ • w n) (fun n => by
        rw [mem_closedBall_zero_iff, norm_smul, norm_inv, norm_norm]
        exact inv_mul_le_one)
    have hrs : Tendsto (fun n => ‖w (s n)‖) atTop atTop := hr.comp hs.tendsto_atTop
    have hv1 : ‖v‖ = 1 := by
      have h1 : Tendsto (fun n => ‖‖w (s n)‖⁻¹ • w (s n)‖) atTop (𝓝 ‖v‖) := hlim.norm
      refine tendsto_nhds_unique h1 (tendsto_const_nhds.congr' ?_)
      filter_upwards [hrs.eventually_gt_atTop 0] with n hn
      rw [norm_smul, norm_inv, norm_norm, inv_mul_cancel₀ hn.ne']
    have hdot (c : κ → ℝ) : Tendsto (fun n => (c ⬝ᵥ w (s n)) / ‖w (s n)‖) atTop (𝓝 (c ⬝ᵥ v)) := by
      refine (((hc c).tendsto v).comp hlim).congr fun n => ?_
      simp [dotProduct_smul, div_eq_inv_mul]
    have grow {c : κ → ℝ} (h : 0 < c ⬝ᵥ v) : Tendsto (fun n => c ⬝ᵥ w (s n)) atTop atTop := by
      refine ((hdot c).pos_mul_atTop h hrs).congr' ?_
      filter_upwards [hrs.eventually_gt_atTop 0] with n hn
      field_simp
    have hvv : 0 < v ⬝ᵥ v := lt_of_lt_of_le (by rw [hv1]; norm_num) (dot_self_ge v)
    have hav (i) : 0 ≤ a i ⬝ᵥ v := by
      have h1 : Tendsto (fun n => (b i - 1) / ‖w (s n)‖) atTop (𝓝 0) := hrs.const_div_atTop _
      refine le_of_tendsto_of_tendsto' h1 (hdot (a i)) fun n => ?_
      refine div_le_div_of_nonneg_right ?_ (norm_nonneg _)
      have : 1 / ((s n : ℝ) + 1) ≤ 1 := by
        rw [div_le_one (by positivity)]; linarith [(Nat.cast_nonneg (s n) : (0 : ℝ) ≤ s n)]
      linarith [hw (s n) i]
    have ev : ∀ᶠ n in atTop, ∀ i, b i - 1 / ((s n : ℝ) + 1) ≤ a i ⬝ᵥ (w (s n) - v) := by
      refine eventually_all.mpr fun i => ?_
      rcases (hav i).eq_or_lt with h0 | h0
      · exact Eventually.of_forall fun n => by rw [dotProduct_sub, ← h0, sub_zero]; exact hw (s n) i
      · filter_upwards [(grow h0).eventually_ge_atTop (b i + a i ⬝ᵥ v)] with n hn
        rw [dotProduct_sub]
        have : 0 ≤ 1 / ((s n : ℝ) + 1) := by positivity
        linarith
    obtain ⟨n, h1, h2⟩ := (ev.and ((grow hvv).eventually_gt_atTop (v ⬝ᵥ v))).exists
    have h3 := hmin (s n) _ h1
    rw [sub_dotProduct, dotProduct_sub, dotProduct_sub, dotProduct_comm (w (s n)) v] at h3
    linarith

variable {κ ι γ F : Type*} [Fintype κ] [Fintype ι] [Fintype γ] [Fintype F] [DecidableEq γ]
  (d : Data κ ι γ F)

/-- `A(φ)` of Lemma 2. -/
noncomputable def gathered (φ : κ → ℝ) : ℝ := ∑ f, (d.logShape φ f + share d φ f)

/-- **Lemma 2** of `frailty.rst`. If no direction is gathering, `A` is bounded above. -/
theorem gathered_bounded (hg : ∀ v, ¬ d.Gathers v) : ∃ B, 0 ≤ B ∧ ∀ φ ∈ d.range, gathered d φ ≤ B := by
  classical
  set N : ℝ := ((Fintype.card F : ℕ) : ℝ)
  have hN : 0 ≤ N := Nat.cast_nonneg _
  set O := ∑ m, |d.o m|
  have hO (m) : |d.o m| ≤ O :=
    Finset.single_le_sum (f := fun m => |d.o m|) (fun _ _ => abs_nonneg _) (Finset.mem_univ m)
  have hO0 : 0 ≤ O := Finset.sum_nonneg fun _ _ => abs_nonneg _
  -- where the shape `k` is the largest and `A` is not below 0, it is bounded
  have key : ∀ k, d.IsShape k → ∃ β, ∀ φ ∈ d.range, (∀ k', d.IsShape k' → φ k' ≤ φ k) →
      0 ≤ gathered d φ → φ k ≤ β := by
    intro k hk
    by_contra hcon
    push Not at hcon
    -- the system of a gathering direction with the shape `k` at least 1
    let β := (Option {k' // d.IsShape k'}) ⊕ {q : F × ι // d.group q.2 = d.group (d.at q.1)}
    let a : β → κ → ℝ := Sum.elim (fun s => s.elim (Pi.single k 1) fun k' => Pi.single k'.1 1)
      fun q => d.y (d.at q.1.1) - d.y q.1.2
    let b : β → ℝ := Sum.elim (fun s => s.elim 1 fun _ => 0) fun _ => 0
    have fin : Finite β := inferInstance
    obtain ⟨w, hw⟩ := limit_system a b (by
      intro ε hε
      have h0 : Tendsto (fun r : ℝ => (N * log r + 2 * O) / r) atTop (𝓝 0) := by
        have h1 := (isLittleO_log_id_atTop.tendsto_div_nhds_zero).const_mul N
        have h2 : Tendsto (fun r : ℝ => 2 * O / r) atTop (𝓝 0) := tendsto_id.const_div_atTop _
        have := h1.add h2
        simp only [mul_zero, add_zero] at this
        refine this.congr fun r => ?_
        simp only [id]; ring
      obtain ⟨r, hr⟩ := (h0.eventually (gt_mem_nhds hε)).exists_forall_of_atTop
      obtain ⟨φ, hφ, hmax, hA, hβ⟩ := hcon (max r 1)
      have h1 : 1 < φ k := (le_max_right _ _).trans_lt hβ
      have hp : 0 < φ k := by linarith
      have hl : 0 ≤ log (φ k) := log_nonneg h1.le
      have hs := hr (φ k) ((le_max_left _ _).trans hβ.le)
      rw [div_lt_iff₀ hp] at hs
      have up (f) : d.logShape φ f + share d φ f ≤ log (φ k) := by
        have : d.logShape φ f ≤ log (φ k) := by
          unfold Data.logShape
          cases h : d.shape f with
          | none => simpa using hl
          | some k' => exact log_le_log (hφ k' ⟨f, h⟩) (hmax k' ⟨f, h⟩)
        linarith [share_nonpos d φ f]
      refine ⟨(φ k)⁻¹ • φ, ?_⟩
      rintro (s | ⟨⟨f, m⟩, hfm⟩)
      · cases s with
        | none =>
          simp only [a, b, Sum.elim_inl, Option.elim_none, single_dotProduct, Pi.smul_apply, smul_eq_mul]
          rw [inv_mul_cancel₀ hp.ne']; linarith
        | some k' =>
          simp only [a, b, Sum.elim_inl, Option.elim_some, single_dotProduct, Pi.smul_apply, smul_eq_mul]
          have := hφ k'.1 k'.2
          have : 0 ≤ 1 * ((φ k)⁻¹ * φ k'.1) := by positivity
          linarith
      · simp only [a, b, Sum.elim_inr, dotProduct_smul, sub_dotProduct, smul_eq_mul]
        have h2 := term_ge hl up (S := 0) hA f
        have h3 : d.logShape φ f ≤ log (φ k) := by
          have := up f
          unfold Data.logShape
          cases h : d.shape f with
          | none => simpa using hl
          | some k' => exact log_le_log (hφ k' ⟨f, h⟩) (hmax k' ⟨f, h⟩)
        have h2' : -(N * log (φ k)) ≤ share d φ f := by
          classical
          -- all other brackets are at most `log b`, and this one's shape too
          have e1 := Finset.add_sum_erase Finset.univ (fun f => d.logShape φ f + share d φ f) (Finset.mem_univ f)
          have e2 : ∑ f' ∈ Finset.univ.erase f, (d.logShape φ f' + share d φ f') ≤
              ∑ _f' ∈ Finset.univ.erase f, log (φ k) := Finset.sum_le_sum fun f' _ => up f'
          have e3 : (((Finset.univ.erase f).card : ℕ) : ℝ) + 1 = N := by
            have := Finset.card_erase_add_one (Finset.mem_univ f)
            rw [Finset.card_univ] at this
            show _ = ((Fintype.card F : ℕ) : ℝ)
            exact_mod_cast this
          rw [Finset.sum_const, nsmul_eq_mul] at e2
          have hA' : 0 ≤ ∑ f, (d.logShape φ f + share d φ f) := hA
          nlinarith
        have h4 := log_le_log (atom_pos d φ m) (atom_le_hazard d φ m)
        rw [Data.atom, log_exp, hfm] at h4
        unfold share at h2'
        have o1 := abs_le.mp (hO m)
        have o2 := abs_le.mp (hO (d.at f))
        rw [zero_sub, ← sub_nonneg]
        have : 0 ≤ (φ k)⁻¹ * (d.y (d.at f) ⬝ᵥ φ - d.y m ⬝ᵥ φ + ε * φ k) := by
          have := inv_pos.mpr hp
          refine mul_nonneg this.le ?_
          linarith [o1.1, o1.2, o2.1, o2.2]
        have e : (φ k)⁻¹ * (d.y (d.at f) ⬝ᵥ φ - d.y m ⬝ᵥ φ + ε * φ k) =
            (φ k)⁻¹ * (d.y (d.at f) ⬝ᵥ φ - d.y m ⬝ᵥ φ) - -ε := by field_simp; ring
        rw [← e]; exact this)
    refine hg w ⟨fun k' hk' => ?_, ⟨k, hk, ?_⟩, fun f m hfm => ?_⟩
    · simpa [a, b] using hw (Sum.inl (some ⟨k', hk'⟩))
    · have : (1 : ℝ) ≤ w k := by simpa [a, b] using hw (Sum.inl none)
      linarith
    · simpa [a, b, sub_dotProduct] using hw (Sum.inr ⟨(f, m), hfm⟩)
  choose β hβ using key
  set B := ∑ k, if h : d.IsShape k then |β k h| else 0
  have hB (k) (h : d.IsShape k) : |β k h| ≤ B := by
    have := Finset.single_le_sum (f := fun k => if h : d.IsShape k then |β k h| else 0)
      (fun k _ => by split_ifs <;> positivity) (Finset.mem_univ k)
    simpa [h] using this
  have hB0 : 0 ≤ B := Finset.sum_nonneg fun k _ => by split_ifs <;> positivity
  refine ⟨N * log (1 + B), mul_nonneg hN (log_nonneg (by linarith)), fun φ hφ => ?_⟩
  rcases lt_or_ge (gathered d φ) 0 with h | h
  · exact h.le.trans (mul_nonneg hN (log_nonneg (by linarith)))
  · refine (Finset.sum_le_card_nsmul Finset.univ _ (log (1 + B)) fun f _ => ?_).trans_eq
      (by rw [nsmul_eq_mul]; rfl)
    have hsh := share_nonpos d φ f
    have : d.logShape φ f ≤ log (1 + B) := by
      cases hf : d.shape f with
      | none => simpa [Data.logShape, hf] using log_nonneg (by linarith)
      | some k =>
        have e : d.logShape φ f = log (φ k) := by simp [Data.logShape, hf]
        rw [e]
        obtain ⟨k₀, h1, h2⟩ := (Finset.univ.filter d.IsShape).exists_max_image φ ⟨k, by simpa using ⟨f, hf⟩⟩
        have h1 : d.IsShape k₀ := by simpa using h1
        have h3 := hβ k₀ h1 φ hφ (fun k' hk' => h2 k' (by simpa using hk')) h
        refine log_le_log (hφ k ⟨f, hf⟩) ?_
        linarith [h2 k (by simpa using ⟨f, hf⟩), le_abs_self (β k₀ h1), hB k₀ h1]
    linarith

/-! ## There is a best answer over all variances -/

/-- What a group with a failure adds goes to `-∞` with the variance, whatever its hazard. -/
def Flattens (law : ℝ → Measure ℝ) : Prop :=
  ∀ D, 1 ≤ D → ∃ U : ℝ → ℝ, Tendsto U atTop atBot ∧ ∀ᶠ θ in atTop, ∀ H, 0 < H → chi (law θ) D H ≤ U θ

lemma chi_zero_le {μ : Measure ℝ} (hμ : IsFrailty μ) {H : ℝ} (hH : 0 ≤ H) : chi μ 0 H ≤ 0 := by
  have := hμ.prob
  have h1 : mass μ 0 H ≤ 1 := by
    calc _ ≤ ∫ _, (1 : ℝ) ∂μ := by
          refine integral_mono_ae (hμ.integrable_zero hH) (integrable_const _) ?_
          filter_upwards [hμ.pos] with u hu
          have : 0 ≤ u * H := mul_nonneg hu.le hH
          simpa using this
      _ = 1 := by simp
  simpa [chi, psi] using log_nonpos (hμ.mass_zero_pos hH).le h1

/-- If no direction gathers, some unit failed, and what a group adds flattens, the log-likelihood goes
to `-∞` with the variance, evenly in the parameters. -/
theorem logLik_falls [Nonempty F] (hg : ∀ v, ¬ d.Gathers v) {law : ℝ → Measure ℝ}
    (hF : ∀ θ, 0 ≤ θ → IsFrailty (law θ)) (hU : Flattens law) (M : ℝ) :
    ∃ Θ, 0 ≤ Θ ∧ ∀ θ, Θ ≤ θ → ∀ φ ∈ d.range, d.logLik φ (law θ) < M := by
  obtain ⟨B, -, hB⟩ := gathered_bounded d hg
  choose! U hU1 hU2 using hU
  set S := ∑ f, d.o (d.at f)
  obtain ⟨f₀⟩ := ‹Nonempty F›
  set g₀ := d.group (d.at f₀)
  have hD0 : d.count g₀ ≠ 0 := Finset.card_ne_zero.mpr ⟨f₀, by simp [g₀]⟩
  have hall : ∀ᶠ θ in atTop, ∀ g, 1 ≤ d.count g →
      U (d.count g) θ ≤ 0 ∧ ∀ H, 0 < H → chi (law θ) (d.count g) H ≤ U (d.count g) θ := by
    refine eventually_all.mpr fun g => ?_
    by_cases h : 1 ≤ d.count g
    · filter_upwards [(hU1 _ h).eventually_le_atBot 0, hU2 _ h] with θ a b _ using ⟨a, b⟩
    · exact Eventually.of_forall fun θ h' => absurd h' h
  obtain ⟨Θ, hΘ⟩ := ((hall.and ((hU1 _ (Nat.one_le_iff_ne_zero.mpr hD0)).eventually_lt_atBot
    (M - B + S))).and (eventually_ge_atTop 0)).exists_forall_of_atTop
  refine ⟨max Θ 0, le_max_right _ _, fun θ hθ φ hφ => ?_⟩
  obtain ⟨⟨h1, h2⟩, h3⟩ := hΘ θ ((le_max_left _ _).trans hθ)
  rw [logLik_split]
  have hn (g) : chi (law θ) (d.count g) (d.hazard φ g) ≤ 0 := by
    by_cases h : 1 ≤ d.count g
    · exact ((h1 g h).2 _ (hazard_pos_of_count d φ (by omega))).trans (h1 g h).1
    · rw [show d.count g = 0 by omega]; exact chi_zero_le (hF θ h3) (hazard_nonneg d φ g)
  have hs : ∑ g, chi (law θ) (d.count g) (d.hazard φ g) ≤ U (d.count g₀) θ := by
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ g₀)]
    have a := (h1 g₀ (Nat.one_le_iff_ne_zero.mpr hD0)).2 _ (hazard_pos_of_count d φ hD0)
    have b := Finset.sum_nonpos (s := Finset.univ.erase g₀) fun g _ => hn g
    linarith
  have := hB φ hφ
  unfold gathered at this
  linarith

/-- A best answer over each bounded range, and a likelihood that falls without end beyond, give a best
answer over all variances. -/
lemma best_of_falls {law : ℝ → Measure ℝ}
    (hb : ∀ Θ, 0 ≤ Θ → ∃ φ ∈ d.range, ∃ θ ∈ Icc 0 Θ, ∀ φ' ∈ d.range, ∀ θ' ∈ Icc 0 Θ,
      d.logLik φ' (law θ') ≤ d.logLik φ (law θ))
    (hf : ∀ M, ∃ Θ, 0 ≤ Θ ∧ ∀ θ, Θ ≤ θ → ∀ φ ∈ d.range, d.logLik φ (law θ) < M) :
    ∃ φ ∈ d.range, ∃ θ, 0 ≤ θ ∧ ∀ φ' ∈ d.range, ∀ θ', 0 ≤ θ' →
      d.logLik φ' (law θ') ≤ d.logLik φ (law θ) := by
  obtain ⟨φ₀, hφ₀⟩ : ∃ φ₀ : κ → ℝ, φ₀ ∈ d.range := ⟨fun _ => 1, fun _ _ => one_pos⟩
  obtain ⟨Θ, hΘ, h1⟩ := hf (d.logLik φ₀ (law 0))
  obtain ⟨φ, hφ, θ, hθ, h2⟩ := hb Θ hΘ
  refine ⟨φ, hφ, θ, hθ.1, fun φ' hφ' θ' hθ' => ?_⟩
  rcases le_total θ' Θ with h | h
  · exact h2 φ' hφ' θ' ⟨hθ', h⟩
  · exact (h1 θ' h φ' hφ').le.trans (h2 φ₀ hφ₀ 0 ⟨le_rfl, hΘ⟩)

lemma gamma_flattens : Flattens gammaLaw := by
  intro D hD
  refine ⟨fun θ => log (D.factorial / θ), ?_, ?_⟩
  · refine tendsto_log_nhdsNE_zero.comp (tendsto_nhdsWithin_iff.mpr
      ⟨tendsto_id.const_div_atTop _, ?_⟩) |>.congr fun _ => rfl
    filter_upwards [eventually_gt_atTop 0] with θ hθ
    simp only [mem_compl_iff, mem_singleton_iff, id]; positivity
  · filter_upwards [eventually_ge_atTop 1] with θ hθ H hH
    have h0 : 0 < θ := by linarith
    have hF := gammaLaw_isFrailty h0.le
    have e : chi (gammaLaw θ) D H = log (mass (gammaLaw θ) D H * H ^ D) := by
      rw [chi, psi, log_mul (hF.mass_pos D hH).ne' (by positivity), log_pow]
    rw [e]
    refine log_le_log (mul_pos (hF.mass_pos D hH) (by positivity)) ?_
    rw [mass_gamma_form h0.le D hH.le]
    have a1 : exp (-(H * logRatio (θ * H))) ≤ 1 := by
      rw [exp_le_one_iff, show H * logRatio (θ * H) = log (1 + θ * H) / θ by
        rw [← logRatio_mul]; field_simp]
      have := log_nonneg (show 1 ≤ 1 + θ * H by nlinarith)
      have : 0 ≤ log (1 + θ * H) / θ := by positivity
      linarith
    have a2 : ∏ k ∈ Finset.range D, (1 + (k : ℝ) * θ) ≤ D.factorial * θ ^ D / θ := by
      rw [le_div_iff₀ h0]
      have : ∀ n : ℕ, (∏ k ∈ Finset.range (n + 1), (1 + (k : ℝ) * θ)) ≤ (n + 1).factorial * θ ^ n := by
        intro n
        induction n with
        | zero => simp
        | succ n ih =>
          rw [Finset.prod_range_succ, Nat.factorial_succ (n + 1), pow_succ]
          have h1 : 1 + ((n + 1 : ℕ) : ℝ) * θ ≤ ((n + 1 + 1 : ℕ) : ℝ) * θ := by push_cast; nlinarith
          calc _ ≤ ((n + 1).factorial * θ ^ n) * (((n + 1 + 1 : ℕ) : ℝ) * θ) := by gcongr
            _ = _ := by push_cast; ring
      obtain ⟨n, rfl⟩ : ∃ n, D = n + 1 := ⟨D - 1, by omega⟩
      rw [pow_succ, ← mul_assoc]
      exact mul_le_mul_of_nonneg_right (this n) h0.le
    have a3 : ((1 + θ * H) ^ D)⁻¹ * H ^ D ≤ (θ ^ D)⁻¹ := by
      rw [inv_mul_le_iff₀ (by positivity), ← div_eq_mul_inv, le_div_iff₀ (by positivity), ← mul_pow]
      exact pow_le_pow_left₀ (by positivity) (by nlinarith) D
    calc _ = (∏ k ∈ Finset.range D, (1 + (k : ℝ) * θ)) * (((1 + θ * H) ^ D)⁻¹ * H ^ D) *
          exp (-(H * logRatio (θ * H))) := by ring
      _ ≤ (D.factorial * θ ^ D / θ) * (θ ^ D)⁻¹ * 1 := by
          have : 0 ≤ ∏ k ∈ Finset.range D, (1 + (k : ℝ) * θ) :=
            Finset.prod_nonneg fun k _ => by positivity
          gcongr
      _ = _ := by field_simp

/-- **Theorem 3** of `frailty.rst` for the gamma. If no direction separates and none is gathering,
there is a best answer over all parameters and all variances `θ ≥ 0`. -/
theorem gamma_best [Nonempty F] (hs : d.Spans) (hn : ∀ v, ¬ d.Separates v) (hg : ∀ v, ¬ d.Gathers v) :
    ∃ φ ∈ d.range, ∃ θ, 0 ≤ θ ∧ ∀ φ' ∈ d.range, ∀ θ', 0 ≤ θ' →
      d.logLik φ' (gammaLaw θ') ≤ d.logLik φ (gammaLaw θ) :=
  best_of_falls d (fun Θ hΘ => gamma_best_bounded d hs hn isCompact_Icc ⟨0, le_rfl, hΘ⟩ fun _ h => h.1)
    (logLik_falls d hg (fun _ h => gammaLaw_isFrailty h) gamma_flattens)

lemma integral_exp_neg_abs' : Integrable (fun x : ℝ => exp (-|x|)) ∧ ∫ x : ℝ, exp (-|x|) = 2 := by
  have h : ∫ x : ℝ, exp (-|x|) = 2 := by
    rw [integral_comp_abs (f := fun x : ℝ => exp (-x)), integral_exp_neg_Ioi_zero, mul_one]
  refine ⟨?_, h⟩
  by_contra hn
  rw [integral_undef hn] at h
  norm_num at h

lemma lognormal_flattens : Flattens lognormalLaw := by
  intro D hD
  refine ⟨fun θ => log (2 * (D + 1).factorial / √(2 * π * θ)), ?_, ?_⟩
  · refine tendsto_log_nhdsNE_zero.comp (tendsto_nhdsWithin_iff.mpr
      ⟨(tendsto_sqrt_atTop.comp (tendsto_id.const_mul_atTop (by positivity))).const_div_atTop _, ?_⟩)
      |>.congr fun _ => rfl
    filter_upwards [eventually_gt_atTop 0] with θ hθ
    simp only [mem_compl_iff, mem_singleton_iff, Function.comp, id]; positivity
  · filter_upwards [eventually_gt_atTop 0] with θ h0 H hH
    have hF := lognormalLaw_isFrailty θ
    have hv : θ.toNNReal ≠ 0 := by simpa using h0
    rw [← exp_le_exp, exp_log (by positivity), exp_chi hF D hH, lognormalLaw,
      integral_map (by fun_prop) (by fun_prop), integral_gaussianReal_eq_integral_smul hv]
    have b (w : ℝ) : gaussianPDFReal 0 θ.toNNReal w • ((exp w * H) ^ D * exp (-(exp w * H))) ≤
        (√(2 * π * θ))⁻¹ * ((D + 1).factorial * exp (-|w + log H|)) := by
      have p1 : gaussianPDFReal 0 θ.toNNReal w ≤ (√(2 * π * θ))⁻¹ := by
        rw [gaussianPDFReal, Real.coe_toNNReal _ h0.le]
        refine mul_le_of_le_one_right (by positivity) (exp_le_one_iff.mpr ?_)
        rw [neg_div]
        have : 0 ≤ (w - 0) ^ 2 / (2 * θ) := by positivity
        linarith
      have hz : 0 < exp w * H := by positivity
      have hl : exp w * H = exp (w + log H) := by rw [exp_add, exp_log hH]
      have p2 : (exp w * H) ^ D * exp (-(exp w * H)) ≤ (D + 1).factorial * exp (-|w + log H|) := by
        rcases abs_cases (w + log H) with ⟨h, -⟩ | ⟨h, -⟩ <;> rw [h]
        · have := pow_exp_le_down one_pos le_rfl hz D
          rw [rpow_neg_one] at this
          rwa [exp_neg (w + log H), ← hl]
        · have := pow_exp_le_up one_pos le_rfl hz hD
          rw [rpow_one] at this
          rwa [neg_neg, ← hl]
      rw [smul_eq_mul]
      have := gaussianPDFReal_nonneg 0 θ.toNNReal w
      gcongr
    obtain ⟨i1, i2⟩ := integral_exp_neg_abs'
    have i3 : Integrable fun w : ℝ => (√(2 * π * θ))⁻¹ * ((D + 1).factorial * exp (-|w + log H|)) :=
      ((i1.comp_add_right (log H)).const_mul _).const_mul _
    refine (integral_mono_of_nonneg (ae_of_all _ fun w => ?_) i3 (ae_of_all _ b)).trans_eq ?_
    · have := gaussianPDFReal_nonneg 0 θ.toNNReal w
      simp only [Pi.zero_apply, smul_eq_mul]; positivity
    · rw [integral_const_mul, integral_const_mul, integral_add_right_eq_self (fun w : ℝ => exp (-|w|)), i2]
      ring

/-- **Theorem 3** of `frailty.rst` for the lognormal. If no direction separates and none is gathering,
there is a best answer over all parameters and all variances `θ ≥ 0`. -/
theorem lognormal_best [Nonempty F] (hs : d.Spans) (hn : ∀ v, ¬ d.Separates v)
    (hg : ∀ v, ¬ d.Gathers v) :
    ∃ φ ∈ d.range, ∃ θ, 0 ≤ θ ∧ ∀ φ' ∈ d.range, ∀ θ', 0 ≤ θ' →
      d.logLik φ' (lognormalLaw θ') ≤ d.logLik φ (lognormalLaw θ) :=
  best_of_falls d (fun Θ hΘ => lognormal_best_bounded d hs hn isCompact_Icc ⟨0, le_rfl, hΘ⟩ fun _ h => h.1)
    (logLik_falls d hg (fun θ _ => lognormalLaw_isFrailty θ) lognormal_flattens)

#print axioms gamma_best
#print axioms lognormal_best
#print axioms limit_system
#print axioms gathered_bounded

end Surpyval.FrailtyEnd
