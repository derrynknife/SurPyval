import SurpyvalProofs.DegradationGammaExists

/-!
# The gamma process: there is a best answer

The second half of Theorem 1 of `degradation_joint.rst`, and the theorem whole.
-/

open Filter Topology Set Matrix Real ProbabilityTheory

namespace Surpyval.DegradationGammaBest

open Surpyval.DegradationGammaShape Surpyval.DegradationGammaChance Surpyval.DegradationWiener Surpyval.DegradationGamma
open Surpyval.DegradationWienerExists Surpyval.DegradationInequalities Surpyval.DegradationGammaExists

variable {ι : Type*} [Fintype ι] {q : ℕ} {y t : ι → ℝ} {z : ι → Fin q → ℝ} {d : ℝ}

/-- What a bound of the cost says of its parts. -/
lemma parts_bounded (ht : ∀ j, 0 < t j) (hA : ∃ j, 0 < y j) (hd : 0 < d) {α β : ℝ} (hα : 0 < α) (hβ : 0 < β)
    (g : Fin q → ℝ) {M c : ℝ} (hM : -gammaLogLik y t z d α β g < M)
    (hc : c ≤ ∑ j ∈ above y, rho (log (shape t z α g j))) :
    let B := M - (∑ j ∈ above y, log (y j)) - c
    allShape y t z α g * entropy (above y) (fun j => shape t z α g j / allShape y t z α g) (fun j => y j / allRise y) ≤ B
      ∧ allShape y t z α g * bend (β * allRise y / allShape y t z α g) ≤ B
      ∧ ∀ j ∈ zeros y, -log (chance (shape t z α g j) (β * d)) ≤ B := by
  intro B
  have hK := allShape_pos (z := z) ht hα hA g
  obtain ⟨h1, h2, h3, -⟩ := gamma_parts_nonneg (z := z) ht hA hd hα hβ g
  have hp := gamma_in_parts (z := z) ht hA hd hα hβ g
  have a1 := mul_nonneg hK.le h1
  have a2 := mul_nonneg hK.le h2
  have a3 : 0 ≤ ∑ j ∈ zeros y, -log (chance (shape t z α g j) (β * d)) := Finset.sum_nonneg fun j _ => h3 j
  have e : ∑ j ∈ zeros y, -log (chance (shape t z α g j) (β * d))
      = -∑ j ∈ zeros y, log (chance (shape t z α g j) (β * d)) := Finset.sum_neg_distrib _
  refine ⟨by simp only [B]; linarith, by simp only [B]; linarith, fun j hj => ?_⟩
  have := Finset.single_le_sum (f := fun j => -log (chance (shape t z α g j) (β * d))) (fun j _ => h3 j) hj
  simp only [B]
  linarith

lemma shape_le_all (ht : ∀ j, 0 < t j) {α : ℝ} (hα : 0 < α) (g : Fin q → ℝ) {j : ι} (hj : 0 < y j) :
    shape t z α g j ≤ allShape y t z α g :=
  Finset.single_le_sum (f := fun j => shape t z α g j) (fun j _ => (shape_pos ht hα g j).le) (mem_above.2 hj)

omit [Fintype ι] in
lemma log_shape (ht : ∀ j, 0 < t j) (a : ℝ) (g : Fin q → ℝ) (j : ι) :
    log (shape t z (exp a) g j) = log (t j) + lineAt z j (a, g) := by
  unfold shape onClock
  rw [log_mul (exp_pos _).ne' (mul_pos (ht j) (exp_pos _)).ne', log_mul (ht j).ne' (exp_pos _).ne', log_exp, log_exp,
    lineAt_apply]
  ring

/-- *Case 2 of the page.* Where the cost is bounded, the shapes of the increments above 0 are too, if the data are not
noise-free. -/
lemma allShape_bounded (ht : ∀ j, 0 < t j) (hA : ∃ j, 0 < y j) (hd : 0 < d) (hn : ¬NoiseFree y t z d)
    (U : Ultrafilter (ℝ × ℝ × (Fin q → ℝ))) {M : ℝ} (hM : ∀ᶠ p in (U : Filter _), gammaCost y t z d p < M) :
    ∃ C, ∀ᶠ p : ℝ × ℝ × (Fin q → ℝ) in (U : Filter _), allShape y t z (exp p.1) p.2.2 ≤ C := by
  by_contra hcon
  push Not at hcon
  refine hn ?_
  have hY := allRise_pos hA
  set K : ℝ × ℝ × (Fin q → ℝ) → ℝ := fun p => allShape y t z (exp p.1) p.2.2 with hKdef
  have hK : ∀ p, 0 < K p := fun p => allShape_pos ht (exp_pos _) hA _
  have hKtop : Tendsto K U atTop := by
    refine tendsto_atTop.2 fun C => ?_
    exact (hcon C).mono fun p hp => hp.le
  let n : ℝ := (above y).card
  let e : ℝ × ℝ × (Fin q → ℝ) → ℝ := fun p => (M - (∑ j ∈ above y, log (y j)) + n / 2 * log (K p)) / K p
  have he : Tendsto e U (𝓝 0) := by
    have h1 : Tendsto (fun x : ℝ => log x / x) atTop (𝓝 0) := isLittleO_log_id_atTop.tendsto_div_nhds_zero
    have h2 := ((tendsto_const_nhds (x := M - ∑ j ∈ above y, log (y j))).div_atTop hKtop).add
      ((h1.comp hKtop).const_mul (n / 2))
    rw [mul_zero, add_zero] at h2
    refine h2.congr fun p => ?_
    simp only [e, Function.comp]
    have := (hK p).ne'
    field_simp
  let r : ℝ × ℝ × (Fin q → ℝ) → ℝ := fun p => exp p.2.1 * allRise y / K p
  have hr : ∀ p, 0 < r p := fun p => div_pos (mul_pos (exp_pos _) hY) (hK p)
  let D : ℝ × ℝ × (Fin q → ℝ) → ℝ := fun p =>
    entropy (above y) (fun j => shape t z (exp p.1) p.2.2 j / K p) (fun j => y j / allRise y)
  have hbound : ∀ᶠ p in (U : Filter _), D p ≤ e p ∧ bend (r p) ≤ e p ∧
      ∀ j ∈ zeros y, -log (chance (shape t z (exp p.1) p.2.2 j) (exp p.2.1 * d)) ≤ K p * e p := by
    filter_upwards [hM] with p hp
    have hc : -(n / 2 * log (K p)) ≤ ∑ j ∈ above y, rho (log (shape t z (exp p.1) p.2.2 j)) := by
      have : ∑ _j ∈ above y, -(log (K p) / 2) = -(n / 2 * log (K p)) := by
        rw [Finset.sum_const, nsmul_eq_mul]; ring
      rw [← this]
      refine Finset.sum_le_sum fun j hj => ?_
      have h1 := rho_ge_half (log (shape t z (exp p.1) p.2.2 j))
      have h2 := log_le_log (shape_pos (z := z) ht (exp_pos p.1) p.2.2 j)
        (shape_le_all (z := z) ht (exp_pos p.1) p.2.2 (mem_above.1 hj))
      have h3 : log (allShape y t z (exp p.1) p.2.2) = log (K p) := rfl
      linarith
    obtain ⟨h1, h2, h3⟩ := parts_bounded ht hA hd (exp_pos p.1) (exp_pos p.2.1) p.2.2 hp hc
    have hKe : K p * e p = M - (∑ j ∈ above y, log (y j)) - -(n / 2 * log (K p)) := by
      simp only [e]; rw [mul_div_cancel₀ _ (hK p).ne']; ring
    rw [← hKe] at h1 h2 h3
    exact ⟨le_of_mul_le_mul_left h1 (hK p), le_of_mul_le_mul_left h2 (hK p), h3⟩
  have hparts := fun p : ℝ × ℝ × (Fin q → ℝ) =>
    gamma_parts_nonneg (z := z) ht hA hd (exp_pos p.1) (exp_pos p.2.1) p.2.2
  have hD0 : Tendsto D U (𝓝 0) := squeeze_zero' (Eventually.of_forall fun p => (hparts p).1)
    (hbound.mono fun p hp => hp.1) he
  have hb0 : Tendsto (fun p => bend (r p)) U (𝓝 0) := squeeze_zero' (Eventually.of_forall fun p => (hparts p).2.1)
    (hbound.mono fun p hp => hp.2.1) he
  -- `r` tends to 1
  have hr1 : Tendsto r U (𝓝 1) := by
    have key : ∀ a b : ℝ, 0 < a → a < 1 → 1 < b → ∀ᶠ p in (U : Filter _), a < r p ∧ r p < b := by
      intro a b ha ha1 hb1
      have hm : 0 < min (bend a) (bend b) := lt_min (bend_pos ha ha1.ne) (bend_pos (by linarith) hb1.ne')
      filter_upwards [hb0.eventually_lt_const hm] with p hp
      constructor
      · by_contra h
        exact absurd (bend_far ha ha1 hb1 (hr p) (Or.inl (not_lt.1 h))) (not_le.2 hp)
      · by_contra h
        exact absurd (bend_far ha ha1 hb1 (hr p) (Or.inr (not_lt.1 h))) (not_le.2 hp)
    refine tendsto_order.2 ⟨fun a ha => ?_, fun b hb => ?_⟩
    · filter_upwards [key (max a (1 / 2)) 2 (by positivity) (max_lt ha (by norm_num)) (by norm_num)] with p hp
      exact (le_max_left _ _).trans_lt hp.1
    · filter_upwards [key (1 / 2) b (by norm_num) (by norm_num) hb] with p hp using hp.2
  -- the shares tend to those of the increments
  have hshare : ∀ j, 0 < y j → Tendsto (fun p : ℝ × ℝ × (Fin q → ℝ) => shape t z (exp p.1) p.2.2 j / K p) U (𝓝 (y j / allRise y)) := by
    have lim : ∀ j, ∃ l, 0 < y j → 0 ≤ l ∧ Tendsto (fun p : ℝ × ℝ × (Fin q → ℝ) => shape t z (exp p.1) p.2.2 j / K p) U (𝓝 l) := by
      intro j
      by_cases hj : 0 < y j
      · obtain ⟨l, hl, hle⟩ := (isCompact_Icc (a := (0 : ℝ)) (b := 1)).ultrafilter_le_nhds
          (U.map fun p : ℝ × ℝ × (Fin q → ℝ) => shape t z (exp p.1) p.2.2 j / K p) (by
            rw [le_principal_iff]
            refine Filter.mem_map.2 (univ_mem' fun p : ℝ × ℝ × (Fin q → ℝ) => ?_)
            exact ⟨(div_pos (shape_pos ht (exp_pos _) _ j) (hK p)).le,
              (div_le_one (hK p)).2 (shape_le_all ht (exp_pos _) _ hj)⟩)
        exact ⟨l, fun _ => ⟨hl.1, hle⟩⟩
      · exact ⟨0, fun h => absurd h hj⟩
    choose l hl using lim
    have hsum : ∑ j ∈ above y, l j = 1 := by
      have h1 : Tendsto (fun p : ℝ × ℝ × (Fin q → ℝ) => ∑ j ∈ above y, shape t z (exp p.1) p.2.2 j / K p) U (𝓝 (∑ j ∈ above y, l j)) :=
        tendsto_finsetSum _ fun j hj => (hl j (mem_above.1 hj)).2
      have h2 : (fun p : ℝ × ℝ × (Fin q → ℝ) => ∑ j ∈ above y, shape t z (exp p.1) p.2.2 j / K p) = fun _ => 1 :=
        funext fun p => shares_sum ht hA (exp_pos _) _
      rw [h2] at h1
      exact tendsto_nhds_unique h1 tendsto_const_nhds
    have hent : entropy (above y) l (fun j => y j / allRise y) = 0 := by
      refine tendsto_nhds_unique ?_ hD0
      refine tendsto_finsetSum _ fun j hj => ?_
      have hq : 0 < y j / allRise y := div_pos (mem_above.1 hj) hY
      have hc : Continuous fun x : ℝ => x * log (x / (y j / allRise y)) := by
        have := (continuous_mul_log.comp (continuous_id.div_const (y j / allRise y))).const_mul (y j / allRise y)
        refine this.congr fun x => ?_
        simp only [Function.comp, id]
        rw [← mul_assoc, mul_div_cancel₀ _ hq.ne']
      exact (hc.tendsto _).comp (hl j (mem_above.1 hj)).2
    have := entropy_zero (fun j hj => (hl j (mem_above.1 hj)).1)
      (fun j hj => div_pos (mem_above.1 hj) hY) (hsum.trans (rise_shares_sum hA).symm) hent
    intro j hj
    rw [← this j (mem_above.2 hj)]
    exact (hl j hj).2
  -- so the expected increments tend to what is seen
  have hmean : ∀ (p : ℝ × ℝ × (Fin q → ℝ)) (j : ι), exp (log (t j) + lineAt z j (p.1 - p.2.1, p.2.2)) = shape t z (exp p.1) p.2.2 j / exp p.2.1 := by
    intro p j
    have h1 : lineAt z j (p.1 - p.2.1, p.2.2) = lineAt z j (p.1, p.2.2) - p.2.1 := by simp only [lineAt_apply]; ring
    rw [h1, ← add_sub_assoc, ← log_shape ht, exp_sub, exp_log (shape_pos ht (exp_pos _) _ j)]
  have hratio : ∀ (p : ℝ × ℝ × (Fin q → ℝ)) (j : ι), shape t z (exp p.1) p.2.2 j / exp p.2.1
      = shape t z (exp p.1) p.2.2 j / K p * allRise y / r p := by
    intro p j
    have := (hK p).ne'
    simp only [r]
    field_simp
  have hup : ∀ j, 0 < y j → Tendsto (fun p : ℝ × ℝ × (Fin q → ℝ) => log (t j) + lineAt z j (p.1 - p.2.1, p.2.2)) U (𝓝 (log (y j))) := by
    intro j hj
    have h1 : Tendsto (fun p : ℝ × ℝ × (Fin q → ℝ) => shape t z (exp p.1) p.2.2 j / K p * allRise y / r p) U (𝓝 (y j)) := by
      have := ((hshare j hj).mul_const (allRise y)).div hr1 one_ne_zero
      rwa [div_mul_cancel₀ _ hY.ne', div_one] at this
    refine ((continuousAt_log hj.ne').tendsto.comp h1).congr fun p => ?_
    simp only [Function.comp]
    rw [← hratio, ← hmean, log_exp]
  have hlow : ∀ j, ¬0 < y j → ∀ ε > 0, ∀ᶠ p : ℝ × ℝ × (Fin q → ℝ) in (U : Filter _),
      log (t j) + lineAt z j (p.1 - p.2.1, p.2.2) ≤ log d + ε := by
    intro j hj ε hε
    by_contra hcon
    have hfar := Ultrafilter.eventually_not.2 hcon
    have hv1 : exp (-ε) < 1 := exp_lt_one_iff.2 (by linarith)
    have hb : 0 < bend (exp (-ε)) := bend_pos (exp_pos _) hv1.ne
    have hc : 0 < d * (1 / 2) / allRise y * bend (exp (-ε)) := by positivity
    obtain ⟨p, ⟨⟨h1, h2⟩, h3⟩, h4⟩ := (((hfar.and hbound).and (he.eventually_lt_const hc)).and
      (hr1.eventually_const_lt (by norm_num : (1 / 2 : ℝ) < 1))).exists
    have hk := shape_pos (z := z) ht (exp_pos p.1) p.2.2 j
    have hβ := exp_pos p.2.1
    -- the mean is above `d e^ε`
    have h5 : d * exp ε < shape t z (exp p.1) p.2.2 j / exp p.2.1 := by
      have e1 : d * exp ε = exp (log d + ε) := by rw [exp_add, exp_log hd]
      rw [← hmean, e1]
      exact exp_lt_exp.2 (not_le.1 h1)
    rw [lt_div_iff₀ hβ] at h5
    have h6 : exp p.2.1 * d / shape t z (exp p.1) p.2.2 j < exp (-ε) := by
      rw [div_lt_iff₀ hk, Real.exp_neg, ← div_eq_inv_mul, lt_div_iff₀ (exp_pos ε)]
      linarith
    have h7 : exp p.2.1 * d < shape t z (exp p.1) p.2.2 j :=
      (div_lt_one hk).1 (h6.trans hv1)
    have h8 := gamma_chance_small (mul_pos hβ hd) h7
    have h9 := h2.2.2 j (mem_zeros.2 hj)
    have h10 : bend (exp (-ε)) ≤ bend (exp p.2.1 * d / shape t z (exp p.1) p.2.2 j) := by
      have anti : AntitoneOn bend (Ioc 0 1) := by
        intro x hx x' hx' hxx
        unfold bend
        have h2 : log (x / x') ≤ x / x' - 1 := log_le_sub_one_of_pos (div_pos hx.1 hx'.1)
        rw [log_div hx.1.ne' hx'.1.ne'] at h2
        have h3 : x / x' - 1 ≤ x - x' := by
          rw [div_sub_one hx'.1.ne', div_le_iff₀ hx'.1]
          nlinarith [hx'.2]
        linarith
      exact anti ⟨div_pos (mul_pos hβ hd) hk, (h6.trans hv1).le⟩ ⟨exp_pos _, hv1.le⟩ h6.le
    have h11 : shape t z (exp p.1) p.2.2 j * bend (exp (-ε)) ≤ K p * e p := by
      refine le_trans ?_ h9
      refine le_trans (mul_le_mul_of_nonneg_left h10 hk.le) h8
    have h12 : K p * (d * (1 / 2) / allRise y) ≤ shape t z (exp p.1) p.2.2 j := by
      have : K p * (1 / 2) < exp p.2.1 * allRise y := by
        have := (lt_div_iff₀ (hK p)).1 h4
        linarith
      rw [← mul_div_assoc, div_le_iff₀ hY]
      nlinarith [mul_lt_mul_of_pos_left this hd, mul_lt_mul_of_pos_right h7 hY]
    have h13 : K p * (d * (1 / 2) / allRise y * bend (exp (-ε))) ≤ K p * e p := by
      rw [← mul_assoc]
      exact (mul_le_mul_of_nonneg_right h12 hb.le).trans h11
    exact absurd (le_of_mul_le_mul_left h13 (hK p)) (not_le.2 h3)
  refine noiseFree_of_nearly ht hd fun ε hε => ?_
  have h1 : ∀ᶠ p : ℝ × ℝ × (Fin q → ℝ) in (U : Filter _), ∀ j ∈ above y, |log (t j) + lineAt z j (p.1 - p.2.1, p.2.2) - log (y j)| ≤ ε := by
    refine (Finset.eventually_all _).2 fun j hj => ?_
    filter_upwards [(hup j (mem_above.1 hj)).eventually (Metric.closedBall_mem_nhds _ hε)] with p hp
    rwa [Real.dist_eq] at hp
  have h2 : ∀ᶠ p : ℝ × ℝ × (Fin q → ℝ) in (U : Filter _), ∀ j ∈ zeros y, log (t j) + lineAt z j (p.1 - p.2.1, p.2.2) ≤ log d + ε :=
    (Finset.eventually_all _).2 fun j hj => hlow j (mem_zeros.1 hj) ε hε
  obtain ⟨p, hp1, hp2⟩ := (h1.and h2).exists
  exact ⟨(p.1 - p.2.1, p.2.2), fun j hj => hp1 j (mem_above.2 hj), fun j hj => hp2 j (mem_zeros.2 hj)⟩

/-- *Case 1 of the page, and the whole.* Without a standstill, and not noise-free, every way out sends the cost to
infinity. -/
theorem gammaCost_far (ht : ∀ j, 0 < t j) (hA : ∃ j, 0 < y j) (hd : 0 < d) (hz : Spans z) (hn : ¬NoiseFree y t z d)
    (hs : ¬Standstill y z) : Tendsto (gammaCost y t z d) (cocompact _) atTop := by
  refine tendsto_iff_ultrafilter _ _ _ |>.2 fun U hU => ?_
  by_contra hnot
  rw [tendsto_atTop] at hnot
  push Not at hnot
  obtain ⟨M, hM⟩ := hnot
  obtain ⟨C, hC⟩ := allShape_bounded ht hA hd hn U hM
  have hY := allRise_pos hA
  -- the constants
  let c := ∑ _j ∈ above y, rho (log C)
  let B := max 0 (M - (∑ j ∈ above y, log (y j)) - c)
  let B' := max 0 (M - (∑ j ∈ above y, log (y j)) - (c - |rho (log C)|))
  have hB : 0 ≤ B := le_max_left _ _
  obtain ⟨L, hL⟩ := eventually_atBot.1 (gamma_rho_left.eventually (eventually_gt_atTop B'))
  let R := B / exp L
  have hR : 0 ≤ R := div_nonneg hB (exp_pos _).le
  let l₁ := -(R + 1) + L - log (allRise y)
  let l₂ := log (2 * (R + 1)) + log C - log (allRise y)
  obtain ⟨S, hS, hS'⟩ := shape_bounded_of_chance (exp l₂ * d) (by positivity) B
  obtain ⟨m, hm, hseen⟩ := clocks_seen (y := y) hz hs
  let T := ((∑ j ∈ above y, (|L| + |log C| + |log (t j)|)) + ∑ j ∈ zeros y, (|log S| + |log (t j)|)) / m
  -- the points with a cost below `M` stay in a ball
  have key : ∀ᶠ p in (U : Filter _), p ∈ Metric.closedBall (0 : ℝ × ℝ × (Fin q → ℝ)) (max T (|l₁| + |l₂|)) := by
    filter_upwards [hM, hC] with p hp hCp
    have hK := allShape_pos (z := z) ht (exp_pos p.1) hA p.2.2
    have hpos := fun j => shape_pos (z := z) ht (exp_pos p.1) p.2.2 j
    have hupper : ∀ j, 0 < y j → log (shape t z (exp p.1) p.2.2 j) ≤ log C := fun j hj =>
      log_le_log (hpos j) ((shape_le_all ht (exp_pos _) _ hj).trans hCp)
    have hrho : ∀ j ∈ above y, rho (log C) ≤ rho (log (shape t z (exp p.1) p.2.2 j)) := fun j hj =>
      gamma_rho_falls.antitone (hupper j (mem_above.1 hj))
    obtain ⟨h1, h2, h3⟩ := parts_bounded ht hA hd (exp_pos p.1) (exp_pos p.2.1) p.2.2 hp (Finset.sum_le_sum hrho)
    have hlower : ∀ j, 0 < y j → L ≤ log (shape t z (exp p.1) p.2.2 j) := by
      intro j hj
      by_contra hcon
      have h4 := hL _ (not_le.1 hcon).le
      have h5 : c - |rho (log C)| + rho (log (shape t z (exp p.1) p.2.2 j))
          ≤ ∑ j ∈ above y, rho (log (shape t z (exp p.1) p.2.2 j)) := by
        classical
        have hj' := mem_above.2 hj
        have e1 := Finset.sum_erase_add (above y) (fun j => rho (log (shape t z (exp p.1) p.2.2 j))) hj'
        have e2 := Finset.sum_erase_add (above y) (fun _ => rho (log C)) hj'
        have e3 := Finset.sum_le_sum fun i (hi : i ∈ (above y).erase j) => hrho i (Finset.mem_of_mem_erase hi)
        have := neg_abs_le (rho (log C))
        have e4 : c = ∑ _j ∈ above y, rho (log C) := rfl
        linarith [le_abs_self (rho (log C))]
      have hp' := gamma_in_parts (z := z) ht hA hd (exp_pos p.1) (exp_pos p.2.1) p.2.2
      obtain ⟨g1, g2, g3, -⟩ := gamma_parts_nonneg (z := z) ht hA hd (exp_pos p.1) (exp_pos p.2.1) p.2.2
      have a1 := mul_nonneg hK.le g1
      have a2 := mul_nonneg hK.le g2
      have a3 : ∑ j ∈ zeros y, log (chance (shape t z (exp p.1) p.2.2 j) (exp p.2.1 * d)) ≤ 0 :=
        Finset.sum_nonpos fun j _ => by linarith [g3 j]
      have a4 : gammaCost y t z d p = -gammaLogLik y t z d (exp p.1) (exp p.2.1) p.2.2 := rfl
      have a5 : M - (∑ j ∈ above y, log (y j)) - (c - |rho (log C)|) ≤ B' := le_max_right _ _
      linarith
    have hKL : exp L ≤ allShape y t z (exp p.1) p.2.2 := by
      obtain ⟨j, hj⟩ := hA
      refine le_trans ?_ (shape_le_all ht (exp_pos _) _ hj)
      rw [← exp_log (hpos j)]; exact exp_le_exp.2 (hlower j hj)
    -- the rate
    have hbend0 := (gamma_parts_nonneg (z := z) ht hA hd (exp_pos p.1) (exp_pos p.2.1) p.2.2).2.1
    have hbend : bend (exp p.2.1 * allRise y / allShape y t z (exp p.1) p.2.2) ≤ R := by
      rw [le_div_iff₀ (exp_pos L), mul_comm]
      exact (mul_le_mul_of_nonneg_right hKL hbend0).trans (h2.trans (le_max_right _ _))
    have hrate := log_bounded_of_bend (by positivity) hbend
    rw [log_div (by positivity) hK.ne', log_mul (exp_pos _).ne' hY.ne', log_exp] at hrate
    have hlK : L ≤ log (allShape y t z (exp p.1) p.2.2) := (le_log_iff_exp_le hK).2 hKL
    have hlK' := log_le_log hK hCp
    have hb1 : l₁ ≤ p.2.1 := by simp only [l₁]; linarith [hrate.1]
    have hb2 : p.2.1 ≤ l₂ := by simp only [l₂]; linarith [hrate.2]
    -- the shapes of the increments of 0
    have hzero : ∀ j ∈ zeros y, log (shape t z (exp p.1) p.2.2 j) ≤ log S := by
      intro j hj
      refine log_le_log (hpos j) ?_
      by_contra hcon
      have h4 := hS' _ (not_le.1 hcon).le
      have h5 : chance (shape t z (exp p.1) p.2.2 j) (exp p.2.1 * d) ≤ chance (shape t z (exp p.1) p.2.2 j) (exp l₂ * d) :=
        chance_mono (hpos j) (mul_le_mul_of_nonneg_right (exp_le_exp.2 hb2) hd.le)
      have h6 := log_le_log (chance_pos (hpos j) (by positivity)) h5
      have h7 := (h3 j hj).trans (le_max_right 0 _)
      have h8 : max 0 (M - (∑ j ∈ above y, log (y j)) - ∑ _j ∈ above y, rho (log C)) = B := rfl
      linarith
    -- the clock
    have hclock : ‖(p.1, p.2.2)‖ ≤ T := by
      rw [le_div_iff₀ hm, mul_comm]
      refine (hseen _).trans (add_le_add (Finset.sum_le_sum fun j hj => ?_) (Finset.sum_le_sum fun j hj => ?_))
      · have a := hlower j (mem_above.1 hj)
        have b := hupper j (mem_above.1 hj)
        rw [log_shape ht] at a b
        rw [abs_le]
        constructor <;> linarith [neg_abs_le L, le_abs_self L, neg_abs_le (log C), le_abs_self (log C),
          neg_abs_le (log (t j)), le_abs_self (log (t j)), abs_nonneg L, abs_nonneg (log C)]
      · have a := hzero j hj
        rw [log_shape ht] at a
        refine max_le ?_ (by positivity)
        linarith [le_abs_self (log S), neg_abs_le (log (t j))]
    rw [mem_closedBall_zero_iff]
    have n1 : |p.1| ≤ T := (norm_fst_le (p.1, p.2.2)).trans hclock
    have n2 : ‖p.2.2‖ ≤ T := (norm_snd_le (p.1, p.2.2)).trans hclock
    have n3 : |p.2.1| ≤ |l₁| + |l₂| := by
      rw [abs_le]
      constructor <;> linarith [neg_abs_le l₁, le_abs_self l₁, neg_abs_le l₂, le_abs_self l₂, abs_nonneg l₁, abs_nonneg l₂]
    rw [Prod.norm_def, Prod.norm_def]
    exact max_le (n1.trans (le_max_left _ _)) (max_le (n3.trans (le_max_right _ _)) (n2.trans (le_max_left _ _)))
  have hco : ∀ᶠ p in (U : Filter _), p ∉ Metric.closedBall (0 : ℝ × ℝ × (Fin q → ℝ)) (max T (|l₁| + |l₂|)) :=
    hU (isCompact_closedBall _ _).compl_mem_cocompact
  obtain ⟨p, h1, h2⟩ := (key.and hco).exists
  exact h2 h1

/-- **Theorem 1** of degradation_joint.rst. The gamma process has a best answer if and only if the data are not noise-free
and have no standstill. -/
theorem gamma_best_iff (ht : ∀ j, 0 < t j) (hA : ∃ j, 0 < y j) (hd : 0 < d) (hz : Spans z) :
    (∃ α β g, IsGammaBest y t z d α β g) ↔ ¬NoiseFree y t z d ∧ ¬Standstill y z := by
  constructor
  · intro hb
    refine ⟨fun hn => ?_, fun hs => gamma_none_if_standstill ht hd hs hb⟩
    obtain ⟨α, β, g, _, _, hb⟩ := hb
    obtain ⟨w₀, g', h⟩ := gamma_no_limit_if_noise_free (z := z) ht hA hd hn
    obtain ⟨β', h1, h2⟩ := ((h.eventually (eventually_gt_atTop (gammaLogLik y t z d α β g))).and
      (eventually_gt_atTop 0)).exists
    exact absurd (hb _ β' g' (by positivity) h2) (not_le.2 h1)
  · rintro ⟨hn, hs⟩
    obtain ⟨p, hp⟩ := (gammaCost_continuous (y := y) (z := z) ht hd).exists_forall_le (gammaCost_far ht hA hd hz hn hs)
    refine ⟨exp p.1, exp p.2.1, p.2.2, exp_pos _, exp_pos _, fun α β g hα hβ => ?_⟩
    have := hp (log α, log β, g)
    simp only [gammaCost, exp_log hα, exp_log hβ] at this
    linarith

end Surpyval.DegradationGammaBest

#print axioms Surpyval.DegradationGammaBest.gammaCost_far
#print axioms Surpyval.DegradationGammaBest.gamma_best_iff
