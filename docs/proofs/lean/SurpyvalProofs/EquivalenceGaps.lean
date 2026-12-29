import SurpyvalProofs.EquivalenceService

/-!
# The effective age at an exponential rate, as the number of the rate moves

`docs/proofs/equivalence_ageing.rst`, Lemma 2. An item's history is the list of its gaps, the times between its services, the last one still open. At the rate `e^(b σ)`, `σ` the time since the last service, a gap `g` adds `(e^(b g) - 1) / b` to the effective age.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.EquivalenceGaps

open Surpyval.EquivalenceService

/-- The effective age `v(b)` of a history. -/
noncomputable def effAge (g : List ℝ) (b : ℝ) : ℝ := (g.map fun x => piece 0 x b).sum

/-- The formula of the page. -/
lemma effAge_eq (g : List ℝ) {b : ℝ} (hb : b ≠ 0) : effAge g b = (g.map fun x => (exp (b * x) - 1) / b).sum := by
  unfold effAge; congr 1; refine List.map_congr_left fun x _ => ?_
  rw [piece_eq hb, mul_zero, exp_zero]

lemma effAge_zero (g : List ℝ) : effAge g 0 = g.sum := by
  unfold effAge; simp [piece_zero]

lemma effAge_pos {g : List ℝ} (h0 : g ≠ []) (hg : ∀ x ∈ g, 0 < x) (b : ℝ) : 0 < effAge g b := by
  refine List.sum_pos _ (fun y hy => ?_) (by simpa using h0)
  obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hy
  exact piece_pos (hg x hx) b

lemma smooth_effAge (g : List ℝ) : ContDiff ℝ 2 (effAge g) := by
  induction g with
  | nil =>
    have : effAge [] = fun _ => (0 : ℝ) := by funext b; simp [effAge]
    rw [this]; exact contDiff_const
  | cons x g ih =>
    have : effAge (x :: g) = fun b => piece 0 x b + effAge g b := by funext b; simp [effAge]
    rw [this]
    refine ContDiff.add ?_ ih
    exact ContDiff.parametric_intervalIntegral (f := fun p : ℝ × ℝ => exp (p.1 * p.2)) (by fun_prop)

/-- Up to a longer `b` the effective age grows by at most the factor `e^(m (c - b))`, `m` the longest gap, and never falls. -/
lemma effAge_moves {g : List ℝ} (hg : ∀ x ∈ g, 0 < x) {m : ℝ} (hm : ∀ x ∈ g, x ≤ m) {b c : ℝ} (hbc : b ≤ c) :
    effAge g b ≤ effAge g c ∧ effAge g c ≤ exp (m * (c - b)) * effAge g b := by
  induction g with
  | nil => simp [effAge]
  | cons x g ih =>
    obtain ⟨h1, h2⟩ := ih (fun y hy => hg y (List.mem_cons_of_mem _ hy)) fun y hy => hm y (List.mem_cons_of_mem _ hy)
    have hx := hg x (List.mem_cons_self ..)
    have hxm := hm x (List.mem_cons_self ..)
    have e : ∀ b, effAge (x :: g) b = piece 0 x b + effAge g b := fun b => by simp [effAge]
    have h3 : piece 0 x b ≤ piece 0 x c := intervalIntegral.integral_mono_on hx.le (ii b 0 x) (ii c 0 x) fun y hy => exp_le_exp.2 (mul_le_mul_of_nonneg_right hbc hy.1)
    have h4 : piece 0 x c ≤ exp (m * (c - b)) * piece 0 x b := by
      rw [piece, piece, ← intervalIntegral.integral_const_mul]
      refine intervalIntegral.integral_mono_on hx.le (ii c 0 x) ((ii b 0 x).const_mul _) fun y hy => ?_
      rw [← exp_add, exp_le_exp]
      have := mul_le_mul_of_nonneg_right (hy.2.trans hxm) (sub_nonneg.2 hbc); linarith
    rw [e, e, mul_add]
    exact ⟨add_le_add h3 h1, add_le_add h4 h2⟩

/-- `log v` bends up: Hölder's inequality. -/
lemma log_effAge_convex {g : List ℝ} (h0 : g ≠ []) (hg : ∀ x ∈ g, 0 < x) : ConvexOn ℝ univ fun b => log (effAge g b) := by
  refine ⟨convex_univ, fun b _ c _ s t hs ht hst => ?_⟩
  have pb := effAge_pos h0 hg b
  have pc := effAge_pos h0 hg c
  have key : ∀ l : List ℝ, (∀ x ∈ l, 0 < x) → effAge l (s * b + t * c) ≤ effAge g b ^ s * effAge g c ^ t * (s * (effAge l b / effAge g b) + t * (effAge l c / effAge g c)) := fun l => by
    induction l with
    | nil => intro _; simp [effAge]
    | cons x l ih =>
      intro hl
      have h1 := ih fun y hy => hl y (List.mem_cons_of_mem _ hy)
      have hx := hl x (List.mem_cons_self ..)
      have e : ∀ b, effAge (x :: l) b = piece 0 x b + effAge l b := fun b => by simp [effAge]
      have h2 : piece 0 x (s * b + t * c) ≤ effAge g b ^ s * effAge g c ^ t * (s * (piece 0 x b / effAge g b) + t * (piece 0 x c / effAge g c)) := by
        have e2 : effAge g b ^ s * effAge g c ^ t * (s * (piece 0 x b / effAge g b) + t * (piece 0 x c / effAge g c)) =
            ∫ y in (0 : ℝ)..x, (effAge g b ^ s * effAge g c ^ t * s / effAge g b * exp (b * y) + effAge g b ^ s * effAge g c ^ t * t / effAge g c * exp (c * y)) := by
          rw [intervalIntegral.integral_add ((ii b 0 x).const_mul _) ((ii c 0 x).const_mul _), intervalIntegral.integral_const_mul, intervalIntegral.integral_const_mul, piece, piece]; ring
        rw [e2]
        refine intervalIntegral.integral_mono_on hx.le (ii _ 0 x) (((ii b 0 x).const_mul _).add ((ii c 0 x).const_mul _)) fun y _ => ?_
        have h3 := geom_mean_le_arith_mean2_weighted hs ht (div_pos (exp_pos (b * y)) pb).le (div_pos (exp_pos (c * y)) pc).le hst
        rw [div_rpow (exp_pos _).le pb.le, div_rpow (exp_pos _).le pc.le, ← exp_mul, ← exp_mul] at h3
        have h4 := mul_le_mul_of_nonneg_left h3 (mul_pos (rpow_pos_of_pos pb s) (rpow_pos_of_pos pc t)).le
        have p1 := (rpow_pos_of_pos pb s).ne'
        have p2 := (rpow_pos_of_pos pc t).ne'
        calc exp ((s * b + t * c) * y) = exp (b * y * s) * exp (c * y * t) := by rw [← exp_add]; congr 1; ring
          _ = effAge g b ^ s * effAge g c ^ t * (exp (b * y * s) / effAge g b ^ s * (exp (c * y * t) / effAge g c ^ t)) := by field_simp
          _ ≤ _ := h4
          _ = _ := by ring
      rw [e, e, e]
      refine (add_le_add h2 h1).trans (le_of_eq ?_)
      ring
  have h := key g hg
  rw [div_self pb.ne', div_self pc.ne', mul_one, mul_one, hst, mul_one] at h
  simp only [smul_eq_mul]
  have h5 := log_le_log (effAge_pos h0 hg _) h
  rwa [log_mul (rpow_pos_of_pos pb s).ne' (rpow_pos_of_pos pc t).ne', log_rpow pb, log_rpow pc] at h5

/-- What is left of the `x` below `m` far out. -/
lemma far_sum {g : List ℝ} {m : ℝ} (hg : ∀ x ∈ g, 0 < x) (hm : ∀ x ∈ g, x ≤ m) (hm0 : 0 < m) :
    Tendsto (fun b : ℝ => (g.map fun x => (exp (b * x) - 1) / exp (b * m)).sum) atTop (𝓝 (g.count m)) := by
  classical
  induction g with
  | nil => simp
  | cons x g ih =>
    have h1 := ih (fun y hy => hg y (List.mem_cons_of_mem _ hy)) fun y hy => hm y (List.mem_cons_of_mem _ hy)
    have hx := hm x (List.mem_cons_self ..)
    have h0 : Tendsto (fun b : ℝ => exp (-(b * m))) atTop (𝓝 0) := tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.atTop_mul_const hm0)
    have h2 : Tendsto (fun b : ℝ => (exp (b * x) - 1) / exp (b * m)) atTop (𝓝 (if x = m then 1 else 0)) := by
      have e : (fun b : ℝ => (exp (b * x) - 1) / exp (b * m)) = fun b => exp (-(b * (m - x))) - exp (-(b * m)) := by
        funext b; rw [sub_div, ← exp_sub, one_div, ← exp_neg]; congr 2; ring
      rw [e]
      split_ifs with h
      · subst h; simpa using h0.const_sub 1
      · have : 0 < m - x := sub_pos.2 (lt_of_le_of_ne hx h)
        simpa using (tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.atTop_mul_const this)).sub h0
    have h3 := h2.add h1
    have e : ((x :: g).count m : ℝ) = (if x = m then 1 else 0) + g.count m := by
      rw [List.count_cons]; by_cases h : x = m <;> simp [h, add_comm]
    rw [e]; simpa using h3

/-- **Lemma 2** of equivalence_ageing.rst. `y(b)`, the log of the effective age, bends up; its slope is between 0 and the longest gap `m`; with `M` gaps of that length it is `b m - log b + log M` as `b → ∞`, and with `K` gaps in all `-log |b| + log K` as `b → -∞`, but for something that goes to 0. -/
theorem service_age_bends_up {g : List ℝ} (hg : ∀ x ∈ g, 0 < x) {m : ℝ} (hm : m ∈ g) (hmax : ∀ x ∈ g, x ≤ m) :
    let y := fun b => log (effAge g b)
    ConvexOn ℝ univ y ∧ (∀ b, DifferentiableAt ℝ y b ∧ deriv y b ∈ Icc 0 m) ∧
      Tendsto (fun b => y b - (b * m - log b + log (g.count m))) atTop (𝓝 0) ∧ Tendsto (fun b => y b - (-log |b| + log g.length)) atBot (𝓝 0) := by
  classical
  intro y
  have h0 : g ≠ [] := List.ne_nil_of_mem hm
  have pos := effAge_pos h0 hg
  have m0 := hg m hm
  have conv := log_effAge_convex h0 hg
  have dif : ∀ b, DifferentiableAt ℝ y b := fun b => ((smooth_effAge g).differentiable (by norm_num) b).log (pos b).ne'
  have move : ∀ {b c}, b ≤ c → y b ≤ y c ∧ y c ≤ y b + m * (c - b) := fun {b c} h => by
    obtain ⟨h1, h2⟩ := effAge_moves hg hmax h
    refine ⟨log_le_log (pos b) h1, ?_⟩
    have := log_le_log (pos c) h2
    rwa [log_mul (exp_pos _).ne' (pos b).ne', log_exp, add_comm] at this
  refine ⟨conv, fun b => ⟨dif b, ?_, ?_⟩, ?_, ?_⟩
  · exact (monotone_iff_forall_lt.2 fun b c h => (move h.le).1 : Monotone y).deriv_nonneg
  · have h1 := (dif b).hasDerivAt.tendsto_slope_zero_right
    refine le_of_tendsto h1 ?_
    filter_upwards [self_mem_nhdsWithin] with t ht
    have ht : 0 < t := ht
    have := (move (by linarith : b ≤ b + t)).2
    rw [smul_eq_mul, inv_mul_le_iff₀ ht]; linarith
  · have cM : (0 : ℝ) < g.count m := by exact_mod_cast List.count_pos_iff.2 hm
    have h1 := ((far_sum hg hmax m0).log cM.ne').sub_const (log (g.count m))
    rw [sub_self] at h1
    refine h1.congr' ?_
    filter_upwards [eventually_gt_atTop 0] with b hb
    have e : effAge g b = exp (b * m) / b * (g.map fun x => (exp (b * x) - 1) / exp (b * m)).sum := by
      rw [effAge_eq g hb.ne', ← List.sum_map_mul_left]; congr 1
      refine List.map_congr_left fun x _ => ?_
      have := (exp_pos (b * m)).ne'; field_simp
    have p : 0 < (g.map fun x => (exp (b * x) - 1) / exp (b * m)).sum := by
      have := pos b; rw [e] at this; exact (pos_iff_pos_of_mul_pos this).1 (by positivity)
    simp only [y]
    rw [e, log_mul (by positivity) p.ne', log_div (exp_pos _).ne' hb.ne', log_exp]; ring
  · have cK : (0 : ℝ) < g.length := by exact_mod_cast List.length_pos_iff.2 h0
    have low : Tendsto (fun b : ℝ => (g.map fun x => 1 - exp (b * x)).sum) atBot (𝓝 g.length) := by
      clear cK pos conv dif move hmax hm h0
      induction g with
      | nil => simp
      | cons x g ih =>
        have h1 := ih fun y hy => hg y (List.mem_cons_of_mem _ hy)
        have h2 : Tendsto (fun b : ℝ => 1 - exp (b * x)) atBot (𝓝 1) := by
          simpa using (tendsto_exp_atBot.comp (tendsto_id.atBot_mul_const (hg x (List.mem_cons_self ..)))).const_sub 1
        have h3 := h2.add h1
        rw [add_comm] at h3; simpa [add_comm] using h3
    have h1 := (low.log cK.ne').sub_const (log g.length)
    rw [sub_self] at h1
    refine h1.congr' ?_
    filter_upwards [eventually_lt_atBot 0] with b hb
    have e : effAge g b = 1 / |b| * (g.map fun x => 1 - exp (b * x)).sum := by
      rw [effAge_eq g hb.ne, ← List.sum_map_mul_left, abs_of_neg hb]; congr 1
      refine List.map_congr_left fun x _ => ?_
      have := hb.ne; field_simp; ring
    have ab : 0 < |b| := abs_pos.2 hb.ne
    have p : 0 < (g.map fun x => 1 - exp (b * x)).sum := by
      have := pos b; rw [e] at this; exact (pos_iff_pos_of_mul_pos this).1 (by positivity)
    simp only [y]
    rw [e, log_mul (by positivity) p.ne', one_div, log_inv]; ring

end Surpyval.EquivalenceGaps

#print axioms Surpyval.EquivalenceGaps.service_age_bends_up
