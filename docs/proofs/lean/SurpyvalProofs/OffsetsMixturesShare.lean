import SurpyvalProofs.GeneralBest

/-!
# When the best share is 1

Theorem 18 of `docs/proofs/offsets_mixtures.rst`, for any life. A share `p` in `(0, 1]` of the units can fail. `lf i θ` is the log
density of a failure of row `i` and `F i θ` in `(0, 1)` the chance of a unit of row `i` to have failed. (c) is for families whose
density is `exp (η₁ y - η₂ ψ(y) + c(y) - A(η))`, with groups that share one of the two numbers or both; `OffsetsMixturesShareLaws`
puts the Exponential, the Gamma and the LogNormal in.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.OffsetsMixturesShare

set_option linter.unusedSectionVars false

open GeneralBest

variable {ι Θ : Type*} [Fintype ι]

/-- The log-likelihood at the share `p` and the life `θ`. -/
noncomputable def shareLik (n : ι → ℝ) (dead : ι → Bool) (lf F : ι → Θ → ℝ) (p : ℝ) (θ : Θ) : ℝ :=
  ∑ i, n i * if dead i then log p + lf i θ else log (1 - p * F i θ)

/-- `w` of the page. -/
noncomputable def odds (F : ι → Θ → ℝ) (t : Θ) (i : ι) : ℝ := F i t / (1 - F i t)

/-- The weight of the failures. -/
noncomputable def deaths (n : ι → ℝ) (dead : ι → Bool) : ℝ := ∑ i, if dead i then n i else 0

variable {n : ι → ℝ} {dead : ι → Bool} {lf F : ι → Θ → ℝ}

/-- **Theorem 18 (a)** of offsets_mixtures.rst: if every unit failed the best share is 1, whatever the life. -/
theorem share_all_failed (hn : ∀ i, 0 < n i) (hall : ∀ i, dead i = true) (h1 : Nonempty ι) {p : ℝ} (hp : 0 < p) (hp1 : p < 1) (θ : Θ) :
    shareLik n dead lf F p θ < shareLik n dead lf F 1 θ := by
  obtain ⟨j⟩ := h1
  refine Finset.sum_lt_sum_of_nonempty ⟨j, Finset.mem_univ j⟩ fun i _ => ?_
  simp only [hall i, ite_true, log_one, zero_add]
  exact mul_lt_mul_of_pos_left (by linarith [log_neg hp hp1]) (hn i)

/-- **Theorem 18 (b)** of offsets_mixtures.rst: let `t` be the highest point of the life's own likelihood, on `T`. If the `n w` of the
running units sum to more than the count of the failures, a share below 1 is better than 1 with any life: no best share is 1. -/
theorem mixture_share_below_one {T : Set Θ} {t : Θ} (hF : ∀ i, 0 < F i t ∧ F i t < 1) (ht : Highest (shareLik n dead lf F 1) T t)
    (hw : deaths n dead < ∑ i, if dead i then 0 else n i * odds F t i) :
    ∃ p, 0 < p ∧ p < 1 ∧ ∀ θ ∈ T, shareLik n dead lf F 1 θ < shareLik n dead lf F p t := by
  have hd : HasDerivAt (fun p => shareLik n dead lf F p t) (deaths n dead - ∑ i, if dead i then 0 else n i * odds F t i) 1 := by
    rw [deaths, ← Finset.sum_sub_distrib]
    unfold shareLik
    refine HasDerivAt.fun_sum fun i _ => ?_
    have h0 : 1 - 1 * F i t ≠ 0 := by have := (hF i).2; linarith
    by_cases h : dead i = true
    · simp only [h, ite_true, sub_zero]
      exact (((hasDerivAt_log one_ne_zero).add_const (lf i t)).const_mul (n i)).congr_deriv (by norm_num)
    · simp only [h, Bool.false_eq_true, ite_false, zero_sub]
      have h2 := ((((hasDerivAt_id (1 : ℝ)).mul_const (F i t)).const_sub 1).log h0).const_mul (n i)
      refine h2.congr_deriv ?_
      simp only [id, odds, one_mul]; ring
  have hneg : deaths n dead - (∑ i, if dead i then 0 else n i * odds F t i) < 0 := by linarith
  have h1 := ((hasDerivAt_iff_tendsto_slope.mp hd).eventually (gt_mem_nhds hneg)).filter_mono (nhdsLT_le_nhdsNE 1)
  obtain ⟨p, h2, h3, h4⟩ := (h1.and (Ioo_mem_nhdsLT (show (0 : ℝ) < 1 by norm_num))).exists
  rw [slope_def_field, div_lt_iff_of_neg (by linarith), zero_mul] at h2
  exact ⟨p, h3, h4, fun θ hθ => (ht.2 θ hθ).trans_lt (by linarith)⟩

/-! ## (c): the log of an integral of exponentials is convex -/

/-- `exp (η₁ u - η₂ ψ(u) + c(u))`. -/
noncomputable def raw (ψ c : ℝ → ℝ) (η : ℝ × ℝ) (u : ℝ) : ℝ := exp (η.1 * u - η.2 * ψ u + c u)

/-- Hölder's inequality for them, in the form that is needed. -/
lemma log_integral_convex {ψ c : ℝ → ℝ} {D : Set (ℝ × ℝ)} (hD : Convex ℝ D) {S : Set ℝ} (hi : ∀ η ∈ D, IntegrableOn (raw ψ c η) S)
    (hpos : ∀ η ∈ D, 0 < ∫ u in S, raw ψ c η u) : ConvexOn ℝ D fun η => log (∫ u in S, raw ψ c η u) := by
  refine ⟨hD, fun η hη ζ hζ s t hs ht hst => ?_⟩
  set a := ∫ u in S, raw ψ c η u
  set b := ∫ u in S, raw ψ c ζ u
  have ha : 0 < a := hpos η hη
  have hb : 0 < b := hpos ζ hζ
  -- below the mean of the two, each over its integral
  have key : ∀ u, raw ψ c (s • η + t • ζ) u * exp (-(s * log a + t * log b)) ≤ s * (raw ψ c η u / a) + t * (raw ψ c ζ u / b) := by
    intro u
    have h1 := convexOn_exp.2 (mem_univ (η.1 * u - η.2 * ψ u + c u - log a)) (mem_univ (ζ.1 * u - ζ.2 * ψ u + c u - log b)) hs ht hst
    simp only [smul_eq_mul] at h1
    have e1 : raw ψ c (s • η + t • ζ) u * exp (-(s * log a + t * log b)) =
        exp (s * (η.1 * u - η.2 * ψ u + c u - log a) + t * (ζ.1 * u - ζ.2 * ψ u + c u - log b)) := by
      unfold raw
      rw [← exp_add]; congr 1
      simp only [Prod.fst_add, Prod.smul_fst, Prod.snd_add, Prod.smul_snd, smul_eq_mul]
      linear_combination -c u * hst
    have e2 : raw ψ c η u / a = exp (η.1 * u - η.2 * ψ u + c u - log a) := by unfold raw; rw [exp_sub, exp_log ha]
    have e3 : raw ψ c ζ u / b = exp (ζ.1 * u - ζ.2 * ψ u + c u - log b) := by unfold raw; rw [exp_sub, exp_log hb]
    rw [e1, e2, e3]; exact h1
  have hm := hD hη hζ hs ht hst
  have h2 := setIntegral_mono (((hi _ hm).mul_const _)) ((((hi η hη).div_const a).const_mul s).add (((hi ζ hζ).div_const b).const_mul t)) key
  rw [integral_mul_const, integral_add' (((hi η hη).div_const a).const_mul s) (((hi ζ hζ).div_const b).const_mul t), integral_const_mul,
    integral_const_mul, integral_div, integral_div, div_self ha.ne', div_self hb.ne', mul_one, mul_one, hst] at h2
  have h3 := log_le_log (mul_pos (hpos _ hm) (exp_pos _)) h2
  rw [log_mul (hpos _ hm).ne' (exp_ne_zero _), log_exp, log_one] at h3
  simp only [smul_eq_mul]; linarith

/-- A family with two natural numbers `η`: its density is `exp (η₁ y - η₂ ψ(y) + c(y) - A(η))`, and `By η y` its chance to be at most
`y`. -/
structure Family (D : Set (ℝ × ℝ)) (ψ c : ℝ → ℝ) (A : ℝ × ℝ → ℝ) (By : ℝ × ℝ → ℝ → ℝ) : Prop where
  isOpen : IsOpen D
  convex : Convex ℝ D
  integrable : ∀ η ∈ D, Integrable (raw ψ c η)
  whole : ∀ η ∈ D, ∫ u, raw ψ c η u = exp (A η)
  part : ∀ η ∈ D, ∀ y, ∫ u in Iic y, raw ψ c η u = By η y * exp (A η)
  by_mem : ∀ η ∈ D, ∀ y, 0 < By η y ∧ By η y < 1

variable {D : Set (ℝ × ℝ)} {ψ c : ℝ → ℝ} {A : ℝ × ℝ → ℝ} {By : ℝ × ℝ → ℝ → ℝ}

lemma Family.A_convex (H : Family D ψ c A By) : ConvexOn ℝ D A := by
  have h := log_integral_convex (S := univ) H.convex (fun η hη => (H.integrable η hη).integrableOn) fun η hη => by
    rw [setIntegral_univ, H.whole η hη]; exact exp_pos _
  exact h.congr fun η hη => by simp only; rw [setIntegral_univ, H.whole η hη, log_exp]

lemma Family.J_convex (H : Family D ψ c A By) (y : ℝ) : ConvexOn ℝ D fun η => log (By η y) + A η := by
  have h := log_integral_convex (S := Iic y) H.convex (fun η hη => (H.integrable η hη).integrableOn) fun η hη => by
    rw [H.part η hη]; exact mul_pos (H.by_mem η hη y).1 (exp_pos _)
  exact h.congr fun η hη => by simp only; rw [H.part η hη, log_mul (H.by_mem η hη y).1.ne' (exp_ne_zero _), log_exp]

/-! ## (c): the ceiling and the best share -/

variable {G V : Type*} [Fintype G] [DecidableEq G] [AddCommGroup V] [Module ℝ V]

/-- `R_g`, the count of the failures of the group `g`, and `W_g`, the sum of the `n w` of its running units. -/
noncomputable def groupR (n : ι → ℝ) (dead : ι → Bool) (g : ι → G) (j : G) : ℝ := ∑ i, if g i = j then (if dead i then n i else 0) else 0

noncomputable def groupW (n w : ι → ℝ) (dead : ι → Bool) (g : ι → G) (j : G) : ℝ := ∑ i, if g i = j then (if dead i then 0 else n i * w i) else 0

/-- The log density of row `i`, whose log age is `y i` and whose group has the natural numbers `pr (g i) v`. -/
noncomputable def logDens (ψ c : ℝ → ℝ) (A : ℝ × ℝ → ℝ) (pr : G → V →ₗ[ℝ] ℝ × ℝ) (g : ι → G) (y : ι → ℝ) (i : ι) (v : V) : ℝ :=
  (pr (g i) v).1 * y i - (pr (g i) v).2 * ψ (y i) + c (y i) - A (pr (g i) v)

noncomputable def chance (By : ℝ × ℝ → ℝ → ℝ) (pr : G → V →ₗ[ℝ] ℝ × ℝ) (g : ι → G) (y : ι → ℝ) (i : ι) (v : V) : ℝ := By (pr (g i) v) (y i)

/-- `U` of the page. -/
noncomputable def upper (n w : ι → ℝ) (dead : ι → Bool) (lf F : ι → Θ → ℝ) (θ : Θ) : ℝ :=
  ∑ i, if dead i then n i * lf i θ else -(n i * w i * log (F i θ))

omit [Fintype G] [DecidableEq G] [AddCommGroup V] [Module ℝ V] in
/-- **Theorem 18 (c)** of offsets_mixtures.rst, the ceiling, for any life `t` in hand: if the `n w` sum to no more than the count of
the failures, no point is more than `U(θ) - U(t)` above `(t, 1)`. (That needs no groups: the sums over them add up.) -/
theorem share_ceiling (hn : ∀ i, 0 < n i) (hF : ∀ i θ, 0 < F i θ ∧ F i θ < 1) (t : Θ)
    (hw : (∑ i, if dead i then 0 else n i * odds F t i) ≤ deaths n dead) {p : ℝ} (hp : 0 < p) (hp1 : p ≤ 1) (θ : Θ) :
    shareLik n dead lf F p θ ≤ shareLik n dead lf F 1 t + (upper n (odds F t) dead lf F θ - upper n (odds F t) dead lf F t) := by
  have hlp : log p ≤ 0 := log_nonpos hp.le hp1
  have row : ∀ i, n i * (if dead i then log p + lf i θ else log (1 - p * F i θ)) ≤
      n i * (if dead i then log 1 + lf i t else log (1 - 1 * F i t)) + ((if dead i then n i * lf i θ else -(n i * odds F t i * log (F i θ))) -
        (if dead i then n i * lf i t else -(n i * odds F t i * log (F i t)))) + ((if dead i then n i else 0) - if dead i then 0 else n i * odds F t i) * log p := by
    intro i
    split_ifs with h
    · rw [log_one]; exact le_of_eq (by ring)
    · -- `log (1 - e^ν)` is below its tangent
      obtain ⟨f0, f1⟩ := hF i θ
      obtain ⟨g0, g1⟩ := hF i t
      have a0 : 0 < 1 - F i t := by linarith
      have hpF : p * F i θ ≤ F i θ := by nlinarith
      have a1 : 0 < 1 - p * F i θ := by linarith
      have h1 := log_le_sub_one_of_pos (div_pos a1 a0)
      rw [log_div a1.ne' a0.ne'] at h1
      have h2 := log_le_sub_one_of_pos (div_pos (mul_pos hp f0) g0)
      rw [log_div (mul_pos hp f0).ne' g0.ne', log_mul hp.ne' f0.ne'] at h2
      have hw0 : 0 ≤ odds F t i := (div_pos g0 a0).le
      have h3 := mul_le_mul_of_nonneg_left h2 hw0
      have e : (1 - p * F i θ) / (1 - F i t) - 1 = -(odds F t i * (p * F i θ / F i t - 1)) := by unfold odds; field_simp; ring
      rw [e] at h1
      have := mul_le_mul_of_nonneg_left (show log (1 - p * F i θ) ≤ log (1 - F i t) - odds F t i * (log p + log (F i θ) - log (F i t)) by linarith) (hn i).le
      rw [one_mul]; linarith
  have h1 := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => row i
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.sum_mul, Finset.sum_sub_distrib] at h1
  have h2 : ((∑ i, if dead i then n i else 0) - ∑ i, if dead i then 0 else n i * odds F t i) * log p ≤ 0 :=
    mul_nonpos_of_nonneg_of_nonpos (sub_nonneg.mpr hw) hlp
  unfold shareLik upper
  linarith

/-- `U` is concave in the natural numbers, where in each group the `n w` sum to no more than the count of its failures. -/
theorem upper_concave (H : Family D ψ c A By) (hn : ∀ i, 0 < n i) {w : ι → ℝ} (hw0 : ∀ i, 0 ≤ w i) {pr : G → V →ₗ[ℝ] ℝ × ℝ} {g : ι → G}
    {y : ι → ℝ} {T : Set V} (hT : Convex ℝ T) (hTD : ∀ v ∈ T, ∀ j, pr j v ∈ D) (hg : ∀ j, groupW n w dead g j ≤ groupR n dead g j) :
    ConcaveOn ℝ T (upper n w dead (logDens ψ c A pr g y) (chance By pr g y)) := by
  have back (j : G) {f : ℝ × ℝ → ℝ} (hf : ConvexOn ℝ D f) : ConvexOn ℝ T fun v => f (pr j v) :=
    (hf.comp_linearMap (pr j)).subset (fun v hv => hTD v hv j) hT
  -- `U`, put in order: a linear part, the `A` of each group, the `J` of each running unit
  have e : ∀ v ∈ T, upper n w dead (logDens ψ c A pr g y) (chance By pr g y) v =
      (∑ i, if dead i then n i * ((pr (g i) v).1 * y i - (pr (g i) v).2 * ψ (y i) + c (y i)) else 0) +
        (-(∑ j, (groupR n dead g j - groupW n w dead g j) * A (pr j v)) +
          -(∑ i, if dead i then 0 else n i * w i * (log (By (pr (g i) v) (y i)) + A (pr (g i) v)))) := by
    intro v _
    have h1 : ∑ j, (groupR n dead g j - groupW n w dead g j) * A (pr j v) =
        ∑ i, ((if dead i then n i else 0) - if dead i then 0 else n i * w i) * A (pr (g i) v) := by
      simp only [groupR, groupW, ← Finset.sum_sub_distrib, Finset.sum_mul]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Finset.sum_eq_single (g i)]
      · simp
      · intro j _ hj; simp [hj.symm]
      · simp
    rw [h1, upper, ← Finset.sum_neg_distrib, ← Finset.sum_neg_distrib, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    unfold logDens chance
    split_ifs <;> ring
  have lin : ConcaveOn ℝ T fun v => ∑ i, if dead i then n i * ((pr (g i) v).1 * y i - (pr (g i) v).2 * ψ (y i) + c (y i)) else 0 := by
    refine ⟨hT, fun a _ b _ s t _ _ hst => le_of_eq ?_⟩
    simp only [smul_eq_mul, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    split_ifs
    · simp only [map_add, map_smul, Prod.fst_add, Prod.smul_fst, Prod.snd_add, Prod.smul_snd, smul_eq_mul]
      linear_combination n i * c (y i) * hst
    · ring
  have grp : ConvexOn ℝ T fun v => ∑ j, (groupR n dead g j - groupW n w dead g j) * A (pr j v) := by
    refine ⟨hT, fun a ha b hb s t hs ht hst => ?_⟩
    simp only [smul_eq_mul, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun j _ => ?_
    have h1 := (back j H.A_convex).2 ha hb hs ht hst
    simp only [smul_eq_mul] at h1
    have := mul_le_mul_of_nonneg_left h1 (sub_nonneg.mpr (hg j))
    linarith
  have run : ConvexOn ℝ T fun v => ∑ i, if dead i then 0 else n i * w i * (log (By (pr (g i) v) (y i)) + A (pr (g i) v)) := by
    refine ⟨hT, fun a ha b hb s t hs ht hst => ?_⟩
    simp only [smul_eq_mul, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun i _ => ?_
    split_ifs
    · simp
    · have h1 := (back (g i) (H.J_convex (y i))).2 ha hb hs ht hst
      simp only [smul_eq_mul] at h1
      have := mul_le_mul_of_nonneg_left h1 (mul_nonneg (hn i).le (hw0 i))
      linarith
  exact (lin.add (grp.neg.add run.neg)).congr fun v hv => (e v hv).symm

/-- At the highest point `t` of the life's own likelihood `U` is highest too: along any way from `t` the two have one slope. -/
theorem upper_highest (H : Family D ψ c A By) (hn : ∀ i, 0 < n i) {pr : G → V →ₗ[ℝ] ℝ × ℝ} {g : ι → G} {y : ι → ℝ} {T : Set V}
    (hT : Convex ℝ T) (hTD : ∀ v ∈ T, ∀ j, pr j v ∈ D) {t : V}
    (hg : ∀ j, groupW n (odds (chance By pr g y) t) dead g j ≤ groupR n dead g j)
    (ht : Highest (shareLik n dead (logDens ψ c A pr g y) (chance By pr g y) 1) T t) {v : V} (hv : v ∈ T) :
    upper n (odds (chance By pr g y) t) dead (logDens ψ c A pr g y) (chance By pr g y) v ≤
      upper n (odds (chance By pr g y) t) dead (logDens ψ c A pr g y) (chance By pr g y) t := by
  set lf := logDens ψ c A pr g y with hlf
  set F := chance By pr g y with hFdef
  set w := odds F t with hw
  have htT := ht.1
  -- the way from `t` to `v`
  let q : ℝ → V := fun s => t + s • (v - t)
  have hq0 : q 0 = t := by simp [q]
  have hqT : ∀ s ∈ Icc (0 : ℝ) 1, q s ∈ T := fun s hs => by
    have := hT htT hv (sub_nonneg.mpr hs.2) hs.1 (by ring : 1 - s + s = 1)
    rwa [show q s = (1 - s) • t + s • v by simp only [q, smul_sub, sub_smul, one_smul]; abel]
  -- a convex function of the natural numbers of a group has a slope to the right along it
  have right (j : G) {f : ℝ × ℝ → ℝ} (hf : ConvexOn ℝ D f) : ∃ m, HasDerivWithinAt (fun s => f (pr j (q s))) m (Ioi 0) 0 := by
    have hline : ∀ s, pr j (q s) = pr j t + s • (pr j v - pr j t) := fun s => by simp only [q, map_add, map_smul, map_sub]
    let S : Set ℝ := {s | pr j t + s • (pr j v - pr j t) ∈ D}
    have hSo : IsOpen S := H.isOpen.preimage (by fun_prop)
    have h0 : (0 : ℝ) ∈ interior S := by rw [hSo.interior_eq]; simpa [S] using hTD t htT j
    have hc : ConvexOn ℝ S fun s => f (pr j t + s • (pr j v - pr j t)) := by
      refine ⟨fun a ha b hb x y hx hy hxy => ?_, fun a ha b hb x y hx hy hxy => ?_⟩
      · have := H.convex ha hb hx hy hxy
        have e : x • (pr j t + a • (pr j v - pr j t)) + y • (pr j t + b • (pr j v - pr j t)) = pr j t + (x • a + y • b) • (pr j v - pr j t) := by
          rw [show pr j t + (x • a + y • b) • (pr j v - pr j t) = (x + y) • pr j t + (x • a + y • b) • (pr j v - pr j t) by rw [hxy, one_smul]]
          simp only [smul_eq_mul]; module
        rw [e] at this; exact this
      · have := hf.2 ha hb hx hy hxy
        have e : x • (pr j t + a • (pr j v - pr j t)) + y • (pr j t + b • (pr j v - pr j t)) = pr j t + (x • a + y • b) • (pr j v - pr j t) := by
          rw [show pr j t + (x • a + y • b) • (pr j v - pr j t) = (x + y) • pr j t + (x • a + y • b) • (pr j v - pr j t) by rw [hxy, one_smul]]
          simp only [smul_eq_mul]; module
        rw [e] at this; exact this
    exact ⟨_, (hc.hasDerivWithinAt_rightDeriv_of_mem_interior h0).congr (fun s _ => by rw [hline]) (by rw [hline])⟩
  -- so the log density and the log chance have one
  have hA (i : ι) := right (g i) H.A_convex
  have hJ (i : ι) := right (g i) (H.J_convex (y i))
  have hF1 (i : ι) : ∃ m, HasDerivWithinAt (fun s => log (F i (q s))) m (Ioi 0) 0 := by
    obtain ⟨a, ha⟩ := hA i
    obtain ⟨b, hb⟩ := hJ i
    exact ⟨b - a, (hb.sub ha).congr (fun s _ => by simp [hFdef, chance]) (by simp [hFdef, chance])⟩
  have hf1 (i : ι) : ∃ m, HasDerivWithinAt (fun s => lf i (q s)) m (Ioi 0) 0 := by
    obtain ⟨a, ha⟩ := hA i
    set x := pr (g i) (v - t)
    have h1 : HasDerivWithinAt (fun s : ℝ => ((pr (g i) t).1 + s * x.1) * y i - ((pr (g i) t).2 + s * x.2) * ψ (y i) + c (y i)) (x.1 * y i - x.2 * ψ (y i)) (Ioi 0) 0 := by
      have b1 : HasDerivAt (fun s : ℝ => (pr (g i) t).1 + s * x.1) x.1 0 := by simpa using ((hasDerivAt_id (0 : ℝ)).mul_const x.1).const_add (pr (g i) t).1
      have b2 : HasDerivAt (fun s : ℝ => (pr (g i) t).2 + s * x.2) x.2 0 := by simpa using ((hasDerivAt_id (0 : ℝ)).mul_const x.2).const_add (pr (g i) t).2
      exact (((b1.mul_const (y i)).sub (b2.mul_const (ψ (y i)))).add_const (c (y i))).hasDerivWithinAt
    refine ⟨_, (h1.sub ha).congr (fun s _ => ?_) ?_⟩ <;> simp [hlf, logDens, q, x]
  choose mF hmF using hF1
  choose mf hmf using hf1
  have hF01 (i : ι) : 0 < F i t ∧ F i t < 1 := H.by_mem _ (hTD t htT _) _
  -- the slopes of the two sums are one
  set m := ∑ i, if dead i then n i * mf i else -(n i * w i * mF i) with hm
  have hU : HasDerivWithinAt (fun s => upper n w dead lf F (q s)) m (Ioi 0) 0 := by
    unfold upper
    refine HasDerivWithinAt.fun_sum fun i _ => ?_
    split_ifs
    · exact (hmf i).const_mul _
    · exact ((hmF i).const_mul _).neg
  have hL : HasDerivWithinAt (fun s => shareLik n dead lf F 1 (q s)) m (Ioi 0) 0 := by
    unfold shareLik
    refine HasDerivWithinAt.fun_sum fun i _ => ?_
    split_ifs
    · simp only [log_one, zero_add]; exact (hmf i).const_mul _
    · obtain ⟨f0, f1⟩ := hF01 i
      -- `F` itself from its log
      have pos : ∀ᶠ s in 𝓝[>] (0 : ℝ), 0 < F i (q s) := by
        filter_upwards [Ioo_mem_nhdsGT (zero_lt_one' ℝ)] with s hs
        exact (H.by_mem _ (hTD _ (hqT s ⟨hs.1.le, hs.2.le⟩) _) _).1
      have h1 : HasDerivWithinAt (fun s => F i (q s)) (F i t * mF i) (Ioi 0) 0 := by
        have h2 := (hmF i).exp
        simp only [hq0, exp_log f0] at h2
        refine h2.congr_of_eventuallyEq ?_ (by rw [hq0, exp_log f0])
        filter_upwards [pos] with s hs using (exp_log hs).symm
      have h3 : (1 : ℝ) - 1 * F i (q 0) ≠ 0 := by rw [hq0]; linarith
      refine (((h1.const_mul 1).const_sub 1).log h3).const_mul (n i) |>.congr_deriv ?_
      rw [hq0, hw]; unfold odds
      have : (1 : ℝ) - F i t ≠ 0 := by linarith
      rw [one_mul]; field_simp
  -- the life's own is highest at `t`, so its slope is not above 0
  have hm0 : m ≤ 0 := by
    have h1 := hasDerivWithinAt_iff_tendsto_slope.mp hL
    rw [sdiff_singleton_eq_self (by simp)] at h1
    refine le_of_tendsto h1 ?_
    filter_upwards [Ioo_mem_nhdsGT (zero_lt_one' ℝ)] with s hs
    rw [slope_def_field, sub_zero, hq0]
    exact div_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr (ht.2 _ (hqT s ⟨hs.1.le, hs.2.le⟩))) hs.1.le
  -- and `U` is concave
  have hconc := upper_concave (dead := dead) H hn (w := w) (fun i => (div_pos (hF01 i).1 (sub_pos.mpr (hF01 i).2)).le) (pr := pr) (g := g) (y := y) hT hTD hg
  have h1 := hasDerivWithinAt_iff_tendsto_slope.mp hU
  rw [sdiff_singleton_eq_self (by simp)] at h1
  have h2 : upper n w dead lf F v - upper n w dead lf F t ≤ m := by
    refine ge_of_tendsto h1 ?_
    filter_upwards [Ioo_mem_nhdsGT (zero_lt_one' ℝ)] with s hs
    have h3 := hconc.2 htT hv (sub_nonneg.mpr hs.2.le) hs.1.le (by ring : 1 - s + s = 1)
    rw [show (1 - s) • t + s • v = q s by simp only [q, smul_sub, sub_smul, one_smul]; abel] at h3
    simp only [smul_eq_mul] at h3
    rw [slope_def_field, sub_zero, hq0, le_div_iff₀ hs.1]
    change _ ≤ upper n w dead lf F (q s) - _
    change _ ≤ upper n w dead lf F (q s) at h3
    linarith
  linarith

/-- **Theorem 18 (c)** of offsets_mixtures.rst, for any family of `Family`: let `t` be the highest point of the life's own likelihood.
If in every group the `n w` of the running units sum to no more than the count of the failures, the best share is 1: `(t, 1)` is a
highest point. -/
theorem mixture_share_one_best (H : Family D ψ c A By) (hn : ∀ i, 0 < n i) {pr : G → V →ₗ[ℝ] ℝ × ℝ} {g : ι → G} {y : ι → ℝ} {T : Set V}
    (hT : Convex ℝ T) (hTD : ∀ v ∈ T, ∀ j, pr j v ∈ D) {t : V}
    (hg : ∀ j, groupW n (odds (chance By pr g y) t) dead g j ≤ groupR n dead g j)
    (ht : Highest (shareLik n dead (logDens ψ c A pr g y) (chance By pr g y) 1) T t) {p : ℝ} (hp : 0 < p) (hp1 : p ≤ 1) {v : V} (hv : v ∈ T) :
    shareLik n dead (logDens ψ c A pr g y) (chance By pr g y) p v ≤ shareLik n dead (logDens ψ c A pr g y) (chance By pr g y) 1 t := by
  -- on `T` the chances are inside `(0, 1)`: the ceiling for the life as a member of `T`
  have hsum : (∑ i, if dead i then 0 else n i * odds (chance By pr g y) t i) ≤ deaths n dead := by
    have h1 := Finset.sum_le_sum fun j (_ : j ∈ Finset.univ) => hg j
    have e1 : ∑ j, groupW n (odds (chance By pr g y) t) dead g j = ∑ i, if dead i then 0 else n i * odds (chance By pr g y) t i := by
      simp only [groupW]; rw [Finset.sum_comm]
      exact Finset.sum_congr rfl fun i _ => by simp
    have e2 : ∑ j, groupR n dead g j = deaths n dead := by
      simp only [groupR, deaths]; rw [Finset.sum_comm]
      exact Finset.sum_congr rfl fun i _ => by simp
    rwa [e1, e2] at h1
  have h1 := share_ceiling (Θ := T) (n := n) (dead := dead) (lf := fun i v => logDens ψ c A pr g y i v) (F := fun i v => chance By pr g y i v) hn
    (fun i v => H.by_mem _ (hTD v v.2 _) _) ⟨t, ht.1⟩ hsum hp hp1 ⟨v, hv⟩
  have h2 := upper_highest H hn hT hTD hg ht hv
  change shareLik n dead _ _ p v ≤ shareLik n dead _ _ 1 t + (upper n (odds (chance By pr g y) t) dead _ _ v - upper n (odds (chance By pr g y) t) dead _ _ t) at h1
  linarith

end Surpyval.OffsetsMixturesShare

#print axioms Surpyval.OffsetsMixturesShare.share_all_failed
#print axioms Surpyval.OffsetsMixturesShare.mixture_share_below_one
#print axioms Surpyval.OffsetsMixturesShare.share_ceiling
#print axioms Surpyval.OffsetsMixturesShare.upper_concave
#print axioms Surpyval.OffsetsMixturesShare.mixture_share_one_best
