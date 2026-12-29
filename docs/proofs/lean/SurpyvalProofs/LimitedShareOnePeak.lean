import SurpyvalProofs.LimitedShareGap

/-!
# One peak, on failures and running units

Lemma 2 and Theorem 5 of `docs/proofs/limited_share.rst`, for a family with the density `k(x) e^(θ · T(x) - A(θ))` on the times `x` of its support (`ExpFam`). `LimitedShareFamilies.lean` shows that the families of the page are such.
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.LimitedShareOnePeak

open LimitedShareGap

/-- A family with the density `k(x) e^(θ · T(x) - A(θ))`, `θ` in an open convex set `Ω`: `k > 0` and `T` are continuous on the support `X`, and 1 and the components of `T` are linearly independent on every interval. -/
structure ExpFam (κ : Type) [Fintype κ] where
  X : Set ℝ
  k : ℝ → ℝ
  T : ℝ → κ → ℝ
  Ω : Set (κ → ℝ)
  open_X : IsOpen X
  conn : X.OrdConnected
  cont_k : ContinuousOn k X
  pos : ∀ x ∈ X, 0 < k x
  cont_T : ContinuousOn T X
  open_Ω : IsOpen Ω
  convex : Convex ℝ Ω
  there : ∀ θ ∈ Ω, IntegrableOn (fun x => k x * exp (∑ i, θ i * T x i)) X
  indep : ∀ (v : κ → ℝ) (a b : ℝ), a < b → Icc a b ⊆ X → (∀ x ∈ Icc a b, ∑ i, v i * T x i = ∑ i, v i * T a i) → v = 0

namespace ExpFam

variable {κ : Type} [Fintype κ] (F : ExpFam κ)

/-- The density without its constant. -/
noncomputable def raw (θ : κ → ℝ) (x : ℝ) : ℝ := F.k x * exp (∑ i, θ i * F.T x i)

/-- Its integral over the times of the support in `S`: `e^(B_c)` for `S = {x ≤ c}`, and `e^A` for all of them. -/
noncomputable def mass (S : Set ℝ) (θ : κ → ℝ) : ℝ := ∫ x in F.X ∩ S, F.raw θ x

/-- `B_c(θ)`, and `A(θ)`. -/
noncomputable def B (c : ℝ) (θ : κ → ℝ) : ℝ := log (F.mass (Iic c) θ)
noncomputable def A (θ : κ → ℝ) : ℝ := log (F.mass univ θ)

lemma cont_dot (θ : κ → ℝ) : ContinuousOn (fun x => ∑ i, θ i * F.T x i) F.X := continuousOn_finsetSum _ fun i _ => continuousOn_const.mul (continuousOn_pi.mp F.cont_T i)

lemma cont_raw (θ : κ → ℝ) : ContinuousOn (F.raw θ) F.X := F.cont_k.mul (F.cont_dot θ).rexp

lemma raw_pos (θ : κ → ℝ) {x : ℝ} (hx : x ∈ F.X) : 0 < F.raw θ x := mul_pos (F.pos x hx) (exp_pos _)

/-- Times of the support in a measurable set that holds an interval. -/
structure Part (S : Set ℝ) : Prop where
  meas : MeasurableSet S
  room : ∃ a b, a < b ∧ Icc a b ⊆ F.X ∩ S

variable {F}

lemma Part.measX {S : Set ℝ} (h : F.Part S) : MeasurableSet (F.X ∩ S) := F.open_X.measurableSet.inter h.meas

lemma Part.integrable {S : Set ℝ} (_h : F.Part S) {θ : κ → ℝ} (hθ : θ ∈ F.Ω) : IntegrableOn (F.raw θ) (F.X ∩ S) := (F.there θ hθ).mono_set inter_subset_left

/-- An integral of a function not below 0 that is above 0 somewhere in the interval, and continuous there. -/
lemma Part.integral_pos {S : Set ℝ} (h : F.Part S) {f : ℝ → ℝ} (hi : IntegrableOn f (F.X ∩ S)) (h0 : ∀ x ∈ F.X ∩ S, 0 ≤ f x) (hc : ContinuousOn f F.X) (hne : ∀ a b, a < b → Icc a b ⊆ F.X ∩ S → ∃ x ∈ Icc a b, f x ≠ 0) : 0 < ∫ x in F.X ∩ S, f x := by
  refine lt_of_le_of_ne (setIntegral_nonneg h.measX h0) fun e => ?_
  obtain ⟨a, b, hab, hsub⟩ := h.room
  have h1 : f =ᵐ[volume.restrict (F.X ∩ S)] 0 := (setIntegral_eq_zero_iff_of_nonneg_ae ((ae_restrict_iff' h.measX).mpr (Eventually.of_forall h0)) hi).mp e.symm
  have h2 : f =ᵐ[volume.restrict (Icc a b)] fun _ => 0 := ae_restrict_of_ae_restrict_of_subset hsub h1
  have h3 := Measure.eqOn_Icc_of_ae_eq (volume : Measure ℝ) hab.ne h2 (hc.mono fun x hx => (hsub hx).1) continuousOn_const
  obtain ⟨x, hx, hne⟩ := hne a b hab hsub
  exact hne (h3 hx)

lemma Part.mass_pos {S : Set ℝ} (h : F.Part S) {θ : κ → ℝ} (hθ : θ ∈ F.Ω) : 0 < F.mass S θ :=
  h.integral_pos (h.integrable hθ) (fun _ hx => (F.raw_pos θ hx.1).le) (F.cont_raw θ) fun a _ hab hsub => ⟨a, left_mem_Icc.mpr hab.le, (F.raw_pos θ (hsub (left_mem_Icc.mpr hab.le)).1).ne'⟩

/-- **Lemma 2** of limited_share.rst: the log of the chance of a part of the support is strictly convex in `θ`; so are `B_c`, for a time `c` inside the support, and `A` (`limited_share_convex`). -/
lemma Part.strictConvex {S : Set ℝ} (h : F.Part S) : StrictConvexOn ℝ F.Ω fun θ => log (F.mass S θ) := by
  refine ⟨F.convex, fun θ hθ θ' hθ' hne s t hs ht hst => ?_⟩
  have hm : s • θ + t • θ' ∈ F.Ω := F.convex hθ hθ' hs.le ht.le hst
  have z := h.mass_pos hθ
  have z' := h.mass_pos hθ'
  set Z := F.mass S θ
  set Z' := F.mass S θ'
  -- the two densities mixed, less the one between
  set C := Z ^ s * Z' ^ t with hC
  have hCp : 0 < C := mul_pos (rpow_pos_of_pos z _) (rpow_pos_of_pos z' _)
  set D : ℝ → ℝ := fun x => s * (F.raw θ x / Z) + t * (F.raw θ' x / Z') - F.raw (s • θ + t • θ') x / C with hD
  have mixed : ∀ x ∈ F.X, F.raw (s • θ + t • θ') x / C = (F.raw θ x / Z) ^ s * (F.raw θ' x / Z') ^ t := fun x hx => by
    have k0 := F.pos x hx
    have e1 : ∀ θ : κ → ℝ, F.raw θ x = exp (log (F.k x) + ∑ i, θ i * F.T x i) := fun θ => by unfold raw; rw [exp_add, exp_log k0]
    have e2 : ∑ i, (s • θ + t • θ') i * F.T x i = s * ∑ i, θ i * F.T x i + t * ∑ i, θ' i * F.T x i := by
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun i _ => by simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]; ring
    rw [div_rpow (F.raw_pos θ hx).le z.le, div_rpow (F.raw_pos θ' hx).le z'.le, hC]
    have e3 : F.raw (s • θ + t • θ') x = F.raw θ x ^ s * F.raw θ' x ^ t := by
      rw [e1, e1, e1, ← exp_mul, ← exp_mul, ← exp_add, e2]; congr 1
      linear_combination (-log (F.k x)) * hst
    rw [e3]; field_simp
  have D0 : ∀ x ∈ F.X, 0 ≤ D x ∧ (F.raw θ x / Z ≠ F.raw θ' x / Z' → 0 < D x) := fun x hx => by
    have a := div_pos (F.raw_pos θ hx) z
    have b := div_pos (F.raw_pos θ' hx) z'
    simp only [hD]
    rw [mixed x hx]
    constructor
    · linarith [geom_mean_le_arith_mean2_weighted hs.le ht.le a.le b.le hst]
    · intro hne
      -- the log is strictly concave
      have h1 := strictConcaveOn_log_Ioi.2 (mem_Ioi.mpr a) (mem_Ioi.mpr b) hne hs ht hst
      simp only [smul_eq_mul] at h1
      have h2 : (F.raw θ x / Z) ^ s * (F.raw θ' x / Z') ^ t = exp (s * log (F.raw θ x / Z) + t * log (F.raw θ' x / Z')) := by
        rw [rpow_def_of_pos a, rpow_def_of_pos b, ← exp_add]; ring_nf
      have h3 : 0 < s * (F.raw θ x / Z) + t * (F.raw θ' x / Z') := by positivity
      rw [h2, sub_pos, ← lt_log_iff_exp_lt h3]; exact h1
  have iD : IntegrableOn D (F.X ∩ S) := (((h.integrable hθ).div_const Z).const_mul s |>.add (((h.integrable hθ').div_const Z').const_mul t)).sub ((h.integrable hm).div_const C)
  have cD : ContinuousOn D F.X := (((((F.cont_raw θ).div_const Z).const_mul s)).add (((F.cont_raw θ').div_const Z').const_mul t)).sub ((F.cont_raw _).div_const C)
  have pos : 0 < ∫ x in F.X ∩ S, D x := by
    refine h.integral_pos iD (fun x hx => (D0 x hx.1).1) cD fun a b hab hsub => ?_
    by_contra hall
    push Not at hall
    -- the two densities would be the same on an interval
    have same : ∀ x ∈ Icc a b, F.raw θ x / Z = F.raw θ' x / Z' := fun x hx => by
      by_contra hne'
      exact absurd (hall x hx) ((D0 x (hsub hx).1).2 hne').ne'
    have hv : θ - θ' = 0 := by
      have key : ∀ x ∈ Icc a b, ∑ i, (θ - θ') i * F.T x i = log Z - log Z' := fun x hx => by
        have hxX := (hsub hx).1
        have k0 := F.pos x hxX
        have e := congrArg log (same x hx)
        rw [log_div (F.raw_pos θ hxX).ne' z.ne', log_div (F.raw_pos θ' hxX).ne' z'.ne'] at e
        unfold raw at e
        rw [log_mul k0.ne' (exp_pos _).ne', log_mul k0.ne' (exp_pos _).ne', log_exp, log_exp] at e
        simp only [Pi.sub_apply, sub_mul, Finset.sum_sub_distrib]; linarith
      refine F.indep _ a b hab (fun x hx => (hsub hx).1) fun x hx => ?_
      rw [key x hx, key a (left_mem_Icc.mpr hab.le)]
    exact hne (sub_eq_zero.mp hv)
  have iD' : ∫ x in F.X ∩ S, D x = 1 - F.mass S (s • θ + t • θ') / C := by
    simp only [hD]
    rw [integral_sub, integral_add, integral_const_mul, integral_const_mul, integral_div, integral_div, integral_div]
    · change s * (Z / Z) + t * (Z' / Z') - F.mass S (s • θ + t • θ') / C = _
      rw [div_self z.ne', div_self z'.ne', mul_one, mul_one, hst]
    · exact ((h.integrable hθ).div_const Z).const_mul s
    · exact ((h.integrable hθ').div_const Z').const_mul t
    · exact (((h.integrable hθ).div_const Z).const_mul s).add (((h.integrable hθ').div_const Z').const_mul t)
    · exact (h.integrable hm).div_const C
  rw [iD', sub_pos, div_lt_one hCp] at pos
  have := log_lt_log (h.mass_pos hm) pos
  rw [hC, log_mul (rpow_pos_of_pos z _).ne' (rpow_pos_of_pos z' _).ne', log_rpow z, log_rpow z'] at this
  simpa only [smul_eq_mul] using this

/-- A time inside the support cuts off a part, and all of it is one. -/
lemma part_Iic {c : ℝ} (hc : c ∈ F.X) : F.Part (Iic c) := by
  refine ⟨measurableSet_Iic, ?_⟩
  obtain ⟨ε, hε, hb⟩ := Metric.isOpen_iff.mp F.open_X c hc
  refine ⟨c - ε / 2, c, by linarith, fun x hx => ⟨hb ?_, hx.2⟩⟩
  rw [Metric.mem_ball, Real.dist_eq, abs_lt]; constructor <;> linarith [hx.1, hx.2]

lemma part_univ (h : F.X.Nonempty) : F.Part univ := by
  obtain ⟨c, hc⟩ := h
  obtain ⟨a, b, hab, hs⟩ := (part_Iic (F := F) hc).room
  exact ⟨MeasurableSet.univ, a, b, hab, fun x hx => ⟨(hs hx).1, trivial⟩⟩

/-- **Lemma 2** of limited_share.rst. For a time `c` inside the support `B_c` is strictly convex, and so is `A`. -/
theorem limited_share_convex {c : ℝ} (hc : c ∈ F.X) : StrictConvexOn ℝ F.Ω (F.B c) ∧ StrictConvexOn ℝ F.Ω F.A := ⟨(part_Iic hc).strictConvex, (part_univ ⟨c, hc⟩).strictConvex⟩

/-- Along a line through `θ` the mass has a slope. -/
lemma Part.slope {S : Set ℝ} (h : F.Part S) {θ : κ → ℝ} (hθ : θ ∈ F.Ω) (v : κ → ℝ) : ∃ d, HasDerivAt (fun t : ℝ => log (F.mass S (θ + t • v))) d 0 := by
  -- the moment generating function of `v · T` under the density at `θ`
  set μ : Measure ℝ := volume.restrict (F.X ∩ S) with hμ
  set ρ : ℝ → NNReal := fun x => (F.raw θ x).toNNReal with hρ
  have mρ : AEMeasurable ρ μ := (((F.cont_raw θ).mono inter_subset_left).aemeasurable h.measX).real_toNNReal
  set ν := μ.withDensity fun x => (ρ x : ENNReal) with hν
  set Y : ℝ → ℝ := fun x => ∑ i, v i * F.T x i with hY
  have eq : ∀ t : ℝ, ∀ x ∈ F.X, (ρ x : ℝ) * exp (t * Y x) = F.raw (θ + t • v) x := fun t x hx => by
    rw [hρ]; simp only; rw [Real.coe_toNNReal _ (F.raw_pos θ hx).le]
    unfold raw; rw [mul_assoc, ← exp_add]; congr 2
    simp only [hY, Finset.mul_sum, ← Finset.sum_add_distrib, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
    exact Finset.sum_congr rfl fun i _ => by ring
  have aeeq : ∀ t : ℝ, (fun x => ρ x • exp (t * Y x)) =ᵐ[μ] F.raw (θ + t • v) := fun t => by
    filter_upwards [ae_restrict_mem h.measX] with x hx
    rw [NNReal.smul_def, smul_eq_mul]; exact eq t x hx.1
  have hm : ∀ t : ℝ, mgf Y ν t = F.mass S (θ + t • v) := fun t => by
    unfold mgf
    rw [hν, integral_withDensity_eq_integral_smul₀ mρ]
    exact integral_congr_ae (aeeq t)
  have near : ∀ᶠ t in 𝓝 (0 : ℝ), θ + t • v ∈ F.Ω := by
    have c : Continuous fun t : ℝ => θ + t • v := by fun_prop
    exact c.continuousAt.eventually (F.open_Ω.mem_nhds (by simpa using hθ))
  have h0 : (0 : ℝ) ∈ interior (integrableExpSet Y ν) := by
    rw [mem_interior_iff_mem_nhds]
    filter_upwards [near] with t ht
    change Integrable (fun x => exp (t * Y x)) ν
    rw [hν, integrable_withDensity_iff_integrable_smul₀ mρ]
    exact (h.integrable ht).congr (aeeq t).symm
  have d := hasDerivAt_mgf h0
  have e : mgf Y ν = fun t => F.mass S (θ + t • v) := funext hm
  rw [e] at d
  exact ⟨_, d.log (by simpa using (h.mass_pos hθ).ne')⟩

end ExpFam

/-! ## Theorem 5 -/

/-- A concave function with the slope 0 along the way to a point is not lower where it starts. -/
lemma flat_line {g : ℝ → ℝ} (hg : ConcaveOn ℝ (Icc 0 1) g) (hd : HasDerivAt g 0 0) {t : ℝ} (ht : t ∈ Icc (0 : ℝ) 1) : g t ≤ g 0 := by
  by_contra hcon
  have hlt := not_le.mp hcon
  have ht0 : 0 < t := lt_of_le_of_ne ht.1 fun e => by rw [← e] at hlt; exact lt_irrefl _ hlt
  have hs : 0 < (g t - g 0) / t := div_pos (by linarith) ht0
  have h1 := (hasDerivAt_iff_tendsto_slope.mp hd).eventually (gt_mem_nhds hs)
  obtain ⟨r, ⟨h2, h3⟩, h4⟩ := (((h1.filter_mono (nhdsWithin_mono 0 fun z hz => ne_of_gt hz)).and (mem_nhdsWithin_of_mem_nhds (Iio_mem_nhds ht0))).and (self_mem_nhdsWithin (s := Ioi (0 : ℝ)))).exists
  have h3 : r < t := h3
  have h4 : 0 < r := h4
  rw [slope_def_field, sub_zero, div_lt_div_iff₀ h4 ht0] at h2
  have h5 := hg.2 (left_mem_Icc.mpr zero_le_one) ht (by have := div_le_one_of_le₀ h3.le ht0.le; linarith : 0 ≤ 1 - r / t) (by positivity : 0 ≤ r / t) (by ring)
  simp only [smul_eq_mul, mul_zero, zero_add] at h5
  rw [div_mul_cancel₀ _ ht0.ne'] at h5
  have h6 : (1 - r / t) * g 0 + r / t * g t = g 0 + (g t - g 0) * r / t := by field_simp; ring
  rw [h6] at h5
  have : (g t - g 0) * r / t ≤ g r - g 0 := by linarith
  rw [div_le_iff₀ ht0] at this
  linarith

section Peak

variable {κ : Type} [Fintype κ] {F : ExpFam κ}

/-- What the exact failures `(x, n)` add: `Σ n log f_θ(x)`. -/
noncomputable def exactLik (F : ExpFam κ) (xs : List (ℝ × ℝ)) (θ : κ → ℝ) : ℝ := (xs.map fun x => x.2 * (log (F.raw θ x.1) - F.A θ)).sum

/-- For each running unit `(c, n)` its weight and `log F_θ(c) = B_c - A`. -/
noncomputable def runList (F : ExpFam κ) (cs : List (ℝ × ℝ)) : List (ℝ × ((κ → ℝ) → ℝ)) := cs.map fun c => (c.2, fun θ => F.B c.1 θ - F.A θ)

/-- **The log-likelihood** of exact failures `xs` and running units `cs`, each with its weight, at `(θ, φ)`, `φ = log p`. -/
noncomputable def famLik (F : ExpFam κ) (xs cs : List (ℝ × ℝ)) (θ : κ → ℝ) (φ : ℝ) : ℝ := handLik (exactLik F xs) (xs.map Prod.snd).sum (runList F cs) θ φ

/-- The data: failures and running units at times inside the support, with weights above 0. -/
structure FamData (F : ExpFam κ) (xs cs : List (ℝ × ℝ)) : Prop where
  exact : ∀ x ∈ xs, x.1 ∈ F.X ∧ 0 < x.2
  running : ∀ c ∈ cs, c.1 ∈ F.X ∧ 0 < c.2
  one : xs ≠ []

/-- The chance to have failed by a time inside the support is below 1, if the support goes on after it. -/
lemma run_neg {c : ℝ} (hc : c ∈ F.X) {θ : κ → ℝ} (hθ : θ ∈ F.Ω) : F.B c θ - F.A θ < 0 := by
  have h1 := (ExpFam.part_Iic hc).mass_pos hθ
  have h2 := (ExpFam.part_univ (F := F) ⟨c, hc⟩).mass_pos hθ
  refine sub_neg.mpr (log_lt_log h1 ?_)
  -- some of the support is after `c`
  obtain ⟨ε, hε, hb⟩ := Metric.isOpen_iff.mp F.open_X c hc
  have hp : F.Part (Ioi c) := ⟨measurableSet_Ioi, c + ε / 4, c + ε / 2, by linarith, fun x hx => ⟨hb (by rw [Metric.mem_ball, Real.dist_eq, abs_lt]; constructor <;> linarith [hx.1, hx.2]), show c < x by linarith [hx.1]⟩⟩
  have h3 := hp.mass_pos hθ
  have e : F.mass univ θ = F.mass (Iic c) θ + F.mass (Ioi c) θ := by
    unfold ExpFam.mass
    have hs : F.X ∩ univ = (F.X ∩ Iic c) ∪ (F.X ∩ Ioi c) := by rw [← inter_union_distrib_left, Iic_union_Ioi]
    rw [hs, setIntegral_union ((Iic_disjoint_Ioi le_rfl).mono inter_subset_right inter_subset_right) hp.measX ((ExpFam.part_Iic hc).integrable hθ) (hp.integrable hθ)]
  rw [e]; linarith

/-- The slope of the log-likelihood in `θ` is 0 (along every line), and that in `φ` is 0, or at least 0 with `φ = 0`, that is `p = 1`. -/
def FlatPoint (F : ExpFam κ) (xs cs : List (ℝ × ℝ)) (θ : κ → ℝ) (φ : ℝ) : Prop :=
  (∀ v : κ → ℝ, HasDerivAt (fun t : ℝ => famLik F xs cs (θ + t • v) φ) 0 0) ∧ ∃ s, HasDerivAt (fun φ => famLik F xs cs θ φ) s φ ∧ (s = 0 ∨ 0 ≤ s ∧ φ = 0)

lemma run_ok {xs cs : List (ℝ × ℝ)} (hD : FamData F xs cs) : ∀ j ∈ runList F cs, 0 < j.1 ∧ ∀ θ ∈ F.Ω, j.2 θ < 0 := fun j hj => by
  obtain ⟨c, hc, rfl⟩ := List.mem_map.mp hj
  exact ⟨(hD.running c hc).2, fun θ hθ => run_neg (hD.running c hc).1 hθ⟩

/-- **Along a line the log-likelihood and `U` have the same slope** where the tangents touch. -/
lemma slopes_agree {xs cs : List (ℝ × ℝ)} (hD : FamData F xs cs) {θ : κ → ℝ} (hθ : θ ∈ F.Ω) {φ : ℝ} (hφ : φ ≤ 0) (v : κ → ℝ) :
    ∃ d, HasDerivAt (fun t : ℝ => famLik F xs cs (θ + t • v) φ) d 0 ∧ HasDerivAt (fun t : ℝ => tiltLik (exactLik F xs) (runList F cs) θ φ (θ + t • v)) d 0 := by
  obtain ⟨x0, hx0⟩ := List.exists_mem_of_ne_nil xs hD.one
  have hne : F.X.Nonempty := ⟨x0.1, (hD.exact x0 hx0).1⟩
  obtain ⟨dA, hA⟩ := (ExpFam.part_univ hne).slope hθ v
  have hA : HasDerivAt (fun t : ℝ => F.A (θ + t • v)) dA 0 := hA
  -- the exact failures
  obtain ⟨dP, hP⟩ : ∃ dP, HasDerivAt (fun t : ℝ => exactLik F xs (θ + t • v)) dP 0 := by
    have hx := hD.exact
    clear hD hx0
    unfold exactLik
    induction xs with
    | nil => exact ⟨0, by simpa using hasDerivAt_const (0 : ℝ) (0 : ℝ)⟩
    | cons x xs ih =>
      obtain ⟨d, hd⟩ := ih fun y hy => hx y (List.mem_cons_of_mem _ hy)
      have hxX := (hx x List.mem_cons_self).1
      have k0 := F.pos _ hxX
      have e : ∀ t : ℝ, log (F.raw (θ + t • v) x.1) = log (F.k x.1) + ∑ i, θ i * F.T x.1 i + t * ∑ i, v i * F.T x.1 i := fun t => by
        unfold ExpFam.raw; rw [log_mul k0.ne' (exp_pos _).ne', log_exp, add_assoc]; congr 1
        rw [Finset.mul_sum, ← Finset.sum_add_distrib]; exact Finset.sum_congr rfl fun i _ => by simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]; ring
      have d1 : HasDerivAt (fun t : ℝ => log (F.raw (θ + t • v) x.1)) (∑ i, v i * F.T x.1 i) 0 := by
        simp only [e]; simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (∑ i, v i * F.T x.1 i)).const_add (log (F.k x.1) + ∑ i, θ i * F.T x.1 i)
      simp only [List.map_cons, List.sum_cons]
      exact ⟨_, ((d1.sub hA).const_mul x.2).add hd⟩
  -- the running units
  obtain ⟨dR, h1, h2⟩ : ∃ dR, HasDerivAt (fun t : ℝ => ((runList F cs).map fun j => j.1 * log (1 - exp (φ + j.2 (θ + t • v)))).sum) (-dR) 0 ∧ HasDerivAt (fun t : ℝ => ((runList F cs).map fun j => j.1 * pull (φ + j.2 θ) * j.2 (θ + t • v)).sum) dR 0 := by
    have hr := hD.running
    clear hD
    unfold runList
    induction cs with
    | nil => exact ⟨0, by simpa using hasDerivAt_const (0 : ℝ) (0 : ℝ), by simpa using hasDerivAt_const (0 : ℝ) (0 : ℝ)⟩
    | cons c cs ih =>
      obtain ⟨d, i1, i2⟩ := ih fun y hy => hr y (List.mem_cons_of_mem _ hy)
      have hc := (hr c List.mem_cons_self).1
      obtain ⟨dB, hB⟩ := (ExpFam.part_Iic hc).slope hθ v
      have hB : HasDerivAt (fun t : ℝ => F.B c.1 (θ + t • v)) dB 0 := hB
      have hG := hB.sub hA
      have hneg := run_neg hc hθ
      have a : 1 - exp (φ + (F.B c.1 (θ + (0 : ℝ) • v) - F.A (θ + (0 : ℝ) • v))) ≠ 0 := by
        rw [zero_smul, add_zero]
        have := exp_lt_one_iff.mpr (by linarith : φ + (F.B c.1 θ - F.A θ) < 0); linarith
      have d1 := ((((hG.const_add φ).exp).const_sub 1).log a).const_mul c.2
      simp only [List.map_cons, List.sum_cons]
      refine ⟨c.2 * pull (φ + (F.B c.1 θ - F.A θ)) * (dB - dA) + d, (d1.add i1).congr_deriv ?_, (hG.const_mul _).add i2⟩
      simp only [zero_smul, add_zero, Pi.sub_apply]
      unfold pull; ring
  refine ⟨dP - dR, ?_, hP.sub h2⟩
  have : (fun t : ℝ => famLik F xs cs (θ + t • v) φ) = fun t => exactLik F xs (θ + t • v) + (xs.map Prod.snd).sum * φ + ((runList F cs).map fun j => j.1 * log (1 - exp (φ + j.2 (θ + t • v)))).sum := rfl
  rw [this]
  exact ((hP.add_const _).add h1).congr_deriv (by ring)

/-- `U` is strictly concave, if `W ≤ n_F` and there is a running unit. -/
lemma tilt_concave {xs cs : List (ℝ × ℝ)} (hD : FamData F xs cs) (hcs : cs ≠ []) {θ₀ : κ → ℝ} (hθ₀ : θ₀ ∈ F.Ω) {φ₀ : ℝ} (hφ₀ : φ₀ ≤ 0) (hW : pullSum (runList F cs) θ₀ φ₀ ≤ (xs.map Prod.snd).sum) :
    StrictConcaveOn ℝ F.Ω (tiltLik (exactLik F xs) (runList F cs) θ₀ φ₀) := by
  obtain ⟨c0, hc0⟩ := List.exists_mem_of_ne_nil cs hcs
  have hne : F.X.Nonempty := ⟨c0.1, (hD.running c0 hc0).1⟩
  have cA := (ExpFam.part_univ hne).strictConvex.convexOn
  have cA : ConvexOn ℝ F.Ω F.A := cA
  -- `U` is linear, less `(n_F - W) A`, less `Σ w B`
  set w : ℝ × ℝ → ℝ := fun c => c.2 * pull (φ₀ + (F.B c.1 θ₀ - F.A θ₀)) with hw
  have wpos : ∀ c ∈ cs, 0 < w c := fun c hc => mul_pos (hD.running c hc).2 (pull_pos (by linarith [run_neg (hD.running c hc).1 hθ₀]))
  have eW : pullSum (runList F cs) θ₀ φ₀ = (cs.map w).sum := by unfold pullSum runList; rw [List.map_map]; rfl
  have e : ∀ θ, tiltLik (exactLik F xs) (runList F cs) θ₀ φ₀ θ = (xs.map fun x => x.2 * log (F.raw θ x.1)).sum - ((xs.map Prod.snd).sum - (cs.map w).sum) * F.A θ - (cs.map fun c => w c * F.B c.1 θ).sum := fun θ => by
    have e1 : exactLik F xs θ = (xs.map fun x => x.2 * log (F.raw θ x.1)).sum - (xs.map Prod.snd).sum * F.A θ := by
      unfold exactLik; clear hD hW
      induction xs with
      | nil => simp
      | cons x xs ih => simp only [List.map_cons, List.sum_cons, ih]; ring
    have e2 : ((runList F cs).map fun j => j.1 * pull (φ₀ + j.2 θ₀) * j.2 θ).sum = (cs.map fun c => w c * F.B c.1 θ).sum - (cs.map w).sum * F.A θ := by
      unfold runList; rw [List.map_map]; clear hD hW hcs hc0 wpos eW
      induction cs with
      | nil => simp
      | cons c cs ih => simp only [List.map_cons, List.sum_cons, ih, Function.comp, hw]; ring
    unfold tiltLik; rw [e1, e2]; ring
  refine ⟨F.convex, fun θ hθ θ' hθ' hne' s t hs ht hst => ?_⟩
  have hm : s • θ + t • θ' ∈ F.Ω := F.convex hθ hθ' hs.le ht.le hst
  rw [e, e, e]
  simp only [smul_eq_mul]
  have l1 : ∀ xs : List (ℝ × ℝ), (∀ x ∈ xs, x.1 ∈ F.X) → (xs.map fun x => x.2 * log (F.raw (s • θ + t • θ') x.1)).sum = s * (xs.map fun x => x.2 * log (F.raw θ x.1)).sum + t * (xs.map fun x => x.2 * log (F.raw θ' x.1)).sum := fun xs hx => by
    induction xs with
    | nil => simp
    | cons x xs ih =>
      have k0 := F.pos _ (hx x List.mem_cons_self)
      have e3 : ∀ θ : κ → ℝ, log (F.raw θ x.1) = log (F.k x.1) + ∑ i, θ i * F.T x.1 i := fun θ => by unfold ExpFam.raw; rw [log_mul k0.ne' (exp_pos _).ne', log_exp]
      have e4 : ∑ i, (s • θ + t • θ') i * F.T x.1 i = s * ∑ i, θ i * F.T x.1 i + t * ∑ i, θ' i * F.T x.1 i := by
        rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
        exact Finset.sum_congr rfl fun i _ => by simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]; ring
      simp only [List.map_cons, List.sum_cons, ih fun y hy => hx y (List.mem_cons_of_mem _ hy), e3, e4]
      linear_combination (-(x.2 * log (F.k x.1))) * hst
  have l2 := cA.2 hθ hθ' hs.le ht.le hst
  simp only [smul_eq_mul] at l2
  have l2' := mul_le_mul_of_nonneg_left l2 (by rw [← eW]; linarith : 0 ≤ (xs.map Prod.snd).sum - (cs.map w).sum)
  have l3 : (cs.map fun c => w c * F.B c.1 (s • θ + t • θ')).sum < (cs.map fun c => s * (w c * F.B c.1 θ) + t * (w c * F.B c.1 θ')).sum := by
    have each : ∀ c ∈ cs, w c * F.B c.1 (s • θ + t • θ') < s * (w c * F.B c.1 θ) + t * (w c * F.B c.1 θ') := fun c hc => by
      have := (ExpFam.part_Iic (hD.running c hc).1).strictConvex.2 hθ hθ' hne' hs ht hst
      simp only [smul_eq_mul] at this
      have := mul_lt_mul_of_pos_left this (wpos c hc)
      unfold ExpFam.B; linarith
    exact List.sum_lt_sum _ _ (fun c hc => (each c hc).le) ⟨c0, hc0, each c0 hc0⟩
  have l4 : (cs.map fun c => s * (w c * F.B c.1 θ) + t * (w c * F.B c.1 θ')).sum = s * (cs.map fun c => w c * F.B c.1 θ).sum + t * (cs.map fun c => w c * F.B c.1 θ').sum := by
    clear l3 l2' hD hW hcs hc0 wpos eW e
    induction cs with
    | nil => simp
    | cons c cs ih => simp only [List.map_cons, List.sum_cons, ih]; ring
  rw [l1 xs fun x hx => (hD.exact x hx).1]
  linarith

/-- The slope in `φ` is `n_F - W`. -/
lemma fam_slope_phi {xs cs : List (ℝ × ℝ)} (hD : FamData F xs cs) {θ₀ : κ → ℝ} (hθ₀ : θ₀ ∈ F.Ω) {φ₀ : ℝ} (hφ₀ : φ₀ ≤ 0) : HasDerivAt (fun φ => famLik F xs cs θ₀ φ) ((xs.map Prod.snd).sum - pullSum (runList F cs) θ₀ φ₀) φ₀ :=
  slope_phi (P := exactLik F xs) (nF := (xs.map Prod.snd).sum) (run := runList F cs) (θ := θ₀) (fun j hj => ⟨(run_ok hD j hj).1, (run_ok hD j hj).2 _ hθ₀⟩) hφ₀

/-- **Theorem 5** of limited_share.rst. Let there be an exact failure and a running unit. A member at which the slope in `θ` is 0 and that in `φ` is 0, or at least 0 with `p = 1`, is above every other member. So there is only one such, and no other peak (`limited_share_peak_flat`). -/
theorem limited_share_only_peak {xs cs : List (ℝ × ℝ)} (hD : FamData F xs cs) (hcs : cs ≠ []) {θ₀ : κ → ℝ} (hθ₀ : θ₀ ∈ F.Ω) {φ₀ : ℝ} (hφ₀ : φ₀ ≤ 0) (h : FlatPoint F xs cs θ₀ φ₀) {θ : κ → ℝ} (hθ : θ ∈ F.Ω) {φ : ℝ} (hφ : φ ≤ 0) (hne : (θ, φ) ≠ (θ₀, φ₀)) :
    famLik F xs cs θ φ < famLik F xs cs θ₀ φ₀ := by
  obtain ⟨h1, s, h2, h3⟩ := h
  have hrun := run_ok hD
  -- the slope in `φ` is `n_F - W`
  have hs := h2.unique (fam_slope_phi hD hθ₀ hφ₀)
  have hW : 0 ≤ (xs.map Prod.snd).sum - pullSum (runList F cs) θ₀ φ₀ := by rw [← hs]; rcases h3 with h3 | h3 <;> [exact h3.ge; exact h3.1]
  have hmid : ((xs.map Prod.snd).sum - pullSum (runList F cs) θ₀ φ₀) * (φ - φ₀) ≤ 0 := by
    rcases h3 with h3 | ⟨-, h3⟩
    · rw [← hs, h3, zero_mul]
    · exact mul_nonpos_of_nonneg_of_nonpos hW (by linarith)
  have hconc := tilt_concave hD hcs hθ₀ hφ₀ (by linarith)
  -- `U` is flat at `θ₀`, so it is lower at every other `θ`
  have hU : θ ≠ θ₀ → tiltLik (exactLik F xs) (runList F cs) θ₀ φ₀ θ < tiltLik (exactLik F xs) (runList F cs) θ₀ φ₀ θ₀ := fun hne' => by
    set U := tiltLik (exactLik F xs) (runList F cs) θ₀ φ₀ with hUdef
    have line : ∀ θ ∈ F.Ω, U θ ≤ U θ₀ := fun θ hθ => by
      obtain ⟨d, e1, e2⟩ := slopes_agree hD hθ₀ hφ₀ (θ - θ₀)
      have e3 := (h1 (θ - θ₀)).unique e1
      rw [← e3] at e2
      have hc : ConcaveOn ℝ (Icc (0 : ℝ) 1) fun t : ℝ => U (θ₀ + t • (θ - θ₀)) := by
        refine ⟨convex_Icc 0 1, fun x hx y hy a b ha hb hab => ?_⟩
        have inΩ : ∀ x ∈ Icc (0 : ℝ) 1, θ₀ + x • (θ - θ₀) ∈ F.Ω := fun x hx => by
          have := F.convex hθ₀ hθ (sub_nonneg.mpr hx.2) hx.1 (by ring)
          have e : (1 - x) • θ₀ + x • θ = θ₀ + x • (θ - θ₀) := by rw [sub_smul, one_smul, smul_sub]; abel
          rwa [e] at this
        have := hconc.concaveOn.2 (inΩ x hx) (inΩ y hy) ha hb hab
        have e : a • (θ₀ + x • (θ - θ₀)) + b • (θ₀ + y • (θ - θ₀)) = θ₀ + (a • x + b • y) • (θ - θ₀) := by
          rw [smul_add, smul_add, smul_smul, smul_smul, smul_eq_mul, smul_eq_mul, add_smul, add_add_add_comm, ← add_smul, hab, one_smul]
        rw [e] at this; exact this
      have := flat_line hc e2 (right_mem_Icc.mpr zero_le_one)
      simpa using this
    have hm := hconc.2 hθ hθ₀ hne' (by norm_num : (0 : ℝ) < 1 / 2) (by norm_num : (0 : ℝ) < 1 / 2) (by norm_num)
    have := line _ (F.convex hθ hθ₀ (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num))
    simp only [smul_eq_mul] at hm
    linarith
  have ht := tangents (P := exactLik F xs) (nF := (xs.map Prod.snd).sum) hrun hθ₀ hθ hφ₀ hφ
  by_cases hθe : θ = θ₀
  · -- the same `θ`: strictly concave in `φ`
    subst hθe
    have hφne : φ ≠ φ₀ := fun e => hne (by rw [e])
    obtain ⟨c0, hc0⟩ := List.exists_mem_of_ne_nil cs hcs
    have each : ∀ j ∈ runList F cs, j.1 * log (1 - exp (φ + j.2 θ)) < j.1 * log (1 - exp (φ₀ + j.2 θ)) - j.1 * pull (φ₀ + j.2 θ) * (φ - φ₀) := fun j hj => by
      obtain ⟨n0, n1⟩ := hrun j hj
      have n1 := n1 θ hθ
      have := mul_lt_mul_of_pos_left ((chance_tangent (u := φ + j.2 θ) (v := φ₀ + j.2 θ) (by linarith) (by linarith)).2 fun e => hφne (by linarith)) n0
      have e : φ + j.2 θ - (φ₀ + j.2 θ) = φ - φ₀ := by ring
      rw [e] at this; linarith
    have hj0 : ((c0.2, fun θ => F.B c0.1 θ - F.A θ) : ℝ × ((κ → ℝ) → ℝ)) ∈ runList F cs := List.mem_map.mpr ⟨c0, hc0, rfl⟩
    have l1 := List.sum_lt_sum _ _ (fun j hj => (each j hj).le) ⟨_, hj0, each _ hj0⟩
    have l2 : ((runList F cs).map fun j => j.1 * log (1 - exp (φ₀ + j.2 θ)) - j.1 * pull (φ₀ + j.2 θ) * (φ - φ₀)).sum = ((runList F cs).map fun j => j.1 * log (1 - exp (φ₀ + j.2 θ))).sum - pullSum (runList F cs) θ φ₀ * (φ - φ₀) := by
      unfold pullSum; clear l1 hj0 each hrun hs hW hmid hconc hU ht h2 h1
      induction runList F cs with
      | nil => simp
      | cons j l ih => simp only [List.map_cons, List.sum_cons, ih]; ring
    rw [l2] at l1
    unfold famLik handLik
    linarith
  · have := hU hθe
    unfold famLik; linarith

/-- **At a peak the slopes are so**: a member that no member near it beats is a `FlatPoint`. -/
theorem limited_share_peak_flat {xs cs : List (ℝ × ℝ)} (hD : FamData F xs cs) {θ₀ : κ → ℝ} (hθ₀ : θ₀ ∈ F.Ω) {φ₀ : ℝ} (hφ₀ : φ₀ ≤ 0) (h : IsTopOf (fun q : (κ → ℝ) × ℝ => famLik F xs cs q.1 q.2) (F.Ω ×ˢ Iic 0) (θ₀, φ₀)) : FlatPoint F xs cs θ₀ φ₀ := by
  have hrun := run_ok hD
  constructor
  · intro v
    obtain ⟨d, e1, -⟩ := slopes_agree hD hθ₀ hφ₀ v
    have hmax : IsLocalMax (fun t : ℝ => famLik F xs cs (θ₀ + t • v) φ₀) 0 := by
      have c : Continuous fun t : ℝ => ((θ₀ + t • v, φ₀) : (κ → ℝ) × ℝ) := by fun_prop
      have c0 : Tendsto (fun t : ℝ => ((θ₀ + t • v, φ₀) : (κ → ℝ) × ℝ)) (𝓝 0) (𝓝 (θ₀, φ₀)) := by simpa using c.tendsto 0
      have near : ∀ᶠ t in 𝓝 (0 : ℝ), θ₀ + t • v ∈ F.Ω := (by fun_prop : Continuous fun t : ℝ => θ₀ + t • v).continuousAt.eventually (F.open_Ω.mem_nhds (by simpa using hθ₀))
      filter_upwards [c0.eventually h.2, near] with t h1 h2
      have := h1 ⟨h2, hφ₀⟩
      simpa using this
    have := hmax.hasDerivAt_eq_zero e1
    rwa [this] at e1
  · have hd := slope_phi (P := exactLik F xs) (nF := (xs.map Prod.snd).sum) (run := runList F cs) (θ := θ₀) (fun j hj => ⟨(hrun j hj).1, (hrun j hj).2 _ hθ₀⟩) hφ₀
    refine ⟨_, hd, ?_⟩
    have c0 : Tendsto (fun φ : ℝ => ((θ₀, φ) : (κ → ℝ) × ℝ)) (𝓝 φ₀) (𝓝 (θ₀, φ₀)) := (by fun_prop : Continuous fun φ : ℝ => ((θ₀, φ) : (κ → ℝ) × ℝ)).tendsto φ₀
    have near : ∀ᶠ φ in 𝓝 φ₀, φ ≤ 0 → famLik F xs cs θ₀ φ ≤ famLik F xs cs θ₀ φ₀ := by
      filter_upwards [c0.eventually h.2] with φ h1 h2 using h1 ⟨hθ₀, h2⟩
    rcases eq_or_lt_of_le hφ₀ with e | hlt
    · right
      refine ⟨?_, e⟩
      -- from the left it does not fall
      by_contra hneg
      have h1 := (hasDerivAt_iff_tendsto_slope.mp hd).eventually (gt_mem_nhds (not_le.mp hneg))
      obtain ⟨φ, ⟨h2, h3⟩, h4⟩ := (((h1.filter_mono (nhdsWithin_mono φ₀ fun z hz => ne_of_lt hz)).and (near.filter_mono nhdsWithin_le_nhds)).and (self_mem_nhdsWithin (s := Iio φ₀))).exists
      have h4 : φ < φ₀ := h4
      rw [slope_def_field] at h2
      have h5 := h3 (by linarith)
      have h6 : 0 ≤ (famLik F xs cs θ₀ φ - famLik F xs cs θ₀ φ₀) / (φ - φ₀) := div_nonneg_of_nonpos (by linarith) (by linarith)
      exact absurd h2 (not_lt.mpr h6)
    · left
      refine IsLocalMax.hasDerivAt_eq_zero (f := fun φ => famLik F xs cs θ₀ φ) ?_ hd
      filter_upwards [near, Iio_mem_nhds hlt] with φ h1 h2 using h1 (le_of_lt h2)

end Peak

end Surpyval.LimitedShareOnePeak

#print axioms Surpyval.LimitedShareOnePeak.ExpFam.limited_share_convex
#print axioms Surpyval.LimitedShareOnePeak.limited_share_only_peak
#print axioms Surpyval.LimitedShareOnePeak.limited_share_peak_flat
