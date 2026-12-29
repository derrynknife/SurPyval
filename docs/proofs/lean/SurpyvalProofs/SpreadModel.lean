import SurpyvalProofs.SpreadLaws

/-!
# `Distributional`: a spread on covariates

The model of the third part of `docs/proofs/additive_distributional.rst`, and Theorems D1 (`spread_groups`, `spread_groups_best_iff`) and D3 (`spread_no_limit`). The law of `y`, the age or its log,
has the place `x ⬝ᵥ m` and one over its spread is `b = b0 e ^ (w ⬝ᵥ g)`. Rows are failures at known ages, units still running and units found failed, all watched from the start.

The page measures `w` from its mean over the failures (`Centred`). Any data are such data with another `b0` (`lik_centre`).
-/

open Real Set Filter Topology Matrix

namespace Surpyval.SpreadModel

open SpreadLaws

/-- The data: for each unit its weight, its age on the scale of the law (`SpreadLaw.y`), what is known of it there, the covariates `x` of its place (a 1 among them) and those of its spread, `w`. -/
structure SpreadData (ι : Type*) (p q : ℕ) where
  n : ι → ℝ
  y : ι → ℝ
  known : ι → Known
  x : ι → Fin p → ℝ
  w : ι → Fin q → ℝ

variable {ι : Type*} [Fintype ι] {p q : ℕ}

/-- One over the spread of unit `i` (a Weibull's shape). -/
noncomputable def SpreadData.b (D : SpreadData ι p q) (b0 : ℝ) (g : Fin q → ℝ) (i : ι) : ℝ := b0 * exp (g ⬝ᵥ D.w i)

/-- What a unit adds with the place `μ` and one over the spread `b`: the log of the density, `b g(z)`, of the chance to be above, or of that to be below. (The density of an age whose log has the law has `1 / x` too:
a constant.) -/
noncomputable def rowLik (L : SpreadLaw) (D : SpreadData ι p q) (i : ι) (b μ : ℝ) : ℝ :=
  open Classical in D.n i * ((if D.known i = .failed then log b else 0) + L.add (D.known i) (b * (D.y i - μ)))

/-- The log-likelihood. -/
noncomputable def lik (L : SpreadLaw) (D : SpreadData ι p q) (b0 : ℝ) (m : Fin p → ℝ) (g : Fin q → ℝ) : ℝ := ∑ i, rowLik L D i (D.b b0 g i) (m ⬝ᵥ D.x i)

/-- A best answer. -/
def IsSpreadBest (L : SpreadLaw) (D : SpreadData ι p q) (b0 : ℝ) (m : Fin p → ℝ) (g : Fin q → ℝ) : Prop :=
  0 < b0 ∧ ∀ b0' m' g', 0 < b0' → lik L D b0' m' g' ≤ lik L D b0 m g

/-- The data make sense: weights above 0, and a failure at a known age. -/
structure SpreadData.Legal (D : SpreadData ι p q) : Prop where
  n_pos : ∀ i, 0 < D.n i
  some_failed : ∃ i, D.known i = .failed

/-- The weight of the failures, `R`. -/
noncomputable def SpreadData.R (D : SpreadData ι p q) : ℝ := open Classical in ∑ i with D.known i = .failed, D.n i

lemma R_pos {D : SpreadData ι p q} (hD : D.Legal) : 0 < D.R := by
  obtain ⟨j, hj⟩ := hD.some_failed
  exact Finset.sum_pos (fun i _ => hD.n_pos i) ⟨j, by simp [hj]⟩

/-- The covariates of the spread add to 0 over the failures, by weight. -/
def Centred (D : SpreadData ι p q) : Prop := open Classical in ∑ i with D.known i = .failed, D.n i • D.w i = 0

/-- The page's form of the log-likelihood: `R log b0`, and the sum of the `l_i(z_i)`. -/
lemma lik_centred (L : SpreadLaw) {D : SpreadData ι p q} (hc : Centred D) {b0 : ℝ} (hb : 0 < b0) (m : Fin p → ℝ) (g : Fin q → ℝ) :
    lik L D b0 m g = D.R * log b0 + ∑ i, D.n i * L.add (D.known i) (D.b b0 g i * (D.y i - m ⬝ᵥ D.x i)) := by
  classical
  have h1 : ∑ i with D.known i = .failed, D.n i * (g ⬝ᵥ D.w i) = 0 := by
    have := congrArg (fun v => g ⬝ᵥ v) hc
    simpa [dotProduct_sum, dotProduct_smul] using this
  unfold lik rowLik
  simp only [mul_add, Finset.sum_add_distrib, mul_ite, mul_zero]
  congr 1
  rw [← Finset.sum_filter]
  have h2 : ∀ i ∈ Finset.univ.filter fun i => D.known i = .failed, D.n i * log (D.b b0 g i) = D.n i * log b0 + D.n i * (g ⬝ᵥ D.w i) := fun i _ => by
    rw [SpreadData.b, log_mul hb.ne' (exp_ne_zero _), log_exp]; ring
  rw [Finset.sum_congr rfl h2, Finset.sum_add_distrib, h1, add_zero, ← Finset.sum_mul, SpreadData.R]

/-- The mean of `w` over the failures, by weight, and the data measured from it. -/
noncomputable def SpreadData.mean (D : SpreadData ι p q) : Fin q → ℝ := open Classical in (1 / D.R) • ∑ i with D.known i = .failed, D.n i • D.w i
noncomputable def SpreadData.centre (D : SpreadData ι p q) : SpreadData ι p q := { D with w := fun i => D.w i - D.mean }

/-- Measuring `w` from another point changes only what `b0` stands for, so any data are such as the page has them. -/
lemma lik_centre (L : SpreadLaw) {D : SpreadData ι p q} (hD : D.Legal) (b0 : ℝ) (m : Fin p → ℝ) (g : Fin q → ℝ) :
    Centred D.centre ∧ lik L D b0 m g = lik L D.centre (b0 * exp (g ⬝ᵥ D.mean)) m g := by
  classical
  have hR := (R_pos hD).ne'
  constructor
  · have e : ∑ i with D.known i = .failed, D.n i • (D.w i - D.mean) = ∑ i with D.known i = .failed, D.n i • D.w i - D.R • D.mean := by
      simp only [smul_sub, Finset.sum_sub_distrib, ← Finset.sum_smul, SpreadData.R]
    show ∑ i with D.known i = .failed, D.n i • (D.w i - D.mean) = 0
    rw [e, SpreadData.mean, smul_smul, mul_one_div_cancel hR, one_smul, sub_self]
  · refine Finset.sum_congr rfl fun i _ => ?_
    have e : D.b b0 g i = D.centre.b (b0 * exp (g ⬝ᵥ D.mean)) g i := by
      simp only [SpreadData.b, SpreadData.centre, dotProduct_sub, exp_sub]
      field_simp
    rw [e]; rfl

/-! ## Theorem D1 -/

section Groups

variable {S : Type*} [Fintype S] [DecidableEq S]

/-- The log-likelihood of the group `s` alone, with one over the spread `b` and a place `x ⬝ᵥ m` of its own. -/
noncomputable def groupLik (L : SpreadLaw) (D : SpreadData ι p q) (grp : ι → S) (s : S) (b : ℝ) (m : Fin p → ℝ) : ℝ :=
  ∑ i with grp i = s, rowLik L D i b (m ⬝ᵥ D.x i)

/-- A best answer of the group alone. -/
def IsGroupBest (L : SpreadLaw) (D : SpreadData ι p q) (grp : ι → S) (s : S) (b : ℝ) (m : Fin p → ℝ) : Prop :=
  0 < b ∧ ∀ b' m', 0 < b' → groupLik L D grp s b' m' ≤ groupLik L D grp s b m

/-- The rows `x` of the group `s`, `X_s`. -/
def groupRows (D : SpreadData ι p q) (grp : ι → S) (s : S) : Matrix {i // grp i = s} (Fin p) ℝ := Matrix.of fun i => D.x i

variable {D : SpreadData ι p q} {grp : ι → S} {ws : S → Fin q → ℝ}

/-- **Theorem D1** of additive_distributional.rst, the product. If the rows `w` are those of groups, the log-likelihood is a sum of one to a group, each with a spread of its own. -/
theorem spread_groups (L : SpreadLaw) (hw : ∀ i, D.w i = ws (grp i)) (b0 : ℝ) (m : Fin p → ℝ) (g : Fin q → ℝ) :
    lik L D b0 m g = ∑ s, groupLik L D grp s (b0 * exp (g ⬝ᵥ ws s)) m := by
  unfold lik groupLik
  rw [← Finset.sum_fiberwise_of_maps_to (fun i _ => Finset.mem_univ (grp i))]
  refine Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun i hi => ?_
  rw [SpreadData.b, hw, (Finset.mem_filter.1 hi).2]

omit [DecidableEq S] in
/-- As many independent rows `(1, w)` as there are parameters of the spread give every choice of a spread to a group, each once. -/
lemma spreads_free (hq : Fintype.card S = q + 1) (hind : LinearIndependent ℝ fun s => ((1 : ℝ), ws s)) (θ : S → ℝ) : ∃ (a : ℝ) (g : Fin q → ℝ), ∀ s, a + g ⬝ᵥ ws s = θ s := by
  let φ : (ℝ × (Fin q → ℝ)) →ₗ[ℝ] (S → ℝ) :=
    { toFun := fun v s => v.1 + v.2 ⬝ᵥ ws s
      map_add' := fun u v => by ext s; simp only [Prod.fst_add, Prod.snd_add, add_dotProduct, Pi.add_apply]; ring
      map_smul' := fun c v => by ext s; simp only [Prod.smul_fst, Prod.smul_snd, smul_dotProduct, smul_eq_mul, Pi.smul_apply, RingHom.id_apply]; ring }
  have hdim : Module.finrank ℝ (ℝ × (Fin q → ℝ)) = Module.finrank ℝ (S → ℝ) := by simp [hq, add_comm]
  -- the rows span, so only 0 goes to 0
  have hspan : Submodule.span ℝ (range fun s => ((1 : ℝ), ws s)) = ⊤ := hind.span_eq_top_of_card_eq_finrank' (by rw [hdim]; simp)
  have hinj : Function.Injective φ := by
    rw [← LinearMap.ker_eq_bot, LinearMap.ker_eq_bot']
    intro v hv
    have h1 : ∀ u ∈ Submodule.span ℝ (range fun s => ((1 : ℝ), ws s)), v.1 * u.1 + v.2 ⬝ᵥ u.2 = 0 := by
      intro u hu
      induction hu using Submodule.span_induction with
      | mem u h => obtain ⟨s, rfl⟩ := h; have := congrFun hv s; simpa [φ] using this
      | zero => simp
      | add u u' _ _ h h' => simp only [Prod.fst_add, Prod.snd_add, dotProduct_add]; linarith
      | smul c u _ h => simp only [Prod.smul_fst, Prod.smul_snd, dotProduct_smul, smul_eq_mul]; linear_combination c * h
    have h2 := h1 v (by rw [hspan]; exact Submodule.mem_top)
    have h3 : 0 ≤ v.2 ⬝ᵥ v.2 := Finset.sum_nonneg fun i _ => mul_self_nonneg _
    have h4 : v.1 = 0 := mul_self_eq_zero.1 (le_antisymm (by linarith) (mul_self_nonneg _))
    have h5 : v.2 ⬝ᵥ v.2 = 0 := by rw [h4] at h2; linarith
    exact Prod.ext h4 (dotProduct_self_eq_zero.1 h5)
  obtain ⟨v, hv⟩ := (LinearMap.injective_iff_surjective_of_finrank_eq_finrank hdim).1 hinj θ
  exact ⟨v.1, v.2, fun s => congrFun hv s⟩

/-- If the ranks of the groups' rows add to the number of columns, which are independent, the groups' places are free of each other. -/
lemma places_free (hcol : ∀ m : Fin p → ℝ, (∀ i, m ⬝ᵥ D.x i = 0) → m = 0) (hrank : ∑ s, (groupRows D grp s).rank = p) (ms : S → Fin p → ℝ) :
    ∃ m : Fin p → ℝ, ∀ i, m ⬝ᵥ D.x i = ms (grp i) ⬝ᵥ D.x i := by
  let φ : ∀ s, (Fin p → ℝ) →ₗ[ℝ] LinearMap.range (groupRows D grp s).mulVecLin := fun s => (groupRows D grp s).mulVecLin.rangeRestrict
  let Φ : (Fin p → ℝ) →ₗ[ℝ] ∀ s, LinearMap.range (groupRows D grp s).mulVecLin := LinearMap.pi φ
  have hval : ∀ m s (i : {i // grp i = s}), ((φ s m : LinearMap.range (groupRows D grp s).mulVecLin) : {i // grp i = s} → ℝ) i = m ⬝ᵥ D.x i := fun m s i => by
    change ((groupRows D grp s).mulVecLin m) i = _
    rw [mulVecLin_apply]; exact dotProduct_comm _ _
  have hdim : Module.finrank ℝ (Fin p → ℝ) = Module.finrank ℝ (∀ s, LinearMap.range (groupRows D grp s).mulVecLin) := by
    have e : ∑ s, Module.finrank ℝ (LinearMap.range (groupRows D grp s).mulVecLin) = p := by simpa only [finrank_range_mulVecLin] using hrank
    exact (Module.finrank_fin_fun ℝ).trans (e.symm.trans (Module.finrank_pi_fintype ℝ).symm)
  have hinj : Function.Injective Φ := by
    rw [← LinearMap.ker_eq_bot, LinearMap.ker_eq_bot']
    intro m hm
    refine hcol m fun i => ?_
    have h1 : φ (grp i) m = 0 := congrFun hm (grp i)
    have h2 := hval m (grp i) ⟨i, rfl⟩
    rw [h1] at h2; exact h2.symm
  obtain ⟨m, hm⟩ := (LinearMap.injective_iff_surjective_of_finrank_eq_finrank hdim).1 hinj fun s => φ s (ms s)
  refine ⟨m, fun i => ?_⟩
  have h1 : φ (grp i) m = φ (grp i) (ms (grp i)) := congrFun hm (grp i)
  rw [← hval m (grp i) ⟨i, rfl⟩, ← hval (ms (grp i)) (grp i) ⟨i, rfl⟩, h1]

/-- **Theorem D1** of additive_distributional.rst. Let the distinct rows of `w`, with a 1 before each, be independent and as many as the spread has parameters, and let the ranks of the groups' rows `x` add to the number of
columns, which are independent. Then an answer is best exactly if it is best in each group, and there is a best answer exactly if each group has one. -/
theorem spread_groups_best_iff (L : SpreadLaw) (hw : ∀ i, D.w i = ws (grp i)) (hq : Fintype.card S = q + 1) (hind : LinearIndependent ℝ fun s => ((1 : ℝ), ws s))
    (hcol : ∀ m : Fin p → ℝ, (∀ i, m ⬝ᵥ D.x i = 0) → m = 0) (hrank : ∑ s, (groupRows D grp s).rank = p) :
    (∀ b0 m g, 0 < b0 → (IsSpreadBest L D b0 m g ↔ ∀ s, IsGroupBest L D grp s (b0 * exp (g ⬝ᵥ ws s)) m)) ∧
      ((∃ b0 m g, IsSpreadBest L D b0 m g) ↔ ∀ s, ∃ b m, IsGroupBest L D grp s b m) := by
  -- any answers of the groups are those of one member
  have hfree : ∀ (bs : S → ℝ) (ms : S → Fin p → ℝ), (∀ s, 0 < bs s) → ∃ b0 m g, 0 < b0 ∧ (∀ s, b0 * exp (g ⬝ᵥ ws s) = bs s) ∧ ∀ s, groupLik L D grp s (bs s) m = groupLik L D grp s (bs s) (ms s) := by
    intro bs ms hb
    obtain ⟨a, g, hg⟩ := spreads_free hq hind fun s => log (bs s)
    obtain ⟨m, hm⟩ := places_free hcol hrank ms
    refine ⟨exp a, m, g, exp_pos a, fun s => by rw [← exp_add, hg, exp_log (hb s)], fun s => Finset.sum_congr rfl fun i hi => ?_⟩
    rw [hm, (Finset.mem_filter.1 hi).2]
  have h1 : ∀ b0 m g, 0 < b0 → (IsSpreadBest L D b0 m g ↔ ∀ s, IsGroupBest L D grp s (b0 * exp (g ⬝ᵥ ws s)) m) := by
    intro b0 m g hb
    constructor
    · intro h s
      refine ⟨mul_pos hb (exp_pos _), fun b' m' hb' => ?_⟩
      obtain ⟨b1, m1, g1, hb1, e1, e2⟩ := hfree (fun t => if t = s then b' else b0 * exp (g ⬝ᵥ ws t)) (fun t => if t = s then m' else m) fun t => by
        split_ifs; exacts [hb', mul_pos hb (exp_pos _)]
      have h2 := h.2 b1 m1 g1 hb1
      rw [spread_groups L hw, spread_groups L hw] at h2
      simp only [e1, e2] at h2
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ s), ← Finset.add_sum_erase Finset.univ (fun s => groupLik L D grp s (b0 * exp (g ⬝ᵥ ws s)) m) (Finset.mem_univ s)] at h2
      simp only [ite_true] at h2
      have h3 : ∑ t ∈ Finset.univ.erase s, groupLik L D grp t (if t = s then b' else b0 * exp (g ⬝ᵥ ws t)) (if t = s then m' else m) =
          ∑ t ∈ Finset.univ.erase s, groupLik L D grp t (b0 * exp (g ⬝ᵥ ws t)) m :=
        Finset.sum_congr rfl fun t ht => by simp only [Finset.ne_of_mem_erase ht, ite_false]
      linarith
    · intro h
      refine ⟨hb, fun b' m' g' hb' => ?_⟩
      rw [spread_groups L hw, spread_groups L hw]
      exact Finset.sum_le_sum fun s _ => (h s).2 _ _ (mul_pos hb' (exp_pos _))
  refine ⟨h1, ⟨fun ⟨b0, m, g, h⟩ s => ⟨_, m, (h1 b0 m g h.1).1 h s⟩, fun h => ?_⟩⟩
  choose bs ms hs using h
  obtain ⟨b0, m, g, hb, e1, e2⟩ := hfree bs ms fun s => (hs s).1
  refine ⟨b0, m, g, (h1 b0 m g hb).2 fun s => ?_⟩
  rw [e1]
  exact ⟨(hs s).1, fun b' m' hb' => by rw [e2]; exact (hs s).2 b' m' hb'⟩

end Groups

/-! ## Theorem D3 -/

/-- **Theorem D3** of additive_distributional.rst. Let some direction `d` of the spread's coefficients and some place `m` have every failure with `w ⬝ᵥ d ≥ 0` at its place, every unit still running with `w ⬝ᵥ d ≥ 0` at most at its place, and
every one found failed at least there. Then the log-likelihood has no upper limit. (`w` measured from its mean over the failures. It is so for `d = 0` too.) -/
theorem spread_no_limit (L : SpreadLaw) {D : SpreadData ι p q} (hD : D.Legal) (hc : Centred D) {d : Fin q → ℝ} {m : Fin p → ℝ}
    (hf : ∀ i, D.known i = .failed → 0 ≤ d ⬝ᵥ D.w i → D.y i = m ⬝ᵥ D.x i) (hr : ∀ i, D.known i = .running → 0 ≤ d ⬝ᵥ D.w i → D.y i ≤ m ⬝ᵥ D.x i)
    (hg : ∀ i, D.known i = .found → 0 ≤ d ⬝ᵥ D.w i → m ⬝ᵥ D.x i ≤ D.y i) : ∀ M : ℝ, ∃ b0 m g, 0 < b0 ∧ M < lik L D b0 m g := by
  classical
  -- a number between 0 and every one below 0
  obtain ⟨τ, hτ, hτi⟩ : ∃ τ < 0, ∀ i, d ⬝ᵥ D.w i < 0 → d ⬝ᵥ D.w i < τ := by
    by_cases hne : (Finset.univ.filter fun i => d ⬝ᵥ D.w i < 0).Nonempty
    · obtain ⟨j, hj, hmax⟩ := Finset.exists_max_image _ (fun i => d ⬝ᵥ D.w i) hne
      have hj0 := (Finset.mem_filter.1 hj).2
      exact ⟨d ⬝ᵥ D.w j / 2, by linarith, fun i hi => by have := hmax i (Finset.mem_filter.2 ⟨Finset.mem_univ i, hi⟩); linarith⟩
    · exact ⟨-1, by norm_num, fun i hi => absurd ⟨i, Finset.mem_filter.2 ⟨Finset.mem_univ i, hi⟩⟩ hne⟩
  have hz : ∀ r i, D.b (exp (-(r * τ))) (r • d) i = exp (r * (d ⬝ᵥ D.w i - τ)) := fun r i => by
    rw [SpreadData.b, smul_dotProduct, smul_eq_mul, ← exp_add]; congr 1; ring
  -- every row stays bounded below
  have hrow : ∀ i, ∃ c, ∀ᶠ r : ℝ in atTop, c ≤ D.n i * L.add (D.known i) (D.b (exp (-(r * τ))) (r • d) i * (D.y i - m ⬝ᵥ D.x i)) := by
    intro i
    rcases lt_or_ge (d ⬝ᵥ D.w i) 0 with h | h
    · have h1 : Tendsto (fun r : ℝ => D.b (exp (-(r * τ))) (r • d) i * (D.y i - m ⬝ᵥ D.x i)) atTop (𝓝 (0 * (D.y i - m ⬝ᵥ D.x i))) := by
        simp only [hz]
        exact (tendsto_exp_atBot.comp (tendsto_id.atTop_mul_const_of_neg (by linarith [hτi i h]))).mul_const _
      rw [zero_mul] at h1
      have h2 := (((L.continuous_add (D.known i)).tendsto 0).comp h1).const_mul (D.n i)
      exact ⟨_, (h2.eventually_const_lt (sub_one_lt _)).mono fun r hr => hr.le⟩
    · refine ⟨D.n i * L.add (D.known i) 0, Eventually.of_forall fun r => mul_le_mul_of_nonneg_left ?_ (hD.n_pos i).le⟩
      have hb : 0 < D.b (exp (-(r * τ))) (r • d) i := by rw [hz]; exact exp_pos _
      cases hk : D.known i with
      | failed => rw [hf i hk h, sub_self, mul_zero]
      | running =>
        have h1 := mul_nonpos_of_nonneg_of_nonpos hb.le (sub_nonpos.2 (hr i hk h))
        have h2 := L.lc.strictMono.monotone h1
        exact log_le_log (by linarith [L.lc.F_lt_one 0]) (by linarith)
      | found =>
        have h1 := mul_nonneg hb.le (sub_nonneg.2 (hg i hk h))
        exact log_le_log (L.lc.F_pos 0) (L.lc.strictMono.monotone h1)
  choose c hc' using hrow
  intro M
  have h1 : Tendsto (fun r : ℝ => D.R * (-(r * τ)) + ∑ i, c i) atTop atTop := by
    refine tendsto_atTop_add_const_right _ _ (Tendsto.const_mul_atTop (R_pos hD) ?_)
    have : (fun r : ℝ => -(r * τ)) = fun r => r * -τ := by funext r; ring
    rw [this]; exact tendsto_id.atTop_mul_const (by linarith)
  obtain ⟨r, h2, h3⟩ := ((eventually_all.2 hc').and (h1.eventually_gt_atTop M)).exists
  refine ⟨exp (-(r * τ)), m, r • d, exp_pos _, h3.trans_le ?_⟩
  rw [lik_centred L hc (exp_pos _), log_exp]
  exact add_le_add le_rfl (Finset.sum_le_sum fun i _ => h2 i)

end Surpyval.SpreadModel

#print axioms Surpyval.SpreadModel.spread_groups
#print axioms Surpyval.SpreadModel.spread_groups_best_iff
#print axioms Surpyval.SpreadModel.spread_no_limit
