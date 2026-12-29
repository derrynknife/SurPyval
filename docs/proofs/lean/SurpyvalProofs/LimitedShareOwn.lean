import SurpyvalProofs.LimitedShareOnePeak

/-!
# One peak, in a family's own parameters

Theorem 5 of `docs/proofs/limited_share.rst` is about the numbers `θ` and `φ = log p`. Here the same is said of the parameters `m` that a family has and of `p`: `Own` is what the family has to be for that, and `LimitedShareFamilies.lean` shows it of the families of the page.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.LimitedShareOwn

open LimitedShareGap LimitedShareOnePeak

variable {κ M : Type} [Fintype κ] [TopologicalSpace M]

/-- The densities `dens m`, `m` in `S`, are the ones of `F`: `nat` takes `S` one-to-one to the natural parameters, continuously both ways (`inv` is the way back), and the density is `k(x) e^(θ · T(x))` times a number, with the total 1. -/
structure Own (F : ExpFam κ) (S : Set M) (nat : M → κ → ℝ) (inv : (κ → ℝ) → M) (dens : M → ℝ → ℝ) : Prop where
  onto : ∀ m ∈ S, nat m ∈ F.Ω
  fro : ∀ θ ∈ F.Ω, inv θ ∈ S
  left : ∀ m ∈ S, inv (nat m) = m
  right : ∀ θ ∈ F.Ω, nat (inv θ) = θ
  cont_to : ContinuousOn nat S
  cont_fro : ContinuousOn inv F.Ω
  form : ∀ m ∈ S, ∃ c : ℝ, 0 < c ∧ ∀ x ∈ F.X, dens m x = c * F.raw (nat m) x
  total : ∀ m ∈ S, ∫ x in F.X, dens m x = 1

/-- The chance of a failure by `c`, of those who can fail. -/
noncomputable def byAge (F : ExpFam κ) (dens : M → ℝ → ℝ) (m : M) (c : ℝ) : ℝ := ∫ x in F.X ∩ Iic c, dens m x

/-- The log-likelihood of failures `xs` and running units `cs`, each a time and a weight, when only the share `p` can fail. -/
noncomputable def ownLik (F : ExpFam κ) (dens : M → ℝ → ℝ) (xs cs : List (ℝ × ℝ)) (q : M × ℝ) : ℝ :=
  (xs.map fun x => x.2 * log (q.2 * dens q.1 x.1)).sum + (cs.map fun c => c.2 * log (1 - q.2 * byAge F dens q.1 c.1)).sum

variable {F : ExpFam κ} {S : Set M} {nat : M → κ → ℝ} {inv : (κ → ℝ) → M} {dens : M → ℝ → ℝ} {xs cs : List (ℝ × ℝ)}

/-- The number before `k(x) e^(θ · T(x))` is `e^(-A(θ))`. -/
lemma Own.eq (h : Own F S nat inv dens) (ne : F.X.Nonempty) {m : M} (hm : m ∈ S) : ∀ x ∈ F.X, dens m x = exp (-F.A (nat m)) * F.raw (nat m) x := by
  obtain ⟨c, hc, e⟩ := h.form m hm
  have mp := (ExpFam.part_univ ne).mass_pos (h.onto m hm)
  have t := h.total m hm
  rw [setIntegral_congr_fun F.open_X.measurableSet fun x hx => e x hx, integral_const_mul] at t
  have hm : F.mass univ (nat m) = ∫ x in F.X, F.raw (nat m) x := by unfold ExpFam.mass; rw [inter_univ]
  rw [← hm] at t
  have : c = exp (-F.A (nat m)) := by
    unfold ExpFam.A; rw [exp_neg, exp_log mp]; exact eq_inv_of_mul_eq_one_left t
  intro x hx; rw [e x hx, this]

lemma Own.byAge_eq (h : Own F S nat inv dens) {m : M} (hm : m ∈ S) {c : ℝ} (hc : c ∈ F.X) : byAge F dens m c = exp (F.B c (nat m) - F.A (nat m)) := by
  have mp := (ExpFam.part_Iic hc).mass_pos (h.onto m hm)
  unfold byAge
  rw [setIntegral_congr_fun (F.open_X.measurableSet.inter measurableSet_Iic) fun x hx => h.eq ⟨c, hc⟩ hm x hx.1, integral_const_mul, sub_eq_neg_add, exp_add]
  congr 1
  unfold ExpFam.B; rw [exp_log mp]; rfl

/-- With `θ` for the family's parameters and `φ = log p` the log-likelihood is that of Theorem 5. -/
lemma Own.lik (h : Own F S nat inv dens) (hD : FamData F xs cs) {m : M} (hm : m ∈ S) {p : ℝ} (hp : 0 < p) : ownLik F dens xs cs (m, p) = famLik F xs cs (nat m) (log p) := by
  have e1 : (xs.map fun x => x.2 * log (p * dens m x.1)).sum = exactLik F xs (nat m) + (xs.map Prod.snd).sum * log p := by
    have hx := fun x hx => (hD.exact x hx).1
    clear hD
    unfold exactLik
    induction xs with
    | nil => simp
    | cons x xs ih =>
      have hx0 := hx x List.mem_cons_self
      have r := F.raw_pos (nat m) hx0
      simp only [List.map_cons, List.sum_cons, ih fun y hy => hx y (List.mem_cons_of_mem _ hy)]
      rw [h.eq ⟨_, hx0⟩ hm _ hx0, log_mul hp.ne' (by positivity), log_mul (exp_pos _).ne' r.ne', log_exp]; ring
  have e2 : (cs.map fun c => c.2 * log (1 - p * byAge F dens m c.1)) = (runList F cs).map fun j => j.1 * log (1 - exp (log p + j.2 (nat m))) := by
    unfold runList; rw [List.map_map]
    refine List.map_congr_left fun c hc => ?_
    simp only [Function.comp]
    rw [h.byAge_eq hm (hD.running c hc).1, exp_add, exp_log hp]
  unfold ownLik famLik handLik
  simp only [e1, e2]

/-- **Theorem 5** of limited_share.rst, in the family's own parameters. Let there be an exact failure and a running unit. A peak is above every other member, so it is the only highest point and the only peak. -/
theorem limited_share_own_peak (h : Own F S nat inv dens) (hD : FamData F xs cs) (hcs : cs ≠ []) {m₀ : M} {p₀ : ℝ} (hp : IsTopOf (ownLik F dens xs cs) (S ×ˢ Ioc 0 1) (m₀, p₀)) {m : M} (hm : m ∈ S) {p : ℝ} (hp1 : p ∈ Ioc (0 : ℝ) 1) (hne : (m, p) ≠ (m₀, p₀)) :
    ownLik F dens xs cs (m, p) < ownLik F dens xs cs (m₀, p₀) := by
  obtain ⟨⟨hm₀, hp₀⟩, near⟩ := hp
  have hm₀ : m₀ ∈ S := hm₀
  have hp₀ : p₀ ∈ Ioc (0 : ℝ) 1 := hp₀
  rw [h.lik hD hm hp1.1, h.lik hD hm₀ hp₀.1]
  have top : IsTopOf (fun q : (κ → ℝ) × ℝ => famLik F xs cs q.1 q.2) (F.Ω ×ˢ Iic 0) (nat m₀, log p₀) := by
    refine ⟨⟨h.onto _ hm₀, log_nonpos hp₀.1.le hp₀.2⟩, ?_⟩
    have c : Tendsto (fun q : (κ → ℝ) × ℝ => (inv q.1, exp q.2)) (𝓝 (nat m₀, log p₀)) (𝓝 (m₀, p₀)) := by
      rw [nhds_prod_eq, nhds_prod_eq]
      refine Tendsto.prodMap (f := inv) (g := exp) ?_ ?_
      · have := (h.cont_fro.continuousAt (F.open_Ω.mem_nhds (h.onto _ hm₀))).tendsto
        rwa [h.left _ hm₀] at this
      · have := (continuous_exp.tendsto (log p₀))
        rwa [exp_log hp₀.1] at this
    filter_upwards [c.eventually near] with q hq hqS
    have := hq ⟨h.fro _ hqS.1, exp_pos _, exp_le_one_iff.mpr hqS.2⟩
    rw [h.lik hD (h.fro _ hqS.1) (exp_pos _), h.lik hD hm₀ hp₀.1, h.right _ hqS.1, log_exp] at this
    exact this
  refine limited_share_only_peak hD hcs (h.onto _ hm₀) (log_nonpos hp₀.1.le hp₀.2) (limited_share_peak_flat hD (h.onto _ hm₀) (log_nonpos hp₀.1.le hp₀.2) top) (h.onto _ hm) (log_nonpos hp1.1.le hp1.2) fun e => hne ?_
  have e1 : nat m = nat m₀ := congrArg Prod.fst e
  have e2 : log p = log p₀ := congrArg Prod.snd e
  rw [← h.left _ hm, ← h.left _ hm₀, e1, ← exp_log hp1.1, ← exp_log hp₀.1, e2]

/-- **With no running unit** (after Theorem 5): a share below 1 is worse than `p = 1`, and there the log-likelihood is strictly concave in `θ`. -/
theorem limited_share_none_running (hD : FamData F xs []) :
    (∀ θ φ, φ < 0 → famLik F xs [] θ φ < famLik F xs [] θ 0) ∧ StrictConcaveOn ℝ F.Ω fun θ => famLik F xs [] θ 0 := by
  obtain ⟨x0, hx0⟩ := List.exists_mem_of_ne_nil xs hD.one
  have npos : 0 < (xs.map Prod.snd).sum := List.sum_pos _ (fun n hn => by obtain ⟨x, hx, rfl⟩ := List.mem_map.mp hn; exact (hD.exact x hx).2) (by simpa using hD.one)
  have e0 : ∀ θ φ, famLik F xs [] θ φ = exactLik F xs θ + (xs.map Prod.snd).sum * φ := fun θ φ => by simp [famLik, handLik, runList]
  refine ⟨fun θ φ hφ => by rw [e0, e0]; have := mul_neg_of_pos_of_neg npos hφ; linarith, F.convex, fun θ hθ θ' hθ' hne s t hs ht hst => ?_⟩
  simp only [e0, mul_zero, add_zero, smul_eq_mul]
  have hc := (ExpFam.part_univ (F := F) ⟨_, (hD.exact x0 hx0).1⟩).strictConvex.2 hθ hθ' hne hs ht hst
  change F.A (s • θ + t • θ') < s * F.A θ + t * F.A θ' at hc
  have l1 : exactLik F xs (s • θ + t • θ') + (xs.map Prod.snd).sum * F.A (s • θ + t • θ') = s * (exactLik F xs θ + (xs.map Prod.snd).sum * F.A θ) + t * (exactLik F xs θ' + (xs.map Prod.snd).sum * F.A θ') := by
    have hx := fun x hx => (hD.exact x hx).1
    clear hD npos hx0 hc e0
    unfold exactLik
    induction xs with
    | nil => simp
    | cons x xs ih =>
      have k0 := F.pos _ (hx x List.mem_cons_self)
      have e3 : ∀ θ : κ → ℝ, log (F.raw θ x.1) = log (F.k x.1) + ∑ i, θ i * F.T x.1 i := fun θ => by unfold ExpFam.raw; rw [log_mul k0.ne' (exp_pos _).ne', log_exp]
      have e4 : ∑ i, (s • θ + t • θ') i * F.T x.1 i = s * ∑ i, θ i * F.T x.1 i + t * ∑ i, θ' i * F.T x.1 i := by
        rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
        exact Finset.sum_congr rfl fun i _ => by simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]; ring
      have := ih fun y hy => hx y (List.mem_cons_of_mem _ hy)
      simp only [List.map_cons, List.sum_cons, e3, e4]
      linear_combination this - (x.2 * log (F.k x.1)) * hst
  have := mul_lt_mul_of_pos_left hc npos
  linarith

end Surpyval.LimitedShareOwn

#print axioms Surpyval.LimitedShareOwn.limited_share_own_peak
#print axioms Surpyval.LimitedShareOwn.limited_share_none_running
