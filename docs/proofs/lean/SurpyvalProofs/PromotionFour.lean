import SurpyvalProofs.PromotionExists

/-!
# PromotionTime: the four families of Theorem 22

The Rayleigh, Gamma, LogNormal and InverseGaussian of `docs/proofs/counts.rst` have what `PromotionExists.lean` asks for. The edge `q = 0` is a hazard `e^k x` for the Rayleigh, `e^k x^(p - 1)` for the Gamma and the LogNormal, and `e^k e^(-p / x) x^(-3/2)` for the InverseGaussian.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.PromotionFour

open PromotionHazard PromotionRows PromotionEdge PromotionExists LimitedShareOnePeak LimitedShareOwn LimitedShareFamilies LimitedShareFamiliesMore

/-- Failures at two ages. -/
def AtTwoAges (A : Set ℝ) : Prop := ∃ x ∈ A, ∃ y ∈ A, x < y

/-- A failure. -/
def AtOneAge (A : Set ℝ) : Prop := A.Nonempty

/-! ## Sizes near the age 0 -/

lemma pow_int {s : ℝ} (hs : -1 < s) (x : ℝ) : IntegrableOn (fun u : ℝ => u ^ s) (Ioc 0 x) := by
  rcases le_or_gt x 0 with h | h
  · rw [Ioc_eq_empty (not_lt.mpr h)]; exact integrableOn_empty
  · exact (intervalIntegrable_iff_integrableOn_Ioc_of_le h.le).mp (intervalIntegral.intervalIntegrable_rpow' hs)

lemma pow_not_int {s x : ℝ} (hs : s ≤ -1) (hx : 0 < x) : ¬IntegrableOn (fun u : ℝ => u ^ s) (Ioc 0 x) := fun h =>
  absurd ((intervalIntegral.integrableOn_Ioo_rpow_iff hx).mp (h.mono_set Ioo_subset_Ioc_self)) (not_lt.mpr hs)

/-- A hazard of at least a number times `1 / u` near the age 0 is not finite. -/
lemma not_int_of_low {f : ℝ → ℝ} {c x : ℝ} (hc : 0 < c) (hx : 0 < x) (h : ∀ u, 0 < u → u ≤ x → u ≤ 1 → c * u ^ (-1 : ℝ) ≤ f u) : ¬IntegrableOn f (Ioc 0 x) := fun hi => by
  have m0 : 0 < min x 1 := lt_min hx one_pos
  refine pow_not_int le_rfl m0 ?_
  have hsub : Ioc 0 (min x 1) ⊆ Ioc 0 x := Ioc_subset_Ioc_right (min_le_left _ _)
  refine Integrable.mono' ((hi.mono_set hsub).const_mul c⁻¹) (((continuousOn_id.rpow_const fun u (hu : u ∈ Ioc 0 (min x 1)) => Or.inl hu.1.ne')).aestronglyMeasurable measurableSet_Ioc) ((ae_restrict_iff' measurableSet_Ioc).mpr (ae_of_all _ fun u hu => ?_))
  rw [Real.norm_of_nonneg (rpow_nonneg hu.1.le _), le_inv_mul_iff₀ hc]
  exact h u hu.1 (hu.2.trans (min_le_left _ _)) (hu.2.trans (min_le_right _ _))

/-- What is bounded up to `x` has a finite integral there. -/
lemma int_of_bdd {f : ℝ → ℝ} (hf : ContinuousOn f (Ioi 0)) {x B : ℝ} (hB : ∀ u, 0 < u → u ≤ x → |f u| ≤ B) : IntegrableOn f (Ioc 0 x) := by
  have hsub : Ioc 0 x ⊆ Ioi 0 := fun u hu => hu.1
  exact Integrable.mono' (integrableOn_const (C := B) measure_Ioc_lt_top.ne) ((hf.mono hsub).aestronglyMeasurable measurableSet_Ioc) ((ae_restrict_iff' measurableSet_Ioc).mpr (ae_of_all _ fun u hu => hB u hu.1 hu.2))

/-- `|log u|` and `e^(±c log u)` against powers of `u`. -/
lemma log_sizes {c u : ℝ} (hc : 0 < c) (hu : 0 < u) {σ : ℝ} (hσ : σ ∈ ({1, -1} : Set ℝ)) : |σ * log u| ≤ c⁻¹ * (u ^ c + u ^ (-c)) ∧ max 1 (exp (c * (σ * log u))) ≤ u ^ c + u ^ (-c) := by
  have e1 : u ^ c = exp (c * log u) := by rw [rpow_def_of_pos hu, mul_comm]
  have e2 : u ^ (-c) = exp (-(c * log u)) := by rw [rpow_def_of_pos hu]; congr 1; ring
  have p1 := exp_pos (c * log u)
  have p2 := exp_pos (-(c * log u))
  have a : |σ * log u| = |log u| := by rcases hσ with rfl | rfl <;> simp
  rw [e1, e2, a]
  have h1 : |c * log u| ≤ exp (c * log u) + exp (-(c * log u)) := by
    rcases abs_cases (c * log u) with ⟨h, _⟩ | ⟨h, _⟩ <;> rw [h]
    · linarith [add_one_le_exp (c * log u)]
    · linarith [add_one_le_exp (-(c * log u))]
  refine ⟨?_, max_le ?_ ?_⟩
  · rw [abs_mul, abs_of_pos hc] at h1
    rwa [le_inv_mul_iff₀ hc]
  · rcases le_total 0 (c * log u) with h | h
    · linarith [one_le_exp h]
    · linarith [one_le_exp (neg_nonneg.mpr h)]
  · rcases hσ with rfl | hσ
    · rw [one_mul]; linarith
    · rw [mem_singleton_iff] at hσ; subst hσ; rw [show c * (-1 * log u) = -(c * log u) by ring]; linarith

/-- Powers of `u` times `(u^c + u^(-c))²`, `c = p / 4`. -/
lemma pow_sizes_int {p : ℝ} (hp : 0 < p) (x : ℝ) : IntegrableOn (fun u : ℝ => u ^ (p - 1) * (u ^ (p / 4) + u ^ (-(p / 4))) ^ 2) (Ioc 0 x) := by
  have h : IntegrableOn (fun u : ℝ => u ^ (3 * p / 2 - 1) + 2 * u ^ (p - 1) + u ^ (p / 2 - 1)) (Ioc 0 x) := ((pow_int (by linarith) x).add ((pow_int (by linarith) x).const_mul 2)).add (pow_int (by linarith) x)
  refine h.congr_fun (fun u hu => ?_) measurableSet_Ioc
  have hu : 0 < u := hu.1
  simp only
  have e1 : u ^ (3 * p / 2 - 1) = u ^ (p - 1) * (u ^ (p / 4)) ^ 2 := by rw [← rpow_natCast, ← rpow_mul hu.le, ← rpow_add hu]; congr 1; push_cast; ring
  have e2 : u ^ (p / 2 - 1) = u ^ (p - 1) * (u ^ (-(p / 4))) ^ 2 := by rw [← rpow_natCast, ← rpow_mul hu.le, ← rpow_add hu]; congr 1; push_cast; ring
  have e3 : u ^ (p / 4) * u ^ (-(p / 4)) = 1 := by rw [← rpow_add hu, add_neg_cancel, rpow_zero]
  rw [e1, e2]; linear_combination (-2 * u ^ (p - 1)) * e3

lemma gamma_X : gammaFam.X = Ioi 0 := rfl
lemma logNormal_X : logNormalFam.X = Ioi 0 := rfl
lemma invGauss_X : invGaussFam.X = Ioi 0 := rfl
lemma rayleigh_X : rayleighFam.X = Ioi 0 := rfl

/-! ## The exponent on the edge -/

section
variable {F : ExpFam (Fin 2)} {hX : F.X = Ioi 0}

lemma dot_two (t : Option (Fin 2) → ℝ) (u : ℝ) : dot (hazOf F hX) t u = t none + t (some 0) * F.T u 0 + t (some 1) * F.T u 1 := by
  unfold dot; rw [Fintype.sum_option, Fin.sum_univ_two]; simp only [hazOf, mul_one]; ring

lemma haz_two {t : Option (Fin 2) → ℝ} {u : ℝ} (hu : 0 < u) : exp ((hazOf F hX).v t u) = exp (t none) * (F.k u * exp (t (some 0) * F.T u 0 + t (some 1) * F.T u 1)) := by
  rw [haz_exp hu]; unfold ExpFam.raw; rw [Fin.sum_univ_two]
end

lemma cont_T {κ : Type} [Fintype κ] {F : ExpFam κ} (hX : F.X = Ioi 0) (i : κ) : ContinuousOn (fun u => F.T u i) (Ioi 0) := by have := continuousOn_pi.mp F.cont_T i; rwa [hX] at this

/-- The functions whose integrals are asked for. -/
lemma cont_step {κ : Type} [Fintype κ] {F : ExpFam κ} (hX : F.X = Ioi 0) (t : Option κ → ℝ) (o : Option κ) (σ ε : ℝ) :
    ContinuousOn (fun u => exp ((hazOf F hX).v t u) * (|σ * (hazOf F hX).T u o| * max 1 (exp (ε * (σ * (hazOf F hX).T u o))))) (Ioi 0) := by
  have c : ContinuousOn (fun u => σ * (hazOf F hX).T u o) (Ioi 0) := continuousOn_const.mul (continuousOn_pi.mp (hazOf F hX).cont_T o)
  exact (cont_v t).rexp.mul (c.abs.mul (continuousOn_const.sup (continuousOn_const.mul c).rexp))

/-- For the free number `k` nothing has to be shown but that the hazard is finite. -/
lemma free_step {κ : Type} [Fintype κ] {F : ExpFam κ} {hX : F.X = Ioi 0} {t : Option κ → ℝ} (h : ∀ x, IntegrableOn (fun u => exp ((hazOf F hX).v t u)) (Ioc 0 x)) (σ x : ℝ) :
    IntegrableOn (fun u => exp ((hazOf F hX).v t u) * (|σ * (hazOf F hX).T u none| * max 1 (exp (1 * (σ * (hazOf F hX).T u none))))) (Ioc 0 x) := (h x).mul_const (|σ * 1| * max 1 (exp (1 * (σ * 1))))

/-! ## Gamma and LogNormal: a power of the age on the edge -/

section
variable {F : ExpFam (Fin 2)} {hX : F.X = Ioi 0}

/-- The edge of both: `e^k u^(p - 1)`. -/
lemma power_edge (hk : ∀ u, 0 < u → F.k u = u⁻¹) (h0 : ∀ u, F.T u 0 = log u) {t : Option (Fin 2) → ℝ} (ht : t (some 1) = 0) {u : ℝ} (hu : 0 < u) : exp ((hazOf F hX).v t u) = exp (t none) * u ^ (t (some 0) - 1) := by
  rw [haz_two hu, hk u hu, h0, ht, zero_mul, add_zero, rpow_sub_one hu.ne', rpow_def_of_pos hu, mul_comm (log u)]; ring

lemma power_edge_int (hk : ∀ u, 0 < u → F.k u = u⁻¹) (h0 : ∀ u, F.T u 0 = log u) {t : Option (Fin 2) → ℝ} (ht : t (some 1) = 0) (hp : 0 < t (some 0)) (x : ℝ) : IntegrableOn (fun u => exp ((hazOf F hX).v t u)) (Ioc 0 x) := by
  have i : IntegrableOn (fun u => exp (t none) * u ^ (t (some 0) - 1)) (Ioc 0 x) := (pow_int (by linarith) x).const_mul _
  exact i.congr_fun (fun u hu => (power_edge hk h0 ht hu.1).symm) measurableSet_Ioc

/-- A step in `p` or `q`: the function in it is at most a number times `(u^c + u^(-c))²`. -/
lemma power_step (hk : ∀ u, 0 < u → F.k u = u⁻¹) (h0 : ∀ u, F.T u 0 = log u) {t : Option (Fin 2) → ℝ} (ht : t (some 1) = 0) (hp : 0 < t (some 0)) {o : Option (Fin 2)} {σ ε C : ℝ}
    (hle : ∀ u, 0 < u → |σ * (hazOf F hX).T u o| * max 1 (exp (ε * (σ * (hazOf F hX).T u o))) ≤ C * (u ^ (t (some 0) / 4) + u ^ (-(t (some 0) / 4))) ^ 2) (x : ℝ) :
    IntegrableOn (fun u => exp ((hazOf F hX).v t u) * (|σ * (hazOf F hX).T u o| * max 1 (exp (ε * (σ * (hazOf F hX).T u o))))) (Ioc 0 x) := by
  have hsub : Ioc 0 x ⊆ Ioi 0 := fun u hu => hu.1
  refine Integrable.mono' ((pow_sizes_int hp x).const_mul (exp (t none) * C)) (((cont_step hX t o σ ε).mono hsub).aestronglyMeasurable measurableSet_Ioc) ((ae_restrict_iff' measurableSet_Ioc).mpr (ae_of_all _ fun u hu => ?_))
  have hu : 0 < u := hu.1
  rw [Real.norm_of_nonneg (by positivity), power_edge hk h0 ht hu]
  calc _ ≤ exp (t none) * u ^ (t (some 0) - 1) * (C * (u ^ (t (some 0) / 4) + u ^ (-(t (some 0) / 4))) ^ 2) := mul_le_mul_of_nonneg_left (hle u hu) (by have := rpow_nonneg hu.le (t (some 0) - 1); positivity)
    _ = _ := by ring

lemma power_log (h0 : ∀ u, F.T u 0 = log u) {p : ℝ} (hp : 0 < p) {σ : ℝ} (hσ : σ ∈ ({1, -1} : Set ℝ)) {u : ℝ} (hu : 0 < u) :
    |σ * (hazOf F hX).T u (some 0)| * max 1 (exp (p / 4 * (σ * (hazOf F hX).T u (some 0)))) ≤ (p / 4)⁻¹ * (u ^ (p / 4) + u ^ (-(p / 4))) ^ 2 := by
  have e : (hazOf F hX).T u (some 0) = log u := h0 u
  obtain ⟨h1, h2⟩ := log_sizes (c := p / 4) (by positivity) hu hσ
  rw [e]
  have z : 0 ≤ u ^ (p / 4) + u ^ (-(p / 4)) := add_nonneg (rpow_nonneg hu.le _) (rpow_nonneg hu.le _)
  calc _ ≤ (p / 4)⁻¹ * (u ^ (p / 4) + u ^ (-(p / 4))) * (u ^ (p / 4) + u ^ (-(p / 4))) := mul_le_mul h1 h2 (by positivity) (mul_nonneg (by positivity) z)
    _ = _ := by ring
end

/-- Two zeros of `k + p log u + q g(u)`, `q ≤ 0`, between which `g` is below the mean of its ends at `√(x y)`. -/
lemma two_zeros {k p q x y g1 g2 g : ℝ} (hx : 0 < x) (hxy : x < y) (hq : q ≤ 0) (hg : g < (g1 + g2) / 2) (z1 : k + p * log x + q * g1 = 0) (z2 : k + p * log y + q * g2 = 0) (low : k + p * log (√(x * y)) + q * g ≤ 0) : q = 0 := by
  have hy := hx.trans hxy
  have e : log √(x * y) = (log x + log y) / 2 := by rw [log_sqrt (mul_pos hx hy).le, log_mul hx.ne' hy.ne']
  rw [e] at low
  by_contra hne
  have : q < 0 := lt_of_le_of_ne hq hne
  nlinarith

lemma between_sqrt {x y : ℝ} (hx : 0 < x) (hxy : x < y) : 0 < √(x * y) ∧ √(x * y) < y ∧ √(x * y) < (x + y) / 2 := by
  have hy := hx.trans hxy
  refine ⟨sqrt_pos.mpr (mul_pos hx hy), ?_, ?_⟩
  · rw [sqrt_lt' hy]; nlinarith
  · rw [sqrt_lt' (by linarith)]; nlinarith [sq_pos_of_pos (sub_pos.mpr hxy)]

lemma zero_vec {δ : Option (Fin 2) → ℝ} (a : δ none = 0) (b : δ (some 0) = 0) (c : δ (some 1) = 0) : δ = 0 := by
  funext o; match o with
  | none => exact a
  | some 0 => exact b
  | some 1 => exact c

/-- With `q` unchanged a direction that is 0 at two ages is 0. -/
lemma flat_dir {k p x y : ℝ} (hx : 0 < x) (hxy : x < y) (z1 : k + p * log x = 0) (z2 : k + p * log y = 0) : k = 0 ∧ p = 0 := by
  have h := log_lt_log hx hxy
  have hp : p = 0 := by
    have : p * (log y - log x) = 0 := by linarith
    exact (mul_eq_zero.mp this).resolve_right (by linarith)
  subst hp; exact ⟨by linarith, rfl⟩

lemma step_coord {t : Option (Fin 2) → ℝ} {o : Option (Fin 2)} (ε σ : ℝ) (i : Option (Fin 2)) : (t + ε • (σ • (unit o : Option (Fin 2) → ℝ))) i = t i + ε * (σ * if i = o then 1 else 0) := by
  simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
  split_ifs with h
  · subst h; rw [unit_same]
  · rw [unit_ne h]

/-- The Gamma: `t = (k, p, -q)`. -/
def gammaK : Set (Option (Fin 2) → ℝ) := {t | 0 ≤ t (some 0) ∧ t (some 1) ≤ 0}

lemma gamma_edge : EdgeFam gammaFam gamma_X gammaK 1 (fun t => 0 < t (some 0)) AtTwoAges := by
  have hk : ∀ u : ℝ, 0 < u → gammaFam.k u = u⁻¹ := fun _ _ => rfl
  have h0 : ∀ u : ℝ, gammaFam.T u 0 = log u := fun _ => rfl
  have h1 : ∀ u : ℝ, gammaFam.T u 1 = u := fun _ => rfl
  have half : ∀ i : Option (Fin 2), Continuous fun t : Option (Fin 2) → ℝ => t i := fun i => continuous_apply i
  refine ⟨(isClosed_le continuous_const (half _)).inter (isClosed_le (half _) continuous_const), fun x hx y hy a b ha hb _ => ⟨add_nonneg (mul_nonneg ha hx.1) (mul_nonneg hb hy.1), add_nonpos (mul_nonpos_of_nonneg_of_nonpos ha hx.2) (mul_nonpos_of_nonneg_of_nonpos hb hy.2)⟩, fun t ht => ht.2, fun t ht => ⟨⟨ht.1.le, ht.2.le⟩, ht.2⟩, ⟨fun o => match o with | none => 0 | some 0 => 1 | some 1 => -1, ?_, ?_⟩, fun t ht x hx hi => ?_, fun t _ h0' hp x => power_edge_int hk h0 h0' hp x, ?_, fun t ht h0' hp o ho σ hσ => ?_, fun t ht h0' hp => ?_⟩
  · change (0 : ℝ) < 1; norm_num
  · change (-1 : ℝ) < 0; norm_num
  · -- `p = 0` is not finite
    have hp : 0 < t (some 0) := by
      refine lt_of_le_of_ne ht.1 fun e => ?_
      refine not_int_of_low (c := exp (t none) * exp (t (some 1))) (by positivity) hx (fun u hu _ hu1 => ?_) hi
      rw [haz_two hu, hk u hu, h1, ← e, zero_mul, zero_add, rpow_neg_one, mul_assoc]
      refine mul_le_mul_of_nonneg_left ?_ (exp_pos _).le
      rw [mul_comm]
      exact mul_le_mul_of_nonneg_left (exp_le_exp.mpr (by nlinarith [ht.2])) (inv_nonneg.mpr hu.le)
    rcases ht.2.lt_or_eq with h | h
    · exact Or.inl ⟨hp, h⟩
    · exact Or.inr ⟨h, hp⟩
  · refine ⟨fun o => match o with | none => 0 | some 0 => 1 | some 1 => 0, ⟨zero_le_one, le_rfl⟩, rfl, one_pos, fun δ hδ hray A hA ⟨x, hx, y, hy, hxy⟩ low => ?_⟩
    by_contra hcon
    push Not at hcon
    have z1 := hcon x hx
    have z2 := hcon y hy
    have x0 := hA hx
    obtain ⟨s0, s1, s2⟩ := between_sqrt x0 hxy
    have l := low y hy _ s0 s1.le
    rw [dot_two, h0, h1] at z1 z2 l
    have hq : δ (some 1) ≤ 0 := by have := (hray 1 zero_le_one).2; simpa using this
    have q0 := two_zeros x0 hxy hq s2 z1 z2 l
    rw [q0, zero_mul, add_zero] at z1 z2
    obtain ⟨a, b⟩ := flat_dir x0 hxy z1 z2
    exact hδ (zero_vec a b q0)
  · match o with
    | none =>
      refine ⟨1, one_pos, fun ε _ _ => ⟨?_, ?_⟩, fun x => free_step (power_edge_int hk h0 h0' hp) σ x⟩
      · rw [step_coord]; simpa using ht.1
      · rw [step_coord]; simpa using ht.2
    | some 0 =>
      refine ⟨t (some 0) / 4, by positivity, fun ε e1 e2 => ⟨?_, ?_⟩, fun x => power_step hk h0 h0' hp (fun u hu => power_log h0 hp hσ hu) x⟩
      · rw [step_coord]; simp only [ite_true, mul_one]
        rcases hσ with rfl | hσ
        · linarith
        · rw [mem_singleton_iff] at hσ; subst hσ; linarith
      · rw [step_coord]; simpa using ht.2
    | some 1 => exact absurd rfl ho
  · refine ⟨1, one_pos, fun ε e1 _ => ⟨?_, ?_⟩, fun x => int_of_bdd' ?_⟩
    · rw [step_coord]; simpa using ht.1
    · rw [step_coord, h0']; simp only [ite_true]; linarith
    · -- `u · u^(p - 1)`
      have i : IntegrableOn (fun u => exp (t none) * u ^ (t (some 0))) (Ioc 0 x) := (pow_int (by linarith) x).const_mul _
      refine i.congr_fun (fun u hu => ?_) measurableSet_Ioc
      have hu : 0 < u := hu.1
      have e : (hazOf gammaFam gamma_X).T u (some 1) = u := rfl
      simp only
      rw [power_edge hk h0 h0' hu, e, max_eq_left (exp_le_one_iff.mpr (by linarith)), mul_one, neg_one_mul, abs_neg, abs_of_pos hu, mul_assoc, ← rpow_add_one hu.ne', sub_add_cancel]
where
  int_of_bdd' {f : ℝ → ℝ} {s : Set ℝ} (h : IntegrableOn f s) : IntegrableOn f s := h

/-- The LogNormal: `t = (k, p, -q)`. -/
def logNormalK : Set (Option (Fin 2) → ℝ) := {t | t (some 1) ≤ 0}

lemma logNormal_edge : EdgeFam logNormalFam logNormal_X logNormalK 1 (fun t => 0 < t (some 0)) AtTwoAges := by
  have hk : ∀ u : ℝ, 0 < u → logNormalFam.k u = u⁻¹ := fun _ _ => rfl
  have h0 : ∀ u : ℝ, logNormalFam.T u 0 = log u := fun _ => rfl
  have h1 : ∀ u : ℝ, logNormalFam.T u 1 = log u ^ 2 := fun _ => rfl
  have half : ∀ i : Option (Fin 2), Continuous fun t : Option (Fin 2) → ℝ => t i := fun i => continuous_apply i
  refine ⟨isClosed_le (half _) continuous_const, fun x hx y hy a b ha hb _ => add_nonpos (mul_nonpos_of_nonneg_of_nonpos ha hx) (mul_nonpos_of_nonneg_of_nonpos hb hy), fun t ht => ht, fun t ht => ⟨(le_of_lt ht : t (some 1) ≤ 0), ht⟩, ⟨fun o => match o with | none => 0 | some 0 => 0 | some 1 => -1, ?_⟩, fun t ht x hx hi => ?_, fun t _ h0' hp x => power_edge_int hk h0 h0' hp x, ?_, fun t ht h0' hp o ho σ hσ => ?_, fun t ht h0' hp => ?_⟩
  · change (-1 : ℝ) < 0; norm_num
  · have ht : t (some 1) ≤ 0 := ht
    rcases ht.lt_or_eq with h | h
    · exact Or.inl h
    · refine Or.inr ⟨h, ?_⟩
      by_contra hp
      push Not at hp
      refine not_int_of_low (c := exp (t none)) (exp_pos _) hx (fun u hu _ hu1 => ?_) hi
      rw [power_edge hk h0 h hu]
      exact mul_le_mul_of_nonneg_left (rpow_le_rpow_of_exponent_ge hu hu1 (by linarith)) (exp_pos _).le
  · refine ⟨fun o => match o with | none => 0 | some 0 => 1 | some 1 => 0, show (0 : ℝ) ≤ 0 from le_rfl, rfl, one_pos, fun δ hδ hray A hA ⟨x, hx, y, hy, hxy⟩ low => ?_⟩
    by_contra hcon
    push Not at hcon
    have z1 := hcon x hx
    have z2 := hcon y hy
    have x0 : 0 < x := hA hx
    obtain ⟨s0, s1, -⟩ := between_sqrt x0 hxy
    have l := low y hy _ s0 s1.le
    rw [dot_two, h0, h1] at z1 z2 l
    have hq : δ (some 1) ≤ 0 := by have : _ ≤ (0 : ℝ) := hray 1 zero_le_one; simpa using this
    have hlog := log_lt_log x0 hxy
    have q0 := two_zeros x0 hxy hq (by
      rw [log_sqrt (mul_pos x0 (x0.trans hxy)).le, log_mul x0.ne' (x0.trans hxy).ne']
      nlinarith [sq_pos_of_pos (sub_pos.mpr hlog)]) z1 z2 l
    rw [q0, zero_mul, add_zero] at z1 z2
    obtain ⟨a, b⟩ := flat_dir x0 hxy z1 z2
    exact hδ (zero_vec a b q0)
  · have ht : t (some 1) ≤ 0 := ht
    match o with
    | none => exact ⟨1, one_pos, fun ε _ _ => (by rw [step_coord]; simpa using ht : (_ : ℝ) ≤ 0), fun x => free_step (power_edge_int hk h0 h0' hp) σ x⟩
    | some 0 => exact ⟨t (some 0) / 4, by positivity, fun ε _ _ => (by rw [step_coord]; simpa using ht : (_ : ℝ) ≤ 0), fun x => power_step hk h0 h0' hp (fun u hu => power_log h0 hp hσ hu) x⟩
    | some 1 => exact absurd rfl ho
  · refine ⟨1, one_pos, fun ε e1 _ => (by rw [step_coord, h0']; simp only [ite_true]; linarith : (_ : ℝ) ≤ 0), fun x => power_step hk h0 h0' hp (C := (t (some 0) / 4)⁻¹ ^ 2) (fun u hu => ?_) x⟩
    have e : (hazOf logNormalFam logNormal_X).T u (some 1) = log u ^ 2 := rfl
    have h2 := (log_sizes (c := t (some 0) / 4) (by positivity) hu (σ := 1) (by simp)).1
    rw [one_mul] at h2
    rw [e, max_eq_left (exp_le_one_iff.mpr (by nlinarith [sq_nonneg (log u)])), mul_one, neg_one_mul, abs_neg, abs_of_nonneg (sq_nonneg _), ← mul_pow, ← sq_abs]
    exact pow_le_pow_left₀ (abs_nonneg _) h2 2

/-! ## InverseGaussian -/

/-- `y^n e^(-c y)` is bounded. -/
lemma pow_exp_bdd {c : ℝ} (hc : 0 < c) (n : ℕ) {y : ℝ} (hy : 0 ≤ y) : y ^ n * exp (-(c * y)) ≤ n.factorial / c ^ n := by
  have := pow_div_factorial_le_exp (c * y) (mul_nonneg hc.le hy) n
  rw [exp_neg, mul_inv_le_iff₀ (exp_pos _), div_mul_eq_mul_div, le_div_iff₀ (by positivity)]
  rw [div_le_iff₀ (by positivity), mul_pow] at this
  linarith

/-- `x^(-3/2)` against powers of `1 / x`. -/
lemma root_size {u : ℝ} (hu : 0 < u) : (√(u ^ 3))⁻¹ ≤ (1 + u⁻¹ ^ 3) / 2 := by
  have e : (√(u ^ 3))⁻¹ = √(u⁻¹ ^ 3) := by rw [← sqrt_inv, inv_pow]
  rw [e]
  have h := sqrt_nonneg (u⁻¹ ^ 3)
  have h2 := sq_sqrt (by positivity : 0 ≤ u⁻¹ ^ 3)
  nlinarith [sq_nonneg (√(u⁻¹ ^ 3) - 1)]

/-- The InverseGaussian: `t = (k, -q, -p)`. -/
def invGaussK : Set (Option (Fin 2) → ℝ) := {t | t (some 0) ≤ 0 ∧ t (some 1) ≤ 0}

lemma invGauss_haz {t : Option (Fin 2) → ℝ} {u : ℝ} (hu : 0 < u) : exp ((hazOf invGaussFam invGauss_X).v t u) = exp (t none) * ((√(u ^ 3))⁻¹ * exp (t (some 0) * u + t (some 1) * u⁻¹)) := haz_two hu

/-- On the edge the hazard times a number at most `a + b / u` and `e^(p / (2 u))` is bounded. -/
lemma invGauss_step {t : Option (Fin 2) → ℝ} (h0 : t (some 0) = 0) (hp : t (some 1) < 0) {f : ℝ → ℝ} (hf : ContinuousOn f (Ioi 0)) {x a : ℝ} (ha : 0 ≤ a) (hle : ∀ u, 0 < u → u ≤ x → 0 ≤ f u ∧ f u ≤ (a + u⁻¹) * exp (-t (some 1) / 2 * u⁻¹)) :
    IntegrableOn (fun u => exp ((hazOf invGaussFam invGauss_X).v t u) * f u) (Ioc 0 x) := by
  set c := -t (some 1) / 2 with hc
  have c0 : 0 < c := by rw [hc]; linarith
  refine int_of_bdd ((cont_v t).rexp.mul hf) (B := exp (t none) * ((a * (Nat.factorial 0 / c ^ 0 + Nat.factorial 3 / c ^ 3) + (Nat.factorial 1 / c ^ 1 + Nat.factorial 4 / c ^ 4)) / 2)) fun u hu hux => ?_
  obtain ⟨f0, f1⟩ := hle u hu hux
  have y0 : 0 < u⁻¹ := inv_pos.mpr hu
  change |exp ((hazOf invGaussFam invGauss_X).v t u) * f u| ≤ _
  rw [abs_of_nonneg (mul_nonneg (exp_pos _).le f0), invGauss_haz hu, h0, zero_mul, zero_add, mul_assoc]
  refine mul_le_mul_of_nonneg_left ?_ (exp_pos _).le
  have b0 := pow_exp_bdd c0 0 y0.le
  have b1 := pow_exp_bdd c0 1 y0.le
  have b3 := pow_exp_bdd c0 3 y0.le
  have b4 := pow_exp_bdd c0 4 y0.le
  have e : exp (t (some 1) * u⁻¹) * exp (c * u⁻¹) = exp (-(c * u⁻¹)) := by rw [← exp_add]; congr 1; rw [hc]; ring
  calc (√(u ^ 3))⁻¹ * exp (t (some 1) * u⁻¹) * f u ≤ (1 + u⁻¹ ^ 3) / 2 * exp (t (some 1) * u⁻¹) * ((a + u⁻¹) * exp (c * u⁻¹)) :=
        mul_le_mul (mul_le_mul_of_nonneg_right (root_size hu) (exp_pos _).le) f1 f0 (by positivity)
    _ = (1 + u⁻¹ ^ 3) / 2 * (a + u⁻¹) * (exp (t (some 1) * u⁻¹) * exp (c * u⁻¹)) := by ring
    _ = (a * (u⁻¹ ^ 0 * exp (-(c * u⁻¹)) + u⁻¹ ^ 3 * exp (-(c * u⁻¹))) + (u⁻¹ ^ 1 * exp (-(c * u⁻¹)) + u⁻¹ ^ 4 * exp (-(c * u⁻¹)))) / 2 := by rw [e]; ring
    _ ≤ _ := by gcongr

lemma invGauss_edge_int {t : Option (Fin 2) → ℝ} (h0 : t (some 0) = 0) (hp : t (some 1) < 0) (x : ℝ) : IntegrableOn (fun u => exp ((hazOf invGaussFam invGauss_X).v t u)) (Ioc 0 x) := by
  have := invGauss_step h0 hp (f := fun _ => 1) continuousOn_const (x := x) (a := 1) zero_le_one fun u hu _ => ⟨zero_le_one, by
    have y0 : 0 < u⁻¹ := inv_pos.mpr hu
    have : 1 ≤ exp (-t (some 1) / 2 * u⁻¹) := one_le_exp (mul_nonneg (by linarith) y0.le)
    nlinarith⟩
  simpa only [mul_one] using this

lemma invGauss_edge : EdgeFam invGaussFam invGauss_X invGaussK 0 (fun t => t (some 1) < 0) AtTwoAges := by
  have h0 : ∀ u : ℝ, invGaussFam.T u 0 = u := fun _ => rfl
  have h1 : ∀ u : ℝ, invGaussFam.T u 1 = u⁻¹ := fun _ => rfl
  have half : ∀ i : Option (Fin 2), Continuous fun t : Option (Fin 2) → ℝ => t i := fun i => continuous_apply i
  refine ⟨(isClosed_le (half _) continuous_const).inter (isClosed_le (half _) continuous_const), fun x hx y hy a b ha hb _ => ⟨add_nonpos (mul_nonpos_of_nonneg_of_nonpos ha hx.1) (mul_nonpos_of_nonneg_of_nonpos hb hy.1), add_nonpos (mul_nonpos_of_nonneg_of_nonpos ha hx.2) (mul_nonpos_of_nonneg_of_nonpos hb hy.2)⟩, fun t ht => ht.1, fun t ht => ⟨⟨ht.1.le, ht.2.le⟩, ht.1⟩, ⟨fun o => match o with | none => 0 | some 0 => -1 | some 1 => -1, ?_, ?_⟩, fun t ht x hx hi => ?_, fun t _ h0' hp x => invGauss_edge_int h0' hp x, ?_, fun t ht h0' hp o ho σ hσ => ?_, fun t ht h0' hp => ?_⟩
  · change (-1 : ℝ) < 0; norm_num
  · change (-1 : ℝ) < 0; norm_num
  · have hp : t (some 1) < 0 := by
      refine lt_of_le_of_ne ht.2 fun e => ?_
      refine not_int_of_low (c := exp (t none) * exp (t (some 0))) (by positivity) hx (fun u hu _ hu1 => ?_) hi
      rw [invGauss_haz hu, e, zero_mul, add_zero, rpow_neg_one, mul_assoc]
      refine mul_le_mul_of_nonneg_left ?_ (exp_pos _).le
      rw [mul_comm]
      refine mul_le_mul ?_ (exp_le_exp.mpr (by nlinarith [ht.1])) (exp_pos _).le (by positivity)
      refine inv_anti₀ (sqrt_pos.mpr (pow_pos hu 3)) ?_
      rw [sqrt_le_left hu.le]; nlinarith [sq_nonneg u]
    rcases ht.1.lt_or_eq with h | h
    · exact Or.inl ⟨h, hp⟩
    · exact Or.inr ⟨h, hp⟩
  · refine ⟨fun o => match o with | none => 0 | some 0 => 0 | some 1 => -1, ⟨le_rfl, by norm_num⟩, rfl, by norm_num, fun δ hδ hray A hA ⟨x, hx, y, hy, hxy⟩ low => ?_⟩
    by_contra hcon
    push Not at hcon
    have z1 := hcon x hx
    have z2 := hcon y hy
    have x0 : 0 < x := hA hx
    have y0 := x0.trans hxy
    have l := low y hy ((x + y) / 2) (by linarith) (by linarith)
    rw [dot_two, h0, h1] at z1 z2 l
    have q1 : δ (some 0) ≤ 0 := by have := (hray 1 zero_le_one).1; simpa using this
    -- the direction in `p`: large steps stay in `K`
    have q2 : δ (some 1) ≤ 0 := by
      by_contra h
      push Not at h
      have := (hray (2 / δ (some 1)) (by positivity)).2
      simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul] at this
      rw [div_mul_cancel₀ _ h.ne'] at this; linarith
    have hinv : ((x + y) / 2)⁻¹ < (x⁻¹ + y⁻¹) / 2 := by
      rw [← sub_pos]
      have : (x⁻¹ + y⁻¹) / 2 - ((x + y) / 2)⁻¹ = (y - x) ^ 2 / (2 * x * y * (x + y)) := by field_simp; ring
      rw [this]; have := sq_pos_of_pos (sub_pos.mpr hxy); positivity
    have p0 : δ (some 1) = 0 := by
      by_contra hne
      have : δ (some 1) < 0 := lt_of_le_of_ne q2 hne
      nlinarith
    rw [p0, zero_mul, add_zero] at z1 z2
    have a0 : δ (some 0) = 0 := by
      have : δ (some 0) * (y - x) = 0 := by linarith
      exact (mul_eq_zero.mp this).resolve_right (by linarith)
    exact hδ (zero_vec (by rw [a0] at z1; linarith) a0 p0)
  · match o with
    | none => exact ⟨1, one_pos, fun ε _ _ => ⟨by rw [step_coord]; simpa using ht.1, by rw [step_coord]; simpa using ht.2⟩, fun x => free_step (invGauss_edge_int h0' hp) σ x⟩
    | some 0 => exact absurd rfl ho
    | some 1 =>
      refine ⟨-t (some 1) / 2, by linarith, fun ε e1 e2 => ⟨by rw [step_coord]; simpa using ht.1, ?_⟩, fun x => invGauss_step h0' hp ?_ (a := 0) le_rfl fun u hu _ => ⟨by positivity, ?_⟩⟩
      · rw [step_coord]; simp only [ite_true, mul_one]
        rcases hσ with rfl | hσ
        · linarith
        · rw [mem_singleton_iff] at hσ; subst hσ; linarith
      · have c : ContinuousOn (fun u => σ * (hazOf invGaussFam invGauss_X).T u (some 1)) (Ioi 0) := continuousOn_const.mul (continuousOn_pi.mp (hazOf invGaussFam invGauss_X).cont_T (some 1))
        exact c.abs.mul (continuousOn_const.sup (continuousOn_const.mul c).rexp)
      · have e : (hazOf invGaussFam invGauss_X).T u (some 1) = u⁻¹ := rfl
        have y0 : 0 < u⁻¹ := inv_pos.mpr hu
        have a : |σ * u⁻¹| = u⁻¹ := by rcases hσ with rfl | rfl <;> simp [abs_of_pos hu]
        rw [e, a, zero_add]
        refine mul_le_mul_of_nonneg_left (max_le (one_le_exp (mul_nonneg (by linarith) y0.le)) (exp_le_exp.mpr (mul_le_mul_of_nonneg_left ?_ (by linarith)))) y0.le
        have := le_abs_self (σ * u⁻¹); rwa [a] at this
  · refine ⟨1, one_pos, fun ε e1 _ => ⟨?_, by rw [step_coord]; simpa using ht.2⟩, fun x => invGauss_step h0' hp ?_ (a := max x 0) (le_max_right _ _) fun u hu hux => ⟨by positivity, ?_⟩⟩
    · rw [step_coord, h0']; simp only [ite_true]; linarith
    · have c : ContinuousOn (fun u => (-1 : ℝ) * (hazOf invGaussFam invGauss_X).T u (some 0)) (Ioi 0) := continuousOn_const.mul (continuousOn_pi.mp (hazOf invGaussFam invGauss_X).cont_T (some 0))
      exact c.abs.mul (continuousOn_const.sup (continuousOn_const.mul c).rexp)
    · have e : (hazOf invGaussFam invGauss_X).T u (some 0) = u := rfl
      have y0 : 0 < u⁻¹ := inv_pos.mpr hu
      rw [e, max_eq_left (exp_le_one_iff.mpr (by linarith)), mul_one, neg_one_mul, abs_neg, abs_of_pos hu]
      have h3 : 1 ≤ exp (-t (some 1) / 2 * u⁻¹) := one_le_exp (mul_nonneg (by linarith) y0.le)
      have h4 : u ≤ max x 0 + u⁻¹ := by linarith [le_max_left x 0]
      nlinarith

/-! ## Rayleigh -/

/-- The Rayleigh: `t = (k, -q)`. -/
def rayleighK : Set (Option (Fin 1) → ℝ) := {t | t (some 0) ≤ 0}

lemma rayleigh_haz {t : Option (Fin 1) → ℝ} {u : ℝ} (hu : 0 < u) : exp ((hazOf rayleighFam rayleigh_X).v t u) = exp (t none) * (u * exp (t (some 0) * u ^ 2)) := by
  rw [haz_exp hu]; unfold ExpFam.raw; rw [Fin.sum_univ_one]; rfl

lemma rayleigh_step {t : Option (Fin 1) → ℝ} (h0 : t (some 0) = 0) {f : ℝ → ℝ} (hf : ContinuousOn f (Ioi 0)) {x B : ℝ} (hle : ∀ u, 0 < u → u ≤ x → 0 ≤ f u ∧ f u ≤ B) : IntegrableOn (fun u => exp ((hazOf rayleighFam rayleigh_X).v t u) * f u) (Ioc 0 x) := by
  refine int_of_bdd ((cont_v t).rexp.mul hf) (B := exp (t none) * (x * B)) fun u hu hux => ?_
  obtain ⟨f0, f1⟩ := hle u hu hux
  change |exp ((hazOf rayleighFam rayleigh_X).v t u) * f u| ≤ _
  rw [abs_of_nonneg (mul_nonneg (exp_pos _).le f0), rayleigh_haz hu, h0, zero_mul, exp_zero, mul_one, mul_assoc]
  exact mul_le_mul_of_nonneg_left (mul_le_mul hux f1 f0 (hu.le.trans hux)) (exp_pos _).le

lemma rayleigh_edge_int {t : Option (Fin 1) → ℝ} (h0 : t (some 0) = 0) (x : ℝ) : IntegrableOn (fun u => exp ((hazOf rayleighFam rayleigh_X).v t u)) (Ioc 0 x) := by
  have := rayleigh_step h0 (f := fun _ => 1) continuousOn_const (x := x) (B := 1) fun _ _ _ => ⟨zero_le_one, le_rfl⟩
  simpa only [mul_one] using this

lemma step_coord_one {t : Option (Fin 1) → ℝ} {o : Option (Fin 1)} (ε σ : ℝ) (i : Option (Fin 1)) : (t + ε • (σ • (unit o : Option (Fin 1) → ℝ))) i = t i + ε * (σ * if i = o then 1 else 0) := by
  simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
  split_ifs with h
  · subst h; rw [unit_same]
  · rw [unit_ne h]

lemma rayleigh_edge : EdgeFam rayleighFam rayleigh_X rayleighK 0 (fun _ => True) AtOneAge := by
  have half : ∀ i : Option (Fin 1), Continuous fun t : Option (Fin 1) → ℝ => t i := fun i => continuous_apply i
  have dt : ∀ (δ : Option (Fin 1) → ℝ) u, dot (hazOf rayleighFam rayleigh_X) δ u = δ none + δ (some 0) * u ^ 2 := fun δ u => by unfold dot; rw [Fintype.sum_option, Fin.sum_univ_one]; change δ none * 1 + _ = _; rw [mul_one]; rfl
  refine ⟨isClosed_le (half _) continuous_const, fun x hx y hy a b ha hb _ => add_nonpos (mul_nonpos_of_nonneg_of_nonpos ha hx) (mul_nonpos_of_nonneg_of_nonpos hb hy), fun t ht => ht, fun t ht => ⟨(le_of_lt ht : t (some 0) ≤ 0), ht⟩, ⟨fun _ => -1, ?_⟩, fun t ht x hx hi => ?_, fun t _ h0' _ x => rayleigh_edge_int h0' x, ?_, fun t ht h0' _ o ho σ hσ => ?_, fun t ht h0' _ => ?_⟩
  · change (-1 : ℝ) < 0; norm_num
  · have ht : t (some 0) ≤ 0 := ht
    exact ht.lt_or_eq.imp id fun h => ⟨h, trivial⟩
  · refine ⟨fun _ => 0, show (0 : ℝ) ≤ 0 from le_rfl, rfl, trivial, fun δ hδ hray A hA ⟨x, hx⟩ low => ?_⟩
    by_contra hcon
    push Not at hcon
    have z := hcon x hx
    have x0 : 0 < x := hA hx
    have l := low x hx (x / 2) (by linarith) (by linarith)
    rw [dt] at z l
    have hq : δ (some 0) ≤ 0 := by have : _ ≤ (0 : ℝ) := hray 1 zero_le_one; simpa using this
    have q0 : δ (some 0) = 0 := by
      by_contra hne
      have : δ (some 0) < 0 := lt_of_le_of_ne hq hne
      nlinarith [sq_pos_of_pos x0]
    refine hδ (funext fun o => ?_)
    match o with
    | none => rw [q0] at z; simpa using z
    | some 0 => exact q0
  · have ht : t (some 0) ≤ 0 := ht
    match o with
    | none => exact ⟨1, one_pos, fun ε _ _ => (by rw [step_coord_one]; simpa using ht : (_ : ℝ) ≤ 0), fun x => free_step (rayleigh_edge_int h0') σ x⟩
    | some 0 => exact absurd rfl ho
  · refine ⟨1, one_pos, fun ε e1 _ => (by rw [step_coord_one, h0']; simp only [ite_true]; linarith : (_ : ℝ) ≤ 0), fun x => rayleigh_step h0' ?_ (B := x ^ 2) fun u hu hux => ⟨by positivity, ?_⟩⟩
    · have c : ContinuousOn (fun u => (-1 : ℝ) * (hazOf rayleighFam rayleigh_X).T u (some 0)) (Ioi 0) := continuousOn_const.mul (continuousOn_pi.mp (hazOf rayleighFam rayleigh_X).cont_T (some 0))
      exact c.abs.mul (continuousOn_const.sup (continuousOn_const.mul c).rexp)
    · have e : (hazOf rayleighFam rayleigh_X).T u (some 0) = u ^ 2 := rfl
      rw [e, max_eq_left (exp_le_one_iff.mpr (by nlinarith [sq_nonneg u])), mul_one, neg_one_mul, abs_neg, abs_of_nonneg (sq_nonneg u)]
      exact pow_le_pow_left₀ hu.le hux 2

end Surpyval.PromotionFour
