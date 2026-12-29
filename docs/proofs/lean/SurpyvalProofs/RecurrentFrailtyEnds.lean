import SurpyvalProofs.RecurrentFrailtyBest
import SurpyvalProofs.RecurrentFrailtyJ

/-!
# Recurrent events with a frailty: every event at the end of its cluster's watch

The data of Theorems 20 and 21 of `recurrent_frailty.rst`, the least total `T` of the linear programme, the
limit `B` of the gamma, and the ceiling `(*)` of Theorem 20.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions hiding Data
open Surpyval.RecurrentFrailtyData Surpyval.RecurrentFrailtyConcave Surpyval.RecurrentFrailtyBounded
open Surpyval.RecurrentFrailtyBest

set_option linter.unusedSectionVars false

namespace Surpyval.RecurrentFrailtyEnds

variable {κ ι γ F : Type*} [Fintype κ] [Fintype ι] [Fintype γ] [Fintype F] [DecidableEq γ]

/-- The data of Theorem 20: the shared model, with the covariates `zc g` all through the cluster `g`, whose
last watched `v` is `V g`, and every event at the `V g` of its cluster, one at most to a cluster. -/
structure Ends (d : Watch (ℝ × ℝ × (κ → ℝ)) ι γ F) (zc : γ → κ → ℝ) (V : γ → ℝ) : Prop where
  level : ∀ i φ, d.level i φ = φ.1 + zc (d.group i) ⬝ᵥ φ.2.2
  slope : ∀ i φ, d.slope i φ = φ.2.1
  hi_le : ∀ i, d.hi i ≤ V (d.group i)
  last : ∀ g, ∃ i, d.group i = g ∧ d.hi i = V g
  event : ∀ f, d.v f = V (d.group (d.at f))
  one : ∀ g, d.count g ≤ 1

variable {d : Watch (ℝ × ℝ × (κ → ℝ)) ι γ F} {zc : γ → κ → ℝ} {V : γ → ℝ}

/-- `v_g + x_g ⬝ η`. -/
def place (zc : γ → κ → ℝ) (V : γ → ℝ) (g : γ) (η : ℝ × (κ → ℝ)) : ℝ := V g + (η.1 + zc g ⬝ᵥ η.2)

/-- `∑ g, (v_g + x_g ⬝ η)₊`. -/
noncomputable def total (zc : γ → κ → ℝ) (V : γ → ℝ) (η : ℝ × (κ → ℝ)) : ℝ := ∑ g, max (place zc V g η) 0

/-- The `η` that the minimum is over: not below 0 at the clusters with an event. -/
def Feasible (d : Watch (ℝ × ℝ × (κ → ℝ)) ι γ F) (zc : γ → κ → ℝ) (V : γ → ℝ) (η : ℝ × (κ → ℝ)) : Prop :=
  ∀ f, 0 ≤ place zc V (d.group (d.at f)) η

/-- `T` of Theorem 20: the least of `total` over the feasible `η`. -/
noncomputable def least (d : Watch (ℝ × ℝ × (κ → ℝ)) ι γ F) (zc : γ → κ → ℝ) (V : γ → ℝ) : ℝ :=
  sInf (total zc V '' {η | Feasible d zc V η})

/-- `I g`: the number of windows of the cluster that end at its last `v`. -/
noncomputable def ending (d : Watch (ℝ × ℝ × (κ → ℝ)) ι γ F) (V : γ → ℝ) (g : γ) : ℕ :=
  open Classical in (Finset.univ.filter fun i => d.group i = g ∧ d.hi i = V g).card

/-- `∑ e ∈ E, log I_e`. -/
noncomputable def logEnds (d : Watch (ℝ × ℝ × (κ → ℝ)) ι γ F) (V : γ → ℝ) : ℝ :=
  ∑ f, log (ending d V (d.group (d.at f)))

/-- `B` of Theorem 20. `m` is the number of events. -/
noncomputable def limit (d : Watch (ℝ × ℝ × (κ → ℝ)) ι γ F) (zc : γ → κ → ℝ) (V : γ → ℝ) : ℝ :=
  -(Fintype.card F * log (least d zc V / Fintype.card F)) - Fintype.card F - logEnds d V

/-! ## The least total -/

lemma total_nonneg (η : ℝ × (κ → ℝ)) : 0 ≤ total zc V η := Finset.sum_nonneg fun _ _ => le_max_right _ _

lemma place_raise (g : γ) (η : ℝ × (κ → ℝ)) (t : ℝ) : place zc V g (η.1 + t, η.2) = place zc V g η + t := by
  simp only [place]; ring

lemma total_raise (η : ℝ × (κ → ℝ)) {t : ℝ} (ht : 0 ≤ t) :
    total zc V (η.1 + t, η.2) ≤ total zc V η + Fintype.card γ * t := by
  unfold total
  calc _ ≤ ∑ g, (max (place zc V g η) 0 + t) := Finset.sum_le_sum fun g _ => by
        rw [place_raise]
        exact max_le (by linarith [le_max_left (place zc V g η) 0]) (by linarith [le_max_right (place zc V g η) 0])
    _ = _ := by rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]

lemma feasible_exists : ∃ η, Feasible d zc V η := by
  refine ⟨(∑ g, |V g|, 0), fun f => ?_⟩
  have := Finset.single_le_sum (f := fun g => |V g|) (fun g _ => abs_nonneg _) (Finset.mem_univ (d.group (d.at f)))
  simp only [place, dotProduct_zero, add_zero]
  linarith [neg_abs_le (V (d.group (d.at f)))]

lemma least_isGLB : IsGLB (total zc V '' {η | Feasible d zc V η}) (least d zc V) := by
  obtain ⟨η, hη⟩ := feasible_exists (d := d) (zc := zc) (V := V)
  exact isGLB_csInf ⟨_, η, hη, rfl⟩ ⟨0, by rintro _ ⟨η, -, rfl⟩; exact total_nonneg η⟩

lemma least_le {η : ℝ × (κ → ℝ)} (h : Feasible d zc V η) : least d zc V ≤ total zc V η :=
  least_isGLB.1 ⟨η, h, rfl⟩

lemma near_least {ε : ℝ} (hε : 0 < ε) : ∃ η, Feasible d zc V η ∧ total zc V η < least d zc V + ε := by
  by_contra h
  push Not at h
  have := (least_isGLB (d := d) (zc := zc) (V := V)).2 (by rintro _ ⟨η, hη, rfl⟩; exact h η hη)
  linarith

/-- The value of the programme is reached. -/
theorem recurrent_least_reached : ∃ η, Feasible d zc V η ∧ total zc V η = least d zc V := by
  -- a finite system of inequalities in `η` and one more number for each cluster
  let β := F ⊕ γ ⊕ γ ⊕ Unit
  let a : β → (Unit ⊕ κ) ⊕ γ → ℝ := fun
    | .inl f => Sum.elim (Sum.elim (fun _ => 1) (zc (d.group (d.at f)))) fun _ => 0
    | .inr (.inl g) => Sum.elim (fun _ => 0) (Pi.single g 1)
    | .inr (.inr (.inl g)) => Sum.elim (Sum.elim (fun _ => -1) fun k => -zc g k) (Pi.single g 1)
    | .inr (.inr (.inr _)) => Sum.elim (fun _ => 0) fun _ => -1
  let b : β → ℝ := fun
    | .inl f => -V (d.group (d.at f))
    | .inr (.inl _) => 0
    | .inr (.inr (.inl g)) => V g
    | .inr (.inr (.inr _)) => -least d zc V
  have dot1 : ∀ f w, a (.inl f) ⬝ᵥ w = w (.inl (.inl ())) + zc (d.group (d.at f)) ⬝ᵥ fun k => w (.inl (.inr k)) :=
    fun f w => by simp [a, dotProduct, Fintype.sum_sum_type]
  have dot2 : ∀ g w, a (.inr (.inl g)) ⬝ᵥ w = w (.inr g) := fun g w => by
    simp [a, dotProduct, Fintype.sum_sum_type, Pi.single_apply]
  have dot3 : ∀ g w, a (.inr (.inr (.inl g))) ⬝ᵥ w =
      w (.inr g) - (w (.inl (.inl ())) + zc g ⬝ᵥ fun k => w (.inl (.inr k))) := fun g w => by
    simp [a, dotProduct, Fintype.sum_sum_type, Pi.single_apply]; ring
  have dot4 : ∀ w, a (.inr (.inr (.inr ()))) ⬝ᵥ w = -∑ g, w (.inr g) := fun w => by
    simp [a, dotProduct, Fintype.sum_sum_type]
  obtain ⟨w, hw⟩ := FrailtyEnd.limit_system a b fun ε hε => by
    obtain ⟨η, h1, h2⟩ := near_least (d := d) (zc := zc) (V := V) hε
    refine ⟨Sum.elim (Sum.elim (fun _ => η.1) η.2) fun g => max (place zc V g η) 0, ?_⟩
    rintro (f | g | g | ⟨⟩)
    · rw [dot1]
      have := h1 f
      simp only [place] at this
      show -V (d.group (d.at f)) - ε ≤ η.1 + zc (d.group (d.at f)) ⬝ᵥ η.2
      linarith
    · rw [dot2]
      show 0 - ε ≤ max (place zc V g η) 0
      linarith [le_max_right (place zc V g η) 0]
    · rw [dot3]
      show V g - ε ≤ max (place zc V g η) 0 - (η.1 + zc g ⬝ᵥ η.2)
      have := le_max_left (place zc V g η) 0
      simp only [place] at this ⊢
      linarith
    · rw [dot4]
      show -least d zc V - ε ≤ -total zc V η
      linarith
  refine ⟨(w (.inl (.inl ())), fun k => w (.inl (.inr k))), ?_, le_antisymm ?_ (least_le ?_)⟩
  · intro f
    have := hw (.inl f)
    rw [dot1] at this
    have : -V (d.group (d.at f)) ≤ _ := this
    simp only [place]; linarith
  · have h4 := hw (.inr (.inr (.inr ())))
    rw [dot4] at h4
    have h4 : -least d zc V ≤ _ := h4
    refine le_trans (Finset.sum_le_sum fun g _ => ?_) (neg_le_neg_iff.1 h4)
    have h2 := hw (.inr (.inl g))
    have h3 := hw (.inr (.inr (.inl g)))
    rw [dot2] at h2
    rw [dot3] at h3
    have h2 : 0 ≤ w (.inr g) := h2
    have h3 : V g ≤ w (.inr g) - (w (.inl (.inl ())) + zc g ⬝ᵥ fun k => w (.inl (.inr k))) := h3
    exact max_le (by simp only [place]; linarith) h2
  · intro f
    have := hw (.inl f)
    rw [dot1] at this
    have : -V (d.group (d.at f)) ≤ _ := this
    simp only [place]; linarith

/-- `T` is above 0, or there would be a direction. -/
theorem recurrent_least_pos (h : Ends d zc V) (hn : ∀ x, ¬ d.Direction x) : 0 < least d zc V := by
  by_contra hcon
  obtain ⟨η, hη, hT⟩ := recurrent_least_reached (d := d) (zc := zc) (V := V)
  have h0 : total zc V η = 0 := le_antisymm (by rw [hT]; exact not_lt.1 hcon) (total_nonneg η)
  have hle : ∀ g, place zc V g η ≤ 0 := fun g => by
    have := (Finset.sum_eq_zero_iff_of_nonneg fun g _ => le_max_right (place zc V g η) 0).1 h0 g (Finset.mem_univ g)
    exact (le_max_left _ _).trans this.le
  have hlin : ∀ i v, d.lin (η.1, 1, η.2) i v = place zc V (d.group i) η + (v - V (d.group i)) := fun i v => by
    rw [Watch.lin, h.level, h.slope, place]; ring
  refine hn (η.1, 1, η.2) ⟨fun h0 => one_ne_zero (congrArg (fun p => p.2.1) h0), fun f => ?_, fun i v hv => ?_⟩
  · rw [hlin, h.event, sub_self, add_zero]
    exact le_antisymm (hle _) (hη f)
  · rw [hlin]
    have h1 : v ≤ d.hi i := by
      rcases hl : d.lo i with _ | p
      · rw [stretch_none d hl] at hv; exact hv
      · rw [stretch_some d hl] at hv; exact hv.2
    linarith [hle (d.group i), h.hi_le i]

/-! ## The gamma likelihood with one event at most to a cluster -/

/-- The log of the intensity at the end of the cluster. -/
def top (zc : γ → κ → ℝ) (V : γ → ℝ) (φ : ℝ × ℝ × (κ → ℝ)) (g : γ) : ℝ := φ.1 + zc g ⬝ᵥ φ.2.2 + φ.2.1 * V g

lemma lin_end (h : Ends d zc V) (φ : ℝ × ℝ × (κ → ℝ)) (i : ι) (v : ℝ) :
    d.lin φ i v = top zc V φ (d.group i) + φ.2.1 * (v - V (d.group i)) := by
  rw [Watch.lin, h.level, h.slope, top]; ring

lemma gamma_split (h : Ends d zc V) {φ : ℝ × ℝ × (κ → ℝ)} (hφ : φ ∈ d.range) {θ : ℝ} (hθ : 0 < θ) :
    d.logLik φ (gammaLaw θ) = ∑ f, (top zc V φ (d.group (d.at f)) - log (1 + θ * d.area φ (d.group (d.at f)))) -
      1 / θ * ∑ g, log (1 + θ * d.area φ g) := by
  have h1 : ∀ g, psi (gammaLaw θ) (d.count g) (d.area φ g) =
      -(d.count g * log (1 + θ * d.area φ g)) - 1 / θ * log (1 + θ * d.area φ g) := fun g => by
    rw [RecurrentFrailtyUnbounded.recurrent_gamma_adds hθ _ (area_nonneg d hφ g)]
    have h2 : ∑ k ∈ Finset.range (d.count g), log (1 + (k : ℝ) * θ) = 0 := by
      have := h.one g
      interval_cases d.count g <;> simp
    rw [h2]; ring
  unfold Watch.logLik Watch.events
  simp only [h1, Finset.sum_sub_distrib, Finset.sum_neg_distrib]
  rw [RecurrentFrailtyUnbounded.sum_count d fun g => log (1 + θ * d.area φ g), ← Finset.mul_sum]
  have h3 : ∀ f, d.lin φ (d.at f) (d.v f) = top zc V φ (d.group (d.at f)) := fun f => by
    rw [lin_end h, h.event]; ring
  simp only [h3]; ring

/-- Entropy, `H p` of the page. -/
noncomputable def ent (p : ℝ) : ℝ := -(p * log p) - (1 - p) * log (1 - p)

lemma ent_le {p : ℝ} (hp : 0 < p) (hp1 : p < 1) (x : ℝ) : ent p ≤ log (1 + exp (-x)) + p * x := by
  have h1 := RecurrentFrailtyJ.gibbs hp (sub_pos.2 hp1) (show 0 < exp (-x) / (1 + exp (-x)) by positivity)
    ((div_lt_one (by positivity)).2 (by linarith [exp_pos (-x)]))
  have h2 : 1 - exp (-x) / (1 + exp (-x)) = (1 + exp (-x))⁻¹ := by field_simp; ring
  rw [h2, log_inv, log_div (exp_pos _).ne' (by positivity), log_exp, add_sub_cancel, div_one, div_one] at h1
  unfold ent; linarith

lemma ent_pos {p : ℝ} (hp : 0 < p) (hp1 : p < 1) : 0 < ent p := by
  have h1 := mul_neg_of_pos_of_neg hp (log_neg hp hp1)
  have h2 := mul_neg_of_pos_of_neg (sub_pos.2 hp1) (log_neg (sub_pos.2 hp1) (by linarith))
  unfold ent; linarith

lemma ent_le_log_two {p : ℝ} (hp : 0 < p) (hp1 : p < 1) : ent p ≤ log 2 := by
  have := ent_le hp hp1 0
  simpa [show (1 : ℝ) + 1 = 2 by norm_num] using this

lemma card_le (h : Ends d zc V) : (Fintype.card F : ℝ) ≤ Fintype.card γ := by
  have h1 := RecurrentFrailtyUnbounded.sum_count d fun _ => 1
  have h2 := Finset.sum_le_sum fun g (_ : g ∈ Finset.univ) =>
    mul_le_mul_of_nonneg_right (show (d.count g : ℝ) ≤ 1 by exact_mod_cast h.one g) zero_le_one
  simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_one] at h1 h2
  linarith

lemma ending_pos (h : Ends d zc V) (g : γ) : (1 : ℝ) ≤ ending d V g := by
  classical
  obtain ⟨i, h1, h2⟩ := h.last g
  have : 0 < ending d V g := Finset.card_pos.2 ⟨i, by simp [h1, h2]⟩
  exact_mod_cast this

lemma log_two_add {r : ℝ} : log 2 + r / 2 ≤ log (1 + exp r) := by
  rw [← log_exp (r / 2), ← log_mul (by norm_num) (exp_pos _).ne']
  refine log_le_log (by positivity) ?_
  have : exp r = exp (r / 2) * exp (r / 2) := by rw [← exp_add]; ring_nf
  rw [this]; nlinarith [sq_nonneg (exp (r / 2) - 1)]

/-- **The ceiling (*)** of Theorem 20 of recurrent_frailty.rst. Let each cluster's integrated intensity be
at least `I g` times `c exp (w_g ⬝ φ)`, with `w_g` at its end, and let `K` be the log of the largest `I g`
(or more). Then for `b > 0` and `θ ≥ 2 G`, with `m` events in `G` clusters,
`L ≤ -m log (θ c) - ∑ log I_e - (b T - G K) / θ - H (m / θ)`. -/
theorem recurrent_ends_ceiling [Nonempty F] (h : Ends d zc V) {φ : ℝ × ℝ × (κ → ℝ)} (hφ : φ ∈ d.range)
    (hb : 0 < φ.2.1) {c K θ : ℝ} (hc : 0 < c) (hA : ∀ g, ending d V g * (c * exp (top zc V φ g)) ≤ d.area φ g)
    (hK : ∀ g, log (ending d V g) ≤ K) (hθ : 2 * (Fintype.card γ : ℝ) ≤ θ) :
    d.logLik φ (gammaLaw θ) ≤ -(Fintype.card F * log (θ * c)) - logEnds d V -
      (φ.2.1 * least d zc V - Fintype.card γ * K) / θ - ent (Fintype.card F / θ) := by
  set G : ℝ := (Fintype.card γ : ℝ) with hG
  set m : ℝ := (Fintype.card F : ℝ) with hm
  set b := φ.2.1 with hbdef
  have hm0 : 0 < m := by rw [hm]; exact_mod_cast Fintype.card_pos
  have hmG : m ≤ G := card_le h
  have hθ0 : 0 < θ := by linarith
  have hI := ending_pos h
  set y := fun g => log (θ * (ending d V g * c)) + top zc V φ g with hy
  have hI0 : ∀ g, 0 < (ending d V g : ℝ) := fun g => one_pos.trans_le (hI g)
  have hyexp : ∀ g, exp (y g) ≤ θ * d.area φ g := fun g => by
    have h1 : 0 < θ * (ending d V g * c) := mul_pos hθ0 (mul_pos (hI0 g) hc)
    simp only [hy]
    rw [exp_add, exp_log h1]
    calc _ = θ * (ending d V g * (c * exp (top zc V φ g))) := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left (hA g) hθ0.le
  have hlog : ∀ g, log (1 + exp (y g)) ≤ log (1 + θ * d.area φ g) := fun g =>
    log_le_log (by positivity) (by linarith [hyexp g])
  have hylog : ∀ g, y g = log (ending d V g) + log (θ * c) + top zc V φ g := fun g => by
    simp only [hy]
    rw [show θ * (ending d V g * c) = ending d V g * (θ * c) by ring, log_mul (hI0 g).ne' (by positivity)]
  have hflip : ∀ r : ℝ, log (1 + exp r) = r + log (1 + exp (-r)) := fun r => by
    have : 1 + exp r = exp r * (1 + exp (-r)) := by rw [mul_add, ← exp_add]; simp [add_comm]
    rw [this, log_mul (exp_pos _).ne' (by positivity), log_exp]
  have hpos : ∀ r : ℝ, 0 < log (1 + exp r) := fun r => log_pos (by linarith [exp_pos r])
  -- the lowest of the events
  obtain ⟨f₀, -, hmin⟩ := Finset.exists_min_image Finset.univ (fun f => y (d.group (d.at f))) Finset.univ_nonempty
  set η₀ := y (d.group (d.at f₀)) with hη₀
  have hK0 : 0 ≤ K := (log_nonneg (hI (d.group (d.at f₀)))).trans (hK _)
  -- the total that the programme is below
  have hP : b * least d zc V - G * K ≤ ∑ g, max (y g - η₀) 0 := by
    set η : ℝ × (κ → ℝ) := ((φ.1 + log (θ * c) + K - η₀) / b, b⁻¹ • φ.2.2) with hη
    have hpl : ∀ g, b * place zc V g η = y g - log (ending d V g) + K - η₀ := fun g => by
      rw [hylog]
      simp only [place, hη, top, dotProduct_smul, smul_eq_mul]
      field_simp; ring
    have hfeas : Feasible d zc V η := fun f => by
      have h1 := hpl (d.group (d.at f))
      have h2 := hmin f (Finset.mem_univ f)
      have h3 := hK (d.group (d.at f))
      exact nonneg_of_mul_nonneg_right (show 0 ≤ b * place zc V (d.group (d.at f)) η by linarith) hb
    have h1 := mul_le_mul_of_nonneg_left (least_le hfeas) hb.le
    have h2 : b * total zc V η ≤ ∑ g, max (y g - η₀) 0 + G * K := by
      unfold total
      rw [Finset.mul_sum]
      calc _ ≤ ∑ g, (max (y g - η₀) 0 + K) := Finset.sum_le_sum fun g _ => by
            rw [mul_max_of_nonneg _ _ hb.le, mul_zero, hpl]
            have h4 := log_nonneg (hI g)
            exact max_le (by linarith [le_max_left (y g - η₀) 0]) (by linarith [le_max_right (y g - η₀) 0])
        _ = _ := by rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    linarith
  have hp0 : 0 < m / θ := by positivity
  have hp1 : m / θ < 1 := by rw [div_lt_one hθ0]; linarith
  -- what the last two sums take off
  have key : (b * least d zc V - G * K) / θ + ent (m / θ) ≤
      ∑ f, log (1 + exp (-y (d.group (d.at f)))) + 1 / θ * ∑ g, max (y g) 0 := by
    have h1 : log (1 + exp (-η₀)) ≤ ∑ f, log (1 + exp (-y (d.group (d.at f)))) :=
      Finset.single_le_sum (f := fun f => log (1 + exp (-y (d.group (d.at f))))) (fun f _ => (hpos _).le)
        (Finset.mem_univ f₀)
    rcases le_or_gt 0 η₀ with h0 | h0
    · have h2 : ∑ g, max (y g - η₀) 0 + m * η₀ ≤ ∑ g, max (y g) 0 := by
        have hsum : m * η₀ = ∑ g, (d.count g : ℝ) * η₀ := by
          rw [← RecurrentFrailtyUnbounded.sum_count d fun _ => η₀]; simp [hm]
        rw [hsum, ← Finset.sum_add_distrib]
        refine Finset.sum_le_sum fun g _ => ?_
        by_cases hc0 : d.count g = 0
        · rw [hc0, Nat.cast_zero, zero_mul, add_zero]; exact max_le_max (by linarith) le_rfl
        · have hc1 : d.count g = 1 := le_antisymm (h.one g) (Nat.one_le_iff_ne_zero.2 hc0)
          obtain ⟨f, rfl⟩ := count_ne_zero d hc0
          have h3 := hmin f (Finset.mem_univ f)
          rw [hc1, Nat.cast_one, one_mul, max_eq_left (by linarith)]
          linarith [le_max_left (y (d.group (d.at f))) 0]
      have h3 := ent_le hp0 hp1 η₀
      have h4 : (b * least d zc V - G * K) / θ + m / θ * η₀ ≤ 1 / θ * ∑ g, max (y g) 0 := by
        rw [one_div_mul_eq_div, div_mul_eq_mul_div, ← add_div]
        gcongr; linarith
      linarith
    · have h2 : ∑ g, max (y g - η₀) 0 + G * η₀ ≤ ∑ g, max (y g) 0 := by
        have hsum : G * η₀ = ∑ _g : γ, η₀ := by simp [hG]
        rw [hsum, ← Finset.sum_add_distrib]
        refine Finset.sum_le_sum fun g _ => ?_
        have := max_le (show y g - η₀ ≤ max (y g) 0 - η₀ by linarith [le_max_left (y g) 0])
          (show 0 ≤ max (y g) 0 - η₀ by linarith [le_max_right (y g) 0])
        linarith
      have h3 := ent_le_log_two hp0 hp1
      have h4 := log_two_add (r := -η₀)
      have h5 : (b * least d zc V - G * K) / θ + G * η₀ / θ ≤ 1 / θ * ∑ g, max (y g) 0 := by
        rw [one_div_mul_eq_div, ← add_div]; gcongr; linarith
      have h6 : η₀ / 2 ≤ G * η₀ / θ := by
        rw [div_le_div_iff₀ (by norm_num) hθ0]; nlinarith
      linarith
  rw [gamma_split h hφ hθ0]
  have s1 : ∑ f, (top zc V φ (d.group (d.at f)) - log (1 + θ * d.area φ (d.group (d.at f)))) ≤
      -(m * log (θ * c)) - logEnds d V - ∑ f, log (1 + exp (-y (d.group (d.at f)))) := by
    calc _ ≤ ∑ f, (-log (θ * c) - log (ending d V (d.group (d.at f))) -
          log (1 + exp (-y (d.group (d.at f))))) := Finset.sum_le_sum fun f _ => by
          have h1 := hlog (d.group (d.at f))
          rw [hflip] at h1
          have h2 := hylog (d.group (d.at f))
          linarith
      _ = _ := by
          rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ,
            nsmul_eq_mul, logEnds]; ring
  have s2 : 1 / θ * ∑ g, max (y g) 0 ≤ 1 / θ * ∑ g, log (1 + θ * d.area φ g) := by
    refine mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun g _ => (max_le ?_ (hpos (y g)).le).trans (hlog g))
      (by positivity)
    rw [hflip]; linarith [hpos (-y g)]
  linarith

end Surpyval.RecurrentFrailtyEnds

#print axioms Surpyval.RecurrentFrailtyEnds.recurrent_least_reached
#print axioms Surpyval.RecurrentFrailtyEnds.recurrent_least_pos
#print axioms Surpyval.RecurrentFrailtyEnds.recurrent_ends_ceiling
