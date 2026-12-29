import SurpyvalProofs.RepairPeaks
import SurpyvalProofs.GeneralLogConcave

/-!
# Imperfect repair: one age, other lives (`docs/proofs/repair.rst`, Theorem 16)

A life is a density `f` and a chance of passing `s`. `lifeLik` is the ARA or Kijima likelihood of any life, without covariates. A set of lives
`Gathers` if for every time some of them have a density there as high as asked for, and a chance of passing it of at least some `κ > 0`. The page
also asks that the chance of passing any earlier time tends to 1; the proof does without. `RepairGathers.lean` shows that the lives of the page do.
-/

open Finset Real Filter Topology

namespace Surpyval.RepairLives

open RepairAges RepairRows Rows RepairPeaks GeneralLogConcave

/-- What a density and a chance of passing are to each other, at the ages from 0 on. -/
structure IsLife (f s : ℝ → ℝ) : Prop where
  le_one : ∀ t, 0 ≤ t → s t ≤ 1
  falls : AntitoneOn s (Set.Ici 0)
  density : ∀ t, 0 < t → HasDerivAt s (-f t) t

/-- The members of a family, each a density and a chance of passing. -/
abbrev Lives := Set ((ℝ → ℝ) × (ℝ → ℝ))

/-- "The life gathers." -/
def Gathers (Fam : Lives) : Prop :=
  ∀ τ, 0 < τ → ∃ κ > 0, ∀ M, ∃ L ∈ Fam, IsLife L.1 L.2 ∧ M < L.1 τ ∧ κ ≤ L.2 τ

/-- What has a family that gathers among its members gathers. -/
lemma Gathers.mono {A B : Lives} (h : Gathers A) (hAB : A ⊆ B) : Gathers B := fun τ hτ => by
  obtain ⟨κ, h1, h2⟩ := h τ hτ
  exact ⟨κ, h1, fun M => by obtain ⟨L, h3, h4⟩ := h2 M; exact ⟨L, hAB h3, h4⟩⟩

variable {ι : Type*} [Fintype ι] {S : Rows ι 0}

/-- The log-likelihood of a life with the density `f` and the chance of passing `s`, without covariates: a row starts at the age `v`, which the
item has passed, and ends at `u`. -/
noncomputable def lifeLik (S : Rows ι 0) (f s : ℝ → ℝ) (q : ℝ) : ℝ :=
  ∑ r, ((if S.fail r then log (f (S.u r q)) else log (s (S.u r q))) - log (s (S.v r q)))

/-- **Theorem 16** of repair.rst, of rows: where one age explains the data at some repair the likelihood of a life that gathers has no upper
limit, at that repair. -/
theorem no_ceiling_lives (h : S.Legal) (ht : ¬S.Tied) {q : ℝ} (hq : 0 ≤ q) (h1 : S.OneAge q) {Fam : Lives} (hF : Gathers Fam) (M : ℝ) :
    ∃ L ∈ Fam, IsLife L.1 L.2 ∧ M < lifeLik S L.1 L.2 q := by
  obtain ⟨θ, h2, h3⟩ := h1
  simp only [eta_none] at h2 h3
  have hu : ∀ r, 0 < S.u r q := fun r => h.u_pos (h.x_pos ht r) hq
  set τ := exp θ.1
  have hτ : 0 < τ := exp_pos _
  have hut : ∀ r, S.u r q ≤ τ := fun r => by rw [← exp_log (hu r)]; exact exp_le_exp.2 (h3 r)
  have hue : ∀ r, S.fail r = true → S.u r q = τ := fun r hr => by rw [← exp_log (hu r), h2 r hr]
  obtain ⟨κ, hκ, hFam⟩ := hF τ hτ
  set n : ℝ := (Fintype.card ι : ℝ)
  set M' := |M| + n * |log κ| + 1
  have hM' : 0 < M' := by positivity
  obtain ⟨L, hL, hlife, hf, hs⟩ := hFam (exp M')
  refine ⟨L, hL, hlife, ?_⟩
  have hf' : M' < log (L.1 τ) := (lt_log_iff_exp_lt ((exp_pos _).trans hf)).2 hf
  have key : ∀ t, 0 ≤ t → t ≤ τ → κ ≤ L.2 t := fun t h4 h5 => hs.trans (hlife.falls h4 hτ.le h5)
  have low : ∀ r, (if S.fail r then log (L.1 τ) else 0) - |log κ| ≤
      (if S.fail r then log (L.1 (S.u r q)) else log (L.2 (S.u r q))) - log (L.2 (S.v r q)) := fun r => by
    have hv0 := h.v_nonneg r hq
    have h4 := key _ hv0 ((h.v_le_u r q).trans (hut r))
    have h5 : log (L.2 (S.v r q)) ≤ 0 := log_nonpos (hκ.le.trans h4) (hlife.le_one _ hv0)
    have h6 := abs_nonneg (log κ)
    split_ifs with hr
    · rw [hue r hr]; linarith
    · have h7 := log_le_log hκ (key _ (hu r).le (hut r))
      linarith [neg_abs_le (log κ)]
  obtain ⟨r₀, hr₀⟩ := h.some_fail
  have h8 : log (L.1 τ) ≤ ∑ r, if S.fail r then log (L.1 τ) else 0 := by
    have := single_le_sum (f := fun r => if S.fail r then log (L.1 τ) else 0)
      (fun r _ => by split_ifs; exacts [(hM'.trans hf').le, le_rfl]) (mem_univ r₀)
    simpa [hr₀] using this
  have h9 := sum_le_sum fun r (_ : r ∈ univ) => low r
  rw [sum_sub_distrib, sum_const, card_univ, nsmul_eq_mul] at h9
  rw [lifeLik]
  simp only [M'] at hf'
  linarith [le_abs_self M]

variable {κ : Type*} [Fintype κ]

/-- **Theorem 16** of repair.rst: of items under any of the three repairs, without covariates and with no tied failure: if some repair `q` (from 0 to
1 for ARA) puts every failure at one age and no row past it, the likelihood of a life that gathers has no upper limit. -/
theorem repair_one_age_lives {R : Repair} (hR : R.Legal) {I : κ → Item 0} (hI : ∀ i, (I i).Legal)
    (hf : ∃ i, (I i).running = false ∨ 1 < (I i).gaps.length) (ht : ¬(ofItems R I).Tied) {q : ℝ} (hq : 0 ≤ q)
    (h1 : (ofItems R I).OneAge q) {Fam : Lives} (hF : Gathers Fam) (M : ℝ) :
    ∃ L ∈ Fam, IsLife L.1 L.2 ∧ M < lifeLik (ofItems R I) L.1 L.2 q :=
  no_ceiling_lives (ofItems_legal hR hI hf (rank_plain hf)) ht hq h1 hF M

/-! ## Lives with a location and a scale -/

/-- The members of a law with a location and a scale. -/
def lineLives (F g : ℝ → ℝ) : Lives := {L | ∃ μ σ : ℝ, 0 < σ ∧ L = (fun t => g ((t - μ) / σ) / σ, fun t => 1 - F ((t - μ) / σ))}

/-- The members of a law whose log has a location and a scale. Every item passes the age 0. -/
noncomputable def logLives (F g : ℝ → ℝ) : Lives :=
  {L | ∃ μ σ : ℝ, 0 < σ ∧ L = (fun t => g ((log t - μ) / σ) / (σ * t), fun t => if t ≤ 0 then 1 else 1 - F ((log t - μ) / σ))}

/-- A chance of passing that is 1 up to the age 0 and has the slope `-f` from there on is a life's. -/
lemma isLife_guard {f G : ℝ → ℝ} (hG : ∀ t, 0 < t → HasDerivAt G (-f t) t) (hf : ∀ t, 0 < t → 0 ≤ f t) (h1 : ∀ t, 0 < t → G t ≤ 1) :
    IsLife f fun t => if t ≤ 0 then 1 else G t := by
  have anti : AntitoneOn G (Set.Ioi 0) := by
    refine antitoneOn_of_deriv_nonpos (convex_Ioi 0) (fun t ht => (hG t ht).continuousAt.continuousWithinAt)
      (fun t ht => (hG t (interior_subset ht)).differentiableAt.differentiableWithinAt) fun t ht => ?_
    rw [(hG t (interior_subset ht)).deriv]; linarith [hf t (interior_subset ht)]
  refine ⟨fun t _ => ?_, fun a ha b _ hab => ?_, fun t ht => ?_⟩
  · split_ifs with h0
    · exact le_rfl
    · exact h1 t (not_le.1 h0)
  · show (if b ≤ 0 then 1 else G b) ≤ if a ≤ 0 then 1 else G a
    split_ifs with h3 h4 h4
    · exact le_rfl
    · exact absurd (hab.trans h3) h4
    · exact h1 b (not_le.1 h3)
    · exact anti (not_le.1 h4) (not_le.1 h3) hab
  · refine (hG t ht).congr_of_eventuallyEq ?_
    filter_upwards [Ioi_mem_nhds ht] with t (ht : 0 < t)
    exact ite_eq_right (not_le.2 ht)

variable {F g ψ : ℝ → ℝ}

/-- A law with a location and a scale gathers: about its middle, with a small scale. -/
theorem lineLives_gathers (h : LogConcaveLaw F g ψ) : Gathers (lineLives F g) := fun τ hτ => by
  have h1 := h.F_lt_one 0
  refine ⟨1 - F 0, by linarith, fun M => ?_⟩
  have hg := h.pos 0
  set σ := g 0 / (|M| + 1)
  have hσ : 0 < σ := by positivity
  refine ⟨_, ⟨τ, σ, hσ, rfl⟩, ⟨fun t _ => ?_, fun a _ b _ hab => ?_, fun t _ => ?_⟩, ?_, ?_⟩
  · have := h.F_pos ((t - τ) / σ); show 1 - _ ≤ 1; linarith
  · exact sub_le_sub_left (h.strictMono.monotone (by gcongr)) 1
  · have hz : HasDerivAt (fun t => (t - τ) / σ) (1 / σ) t := ((hasDerivAt_id t).sub_const τ).div_const σ
    refine (((h.density _).comp t hz).const_sub 1).congr_deriv ?_
    ring
  · show M < g ((τ - τ) / σ) / σ
    rw [sub_self, zero_div]
    simp only [σ]; field_simp; linarith [le_abs_self M]
  · show 1 - F 0 ≤ 1 - F ((τ - τ) / σ); rw [sub_self, zero_div]

/-- A law whose log has a location and a scale gathers. -/
theorem logLives_gathers (h : LogConcaveLaw F g ψ) : Gathers (logLives F g) := fun τ hτ => by
  have h1 := h.F_lt_one 0
  refine ⟨1 - F 0, by linarith, fun M => ?_⟩
  have hg := h.pos 0
  set σ := g 0 / ((|M| + 1) * τ)
  have hσ : 0 < σ := by positivity
  refine ⟨_, ⟨log τ, σ, hσ, rfl⟩, isLife_guard (fun t ht => ?_) (fun t ht => ?_) (fun t _ => ?_), ?_, ?_⟩
  · have hz : HasDerivAt (fun t => (log t - log τ) / σ) (t⁻¹ / σ) t := ((hasDerivAt_log ht.ne').sub_const (log τ)).div_const σ
    refine (((h.density _).comp t hz).const_sub 1).congr_deriv ?_
    field_simp
  · have := h.pos ((log t - log τ) / σ); positivity
  · have := h.F_pos ((log t - log τ) / σ); linarith
  · show M < g ((log τ - log τ) / σ) / (σ * τ)
    rw [sub_self, zero_div]
    simp only [σ]; field_simp; linarith [le_abs_self M]
  · show 1 - F 0 ≤ if τ ≤ 0 then 1 else 1 - F ((log τ - log τ) / σ)
    rw [ite_eq_right (not_le.2 hτ), sub_self, zero_div]

/-! ## The five of the page that are of this kind, and the Weibull -/

/-- The standard Normal's chance of being below `z`, ... -/
noncomputable def Phi (z : ℝ) : ℝ := ∫ u in Set.Iic z, exp (-u ^ 2 / 2) / √(2 * π)

/-- ... and its density. -/
noncomputable def phi (z : ℝ) : ℝ := exp (-z ^ 2 / 2) / √(2 * π)

lemma law_normal : LogConcaveLaw Phi phi fun z => -z := normal_law

/-- The standard Logistic. -/
noncomputable def Lam (z : ℝ) : ℝ := (1 + exp (-z))⁻¹

/-- Its density. -/
noncomputable def lam (z : ℝ) : ℝ := (1 + exp (-z))⁻¹ * (1 - (1 + exp (-z))⁻¹)

lemma law_logistic : LogConcaveLaw Lam lam (fun z => 1 - 2 * (1 + exp (-z))⁻¹) := logistic_law

lemma law_gumbelLEV : LogConcaveLaw (fun z => exp (-exp (-z))) (fun z => exp (-(z + exp (-z)))) (fun z => -(1 - exp (-z))) := by
  have := sev_law.flip
  simp only [sub_sub_cancel] at this
  convert this using 3
  ring

/-- **Other lives** of repair.rst: a Normal life gathers. -/
theorem gathers_normal : Gathers (lineLives Phi phi) := lineLives_gathers law_normal

/-- **Other lives** of repair.rst: a LogNormal life gathers. -/
theorem gathers_logNormal : Gathers (logLives Phi phi) := logLives_gathers law_normal

/-- **Other lives** of repair.rst: a Logistic life gathers. -/
theorem gathers_logistic : Gathers (lineLives Lam lam) := lineLives_gathers law_logistic

/-- **Other lives** of repair.rst: a LogLogistic life gathers. -/
theorem gathers_logLogistic : Gathers (logLives Lam lam) := logLives_gathers law_logistic

/-- **Other lives** of repair.rst: a GumbelLEV life gathers. -/
theorem gathers_gumbelLEV : Gathers (lineLives (fun z => exp (-exp (-z))) (fun z => exp (-(z + exp (-z))))) :=
  lineLives_gathers law_gumbelLEV

/-- The Weibull lives. -/
noncomputable def weibullLives : Lives :=
  {L | ∃ α β : ℝ, 0 < α ∧ 0 < β ∧ L = (fun t => β / α * (t / α) ^ (β - 1) * exp (-(t / α) ^ β), fun t => exp (-(t / α) ^ β))}

lemma weibull_isLife {α β : ℝ} (hα : 0 < α) (hβ : 0 < β) :
    IsLife (fun t => β / α * (t / α) ^ (β - 1) * exp (-(t / α) ^ β)) fun t => exp (-(t / α) ^ β) := by
  refine ⟨fun t ht => ?_, fun a (ha : 0 ≤ a) b _ hab => ?_, fun t ht => ?_⟩
  · rw [← exp_zero]; exact exp_le_exp.2 (neg_nonpos.2 (by positivity))
  · exact exp_le_exp.2 (neg_le_neg (rpow_le_rpow (by positivity) (by gcongr) hβ.le))
  · have h1 : HasDerivAt (fun t => t / α) (1 / α) t := (hasDerivAt_id t).div_const α
    refine ((h1.rpow_const (p := β) (Or.inl (by positivity))).fun_neg.exp).congr_deriv ?_
    ring

/-- **Other lives** of repair.rst: "or a Weibull": it gathers. -/
theorem gathers_weibull : Gathers weibullLives := fun τ hτ => by
  refine ⟨exp (-1), exp_pos _, fun M => ?_⟩
  have hβ : 0 < (|M| + 1) * τ * exp 1 := by positivity
  refine ⟨_, ⟨τ, _, hτ, hβ, rfl⟩, weibull_isLife hτ hβ, ?_, ?_⟩
  · show M < (|M| + 1) * τ * exp 1 / τ * (τ / τ) ^ _ * exp (-(τ / τ) ^ _)
    rw [div_self hτ.ne', one_rpow, one_rpow, exp_neg]
    have := exp_pos 1
    field_simp
    linarith [le_abs_self M]
  · show exp (-1) ≤ exp (-(τ / τ) ^ _); rw [div_self hτ.ne', one_rpow]

#print axioms no_ceiling_lives
#print axioms repair_one_age_lives
#print axioms gathers_normal
#print axioms gathers_logNormal
#print axioms gathers_logistic
#print axioms gathers_logLogistic
#print axioms gathers_gumbelLEV
#print axioms gathers_weibull

end Surpyval.RepairLives
