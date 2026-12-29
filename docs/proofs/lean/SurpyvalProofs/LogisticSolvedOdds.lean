import SurpyvalProofs.LogisticVerified
import SurpyvalProofs.LogisticNewton

/-!
# Proportional odds of a Logistic and of a LogLogistic, solved

Theorems 1 to 4 of `docs/proofs/logistic_solved.rst` for `LogisticPO` and for `PO(LogLogistic)`, in the parameters that SurPyval has: the baseline's own, and the coefficients `g` that multiply the odds of having survived by `exp (g'z)`; and for
`AFT(LogLogistic)`, whose coefficients multiply the age by `exp (g'z)`.

The log odds of having failed by `x` are `(x - mu) / sigma - g'z` under `LogisticPO`. So it is the Logistic with the spread `sigma` whose middle is `mu + sigma g'z` (`logisticPO_lik_eq`), and the change from `g` to `sigma g` is one-to-one.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.LogisticSolvedOdds

open Surpyval.LS

variable {ι : Type*} [Fintype ι] {p : ℕ}

/-! ## The model -/

/-- The chance to live longer when the odds of it are `phi` times those of the baseline, whose chance is `S`. -/
noncomputable def oddsSurv (phi S : ℝ) : ℝ := phi * S / ((1 - S) + phi * S)

/-- The hazard, from the baseline's chance `S` and its density `f`. -/
noncomputable def oddsHaz (phi S f : ℝ) : ℝ := f / S / ((1 - S) + phi * S)

/-- The odds are `phi` times the baseline's: what the model is. -/
theorem oddsSurv_odds {phi S : ℝ} (hp : 0 < phi) (h0 : 0 < S) (h1 : S < 1) : oddsSurv phi S / (1 - oddsSurv phi S) = phi * (S / (1 - S)) := by
  have a : 0 < 1 - S := by linarith
  have b : 0 < (1 - S) + phi * S := by positivity
  have c : 1 - oddsSurv phi S = (1 - S) / ((1 - S) + phi * S) := by rw [oddsSurv]; field_simp; ring
  rw [c, oddsSurv]; field_simp

/-- The hazard times the chance to live longer is the density: the slope of the chance to have failed. -/
theorem oddsHaz_dens {phi : ℝ} (hp : 0 < phi) {S : ℝ → ℝ} {f x : ℝ} (h0 : 0 < S x) (h1 : S x ≤ 1) (hS : HasDerivAt S (-f) x) :
    HasDerivAt (fun x => 1 - oddsSurv phi (S x)) (oddsHaz phi (S x) f * oddsSurv phi (S x)) x := by
  have b : 0 < (1 - S x) + phi * S x := by have : 0 < phi * S x := mul_pos hp h0; linarith
  have h := ((hS.const_mul phi).div ((hS.const_sub 1).add (hS.const_mul phi)) b.ne').const_sub 1
  refine h.congr_deriv ?_
  simp only [oddsHaz, oddsSurv, Pi.add_apply]
  field_simp
  ring

/-- The log-likelihood of proportional odds, with the baseline's chance `S` and density `f`: the odds of a unit with the covariates `z` are multiplied by `exp (g'z)`. -/
noncomputable def poLik (D : ι → SeenRow p) (S f : ℝ → ℝ) (g : Fin p → ℝ) : ℝ :=
  ∑ i, (D i).n * log (seenChance (fun x => 1 - oddsSurv (exp (g ⬝ᵥ (D i).z)) (S x)) (fun x => oddsHaz (exp (g ⬝ᵥ (D i).z)) (S x) (f x) * oddsSurv (exp (g ⬝ᵥ (D i).z)) (S x)) (D i).seen)

/-- The log-likelihood of `LogisticPO`, with its own parameters. -/
noncomputable def logisticPoLik (D : ι → SeenRow p) (mu sigma : ℝ) (g : Fin p → ℝ) : ℝ := poLik D (fun x => 1 - LS.logisF mu sigma x) (LS.logisDens mu sigma) g

/-- The log-likelihood of `PO(LogLogistic)`, with its own parameters. -/
noncomputable def loglogisticPoLik (D : ι → SeenRow p) (alpha beta : ℝ) (g : Fin p → ℝ) : ℝ := poLik D (llSurv alpha beta) (llDens alpha beta) g

/-- `(mu, sigma, g)` is a best answer. -/
def IsLogisticPoBest (D : ι → SeenRow p) (mu sigma : ℝ) (g : Fin p → ℝ) : Prop :=
  0 < sigma ∧ ∀ m s g', 0 < s → logisticPoLik D m s g' ≤ logisticPoLik D mu sigma g

/-- `(alpha, beta, g)` is a best answer. -/
def IsLoglogisticPoBest (D : ι → SeenRow p) (alpha beta : ℝ) (g : Fin p → ℝ) : Prop :=
  0 < alpha ∧ 0 < beta ∧ ∀ a b g', 0 < a → 0 < b → loglogisticPoLik D a b g' ≤ loglogisticPoLik D alpha beta g

/-! ## The change of coefficients -/

/-- One unit: the law is the Logistic with the middle moved by `sigma` times the log of the multiplier. -/
lemma logistic_po_unit {sigma : ℝ} (hs : 0 < sigma) (mu c x : ℝ) :
    1 - oddsSurv (exp c) (1 - LS.logisF mu sigma x) = LS.logisF (mu + sigma * c) sigma x ∧
      oddsHaz (exp c) (1 - LS.logisF mu sigma x) (LS.logisDens mu sigma x) * oddsSurv (exp c) (1 - LS.logisF mu sigma x) = LS.logisDens (mu + sigma * c) sigma x := by
  have e : exp (-((x - (mu + sigma * c)) / sigma)) = exp (-((x - mu) / sigma)) * exp c := by rw [← exp_add]; congr 1; field_simp; ring
  unfold oddsSurv oddsHaz LS.logisF LS.logisDens
  rw [e]
  have a := exp_pos (-((x - mu) / sigma)); have b := exp_pos c
  generalize exp (-((x - mu) / sigma)) = A at *
  generalize exp c = B at *
  have h1 : 1 - 1 / (1 + A) = A / (1 + A) := by field_simp; ring
  rw [h1]
  have h2 : 1 - A / (1 + A) + B * (A / (1 + A)) = (1 + A * B) / (1 + A) := by field_simp; ring
  rw [h2]
  constructor
  · field_simp; ring
  · field_simp

/-- The likelihood of `LogisticPO` is that of the Logistic with the spread `sigma` and the middles `mu + (sigma g)'z`. -/
theorem logisticPO_lik_eq (D : ι → SeenRow p) {sigma : ℝ} (hs : 0 < sigma) (mu : ℝ) (g : Fin p → ℝ) : logisticPoLik D mu sigma g = LS.logisLik D sigma (mu, sigma • g) := by
  unfold logisticPoLik poLik LS.logisLik
  refine Finset.sum_congr rfl fun i _ => ?_
  congr 3
  · funext x; rw [(logistic_po_unit hs mu _ x).1]; simp [smul_dotProduct]
  · funext x; rw [(logistic_po_unit hs mu _ x).2]; simp [smul_dotProduct]

/-- A best `LogisticPO` is a best Logistic, and the other way round. -/
theorem logisticPO_best_iff {D : ι → SeenRow p} {mu sigma : ℝ} {g : Fin p → ℝ} : IsLogisticPoBest D mu sigma g ↔ LS.IsLogisBest D sigma (mu, sigma • g) := by
  refine and_congr_right fun hs => ⟨fun h s k hs' => ?_, fun h m s g' hs' => ?_⟩
  · have := h k.1 s (s⁻¹ • k.2) hs'
    rwa [logisticPO_lik_eq D hs', logisticPO_lik_eq D hs, smul_inv_smul₀ hs'.ne'] at this
  · rw [logisticPO_lik_eq D hs', logisticPO_lik_eq D hs]; exact h s _ hs'

/-- The log of the baseline's scale is the middle on the logs of the ages, one over its shape the spread; and what a failure at a known age adds does not hang on the parameters. -/
theorem loglogisticPO_lik_eq {D : ι → SeenRow p} (hp : ∀ i, (D i).AgesPos) {alpha beta : ℝ} (ha : 0 < alpha) (hb : 0 < beta) (g : Fin p → ℝ) :
    loglogisticPoLik D alpha beta g = logisticPoLik (onLog D) (log alpha) (1 / beta) g - logAges D := by
  -- both are what `loglogisLik_eq` speaks of: the LogLogistic with the scale moved by `g'z / beta`
  have key : loglogisticPoLik D alpha beta g = loglogisLik D beta (log alpha, (1 / beta) • g) := by
    unfold loglogisticPoLik poLik loglogisLik
    refine Finset.sum_congr rfl fun i _ => ?_
    set c := g ⬝ᵥ (D i).z with hc
    have em : exp ((log alpha, (1 / beta) • g).1 + (log alpha, (1 / beta) • g).2 ⬝ᵥ (D i).z) = alpha * exp (c / beta) := by
      simp only [smul_dotProduct, smul_eq_mul, ← hc]
      rw [exp_add, exp_log ha]; congr 2; ring
    rw [em]
    -- at an age above 0
    have pw : ∀ x : ℝ, 0 < x → (x / alpha) ^ beta = (x / (alpha * exp (c / beta))) ^ beta * exp c := fun x hx => by
      have h1 : x / alpha = x / (alpha * exp (c / beta)) * exp (c / beta) := by have := exp_pos (c / beta); field_simp
      have h2 : exp (c / beta) ^ beta = exp c := by rw [← exp_mul]; congr 1; field_simp
      rw [h1, mul_rpow (by positivity) (exp_pos _).le, h2]
    have pd : ∀ y : ℝ, 0 < y → y ^ (beta - 1) = y ^ beta / y := fun y hy => by rw [rpow_sub hy, rpow_one]
    have eS : ∀ x, 0 < x → oddsSurv (exp c) (llSurv alpha beta x) = llSurv (alpha * exp (c / beta)) beta x := fun x hx => by
      unfold oddsSurv llSurv
      rw [pw x hx]
      have : 0 < (x / (alpha * exp (c / beta))) ^ beta := by positivity
      have := exp_pos c
      generalize (x / (alpha * exp (c / beta))) ^ beta = P at *
      generalize exp c = B at *
      have h2 : 1 - 1 / (1 + P * B) + B * (1 / (1 + P * B)) = B * (1 + P) / (1 + P * B) := by field_simp; ring
      rw [h2]; field_simp
    have ef : ∀ x, 0 < x → oddsHaz (exp c) (llSurv alpha beta x) (llDens alpha beta x) * oddsSurv (exp c) (llSurv alpha beta x) = llDens (alpha * exp (c / beta)) beta x := fun x hx => by
      unfold oddsHaz oddsSurv llSurv llDens
      rw [pd _ (by positivity), pd _ (by positivity), pw x hx]
      have : 0 < (x / (alpha * exp (c / beta))) ^ beta := by positivity
      have := exp_pos c
      have := exp_pos (c / beta)
      generalize (x / (alpha * exp (c / beta))) ^ beta = P at *
      generalize exp c = B at *
      generalize exp (c / beta) = E at *
      have h2 : 1 - 1 / (1 + P * B) + B * (1 / (1 + P * B)) = B * (1 + P) / (1 + P * B) := by field_simp; ring
      rw [h2]; field_simp
    have h2 := hp i
    simp only [SeenRow.AgesPos] at h2
    cases hs : (D i).seen <;> simp only [hs, seenChance] at h2 ⊢
    · rw [ef _ h2]
    · rw [eS _ h2]
    · rw [eS _ h2]
    · rw [eS _ h2.1, eS _ h2.2]
  rw [key, loglogisLik_eq hp hb, logisticPO_lik_eq _ (by positivity)]

/-- A best `PO(LogLogistic)` is a best `LogisticPO` of the logs of the ages, and the other way round. -/
theorem loglogisticPO_best_iff {D : ι → SeenRow p} (hp : ∀ i, (D i).AgesPos) {alpha beta : ℝ} (ha : 0 < alpha) (hb : 0 < beta) {g : Fin p → ℝ} :
    IsLoglogisticPoBest D alpha beta g ↔ IsLogisticPoBest (onLog D) (log alpha) (1 / beta) g := by
  constructor
  · intro h
    refine ⟨by positivity, fun m s g' hs => ?_⟩
    have := h.2.2 (exp m) (1 / s) g' (exp_pos m) (by positivity)
    rw [loglogisticPO_lik_eq hp (exp_pos m) (by positivity), loglogisticPO_lik_eq hp ha hb, one_div_one_div, log_exp] at this; linarith
  · intro h
    refine ⟨ha, hb, fun a b g' ha' hb' => ?_⟩
    have := h.2 (log a) (1 / b) g' (by positivity)
    rw [loglogisticPO_lik_eq hp ha' hb', loglogisticPO_lik_eq hp ha hb]; linarith

/-! ## Theorems 1 to 4 for `LogisticPO` -/

variable {D : ι → SeenRow p}

/-- The numbers of the line, from the parameters of `LogisticPO`: `b = 1 / sigma`, `a = -mu / sigma` and `γ = -g`. -/
noncomputable def poLine (mu sigma : ℝ) (g : Fin p → ℝ) : Fin (p + 2) → ℝ := vecCons (1 / sigma) (vecCons (-mu / sigma) (-g))

lemma poLine_eq {sigma : ℝ} (hs : 0 < sigma) (mu : ℝ) (g : Fin p → ℝ) : poLine mu sigma g = toLine sigma (mu, sigma • g) := by
  unfold poLine toLine
  congr 2
  funext i; have := hs.ne'; simp only [Pi.neg_apply, Pi.smul_apply, smul_eq_mul]; field_simp

lemma exists_logisticPO_iff : (∃ mu sigma g, IsLogisticPoBest D mu sigma g) ↔ ∃ s k, LS.IsLogisBest D s k := by
  constructor
  · rintro ⟨mu, s, g, h⟩; exact ⟨s, _, logisticPO_best_iff.1 h⟩
  · rintro ⟨s, k, h⟩
    exact ⟨k.1, s, s⁻¹ • k.2, logisticPO_best_iff.2 (by rwa [smul_inv_smul₀ h.1.ne'])⟩

/-- **Theorem 1**, `LogisticPO`: one best answer at most, if the rows determine the unknowns. -/
theorem logisticPO_one_best (hD : ∀ i, (D i).Legal) (hd : RowsDetermine D) {mu mu' sigma sigma' : ℝ} {g g' : Fin p → ℝ}
    (h : IsLogisticPoBest D mu sigma g) (h' : IsLogisticPoBest D mu' sigma' g') : mu = mu' ∧ sigma = sigma' ∧ g = g' := by
  obtain ⟨a, b⟩ := logistic_one_best hD hd (logisticPO_best_iff.1 h) (logisticPO_best_iff.1 h')
  subst a
  exact ⟨congrArg Prod.fst b, rfl, smul_right_injective _ h.1.ne' (congrArg Prod.snd b)⟩

/-- **Theorem 2 (a)**, `LogisticPO`: with a failure at a known age or between two there is a best answer exactly if no direction, but 0, with `b` not falling agrees with every row. -/
theorem logisticPO_exists_iff (hD : ∀ i, (D i).Legal) (hd : RowsDetermine D) (hE : ∃ i, (D i).Ended) :
    (∃ mu sigma g, IsLogisticPoBest D mu sigma g) ↔ ¬ ∃ h : Fin (p + 2) → ℝ, h ≠ 0 ∧ 0 ≤ h 0 ∧ ∀ i, (D i).AgreesWith h :=
  exists_logisticPO_iff.trans (LS.logistic_best_iff hD hd hE)

/-- **Theorem 2 (b)**, `LogisticPO`: units that are running or failed by an age. -/
theorem logisticPO_exists_iff_looked (hD : ∀ i, (D i).Legal) (hd : RowsDetermine D) (hE : ¬ ∃ i, (D i).Ended) :
    (∃ mu sigma g, IsLogisticPoBest D mu sigma g) ↔
      (¬ ∃ h : Fin (p + 2) → ℝ, h ≠ 0 ∧ ∀ i, (D i).AgreesWith h) ∧ ∃ θ, (∀ θ', lookedLik D θ' ≤ lookedLik D θ) ∧ 0 < θ 0 :=
  exists_logisticPO_iff.trans (logistic_best_iff_looked hD hd hE)

/-- **Theorem 3**, `LogisticPO`: if there is a best answer the steps go to it, from any start with `b > 0`. -/
theorem logisticPO_newton (hD : ∀ i, (D i).Legal) (hd : RowsDetermine D) {mu sigma : ℝ} {g : Fin p → ℝ} (hbest : IsLogisticPoBest D mu sigma g)
    {θ0 : Fin (p + 2) → ℝ} (h0 : 0 < θ0 0) : Tendsto (fun i => (lineNewton D)^[i] θ0) atTop (𝓝 (poLine mu sigma g)) := by
  rw [poLine_eq hbest.1]; exact logistic_newton hD hd (logisticPO_best_iff.1 hbest) h0

/-- **Theorem 4**, `LogisticPO`: one look at `(mu, sigma, g)`. If `H` is positive definite there and `u = λ M ≤ 1/2`, there is a best answer, one only; the log-likelihood here is below its by at most `(u + (1 - u) log(1 - u)) / u² · λ²`; and in the
lengths `√(h'Hh)` it is at most `-log(1 - u) / M` away. -/
theorem logisticPO_verified (hD : ∀ i, (D i).Legal) {mu sigma : ℝ} {g : Fin p → ℝ} (hs : 0 < sigma) {θ : Fin (p + 2) → ℝ} (hθ : θ = poLine mu sigma g)
    (hH : (lineHess D θ).PosDef) {M : ℝ} (hM : Covers D θ M) (hu : lineDec D θ * M ≤ 1 / 2) :
    ∃ mu' sigma' g', IsLogisticPoBest D mu' sigma' g' ∧ (∀ m s c, IsLogisticPoBest D m s c → m = mu' ∧ s = sigma' ∧ c = g') ∧
      0 ≤ logisticPoLik D mu' sigma' g' - logisticPoLik D mu sigma g ∧
        logisticPoLik D mu' sigma' g' - logisticPoLik D mu sigma g ≤ offBy (lineDec D θ * M) / (lineDec D θ * M) ^ 2 * lineDec D θ ^ 2 ∧
          √((poLine mu' sigma' g' - θ) ⬝ᵥ (lineHess D θ *ᵥ (poLine mu' sigma' g' - θ))) ≤ -log (1 - lineDec D θ * M) / M := by
  have eθ : θ = toLine sigma (mu, sigma • g) := hθ.trans (poLine_eq hs mu g)
  have hb : 0 < θ 0 := eθ ▸ toLine_pos hs _
  obtain ⟨s, k, h1, h2, h3, h4, h5⟩ := logistic_verified hD hb hH hM hu
  have hs' := h1.1
  have ek : ((k.1, s • (s⁻¹ • k.2)) : ℝ × (Fin p → ℝ)) = k := by rw [smul_inv_smul₀ hs'.ne']
  have e : lineLogLik D θ = logisticPoLik D mu sigma g := by rw [eθ, lineLogLik_toLine D hs, logisticPO_lik_eq D hs]
  have e' : logisticPoLik D k.1 s (s⁻¹ • k.2) = LS.logisLik D s k := by rw [logisticPO_lik_eq D hs', ek]
  refine ⟨k.1, s, s⁻¹ • k.2, logisticPO_best_iff.2 (by rwa [ek]), fun m t c h => ?_, by rw [e', ← e]; exact h3, by rw [e', ← e]; exact h4, by rw [poLine_eq hs', ek]; exact h5⟩
  obtain ⟨a, b⟩ := h2 _ _ (logisticPO_best_iff.1 h)
  subst a
  exact ⟨by rw [← b], rfl, by rw [← b, inv_smul_smul₀ hs'.ne']⟩

/-! ## Theorems 1 to 4 for `PO(LogLogistic)` -/

lemma exists_loglogisticPO_iff (hp : ∀ i, (D i).AgesPos) : (∃ alpha beta g, IsLoglogisticPoBest D alpha beta g) ↔ ∃ mu sigma g, IsLogisticPoBest (onLog D) mu sigma g := by
  constructor
  · rintro ⟨a, b, g, h⟩; exact ⟨_, _, g, (loglogisticPO_best_iff hp h.1 h.2.1).1 h⟩
  · rintro ⟨m, s, g, h⟩
    have := h.1
    exact ⟨exp m, 1 / s, g, (loglogisticPO_best_iff hp (exp_pos m) (by positivity)).2 (by rwa [log_exp, one_div_one_div])⟩

/-- **Theorem 1**, `PO(LogLogistic)`. -/
theorem loglogisticPO_one_best (hD : ∀ i, (D i).Legal) (hp : ∀ i, (D i).AgesPos) (hd : RowsDetermine (onLog D)) {alpha alpha' beta beta' : ℝ} {g g' : Fin p → ℝ}
    (h : IsLoglogisticPoBest D alpha beta g) (h' : IsLoglogisticPoBest D alpha' beta' g') : alpha = alpha' ∧ beta = beta' ∧ g = g' := by
  obtain ⟨a, b, c⟩ := logisticPO_one_best (onLog_legal hD hp) hd ((loglogisticPO_best_iff hp h.1 h.2.1).1 h) ((loglogisticPO_best_iff hp h'.1 h'.2.1).1 h')
  exact ⟨log_injOn_pos h.1 h'.1 a, by simpa using b, c⟩

/-- **Theorem 2 (a)**, `PO(LogLogistic)`: the directions are those on the logs of the ages. -/
theorem loglogisticPO_exists_iff (hD : ∀ i, (D i).Legal) (hp : ∀ i, (D i).AgesPos) (hd : RowsDetermine (onLog D)) (hE : ∃ i, (D i).Ended) :
    (∃ alpha beta g, IsLoglogisticPoBest D alpha beta g) ↔ ¬ ∃ h : Fin (p + 2) → ℝ, h ≠ 0 ∧ 0 ≤ h 0 ∧ ∀ i, (onLog D i).AgreesWith h :=
  (exists_loglogisticPO_iff hp).trans (logisticPO_exists_iff (onLog_legal hD hp) hd (ended_onLog.2 hE))

/-- **Theorem 2 (b)**, `PO(LogLogistic)`. -/
theorem loglogisticPO_exists_iff_looked (hD : ∀ i, (D i).Legal) (hp : ∀ i, (D i).AgesPos) (hd : RowsDetermine (onLog D)) (hE : ¬ ∃ i, (D i).Ended) :
    (∃ alpha beta g, IsLoglogisticPoBest D alpha beta g) ↔
      (¬ ∃ h : Fin (p + 2) → ℝ, h ≠ 0 ∧ ∀ i, (onLog D i).AgreesWith h) ∧ ∃ θ, (∀ θ', lookedLik (onLog D) θ' ≤ lookedLik (onLog D) θ) ∧ 0 < θ 0 :=
  (exists_loglogisticPO_iff hp).trans (logisticPO_exists_iff_looked (onLog_legal hD hp) hd fun h => hE (ended_onLog.1 h))

/-- **Theorem 3**, `PO(LogLogistic)`: the same steps, on the logs of the ages. -/
theorem loglogisticPO_newton (hD : ∀ i, (D i).Legal) (hp : ∀ i, (D i).AgesPos) (hd : RowsDetermine (onLog D)) {alpha beta : ℝ} {g : Fin p → ℝ} (hbest : IsLoglogisticPoBest D alpha beta g)
    {θ0 : Fin (p + 2) → ℝ} (h0 : 0 < θ0 0) : Tendsto (fun i => (lineNewton (onLog D))^[i] θ0) atTop (𝓝 (poLine (log alpha) (1 / beta) g)) :=
  logisticPO_newton (onLog_legal hD hp) hd ((loglogisticPO_best_iff hp hbest.1 hbest.2.1).1 hbest) h0

/-- **Theorem 4**, `PO(LogLogistic)`: the same look, at the logs of the ages. -/
theorem loglogisticPO_verified (hD : ∀ i, (D i).Legal) (hp : ∀ i, (D i).AgesPos) {alpha beta : ℝ} {g : Fin p → ℝ} (ha : 0 < alpha) (hb : 0 < beta)
    {θ : Fin (p + 2) → ℝ} (hθ : θ = poLine (log alpha) (1 / beta) g) (hH : (lineHess (onLog D) θ).PosDef) {M : ℝ} (hM : Covers (onLog D) θ M) (hu : lineDec (onLog D) θ * M ≤ 1 / 2) :
    ∃ alpha' beta' g', IsLoglogisticPoBest D alpha' beta' g' ∧ (∀ a b c, IsLoglogisticPoBest D a b c → a = alpha' ∧ b = beta' ∧ c = g') ∧
      0 ≤ loglogisticPoLik D alpha' beta' g' - loglogisticPoLik D alpha beta g ∧
        loglogisticPoLik D alpha' beta' g' - loglogisticPoLik D alpha beta g ≤ offBy (lineDec (onLog D) θ * M) / (lineDec (onLog D) θ * M) ^ 2 * lineDec (onLog D) θ ^ 2 ∧
          √((poLine (log alpha') (1 / beta') g' - θ) ⬝ᵥ (lineHess (onLog D) θ *ᵥ (poLine (log alpha') (1 / beta') g' - θ))) ≤ -log (1 - lineDec (onLog D) θ * M) / M := by
  obtain ⟨m, s, c, h1, h2, h3, h4, h5⟩ := logisticPO_verified (onLog_legal hD hp) (by positivity : 0 < 1 / beta) hθ hH hM hu
  have hs := h1.1
  have hs' : 0 < 1 / s := by positivity
  have e : loglogisticPoLik D (exp m) (1 / s) c - loglogisticPoLik D alpha beta g = logisticPoLik (onLog D) m s c - logisticPoLik (onLog D) (log alpha) (1 / beta) g := by
    rw [loglogisticPO_lik_eq hp (exp_pos m) hs', loglogisticPO_lik_eq hp ha hb, one_div_one_div, log_exp]; ring
  refine ⟨exp m, 1 / s, c, (loglogisticPO_best_iff hp (exp_pos m) hs').2 (by rwa [log_exp, one_div_one_div]), fun a b c' h => ?_, by rw [e]; exact h3, by rw [e]; exact h4, by rw [log_exp, one_div_one_div]; exact h5⟩
  obtain ⟨x, y, z⟩ := h2 _ _ _ ((loglogisticPO_best_iff hp h.1 h.2.1).1 h)
  exact ⟨by rw [← x, exp_log h.1], by rw [← y, one_div_one_div], z⟩

/-! ## `AFT(LogLogistic)` in its own parameters -/

/-- The log-likelihood of `AFT(LogLogistic)`: a unit with the covariates `z` has at the age `x` the chance of the baseline at `exp (g'z) x`. -/
noncomputable def loglogisticAftLik (D : ι → SeenRow p) (alpha beta : ℝ) (g : Fin p → ℝ) : ℝ :=
  ∑ i, (D i).n * log (seenChance (fun x => 1 - llSurv alpha beta (exp (g ⬝ᵥ (D i).z) * x)) (fun x => exp (g ⬝ᵥ (D i).z) * llDens alpha beta (exp (g ⬝ᵥ (D i).z) * x)) (D i).seen)

/-- It is the regression of `LogisticAges.lean` with `log alpha - g'z` for the log of a unit's scale, so each theorem on that is one on `AFT(LogLogistic)`. -/
theorem loglogisticAFT_lik_eq (D : ι → SeenRow p) {alpha : ℝ} (ha : 0 < alpha) (beta : ℝ) (g : Fin p → ℝ) : loglogisticAftLik D alpha beta g = loglogisLik D beta (log alpha, -g) := by
  unfold loglogisticAftLik loglogisLik
  refine Finset.sum_congr rfl fun i _ => ?_
  set c := g ⬝ᵥ (D i).z with hc
  have em : exp ((log alpha, -g).1 + (log alpha, -g).2 ⬝ᵥ (D i).z) = alpha / exp c := by
    simp only [neg_dotProduct, ← hc]
    rw [← sub_eq_add_neg, exp_sub, exp_log ha]
  rw [em]
  have := exp_pos c
  have ex : ∀ x : ℝ, x / (alpha / exp c) = exp c * x / alpha := fun x => by field_simp
  congr 3
  · funext x; rw [llSurv, llSurv, ex]
  · funext x; rw [llDens, llDens, ex]; field_simp

/-- `(alpha, beta, g)` is a best answer of `AFT(LogLogistic)`. -/
def IsLoglogisticAftBest (D : ι → SeenRow p) (alpha beta : ℝ) (g : Fin p → ℝ) : Prop :=
  0 < alpha ∧ 0 < beta ∧ ∀ a b g', 0 < a → 0 < b → loglogisticAftLik D a b g' ≤ loglogisticAftLik D alpha beta g

/-- Its best answers are those of that regression, at `log alpha` and `-g`. -/
theorem loglogisticAFT_best_iff {D : ι → SeenRow p} {alpha beta : ℝ} (ha : 0 < alpha) {g : Fin p → ℝ} : IsLoglogisticAftBest D alpha beta g ↔ IsLoglogisBest D beta (log alpha, -g) := by
  constructor
  · rintro ⟨-, hb, h⟩
    refine ⟨hb, fun b k hb' => ?_⟩
    have := h (exp k.1) b (-k.2) (exp_pos _) hb'
    rwa [loglogisticAFT_lik_eq D (exp_pos _), loglogisticAFT_lik_eq D ha, log_exp, neg_neg] at this
  · rintro ⟨hb, h⟩
    refine ⟨ha, hb, fun a b g' ha' hb' => ?_⟩
    rw [loglogisticAFT_lik_eq D ha', loglogisticAFT_lik_eq D ha]; exact h b _ hb'

end Surpyval.LogisticSolvedOdds

#print axioms Surpyval.LogisticSolvedOdds.oddsSurv_odds
#print axioms Surpyval.LogisticSolvedOdds.oddsHaz_dens
#print axioms Surpyval.LogisticSolvedOdds.logisticPO_lik_eq
#print axioms Surpyval.LogisticSolvedOdds.logisticPO_best_iff
#print axioms Surpyval.LogisticSolvedOdds.loglogisticPO_lik_eq
#print axioms Surpyval.LogisticSolvedOdds.loglogisticPO_best_iff
#print axioms Surpyval.LogisticSolvedOdds.logisticPO_one_best
#print axioms Surpyval.LogisticSolvedOdds.logisticPO_exists_iff
#print axioms Surpyval.LogisticSolvedOdds.logisticPO_exists_iff_looked
#print axioms Surpyval.LogisticSolvedOdds.logisticPO_newton
#print axioms Surpyval.LogisticSolvedOdds.logisticPO_verified
#print axioms Surpyval.LogisticSolvedOdds.loglogisticPO_one_best
#print axioms Surpyval.LogisticSolvedOdds.loglogisticPO_exists_iff
#print axioms Surpyval.LogisticSolvedOdds.loglogisticPO_exists_iff_looked
#print axioms Surpyval.LogisticSolvedOdds.loglogisticPO_newton
#print axioms Surpyval.LogisticSolvedOdds.loglogisticPO_verified
#print axioms Surpyval.LogisticSolvedOdds.loglogisticAFT_lik_eq
#print axioms Surpyval.LogisticSolvedOdds.loglogisticAFT_best_iff
