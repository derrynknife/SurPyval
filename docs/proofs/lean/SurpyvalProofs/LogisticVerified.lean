import SurpyvalProofs.LogisticLook
import SurpyvalProofs.LogisticAges

/-!
# The solved Logistic and LogLogistic: what lets a fit say "verified"

Theorem 4 of `docs/proofs/logistic_solved.rst`, of the likelihood of the rows. `logistic_verified` is for the Logistic and `loglogistic_verified` for the LogLogistic.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.LS

variable {ι : Type*} [Fintype ι] {p : ℕ} {D : ι → SeenRow p} {θ : Fin (p + 2) → ℝ}

/-- The ages that a row speaks of. -/
def SeenRow.ages (row : SeenRow p) : List ℝ :=
  match row.seen with
  | .failedAt x => [x]
  | .running x => [x]
  | .failedBy x => [x]
  | .failedBetween x y => [x, y]

/-- `g` of the page: the slope of minus the log-likelihood. -/
noncomputable def lineGrad (D : ι → SeenRow p) (θ : Fin (p + 2) → ℝ) : Fin (p + 2) → ℝ := (looksOf D).grad θ

/-- `H` of the page: the matrix of its second slopes. -/
noncomputable def lineHess (D : ι → SeenRow p) (θ : Fin (p + 2) → ℝ) : Matrix (Fin (p + 2)) (Fin (p + 2)) ℝ := (looksOf D).hess θ

/-- They are those slopes, along every line. -/
theorem lineLogLik_slopes (hD : ∀ i, (D i).Legal) (hb : 0 < θ 0) (h : Fin (p + 2) → ℝ) :
    HasDerivAt (fun t : ℝ => lineLogLik D (θ + t • h)) (-(lineGrad D θ ⬝ᵥ h)) 0 ∧ HasDerivAt (fun t : ℝ => lineGrad D (θ + t • h) ⬝ᵥ h) (h ⬝ᵥ (lineHess D θ *ᵥ h)) 0 := by
  have hl := looksOf_legal hD
  have mem : θ + (0 : ℝ) • h ∈ (looksOf D).Dom := by rw [zero_smul, add_zero]; exact right_sub_dom hb
  constructor
  · have a := ((looksOf D).hasDeriv_G hl mem).const_sub (∑ i, (D i).n * rowConst (D i))
    have near : ∀ᶠ t : ℝ in 𝓝 0, 0 < (θ + t • h) 0 := by
      have c : Continuous fun t : ℝ => (θ + t • h) 0 := by simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]; fun_prop
      exact c.continuousAt.eventually (lt_mem_nhds (by simpa using hb))
    have b := a.congr_of_eventuallyEq (f₁ := fun t : ℝ => lineLogLik D (θ + t • h)) (near.mono fun t ht => lineLogLik_eq hD ht)
    rwa [zero_smul, add_zero, ← Looks.grad_dot] at b
  · have a := (looksOf D).hasDeriv_slope hl mem
    simp only [← Looks.grad_dot] at a
    rwa [zero_smul, add_zero, ← Looks.hess_quad] at a

/-- `√(r'H⁻¹r)`: `κ(r)` for the row's `r`, `λ` for `r = g`, and `b σ_b` for the unit vector of `b`. -/
noncomputable def lineReach (D : ι → SeenRow p) (θ r : Fin (p + 2) → ℝ) : ℝ := √(r ⬝ᵥ ((lineHess D θ)⁻¹ *ᵥ r))

/-- `λ`. -/
noncomputable def lineDec (D : ι → SeenRow p) (θ : Fin (p + 2) → ℝ) : ℝ := lineReach D θ (lineGrad D θ)

/-- What the look works out: `M` is at least `κ(r)` for each row, both of them for a unit that failed between two ages, and at least `(2 + D₀) σ_b`, with `D₀` at least every `D = b (y₂ - y₁)`. The largest of these is such a number. -/
structure Covers (D : ι → SeenRow p) (θ : Fin (p + 2) → ℝ) (M : ℝ) : Prop where
  pos : 0 < M
  rows : ∀ i, ∀ x ∈ (D i).ages, lineReach D θ (oddsVec x (D i).z) ≤ M
  gaps : ∃ D0, 0 ≤ D0 ∧ (∀ i x y, (D i).seen = .failedBetween x y → θ 0 * (y - x) ≤ D0) ∧ (2 + D0) * (√((lineHess D θ)⁻¹ 0 0) / θ 0) ≤ M

lemma reach_neg (r : Fin (p + 2) → ℝ) : (looksOf D).reach θ (-r) = (looksOf D).reach θ r := by simp [Looks.reach, mulVec_neg]

lemma reaches_of_covers {M : ℝ} (hM : Covers D θ M) : (looksOf D).Reaches θ M := by
  have z0 : (looksOf D).reach θ 0 ≤ M := by simp [Looks.reach, hM.pos.le]
  refine ⟨hM.pos, fun j => ?_, ?_⟩
  · obtain ⟨i, c⟩ := j
    have h : ∀ x ∈ (D i).ages, (looksOf D).reach θ (oddsVec x (D i).z) ≤ M := hM.rows i
    have h' : ∀ x ∈ (D i).ages, (looksOf D).reach θ (-oddsVec x (D i).z) ≤ M := fun x hx => (reach_neg _).trans_le (h x hx)
    show (looksOf D).reach θ (rowLook (D i) c) ≤ M
    generalize (looksOf D).reach θ = q at h h' z0 ⊢
    unfold SeenRow.ages at h h'
    unfold rowLook
    cases hs : (D i).seen <;> rw [hs] at h h' <;> cases c
    exacts [h _ (by simp), h' _ (by simp), h' _ (by simp), z0, h _ (by simp), z0, h _ (by simp), h' _ (by simp)]
  · obtain ⟨D0, h0, h1, h2⟩ := hM.gaps
    refine ⟨D0, h0, fun k => ?_, ?_⟩
    · rw [v_dot]
      have := h1 k
      simp only [looksOf, rowEnd]
      cases hs : (D k).seen <;> simp only [End.size]
      exacts [h0, h0, h0, by rw [mul_comm]; exact this _ _ hs]
    · rw [v_dot]
      have : (looksOf D).reach θ (looksOf D).v = √((lineHess D θ)⁻¹ 0 0) := by
        rw [Looks.reach]; congr 1
        simp only [looksOf, single_dotProduct, one_mul, mulVec_single_one, col_apply]
        rfl
      rwa [this]

/-- **Theorem 4.** One look at `θ`, `b > 0`. If the matrix of second slopes is positive definite there and `u = λ M ≤ 1/2`, then there is a best Logistic, one only; the log-likelihood at `θ` is below its by at most
`(u + (1 - u) log(1 - u)) / u² · λ²`; and in the lengths `√(h'Hh)` it is at most `-log(1 - u) / M` away. -/
theorem logistic_verified (hD : ∀ i, (D i).Legal) (hb : 0 < θ 0) (hH : (lineHess D θ).PosDef) {M : ℝ} (hM : Covers D θ M) (hu : lineDec D θ * M ≤ 1 / 2) :
    ∃ s k, IsLogisBest D s k ∧ (∀ s' k', IsLogisBest D s' k' → s' = s ∧ k' = k) ∧
      0 ≤ logisLik D s k - lineLogLik D θ ∧ logisLik D s k - lineLogLik D θ ≤ offBy (lineDec D θ * M) / (lineDec D θ * M) ^ 2 * lineDec D θ ^ 2 ∧
        √((toLine s k - θ) ⬝ᵥ (lineHess D θ *ᵥ (toLine s k - θ))) ≤ -log (1 - lineDec D θ * M) / M := by
  have hl := looksOf_legal hD
  have hv : 0 < (looksOf D).v ⬝ᵥ θ := by rw [v_dot]; exact hb
  obtain ⟨t, low, uniq, hbt, hdist⟩ := (looksOf D).look hl hH hv (reaches_of_covers hM) hu
  have off := (looksOf D).off_at_most hl hH hv (reaches_of_covers hM) (lt_of_le_of_lt hu (by norm_num)) hbt
  rw [v_dot] at hbt
  have es := toLine_surj hbt
  have pos : 0 < 1 / t 0 := by positivity
  have best : IsLogisBest D (1 / t 0) (-t 1 / t 0, fun i => -t i.succ.succ / t 0) :=
    (best_iff_lowest hD pos _).2 fun θ' hθ' => by rw [es]; exact low.2 θ' (right_sub_dom hθ')
  have el := lineLogLik_toLine D pos (-t 1 / t 0, fun i : Fin p => -t i.succ.succ / t 0)
  rw [es] at el
  refine ⟨_, _, best, fun s' k' h' => ?_, ?_, ?_, ?_⟩
  · have hd := (looksOf D).determined_of_posDef hH
    have a := (best_iff_lowest hD h'.1 k').1 h'
    have b := (best_iff_lowest hD pos _).1 best
    refine toLine_inj h'.1 pos (((looksOf D).strictConvexOn_G hl hd).subset right_sub_dom right_convex |>.eq_of_isMinOn (fun x hx => a x hx) (fun x hx => b x hx) (toLine_pos h'.1 k') (toLine_pos (p := p) pos (-t 1 / t 0, fun i => -t i.succ.succ / t 0)))
  · rw [← el, lineLogLik_eq hD hbt, lineLogLik_eq hD hb]; linarith [low.2 θ (right_sub_dom hb)]
  · rw [← el, lineLogLik_eq hD hbt, lineLogLik_eq hD hb]
    have e := offBy_eq (l := lineDec D θ) hM.pos
    rw [← e]
    have : lineDec D θ = (looksOf D).dec θ := rfl
    rw [this]; linarith
  · rw [es]
    have : (t - θ) ⬝ᵥ (lineHess D θ *ᵥ (t - θ)) = (looksOf D).bend θ (t - θ) := (looksOf D).hess_quad θ _
    rw [this]; exact hdist

/-- The bound in the log-likelihood is at most `1.23 λ² / 2`. -/
theorem verified_simple {l M : ℝ} (hl : 0 ≤ l) (hM : 0 < M) (hu : l * M ≤ 1 / 2) : offBy (l * M) / (l * M) ^ 2 * l ^ 2 ≤ 1.23 * l ^ 2 / 2 := by
  rw [← offBy_eq hM, div_le_iff₀ (by positivity)]
  have := offBy_le (mul_nonneg hl hM.le) hu
  calc _ ≤ _ := this
    _ = _ := by ring

/-- **Theorem 4** for the LogLogistic at the shape `beta` and `log alpha = k.1 + k.2'z`: the same look, at the logs of the ages. -/
theorem loglogistic_verified (hD : ∀ i, (D i).Legal) (hp : ∀ i, (D i).AgesPos) {beta : ℝ} (hbeta : 0 < beta) (k : ℝ × (Fin p → ℝ)) (hθ : θ = toLine (1 / beta) k)
    (hH : (lineHess (onLog D) θ).PosDef) {M : ℝ} (hM : Covers (onLog D) θ M) (hu : lineDec (onLog D) θ * M ≤ 1 / 2) :
    ∃ beta' k', IsLoglogisBest D beta' k' ∧ (∀ b k'', IsLoglogisBest D b k'' → b = beta' ∧ k'' = k') ∧
      0 ≤ loglogisLik D beta' k' - loglogisLik D beta k ∧
        loglogisLik D beta' k' - loglogisLik D beta k ≤ offBy (lineDec (onLog D) θ * M) / (lineDec (onLog D) θ * M) ^ 2 * lineDec (onLog D) θ ^ 2 ∧
          √((toLine (1 / beta') k' - θ) ⬝ᵥ (lineHess (onLog D) θ *ᵥ (toLine (1 / beta') k' - θ))) ≤ -log (1 - lineDec (onLog D) θ * M) / M := by
  have sp : 0 < 1 / beta := by positivity
  have hb : 0 < θ 0 := hθ ▸ toLine_pos sp k
  obtain ⟨s, k', h1, h2, h3, h4, h5⟩ := logistic_verified (onLog_legal hD hp) hb hH hM hu
  have hs := h1.1
  have e : lineLogLik (onLog D) θ = logisLik (onLog D) (1 / beta) k := by rw [hθ]; exact lineLogLik_toLine _ sp k
  have d : loglogisLik D (1 / s) k' - loglogisLik D beta k = logisLik (onLog D) s k' - lineLogLik (onLog D) θ := by
    rw [loglogisLik_eq hp (by positivity), loglogisLik_eq hp hbeta, one_div_one_div, e]; ring
  refine ⟨1 / s, k', (isLoglogisBest_iff hp (by positivity) k').2 (by rwa [one_div_one_div]), fun b k'' h => ?_, by rw [d]; exact h3, by rw [d]; exact h4, by rw [one_div_one_div]; exact h5⟩
  obtain ⟨a, c⟩ := h2 _ _ ((isLoglogisBest_iff hp h.1 k'').1 h)
  exact ⟨by rw [← a, one_div_one_div], c⟩

end Surpyval.LS

#print axioms Surpyval.LS.lineLogLik_slopes
#print axioms Surpyval.LS.logistic_verified
#print axioms Surpyval.LS.verified_simple
#print axioms Surpyval.LS.loglogistic_verified
