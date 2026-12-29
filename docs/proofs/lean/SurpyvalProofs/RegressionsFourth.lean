import SurpyvalProofs.RegressionsNumbers

/-!
# The fourth derivatives of the curves: what all share, and the logistic law

Lemma 6 of `docs/proofs/regressions.rst` says bounds of `ψ''''` and `λ''''` (`λ = log ψ'`), the package's table `_FOURTH`, on which the most of `ψ''` and `λ''` in a cell of its table rests (`table_cell`). `FourthBelow` is what is said of one function; `psi_chain` gives the slopes of `ψ'` from those of `λ'`. Here the logistic law under the hazards (`fourth_haz_logistic`): with `x = e^v` and the two bounds of `log (1 + x)` by quotients the claim is that a polynomial with coefficients above 0 is above 0. The other laws are in `RegressionsFourthMin.lean`, `RegressionsFourthMax.lean` and `RegressionsFourthNormal.lean`.
-/

open Real Set Filter Topology

namespace Surpyval.RegressionsFourth

open Surpyval.RegressionsLaw Surpyval.RegressionsBent Surpyval.RegressionsCurves Surpyval.RegressionsConjugate Surpyval.RegressionsNumbers

/-! ## Four slopes -/

/-- Each function is the slope of the one before. -/
structure Chain (f1 f2 f3 f4 : ℝ → ℝ) : Prop where
  one : ∀ v, HasDerivAt f1 (f2 v) v
  two : ∀ v, HasDerivAt f2 (f3 v) v
  three : ∀ v, HasDerivAt f3 (f4 v) v

/-- The function with the slope `f1` has four slopes, and the fourth is at most `N` in size. -/
def FourthBelow (f1 N : ℝ → ℝ) : Prop := ∃ f2 f3 f4, Chain f1 f2 f3 f4 ∧ ∀ v, |f4 v| ≤ N v

/-- The same in Mathlib's words. -/
lemma FourthBelow.iterated {f f1 N : ℝ → ℝ} (h : FourthBelow f1 N) (hf : ∀ v, HasDerivAt f (f1 v) v) (v : ℝ) : |iteratedDeriv 4 f v| ≤ N v := by
  obtain ⟨f2, f3, f4, c, b⟩ := h
  have e1 : deriv f = f1 := funext fun v => (hf v).deriv
  have e2 : deriv f1 = f2 := funext fun v => (c.one v).deriv
  have e3 : deriv f2 = f3 := funext fun v => (c.two v).deriv
  have e4 : deriv f3 = f4 := funext fun v => (c.three v).deriv
  have : iteratedDeriv 4 f = f4 := by simp only [iteratedDeriv_succ, iteratedDeriv_zero, e1, e2, e3, e4]
  rw [this]; exact b v

/-- The slopes of `ψ'` from those of `λ' = (log ψ')'`. -/
lemma psi_chain {s l l2 l3 l4 : ℝ → ℝ} (hs : ∀ v, HasDerivAt s (s v * l v) v) (h : Chain l l2 l3 l4) :
    Chain s (fun v => s v * l v) (fun v => s v * (l v ^ 2 + l2 v)) (fun v => s v * (l v ^ 3 + 3 * l v * l2 v + l3 v)) where
  one := hs
  two v := ((hs v).mul (h.one v)).congr_deriv (by ring)
  three v := ((hs v).mul (((h.one v).pow 2).add (h.two v))).congr_deriv (by simp only [Pi.add_apply, Pi.pow_apply]; push_cast; ring)

/-- `ψ''' = ψ' λ'`. -/
lemma slope_of_log {s l : ℝ → ℝ} (h0 : ∀ v, 0 < s v) (hl : ∀ v, HasDerivAt (fun v => log (s v)) (l v) v) (v : ℝ) : HasDerivAt s (s v * l v) v := by
  have := (hl v).exp
  rw [exp_log (h0 v)] at this
  exact this.congr_of_eventuallyEq (Eventually.of_forall fun v => (exp_log (h0 v)).symm)

/-- Read from the other side. -/
lemma FourthBelow.mirror {g N : ℝ → ℝ} (h : FourthBelow g N) : FourthBelow (fun v => g (-v)) (fun v => N (-v)) := by
  obtain ⟨g2, g3, g4, c, b⟩ := h
  have d : ∀ {f f' : ℝ → ℝ}, (∀ v, HasDerivAt f (f' v) v) → ∀ v, HasDerivAt (fun v => f (-v)) (-f' (-v)) v := fun h v =>
    ((h (-v)).comp v (hasDerivAt_neg v)).congr_deriv (by ring)
  exact ⟨fun v => -g2 (-v), fun v => g3 (-v), fun v => -g4 (-v), ⟨d c.one, fun v => ((d c.two v).neg).congr_deriv (by ring), d c.three⟩, fun v => by rw [abs_neg]; exact b _⟩

lemma FourthBelow.neg {g N : ℝ → ℝ} (h : FourthBelow g N) : FourthBelow (fun v => -g v) N := by
  obtain ⟨g2, g3, g4, c, b⟩ := h
  exact ⟨fun v => -g2 v, fun v => -g3 v, fun v => -g4 v, ⟨fun v => (c.one v).neg, fun v => (c.two v).neg, fun v => (c.three v).neg⟩, fun v => by rw [abs_neg]; exact b v⟩

/-! ## The logistic law under the hazards -/

/-- The slope of `λ'`, in `q = F` and `s = ψ'`. -/
def lg2 (q s : ℝ) : ℝ := -(q * (1 - q)) - s * (1 - q - s)
/-- The next. -/
def lg3 (q s : ℝ) : ℝ := -(q * (1 - q) * (1 - 2 * q)) - s * ((1 - q - s) ^ 2 + lg2 q s)
/-- `ψ''''`. -/
def lgPsi (q s : ℝ) : ℝ := s * ((1 - q - s) ^ 3 + 3 * (1 - q - s) * lg2 q s + lg3 q s)
/-- `λ''''`. -/
def lgLam (q s : ℝ) : ℝ := -(q * (1 - q) * (1 - 2 * q) ^ 2 - 2 * (q * (1 - q)) ^ 2) - lgPsi q s

/-- The polynomials: `s` is `a` parts of the lower bound of `ψ'` and `b` of the upper. -/
lemma logistic_numbers {x a b : ℝ} (hx : 0 < x) (ha : 0 ≤ a) (hb : 0 ≤ b) (hab : a + b = 1) :
    |lgPsi (x / (1 + x)) (((6 + 4 * x) * (6 + 3 * x) * a + (6 + 6 * x + x ^ 2) * (6 + x) * b) / ((1 + x) * (6 + x) * (6 + 3 * x)))| ≤ 0.25 ∧
    |lgLam (x / (1 + x)) (((6 + 4 * x) * (6 + 3 * x) * a + (6 + 6 * x + x ^ 2) * (6 + x) * b) / ((1 + x) * (6 + x) * (6 + 3 * x)))| ≤ 0.25 := by
  obtain rfl : a = 1 - b := by linarith
  set s := ((6 + 4 * x) * (6 + 3 * x) * (1 - b) + (6 + 6 * x + x ^ 2) * (6 + x) * b) / ((1 + x) * (6 + x) * (6 + 3 * x)) with hs
  have D : 0 < 4 * ((1 + x) * (6 + x) * (6 + 3 * x)) ^ 4 := by positivity
  have key : ∀ {y N : ℝ}, 0 ≤ N → (0.25 - y) * (4 * ((1 + x) * (6 + x) * (6 + 3 * x)) ^ 4) = N → y ≤ 0.25 := fun h0 h => by
    have := nonneg_of_mul_nonneg_left (h.symm ▸ h0) D; linarith
  have psi_up : lgPsi (x / (1 + x)) s ≤ 0.25 := by
    refine key (N := 81*x^12*(1 - b)^4 + 324*x^12*(1 - b)^3*b + 486*x^12*(1 - b)^2*b^2 + 324*x^12*(1 - b)*b^3 + 105*x^12*b^4 + 2916*x^11*(1 - b)^4 + 11556*x^11*(1 - b)^3*b + 17028*x^11*(1 - b)^2*b^2 + 12060*x^11*(1 - b)*b^3 + 3672*x^11*b^4
       + 44550*x^10*(1 - b)^4 + 172584*x^10*(1 - b)^3*b + 263952*x^10*(1 - b)^2*b^2 + 191232*x^10*(1 - b)*b^3 + 55314*x^10*b^4 + 363852*x^9*(1 - b)^4 + 1483380*x^9*(1 - b)^3*b + 2343924*x^9*(1 - b)^2*b^2
       + 1694844*x^9*(1 - b)*b^3 + 470448*x^9*b^4 + 1946673*x^8*(1 - b)^4 + 8183700*x^8*(1 - b)^3*b + 13021110*x^8*(1 - b)^2*b^2 + 9277812*x^8*(1 - b)*b^3 + 2493729*x^8*b^4 + 7133832*x^7*(1 - b)^4
       + 29904336*x^7*(1 - b)^3*b + 47030976*x^7*(1 - b)^2*b^2 + 32884272*x^7*(1 - b)*b^3 + 8623800*x^7*b^4 + 17769456*x^6*(1 - b)^4 + 73300032*x^6*(1 - b)^3*b + 113319648*x^6*(1 - b)^2*b^2 + 77817024*x^6*(1 - b)*b^3
       + 20027952*x^6*b^4 + 30614112*x^5*(1 - b)^4 + 124400448*x^5*(1 - b)^3*b + 189516672*x^5*(1 - b)^2*b^2 + 128288448*x^5*(1 - b)*b^3 + 32558112*x^5*b^4 + 39406176*x^4*(1 - b)^4 + 158557824*x^4*(1 - b)^3*b
       + 239236416*x^4*(1 - b)^2*b^2 + 160424064*x^4*(1 - b)*b^3 + 40339296*x^4*b^4 + 41461632*x^3*(1 - b)^4 + 166033152*x^3*(1 - b)^3*b + 249329664*x^3*(1 - b)^2*b^2 + 166406400*x^3*(1 - b)*b^3 + 41648256*x^3*b^4
       + 33032448*x^2*(1 - b)^4 + 132129792*x^2*(1 - b)^3*b + 198194688*x^2*(1 - b)^2*b^2 + 132129792*x^2*(1 - b)*b^3 + 33032448*x^2*b^4 + 14556672*x*(1 - b)^4 + 58226688*x*(1 - b)^3*b + 87340032*x*(1 - b)^2*b^2
       + 58226688*x*(1 - b)*b^3 + 14556672*x*b^4 + 1679616*(1 - b)^4 + 6718464*(1 - b)^3*b + 10077696*(1 - b)^2*b^2 + 6718464*(1 - b)*b^3 + 1679616*b^4) (by positivity) ?_
    rw [hs]; unfold lgPsi lg3 lg2; field_simp; ring
  have psi_low : -lgPsi (x / (1 + x)) s ≤ 0.25 := by
    refine key (N := 81*x^12*(1 - b)^4 + 324*x^12*(1 - b)^3*b + 486*x^12*(1 - b)^2*b^2 + 324*x^12*(1 - b)*b^3 + 57*x^12*b^4 + 2916*x^11*(1 - b)^4 + 11772*x^11*(1 - b)^3*b + 17964*x^11*(1 - b)^2*b^2 + 11268*x^11*(1 - b)*b^3 + 2160*x^11*b^4
       + 47142*x^10*(1 - b)^4 + 194184*x^10*(1 - b)^3*b + 286200*x^10*(1 - b)^2*b^2 + 175536*x^10*(1 - b)*b^3 + 36378*x^10*b^4 + 466236*x^9*(1 - b)^4 + 1836972*x^9*(1 - b)^3*b + 2636604*x^9*(1 - b)^2*b^2
       + 1625508*x^9*(1 - b)*b^3 + 359640*x^9*b^4 + 2864241*x^8*(1 - b)^4 + 11059956*x^8*(1 - b)^3*b + 15844374*x^8*(1 - b)^2*b^2 + 9965844*x^8*(1 - b)*b^3 + 2317185*x^8*b^4 + 11668536*x^7*(1 - b)^4
       + 45305136*x^7*(1 - b)^3*b + 65783232*x^7*(1 - b)^2*b^2 + 42325200*x^7*(1 - b)*b^3 + 10178568*x^7*b^4 + 33114096*x^6*(1 - b)^4 + 130234176*x^6*(1 - b)^3*b + 191981664*x^6*(1 - b)^2*b^2 + 125717184*x^6*(1 - b)*b^3
       + 30855600*x^6*b^4 + 65683872*x^5*(1 - b)^4 + 260791488*x^5*(1 - b)^3*b + 388271232*x^5*(1 - b)^2*b^2 + 256903488*x^5*(1 - b)*b^3 + 63739872*x^5*b^4 + 87430752*x^4*(1 - b)^4 + 348789888*x^4*(1 - b)^3*b
       + 521785152*x^4*(1 - b)^2*b^2 + 346923648*x^4*(1 - b)*b^3 + 86497632*x^4*b^4 + 72254592*x^3*(1 - b)^4 + 288831744*x^3*(1 - b)^3*b + 432967680*x^3*(1 - b)^2*b^2 + 288458496*x^3*(1 - b)*b^3 + 72067968*x^3*b^4
       + 33032448*x^2*(1 - b)^4 + 132129792*x^2*(1 - b)^3*b + 198194688*x^2*(1 - b)^2*b^2 + 132129792*x^2*(1 - b)*b^3 + 33032448*x^2*b^4 + 7838208*x*(1 - b)^4 + 31352832*x*(1 - b)^3*b + 47029248*x*(1 - b)^2*b^2
       + 31352832*x*(1 - b)*b^3 + 7838208*x*b^4 + 1679616*(1 - b)^4 + 6718464*(1 - b)^3*b + 10077696*(1 - b)^2*b^2 + 6718464*(1 - b)*b^3 + 1679616*b^4) (by positivity) ?_
    rw [hs]; unfold lgPsi lg3 lg2; field_simp; ring
  have lam_up : lgLam (x / (1 + x)) s ≤ 0.25 := by
    refine key (N := 81*x^12*(1 - b)^4 + 324*x^12*(1 - b)^3*b + 486*x^12*(1 - b)^2*b^2 + 324*x^12*(1 - b)*b^3 + 57*x^12*b^4 + 3240*x^11*(1 - b)^4 + 13068*x^11*(1 - b)^3*b + 19908*x^11*(1 - b)^2*b^2 + 12564*x^11*(1 - b)*b^3 + 2484*x^11*b^4
       + 56214*x^10*(1 - b)^4 + 230472*x^10*(1 - b)^3*b + 340632*x^10*(1 - b)^2*b^2 + 211824*x^10*(1 - b)*b^3 + 45450*x^10*b^4 + 565056*x^9*(1 - b)^4 + 2232252*x^9*(1 - b)^3*b + 3229524*x^9*(1 - b)^2*b^2
       + 2020788*x^9*(1 - b)*b^3 + 458460*x^9*b^4 + 3351537*x^8*(1 - b)^4 + 13009140*x^8*(1 - b)^3*b + 18768150*x^8*(1 - b)^2*b^2 + 11915028*x^8*(1 - b)*b^3 + 2804481*x^8*b^4 + 12254328*x^7*(1 - b)^4
       + 47648304*x^7*(1 - b)^3*b + 69297984*x^7*(1 - b)^2*b^2 + 44668368*x^7*(1 - b)*b^3 + 10764360*x^7*b^4 + 28220400*x^6*(1 - b)^4 + 110659392*x^6*(1 - b)^3*b + 162619488*x^6*(1 - b)^2*b^2 + 106142400*x^6*(1 - b)*b^3
       + 25961904*x^6*b^4 + 40665888*x^5*(1 - b)^4 + 160719552*x^5*(1 - b)^3*b + 238163328*x^5*(1 - b)^2*b^2 + 156831552*x^5*(1 - b)*b^3 + 38721888*x^5*b^4 + 37166688*x^4*(1 - b)^4 + 147733632*x^4*(1 - b)^3*b
       + 220200768*x^4*(1 - b)^2*b^2 + 145867392*x^4*(1 - b)*b^3 + 36233568*x^4*b^4 + 27464832*x^3*(1 - b)^4 + 109672704*x^3*(1 - b)^3*b + 164229120*x^3*(1 - b)^2*b^2 + 109299456*x^3*(1 - b)*b^3 + 27278208*x^3*b^4
       + 24074496*x^2*(1 - b)^4 + 96297984*x^2*(1 - b)^3*b + 144446976*x^2*(1 - b)^2*b^2 + 96297984*x^2*(1 - b)*b^3 + 24074496*x^2*b^4 + 14556672*x*(1 - b)^4 + 58226688*x*(1 - b)^3*b + 87340032*x*(1 - b)^2*b^2
       + 58226688*x*(1 - b)*b^3 + 14556672*x*b^4 + 1679616*(1 - b)^4 + 6718464*(1 - b)^3*b + 10077696*(1 - b)^2*b^2 + 6718464*(1 - b)*b^3 + 1679616*b^4) (by positivity) ?_
    rw [hs]; unfold lgLam lgPsi lg3 lg2; field_simp; ring
  have lam_low : -lgLam (x / (1 + x)) s ≤ 0.25 := by
    refine key (N := 81*x^12*(1 - b)^4 + 324*x^12*(1 - b)^3*b + 486*x^12*(1 - b)^2*b^2 + 324*x^12*(1 - b)*b^3 + 105*x^12*b^4 + 2592*x^11*(1 - b)^4 + 10260*x^11*(1 - b)^3*b + 15084*x^11*(1 - b)^2*b^2 + 10764*x^11*(1 - b)*b^3 + 3348*x^11*b^4
       + 35478*x^10*(1 - b)^4 + 136296*x^10*(1 - b)^3*b + 209520*x^10*(1 - b)^2*b^2 + 154944*x^10*(1 - b)*b^3 + 46242*x^10*b^4 + 265032*x^9*(1 - b)^4 + 1088100*x^9*(1 - b)^3*b + 1751004*x^9*(1 - b)^2*b^2
       + 1299564*x^9*(1 - b)*b^3 + 371628*x^9*b^4 + 1459377*x^8*(1 - b)^4 + 6234516*x^8*(1 - b)^3*b + 10097334*x^8*(1 - b)^2*b^2 + 7328628*x^8*(1 - b)*b^3 + 2006433*x^8*b^4 + 6548040*x^7*(1 - b)^4
       + 27561168*x^7*(1 - b)^3*b + 43516224*x^7*(1 - b)^2*b^2 + 30541104*x^7*(1 - b)*b^3 + 8038008*x^7*b^4 + 22663152*x^6*(1 - b)^4 + 92874816*x^6*(1 - b)^3*b + 142681824*x^6*(1 - b)^2*b^2 + 97391808*x^6*(1 - b)*b^3
       + 24921648*x^6*b^4 + 55632096*x^5*(1 - b)^4 + 224472384*x^5*(1 - b)^3*b + 339624576*x^5*(1 - b)^2*b^2 + 228360384*x^5*(1 - b)*b^3 + 57576096*x^5*b^4 + 89670240*x^4*(1 - b)^4 + 359614080*x^4*(1 - b)^3*b
       + 540820800*x^4*(1 - b)^2*b^2 + 361480320*x^4*(1 - b)*b^3 + 90603360*x^4*b^4 + 86251392*x^3*(1 - b)^4 + 345192192*x^3*(1 - b)^3*b + 518068224*x^3*(1 - b)^2*b^2 + 345565440*x^3*(1 - b)*b^3 + 86438016*x^3*b^4
       + 41990400*x^2*(1 - b)^4 + 167961600*x^2*(1 - b)^3*b + 251942400*x^2*(1 - b)^2*b^2 + 167961600*x^2*(1 - b)*b^3 + 41990400*x^2*b^4 + 7838208*x*(1 - b)^4 + 31352832*x*(1 - b)^3*b + 47029248*x*(1 - b)^2*b^2
       + 31352832*x*(1 - b)*b^3 + 7838208*x*b^4 + 1679616*(1 - b)^4 + 6718464*(1 - b)^3*b + 10077696*(1 - b)^2*b^2 + 6718464*(1 - b)*b^3 + 1679616*b^4) (by positivity) ?_
    rw [hs]; unfold lgLam lgPsi lg3 lg2; field_simp; ring
  exact ⟨abs_le.2 ⟨by linarith, psi_up⟩, abs_le.2 ⟨by linarith, lam_up⟩⟩

/-- A number between two others is parts of them. -/
lemma parts_of {l u s : ℝ} (h1 : l ≤ s) (h2 : s ≤ u) : ∃ a b : ℝ, 0 ≤ a ∧ 0 ≤ b ∧ a + b = 1 ∧ s = a * l + b * u := by
  obtain ⟨a, b, ha, hb, hab, h⟩ : s ∈ segment ℝ l u := by rw [segment_eq_Icc (h1.trans h2)]; exact ⟨h1, h2⟩
  exact ⟨a, b, ha, hb, hab, by simpa using h.symm⟩

/-- **Lemma 6** of regressions.rst, the fourth derivatives for the logistic law under the hazards: `ψ''''` and `λ''''` are at most 0.25 in size at every `v`. -/
theorem fourth_haz_logistic : FourthBelow (hazCurve logisticLaw).ψ' (fun _ => 0.25) ∧ FourthBelow (lamHaz logisticLaw) (fun _ => 0.25) := by
  set q := logisticLaw.F with hq
  set s := (hazCurve logisticLaw).ψ' with hs
  have L : lamHaz logisticLaw = fun v => 1 - q v - s v := funext fun v => by rw [(logistic_forms v).2.2, hs, (logistic_forms v).2.1]
  have dq : ∀ v, HasDerivAt q (q v * (1 - q v)) v := fun v => (logisticLaw.slope_F v).congr_deriv (by rw [← Law.f, logistic_f])
  have ds : ∀ v, HasDerivAt s (s v * (1 - q v - s v)) v := fun v => by
    have := slope_of_log (hazCurve logisticLaw).pos (lamHaz_slope logisticLaw) v
    rwa [L] at this
  have c : Chain (lamHaz logisticLaw) (fun v => lg2 (q v) (s v)) (fun v => lg3 (q v) (s v)) (fun v => lgLam (q v) (s v)) := by
    have one : ∀ v, HasDerivAt (fun v => 1 - q v - s v) (lg2 (q v) (s v)) v := fun v => (((dq v).const_sub 1).sub (ds v)).congr_deriv (by unfold lg2; ring)
    have a : ∀ v, HasDerivAt (fun v => q v * (1 - q v)) (q v * (1 - q v) * (1 - 2 * q v)) v := fun v => ((dq v).mul ((dq v).const_sub 1)).congr_deriv (by ring)
    have two : ∀ v, HasDerivAt (fun v => lg2 (q v) (s v)) (lg3 (q v) (s v)) v := fun v =>
      ((a v).neg.sub ((ds v).mul (one v))).congr_deriv (by unfold lg3; ring)
    refine ⟨by rw [L]; exact one, two, fun v => ?_⟩
    refine (((a v).mul (((dq v).const_mul 2).const_sub 1)).neg.sub ((ds v).mul (((one v).pow 2).add (two v)))).congr_deriv ?_
    simp only [Pi.add_apply, Pi.pow_apply]; unfold lgLam lgPsi; push_cast; ring
  have bound : ∀ v, |lgPsi (q v) (s v)| ≤ 0.25 ∧ |lgLam (q v) (s v)| ≤ 0.25 := fun v => by
    have x0 := exp_pos v
    obtain ⟨l1, l2⟩ := log_bounds x0.le
    have Hv : 0 < log (1 + exp v) := log_pos (by linarith)
    have e : s v = exp v / ((1 + exp v) * log (1 + exp v)) := by rw [hs, (logistic_forms v).2.1, (logistic_forms v).1, logistic_F_exp, div_div]
    have low : (6 + 4 * exp v) / ((1 + exp v) * (6 + exp v)) ≤ s v := by
      rw [e, div_le_div_iff₀ (by positivity) (by positivity)]
      rw [le_div_iff₀ (by positivity)] at l2
      nlinarith [mul_le_mul_of_nonneg_left l2 (show 0 ≤ 1 + exp v by positivity)]
    have up : s v ≤ (6 + 6 * exp v + exp v ^ 2) / ((1 + exp v) * (6 + 3 * exp v)) := by
      rw [e, div_le_div_iff₀ (by positivity) (by positivity)]
      rw [div_le_iff₀ (by positivity)] at l1
      nlinarith [mul_le_mul_of_nonneg_left l1 (show 0 ≤ 1 + exp v by positivity)]
    obtain ⟨a, b, ha, hb, hab, h⟩ := parts_of low up
    have := logistic_numbers x0 ha hb hab
    have e2 : s v = ((6 + 4 * exp v) * (6 + 3 * exp v) * a + (6 + 6 * exp v + exp v ^ 2) * (6 + exp v) * b) / ((1 + exp v) * (6 + exp v) * (6 + 3 * exp v)) := by rw [h]; field_simp
    rw [hq, logistic_F_exp, e2]; exact this
  exact ⟨⟨_, _, _, psi_chain (by rw [L] at c; intro v; exact ds v) (L ▸ c), fun v => (bound v).1⟩, _, _, _, c, fun v => (bound v).2⟩

end Surpyval.RegressionsFourth

#print axioms Surpyval.RegressionsFourth.fourth_haz_logistic
