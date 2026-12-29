import SurpyvalProofs.GeneralClimb
import SurpyvalProofs.GammaBetaGompertzGammaCeiling
import SurpyvalProofs.GammaBetaGompertzTilts
import SurpyvalProofs.GammaBetaGompertzBeta
import SurpyvalProofs.GammaBetaGompertzBetaBest
import SurpyvalProofs.GammaBetaGompertzGompertzBest
import SurpyvalProofs.GammaBetaGompertzInvGaussHeld
import SurpyvalProofs.LateGompertz

/-!
# A climb converges: the Gamma, the Beta, the Gompertz and the InverseGaussian

Theorem 9 of `docs/proofs/gamma_beta_gompertz.rst`: in the cases of its Theorem 7, where there is a best answer, a climb converges to it, from any start for the first three, and from a start above the edge `V(h₀)` for the InverseGaussian. `g` is the slope of the log-likelihood, and a climb is the one of the page "Proofs That a Fit Has a Solution": each step goes along `P g`, with a
matrix `P` whose eigenvalues stay between two numbers above 0, halved until it gains enough.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaBetaGompertzClimbs

open GeneralClimb RegressionsClimb GammaDirectLaw GammaDirectDigamma

/-- The log-likelihood `f` has a slope everywhere on `U`, and every climb from a start above `c` in `U` goes to `b`. -/
def Climbs (f : ℝ × ℝ → ℝ) (U : Set (ℝ × ℝ)) (P : ℝ → Prop) (b : ℝ × ℝ) : Prop := ∃ g : (Fin 2 → ℝ) → Fin 2 → ℝ, (∀ x : Fin 2 → ℝ, (x 0, x 1) ∈ U → HasFDerivAt (fun x : Fin 2 → ℝ => f (x 0, x 1)) (dotMap (g x)) x) ∧
  ∀ {lo hi : ℝ}, 0 < lo → ∀ {x : ℕ → Fin 2 → ℝ}, IsClimb (fun x => f (x 0, x 1)) g {x | (x 0, x 1) ∈ U} lo hi x → (x 0 0, x 0 1) ∈ U → P (f (x 0 0, x 0 1)) → Tendsto x atTop (𝓝 (pair b))

/-- If a flat place is strictly the best, and there is a best, climbs go to it. -/
lemma climbs_of {f : ℝ × ℝ → ℝ} {U : Set (ℝ × ℝ)} (oU : IsOpen U) (sm : ContDiffOn ℝ 1 f U) {P : ℝ → Prop} (compact : ∀ c, P c → IsCompact {p | p ∈ U ∧ c ≤ f p}) {b : ℝ × ℝ} (hb : b ∈ U) (best : ∀ p ∈ U, f p ≤ f b)
    (flat : ∀ p ∈ U, HasFDerivAt f (0 : ℝ × ℝ →L[ℝ] ℝ) p → ∀ w ∈ U, w ≠ p → f w < f p) : Climbs f U P b := by
  obtain ⟨g, hg, go⟩ := climb_reaches oU sm
  refine ⟨g, hg, fun {lo hi} hlo {x} hc h0 hP => go hlo hc h0 (compact _ hP) fun p hp _ d => ?_⟩
  by_contra hne
  exact absurd (flat p hp d b hb (Ne.symm hne)) (not_lt.2 (best p hp))

/-! ## `log Γ` -/

lemma logGamma_smooth : ContDiffOn ℝ 1 (fun k => log (Gamma k)) (Ioi 0) := by
  rw [← zero_add 1, contDiffOn_succ_iff_deriv_of_isOpen isOpen_Ioi]
  refine ⟨fun k hk => (hasDerivAt_logGamma hk).differentiableAt.differentiableWithinAt, by simp, ?_⟩
  rw [contDiffOn_zero]
  exact ContinuousOn.congr (fun k hk => (hasDerivAt_psi hk).continuousAt.continuousWithinAt) fun k hk => (hasDerivAt_logGamma hk).deriv

section Beta

open GammaBetaGompertzBetaLaw GammaBetaGompertzBeta GammaBetaGompertzBetaBest

variable {rows : List Row}

lemma logB_smooth : ContDiffOn ℝ 1 logB Both := by
  have a := logGamma_smooth.comp (contDiff_fst (𝕜 := ℝ) (E := ℝ) (F := ℝ) (n := 1)).contDiffOn (s := Both) fun v hv => hv.1
  have b := logGamma_smooth.comp (contDiff_snd (𝕜 := ℝ) (E := ℝ) (F := ℝ) (n := 1)).contDiffOn (s := Both) fun v hv => hv.2
  have c := logGamma_smooth.comp (g := fun k => log (Gamma k)) (f := fun v : ℝ × ℝ => v.1 + v.2) (contDiff_fst.add contDiff_snd).contDiffOn (s := Both) fun v hv => add_pos hv.1 hv.2
  exact (a.add b).sub c

/-- **Theorem 9** of gamma_beta_gompertz.rst for the Beta: exact failures at two different ages or more, and no other row. There is a best Beta, and a climb goes to it from any start. -/
theorem beta_climb (h : ∀ row ∈ rows, InUnit row) (he : ∀ row ∈ rows, isExact row = true) (h2 : GammaBetaGompertzBeta.TwoAges rows) :
    ∃ b ∈ Both, (∀ v ∈ Both, betaLogLik rows v.1 v.2 ≤ betaLogLik rows b.1 b.2) ∧ Climbs (fun v => betaLogLik rows v.1 v.2) Both (fun _ => True) b := by
  have hno : ¬OneAgeIn rows := by
    rintro ⟨t, -, ht⟩
    obtain ⟨r₁, h1, r₂, h2, x, y, e1, e2, hne⟩ := h2
    have q : ∀ r ∈ rows, ∀ z, r.seen = .failedAt z → z = t := fun r hr z e => by
      have k := ht r hr
      have w := (h r hr).1.2.1.2
      obtain ⟨seen, l, u, n⟩ := r
      simp only at e w; subst e w
      exact le_antisymm k.1 (k.2 (WithTop.coe_lt_top z))
    exact hne ((q r₁ h1 x e1).trans (q r₂ h2 y e2).symm)
  have two : ∃ row ∈ rows, TwoEndedIn row := by obtain ⟨r₁, h1, -, -, x, -, e1, -⟩ := h2; exact ⟨r₁, h1, Or.inl ⟨x, e1⟩⟩
  obtain ⟨a, b, ha, hb, best⟩ := (beta_best_iff h two).2 hno
  refine ⟨(a, b), ⟨ha, hb⟩, fun v hv => best v.1 v.2 hv.1 hv.2, climbs_of both_open ?_ (fun c _ => ?_) ⟨ha, hb⟩ (fun v hv => best v.1 v.2 hv.1 hv.2) fun v hv d w hw hne => beta_one_flat h he h2 hv d hw hne⟩
  · refine ContDiffOn.congr ?_ fun v hv => beta_lik h hv
    have all : ∀ R : List Row, (∀ row ∈ R, isExact row = true) → ContDiffOn ℝ 1 (fun v => (R.map fun row => row.n * (rowMass row v - logB v)).sum) Both := fun R => by
      induction R with
      | nil => intro _; simpa using contDiffOn_const
      | cons row R ih =>
        intro hR
        simp only [List.map_cons, List.sum_cons]
        refine (contDiffOn_const.mul (ContDiffOn.sub ?_ logB_smooth)).add (ih fun q hq => hR q (by simp [hq]))
        have e := hR row (by simp)
        obtain ⟨seen, l, u, n⟩ := row
        cases seen with
        | failedAt x => change ContDiffOn ℝ 1 (fun v => ages v x) Both; unfold ages; fun_prop
        | running x => cases e
        | failedBy x => cases e
        | failedBetween c d => cases e
    exact all rows he
  · have k := ((beta_region h h2).2.1 c).1
    have e : rows.filter isExact = rows := List.filter_eq_self.2 he
    unfold exactLik at k; rwa [e] at k

end Beta

section InvGauss

open GammaBetaGompertzPassage GammaBetaGompertzPassageRange GammaBetaGompertzInvGauss GammaBetaGompertzInvGaussEdge GammaBetaGompertzInvGaussExists GammaBetaGompertzInvGaussBest GammaBetaGompertzInvGaussHeld DirectSpacingsFit

variable {rows : List Row}

/-- The parameters `μ, λ > 0`. -/
def Quarter : Set (ℝ × ℝ) := {p | 0 < p.1 ∧ 0 < p.2}

lemma quarter_open : IsOpen Quarter := IsOpen.inter (s := {v : ℝ × ℝ | (0 : ℝ) < v.1}) (t := {v : ℝ × ℝ | (0 : ℝ) < v.2}) (isOpen_lt continuous_const continuous_fst) (isOpen_lt continuous_const continuous_snd)

lemma S_smooth : ContDiff ℝ 1 normal.S := by
  rw [contDiff_one_iff_deriv]
  exact ⟨fun w => (hasDerivAt_S w).differentiableAt, by rw [funext fun w => (hasDerivAt_S w).deriv]; exact normal.cont_phi.neg⟩

lemma pasLik_smooth (h : ∀ row ∈ rows, row.Plain ∧ Followed row) : ContDiffOn ℝ 1 (fun p : ℝ × ℝ => pasLik rows p.1 p.2) {p | 0 < p.2} := by
  unfold pasLik
  induction rows with
  | nil => simpa using contDiffOn_const
  | cons row R ih =>
    simp only [List.map_cons, List.sum_cons]
    refine (contDiffOn_const.mul ?_).add (ih fun q hq => h q (by simp [hq]))
    obtain ⟨hp, hf⟩ := h row (by simp)
    obtain ⟨seen, l, u, n⟩ := row
    obtain ⟨⟨-, -, hl⟩, ⟨rfl, rfl⟩, hs⟩ := hp
    rcases hf with ⟨x, e⟩ | ⟨x, e⟩
    · simp only at e; subst e
      have hx : 0 < x := hl.1
      refine ContDiffOn.congr (f := fun p : ℝ × ℝ => log p.2 - (p.2 - p.1 * x) ^ 2 / (2 * x) - (log (x * √x) + log (√(2 * π)))) ?_ fun p hp => exact_form hp hx
      have l2 : ContDiffOn ℝ 1 (fun p : ℝ × ℝ => log p.2) {p | 0 < p.2} := contDiff_snd.contDiffOn.log fun p hp => (ne_of_gt hp)
      exact (l2.sub (by fun_prop)).sub contDiffOn_const
    · simp only at e; subst e
      have hx := hs x rfl
      have c : ContDiff ℝ 1 fun p : ℝ × ℝ => pas p.1 p.2 x := by
        unfold pas direct turned lo hi
        have := S_smooth
        fun_prop
      refine ContDiffOn.congr (f := fun p : ℝ × ℝ => log (1 - pas p.1 p.2 x)) ((contDiffOn_const.sub c.contDiffOn).log fun p hp => ?_) fun p hp => ?_
      · linarith [pas_below (v := p.1) (h := p.2) hp hx]
      · change log (cum ⊤ p.1 p.2 - cum (x : WithTop ℝ) p.1 p.2) = _
        rw [cum_top, cum_age hx]

lemma ig_flat (h : ∀ row ∈ rows, row.Plain ∧ Followed row) (hf : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x) : ∀ p ∈ Quarter, HasFDerivAt (fun p : ℝ × ℝ => igLogLik rows p.1 p.2) (0 : ℝ × ℝ →L[ℝ] ℝ) p → ∀ w ∈ Quarter, w ≠ p → igLogLik rows w.1 w.2 < igLogLik rows p.1 p.2 := by
  rintro ⟨m, l⟩ hp d ⟨m', l'⟩ hw hne
  exact invgauss_one_flat h hf hp.1 hp.2 d hw.1 hw.2 hne

lemma ig_there (hr : ∀ row ∈ rows, row.Plain) {p : ℝ × ℝ} (hp : p ∈ Quarter) : igLogLik rows p.1 p.2 = pasLik rows (√p.2 / p.1) (√p.2) := by
  have s := sqrt_pos.2 hp.2
  have := ig_lik hr (div_pos s hp.1) s
  rwa [div_div_cancel₀ s.ne', sq_sqrt hp.2.le] at this

lemma ig_smooth (h : ∀ row ∈ rows, row.Plain ∧ Followed row) : ContDiffOn ℝ 1 (fun p : ℝ × ℝ => igLogLik rows p.1 p.2) Quarter := by
  have th : ∀ p ∈ Quarter, igLogLik rows p.1 p.2 = pasLik rows (√p.2 / p.1) (√p.2) := fun p hp => ig_there (fun row hq => (h row hq).1) hp
  have ps := pasLik_smooth h
  generalize igLogLik rows = F at *
  generalize pasLik rows = G at *
  have s : ContDiffOn ℝ 1 (fun p : ℝ × ℝ => √p.2) Quarter := contDiff_snd.contDiffOn.sqrt fun p hp => ne_of_gt hp.2
  have m := (s.div contDiff_fst.contDiffOn fun p hp => ne_of_gt hp.1).prodMk s
  have k := ps.comp m fun p hp => sqrt_pos.2 hp.2
  exact k.congr th

lemma ig_compact (hr : ∀ row ∈ rows, row.Plain) (hno : ¬OneAgeExplains rows) {h0 : ℝ} (top : ∀ k, 0 < k → k ≠ h0 → edgeLik rows k < edgeLik rows h0) {c : ℝ} (hc : edgeLik rows h0 < c) : IsCompact {p | p ∈ Quarter ∧ c ≤ igLogLik rows p.1 p.2} := by
  have K := half_compact hr hno c
  have pos : ∀ q ∈ {q : ℝ × ℝ | q ∈ Half ∧ c ≤ pasLik rows q.1 q.2}, 0 < q.1 ∧ 0 < q.2 := fun q hq => by
    refine ⟨lt_of_le_of_ne hq.1.1 fun e => ?_, hq.1.2⟩
    have b : pasLik rows q.1 q.2 ≤ edgeLik rows h0 := by
      rw [← e]
      by_cases k : q.2 = h0
      · rw [k]; exact le_rfl
      · exact (top q.2 hq.1.2 k).le
    linarith [hq.2]
  have e : {p | p ∈ Quarter ∧ c ≤ igLogLik rows p.1 p.2} = (fun q : ℝ × ℝ => (q.2 / q.1, q.2 ^ 2)) '' {q | q ∈ Half ∧ c ≤ pasLik rows q.1 q.2} := by
    ext p; constructor
    · rintro ⟨hp, k⟩
      have s := sqrt_pos.2 hp.2
      refine ⟨(√p.2 / p.1, √p.2), ⟨⟨(div_pos s hp.1).le, s⟩, by rw [ig_there hr hp] at k; exact k⟩, ?_⟩
      simp only; rw [div_div_cancel₀ s.ne', sq_sqrt hp.2.le]
    · rintro ⟨q, hq, rfl⟩
      obtain ⟨a, b⟩ := pos q hq
      exact ⟨⟨div_pos b a, pow_pos b 2⟩, by simp only; rw [ig_lik hr a b]; exact hq.2⟩
  rw [e]
  exact K.image_of_continuousOn (ContinuousOn.prodMk (continuousOn_snd.div continuousOn_fst fun q hq => (pos q hq).1.ne') (by fun_prop))

/-- **Theorem 9** of gamma_beta_gompertz.rst for the InverseGaussian: an exact failure, and otherwise exact failures and running units, and no age that explains every row. With `h₀` the top of the edge `V`, a climb from any start above `V(h₀)` goes to the best answer; and there is one if there is such a start. -/
theorem invgauss_climb (h : ∀ row ∈ rows, row.Plain ∧ Followed row) (hf : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x) (hno : ¬OneAgeExplains rows) {h0 : ℝ} (h0p : 0 < h0) (top : ∀ k, 0 < k → k ≠ h0 → edgeLik rows k < edgeLik rows h0)
    (start : ∃ p ∈ Quarter, edgeLik rows h0 < igLogLik rows p.1 p.2) :
    ∃ b ∈ Quarter, (∀ p ∈ Quarter, igLogLik rows p.1 p.2 ≤ igLogLik rows b.1 b.2) ∧ Climbs (fun p => igLogLik rows p.1 p.2) Quarter (fun c => edgeLik rows h0 < c) b := by
  have hr : ∀ row ∈ rows, row.Plain := fun row hq => (h row hq).1
  obtain ⟨p, hp, lt⟩ := start
  obtain ⟨mu, lam, hm, hl, best⟩ := (invgauss_best_iff hr hno h0p top).2 ⟨p.1, p.2, hp.1, hp.2, lt.le⟩
  have sm := ig_smooth h
  have fl := ig_flat h hf
  have co := fun c (hc : edgeLik rows h0 < c) => ig_compact hr hno top hc
  have be : ∀ p ∈ Quarter, igLogLik rows p.1 p.2 ≤ igLogLik rows mu lam := fun p hp => best p.1 p.2 hp.1 hp.2
  generalize igLogLik rows = F at *
  exact ⟨(mu, lam), ⟨hm, hl⟩, be, climbs_of quarter_open sm co ⟨hm, hl⟩ be fl⟩

end InvGauss

section Gamma

open GammaDirectScale GammaDirectLik GammaBetaGompertzExists GammaBetaGompertzGammaCeiling

variable {rows : List Row}

/-- The chance to outlive an age has continuous slopes in the shape and the rate. -/
lemma surv_smooth {x : ℝ} (hx : 0 < x) : ContDiffOn ℝ 1 (fun p : ℝ × ℝ => gammaSurv p.1 p.2 x) Quarter := by
  have hr : ∀ row ∈ [(⟨.running x, 0, ⊤, 1⟩ : Row)], row.Watched := fun row hq => by
    rw [List.mem_singleton.1 hq]
    exact ⟨⟨⟨one_pos, le_rfl, hx.le, WithTop.coe_lt_top x⟩, ⟨rfl, rfl⟩, fun y e => by cases e; exact hx⟩, Or.inr ⟨x, rfl⟩⟩
  have form : ∀ p : ℝ × ℝ, scaledLik [⟨.running x, 0, ⊤, 1⟩] p = log (gammaSurv (exp p.1) (exp (p.1 - p.2)) x) := fun p => by
    rw [scaledLik_eq fun row hq => (hr row hq).1]
    simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, one_mul, add_zero]; rfl
  have sm : ContDiffOn ℝ 1 (scaledLik [⟨.running x, 0, ⊤, 1⟩]) univ := by
    refine smooth_of_partials (f₁ := fun p => likOne [⟨.running x, 0, ⊤, 1⟩] 1 0 p.1 p.2) (f₂ := fun p => likOne [⟨.running x, 0, ⊤, 1⟩] 0 1 p.1 p.2) isOpen_univ (fun p _ => ?_) (fun p _ => ?_) (continuous_likOne _ 1 0).continuousOn (continuous_likOne _ 0 1).continuousOn
    · simpa using (lik_slopes hr 0 p.2 1 0 p.1).1
    · simpa using (lik_slopes hr p.1 0 0 1 p.2).1
  have l1 : ContDiffOn ℝ 1 (fun p : ℝ × ℝ => log p.1) Quarter := contDiff_fst.contDiffOn.log fun p hp => ne_of_gt hp.1
  have l2 : ContDiffOn ℝ 1 (fun p : ℝ × ℝ => log p.2) Quarter := contDiff_snd.contDiffOn.log fun p hp => ne_of_gt hp.2
  have k := (sm.comp (l1.prodMk (l1.sub l2)) fun p _ => mem_univ _).exp
  refine k.congr fun p hp => ?_
  have h1 : 0 < p.1 := hp.1
  have h2 : 0 < p.2 := hp.2
  simp only [Function.comp]
  rw [form]
  simp only [Pi.sub_apply, sub_sub_cancel]
  rw [exp_log h1, exp_log h2, exp_log (gammaSurv_pos h1 h2 hx.le)]

lemma gamma_smooth (h : ∀ row ∈ rows, row.Plain) : ContDiffOn ℝ 1 (fun p : ℝ × ℝ => gammaLogLik rows p.1 p.2) Quarter := by
  have e : ∀ p ∈ Quarter, gammaLogLik rows p.1 p.2 = (rows.map fun row => row.n * log (lawSeen (gammaDens p.1 p.2) (gammaSurv p.1 p.2) row)).sum := fun p hp => GammaBetaGompertzSharper.lawLogLik_whole h (gammaSurv_zero hp.1 hp.2)
  refine ContDiffOn.congr ?_ e
  clear e
  induction rows with
  | nil => simpa using contDiffOn_const
  | cons row R ih =>
    simp only [List.map_cons, List.sum_cons]
    have hp := h row (by simp)
    refine (contDiffOn_const.mul ?_).add (ih fun q hq => h q (by simp [hq]))
    have pos : ∀ p ∈ Quarter, lawSeen (gammaDens p.1 p.2) (gammaSurv p.1 p.2) row ≠ 0 := fun p hq => (GammaBetaGompertzGamma.seen_pos' hp hq.1 hq.2).ne'
    have start : ContDiffOn ℝ 1 (fun p : ℝ × ℝ => gammaSurv p.1 p.2 0) Quarter := (contDiffOn_const (c := (1 : ℝ))).congr fun p hp => gammaSurv_zero hp.1 hp.2
    obtain ⟨seen, l, u, n⟩ := row
    obtain ⟨⟨-, -, hl⟩, ⟨rfl, rfl⟩, hs⟩ := hp
    cases seen with
    | failedAt x =>
      have hx : 0 < x := hl.1
      have l2 : ContDiffOn ℝ 1 (fun p : ℝ × ℝ => log p.2) Quarter := contDiff_snd.contDiffOn.log fun p hp => ne_of_gt hp.2
      have g : ContDiffOn ℝ 1 (fun p : ℝ × ℝ => log (Gamma p.1)) Quarter := logGamma_smooth.comp contDiff_fst.contDiffOn fun p hp => hp.1
      refine ContDiffOn.congr (f := fun p : ℝ × ℝ => p.1 * log p.2 + (p.1 - 1) * log x - p.2 * x - log (Gamma p.1)) ((((contDiff_fst.contDiffOn.mul l2).add (by fun_prop)).sub (by fun_prop)).sub g) fun p hp => ?_
      have h1 : 0 < p.1 := hp.1
      have h2 : 0 < p.2 := hp.2
      change log (gammaDens p.1 p.2 x) = _
      unfold gammaDens
      rw [log_div (by positivity) (Gamma_pos_of_pos h1).ne', log_mul (by positivity) (exp_pos _).ne', log_mul (by positivity) (by positivity), log_rpow h2, log_rpow hx, log_exp]; ring
    | running x => exact (surv_smooth (hs x rfl)).log pos
    | failedBy x => exact (start.sub (surv_smooth hl.1)).log pos
    | failedBetween a b =>
      rcases eq_or_lt_of_le hl.1 with e | e
      · have e : 0 = a := e
        subst e; exact (start.sub (surv_smooth (x := b) hl.2.1)).log pos
      · exact ((surv_smooth e).sub (surv_smooth (lt_trans e hl.2.1))).log pos

/-- **Theorem 9** of gamma_beta_gompertz.rst for the Gamma: exact failures that weigh at least as much as the other rows, rows of every kind without truncation, and no age that explains every row. There is a best Gamma, and a climb goes to it from any start. -/
theorem gamma_climb (h : ∀ row ∈ rows, row.Plain) (hf : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x) (hw : (rows.map fun row => row.n * GammaBetaGompertzSplit.range row).sum ≤ (rows.map fun row => row.n * (1 - GammaBetaGompertzSplit.range row)).sum) (hno : ¬OneAgeExplains rows) :
    ∃ b ∈ Quarter, (∀ p ∈ Quarter, gammaLogLik rows p.1 p.2 ≤ gammaLogLik rows b.1 b.2) ∧ Climbs (fun p => gammaLogLik rows p.1 p.2) Quarter (fun _ => True) b := by
  have two : ∃ row ∈ rows, row.TwoEnded := by obtain ⟨row, hr, x, e⟩ := hf; exact ⟨row, hr, Or.inl ⟨x, e⟩⟩
  obtain ⟨k, r, hk, hr, best⟩ := gamma_has_best h two hno
  have sm := gamma_smooth h
  have be : ∀ p ∈ Quarter, gammaLogLik rows p.1 p.2 ≤ gammaLogLik rows k r := fun p hp => best p.1 p.2 hp.1 hp.2
  have fl : ∀ p ∈ Quarter, HasFDerivAt (fun p : ℝ × ℝ => gammaLogLik rows p.1 p.2) (0 : ℝ × ℝ →L[ℝ] ℝ) p → ∀ w ∈ Quarter, w ≠ p → gammaLogLik rows w.1 w.2 < gammaLogLik rows p.1 p.2 := by
    rintro ⟨k', r'⟩ hp d ⟨k'', r''⟩ hq hne
    exact gamma_one_flat h hf hw hp.1 hp.2 d hq.1 hq.2 hne
  have co : ∀ c, True → IsCompact {p | p ∈ Quarter ∧ c ≤ gammaLogLik rows p.1 p.2} := fun c _ => by
    have low := (gamma_ways_out h two hno).eventually (eventually_lt_atBot c)
    obtain ⟨K, cK, hK⟩ := mem_cocompact.1 low
    have cl : IsCompact {p : ℝ × ℝ | c ≤ scaledLik rows p} := cK.of_isClosed_subset (isClosed_le continuous_const (continuous_scaledLik h)) fun p hp => by
      by_contra q; have q2 : scaledLik rows p < c := hK q
      exact absurd q2 (not_lt.2 hp)
    have e : {p | p ∈ Quarter ∧ c ≤ gammaLogLik rows p.1 p.2} = (fun q : ℝ × ℝ => (exp q.1, exp (q.1 - q.2))) '' {p : ℝ × ℝ | c ≤ scaledLik rows p} := by
      ext p; constructor
      · rintro ⟨hp, q⟩
        have h1 : 0 < p.1 := hp.1
        have h2 : 0 < p.2 := hp.2
        have e : (exp (log p.1), exp (log p.1 - (log p.1 - log p.2))) = p := by rw [sub_sub_cancel, exp_log h1, exp_log h2]
        refine ⟨(log p.1, log p.1 - log p.2), ?_, e⟩
        change c ≤ gammaLogLik rows (exp (log p.1)) (exp (log p.1 - (log p.1 - log p.2)))
        rwa [sub_sub_cancel, exp_log h1, exp_log h2]
      · rintro ⟨q, hq, rfl⟩
        exact ⟨⟨exp_pos _, exp_pos _⟩, hq⟩
    rw [e]; exact cl.image (by fun_prop)
  generalize gammaLogLik rows = F at *
  exact ⟨(k, r), ⟨hk, hr⟩, be, climbs_of quarter_open sm co ⟨hk, hr⟩ be fl⟩

end Gamma

section Gompertz

open GammaBetaGompertzGompertz GammaBetaGompertzOneAge LateGompertz LateMeasure LateUnits

variable {rows : List Row}

/-- The parameters of a Gompertz: any shape, a rate above 0. -/
def Upper : Set (ℝ × ℝ) := {p | 0 < p.2}

lemma upper_open : IsOpen Upper := isOpen_lt continuous_const continuous_snd

/-- `H(x)` at the rate 1 is convex in the shape and the log of the rate, once the rate is put back. -/
lemma haz_convex {x : ℝ} (hx : 0 < x) : ConvexOn ℝ univ fun p : ℝ × ℝ => gompHaz p.1 (exp p.2) x := by
  have form : ∀ p : ℝ × ℝ, gompHaz p.1 (exp p.2) x = ∫ t in Ioo 0 x, exp (p.2 + p.1 * t) := fun p => by
    have := gompHaz_integral p.1 (exp p.2) hx.le
    rw [haz_zero, sub_zero, ← integral_const_mul] at this
    rw [this]; exact integral_congr_ae (Eventually.of_forall fun t => by simp only; rw [exp_add])
  have i : ∀ p : ℝ × ℝ, IntegrableOn (fun t => exp (p.2 + p.1 * t)) (Ioo 0 x) := fun p => (by fun_prop : Continuous fun t : ℝ => exp (p.2 + p.1 * t)).integrableOn_Icc.mono_set Ioo_subset_Icc_self
  refine ⟨convex_univ, fun p _ q _ a b ha hb hab => ?_⟩
  simp only [form, smul_eq_mul]
  rw [← integral_const_mul, ← integral_const_mul, ← integral_add ((i p).const_mul a) ((i q).const_mul b)]
  refine setIntegral_mono_on (i _) (((i p).const_mul a).add ((i q).const_mul b)) measurableSet_Ioo fun t _ => ?_
  have := convexOn_exp.2 (mem_univ (p.2 + p.1 * t)) (mem_univ (q.2 + q.1 * t)) ha hb hab
  simp only [smul_eq_mul] at this
  refine le_trans (le_of_eq ?_) this
  congr 1; simp only [Prod.snd_add, Prod.fst_add, Prod.smul_snd, Prod.smul_fst, smul_eq_mul]; ring

/-- The two ways to write the log-likelihood, for failures and running units from the age 0. -/
lemma gomp_same (h : ∀ row ∈ rows, row.Plain) (hf : ∀ row ∈ rows, row.Followed) (s r : ℝ) : lawLogLik (gompDens s r) (gompSurv s r) rows = gompLik rows s r := by
  unfold lawLogLik gompLik
  refine congrArg List.sum (List.map_congr_left fun row hr => ?_)
  obtain ⟨-, x, k⟩ := hf row hr
  obtain ⟨-, ⟨h0, h1⟩, -⟩ := h row hr
  obtain ⟨seen, l, u, n⟩ := row
  simp only at h0 h1; subst h0 h1
  rcases k with k | k <;> (simp only at k; subst k; rfl)

lemma gomp_concave (h : ∀ row ∈ rows, row.Plain) (hf : ∀ row ∈ rows, row.Followed) : ConcaveOn ℝ univ (gLik rows) := by
  rw [funext fun p => gLik_sum h p]
  induction rows with
  | nil => simpa [Function.const_def] using concaveOn_const (0 : ℝ) (convex_univ (𝕜 := ℝ) (E := ℝ × ℝ))
  | cons row R ih =>
    simp only [List.map_cons, List.sum_cons]
    have hp := h row (by simp)
    refine ConcaveOn.add (ConcaveOn.smul hp.1.1.le ?_) (ih (fun q hq => h q (by simp [hq])) fun q hq => hf q (by simp [hq]))
    obtain ⟨-, x, k⟩ := hf row (by simp)
    obtain ⟨seen, l, u, n⟩ := row
    obtain ⟨⟨-, -, hl⟩, ⟨rfl, rfl⟩, hs⟩ := hp
    rcases k with k | k
    · simp only at k; subst k
      have hx : 0 < x := hl.1
      have lin : ConcaveOn ℝ univ fun p : ℝ × ℝ => p.2 + p.1 * x := ⟨convex_univ, fun p _ q _ a b _ _ _ => le_of_eq (by simp only [Prod.snd_add, Prod.fst_add, Prod.smul_snd, Prod.smul_fst, smul_eq_mul]; ring)⟩
      refine (lin.sub (haz_convex hx)).congr fun p _ => ?_
      change p.2 + p.1 * x - gompHaz p.1 (exp p.2) x = log (gompDens p.1 (exp p.2) x)
      unfold gompDens; rw [log_mul (by positivity) (exp_pos _).ne', log_mul (exp_pos _).ne' (exp_pos _).ne', log_exp, log_exp, log_exp]; ring
    · simp only at k; subst k
      refine (haz_convex (hs x rfl)).neg.congr fun p _ => ?_
      change -gompHaz p.1 (exp p.2) x = log (gompSurv p.1 (exp p.2) x)
      unfold gompSurv; rw [log_exp]

lemma gomp_smooth (h : ∀ row ∈ rows, row.Plain) (hf : ∀ row ∈ rows, row.Followed) (hd : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x) : ContDiffOn ℝ 1 (fun p : ℝ × ℝ => gompLik rows p.1 p.2) Upper := by
  have hl : ∀ row ∈ rows, row.Legal := fun row hr => (h row hr).1
  have H := gompertz_watched hl hf hd
  have w : ContDiff ℝ 1 (whole (ageMeasure rows)) := by
    rw [contDiff_one_iff_deriv]
    have d := fun b => whole_deriv H (g := 0) (mem_univ b)
    refine ⟨fun b => (d b).differentiableAt, ?_⟩
    rw [funext fun b => (d b).deriv]
    have c1 : Continuous (whole (ageMeasure rows)) := continuous_iff_continuousAt.2 fun b => (d b).continuousAt
    have c2 : Continuous (off (ageMeasure rows) 0) := continuous_iff_continuousAt.2 fun b => (off_deriv H 0 (mem_univ b)).continuousAt
    exact c1.mul (c2.add continuous_const)
  refine ContDiffOn.congr (f := fun p : ℝ × ℝ => failedWeight rows * log p.2 + failedWeight rows * (p.1 * meanAge rows) - p.2 * whole (ageMeasure rows) p.1) ?_ fun p hp => gompertz_is_score hl hf hd p.1 hp
  have l2 : ContDiffOn ℝ 1 (fun p : ℝ × ℝ => log p.2) Upper := contDiff_snd.contDiffOn.log fun p hp => ne_of_gt hp
  have w' : ContDiff ℝ 1 fun p : ℝ × ℝ => whole (ageMeasure rows) p.1 := w.comp contDiff_fst
  exact ((contDiffOn_const.mul l2).add (by fun_prop)).sub (contDiff_snd.mul w').contDiffOn

/-- **Theorem 9** of gamma_beta_gompertz.rst for the Gompertz: an exact failure, and otherwise exact failures and running units, all watched from the age 0, and no age that explains every row. There is a best Gompertz, with any number as its shape, and a climb goes to it from any start. -/
theorem gompertz_climb (h : ∀ row ∈ rows, row.Plain) (hf : ∀ row ∈ rows, row.Followed) (hd : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x) (hno : ¬OneAgeExplains rows) :
    ∃ b ∈ Upper, (∀ p ∈ Upper, gompLik rows p.1 p.2 ≤ gompLik rows b.1 b.2) ∧ Climbs (fun p => gompLik rows p.1 p.2) Upper (fun _ => True) b := by
  have hl : ∀ row ∈ rows, row.Legal := fun row hr => (h row hr).1
  have two : ∃ row ∈ rows, row.TwoEnded := by obtain ⟨row, hr, x, e⟩ := hd; exact ⟨row, hr, Or.inl ⟨x, e⟩⟩
  obtain ⟨s, r, hr, best⟩ := (gompertz_best_iff_apart h two).2 hno
  simp only [gomp_same h hf] at best
  have link : ∀ p : ℝ × ℝ, gLik rows p = gompLik rows p.1 (exp p.2) := fun p => gomp_same h hf _ _
  have sm := gomp_smooth h hf hd
  have be : ∀ p ∈ Upper, gompLik rows p.1 p.2 ≤ gompLik rows s r := fun p hp => best p.1 p.2 hp
  have co : ∀ c, True → IsCompact {p | p ∈ Upper ∧ c ≤ gompLik rows p.1 p.2} := fun c _ => by
    obtain ⟨K, -, cK, low⟩ := gompertz_ways_apart h two hno c
    have cl : IsCompact {p : ℝ × ℝ | c ≤ gLik rows p} := cK.of_isClosed_subset (isClosed_le continuous_const (gLik_continuous h)) fun p hp => by
      by_contra k; exact absurd (low p (mem_univ _) k) (not_lt.2 hp)
    have e : {p | p ∈ Upper ∧ c ≤ gompLik rows p.1 p.2} = (fun q : ℝ × ℝ => (q.1, exp q.2)) '' {p : ℝ × ℝ | c ≤ gLik rows p} := by
      ext p; constructor
      · rintro ⟨hp, k⟩
        have hp : 0 < p.2 := hp
        exact ⟨(p.1, log p.2), by change c ≤ gLik rows _; rw [link]; simp only; rwa [exp_log hp], by simp only; rw [exp_log hp]⟩
      · rintro ⟨q, hq, rfl⟩
        exact ⟨exp_pos q.2, by have hq : c ≤ gLik rows q := hq; rwa [link] at hq⟩
    rw [e]; exact cl.image (by fun_prop)
  have fl : ∀ p ∈ Upper, HasFDerivAt (fun p : ℝ × ℝ => gompLik rows p.1 p.2) (0 : ℝ × ℝ →L[ℝ] ℝ) p → ∀ w ∈ Upper, w ≠ p → gompLik rows w.1 w.2 < gompLik rows p.1 p.2 := by
    rintro ⟨s', r'⟩ hp d ⟨s'', r''⟩ hw hne
    have hp : 0 < r' := hp
    have conc := gomp_concave h hf
    have top := GeneralBest.highest_of_flat (x := (s', log r')) conc (mem_univ _) fun y _ => by
      have c : HasDerivAt (fun t : ℝ => (s' + t * (y.1 - s'), exp (log r' + t * (y.2 - log r')))) (y.1 - s', r' * (y.2 - log r')) 0 := by
        have a : HasDerivAt (fun t : ℝ => s' + t * (y.1 - s')) (y.1 - s') 0 := by simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (y.1 - s')).const_add s'
        have b : HasDerivAt (fun t : ℝ => log r' + t * (y.2 - log r')) (y.2 - log r') 0 := by simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (y.2 - log r')).const_add (log r')
        refine (a.prodMk b.exp).congr_deriv ?_
        simp [exp_log hp]
      have k := GammaBetaGompertzInvGauss.flat_along d c (by simp [exp_log hp])
      refine k.congr_of_eventuallyEq (Eventually.of_forall fun t => ?_)
      simp only [link]; rfl
    refine gompertz_top_is_best hl hf hd ⟨hp, ?_⟩ hw hne
    filter_upwards [continuousAt_snd.eventually (lt_mem_nhds hp)] with p hp'
    have := top.2 (p.1, log p.2) (mem_univ _)
    rw [link, link] at this
    simp only at this
    rwa [exp_log hp', exp_log hp] at this
  generalize gompLik rows = F at *
  exact ⟨(s, r), hr, be, climbs_of upper_open sm co hr be fl⟩

end Gompertz

end Surpyval.GammaBetaGompertzClimbs

#print axioms Surpyval.GammaBetaGompertzClimbs.beta_climb
#print axioms Surpyval.GammaBetaGompertzClimbs.invgauss_climb
#print axioms Surpyval.GammaBetaGompertzClimbs.gompertz_climb
#print axioms Surpyval.GammaBetaGompertzClimbs.gamma_climb
