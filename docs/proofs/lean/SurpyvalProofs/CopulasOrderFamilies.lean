import SurpyvalProofs.CopulasOrder

/-!
# Lemma 7 for the four families

`docs/proofs/copulas.rst`, Lemma 7: for Clayton, Gumbel, Joe and Frank, from independence on, the
chance that all series are below given points and the chance that all are above them do not fall as the
parameter grows. Any number of series.
-/

open Set Filter Topology

namespace Surpyval.CopulasOrder

open CopulasRows

/-! ## From the slope to the order -/

/-- The row that says that every series is below its point. -/
def allBelow (l : List ℝ) : Says := ⟨[], l.map fun u => (0, u)⟩

/-- The row that says that every series is above its point. -/
def allAbove (l : List ℝ) : Says := ⟨[], l.map fun u => (u, 1)⟩

lemma like_below (G : Gen) (l : List ℝ) : G.like (allBelow l) = G.D 0 (l.map G.tau).sum := by
  have : ∀ (l : List ℝ) t, rng G.D G.tau 0 (l.map fun u => (0, u)) t = G.D 0 (t + (l.map G.tau).sum) := by
    intro l
    induction l with
    | nil => intro t; simp [rng]
    | cons u l ih => intro t; simp [rng, ih, add_assoc]
  simp [Gen.like, allBelow, this]

lemma like_above {G : Gen} (h1 : G.tau 1 = 0) {l : List ℝ} (hl : ∀ u ∈ l, u ∈ Ioo (0 : ℝ) 1) :
    G.like (allAbove l) = diff (l.map G.tau) (G.D 0) := by
  have : ∀ (l : List ℝ), (∀ u ∈ l, u ∈ Ioo (0 : ℝ) 1) → ∀ t,
      rng G.D G.tau 0 (l.map fun u => (u, 1)) t = diff (l.map G.tau) fun x => G.D 0 (x + t) := by
    intro l
    induction l with
    | nil => intro _ t; simp [rng, diff]
    | cons u l ih =>
      intro hl t
      have hu := (hl u List.mem_cons_self).1.ne'
      have hl' := fun v hv => hl v (List.mem_cons_of_mem _ hv)
      simp only [List.map_cons, rng, hu, ite_false, ih hl', h1, add_zero, diff]
      congr 2; funext x; congr 1; ring
  simp [Gen.like, allAbove, this l hl]

lemma below_legal {l : List ℝ} (hl : ∀ u ∈ l, u ∈ Ioo (0 : ℝ) 1) : (allBelow l).Legal := by
  refine ⟨by simp [allBelow], fun p hp => ?_⟩
  obtain ⟨u, hu, rfl⟩ := List.mem_map.mp hp
  exact ⟨le_rfl, (hl u hu).1, (hl u hu).2.le⟩

lemma above_legal {l : List ℝ} (hl : ∀ u ∈ l, u ∈ Ioo (0 : ℝ) 1) : (allAbove l).Legal := by
  refine ⟨by simp [allAbove], fun p hp => ?_⟩
  obtain ⟨u, hu, rfl⟩ := List.mem_map.mp hp
  exact ⟨(hl u hu).1.le, (hl u hu).2, le_rfl⟩

/-- Both chances do not fall from `t0` on. -/
def Rises (G : ℝ → Gen) (t0 : ℝ) : Prop := ∀ l : List ℝ, (∀ u ∈ l, u ∈ Ioo (0 : ℝ) 1) →
  MonotoneOn (fun θ => (G θ).like (allBelow l)) (Ici t0) ∧
  MonotoneOn (fun θ => (G θ).like (allAbove l)) (Ici t0)

lemma rises {G : ℝ → Gen} {γ : ℝ → ℝ} {t0 : ℝ} (hG : Family G γ t0)
    (ht : ∀ θ > t0, ∃ h, Turns (fun s => (G s).D 0) (fun s => (G s).tau) ((G θ).D 1) h θ) :
    Rises G t0 := by
  intro l hl
  have key : ∀ q : Says, q.Legal →
      (∀ θ > t0, ∃ d ≥ 0, HasDerivAt (fun s => (G s).like q) d θ) →
      MonotoneOn (fun θ => (G θ).like q) (Ici t0) := by
    intro q hq hd
    refine monotoneOn_of_deriv_nonneg (convex_Ici t0) (fun θ hθ => (hG.moves θ hθ).like hq)
      (fun θ hθ => ?_) fun θ hθ => ?_
    all_goals
      rw [interior_Ici] at hθ
      obtain ⟨d, d0, hd⟩ := hd θ hθ
    · exact hd.differentiableAt.differentiableWithinAt
    · rw [hd.deriv]; exact d0
  constructor
  · refine key _ (below_legal hl) fun θ hθ => ?_
    obtain ⟨h, H⟩ := ht θ hθ
    obtain ⟨d, d0, hd⟩ := H.below hl
    exact ⟨d, d0, hd.congr_of_eventuallyEq (Eventually.of_forall fun s => like_below _ _)⟩
  · refine key _ (above_legal hl) fun θ hθ => ?_
    obtain ⟨h, H⟩ := ht θ hθ
    obtain ⟨d, d0, hd⟩ := H.above hl
    refine ⟨d, d0, hd.congr_of_eventuallyEq ?_⟩
    filter_upwards [lt_mem_nhds hθ] with s hs
    exact like_above (hG.good s (le_of_lt hs)).falls.one hl

lemma good_fine {G : Gen} (hG : G.Good) {t : ℝ} (ht : 0 < t) : Fine fun x => G.D 1 (x + t) := by
  intro l hl x hx
  have := Alternates.diff (f := G.D 1)
    ⟨fun k => G.D (k + 1), fun k => hG.chain (k + 1), fun _ _ => rfl,
      fun k _ x hx => (hG.pos (k + 1) x hx).le⟩ hl (x + t) (by linarith)
  simpa only [add_assoc] using this

/-! ## Gumbel -/

lemma gumbel_turns {θ : ℝ} (h : 1 < θ) :
    Turns (fun s => (gumbel s).D 0) (fun s => (gumbel s).tau) ((gumbel θ).D 1)
      (fun t => t * Real.log t / θ) θ := by
  have h0 : 0 < θ := by linarith
  have good := gumbel_good h.le
  refine ⟨fun T T' hT hp => ?_, ?_, fun u hu => ?_, fun u hu => good.falls.pos hu,
    fun t ht => good_fine good ht, by simp, ?_⟩
  · have dA := hT.rpow ((hasDerivAt_const θ (1 : ℝ)).fun_div (hasDerivAt_id θ) h0.ne') hp
    have := dA.fun_neg.exp
    simp only [id] at this
    refine (this.congr_deriv ?_).congr_of_eventuallyEq (Eventually.of_forall fun s => ?_)
    · simp only [gumbel, gumbelPoly, Polynomial.eval_mul, Polynomial.eval_sub, Polynomial.eval_add,
        Polynomial.eval_C, Polynomial.eval_X, Polynomial.eval_one, Polynomial.derivative_one,
        Polynomial.eval_zero]
      rw [Real.rpow_sub_one hp.ne']
      have := hp.ne'
      field_simp
      ring
    · simp [gumbel, gumbelPoly]
  · filter_upwards [lt_mem_nhds h] with s hs using (gumbel_good (le_of_lt hs)).zero
  · have x0 : 0 < -Real.log u := neg_pos.mpr (Real.log_neg hu.1 hu.2)
    refine ((hasDerivAt_const θ (-Real.log u)).rpow (hasDerivAt_id θ) x0).congr_deriv ?_
    simp only [gumbel, id, Real.log_rpow x0]
    field_simp
    ring
  · refine Alternates.bends ⟨fun k x => match k with
      | 0 => x * Real.log x / θ
      | 1 => -((Real.log x + 1) / θ)
      | k + 2 => (k.factorial : ℝ) / x ^ (k + 1) / θ, fun k x hx => ?_, fun _ _ => rfl, ?_⟩ ?_
    · have := hx.ne'
      match k with
      | 0 =>
        refine (((hasDerivAt_id x).mul (Real.hasDerivAt_log this)).div_const θ).congr_deriv ?_
        simp only [id]; field_simp
      | 1 =>
        refine (((Real.hasDerivAt_log this).add_const 1).div_const θ).fun_neg.congr_deriv ?_
        simp
      | k + 2 =>
        refine (((hasDerivAt_const x (k.factorial : ℝ)).fun_div (hasDerivAt_pow (k + 1) x)
          (pow_ne_zero _ this)).div_const θ).congr_deriv ?_
        simp only [Nat.factorial_succ, Nat.add_one_sub_one]
        push_cast; field_simp; ring
    · intro k hk x hx
      match k, hk with
      | k + 2, _ => positivity
    · exact (Real.continuous_mul_log.div_const θ).continuousOn

lemma Turns.congr {G G' : ℝ → Gen} {f h : ℝ → ℝ} {θ : ℝ}
    (H : Turns (fun s => (G s).D 0) (fun s => (G s).tau) f h θ) (e : ∀ᶠ s in 𝓝 θ, G' s = G s) :
    Turns (fun s => (G' s).D 0) (fun s => (G' s).tau) f h θ where
  outer T T' hT hp := (H.outer T T' hT hp).congr_of_eventuallyEq (e.mono fun s hs => by simp only [hs])
  one := by filter_upwards [e, H.one] with s hs h1 using by rw [hs]; exact h1
  inner u hu := by
    have := (H.inner u hu).congr_of_eventuallyEq (e.mono fun s hs => by simp only [hs] :
      (fun s => (G' s).tau u) =ᶠ[𝓝 θ] fun s => (G s).tau u)
    rwa [e.self_of_nhds]
  pos u hu := by rw [e.self_of_nhds]; exact H.pos u hu
  fine := H.fine
  zero := H.zero
  bends := H.bends

/-! ## Clayton -/

lemma clayton_turns {θ : ℝ} (h : 0 < θ) :
    Turns (fun s => (clayton s).D 0) (fun s => (clayton s).tau) ((clayton θ).D 1)
      (fun t => (1 + θ * t) * Real.log (1 + θ * t) / θ ^ 2 - t / θ) θ := by
  have good := clayton_good h
  have ne := h.ne'
  refine ⟨fun T T' hT hp => ?_, ?_, fun u hu => ?_, fun u hu => good.falls.pos hu,
    fun t ht => good_fine good ht, by simp, ?_⟩
  · have p : 0 < 1 + θ * T θ := by positivity
    have dA := (((hasDerivAt_id θ).fun_mul hT).const_add 1).rpow
      (((hasDerivAt_const θ (1 : ℝ)).fun_div (hasDerivAt_id θ) ne).fun_neg) p
    refine (dA.congr_deriv ?_).congr_of_eventuallyEq (Eventually.of_forall fun s => ?_)
    · simp only [clayton, id, Finset.range_one, Finset.prod_singleton, Nat.cast_zero, Nat.cast_one,
        zero_mul, add_zero, one_mul]
      rw [Real.rpow_sub_one p.ne']
      have := p.ne'
      field_simp
      ring
    · simp [clayton]
  · filter_upwards [lt_mem_nhds h] with s hs using (clayton_good hs).zero
  · have e : 1 + θ * (clayton θ).tau u = u ^ (-θ) := by simp only [clayton]; field_simp; ring
    refine ((((hasDerivAt_const θ u).rpow (hasDerivAt_id θ).fun_neg hu.1).sub_const 1).fun_div
      (hasDerivAt_id θ) ne).congr_deriv ?_
    rw [e, Real.log_rpow hu.1]
    simp only [clayton, id]
    field_simp
    ring
  · have p : ∀ x > 0, 0 < 1 + θ * x := fun x hx => by positivity
    have d0 : ∀ x : ℝ, HasDerivAt (fun x : ℝ => 1 + θ * x) θ x := fun x => by
      simpa using ((hasDerivAt_id x).const_mul θ).const_add 1
    refine Alternates.bends ⟨fun k x => match k with
      | 0 => (1 + θ * x) * Real.log (1 + θ * x) / θ ^ 2 - x / θ
      | 1 => -(Real.log (1 + θ * x) / θ)
      | k + 2 => (k.factorial : ℝ) * θ ^ k / (1 + θ * x) ^ (k + 1), fun k x hx => ?_,
        fun _ _ => rfl, ?_⟩ ?_
    · have := (p x hx).ne'
      match k with
      | 0 =>
        refine ((((d0 x).fun_mul ((d0 x).log this)).div_const (θ ^ 2)).fun_sub
          ((hasDerivAt_id x).div_const θ)).congr_deriv ?_
        field_simp; ring
      | 1 =>
        refine (((d0 x).log this).div_const θ).fun_neg.congr_deriv ?_
        simp; field_simp
      | k + 2 =>
        refine ((hasDerivAt_const x ((k.factorial : ℝ) * θ ^ k)).fun_div ((d0 x).fun_pow (k + 1))
          (pow_ne_zero _ this)).congr_deriv ?_
        simp only [Nat.factorial_succ, Nat.add_one_sub_one]
        push_cast; field_simp; ring
    · intro k hk x hx
      have := p x hx
      match k, hk with
      | k + 2, _ => positivity
    · have : ContinuousOn (fun x : ℝ => (1 + θ * x) * Real.log (1 + θ * x)) (Ici 0) :=
        (Real.continuous_mul_log.comp (by fun_prop : Continuous fun x : ℝ => 1 + θ * x)).continuousOn
      exact (this.div_const _).sub (by fun_prop)

/-! ## Joe and Frank -/

/-- `(1 - p) log (1 - p) / p` with `p = c e^(-x)`: a series but for a constant. -/
lemma power_bends {c : ℝ} (h0 : 0 < c) (h1 : c ≤ 1) :
    Bends fun x => (1 - c * Real.exp (-x)) * Real.log (1 - c * Real.exp (-x))
      / (c * Real.exp (-x)) := by
  have nn : ∀ k : ℕ, 0 ≤ c ^ (k + 1) / ((k + 1) * (k + 2) : ℝ) := fun k => by positivity
  have sum : Summable fun k : ℕ => c ^ (k + 1) / ((k + 1) * (k + 2) : ℝ) :=
    one_series.summable.of_nonneg_of_le nn fun k => by
      gcongr; exact pow_le_one₀ h0.le h1
  refine (series_fine nn sum).bends.scale (a := 1) (b := -1) zero_le_one fun x hx => ?_
  have e : series (fun k => c ^ (k + 1) / ((k + 1) * (k + 2) : ℝ)) x
      = ∑' k : ℕ, (c * Real.exp (-x)) ^ (k + 1) / ((k + 1) * (k + 2) : ℝ) := by
    refine tsum_congr fun k => ?_
    rw [mul_pow, ← Real.exp_natCast_mul]
    push_cast
    rw [show ((k : ℝ) + 1) * -x = -((k + 1) * x) by ring]; ring
  have p0 : 0 < c * Real.exp (-x) := mul_pos h0 (Real.exp_pos _)
  have p1 : c * Real.exp (-x) ≤ 1 :=
    (mul_le_of_le_one_right h0.le (Real.exp_le_one_iff.mpr (neg_nonpos.mpr hx))).trans h1
  rw [e]
  rcases p1.eq_or_lt with q | q
  · rw [q]; simp only [one_pow, one_series.tsum_eq]; norm_num
  · rw [(log_series p0 q).tsum_eq]; ring

lemma joe_turns {θ : ℝ} (h : 1 < θ) :
    Turns (fun s => (joe s).D 0) (fun s => (joe s).tau) ((joe θ).D 1)
      (fun t => 1 / θ * ((1 - Real.exp (-t)) * Real.log (1 - Real.exp (-t)) / Real.exp (-t))) θ := by
  have h0 : 0 < θ := by linarith
  have ne := h0.ne'
  have good := joe_good h.le
  refine ⟨fun T T' hT hp => ?_, ?_, fun u hu => ?_, fun u hu => good.falls.pos hu,
    fun t ht => good_fine good ht, by simp, ?_⟩
  · have p : 0 < 1 - Real.exp (-T θ) := by linarith [exp_below_one (neg_lt_zero.mpr hp)]
    have z := (Real.exp_pos (-T θ)).ne'
    have dA := (hT.fun_neg.exp.const_sub 1).rpow
      ((hasDerivAt_const θ (1 : ℝ)).fun_div (hasDerivAt_id θ) ne) p
    refine ((dA.const_sub 1).congr_deriv ?_).congr_of_eventuallyEq
      (Eventually.of_forall fun s => ?_)
    · simp only [joe, joePoly, Polynomial.eval_X, id]
      rw [Real.rpow_sub_one p.ne']
      have := p.ne'
      field_simp
      ring
    · simp [joe]
  · filter_upwards [lt_mem_nhds h] with s hs using (joe_good (le_of_lt hs)).zero
  · have x0 : 0 < 1 - u := by linarith [hu.2]
    have b1 : (1 - u) ^ θ < 1 := Real.rpow_lt_one x0.le (by linarith [hu.1]) h0
    have q : 0 < 1 - (1 - u) ^ θ := by linarith
    refine ((((hasDerivAt_const θ (1 - u)).rpow (hasDerivAt_id θ) x0).const_sub 1).log
      q.ne').fun_neg.congr_deriv ?_
    simp only [joe, neg_neg, id]
    rw [Real.exp_log q, sub_sub_cancel, Real.log_rpow x0]
    have := q.ne'
    field_simp
    ring
  · refine (power_bends one_pos le_rfl).scale (a := 1 / θ) (b := 0) (by positivity) fun x _ => ?_
    simp

lemma frank_turns {θ : ℝ} (h : 0 < θ) :
    Turns (fun s => (frank s).D 0) (fun s => (frank s).tau) ((frank θ).D 1)
      (fun t => 1 / θ * ((1 - (1 - Real.exp (-θ)) * Real.exp (-t))
        * Real.log (1 - (1 - Real.exp (-θ)) * Real.exp (-t)) / ((1 - Real.exp (-θ)) * Real.exp (-t)))
        + Real.exp (-θ) / (1 - Real.exp (-θ))) θ := by
  have ne := h.ne'
  have good := frank_good h
  have c0 : 0 < 1 - Real.exp (-θ) := by linarith [exp_below_one (neg_lt_zero.mpr h)]
  have c1 : 1 - Real.exp (-θ) < 1 := by linarith [Real.exp_pos (-θ)]
  have dc : HasDerivAt (fun s => 1 - Real.exp (-s)) (Real.exp (-θ)) θ := by
    simpa using ((hasDerivAt_id θ).fun_neg.exp).const_sub 1
  refine ⟨fun T T' hT hp => ?_, ?_, fun u hu => ?_, fun u hu => good.falls.pos hu,
    fun t ht => good_fine good ht, ?_, ?_⟩
  · have z := Real.exp_pos (-T θ)
    have z1 := exp_below_one (neg_lt_zero.mpr hp)
    have p : 0 < 1 - (1 - Real.exp (-θ)) * Real.exp (-T θ) := by nlinarith
    have dp := (dc.fun_mul hT.fun_neg.exp).const_sub 1
    refine ((dp.log p.ne').fun_neg.fun_div (hasDerivAt_id θ) ne).congr_deriv ?_
    simp only [frank, joePoly, Polynomial.eval_X, id]
    have p' := p.ne'
    have := z.ne'
    have := c0.ne'
    generalize Real.log _ = L
    generalize hq : 1 - (1 - Real.exp (-θ)) * Real.exp (-T θ) = q at p' ⊢
    field_simp
    rw [← hq]
    ring
  · filter_upwards [lt_mem_nhds h] with s hs using (frank_good hs).zero
  · have g0 : 0 < 1 - Real.exp (-(θ * u)) := by
      linarith [exp_below_one (neg_lt_zero.mpr (mul_pos h hu.1))]
    have d1 : HasDerivAt (fun s => 1 - Real.exp (-(s * u))) (u * Real.exp (-(θ * u))) θ := by
      refine ((((hasDerivAt_id θ).mul_const u).fun_neg.exp).const_sub 1).congr_deriv ?_
      simp only [id]; ring
    refine (((d1.fun_div dc c0.ne').log (div_pos g0 c0).ne').fun_neg).congr_deriv ?_
    simp only [frank, neg_neg]
    rw [Real.exp_log (div_pos g0 c0), mul_div_cancel₀ _ c0.ne', sub_sub_cancel, Real.log_exp]
    have g1 := g0.ne'
    have := c0.ne'
    generalize hy : Real.exp (-(θ * u)) = y at g1 ⊢
    field_simp
    ring
  · simp only [neg_zero, Real.exp_zero, mul_one, sub_sub_cancel, Real.log_exp]
    field_simp
    ring
  · exact (power_bends c0 c1.le).scale (a := 1 / θ) (b := Real.exp (-θ) / (1 - Real.exp (-θ)))
      (by positivity) fun x _ => rfl

/-! ## The families -/

/-- **Lemma 7** of copulas.rst for the Clayton, independence at 0 included: the chance that all are
below, and that all are above, do not fall as the parameter grows. -/
theorem clayton_rises : Rises claytonAll 0 := rises clayton_family fun θ hθ =>
  ⟨_, by
    have e : claytonAll θ = clayton θ := ite_eq_right hθ.ne'
    rw [e]
    exact (clayton_turns hθ).congr (by
      filter_upwards [lt_mem_nhds hθ] with s hs using ite_eq_right (ne_of_gt hs))⟩

/-- **Lemma 7** for the Gumbel, from independence at 1 on. -/
theorem gumbel_rises : Rises gumbel 1 := rises gumbel_family fun _ hθ => ⟨_, gumbel_turns hθ⟩

/-- **Lemma 7** for the Joe, from independence at 1 on. -/
theorem joe_rises : Rises joe 1 := rises joe_family fun _ hθ => ⟨_, joe_turns hθ⟩

/-- **Lemma 7** for the Frank, independence at 0 included. -/
theorem frank_rises : Rises frankAll 0 := rises frank_family fun θ hθ =>
  ⟨_, by
    have e : frankAll θ = frank θ := ite_eq_right hθ.ne'
    rw [e]
    exact (frank_turns hθ).congr (by
      filter_upwards [lt_mem_nhds hθ] with s hs using ite_eq_right (ne_of_gt hs))⟩

end Surpyval.CopulasOrder

#print axioms Surpyval.CopulasOrder.clayton_rises
#print axioms Surpyval.CopulasOrder.gumbel_rises
#print axioms Surpyval.CopulasOrder.joe_rises
#print axioms Surpyval.CopulasOrder.frank_rises
