import SurpyvalProofs.CopulasCountTwo

/-!
# Theorem 3 of copulas.rst for the Frank of two series, over all `θ`

`docs/proofs/copulas.rst`, Theorem 3. At `θ = 0` the usual formulas are quotients of two functions that are 0
there. They are analytic all the same, so one ceiling holds on the whole line; the page adds two.
-/

open Set Filter Topology

namespace Surpyval.CopulasCount

open GeneralZeroCount CopulasFrankTwo CopulasWindowsTwo
open CopulasAMH (Side)

lemma analytic_dslope {f : ℝ → ℝ} (h : ∀ x, AnalyticAt ℝ f x) (x : ℝ) : AnalyticAt ℝ (dslope f 0) x := by
  rcases eq_or_ne x 0 with rfl | hx
  · obtain ⟨p, hp⟩ := h 0
    exact ⟨_, hp.dslope_fslope⟩
  · have : AnalyticAt ℝ (fun x => x⁻¹ * (f x - f 0)) x := (analyticAt_id.inv hx).mul ((h x).sub analyticAt_const)
    refine this.congr ?_
    filter_upwards [isOpen_ne.mem_nhds hx] with y hy
    rw [dslope_of_ne f hy, slope_def_field, sub_zero, div_eq_inv_mul]

/-- `(1 - e^(-x)) / x`, and 1 at 0. -/
noncomputable def ex (x : ℝ) : ℝ := dslope (fun x => 1 - Real.exp (-x)) 0 x

lemma ex_mul (x : ℝ) : x * ex x = 1 - Real.exp (-x) := by
  have := sub_smul_dslope (fun x : ℝ => 1 - Real.exp (-x)) 0 x
  simpa [ex] using this

lemma ex_an (x : ℝ) : AnalyticAt ℝ ex x :=
  analytic_dslope (fun x => analyticAt_const.sub (analyticAt_id.neg.rexp)) x

lemma ex_zero : ex 0 = 1 := by
  rw [ex, dslope_same]
  have : HasDerivAt (fun x : ℝ => 1 - Real.exp (-x)) 1 0 :=
    (((hasDerivAt_id (0 : ℝ)).fun_neg.exp).const_sub 1).congr_deriv (by simp)
  exact this.deriv

lemma ex_pos (x : ℝ) : 0 < ex x := by
  rcases lt_trichotomy x 0 with h | h | h
  · have a : 1 < Real.exp (-x) := Real.one_lt_exp_iff.mpr (by linarith)
    have b := ex_mul x
    by_contra k; push Not at k
    nlinarith [mul_nonneg_of_nonpos_of_nonpos h.le k]
  · rw [h, ex_zero]; exact one_pos
  · have a : Real.exp (-x) < 1 := Real.exp_lt_one_iff.mpr (by linarith)
    have b := ex_mul x
    by_contra k; push Not at k
    nlinarith [mul_nonpos_of_nonneg_of_nonpos h.le k]

/-- `low` over `1 - e^(-t)`, and 1 at 0. -/
noncomputable def lowX (t u v : ℝ) : ℝ := 1 - t * (u * v * (ex (t * u) * ex (t * v) / ex t))

lemma low_eq (t u v : ℝ) : low t u v = (1 - Real.exp (-t)) - (1 - Real.exp (-(t * u))) * (1 - Real.exp (-(t * v))) := by
  unfold low; ring

lemma lowX_mul (t u v : ℝ) : lowX t u v * (1 - Real.exp (-t)) = low t u v := by
  have := (ex_pos t).ne'
  rw [low_eq, ← ex_mul t, ← ex_mul (t * u), ← ex_mul (t * v), lowX]
  field_simp

lemma lowX_an (u v t : ℝ) : AnalyticAt ℝ (fun t => lowX t u v) t := by
  have a : ∀ u : ℝ, AnalyticAt ℝ (fun t => ex (t * u)) t := fun u =>
    AnalyticAt.comp (g := ex) (f := fun t => t * u) (ex_an _) (analyticAt_id.mul analyticAt_const)
  exact analyticAt_const.sub (analyticAt_id.mul (analyticAt_const.mul (((a u).mul (a v)).div (ex_an t) (ex_pos t).ne')))

lemma lowX_pos (t : ℝ) {u v : ℝ} (hu : u ∈ Icc (0 : ℝ) 1) (hv : v ∈ Icc (0 : ℝ) 1) : 0 < lowX t u v := by
  have e := lowX_mul t u v
  rcases lt_trichotomy t 0 with h | h | h
  · have a : 1 < Real.exp (-t) := Real.one_lt_exp_iff.mpr (by linarith)
    have b := low_turn (-t) u v
    rw [neg_neg] at b
    have c := low_pos (t := -t) (by linarith) hu (v := 1 - v) ⟨by linarith [hv.2], by linarith [hv.1]⟩
    have d : low t u v < 0 := by rw [b]; exact neg_lt_zero.mpr (by positivity)
    by_contra k; push Not at k
    nlinarith [mul_nonneg_of_nonpos_of_nonpos k (show 1 - Real.exp (-t) ≤ 0 by linarith)]
  · subst h; simp [lowX]
  · have a : Real.exp (-t) < 1 := Real.exp_lt_one_iff.mpr (by linarith)
    have c := low_pos h hu hv
    by_contra k; push Not at k
    nlinarith [mul_nonpos_of_nonpos_of_nonneg k (show 0 ≤ 1 - Real.exp (-t) by linarith)]

noncomputable def givX (t u v : ℝ) : ℝ := Real.exp (-(t * u)) * (v * ex (t * v)) / (ex t * lowX t u v)
noncomputable def denX (t u v : ℝ) : ℝ := Real.exp (-(t * u)) * Real.exp (-(t * v)) / (ex t * lowX t u v ^ 2)
noncomputable def copX (t u v : ℝ) : ℝ := -dslope (fun t => Real.log (lowX t u v)) 0 t

lemma low_ne {t u v : ℝ} (h : t ≠ 0) (hu : u ∈ Icc (0 : ℝ) 1) (hv : v ∈ Icc (0 : ℝ) 1) : 1 - Real.exp (-t) ≠ 0 ∧ low t u v ≠ 0 := by
  have a : 1 - Real.exp (-t) ≠ 0 := by rw [← ex_mul]; exact mul_ne_zero h (ex_pos t).ne'
  exact ⟨a, by rw [← lowX_mul]; exact mul_ne_zero (lowX_pos t hu hv).ne' a⟩

lemma giv_X {t u v : ℝ} (h : t ≠ 0) (hu : u ∈ Icc (0 : ℝ) 1) (hv : v ∈ Icc (0 : ℝ) 1) : giv t u v = givX t u v := by
  have a := (ex_pos t).ne'
  have b := (lowX_pos t hu hv).ne'
  rw [giv, givX, ← lowX_mul, ← ex_mul t, ← ex_mul (t * v)]; field_simp

lemma den_X {t u v : ℝ} (h : t ≠ 0) (hu : u ∈ Icc (0 : ℝ) 1) (hv : v ∈ Icc (0 : ℝ) 1) : den t u v = denX t u v := by
  have a := (ex_pos t).ne'
  have b := (lowX_pos t hu hv).ne'
  rw [den, denX, ← lowX_mul, ← ex_mul t]; field_simp

lemma cop_X {t u v : ℝ} (h : t ≠ 0) (hu : u ∈ Icc (0 : ℝ) 1) (hv : v ∈ Icc (0 : ℝ) 1) : cop t u v = copX t u v := by
  have a := (low_ne h hu hv).1
  have e : 1 - (1 - Real.exp (-(t * u))) * (1 - Real.exp (-(t * v))) / (1 - Real.exp (-t)) = lowX t u v := by
    have k := lowX_mul t u v
    rw [low_eq] at k
    field_simp
    linarith
  have z : lowX 0 u v = 1 := by simp [lowX]
  rw [cop, e, copX, dslope_of_ne _ h, slope_def_field, z, Real.log_one, sub_zero, sub_zero, neg_div]

lemma copX_zero {u v : ℝ} : copX 0 u v = u * v := by
  rw [copX, dslope_same]
  have d1 : HasDerivAt (fun t => t * (u * v * (ex (t * u) * ex (t * v) / ex t))) (u * v) 0 := by
    have a : ∀ u : ℝ, AnalyticAt ℝ (fun t => ex (t * u)) 0 := fun u =>
      AnalyticAt.comp (g := ex) (f := fun t => t * u) (ex_an _) (analyticAt_id.mul analyticAt_const)
    have b : AnalyticAt ℝ (fun t => u * v * (ex (t * u) * ex (t * v) / ex t)) 0 :=
      analyticAt_const.mul (((a u).mul (a v)).div (ex_an 0) (ex_pos 0).ne')
    refine ((hasDerivAt_id (0 : ℝ)).fun_mul b.differentiableAt.hasDerivAt).congr_deriv ?_
    simp [ex_zero]
  have d2 : HasDerivAt (fun t => Real.log (lowX t u v)) (-(u * v)) 0 := by
    have := (d1.const_sub 1).log (by simp)
    refine this.congr_deriv (by simp)
  rw [d2.deriv, neg_neg]

variable {L : Type}

lemma univ_oc : (univ : Set ℝ).OrdConnected := ordConnected_univ

/-- The likelihood of a row, at every `θ`. -/
lemma frank_built (s q : L → Side) (hs : ∀ l, (s l).Legal) (hq : ∀ l, (q l).Legal) :
    Built univ fun l t => CopulasFrankTwo.like t (s l) (q l) := by
  have v := Built.var (L := L) univ_oc isOpen_univ
  have one := Built.const (J := (univ : Set ℝ)) fun _ : L => (1 : ℝ)
  have E : ∀ u : L → ℝ, Built (univ : Set ℝ) fun l t => Real.exp (-(t * u l)) := fun u =>
    (v.mul (Built.const u)).neg.exp univ_oc isOpen_univ
  have E1 : Built (L := L) (univ : Set ℝ) fun _ t => 1 - Real.exp (-t) := one.sub (v.neg.exp univ_oc isOpen_univ)
  have hl : ∀ u w : L → ℝ, Built (univ : Set ℝ) fun l t => low t (u l) (w l) := fun u w =>
    (E1.sub ((one.sub (E u)).mul (one.sub (E w)))).congr fun l t _ => low_eq _ _ _
  have hX : ∀ u w : L → ℝ, Built (univ : Set ℝ) fun l t => lowX t (u l) (w l) := fun u w =>
    (hl u w).quot univ_oc isOpen_univ E1 (fun l t _ => lowX_an _ _ t) (fun _ => ⟨1, mem_univ _, by
      rw [← ex_mul]; exact mul_ne_zero one_ne_zero (ex_pos 1).ne'⟩) fun l t _ => lowX_mul _ _ _
  have an : ∀ u v t : ℝ, u ∈ Icc (0 : ℝ) 1 → v ∈ Icc (0 : ℝ) 1 → AnalyticAt ℝ (fun t => givX t u v) t ∧
      AnalyticAt ℝ (fun t => denX t u v) t ∧ AnalyticAt ℝ (fun t => copX t u v) t := by
    intro u v t hu hv
    have a : ∀ u : ℝ, AnalyticAt ℝ (fun t => ex (t * u)) t := fun u =>
      AnalyticAt.comp (g := ex) (f := fun t => t * u) (ex_an _) (analyticAt_id.mul analyticAt_const)
    have b : ∀ u : ℝ, AnalyticAt ℝ (fun t => Real.exp (-(t * u))) t := fun u =>
      (analyticAt_id.mul analyticAt_const).neg.rexp
    have p := lowX_pos t hu hv
    refine ⟨((b u).mul (analyticAt_const.mul (a v))).div ((ex_an t).mul (lowX_an u v t)) (mul_pos (ex_pos t) p).ne',
      ((b u).mul (b v)).div ((ex_an t).mul ((lowX_an u v t).pow 2)) (mul_pos (ex_pos t) (pow_pos p 2)).ne', ?_⟩
    exact (analytic_dslope (fun x => (lowX_an u v x).log (lowX_pos x hu hv)) t).neg
  have ne1 : ∀ u w : ℝ, u ∈ Icc (0 : ℝ) 1 → w ∈ Icc (0 : ℝ) 1 → low 1 u w ≠ 0 := fun u w hu hw =>
    (low_ne one_ne_zero hu hw).2
  have hg : ∀ u w : L → ℝ, (∀ l, u l ∈ Icc (0 : ℝ) 1) → (∀ l, w l ∈ Icc (0 : ℝ) 1) →
      Built (univ : Set ℝ) fun l t => givX t (u l) (w l) := fun u w hu hw =>
    ((E u).mul (one.sub (E w))).quot univ_oc isOpen_univ (hl u w) (fun l t _ => (an _ _ t (hu l) (hw l)).1)
      (fun l => ⟨1, mem_univ _, ne1 _ _ (hu l) (hw l)⟩) fun l t _ => by
        have a := (ex_pos t).ne'
        have b := (lowX_pos t (hu l) (hw l)).ne'
        rw [givX, ← lowX_mul, ← ex_mul t, ← ex_mul (t * w l)]; field_simp
  have hd : ∀ u w : L → ℝ, (∀ l, u l ∈ Icc (0 : ℝ) 1) → (∀ l, w l ∈ Icc (0 : ℝ) 1) →
      Built (univ : Set ℝ) fun l t => denX t (u l) (w l) := fun u w hu hw =>
    ((v.mul E1).mul ((E u).mul (E w))).quot univ_oc isOpen_univ ((hl u w).pow 2) (fun l t _ => (an _ _ t (hu l) (hw l)).2.1)
      (fun l => ⟨1, mem_univ _, pow_ne_zero 2 (ne1 _ _ (hu l) (hw l))⟩) fun l t _ => by
        have a := (ex_pos t).ne'
        have b := (lowX_pos t (hu l) (hw l)).ne'
        rw [denX, ← lowX_mul, ← ex_mul t]; field_simp
  have hc : ∀ u w : L → ℝ, (∀ l, u l ∈ Icc (0 : ℝ) 1) → (∀ l, w l ∈ Icc (0 : ℝ) 1) →
      Built (univ : Set ℝ) fun l t => copX t (u l) (w l) := fun u w hu hw =>
    ((hX u w).log univ_oc isOpen_univ fun l t _ => (lowX_pos t (hu l) (hw l)).ne').neg.quot univ_oc isOpen_univ v
      (fun l t _ => (an _ _ t (hu l) (hw l)).2.2) (fun _ => ⟨1, mem_univ _, one_ne_zero⟩) fun l t _ => by
        have := sub_smul_dslope (fun t => Real.log (lowX t (u l) (w l))) 0 t
        have z : lowX 0 (u l) (w l) = 1 := by simp [lowX]
        rw [z, Real.log_one, sub_zero, sub_zero, smul_eq_mul] at this
        rw [copX, ← this]; ring
  have ia : ∀ {a b : ℝ}, 0 ≤ a ∧ a < b ∧ b ≤ 1 → a ∈ Icc (0 : ℝ) 1 := fun h => ⟨h.1, h.2.1.le.trans h.2.2⟩
  have ib : ∀ {a b : ℝ}, 0 ≤ a ∧ a < b ∧ b ≤ 1 → b ∈ Icc (0 : ℝ) 1 := fun h => ⟨h.1.trans h.2.1.le, h.2.2⟩
  have oc : ∀ {u : ℝ}, u ∈ Ioo (0 : ℝ) 1 → u ∈ Icc (0 : ℝ) 1 := fun h => ⟨h.1.le, h.2.le⟩
  have g0 : ∀ u v, givX 0 u v = v := fun u v => by simp [givX, ex_zero, lowX]
  have d0 : ∀ u v, denX 0 u v = 1 := fun u v => by simp [denX, ex_zero, lowX]
  refine sides (fun u w hu hw => (hd u w (fun l => oc (hu l)) fun l => oc (hw l)).congr fun l t _ => ?_)
    (fun u a b hu h => ((hg u b (fun l => oc (hu l)) fun l => ib (h l)).sub (hg u a (fun l => oc (hu l)) fun l => ia (h l))).congr
      fun l t _ => ?_)
    (fun u a b hu h => ((hg u b (fun l => oc (hu l)) fun l => ib (h l)).sub (hg u a (fun l => oc (hu l)) fun l => ia (h l))).congr
      fun l t _ => ?_)
    (fun a b a' b' h h' => (((hc b b' (fun l => ib (h l)) fun l => ib (h' l)).sub (hc b a' (fun l => ib (h l)) fun l => ia (h' l))).sub
      ((hc a b' (fun l => ia (h l)) fun l => ib (h' l)).sub (hc a a' (fun l => ia (h l)) fun l => ia (h' l)))).congr
      fun l t _ => ?_) s q hs hq <;> rcases eq_or_ne t 0 with rfl | k
  · simp [CopulasFrankTwo.like, width, d0]
  · rw [like_off k]; exact den_X k (oc (hu l)) (oc (hw l))
  · simp [CopulasFrankTwo.like, width, g0]
  · rw [like_off k, off, giv_X k (oc (hu l)) (ib (h l)), giv_X k (oc (hu l)) (ia (h l))]
  · simp [CopulasFrankTwo.like, width, g0]
  · rw [like_off k, off, giv_X k (oc (hu l)) (ib (h l)), giv_X k (oc (hu l)) (ia (h l))]
  · simp only [CopulasFrankTwo.like, width, ite_true, copX_zero]; ring
  · rw [like_off k, off, cop_X k (ib (h l)) (ib (h' l)), cop_X k (ib (h l)) (ia (h' l)), cop_X k (ia (h l)) (ib (h' l)),
      cop_X k (ia (h l)) (ia (h' l))]

lemma frank_like_pos (t : ℝ) {s q : Side} (hs : s.Legal) (hq : q.Legal) : 0 < CopulasFrankTwo.like t s q := by
  rcases le_total 0 t with h | h
  · rw [like_right h hs hq]; exact (CopulasRows.frank_family.good t h).like_pos (told_legal hs hq)
  · have e := like_turned (t := -t) (by linarith) hs hq
    rw [neg_neg] at e
    have h' : 0 ≤ -t := by linarith
    rw [e, like_right h' hs (turn_legal hq)]
    exact (CopulasRows.frank_family.good (-t) h').like_pos (told_legal hs (turn_legal hq))

/-- **Theorem 3** of copulas.rst, the Frank of two series over all `θ`, windows included. -/
theorem frank_two_count (K : ℕ) : ∃ N : ℕ, ∀ rows : List FRow, rows.length ≤ K → (∀ r ∈ rows, r.Legal) →
    FewPeaks univ (fLik rows) N := by
  let D := {rows : List FRow // rows.length ≤ K ∧ ∀ r ∈ rows, r.Legal}
  have h0 : FRow.Legal ⟨⟨.range 0 1, .range 0 1, 1⟩, (0, 1), (0, 1)⟩ := by
    refine ⟨⟨?_, ?_, one_pos⟩, ?_, ?_⟩ <;> (simp only [Side.Legal]; norm_num)
  have all : Built (L := D) univ fun l t => fLik l.1 t := by
    refine Built.list_sum (P := FRow.Legal) h0 (φ := fun t q => q.pair.n * Real.log (CopulasFrankTwo.like t q.pair.one q.pair.two
      / CopulasFrankTwo.like t (.range q.a.1 q.a.2) (.range q.b.1 q.b.2))) (fun r hr => ?_) K (fun l : D => l.1) fun l => l.2
    have a := frank_built (fun l => (r l).pair.one) (fun l => (r l).pair.two) (fun l => (hr l).1.1) fun l => (hr l).1.2.1
    have b := frank_built (fun l => Side.range (r l).a.1 (r l).a.2) (fun l => Side.range (r l).b.1 (r l).b.2)
      (fun l => (hr l).2.1) fun l => (hr l).2.2
    have a0 := fun l t => frank_like_pos t (hr l).1.1 (hr l).1.2.1
    have b0 := fun l t => frank_like_pos t (hr l).2.1 (hr l).2.2
    exact (Built.const fun l => (r l).pair.n).mul ((a.div b fun l t _ => (b0 l t).ne').log univ_oc isOpen_univ fun l t _ =>
      (div_pos (a0 l t) (b0 l t)).ne')
  obtain ⟨N, hN⟩ := all.peaks univ_oc isOpen_univ
  refine ⟨N, fun rows hK hr => (hN ⟨rows, hK, hr⟩).imp id fun k S hS => k S fun t ht => ⟨mem_univ _, ?_⟩⟩
  exact isLocalMaxOn_univ_iff.mp (hS t ht).2

end Surpyval.CopulasCount

#print axioms Surpyval.CopulasCount.frank_two_count
