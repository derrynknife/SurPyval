import SurpyvalProofs.GammaBetaGompertzInvGaussExists

/-!
# Theorem 4: the best answer of an InverseGaussian

`docs/proofs/gamma_beta_gompertz.rst`, Theorem 4 (i) to (iv), on any rows of which no age explains every one.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaBetaGompertzInvGaussBest

open DirectSpacingsLaw DirectSpacingsFit GammaBetaGompertzPassage GammaBetaGompertzPassageLower GammaBetaGompertzPassageBends GammaBetaGompertzPassageRange GammaBetaGompertzInvGauss GammaBetaGompertzInvGaussEdge GammaBetaGompertzInvGaussExists

variable {v h x : ℝ} {rows : List Row}

/-- A best answer: an InverseGaussian that no other is above. -/
def IsBestIG (rows : List Row) (mu lam : ℝ) : Prop := 0 < mu ∧ 0 < lam ∧ ∀ m l, 0 < m → 0 < l → igLogLik rows m l ≤ igLogLik rows mu lam

/-- The same in `v` and `h`. -/
lemma best_iff (h : ∀ row ∈ rows, row.Plain) : (∃ mu lam, IsBestIG rows mu lam) ↔ ∃ v k, 0 < v ∧ 0 < k ∧ ∀ v' k', 0 < v' → 0 < k' → pasLik rows v' k' ≤ pasLik rows v k := by
  have pair : ∀ {m l : ℝ}, 0 < m → 0 < l → igLogLik rows m l = pasLik rows (√l / m) √l := fun {m l} hm hl => by
    have s := sqrt_pos.2 hl
    have e1 : √l / (√l / m) = m := by field_simp
    rw [← ig_lik h (div_pos s hm) s, sq_sqrt hl.le, e1]
  constructor
  · rintro ⟨m, l, hm, hl, hb⟩
    refine ⟨√l / m, √l, div_pos (sqrt_pos.2 hl) hm, sqrt_pos.2 hl, fun v k hv hk => ?_⟩
    rw [← pair hm hl, ← ig_lik h hv hk]; exact hb _ _ (div_pos hk hv) (pow_pos hk 2)
  · rintro ⟨v, k, hv, hk, hb⟩
    refine ⟨k / v, k ^ 2, div_pos hk hv, pow_pos hk 2, fun m l hm hl => ?_⟩
    rw [ig_lik h hv hk, pair hm hl]; exact hb _ _ (div_pos (sqrt_pos.2 hl) hm) (sqrt_pos.2 hl)

/-! ## Off the edge -/

/-- How the chance to have passed moves with the drift and the level, for any drift. -/
lemma pas_along (hx : 0 < x) {p q : ℝ → ℝ} {a b t : ℝ} (hp : HasDerivAt p a t) (hq : HasDerivAt q b t) :
    HasDerivAt (fun t => pas (p t) (q t) x) (2 * (a * q t + p t * b) * turned (p t) (q t) x - 2 * normal.phi (lo (p t) (q t) x) * (b / √x)) t := by
  have s := sqrt_pos.2 hx
  set E := normal.phi (lo (p t) (q t) x) with hE
  have dlo : HasDerivAt (fun t => lo (p t) (q t) x) ((b - a * x) / √x) t := (hq.sub (hp.mul_const x)).div_const _
  have dhi : HasDerivAt (fun t => hi (p t) (q t) x) ((b + a * x) / √x) t := (hq.add (hp.mul_const x)).div_const _
  have dd : HasDerivAt (fun t => direct (p t) (q t) x) (-(E * ((b - a * x) / √x))) t := ((hasDerivAt_S _).comp t dlo).congr_deriv (by ring)
  have dt : HasDerivAt (fun t => turned (p t) (q t) x) (2 * (a * q t + p t * b) * turned (p t) (q t) x - E * ((b + a * x) / √x)) t := by
    have h1 : HasDerivAt (fun t => exp (2 * p t * q t)) (exp (2 * p t * q t) * (2 * a * q t + 2 * p t * b)) t := ((hp.const_mul 2).mul hq).exp
    refine (h1.mul ((hasDerivAt_S _).comp t dhi)).congr_deriv ?_
    rw [hE, ← reflect hx]; unfold turned; simp only [Function.comp]; ring
  exact (dd.add dt).congr_deriv (by field_simp; ring)

/-- The slope of a row from a point of the edge, along `(a, b)`: `a h` times what it adds to the rise, and `b` times its slope along the edge. -/
lemma row_from_edge {row : Row} (hr : row.Plain) (hh : 0 < h) : ∃ W, ∀ a b : ℝ, HasDerivAt (fun t : ℝ => part row (0 + t * a) (h + t * b)) (a * (h * riseOf row h) + b * W) 0 := by
  have line : ∀ c d : ℝ, HasDerivAt (fun t : ℝ => c + t * d) d 0 := fun c d => by simpa using ((hasDerivAt_id (0 : ℝ)).mul_const d).const_add c
  have h0 : h + 0 * (0 : ℝ) = h := by ring
  -- an end `e`: its slope is `a h` times its chance, and `b` times a number
  have ends : ∀ e : WithTop ℝ, ∃ W, ∀ a b : ℝ, HasDerivAt (fun t : ℝ => cum e (0 + t * a) (h + t * b)) (a * (h * (if e = ⊤ then 0 else cum e 0 h)) + b * W) 0 := fun e => by
    induction e with
    | top => exact ⟨0, fun a b => (hasDerivAt_const (0 : ℝ) (1 : ℝ)).congr_deriv (by simp)⟩
    | coe x =>
      rcases le_or_gt x 0 with hx | hx
      · refine ⟨0, fun a b => ?_⟩
        have e1 : ∀ v h, cum (x : WithTop ℝ) v h = 0 := fun v h => ite_eq_left hx
        simp only [e1]; exact (hasDerivAt_const (0 : ℝ) (0 : ℝ)).congr_deriv (by simp)
      · refine ⟨-(2 * normal.phi (lo 0 h x) * (1 / √x)), fun a b => ?_⟩
        simp only [cum_age hx]
        refine (pas_along hx (line 0 a) (line h b)).congr_deriv ?_
        simp only [zero_mul, add_zero, zero_add, (edge_pas h x).2, WithTop.coe_ne_top, ite_false]; ring
  by_cases hx : ∃ x, row.seen = .failedAt x
  · obtain ⟨x, hx⟩ := hx
    obtain ⟨⟨-, hl0, hl⟩, -, -⟩ := hr
    obtain ⟨seen, l, r, n⟩ := row
    simp only at hx; subst hx
    have x0 : 0 < x := lt_of_le_of_lt hl0 hl.1
    refine ⟨1 / h - h / x, fun a b => ?_⟩
    have near : (fun t : ℝ => part ⟨.failedAt x, l, r, n⟩ (0 + t * a) (h + t * b)) =ᶠ[𝓝 0] fun t => log (h + t * b) - ((h + t * b) - (0 + t * a) * x) ^ 2 / (2 * x) - (log (x * √x) + log (√(2 * π))) := by
      filter_upwards [(line h b).continuousAt.eventually (lt_mem_nhds (show (0 : ℝ) < h + 0 * b by rw [zero_mul, add_zero]; exact hh))] with t ht
      exact exact_form ht x0
    have h1 : h + 0 * b ≠ 0 := by rw [zero_mul, add_zero]; exact hh.ne'
    refine ((((line h b).log h1).sub ((((line h b).sub ((line 0 a).mul_const x)).pow 2).div_const (2 * x))).sub_const _).congr_of_eventuallyEq near |>.congr_deriv ?_
    have hh' := hh.ne'
    simp only [Pi.sub_apply, riseOf, zero_mul, add_zero, zero_add, sub_zero, mul_one]; push_cast; field_simp; ring
  · push Not at hx
    obtain ⟨h1, h2, h3, h4⟩ := ends_of hr hx
    obtain ⟨c1, c2, c3⟩ := cum_range (v := 0) hh h1 h2
    obtain ⟨W1, d1⟩ := ends (highEnd row)
    obtain ⟨W2, d2⟩ := ends (lowEnd row)
    have pos := sub_pos.2 c2
    refine ⟨(W1 - W2) / (cum (highEnd row) 0 h - cum (lowEnd row) 0 h), fun a b => ?_⟩
    simp only [part_range hx]
    have e0 : cum (highEnd row) (0 + 0 * a) (h + 0 * b) - cum (lowEnd row) (0 + 0 * a) (h + 0 * b) = cum (highEnd row) 0 h - cum (lowEnd row) 0 h := by simp only [zero_mul, add_zero]
    refine (((d1 a b).sub (d2 a b)).log (by rw [Pi.sub_apply, e0]; exact pos.ne')).congr_deriv ?_
    rw [Pi.sub_apply, e0]
    have pos' := pos.ne'
    have low : ((lowEnd row : ℝ) : WithTop ℝ) ≠ ⊤ := WithTop.coe_ne_top
    rw [ite_eq_right low]
    by_cases ht : highEnd row = ⊤
    · have hs : row.seen = .running (lowEnd row) := by_contra fun hc => absurd (h3 hc) (by rw [ht]; exact lt_irrefl _)
      have p0 := h4 ⟨_, hs⟩
      have e1 : riseOf row h = -(pas 0 h (lowEnd row) / (1 - pas 0 h (lowEnd row))) := by unfold riseOf; rw [hs]
      rw [ht] at pos' ⊢
      rw [cum_top, cum_age p0] at pos' ⊢
      rw [e1, ite_eq_left rfl]; field_simp; ring
    · have e1 : riseOf row h = 1 := by
        unfold riseOf; split
        · next y hy => exact absurd (by unfold highEnd; rw [hy]) ht
        · rfl
      rw [e1, ite_eq_right ht]; field_simp; ring

/-- The slope of the log-likelihood from a point of the edge. -/
lemma lik_from_edge (hr : ∀ row ∈ rows, row.Plain) (hh : 0 < h) : ∃ W, ∀ a b : ℝ, HasDerivAt (fun t : ℝ => pasLik rows (0 + t * a) (h + t * b)) (a * (h * rise rows h) + b * W) 0 := by
  induction rows with
  | nil => exact ⟨0, fun a b => by simpa [pasLik, rise] using hasDerivAt_const (0 : ℝ) (0 : ℝ)⟩
  | cons row rows ih =>
    obtain ⟨W, hW⟩ := ih fun r hr' => hr r (List.mem_cons_of_mem _ hr')
    obtain ⟨w, hw⟩ := row_from_edge (hr row List.mem_cons_self) hh
    refine ⟨row.n * w + W, fun a b => ?_⟩
    have := ((hw a b).const_mul row.n).add (hW a b)
    refine (this.congr_deriv ?_).congr_of_eventuallyEq (Eventually.of_forall fun t => by simp [pasLik])
    simp only [rise, List.map_cons, List.sum_cons]; ring

/-- What is concave inside is concave with the edge. -/
lemma concave_edge {f : ℝ → ℝ} (cont : ContinuousOn f (Ici 0)) (conc : ConcaveOn ℝ (Ioi 0) f) : ConcaveOn ℝ (Ici 0) f := by
  refine ⟨convex_Ici 0, fun x hx y hy a b ha hb hab => ?_⟩
  have hx : 0 ≤ x := hx
  have hy : 0 ≤ y := hy
  have lim : ∀ z : ℝ, 0 ≤ z → Tendsto (fun ε : ℝ => f (z + ε)) (𝓝[>] 0) (𝓝 (f z)) := fun z hz => by
    refine (cont z hz).tendsto.comp (tendsto_nhdsWithin_iff.2 ⟨?_, ?_⟩)
    · have : Continuous fun ε : ℝ => z + ε := by fun_prop
      simpa using (this.tendsto 0).mono_left nhdsWithin_le_nhds
    · filter_upwards [self_mem_nhdsWithin] with ε hε
      have hε : 0 < ε := hε
      exact mem_Ici.2 (by linarith)
  have hz : 0 ≤ a • x + b • y := by simp only [smul_eq_mul]; positivity
  refine le_of_tendsto_of_tendsto (((lim x hx).const_smul a).add ((lim y hy).const_smul b)) (lim _ hz) ?_
  filter_upwards [self_mem_nhdsWithin] with ε hε
  have hε : 0 < ε := hε
  have := conc.2 (mem_Ioi.2 (by linarith : 0 < x + ε)) (mem_Ioi.2 (by linarith : 0 < y + ε)) ha hb hab
  have e : a • (x + ε) + b • (y + ε) = a • x + b • y + ε := by simp only [smul_eq_mul]; linear_combination ε * hab
  rwa [e] at this

/-- Every row is concave in the drift, from 0 on. -/
lemma row_drift {row : Row} (hr : row.Plain) (hh : 0 < h) : ConcaveOn ℝ (Ici 0) fun v => part row v h := by
  have cont : ContinuousOn (fun v => part row v h) (Ici 0) := (part_cont hr).comp (f := fun v : ℝ => (v, h)) (by fun_prop) fun v _ => hh
  refine concave_edge cont ?_
  by_cases hx : ∃ x, row.seen = .failedAt x
  · have st := (part_followed hr (.inl hx)).1
    refine ⟨convex_Ioi 0, fun v _ w _ a b ha hb hab => ?_⟩
    have := st.2 (show ((v, h) : ℝ × ℝ) ∈ {p : ℝ × ℝ | 0 < p.2} from hh) (show ((w, h) : ℝ × ℝ) ∈ {p : ℝ × ℝ | 0 < p.2} from hh) ha hb hab
    have e : a • ((v, h) : ℝ × ℝ) + b • (w, h) = (a • v + b • w, h) := by
      ext1
      · simp
      · simp only [Prod.snd_add, Prod.smul_snd, smul_eq_mul]; rw [← add_mul, hab, one_mul]
    rwa [e] at this
  · push Not at hx
    obtain ⟨h1, h2, -⟩ := ends_of hr hx
    obtain ⟨Lv, Lh, H⟩ := range_second_slopes h1 h2
    have := GeneralBest.concaveOn_of_derivs (f := fun v => log (rangeChance (lowEnd row) (highEnd row) v h)) (f' := fun v => Lv v h) (f'' := fun v => if hv : 0 < v then (H v h hv hh).2.2.1.choose else 0) (convex_Ioi 0) fun v hv => by
      have hv : 0 < v := hv
      obtain ⟨g1, -, g3, -⟩ := H v h hv hh
      rw [dite_eq_left hv]
      exact ⟨g1, (H v h hv hh).2.2.1.choose_spec.2, (H v h hv hh).2.2.1.choose_spec.1⟩
    exact this.congr fun v hv => by
      change log (rangeChance (lowEnd row) (highEnd row) v h) = part row v h
      rw [range_chance hv hh h1 h2, part_range hx]

lemma lik_drift (hr : ∀ row ∈ rows, row.Plain) (hh : 0 < h) : ConcaveOn ℝ (Ici 0) fun v => pasLik rows v h := by
  induction rows with
  | nil => simpa [pasLik] using concaveOn_const (0 : ℝ) (convex_Ici (0 : ℝ))
  | cons row rows ih =>
    have h1 := hr row List.mem_cons_self
    exact (((row_drift h1 hh).smul h1.1.1.le).add (ih fun r hr' => hr r (List.mem_cons_of_mem _ hr'))).congr fun v _ => by simp [pasLik]

/-- A highest point of the half plane. -/
lemma top_point {f : ℝ × ℝ → ℝ} {c : ℝ} (K : IsCompact {p | p ∈ Half ∧ c ≤ f p}) (cont : ContinuousOn f {p | 0 < p.2}) {p : ℝ × ℝ} (hp : p ∈ {p | p ∈ Half ∧ c ≤ f p}) : ∃ z, (z ∈ Half ∧ c ≤ f z) ∧ ∀ q ∈ Half, f q ≤ f z := by
  obtain ⟨z, hz, hmax⟩ := K.exists_isMaxOn ⟨p, hp⟩ (cont.mono fun p hp => hp.1.2)
  refine ⟨z, hz, fun q hq => ?_⟩
  by_cases h : c ≤ f q
  · exact hmax ⟨hq, h⟩
  · exact (not_le.1 h).le.trans hz.2

/-- The edge is a limit of the inside. -/
lemma edge_limit {f : ℝ × ℝ → ℝ} (cont : ContinuousOn f {p | 0 < p.2}) (hh : 0 < h) : Tendsto (fun v => f (v, h)) (𝓝[>] 0) (𝓝 (f (0, h))) := by
  have h1 := cont.continuousAt ((isOpen_lt continuous_const continuous_snd).mem_nhds (show ((0, h) : ℝ × ℝ) ∈ {p : ℝ × ℝ | (0 : ℝ) < p.2} from hh))
  have h2 : Tendsto (fun v : ℝ => ((v, h) : ℝ × ℝ)) (𝓝[>] 0) (𝓝 (0, h)) := ((by fun_prop : Continuous fun v : ℝ => ((v, h) : ℝ × ℝ)).tendsto 0).mono_left nhdsWithin_le_nhds
  exact h1.tendsto.comp h2

/-- `L(v, h) ≤ V(h) + v h rise(h)`. -/
theorem below_edge (hr : ∀ row ∈ rows, row.Plain) (hv : 0 ≤ v) (hh : 0 < h) : pasLik rows v h ≤ edgeLik rows h + v * (h * rise rows h) := by
  obtain ⟨W, hW⟩ := lik_from_edge hr hh
  have d := hW v 0
  simp only [mul_zero, add_zero, zero_mul] at d
  exact GeneralBest.le_tangent (lik_drift hr hh) (mem_Ici.2 le_rfl) (mem_Ici.2 hv) (d.congr_of_eventuallyEq (Eventually.of_forall fun t => by simp))

/-- `rise(h)` rises with `h`. -/
lemma rise_mono (hr : ∀ row ∈ rows, row.Plain) {k k' : ℝ} (hk : 0 < k) (hkk : k ≤ k') : rise rows k ≤ rise rows k' := by
  refine List.sum_le_sum fun row hrow => mul_le_mul_of_nonneg_left ?_ (hr row hrow).1.1.le
  obtain ⟨-, -, hs⟩ := hr row hrow
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | running x =>
    have x0 : 0 < x := hs x rfl
    have hk' : 0 < k' := hk.trans_le hkk
    have a1 := pas_below (v := 0) hk x0
    have a2 := pas_below (v := 0) hk' x0
    have mono : pas 0 k' x ≤ pas 0 k x := by
      rw [(edge_pas k' x).1, (edge_pas k x).1]
      have anti : Antitone normal.S := antitone_of_deriv_nonpos (fun w => (hasDerivAt_S w).differentiableAt) fun w => by rw [(hasDerivAt_S w).deriv]; linarith [normal.phi_pos w]
      have := anti (div_le_div_of_nonneg_right hkk (sqrt_nonneg x)); linarith
    change -(pas 0 k x / (1 - pas 0 k x)) ≤ -(pas 0 k' x / (1 - pas 0 k' x))
    rw [neg_le_neg_iff, div_le_div_iff₀ (by linarith) (by linarith)]; nlinarith
  | _ => exact le_rfl

/-! ## Theorem 4 -/

/-- **Theorem 4 (i)** of gamma_beta_gompertz.rst: with `h₀` the top of `V`, there is a best answer exactly if some member has `L ≥ V(h₀)`. -/
theorem invgauss_best_iff (hr : ∀ row ∈ rows, row.Plain) (hno : ¬OneAgeExplains rows) {h0 : ℝ} (h0p : 0 < h0) (top : ∀ k, 0 < k → k ≠ h0 → edgeLik rows k < edgeLik rows h0) :
    (∃ mu lam, IsBestIG rows mu lam) ↔ ∃ mu lam, 0 < mu ∧ 0 < lam ∧ edgeLik rows h0 ≤ igLogLik rows mu lam := by
  have le_top : ∀ k, 0 < k → edgeLik rows k ≤ edgeLik rows h0 := fun k hk => by
    by_cases h : k = h0
    · rw [h]
    · exact (top k hk h).le
  constructor
  · rintro ⟨m, l, hm, hl, hb⟩
    refine ⟨m, l, hm, hl, ?_⟩
    -- the edge is a limit of members
    have lim : Tendsto (fun v => pasLik rows v h0) (𝓝[>] 0) (𝓝 (edgeLik rows h0)) := by
      have key := edge_limit (pasLik_cont hr) h0p
      exact key
    refine le_of_tendsto lim ?_
    filter_upwards [self_mem_nhdsWithin] with v hv
    rw [← ig_lik hr hv h0p]; exact hb _ _ (div_pos h0p hv) (pow_pos h0p 2)
  · rintro ⟨m, l, hm, hl, hge⟩
    rw [best_iff hr]
    have s := sqrt_pos.2 hl
    have e : igLogLik rows m l = pasLik rows (√l / m) √l := by
      have e1 : √l / (√l / m) = m := by field_simp
      rw [← ig_lik hr (div_pos s hm) s, sq_sqrt hl.le, e1]
    rw [e] at hge
    set c := pasLik rows (√l / m) √l with hc
    have inn : ((√l / m, √l) : ℝ × ℝ) ∈ {p : ℝ × ℝ | p ∈ Half ∧ c ≤ pasLik rows p.1 p.2} := ⟨⟨(div_pos s hm).le, s⟩, le_rfl⟩
    have key := top_point (half_compact hr hno c) (pasLik_cont hr) inn
    obtain ⟨z, hz, hmax⟩ := key
    have all : ∀ v k, 0 < v → 0 < k → pasLik rows v k ≤ pasLik rows z.1 z.2 := fun v k hv hk => hmax (v, k) ⟨hv.le, hk⟩
    rcases eq_or_lt_of_le hz.1.1 with h | h
    · refine ⟨√l / m, √l, div_pos s hm, s, fun v k hv hk => (all v k hv hk).trans ?_⟩
      have : pasLik rows z.1 z.2 = edgeLik rows z.2 := by rw [← h]; rfl
      rw [this]; exact (le_top _ hz.1.2).trans hge
    · exact ⟨z.1, z.2, h, hz.1.2, all⟩

/-- **Theorem 4 (ii)** of gamma_beta_gompertz.rst: so there is a best answer if `rise(h₀) > 0`, and always if no unit is still running. -/
theorem invgauss_rising (hr : ∀ row ∈ rows, row.Plain) (hno : ¬OneAgeExplains rows) {h0 : ℝ} (h0p : 0 < h0) (top : ∀ k, 0 < k → k ≠ h0 → edgeLik rows k < edgeLik rows h0) :
    (0 < rise rows h0 → ∃ mu lam, IsBestIG rows mu lam) ∧ ((∀ row ∈ rows, ∀ x, row.seen ≠ .running x) → 0 < rise rows h0 ∧ ∃ mu lam, IsBestIG rows mu lam) := by
  have one : 0 < rise rows h0 → ∃ mu lam, IsBestIG rows mu lam := fun hp => by
    rw [invgauss_best_iff hr hno h0p top]
    obtain ⟨W, hW⟩ := lik_from_edge hr h0p
    have d := hW 1 0
    simp only [mul_one, mul_zero, zero_mul, add_zero, zero_add, one_mul] at d
    have h1 := (hasDerivAt_iff_tendsto_slope.1 d).mono_left (nhdsWithin_mono (0 : ℝ) (fun x (hx : x ∈ Ioi (0 : ℝ)) => (ne_of_gt hx : x ≠ 0)))
    obtain ⟨v, h2, hv⟩ := ((h1.eventually (lt_mem_nhds (mul_pos h0p hp))).and self_mem_nhdsWithin).exists
    have hv : 0 < v := hv
    rw [slope_def_field, sub_zero] at h2
    have h3 := (div_pos_iff_of_pos_right hv).1 h2
    refine ⟨h0 / v, h0 ^ 2, div_pos h0p hv, pow_pos h0p 2, ?_⟩
    rw [ig_lik hr hv h0p]
    have : edgeLik rows h0 = pasLik rows 0 h0 := rfl
    linarith
  refine ⟨one, fun hn => ?_⟩
  have hp : 0 < rise rows h0 := by
    obtain ⟨A, hA, -⟩ := crossed hr hno
    refine List.sum_pos _ (fun w hw => ?_) (by simpa using List.ne_nil_of_mem hA)
    obtain ⟨row, hrow, rfl⟩ := List.mem_map.1 hw
    have : riseOf row h0 = 1 := by
      unfold riseOf; split
      · next y hy => exact absurd hy (hn row hrow y)
      · rfl
    rw [this, mul_one]; exact (hr row hrow).1.1
  exact ⟨hp, one hp⟩

/-- **Theorem 4 (iii)** of gamma_beta_gompertz.rst: with exact failures and running units alone there is a best answer exactly if `rise(h₀) > 0`. -/
theorem invgauss_followed_iff (hr : ∀ row ∈ rows, row.Plain ∧ Followed row) (hno : ¬OneAgeExplains rows) {h0 : ℝ} (h0p : 0 < h0) (top : ∀ k, 0 < k → k ≠ h0 → edgeLik rows k < edgeLik rows h0) :
    (∃ mu lam, IsBestIG rows mu lam) ↔ 0 < rise rows h0 := by
  have plain : ∀ row ∈ rows, row.Plain := fun row hrow => (hr row hrow).1
  refine ⟨fun hb => ?_, (invgauss_rising plain hno h0p top).1⟩
  by_contra hc
  rw [not_lt] at hc
  obtain ⟨-, -, B, hB, q, hq, -⟩ := crossed plain hno
  have exact_one : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x := by
    refine ⟨B, hB, ?_⟩
    rcases (hr B hB).2 with h | ⟨x, hx⟩
    · exact h
    · exfalso; unfold highEnd at hq; rw [hx] at hq; exact absurd hq (by simp)
  have strict := followed_strict hr exact_one
  obtain ⟨W, hW⟩ := lik_from_edge plain h0p
  -- along the edge the slope is 0
  have W0 : W = 0 := by
    have d := hW 0 1
    simp only [mul_one, mul_zero, zero_mul, add_zero, zero_add, one_mul] at d
    refine (IsLocalMax.hasDerivAt_eq_zero ?_ d)
    filter_upwards [(by fun_prop : ContinuousAt (fun t : ℝ => h0 + t) 0).eventually (lt_mem_nhds (show (0 : ℝ) < h0 + 0 by rw [add_zero]; exact h0p))] with t ht
    rw [add_zero]
    by_cases h : h0 + t = h0
    · rw [h]
    · exact (top _ ht h).le
  -- so no point of the half plane is above `V(h₀)`
  have below : ∀ p : ℝ × ℝ, p ∈ Half → pasLik rows p.1 p.2 ≤ edgeLik rows h0 := fun p hp => by
    have d := hW p.1 (p.2 - h0)
    rw [W0, mul_zero, add_zero] at d
    have := GeneralBest.le_tangent (f := fun p : ℝ × ℝ => pasLik rows p.1 p.2) (x := ((0, h0) : ℝ × ℝ)) (y := p) strict.concaveOn h0p hp.2 (d.congr_of_eventuallyEq (Eventually.of_forall fun t => by simp))
    have h1 := mul_nonpos_of_nonneg_of_nonpos hp.1 (mul_nonpos_of_nonneg_of_nonpos h0p.le hc)
    simp only at this; change _ ≤ pasLik rows 0 h0; linarith
  obtain ⟨m, l, hm, hl, hge⟩ := (invgauss_best_iff plain hno h0p top).1 hb
  have s := sqrt_pos.2 hl
  have e : igLogLik rows m l = pasLik rows (√l / m) √l := by
    have e1 : √l / (√l / m) = m := by field_simp
    rw [← ig_lik plain (div_pos s hm) s, sq_sqrt hl.le, e1]
  rw [e] at hge
  have v0 := div_pos s hm
  -- halfway to it from the edge would be above
  have mid := strict.2 (show ((0, h0) : ℝ × ℝ) ∈ {p : ℝ × ℝ | 0 < p.2} from h0p) (show ((√l / m, √l) : ℝ × ℝ) ∈ {p : ℝ × ℝ | 0 < p.2} from s) (fun hc => v0.ne (congrArg Prod.fst hc)) (show (0 : ℝ) < 1 / 2 by norm_num) (show (0 : ℝ) < 1 / 2 by norm_num) (by norm_num)
  have h2 := below ((1 / 2 : ℝ) • ((0, h0) : ℝ × ℝ) + (1 / 2 : ℝ) • (√l / m, √l)) (half_convex ⟨le_rfl, h0p⟩ ⟨v0.le, s⟩ (by norm_num) (by norm_num) (by norm_num))
  have h3 : edgeLik rows h0 = pasLik rows 0 h0 := rfl
  simp only [smul_eq_mul] at mid
  linarith

/-- **Theorem 4 (iv)** of gamma_beta_gompertz.rst: if `rise(h₀) ≤ 0`, no member with `h ≤ h₀`, that is `λ ≤ h₀²`, is above `V(h₀)`. -/
theorem invgauss_below (hr : ∀ row ∈ rows, row.Plain) {h0 : ℝ} (top : ∀ k, 0 < k → k ≠ h0 → edgeLik rows k < edgeLik rows h0) (hc : rise rows h0 ≤ 0) {mu lam : ℝ} (hm : 0 < mu) (hl : 0 < lam) (hle : √lam ≤ h0) : igLogLik rows mu lam ≤ edgeLik rows h0 := by
  have s := sqrt_pos.2 hl
  have e : igLogLik rows mu lam = pasLik rows (√lam / mu) √lam := by
    have e1 : √lam / (√lam / mu) = mu := by field_simp
    rw [← ig_lik hr (div_pos s hm) s, sq_sqrt hl.le, e1]
  have h1 := below_edge hr (div_pos s hm).le s
  have h2 := (rise_mono hr s hle).trans hc
  have h3 := mul_nonpos_of_nonneg_of_nonpos (div_pos s hm).le (mul_nonpos_of_nonneg_of_nonpos s.le h2)
  have h4 : edgeLik rows √lam ≤ edgeLik rows h0 := by
    by_cases h : √lam = h0
    · rw [h]
    · exact (top _ s h).le
  rw [e]; linarith

end Surpyval.GammaBetaGompertzInvGaussBest

#print axioms Surpyval.GammaBetaGompertzInvGaussBest.invgauss_best_iff
#print axioms Surpyval.GammaBetaGompertzInvGaussBest.invgauss_rising
#print axioms Surpyval.GammaBetaGompertzInvGaussBest.invgauss_followed_iff
#print axioms Surpyval.GammaBetaGompertzInvGaussBest.invgauss_below
#print axioms Surpyval.GammaBetaGompertzInvGaussExists.edge_top
