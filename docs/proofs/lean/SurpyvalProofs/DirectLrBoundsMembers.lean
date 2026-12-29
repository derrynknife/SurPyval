import SurpyvalProofs.DirectLrBoundsLaw

/-!
# The log-likelihood of `direct_lr_bounds.rst`, and the members that a bound allows

Lemma 1, Lemma 1a and Theorem 1. The unknowns are a point `x` of a space `E` of finitely many dimensions, on which one
over the scale, `b`, and each unit's standard value `η` are linear with a constant added. With all of `(b, a, g)` free
`E` is the space of these, and with parameters held it is the flat that they leave (`PageRow.on`), so Lemma 1a is the same
theorem. The last two theorems say it in the page's own words.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.DirectLrBoundsMembers

open DirectLrBoundsLaw

/-- What is known of a unit. -/
inductive Known where
  /-- it failed at a known time -/
  | failed
  /-- it was still running -/
  | running
  /-- it was found failed -/
  | found
  /-- it failed between `y` and `y + τ` -/
  | between (τ : ℝ)

variable {E E' : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [NormedAddCommGroup E'] [NormedSpace ℝ E']

/-- `n` units of which the same is known, with their standard value. -/
structure Obs (E : Type*) [NormedAddCommGroup E] [NormedSpace ℝ E] where
  known : Known
  eta : E →ᵃ[ℝ] ℝ
  n : ℝ

/-- A count above 0, and two times that differ. -/
def Obs.Legal (o : Obs E) : Prop :=
  0 < o.n ∧ match o.known with
    | .between τ => 0 < τ
    | _ => True

/-- The unit is known to have failed at a time, or between two. -/
def Obs.Ended (o : Obs E) : Prop :=
  match o.known with
    | .failed => True
    | .between _ => True
    | _ => False

/-- The log of the chance (or of the density) of what is known, at the standard value `e` and one over the scale `b`. -/
noncomputable def term (L : Law) (k : Known) (e b : ℝ) : ℝ :=
  match k with
    | .failed => log (L.f e) + log b
    | .running => log (L.S e)
    | .found => log (L.F e)
    | .between τ => log (L.F (e + b * τ) - L.F e)

/-- The log-likelihood. -/
noncomputable def lik (L : Law) (b : E →ᵃ[ℝ] ℝ) (obs : List (Obs E)) (x : E) : ℝ :=
  (obs.map fun o => o.n * term L o.known (o.eta x) (b x)).sum

/-- The points with one over the scale above 0. -/
def Half (b : E →ᵃ[ℝ] ℝ) : Set E := {x | 0 < b x}

lemma convex_half (b : E →ᵃ[ℝ] ℝ) : Convex ℝ (Half b) := (convex_Ioi (0 : ℝ)).affine_preimage b

/-! ## Lemma 1 -/

lemma term_concave (L : Law) (k : Known) (hk : ∀ τ, k = .between τ → 0 < τ) (eta b : E →ᵃ[ℝ] ℝ) :
    ConcaveOn ℝ (Half b) fun x => term L k (eta x) (b x) := by
  have sub : Half b ⊆ eta ⁻¹' univ := fun _ _ => trivial
  cases k with
  | failed =>
    exact ((L.logConcave.comp_affineMap eta).subset sub (convex_half b)).add
      (strictConcaveOn_log_Ioi.concaveOn.comp_affineMap b)
  | running => exact (L.log_S_concave.comp_affineMap eta).subset sub (convex_half b)
  | found => exact (L.log_F_concave.comp_affineMap eta).subset sub (convex_half b)
  | between τ =>
    have h := L.log_between_concave.comp_affineMap (eta.prod (τ • b))
    have e : Half b = (eta.prod (τ • b)) ⁻¹' {p : ℝ × ℝ | 0 < p.2} := by
      ext x; simp [Half, mul_pos_iff_of_pos_left (hk τ rfl)]
    rw [e]
    refine h.congr fun x _ => ?_
    simp [term, mul_comm]

/-- **Lemma 1** of direct_lr_bounds.rst. The log-likelihood is concave where one over the scale is above 0. With
parameters held (**Lemma 1a**) `E` is the flat that they leave. -/
theorem members_lik_concave (L : Law) (b : E →ᵃ[ℝ] ℝ) (obs : List (Obs E)) (legal : ∀ o ∈ obs, o.Legal) :
    ConcaveOn ℝ (Half b) (lik L b obs) := by
  induction obs with
  | nil =>
    have e : lik L b [] = fun _ => 0 := by funext x; simp [lik]
    rw [e]; exact concaveOn_const 0 (convex_half b)
  | cons o os ih =>
    have h := legal o (by simp)
    have t := (term_concave L o.known (fun τ e => by have := h.2; rw [e] at this; exact this) o.eta b).smul h.1.le
    have e : lik L b (o :: os) = (fun x => o.n • term L o.known (o.eta x) (b x)) + lik L b os := by
      funext x; simp [lik]
    rw [e]; exact t.add (ih fun q hq => legal q (by simp [hq]))

/-! ## A concave function that bends at its top -/

section Top

variable {U : Set E} {f : E → ℝ} {x₀ : E}

/-- At `x₀` the second slopes are below 0 in every direction: the matrix of them is negative definite. -/
def Bends (f : E → ℝ) (x₀ : E) : Prop := ∀ h : E, h ≠ 0 → deriv (deriv fun t : ℝ => f (x₀ + t • h)) 0 < 0

lemma line_mem (hU : Convex ℝ U) (h₀ : x₀ ∈ U) {h : E} {t s : ℝ} (ht : x₀ + t • h ∈ U) (hs : s ∈ Icc 0 t) :
    x₀ + s • h ∈ U := by
  rcases (hs.1.trans hs.2).eq_or_lt with e | tp
  · have : s = 0 := le_antisymm (e ▸ hs.2) hs.1
    simpa [this] using h₀
  · have := hU h₀ ht (a := 1 - s / t) (b := s / t) (by rw [sub_nonneg, div_le_one tp]; exact hs.2)
      (div_nonneg hs.1 tp.le) (by ring)
    convert this using 1
    rw [smul_add, smul_smul, div_mul_cancel₀ _ tp.ne', ← add_assoc, ← add_smul]; simp

/-- Every other point is lower. -/
lemma lower_elsewhere (hf : ConcaveOn ℝ U f) (h₀ : x₀ ∈ U) (top : ∀ x ∈ U, f x ≤ f x₀)
    (open_ : U ∈ 𝓝 x₀) (bends : Bends f x₀) {h : E} (hh : h ≠ 0) {t : ℝ} (ht : 0 < t) (hx : x₀ + t • h ∈ U) :
    f (x₀ + t • h) < f x₀ := by
  by_contra hn
  have eq : f (x₀ + t • h) = f x₀ := le_antisymm (top _ hx) (not_lt.1 hn)
  let g : ℝ → ℝ := fun s => f (x₀ + s • h)
  have flat : ∀ s ∈ Icc 0 t, g s = f x₀ := fun s hs => by
    refine le_antisymm (top _ (line_mem hf.1 h₀ hx hs)) ?_
    have := hf.2 h₀ hx (show 0 ≤ 1 - s / t by rw [sub_nonneg, div_le_one ht]; exact hs.2)
      (show 0 ≤ s / t from div_nonneg hs.1 ht.le) (by ring)
    rw [eq] at this
    have e : (1 - s / t) • x₀ + (s / t) • (x₀ + t • h) = x₀ + s • h := by
      rw [smul_add, smul_smul, div_mul_cancel₀ _ ht.ne', ← add_assoc, ← add_smul]; simp
    rw [e] at this
    simp only [smul_eq_mul] at this
    show f x₀ ≤ f (x₀ + s • h)
    linarith
  have d0 : ∀ s ∈ Ioo 0 t, deriv g s = 0 := fun s hs => by
    have : g =ᶠ[𝓝 s] fun _ => f x₀ := by
      filter_upwards [Ioo_mem_nhds hs.1 hs.2] with u hu using flat u ⟨hu.1.le, hu.2.le⟩
    rw [this.deriv_eq]; simp
  have dg0 : deriv g 0 = 0 := by
    have : IsLocalMax g 0 := by
      have c : ContinuousAt (fun s : ℝ => x₀ + s • h) 0 := by fun_prop
      have m : U ∈ 𝓝 (x₀ + (0 : ℝ) • h) := by simpa using open_
      filter_upwards [c.preimage_mem_nhds m] with s hs
      simpa [g] using top _ hs
    exact this.deriv_eq_zero
  have neg : deriv (deriv g) 0 < 0 := bends h hh
  have hd : HasDerivAt (deriv g) (deriv (deriv g) 0) 0 :=
    (differentiableAt_of_deriv_ne_zero neg.ne).hasDerivAt
  have lim := (hasDerivAt_iff_tendsto_slope.1 hd).mono_left
    (nhdsWithin_mono 0 (show Ioi (0 : ℝ) ⊆ {0}ᶜ from fun x hx => (mem_Ioi.1 hx).ne'))
  have zero : (slope (deriv g) 0) =ᶠ[𝓝[>] 0] fun _ => 0 := by
    filter_upwards [Ioo_mem_nhdsGT ht] with s hs
    simp [slope, d0 s hs, dg0]
  have := tendsto_nhds_unique (lim.congr' zero) tendsto_const_nhds
  exact neg.ne this

/-- The points that are lower by at most `d` are no further from the top than some distance. -/
lemma members_bounded_of_bends [FiniteDimensional ℝ E] (hf : ConcaveOn ℝ U f) (hU : IsOpen U) (h₀ : x₀ ∈ U)
    (top : ∀ x ∈ U, f x ≤ f x₀) (bends : Bends f x₀) (d : ℝ) :
    ∃ r : ℝ, ∀ x ∈ U, f x₀ - d ≤ f x → ‖x - x₀‖ ≤ r := by
  obtain ⟨r, r0, hr⟩ := Metric.isOpen_iff.1 hU x₀ h₀
  set q := r / 2 with hq
  have q0 : 0 < q := by positivity
  have inU : Metric.sphere x₀ q ⊆ U := fun x hx => hr (by
    rw [Metric.mem_ball, Metric.mem_sphere.1 hx]; linarith)
  rcases (Metric.sphere x₀ q).eq_empty_or_nonempty with em | ne
  · refine ⟨0, fun x _ _ => ?_⟩
    by_contra hx
    have n0 : 0 < ‖x - x₀‖ := not_le.1 hx
    have : x₀ + (q / ‖x - x₀‖) • (x - x₀) ∈ Metric.sphere x₀ q := by
      rw [mem_sphere_iff_norm, add_sub_cancel_left, norm_smul, Real.norm_of_nonneg (by positivity)]
      field_simp
    rw [em] at this; exact this
  obtain ⟨p, hp, hpm⟩ := (isCompact_sphere x₀ q).exists_isMaxOn ne ((hf.continuousOn hU).mono inU)
  have plow : f p < f x₀ := by
    have h1 : p - x₀ ≠ 0 := fun h => by
      rw [mem_sphere_iff_norm, h, norm_zero] at hp; linarith
    have := lower_elsewhere hf h₀ top (hU.mem_nhds h₀) bends h1 one_pos (by simpa using inU hp)
    simpa using this
  set e := f x₀ - f p with he
  have e0 : 0 < e := sub_pos.2 plow
  refine ⟨max q (d * q / e), fun x hx hd => ?_⟩
  rcases le_total ‖x - x₀‖ q with h | h
  · exact h.trans (le_max_left _ _)
  refine le_trans ?_ (le_max_right _ _)
  set m := ‖x - x₀‖ with hm
  have m0 : 0 < m := q0.trans_le h
  have ys : x₀ + (q / m) • (x - x₀) ∈ Metric.sphere x₀ q := by
    rw [mem_sphere_iff_norm, add_sub_cancel_left, norm_smul, Real.norm_of_nonneg (by positivity), ← hm]
    field_simp
  have a := hpm ys
  have b := hf.2 h₀ hx (show 0 ≤ 1 - q / m by rw [sub_nonneg, div_le_one m0]; exact h)
    (show 0 ≤ q / m by positivity) (by ring)
  have eqp : (1 - q / m) • x₀ + (q / m) • x = x₀ + (q / m) • (x - x₀) := by
    rw [sub_smul, smul_sub, one_smul]; abel
  rw [eqp] at b
  simp only [smul_eq_mul, mem_ofPred_eq] at a b
  have c : q / m * (f x₀ - f x) ≥ e := by
    have : (1 - q / m) * f x₀ + q / m * f x = f x₀ - q / m * (f x₀ - f x) := by ring
    rw [this] at b; linarith
  have g : q / m * d ≥ e := c.le.trans (mul_le_mul_of_nonneg_left (by linarith) (by positivity))
  rw [le_div_iff₀ e0]
  have : q / m * d * m = d * q := by field_simp
  nlinarith

end Top

/-! ## Theorem 1 -/

/-- The members that a bound allows: those that are lower than `x₀` by at most `d`. -/
def Members (L : Law) (b : E →ᵃ[ℝ] ℝ) (obs : List (Obs E)) (x₀ : E) (d : ℝ) : Set E :=
  {x | 0 < b x ∧ lik L b obs x₀ - d ≤ lik L b obs x}

/-- `x₀` is a highest point, and the matrix of the second slopes there is negative definite. -/
structure Top (L : Law) (b : E →ᵃ[ℝ] ℝ) (obs : List (Obs E)) (x₀ : E) : Prop where
  pos : 0 < b x₀
  highest : ∀ x, 0 < b x → lik L b obs x ≤ lik L b obs x₀
  bends : Bends (lik L b obs) x₀

lemma term_le {L : Law} {M : ℝ} (hM : ∀ v, L.f v ≤ M) (k : Known) (hk : ∀ τ, k = .between τ → 0 < τ) {e b : ℝ}
    (b0 : 0 < b) (b1 : b ≤ 1) : term L k e b ≤ log (max 1 M) := by
  have m1 : 0 ≤ log (max 1 M) := log_nonneg (le_max_left _ _)
  cases k with
  | failed =>
    have h1 : log (L.f e) ≤ log (max 1 M) := log_le_log (L.pos e) ((hM e).trans (le_max_right _ _))
    have h2 : log b ≤ 0 := log_nonpos b0.le b1
    show log (L.f e) + log b ≤ _
    linarith
  | running => exact (log_nonpos (L.S_nonneg e) (L.S_lt_one e).le).trans m1
  | found => exact (log_nonpos (L.F_nonneg e) (L.F_lt_one e).le).trans m1
  | between τ =>
    have t0 := hk τ rfl
    refine (log_nonpos (sub_nonneg.2 (L.mono_F.monotone (by nlinarith [mul_pos b0 t0]))) ?_).trans m1
    linarith [L.F_lt_one (e + b * τ), L.F_nonneg e]

/-- The term of a unit that ended goes down with `log b`. -/
lemma term_ended_le {L : Law} {M : ℝ} (hM : ∀ v, L.f v ≤ M) {o : Obs E} (legal : o.Legal) (ended : o.Ended) :
    ∃ C, ∀ e b : ℝ, 0 < b → term L o.known e b ≤ C + log b := by
  have M0 : 0 < M := (L.pos 0).trans_le (hM 0)
  obtain ⟨k, eta, n⟩ := o
  cases k with
  | failed =>
    exact ⟨log M, fun e b _ => add_le_add_left (log_le_log (L.pos e) (hM e)) _⟩
  | running => exact absurd ended id
  | found => exact absurd ended id
  | between τ =>
    have t0 : 0 < τ := legal.2
    refine ⟨log (M * τ), fun e b b0 => ?_⟩
    have p : 0 < L.F (e + b * τ) - L.F e := sub_pos.2 (L.mono_F (by nlinarith [mul_pos b0 t0]))
    rw [← log_mul (by positivity) b0.ne']
    refine log_le_log p ((L.F_sub_le hM (by nlinarith [mul_pos b0 t0])).trans_eq (by ring))

lemma lik_le {L : Law} {M : ℝ} (hM : ∀ v, L.f v ≤ M) (b : E →ᵃ[ℝ] ℝ) (obs : List (Obs E))
    (legal : ∀ o ∈ obs, o.Legal) :
    ∃ C, ∀ x, 0 < b x → b x ≤ 1 → lik L b obs x ≤ C := by
  induction obs with
  | nil => exact ⟨0, fun x _ _ => by simp [lik]⟩
  | cons o os ih =>
    obtain ⟨C, hC⟩ := ih fun q hq => legal q (by simp [hq])
    have h := legal o (by simp)
    refine ⟨o.n * log (max 1 M) + C, fun x x0 x1 => ?_⟩
    have := term_le hM o.known (fun τ e => by have := h.2; rw [e] at this; exact this) (e := o.eta x) x0 x1
    simp only [lik, List.map_cons, List.sum_cons]
    exact add_le_add (mul_le_mul_of_nonneg_left this h.1.le) (hC x x0 x1)

/-- With a unit that ended the log-likelihood goes down with `log b`. -/
lemma lik_ended_le {L : Law} (b : E →ᵃ[ℝ] ℝ) (obs : List (Obs E))
    (legal : ∀ o ∈ obs, o.Legal) (ended : ∃ o ∈ obs, o.Ended) :
    ∃ C n, 0 < n ∧ ∀ x, 0 < b x → b x ≤ 1 → lik L b obs x ≤ C + n * log (b x) := by
  obtain ⟨M, hM⟩ := L.bdd
  obtain ⟨o, ho, oe⟩ := ended
  obtain ⟨l₁, l₂, rfl⟩ := List.append_of_mem ho
  obtain ⟨C₁, h₁⟩ := lik_le hM b l₁ fun q hq => legal q (by simp [hq])
  obtain ⟨C₂, h₂⟩ := lik_le hM b l₂ fun q hq => legal q (by simp [hq])
  have lo := legal o ho
  obtain ⟨C, hC⟩ := term_ended_le hM lo oe
  refine ⟨C₁ + o.n * C + C₂, o.n, lo.1, fun x x0 x1 => ?_⟩
  have a := h₁ x x0 x1; have c := h₂ x x0 x1
  have t := mul_le_mul_of_nonneg_left (hC (o.eta x) (b x) x0) lo.1.le
  simp only [lik, List.map_append, List.map_cons, List.sum_append, List.sum_cons] at *
  linarith

variable [FiniteDimensional ℝ E]

/-- What Theorem 1 rests on: a function that is concave where `b > 0`, that goes down with `log b` below `b = 1` (or `b` is
held at a value), and that has a highest point with a negative definite matrix of second slopes. -/
theorem members_core (b : E →ᵃ[ℝ] ℝ) {f : E → ℝ} (cc : ConcaveOn ℝ (Half b) f)
    (falls : (∃ C n, 0 < n ∧ ∀ x, 0 < b x → b x ≤ 1 → f x ≤ C + n * log (b x)) ∨ ∃ v, ∀ x, b x = v) {x₀ : E}
    (pos : 0 < b x₀) (highest : ∀ x, 0 < b x → f x ≤ f x₀) (bends : Bends f x₀) (d : ℝ) :
    Convex ℝ {x | 0 < b x ∧ f x₀ - d ≤ f x} ∧ IsClosed {x | 0 < b x ∧ f x₀ - d ≤ f x} ∧
      Bornology.IsBounded {x | 0 < b x ∧ f x₀ - d ≤ f x} ∧
      ∃ b₀ > 0, ∀ x ∈ {x | 0 < b x ∧ f x₀ - d ≤ f x}, b₀ ≤ b x := by
  have bc : Continuous b := b.continuous_of_finiteDimensional
  have op : IsOpen (Half b) := isOpen_lt continuous_const bc
  have low : ∃ b₀ > 0, ∀ x ∈ {x | 0 < b x ∧ f x₀ - d ≤ f x}, b₀ ≤ b x := by
    rcases falls with ⟨C, n, n0, hC⟩ | ⟨v, hv⟩
    · refine ⟨min 1 (exp ((f x₀ - d - C) / n)), by positivity, fun x hx => ?_⟩
      rcases le_total (b x) 1 with h | h
      · refine (min_le_right _ _).trans ?_
        rw [← le_log_iff_exp_le hx.1, div_le_iff₀ n0]
        have := hC x hx.1 h; linarith [hx.2]
      · exact (min_le_left _ _).trans h
    · exact ⟨v, hv x₀ ▸ pos, fun x _ => (hv x).ge⟩
  refine ⟨cc.convex_ge _, ?_, ?_, low⟩
  · obtain ⟨b₀, b0, hb⟩ := low
    have e : {x | 0 < b x ∧ f x₀ - d ≤ f x} = {x | b₀ ≤ b x} ∩ f ⁻¹' Ici (f x₀ - d) := by
      ext x; exact ⟨fun h => ⟨hb x h, h.2⟩, fun h => ⟨b0.trans_le h.1, h.2⟩⟩
    rw [e]
    exact ((cc.continuousOn op).mono (show {x | b₀ ≤ b x} ⊆ Half b from fun x hx =>
      b0.trans_le hx)).preimage_isClosed_of_isClosed (isClosed_le continuous_const bc) isClosed_Ici
  · obtain ⟨r, hr⟩ := members_bounded_of_bends cc op pos highest bends d
    exact (Metric.isBounded_closedBall (x := x₀) (r := r)).subset fun x hx =>
      mem_closedBall_iff_norm.2 (hr x hx.1 hx.2)

/-- **Theorem 1** of direct_lr_bounds.rst, with **Lemma 1a**. If a unit is known to have failed at a time or between two, or
if one over the scale is held at a value, then the members that a bound allows are a convex, closed and bounded set, and
one over the scale is above a number above 0 on it. -/
theorem members_closed_bounded (L : Law) (b : E →ᵃ[ℝ] ℝ) (obs : List (Obs E)) (legal : ∀ o ∈ obs, o.Legal)
    (ended : (∃ o ∈ obs, o.Ended) ∨ ∃ v, ∀ x, b x = v) {x₀ : E} (top : Top L b obs x₀) (d : ℝ) :
    Convex ℝ (Members L b obs x₀ d) ∧ IsClosed (Members L b obs x₀ d) ∧
      Bornology.IsBounded (Members L b obs x₀ d) ∧ ∃ b₀ > 0, ∀ x ∈ Members L b obs x₀ d, b₀ ≤ b x :=
  members_core b (members_lik_concave L b obs legal) (ended.imp (lik_ended_le b obs legal) id) top.pos top.highest
    top.bends d

/-- *So nothing is open.* What is asked for has a least and a greatest value among the members, each had at a member. -/
theorem members_extremes (L : Law) (b : E →ᵃ[ℝ] ℝ) (obs : List (Obs E)) (legal : ∀ o ∈ obs, o.Legal)
    (ended : (∃ o ∈ obs, o.Ended) ∨ ∃ v, ∀ x, b x = v) {x₀ : E} (top : Top L b obs x₀) {d : ℝ} (d0 : 0 ≤ d)
    {g : E → ℝ} (hg : ContinuousOn g (Half b)) :
    ∃ p ∈ Members L b obs x₀ d, ∃ q ∈ Members L b obs x₀ d, ∀ x ∈ Members L b obs x₀ d, g p ≤ g x ∧ g x ≤ g q := by
  obtain ⟨-, cl, bd, -⟩ := members_closed_bounded L b obs legal ended top d
  have K := Metric.isCompact_of_isClosed_isBounded cl bd
  have ne : (Members L b obs x₀ d).Nonempty := ⟨x₀, top.pos, by linarith⟩
  have c := hg.mono fun x (hx : x ∈ Members L b obs x₀ d) => hx.1
  obtain ⟨p, hp, hpm⟩ := K.exists_isMinOn ne c
  obtain ⟨q, hq, hqm⟩ := K.exists_isMaxOn ne c
  exact ⟨p, hp, q, hq, fun x hx => ⟨hpm hx, hqm hx⟩⟩

/-! ## The page's own unknowns, and parameters that are held -/

/-- The unknowns `(b, a, g)` of the page. -/
abbrev Theta (p : ℕ) := ℝ × ℝ × (Fin p → ℝ)

/-- A row of the page: what is known, the time (or its log) `y`, the covariates `z` and the count `n`. -/
structure PageRow (p : ℕ) where
  known : Known
  y : ℝ
  z : Fin p → ℝ
  n : ℝ

/-- The standard value `η = b y + a + g'z`. -/
def standard {p : ℕ} (y : ℝ) (z : Fin p → ℝ) (θ : Theta p) : ℝ := θ.1 * y + θ.2.1 + θ.2.2 ⬝ᵥ z

/-- The log-likelihood of the page. -/
noncomputable def pageLik {p : ℕ} (L : Law) (rows : List (PageRow p)) (θ : Theta p) : ℝ :=
  (rows.map fun r => r.n * term L r.known (standard r.y r.z θ) θ.1).sum

/-- `b` as a linear function of the unknowns. -/
def spread (p : ℕ) : Theta p →ᵃ[ℝ] ℝ := (LinearMap.fst ℝ ℝ (ℝ × (Fin p → ℝ))).toAffineMap

/-- `η` as a linear function of the unknowns. -/
def standardMap {p : ℕ} (y : ℝ) (z : Fin p → ℝ) : Theta p →ᵃ[ℝ] ℝ :=
  LinearMap.toAffineMap
    { toFun := standard y z
      map_add' := fun s t => by simp [standard, add_dotProduct]; ring
      map_smul' := fun c t => by simp [standard, smul_dotProduct]; ring }

/-- The row with its standard value on a flat: `A φ` are the unknowns at the free ones `φ`. -/
def PageRow.on {p : ℕ} (A : E →ᵃ[ℝ] Theta p) (r : PageRow p) : Obs E := ⟨r.known, (standardMap r.y r.z).comp A, r.n⟩

omit [FiniteDimensional ℝ E] in
lemma lik_on {p : ℕ} (L : Law) (A : E →ᵃ[ℝ] Theta p) (rows : List (PageRow p)) (x : E) :
    lik L ((spread p).comp A) (rows.map (PageRow.on A)) x = pageLik L rows (A x) := by
  simp [lik, pageLik, PageRow.on, standardMap, spread, Function.comp_def]

/-- A row that makes sense: a count above 0, and two times that differ. -/
def PageRow.Legal {p : ℕ} (r : PageRow p) : Prop :=
  0 < r.n ∧ match r.known with
    | .between τ => 0 < τ
    | _ => True

/-- Failed at a known time, or between two. -/
def PageRow.Ended {p : ℕ} (r : PageRow p) : Prop :=
  match r.known with
    | .failed => True
    | .between _ => True
    | _ => False

/-- **Lemma 1** in the page's own words, with **Lemma 1a**: on the flat of the unknowns `A φ` (all of them for the identity)
the log-likelihood is concave where `b > 0`. -/
theorem members_page_concave {p : ℕ} (L : Law) (rows : List (PageRow p)) (legal : ∀ r ∈ rows, r.Legal)
    (A : E →ᵃ[ℝ] Theta p) : ConcaveOn ℝ {x | 0 < (A x).1} fun x => pageLik L rows (A x) := by
  have := members_lik_concave L ((spread p).comp A) (rows.map (PageRow.on A)) (by
    intro o ho; obtain ⟨r, hr, rfl⟩ := List.mem_map.1 ho; exact legal r hr)
  exact this.congr fun x _ => lik_on L A rows x

/-- **Theorem 1** in the page's own words, with **Lemma 1a**. On the flat of the unknowns `A φ`, with a highest point `φ₀` at
which the matrix of the second slopes is negative definite: if a unit is known to have failed at a time or between two, or if
`b` is held, the members are a convex, closed and bounded set, and `b` is above a number above 0 on it. -/
theorem members_page_closed_bounded {p : ℕ} (L : Law) (rows : List (PageRow p)) (legal : ∀ r ∈ rows, r.Legal)
    (A : E →ᵃ[ℝ] Theta p) (ended : (∃ r ∈ rows, r.Ended) ∨ ∃ v, ∀ x, (A x).1 = v) {φ₀ : E} (pos : 0 < (A φ₀).1)
    (highest : ∀ x, 0 < (A x).1 → pageLik L rows (A x) ≤ pageLik L rows (A φ₀))
    (bends : Bends (fun x => pageLik L rows (A x)) φ₀) (d : ℝ) :
    let R := {x | 0 < (A x).1 ∧ pageLik L rows (A φ₀) - d ≤ pageLik L rows (A x)}
    Convex ℝ R ∧ IsClosed R ∧ Bornology.IsBounded R ∧ ∃ b₀ > 0, ∀ x ∈ R, b₀ ≤ (A x).1 := by
  have e : lik L ((spread p).comp A) (rows.map (PageRow.on A)) = fun x => pageLik L rows (A x) :=
    funext fun x => lik_on L A rows x
  have := members_closed_bounded L ((spread p).comp A) (rows.map (PageRow.on A)) (by
      intro o ho; obtain ⟨r, hr, rfl⟩ := List.mem_map.1 ho; exact legal r hr)
    (ended.imp (fun ⟨r, hr, h⟩ => ⟨_, List.mem_map_of_mem hr, h⟩) id)
    (x₀ := φ₀) ⟨pos, by rw [e]; exact highest, by rw [e]; exact bends⟩ d
  rw [Members, e] at this
  exact this

end Surpyval.DirectLrBoundsMembers

#print axioms Surpyval.DirectLrBoundsMembers.members_lik_concave
#print axioms Surpyval.DirectLrBoundsMembers.members_closed_bounded
#print axioms Surpyval.DirectLrBoundsMembers.members_extremes
#print axioms Surpyval.DirectLrBoundsMembers.members_page_concave
#print axioms Surpyval.DirectLrBoundsMembers.members_page_closed_bounded
