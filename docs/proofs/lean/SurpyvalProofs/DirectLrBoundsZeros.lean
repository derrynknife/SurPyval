import SurpyvalProofs.DirectLrBoundsMembers
import SurpyvalProofs.DirectLrBoundsReach

/-!
# Likelihood-ratio bounds with a share of units that failed at once

Lemma 3, Theorem 4 and its corollary of `direct_lr_bounds.rst`, and that Lemma 1 and Theorem 1 hold with the share. The log of
the odds of having failed at 0 is `o`, and minus the log of the chance to live on is `both L (o, η) = log (1 + e^o) - log S₀(η)`.
-/

open Real Set Filter Topology

namespace Surpyval.DirectLrBoundsZeros

open DirectLrBoundsLaw DirectLrBoundsMembers

/-! ## The share, and the log-likelihood with it -/

/-- The share with the log of the odds `o`. -/
noncomputable def share (o : ℝ) : ℝ := 1 / (1 + exp (-o))

/-- `log (1 + e^o)`. -/
noncomputable def soft (o : ℝ) : ℝ := log (1 + exp o)

lemma one_sub_share (o : ℝ) : 1 - share o = 1 / (1 + exp o) := by
  have : exp (-o) * exp o = 1 := by rw [← exp_add]; simp
  have a := exp_pos o; have b := exp_pos (-o)
  rw [share]; field_simp; linarith

lemma share_pos (o : ℝ) : 0 < share o := by unfold share; positivity

lemma share_lt_one (o : ℝ) : share o < 1 := by
  have : 0 < 1 - share o := by rw [one_sub_share]; positivity
  linarith

lemma log_one_sub_share (o : ℝ) : log (1 - share o) = -soft o := by
  rw [one_sub_share, one_div, log_inv, soft]

lemma log_share (o : ℝ) : log (share o) = -soft (-o) := by rw [share, one_div, log_inv, soft]

lemma hasDeriv_soft (o : ℝ) : HasDerivAt soft (share o) o := by
  have h : HasDerivAt (fun o : ℝ => 1 + exp o) (exp o) o := (hasDerivAt_exp o).const_add 1
  refine (h.log (by positivity)).congr_deriv ?_
  have : exp (-o) * exp o = 1 := by rw [← exp_add]; simp
  have a := exp_pos o; have b := exp_pos (-o)
  rw [share]; field_simp; linarith

lemma share_mono : StrictMono share := fun a b h => by
  unfold share
  exact one_div_lt_one_div_of_lt (by positivity) (by linarith [exp_lt_exp.2 (neg_lt_neg h)])

lemma soft_mono : StrictMono soft := strictMono_of_hasDerivAt_pos hasDeriv_soft share_pos

lemma soft_convex : ConvexOn ℝ univ soft := by
  refine Monotone.convexOn_univ_of_deriv (fun o => (hasDeriv_soft o).differentiableAt) ?_
  rw [show deriv soft = share from funext fun o => (hasDeriv_soft o).deriv]
  exact share_mono.monotone

lemma soft_pos (o : ℝ) : 0 < soft o := log_pos (by linarith [exp_pos o])

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- `n` units of which it is known whether they failed at 0, with the log of the odds of it. -/
structure AtOnce (E : Type*) [NormedAddCommGroup E] [NormedSpace ℝ E] where
  failed : Bool
  odds : E →ᵃ[ℝ] ℝ
  n : ℝ

/-- What the share adds to the log-likelihood, the `ℓ₁` of the page. -/
noncomputable def onceLik (once : List (AtOnce E)) (x : E) : ℝ :=
  (once.map fun u => u.n * if u.failed then log (share (u.odds x)) else log (1 - share (u.odds x))).sum

lemma onceLik_concave (once : List (AtOnce E)) (h : ∀ u ∈ once, 0 < u.n) : ConcaveOn ℝ univ (onceLik once) := by
  induction once with
  | nil =>
    have e : onceLik ([] : List (AtOnce E)) = fun _ => 0 := by funext x; simp [onceLik]
    rw [e]; exact concaveOn_const 0 convex_univ
  | cons u us ih =>
    have t : ConcaveOn ℝ univ fun x : E => if u.failed then log (share (u.odds x)) else log (1 - share (u.odds x)) := by
      cases u.failed with
      | true =>
        have := (soft_convex.comp_affineMap (-u.odds)).neg
        refine this.congr fun x _ => ?_
        simp [log_share]
      | false =>
        have := (soft_convex.comp_affineMap u.odds).neg
        refine this.congr fun x _ => ?_
        simp [log_one_sub_share]
    have e : onceLik (u :: us) = (fun x => u.n • if u.failed then log (share (u.odds x)) else log (1 - share (u.odds x)))
        + onceLik us := by funext x; simp [onceLik]
    rw [e]
    exact (t.smul (h u (by simp)).le).add (ih fun q hq => h q (by simp [hq]))

lemma onceLik_nonpos (once : List (AtOnce E)) (h : ∀ u ∈ once, 0 < u.n) (x : E) : onceLik once x ≤ 0 := by
  induction once with
  | nil => simp [onceLik]
  | cons u us ih =>
    have t : u.n * (if u.failed then log (share (u.odds x)) else log (1 - share (u.odds x))) ≤ 0 := by
      refine mul_nonpos_of_nonneg_of_nonpos (h u (by simp)).le ?_
      split
      · rw [log_share]; linarith [soft_pos (-u.odds x)]
      · rw [log_one_sub_share]; linarith [soft_pos (u.odds x)]
    have := ih fun q hq => h q (by simp [hq])
    simp only [onceLik, List.map_cons, List.sum_cons] at *
    linarith

/-- **Theorem 1 with a share that failed at once**: "Theorem 1 holds as it stands". -/
theorem once_closed_bounded [FiniteDimensional ℝ E] (L : Law) (b : E →ᵃ[ℝ] ℝ) (obs : List (Obs E))
    (legal : ∀ o ∈ obs, o.Legal) (once : List (AtOnce E)) (counts : ∀ u ∈ once, 0 < u.n)
    (ended : (∃ o ∈ obs, o.Ended) ∨ ∃ v, ∀ x, b x = v) {x₀ : E} (pos : 0 < b x₀)
    (highest : ∀ x, 0 < b x → onceLik once x + lik L b obs x ≤ onceLik once x₀ + lik L b obs x₀)
    (bends : Bends (fun x => onceLik once x + lik L b obs x) x₀) (d : ℝ) :
    let R := {x | 0 < b x ∧ onceLik once x₀ + lik L b obs x₀ - d ≤ onceLik once x + lik L b obs x}
    Convex ℝ R ∧ IsClosed R ∧ Bornology.IsBounded R ∧ ∃ b₀ > 0, ∀ x ∈ R, b₀ ≤ b x := by
  refine members_core b (f := fun x => onceLik once x + lik L b obs x)
    (((onceLik_concave once counts).subset (subset_univ _) (convex_half b)).add (members_lik_concave L b obs legal))
    (ended.imp (fun h => ?_) id) pos highest bends d
  obtain ⟨C, n, n0, hC⟩ := lik_ended_le (L := L) b obs legal h
  exact ⟨C, n, n0, fun x h0 h1 => by linarith [hC x h0 h1, onceLik_nonpos once counts x]⟩

/-- The pairs of the log odds and the standard value that the members have are a convex, closed and bounded figure: `K`. -/
theorem once_figure [FiniteDimensional ℝ E] {R : Set E} (cv : Convex ℝ R) (cl : IsClosed R) (bd : Bornology.IsBounded R)
    (odds eta : E →ᵃ[ℝ] ℝ) :
    Convex ℝ ((fun x => (odds x, eta x)) '' R) ∧ IsClosed ((fun x => (odds x, eta x)) '' R) ∧
      Bornology.IsBounded ((fun x => (odds x, eta x)) '' R) := by
  have K := (Metric.isCompact_of_isClosed_isBounded cl bd).image
    (odds.continuous_of_finiteDimensional.prodMk eta.continuous_of_finiteDimensional)
  exact ⟨cv.affine_image (odds.prod eta), K.isClosed, K.isBounded⟩

/-! ## Lemma 3 -/

/-- Minus the log of the chance to live on, by the log odds and the standard value: the `f` of the page. -/
noncomputable def both (L : Law) (q : ℝ × ℝ) : ℝ := soft q.1 + -log (L.S q.2)

lemma both_eq (L : Law) (o e : ℝ) : both L (o, e) = -log ((1 - share o) * L.S e) := by
  have : 0 < 1 - share o := by linarith [share_lt_one o]
  rw [log_mul this.ne' (L.S_pos e).ne', log_one_sub_share, both]; ring

lemma hazard_mono (L : Law) : StrictMono fun e => -log (L.S e) := fun a b h =>
  neg_lt_neg (log_lt_log (L.S_pos b) (L.anti_S h))

/-- **Lemma 3** of direct_lr_bounds.rst: it rises with each of the two and is convex. -/
theorem both_rises_convex (L : Law) :
    (∀ e, StrictMono fun o => both L (o, e)) ∧ (∀ o, StrictMono fun e => both L (o, e)) ∧ ConvexOn ℝ univ (both L) := by
  refine ⟨fun _ a b h => ?_, fun o a b h => ?_, ?_⟩
  · show soft a + _ < soft b + _
    linarith [soft_mono h]
  · show soft o + _ < soft o + _
    linarith [hazard_mono L h]
  · have h1 := soft_convex.comp_linearMap (LinearMap.fst ℝ ℝ ℝ)
    have h2 := L.log_S_concave.neg.comp_linearMap (LinearMap.snd ℝ ℝ ℝ)
    exact h1.add h2

/-! ## Theorem 4 -/

/-- The direction with the angle `a`, times a point. -/
noncomputable def along (a : ℝ) (q : ℝ × ℝ) : ℝ := cos a * q.1 + sin a * q.2

/-- A point of the line of `a` is a step across from another one of it, and the step is had from a line that is turned. -/
lemma step_across {a c : ℝ} {p v : ℝ × ℝ} (h : along a p = along a v) :
    ∃ t : ℝ, v = (p.1 - t * sin a, p.2 + t * cos a) ∧ along c v = along c p + t * sin (c - a) := by
  have cs := sin_sq_add_cos_sq a
  unfold along at *
  refine ⟨-sin a * (v.1 - p.1) + cos a * (v.2 - p.2), ?_, ?_⟩
  · ext <;> simp only
    · linear_combination (v.1 - p.1) * (-cs) + (-cos a) * h
    · linear_combination (v.2 - p.2) * (-cs) + (-sin a) * h
  · rw [sin_sub]
    linear_combination (cos c * (v.1 - p.1) + sin c * (v.2 - p.2)) * (-cs) - (cos a * cos c + sin a * sin c) * h

/-- **Theorem 4 (a)** of direct_lr_bounds.rst. Directions from 0 to a right angle, each with a number that the figure is not
above, and the corners where neighbouring lines meet: a convex function that rises with both coordinates is nowhere on the
figure above the highest of its values at the corners. -/
theorem figure_below_corners {f : ℝ × ℝ → ℝ} (cv : ConvexOn ℝ univ f)
    (up : ∀ p q : ℝ × ℝ, p.1 ≤ q.1 → p.2 ≤ q.2 → f p ≤ f q) {m : ℕ} (m0 : 0 < m) {a k : ℕ → ℝ} (first : a 0 = 0)
    (last : a m = π / 2) (rise : ∀ i < m, a i < a (i + 1)) {v : ℕ → ℝ × ℝ} (here : ∀ i < m, along (a i) (v i) = k i)
    (next : ∀ i < m, along (a (i + 1)) (v i) = k (i + 1)) {q : ℝ × ℝ} (hq : ∀ i ≤ m, along (a i) q ≤ k i) :
    ∃ i < m, f q ≤ f (v i) := by
  -- the angles are between 0 and a right angle
  have mono : ∀ i j, i ≤ j → j ≤ m → a i ≤ a j := fun i j h => by
    induction h with
    | refl => exact fun _ => le_rfl
    | step h ih => exact fun hj => (ih (by omega)).trans (rise _ (by omega)).le
  have lo : ∀ i ≤ m, 0 ≤ a i := fun i hi => first ▸ mono 0 i (Nat.zero_le _) hi
  have hi' : ∀ i ≤ m, a i ≤ π / 2 := fun i hi => last ▸ mono i m hi le_rfl
  have cn : ∀ i ≤ m, 0 ≤ cos (a i) := fun i hi => cos_nonneg_of_mem_Icc ⟨by linarith [lo i hi, pi_pos], hi' i hi⟩
  have sn : ∀ i ≤ m, 0 ≤ sin (a i) := fun i hi =>
    sin_nonneg_of_mem_Icc ⟨lo i hi, by linarith [hi' i hi, pi_pos]⟩
  have sum0 : ∀ i ≤ m, 0 < cos (a i) + sin (a i) := fun i hi => by
    have := cn i hi; have := sn i hi; have := sin_sq_add_cos_sq (a i)
    rcases (cn i hi).eq_or_lt with h | h
    · rw [← h] at this ⊢; nlinarith
    · linarith
  have turn : ∀ i < m, 0 < sin (a (i + 1) - a i) := fun i hi =>
    sin_pos_of_pos_of_lt_pi (by linarith [rise i hi]) (by linarith [lo i hi.le, hi' (i + 1) hi, pi_pos])
  -- up and to the right until the first line is met
  obtain ⟨i, him, hmin⟩ := (Finset.range (m + 1)).exists_min_image
    (fun i => (k i - along (a i) q) / (cos (a i) + sin (a i))) ⟨0, by simp⟩
  have im : i ≤ m := by simpa [Nat.lt_succ_iff] using him
  set t := (k i - along (a i) q) / (cos (a i) + sin (a i)) with ht
  have t0 : 0 ≤ t := div_nonneg (sub_nonneg.2 (hq i im)) (sum0 i im).le
  let p : ℝ × ℝ := (q.1 + t, q.2 + t)
  have ap : ∀ j, along (a j) p = along (a j) q + t * (cos (a j) + sin (a j)) := fun j => by
    simp only [along, p]; ring
  have pk : ∀ j ≤ m, along (a j) p ≤ k j := fun j hj => by
    have := (le_div_iff₀ (sum0 j hj)).1 (hmin j (by simp [hj]))
    rw [ap]; linarith
  have pi' : along (a i) p = k i := by
    rw [ap, ht, div_mul_cancel₀ _ (sum0 i im).ne']; ring
  have qp : f q ≤ f p := up q p (by simp [p, t0]) (by simp [p, t0])
  -- the corner after `i` is a step on, the one before a step back
  have after : i < m → ∃ s ≥ 0, v i = (p.1 - s * sin (a i), p.2 + s * cos (a i)) := fun h => by
    obtain ⟨s, hs, hc⟩ := step_across (c := a (i + 1)) (pi'.trans (here i h).symm)
    refine ⟨s, ?_, hs⟩
    rw [next i h] at hc
    have := pk (i + 1) h
    exact nonneg_of_mul_nonneg_left (by linarith) (turn i h)
  have before : ∀ j, i = j + 1 → ∃ s ≥ 0, v j = (p.1 + s * sin (a i), p.2 - s * cos (a i)) := fun j hj => by
    subst hj
    obtain ⟨s, hs, hc⟩ := step_across (c := a j) (pi'.trans (next j im).symm)
    refine ⟨-s, ?_, by rw [hs]; ext <;> simp <;> ring⟩
    rw [here j im] at hc
    have := pk j (by omega)
    have tn := turn j im
    rw [show a j - a (j + 1) = -(a (j + 1) - a j) by ring, sin_neg] at hc
    exact nonneg_of_mul_nonneg_left (b := sin (a (j + 1) - a j)) (by linarith) tn
  rcases Nat.eq_zero_or_pos i with i0 | ipos
  · obtain ⟨s, s0, hv⟩ := after (by omega)
    subst i0
    rw [first, sin_zero, cos_zero] at hv
    exact ⟨0, m0, qp.trans (up _ _ (by simp [hv]) (by simp [hv, s0]))⟩
  obtain ⟨j, rfl⟩ : ∃ j, i = j + 1 := ⟨i - 1, by omega⟩
  obtain ⟨r, r0, hw⟩ := before j rfl
  rcases im.eq_or_lt with e | lt
  · rw [e, last, sin_pi_div_two, cos_pi_div_two] at hw
    exact ⟨j, by omega, qp.trans (up _ _ (by simp [hw, r0]) (by simp [hw]))⟩
  obtain ⟨s, s0, hv⟩ := after lt
  rcases (add_nonneg r0 s0).eq_or_lt with z | z
  · have : r = 0 := by linarith
    refine ⟨j, by omega, qp.trans (le_of_eq ?_)⟩
    rw [hw, this]; simp
  · have c := cv.2 (mem_univ (v j)) (mem_univ (v (j + 1))) (show 0 ≤ s / (r + s) by positivity)
      (show 0 ≤ r / (r + s) by positivity) (by field_simp; ring)
    have mid : (s / (r + s)) • v j + (r / (r + s)) • v (j + 1) = p := by
      rw [hv, hw]; ext <;> simp <;> field_simp <;> ring
    rw [mid] at c
    have w1 : s / (r + s) + r / (r + s) = 1 := by field_simp; ring
    simp only [smul_eq_mul] at c
    rcases le_total (f (v j)) (f (v (j + 1))) with h | h
    · refine ⟨j + 1, lt, qp.trans (c.trans ?_)⟩
      have := mul_le_mul_of_nonneg_left h (show 0 ≤ s / (r + s) by positivity)
      rw [show r / (r + s) = 1 - s / (r + s) by linarith]; linarith
    · refine ⟨j, by omega, qp.trans (c.trans ?_)⟩
      have := mul_le_mul_of_nonneg_left h (show 0 ≤ r / (r + s) by positivity)
      rw [show s / (r + s) = 1 - r / (r + s) by linarith]; linarith

/-- **Theorem 4 (b)** of direct_lr_bounds.rst. With the slope `s w` at a place `p`, and any direction `u`: `below` is a number
that `-u · q` is not above on the figure, and `off` one that `(u - w) · (q - p)` is not above. -/
theorem figure_above_tangent {f : ℝ × ℝ → ℝ} (cv : ConvexOn ℝ univ f) {K : Set (ℝ × ℝ)} {p u w : ℝ × ℝ} {s : ℝ}
    (s0 : 0 < s) (slope : HasFDerivAt f
      (s • (w.1 • ContinuousLinearMap.fst ℝ ℝ ℝ + w.2 • ContinuousLinearMap.snd ℝ ℝ ℝ)) p) {below off : ℝ}
    (hb : ∀ q ∈ K, -(u.1 * q.1 + u.2 * q.2) ≤ below)
    (ho : ∀ q ∈ K, (u.1 - w.1) * (q.1 - p.1) + (u.2 - w.2) * (q.2 - p.2) ≤ off) {q : ℝ × ℝ} (hq : q ∈ K) :
    f p - s * (below + (u.1 * p.1 + u.2 * p.2) + off) ≤ f q := by
  have t := DirectLrBoundsReach.below_tangent cv.neg (mem_univ p) slope.neg (mem_univ q)
  have e : (-(s • (w.1 • ContinuousLinearMap.fst ℝ ℝ ℝ + w.2 • ContinuousLinearMap.snd ℝ ℝ ℝ))) (q - p) =
      -(s * (w.1 * (q.1 - p.1) + w.2 * (q.2 - p.2))) := rfl
  rw [e] at t
  simp only [Pi.neg_apply] at t
  have h1 := hb q hq; have h2 := ho q hq
  have : -(below + (u.1 * p.1 + u.2 * p.2) + off) ≤ w.1 * (q.1 - p.1) + w.2 * (q.2 - p.2) := by nlinarith
  nlinarith [mul_le_mul_of_nonneg_left this s0.le]

/-! ## The corollary on quantiles -/

/-- The chance to live beyond the time `t > 0` with the log odds `o` of having failed at 0, one over the scale `b` and `m` the
rest of the standard value: `(1 - f₀) S₀(b log t + m)`. -/
noncomputable def lives (L : Law) (o b m t : ℝ) : ℝ := (1 - share o) * L.S (b * log t + m)

lemma lives_eq (L : Law) (o b m t : ℝ) : both L (o, b * log t + m) = -log (lives L o b m t) := both_eq L o _

/-- `q` is the time by which the share `p` has failed: 0 where the share at 0 is at least that. -/
def FailedBy (L : Law) (p o b m q : ℝ) : Prop :=
  (p ≤ share o ∧ q = 0) ∨ (share o < p ∧ 0 < q ∧ lives L o b m q = 1 - p)

/-- There is one such time. -/
lemma failedBy_exists (L : Law) {p : ℝ} (p1 : p < 1) (o m : ℝ) {b : ℝ} (b0 : 0 < b) : ∃ q, FailedBy L p o b m q := by
  rcases le_or_gt p (share o) with h | h
  · exact ⟨0, Or.inl ⟨h, rfl⟩⟩
  have s1 : 0 < 1 - share o := by linarith [share_lt_one o]
  have r0 : 0 < (1 - p) / (1 - share o) := div_pos (by linarith) s1
  have r1 : (1 - p) / (1 - share o) < 1 := by rw [div_lt_one s1]; linarith
  obtain ⟨x, hx⟩ := (L.S_top.eventually (gt_mem_nhds r0)).exists
  obtain ⟨y, hy⟩ := (L.S_bot.eventually (lt_mem_nhds r1)).exists
  obtain ⟨e, he⟩ := mem_range_of_exists_le_of_exists_ge L.cont_S ⟨x, hx.le⟩ ⟨y, hy.le⟩
  refine ⟨exp ((e - m) / b), Or.inr ⟨h, exp_pos _, ?_⟩⟩
  rw [lives, log_exp, mul_div_cancel₀ _ b0.ne', sub_add_cancel, he, mul_div_cancel₀ _ s1.ne']

lemma lives_anti (L : Law) (o m : ℝ) {b s t : ℝ} (b0 : 0 < b) (s0 : 0 < s) (h : s < t) : lives L o b m t < lives L o b m s :=
  mul_lt_mul_of_pos_left (L.anti_S (by nlinarith [log_lt_log s0 h])) (by linarith [share_lt_one o])

lemma lives_pos (L : Law) (o b m t : ℝ) : 0 < lives L o b m t :=
  mul_pos (by linarith [share_lt_one o]) (L.S_pos _)

lemma lives_lt (L : Law) (o b m t : ℝ) : lives L o b m t < 1 - share o := by
  have : 0 < 1 - share o := by linarith [share_lt_one o]
  have h := L.S_lt_one (b * log t + m)
  rw [lives]; nlinarith

/-- For one member: the time is at most `v` exactly if as many have failed at `v`. -/
lemma failedBy_le_iff (L : Law) {p o b m q v : ℝ} (p1 : p < 1) (b0 : 0 < b) (v0 : 0 < v) (hq : FailedBy L p o b m q) :
    q ≤ v ↔ -log (1 - p) ≤ both L (o, b * log v + m) := by
  rw [lives_eq, neg_le_neg_iff, log_le_log_iff (lives_pos L o b m v) (by linarith)]
  rcases hq with ⟨h, rfl⟩ | ⟨h, q0, e⟩
  · exact ⟨fun _ => by linarith [lives_lt L o b m v], fun _ => v0.le⟩
  · rw [← e]
    refine ⟨fun hv => ?_, fun hv => ?_⟩
    · rcases hv.eq_or_lt with rfl | hv
      · exact le_rfl
      · exact (lives_anti L o m b0 q0 hv).le
    · by_contra hn; exact absurd (lives_anti L o m b0 v0 (not_le.1 hn)) (not_lt.2 hv)

/-- For one member: the time is at least `v` exactly if no more have failed at each time before `v`. -/
lemma le_failedBy_iff (L : Law) {p o b m q v : ℝ} (p1 : p < 1) (b0 : 0 < b) (v0 : 0 < v) (hq : FailedBy L p o b m q) :
    v ≤ q ↔ ∀ t, 0 < t → t < v → both L (o, b * log t + m) ≤ -log (1 - p) := by
  have one : ∀ t, both L (o, b * log t + m) ≤ -log (1 - p) ↔ 1 - p ≤ lives L o b m t := fun t => by
    rw [lives_eq, neg_le_neg_iff, log_le_log_iff (by linarith) (lives_pos L o b m t)]
  simp only [one]
  rcases hq with ⟨h, rfl⟩ | ⟨h, q0, e⟩
  · refine ⟨fun hv => absurd hv (not_le.2 v0), fun hv => ?_⟩
    have := hv (v / 2) (by positivity) (by linarith)
    linarith [lives_lt L o b m (v / 2)]
  · refine ⟨fun hv t t0 tv => ?_, fun hv => ?_⟩
    · rw [← e]; exact (lives_anti L o m b0 t0 (tv.trans_le hv)).le
    · by_contra hn
      have hn := not_le.1 hn
      have := hv ((q + v) / 2) (by positivity) (by linarith)
      rw [← e] at this
      exact absurd (lives_anti L o m b0 q0 (show q < (q + v) / 2 by linarith)) (not_lt.2 this)

/-- **Corollary** of Theorem 4 of direct_lr_bounds.rst. Over any set of members `x`, with the log odds `o x`, one over the
scale `b x > 0`, the rest `m x` of the standard value and the time `q x` by which the share `p` has failed: it is at most `v` at
every member exactly if `f` at `v` is at least `-log (1 - p)` at every one (so if its least is), and at least `v` at every member
exactly if `f` is at most that at every one and each time before `v` (so if its greatest is). -/
theorem quantile_ends {X : Type*} (L : Law) (R : Set X) {o b m q : X → ℝ} {p v : ℝ} (p1 : p < 1) (v0 : 0 < v)
    (hb : ∀ x ∈ R, 0 < b x) (hq : ∀ x ∈ R, FailedBy L p (o x) (b x) (m x) (q x)) :
    ((∀ x ∈ R, q x ≤ v) ↔ ∀ x ∈ R, -log (1 - p) ≤ both L (o x, b x * log v + m x)) ∧
    ((∀ x ∈ R, v ≤ q x) ↔ ∀ t, 0 < t → t < v → ∀ x ∈ R, both L (o x, b x * log t + m x) ≤ -log (1 - p)) := by
  refine ⟨forall₂_congr fun x hx => failedBy_le_iff L p1 (hb x hx) v0 (hq x hx), ?_⟩
  exact ⟨fun h t t0 tv x hx => (le_failedBy_iff L p1 (hb x hx) v0 (hq x hx)).1 (h x hx) t t0 tv,
    fun h x hx => (le_failedBy_iff L p1 (hb x hx) v0 (hq x hx)).2 fun t t0 tv => h t t0 tv x hx⟩

/-- **Corollary of Theorem 4, at the time 0**, of direct_lr_bounds.rst. At the time 0 only the share is left:
every member's time is 0 exactly if `log (1 + e^o)` is at least `-log (1 - p)` at each. -/
theorem quantile_ends_at_zero {X : Type*} (L : Law) (R : Set X) {o b m q : X → ℝ} {p : ℝ} (p1 : p < 1)
    (hq : ∀ x ∈ R, FailedBy L p (o x) (b x) (m x) (q x)) :
    (∀ x ∈ R, q x ≤ 0) ↔ ∀ x ∈ R, -log (1 - p) ≤ soft (o x) := by
  refine forall₂_congr fun x hx => ?_
  have e : soft (o x) = -log (1 - share (o x)) := by rw [log_one_sub_share]; ring
  rw [e, neg_le_neg_iff, log_le_log_iff (by linarith [share_lt_one (o x)]) (by linarith)]
  rcases hq x hx with ⟨h, h0⟩ | ⟨h, h0, -⟩
  · exact ⟨fun _ => by linarith, fun _ => h0.le⟩
  · exact ⟨fun h1 => absurd h1 (not_le.2 h0), fun h1 => absurd h1 (by linarith)⟩

end Surpyval.DirectLrBoundsZeros

#print axioms Surpyval.DirectLrBoundsZeros.once_closed_bounded
#print axioms Surpyval.DirectLrBoundsZeros.once_figure
#print axioms Surpyval.DirectLrBoundsZeros.both_rises_convex
#print axioms Surpyval.DirectLrBoundsZeros.figure_below_corners
#print axioms Surpyval.DirectLrBoundsZeros.figure_above_tangent
#print axioms Surpyval.DirectLrBoundsZeros.quantile_ends
#print axioms Surpyval.DirectLrBoundsZeros.quantile_ends_at_zero
