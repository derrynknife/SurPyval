import SurpyvalProofs.LimitedShareRows

/-!
# The fit in hand, and the triangles

Theorems 6 and 7 of `docs/proofs/limited_share.rst`: how far above a fit with a limited share any member can be. Both rest on one fact: `log(1 - e^u)` is below its tangents (`chance_tangent`).

`φ = log p ≤ 0`. In Theorem 6 the parameters `θ` of the family are of any kind, `P θ` is what the exact failures add, and for each unit still running there is `log F_θ(c)`: nothing is used of the family.
-/

open Real Set Filter Topology

namespace Surpyval.LimitedShareGap

open FirstPageLaw FirstPageRows LimitedShareRows

/-- The slope of `-log(1 - e^u)`: `e^u / (1 - e^u)`. -/
noncomputable def pull (u : ℝ) : ℝ := exp u / (1 - exp u)

lemma pull_pos {u : ℝ} (hu : u < 0) : 0 < pull u := div_pos (exp_pos _) (by linarith [exp_lt_one_iff.mpr hu])

/-- `h(u) = log(1 - e^u)` is below its tangent at `v`, and touches it nowhere else. -/
lemma chance_tangent {u v : ℝ} (hu : u < 0) (hv : v < 0) : log (1 - exp u) ≤ log (1 - exp v) - pull v * (u - v) ∧ (u ≠ v → log (1 - exp u) < log (1 - exp v) - pull v * (u - v)) := by
  have a : 0 < 1 - exp u := by linarith [exp_lt_one_iff.mpr hu]
  have b : 0 < 1 - exp v := by linarith [exp_lt_one_iff.mpr hv]
  have h1 := log_le_sub_one_of_pos (div_pos a b)
  rw [log_div a.ne' b.ne'] at h1
  have e1 : exp u = exp v * exp (u - v) := by rw [← exp_add]; ring_nf
  have e2 : (1 - exp u) / (1 - exp v) - 1 = -(pull v * (exp (u - v) - 1)) := by unfold pull; rw [e1]; field_simp; ring
  have hp := pull_pos hv
  constructor
  · have := mul_le_mul_of_nonneg_left (add_one_le_exp (u - v)) hp.le
    linarith
  · intro hne
    have := mul_lt_mul_of_pos_left (add_one_lt_exp (sub_ne_zero.mpr hne)) hp
    linarith

/-! ## Theorem 6 -/

section Hand

variable {Θ : Type*} (P : Θ → ℝ) (nF : ℝ) (run : List (ℝ × (Θ → ℝ)))

/-- The log-likelihood at `(θ, φ)`: `run` has for each unit still running its weight and `log F_θ(c)`. -/
noncomputable def handLik (θ : Θ) (φ : ℝ) : ℝ := P θ + nF * φ + (run.map fun j => j.1 * log (1 - exp (φ + j.2 θ))).sum

/-- `w_j` summed: `W`. -/
noncomputable def pullSum (θ : Θ) (φ : ℝ) : ℝ := (run.map fun j => j.1 * pull (φ + j.2 θ)).sum

/-- `U(θ)`, with the weights `w_j` of `(θ₀, φ₀)`. -/
noncomputable def tiltLik (θ₀ : Θ) (φ₀ : ℝ) (θ : Θ) : ℝ := P θ - (run.map fun j => j.1 * pull (φ₀ + j.2 θ₀) * j.2 θ).sum

variable {P nF run}

/-- **The tangents, added up**: for every member the log-likelihood is at most that at `(θ₀, φ₀)`, and `(n_F - W) (φ - φ₀) + U(θ) - U(θ₀)`. -/
lemma tangents {Ω : Set Θ} (hrun : ∀ j ∈ run, 0 < j.1 ∧ ∀ θ ∈ Ω, j.2 θ < 0) {θ₀ θ : Θ} (h₀ : θ₀ ∈ Ω) (hθ : θ ∈ Ω) {φ₀ φ : ℝ} (hφ₀ : φ₀ ≤ 0) (hφ : φ ≤ 0) :
    handLik P nF run θ φ ≤ handLik P nF run θ₀ φ₀ + (nF - pullSum run θ₀ φ₀) * (φ - φ₀) + (tiltLik P run θ₀ φ₀ θ - tiltLik P run θ₀ φ₀ θ₀) := by
  have key : (run.map fun j => j.1 * log (1 - exp (φ + j.2 θ))).sum ≤ (run.map fun j => j.1 * log (1 - exp (φ₀ + j.2 θ₀))).sum - pullSum run θ₀ φ₀ * (φ - φ₀) - ((run.map fun j => j.1 * pull (φ₀ + j.2 θ₀) * j.2 θ).sum - (run.map fun j => j.1 * pull (φ₀ + j.2 θ₀) * j.2 θ₀).sum) := by
    unfold pullSum
    induction run with
    | nil => simp
    | cons j run ih =>
      have ih := ih fun i hi => hrun i (List.mem_cons_of_mem _ hi)
      obtain ⟨hn, hj⟩ := hrun j List.mem_cons_self
      have := mul_le_mul_of_nonneg_left (chance_tangent (u := φ + j.2 θ) (v := φ₀ + j.2 θ₀) (by linarith [hj θ hθ]) (by linarith [hj θ₀ h₀])).1 hn.le
      simp only [List.map_cons, List.sum_cons]
      linarith
  unfold handLik tiltLik
  linarith

/-- The log-likelihood in `φ` alone is below its tangent at `φ₀`. -/
lemma tangent_phi {θ : Θ} (hrun : ∀ j ∈ run, 0 < j.1 ∧ j.2 θ < 0) {φ₀ φ : ℝ} (hφ₀ : φ₀ ≤ 0) (hφ : φ ≤ 0) : handLik P nF run θ φ ≤ handLik P nF run θ φ₀ + (nF - pullSum run θ φ₀) * (φ - φ₀) := by
  have := tangents (P := P) (nF := nF) (run := run) (Ω := {θ}) (θ₀ := θ) (θ := θ) (fun j hj => ⟨(hrun j hj).1, fun θ' h => by rw [show θ' = θ from h]; exact (hrun j hj).2⟩) rfl rfl hφ₀ hφ
  linarith

/-- The slope of the log-likelihood in `φ` is `n_F - W`. -/
lemma slope_phi {θ : Θ} (hrun : ∀ j ∈ run, 0 < j.1 ∧ j.2 θ < 0) {φ : ℝ} (hφ : φ ≤ 0) : HasDerivAt (fun φ => handLik P nF run θ φ) (nF - pullSum run θ φ) φ := by
  have key : HasDerivAt (fun φ => (run.map fun j => j.1 * log (1 - exp (φ + j.2 θ))).sum) (-pullSum run θ φ) φ := by
    unfold pullSum
    induction run with
    | nil => simpa using hasDerivAt_const φ (0 : ℝ)
    | cons j run ih =>
      have ih := ih fun i hi => hrun i (List.mem_cons_of_mem _ hi)
      obtain ⟨-, hj⟩ := hrun j List.mem_cons_self
      have a : 1 - exp (φ + j.2 θ) ≠ 0 := by have := exp_lt_one_iff.mpr (by linarith : φ + j.2 θ < 0); linarith
      have d : HasDerivAt (fun φ => 1 - exp (φ + j.2 θ)) (-exp (φ + j.2 θ)) φ := by simpa using (((hasDerivAt_id φ).add_const (j.2 θ)).exp).const_sub 1
      simp only [List.map_cons, List.sum_cons]
      refine (((d.log a).const_mul j.1).add ih).congr_deriv ?_
      unfold pull; ring
  have d : HasDerivAt (fun φ => P θ + nF * φ) nF φ := by simpa using ((hasDerivAt_id φ).const_mul nF).const_add (P θ)
  exact (d.add key).congr_deriv (by ring)

/-- **Theorem 6** of limited_share.rst. Let `(θ̂, φ₀)` be what a search returned. Take any `φ₁ ≤ 0` for which the weights `w_j` at `(θ̂, φ₁)` have a sum `W ≤ n_F`, and let `Δ` be a number with `U(θ) - U(θ̂) ≤ Δ` for every `θ`. Then no member is more than `Δ + (n_F - W) |φ₁| + |s (φ₁ - φ₀)|` above that at
`(θ̂, φ₀)`, `s` the slope in `φ` there (`slope_phi`). -/
theorem limited_share_gap {Ω : Set Θ} (hrun : ∀ j ∈ run, 0 < j.1 ∧ ∀ θ ∈ Ω, j.2 θ < 0) {θ₀ : Θ} (h₀ : θ₀ ∈ Ω) {φ₀ φ₁ Δ : ℝ} (hφ₀ : φ₀ ≤ 0) (hφ₁ : φ₁ ≤ 0) (hW : pullSum run θ₀ φ₁ ≤ nF) (hΔ : ∀ θ ∈ Ω, tiltLik P run θ₀ φ₁ θ - tiltLik P run θ₀ φ₁ θ₀ ≤ Δ)
    {θ : Θ} (hθ : θ ∈ Ω) {φ : ℝ} (hφ : φ ≤ 0) :
    handLik P nF run θ φ ≤ handLik P nF run θ₀ φ₀ + (Δ + (nF - pullSum run θ₀ φ₁) * |φ₁| + |(nF - pullSum run θ₀ φ₀) * (φ₁ - φ₀)|) := by
  have h1 := tangents (P := P) (nF := nF) hrun h₀ hθ hφ₁ hφ
  have h2 := tangent_phi (P := P) (nF := nF) (run := run) (θ := θ₀) (fun j hj => ⟨(hrun j hj).1, (hrun j hj).2 _ h₀⟩) hφ₀ hφ₁
  have h3 : (nF - pullSum run θ₀ φ₁) * (φ - φ₁) ≤ (nF - pullSum run θ₀ φ₁) * |φ₁| := mul_le_mul_of_nonneg_left (by rw [abs_of_nonpos hφ₁]; linarith) (by linarith)
  linarith [hΔ θ hθ, le_abs_self ((nF - pullSum run θ₀ φ₀) * (φ₁ - φ₀))]

end Hand

/-! ## Theorem 7 -/

/-- A concave function is below its tangent plane. -/
lemma below_tangent {X : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X] {S : Set X} {C : X → ℝ} (hc : ConcaveOn ℝ S C) {x y : X} (hx : x ∈ S) (hy : y ∈ S) {C' : X →L[ℝ] ℝ} (hd : HasFDerivAt C C' x) : C y ≤ C x + C' (y - x) := by
  -- along the line from `x` to `y`
  have hl : ∀ t ∈ Icc (0 : ℝ) 1, C x + t * (C y - C x) ≤ C (x + t • (y - x)) := fun t ht => by
    have := hc.2 hx hy (sub_nonneg.mpr ht.2) ht.1 (by ring)
    simp only [smul_eq_mul] at this
    have e : (1 - t) • x + t • y = x + t • (y - x) := by rw [sub_smul, one_smul, smul_sub]; abel
    rw [e] at this; linarith
  have d : HasDerivAt (fun t : ℝ => C (x + t • (y - x)) - t * (C y - C x)) (C' (y - x) - (C y - C x)) 0 := by
    have l : HasDerivAt (fun t : ℝ => x + t • (y - x)) (y - x) 0 := by simpa using ((hasDerivAt_id (0 : ℝ)).smul_const (y - x)).const_add x
    have h1 : HasFDerivAt C C' (x + (0 : ℝ) • (y - x)) := by simpa using hd
    have h2 := h1.comp_hasDerivAt (0 : ℝ) l
    exact h2.sub (by simpa using (hasDerivAt_id (0 : ℝ)).mul_const (C y - C x))
  by_contra hcon
  have hneg : C' (y - x) - (C y - C x) < 0 := by linarith [not_le.mp hcon]
  have h1 := (hasDerivAt_iff_tendsto_slope.mp d).eventually (gt_mem_nhds hneg)
  obtain ⟨t, ⟨h2, h3⟩, h4⟩ := (((h1.filter_mono (nhdsWithin_mono 0 fun z hz => ne_of_gt hz)).and (mem_nhdsWithin_of_mem_nhds (Iio_mem_nhds (zero_lt_one' ℝ)))).and (self_mem_nhdsWithin (s := Ioi (0 : ℝ)))).exists
  have h4 : 0 < t := h4
  rw [slope_def_field] at h2
  have h5 := hl t ⟨h4.le, le_of_lt h3⟩
  simp only [zero_smul, add_zero, zero_mul, sub_zero] at h2
  have h6 : 0 ≤ (C (x + t • (y - x)) - t * (C y - C x) - C x) / t := div_nonneg (by linarith) h4.le
  linarith

variable (L : Law)

/-- `log Φ(b c - a)`, also for `b = 0`. -/
noncomputable def logShare (c : ℝ) (t : ℝ × ℝ) : ℝ := log (L.F (t.2 * c - t.1))

/-- It is concave in `(a, b)`. -/
lemma logShare_mix (c : ℝ) {α : Fin 3 → ℝ} (h0 : ∀ k, 0 ≤ α k) (h1 : ∑ k, α k = 1) (t : Fin 3 → ℝ × ℝ) : ∑ k, α k * logShare L c (t k) ≤ logShare L c (∑ k, α k • t k) := by
  have hc : ConcaveOn ℝ univ fun w => log (L.F w) := by
    refine ⟨convex_univ, fun x _ y _ s r hs hr hsr => ?_⟩
    rcases eq_or_lt_of_le hs with rfl | hs
    · obtain rfl : r = 1 := by linarith
      simp
    rcases eq_or_lt_of_le hr with rfl | hr
    · obtain rfl : s = 1 := by linarith
      simp
    by_cases hxy : x = y
    · subst hxy; rw [← add_smul, ← add_smul, hsr, one_smul, one_smul]
    · have := L.below_log_concave hxy hs hr hsr
      simp only [Law.chance, Law.Fe_coe, Law.Fe_bot, sub_zero] at this
      exact this.le
  have h := hc.le_map_sum (t := Finset.univ) (w := α) (p := fun k => (t k).2 * c - (t k).1) (fun k _ => h0 k) h1 fun k _ => mem_univ _
  simp only [smul_eq_mul] at h
  have e : ∑ k, α k * ((t k).2 * c - (t k).1) = (∑ k, α k • t k).2 * c - (∑ k, α k • t k).1 := by
    rw [Prod.snd_sum, Prod.fst_sum, Finset.sum_mul, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun k _ => by simp only [Prod.smul_snd, Prod.smul_fst, smul_eq_mul]; ring
  rw [e] at h; exact h

/-- The bound of Theorem 7 at one corner `t` of the triangle. `run` has for each unit still running its time, its weight and the number `u`. -/
noncomputable def cornerBound (D : ShareData) (t₀ : ℝ × ℝ) (C' : ℝ × ℝ →L[ℝ] ℝ) (φ₁ : ℝ) (u : ℝ × ℝ → ℝ) (t : ℝ × ℝ) : ℝ :=
  ell L D.failed t₀ + C' (t - t₀) + nF D * φ₁ + (nF D - (D.running.map fun c => c.2 * pull (φ₁ + u c)).sum) * |φ₁| + (D.running.map fun c => c.2 * log (1 - exp (φ₁ + u c))).sum - (D.running.map fun c => c.2 * pull (φ₁ + u c) * (logShare L c.1 t - u c)).sum

/-- **Theorem 7** of limited_share.rst. Let `t = (a, b)` be in a triangle with the corners `t_1, t_2, t_3` (`t = Σ α_k t_k`), let `t₀` have `b > 0` and `C` the slope `C'` there, let `φ₁ ≤ 0`, and for each running row let `u` be a number with `φ₁ + u < 0`. Let the weights `w = n e^(φ₁ + u) / (1 - e^(φ₁ + u))` have a sum of at most
`n_F`. Then the log-likelihood of every member with that `t` is at most the highest of the three corner bounds. -/
theorem limited_share_triangle {D : ShareData} (hD : D.Legal) {t₀ : ℝ × ℝ} (ht₀ : t₀ ∈ half) {C' : ℝ × ℝ →L[ℝ] ℝ} (hC : HasFDerivAt (ell L D.failed) C' t₀) {φ₁ : ℝ} (hφ₁ : φ₁ ≤ 0) {u : ℝ × ℝ → ℝ} (hu : ∀ c ∈ D.running, φ₁ + u c < 0)
    (hW : (D.running.map fun c => c.2 * pull (φ₁ + u c)).sum ≤ nF D) (t : Fin 3 → ℝ × ℝ) {α : Fin 3 → ℝ} (h0 : ∀ k, 0 ≤ α k) (h1 : ∑ k, α k = 1) {p : ℝ} (hq : (p, ∑ k, α k • t k) ∈ members) :
    ∃ k, limLik L D (p, ∑ k, α k • t k) ≤ cornerBound L D t₀ C' φ₁ u (t k) := by
  set x := ∑ k, α k • t k with hx
  have hp : 0 < p := hq.1.1
  have hφ : log p ≤ 0 := log_nonpos hp.le hq.1.2
  have hl : ∀ row ∈ D.failed, row.Legal := fun row hr => (hD.1 row hr).1
  have k1 := below_tangent (first_concave L hl) ht₀ hq.2 hC
  -- the running rows, below their tangents, with the linear function in the place of `log Φ`
  have k2 : (runLik D fun c => p * L.F (x.2 * c - x.1)) ≤ (D.running.map fun c => c.2 * log (1 - exp (φ₁ + u c))).sum - (D.running.map fun c => c.2 * pull (φ₁ + u c)).sum * (log p - φ₁) - ∑ k, α k * (D.running.map fun c => c.2 * pull (φ₁ + u c) * (logShare L c.1 (t k) - u c)).sum := by
    have hr := hD.2
    clear hD hl hW hC k1
    unfold runLik
    generalize D.running = l at hu hr ⊢
    induction l with
    | nil => simp
    | cons c l ih =>
      have ih := ih (fun d hd => hu d (List.mem_cons_of_mem _ hd)) fun d hd => hr d (List.mem_cons_of_mem _ hd)
      have hn := hr c List.mem_cons_self
      have hv := hu c List.mem_cons_self
      set lin := ∑ k, α k * logShare L c.1 (t k) with hlin
      have m1 : lin ≤ logShare L c.1 x := logShare_mix L c.1 h0 h1 t
      have m2 : logShare L c.1 x < 0 := log_neg (L.F_pos _) (L.F_lt_one _)
      have m3 : p * L.F (x.2 * c.1 - x.1) = exp (log p + logShare L c.1 x) := by rw [exp_add, exp_log hp]; unfold logShare; rw [exp_log (L.F_pos _)]
      have m4 : log (1 - p * L.F (x.2 * c.1 - x.1)) ≤ log (1 - exp (log p + lin)) := by
        rw [m3]
        refine log_le_log (by linarith [exp_lt_one_iff.mpr (by linarith : log p + logShare L c.1 x < 0)]) ?_
        linarith [exp_le_exp.mpr (by linarith : log p + lin ≤ log p + logShare L c.1 x)]
      have m5 := (chance_tangent (u := log p + lin) (v := φ₁ + u c) (by linarith) hv).1
      have m6 := mul_le_mul_of_nonneg_left (m4.trans m5) hn.le
      have e : ∑ k, α k * (c.2 * pull (φ₁ + u c) * (logShare L c.1 (t k) - u c)) = c.2 * pull (φ₁ + u c) * (lin - u c) := by
        have : ∑ k, α k * (c.2 * pull (φ₁ + u c) * (logShare L c.1 (t k) - u c)) = c.2 * pull (φ₁ + u c) * (∑ k, α k * logShare L c.1 (t k) - u c * ∑ k, α k) := by
          rw [Finset.mul_sum, ← Finset.sum_sub_distrib, Finset.mul_sum]; exact Finset.sum_congr rfl fun k _ => by ring
        rw [this, h1, mul_one]
      simp only [List.map_cons, List.sum_cons, mul_add, Finset.sum_add_distrib]
      rw [e]; linarith
  -- so the log-likelihood is at most the mean of the three
  have mean : limLik L D (p, x) ≤ ∑ k, α k * cornerBound L D t₀ C' φ₁ u (t k) := by
    have e1 : ∑ k, α k * cornerBound L D t₀ C' φ₁ u (t k) = (ell L D.failed t₀ + nF D * φ₁ + (nF D - (D.running.map fun c => c.2 * pull (φ₁ + u c)).sum) * |φ₁| + (D.running.map fun c => c.2 * log (1 - exp (φ₁ + u c))).sum) + C' (x - t₀) - ∑ k, α k * (D.running.map fun c => c.2 * pull (φ₁ + u c) * (logShare L c.1 (t k) - u c)).sum := by
      have e2 : C' (x - t₀) = ∑ k, α k * C' (t k - t₀) := by
        rw [map_sub, hx, map_sum]
        simp only [map_smul, smul_eq_mul, map_sub, mul_sub, Finset.sum_sub_distrib]
        rw [← Finset.sum_mul, h1, one_mul]
      rw [e2]
      unfold cornerBound
      have : ∀ A : ℝ, A = ∑ k, α k * A := fun A => by rw [← Finset.sum_mul, h1, one_mul]
      rw [this (ell L D.failed t₀ + nF D * φ₁ + (nF D - (D.running.map fun c => c.2 * pull (φ₁ + u c)).sum) * |φ₁| + (D.running.map fun c => c.2 * log (1 - exp (φ₁ + u c))).sum), ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun k _ => by ring
    rw [e1]
    unfold limLik
    have k3 : (nF D - (D.running.map fun c => c.2 * pull (φ₁ + u c)).sum) * (log p - φ₁) ≤ (nF D - (D.running.map fun c => c.2 * pull (φ₁ + u c)).sum) * |φ₁| := mul_le_mul_of_nonneg_left (by rw [abs_of_nonpos hφ₁]; linarith) (by linarith)
    simp only
    linarith
  by_contra hcon
  push Not at hcon
  have : ∑ k, α k * cornerBound L D t₀ C' φ₁ u (t k) < ∑ k, α k * limLik L D (p, x) := by
    refine Finset.sum_lt_sum (fun k _ => mul_le_mul_of_nonneg_left (hcon k).le (h0 k)) ?_
    obtain ⟨k, -, hk⟩ : ∃ k ∈ Finset.univ, 0 < α k := by
      by_contra hn; push Not at hn
      have := Finset.sum_nonpos hn; rw [h1] at this; linarith
    exact ⟨k, Finset.mem_univ k, mul_lt_mul_of_pos_left (hcon k) hk⟩
  rw [← Finset.sum_mul, h1, one_mul] at this
  linarith

end Surpyval.LimitedShareGap

#print axioms Surpyval.LimitedShareGap.limited_share_gap
#print axioms Surpyval.LimitedShareGap.limited_share_triangle
