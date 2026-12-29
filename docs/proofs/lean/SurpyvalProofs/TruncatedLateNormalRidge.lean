import SurpyvalProofs.TruncatedLateNormalCurve
import SurpyvalProofs.LateNormal

/-!
# Failures and running units with late entry: one flat place at most

Step 3 of the proof of Theorem 8a of `docs/proofs/truncated.rst`, on the line `z = β y + c`, `β = 1 / σ`, `c = -μ / σ`. A `Life` is `n` units that were watched from `u` (`none`: all along) to `y` and failed there (`f = n`) or not (`f = 0`).

* `late_normal_bend_neg`: where both slopes are 0 the second slope is below 0 in every direction. It is the page's `G'' < 0`, for every `γ` and not only for that of the ridge; the integrals over the time watched are differences at its ends (`Rest`).
* `late_normal_ridge_best`: so such a place is higher than any other. The page has the slope of `G`; here the lowest place of `G` between two such places does it, which needs no slope of the ridge.
-/

open Real Set Filter Topology

namespace Surpyval.TruncatedLateNormalRidge

open TruncatedLateNormalCurve

/-- The first and the second slope of the hazard. -/
noncomputable def h1 (z : ℝ) : ℝ := hazN z * (hazN z - z)
noncomputable def h2 (z : ℝ) : ℝ := hazN z * ((hazN z - z) ^ 2 + hazN z * (hazN z - z) - 1)

lemma hasDeriv_h1 (z : ℝ) : HasDerivAt h1 (h2 z) z := hasDeriv_hazN2 z

/-! ## Step 3: the sums over the time watched, by their ends -/

/-- What the curvature of the time watched is more than the slopes explain, up to the place `v`: its slope is `α g (τ² / M - D)`. -/
noncomputable def Rest (v0 v : ℝ) : ℝ := h1 v * (v - X v0) ^ 2 + (K v0 + e v0 * X v0) * hazN v - e v0 * (v * hazN v)

lemma hasDeriv_Rest (v0 v : ℝ) : HasDerivAt (Rest v0) (hazN v / M v * ((X v - X v0) ^ 2 / M v - D v0 v)) v := by
  have hM := (M_pos v).ne'
  have d := (((hasDeriv_h1 v).mul (((hasDerivAt_id v).sub_const (X v0)).pow 2)).add ((hasDeriv_hazN v).const_mul (K v0 + e v0 * X v0))).sub (((hasDerivAt_id v).mul (hasDeriv_hazN v)).const_mul (e v0))
  refine d.congr_deriv ?_
  have hg := (sub_pos.2 (lt_hazN v)).ne'
  have eg : hazN v - v = 1 / M v := by unfold M; field_simp
  have ea : hazN v = v + 1 / M v := by linarith
  simp only [id, Pi.pow_apply]; push_cast
  unfold h1 h2 D X K N
  rw [eg]
  generalize hazN v = a at *
  subst ea
  field_simp; ring

lemma Rest_mono (v0 : ℝ) : StrictMono (Rest v0) := by
  have key : ∀ v, v ≠ v0 → 0 < hazN v / M v * ((X v - X v0) ^ 2 / M v - D v0 v) := fun v hv => mul_pos (div_pos (hazN_pos v) (M_pos v)) (sub_pos.2 (D_above hv))
  have hc : Continuous (Rest v0) := continuous_iff_continuousAt.2 fun v => (hasDeriv_Rest v0 v).continuousAt
  have a : StrictMonoOn (Rest v0) (Iic v0) := strictMonoOn_of_deriv_pos (convex_Iic v0) hc.continuousOn fun x hx => by
    rw [interior_Iic] at hx; rw [(hasDeriv_Rest v0 x).deriv]; exact key x (show x < v0 from hx).ne
  have b : StrictMonoOn (Rest v0) (Ici v0) := strictMonoOn_of_deriv_pos (convex_Ici v0) hc.continuousOn fun x hx => by
    rw [interior_Ici] at hx; rw [(hasDeriv_Rest v0 x).deriv]; exact key x (show v0 < x from hx).ne'
  exact a.Iic_union_Ici b

/-- It is 0 at the far left. -/
lemma Rest_far (v0 : ℝ) : Tendsto (Rest v0) atBot (𝓝 0) := by
  have t0 : Tendsto (fun v : ℝ => bell v) atBot (𝓝 0) := (sq_bell _ sq_atBot).2
  have ht : Tendsto tailN atBot (𝓝 allArea) := by have := area_atBot.const_sub allArea; rwa [sub_zero] at this
  have hA := allArea_pos.ne'
  -- any power times the bell goes to 0
  have p : ∀ n : ℕ, Tendsto (fun v : ℝ => v ^ n * bell v) atBot (𝓝 0) := fun n => by
    have h := tendsto_pow_mul_exp_neg_atTop_nhds_zero n
    have h := h.comp tendsto_neg_atBot_atTop
    refine squeeze_zero_norm' ?_ h
    filter_upwards [eventually_le_atBot (-2:ℝ)] with v hv
    rw [norm_mul, norm_pow, norm_of_nonneg (bell_pos v).le, Function.comp]
    have : ‖v‖ = -v := by rw [norm_eq_abs, abs_of_nonpos (by linarith)]
    rw [this]
    refine mul_le_mul_of_nonneg_left (exp_le_exp.2 (by nlinarith)) (pow_nonneg (by linarith) n)
  have q : ∀ n : ℕ, Tendsto (fun v : ℝ => v ^ n * hazN v) atBot (𝓝 0) := fun n => by
    have h := (p n).div ht hA
    rw [zero_div] at h
    refine h.congr fun v => ?_
    simp only [Pi.div_apply, hazN]; ring
  have q0 : Tendsto hazN atBot (𝓝 0) := by simpa using q 0
  have q1 : Tendsto (fun v : ℝ => v * hazN v) atBot (𝓝 0) := by simpa using q 1
  -- `h1 v (v - A)²` is `(hazN v (v - A)²) hazN v - (v hazN v) (v - A)²`
  have r : Tendsto (fun v => h1 v * (v - X v0) ^ 2) atBot (𝓝 0) := by
    have a := ((q 2).sub (q1.const_mul (2 * X v0))).add (q0.const_mul (X v0 ^ 2))
    have b := ((q 3).sub ((q 2).const_mul (2 * X v0))).add (q1.const_mul (X v0 ^ 2))
    have h := (a.mul q0).sub b
    refine (h.congr fun v => ?_).trans (by norm_num)
    unfold h1; ring
  have h := (r.add (q0.const_mul (K v0 + e v0 * X v0))).sub (q1.const_mul (e v0))
  refine h.trans (by norm_num)

lemma Rest_pos (v0 v : ℝ) : 0 < Rest v0 v := by
  have : 0 ≤ Rest v0 (v - 1) := le_of_tendsto (Rest_far v0) (by filter_upwards [eventually_le_atBot (v - 1)] with x hx using (Rest_mono v0).monotone hx)
  exact this.trans_lt (Rest_mono v0 (by linarith))

/-- The failures' part: `w + q = g D`. -/
lemma fail_part (v0 v : ℝ) : 0 ≤ 1 - (v - X v0) ^ 2 * (h1 v - 1) + (-(K v0 + e v0 * X v0) * (hazN v - v) + e v0 * (1 + v * (hazN v - v))) := by
  have hM := (M_pos v).ne'
  have hD : 0 ≤ D v0 v := by
    by_cases h : v = v0
    · rw [h, D_zero]
    · exact (curve_between h).1.le
  have hg := (sub_pos.2 (lt_hazN v)).ne'
  have eg : hazN v - v = 1 / M v := by unfold M; field_simp
  have ea : hazN v = v + 1 / M v := by linarith
  have : 1 - (v - X v0) ^ 2 * (h1 v - 1) + (-(K v0 + e v0 * X v0) * (hazN v - v) + e v0 * (1 + v * (hazN v - v))) = D v0 v / M v := by
    unfold h1 D X K N
    rw [eg]
    generalize hazN v = a at *
    subst ea
    field_simp; ring
  rw [this]; exact div_nonneg hD (M_pos v).le

/-! ## The rows -/

/-- `n` units watched from `u` (`none`: all along) to `y`; `f = n` if they failed there, 0 if not. -/
structure Life where
  n : ℝ
  f : ℝ
  y : ℝ
  u : Option ℝ

/-- A failure is after the start of its watch; a unit still running not before it. -/
def Life.Legal (w : Life) : Prop := 0 < w.n ∧ ((w.f = w.n ∧ ∀ u ∈ w.u, u < w.y) ∨ (w.f = 0 ∧ ∀ u ∈ w.u, u ≤ w.y))

/-- `F` at the start, 0 where there is none. -/
def atStart (u : Option ℝ) (F : ℝ → ℝ) : ℝ := u.elim 0 F

/-- What the units add to the log-likelihood, but for a number that no parameter is in. -/
noncomputable def Life.val (w : Life) (b c : ℝ) : ℝ :=
  w.f * (log b + log (hazN (b * w.y + c))) - w.n * (cumN (b * w.y + c) - w.u.elim (-log allArea) fun u => cumN (b * u + c))

/-- The slopes in `β` and in `c`. -/
noncomputable def Life.sb (w : Life) (b c : ℝ) : ℝ :=
  w.f * (1 / b + w.y * (hazN (b * w.y + c) - (b * w.y + c))) - w.n * (w.y * hazN (b * w.y + c) - atStart w.u fun u => u * hazN (b * u + c))
noncomputable def Life.sc (w : Life) (b c : ℝ) : ℝ :=
  w.f * (hazN (b * w.y + c) - (b * w.y + c)) - w.n * (hazN (b * w.y + c) - atStart w.u fun u => hazN (b * u + c))

/-- The second slopes. -/
noncomputable def Life.bb (w : Life) (b c : ℝ) : ℝ :=
  w.f * (-(1 / b ^ 2) + w.y ^ 2 * (h1 (b * w.y + c) - 1)) - w.n * (w.y ^ 2 * h1 (b * w.y + c) - atStart w.u fun u => u ^ 2 * h1 (b * u + c))
noncomputable def Life.bc (w : Life) (b c : ℝ) : ℝ :=
  w.f * (w.y * (h1 (b * w.y + c) - 1)) - w.n * (w.y * h1 (b * w.y + c) - atStart w.u fun u => u * h1 (b * u + c))
noncomputable def Life.cc (w : Life) (b c : ℝ) : ℝ :=
  w.f * (h1 (b * w.y + c) - 1) - w.n * (h1 (b * w.y + c) - atStart w.u fun u => h1 (b * u + c))

lemma line_d (b c h k y t : ℝ) : HasDerivAt (fun t => (b + t * h) * y + (c + t * k)) (h * y + k) t := by
  have a := ((((hasDerivAt_id t).mul_const h).const_add b).mul_const y).add (((hasDerivAt_id t).mul_const k).const_add c)
  exact a.congr_deriv (by ring)

lemma hasDeriv_logH (z : ℝ) : HasDerivAt (fun z => log (hazN z)) (hazN z - z) z :=
  ((hasDeriv_hazN z).log (hazN_pos z).ne').congr_deriv (mul_div_cancel_left₀ _ (hazN_pos z).ne')

/-- Along a line. -/
lemma Life.along (w : Life) {b c h k t : ℝ} (hb : 0 < b + t * h) : HasDerivAt (fun t => w.val (b + t * h) (c + t * k)) (h * w.sb (b + t * h) (c + t * k) + k * w.sc (b + t * h) (c + t * k)) t := by
  obtain ⟨n, f, y, u⟩ := w
  have db : HasDerivAt (fun t => b + t * h) h t := (((hasDerivAt_id t).mul_const h).const_add b).congr_deriv (by ring)
  have z := line_d b c h k y t
  have a := ((db.log hb.ne').add ((hasDeriv_logH _).comp t z)).const_mul f
  cases u with
  | none =>
    refine (a.sub ((((hasDeriv_cumN _).comp t z).sub_const (-log allArea)).const_mul n)).congr_deriv ?_
    simp only [Life.sb, Life.sc, atStart, Option.elim]; field_simp; ring
  | some u =>
    refine (a.sub ((((hasDeriv_cumN _).comp t z).sub ((hasDeriv_cumN _).comp t (line_d b c h k u t))).const_mul n)).congr_deriv ?_
    simp only [Life.sb, Life.sc, atStart, Option.elim]; field_simp; ring

lemma Life.along2 (w : Life) {b c h k t : ℝ} (hb : 0 < b + t * h) : HasDerivAt (fun t => h * w.sb (b + t * h) (c + t * k) + k * w.sc (b + t * h) (c + t * k))
    (h ^ 2 * w.bb (b + t * h) (c + t * k) + 2 * h * k * w.bc (b + t * h) (c + t * k) + k ^ 2 * w.cc (b + t * h) (c + t * k)) t := by
  obtain ⟨n, f, y, u⟩ := w
  have db : HasDerivAt (fun t => b + t * h) h t := (((hasDerivAt_id t).mul_const h).const_add b).congr_deriv (by ring)
  have z := line_d b c h k y t
  have dH := (hasDeriv_hazN ((b + t * h) * y + (c + t * k))).comp t z
  have a1 := (((hasDerivAt_const t (1:ℝ)).div db hb.ne').add ((dH.sub z).const_mul y)).const_mul f
  have a2 := (dH.sub z).const_mul f
  cases u with
  | none =>
    refine (((a1.sub ((((dH.const_mul y).sub_const 0)).const_mul n)).const_mul h).add ((a2.sub ((dH.sub_const 0).const_mul n)).const_mul k)).congr_deriv ?_
    simp only [Life.bb, Life.bc, Life.cc, atStart, Option.elim, h1]; field_simp; ring
  | some u =>
    have dU := (hasDeriv_hazN ((b + t * h) * u + (c + t * k))).comp t (line_d b c h k u t)
    refine (((a1.sub (((dH.const_mul y).sub (dU.const_mul u)).const_mul n)).const_mul h).add ((a2.sub ((dH.sub dU).const_mul n)).const_mul k)).congr_deriv ?_
    simp only [Life.bb, Life.bc, Life.cc, atStart, Option.elim, h1]; field_simp; ring

variable {ι : Type*} [Fintype ι]

/-- The sums over the rows. -/
noncomputable def lik (W : ι → Life) (b c : ℝ) : ℝ := ∑ i, (W i).val b c
noncomputable def Sb (W : ι → Life) (b c : ℝ) : ℝ := ∑ i, (W i).sb b c
noncomputable def Sc (W : ι → Life) (b c : ℝ) : ℝ := ∑ i, (W i).sc b c
noncomputable def Bb (W : ι → Life) (b c : ℝ) : ℝ := ∑ i, (W i).bb b c
noncomputable def Bc (W : ι → Life) (b c : ℝ) : ℝ := ∑ i, (W i).bc b c
noncomputable def Cc (W : ι → Life) (b c : ℝ) : ℝ := ∑ i, (W i).cc b c

/-- The second slope in the direction `(h, k)`. -/
noncomputable def bend (W : ι → Life) (b c h k : ℝ) : ℝ := h ^ 2 * Bb W b c + 2 * h * k * Bc W b c + k ^ 2 * Cc W b c

variable {W : ι → Life} {b c : ℝ}

lemma lik_along {h k t : ℝ} (hb : 0 < b + t * h) : HasDerivAt (fun t => lik W (b + t * h) (c + t * k)) (h * Sb W (b + t * h) (c + t * k) + k * Sc W (b + t * h) (c + t * k)) t := by
  refine (HasDerivAt.fun_sum fun i _ => (W i).along (c := c) (k := k) hb).congr_deriv ?_
  simp only [Sb, Sc, Finset.mul_sum, Finset.sum_add_distrib]

lemma lik_along2 {h k t : ℝ} (hb : 0 < b + t * h) : HasDerivAt (fun t => h * Sb W (b + t * h) (c + t * k) + k * Sc W (b + t * h) (c + t * k)) (bend W (b + t * h) (c + t * k) h k) t := by
  have := HasDerivAt.fun_sum (u := Finset.univ) fun i (_ : i ∈ Finset.univ) => (W i).along2 (c := c) (k := k) hb
  refine (this.congr_of_eventuallyEq (Eventually.of_forall fun t => ?_)).congr_deriv ?_
  · simp only [Sb, Sc, Finset.mul_sum, Finset.sum_add_distrib]
  · simp only [bend, Bb, Bc, Cc, Finset.mul_sum, Finset.sum_add_distrib]

/-! ## Where both slopes are 0 -/

lemma Life.cc_neg {w : Life} (hw : w.Legal) (hb : 0 < b) (c : ℝ) : w.cc b c ≤ 0 ∧ (w.f ≠ 0 → w.cc b c < 0) := by
  obtain ⟨n, f, y, u⟩ := w
  obtain ⟨hn, h⟩ := hw
  have hn : 0 < n := hn
  have hf : 0 ≤ f := by rcases h with h | h <;> [(have : f = n := h.1; linarith); exact h.1.ge]
  have l1 := (hazN_slope (b * y + c)).2
  have key : 0 ≤ h1 (b * y + c) - atStart u fun u => h1 (b * u + c) := by
    cases u with
    | none => simp only [atStart, Option.elim, sub_zero]; exact (hazN_slope (b * y + c)).1.le
    | some u =>
      have : u ≤ y := by rcases h with h | h <;> [exact (h.2 u rfl).le; exact h.2 u rfl]
      have := hazN_slope_mono.monotone (show b * u + c ≤ b * y + c by nlinarith)
      exact sub_nonneg.2 this
  have k1 := mul_nonneg hn.le key
  have l1 : h1 (b * y + c) - 1 < 0 := by unfold h1; linarith
  have k2 := mul_nonpos_of_nonneg_of_nonpos hf l1.le
  refine ⟨by unfold Life.cc; linarith, fun h0 => ?_⟩
  have := mul_neg_of_pos_of_neg (lt_of_le_of_ne hf (Ne.symm h0)) l1
  unfold Life.cc; linarith

/-- The number that `(1, γ)` has with the slopes taken away. -/
lemma Life.share_neg {w : Life} (hw : w.Legal) (hb : 0 < b) (c γ : ℝ) {v0 : ℝ} (hA : X v0 = c - b * γ) :
    b ^ 2 * (w.bb b c + 2 * γ * w.bc b c + γ ^ 2 * w.cc b c) + (K v0 + e v0 * X v0) * w.sc b c - e v0 * (b * w.sb b c + c * w.sc b c) ≤ 0 ∧
    (w.f ≠ 0 → b ^ 2 * (w.bb b c + 2 * γ * w.bc b c + γ ^ 2 * w.cc b c) + (K v0 + e v0 * X v0) * w.sc b c - e v0 * (b * w.sb b c + c * w.sc b c) < 0) := by
  obtain ⟨n, f, y, u⟩ := w
  obtain ⟨hn, h⟩ := hw
  have hn : 0 < n := hn
  have hf : 0 ≤ f := by rcases h with h | h <;> [(have : f = n := h.1; linarith); exact h.1.ge]
  have fp := mul_nonneg hf (fail_part v0 (b * y + c))
  have hb' := hb.ne'
  have ey : ∀ y, b * y + c - X v0 = b * (y + γ) := fun y => by rw [hA]; ring
  have e1 : b ^ 2 * (Life.bb ⟨n, f, y, u⟩ b c + 2 * γ * Life.bc ⟨n, f, y, u⟩ b c + γ ^ 2 * Life.cc ⟨n, f, y, u⟩ b c) + (K v0 + e v0 * X v0) * Life.sc ⟨n, f, y, u⟩ b c - e v0 * (b * Life.sb ⟨n, f, y, u⟩ b c + c * Life.sc ⟨n, f, y, u⟩ b c) =
      -(f * (1 - (b * y + c - X v0) ^ 2 * (h1 (b * y + c) - 1) + (-(K v0 + e v0 * X v0) * (hazN (b * y + c) - (b * y + c)) + e v0 * (1 + (b * y + c) * (hazN (b * y + c) - (b * y + c)))))) -
      n * (Rest v0 (b * y + c) - atStart u fun u => Rest v0 (b * u + c)) := by
    cases u with
    | none =>
      simp only [Life.bb, Life.bc, Life.cc, Life.sb, Life.sc, atStart, Option.elim, Rest]
      rw [ey]; field_simp; ring
    | some u =>
      simp only [Life.bb, Life.bc, Life.cc, Life.sb, Life.sc, atStart, Option.elim, Rest]
      rw [ey, ey]; field_simp; ring
  rw [e1]
  cases u with
  | none =>
    have := mul_pos hn (Rest_pos v0 (b * y + c))
    simp only [atStart, Option.elim, sub_zero]
    exact ⟨by linarith, fun _ => by linarith⟩
  | some u =>
    simp only [atStart, Option.elim]
    have le : u ≤ y := by rcases h with h | h <;> [exact (h.2 u rfl).le; exact h.2 u rfl]
    have := mul_nonneg hn.le (sub_nonneg.2 ((Rest_mono v0).monotone (show b * u + c ≤ b * y + c by nlinarith)))
    refine ⟨by linarith, fun h0 => ?_⟩
    have lt : u < y := by rcases h with h | h <;> [exact h.2 u rfl; exact absurd h.1 h0]
    have := mul_pos hn (sub_pos.2 (Rest_mono v0 (show b * u + c < b * y + c by nlinarith)))
    linarith

lemma Cc_neg (hW : ∀ i, (W i).Legal) (hf : ∃ i, (W i).f ≠ 0) (hb : 0 < b) (c : ℝ) : Cc W b c < 0 := by
  obtain ⟨i, hi⟩ := hf
  exact Finset.sum_neg' (fun j _ => (Life.cc_neg (hW j) hb c).1) ⟨i, Finset.mem_univ i, (Life.cc_neg (hW i) hb c).2 hi⟩

/-- **Step 3** of the proof of Theorem 8a of truncated.rst: where both slopes are 0 the second slope is below 0 in every direction. -/
theorem late_normal_bend_neg (hW : ∀ i, (W i).Legal) (hf : ∃ i, (W i).f ≠ 0) (hb : 0 < b) (s1 : Sb W b c = 0) (s2 : Sc W b c = 0) {h k : ℝ} (hk : (h, k) ≠ (0, 0)) : bend W b c h k < 0 := by
  by_cases h0 : h = 0
  · subst h0
    have hk : k ≠ 0 := fun e => hk (by rw [e])
    have := mul_neg_of_pos_of_neg (by positivity : 0 < k ^ 2) (Cc_neg hW hf hb c)
    unfold bend; linarith
  · obtain ⟨v0, hv⟩ := X_onto (c - b * (k / h))
    obtain ⟨i, hi⟩ := hf
    have sum : ∑ i, (b ^ 2 * ((W i).bb b c + 2 * (k / h) * (W i).bc b c + (k / h) ^ 2 * (W i).cc b c) + (K v0 + e v0 * X v0) * (W i).sc b c - e v0 * (b * (W i).sb b c + c * (W i).sc b c)) < 0 :=
      Finset.sum_neg' (fun j _ => (Life.share_neg (hW j) hb c (k / h) hv).1) ⟨i, Finset.mem_univ i, (Life.share_neg (hW i) hb c (k / h) hv).2 hi⟩
    have e : ∑ i, (b ^ 2 * ((W i).bb b c + 2 * (k / h) * (W i).bc b c + (k / h) ^ 2 * (W i).cc b c) + (K v0 + e v0 * X v0) * (W i).sc b c - e v0 * (b * (W i).sb b c + c * (W i).sc b c)) =
        b ^ 2 * (Bb W b c + 2 * (k / h) * Bc W b c + (k / h) ^ 2 * Cc W b c) + (K v0 + e v0 * X v0) * Sc W b c - e v0 * (b * Sb W b c + c * Sc W b c) := by
      simp only [Bb, Bc, Cc, Sb, Sc, Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum]
    rw [e, s1, s2] at sum
    have k1 : Bb W b c + 2 * (k / h) * Bc W b c + (k / h) ^ 2 * Cc W b c < 0 := by
      by_contra hcon
      push Not at hcon
      have := mul_nonneg (sq_nonneg b) hcon
      linarith
    have : bend W b c h k = h ^ 2 * (Bb W b c + 2 * (k / h) * Bc W b c + (k / h) ^ 2 * Cc W b c) := by unfold bend; field_simp
    rw [this]; exact mul_neg_of_pos_of_neg (by positivity) k1

/-! ## The ridge -/

lemma cont_start (u : Option ℝ) {F : ℝ → ℝ → ℝ} (hF : ∀ u, Continuous fun q : ℝ × ℝ => F u (q.1 * u + q.2)) : Continuous fun q : ℝ × ℝ => atStart u fun u => F u (q.1 * u + q.2) := by
  cases u with
  | none => exact continuous_const
  | some u => exact hF u

lemma continuous_h1 : Continuous h1 := continuous_iff_continuousAt.2 fun z => (hasDeriv_h1 z).continuousAt

/-- The half of the plane where `β` is above 0. -/
def Half : Set (ℝ × ℝ) := {q | 0 < q.1}

lemma half_open : IsOpen Half := isOpen_lt continuous_const continuous_fst

lemma cont_all (W : ι → Life) : ContinuousOn (fun q : ℝ × ℝ => lik W q.1 q.2) Half ∧ ContinuousOn (fun q : ℝ × ℝ => Sb W q.1 q.2) Half ∧ Continuous (fun q : ℝ × ℝ => Sc W q.1 q.2) ∧
    ContinuousOn (fun q : ℝ × ℝ => Bb W q.1 q.2) Half ∧ Continuous (fun q : ℝ × ℝ => Bc W q.1 q.2) ∧ Continuous (fun q : ℝ × ℝ => Cc W q.1 q.2) := by
  have cz : ∀ y : ℝ, Continuous fun q : ℝ × ℝ => q.1 * y + q.2 := fun y => by fun_prop
  have cH : ∀ y : ℝ, Continuous fun q : ℝ × ℝ => hazN (q.1 * y + q.2) := fun y => continuous_hazN.comp (cz y)
  have c1 : ∀ y : ℝ, Continuous fun q : ℝ × ℝ => h1 (q.1 * y + q.2) := fun y => continuous_h1.comp (cz y)
  have cN : ∀ y : ℝ, Continuous fun q : ℝ × ℝ => cumN (q.1 * y + q.2) := fun y => continuous_cumN.comp (cz y)
  have b0 : ∀ q ∈ Half, q.1 ≠ 0 := fun q (hq : 0 < q.1) => hq.ne'
  have c0 : ContinuousOn (fun q : ℝ × ℝ => q.1) Half := continuous_fst.continuousOn
  refine ⟨continuousOn_finsetSum _ fun i _ => ?_, continuousOn_finsetSum _ fun i _ => ?_, continuous_finsetSum _ fun i _ => ?_, continuousOn_finsetSum _ fun i _ => ?_, continuous_finsetSum _ fun i _ => ?_, continuous_finsetSum _ fun i _ => ?_⟩
  · have a := (c0.log b0).add ((cH (W i).y).log fun q => (hazN_pos _).ne').continuousOn
    have b : Continuous fun q : ℝ × ℝ => (W i).u.elim (-log allArea) fun u => cumN (q.1 * u + q.2) := by
      cases (W i).u with
      | none => exact continuous_const
      | some u => exact cN u
    exact (continuousOn_const.mul a).sub (((cN (W i).y).sub b).const_mul _).continuousOn
  · have a := (continuousOn_const (c := (1:ℝ)).div c0 b0).add (((cH (W i).y).sub (cz (W i).y)).const_mul (W i).y).continuousOn (s := Half)
    exact (continuousOn_const.mul a).sub ((((cH _).const_mul _).sub (cont_start (F := fun u z => u * hazN z) _ fun u => (cH u).const_mul u)).const_mul _).continuousOn
  · exact (((cH _).sub (cz _)).const_mul _).sub (((cH _).sub (cont_start (F := fun u z => hazN z) _ fun u => cH u)).const_mul _)
  · have a := ((continuousOn_const (c := (1:ℝ)).div (c0.pow 2) fun q hq => pow_ne_zero 2 (b0 q hq)).neg).add ((((c1 (W i).y).sub (continuous_const (y := (1:ℝ)))).const_mul ((W i).y ^ 2)).continuousOn (s := Half))
    exact (continuousOn_const.mul a).sub ((((c1 _).const_mul _).sub (cont_start (F := fun u z => u ^ 2 * h1 z) _ fun u => (c1 u).const_mul (u ^ 2))).const_mul _).continuousOn
  · exact ((((c1 _).sub continuous_const).const_mul _).const_mul _).sub ((((c1 _).const_mul _).sub (cont_start (F := fun u z => u * h1 z) _ fun u => (c1 u).const_mul u)).const_mul _)
  · exact (((c1 _).sub continuous_const).const_mul _).sub (((c1 _).sub (cont_start (F := fun u z => h1 z) _ fun u => c1 u)).const_mul _)

/-- Beside a place with both slopes 0 it is lower. -/
lemma lower_beside (hW : ∀ i, (W i).Legal) (hf : ∃ i, (W i).f ≠ 0) (hb : 0 < b) (s1 : Sb W b c = 0) (s2 : Sc W b c = 0) :
    ∀ᶠ q in 𝓝 (b, c), q ≠ (b, c) → lik W q.1 q.2 < lik W b c := by
  obtain ⟨-, -, -, cA, cB, cC⟩ := cont_all W
  have hq0 : (b, c) ∈ Half := hb
  have nb := half_open.mem_nhds hq0
  have cA := cA.continuousAt nb
  have nC := Cc_neg hW hf hb c
  -- the discriminant is above 0 there
  have disc : 0 < Bb W b c * Cc W b c - Bc W b c ^ 2 := by
    have k := late_normal_bend_neg hW hf hb s1 s2 (h := -Cc W b c) (k := Bc W b c) (by simp [nC.ne])
    have : bend W b c (-Cc W b c) (Bc W b c) = Cc W b c * (Bb W b c * Cc W b c - Bc W b c ^ 2) := by unfold bend; ring
    rw [this] at k
    exact (neg_iff_pos_of_mul_neg k).1 nC
  have e1 : ∀ᶠ q in 𝓝 (b, c), 0 < q.1 ∧ Cc W q.1 q.2 < 0 ∧ 0 < Bb W q.1 q.2 * Cc W q.1 q.2 - Bc W q.1 q.2 ^ 2 := by
    have a : ∀ᶠ q in 𝓝 (b, c), Cc W q.1 q.2 < 0 := (cC.continuousAt (x := (b, c))).eventually (gt_mem_nhds nC)
    have cD : ContinuousAt (fun q : ℝ × ℝ => Bb W q.1 q.2 * Cc W q.1 q.2 - Bc W q.1 q.2 ^ 2) (b, c) := (cA.mul cC.continuousAt).sub (cB.continuousAt.pow 2)
    have d : ∀ᶠ q in 𝓝 (b, c), 0 < Bb W q.1 q.2 * Cc W q.1 q.2 - Bc W q.1 q.2 ^ 2 := cD.eventually (lt_mem_nhds disc)
    filter_upwards [nb, a, d] with q h1 h2 h3 using ⟨h1, h2, h3⟩
  obtain ⟨r, hr, ball⟩ := Metric.eventually_nhds_iff_ball.1 e1
  filter_upwards [Metric.ball_mem_nhds _ hr] with q hq hne
  obtain ⟨b', c'⟩ := q
  set h := b' - b with eh
  set k := c' - c with ek
  have seg : ∀ t ∈ Icc (0:ℝ) 1, (b + t * h, c + t * k) ∈ Metric.ball (b, c) r := fun t ht => by
    have m := (convex_ball (b, c) r).add_smul_sub_mem (Metric.mem_ball_self hr) hq ht
    have : (b, c) + t • ((b', c') - (b, c)) = (b + t * h, c + t * k) := by ext <;> simp [eh, ek]
    rwa [this] at m
  have hk : (h, k) ≠ (0, 0) := fun e0 => hne (by rw [Prod.mk.injEq] at e0; ext <;> simp <;> linarith [e0.1, e0.2])
  have neg : ∀ t ∈ Icc (0:ℝ) 1, bend W (b + t * h) (c + t * k) h k < 0 := fun t ht => by
    obtain ⟨-, h2, h3⟩ := ball _ (seg t ht)
    simp only at h2 h3
    set A := Bb W (b + t * h) (c + t * k)
    set B := Bc W (b + t * h) (c + t * k)
    set C := Cc W (b + t * h) (c + t * k)
    have e : C * bend W (b + t * h) (c + t * k) h k = (h * B + k * C) ^ 2 + h ^ 2 * (A * C - B ^ 2) := by show C * (h ^ 2 * A + 2 * h * k * B + k ^ 2 * C) = _; ring
    have : 0 < C * bend W (b + t * h) (c + t * k) h k := by
      rw [e]
      by_cases h0 : h = 0
      · have k0 : k ≠ 0 := fun e => hk (by rw [h0, e])
        have := mul_ne_zero k0 h2.ne
        rw [h0]; simp only [zero_mul, zero_add]; positivity
      · positivity
    by_contra hc
    push Not at hc
    linarith [mul_nonpos_of_nonpos_of_nonneg h2.le hc]
  have pos : ∀ t ∈ Icc (0:ℝ) 1, 0 < b + t * h := fun t ht => (ball _ (seg t ht)).1
  have d1 : ∀ t ∈ Icc (0:ℝ) 1, HasDerivAt (fun t => lik W (b + t * h) (c + t * k)) (h * Sb W (b + t * h) (c + t * k) + k * Sc W (b + t * h) (c + t * k)) t := fun t ht => lik_along (pos t ht)
  have d2 : ∀ t ∈ Icc (0:ℝ) 1, HasDerivAt (fun t => h * Sb W (b + t * h) (c + t * k) + k * Sc W (b + t * h) (c + t * k)) (bend W (b + t * h) (c + t * k) h k) t := fun t ht => lik_along2 (pos t ht)
  have a1 : StrictAntiOn (fun t => h * Sb W (b + t * h) (c + t * k) + k * Sc W (b + t * h) (c + t * k)) (Icc 0 1) := strictAntiOn_of_deriv_neg (convex_Icc 0 1) (fun t ht => (d2 t ht).continuousAt.continuousWithinAt) fun t ht => by
    have ht := interior_subset ht
    rw [(d2 t ht).deriv]; exact neg t ht
  have a2 : StrictAntiOn (fun t => lik W (b + t * h) (c + t * k)) (Icc 0 1) := strictAntiOn_of_deriv_neg (convex_Icc 0 1) (fun t ht => (d1 t ht).continuousAt.continuousWithinAt) fun t ht => by
    rw [interior_Icc] at ht
    have m : t ∈ Icc (0:ℝ) 1 := Ioo_subset_Icc_self ht
    rw [(d1 t m).deriv]
    have := a1 ⟨le_rfl, zero_le_one⟩ m ht.1
    simpa [s1, s2] using this
  have := a2 ⟨le_rfl, zero_le_one⟩ ⟨zero_le_one, le_rfl⟩ zero_lt_one
  simpa [eh, ek] using this

/-! ### The best `c` for each `β` -/

lemma lik_c (hb : 0 < b) (c : ℝ) : HasDerivAt (lik W b) (Sc W b c) c := by
  have h := lik_along (W := W) (b := b) (c := 0) (h := 0) (k := 1) (t := c) (by simpa using hb)
  simpa using h

lemma Sc_c (hb : 0 < b) (c : ℝ) : HasDerivAt (Sc W b) (Cc W b c) c := by
  have h := lik_along2 (W := W) (b := b) (c := 0) (h := 0) (k := 1) (t := c) (by simpa using hb)
  simpa [bend] using h

lemma lik_b (hb : 0 < b) (c : ℝ) : HasDerivAt (fun b => lik W b c) (Sb W b c) b := by
  have h := lik_along (W := W) (b := 0) (c := c) (h := 1) (k := 0) (t := b) (by simpa using hb)
  simpa using h

lemma Sc_anti (hW : ∀ i, (W i).Legal) (hf : ∃ i, (W i).f ≠ 0) (hb : 0 < b) : StrictAnti (Sc W b) :=
  strictAnti_of_deriv_neg fun c => by rw [(Sc_c hb c).deriv]; exact Cc_neg hW hf hb c

/-- For one `β`, a flat `c` is the only highest. -/
lemma top_c (hW : ∀ i, (W i).Legal) (hf : ∃ i, (W i).f ≠ 0) (hb : 0 < b) {c0 : ℝ} (h0 : Sc W b c0 = 0) {c : ℝ} (hc : c ≠ c0) : lik W b c < lik W b c0 := by
  have := pos_of_sides (f := fun c => lik W b c0 - lik W b c) (f' := fun c => -Sc W b c) (a := c0) (fun x => (lik_c hb x).const_sub _) (sub_self _)
    (fun x hx => by have := Sc_anti hW hf hb hx; linarith) (fun x hx => by have := Sc_anti hW hf hb hx; linarith) hc
  linarith

lemma Life.f_nonneg {w : Life} (hw : w.Legal) : 0 ≤ w.f := by
  rcases hw.2 with h | h
  · rw [h.1]; exact hw.1.le
  · exact h.1.ge

lemma haz_far : Tendsto (fun z => hazN z - z) atTop (𝓝 0) := by
  have h := (inv_far 1 one_ne_zero).add ((inv_far 3 three_ne_zero).const_mul 2)
  refine squeeze_zero' (Eventually.of_forall fun z => (sub_pos.2 (lt_hazN z)).le) ?_ (h.trans (by norm_num))
  filter_upwards [eventually_ge_atTop (2:ℝ)] with z hz
  have := (hazN_far hz).2
  rw [pow_one]
  have e : 2 / z ^ 3 = 2 * (1 / z ^ 3) := by ring
  linarith

/-- Far to the right the slope in `c` of a row is not above 0, but for as little as one likes, and below it for a failure. -/
lemma Life.sc_right {w : Life} (hw : w.Legal) (hb : 0 < b) : ∃ L ≤ 0, (w.f ≠ 0 → L < 0) ∧ ∀ ε > 0, ∀ᶠ c in atTop, w.sc b c ≤ L + ε := by
  have f0 := Life.f_nonneg hw
  obtain ⟨n, f, y, u⟩ := w
  obtain ⟨hn, h⟩ := hw
  have hn : 0 < n := hn
  have tz : ∀ y : ℝ, Tendsto (fun c => b * y + c) atTop atTop := fun y => tendsto_atTop_add_const_left _ _ tendsto_id
  have g := fun y => haz_far.comp (tz y)
  cases u with
  | none =>
    refine ⟨-n, by linarith, fun _ => by linarith, fun ε hε => ?_⟩
    have a := ((g y).const_mul f).eventually (gt_mem_nhds (show f * 0 < ε by simpa using hε))
    filter_upwards [a, (tz y).eventually_ge_atTop 1] with c h1 h2
    have h3 := lt_hazN (b * y + c)
    have : n * 1 ≤ n * hazN (b * y + c) := mul_le_mul_of_nonneg_left (by linarith) hn.le
    simp only [Function.comp] at h1
    simp only [Life.sc, atStart, Option.elim, sub_zero]; linarith
  | some u =>
    have hu : u ≤ y := by rcases h with h | h <;> [exact (h.2 u rfl).le; exact h.2 u rfl]
    have hbu := mul_nonneg hn.le (mul_nonneg hb.le (sub_nonneg.2 hu))
    refine ⟨-(n * (b * (y - u))), by linarith, fun h0 => ?_, fun ε hε => ?_⟩
    · have : u < y := by rcases h with h | h <;> [exact h.2 u rfl; exact absurd h.1 h0]
      have := mul_pos hn (mul_pos hb (sub_pos.2 this)); linarith
    · have a := (((g y).const_mul f).add ((g u).const_mul n)).eventually (gt_mem_nhds (show f * 0 + n * 0 < ε by simpa using hε))
      filter_upwards [a] with c h1
      have h3 := mul_le_mul_of_nonneg_left (lt_hazN (b * y + c)).le hn.le
      simp only [Function.comp] at h1
      simp only [Life.sc, atStart, Option.elim]; nlinarith

/-- Far to the left it is above any number for a failure. -/
lemma Life.sc_left {w : Life} (hw : w.Legal) (b : ℝ) : ∀ᶠ c in atBot, w.f * -(b * w.y + c) - w.n ≤ w.sc b c := by
  have f0 := Life.f_nonneg hw
  have hn := hw.1
  have tz : Tendsto (fun c => b * w.y + c) atBot atBot := tendsto_atBot_add_const_left _ _ tendsto_id
  have t0 : Tendsto hazN atBot (𝓝 0) := by
    have ht : Tendsto tailN atBot (𝓝 allArea) := by have := area_atBot.const_sub allArea; rwa [sub_zero] at this
    have := ((sq_bell _ sq_atBot).2).div ht allArea_pos.ne'
    rwa [zero_div] at this
  filter_upwards [(t0.comp tz).eventually (gt_mem_nhds one_pos)] with c h1
  have h1 : hazN (b * w.y + c) < 1 := h1
  have h2 := hazN_pos (b * w.y + c)
  have h3 : 0 ≤ atStart w.u fun u => hazN (b * u + c) := by
    cases w.u with
    | none => exact le_rfl
    | some u => exact (hazN_pos _).le
  have := mul_nonneg f0 h2.le
  have := mul_le_mul_of_nonneg_left h1.le hn.le
  have := mul_nonneg hn.le h3
  unfold Life.sc; linarith

lemma exists_c (hW : ∀ i, (W i).Legal) (hf : ∃ i, (W i).f ≠ 0) (hb : 0 < b) : ∃ c, Sc W b c = 0 := by
  have hc : Continuous (Sc W b) := continuous_iff_continuousAt.2 fun c => (Sc_c hb c).continuousAt
  -- a place where it is below 0
  have neg : ∃ c, Sc W b c ≤ 0 := by
    choose L L0 L1 L2 using fun i => Life.sc_right (hW i) hb
    obtain ⟨i, hi⟩ := hf
    have sL : ∑ i, L i < 0 := Finset.sum_neg' (fun j _ => L0 j) ⟨i, Finset.mem_univ i, L1 i hi⟩
    have hc : 0 < (Fintype.card ι : ℝ) := by exact_mod_cast Fintype.card_pos_iff.2 ⟨i⟩
    set ε := -(∑ i, L i) / Fintype.card ι with hε
    have ε0 : 0 < ε := div_pos (by linarith) hc
    obtain ⟨c, h⟩ := (eventually_all.2 fun i => L2 i ε ε0).exists
    refine ⟨c, (Finset.sum_le_sum fun i _ => h i).trans ?_⟩
    rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, hε, mul_div_cancel₀ _ hc.ne']; linarith
  have pos : ∃ c, 0 ≤ Sc W b c := by
    have F0 : 0 < ∑ i, (W i).f := by
      obtain ⟨i, hi⟩ := hf
      exact Finset.sum_pos' (fun j _ => Life.f_nonneg (hW j)) ⟨i, Finset.mem_univ i, lt_of_le_of_ne (Life.f_nonneg (hW i)) (Ne.symm hi)⟩
    have t : Tendsto (fun c : ℝ => (∑ i, (W i).f) * -c + (∑ i, ((W i).f * -(b * (W i).y) - (W i).n))) atBot atTop :=
      tendsto_atTop_add_const_right _ _ (tendsto_neg_atBot_atTop.const_mul_atTop F0)
    obtain ⟨c, h1, h2⟩ := ((eventually_all.2 fun i => Life.sc_left (hW i) b).and (t.eventually_ge_atTop 0)).exists
    refine ⟨c, h2.trans ?_⟩
    rw [Finset.sum_mul, ← Finset.sum_add_distrib]
    exact Finset.sum_le_sum fun i _ => (by linarith [h1 i])
  obtain ⟨a, ha⟩ := neg
  obtain ⟨a', ha'⟩ := pos
  obtain ⟨c, hc⟩ := mem_range_of_exists_le_of_exists_ge hc ⟨a, ha⟩ ⟨a', ha'⟩
  exact ⟨c, hc⟩

attribute [local irreducible] lik Sb Sc Bb Bc Cc

/-- The best `c` moves without jumps. -/
lemma best_c_cont (hW : ∀ i, (W i).Legal) (hf : ∃ i, (W i).f ≠ 0) {cb : ℝ → ℝ} (hc : ∀ b, 0 < b → Sc W b (cb b) = 0) (hb : 0 < b) : ContinuousAt cb b := by
  obtain ⟨-, -, cS, -⟩ := cont_all W
  rw [Metric.continuousAt_iff']
  intro ε hε
  have k : ∀ c, Continuous fun b => Sc W b c := fun c => cS.comp (continuous_id.prodMk continuous_const)
  have a1 : 0 < Sc W b (cb b - ε) := (hc b hb).symm.trans_lt (Sc_anti hW hf hb (by linarith))
  have a2 : Sc W b (cb b + ε) < 0 := (Sc_anti hW hf hb (by linarith)).trans_eq (hc b hb)
  filter_upwards [(k _).continuousAt.eventually (lt_mem_nhds a1), (k _).continuousAt.eventually (gt_mem_nhds a2), lt_mem_nhds hb] with x h1 h2 h3
  have anti := Sc_anti (W := W) hW hf h3
  have g1 : cb b - ε < cb x := lt_of_not_ge fun h => absurd ((hc x h3).trans_lt h1) (not_lt.2 (anti.antitone h))
  have g2 : cb x < cb b + ε := lt_of_not_ge fun h => absurd (h2.trans_eq (hc x h3).symm) (not_lt.2 (anti.antitone h))
  rw [dist_eq, abs_lt]
  constructor <;> linarith

section Ridge

variable (hW : ∀ i, (W i).Legal) (hf : ∃ i, (W i).f ≠ 0) {cb : ℝ → ℝ} (hcb : ∀ b, 0 < b → Sc W b (cb b) = 0)

include hW hf hcb

lemma top_ridge (hb : 0 < b) (c : ℝ) : lik W b c ≤ lik W b (cb b) := by
  by_cases h : c = cb b
  · rw [h]
  · exact (top_c hW hf hb (hcb _ hb) h).le

lemma ridge_cont (hb : 0 < b) : ContinuousAt (fun b => lik W b (cb b)) b :=
  ContinuousAt.comp (f := fun b => (b, cb b)) (g := fun q : ℝ × ℝ => lik W q.1 q.2) ((cont_all W).1.continuousAt (half_open.mem_nhds hb)) (continuousAt_id.prodMk (best_c_cont hW hf hcb hb))

/-- Beside a flat place the ridge is lower. -/
lemma ridge_low {m : ℝ} (hm : 0 < m) (h : Sb W m (cb m) = 0) : ∀ᶠ x in 𝓝 m, x ≠ m → lik W x (cb x) < lik W m (cb m) := by
  have cp : ContinuousAt (fun b => (b, cb b)) m := continuousAt_id.prodMk (best_c_cont hW hf hcb hm)
  filter_upwards [cp.eventually (lower_beside hW hf hm h (hcb _ hm))] with x hx hxm
  exact hx fun e => hxm (Prod.mk.inj e).1

lemma ridge_near {m : ℝ} (m0 : 0 < m) {r : ℝ} (hr : 0 < r) : ∀ᶠ x in 𝓝 m, ∀ t ∈ uIcc x m, dist (t, cb x) (m, cb m) < r ∧ 0 < t := by
  filter_upwards [Metric.ball_mem_nhds m hr, (best_c_cont hW hf hcb m0).eventually (Metric.ball_mem_nhds _ hr), lt_mem_nhds m0] with x h1 h2 h3 t ht
  refine ⟨max_lt ?_ h2, (lt_min h3 m0).trans_le ht.1⟩
  have a : |m - t| ≤ |m - x| := abs_sub_right_of_mem_uIcc ht
  rw [abs_sub_comm m t, abs_sub_comm m x] at a
  exact lt_of_le_of_lt a h1

/-- The lowest place of the ridge is flat. -/
lemma ridge_flat {m : ℝ} (m0 : 0 < m) (hmin : ∀ᶠ x in 𝓝 m, lik W m (cb m) ≤ lik W x (cb x)) : Sb W m (cb m) = 0 := by
  have cSm : ContinuousAt (fun q : ℝ × ℝ => Sb W q.1 q.2) (m, cb m) := (cont_all W).2.1.continuousAt (half_open.mem_nhds m0)
  rcases lt_trichotomy (Sb W m (cb m)) 0 with h | h | h
  · exfalso
    obtain ⟨r, hr, k⟩ := Metric.eventually_nhds_iff_ball.1 (cSm.eventually (gt_mem_nhds h))
    obtain ⟨x, ⟨h1, h2⟩, h3⟩ := ((((ridge_near hW hf hcb m0 hr).and hmin).filter_mono nhdsWithin_le_nhds).and (self_mem_nhdsWithin (s := Ioi m))).exists
    have h3 : m < x := h3
    have anti : StrictAntiOn (fun t => lik W t (cb x)) (Icc m x) := strictAntiOn_of_deriv_neg (convex_Icc m x) (fun t ht => (lik_b (h1 t (by rw [uIcc_of_ge h3.le]; exact ht)).2 _).continuousAt.continuousWithinAt) fun t ht => by
      have ht : t ∈ uIcc x m := by rw [uIcc_of_ge h3.le]; exact interior_subset ht
      rw [(lik_b (h1 t ht).2 _).deriv]; exact k (t, cb x) (h1 t ht).1
    have a : lik W x (cb x) < lik W m (cb x) := anti ⟨le_rfl, h3.le⟩ ⟨h3.le, le_rfl⟩ h3
    exact absurd (h2.trans_lt a) (not_lt.2 (top_ridge hW hf hcb m0 (cb x)))
  · exact h
  · exfalso
    obtain ⟨r, hr, k⟩ := Metric.eventually_nhds_iff_ball.1 (cSm.eventually (lt_mem_nhds h))
    obtain ⟨x, ⟨h1, h2⟩, h3⟩ := ((((ridge_near hW hf hcb m0 hr).and hmin).filter_mono nhdsWithin_le_nhds).and (self_mem_nhdsWithin (s := Iio m))).exists
    have h3 : x < m := h3
    have mono : StrictMonoOn (fun t => lik W t (cb x)) (Icc x m) := strictMonoOn_of_deriv_pos (convex_Icc x m) (fun t ht => (lik_b (h1 t (by rw [uIcc_of_le h3.le]; exact ht)).2 _).continuousAt.continuousWithinAt) fun t ht => by
      have ht : t ∈ uIcc x m := by rw [uIcc_of_le h3.le]; exact interior_subset ht
      rw [(lik_b (h1 t ht).2 _).deriv]; exact k (t, cb x) (h1 t ht).1
    have a : lik W x (cb x) < lik W m (cb x) := mono ⟨le_rfl, h3.le⟩ ⟨h3.le, le_rfl⟩ h3
    exact absurd (h2.trans_lt a) (not_lt.2 (top_ridge hW hf hcb m0 (cb x)))

/-- Two places of the ridge, the first flat: the second is lower. -/
lemma ridge_other {b' : ℝ} (hb : 0 < b) (hb' : 0 < b') (h0 : b' ≠ b) (s1 : Sb W b (cb b) = 0) : lik W b' (cb b') < lik W b (cb b) := by
  by_contra hcon
  push Not at hcon
  set G := fun b => lik W b (cb b) with hG
  have jpos : ∀ x ∈ uIcc b b', 0 < x := fun x hx => (lt_min hb hb').trans_le hx.1
  obtain ⟨m, hm, hmin⟩ := isCompact_uIcc.exists_isMinOn (s := uIcc b b') ⟨b, left_mem_uIcc⟩ (f := G) fun x hx => (ridge_cont hW hf hcb (jpos x hx)).continuousWithinAt
  have hmin := isMinOn_iff.1 hmin
  -- it is not at the ends
  have mb : G m < G b := by
    have l := ridge_low hW hf hcb hb s1
    have ne : (𝓝[uIoo b b'] b).NeBot := by
      rw [← mem_closure_iff_nhdsWithin_neBot, closure_uIoo (Ne.symm h0)]; exact left_mem_uIcc
    obtain ⟨x, h1, h2⟩ := ((l.filter_mono nhdsWithin_le_nhds).and (self_mem_nhdsWithin (s := uIoo b b'))).exists
    have : x ≠ b := fun e => by rw [e] at h2; exact (left_notMem_uIoo) h2
    exact (hmin x (uIoo_subset_uIcc_self h2)).trans_lt (h1 this)
  have mne : m ≠ b := fun e => by rw [e] at mb; exact lt_irrefl _ mb
  have mne' : m ≠ b' := fun e => by rw [e] at mb; exact absurd hcon (not_le.2 mb)
  have inn : uIcc b b' ∈ 𝓝 m := by
    refine Icc_mem_nhds (lt_of_le_of_ne hm.1 fun e => ?_) (lt_of_le_of_ne hm.2 fun e => ?_)
    · rcases min_choice b b' with h | h
      · exact mne (by rw [← e]; exact h)
      · exact mne' (by rw [← e]; exact h)
    · rcases max_choice b b' with h | h
      · exact mne (by rw [e]; exact h)
      · exact mne' (by rw [e]; exact h)
  have m0 := jpos m hm
  have flat := ridge_flat hW hf hcb m0 (by filter_upwards [inn] with x hx using hmin x hx)
  have ne : (𝓝[≠] m).NeBot := inferInstance
  obtain ⟨x, ⟨h1, h2⟩, h3⟩ := ((((ridge_low hW hf hcb m0 flat).and inn).filter_mono nhdsWithin_le_nhds).and (self_mem_nhdsWithin (s := {m}ᶜ))).exists
  exact absurd (hmin x h2) (not_le.2 (h1 h3))

end Ridge

/-- **The ridge**: a place where both slopes are 0 is higher than any other. -/
theorem late_normal_ridge_best (hW : ∀ i, (W i).Legal) (hf : ∃ i, (W i).f ≠ 0) (hb : 0 < b) (s1 : Sb W b c = 0) (s2 : Sc W b c = 0) {b' c' : ℝ} (hb' : 0 < b') (hne : (b', c') ≠ (b, c)) :
    lik W b' c' < lik W b c := by
  choose! cb hcb using fun b (hb : 0 < b) => exists_c (W := W) hW hf hb
  have e0 : c = cb b := (Sc_anti hW hf hb).injective (s2.trans (hcb _ hb).symm)
  by_cases h0 : b' = b
  · subst h0
    exact top_c hW hf hb s2 fun e => hne (by rw [e])
  · refine (top_ridge hW hf hcb hb' c').trans_lt ?_
    rw [e0] at s1 ⊢
    exact ridge_other hW hf hcb hb hb' h0 s1

end Surpyval.TruncatedLateNormalRidge

#print axioms Surpyval.TruncatedLateNormalRidge.late_normal_bend_neg
#print axioms Surpyval.TruncatedLateNormalRidge.late_normal_ridge_best
