import SurpyvalProofs.GammaBetaGompertzGamma
import SurpyvalProofs.GammaBetaGompertzTilts
import SurpyvalProofs.GammaDirectClimb
import SurpyvalProofs.GammaDirectEigen
import SurpyvalProofs.GammaDirectMix

/-!
# The solved Gamma with units still running

Theorem 2 of `docs/proofs/gamma_direct.rst`, for SurPyval's rows: failures at known ages, one at least, and units still running (`Row.Watched`).

* `gamma_running_best_iff`: there is a best Gamma exactly where the failures are at two different ages or more, or some unit is still running at a later age than theirs.
* `gamma_running_one_best`: then the log-likelihood goes to minus infinity wherever `(κ, θ)` leaves every bounded set, one point alone has no slope, it is strictly the highest, and the second slopes there are those of a strict peak.
* `gamma_climb_arrives`: from any start the steps of the page go there.
* `gamma_climb_squares`: where the `w_i` there are above `1e-9`, from some step on the whole step is taken, `M = H`, and each distance is at most a constant times the square of the one before.

The last three rest on `T : ∀ k, 0 < k → ∀ s, Tilted k s`: the inequality of Lemma 8 of `docs/proofs/gamma_beta_gompertz.rst`, which is Theorem 19 there.
-/

open Real Set Filter Topology

namespace Surpyval.GammaDirectBest

open GammaDirectLaw GammaDirectDigamma GammaBetaGompertzExists GammaBetaGompertzGamma GammaDirectLik GammaDirectMix GammaBetaGompertzTilts GammaDirectClimb GammaDirectEigen

variable {rows : List Row}

/-! ## (i) -/

/-- The failures are at two different ages at least, or a unit is still running at a later age than some failure. -/
def Spread (rows : List Row) : Prop :=
  (∃ a ∈ rows, ∃ b ∈ rows, IsFailure a ∧ IsFailure b ∧ a.age ≠ b.age) ∨ ∃ a ∈ rows, ∃ b ∈ rows, IsFailure a ∧ ¬IsFailure b ∧ a.age < b.age

lemma explained_failure {row : Row} (h : row.Watched) (hf : IsFailure row) (t : ℝ) : row.ExplainedBy t ↔ row.age = t := by
  obtain ⟨⟨-, ⟨h1, h2⟩, -⟩, -⟩ := h
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨x, e⟩ := hf
  simp only at h1 h2 e; subst h1 h2 e
  show (x ≤ t ∧ ((x : WithTop ℝ) < ⊤ → t ≤ x)) ↔ x = t
  exact ⟨fun ⟨a, b⟩ => le_antisymm a (b (WithTop.coe_lt_top x)), fun e => ⟨e.le, fun _ => e.ge⟩⟩

lemma explained_running {row : Row} (h : row.Watched) (hf : ¬IsFailure row) (t : ℝ) : row.ExplainedBy t ↔ row.age ≤ t := by
  have hx := Watched.age_pos h
  obtain ⟨⟨-, ⟨h1, h2⟩, -⟩, h⟩ := h
  obtain ⟨seen, l, r, n⟩ := row
  rcases h with ⟨x, e⟩ | ⟨x, e⟩
  · exact absurd ⟨x, e⟩ hf
  · simp only at h1 h2 e; subst h1 h2 e
    show (0 < x → x ≤ t) ↔ x ≤ t
    exact ⟨fun q => q hx, fun q _ => q⟩

/-- No age explains every row exactly in that case. -/
lemma spread_iff (h : ∀ row ∈ rows, row.Watched) (hf : ∃ row ∈ rows, IsFailure row) : Spread rows ↔ ¬OneAgeExplains rows := by
  constructor
  · rintro sp ⟨t, ht, all⟩
    rcases sp with ⟨a, ha, b, hb, fa, fb, ne⟩ | ⟨a, ha, b, hb, fa, fb, lt⟩
    · exact ne (((explained_failure (h a ha) fa t).1 (all a ha)).trans ((explained_failure (h b hb) fb t).1 (all b hb)).symm)
    · have e1 := (explained_failure (h a ha) fa t).1 (all a ha)
      have e2 := (explained_running (h b hb) fb t).1 (all b hb)
      linarith
  · intro no
    by_contra sp
    unfold Spread at sp
    push Not at sp
    obtain ⟨sp1, sp2⟩ := sp
    obtain ⟨a, ha, fa⟩ := hf
    refine no ⟨a.age, Watched.age_pos (h a ha), fun b hb => ?_⟩
    by_cases fb : IsFailure b
    · exact (explained_failure (h b hb) fb _).2 (sp1 a ha b hb fa fb).symm
    · exact (explained_running (h b hb) fb _).2 (sp2 a ha b hb fa fb)

lemma twoEnded_of_failure (hf : ∃ row ∈ rows, IsFailure row) : ∃ row ∈ rows, row.TwoEnded := by obtain ⟨row, hr, hx⟩ := hf; exact ⟨row, hr, Or.inl hx⟩

/-- **Theorem 2 (i)** of gamma_direct.rst, first part. Failures, one at least, and units still running: there is a best Gamma exactly where the failures are at two different ages or more, or where some unit is still running at an age later than theirs. -/
theorem gamma_running_best_iff (h : ∀ row ∈ rows, row.Watched) (hf : ∃ row ∈ rows, IsFailure row) :
    (∃ k r, 0 < k ∧ 0 < r ∧ ∀ k' r', 0 < k' → 0 < r' → gammaLogLik rows k' r' ≤ gammaLogLik rows k r) ↔ Spread rows :=
  (gamma_best_iff (fun row hr => (h row hr).1) (twoEnded_of_failure hf)).trans (spread_iff h hf).symm

/-- **Theorem 2 (i)** of gamma_direct.rst, second part. Then the log-likelihood goes to minus infinity wherever `(κ, θ) = (log k, log m)` leaves every bounded set; one point alone has no slope; it is strictly the highest; and there the second slope along every line is below 0. -/
theorem gamma_running_one_best (h : ∀ row ∈ rows, row.Watched) (hf : ∃ row ∈ rows, IsFailure row) (sp : Spread rows) (T : ∀ k, 0 < k → ∀ s, Tilted k s) :
    Tendsto (scaledLik rows) (cocompact (ℝ × ℝ)) atBot ∧ ∃ z : ℝ × ℝ, (∀ p : ℝ × ℝ, (likOne rows 1 0 p.1 p.2 = 0 ∧ likOne rows 0 1 p.1 p.2 = 0) ↔ p = z) ∧
      (∀ p, p ≠ z → scaledLik rows p < scaledLik rows z) ∧ ∀ a b, a ≠ 0 ∨ b ≠ 0 → likTwo rows a b z.1 z.2 < 0 := by
  have plain := fun row hr => (h row hr).1
  have out := gamma_ways_out plain (twoEnded_of_failure hf) ((spread_iff h hf).1 sp)
  obtain ⟨z, hz⟩ := (continuous_scaledLik plain).exists_forall_ge out
  have flat : ∀ a b, likOne rows a b z.1 z.2 = 0 := fun a b => by
    have d := (lik_slopes h z.1 z.2 a b 0).1
    simp only [zero_mul, add_zero] at d
    have m : IsLocalMax (fun t => scaledLik rows (z.1 + t * a, z.2 + t * b)) 0 := Eventually.of_forall fun t => by simpa using hz (z.1 + t * a, z.2 + t * b)
    exact m.hasDerivAt_eq_zero d
  have best := gamma_one_peak_of_tilts h hf T (flat 1 0) (flat 0 1)
  refine ⟨out, z, fun p => ⟨fun ⟨p1, p2⟩ => ?_, fun e => by subst e; exact ⟨flat 1 0, flat 0 1⟩⟩, best, gamma_strict_peak_of_tilts h hf T (flat 1 0) (flat 0 1)⟩
  by_contra hne
  have := gamma_one_peak_of_tilts h hf T p1 p2 z (Ne.symm hne)
  exact absurd (best p hne) (not_lt.2 this.le)

/-! ## (ii): the climb of the page -/

/-- The plane of `(κ, θ)`. -/
abbrev Plane := EuclideanSpace ℝ (Fin 2)

local notation "⟪" x ", " y "⟫" => inner ℝ x y

lemma plane_inner (v w : Plane) : ⟪v, w⟫ = v 0 * w 0 + v 1 * w 1 := by simp [PiLp.inner_apply, Fin.sum_univ_two, mul_comm]

lemma plane_norm (v : Plane) : ‖v‖ ^ 2 = v 0 ^ 2 + v 1 ^ 2 := by rw [← real_inner_self_eq_norm_sq, plane_inner]; ring

lemma plane_ext {v w : Plane} (h0 : v 0 = w 0) (h1 : v 1 = w 1) : v = w := by
  ext i; fin_cases i
  · exact h0
  · exact h1

/-- The symmetric matrix with the entries `X`, `Y`, `Z`. -/
noncomputable def sym (X Y Z : ℝ) : Plane →ₗ[ℝ] Plane where
  toFun v := !₂[X * v 0 + Y * v 1, Y * v 0 + Z * v 1]
  map_add' v w := by ext i; fin_cases i <;> simp <;> ring
  map_smul' c v := by ext i; fin_cases i <;> simp <;> ring

@[simp] lemma sym_zero (X Y Z : ℝ) (v : Plane) : sym X Y Z v 0 = X * v 0 + Y * v 1 := rfl
@[simp] lemma sym_one (X Y Z : ℝ) (v : Plane) : sym X Y Z v 1 = Y * v 0 + Z * v 1 := rfl

lemma sym_inner (X Y Z : ℝ) (v w : Plane) : ⟪sym X Y Z v, w⟫ = X * (v 0 * w 0) + Y * (v 0 * w 1 + v 1 * w 0) + Z * (v 1 * w 1) := by rw [plane_inner, sym_zero, sym_one]; ring

lemma sym_symmetric (X Y Z : ℝ) : (sym X Y Z).IsSymmetric := fun v w => by rw [sym_inner, real_inner_comm, sym_inner]; ring

lemma coord_le (v : Plane) : |v 0| ≤ ‖v‖ ∧ |v 1| ≤ ‖v‖ := by
  have := plane_norm v
  exact ⟨abs_le_of_sq_le_sq' (by nlinarith [sq_nonneg (v 1)]) (norm_nonneg _) |> abs_le.2, abs_le_of_sq_le_sq' (by nlinarith [sq_nonneg (v 0)]) (norm_nonneg _) |> abs_le.2⟩

lemma norm_le_coords (v : Plane) : ‖v‖ ≤ |v 0| + |v 1| := by
  refine abs_le_of_sq_le_sq (a := ‖v‖) ?_ (by positivity) |> (le_abs_self _).trans
  rw [plane_norm, ← sq_abs (v 0), ← sq_abs (v 1)]; nlinarith [abs_nonneg (v 0), abs_nonneg (v 1)]

lemma sym_norm (X Y Z : ℝ) (v : Plane) : ‖sym X Y Z v‖ ≤ (|X| + 2 * |Y| + |Z|) * ‖v‖ := by
  refine (norm_le_coords _).trans ?_
  obtain ⟨c0, c1⟩ := coord_le v
  have a1 : |X * v 0 + Y * v 1| ≤ |X| * ‖v‖ + |Y| * ‖v‖ := (abs_add_le _ _).trans (by rw [abs_mul, abs_mul]; gcongr)
  have a2 : |Y * v 0 + Z * v 1| ≤ |Y| * ‖v‖ + |Z| * ‖v‖ := (abs_add_le _ _).trans (by rw [abs_mul, abs_mul]; gcongr)
  rw [sym_zero, sym_one]; linarith

/-- `H`, minus the matrix of the second slopes. -/
noncomputable def matH (rows : List Row) (z : Plane) : Plane →ₗ[ℝ] Plane := sym (-bendX rows (z 0) (z 1)) (-bendY rows (z 0) (z 1)) (-bendZ rows (z 0) (z 1))

/-- `J^{-1/2}`, `J = W diag(A, k)`. -/
noncomputable def scale (W : ℝ) (z : Plane) : Plane →ₗ[ℝ] Plane := sym (1 / √(W * spread (exp (z 0)))) 0 (1 / √(W * exp (z 0)))

/-- `J^{-1/2} H J^{-1/2}`. -/
noncomputable def scaled (rows : List Row) (z : Plane) : Plane →ₗ[ℝ] Plane := scale (rows.map Row.n).sum z ∘ₗ matH rows z ∘ₗ scale (rows.map Row.n).sum z

lemma scaled_symmetric (rows : List Row) (z : Plane) : (scaled rows z).IsSymmetric := fun v w => by
  show ⟪scale _ z (matH rows z (scale _ z v)), w⟫ = ⟪v, scale _ z (matH rows z (scale _ z w))⟫
  rw [scale, sym_symmetric, matH, sym_symmetric, sym_symmetric]

/-- `M⁻¹`: `M` has the eigenvectors of `J^{-1/2} H J^{-1/2}` and the eigenvalues `max(|w_i|, 1e-9)`, put back on the scale of `H`. -/
noncomputable def matD (rows : List Row) (z : Plane) : Plane →ₗ[ℝ] Plane :=
  scale (rows.map Row.n).sum z ∘ₗ regInv 1e-9 (scaled rows z) (scaled_symmetric rows z) ∘ₗ scale (rows.map Row.n).sum z

/-- The slope `G`. -/
noncomputable def slopeG (rows : List Row) (z : Plane) : Plane := !₂[likOne rows 1 0 (z 0) (z 1), likOne rows 0 1 (z 0) (z 1)]

/-- The first length: 1, or less where one of the unknowns would move by more than 2. -/
noncomputable def firstLen (h : Plane) : ℝ := if max |h 0| |h 1| ≤ 2 then 1 else 2 / max |h 0| |h 1|

/-- The climb of the page. -/
noncomputable def gammaClimb (rows : List Row) : Climb Plane where
  F z := scaledLik rows (z 0, z 1)
  g := slopeG rows
  H z := (matH rows z).toContinuousLinearMap
  D z := (matD rows z).toContinuousLinearMap
  t₀ z := firstLen (matD rows z (slopeG rows z))

/-- One step of the page from `z`. -/
noncomputable def gammaStep (rows : List Row) : Plane → Plane := (gammaClimb rows).step

/-! ### The slopes -/

lemma slopeG_inner (rows : List Row) (z v : Plane) : ⟪slopeG rows z, v⟫ = likOne rows (v 0) (v 1) (z 0) (z 1) := by
  rw [plane_inner, likOne_linear]; simp [slopeG]; ring

lemma continuous_coord : Continuous fun z : Plane => (z 0, z 1) := by fun_prop

lemma on_plane {f : ℝ × ℝ → ℝ} (hf : Continuous f) : Continuous fun z : Plane => f (z 0, z 1) := hf.comp continuous_coord

lemma continuous_sym {f g k : Plane → ℝ} (hf : Continuous f) (hg : Continuous g) (hk : Continuous k) : Continuous fun z => (sym (f z) (g z) (k z)).toContinuousLinearMap := by
  have e : (fun z => (sym (f z) (g z) (k z)).toContinuousLinearMap) = fun z => f z • (sym 1 0 0).toContinuousLinearMap + (g z • (sym 0 1 0).toContinuousLinearMap + k z • (sym 0 0 1).toContinuousLinearMap) := by
    funext z; ext v i; fin_cases i <;> simp
  rw [e]
  exact (hf.smul continuous_const).add ((hg.smul continuous_const).add (hk.smul continuous_const))

lemma continuous_slopeG (rows : List Row) : Continuous (slopeG rows) := by
  have c1 : Continuous fun z : Plane => likOne rows 1 0 (z 0) (z 1) := on_plane (f := fun p : ℝ × ℝ => likOne rows 1 0 p.1 p.2) (continuous_likOne rows 1 0)
  have c2 : Continuous fun z : Plane => likOne rows 0 1 (z 0) (z 1) := on_plane (f := fun p : ℝ × ℝ => likOne rows 0 1 p.1 p.2) (continuous_likOne rows 0 1)
  show Continuous fun z : Plane => (!₂[likOne rows 1 0 (z 0) (z 1), likOne rows 0 1 (z 0) (z 1)] : Plane)
  refine (PiLp.continuous_toLp 2 _).comp (continuous_pi fun i => ?_)
  fin_cases i
  · exact c1
  · exact c2

lemma continuous_matH (rows : List Row) : Continuous fun z => (matH rows z).toContinuousLinearMap := by
  have c1 : Continuous fun z : Plane => likTwo rows 1 0 (z 0) (z 1) := on_plane (f := fun p : ℝ × ℝ => likTwo rows 1 0 p.1 p.2) (continuous_likTwo rows 1 0)
  have c2 : Continuous fun z : Plane => likTwo rows 0 1 (z 0) (z 1) := on_plane (f := fun p : ℝ × ℝ => likTwo rows 0 1 p.1 p.2) (continuous_likTwo rows 0 1)
  have c3 : Continuous fun z : Plane => likTwo rows 1 1 (z 0) (z 1) := on_plane (f := fun p : ℝ × ℝ => likTwo rows 1 1 p.1 p.2) (continuous_likTwo rows 1 1)
  exact continuous_sym c1.neg (((c3.sub c1).sub c2).div_const 2).neg c2.neg

lemma gamma_smooth (h : ∀ row ∈ rows, row.Watched) : (gammaClimb rows).Smooth where
  slope z v t := by
    have d := (lik_slopes h (z 0) (z 1) (v 0) (v 1) t).1
    show HasDerivAt (fun t : ℝ => scaledLik rows ((z + t • v) 0, (z + t • v) 1)) ⟪slopeG rows (z + t • v), v⟫ t
    rw [slopeG_inner]; simpa using d
  bend z v w t := by
    have d := lik_mixed h (z 0) (z 1) (v 0) (v 1) (w 0) (w 1) t
    show HasDerivAt (fun t : ℝ => ⟪slopeG rows (z + t • v), w⟫) (-⟪matH rows (z + t • v) v, w⟫) t
    simp only [slopeG_inner]
    unfold matH; rw [sym_inner]
    refine HasDerivAt.congr_deriv (by simpa using d) ?_
    simp; ring
  contF := (continuous_scaledLik fun row hr => (h row hr).1).comp continuous_coord
  contg := continuous_slopeG rows
  contH := continuous_matH rows

/-! ### The scale -/

/-- The weight of all rows is above 0. -/
lemma total_pos (h : ∀ row ∈ rows, row.Watched) (hf : ∃ row ∈ rows, IsFailure row) : 0 < (rows.map Row.n).sum := by
  obtain ⟨row, hr, -⟩ := hf
  exact List.sum_pos _ (fun x hx => by obtain ⟨q, hq, rfl⟩ := List.mem_map.1 hx; exact (h q hq).1.1.1) (by simpa using List.ne_nil_of_mem hr)

lemma scale_entries {W : ℝ} (hW : 0 < W) (z : Plane) : 0 < 1 / √(W * spread (exp (z 0))) ∧ 0 < 1 / √(W * exp (z 0)) := by
  have a := (spread_bounds (exp_pos (z 0))).1
  have : 0 < spread (exp (z 0)) := by linarith
  constructor <;> positivity

/-- On a bounded set the entries of `J^{-1/2}` are between two numbers above 0. -/
lemma scale_box {W : ℝ} (hW : 0 < W) (R : ℝ) : ∃ lo hi, 0 < lo ∧ 0 < hi ∧ ∀ z : Plane, ‖z‖ ≤ R →
    (lo ≤ 1 / √(W * spread (exp (z 0))) ∧ 1 / √(W * spread (exp (z 0))) ≤ hi) ∧ lo ≤ 1 / √(W * exp (z 0)) ∧ 1 / √(W * exp (z 0)) ≤ hi := by
  set up := W * (1 + exp R) with hup
  set dn := W * min (1 / 2) (exp (-R)) with hdn
  have u0 : 0 < up := by positivity
  have d0 : 0 < dn := mul_pos hW (lt_min (by norm_num) (exp_pos _))
  have key : ∀ x, dn ≤ x → x ≤ up → 1 / √up ≤ 1 / √x ∧ 1 / √x ≤ 1 / √dn := fun x h1 h2 =>
    ⟨one_div_le_one_div_of_le (sqrt_pos.2 (d0.trans_le h1)) (sqrt_le_sqrt h2), one_div_le_one_div_of_le (sqrt_pos.2 d0) (sqrt_le_sqrt h1)⟩
  refine ⟨1 / √up, 1 / √dn, by positivity, by positivity, fun z hz => ?_⟩
  have c := abs_le.1 ((coord_le z).1.trans hz)
  obtain ⟨a1, a2⟩ := spread_bounds (exp_pos (z 0))
  have e1 : exp (-R) ≤ exp (z 0) := exp_le_exp.2 c.1
  have e2 : exp (z 0) ≤ exp R := exp_le_exp.2 c.2
  have p := exp_pos R
  exact ⟨key _ (mul_le_mul_of_nonneg_left ((min_le_left _ _).trans a1.le) hW.le) (mul_le_mul_of_nonneg_left (by linarith) hW.le),
    key _ (mul_le_mul_of_nonneg_left ((min_le_right _ _).trans e1) hW.le) (mul_le_mul_of_nonneg_left (by linarith) hW.le)⟩

lemma diag_norm {x y lo hi : ℝ} (hlo : 0 < lo) (hx : lo ≤ x ∧ x ≤ hi) (hy : lo ≤ y ∧ y ≤ hi) (v : Plane) : lo ^ 2 * ‖v‖ ^ 2 ≤ ‖sym x 0 y v‖ ^ 2 ∧ ‖sym x 0 y v‖ ≤ hi * ‖v‖ := by
  have hhi : 0 < hi := hlo.trans_le (hx.1.trans hx.2)
  have e : ‖sym x 0 y v‖ ^ 2 = x ^ 2 * v 0 ^ 2 + y ^ 2 * v 1 ^ 2 := by rw [plane_norm, sym_zero, sym_one]; ring
  have a1 := pow_le_pow_left₀ hlo.le hx.1 2
  have a2 := pow_le_pow_left₀ hlo.le hy.1 2
  have b1 := pow_le_pow_left₀ (hlo.le.trans hx.1) hx.2 2
  have b2 := pow_le_pow_left₀ (hlo.le.trans hy.1) hy.2 2
  have s0 := sq_nonneg (v 0)
  have s1 := sq_nonneg (v 1)
  constructor
  · rw [e, plane_norm]; nlinarith
  · refine (sq_le_sq₀ (norm_nonneg _) (by positivity)).1 ?_
    rw [e, mul_pow, plane_norm]; nlinarith

/-! ### The matrix of the direction -/

lemma matD_fair (h : ∀ row ∈ rows, row.Watched) (hf : ∃ row ∈ rows, IsFailure row) (R : ℝ) :
    (∃ a > 0, ∀ z, ‖z‖ ≤ R → ∀ v, a * ‖v‖ ^ 2 ≤ ⟪v, matD rows z v⟫) ∧ ∃ A, 0 < A ∧ ∀ z, ‖z‖ ≤ R → ∀ v, ‖matD rows z v‖ ≤ A * ‖v‖ := by
  obtain ⟨lo, hi, hlo, hhi, box⟩ := scale_box (total_pos h hf) R
  obtain ⟨M, hM, bH, -⟩ := (gamma_smooth h).bounded R
  have eps : (0 : ℝ) < 1e-9 := by norm_num
  have sn : ∀ z, ‖z‖ ≤ R → ∀ v, lo ^ 2 * ‖v‖ ^ 2 ≤ ‖scale (rows.map Row.n).sum z v‖ ^ 2 ∧ ‖scale (rows.map Row.n).sum z v‖ ≤ hi * ‖v‖ := fun z hz v => diag_norm hlo (box z hz).1 (box z hz).2 v
  constructor
  · refine ⟨(max (hi * (M * hi)) 1e-9)⁻¹ * lo ^ 2, by have := lt_max_of_lt_right (b := hi * (M * hi)) eps; positivity, fun z hz v => ?_⟩
    have big : ∀ v, ‖scaled rows z v‖ ≤ hi * (M * hi) * ‖v‖ := fun v => by
      have e1 := (sn z hz (matH rows z (scale (rows.map Row.n).sum z v))).2
      have e2 : ‖matH rows z (scale (rows.map Row.n).sum z v)‖ ≤ M * ‖scale (rows.map Row.n).sum z v‖ :=
        (((gammaClimb rows).H z).le_opNorm _).trans (mul_le_mul_of_nonneg_right (bH z hz) (norm_nonneg _))
      have e3 := (sn z hz v).2
      calc _ ≤ hi * (M * (hi * ‖v‖)) := e1.trans (by gcongr; exact e2.trans (by gcongr))
        _ = _ := by ring
    have l := regInv_low (hT := scaled_symmetric rows z) eps big (scale (rows.map Row.n).sum z v)
    have e : ⟪v, matD rows z v⟫ = ⟪scale (rows.map Row.n).sum z v, regInv 1e-9 (scaled rows z) (scaled_symmetric rows z) (scale (rows.map Row.n).sum z v)⟫ := by
      unfold matD; rw [scale]; exact (sym_symmetric _ _ _ _ _).symm
    rw [e]
    refine le_trans ?_ l
    rw [mul_assoc]
    exact mul_le_mul_of_nonneg_left (sn z hz v).1 (inv_nonneg.2 (eps.le.trans (le_max_right _ _)))
  · refine ⟨hi * ((1e-9)⁻¹ * hi), by positivity, fun z hz v => ?_⟩
    have e1 := (sn z hz (regInv 1e-9 (scaled rows z) (scaled_symmetric rows z) (scale (rows.map Row.n).sum z v))).2
    have e2 := regInv_high (hT := scaled_symmetric rows z) eps (scale (rows.map Row.n).sum z v)
    have e3 := (sn z hz v).2
    calc _ ≤ hi * ((1e-9)⁻¹ * (hi * ‖v‖)) := e1.trans (by gcongr; exact e2.trans (by gcongr))
      _ = _ := by ring

lemma firstLen_spec (h : Plane) : 0 < firstLen h ∧ firstLen h ≤ 1 ∧ firstLen h * ‖h‖ ≤ 4 ∧ (firstLen h = 1 ∨ 2 ≤ firstLen h * ‖h‖) := by
  obtain ⟨c0, c1⟩ := coord_le h
  have n := norm_le_coords h
  have m0 := le_max_left |h 0| |h 1|
  have m1 := le_max_right |h 0| |h 1|
  have m2 : max |h 0| |h 1| ≤ ‖h‖ := max_le c0 c1
  unfold firstLen
  by_cases q : max |h 0| |h 1| ≤ 2
  · rw [ite_eq_left q]; exact ⟨one_pos, le_rfl, by linarith, Or.inl rfl⟩
  · rw [ite_eq_right q]
    push Not at q
    have p : 0 < max |h 0| |h 1| := by linarith
    refine ⟨by positivity, by rw [div_le_one p]; exact q.le, ?_, Or.inr ?_⟩
    · rw [div_mul_eq_mul_div, div_le_iff₀ p]; linarith
    · rw [div_mul_eq_mul_div, le_div_iff₀ p]; linarith

lemma gamma_fair (h : ∀ row ∈ rows, row.Watched) (hf : ∃ row ∈ rows, IsFailure row) : (gammaClimb rows).Fair 4 2 where
  rpos := by norm_num
  spos := by norm_num
  low R := (matD_fair h hf R).1
  high R := (matD_fair h hf R).2
  tpos z := (firstLen_spec _).1
  tone z := (firstLen_spec _).2.1
  move z := (firstLen_spec _).2.2.1
  whole z := (firstLen_spec _).2.2.2

/-- The best answer in the plane, and a bound on the points as high as a start. -/
lemma plane_best (h : ∀ row ∈ rows, row.Watched) (hf : ∃ row ∈ rows, IsFailure row) (sp : Spread rows) (T : ∀ k, 0 < k → ∀ s, Tilted k s) :
    ∃ z : Plane, (∀ y, slopeG rows y = 0 ↔ y = z) ∧ (∀ p, p ≠ (z 0, z 1) → scaledLik rows p < scaledLik rows (z 0, z 1)) ∧ ∀ z₀ : Plane, ∃ R, ∀ y : Plane, scaledLik rows (z₀ 0, z₀ 1) ≤ scaledLik rows (y 0, y 1) → ‖y‖ ≤ R := by
  obtain ⟨out, p, one, best, -⟩ := gamma_running_one_best h hf sp T
  refine ⟨!₂[p.1, p.2], fun y => ?_, by simpa using best, fun z₀ => ?_⟩
  · have e : slopeG rows y = 0 ↔ likOne rows 1 0 (y 0) (y 1) = 0 ∧ likOne rows 0 1 (y 0) (y 1) = 0 := by
      constructor
      · intro q
        exact ⟨by simpa [slopeG] using congrArg (fun v : Plane => v 0) q, by simpa [slopeG] using congrArg (fun v : Plane => v 1) q⟩
      · rintro ⟨q1, q2⟩; ext i; fin_cases i
        · simpa [slopeG] using q1
        · simpa [slopeG] using q2
    rw [e]
    refine (one (y 0, y 1)).trans ⟨fun q => ?_, fun q => by rw [q]; simp⟩
    ext i; fin_cases i
    · simpa using (Prod.ext_iff.1 q).1
    · simpa using (Prod.ext_iff.1 q).2
  · have ev := out.eventually (eventually_lt_atBot (scaledLik rows (z₀ 0, z₀ 1)))
    obtain ⟨K, hK, sub⟩ := mem_cocompact.1 ev
    obtain ⟨R, hR⟩ := hK.isBounded.exists_norm_le
    refine ⟨2 * R, fun y hy => ?_⟩
    have mem : (y 0, y 1) ∈ K := by
      by_contra hn
      exact absurd (sub hn) (not_lt.2 hy)
    have b := hR _ mem
    rw [Prod.norm_def, max_le_iff, norm_eq_abs, norm_eq_abs] at b
    linarith [norm_le_coords y, b.1, b.2]

/-- **Theorem 2 (ii)** of gamma_direct.rst, first part. Let there be a best answer. From any start the steps of the page go to it. -/
theorem gamma_climb_arrives (h : ∀ row ∈ rows, row.Watched) (hf : ∃ row ∈ rows, IsFailure row) (sp : Spread rows) (T : ∀ k, 0 < k → ∀ s, Tilted k s) :
    ∃ z : Plane, (∀ p, p ≠ (z 0, z 1) → scaledLik rows p < scaledLik rows (z 0, z 1)) ∧ ∀ z₀ : Plane, Tendsto (fun n => (gammaStep rows)^[n] z₀) atTop (𝓝 z) := by
  obtain ⟨z, one, best, far⟩ := plane_best h hf sp T
  refine ⟨z, best, fun z₀ => ?_⟩
  obtain ⟨R, hR⟩ := far z₀
  exact climb_arrives (gamma_smooth h) (gamma_fair h hf) z₀ hR fun y hy => (one y).1 hy

/-! ### The last steps -/

/-- `J^{-1/2} H J^{-1/2}`, its entries. -/
lemma scaled_eq (rows : List Row) (z : Plane) : scaled rows z =
    sym ((1 / √((rows.map Row.n).sum * spread (exp (z 0)))) ^ 2 * -bendX rows (z 0) (z 1)) (1 / √((rows.map Row.n).sum * spread (exp (z 0))) * (1 / √((rows.map Row.n).sum * exp (z 0))) * -bendY rows (z 0) (z 1))
      ((1 / √((rows.map Row.n).sum * exp (z 0))) ^ 2 * -bendZ rows (z 0) (z 1)) := by
  refine LinearMap.ext fun v => ?_
  unfold scaled scale matH
  ext i; fin_cases i <;> simp <;> ring

lemma sym_sub (X Y Z X' Y' Z' : ℝ) (v : Plane) : sym X Y Z v - sym X' Y' Z' v = sym (X - X') (Y - Y') (Z - Z') v := by
  ext i; fin_cases i <;> simp <;> ring

lemma small_near {P Q R : Plane → ℝ} (h1 : Continuous P) (h2 : Continuous Q) (h3 : Continuous R) (z : Plane) {δ : ℝ} (hδ : 0 < δ) : ∀ᶠ y in 𝓝 z, |P y - P z| + 2 * |Q y - Q z| + |R y - R z| < δ := by
  have c : Continuous fun y => |P y - P z| + 2 * |Q y - Q z| + |R y - R z| := by fun_prop
  exact c.continuousAt.eventually (gt_mem_nhds (by simpa using hδ))

/-- Near a place where every `w_i` is above `1e-9` they all are, and `D = H⁻¹`. -/
lemma matD_inv (h : ∀ row ∈ rows, row.Watched) (hf : ∃ row ∈ rows, IsFailure row) {z : Plane} (w : ∀ i, (1e-9 : ℝ) < val (scaled rows z) (scaled_symmetric rows z) i) :
    ∀ᶠ y in 𝓝 z, ∀ v, matH rows y (matD rows y v) = v := by
  have eps : (0 : ℝ) < 1e-9 := by norm_num
  have hW := total_pos h hf
  obtain ⟨m, hm, low⟩ := room w
  -- the entries have no jumps
  have cs : Continuous fun y : Plane => 1 / √((rows.map Row.n).sum * spread (exp (y 0))) := by
    have c1 : Continuous fun κ : ℝ => spread (exp κ) := continuous_iff_continuousAt.2 fun x => ContinuousAt.comp (f := exp) (g := spread) (hasDerivAt_spread (exp_pos x)).continuousAt continuous_exp.continuousAt
    have c2 : Continuous fun y : Plane => spread (exp (y 0)) := c1.comp (by fun_prop : Continuous fun y : Plane => y 0)
    refine continuous_const.div (continuous_sqrt.comp (continuous_const.mul c2)) fun y => ?_
    have := (spread_bounds (exp_pos (y 0))).1
    have : 0 < spread (exp (y 0)) := by linarith
    positivity
  have ct : Continuous fun y : Plane => 1 / √((rows.map Row.n).sum * exp (y 0)) := by
    refine continuous_const.div (by fun_prop) fun y => ?_
    positivity
  have cX : Continuous fun y : Plane => bendX rows (y 0) (y 1) := on_plane (f := fun p : ℝ × ℝ => likTwo rows 1 0 p.1 p.2) (continuous_likTwo rows 1 0)
  have cZ : Continuous fun y : Plane => bendZ rows (y 0) (y 1) := on_plane (f := fun p : ℝ × ℝ => likTwo rows 0 1 p.1 p.2) (continuous_likTwo rows 0 1)
  have cT : Continuous fun y : Plane => likTwo rows 1 1 (y 0) (y 1) := on_plane (f := fun p : ℝ × ℝ => likTwo rows 1 1 p.1 p.2) (continuous_likTwo rows 1 1)
  have cY : Continuous fun y : Plane => bendY rows (y 0) (y 1) := ((cT.sub cX).sub cZ).div_const 2
  have c1 : Continuous fun y : Plane => (1 / √((rows.map Row.n).sum * spread (exp (y 0)))) ^ 2 * -bendX rows (y 0) (y 1) := (cs.pow 2).mul cX.neg
  have c2 : Continuous fun y : Plane => 1 / √((rows.map Row.n).sum * spread (exp (y 0))) * (1 / √((rows.map Row.n).sum * exp (y 0))) * -bendY rows (y 0) (y 1) := (cs.mul ct).mul cY.neg
  have c3 : Continuous fun y : Plane => (1 / √((rows.map Row.n).sum * exp (y 0))) ^ 2 * -bendZ rows (y 0) (y 1) := (ct.pow 2).mul cZ.neg
  have near := small_near c1 c2 c3 z (by linarith : 0 < (m - 1e-9) / 2)
  filter_upwards [near] with y hy v
  have low' : ∀ v, (m + 1e-9) / 2 * ‖v‖ ^ 2 ≤ ⟪scaled rows y v, v⟫ := fun v => by
    have e : ⟪scaled rows y v, v⟫ = ⟪scaled rows z v, v⟫ + ⟪scaled rows y v - scaled rows z v, v⟫ := by rw [← inner_add_left]; congr 1; abel
    have b : |⟪scaled rows y v - scaled rows z v, v⟫| ≤ (m - 1e-9) / 2 * ‖v‖ * ‖v‖ := by
      refine (abs_real_inner_le_norm _ _).trans (mul_le_mul_of_nonneg_right ?_ (norm_nonneg _))
      rw [scaled_eq, scaled_eq, sym_sub]
      exact (sym_norm _ _ _ _).trans (mul_le_mul_of_nonneg_right hy.le (norm_nonneg _))
    have := (abs_le.1 b).1
    rw [e]; linarith [low v]
  have w' : ∀ i, (1e-9 : ℝ) < val (scaled rows y) (scaled_symmetric rows y) i := fun i => lt_of_lt_of_le (by linarith) (eigen_low low' i)
  have inv := regInv_inv w' eps (scale (rows.map Row.n).sum y v)
  -- `J^{-1/2}` is one to one
  obtain ⟨p1, p2⟩ := scale_entries hW y
  have inj : ∀ u v : Plane, scale (rows.map Row.n).sum y u = scale (rows.map Row.n).sum y v → u = v := fun u v q => by
    have q0 := congrArg (fun v : Plane => v 0) q
    have q1 := congrArg (fun v : Plane => v 1) q
    simp only [scale, sym_zero, sym_one, zero_mul, add_zero, zero_add] at q0 q1
    ext i; fin_cases i
    · exact mul_left_cancel₀ p1.ne' q0
    · exact mul_left_cancel₀ p2.ne' q1
  exact inj _ _ inv

/-- Where every `w_i` is above `1e-9` the second slopes are those of a strict peak. -/
lemma strict_at (h : ∀ row ∈ rows, row.Watched) (hf : ∃ row ∈ rows, IsFailure row) {z' : Plane} (w : ∀ i, (1e-9 : ℝ) < val (scaled rows z') (scaled_symmetric rows z') i) :
    ∃ m > 0, ∀ v, m * ‖v‖ ^ 2 ≤ ⟪matH rows z' v, v⟫ := by
  have eps : (0 : ℝ) < 1e-9 := by norm_num
  have hW := total_pos h hf
  obtain ⟨lo, hi, hlo, hhi, box⟩ := scale_box hW ‖z'‖
  obtain ⟨m, hm, low⟩ := room w
  have hm0 : 0 < m := eps.trans hm
  obtain ⟨p1, p2⟩ := scale_entries hW z'
  refine ⟨m / hi ^ 2, by positivity, fun v => ?_⟩
  set u : Plane := !₂[v 0 / (1 / √((rows.map Row.n).sum * spread (exp (z' 0)))), v 1 / (1 / √((rows.map Row.n).sum * exp (z' 0)))] with hu
  have su : scale (rows.map Row.n).sum z' u = v := by
    ext i; fin_cases i
    · simp only [scale, Fin.zero_eta, sym_zero, zero_mul, add_zero]
      show _ * (v 0 / _) = v 0
      rw [mul_div_cancel₀ _ p1.ne']
    · simp only [scale, Fin.mk_one, sym_one, zero_mul, zero_add]
      show _ * (v 1 / _) = v 1
      rw [mul_div_cancel₀ _ p2.ne']
  have l := low u
  have e : ⟪scaled rows z' u, u⟫ = ⟪matH rows z' v, v⟫ := by
    show ⟪scale _ z' (matH rows z' (scale _ z' u)), u⟫ = _
    nth_rewrite 1 [scale]
    rw [sym_symmetric, su]
    have : sym (1 / √((rows.map Row.n).sum * spread (exp (z' 0)))) 0 (1 / √((rows.map Row.n).sum * exp (z' 0))) u = v := su
    rw [this]
  have n := (diag_norm hlo (box z' le_rfl).1 (box z' le_rfl).2 u).2
  have n' : ‖v‖ ≤ hi * ‖u‖ := by
    have : sym (1 / √((rows.map Row.n).sum * spread (exp (z' 0)))) 0 (1 / √((rows.map Row.n).sum * exp (z' 0))) u = v := su
    rwa [this] at n
  rw [← e]
  refine le_trans ?_ l
  rw [div_mul_eq_mul_div, div_le_iff₀ (by positivity)]
  have := pow_le_pow_left₀ (norm_nonneg _) n' 2
  nlinarith

/-- Near a place with no slope the first length is 1. -/
lemma first_at (h : ∀ row ∈ rows, row.Watched) (hf : ∃ row ∈ rows, IsFailure row) {z' : Plane} (flat : slopeG rows z' = 0) : ∀ᶠ y in 𝓝 z', firstLen (matD rows y (slopeG rows y)) = 1 := by
  obtain ⟨A, hA, high⟩ := (matD_fair h hf (‖z'‖ + 1)).2
  have c : Tendsto (fun y => A * ‖slopeG rows y‖) (𝓝 z') (𝓝 0) := by
    have := ((continuous_slopeG rows).norm.tendsto z').const_mul A
    rwa [flat, norm_zero, mul_zero] at this
  filter_upwards [c.eventually (gt_mem_nhds two_pos), Metric.ball_mem_nhds z' one_pos] with y hy hb
  have hn : ‖y‖ ≤ ‖z'‖ + 1 := by
    have : ‖y - z'‖ < 1 := by rw [← dist_eq_norm]; exact hb
    have := norm_sub_norm_le y z'
    linarith
  have d := high y hn (slopeG rows y)
  obtain ⟨c0, c1⟩ := coord_le (matD rows y (slopeG rows y))
  unfold firstLen
  rw [ite_eq_left (max_le (by linarith) (by linarith))]

/-- Near any place the second slopes change by at most a number times the distance. -/
lemma lip_at (h : ∀ row ∈ rows, row.Watched) (z' : Plane) :
    ∃ B, 0 ≤ B ∧ ∃ ρ > 0, ∀ y ∈ Metric.ball z' ρ, ∀ x ∈ Metric.ball z' ρ, ‖(gammaClimb rows).H y - (gammaClimb rows).H x‖ ≤ B * ‖y - x‖ := by
  obtain ⟨B1, hB1, l1⟩ := lik_two_lipschitz h 1 0 (‖z'‖ + 1)
  obtain ⟨B2, hB2, l2⟩ := lik_two_lipschitz h 0 1 (‖z'‖ + 1)
  obtain ⟨B3, hB3, l3⟩ := lik_two_lipschitz h 1 1 (‖z'‖ + 1)
  refine ⟨2 * (B1 + 2 * (B3 + B1 + B2) + B2), by positivity, 1, one_pos, fun y hy x hx => ?_⟩
  have inside : ∀ y ∈ Metric.ball z' 1, |y 0| ≤ ‖z'‖ + 1 ∧ |y 1| ≤ ‖z'‖ + 1 := fun y hy => by
    have : ‖y - z'‖ < 1 := by rw [← dist_eq_norm]; exact hy
    have := norm_sub_norm_le y z'
    obtain ⟨c0, c1⟩ := coord_le y
    exact ⟨by linarith, by linarith⟩
  obtain ⟨y0, y1⟩ := inside y hy
  obtain ⟨x0, x1⟩ := inside x hx
  have g1 := l1 (y 0) (y 1) (x 0) (x 1) y0 y1 x0 x1
  have g2 := l2 (y 0) (y 1) (x 0) (x 1) y0 y1 x0 x1
  have g3 := l3 (y 0) (y 1) (x 0) (x 1) y0 y1 x0 x1
  obtain ⟨c0, c1⟩ := coord_le (y - x)
  have d : |y 0 - x 0| + |y 1 - x 1| ≤ 2 * ‖y - x‖ := by
    have e0 : (y - x) 0 = y 0 - x 0 := rfl
    have e1 : (y - x) 1 = y 1 - x 1 := rfl
    rw [e0] at c0; rw [e1] at c1; linarith
  have d0 : 0 ≤ |y 0 - x 0| + |y 1 - x 1| := by positivity
  have gY : |-bendY rows (y 0) (y 1) - -bendY rows (x 0) (x 1)| ≤ (B3 + B1 + B2) * (|y 0 - x 0| + |y 1 - x 1|) := by
    unfold bendY likCross
    rw [abs_le] at g1 g2 g3 ⊢
    have q : 0 ≤ (B3 + B1 + B2) * (|y 0 - x 0| + |y 1 - x 1|) := by positivity
    constructor <;> linarith [g1.1, g1.2, g2.1, g2.2, g3.1, g3.2]
  have gX : |-bendX rows (y 0) (y 1) - -bendX rows (x 0) (x 1)| ≤ B1 * (|y 0 - x 0| + |y 1 - x 1|) := by
    unfold bendX; rw [neg_sub_neg, abs_sub_comm]; exact g1
  have gZ : |-bendZ rows (y 0) (y 1) - -bendZ rows (x 0) (x 1)| ≤ B2 * (|y 0 - x 0| + |y 1 - x 1|) := by
    unfold bendZ; rw [neg_sub_neg, abs_sub_comm]; exact g2
  refine ContinuousLinearMap.opNorm_le_bound _ (by positivity) fun v => ?_
  show ‖matH rows y v - matH rows x v‖ ≤ _
  unfold matH
  rw [sym_sub]
  refine (sym_norm _ _ _ _).trans (mul_le_mul_of_nonneg_right ?_ (norm_nonneg _))
  have := mul_le_mul_of_nonneg_left d (by positivity : 0 ≤ B1 + 2 * (B3 + B1 + B2) + B2)
  linarith

/-- **Theorem 2 (ii)** of gamma_direct.rst, second part. Let `z` be the best answer, and the eigenvalues `w_i` of `J^{-1/2} H J^{-1/2}` there above `1e-9`. Then from some step on the whole step is taken (`t = 1`), `M = H` (`M⁻¹ v` is what `H` takes to `v`), and each
distance to `z` is at most a constant times the square of the one before. -/
theorem gamma_climb_squares (h : ∀ row ∈ rows, row.Watched) (hf : ∃ row ∈ rows, IsFailure row) (sp : Spread rows) (T : ∀ k, 0 < k → ∀ s, Tilted k s) {z : Plane}
    (best : ∀ p, p ≠ (z 0, z 1) → scaledLik rows p < scaledLik rows (z 0, z 1)) (w : ∀ i, (1e-9 : ℝ) < val (scaled rows z) (scaled_symmetric rows z) i) (z₀ : Plane) :
    ∃ C, ∀ᶠ n in atTop, (gammaClimb rows).len ((gammaStep rows)^[n] z₀) = 1 ∧ (∀ v, matH rows ((gammaStep rows)^[n] z₀) (matD rows ((gammaStep rows)^[n] z₀) v) = v) ∧
      ‖(gammaStep rows)^[n + 1] z₀ - z‖ ≤ C * ‖(gammaStep rows)^[n] z₀ - z‖ ^ 2 := by
  have hW := total_pos h hf
  -- `z` is where the steps go
  obtain ⟨z', one, best', far⟩ := plane_best h hf sp T
  have same : z' = z := by
    by_contra hne
    have hd : ((z' 0, z' 1) : ℝ × ℝ) ≠ (z 0, z 1) := fun q => hne (plane_ext (Prod.ext_iff.1 q).1 (Prod.ext_iff.1 q).2)
    exact absurd (best _ hd) (not_lt.2 (best' _ (Ne.symm hd)).le)
  subst same
  obtain ⟨R, hR⟩ := far z₀
  have lim : Tendsto (fun n => (gammaStep rows)^[n] z₀) atTop (𝓝 z') := climb_arrives (gamma_smooth h) (gamma_fair h hf) z₀ hR fun y hy => (one y).1 hy
  have flat : slopeG rows z' = 0 := (one z').2 rfl
  have inv := matD_inv h hf w
  have eps : (0 : ℝ) < 1e-9 := by norm_num
  have newton : (gammaClimb rows).Newton z' := ⟨flat, strict_at h hf w, inv, first_at h hf flat, lip_at h z'⟩
  obtain ⟨C, -, sq0⟩ := climb_squares (gamma_smooth h) newton
  have sq : ∀ᶠ y in 𝓝 z', (gammaClimb rows).len y = 1 ∧ ‖gammaStep rows y - z'‖ ≤ C * ‖y - z'‖ ^ 2 := sq0.mono fun y q => ⟨q.1, q.2.2⟩
  refine ⟨C, ?_⟩
  filter_upwards [lim.eventually sq, lim.eventually inv] with n q1 q2
  refine ⟨q1.1, q2, ?_⟩
  rw [Function.iterate_succ_apply']
  exact q1.2

end Surpyval.GammaDirectBest

#print axioms Surpyval.GammaDirectBest.gamma_running_best_iff
#print axioms Surpyval.GammaDirectBest.gamma_running_one_best
#print axioms Surpyval.GammaDirectBest.gamma_climb_arrives
#print axioms Surpyval.GammaDirectBest.gamma_climb_squares
