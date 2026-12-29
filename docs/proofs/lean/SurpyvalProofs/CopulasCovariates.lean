import SurpyvalProofs.CopulasFar
import SurpyvalProofs.CopulasFarGauss
import SurpyvalProofs.CopulasFrankTwo
import SurpyvalProofs.CopulasGaussBest
import SurpyvalProofs.CopulasBounds

/-!
# A dependence that follows covariates

`docs/proofs/copulas.rst`, Theorem 12: the Frank and the Gaussian of two series, where each row has its
own parameter, a linear function `w i` of the coefficients `g`. The coefficients are in any space of
finite dimension.
-/

open Set Filter Topology

namespace Surpyval.CopulasCovariates

/-! ## The coefficients cannot run off -/

section

variable {V I : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V] [FiniteDimensional ℝ V] [Fintype I]

/-- If only `g = 0` is 0 in all the rows `J`, some of them is of the size of `g`. -/
lemma some_large (w : I → V →ₗ[ℝ] ℝ) (J : Set I) (hJ : ∀ g, (∀ i ∈ J, w i g = 0) → g = 0) :
    ∃ e > 0, ∀ g ≠ 0, ∃ i ∈ J, e * ‖g‖ ≤ |w i g| := by
  classical
  let L : V →ₗ[ℝ] (J → ℝ) := LinearMap.pi fun i => w i
  have inj : Function.Injective L := by
    rw [injective_iff_map_eq_zero]
    exact fun g hg => hJ g fun i hi => congrFun hg ⟨i, hi⟩
  obtain ⟨K, K0, hK⟩ := L.injective_iff_antilipschitz.mp inj
  have K0' : (0 : ℝ) < K := K0
  refine ⟨1 / (2 * K), by positivity, fun g hg => ?_⟩
  by_contra hn
  push Not at hn
  have h1 : ‖L g‖ ≤ 1 / (2 * K) * ‖g‖ := by
    refine (pi_norm_le_iff_of_nonneg (by positivity)).mpr fun i => ?_
    exact (hn i i.2).le
  have h2 := hK.le_mul_dist g 0
  simp only [map_zero, dist_zero_right] at h2
  have h3 := mul_le_mul_of_nonneg_left h1 K0'.le
  have h4 : (K : ℝ) * (1 / (2 * K) * ‖g‖) = ‖g‖ / 2 := by field_simp
  have := norm_pos_iff.mpr hg
  linarith

lemma all_small (w : I → V →ₗ[ℝ] ℝ) : ∃ K > 0, ∀ g i, |w i g| ≤ K * ‖g‖ := by
  classical
  let L : V →ₗ[ℝ] (I → ℝ) := LinearMap.pi w
  obtain ⟨K, K0, hK⟩ := (LinearMap.toContinuousLinearMap L).bound
  exact ⟨K, K0, fun g i => (norm_le_pi_norm (L g) i).trans (hK g)⟩

/-- A sum of continuous functions, each of one linear function of `g`, has a highest value: each may
rise at most as `U`, and in the rows `J`, which are 0 together only at `g = 0`, it falls by `D i`, which
wins against any multiple of `U`. -/
lemma best_of_falls (w : I → V →ₗ[ℝ] ℝ) (J : Set I) (hJ : ∀ g, (∀ i ∈ J, w i g = 0) → g = 0)
    {f : I → ℝ → ℝ} (hf : ∀ i, Continuous (f i)) {c k : I → ℝ} (hk : ∀ i, 0 ≤ k i) {U : ℝ → ℝ}
    {D : I → ℝ → ℝ} (U1 : MonotoneOn U (Ici 0)) (D1 : ∀ i ∈ J, MonotoneOn (D i) (Ici 0))
    (hU : ∀ i x, f i x ≤ c i + k i * U |x|) (hD : ∀ i ∈ J, ∀ x, f i x ≤ c i + k i * U |x| - D i |x|)
    (win : ∀ i ∈ J, ∀ a e K : ℝ, 0 ≤ a → 0 < e → 0 < K →
      Tendsto (fun t => a * U (K * t) - D i (e * t)) atTop atBot) :
    ∃ g, ∀ g', ∑ i, f i (w i g') ≤ ∑ i, f i (w i g) := by
  classical
  have cont : Continuous fun g => ∑ i, f i (w i g) :=
    continuous_finsetSum _ fun i _ => (hf i).comp (LinearMap.continuous_of_finiteDimensional (w i))
  refine cont.exists_forall_ge (tendsto_atBot.mpr fun B => ?_)
  obtain ⟨e, e0, he⟩ := some_large w J hJ
  obtain ⟨K, K0, hK⟩ := all_small w
  have a0 : 0 ≤ ∑ i, k i := Finset.sum_nonneg fun i _ => hk i
  have ev : ∀ᶠ t : ℝ in atTop, ∀ i : I, i ∈ J →
      (∑ i, k i) * U (K * t) - D i (e * t) ≤ B - ∑ i, c i := by
    refine eventually_all.mpr fun i => ?_
    by_cases hi : i ∈ J
    · exact ((win i hi _ e K a0 e0 K0).eventually_le_atBot _).mono fun t ht _ => ht
    · exact Eventually.of_forall fun t h => absurd h hi
  have n := tendsto_norm_cocompact_atTop (E := V)
  filter_upwards [n.eventually ev, n.eventually (eventually_gt_atTop 0)] with g h1 h2
  obtain ⟨i, hi, large⟩ := he g (norm_pos_iff.mp h2)
  have h3 := h1 i hi
  have mU : ∀ j, U |w j g| ≤ U (K * ‖g‖) := fun j =>
    U1 (mem_Ici.mpr (abs_nonneg _)) (mem_Ici.mpr (by positivity)) (hK g j)
  have mD : D i (e * ‖g‖) ≤ D i |w i g| :=
    D1 i hi (mem_Ici.mpr (by positivity)) (mem_Ici.mpr (abs_nonneg _)) large
  have h4 : ∑ j, f j (w j g) ≤ ∑ j, (c j + k j * U (K * ‖g‖) - if j = i then D i (e * ‖g‖) else 0) := by
    refine Finset.sum_le_sum fun j _ => ?_
    have := mul_le_mul_of_nonneg_left (mU j) (hk j)
    split_ifs with h
    · subst h; linarith [hD j hi (w j g)]
    · linarith [hU j (w j g)]
  refine h4.trans ?_
  rw [Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.sum_mul, Finset.sum_ite_eq' Finset.univ i]
  simp only [Finset.mem_univ, ite_true]
  linarith

end

/-! ## The Frank -/

section Frank

open CopulasRows CopulasFrankTwo CopulasBounds CopulasFar
open CopulasAMH (Side)

lemma theta_side {t : ℝ} (h : 0 < t) : t / (1 - Real.exp (-t)) ≤ 1 + t := by
  have e := Real.add_one_le_exp t
  have p := Real.exp_pos (-t)
  have one : Real.exp t * Real.exp (-t) = 1 := by rw [← Real.exp_add]; simp
  have q : 0 < 1 - Real.exp (-t) := by linarith [exp_below_one (neg_lt_zero.mpr h)]
  rw [div_le_iff₀ q]
  nlinarith

/-- `log c ≤ log (1 + θ) - θ |u - v|` for `θ ≥ 0`. -/
lemma frank_right_side {t u v : ℝ} (h : 0 ≤ t) (hu : u ∈ Ioo (0 : ℝ) 1) (hv : v ∈ Ioo (0 : ℝ) 1) :
    Real.log (like t (.seen u) (.seen v)) ≤ Real.log (1 + t) - t * |u - v| := by
  have hs : Side.Legal (.seen u) := hu
  have hq : Side.Legal (.seen v) := hv
  rcases h.eq_or_lt with rfl | h
  · simp [like, width]
  rw [like_right h.le hs hq, frankAll, ite_eq_right h.ne']
  have one : ∀ {a b : ℝ}, a ∈ Ioo (0 : ℝ) 1 → b ∈ Ioo (0 : ℝ) 1 → a ≤ b →
      Real.log ((frank t).like ⟨[a, b], []⟩) ≤ Real.log (1 + t) - t * (b - a) := by
    intro a b ha hb hab
    have := frank_density (l := [b]) h ha fun v hv => by
      rw [List.mem_singleton.mp hv]; exact ⟨hab, hb.2⟩
    simp only [logDen, List.length_singleton, Nat.factorial_one, Nat.cast_one, Real.log_one, zero_add,
      one_mul, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero] at this
    have q : 0 < 1 - Real.exp (-t) := by linarith [exp_below_one (neg_lt_zero.mpr h)]
    linarith [Real.log_le_log (div_pos h q) (theta_side h)]
  rcases le_total u v with c | c
  · rw [abs_sub_comm, abs_of_nonneg (by linarith)]; exact one hu hv c
  · rw [abs_of_nonneg (by linarith)]
    have e : (frank t).like (told (.seen u) (.seen v)) = (frank t).like ⟨[v, u], []⟩ := by
      simp only [told, Gen.like, List.map_cons, List.map_nil, List.prod_cons, List.prod_nil,
        List.sum_cons, List.sum_nil, List.length_cons]
      rw [mul_comm ((frank t).g u), add_comm ((frank t).tau u)]
      ring_nf
    rw [e]; exact one hv hu c

/-- What the page has in the proof: `log c ≤ log (1 + |η|) - |η| d`. -/
lemma frank_side {t u v : ℝ} (hu : u ∈ Ioo (0 : ℝ) 1) (hv : v ∈ Ioo (0 : ℝ) 1) :
    Real.log (like t (.seen u) (.seen v)) ≤ Real.log (1 + |t|) - |t| * min |u - v| |u + v - 1| := by
  have k := abs_nonneg t
  rcases le_total 0 t with h | h
  · have := frank_right_side h hu hv
    have := mul_le_mul_of_nonneg_left (min_le_left |u - v| |u + v - 1|) k
    rw [abs_of_nonneg h] at this ⊢; linarith
  · have hs : Side.Legal (.seen u) := hu
    have hq : Side.Legal (.seen v) := hv
    have e := like_turned (t := -t) (by linarith) hs hq
    rw [neg_neg] at e
    have := frank_right_side (t := -t) (v := 1 - v) (by linarith) hu ⟨by linarith [hv.2], by linarith [hv.1]⟩
    have a : u - (1 - v) = u + v - 1 := by ring
    rw [a] at this
    have := mul_le_mul_of_nonneg_left (min_le_right |u - v| |u + v - 1|) k
    rw [e]; simp only [turn]
    rw [abs_of_nonpos h] at this ⊢; linarith

/-- Both series are seen. -/
def Both : Side → Side → Prop
  | .seen _, .seen _ => True
  | _, _ => False

lemma frank_le_one {t : ℝ} {s q : Side} (hs : s.Legal) (hq : q.Legal) (h : ¬Both s q) :
    like t s q ≤ 1 := by
  have right : ∀ {t : ℝ} {s q : Side}, 0 ≤ t → s.Legal → q.Legal → ¬Both s q → like t s q ≤ 1 := by
    intro t s q ht hs hq h
    have g : (frankAll t).Good := frank_family.good t ht
    have l := told_legal hs hq
    rw [like_right ht hs hq]
    cases s with
    | seen u => cases q with
      | seen v => exact absurd trivial h
      | range a b => exact one_le_one g hs l.2
    | range a b => cases q with
      | seen v => exact one_le_one g hq l.2
      | range c d =>
        have := none_le_length g l.2 (p := (a, b)) List.mem_cons_self
        obtain ⟨h1, -, h3⟩ : 0 ≤ a ∧ a < b ∧ b ≤ 1 := hs
        simp only at this
        exact this.trans (by linarith)
  rcases le_total 0 t with ht | ht
  · exact right ht hs hq h
  · have e := like_turned (t := -t) (by linarith) hs hq
    rw [neg_neg] at e
    rw [e]
    exact right (by linarith) hs (turn_legal hq) (by
      cases s <;> cases q <;> simp [Both, turn] at h ⊢)

/-- A row says something of the dependence: both series are seen, with `u ≠ v` and `u + v ≠ 1`. -/
def Apart : Side → Side → Prop
  | .seen u, .seen v => u ≠ v ∧ u + v ≠ 1
  | _, _ => False

lemma log_against {a m K : ℝ} (ha : 0 ≤ a) (hm : 0 < m) (hK : 0 < K) :
    Tendsto (fun t => a * Real.log (1 + K * t) - m * t) atTop atBot := by
  -- `log x ≤ δ x - 1 - log δ`
  set δ := m / (2 * (a * K + 1)) with hδ
  have d0 : 0 < δ := by positivity
  have dK : a * K * δ ≤ m / 2 := by
    rw [hδ, mul_div_assoc', div_le_div_iff₀ (by positivity) two_pos]; nlinarith [mul_nonneg ha hK.le]
  have lin : Tendsto (fun t => a * (δ - 1 - Real.log δ) + -(m / 2) * t) atTop atBot :=
    tendsto_atBot_add_const_left _ _ (tendsto_id.const_mul_atTop_of_neg (by linarith))
  refine tendsto_atBot_mono' _ ?_ lin
  filter_upwards [eventually_ge_atTop 0] with t ht
  have p : 0 < 1 + K * t := by positivity
  have := Real.log_le_sub_one_of_pos (mul_pos d0 p)
  rw [Real.log_mul d0.ne' p.ne'] at this
  have := mul_le_mul_of_nonneg_left (show Real.log (1 + K * t) ≤ δ * (1 + K * t) - 1 - Real.log δ by
    linarith) ha
  have := mul_le_mul_of_nonneg_right dK ht
  nlinarith

/-- **Theorem 12** of copulas.rst for the Frank: if the rows seen in both series with `u ≠ v` and
`u + v ≠ 1` have a design of full rank (only `g = 0` is 0 in all of them), there is a best answer. -/
theorem frank_covariates {V I : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]
    [FiniteDimensional ℝ V] [Fintype I] {rows : I → Pair} (h : ∀ i, (rows i).Legal)
    (w : I → V →ₗ[ℝ] ℝ) (full : ∀ g, (∀ i, Apart (rows i).one (rows i).two → w i g = 0) → g = 0) :
    ∃ g, ∀ g', ∑ i, (rows i).n * Real.log (like (w i g') (rows i).one (rows i).two)
      ≤ ∑ i, (rows i).n * Real.log (like (w i g) (rows i).one (rows i).two) := by
  have cont : ∀ i, Continuous fun t => (rows i).n * Real.log (like t (rows i).one (rows i).two) :=
    fun i => by
      have := pairLik_cont (rows := [rows i]) fun r hr => by rw [List.mem_singleton.mp hr]; exact h i
      refine this.congr fun t => ?_
      simp [pairLik]
  have U1 : MonotoneOn (fun t : ℝ => Real.log (1 + t)) (Ici 0) := fun x hx y _ hxy => by
    have : (0 : ℝ) ≤ x := hx
    exact Real.log_le_log (by linarith) (by linarith)
  let d : I → ℝ := fun i => match (rows i).one, (rows i).two with
    | .seen u, .seen v => min |u - v| |u + v - 1|
    | _, _ => 0
  have d0 : ∀ i, 0 ≤ d i := fun i => by
    simp only [d]; split
    · exact le_min (abs_nonneg _) (abs_nonneg _)
    · exact le_rfl
  have bound : ∀ i t, (rows i).n * Real.log (like t (rows i).one (rows i).two)
      ≤ 0 + (rows i).n * Real.log (1 + |t|) - (rows i).n * d i * |t| := by
    intro i t
    obtain ⟨h1, h2, h3⟩ := h i
    have key : Real.log (like t (rows i).one (rows i).two) ≤ Real.log (1 + |t|) - |t| * d i := by
      simp only [d]
      split
      · next u v e1 e2 => rw [e1] at h1 ⊢; rw [e2] at h2 ⊢; exact frank_side h1 h2
      · next hn =>
        have nb : ¬Both (rows i).one (rows i).two := by
          intro hb
          cases e1 : (rows i).one <;> cases e2 : (rows i).two <;> rw [e1, e2] at hb <;>
            first | exact hb.elim | exact hn _ _ e1 e2
        have l1 := frank_le_one (t := t) h1 h2 nb
        have l2 := Real.log_nonneg (show 1 ≤ 1 + |t| by linarith [abs_nonneg t])
        rcases le_or_gt (like t (rows i).one (rows i).two) 0 with hz | hz
        · have p : 0 < like t (rows i).one (rows i).two := by
            rcases le_total 0 t with ht | ht
            · rw [like_right ht h1 h2]; exact (frank_family.good t ht).like_pos (told_legal h1 h2)
            · have e := like_turned (t := -t) (by linarith) h1 h2
              rw [neg_neg] at e
              rw [e, like_right (by linarith) h1 (turn_legal h2)]
              exact (frank_family.good (-t) (by simp only [mem_Ici]; linarith)).like_pos
                (told_legal h1 (turn_legal h2))
          linarith
        · linarith [Real.log_nonpos hz.le l1]
    have := mul_le_mul_of_nonneg_left key h3.le
    linarith
  refine best_of_falls w {i | Apart (rows i).one (rows i).two} full cont (c := fun _ => 0)
    (k := fun i => (rows i).n) (fun i => (h i).2.2.le) (U := fun t => Real.log (1 + t))
    (D := fun i t => (rows i).n * d i * t) U1 (fun i _ x _ y _ hxy => ?_) (fun i t => ?_)
    (fun i _ t => bound i t) fun i hi a e K ha he hK => ?_
  · exact mul_le_mul_of_nonneg_left hxy (mul_nonneg (h i).2.2.le (d0 i))
  · have := mul_nonneg (mul_nonneg (h i).2.2.le (d0 i)) (abs_nonneg t)
    linarith [bound i t]
  · have dp : 0 < d i := by
      simp only [mem_ofPred_eq] at hi
      simp only [d]
      split
      · next u v e1 e2 =>
        rw [e1, e2] at hi
        exact lt_min (abs_pos.mpr (sub_ne_zero.mpr hi.1)) (abs_pos.mpr (sub_ne_zero.mpr hi.2))
      · next hn =>
        exfalso
        cases e1 : (rows i).one <;> cases e2 : (rows i).two <;> rw [e1, e2] at hi <;>
          first | exact hi.elim | exact hn _ _ e1 e2
    have := log_against ha (mul_pos (mul_pos (h i).2.2 dp) he) hK
    simpa only [mul_assoc] using this

end Frank

/-! ## The Gaussian -/

section Gauss

open CopulasGauss CopulasPeaks

lemma tanh_cont : Continuous Real.tanh :=
  (Real.continuous_sinh.div Real.continuous_cosh fun z => (Real.cosh_pos z).ne').congr fun z =>
    (Real.tanh_eq_sinh_div_cosh z).symm

lemma cosh_abs (z : ℝ) : Real.log (Real.cosh z) ≤ |z| := by
  rcases abs_cases z with ⟨e, h⟩ | ⟨e, h⟩
  · rw [e]; exact log_cosh_le h
  · rw [e, ← Real.cosh_neg]; exact log_cosh_le (by linarith)

/-- `log c ≤ |η| - η² d / 4 + (a² + b²) / 4`, as in the proof of the page. -/
lemma gauss_side (z a b : ℝ) : Real.log (gauss (Real.tanh z) a b)
    ≤ |z| - z ^ 2 * min ((a - b) ^ 2) ((a + b) ^ 2) / 4 + (a ^ 2 + b ^ 2) / 4 := by
  rw [gauss_eta]
  set d := min ((a - b) ^ 2) ((a + b) ^ 2) with hd
  have d0 : 0 ≤ d := le_min (sq_nonneg _) (sq_nonneg _)
  have h1 := mul_le_mul_of_nonneg_left (min_le_left ((a - b) ^ 2) ((a + b) ^ 2)) (Real.exp_pos (2 * z)).le
  have h2 := mul_le_mul_of_nonneg_left (min_le_right ((a - b) ^ 2) ((a + b) ^ 2)) (Real.exp_pos (-(2 * z))).le
  -- `e^(2η) + e^(-2η) ≥ 2 η²`
  have h3 : 2 * z ^ 2 ≤ Real.exp (2 * z) + Real.exp (-(2 * z)) := by
    have key : ∀ x : ℝ, 0 ≤ x → 2 * x ^ 2 ≤ Real.exp (2 * x) := fun x hx => by
      have := Real.quadratic_le_exp_of_nonneg (show 0 ≤ 2 * x by linarith)
      nlinarith
    rcases le_total 0 z with h | h
    · linarith [key z h, Real.exp_pos (-(2 * z))]
    · have := key (-z) (by linarith)
      rw [show 2 * -z = -(2 * z) by ring] at this
      linarith [Real.exp_pos (2 * z), neg_sq z]
  have h4 := mul_le_mul_of_nonneg_right h3 d0
  have := cosh_abs z
  linarith

/-- Both series are seen. -/
def BothSeen : Score → Score → Prop
  | .at _, .at _ => True
  | _, _ => False

lemma gauss_le_one {r : ℝ} (hr : r ∈ Ioo (-1 : ℝ) 1) {s q : Score} (hs : s.Legal) (hq : q.Legal)
    (h : ¬BothSeen s q) : like r s q ≤ 1 := by
  cases s with
  | «at» a => cases q with
    | «at» b => exact absurd trivial h
    | range c d => exact cond_le_one c d
  | range a b => cases q with
    | «at» c => exact cond_le_one a b
    | range c d =>
      refine (gauss_wider hr bot_le le_top bot_le le_top (show c < d from hq)).trans (le_of_eq ?_)
      rw [alone hr bot_lt_top]
      have : ∀ x : ℝ, inside ⊥ ⊤ x * bell x = bell x := fun x => by simp [inside]
      simp only [this]
      exact div_self allArea_pos.ne'

/-- A row says something of the dependence: both are seen, with the scores `a ≠ b` and `a ≠ -b`, which is
`u ≠ v` and `u + v ≠ 1`. -/
def ApartSeen : Score → Score → Prop
  | .at a, .at b => a ≠ b ∧ a + b ≠ 0
  | _, _ => False

lemma line_against {a m K : ℝ} (hm : 0 < m) :
    Tendsto (fun t => a * (K * t) - m * t ^ 2) atTop atBot := by
  have h1 : Tendsto (fun t : ℝ => a * K + -m * t) atTop atBot :=
    tendsto_atBot_add_const_left _ _ (tendsto_id.const_mul_atTop_of_neg (by linarith))
  refine (tendsto_id.atTop_mul_atBot₀ h1).congr fun t => ?_
  simp only [id]; ring

/-- **Theorem 12** of copulas.rst for the Gaussian, `ρ = tanh η`. -/
theorem gauss_covariates {V I : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]
    [FiniteDimensional ℝ V] [Fintype I] {rows : I → CopulasGauss.Row} (h : ∀ i, (rows i).Legal)
    (w : I → V →ₗ[ℝ] ℝ)
    (full : ∀ g, (∀ i, ApartSeen (rows i).one (rows i).two → w i g = 0) → g = 0) :
    ∃ g, ∀ g', ∑ i, (rows i).n * Real.log (like (Real.tanh (w i g')) (rows i).one (rows i).two)
      ≤ ∑ i, (rows i).n * Real.log (like (Real.tanh (w i g)) (rows i).one (rows i).two) := by
  have cont : ∀ i, Continuous fun z =>
      (rows i).n * Real.log (like (Real.tanh z) (rows i).one (rows i).two) := fun i => by
    have c := (logLik_cont (rows := [rows i]) fun r hr => by
      rw [List.mem_singleton.mp hr]; exact h i).comp_continuous (f := Real.tanh)
        tanh_cont tanh_mem
    refine c.congr fun t => ?_
    simp [CopulasGauss.logLik]
  let d : I → ℝ := fun i => match (rows i).one, (rows i).two with
    | .at a, .at b => min ((a - b) ^ 2) ((a + b) ^ 2) / 4
    | _, _ => 0
  let c : I → ℝ := fun i => match (rows i).one, (rows i).two with
    | .at a, .at b => (a ^ 2 + b ^ 2) / 4
    | _, _ => 0
  have d0 : ∀ i, 0 ≤ d i := fun i => by
    simp only [d]; split
    · exact div_nonneg (le_min (sq_nonneg _) (sq_nonneg _)) (by norm_num)
    · exact le_rfl
  have bound : ∀ i z, (rows i).n * Real.log (like (Real.tanh z) (rows i).one (rows i).two)
      ≤ (rows i).n * c i + (rows i).n * |z| - (rows i).n * d i * |z| ^ 2 := by
    intro i z
    obtain ⟨h1, h2, h3⟩ := h i
    have key : Real.log (like (Real.tanh z) (rows i).one (rows i).two)
        ≤ c i + |z| - d i * |z| ^ 2 := by
      rw [sq_abs]
      simp only [c, d]
      split
      · next a b e1 e2 =>
        rw [e1, e2]
        have := gauss_side z a b
        simp only [like]; linarith
      · next hn =>
        have nb : ¬BothSeen (rows i).one (rows i).two := by
          intro hb
          cases e1 : (rows i).one <;> cases e2 : (rows i).two <;> rw [e1, e2] at hb <;>
            first | exact hb.elim | exact hn _ _ e1 e2
        have l1 := gauss_le_one (tanh_mem z) h1 h2 nb
        have l3 := Real.log_le_sub_one_of_pos (like_pos (tanh_mem z) h1 h2)
        linarith [abs_nonneg z]
    have := mul_le_mul_of_nonneg_left key h3.le
    linarith
  refine best_of_falls w {i | ApartSeen (rows i).one (rows i).two} full cont
    (c := fun i => (rows i).n * c i)
    (k := fun i => (rows i).n) (fun i => (h i).2.2.le) (U := fun t => t)
    (D := fun i t => (rows i).n * d i * t ^ 2) (fun _ _ _ _ h => h) (fun i _ x hx y _ hxy => ?_)
    (fun i t => ?_) (fun i _ t => bound i t) fun i hi a e K ha he hK => ?_
  · have hx' : (0 : ℝ) ≤ x := hx
    exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hx' hxy 2) (mul_nonneg (h i).2.2.le (d0 i))
  · have := mul_nonneg (mul_nonneg (h i).2.2.le (d0 i)) (sq_nonneg |t|)
    linarith [bound i t]
  · have dp : 0 < d i := by
      simp only [mem_ofPred_eq] at hi
      simp only [d]
      split
      · next a b e1 e2 =>
        rw [e1, e2] at hi
        exact div_pos (lt_min (sq_pos_of_ne_zero (sub_ne_zero.mpr hi.1)) (sq_pos_of_ne_zero hi.2)) (by norm_num)
      · next hn =>
        exfalso
        cases e1 : (rows i).one <;> cases e2 : (rows i).two <;> rw [e1, e2] at hi <;>
          first | exact hi.elim | exact hn _ _ e1 e2
    have := line_against (a := a) (K := K) (mul_pos (mul_pos (h i).2.2 dp) (pow_pos he 2))
    simpa only [mul_assoc, mul_pow] using this

end Gauss

end Surpyval.CopulasCovariates

#print axioms Surpyval.CopulasCovariates.frank_covariates
#print axioms Surpyval.CopulasCovariates.gauss_covariates
