import SurpyvalProofs.MixtureHighestPeakNoPeak
import SurpyvalProofs.MixtureHighestPeakEqual

/-!
# The slopes of a mixture of two Weibulls

For Theorem 7 of `docs/proofs/mixture_highest_peak.rst`. A place is `x = (w, θ₁, θ₂)`, `θ = (b, c)`, `c = a b`. `slope1` and `slope2` are the first and the second slope along a line; those of part `k` alone are divided by its weight, so they have a meaning at `w_k = 0` too.
-/

open Set Filter Topology Real

namespace Surpyval.MixtureHighestPeakSlopes

open MixtureHighestPeakEqual MixtureHighestPeakNoPeak

abbrev Place := ℝ × (ℝ × ℝ) × (ℝ × ℝ)

/-- The places with every weight above 0, where a peak can be; and those with weights that can be 0. -/
def Inside : Set Place := {x | 0 < x.1 ∧ x.1 < 1 ∧ 0 < x.2.1.1 ∧ 0 < x.2.2.1}
def Room : Set Place := {x | 0 ≤ x.1 ∧ x.1 ≤ 1 ∧ 0 < x.2.1.1 ∧ 0 < x.2.2.1}

variable {ι : Type*} [Fintype ι] {fd : ι → Bool} {y c : ι → ℝ}

/-- The mixture's own value in a row, its first and its second slope along the line with the direction `d`. -/
noncomputable def val (fd : Bool) (y : ℝ) (x : Place) : ℝ := x.1 * exp (hh fd y x.2.1) + (1 - x.1) * exp (hh fd y x.2.2)
noncomputable def val1 (fd : Bool) (y : ℝ) (x d : Place) : ℝ :=
  d.1 * (exp (hh fd y x.2.1) - exp (hh fd y x.2.2)) + (x.1 * (exp (hh fd y x.2.1) * h1 fd y x.2.1 d.2.1) + (1 - x.1) * (exp (hh fd y x.2.2) * h1 fd y x.2.2 d.2.2))
noncomputable def val2 (fd : Bool) (y : ℝ) (x d : Place) : ℝ :=
  2 * d.1 * (exp (hh fd y x.2.1) * h1 fd y x.2.1 d.2.1 - exp (hh fd y x.2.2) * h1 fd y x.2.2 d.2.2) +
    (x.1 * (exp (hh fd y x.2.1) * (h2 fd y x.2.1 d.2.1 + h1 fd y x.2.1 d.2.1 ^ 2)) + (1 - x.1) * (exp (hh fd y x.2.2) * (h2 fd y x.2.2 d.2.2 + h1 fd y x.2.2 d.2.2 ^ 2)))

/-- The slopes of the log-likelihood `lik2` along a line. -/
noncomputable def slope1 (fd : ι → Bool) (y c : ι → ℝ) (x d : Place) : ℝ := ∑ i, c i * (val1 (fd i) (y i) x d / val (fd i) (y i) x)
noncomputable def slope2 (fd : ι → Bool) (y c : ι → ℝ) (x d : Place) : ℝ := ∑ i, c i * (val2 (fd i) (y i) x d / val (fd i) (y i) x - (val1 (fd i) (y i) x d / val (fd i) (y i) x) ^ 2)

/-- Those of a part `θ` with the weight `w`, divided by `w`: `R h'` and `R (h'' + h'²) - w R² h'²`, `R = e^h / f`. -/
noncomputable def part1 (fd : ι → Bool) (y c : ι → ℝ) (x : Place) (θ δ : ℝ × ℝ) : ℝ := ∑ i, c i * (exp (hh (fd i) (y i) θ) / val (fd i) (y i) x * h1 (fd i) (y i) θ δ)
noncomputable def part2 (fd : ι → Bool) (y c : ι → ℝ) (x : Place) (w : ℝ) (θ δ : ℝ × ℝ) : ℝ :=
  ∑ i, c i * (exp (hh (fd i) (y i) θ) / val (fd i) (y i) x * (h2 (fd i) (y i) θ δ + h1 (fd i) (y i) θ δ ^ 2) - w * (exp (hh (fd i) (y i) θ) / val (fd i) (y i) x) ^ 2 * h1 (fd i) (y i) θ δ ^ 2)

/-- The five first slopes of Theorem 7: of the parts along `b` and along `c`, divided by the weight, and of the weight. -/
noncomputable def firstS (fd : ι → Bool) (y c : ι → ℝ) (x : Place) : Fin 5 → ℝ :=
  ![part1 fd y c x x.2.1 (1, 0), part1 fd y c x x.2.1 (0, 1), part1 fd y c x x.2.2 (1, 0), part1 fd y c x x.2.2 (0, 1), slope1 fd y c x (1, 0, 0)]

/-- The second slopes: along any line (`0`), and of one part along any line, divided by its weight (`1`, `2`). -/
noncomputable def secondS (fd : ι → Bool) (y c : ι → ℝ) (x : Place) (d : Fin 3 × Place) : ℝ :=
  ![slope2 fd y c x d.2, part2 fd y c x x.1 x.2.1 d.2.2.1, part2 fd y c x (1 - x.1) x.2.2 d.2.2.2] d.1

lemma val_pos (fd : Bool) (y : ℝ) {x : Place} (h0 : 0 ≤ x.1) (h1 : x.1 ≤ 1) : 0 < val fd y x := by
  have e1 := exp_pos (hh fd y x.2.1)
  have e2 := exp_pos (hh fd y x.2.2)
  unfold val
  rcases h0.eq_or_lt with h | h
  · rw [← h]; simpa using e2
  · exact add_pos_of_pos_of_nonneg (mul_pos h e1) (mul_nonneg (by linarith) e2.le)

lemma lik2_is (x : Place) : lik2 fd y c x = ∑ i, c i * log (val (fd i) (y i) x) := rfl

/-! ## The slopes are those -/

lemma val_slopes (fd : Bool) (y : ℝ) (x d : Place) {s : ℝ} (b1 : 0 < (x + s • d).2.1.1) (b2 : 0 < (x + s • d).2.2.1) :
    HasDerivAt (fun s : ℝ => val fd y (x + s • d)) (val1 fd y (x + s • d) d) s ∧ HasDerivAt (fun s : ℝ => val1 fd y (x + s • d) d) (val2 fd y (x + s • d) d) s := by
  obtain ⟨p1, p2⟩ := line_slopes fd y x.2.1 d.2.1 (s := s) b1
  obtain ⟨q1, q2⟩ := line_slopes fd y x.2.2 d.2.2 (s := s) b2
  have dw : HasDerivAt (fun s : ℝ => x.1 + s * d.1) d.1 s := by simpa using ((hasDerivAt_id' s).mul_const d.1).const_add x.1
  have e1 (s : ℝ) : (x + s • d).2.1 = x.2.1 + s • d.2.1 := rfl
  have e2 (s : ℝ) : (x + s • d).2.2 = x.2.2 + s • d.2.2 := rfl
  have e0 (s : ℝ) : (x + s • d).1 = x.1 + s * d.1 := rfl
  simp only [val, val1, val2, e0, e1, e2]
  refine ⟨((dw.mul p1.exp).add ((dw.const_sub 1).mul q1.exp)).congr_deriv (by ring), ?_⟩
  exact (((p1.exp.sub q1.exp).const_mul d.1).add ((dw.mul (p1.exp.mul p2)).add ((dw.const_sub 1).mul (q1.exp.mul q2)))).congr_deriv (by simp only [Pi.mul_apply]; ring)

lemma lik_slopes (x d : Place) {s : ℝ} (hx : x + s • d ∈ Inside) :
    HasDerivAt (fun s : ℝ => lik2 fd y c (x + s • d)) (slope1 fd y c (x + s • d) d) s ∧ HasDerivAt (fun s : ℝ => slope1 fd y c (x + s • d) d) (slope2 fd y c (x + s • d) d) s := by
  obtain ⟨w0, w1, b1, b2⟩ := hx
  have p (i : ι) := val_pos (fd i) (y i) w0.le w1.le
  constructor
  · simp only [lik2_is]
    exact HasDerivAt.fun_sum fun i _ => ((val_slopes (fd i) (y i) x d b1 b2).1.log (p i).ne').const_mul (c i)
  · refine HasDerivAt.fun_sum fun i _ => HasDerivAt.const_mul (c i) ?_
    obtain ⟨a, b⟩ := val_slopes (fd i) (y i) x d b1 b2
    exact (b.div a (p i).ne').congr_deriv (by have := (p i).ne'; field_simp)

/-- At a peak every first slope is 0 and no second slope is above 0. -/
lemma peak_all {x : Place} (h : Peak (lik2 fd y c) Inside x) (d : Place) : slope1 fd y c x d = 0 ∧ slope2 fd y c x d ≤ 0 := by
  have l : Continuous fun s : ℝ => x + s • d := by fun_prop
  have o : IsOpen Inside := by
    have a1 : IsOpen {x : Place | 0 < x.1} := isOpen_lt continuous_const continuous_fst
    have a2 : IsOpen {x : Place | x.1 < 1} := isOpen_lt continuous_fst continuous_const
    have a3 : IsOpen {x : Place | 0 < x.2.1.1} := isOpen_lt continuous_const (by fun_prop)
    have a4 : IsOpen {x : Place | 0 < x.2.2.1} := isOpen_lt continuous_const (by fun_prop)
    exact a1.inter (a2.inter (a3.inter a4))
  have near : ∀ᶠ s : ℝ in 𝓝 0, x + s • d ∈ Inside := (l.tendsto 0).eventually (by simpa using o.mem_nhds h.1)
  have := peak_curve h.2 (γ := fun s : ℝ => x + s • d) (by simp) l.continuousAt (near.mono fun s hs => (lik_slopes x d hs).1) (lik_slopes x d (s := 0) near.self_of_nhds).2
  simpa using this

lemma no_way (fd : Bool) (y : ℝ) (θ : ℝ × ℝ) : h1 fd y θ 0 = 0 ∧ h2 fd y θ 0 = 0 := by cases fd <;> simp [h1, h2]

/-- Where one part moves, the slopes are its weight times the divided ones. -/
lemma part_slopes (x : Place) (δ : ℝ × ℝ) : slope1 fd y c x (0, δ, 0) = x.1 * part1 fd y c x x.2.1 δ ∧ slope1 fd y c x (0, 0, δ) = (1 - x.1) * part1 fd y c x x.2.2 δ ∧
    slope2 fd y c x (0, δ, 0) = x.1 * part2 fd y c x x.1 x.2.1 δ ∧ slope2 fd y c x (0, 0, δ) = (1 - x.1) * part2 fd y c x (1 - x.1) x.2.2 δ := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;> simp only [slope1, slope2, part1, part2, val1, val2, (no_way _ _ _).1, (no_way _ _ _).2, Finset.mul_sum] <;> refine Finset.sum_congr rfl fun i _ => ?_ <;> ring

/-- So at a peak all of Theorem 7's first slopes are 0 and none of its second slopes is above 0. -/
theorem peak_first_second {x : Place} (h : Peak (lik2 fd y c) Inside x) : (∀ j, firstS fd y c x j = 0) ∧ ∀ d, secondS fd y c x d ≤ 0 := by
  obtain ⟨w0, w1, -, -⟩ := h.1
  have w1' : 0 < 1 - x.1 := by linarith
  have A (δ : ℝ × ℝ) : part1 fd y c x x.2.1 δ = 0 := by
    have := (peak_all h (0, δ, 0)).1
    rw [(part_slopes x δ).1] at this; exact (mul_eq_zero.mp this).resolve_left w0.ne'
  have B (δ : ℝ × ℝ) : part1 fd y c x x.2.2 δ = 0 := by
    have := (peak_all h (0, 0, δ)).1
    rw [(part_slopes x δ).2.1] at this; exact (mul_eq_zero.mp this).resolve_left w1'.ne'
  constructor
  · intro j
    fin_cases j
    · exact A _
    · exact A _
    · exact B _
    · exact B _
    · exact (peak_all h _).1
  · rintro ⟨j, d⟩
    fin_cases j
    · exact (peak_all h d).2
    · have := (peak_all h (0, d.2.1, 0)).2
      rw [(part_slopes x _).2.2.1] at this
      exact nonpos_of_mul_nonpos_right this w0
    · have := (peak_all h (0, 0, d.2.2)).2
      rw [(part_slopes x _).2.2.2] at this
      exact nonpos_of_mul_nonpos_right this w1'

/-- The slopes along `a` and along `b` are those of Theorem 7 in other coordinates: along `a` the direction is `(0, b)`, along `b` it is `(1, a)`. They are both 0 exactly where the two along `b` and `c` are. -/
theorem slopes_ab (x : Place) {θ : ℝ × ℝ} (hb : 0 < θ.1) (a : ℝ) : (part1 fd y c x θ (0, θ.1) = 0 ∧ part1 fd y c x θ (1, a) = 0) ↔ (part1 fd y c x θ (1, 0) = 0 ∧ part1 fd y c x θ (0, 1) = 0) := by
  have lin (p q : ℝ) : part1 fd y c x θ (p, q) = p * part1 fd y c x θ (1, 0) + q * part1 fd y c x θ (0, 1) := by
    simp only [part1, Finset.mul_sum]
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    cases fd i <;> simp only [h1, ite_true, ite_false, Bool.false_eq_true] <;> ring
  rw [lin 0 θ.1, lin 1 a]
  constructor
  · rintro ⟨h1, h2⟩
    have : part1 fd y c x θ (0, 1) = 0 := (mul_eq_zero.mp (by linarith : θ.1 * part1 fd y c x θ (0, 1) = 0)).resolve_left hb.ne'
    rw [this] at h2; exact ⟨by linarith, this⟩
  · rintro ⟨h1, h2⟩; rw [h1, h2]; simp

/-! ## They are continuous, the edges `w = 0` and `w = 1` included -/

lemma h_cont (fd : Bool) (y : ℝ) {θ d : ℝ × ℝ} (hb : θ.1 ≠ 0) : ContinuousAt (hh fd y) θ ∧ ContinuousAt (fun p : (ℝ × ℝ) × (ℝ × ℝ) => h1 fd y p.1 p.2) (θ, d) ∧ ContinuousAt (fun p : (ℝ × ℝ) × (ℝ × ℝ) => h2 fd y p.1 p.2) (θ, d) := by
  have f : ContinuousAt (fun p : (ℝ × ℝ) × (ℝ × ℝ) => p.1.1) (θ, d) := by fun_prop
  have g : ContinuousAt (fun p : (ℝ × ℝ) × (ℝ × ℝ) => p.2.1) (θ, d) := by fun_prop
  refine ⟨?_, ?_, ?_⟩
  · cases fd with
    | true =>
      have e : hh true y = fun θ => log θ.1 + (θ.1 * y - θ.2) - exp (θ.1 * y - θ.2) := by funext θ; simp only [hh, ite_true]
      rw [e]; exact ((continuousAt_fst.log hb).add (by fun_prop)).sub (by fun_prop)
    | false =>
      have e : hh false y = fun θ => -exp (θ.1 * y - θ.2) := by funext θ; simp only [hh, Bool.false_eq_true, ite_false]
      rw [e]; fun_prop
  · cases fd with
    | true => simp only [h1, ite_true]; exact (g.div f hb).add (by fun_prop)
    | false => simp only [h1, Bool.false_eq_true, ite_false]; fun_prop
  · cases fd with
    | true => simp only [h2, ite_true]; exact ((g.pow 2).div (f.pow 2) (pow_ne_zero 2 hb)).neg.sub (by fun_prop)
    | false => simp only [h2, Bool.false_eq_true, ite_false]; fun_prop

section
variable {x : Place}

lemma val_cont (fd : Bool) (y : ℝ) (hx : x ∈ Room) : ContinuousAt (val fd y) x := by
  obtain ⟨-, -, b1, b2⟩ := hx
  have a1 : ContinuousAt (fun x : Place => hh fd y x.2.1) x := ContinuousAt.comp (g := hh fd y) (f := fun x : Place => x.2.1) (h_cont fd y (d := 0) b1.ne').1 (by fun_prop)
  have a2 : ContinuousAt (fun x : Place => hh fd y x.2.2) x := ContinuousAt.comp (g := hh fd y) (f := fun x : Place => x.2.2) (h_cont fd y (d := 0) b2.ne').1 (by fun_prop)
  exact (continuousAt_fst.mul a1.rexp).add ((continuousAt_const.sub continuousAt_fst).mul a2.rexp)

lemma lik_cont (hx : x ∈ Room) : ContinuousAt (lik2 fd y c) x := by
  have : lik2 fd y c = fun x => ∑ i, c i * log (val (fd i) (y i) x) := rfl
  rw [this]
  exact tendsto_finsetSum _ fun i _ => (continuousAt_const.mul ((val_cont (fd i) (y i) hx).log (val_pos _ _ hx.1 hx.2.1).ne')).tendsto

lemma along_cont {α : Type*} [TopologicalSpace α] {a : α} {u v : α → ℝ × ℝ} (fd : Bool) (y : ℝ) (hu : ContinuousAt u a) (hv : ContinuousAt v a) (hb : (u a).1 ≠ 0) :
    ContinuousAt (fun p => exp (hh fd y (u p))) a ∧ ContinuousAt (fun p => h1 fd y (u p) (v p)) a ∧ ContinuousAt (fun p => h2 fd y (u p) (v p)) a := by
  obtain ⟨c0, c1, c2⟩ := h_cont fd y (θ := u a) (d := v a) hb
  have uv : ContinuousAt (fun p => (u p, v p)) a := hu.prodMk hv
  exact ⟨(ContinuousAt.comp (g := hh fd y) (f := u) (x := a) c0 hu).rexp, ContinuousAt.comp (g := fun q : (ℝ × ℝ) × (ℝ × ℝ) => h1 fd y q.1 q.2) (f := fun p => (u p, v p)) (x := a) c1 uv,
    ContinuousAt.comp (g := fun q : (ℝ × ℝ) × (ℝ × ℝ) => h2 fd y q.1 q.2) (f := fun p => (u p, v p)) (x := a) c2 uv⟩

omit [Fintype ι] in
lemma pieces_cont (hx : x ∈ Room) (d : Place) (i : ι) :
    (ContinuousAt (fun p : Place × Place => exp (hh (fd i) (y i) p.1.2.1)) (x, d) ∧ ContinuousAt (fun p : Place × Place => exp (hh (fd i) (y i) p.1.2.2)) (x, d)) ∧
    (ContinuousAt (fun p : Place × Place => h1 (fd i) (y i) p.1.2.1 p.2.2.1) (x, d) ∧ ContinuousAt (fun p : Place × Place => h1 (fd i) (y i) p.1.2.2 p.2.2.2) (x, d)) ∧
    (ContinuousAt (fun p : Place × Place => h2 (fd i) (y i) p.1.2.1 p.2.2.1) (x, d) ∧ ContinuousAt (fun p : Place × Place => h2 (fd i) (y i) p.1.2.2 p.2.2.2) (x, d)) ∧
      ContinuousAt (fun p : Place × Place => val (fd i) (y i) p.1) (x, d) := by
  have A := along_cont (a := (x, d)) (u := fun p : Place × Place => p.1.2.1) (v := fun p : Place × Place => p.2.2.1) (fd i) (y i) (by fun_prop) (by fun_prop) hx.2.2.1.ne'
  have B := along_cont (a := (x, d)) (u := fun p : Place × Place => p.1.2.2) (v := fun p : Place × Place => p.2.2.2) (fd i) (y i) (by fun_prop) (by fun_prop) hx.2.2.2.ne'
  have f : ContinuousAt (fun p : Place × Place => p.1) (x, d) := by fun_prop
  exact ⟨⟨A.1, B.1⟩, ⟨A.2.1, B.2.1⟩, ⟨A.2.2, B.2.2⟩, ContinuousAt.comp (g := val (fd i) (y i)) (f := fun p : Place × Place => p.1) (x := (x, d)) (val_cont _ _ hx) f⟩

lemma terms_cont {α : Type*} [TopologicalSpace α] {a : α} {E A B V U : ι → α → ℝ} {W : α → ℝ} (hE : ∀ i, ContinuousAt (E i) a) (hA : ∀ i, ContinuousAt (A i) a) (hB : ∀ i, ContinuousAt (B i) a) (hV : ∀ i, ContinuousAt (V i) a)
    (hU : ∀ i, ContinuousAt (U i) a) (hW : ContinuousAt W a) (v0 : ∀ i, V i a ≠ 0) :
    ContinuousAt (fun p => ∑ i, c i * (E i p / V i p * (B i p + A i p ^ 2) - W p * (E i p / V i p) ^ 2 * A i p ^ 2)) a ∧ ContinuousAt (fun p => ∑ i, c i * (E i p / V i p - (U i p / V i p) ^ 2)) a :=
  ⟨tendsto_finsetSum _ fun i _ => (continuousAt_const.mul ((((hE i).div (hV i) (v0 i)).mul ((hB i).add ((hA i).pow 2))).sub ((hW.mul (((hE i).div (hV i) (v0 i)).pow 2)).mul ((hA i).pow 2)))).tendsto,
    tendsto_finsetSum _ fun i _ => (continuousAt_const.mul (((hE i).div (hV i) (v0 i)).sub (((hU i).div (hV i) (v0 i)).pow 2))).tendsto⟩

lemma three_cont (hx : x ∈ Room) (d : Place) : ContinuousAt (fun p : Place × Place => slope2 fd y c p.1 p.2) (x, d) ∧ ContinuousAt (fun p : Place × Place => part2 fd y c p.1 p.1.1 p.1.2.1 p.2.2.1) (x, d) ∧
    ContinuousAt (fun p : Place × Place => part2 fd y c p.1 (1 - p.1.1) p.1.2.2 p.2.2.2) (x, d) := by
  have P (i : ι) := pieces_cont (fd := fd) (y := y) hx d i
  have v0 (i : ι) : val (fd i) (y i) x ≠ 0 := (val_pos _ _ hx.1 hx.2.1).ne'
  have w : ContinuousAt (fun p : Place × Place => p.1.1) (x, d) := by fun_prop
  have w' : ContinuousAt (fun p : Place × Place => 1 - p.1.1) (x, d) := by fun_prop
  have u : ContinuousAt (fun p : Place × Place => p.2.1) (x, d) := by fun_prop
  have u2 : ContinuousAt (fun p : Place × Place => 2 * p.2.1) (x, d) := by fun_prop
  have v1 (i : ι) : ContinuousAt (fun p : Place × Place => val1 (fd i) (y i) p.1 p.2) (x, d) := by
    obtain ⟨⟨E1, E2⟩, ⟨A1, A2⟩, -, -⟩ := P i
    exact (u.mul (E1.sub E2)).add ((w.mul (E1.mul A1)).add (w'.mul (E2.mul A2)))
  have v2 (i : ι) : ContinuousAt (fun p : Place × Place => val2 (fd i) (y i) p.1 p.2) (x, d) := by
    obtain ⟨⟨E1, E2⟩, ⟨A1, A2⟩, ⟨B1, B2⟩, -⟩ := P i
    exact (u2.mul ((E1.mul A1).sub (E2.mul A2))).add ((w.mul (E1.mul (B1.add (A1.pow 2)))).add (w'.mul (E2.mul (B2.add (A2.pow 2)))))
  exact ⟨(terms_cont (W := fun _ => 0) v2 v1 v1 (fun i => (P i).2.2.2) v1 continuousAt_const v0).2,
    (terms_cont (fun i => (P i).1.1) (fun i => (P i).2.1.1) (fun i => (P i).2.2.1.1) (fun i => (P i).2.2.2) v1 w v0).1,
    (terms_cont (fun i => (P i).1.2) (fun i => (P i).2.1.2) (fun i => (P i).2.2.1.2) (fun i => (P i).2.2.2) v1 w' v0).1⟩

/-- "As a weight goes to 0 while the other part stays inside, the likelihood goes to that of one Weibull": so in the end it is at most as near as one likes above the best one's. -/
theorem weight_to_zero {θ₁ θ₂ : ℝ × ℝ} (h1 : 0 < θ₁.1) (h2 : 0 < θ₂.1) : Tendsto (fun w : ℝ => lik2 fd y c (w, θ₁, θ₂)) (𝓝 0) (𝓝 (lik1 fd y c θ₂)) := by
  have e : lik2 fd y c (0, θ₁, θ₂) = lik1 fd y c θ₂ := by simp [lik2, lik1]
  have r : ((0, θ₁, θ₂) : Place) ∈ Room := ⟨le_rfl, zero_le_one, h1, h2⟩
  have f : ContinuousAt (fun w : ℝ => ((w, θ₁, θ₂) : Place)) 0 := by fun_prop
  rw [← e]
  exact (ContinuousAt.comp (g := lik2 fd y c) (f := fun w : ℝ => ((w, θ₁, θ₂) : Place)) (x := (0 : ℝ)) (lik_cont r) f).tendsto

lemma second_cont (hx : x ∈ Room) (e : Fin 3 × Place) : ContinuousAt (fun p : Place × (Fin 3 × Place) => secondS fd y c p.1 p.2) (x, e) := by
  obtain ⟨j, d⟩ := e
  obtain ⟨a0, a1, a2⟩ := three_cont (fd := fd) (y := y) (c := c) hx d
  have key : ContinuousAt (fun p : Place × Place => secondS fd y c p.1 (j, p.2)) (x, d) := by
    fin_cases j
    · exact a0
    · exact a1
    · exact a2
  have pr : ContinuousAt (fun p : Place × (Fin 3 × Place) => (p.1, p.2.2)) (x, (j, d)) := by fun_prop
  have comp : ContinuousAt (fun p : Place × (Fin 3 × Place) => secondS fd y c p.1 (j, p.2.2)) (x, (j, d)) :=
    ContinuousAt.comp (g := fun q : Place × Place => secondS fd y c q.1 (j, q.2)) (f := fun p : Place × (Fin 3 × Place) => (p.1, p.2.2)) key pr
  refine comp.congr ?_
  have : ∀ᶠ p : Place × (Fin 3 × Place) in 𝓝 (x, (j, d)), p.2.1 = j :=
    ((continuous_snd.fst : Continuous fun p : Place × (Fin 3 × Place) => p.2.1).tendsto (x, (j, d))).eventually ((isOpen_discrete {j}).mem_nhds rfl)
  filter_upwards [this] with p hp
  rw [← hp]

lemma first_cont (hx : x ∈ Room) (j : Fin 5) : ContinuousAt (fun x => firstS fd y c x j) x := by
  have b1 := hx.2.2.1.ne'
  have b2 := hx.2.2.2.ne'
  have v0 (i : ι) : val (fd i) (y i) x ≠ 0 := (val_pos _ _ hx.1 hx.2.1).ne'
  have vc (i : ι) := val_cont (fd i) (y i) hx
  have E1 (i : ι) : ContinuousAt (fun p : Place => exp (hh (fd i) (y i) p.2.1)) x := (ContinuousAt.comp (g := hh (fd i) (y i)) (f := fun p : Place => p.2.1) (h_cont (fd i) (y i) (d := 0) b1).1 (by fun_prop)).rexp
  have E2 (i : ι) : ContinuousAt (fun p : Place => exp (hh (fd i) (y i) p.2.2)) x := (ContinuousAt.comp (g := hh (fd i) (y i)) (f := fun p : Place => p.2.2) (h_cont (fd i) (y i) (d := 0) b2).1 (by fun_prop)).rexp
  have A1 (i : ι) (δ : ℝ × ℝ) : ContinuousAt (fun p : Place => h1 (fd i) (y i) p.2.1 δ) x :=
    ContinuousAt.comp (g := fun q : (ℝ × ℝ) × (ℝ × ℝ) => h1 (fd i) (y i) q.1 q.2) (f := fun p : Place => (p.2.1, δ)) (h_cont (fd i) (y i) b1).2.1 (by fun_prop)
  have A2 (i : ι) (δ : ℝ × ℝ) : ContinuousAt (fun p : Place => h1 (fd i) (y i) p.2.2 δ) x :=
    ContinuousAt.comp (g := fun q : (ℝ × ℝ) × (ℝ × ℝ) => h1 (fd i) (y i) q.1 q.2) (f := fun p : Place => (p.2.2, δ)) (h_cont (fd i) (y i) b2).2.1 (by fun_prop)
  have P1 (δ : ℝ × ℝ) : ContinuousAt (fun p : Place => part1 fd y c p p.2.1 δ) x := tendsto_finsetSum _ fun i _ => (continuousAt_const.mul (((E1 i).div (vc i) (v0 i)).mul (A1 i δ))).tendsto
  have P2 (δ : ℝ × ℝ) : ContinuousAt (fun p : Place => part1 fd y c p p.2.2 δ) x := tendsto_finsetSum _ fun i _ => (continuousAt_const.mul (((E2 i).div (vc i) (v0 i)).mul (A2 i δ))).tendsto
  fin_cases j
  · exact P1 _
  · exact P1 _
  · exact P2 _
  · exact P2 _
  · refine tendsto_finsetSum _ fun i _ => (continuousAt_const.mul (ContinuousAt.div ?_ (vc i) (v0 i))).tendsto
    exact (continuousAt_const.mul ((E1 i).sub (E2 i))).add ((continuousAt_fst.mul ((E1 i).mul (A1 i 0))).add ((continuousAt_const.sub continuousAt_fst).mul ((E2 i).mul (A2 i 0))))

end

/-- A second slope grows with the square of the direction's length. -/
lemma second_scale (x : Place) (j : Fin 3) (d : Place) (t : ℝ) : secondS fd y c x (j, t • d) = t ^ 2 * secondS fd y c x (j, d) := by
  have a (i : ι) (θ δ : ℝ × ℝ) : h1 (fd i) (y i) θ (t • δ) = t * h1 (fd i) (y i) θ δ := by
    cases fd i <;> simp only [h1, ite_true, ite_false, Bool.false_eq_true, Prod.smul_fst, Prod.smul_snd, smul_eq_mul] <;> ring
  have b (i : ι) (θ δ : ℝ × ℝ) : h2 (fd i) (y i) θ (t • δ) = t ^ 2 * h2 (fd i) (y i) θ δ := by
    cases fd i <;> simp only [h2, ite_true, ite_false, Bool.false_eq_true, Prod.smul_fst, Prod.smul_snd, smul_eq_mul] <;> ring
  fin_cases j
  · change slope2 fd y c x (t • d) = t ^ 2 * slope2 fd y c x d
    simp only [slope2, val1, val2, Prod.smul_fst, Prod.smul_snd, a, b, smul_eq_mul, Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by ring
  · change part2 fd y c x x.1 x.2.1 (t • d.2.1) = t ^ 2 * part2 fd y c x x.1 x.2.1 d.2.1
    simp only [part2, a, b, Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by ring
  · change part2 fd y c x (1 - x.1) x.2.2 (t • d.2.2) = t ^ 2 * part2 fd y c x (1 - x.1) x.2.2 d.2.2
    simp only [part2, a, b, Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by ring

end Surpyval.MixtureHighestPeakSlopes

#print axioms Surpyval.MixtureHighestPeakSlopes.peak_first_second
#print axioms Surpyval.MixtureHighestPeakSlopes.slopes_ab
#print axioms Surpyval.MixtureHighestPeakSlopes.second_cont
#print axioms Surpyval.MixtureHighestPeakSlopes.first_cont
#print axioms Surpyval.MixtureHighestPeakSlopes.second_scale
#print axioms Surpyval.MixtureHighestPeakSlopes.weight_to_zero
