import SurpyvalProofs.OffsetWindowLate

/-!
# The best Weibull with an offset in windows: every ceiling of Theorem 11d settles a cell

For Theorem 11h (a) of `docs/proofs/offsets_mixtures.rst`. `settled_cell_ceiling`, `settled_rate_ceiling` and `settled_late_ceiling` write Theorem 11d (a) out for the three functions that are made of a cell;
here are (b) and (c) for the same three.

* **`settled_cell_falling`** and **`settled_cell_steps`**: with the function of Theorem 11e (b).
* **`settled_rate_falling`** and **`settled_rate_steps`**: with that function and the hazard's own multiplier, `e^a = x e^(P(ω)) / b`.
* **`settled_late_falling`** and **`settled_late_steps`**: with the function of Theorem 11g (c), for a cell that the corner `s = b = 0` is on.

In the first four each row `i` has a set `V i` of held ages of its own. In each the conditions on the function are those of `cell_ceiling_falling` and `cell_ceiling_steps`; that it is concave in the scale and
that its parts are smooth is proved. `c.m` and `c.u` are the `m` and `u` of the page; `n` and `k` are the numbers of multiples of the scale above and below 1.
-/

open Real Set Filter Topology

namespace Surpyval.OffsetWindow

variable {ι : Type*} [Fintype ι] {rows : ι → WindowRow}

omit [Fintype ι] in
/-- A law of the cell is before every `x` and `q`. -/
lemma known_of_law {c : WindowCell} (hg : c.Good) {e0 : ℝ} (hm : e0 < c.m) (h0 : FirstKnown rows e0) (hlaw : ∃ ω ∈ c.Ω, ω.1 < lastPlace c.m c.u e0) :
    ∃ ω ∈ c.Ω, ∀ i, c.KnownAt (rows i) ω := by
  obtain ⟨ω, hω, hl⟩ := hlaw
  refine ⟨ω, hω, fun i t ht => ?_⟩
  have h := h0.1 i
  rw [ht] at h
  exact WindowCell.ahead_later hg hω (WithTop.coe_le_coe.mp h) (before_last hg.unit hm hl)

/-! ## The function of Theorem 11e (b) -/

/-- **A cell, with the ceiling of Theorem 11d (b)**: the slope in the scale of the function that Theorem 11e (b) makes of it is not above `0` on it. -/
theorem settled_cell_falling {c : WindowCell} {V : ι → Set ℝ} {lo hi ω0 : ℝ × ℝ} (hΩ : c.Ω = Icc lo hi) (h1 : lo.1 < hi.1) (h2 : lo.2 < hi.2) (hin : ω0 ∈ Icc lo hi) (hg : c.Good) (hr : ∀ i, (rows i).Legal)
    (hf : ∀ i, (c.holding (V i)).Fits (rows i)) (hC : ∀ i, (c.holding (V i)).Clear (rows i)) {e0 : ℝ} (hm : e0 < c.m) (h0 : FirstKnown rows e0) (hlaw : ∃ ω ∈ c.Ω, ω.1 < lastPlace c.m c.u e0) {P : ℝ × ℝ → ℝ} (hP : ContDiff ℝ 2 P) :
    ∃ φ' ζ', GradOn (Icc lo hi) (c.toSum V P rows).φ φ' ∧ (∀ j, GradOn (Icc lo hi) ((c.toSum V P rows).ζ j) (ζ' j)) ∧
      ∀ {𝒦 : Set (ℝ × ℝ × ℝ)}, (c.toSum V P rows).BendsWithin (Icc lo hi) ω0 𝒦 → (∀ ω ∈ Icc lo hi, (c.toSum V P rows).S ω ≤ 0) → ∀ {B E : ℝ},
        (∀ ω ∈ Icc lo hi, ∀ K ∈ 𝒦, (c.toSum V P rows).gradF φ' ζ' ω0 (ω - ω0) + quadForm K (ω - ω0) / 2 ≤ B) → (∀ ω ∈ Icc lo hi, -(c.toSum V P rows).S ω ≤ E) →
        ∀ p ∈ cell_of c, 0 < p.1 → p.1 < lastPlace c.m c.u e0 → p.1 ≤ p.2 → ∀ a, chartWindow rows c.m c.u p.1 a p.2 ≤ (c.toSum V P rows).F ω0 + B + E := by
  have known := known_of_law hg hm h0 hlaw
  obtain ⟨s1, s2⟩ := WindowCell.changed_smooth hg hr hf hC known hP
  have conc : ∀ ω ∈ c.Ω, ConcaveOn ℝ (Ioi 0) ((c.toSum V P rows).f ω) := fun ω hω => WindowCell.changed_concave hg hr hf hC known P hω
  rw [hΩ] at s1 s2 conc
  refine ⟨_, _, s1.gradOn h1 h2, fun j => (s2 j).gradOn h1 h2, fun {𝒦} hK hS0 {B E} hB hE => settled_cell hg hr hf hC hm h0 (P := P) ?_⟩
  rw [hΩ]
  exact cell_ceiling_falling conc (s1.gradOn h1 h2) (fun j => (s2 j).gradOn h1 h2) hin hK hS0 hB hE

/-- **A cell, with the ceiling of Theorem 11d (c)**: the slope in the scale is bounded at some multiples of it. -/
theorem settled_cell_steps {c : WindowCell} {V : ι → Set ℝ} {lo hi ω0 : ℝ × ℝ} (hΩ : c.Ω = Icc lo hi) (h1 : lo.1 < hi.1) (h2 : lo.2 < hi.2) (hin : ω0 ∈ Icc lo hi) (hg : c.Good) (hr : ∀ i, (rows i).Legal)
    (hf : ∀ i, (c.holding (V i)).Fits (rows i)) (hC : ∀ i, (c.holding (V i)).Clear (rows i)) {e0 : ℝ} (hm : e0 < c.m) (h0 : FirstKnown rows e0) (hlaw : ∃ ω ∈ c.Ω, ω.1 < lastPlace c.m c.u e0) {P : ℝ × ℝ → ℝ} (hP : ContDiff ℝ 2 P) :
    ∃ φ' ζ', GradOn (Icc lo hi) (c.toSum V P rows).φ φ' ∧ (∀ j, GradOn (Icc lo hi) ((c.toSum V P rows).ζ j) (ζ' j)) ∧
      ∀ {𝒦 : Set (ℝ × ℝ × ℝ)}, (c.toSum V P rows).BendsWithin (Icc lo hi) ω0 𝒦 → ∀ {n k : ℕ} {x y v w : ℕ → ℝ}, x 0 = 1 → (∀ i < n, x i < x (i + 1)) → y 0 = 1 → (∀ i < k, y (i + 1) < y i) → y k = 0 →
        (∀ i < n, 0 ≤ v i ∧ ∀ ω ∈ Icc lo hi, x i * deriv ((c.toSum V P rows).f ω) (x i) ≤ v i) → (∀ i < k, 0 ≤ w i ∧ ∀ ω ∈ Icc lo hi, -(y i * deriv ((c.toSum V P rows).f ω) (y i)) ≤ w i) →
        (∀ ω ∈ Icc lo hi, deriv ((c.toSum V P rows).f ω) (x n) ≤ 0) → ∀ {B : ℝ}, (∀ ω ∈ Icc lo hi, ∀ K ∈ 𝒦, (c.toSum V P rows).gradF φ' ζ' ω0 (ω - ω0) + quadForm K (ω - ω0) / 2 ≤ B) →
        ∀ p ∈ cell_of c, 0 < p.1 → p.1 < lastPlace c.m c.u e0 → p.1 ≤ p.2 → ∀ a, chartWindow rows c.m c.u p.1 a p.2 ≤ (c.toSum V P rows).F ω0 + B +
          max (∑ i ∈ Finset.range n, v i * ((x (i + 1) - x i) / x i)) (∑ i ∈ Finset.range k, w i * ((y i - y (i + 1)) / y i)) := by
  have known := known_of_law hg hm h0 hlaw
  obtain ⟨s1, s2⟩ := WindowCell.changed_smooth hg hr hf hC known hP
  have conc : ∀ ω ∈ c.Ω, ConcaveOn ℝ (Ioi 0) ((c.toSum V P rows).f ω) := fun ω hω => WindowCell.changed_concave hg hr hf hC known P hω
  rw [hΩ] at s1 s2 conc
  refine ⟨_, _, s1.gradOn h1 h2, fun j => (s2 j).gradOn h1 h2, fun {𝒦} hK {n k x y v w} hx0 hx hy0 hy hyk hv hw hend {B} hB => settled_cell hg hr hf hC hm h0 (P := P) ?_⟩
  rw [hΩ]
  exact cell_ceiling_steps conc (s1.gradOn h1 h2) (fun j => (s2 j).gradOn h1 h2) hin hK hx0 hx hy0 hy hyk hv hw hend hB

/-! ## With the hazard's own multiplier -/

/-- **A cell away from `b = 0`, with the hazard's own multiplier in the place of `e^a`, and the ceiling of Theorem 11d (b).** -/
theorem settled_rate_falling {c : WindowCell} {V : ι → Set ℝ} {lo hi ω0 : ℝ × ℝ} (hΩ : c.Ω = Icc lo hi) (h1 : lo.1 < hi.1) (h2 : lo.2 < hi.2) (hin : ω0 ∈ Icc lo hi) (hg : c.Good) (hr : ∀ i, (rows i).Legal)
    (hf : ∀ i, (c.holding (V i)).Fits (rows i)) (hC : ∀ i, (c.holding (V i)).Clear (rows i)) {e0 : ℝ} (hm : e0 < c.m) (h0 : FirstKnown rows e0) (hlaw : ∃ ω ∈ c.Ω, ω.1 < lastPlace c.m c.u e0) {P : ℝ × ℝ → ℝ} (hP : ContDiff ℝ 2 P)
    {f : CellSum (ι × ScaleKind)} (e : f = c.toSum V (fun ω => P ω - log (c.b ω)) rows) :
    ∃ φ' ζ', GradOn (Icc lo hi) f.φ φ' ∧ (∀ j, GradOn (Icc lo hi) (f.ζ j) (ζ' j)) ∧
      ∀ {𝒦 : Set (ℝ × ℝ × ℝ)}, f.BendsWithin (Icc lo hi) ω0 𝒦 → (∀ ω ∈ Icc lo hi, f.S ω ≤ 0) → ∀ {B E : ℝ},
        (∀ ω ∈ Icc lo hi, ∀ K ∈ 𝒦, f.gradF φ' ζ' ω0 (ω - ω0) + quadForm K (ω - ω0) / 2 ≤ B) → (∀ ω ∈ Icc lo hi, -f.S ω ≤ E) →
        ∀ p ∈ cell_of c, 0 < p.1 → p.1 < lastPlace c.m c.u e0 → p.1 ≤ p.2 → ∀ a, chartWindow rows c.m c.u p.1 a p.2 ≤ f.F ω0 + B + E := by
  have known := known_of_law hg hm h0 hlaw
  obtain ⟨s1, s2⟩ := rate_smooth hg hr hf hC known hP
  have conc : ∀ ω ∈ c.Ω, ConcaveOn ℝ (Ioi 0) ((c.toSum V (fun ω => P ω - log (c.b ω)) rows).f ω) := fun ω hω => WindowCell.changed_concave hg hr hf hC known _ hω
  subst e
  rw [hΩ] at s1 s2 conc
  refine ⟨_, _, s1.gradOn h1 h2, fun j => (s2 j).gradOn h1 h2, fun {𝒦} hK hS0 {B E} hB hE => settled_cell hg hr hf hC hm h0 (P := fun ω => P ω - log (c.b ω)) ?_⟩
  rw [hΩ]
  exact cell_ceiling_falling conc (s1.gradOn h1 h2) (fun j => (s2 j).gradOn h1 h2) hin hK hS0 hB hE

/-- **A cell away from `b = 0`, with the hazard's own multiplier in the place of `e^a`, and the ceiling of Theorem 11d (c).** -/
theorem settled_rate_steps {c : WindowCell} {V : ι → Set ℝ} {lo hi ω0 : ℝ × ℝ} (hΩ : c.Ω = Icc lo hi) (h1 : lo.1 < hi.1) (h2 : lo.2 < hi.2) (hin : ω0 ∈ Icc lo hi) (hg : c.Good) (hr : ∀ i, (rows i).Legal)
    (hf : ∀ i, (c.holding (V i)).Fits (rows i)) (hC : ∀ i, (c.holding (V i)).Clear (rows i)) {e0 : ℝ} (hm : e0 < c.m) (h0 : FirstKnown rows e0) (hlaw : ∃ ω ∈ c.Ω, ω.1 < lastPlace c.m c.u e0) {P : ℝ × ℝ → ℝ} (hP : ContDiff ℝ 2 P)
    {f : CellSum (ι × ScaleKind)} (e : f = c.toSum V (fun ω => P ω - log (c.b ω)) rows) :
    ∃ φ' ζ', GradOn (Icc lo hi) f.φ φ' ∧ (∀ j, GradOn (Icc lo hi) (f.ζ j) (ζ' j)) ∧
      ∀ {𝒦 : Set (ℝ × ℝ × ℝ)}, f.BendsWithin (Icc lo hi) ω0 𝒦 → ∀ {n k : ℕ} {x y v w : ℕ → ℝ}, x 0 = 1 → (∀ i < n, x i < x (i + 1)) → y 0 = 1 → (∀ i < k, y (i + 1) < y i) → y k = 0 →
        (∀ i < n, 0 ≤ v i ∧ ∀ ω ∈ Icc lo hi, x i * deriv (f.f ω) (x i) ≤ v i) → (∀ i < k, 0 ≤ w i ∧ ∀ ω ∈ Icc lo hi, -(y i * deriv (f.f ω) (y i)) ≤ w i) →
        (∀ ω ∈ Icc lo hi, deriv (f.f ω) (x n) ≤ 0) → ∀ {B : ℝ}, (∀ ω ∈ Icc lo hi, ∀ K ∈ 𝒦, f.gradF φ' ζ' ω0 (ω - ω0) + quadForm K (ω - ω0) / 2 ≤ B) →
        ∀ p ∈ cell_of c, 0 < p.1 → p.1 < lastPlace c.m c.u e0 → p.1 ≤ p.2 → ∀ a, chartWindow rows c.m c.u p.1 a p.2 ≤ f.F ω0 + B +
          max (∑ i ∈ Finset.range n, v i * ((x (i + 1) - x i) / x i)) (∑ i ∈ Finset.range k, w i * ((y i - y (i + 1)) / y i)) := by
  have known := known_of_law hg hm h0 hlaw
  obtain ⟨s1, s2⟩ := rate_smooth hg hr hf hC known hP
  have conc : ∀ ω ∈ c.Ω, ConcaveOn ℝ (Ioi 0) ((c.toSum V (fun ω => P ω - log (c.b ω)) rows).f ω) := fun ω hω => WindowCell.changed_concave hg hr hf hC known _ hω
  subst e
  rw [hΩ] at s1 s2 conc
  refine ⟨_, _, s1.gradOn h1 h2, fun j => (s2 j).gradOn h1 h2, fun {𝒦} hK {n k x y v w} hx0 hx hy0 hy hyk hv hw hend {B} hB => settled_cell hg hr hf hC hm h0 (P := fun ω => P ω - log (c.b ω)) ?_⟩
  rw [hΩ]
  exact cell_ceiling_steps conc (s1.gradOn h1 h2) (fun j => (s2 j).gradOn h1 h2) hin hK hx0 hx hy0 hy hyk hv hw hend hB

/-! ## The function of Theorem 11g (c) -/

/-- **A cell that `b = 0` is on, with the ceiling of Theorem 11d (b).** -/
theorem settled_late_falling {c : LateCell} {lo hi ω0 : ℝ × ℝ} (hΩ : c.Ω = Icc lo hi) (h1 : lo.1 < hi.1) (h2 : lo.2 < hi.2) (hin : ω0 ∈ Icc lo hi) (hg : c.Good) (hr : ∀ i, (rows i).Legal)
    (hl : ∀ i, (rows i).Late) (hf : ∀ i, c.Fits (rows i)) (hC : ∀ i, c.Clear (rows i)) {e0 : ℝ} (hm : e0 < c.m) (h0 : FirstKnown rows e0) {th E₀ : ℝ} (hS : c.Split rows th E₀) {P : ℝ × ℝ → ℝ} (hP : ContDiff ℝ 2 P) :
    ∃ φ' ζ', GradOn (Icc lo hi) (c.toLate P th E₀ rows).φ φ' ∧ (∀ j, GradOn (Icc lo hi) ((c.toLate P th E₀ rows).ζ j) (ζ' j)) ∧
      ∀ {𝒦 : Set (ℝ × ℝ × ℝ)}, (c.toLate P th E₀ rows).BendsWithin (Icc lo hi) ω0 𝒦 → (∀ ω ∈ Icc lo hi, (c.toLate P th E₀ rows).S ω ≤ 0) → ∀ {B E : ℝ},
        (∀ ω ∈ Icc lo hi, ∀ K ∈ 𝒦, (c.toLate P th E₀ rows).gradF φ' ζ' ω0 (ω - ω0) + quadForm K (ω - ω0) / 2 ≤ B) → (∀ ω ∈ Icc lo hi, -(c.toLate P th E₀ rows).S ω ≤ E) →
        ∀ p ∈ cell_of c.toWindowCell, 0 < p.1 → p.1 < lastPlace c.m c.u e0 → p.1 ≤ p.2 → ∀ a, chartWindow rows c.m c.u p.1 a p.2 ≤ (c.toLate P th E₀ rows).F ω0 + B + E := by
  obtain ⟨s1, s2⟩ := LateCell.late_smooth hg hr hf hC hP th E₀
  have conc : ∀ ω ∈ c.Ω, ConcaveOn ℝ (Ioi 0) ((c.toLate P th E₀ rows).f ω) := fun ω hω => LateCell.late_concave hg hr hf hC P th E₀ hω
  rw [hΩ] at s1 s2 conc
  refine ⟨_, _, s1.gradOn h1 h2, fun j => (s2 j).gradOn h1 h2, fun {𝒦} hK hS0 {B E} hB hE => settled_late hg hr hl hf hC hm h0 hS (P := P) ?_⟩
  rw [hΩ]
  exact cell_ceiling_falling conc (s1.gradOn h1 h2) (fun j => (s2 j).gradOn h1 h2) hin hK hS0 hB hE

/-- **A cell that `b = 0` is on, with the ceiling of Theorem 11d (c).** -/
theorem settled_late_steps {c : LateCell} {lo hi ω0 : ℝ × ℝ} (hΩ : c.Ω = Icc lo hi) (h1 : lo.1 < hi.1) (h2 : lo.2 < hi.2) (hin : ω0 ∈ Icc lo hi) (hg : c.Good) (hr : ∀ i, (rows i).Legal)
    (hl : ∀ i, (rows i).Late) (hf : ∀ i, c.Fits (rows i)) (hC : ∀ i, c.Clear (rows i)) {e0 : ℝ} (hm : e0 < c.m) (h0 : FirstKnown rows e0) {th E₀ : ℝ} (hS : c.Split rows th E₀) {P : ℝ × ℝ → ℝ} (hP : ContDiff ℝ 2 P) :
    ∃ φ' ζ', GradOn (Icc lo hi) (c.toLate P th E₀ rows).φ φ' ∧ (∀ j, GradOn (Icc lo hi) ((c.toLate P th E₀ rows).ζ j) (ζ' j)) ∧
      ∀ {𝒦 : Set (ℝ × ℝ × ℝ)}, (c.toLate P th E₀ rows).BendsWithin (Icc lo hi) ω0 𝒦 → ∀ {n k : ℕ} {x y v w : ℕ → ℝ}, x 0 = 1 → (∀ i < n, x i < x (i + 1)) → y 0 = 1 → (∀ i < k, y (i + 1) < y i) → y k = 0 →
        (∀ i < n, 0 ≤ v i ∧ ∀ ω ∈ Icc lo hi, x i * deriv ((c.toLate P th E₀ rows).f ω) (x i) ≤ v i) → (∀ i < k, 0 ≤ w i ∧ ∀ ω ∈ Icc lo hi, -(y i * deriv ((c.toLate P th E₀ rows).f ω) (y i)) ≤ w i) →
        (∀ ω ∈ Icc lo hi, deriv ((c.toLate P th E₀ rows).f ω) (x n) ≤ 0) → ∀ {B : ℝ}, (∀ ω ∈ Icc lo hi, ∀ K ∈ 𝒦, (c.toLate P th E₀ rows).gradF φ' ζ' ω0 (ω - ω0) + quadForm K (ω - ω0) / 2 ≤ B) →
        ∀ p ∈ cell_of c.toWindowCell, 0 < p.1 → p.1 < lastPlace c.m c.u e0 → p.1 ≤ p.2 → ∀ a, chartWindow rows c.m c.u p.1 a p.2 ≤ (c.toLate P th E₀ rows).F ω0 + B +
          max (∑ i ∈ Finset.range n, v i * ((x (i + 1) - x i) / x i)) (∑ i ∈ Finset.range k, w i * ((y i - y (i + 1)) / y i)) := by
  obtain ⟨s1, s2⟩ := LateCell.late_smooth hg hr hf hC hP th E₀
  have conc : ∀ ω ∈ c.Ω, ConcaveOn ℝ (Ioi 0) ((c.toLate P th E₀ rows).f ω) := fun ω hω => LateCell.late_concave hg hr hf hC P th E₀ hω
  rw [hΩ] at s1 s2 conc
  refine ⟨_, _, s1.gradOn h1 h2, fun j => (s2 j).gradOn h1 h2, fun {𝒦} hK {n k x y v w} hx0 hx hy0 hy hyk hv hw hend {B} hB => settled_late hg hr hl hf hC hm h0 hS (P := P) ?_⟩
  rw [hΩ]
  exact cell_ceiling_steps conc (s1.gradOn h1 h2) (fun j => (s2 j).gradOn h1 h2) hin hK hx0 hx hy0 hy hyk hv hw hend hB

end Surpyval.OffsetWindow
