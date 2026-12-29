import SurpyvalProofs.CopulasRows

/-!
# Limits of chains of derivatives

If functions whose derivatives alternate in sign tend to a function at every point, their
derivatives tend to its derivatives. With that, what the ranges of a row make of such a function
tends to what they make of its limit, where the shifts by `tau` tend to 0, 1 or infinity.
-/

open Set Filter Topology

namespace Surpyval.CopulasRows

variable {ι : Type*} {l : Filter ι}

/-- The derivatives converge with the functions. -/
lemma chain_limit {F : ι → ℕ → ℝ → ℝ} {Φ : ℕ → ℝ → ℝ} (hF : ∀ᶠ i in l, Chain (F i))
    (pos : ∀ᶠ i in l, ∀ k ≥ 1, ∀ t > 0, 0 < F i k t) (hΦ : Chain Φ)
    (h0 : ∀ t > 0, Tendsto (fun i => F i 0 t) l (𝓝 (Φ 0 t))) :
    ∀ k, ∀ t > 0, Tendsto (fun i => F i k t) l (𝓝 (Φ k t)) := by
  intro k
  induction k with
  | zero => exact h0
  | succ k ih =>
    intro t ht
    -- the slope of a chord on each side
    have right : ∀ h > 0, ∀ᶠ i in l, (F i k t - F i k (t + h)) / h ≤ F i (k + 1) t := by
      intro h hh
      filter_upwards [hF, pos] with i c p
      obtain ⟨x, hx, e⟩ := exists_hasDerivAt_eq_slope (F i k) (fun y => -(F i (k + 1) y))
        (show t < t + h by linarith)
        (fun y hy => (c k y (ht.trans_le hy.1)).continuousAt.continuousWithinAt)
        (fun y hy => c k y (ht.trans hy.1))
      rw [add_sub_cancel_left, eq_div_iff hh.ne'] at e
      rw [div_le_iff₀ hh]
      have mono : F i (k + 1) x ≤ F i (k + 1) t := by
        refine (antitoneOn_of_deriv_nonpos (convex_Ioi 0) (fun s hs =>
          (c (k + 1) s hs).continuousAt.continuousWithinAt) (fun s hs => ?_) fun s hs => ?_)
          ht (ht.trans hx.1) hx.1.le
        · rw [interior_Ioi] at hs; exact (c (k + 1) s hs).differentiableAt.differentiableWithinAt
        · rw [interior_Ioi] at hs; rw [(c (k + 1) s hs).deriv]
          exact neg_nonpos.mpr (p (k + 2) (by omega) s hs).le
      nlinarith
    have left : ∀ h > 0, h < t → ∀ᶠ i in l, F i (k + 1) t ≤ (F i k (t - h) - F i k t) / h := by
      intro h hh hht
      filter_upwards [hF, pos] with i c p
      obtain ⟨x, hx, e⟩ := exists_hasDerivAt_eq_slope (F i k) (fun y => -(F i (k + 1) y))
        (show t - h < t by linarith)
        (fun y hy => (c k y (by linarith [hy.1])).continuousAt.continuousWithinAt)
        (fun y hy => c k y (by linarith [hy.1]))
      rw [sub_sub_cancel, eq_div_iff hh.ne'] at e
      rw [le_div_iff₀ hh]
      have hx0 : 0 < x := by linarith [hx.1]
      have mono : F i (k + 1) t ≤ F i (k + 1) x := by
        refine (antitoneOn_of_deriv_nonpos (convex_Ioi 0) (fun s hs =>
          (c (k + 1) s hs).continuousAt.continuousWithinAt) (fun s hs => ?_) fun s hs => ?_)
          hx0 ht hx.2.le
        · rw [interior_Ioi] at hs; exact (c (k + 1) s hs).differentiableAt.differentiableWithinAt
        · rw [interior_Ioi] at hs; rw [(c (k + 1) s hs).deriv]
          exact neg_nonpos.mpr (p (k + 2) (by omega) s hs).le
      nlinarith
    -- the chords of the limit
    have slope := hasDerivAt_iff_tendsto_slope_zero.mp (hΦ k t ht)
    refine Metric.tendsto_nhds.mpr fun ε hε => ?_
    have near := (Metric.tendsto_nhds.mp slope) (ε / 2) (by positivity)
    rw [eventually_nhdsWithin_iff, Metric.eventually_nhds_iff] at near
    obtain ⟨δ, hδ, near⟩ := near
    set h := min (δ / 2) (t / 2) with hh
    have h0' : 0 < h := lt_min (by positivity) (by positivity)
    have h1 : h < δ := (min_le_left _ _).trans_lt (by linarith)
    have h2 : h < t := (min_le_right _ _).trans_lt (by linarith)
    have nr := near (y := h) (by simpa [abs_of_pos h0'] using h1) h0'.ne'
    have nl := near (y := -h) (by simpa [abs_of_pos h0'] using h1) (neg_ne_zero.mpr h0'.ne')
    rw [Real.dist_eq, abs_lt] at nr nl
    simp only [smul_eq_mul] at nr nl
    have tr := ((ih t ht).sub (ih (t + h) (by linarith))).div_const h
    have tl := ((ih (t - h) (by linarith)).sub (ih t ht)).div_const h
    have er : h⁻¹ * (Φ k (t + h) - Φ k t) = -((Φ k t - Φ k (t + h)) / h) := by
      field_simp; ring
    have el : (-h)⁻¹ * (Φ k (t + -h) - Φ k t) = -((Φ k (t - h) - Φ k t) / h) := by
      rw [← sub_eq_add_neg]; field_simp
    rw [er] at nr; rw [el] at nl
    filter_upwards [right h h0', left h h0' h2,
      (Metric.tendsto_nhds.mp tr) (ε / 2) (by positivity),
      (Metric.tendsto_nhds.mp tl) (ε / 2) (by positivity)] with i a1 a2 a3 a4
    rw [Real.dist_eq, abs_lt] at a3 a4 ⊢
    constructor <;> linarith [nr.1, nr.2, nl.1, nl.2, a3.1, a3.2, a4.1, a4.2]

/-- Functions that fall and tend to a continuous one do so along points that converge. -/
lemma limit_along {F : ι → ℝ → ℝ} {Φ : ℝ → ℝ} (anti : ∀ᶠ i in l, AntitoneOn (F i) (Ioi 0))
    (h : ∀ t > 0, Tendsto (fun i => F i t) l (𝓝 (Φ t))) {t : ℝ} (ht : 0 < t)
    (hc : ContinuousAt Φ t) {x : ι → ℝ} (hx : Tendsto x l (𝓝 t)) :
    Tendsto (fun i => F i (x i)) l (𝓝 (Φ t)) := by
  refine Metric.tendsto_nhds.mpr fun ε hε => ?_
  obtain ⟨δ, hδ, near⟩ := Metric.eventually_nhds_iff.mp
    ((Metric.tendsto_nhds.mp hc.tendsto) (ε / 2) (by positivity))
  set d := min (δ / 2) (t / 2) with hd
  have d0 : 0 < d := lt_min (by positivity) (by positivity)
  have d1 : d < δ := (min_le_left _ _).trans_lt (by linarith)
  have d2 : d < t := (min_le_right _ _).trans_lt (by linarith)
  have n1 := near (y := t + d) (by simpa [abs_of_pos d0] using d1)
  have n2 := near (y := t - d) (by simpa [Real.dist_eq, abs_of_pos d0] using d1)
  rw [Real.dist_eq, abs_lt] at n1 n2
  filter_upwards [anti, (Metric.tendsto_nhds.mp hx) d d0,
    (Metric.tendsto_nhds.mp (h (t + d) (by linarith))) (ε / 2) (by positivity),
    (Metric.tendsto_nhds.mp (h (t - d) (by linarith))) (ε / 2) (by positivity)]
    with i a b c1 c2
  rw [Real.dist_eq, abs_lt] at b c1 c2 ⊢
  have x0 : 0 < x i := by linarith [b.1]
  have m1 := a (mem_Ioi.mpr x0) (mem_Ioi.mpr (show 0 < t + d by linarith)) (by linarith [b.2])
  have m2 := a (mem_Ioi.mpr (show 0 < t - d by linarith)) (mem_Ioi.mpr x0) (by linarith [b.1])
  constructor <;> linarith [n1.1, n1.2, n2.1, n2.2, c1.1, c1.2, c2.1, c2.2]

/-! ## What the ranges make of a limit -/

/-- The ranges of a row that hold `u`, by whether `u` is an end of them: `(0, 1/2)` where it is the
upper one, `(1/2, 1)` where it is the lower one, and `(0, 1)` where it is inside. -/
noncomputable def place (u : ℝ) (p : ℝ × ℝ) : ℝ × ℝ :=
  (if p.1 = u then 1 / 2 else 0, if p.2 = u then 1 / 2 else 1)

/-- The shift that such an end makes: 1 at `1/2` and 0 at 1. -/
noncomputable def flat (w : ℝ) : ℝ := 2 - 2 * w

lemma flat_falls : Falls flat :=
  ⟨by norm_num [flat], fun a _ b _ h => by simp only [flat]; linarith⟩

lemma place_legal {u : ℝ} {r : List (ℝ × ℝ)} (hr : ∀ p ∈ r, p.1 < p.2) :
    Legal (r.map (place u)) := by
  intro q hq
  obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hq
  have := hr p hp
  simp only [place]
  split_ifs with h1 h2 h2
  · linarith
  all_goals norm_num

/-- How the shifts of a family behave, seen from `u`: without bound below it, 1 at it and to 0
above it. -/
structure Shifts (l : Filter ι) (σ : ι → ℝ → ℝ) (u : ℝ) : Prop where
  falls : ∀ᶠ i in l, Falls (σ i)
  below : ∀ a, 0 < a → a < u → Tendsto (fun i => σ i a) l atTop
  here : ∀ᶠ i in l, σ i u = 1
  above : ∀ b, u < b → b ≤ 1 → Tendsto (fun i => σ i b) l (𝓝 0)

/-- A range from `a` to `b` holds `u`. -/
def Holds (u : ℝ) (r : List (ℝ × ℝ)) : Prop := ∀ p ∈ r, p.1 ≤ u ∧ u ≤ p.2

section

variable {F : ι → ℕ → ℝ → ℝ} {Φ : ℕ → ℝ → ℝ} {σ : ι → ℝ → ℝ} {u : ℝ}

lemma flat_half : flat (1 / 2) = 1 := by norm_num [flat]
lemma flat_one : flat 1 = 0 := by norm_num [flat]

/-- The shift by the upper end of a range that holds `u`. -/
lemma shift_upper (hσ : Shifts l σ u) {b : ℝ} (hb : u ≤ b) (hb1 : b ≤ 1) :
    Tendsto (fun i => σ i b) l (𝓝 (flat (if b = u then 1 / 2 else 1))) := by
  split_ifs with h
  · rw [flat_half, h]; exact tendsto_const_nhds.congr' (hσ.here.mono fun i hi => hi.symm)
  · rw [flat_one]; exact hσ.above b (lt_of_le_of_ne hb (Ne.symm h)) hb1

/-- Far out a derivative of the family is near 0. -/
lemma far_out (hF : ∀ᶠ i in l, Chain (F i)) (pos : ∀ᶠ i in l, ∀ k ≥ 1, ∀ t > 0, 0 < F i k t)
    (base : ∀ k, ∀ t > 0, Tendsto (fun i => F i k t) l (𝓝 (Φ k t)))
    (far : ∀ k ≥ 1, Tendsto (Φ k) atTop (𝓝 0)) {k : ℕ} (hk : 1 ≤ k) {x : ι → ℝ}
    (hx : Tendsto x l atTop) : Tendsto (fun i => F i k (x i)) l (𝓝 0) := by
  refine Metric.tendsto_nhds.mpr fun ε hε => ?_
  obtain ⟨M, hM, M1⟩ := (((Metric.tendsto_nhds.mp (far k hk)) (ε / 2) (by positivity)).and
    (eventually_ge_atTop 1)).exists
  have M0 : 0 < M := by linarith
  filter_upwards [hF, pos, (Metric.tendsto_nhds.mp (base k M M0)) (ε / 2) (by positivity),
    hx.eventually_ge_atTop M] with i c p n h
  have a : F i k (x i) ≤ F i k M := (rng_anti (r := []) (tau := flat) c flat_falls (k0 := 1) p
      (fun _ h => by simp at h) (by omega)).antitoneOn (mem_Ioi.mpr M0)
      (mem_Ioi.mpr (M0.trans_le h)) h
  have b := p k hk (x i) (M0.trans_le h)
  rw [Real.dist_eq, abs_lt] at hM n
  rw [Real.dist_eq, sub_zero, abs_of_pos b]
  linarith [hM.2, n.2]

/-- **The ranges, for the derivatives.** -/
lemma rng_limit (hF : ∀ᶠ i in l, Chain (F i)) (pos : ∀ᶠ i in l, ∀ k ≥ 1, ∀ t > 0, 0 < F i k t)
    (hΦ : Chain Φ) (h0 : ∀ t > 0, Tendsto (fun i => F i 0 t) l (𝓝 (Φ 0 t)))
    (far : ∀ k ≥ 1, Tendsto (Φ k) atTop (𝓝 0)) (hσ : Shifts l σ u) (hu0 : 0 < u)
    {k : ℕ} (hk : 1 ≤ k) (r : List (ℝ × ℝ)) (hr : Legal r) (hu : Holds u r) :
    ∀ t > 0, ∀ x : ι → ℝ, Tendsto x l (𝓝 t) →
      Tendsto (fun i => rng (F i) (σ i) k r (x i)) l (𝓝 (rng Φ flat k (r.map (place u)) t)) := by
  have base := chain_limit hF pos hΦ h0
  have anti : ∀ᶠ i in l, AntitoneOn (F i k) (Ioi 0) := by
    filter_upwards [hF, pos] with i c p
    exact (rng_anti (r := []) (tau := flat) c flat_falls (k0 := 1) p
      (fun _ h => by simp at h) (by omega)).antitoneOn
  induction r with
  | nil => exact fun t ht x hx =>
      limit_along anti (base k) ht (hΦ k t ht).continuousAt hx
  | cons p r ih =>
    obtain ⟨a, b⟩ := p
    obtain ⟨h1, h2, h3⟩ := hr.head
    obtain ⟨u1, u2⟩ := hu (a, b) List.mem_cons_self
    simp only at h1 h2 h3 u1 u2
    have ih' := ih hr.tail fun q hq => hu q (List.mem_cons_of_mem _ hq)
    intro t ht x hx
    have sb := shift_upper hσ u2 h3
    have nb : 0 ≤ flat (if b = u then 1 / 2 else 1) := by split_ifs <;> norm_num [flat]
    have tb := ih' (t + flat (if b = u then 1 / 2 else 1)) (by linarith) _ (hx.add sb)
    rcases eq_or_lt_of_le u1 with ha | ha
    · -- `u` is the lower end
      have a0 : a ≠ 0 := by rw [ha]; exact hu0.ne'
      have sa : Tendsto (fun i => σ i a) l (𝓝 1) := by
        rw [ha]; exact tendsto_const_nhds.congr' (hσ.here.mono fun i hi => hi.symm)
      have ta := ih' (t + 1) (by linarith) _ (hx.add sa)
      have := tb.sub ta
      simp only [List.map_cons, rng, place, ha, ite_eq_left, flat_half]
      simpa [ha, flat_half, hu0.ne'] using this
    · have pl : (place u (a, b)).1 = 0 := by simp [place, ha.ne]
      by_cases a0 : a = 0
      · simp only [List.map_cons, rng, a0, ite_true, sub_zero]
        simpa [place, hu0.ne] using tb
      · have sa := hσ.below a (lt_of_le_of_ne h1 (Ne.symm a0)) ha
        have big : Tendsto (fun i => x i + σ i a) l atTop := hx.add_atTop sa
        have small : Tendsto (fun i => rng (F i) (σ i) k r (x i + σ i a)) l (𝓝 0) := by
          refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds
            (far_out hF pos base far hk big) ?_ ?_
          · filter_upwards [hF, pos, hσ.falls, big.eventually_gt_atTop 0] with i c p f h
            exact (rng_pos_anti c f 1 p r hr.tail k hk _ h).le
          · filter_upwards [hF, pos, hσ.falls, big.eventually_gt_atTop 0] with i c p f h
            exact rng_le c f p r hr.tail hk _ h
        have := tb.sub small
        simp only [sub_zero] at this
        simpa [rng, place, a0, ha.ne] using this

/-- Between two points the ranges change by at most the way times the first derivative. -/
lemma rng_lip {E : ℕ → ℝ → ℝ} {tau : ℝ → ℝ} (hE : Chain E) (ht : Falls tau)
    (pos : ∀ k ≥ 1, ∀ t > 0, 0 < E k t) {r : List (ℝ × ℝ)} (hr : Legal r) {x y : ℝ} (hx : 0 < x)
    (hy : 0 < y) : |rng E tau 0 r x - rng E tau 0 r y| ≤ |x - y| * E 1 (min x y) := by
  wlog h : x ≤ y generalizing x y
  · have := this hy hx (le_of_not_ge h)
    rwa [abs_sub_comm, abs_sub_comm x y, min_comm]
  rcases h.eq_or_lt with rfl | h
  · simp
  obtain ⟨z, hz, e⟩ := exists_hasDerivAt_eq_slope (rng E tau 0 r) (fun y => -(rng E tau 1 r y)) h
    (fun z hz => (rng_slope hE ht 0 r hr z (hx.trans_le hz.1)).continuousAt.continuousWithinAt)
    (fun z hz => rng_slope hE ht 0 r hr z (hx.trans hz.1))
  have hxy : 0 < y - x := by linarith
  rw [eq_div_iff hxy.ne'] at e
  have p1 := rng_pos_anti hE ht 1 pos r hr 1 le_rfl z (hx.trans hz.1)
  have p2 := rng_le hE ht pos r hr (k := 1) le_rfl z (hx.trans hz.1)
  have p3 : E 1 z ≤ E 1 x := (rng_anti (r := []) (tau := flat) (k := 1) hE flat_falls (k0 := 1) pos
      (fun _ h => by simp at h) (by omega)).antitoneOn (mem_Ioi.mpr hx)
      (mem_Ioi.mpr (hx.trans hz.1)) hz.1.le
  rw [min_eq_left h.le, abs_sub_comm x y, abs_of_pos hxy, abs_le]
  constructor <;> nlinarith

/-- **The ranges, for the difference of two values.** -/
lemma rng_diff_limit (hF : ∀ᶠ i in l, Chain (F i))
    (pos : ∀ᶠ i in l, ∀ k ≥ 1, ∀ t > 0, 0 < F i k t) (hΦ : Chain Φ)
    (h0 : ∀ t > 0, Tendsto (fun i => F i 0 t) l (𝓝 (Φ 0 t)))
    (far : ∀ k ≥ 1, Tendsto (Φ k) atTop (𝓝 0)) (hσ : Shifts l σ u) (hu0 : 0 < u)
    (r : List (ℝ × ℝ)) (hr : Legal r) (hu : Holds u r) :
    ∀ t > 0, ∀ s > 0, ∀ x y : ι → ℝ, Tendsto x l (𝓝 t) → Tendsto y l (𝓝 s) →
      Tendsto (fun i => rng (F i) (σ i) 0 r (x i) - rng (F i) (σ i) 0 r (y i)) l
        (𝓝 (rng Φ flat 0 (r.map (place u)) t - rng Φ flat 0 (r.map (place u)) s)) := by
  have base := chain_limit hF pos hΦ h0
  have anti : ∀ᶠ i in l, AntitoneOn (F i 0) (Ioi 0) := by
    filter_upwards [hF, pos] with i c p
    exact (rng_anti (r := []) (tau := flat) c flat_falls (k0 := 1) p
      (fun _ h => by simp at h) (by omega)).antitoneOn
  induction r with
  | nil =>
    intro t ht s hs x y hx hy
    have e1 := limit_along anti (base 0) ht (hΦ 0 t ht).continuousAt hx
    have e2 := limit_along anti (base 0) hs (hΦ 0 s hs).continuousAt hy
    exact Tendsto.sub e1 e2
  | cons p r ih =>
    obtain ⟨a, b⟩ := p
    obtain ⟨h1, h2, h3⟩ := hr.head
    obtain ⟨u1, u2⟩ := hu (a, b) List.mem_cons_self
    simp only at h1 h2 h3 u1 u2
    have ih' := ih hr.tail fun q hq => hu q (List.mem_cons_of_mem _ hq)
    intro t ht s hs x y hx hy
    have sb := shift_upper hσ u2 h3
    have nb : 0 ≤ flat (if b = u then 1 / 2 else 1) := by split_ifs <;> norm_num [flat]
    have tb := ih' (t + flat (if b = u then 1 / 2 else 1)) (by linarith)
      (s + flat (if b = u then 1 / 2 else 1)) (by linarith) _ _ (hx.add sb) (hy.add sb)
    rcases eq_or_lt_of_le u1 with ha | ha
    · have a0 : a ≠ 0 := by rw [ha]; exact hu0.ne'
      have sa : Tendsto (fun i => σ i a) l (𝓝 1) := by
        rw [ha]; exact tendsto_const_nhds.congr' (hσ.here.mono fun i hi => hi.symm)
      have ta := ih' (t + 1) (by linarith) (s + 1) (by linarith) _ _ (hx.add sa) (hy.add sa)
      have pl : place u (a, b) = (1 / 2, if b = u then 1 / 2 else 1) := by simp [place, ha]
      simp only [List.map_cons, pl, rng, a0, ite_false, flat_half,
        show ¬((1 : ℝ) / 2 = 0) by norm_num]
      convert tb.sub ta using 2 <;> ring
    · have pl : place u (a, b) = (0, if b = u then 1 / 2 else 1) := by simp [place, ha.ne]
      simp only [List.map_cons, pl, rng, ite_true, sub_zero]
      by_cases a0 : a = 0
      · simpa only [a0, ite_true, sub_zero] using tb
      · have sa := hσ.below a (lt_of_le_of_ne h1 (Ne.symm a0)) ha
        have bx : Tendsto (fun i => x i + σ i a) l atTop := hx.add_atTop sa
        have by' : Tendsto (fun i => y i + σ i a) l atTop := hy.add_atTop sa
        have small : Tendsto (fun i => rng (F i) (σ i) 0 r (x i + σ i a)
            - rng (F i) (σ i) 0 r (y i + σ i a)) l (𝓝 0) := by
          have m : Tendsto (fun i => min (x i + σ i a) (y i + σ i a)) l atTop :=
            tendsto_atTop.mpr fun M => by
              filter_upwards [bx.eventually_ge_atTop M, by'.eventually_ge_atTop M] with i p q
              exact le_min p q
          have w := ((hx.sub hy).abs).mul (far_out hF pos base far le_rfl m)
          rw [mul_zero] at w
          refine squeeze_zero_norm' ?_ w
          filter_upwards [hF, pos, hσ.falls, bx.eventually_gt_atTop 0,
            by'.eventually_gt_atTop 0] with i c p f p1 p2
          have := rng_lip c f p hr.tail p1 p2
          rwa [add_sub_add_right_eq_sub] at this
        have := tb.sub small
        rw [sub_zero] at this
        refine this.congr fun i => ?_
        simp only [a0, ite_false]
        ring

end

end Surpyval.CopulasRows
