import SurpyvalProofs.MixtureHighestPeakCells
import SurpyvalProofs.MixtureHighestPeakRunning
import SurpyvalProofs.OffsetsMixturesBeside

/-!
# The answer

Theorem 7 of `docs/proofs/mixture_highest_peak.rst`.
-/

open Set Filter Topology Real

namespace Surpyval.MixtureHighestPeakAnswer

open MixtureHighestPeakTurn MixtureHighestPeakShapes MixtureHighestPeakEqual MixtureHighestPeakNoPeak MixtureHighestPeakHeight MixtureHighestPeakSlopes MixtureHighestPeakCells

/-! ## (a) and (b) -/

/-- **Theorem 7 (a)** of mixture_highest_peak.rst. `G` holds all peaks, boxes cover it, and on each of them `ℓ` is at most `V + ε` or there is no peak. Then no peak is higher than `V + ε`; and if there is no peak in any of them (`V = -∞`) there is none at all. -/
theorem no_peak_higher {E : Type*} [TopologicalSpace E] {F : E → ℝ} {Ω G : Set E} {boxes : Set (Set E)} (hG : ∀ x, Peak F Ω x → x ∈ G) (hcov : G ⊆ ⋃₀ boxes) :
    (∀ V ε : ℝ, (∀ B ∈ boxes, (∀ x ∈ B, F x ≤ V + ε) ∨ ∀ x ∈ B, ¬Peak F Ω x) → ∀ x, Peak F Ω x → F x ≤ V + ε) ∧ ((∀ B ∈ boxes, ∀ x ∈ B, ¬Peak F Ω x) → ∀ x, ¬Peak F Ω x) := by
  refine ⟨fun V ε h x hx => ?_, fun h x hx => ?_⟩ <;> obtain ⟨B, hB, hxB⟩ := hcov (hG x hx)
  · rcases h B hB with h | h
    · exact h x hxB
    · exact absurd hx (h x hxB)
  · exact h B hB x hxB hx

/-- **Theorem 7 (b)** of mixture_highest_peak.rst. `e` gives the coordinates of Theorem 16 of offsets_mixtures, with the fit at 0 and a ball of the radius `r` round it, all of whose places have every weight above 0. Boxes cover `G`, and each has `ℓ` at most the fit's height, or no peak, or lies in the ball.
Then the ball has one peak, it is at least as high as the fit, and no peak is higher than it. -/
theorem highest_peak {E E' : Type*} [TopologicalSpace E] [NormedAddCommGroup E'] [InnerProductSpace ℝ E'] [FiniteDimensional ℝ E'] {F : E → ℝ} {Ω G : Set E} {boxes : Set (Set E)} (e : E' ≃ₜ E) {r K : ℝ}
    (H : OffsetsMixturesBeside.Beside (fun v => F (e v)) r K) (hball : ∀ v, ‖v‖ < r → e v ∈ Ω) (hG : ∀ x, Peak F Ω x → x ∈ G) (hcov : G ⊆ ⋃₀ boxes)
    (h : ∀ B ∈ boxes, (∀ x ∈ B, F x ≤ F (e 0)) ∨ (∀ x ∈ B, ¬Peak F Ω x) ∨ B ⊆ e '' {v | ‖v‖ < r}) :
    ∃ v, ‖v‖ < r ∧ Peak F Ω (e v) ∧ F (e 0) ≤ F (e v) ∧ (∀ u, ‖u‖ < r → Peak F Ω (e u) → u = v) ∧ ∀ x, Peak F Ω x → F x ≤ F (e v) := by
  obtain ⟨v, ⟨hv, -⟩, one, hm, top, -⟩ := OffsetsMixturesBeside.peak_beside_fit H
  have back {u : E'} (hu : IsLocalMax (fun v => F (e v)) u) : IsLocalMax F (e u) := by
    have t : Tendsto e.symm (𝓝 (e u)) (𝓝 u) := by have := e.symm.continuous.tendsto (e u); rwa [e.symm_apply_apply] at this
    filter_upwards [t.eventually hu] with x hx
    simpa using hx
  have forth {u : E'} (hu : IsLocalMax F (e u)) : IsLocalMax (fun v => F (e v)) u := (e.continuous.tendsto u).eventually hu
  have only (u : E') (hu : ‖u‖ < r) (hp : Peak F Ω (e u)) : u = v := one u hu (forth hp.2).fderiv_eq_zero
  have h0 : F (e 0) ≤ F (e v) := by
    by_cases h : (0 : E') = v
    · rw [h]
    · exact (top 0 (by rw [norm_zero]; exact H.r_pos.le) h).le
  refine ⟨v, hv, ⟨hball v hv, back hm⟩, h0, only, fun x hx => ?_⟩
  obtain ⟨B, hB, hxB⟩ := hcov (hG x hx)
  rcases h B hB with h | h | h
  · exact (h x hxB).trans h0
  · exact absurd hx (h x hxB)
  · obtain ⟨u, hu, rfl⟩ := h hxB
    rw [only u hu hx]

/-! ## The parts can change places -/

variable {ι : Type*} [Fintype ι] {fd : ι → Bool} {y c : ι → ℝ}

/-- The same mixture with its parts in the other order. -/
def swap (x : Place) : Place := (1 - x.1, x.2.2, x.2.1)

lemma swap_swap (x : Place) : swap (swap x) = x := by
  obtain ⟨w, p, q⟩ := x
  simp only [swap, sub_sub_cancel]

lemma swap_lik (x : Place) : lik2 fd y c (swap x) = lik2 fd y c x := by
  have v (i : ι) : val (fd i) (y i) (swap x) = val (fd i) (y i) x := by simp only [val, swap]; ring
  simp only [lik2_is, v]

/-- "As the parts can change places, the half with `b₁ ≥ b₂` is enough": the height and the peaks are the same, so each peak has one of the same height with `b₁ ≥ b₂`. -/
theorem half_enough : (∀ x, lik2 fd y c (swap x) = lik2 fd y c x) ∧ (∀ x, Peak (lik2 fd y c) Inside x → Peak (lik2 fd y c) Inside (swap x)) ∧
    ∀ x, Peak (lik2 fd y c) Inside x → ∃ x', Peak (lik2 fd y c) Inside x' ∧ lik2 fd y c x' = lik2 fd y c x ∧ x'.2.2.1 ≤ x'.2.1.1 := by
  have e (x : Place) : lik2 fd y c (swap x) = lik2 fd y c x := swap_lik x
  have ss (x : Place) : swap (swap x) = x := swap_swap x
  have p (x : Place) (h : Peak (lik2 fd y c) Inside x) : Peak (lik2 fd y c) Inside (swap x) := by
    obtain ⟨⟨h0, h1, h2, h3⟩, hm⟩ := h
    refine ⟨⟨by simp only [swap]; linarith, by simp only [swap]; linarith, h3, h2⟩, ?_⟩
    have cs : Continuous swap := by unfold swap; fun_prop
    have t : Tendsto swap (𝓝 (swap x)) (𝓝 x) := by have := cs.tendsto (swap x); rwa [ss] at this
    filter_upwards [t.eventually hm] with z hz
    rw [e] at hz ⊢; exact hz
  refine ⟨e, p, fun x hx => ?_⟩
  rcases le_total x.2.2.1 x.2.1.1 with h | h
  · exact ⟨x, hx, rfl, h⟩
  · exact ⟨swap x, p x hx, e x, h⟩

/-! ## The set `G` -/

/-- `G₀` in `(b, c)`: `y₁ ≤ a ≤ y_M` and `β ≤ b ≤ β₁`; and `G = [0, 1] × G₀ × G₀`. -/
def G0 (y₁ yM β β₁ : ℝ) : Set (ℝ × ℝ) := {θ | β ≤ θ.1 ∧ θ.1 ≤ β₁ ∧ y₁ * θ.1 ≤ θ.2 ∧ θ.2 ≤ yM * θ.1}
def GG (y₁ yM β β₁ : ℝ) : Set Place := {x | (0 ≤ x.1 ∧ x.1 ≤ 1) ∧ x.2.1 ∈ G0 y₁ yM β β₁ ∧ x.2.2 ∈ G0 y₁ yM β β₁}

/-- `G` is closed and bounded, and every `b` in it is above 0. -/
lemma GG_compact {y₁ yM β β₁ : ℝ} (hβ : 0 < β) : IsCompact (GG y₁ yM β β₁) ∧ GG y₁ yM β β₁ ⊆ Room := by
  constructor
  · set L := (|y₁| + |yM|) * |β₁| with hL
    have cl0 : IsClosed (G0 y₁ yM β β₁) :=
      (isClosed_le continuous_const continuous_fst).inter ((isClosed_le continuous_fst continuous_const).inter
        ((isClosed_le (continuous_const.mul continuous_fst) continuous_snd).inter (isClosed_le continuous_snd (continuous_const.mul continuous_fst))))
    have cl : IsClosed (GG y₁ yM β β₁) :=
      ((isClosed_le continuous_const continuous_fst).inter (isClosed_le continuous_fst continuous_const)).inter ((cl0.preimage continuous_snd.fst).inter (cl0.preimage continuous_snd.snd))
    refine (isCompact_Icc (a := ((0, (β, -L), (β, -L)) : Place)) (b := (1, (β₁, L), (β₁, L)))).of_isClosed_subset cl ?_
    have bd {θ : ℝ × ℝ} (h : θ ∈ G0 y₁ yM β β₁) : (β, -L) ≤ θ ∧ θ ≤ (β₁, L) := by
      obtain ⟨h1, h2, h3, h4⟩ := h
      have t0 : 0 < θ.1 := hβ.trans_le h1
      have t1 : θ.1 ≤ |β₁| := h2.trans (le_abs_self _)
      have a := mul_le_mul_of_nonneg_left t1 (abs_nonneg y₁)
      have b := mul_le_mul_of_nonneg_left t1 (abs_nonneg yM)
      have a' := mul_le_mul_of_nonneg_right (neg_abs_le y₁) t0.le
      have b' := mul_le_mul_of_nonneg_right (le_abs_self yM) t0.le
      have p := mul_nonneg (abs_nonneg y₁) (abs_nonneg β₁)
      have q := mul_nonneg (abs_nonneg yM) (abs_nonneg β₁)
      exact ⟨⟨h1, by simp only [hL]; linarith⟩, ⟨h2, by simp only [hL]; linarith⟩⟩
    rintro x ⟨h0, h1, h2⟩
    exact ⟨⟨h0.1, (bd h1).1, (bd h2).1⟩, ⟨h0.2, (bd h1).2, (bd h2).2⟩⟩
  · rintro x ⟨h0, h1, h2⟩
    exact ⟨h0.1, h0.2, hβ.trans_le h1.1, hβ.trans_le h2.1⟩

/-- "For failures alone `[0, 1] × G₀ × G₀` holds all peaks, by Theorems 1 and 2", with `β = 2.087 / D` and `β₁ = (ν + 2.7) / d`. -/
theorem peaks_in_G {n : ι → ℝ} (hn : ∀ i, 0 < n i) {y₁ yM d ν : ℝ} (hlo : ∀ i, y₁ ≤ y i) (hhi : ∀ i, y i ≤ yM) (htwo : ∃ i j, y i ≠ y j) (hd0 : 0 < d) (hd : ∀ i j, i ≠ j → d ≤ |y j - y i|) (hν : 1 ≤ ν)
    (hnν : ∀ i j, n i ≤ ν * n j) {x : Place} (hx : Peak (lik2 (fun _ => true) y n) Inside x) : x ∈ GG y₁ yM (2.087 / (yM - y₁)) ((ν + 2.7) / d) := by
  have first {x : Place} (hx : Peak (lik2 (fun _ => true) y n) Inside x) : x.2.1 ∈ G0 y₁ yM (2.087 / (yM - y₁)) ((ν + 2.7) / d) := by
    obtain ⟨⟨h0, h1, b1, b2⟩, hm⟩ := hx
    set a := x.2.1.2 / x.2.1.1 with ha
    have e : a * x.2.1.1 = x.2.1.2 := div_mul_cancel₀ _ b1.ne'
    have hD : Failures n fun i => (1 - x.1) * exp (hh true (y i) x.2.2) := ⟨hn, fun i => mul_nonneg (by linarith) (exp_pos _).le⟩
    have m : IsLocalMax (failLik y n (fun i => (1 - x.1) * exp (hh true (y i) x.2.2)) x.1) (a, x.2.1.1) := by
      let g : ℝ × ℝ → Place := fun p => (x.1, (p.2, p.1 * p.2), x.2.2)
      have cg : Continuous g := by simp only [g]; fun_prop
      have g0 : g (a, x.2.1.1) = x := by simp only [g, e]
      have t : Tendsto g (𝓝 (a, x.2.1.1)) (𝓝 x) := by have := cg.tendsto (a, x.2.1.1); rwa [g0] at this
      have same {p : ℝ × ℝ} (hp : 0 < p.2) : lik2 (fun _ => true) y n (g p) = failLik y n (fun i => (1 - x.1) * exp (hh true (y i) x.2.2)) x.1 p := by
        simp only [lik2, failLik, g]
        exact Finset.sum_congr rfl fun i _ => by rw [(hh_is hp (y i)).1]
      filter_upwards [t.eventually hm, (continuous_snd.tendsto ((a, x.2.1.1) : ℝ × ℝ)).eventually (lt_mem_nhds b1)] with p h1 h2
      rw [← same h2, ← same (p := (a, x.2.1.1)) b1, g0]; exact h1
    obtain ⟨⟨a1, a2, a3, a4⟩, -⟩ := in_G0 hD h0 b1 m hlo hhi htwo hd0 hd hν hnν
    exact ⟨a3.le, a4.le, by rw [← e]; exact mul_le_mul_of_nonneg_right a1.le b1.le, by rw [← e]; exact mul_le_mul_of_nonneg_right a2.le b1.le⟩
  exact ⟨⟨hx.1.1.le, hx.1.2.1.le⟩, first hx, first ((half_enough).2.1 x hx)⟩

/-! ## The ranges of Theorem 6 -/

variable {D : Type*}

/-- `R C d` is a range worked out for the quantity `q · d` on the box `C`: it holds every value there; and it shrinks to the value at `x` as the box shrinks to `x`, for all `d` in `S` alike. -/
def Holds (S : Set D) (R : Cell → D → Set ℝ) (q : Place → D → ℝ) : Prop := ∀ C : Cell, C.Ok → ∀ x ∈ C.pts, ∀ d ∈ S, q x d ∈ R C d
def Shrinks (S : Set D) (R : Cell → D → Set ℝ) (q : Place → D → ℝ) (x : Place) : Prop :=
  ∀ η > 0, ∃ ρ > 0, ∀ C : Cell, C.Ok → C.pts ⊆ Metric.ball x ρ → ∀ d ∈ S, ∀ t ∈ R C d, |t - q x d| < η

/-- The exact range of a continuous quantity is one. -/
theorem exact_ranges [TopologicalSpace D] {S : Set D} (hS : IsCompact S) {q : Place → D → ℝ} : Holds S (fun C d => (fun z => q z d) '' C.pts) q ∧
    ∀ x, (∀ d ∈ S, ContinuousAt (fun p : Place × D => q p.1 p.2) (x, d)) → Shrinks S (fun C d => (fun z => q z d) '' C.pts) q x := by
  refine ⟨fun C _ x hx d _ => ⟨x, hx, rfl⟩, fun x hq η hη => ?_⟩
  have near : ∀ᶠ z in 𝓝 x, ∀ d ∈ S, |q z d - q x d| < η := by
    refine hS.eventually_forall_of_forall_eventually fun d hd => ?_
    have c := hq d hd
    have l : ContinuousAt (fun p : Place × D => (x, p.2)) (x, d) := by fun_prop
    have c' : ContinuousAt (fun p : Place × D => q x p.2) (x, d) := ContinuousAt.comp (g := fun p : Place × D => q p.1 p.2) (f := fun p : Place × D => (x, p.2)) (x := (x, d)) c l
    have t : Tendsto (fun p : Place × D => |q p.1 p.2 - q x p.2|) (𝓝 (x, d)) (𝓝 0) := by
      have := (c.sub c').abs.tendsto
      simpa using this
    exact t.eventually (gt_mem_nhds hη)
  obtain ⟨ρ, ρ0, h⟩ := Metric.eventually_nhds_iff.mp near
  refine ⟨ρ, ρ0, ?_⟩
  rintro C - hC d hd _ ⟨z, hz, rfl⟩
  exact h (hC hz) d hd

/-- "Its range follows from the ranges of its parts": if a quantity is a continuous function `f` of finitely many others, and each of these moves over its own range by itself, the values of `f` are such a range too. So every range that is built up in such steps shrinks with the box. -/
theorem built_ranges [TopologicalSpace D] {m : Type*} [Fintype m] {S : Set D} (hS : IsCompact S) {R : m → Cell → D → Set ℝ} {g : m → Place → D → ℝ} {f : (m → ℝ) → ℝ} (hR : ∀ i, Holds S (R i) (g i)) :
    Holds S (fun C d => f '' {v | ∀ i, v i ∈ R i C d}) (fun x d => f fun i => g i x d) ∧ ∀ x, (∀ i, Shrinks S (R i) (g i) x) → (∀ i, ContinuousOn (g i x) S) → (∀ d ∈ S, ContinuousAt f fun i => g i x d) →
      Shrinks S (fun C d => f '' {v | ∀ i, v i ∈ R i C d}) (fun x d => f fun i => g i x d) x := by
  refine ⟨fun C hC x hx d hd => ⟨_, fun i => hR i C hC x hx d hd, rfl⟩, fun x hs hg hf η hη => ?_⟩
  have hK : IsCompact ((fun d i => g i x d) '' S) := hS.image_of_continuousOn (continuousOn_pi.mpr hg)
  have u := hK.uniformContinuousAt_of_continuousAt f (by rintro _ ⟨d, hd, rfl⟩; exact hf d hd) (Metric.dist_mem_uniformity hη)
  obtain ⟨κ, κ0, h⟩ := Metric.mem_uniformity_dist.mp u
  choose ρ ρ0 hρ using fun i => hs i κ κ0
  -- one size for all
  obtain ⟨r, r0, hr⟩ : ∃ r > 0, ∀ i, r ≤ ρ i := by
    have : ∀ᶠ r in 𝓝[>] (0 : ℝ), ∀ i, r ≤ ρ i := eventually_all.mpr fun i => by filter_upwards [Ioc_mem_nhdsGT (ρ0 i)] with r hr using hr.2
    obtain ⟨r, h1, h2⟩ := (this.and self_mem_nhdsWithin).exists
    exact ⟨r, h2, h1⟩
  refine ⟨r, r0, ?_⟩
  rintro C hC hsub d hd _ ⟨v, hv, rfl⟩
  have near : dist (fun i => g i x d) v < κ := (dist_pi_lt_iff κ0).mpr fun i => by
    rw [dist_comm, Real.dist_eq]; exact hρ i C hC (hsub.trans (Metric.ball_subset_ball (hr i))) d hd _ (hv i)
  have := h near ⟨d, hd, rfl⟩
  have h' : dist (f fun i => g i x d) (f v) < η := this
  rwa [dist_comm, Real.dist_eq] at h'

/-! ## (c) -/

/-- The directions: every line, of the length 1. -/
def Ways : Set (Fin 3 × Place) := univ ×ˢ Metric.sphere (0 : Place) 1

lemma ways_compact : IsCompact Ways := isCompact_univ.prod (isCompact_sphere _ _)

/-- A *stop* for the height `top` (`V + ε`): `ℓ ≥ top`, the slopes in the parts, divided by the weight, and in the weight are 0, and no second slope of Theorem 6 along any direction is above 0. -/
def Stop (fd : ι → Bool) (y c : ι → ℝ) (top : ℝ) (x : Place) : Prop := top ≤ lik2 fd y c x ∧ (∀ j, firstS fd y c x j = 0) ∧ ∀ e, secondS fd y c x e ≤ 0

/-- A box is put aside: by its bound, as the range of a first slope does not hold 0, or as the range of a second slope, along the direction chosen for the box, is above 0. -/
def Aside (fd : ι → Bool) (y c : ι → ℝ) (R1 : Cell → Fin 5 → Set ℝ) (R2 : Cell → Fin 3 × Place → Set ℝ) (dir : Cell → Fin 3 → Place) (top : ℝ) (C : Cell) : Prop :=
  bound fd y c C ≤ top ∨ (∃ j, (0 : ℝ) ∉ R1 C j) ∨ ∃ j, ∀ t ∈ R2 C (j, dir C j), 0 < t

/-- The direction in which `ℓ` curves up most in the middle of the box. -/
def Steepest (fd : ι → Bool) (y c : ι → ℝ) (dir : Cell → Fin 3 → Place) : Prop :=
  ∀ C : Cell, C.Ok → ∀ j, dir C j ∈ Metric.sphere (0 : Place) 1 ∧ ∀ d ∈ Metric.sphere (0 : Place) 1, secondS fd y c C.mid (j, d) ≤ secondS fd y c C.mid (j, dir C j)

lemma steepest_exists : ∃ dir, Steepest fd y c dir := by
  classical
  have : ∀ C : Cell, ∀ j : Fin 3, ∃ d : Place, C.Ok → d ∈ Metric.sphere (0 : Place) 1 ∧ ∀ d' ∈ Metric.sphere (0 : Place) 1, secondS fd y c C.mid (j, d') ≤ secondS fd y c C.mid (j, d) := by
    intro C j
    by_cases h : C.Ok
    · have cont : ContinuousOn (fun d : Place => secondS fd y c C.mid (j, d)) (Metric.sphere (0 : Place) 1) := fun d _ => by
        have f : ContinuousAt (fun d : Place => (C.mid, (j, d))) d := by fun_prop
        exact (ContinuousAt.comp (g := fun p : Place × (Fin 3 × Place) => secondS fd y c p.1 p.2) (f := fun d : Place => (C.mid, (j, d))) (x := d) (second_cont (pts_room h (mid_in h)) (j, d)) f).continuousWithinAt
      obtain ⟨d, h1, h2⟩ := (isCompact_sphere (0 : Place) 1).exists_isMaxOn (NormedSpace.sphere_nonempty.mpr zero_le_one) cont
      exact ⟨d, fun _ => ⟨h1, fun d' h' => h2 h'⟩⟩
    · exact ⟨0, fun h' => absurd h' h⟩
  choose dir h using this
  exact ⟨dir, fun C hC j => h C j hC⟩

variable {R1 : Cell → Fin 5 → Set ℝ} {R2 : Cell → Fin 3 × Place → Set ℝ} {dir : Cell → Fin 3 → Place} {top : ℝ}

/-- A box is put aside with right: `ℓ` is at most `top` on it, or it holds no peak. -/
theorem aside_right (hc : ∀ i, 0 ≤ c i) (h1 : Holds univ R1 (firstS fd y c)) (h2 : Holds Ways R2 (secondS fd y c)) (hd : Steepest fd y c dir) {C : Cell} (hC : C.Ok) (h : Aside fd y c R1 R2 dir top C) :
    (∀ x ∈ C.pts, lik2 fd y c x ≤ top) ∨ ∀ x ∈ C.pts, ¬Peak (lik2 fd y c) Inside x := by
  rcases h with h | ⟨j, h⟩ | ⟨j, h⟩
  · exact Or.inl fun x hx => (below_bound hc hC hx).trans h
  · refine Or.inr fun x hx hp => h ?_
    have := h1 C hC x hx j (mem_univ j)
    rwa [(peak_first_second hp).1 j] at this
  · refine Or.inr fun x hx hp => ?_
    exact absurd ((peak_first_second hp).2 (j, dir C j)) (not_le.mpr (h _ (h2 C hC x hx _ ⟨mem_univ _, (hd C hC j).1⟩)))

/-- "So each point has a number `r > 0` such that every box within the distance `r` is put aside." -/
theorem aside_near (hc : ∀ i, 0 ≤ c i) (hd : Steepest fd y c dir) {x : Place} (hx : x ∈ Room) (s1 : Shrinks univ R1 (firstS fd y c) x) (s2 : Shrinks Ways R2 (secondS fd y c) x) (hs : ¬Stop fd y c top x) :
    ∃ ρ > 0, ∀ C : Cell, C.Ok → C.pts ⊆ Metric.ball x ρ → Aside fd y c R1 R2 dir top C := by
  by_cases h : lik2 fd y c x < top
  · obtain ⟨ρ, ρ0, hρ⟩ := bound_near hc hx h
    exact ⟨ρ, ρ0, fun C hC hs => Or.inl (hρ C hC hs)⟩
  by_cases h' : ∀ j, firstS fd y c x j = 0
  swap
  · push Not at h'
    obtain ⟨j, hj⟩ := h'
    obtain ⟨ρ, ρ0, hρ⟩ := s1 _ (abs_pos.mpr hj)
    refine ⟨ρ, ρ0, fun C hC hs => Or.inr (Or.inl ⟨j, fun h0 => ?_⟩)⟩
    have := hρ C hC hs j (mem_univ j) 0 h0
    rw [zero_sub, abs_neg] at this; exact lt_irrefl _ this
  have h'' : ∃ e, 0 < secondS fd y c x e := by
    by_contra hcon; push Not at hcon
    exact hs ⟨not_lt.mp h, h', hcon⟩
  obtain ⟨⟨j, d⟩, hpos⟩ := h''
  have d0 : d ≠ 0 := by
    rintro rfl
    have := second_scale (fd := fd) (y := y) (c := c) x j 0 0
    rw [smul_zero, zero_pow two_ne_zero, zero_mul] at this
    rw [this] at hpos; exact lt_irrefl _ hpos
  have n0 : 0 < ‖d‖ := norm_pos_iff.mpr d0
  set e := ‖d‖⁻¹ • d with he
  have e1 : e ∈ Metric.sphere (0 : Place) 1 := by
    rw [mem_sphere_zero_iff_norm, he, norm_smul, norm_inv, norm_norm, inv_mul_cancel₀ n0.ne']
  set g := secondS fd y c x (j, e) with hg
  have g0 : 0 < g := by rw [hg, he, second_scale]; positivity
  -- next to `x` all second slopes are within `g / 3`, whatever the direction
  obtain ⟨ρ₁, r1, H1⟩ := (exact_ranges ways_compact (q := secondS fd y c)).2 x (fun d _ => second_cont hx d) (g / 3) (by positivity)
  obtain ⟨ρ₂, r2, H2⟩ := s2 (g / 3) (by positivity)
  refine ⟨min ρ₁ ρ₂, lt_min r1 r2, fun C hC hsub => Or.inr (Or.inr ⟨j, fun t ht => ?_⟩)⟩
  obtain ⟨in1, best⟩ := hd C hC j
  have a := H1 C hC (hsub.trans (Metric.ball_subset_ball (min_le_left _ _))) (j, e) ⟨mem_univ _, e1⟩ _ ⟨C.mid, mid_in hC, rfl⟩
  have b := H1 C hC (hsub.trans (Metric.ball_subset_ball (min_le_left _ _))) (j, dir C j) ⟨mem_univ _, in1⟩ _ ⟨C.mid, mid_in hC, rfl⟩
  have t' := H2 C hC (hsub.trans (Metric.ball_subset_ball (min_le_right _ _))) (j, dir C j) ⟨mem_univ _, in1⟩ t ht
  have m := best e e1
  simp only at a b
  linarith [(abs_lt.mp a).1, (abs_lt.mp b).2, (abs_lt.mp t').1]

/-- "Finitely many balls of half that size cover `G`, and the smallest half serves everywhere": if `G` has no stop there is one size below which every box that meets `G` is put aside. -/
theorem one_size (hc : ∀ i, 0 ≤ c i) (hd : Steepest fd y c dir) {G : Set Place} (hG : IsCompact G) (hR : G ⊆ Room) (s1 : ∀ x ∈ G, Shrinks univ R1 (firstS fd y c) x) (s2 : ∀ x ∈ G, Shrinks Ways R2 (secondS fd y c) x)
    (hs : ∀ x ∈ G, ¬Stop fd y c top x) : ∃ δ > 0, ∀ C : Cell, C.Ok → C.Small δ → (C.pts ∩ G).Nonempty → Aside fd y c R1 R2 dir top C := by
  choose! ρ ρ0 hρ using fun x hx => aside_near hc hd (hR hx) (s1 x hx) (s2 x hx) (hs x hx)
  obtain ⟨r, r0, hr⟩ := lebesgue_number_lemma_of_metric hG (c := fun x : G => Metric.ball (x : Place) (ρ x)) (fun _ => Metric.isOpen_ball)
    (fun x hx => mem_iUnion.mpr ⟨⟨x, hx⟩, Metric.mem_ball_self (ρ0 x hx)⟩)
  -- a bound for the numbers of `G`
  have cont : ContinuousOn (fun x : Place => x.2.1.1 + |x.2.1.2 / x.2.1.1| + (x.2.2.1 + |x.2.2.2 / x.2.2.1|)) G := by
    have c1 : ContinuousOn (fun x : Place => x.2.1.1) G := by fun_prop
    have c2 : ContinuousOn (fun x : Place => x.2.2.1) G := by fun_prop
    have c3 : ContinuousOn (fun x : Place => x.2.1.2) G := by fun_prop
    have c4 : ContinuousOn (fun x : Place => x.2.2.2) G := by fun_prop
    exact (c1.add (c3.div c1 fun x hx => (hR hx).2.2.1.ne').abs).add (c2.add (c4.div c2 fun x hx => (hR hx).2.2.2.ne').abs)
  obtain ⟨M, hM⟩ := hG.exists_bound_of_continuousOn cont
  set M' := max M 0
  have M0 : 0 ≤ M' := le_max_right _ _
  refine ⟨min 1 (r / (2 * (2 * M' + 1))), lt_min one_pos (by positivity), fun C hC hsm ⟨p, hp, hpG⟩ => ?_⟩
  obtain ⟨⟨x, hx⟩, hball⟩ := hr p hpG
  refine hρ x hx C hC fun q hq => hball ?_
  have m := (le_abs_self _).trans (hM p hpG)
  have b1 := (hR hpG).2.2.1
  have b2 := (hR hpG).2.2.2
  have n1 := abs_nonneg (p.2.1.2 / p.2.1.1)
  have n2 := abs_nonneg (p.2.2.2 / p.2.2.1)
  have mm : M ≤ M' := le_max_left _ _
  have := small_near hC hsm (min_le_left _ _) M0 hp hq ⟨by linarith, by linarith⟩ ⟨by linarith, by linarith⟩
  rw [Metric.mem_ball]
  refine this.trans_lt ?_
  have k : 0 < 2 * M' + 1 := by linarith
  calc (2 * M' + 1) * min 1 (r / (2 * (2 * M' + 1))) ≤ (2 * M' + 1) * (r / (2 * (2 * M' + 1))) := mul_le_mul_of_nonneg_left (min_le_right _ _) k.le
    _ = r / 2 := by field_simp
    _ < r := half_lt_self r0

/-- **Theorem 7 (c)** of mixture_highest_peak.rst, for failures and running units and any closed bounded `G`. `R1` and `R2` are any ranges for the slopes of Theorem 6 that hold their values and shrink with the box (`exact_ranges`, `built_ranges`). Let there be no stop in `G` for the height `V + ε`, and let `steps k` be the boxes
that are looked at in step `k`, all of a size of at most `size k`, which goes to 0 (as sides are halved). Then after finitely many steps all boxes that meet `G` are put aside; and if `G` holds all peaks and the boxes cover it, no peak is higher than `V + ε`. -/
theorem finitely_many_steps (hc : ∀ i, 0 ≤ c i) (hd : Steepest fd y c dir) {G : Set Place} (hG : IsCompact G) (hR : G ⊆ Room) (h1 : Holds univ R1 (firstS fd y c)) (h2 : Holds Ways R2 (secondS fd y c)) (s1 : ∀ x ∈ G, Shrinks univ R1 (firstS fd y c) x)
    (s2 : ∀ x ∈ G, Shrinks Ways R2 (secondS fd y c) x) {V ε : ℝ} (hs : ∀ x ∈ G, ¬Stop fd y c (V + ε) x) {steps : ℕ → Set Cell} {size : ℕ → ℝ} (hsize : Tendsto size atTop (𝓝 0)) (hsteps : ∀ k, ∀ C ∈ steps k, C.Ok ∧ C.Small (size k)) :
    ∃ K, ∀ k ≥ K, (∀ C ∈ steps k, (C.pts ∩ G).Nonempty → Aside fd y c R1 R2 dir (V + ε) C) ∧
      ((∀ x, Peak (lik2 fd y c) Inside x → x ∈ G) → G ⊆ ⋃ C ∈ steps k, C.pts → ∀ x, Peak (lik2 fd y c) Inside x → lik2 fd y c x ≤ V + ε) := by
  obtain ⟨δ, δ0, hδ⟩ := one_size (top := V + ε) hc hd hG hR s1 s2 hs
  obtain ⟨K, hK⟩ := eventually_atTop.mp (hsize.eventually (gt_mem_nhds δ0))
  refine ⟨K, fun k hk => ?_⟩
  have all (C : Cell) (hC : C ∈ steps k) (hne : (C.pts ∩ G).Nonempty) : Aside fd y c R1 R2 dir (V + ε) C := by
    obtain ⟨ok, a, ⟨b, b'⟩, d, d'⟩ := hsteps k C hC
    have := (hK k hk).le
    exact hδ C ok ⟨by linarith, ⟨by linarith, by linarith⟩, by linarith, by linarith⟩ hne
  refine ⟨all, fun hall hcov x hx => ?_⟩
  obtain ⟨C, hC, hxC⟩ := mem_iUnion₂.mp (hcov (hall x hx))
  rcases aside_right hc h1 h2 hd (hsteps k C hC).1 (all C hC ⟨x, hxC, hall x hx⟩) with h | h
  · exact h x hxC
  · exact absurd hx (h x hxC)

/-- The case of the page: failures alone, at two different ages or more, `G = [0, 1] × G₀ × G₀`, and the exact ranges. If no place of `G` is a stop for `V + ε`, then after finitely many steps every box that meets `G` is put aside, and no peak is higher than `V + ε`. -/
theorem answer_on_failures {n : ι → ℝ} (hn : ∀ i, 0 < n i) {y₁ yM d ν : ℝ} (hlo : ∀ i, y₁ ≤ y i) (hhi : ∀ i, y i ≤ yM) (htwo : ∃ i j, y i ≠ y j) (hd0 : 0 < d) (hd : ∀ i j, i ≠ j → d ≤ |y j - y i|) (hν : 1 ≤ ν)
    (hnν : ∀ i j, n i ≤ ν * n j) {V ε : ℝ} (hs : ∀ x ∈ GG y₁ yM (2.087 / (yM - y₁)) ((ν + 2.7) / d), ¬Stop (fun _ => true) y n (V + ε) x) {steps : ℕ → Set Cell} {size : ℕ → ℝ} (hsize : Tendsto size atTop (𝓝 0))
    (hsteps : ∀ k, ∀ C ∈ steps k, C.Ok ∧ C.Small (size k)) (hcov : ∀ k, GG y₁ yM (2.087 / (yM - y₁)) ((ν + 2.7) / d) ⊆ ⋃ C ∈ steps k, C.pts) :
    ∃ dir, Steepest (fun _ => true) y n dir ∧ ∃ K, ∀ k ≥ K, (∀ C ∈ steps k, (C.pts ∩ GG y₁ yM (2.087 / (yM - y₁)) ((ν + 2.7) / d)).Nonempty →
      Aside (fun _ => true) y n (fun C j => (fun z => firstS (fun _ => true) y n z j) '' C.pts) (fun C e => (fun z => secondS (fun _ => true) y n z e) '' C.pts) dir (V + ε) C) ∧
        ∀ x, Peak (lik2 (fun _ => true) y n) Inside x → lik2 (fun _ => true) y n x ≤ V + ε := by
  obtain ⟨dir, hdir⟩ := steepest_exists (fd := fun _ => true) (y := y) (c := n)
  refine ⟨dir, hdir, ?_⟩
  obtain ⟨i, j, hij⟩ := htwo
  have D0 : 0 < yM - y₁ := by
    rcases lt_or_gt_of_ne hij with h | h
    · linarith [hlo i, hhi j]
    · linarith [hlo j, hhi i]
  obtain ⟨cpt, room⟩ := GG_compact (y₁ := y₁) (yM := yM) (β₁ := (ν + 2.7) / d) (show 0 < 2.087 / (yM - y₁) by positivity)
  have E1 := exact_ranges (S := (univ : Set (Fin 5))) isCompact_univ (q := firstS (fun _ => true) y n)
  have E2 := exact_ranges ways_compact (q := secondS (fun _ => true) y n)
  have fc (x : Place) (hx : x ∈ GG y₁ yM (2.087 / (yM - y₁)) ((ν + 2.7) / d)) (j : Fin 5) : ContinuousAt (fun p : Place × Fin 5 => firstS (fun _ => true) y n p.1 p.2) (x, j) := by
    have f : ContinuousAt (fun p : Place × Fin 5 => firstS (fun _ => true) y n p.1 j) (x, j) :=
      ContinuousAt.comp (g := fun z => firstS (fun _ => true) y n z j) (f := Prod.fst) (x := ((x, j) : Place × Fin 5)) (first_cont (room hx) j) continuousAt_fst
    refine f.congr ?_
    filter_upwards [(continuous_snd.tendsto ((x, j) : Place × Fin 5)).eventually ((isOpen_discrete {j}).mem_nhds rfl)] with p hp
    rw [mem_singleton_iff.mp hp]
  obtain ⟨K, hK⟩ := finitely_many_steps (fun i => (hn i).le) hdir cpt room E1.1 E2.1 (fun x hx => E1.2 x fun j _ => fc x hx j) (fun x hx => E2.2 x fun e _ => second_cont (room hx) e) hs hsize hsteps
  exact ⟨K, fun k hk => ⟨(hK k hk).1, (hK k hk).2 (fun x hx => peaks_in_G hn hlo hhi ⟨i, j, hij⟩ hd0 hd hν hnν hx) (hcov k)⟩⟩

/-- "Each time `V` rises by `ε` at least, and `ℓ` is bounded on `G`. So this happens finitely often": there is one number that no such climb gets past. -/
theorem rises_end {G : Set Place} (hG : IsCompact G) (hR : G ⊆ Room) {ε : ℝ} (hε : 0 < ε) : ∃ M : ℕ, ∀ (v : ℕ → Place) (K : ℕ), (∀ k ≤ K, v k ∈ G) → (∀ k < K, lik2 fd y c (v k) + ε ≤ lik2 fd y c (v (k + 1))) → K ≤ M := by
  obtain ⟨B, hB⟩ := hG.exists_bound_of_continuousOn (f := lik2 fd y c) fun x hx => (lik_cont (hR hx)).continuousWithinAt
  refine ⟨⌈2 * B / ε⌉₊, fun v K hv hr => ?_⟩
  have up : ∀ k ≤ K, lik2 fd y c (v 0) + k * ε ≤ lik2 fd y c (v k) := by
    intro k
    induction k with
    | zero => intro _; simp
    | succ k ih => intro hk; have := ih (by omega); have := hr k (by omega); push_cast; linarith
  have a := (abs_le.mp (hB _ (hv 0 (Nat.zero_le _)))).1
  have b := (abs_le.mp (hB _ (hv K le_rfl))).2
  have : (K : ℝ) ≤ 2 * B / ε := by rw [le_div_iff₀ hε]; linarith [up K le_rfl]
  exact_mod_cast this.trans (Nat.le_ceil _)

/-- "Next to a peak": with `ℓ ≤ V - lam ρ²` on a box at the distance `ρ` and a bound of at most `ℓ + K κ²`, `κ` its size, the box is put aside if `κ ≤ ρ √(lam / K)`; next to the peak itself `κ ≤ √(ε / K)` is enough for `V + ε`. -/
theorem next_to_peak {b l V lam ρ κ K ε : ℝ} (hK : 0 < K) (hκ : 0 ≤ κ) (h : b ≤ l + K * κ ^ 2) : (0 ≤ lam → 0 ≤ ρ → l ≤ V - lam * ρ ^ 2 → κ ≤ ρ * √(lam / K) → b ≤ V) ∧ (0 ≤ ε → l ≤ V → κ ≤ √(ε / K) → b ≤ V + ε) := by
  constructor
  · intro h0 _ h1 h2
    have := pow_le_pow_left₀ hκ h2 2
    rw [mul_pow, sq_sqrt (by positivity)] at this
    have := mul_le_mul_of_nonneg_left this hK.le
    have e : K * (ρ ^ 2 * (lam / K)) = lam * ρ ^ 2 := by field_simp
    linarith
  · intro h0 h1 h2
    have := pow_le_pow_left₀ hκ h2 2
    rw [sq_sqrt (by positivity)] at this
    have := mul_le_mul_of_nonneg_left this hK.le
    have e : K * (ε / K) = ε := by field_simp
    linarith

end Surpyval.MixtureHighestPeakAnswer

#print axioms Surpyval.MixtureHighestPeakAnswer.no_peak_higher
#print axioms Surpyval.MixtureHighestPeakAnswer.highest_peak
#print axioms Surpyval.MixtureHighestPeakAnswer.half_enough
#print axioms Surpyval.MixtureHighestPeakAnswer.peaks_in_G
#print axioms Surpyval.MixtureHighestPeakAnswer.exact_ranges
#print axioms Surpyval.MixtureHighestPeakAnswer.built_ranges
#print axioms Surpyval.MixtureHighestPeakAnswer.aside_right
#print axioms Surpyval.MixtureHighestPeakAnswer.finitely_many_steps
#print axioms Surpyval.MixtureHighestPeakAnswer.answer_on_failures
#print axioms Surpyval.MixtureHighestPeakAnswer.rises_end
#print axioms Surpyval.MixtureHighestPeakAnswer.next_to_peak
