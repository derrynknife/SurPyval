import SurpyvalProofs.TruncatedLimitsReached

/-!
# Two peaks at two scales

For **Theorem 9a** of `docs/proofs/truncated.rst`. The data are one exact failure at `t`, seen from a little before `t`, units found failed by an age just before `t`, and units still running at `t`. A family is looked at close to `t`, where its members of a
great steepness `s` are those of one law `L` of a place and a spread (`Scaled`). Then there are two peaks (`two_scales`): one with a steepness like 1 over the time from the entry to `t`, and one with a steepness like 1 over the gap between the ages by
which the units had failed and at which the others were still running.
-/

open Real Set Filter Topology

namespace Surpyval.TruncatedTwoScales

open TruncatedDefinitions TruncatedTouch

/-! ## Peaks -/

/-- `f` has a peak in `R`, a closed and bounded set around the open set `U`: a point of `U` is the highest of `R`, and all of `R` outside of `U` is lower. -/
def PeakIn {X : Type*} [TopologicalSpace X] (f : X → ℝ) (U R : Set X) : Prop :=
  IsOpen U ∧ IsCompact R ∧ U ⊆ R ∧ ∃ p ∈ U, ∀ q ∈ R, f q ≤ f p ∧ (q ∉ U → f q < f p)

/-- Two peaks, in sets that do not meet. -/
def TwoPeaks {X : Type*} [TopologicalSpace X] (f : X → ℝ) : Prop := ∃ U₁ R₁ U₂ R₂ : Set X, Disjoint R₁ R₂ ∧ PeakIn f U₁ R₁ ∧ PeakIn f U₂ R₂

/-- So the point is a highest one of all near it. -/
lemma PeakIn.localMax {X : Type*} [TopologicalSpace X] {f : X → ℝ} {U R : Set X} (h : PeakIn f U R) : ∃ p ∈ U, IsLocalMax f p := by
  obtain ⟨hU, -, hUR, p, hp, h⟩ := h
  refine ⟨p, hp, ?_⟩
  filter_upwards [hU.mem_nhds hp] with q hq using (h q (hUR hq)).1

/-- A closed rectangle, and the open one. -/
def Box (a b c d : ℝ) : Set (ℝ × ℝ) := Icc a b ×ˢ Icc c d
def InBox' (a b c d : ℝ) : Set (ℝ × ℝ) := Ioo a b ×ˢ Ioo c d

/-- Functions that tend to one that has a point of a rectangle higher than its whole border have a peak in it in the end. -/
lemma peak_of_limit {a b c d : ℝ} {g : ℕ → ℝ × ℝ → ℝ} {V : ℝ × ℝ → ℝ} {p₀ : ℝ × ℝ} (hp : p₀ ∈ InBox' a b c d) (hV : ∀ q ∈ Box a b c d, q ∉ InBox' a b c d → V q < V p₀)
    (hc : ∀ᶠ k in atTop, ContinuousOn (g k) (Box a b c d))
    (hl : ∀ (u : Ultrafilter ℕ) (q : ℕ → ℝ × ℝ) (q₀ : ℝ × ℝ), (u : Filter ℕ) ≤ atTop → (∀ k, q k ∈ Box a b c d) → q₀ ∈ Box a b c d → Tendsto q u (𝓝 q₀) → Tendsto (fun k => g k (q k)) u (𝓝 (V q₀))) :
    ∀ᶠ k in atTop, PeakIn (g k) (InBox' a b c d) (Box a b c d) := by
  have sub : InBox' a b c d ⊆ Box a b c d := prod_mono Ioo_subset_Icc_self Ioo_subset_Icc_self
  have op : IsOpen (InBox' a b c d) := isOpen_Ioo.prod isOpen_Ioo
  have co : IsCompact (Box a b c d) := isCompact_Icc.prod isCompact_Icc
  -- the border is lower in the end
  have border : ∀ᶠ k in atTop, ∀ q ∈ Box a b c d, q ∉ InBox' a b c d → g k q < g k p₀ := by
    by_contra hn
    have hf : ∃ᶠ k in atTop, ∃ q ∈ Box a b c d, q ∉ InBox' a b c d ∧ g k p₀ ≤ g k q := by
      refine (not_eventually.mp hn).mono fun k hk => ?_
      push Not at hk; obtain ⟨q, h1, h2, h3⟩ := hk; exact ⟨q, h1, h2, h3⟩
    haveI : (atTop ⊓ 𝓟 {k | ∃ q ∈ Box a b c d, q ∉ InBox' a b c d ∧ g k p₀ ≤ g k q}).NeBot := frequently_iff_neBot.mp hf
    let u := Ultrafilter.of (atTop ⊓ 𝓟 {k | ∃ q ∈ Box a b c d, q ∉ InBox' a b c d ∧ g k p₀ ≤ g k q})
    have hu : (u : Filter ℕ) ≤ atTop ⊓ 𝓟 {k | ∃ q ∈ Box a b c d, q ∉ InBox' a b c d ∧ g k p₀ ≤ g k q} := Ultrafilter.of_le _
    have ev : ∀ᶠ k in (u : Filter ℕ), ∃ q ∈ Box a b c d, q ∉ InBox' a b c d ∧ g k p₀ ≤ g k q := hu.trans inf_le_right (mem_principal_self _)
    classical
    let q : ℕ → ℝ × ℝ := fun k => if h : ∃ q ∈ Box a b c d, q ∉ InBox' a b c d ∧ g k p₀ ≤ g k q then h.choose else p₀
    have hq : ∀ᶠ k in (u : Filter ℕ), q k ∈ Box a b c d \ InBox' a b c d ∧ g k p₀ ≤ g k (q k) := ev.mono fun k h => by
      simp only [q, dif_pos h]; obtain ⟨h1, h2, h3⟩ := h.choose_spec; exact ⟨⟨h1, h2⟩, h3⟩
    have hq' : ∀ k, q k ∈ Box a b c d := fun k => by
      by_cases h : ∃ q ∈ Box a b c d, q ∉ InBox' a b c d ∧ g k p₀ ≤ g k q
      · simp only [q, dif_pos h]; exact h.choose_spec.1
      · simp only [q, dif_neg h]; exact sub hp
    obtain ⟨q₀, h0, hlim⟩ := (co.diff op).ultrafilter_le_nhds (u.map q) (by rw [le_principal_iff]; exact hq.mono fun k h => h.1)
    have t1 := hl u q q₀ (hu.trans inf_le_left) hq' h0.1 hlim
    have t2 := hl u (fun _ => p₀) p₀ (hu.trans inf_le_left) (fun _ => sub hp) (sub hp) tendsto_const_nhds
    exact absurd (hV q₀ h0.1 h0.2) (not_lt.mpr (le_of_tendsto_of_tendsto t2 t1 (hq.mono fun k h => h.2)))
  filter_upwards [border, hc] with k h1 h2
  obtain ⟨p, hpR, hmax⟩ := co.exists_isMaxOn ⟨p₀, sub hp⟩ h2
  rw [isMaxOn_iff] at hmax
  have hpU : p ∈ InBox' a b c d := by
    by_contra h; exact absurd (h1 p hpR h) (not_lt.mpr (hmax p₀ (sub hp)))
  exact ⟨op, co, sub, p, hpU, fun q hq => ⟨hmax q hq, fun h => (h1 q hq h).trans_le (hmax p₀ (sub hp))⟩⟩

/-! ## A family close to one time -/

variable {L : Law}

/-- Members with a steepness `s` and a place `ζ` at the time `t`, by the chance `U` to have failed by a time and the density `g` at `t`. As `s` grows they are, `x / s` away from `t`, those of the law `L`, and nothing is left before `e₀`. -/
structure Scaled (L : Law) (t : ℝ) (e₀ : EReal) (U : ℝ × ℝ → EReal → ℝ) (g : ℝ × ℝ → ℝ) : Prop where
  before : e₀ < t
  near : ∀ (u : Ultrafilter ℕ) (s ζ x : ℕ → ℝ) (z y : ℝ), Tendsto s u atTop → Tendsto ζ u (𝓝 z) → Tendsto x u (𝓝 y) → Tendsto (fun k => U (s k, ζ k) ((t + x k / s k : ℝ) : EReal)) u (𝓝 (L.F (z + y)))
  dens : ∀ (u : Ultrafilter ℕ) (s ζ : ℕ → ℝ) (z : ℝ), Tendsto s u atTop → Tendsto ζ u (𝓝 z) → Tendsto (fun k => g (s k, ζ k) / s k) u (𝓝 (L.f z))
  start : ∀ (u : Ultrafilter ℕ) (s ζ : ℕ → ℝ) (z : ℝ), Tendsto s u atTop → Tendsto ζ u (𝓝 z) → Tendsto (fun k => U (s k, ζ k) e₀) u (𝓝 0)
  /-- For the places up to `R` there is a steepness from which on all is in order. -/
  fair : ∀ R : ℝ, ∃ S, 0 < S ∧ (∀ p : ℝ × ℝ, S ≤ p.1 → |p.2| ≤ R → StrictMono (U p) ∧ 0 ≤ U p ⊥ ∧ U p ⊤ = 1 ∧ 0 < g p) ∧
    (∀ e, ContinuousOn (fun p => U p e) {p | S ≤ p.1 ∧ |p.2| ≤ R}) ∧ ContinuousOn g {p | S ≤ p.1 ∧ |p.2| ≤ R}

/-- The three kinds of rows: an exact failure at `t`, seen from `t - d`; units found failed by `t - e`; and units still running at `t`. -/
noncomputable def threeRows (t : ℝ) (e₀ : EReal) (d e M w : ℝ) : Fin 3 → LineRow
  | 0 => ⟨.at t, ((t - d : ℝ) : EReal), ⊤, 1⟩
  | 1 => ⟨.within e₀ ((t - e : ℝ) : EReal), e₀, ⊤, M * w⟩
  | 2 => ⟨.within t ⊤, e₀, ⊤, M * (1 - w)⟩

/-- What they add to a log-likelihood. -/
noncomputable def threeLik (t : ℝ) (e₀ : EReal) (d e M w : ℝ) (U : EReal → ℝ) (g : ℝ) : ℝ :=
  (log g - log (1 - U ((t - d : ℝ) : EReal))) + M * w * (log (U ((t - e : ℝ) : EReal) - U e₀) - log (1 - U e₀)) + M * (1 - w) * (log (1 - U t) - log (1 - U e₀))

/-! ### What is asked of the law -/

/-- `S z = 1 - F z`. -/
noncomputable def past (L : Law) (z : ℝ) : ℝ := 1 - L.F z

lemma past_pos (z : ℝ) : 0 < past L z := sub_pos.mpr (L.F_lt_one z)

/-- Both tails fall at least exponentially. -/
lemma tails (h : L.Steep) : ∃ k c, 0 < k ∧ 0 ≤ c ∧ (∀ z, log (L.F z) ≤ c + k * z) ∧ (∀ z, log (past L z) ≤ c - k * z) ∧ ∀ x y, 0 ≤ x → x ≤ y → past L y * exp (k * (y - x)) ≤ past L x := by
  have side : ∀ (L : Law), L.Steep → ∃ k, 0 < k ∧ ∀ x y : ℝ, x ≤ y → y ≤ 0 → L.F x * exp (k * (y - x)) ≤ L.F y := fun L h => by
    obtain ⟨k, hk, h⟩ := h.left
    refine ⟨k, hk, fun x y hxy hy => ?_⟩
    have d : ∀ u, HasDerivAt (fun u => L.F u * exp (-(k * u))) ((L.f u - k * L.F u) * exp (-(k * u))) u := fun u => by
      have h1 : HasDerivAt (fun u : ℝ => -(k * u)) (-k) u := by
        have := ((hasDerivAt_id u).const_mul k).neg
        rw [mul_one] at this; exact this
      exact ((L.deriv u).mul h1.exp).congr_deriv (by ring)
    have mono : MonotoneOn (fun u => L.F u * exp (-(k * u))) (Iic 0) := by
      refine monotoneOn_of_deriv_nonneg (convex_Iic 0) (fun u _ => (d u).continuousAt.continuousWithinAt) (fun u _ => (d u).differentiableAt.differentiableWithinAt) fun u hu => ?_
      rw [(d u).deriv]; exact mul_nonneg (sub_nonneg.mpr (h u (interior_subset hu))) (exp_pos _).le
    have := mul_le_mul_of_nonneg_right (mono (mem_Iic.mpr (hxy.trans hy)) (mem_Iic.mpr hy) hxy) (exp_pos (k * y)).le
    simp only [mul_assoc, ← exp_add] at this
    convert this using 2 <;> [(congr 2; ring); (simp)]
  obtain ⟨k₁, h1, s1⟩ := side L h
  obtain ⟨k₂, h2, s2⟩ := side L.flip h.flip
  have flip : ∀ z, L.flip.F (-z) = past L z := fun z => by simp [Law.flip, past]
  have low : ∀ (L : Law) (k : ℝ), 0 < k → (∀ x y : ℝ, x ≤ y → y ≤ 0 → L.F x * exp (k * (y - x)) ≤ L.F y) → ∀ z ≤ 0, log (L.F z) ≤ k * z := fun L k hk s z hz => by
    have := s z 0 hz le_rfl
    rw [zero_sub] at this
    have := log_le_log (mul_pos (L.F_pos z) (exp_pos _)) (this.trans (L.F_lt_one 0).le)
    rw [log_mul (L.F_pos z).ne' (exp_pos _).ne', log_exp, log_one] at this; linarith
  have neg : ∀ (L : Law) z, log (L.F z) ≤ 0 := fun L z => log_nonpos (L.F_pos z).le (L.F_lt_one z).le
  set k := min k₁ k₂ with hk
  have k0 : 0 < k := lt_min h1 h2
  have a1 : k ≤ k₁ := min_le_left _ _
  have a2 : k ≤ k₂ := min_le_right _ _
  refine ⟨k, 0, k0, le_rfl, fun z => ?_, fun z => ?_, fun x y hx hxy => ?_⟩
  · rcases le_total z 0 with hz | hz
    · have := low L k₁ h1 s1 z hz; nlinarith
    · have := neg L z; nlinarith
  · rw [← flip]
    rcases le_total 0 z with hz | hz
    · have := low L.flip k₂ h2 s2 (-z) (by linarith); nlinarith
    · have := neg L.flip (-z); nlinarith
  · have := s2 (-y) (-x) (by linarith) (by linarith)
    rw [flip, flip] at this
    refine le_trans (mul_le_mul_of_nonneg_left (exp_le_exp.mpr ?_) (past_pos y).le) this
    have : 0 ≤ y - x := by linarith
    nlinarith

/-- **The dip.** For some place `ζ` and some `X > 1`, `x / S (ζ - x)` is lower at `X` than at 1. -/
lemma dip (h : L.Steep) : ∃ ζ X, 1 < X ∧ log X - log (past L (ζ - X)) < log 1 - log (past L (ζ - 1)) := by
  obtain ⟨k, -, hk, -, -, -, s⟩ := tails h
  -- an exponential passes any line
  obtain ⟨Y, hY0, hY⟩ : ∃ Y, 0 < Y ∧ 1 + Y < exp (k * Y) := by
    have lim : Tendsto (fun Y : ℝ => (1 + Y) * exp (-(k * Y))) atTop (𝓝 0) := by
      have a := tendsto_rpow_mul_exp_neg_mul_atTop_nhds_zero 0 k hk
      have b := tendsto_rpow_mul_exp_neg_mul_atTop_nhds_zero 1 k hk
      have := a.add b
      rw [add_zero] at this
      refine this.congr fun Y => ?_
      rw [rpow_zero, rpow_one]; ring_nf
    obtain ⟨Y, h1, h2⟩ := ((lim.eventually (gt_mem_nhds one_pos)).and (eventually_gt_atTop 0)).exists
    refine ⟨Y, h2, ?_⟩
    have := mul_lt_mul_of_pos_right h1 (exp_pos (k * Y))
    rw [mul_assoc, ← exp_add, neg_add_cancel, exp_zero, mul_one, one_mul] at this; exact this
  refine ⟨1 + Y, 1 + Y, by linarith, ?_⟩
  have a := s 0 Y le_rfl hY0.le
  rw [sub_zero] at a
  have b := log_le_log (mul_pos (past_pos Y) (exp_pos _)) a
  rw [log_mul (past_pos Y).ne' (exp_pos _).ne', log_exp] at b
  have c := log_lt_log (by linarith) hY
  rw [log_exp] at c
  rw [log_one, sub_self, add_sub_cancel_left]; linarith

/-! ### The two limits -/

/-- What the limit of the first scale is, and that of the second. -/
noncomputable def firstV (L : Law) (M w : ℝ) (q : ℝ × ℝ) : ℝ := log q.1 + log (L.f q.2) - log (past L (q.2 - q.1)) + M * (w * log (L.F q.2) + (1 - w) * log (past L q.2))
noncomputable def secondV (L : Law) (M w : ℝ) (q : ℝ × ℝ) : ℝ := log q.1 + log (L.f q.2) + M * (w * log (L.F (q.2 - q.1)) + (1 - w) * log (past L q.2))

lemma share_best (ζ₀ : ℝ) {ζ : ℝ} (h : ζ ≠ ζ₀) : L.F ζ₀ * log (L.F ζ) + (1 - L.F ζ₀) * log (past L ζ) < L.F ζ₀ * log (L.F ζ₀) + (1 - L.F ζ₀) * log (past L ζ₀) := by
  have u := L.F_pos ζ₀; have v := past_pos (L := L) ζ₀
  have s := (split_best (u := L.F ζ₀) (v := 1 - L.F ζ₀) u v (L.F_pos ζ) (L.F_lt_one ζ)).2 (by rw [add_sub_cancel, div_one]; exact fun e => h (L.mono.injective e))
  unfold split at s
  rwa [add_sub_cancel, div_one, div_one] at s

/-- **The first rectangle.** -/
lemma first_box (h : L.Steep) {C : ℝ} (hC : ∀ z, L.f z ≤ C) : ∃ ζ₀ M a b δ, 0 < M ∧ 0 < a ∧ 0 < δ ∧ (1, ζ₀) ∈ InBox' a b (ζ₀ - δ) (ζ₀ + δ) ∧
    ∀ q ∈ Box a b (ζ₀ - δ) (ζ₀ + δ), q ∉ InBox' a b (ζ₀ - δ) (ζ₀ + δ) → firstV L M (L.F ζ₀) q < firstV L M (L.F ζ₀) (1, ζ₀) := by
  obtain ⟨ζ₀, X, hX, hd⟩ := dip h
  have C0 : 0 < C := (L.pos 0).trans_le (hC 0)
  have cp : Continuous (past L) := continuous_const.sub L.cont_F
  let G : ℝ → ℝ → ℝ := fun x ζ => log x + log (L.f ζ) - log (past L (ζ - x))
  let Q : ℝ → ℝ := fun ζ => L.F ζ₀ * log (L.F ζ) + (1 - L.F ζ₀) * log (past L ζ)
  have eV : ∀ M q, firstV L M (L.F ζ₀) q = G q.1 q.2 + M * Q q.2 := fun M q => rfl
  have gX : G X ζ₀ < G 1 ζ₀ := by simp only [G]; linarith
  -- a width in the place
  obtain ⟨δ, δ0, δ1, hδ⟩ : ∃ δ, 0 < δ ∧ δ ≤ 1 ∧ ∀ ζ, |ζ - ζ₀| ≤ δ → G X ζ < G 1 ζ₀ := by
    have c : ContinuousAt (G X) ζ₀ := by
      refine (continuousAt_const.add (L.cont.continuousAt.log (L.pos _).ne')).sub (ContinuousAt.log ?_ (past_pos _).ne')
      exact (cp.comp (continuous_id.sub continuous_const)).continuousAt
    obtain ⟨δ, h0, h1⟩ := Metric.eventually_nhds_iff.mp (c.eventually (gt_mem_nhds gX))
    refine ⟨min (δ / 2) 1, by positivity, min_le_right _ _, fun ζ hζ => h1 ?_⟩
    rw [Real.dist_eq]; exact hζ.trans_lt ((min_le_left _ _).trans_lt (by linarith))
  -- a ceiling for all of them
  have ceil : ∀ x ζ, 0 < x → |ζ - ζ₀| ≤ δ → G x ζ ≤ log x + log C - log (past L (ζ₀ + 1)) := fun x ζ hx hζ => by
    have h1 := log_le_log (L.pos ζ) (hC ζ)
    have h2 : past L (ζ₀ + 1) ≤ past L (ζ - x) := by
      have := L.mono.monotone (show ζ - x ≤ ζ₀ + 1 by linarith [(abs_le.mp hζ).2]); unfold past; linarith
    have h3 := log_le_log (past_pos _) h2
    simp only [G]; linarith
  obtain ⟨a, a0, a1, ha⟩ : ∃ a, 0 < a ∧ a < 1 ∧ log a + log C - log (past L (ζ₀ + 1)) < G 1 ζ₀ := by
    have : Tendsto (fun a => log a + (log C - log (past L (ζ₀ + 1)))) (𝓝[>] 0) atBot := tendsto_atBot_add_const_right _ _ tendsto_log_nhdsGT_zero
    obtain ⟨a, h1, h2⟩ := ((this.eventually_lt_atBot (G 1 ζ₀)).and (Ioo_mem_nhdsGT one_pos)).exists
    exact ⟨a, h2.1, h2.2, by linarith⟩
  set Γ := log X + log C - log (past L (ζ₀ + 1)) with hΓ
  have q1 : 0 < Q ζ₀ - Q (ζ₀ - δ) := sub_pos.mpr (share_best ζ₀ (by linarith))
  have q2 : 0 < Q ζ₀ - Q (ζ₀ + δ) := sub_pos.mpr (share_best ζ₀ (by linarith))
  set A := |Γ - G 1 ζ₀| + 1 with hA
  have A0 : 0 < A := by positivity
  set M := max (A / (Q ζ₀ - Q (ζ₀ - δ))) (A / (Q ζ₀ - Q (ζ₀ + δ))) with hM
  have m1 : A ≤ M * (Q ζ₀ - Q (ζ₀ - δ)) := by rw [← div_le_iff₀ q1]; exact le_max_left _ _
  have m2 : A ≤ M * (Q ζ₀ - Q (ζ₀ + δ)) := by rw [← div_le_iff₀ q2]; exact le_max_right _ _
  have M0 : 0 < M := lt_max_of_lt_left (by positivity)
  refine ⟨ζ₀, M, a, X, δ, M0, a0, δ0, ⟨⟨a1, hX⟩, by linarith, by linarith⟩, fun q hq hn => ?_⟩
  obtain ⟨x, ζ⟩ := q
  obtain ⟨⟨h1, h2⟩, h3, h4⟩ := hq
  dsimp only at h1 h2 h3 h4
  have hζ : |ζ - ζ₀| ≤ δ := abs_le.mpr ⟨by linarith, by linarith⟩
  have Ql : Q ζ ≤ Q ζ₀ := by
    by_cases e : ζ = ζ₀
    · rw [e]
    · exact (share_best ζ₀ e).le
  have MQ := mul_le_mul_of_nonneg_left Ql M0.le
  rw [eV, eV]; dsimp only
  by_cases hx : a < x ∧ x < X
  · -- the sides at `ζ₀ ± δ`
    have hs : ζ = ζ₀ - δ ∨ ζ = ζ₀ + δ := by
      by_contra hc; obtain ⟨c1, c2⟩ := not_or.mp hc
      exact hn ⟨hx, lt_of_le_of_ne h3 (Ne.symm c1), lt_of_le_of_ne h4 c2⟩
    have g := ceil x ζ (a0.trans hx.1) hζ
    have g' := log_le_log (a0.trans hx.1) h2
    have k := le_abs_self (Γ - G 1 ζ₀)
    rcases hs with rfl | rfl <;> linarith
  · have hs : x = a ∨ x = X := by
      by_contra hc; obtain ⟨c1, c2⟩ := not_or.mp hc
      exact hx ⟨lt_of_le_of_ne h1 (Ne.symm c1), lt_of_le_of_ne h2 c2⟩
    rcases hs with rfl | rfl
    · have := ceil x ζ a0 hζ; linarith
    · have := hδ ζ hζ; linarith

/-- **The second rectangle.** -/
lemma second_box (h : L.Steep) {C : ℝ} (hC : ∀ z, L.f z ≤ C) (ζ₀ : ℝ) {M : ℝ} (hM : 0 < M) : ∃ a b Z, 0 < a ∧ 0 < Z ∧ (1, ζ₀) ∈ InBox' a b (-Z) Z ∧
    ∀ q ∈ Box a b (-Z) Z, q ∉ InBox' a b (-Z) Z → secondV L M (L.F ζ₀) q < secondV L M (L.F ζ₀) (1, ζ₀) := by
  obtain ⟨k, c, k0, c0, t1, t2, -⟩ := tails h
  set w := L.F ζ₀ with hw
  have w0 : 0 < w := L.F_pos _
  have w1 : 0 < 1 - w := past_pos (L := L) ζ₀
  have C0 : 0 < C := (L.pos 0).trans_le (hC 0)
  have n1 : ∀ z, log (L.F z) ≤ 0 := fun z => log_nonpos (L.F_pos z).le (L.F_lt_one z).le
  have n2 : ∀ z, log (past L z) ≤ 0 := fun z => log_nonpos (past_pos z).le (by unfold past; have := L.F_pos z; linarith)
  have lf : ∀ z, log (L.f z) ≤ log C := fun z => log_le_log (L.pos z) (hC z)
  set v := secondV L M w (1, ζ₀) with hv
  set m := min w (1 - w) with hm
  have m0 : 0 < m := lt_min w0 w1
  -- at a great `x` one of the two shares is small
  have up : ∀ x ζ, 0 < x → secondV L M w (x, ζ) ≤ log x + log C + M * (c - m * k * x / 2) := fun x ζ hx => by
    have e : w * log (L.F (ζ - x)) + (1 - w) * log (past L ζ) ≤ c - m * k * x / 2 := by
      have a1 : m ≤ w := min_le_left _ _
      have a2 : m ≤ 1 - w := min_le_right _ _
      have kx : 0 ≤ k * x / 2 := by positivity
      rcases le_total ζ (x / 2) with h | h
      · have b1 : log (L.F (ζ - x)) ≤ c - k * x / 2 := (t1 _).trans (by nlinarith)
        have b2 := mul_le_mul_of_nonneg_left b1 w0.le
        have b3 := mul_nonpos_of_nonneg_of_nonpos w1.le (n2 ζ)
        have b4 := mul_le_mul_of_nonneg_right a1 kx
        have b5 : w * c ≤ c := by nlinarith
        linarith
      · have b1 : log (past L ζ) ≤ c - k * x / 2 := (t2 _).trans (by nlinarith)
        have b2 := mul_le_mul_of_nonneg_left b1 w1.le
        have b3 := mul_nonpos_of_nonneg_of_nonpos w0.le (n1 (ζ - x))
        have b4 := mul_le_mul_of_nonneg_right a2 kx
        have b5 : (1 - w) * c ≤ c := by nlinarith
        linarith
    have := mul_le_mul_of_nonneg_left e hM.le
    have := lf ζ
    simp only [secondV]; linarith
  obtain ⟨b, b1, hb⟩ : ∃ b, 1 < b ∧ log b + log C + M * (c - m * k * b / 2) < v := by
    have l : Tendsto (fun b : ℝ => b * (-(M * (m * k / 2)) + log b / b) + (log C + M * c)) atTop atBot := by
      have h1 : Tendsto (fun b : ℝ => -(M * (m * k / 2)) + log b / b) atTop (𝓝 (-(M * (m * k / 2)) + 0)) := isLittleO_log_id_atTop.tendsto_div_nhds_zero.const_add _
      exact tendsto_atBot_add_const_right _ _ (tendsto_id.atTop_mul_neg (by rw [add_zero]; exact neg_neg_of_pos (by positivity)) h1)
    obtain ⟨b, h1, h2⟩ := ((l.eventually_lt_atBot v).and (eventually_gt_atTop 1)).exists
    refine ⟨b, h2, ?_⟩
    have : b * (-(M * (m * k / 2)) + log b / b) = log b - M * (m * k * b / 2) := by have : b ≠ 0 := by linarith
                                                                                    field_simp; ring
    rw [this] at h1; linarith
  obtain ⟨a, a0, a1, ha⟩ : ∃ a, 0 < a ∧ a < 1 ∧ log a + log C < v := by
    have : Tendsto (fun a => log a + log C) (𝓝[>] 0) atBot := tendsto_atBot_add_const_right _ _ tendsto_log_nhdsGT_zero
    obtain ⟨a, h1, h2⟩ := ((this.eventually_lt_atBot v).and (Ioo_mem_nhdsGT one_pos)).exists
    exact ⟨a, h2.1, h2.2, h1⟩
  have small : ∀ x ζ, secondV L M w (x, ζ) ≤ log x + log C + M * (w * log (L.F (ζ - x))) ∧ secondV L M w (x, ζ) ≤ log x + log C + M * ((1 - w) * log (past L ζ)) ∧ secondV L M w (x, ζ) ≤ log x + log C := fun x ζ => by
    have := lf ζ
    have b1 := mul_nonpos_of_nonneg_of_nonpos hM.le (mul_nonpos_of_nonneg_of_nonpos w1.le (n2 ζ))
    have b2 := mul_nonpos_of_nonneg_of_nonpos hM.le (mul_nonpos_of_nonneg_of_nonpos w0.le (n1 (ζ - x)))
    simp only [secondV]
    refine ⟨?_, ?_, ?_⟩ <;> linarith
  obtain ⟨Z, Z0, hZ0, hZ1, hZ2⟩ : ∃ Z, 0 < Z ∧ |ζ₀| < Z ∧ log b + log C + M * (w * (c - k * Z)) < v ∧ log b + log C + M * ((1 - w) * (c - k * Z)) < v := by
    have l : ∀ y, 0 < y → Tendsto (fun Z : ℝ => log b + log C + M * (y * (c - k * Z))) atTop atBot := fun y hy => by
      have : Tendsto (fun Z : ℝ => (log b + log C + M * (y * c)) + -(M * y * k * Z)) atTop atBot := tendsto_atBot_add_const_left _ _ (tendsto_neg_atTop_atBot.comp (tendsto_id.const_mul_atTop (by positivity)))
      exact this.congr fun Z => by ring
    obtain ⟨Z, h1, h2, h3, h4⟩ := ((eventually_gt_atTop 0).and ((eventually_gt_atTop |ζ₀|).and (((l w w0).eventually_lt_atBot v).and ((l (1 - w) w1).eventually_lt_atBot v)))).exists
    exact ⟨Z, h1, h2, h3, h4⟩
  refine ⟨a, b, Z, a0, Z0, ⟨⟨a1, b1⟩, (abs_lt.mp hZ0).1, (abs_lt.mp hZ0).2⟩, fun q hq hn => ?_⟩
  obtain ⟨x, ζ⟩ := q
  obtain ⟨⟨h1, h2⟩, h3, h4⟩ := hq
  dsimp only at h1 h2 h3 h4
  have x0 : 0 < x := a0.trans_le h1
  obtain ⟨s1, s2, s3⟩ := small x ζ
  by_cases hx : a < x ∧ x < b
  · have lx := log_le_log x0 h2
    have hs : ζ = -Z ∨ ζ = Z := by
      by_contra hc; obtain ⟨c1, c2⟩ := not_or.mp hc
      exact hn ⟨hx, lt_of_le_of_ne h3 (Ne.symm c1), lt_of_le_of_ne h4 c2⟩
    rcases hs with rfl | rfl
    · have : log (L.F (-Z - x)) ≤ c - k * Z := (t1 _).trans (by nlinarith)
      have := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left this w0.le) hM.le
      linarith
    · have := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (t2 ζ) w1.le) hM.le
      linarith
  · have hs : x = a ∨ x = b := by
      by_contra hc; obtain ⟨c1, c2⟩ := not_or.mp hc
      exact hx ⟨lt_of_le_of_ne h1 (Ne.symm c1), lt_of_le_of_ne h2 c2⟩
    rcases hs with rfl | rfl
    · linarith
    · exact (up x ζ x0).trans_lt hb

end Surpyval.TruncatedTwoScales
