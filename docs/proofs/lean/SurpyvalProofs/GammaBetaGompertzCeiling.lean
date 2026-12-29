import Mathlib

/-!
# A ceiling over one number

`docs/proofs/gamma_beta_gompertz.rst`, Theorem 10 and Theorem 16: how a fit of a Gamma, a Gompertz or an InverseGaussian is proven. The log-likelihood is `Q + G`, with `Q` concave in a number `s` and the rest `u`, and `G` a function of `s` alone; its best over the rest is bounded at some numbers `s`,
and concavity bounds it in between.
-/

open Real Set Filter Topology

namespace Surpyval.GammaBetaGompertzCeiling

section Lines

variable {E : Type*} [AddCommGroup E] [Module ℝ E] {D : Set (ℝ × E)} {Q : ℝ × E → ℝ} {G : ℝ → ℝ}

/-- `lo` is at most the best of `Q + G` over the rest at `s`: some `u` comes as near to it as wanted. -/
def Low (D : Set (ℝ × E)) (Q : ℝ × E → ℝ) (G : ℝ → ℝ) (s lo : ℝ) : Prop := ∀ η > 0, ∃ u, (s, u) ∈ D ∧ lo - η < Q (s, u) + G s

/-- `hi` is at least the best of `Q + G` over the rest at `s`. -/
def High (D : Set (ℝ × E)) (Q : ℝ × E → ℝ) (G : ℝ → ℝ) (s hi : ℝ) : Prop := ∀ u, (s, u) ∈ D → Q (s, u) + G s ≤ hi

/-- The line through `(a, A)` and `(b, B)`. -/
noncomputable def line (a A b B s : ℝ) : ℝ := A + (B - A) / (b - a) * (s - a)

/-- Beyond `b`, seen from `a`, `Q` is below the line through a value that it has at `a` and a bound of it at `b`. -/
theorem below_line (hQ : ConcaveOn ℝ D Q) {a b lo hi : ℝ} (hlo : Low D Q G a lo) (hhi : High D Q G b hi) {s : ℝ} {u : E} (hs : (s, u) ∈ D) (hab : (a < b ∧ b ≤ s) ∨ (s ≤ b ∧ b < a)) :
    Q (s, u) ≤ line a (lo - G a) b (hi - G b) s := by
  have hne : b - a ≠ 0 := by rcases hab with h | h <;> [exact (sub_pos.2 h.1).ne'; exact (sub_neg.2 h.2).ne]
  have hsa : s - a ≠ 0 := by rcases hab with h | h <;> [exact (by linarith : 0 < s - a).ne'; exact (by linarith : s - a < 0).ne]
  set t := (b - a) / (s - a) with ht
  have t0 : 0 < t := by rcases hab with h | h <;> [exact div_pos (by linarith) (by linarith); exact div_pos_of_neg_of_neg (by linarith) (by linarith)]
  have t1 : t ≤ 1 := by
    rcases hab with h | h
    · rw [ht, div_le_one (by linarith)]; linarith
    · rw [ht, div_le_one_of_neg (by linarith)]; linarith
  -- as near as wanted
  have key : ∀ η > 0, t * Q (s, u) ≤ hi - G b - (1 - t) * (lo - G a) + η := fun η hη => by
    obtain ⟨v, hv, hlt⟩ := hlo η hη
    have h1 := hQ.2 hv hs (by linarith : 0 ≤ 1 - t) t0.le (by ring)
    have hin := hQ.1 hv hs (by linarith : 0 ≤ 1 - t) t0.le (by ring)
    have e : (1 - t) • (a, v) + t • (s, u) = (b, (1 - t) • v + t • u) := by
      ext1
      · simp only [Prod.fst_add, Prod.smul_fst, smul_eq_mul, ht]; field_simp; ring
      · simp
    rw [e] at h1 hin
    have h2 := hhi _ hin
    simp only [smul_eq_mul] at h1
    have h3 := mul_le_mul_of_nonneg_left hlt.le (by linarith : 0 ≤ 1 - t)
    nlinarith
  have h4 : t * Q (s, u) ≤ hi - G b - (1 - t) * (lo - G a) := le_of_forall_pos_le_add key
  have e : line a (lo - G a) b (hi - G b) s = (hi - G b - (1 - t) * (lo - G a)) / t := by
    rw [line, ht]; field_simp; ring
  rw [e, le_div_iff₀ t0]; linarith

/-- What is a line, or the lower of two, and a function that bends up is on a range at most the highest of three numbers: those at its ends and, if the lines cross inside, that where they do. -/
lemma three_numbers {a b c0 c1 d0 d1 : ℝ} (hG : ConvexOn ℝ (Icc a b) G) {s : ℝ} (hs : s ∈ Icc a b) {z : ℝ} (hz : z ∈ Icc a b) (hcross : c0 + c1 * z = d0 + d1 * z) :
    min (c0 + c1 * s) (d0 + d1 * s) + G s ≤ max (max (min (c0 + c1 * a) (d0 + d1 * a) + G a) (min (c0 + c1 * b) (d0 + d1 * b) + G b)) (c0 + c1 * z + G z) := by
  have hab : a ≤ b := hs.1.trans hs.2
  have ends : ∀ {p q k0 k1 : ℝ}, p ∈ Icc a b → q ∈ Icc a b → s ∈ Icc p q → k0 + k1 * s + G s ≤ max (k0 + k1 * p + G p) (k0 + k1 * q + G q) := fun {p q k0 k1} hp hq hpq => by
    have hc : ConvexOn ℝ (Icc a b) fun x => k0 + k1 * x + G x := by
      have h1 : ConvexOn ℝ (Icc a b) fun x : ℝ => k0 + k1 * x := by
        refine ⟨convex_Icc a b, fun x _ y _ m n _ _ hmn => le_of_eq ?_⟩
        obtain rfl : n = 1 - m := by linarith
        simp only [smul_eq_mul]; ring
      exact h1.add hG
    exact hc.le_max_of_mem_Icc hp hq hpq
  have ha : a ∈ Icc a b := left_mem_Icc.2 hab
  have hb : b ∈ Icc a b := right_mem_Icc.2 hab
  -- on each side of the crossing one line is the lower one, at the end and all the way
  rcases le_total s z with h | h
  · rcases le_total c1 d1 with hk | hk
    · -- the second is lower before `z`
      have low : ∀ x, x ≤ z → d0 + d1 * x ≤ c0 + c1 * x := fun x hx => by have := mul_le_mul_of_nonneg_right hk (sub_nonneg.2 hx); linarith
      have h1 := ends (k0 := d0) (k1 := d1) ha hz ⟨hs.1, h⟩
      rw [min_eq_right (low s h), min_eq_right (low a hz.1), hcross]
      exact h1.trans (max_le ((le_max_left _ _).trans (le_max_left _ _)) (le_max_right _ _))
    · have low : ∀ x, x ≤ z → c0 + c1 * x ≤ d0 + d1 * x := fun x hx => by have := mul_le_mul_of_nonneg_right hk (sub_nonneg.2 hx); linarith
      have h1 := ends (k0 := c0) (k1 := c1) ha hz ⟨hs.1, h⟩
      rw [min_eq_left (low s h), min_eq_left (low a hz.1)]
      exact h1.trans (max_le ((le_max_left _ _).trans (le_max_left _ _)) (le_max_right _ _))
  · rcases le_total c1 d1 with hk | hk
    · have low : ∀ x, z ≤ x → c0 + c1 * x ≤ d0 + d1 * x := fun x hx => by have := mul_le_mul_of_nonneg_right hk (sub_nonneg.2 hx); linarith
      have h1 := ends (k0 := c0) (k1 := c1) hz hb ⟨h, hs.2⟩
      rw [min_eq_left (low s h), min_eq_left (low b hz.2)]
      exact h1.trans (max_le (le_max_right _ _) ((le_max_right _ _).trans (le_max_left _ _)))
    · have low : ∀ x, z ≤ x → d0 + d1 * x ≤ c0 + c1 * x := fun x hx => by have := mul_le_mul_of_nonneg_right hk (sub_nonneg.2 hx); linarith
      have h1 := ends (k0 := d0) (k1 := d1) hz hb ⟨h, hs.2⟩
      rw [min_eq_right (low s h), min_eq_right (low b hz.2), hcross]
      exact h1.trans (max_le (le_max_right _ _) ((le_max_right _ _).trans (le_max_left _ _)))

/-- **Theorem 10 (a)** of gamma_beta_gompertz.rst. Between two neighbours `s₁ < s₂` of the numbers the best over the rest, less `G`, is below the line through the lower bound at the one before, `s₀`, and the upper bound at `s₁`, and below that through the upper bound at `s₂` and the lower bound at the
next, `s₃`. Where `G` bends up on that gap, the best over the rest is at most the highest of three numbers: the lower of the two lines plus `G` at each end, and where the lines cross, if they cross in the gap; if they do not, of the first two. -/
theorem ceiling_between (hQ : ConcaveOn ℝ D Q) {s0 s1 s2 s3 lo0 hi1 hi2 lo3 : ℝ} (h01 : s0 < s1) (h12 : s1 < s2) (h23 : s2 < s3) (h0 : Low D Q G s0 lo0) (h1 : High D Q G s1 hi1) (h2 : High D Q G s2 hi2) (h3 : Low D Q G s3 lo3)
    {s : ℝ} (hs : s ∈ Icc s1 s2) {u : E} (hu : (s, u) ∈ D) :
    let l1 := line s0 (lo0 - G s0) s1 (hi1 - G s1)
    let l2 := line s3 (lo3 - G s3) s2 (hi2 - G s2)
    Q (s, u) ≤ min (l1 s) (l2 s) ∧ (ConvexOn ℝ (Icc s1 s2) G →
      (∀ z ∈ Icc s1 s2, l1 z = l2 z → Q (s, u) + G s ≤ max (max (min (l1 s1) (l2 s1) + G s1) (min (l1 s2) (l2 s2) + G s2)) (l1 z + G z)) ∧
        ((¬∃ z ∈ Icc s1 s2, l1 z = l2 z) → Q (s, u) + G s ≤ max (min (l1 s1) (l2 s1) + G s1) (min (l1 s2) (l2 s2) + G s2))) := by
  intro l1 l2
  have b1 : Q (s, u) ≤ l1 s := below_line hQ h0 h1 hu (.inl ⟨h01, hs.1⟩)
  have b2 : Q (s, u) ≤ l2 s := below_line hQ h3 h2 hu (.inr ⟨hs.2, h23⟩)
  have b := le_min b1 b2
  refine ⟨b, fun hG => ?_⟩
  obtain ⟨c0, c1, e1⟩ : ∃ c0 c1, ∀ x, l1 x = c0 + c1 * x := ⟨lo0 - G s0 - (hi1 - G s1 - (lo0 - G s0)) / (s1 - s0) * s0, (hi1 - G s1 - (lo0 - G s0)) / (s1 - s0), fun x => by simp only [l1, line]; ring⟩
  obtain ⟨d0, d1, e2⟩ : ∃ d0 d1, ∀ x, l2 x = d0 + d1 * x := ⟨lo3 - G s3 - (hi2 - G s2 - (lo3 - G s3)) / (s2 - s3) * s3, (hi2 - G s2 - (lo3 - G s3)) / (s2 - s3), fun x => by simp only [l2, line]; ring⟩
  constructor
  · intro z hz hzz
    have := three_numbers hG hs hz (c0 := c0) (c1 := c1) (d0 := d0) (d1 := d1) (by rw [← e1, ← e2]; exact hzz)
    simp only [← e1, ← e2] at this
    linarith
  · intro hno
    -- one line is the lower one on the whole gap
    have cont : Continuous fun x => l1 x - l2 x := by simp only [e1, e2]; fun_prop
    have hle : s1 ≤ s2 := h12.le
    have side : (∀ x ∈ Icc s1 s2, l1 x ≤ l2 x) ∨ ∀ x ∈ Icc s1 s2, l2 x ≤ l1 x := by
      by_contra hc
      push Not at hc
      obtain ⟨⟨x, hx, hx1⟩, y, hy, hy1⟩ := hc
      have : (0 : ℝ) ∈ (fun x => l1 x - l2 x) '' uIcc y x := intermediate_value_uIcc cont.continuousOn (Icc_subset_uIcc ⟨by linarith, by linarith⟩)
      obtain ⟨z, hz, hz0⟩ := this
      exact hno ⟨z, (uIcc_subset_Icc hy hx) hz, sub_eq_zero.1 hz0⟩
    have a1 : s1 ∈ Icc s1 s2 := left_mem_Icc.2 hle
    have a2 : s2 ∈ Icc s1 s2 := right_mem_Icc.2 hle
    rcases side with h | h
    · have := three_numbers hG hs a1 (c0 := c0) (c1 := c1) (d0 := c0) (d1 := c1) rfl
      simp only [← e1, min_self] at this
      rw [min_eq_left (h s1 a1), min_eq_left (h s2 a2)]
      refine le_trans (by linarith) (this.trans (max_le le_rfl (le_max_left _ _)))
    · have := three_numbers hG hs a1 (c0 := d0) (c1 := d1) (d0 := d0) (d1 := d1) rfl
      simp only [← e2, min_self] at this
      rw [min_eq_right (h s1 a1), min_eq_right (h s2 a2)]
      refine le_trans (by linarith) (this.trans (max_le le_rfl (le_max_left _ _)))

/-- **Theorem 10 (b)** of gamma_beta_gompertz.rst: if the best over the rest is at most `ε` above the fit on every gap, and below the fit before the first number and beyond the last, nothing is more than `ε` above the fit. -/
theorem ceiling_everywhere {L : ℝ × E → ℝ} {c ε : ℝ} (hε : 0 ≤ ε) {I : Set ℝ} {κ : Type*} {gap : κ → Set ℝ} {a b : ℝ} (hI : ∀ s ∈ I, s ∈ Icc a b → ∃ k, s ∈ gap k) (hgap : ∀ k, ∀ s ∈ gap k, ∀ u, (s, u) ∈ D → L (s, u) ≤ c + ε)
    (hbefore : ∀ s ∈ I, s < a → ∀ u, (s, u) ∈ D → L (s, u) < c) (hafter : ∀ s ∈ I, b < s → ∀ u, (s, u) ∈ D → L (s, u) < c) (hD : ∀ x ∈ D, x.1 ∈ I) : ∀ x ∈ D, L x ≤ c + ε := by
  rintro ⟨s, u⟩ hx
  have hs := hD _ hx
  rcases lt_or_ge s a with h | h
  · linarith [hbefore s hs h u hx]
  rcases lt_or_ge b s with h' | h'
  · linarith [hafter s hs h' u hx]
  obtain ⟨k, hk⟩ := hI s hs ⟨h, h'⟩
  exact hgap k s hk u hx

end Lines

/-! ## There is a best point -/

section Best

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- The best of `L` over the rest `u` at `s`: the page's `P(s)` (and `q(s)` for `Q`). -/
noncomputable def best {E : Type*} (D : Set (ℝ × E)) (L : ℝ × E → ℝ) (s : ℝ) : ℝ := sSup ((fun u => L (s, u)) '' {u | (s, u) ∈ D})

/-- What `Low` and `High` say of the best over the rest. -/
theorem low_high {E : Type*} {D : Set (ℝ × E)} {Q : ℝ × E → ℝ} {G : ℝ → ℝ} {s : ℝ} (hne : ∃ u, (s, u) ∈ D) (hb : BddAbove ((fun u => Q (s, u) + G s) '' {u | (s, u) ∈ D})) (v : ℝ) :
    (Low D Q G s v ↔ v ≤ best D (fun x => Q x + G x.1) s) ∧ (High D Q G s v ↔ best D (fun x => Q x + G x.1) s ≤ v) := by
  have ne : ((fun u => Q (s, u) + G s) '' {u | (s, u) ∈ D}).Nonempty := by obtain ⟨u, hu⟩ := hne; exact ⟨_, u, hu, rfl⟩
  constructor
  · constructor
    · intro h
      refine le_of_forall_pos_le_add fun η hη => ?_
      obtain ⟨u, hu, hlt⟩ := h η hη
      have := le_csSup hb ⟨u, hu, rfl⟩
      simp only at this; simp only [best]; linarith
    · intro h η hη
      obtain ⟨_, ⟨u, hu, rfl⟩, hlt⟩ := exists_lt_of_lt_csSup ne (show v - η < _ from lt_of_lt_of_le (by linarith) h)
      exact ⟨u, hu, hlt⟩
  · constructor
    · intro h
      refine csSup_le ne ?_
      rintro _ ⟨u, hu, rfl⟩; exact h u hu
    · intro h u hu
      exact (le_csSup hb ⟨u, hu, rfl⟩).trans h

/-- **Theorem 10 (a)** of gamma_beta_gompertz.rst, its first sentence: the best of a concave `Q` over the rest is concave in the number `s`. -/
theorem best_concave {E : Type*} [AddCommGroup E] [Module ℝ E] {D : Set (ℝ × E)} {Q : ℝ × E → ℝ} (hQ : ConcaveOn ℝ D Q) (hb : ∀ s, BddAbove ((fun u => Q (s, u)) '' {u | (s, u) ∈ D})) : ConcaveOn ℝ (Prod.fst '' D) (best D Q) := by
  refine ⟨hQ.1.linear_image (LinearMap.fst ℝ ℝ E), ?_⟩
  rintro _ ⟨⟨s, u0⟩, h0, rfl⟩ _ ⟨⟨t, v0⟩, h0', rfl⟩ a b ha hb' hab
  simp only
  refine le_of_forall_pos_le_add fun η hη => ?_
  obtain ⟨_, ⟨u, hu, rfl⟩, h1⟩ := exists_lt_of_lt_csSup (⟨_, u0, h0, rfl⟩ : ((fun u => Q (s, u)) '' {u | (s, u) ∈ D}).Nonempty) (sub_lt_self _ hη)
  obtain ⟨_, ⟨v, hv, rfl⟩, h2⟩ := exists_lt_of_lt_csSup (⟨_, v0, h0', rfl⟩ : ((fun u => Q (t, u)) '' {u | (t, u) ∈ D}).Nonempty) (sub_lt_self _ hη)
  have h3 := hQ.2 hu hv ha hb' hab
  have h4 : Q (a • (s, u) + b • (t, v)) ≤ best D Q (a • s + b • t) := le_csSup (hb _) ⟨a • u + b • v, by simpa using hQ.1 hu hv ha hb' hab, by simp⟩
  have h5 := mul_le_mul_of_nonneg_left h1.le ha
  have h6 := mul_le_mul_of_nonneg_left h2.le hb'
  simp only [smul_eq_mul, best] at *
  have h7 : a * η + b * η = η := by rw [← add_mul, hab, one_mul]
  linarith

/-- **Theorem 10 (c)** of gamma_beta_gompertz.rst. `L = Q + G` for `s` in a closed and bounded range, with `Q` concave and `G` continuous. `D` holds the points at which `L` is not minus infinity, and `L` is continuous as a function that may be: the points of the range at which it is at least any number
are a closed set. The rest `u` is bounded over the range, or at one number `s₀` of it `L` goes to minus infinity as `u` leaves every bounded set (and is not so everywhere there). If the points beyond the range are below the fit, there is a best point. -/
theorem ceiling_best [FiniteDimensional ℝ E] {D : Set (ℝ × E)} {a b : ℝ} {L Q : ℝ × E → ℝ} {G : ℝ → ℝ} (hQ : ConcaveOn ℝ {x ∈ D | x.1 ∈ Icc a b} Q) (cG : ContinuousOn G (Icc a b)) (hL : ∀ x ∈ D, x.1 ∈ Icc a b → L x = Q x + G x.1)
    (hclosed : ∀ v, IsClosed {x ∈ D | x.1 ∈ Icc a b ∧ v ≤ L x})
    (hfall : (∃ R, ∀ x ∈ D, x.1 ∈ Icc a b → ‖x.2‖ ≤ R) ∨ ∃ s0 ∈ Icc a b, (∃ u0, (s0, u0) ∈ D) ∧ ∀ v, ∃ R, ∀ u, (s0, u) ∈ D → v ≤ L (s0, u) → ‖u‖ ≤ R)
    {x0 : ℝ × E} (hx0 : x0 ∈ D) (hout : ∀ x ∈ D, x.1 ∉ Icc a b → L x < L x0) : ∃ x ∈ D, ∀ y ∈ D, L y ≤ L x := by
  have hx0' : x0.1 ∈ Icc a b := by by_contra h; exact lt_irrefl _ (hout x0 hx0 h)
  -- the points as good as the fit are bounded
  obtain ⟨R, hR⟩ : ∃ R, ∀ x ∈ D, x.1 ∈ Icc a b → L x0 ≤ L x → ‖x.2‖ ≤ R := by
    rcases hfall with ⟨R, hR⟩ | ⟨s0, hs0, ⟨u0, hu0⟩, hf⟩
    · exact ⟨R, fun x h1 h2 _ => hR x h1 h2⟩
    by_contra hno
    push Not at hno
    choose x hxD hs hu hbig using fun j : ℕ => hno (j + 1 + ‖u0‖)
    obtain ⟨B, hB⟩ := isCompact_Icc.exists_bound_of_continuousOn cG
    set m := min (L x0 - B) (Q (s0, u0)) with hm
    have far : ∀ j : ℕ, (j : ℝ) + 1 < ‖(x j).2 - u0‖ := fun j => by have := norm_sub_norm_le (x j).2 u0; linarith [hbig j]
    have big : Tendsto (fun j => ‖(x j).2 - u0‖) atTop atTop := tendsto_atTop_mono (fun j => (far j).le) (tendsto_atTop_add_const_right _ 1 tendsto_natCast_atTop_atTop)
    have npos : ∀ j, 0 < ‖(x j).2 - u0‖ := fun j => lt_trans (by positivity) (far j)
    have unit : ∀ j, ‖(x j).2 - u0‖⁻¹ • ((x j).2 - u0) ∈ Metric.sphere (0 : E) 1 := fun j => by
      rw [mem_sphere_zero_iff_norm, norm_smul, norm_inv, norm_norm, inv_mul_cancel₀ (npos j).ne']
    obtain ⟨d, hd, φ, hφ, lim⟩ := (isCompact_sphere (0 : E) 1).tendsto_subseq unit
    have hd1 : ‖d‖ = 1 := mem_sphere_zero_iff_norm.1 hd
    -- at every distance on the way `d`, `L` is not low
    have way : ∀ ρ : ℝ, 0 < ρ → (s0, u0 + ρ • d) ∈ D ∧ m - B ≤ L (s0, u0 + ρ • d) := fun ρ hρ => by
      set t : ℕ → ℝ := fun j => ρ * ‖(x (φ j)).2 - u0‖⁻¹ with ht
      have t0 : Tendsto t atTop (𝓝 0) := by
        have h1 : Tendsto (fun j => ‖(x (φ j)).2 - u0‖⁻¹) atTop (𝓝 0) := tendsto_inv_atTop_zero.comp (big.comp hφ.tendsto_atTop)
        simpa [ht] using h1.const_mul ρ
      have pt : Tendsto (fun j => (1 - t j) • (s0, u0) + t j • x (φ j)) atTop (𝓝 (s0, u0 + ρ • d)) := by
        have h1 : Tendsto (fun j => (1 - t j) * s0 + t j * (x (φ j)).1) atTop (𝓝 s0) := by
          obtain ⟨M, hM⟩ : ∃ M, ∀ j, |(x (φ j)).1| ≤ M := ⟨max |a| |b|, fun j => abs_le_max_abs_abs (hs _).1 (hs _).2⟩
          have h2 : Tendsto (fun j => t j * (x (φ j)).1) atTop (𝓝 0) := by
            refine squeeze_zero_norm (fun j => ?_) (by simpa using (t0.abs.mul_const M))
            rw [Real.norm_eq_abs, abs_mul]; exact mul_le_mul_of_nonneg_left (hM j) (abs_nonneg _)
          simpa using ((t0.const_sub 1).mul_const s0).add h2
        have h3 : Tendsto (fun j => u0 + t j • ((x (φ j)).2 - u0)) atTop (𝓝 (u0 + ρ • d)) := by
          refine tendsto_const_nhds.add ((lim.const_smul ρ).congr fun j => ?_)
          simp only [Function.comp, ht, smul_smul]
        refine (h1.prodMk_nhds h3).congr fun j => ?_
        ext1
        · simp
        · simp only [Prod.snd_add, Prod.smul_snd]; module
      have inn : ∀ᶠ j in atTop, (1 - t j) • (s0, u0) + t j • x (φ j) ∈ {y ∈ D | y.1 ∈ Icc a b ∧ m - B ≤ L y} := by
        filter_upwards [t0.eventually (gt_mem_nhds one_pos)] with j hj
        have tp : 0 ≤ t j := by simp only [ht]; positivity
        have h1 : (s0, u0) ∈ {x ∈ D | x.1 ∈ Icc a b} := ⟨hu0, hs0⟩
        have h2 : x (φ j) ∈ {x ∈ D | x.1 ∈ Icc a b} := ⟨hxD _, hs _⟩
        have h0 := hQ.1 h1 h2 (by linarith : 0 ≤ 1 - t j) tp (by ring)
        have h3 := hQ.2 h1 h2 (by linarith : 0 ≤ 1 - t j) tp (by ring)
        refine ⟨h0.1, h0.2, ?_⟩
        rw [hL _ h0.1 h0.2]
        have h4 := hu (φ j)
        rw [hL _ h2.1 h2.2] at h4
        have h5 := (le_abs_self _).trans (hB _ (hs (φ j)))
        have h8 := (neg_abs_le _).trans' (neg_le_neg (hB _ h0.2))
        have h6 : m ≤ Q (x (φ j)) := (min_le_left _ _).trans (by linarith)
        have h7 : m ≤ Q (s0, u0) := min_le_right _ _
        simp only [smul_eq_mul] at h3
        nlinarith
      have := (hclosed (m - B)).mem_of_tendsto pt inn
      exact ⟨this.1, this.2.2⟩
    obtain ⟨R, hR⟩ := hf (m - B)
    obtain ⟨h1, h2⟩ := way (|R| + ‖u0‖ + 1) (by positivity)
    have h3 := hR _ h1 h2
    have h4 := norm_sub_norm_le ((|R| + ‖u0‖ + 1) • d) (-u0)
    rw [norm_smul, hd1, mul_one, norm_neg, Real.norm_of_nonneg (by positivity), sub_neg_eq_add, add_comm _ u0] at h4
    linarith [le_abs_self R]
  have hK : IsCompact {x ∈ D | x.1 ∈ Icc a b ∧ L x0 ≤ L x} :=
    (isCompact_Icc.prod (isCompact_closedBall (0 : E) R)).of_isClosed_subset (hclosed _) fun x hx => ⟨hx.2.1, mem_closedBall_zero_iff.2 (hR x hx.1 hx.2.1 hx.2.2)⟩
  have usc : UpperSemicontinuousOn L {x ∈ D | x.1 ∈ Icc a b ∧ L x0 ≤ L x} := by
    intro x hx v hv
    have h1 : x ∉ {x ∈ D | x.1 ∈ Icc a b ∧ v ≤ L x} := fun h => absurd h.2.2 (not_le.2 hv)
    filter_upwards [mem_nhdsWithin_of_mem_nhds ((hclosed v).isOpen_compl.mem_nhds h1), self_mem_nhdsWithin] with y hy hy'
    by_contra hc
    exact hy ⟨hy'.1, hy'.2.1, not_lt.1 hc⟩
  obtain ⟨x, hx, hm⟩ := usc.exists_isMaxOn (⟨x0, hx0, hx0', le_rfl⟩ : {x ∈ D | x.1 ∈ Icc a b ∧ L x0 ≤ L x}.Nonempty) hK
  refine ⟨x, hx.1, fun y hy => ?_⟩
  by_cases h : L x0 ≤ L y
  · refine hm ⟨hy, ?_, h⟩
    by_contra hc; exact absurd (hout y hy hc) (not_lt.2 h)
  · exact (not_le.1 h).le.trans hx.2.2

end Best

end Surpyval.GammaBetaGompertzCeiling

#print axioms Surpyval.GammaBetaGompertzCeiling.ceiling_between
#print axioms Surpyval.GammaBetaGompertzCeiling.ceiling_everywhere
#print axioms Surpyval.GammaBetaGompertzCeiling.ceiling_best
#print axioms Surpyval.GammaBetaGompertzCeiling.best_concave
#print axioms Surpyval.GammaBetaGompertzCeiling.low_high
