import SurpyvalProofs.MeasureOffsetCeiling

/-!
# The product of spacings of a Weibull with an offset: the best answer, proven piece by piece

What follows Theorem 13 of `docs/proofs/other_measures.rst`: "the number". The ceiling of a piece of offsets (`MeasureOffsetCeiling.lean`) is concave, and a push that is not below 0 at the
members of the piece may be added (`push_concave`, `push_nonneg`). Its slopes at a few points of which 0 is a mix then give one number that no member of the piece is above (`planes_bound`,
`piece_bound`). Pieces that cover all the offsets before `t0` bound every member (`offset_spacings_by_pieces`), and with a fit that is no worse than the best limit law there is a best answer,
which the fit is within that number of (`offset_spacings_best_by_pieces`).

`member_is` and `is_member`: with a middle age `m` that is not before `t0`, each offset before `t0` is one `s = 1 / (m - offset)`; `limit_law_is`: at `s = 0` the chart has the Gumbels.
-/

open Real Set Filter Topology

namespace Surpyval.MeasureOffset

variable {rows : List OffsetRow} {t0 m l h s a b : ℝ}

/-! ## The offsets by the middle age -/

/-- At `(a, b)`, `b > 0`, and `s > 0` with `m - 1 / s` before `t0`, the far chart around `m` has the log-likelihood of the Weibull with the offset `m - 1 / s`. -/
theorem member_is (H : OffsetData rows t0) (hs : 0 < s) (hb : 0 < b) (h0 : 0 < 1 + s * (t0 - m)) :
    farLogLik rows m s a b = offsetLogLik rows (m - 1 / s) (farScale s a b) (b / s) := by
  have hg : m - 1 / s < t0 := by
    have e : 1 + s * (t0 - m) = s * (t0 - (m - 1 / s)) := by field_simp; ring
    rw [e] at h0
    linarith [(pos_iff_pos_of_mul_pos h0).mp hs]
  unfold farLogLik offsetLogLik lawLogLik
  congr 1
  refine List.map_congr_left fun row hrow => ?_
  rw [offset_value (H.legal row hrow) (H.noEnd row hrow) (H.after hg row hrow) (farScale_pos hs a b) (by positivity)]
  refine value_congr (fun x e => farHaz_is hs hb ?_) fun t => ?_
  · have k := H.first row hrow
    rw [OffsetRow.knownBy, e] at k
    exact later_ahead hs.le (WithTop.coe_le_coe.mp k) h0
  · rw [funext (farCum_is (x1 := m) (a := a) hs hb)]

/-- And each Weibull with an offset before `t0` is met there. -/
theorem is_member (H : OffsetData rows t0) (hm : t0 ≤ m) {gamma alpha beta : ℝ} (hg : gamma < t0) (ha : 0 < alpha) (hb : 0 < beta) :
    ∃ s a b, 0 < s ∧ 0 < 1 + s * (t0 - m) ∧ 0 < b ∧ offsetLogLik rows gamma alpha beta = farLogLik rows m s a b := by
  have hd : 0 < m - gamma := by linarith
  have hs : 0 < 1 / (m - gamma) := one_div_pos.mpr hd
  have h0 : 0 < 1 + 1 / (m - gamma) * (t0 - m) := by
    have : 1 + 1 / (m - gamma) * (t0 - m) = (t0 - gamma) / (m - gamma) := by field_simp; ring
    rw [this]; exact div_pos (by linarith) hd
  refine ⟨1 / (m - gamma), -(beta * log (1 / (m - gamma) * alpha)), beta * (1 / (m - gamma)), hs, h0, by positivity, ?_⟩
  set s := 1 / (m - gamma) with hs'
  rw [member_is H hs (by positivity) h0]
  have e : farScale s (-(beta * log (s * alpha))) (beta * s) = alpha := by
    unfold farScale
    rw [show -(s * -(beta * log (s * alpha)) / (beta * s)) = log (s * alpha) by field_simp, exp_log (by positivity)]
    field_simp
  rw [e, mul_div_cancel_right₀ _ hs.ne', hs', one_div_one_div, sub_sub_cancel]

/-- At `s = 0` the chart around `m` has the Gumbels. -/
theorem limit_law_is (H : OffsetData rows t0) (hb : 0 < b) : farLogLik rows m 0 a b = lawLogLik rows (gumbel (m - a / b) (1 / b)) := by
  unfold farLogLik lawLogLik
  congr 1
  refine List.map_congr_left fun row hrow => ?_
  have e : ∀ t, a + b * (t - m) = (t - (m - a / b)) / (1 / b) := fun t => by field_simp; ring
  rw [gumbel_value (H.legal row hrow) (H.noEnd row hrow) (by positivity)]
  refine value_congr (fun x _ => ?_) fun t => ?_
  · unfold farHaz farAge
    simp only [ite_true, zero_mul, add_zero, log_one, sub_zero]
    rw [← e, one_div, log_inv]; ring
  · congr 1; funext t
    unfold farCum farAge
    simp only [ite_true, zero_mul, add_zero, zero_lt_one]
    rw [e]

theorem is_limit_law (H : OffsetData rows t0) {mu sigma : ℝ} (hσ : 0 < sigma) : lawLogLik rows (gumbel mu sigma) = farLogLik rows m 0 ((m - mu) / sigma) (1 / sigma) := by
  rw [limit_law_is H (by positivity)]
  congr 2
  · field_simp; ring
  · field_simp

/-! ## The push -/

/-- What is added to the ceiling: `κ0 t + κ1 (b - t) + κ2 t (b - t) / b`. -/
noncomputable def push (κ0 κ1 κ2 : ℝ) (v : ℝ × ℝ × ℝ) : ℝ := κ0 * v.2.2 + κ1 * (v.2.1 - v.2.2) + κ2 * (v.2.2 * (v.2.1 - v.2.2) / v.2.1)

lemma push_nonneg {κ0 κ1 κ2 : ℝ} (h0 : 0 ≤ κ0) (h1 : 0 ≤ κ1) (h2 : 0 ≤ κ2) {v : ℝ × ℝ × ℝ} (hb : 0 < v.2.1) (ht : 0 ≤ v.2.2) (htb : v.2.2 ≤ v.2.1) : 0 ≤ push κ0 κ1 κ2 v := by
  unfold push
  have := sub_nonneg.mpr htb
  positivity

lemma push_concave {κ0 κ1 κ2 : ℝ} (h2 : 0 ≤ κ2) : ConcaveOn ℝ {v : ℝ × ℝ × ℝ | 0 < v.2.1} (push κ0 κ1 κ2) := by
  have c1 : Convex ℝ {v : ℝ × ℝ × ℝ | 0 < v.2.1} := convex_halfSpace_gt (f := fun v : ℝ × ℝ × ℝ => v.2.1) (IsLinearMap.mk (fun _ _ => rfl) fun _ _ => rfl) 0
  refine ⟨c1, fun p hp q hq α β hα hβ hαβ => ?_⟩
  have hp : 0 < p.2.1 := hp
  have hq : 0 < q.2.1 := hq
  have hm : 0 < α * p.2.1 + β * q.2.1 := c1 hp hq hα hβ hαβ
  have key : (α * p.2.2 + β * q.2.2) ^ 2 / (α * p.2.1 + β * q.2.1) ≤ α * (p.2.2 ^ 2 / p.2.1) + β * (q.2.2 ^ 2 / q.2.1) := by
    have e : α * (p.2.2 ^ 2 / p.2.1) + β * (q.2.2 ^ 2 / q.2.1) - (α * p.2.2 + β * q.2.2) ^ 2 / (α * p.2.1 + β * q.2.1) =
        α * β * (p.2.2 * q.2.1 - q.2.2 * p.2.1) ^ 2 / (p.2.1 * q.2.1 * (α * p.2.1 + β * q.2.1)) := by
      have := hp.ne'; have := hq.ne'; have := hm.ne'
      field_simp; ring
    have : 0 ≤ α * β * (p.2.2 * q.2.1 - q.2.2 * p.2.1) ^ 2 / (p.2.1 * q.2.1 * (α * p.2.1 + β * q.2.1)) := by positivity
    linarith
  have split : ∀ t b : ℝ, 0 < b → t * (b - t) / b = t - t ^ 2 / b := fun t b hb => by field_simp
  simp only [push, Prod.snd_add, Prod.smul_snd, Prod.fst_add, Prod.smul_fst, smul_eq_mul]
  rw [split _ _ hp, split _ _ hq, split _ _ hm]
  have := mul_le_mul_of_nonneg_left key h2
  linarith

/-! ## One number for a piece -/

section Planes

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- A concave function lies below its tangent plane at a point of its set, also at one of the edge, where the slope is taken into the set. -/
lemma below_plane_in {D : Set E} {f : E → ℝ} (hf : ConcaveOn ℝ D f) {x y : E} (hx : x ∈ D) (hy : y ∈ D) {G : E →L[ℝ] ℝ} (hg : HasFDerivWithinAt f G D x) : f y ≤ f x + G (y - x) := by
  have maps : MapsTo (fun t : ℝ => x + t • (y - x)) (Icc 0 1) D := fun t ht => by
    have := hf.1 hx hy (sub_nonneg.mpr ht.2) ht.1 (by ring)
    have e : (1 - t) • x + t • y = x + t • (y - x) := by module
    rwa [e] at this
  have d1 : HasDerivWithinAt (fun t : ℝ => x + t • (y - x)) (y - x) (Icc 0 1) 0 := by
    simpa using (((hasDerivAt_id (0 : ℝ)).smul_const (y - x)).const_add x).hasDerivWithinAt
  have hg' : HasFDerivWithinAt f G D (x + (0 : ℝ) • (y - x)) := by simpa using hg
  have d2 : HasDerivWithinAt (fun t : ℝ => f (x + t • (y - x))) (G (y - x)) (Icc 0 1) 0 := hg'.comp_hasDerivWithinAt (0 : ℝ) d1 maps
  have d3 := hasDerivWithinAt_iff_tendsto_slope.mp d2
  have ev : ∀ᶠ t in 𝓝[Icc (0:ℝ) 1 \ {0}] 0, f y - f x ≤ slope (fun t : ℝ => f (x + t • (y - x))) 0 t := by
    filter_upwards [self_mem_nhdsWithin] with t ht
    have t0 : 0 < t := lt_of_le_of_ne ht.1.1 (Ne.symm ht.2)
    have := hf.2 hx hy (sub_nonneg.mpr ht.1.2) ht.1.1 (by ring)
    rw [show (1 - t) • x + t • y = x + t • (y - x) by module] at this
    simp only [smul_eq_mul] at this
    rw [slope_def_field, zero_smul, add_zero, sub_zero, le_div_iff₀ t0]
    linarith
  have ne : (𝓝[Icc (0:ℝ) 1 \ {0}] 0).NeBot := by
    have e : Icc (0:ℝ) 1 \ {0} = Ioc 0 1 := by ext t; simp only [Set.mem_sdiff, mem_Icc, mem_singleton_iff, mem_Ioc]; exact ⟨fun h => ⟨lt_of_le_of_ne h.1.1 (Ne.symm h.2), h.1.2⟩, fun h => ⟨⟨h.1.le, h.2⟩, h.1.ne'⟩⟩
    rw [e, nhdsWithin_Ioc_eq_nhdsGT one_pos]; infer_instance
  linarith [ge_of_tendsto d3 ev]

/-- Planes at a few points whose slopes have a mix that is 0 bound a concave function by one number. -/
theorem planes_bound {ι : Type*} [Fintype ι] {D : Set E} {f : E → ℝ} (hf : ConcaveOn ℝ D f) {θ : ι → E} {G : ι → E →L[ℝ] ℝ} (hθ : ∀ j, θ j ∈ D) (hG : ∀ j, HasFDerivWithinAt f (G j) D (θ j))
    {c : ι → ℝ} (hc : ∀ j, 0 ≤ c j) (hc1 : ∑ j, c j = 1) (h0 : ∑ j, c j • G j = 0) {x : E} (hx : x ∈ D) : f x ≤ ∑ j, c j * (f (θ j) - G j (θ j)) := by
  have h1 : ∑ j, c j * G j x = 0 := by
    have := congrArg (fun L : E →L[ℝ] ℝ => L x) h0
    simpa using this
  calc f x = ∑ j, c j * f x := by rw [← Finset.sum_mul, hc1, one_mul]
    _ ≤ ∑ j, c j * (f (θ j) + G j (x - θ j)) := Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (below_plane_in hf (hθ j) hx (hG j)) (hc j)
    _ = ∑ j, c j * (f (θ j) - G j (θ j)) + ∑ j, c j * G j x := by
        rw [← Finset.sum_add_distrib]
        exact Finset.sum_congr rfl fun j _ => by rw [map_sub]; ring
    _ = _ := by rw [h1, add_zero]

end Planes

/-- No member with its `s` in the piece `[l, h]` and its offset before `t0` has a log-likelihood above `N`. -/
def Settles (rows : List OffsetRow) (t0 m l h N : ℝ) : Prop := ∀ s ∈ Icc l h, 0 < s → 0 < 1 + s * (t0 - m) → ∀ a b, 0 < b → farLogLik rows m s a b ≤ N

/-- **The number of a piece.** With the ceiling and a push, and planes at a few points of the region whose slopes have a mix that is 0. -/
theorem piece_bound {ways : List (OffsetRow × Way)} (e : ways.map Prod.fst = rows) (H : Held rows t0) (hl : 0 ≤ l) (hlh : l ≤ h) (F : ∀ k ∈ ways, Fits m h k.1 k.2)
    {κ0 κ1 κ2 : ℝ} (h0 : 0 ≤ κ0) (h1 : 0 ≤ κ1) (h2 : 0 ≤ κ2) {ι : Type*} [Fintype ι] {θ : ι → ℝ × ℝ × ℝ} {G : ι → (ℝ × ℝ × ℝ) →L[ℝ] ℝ} (hθ : ∀ j, θ j ∈ Region m l h ways)
    (hG : ∀ j, HasFDerivWithinAt (fun v => ceiling m l h ways v + push κ0 κ1 κ2 v) (G j) (Region m l h ways) (θ j)) {c : ι → ℝ} (hc : ∀ j, 0 ≤ c j) (hc1 : ∑ j, c j = 1)
    (hc0 : ∑ j, c j • G j = 0) : Settles rows t0 m l h (∑ j, c j * (ceiling m l h ways (θ j) + push κ0 κ1 κ2 (θ j) - G j (θ j))) := by
  have mem : ∀ k ∈ ways, k.1 ∈ rows := fun k hk => e ▸ List.mem_map_of_mem hk
  intro s hs _ hst a b hb
  obtain ⟨inside, below⟩ := ceiling_above (a := a) (fun k hk => ⟨H.data.legal _ (mem k hk), H.start _ (mem k hk)⟩) hl hs hb F (fun k hk => H.data.first _ (mem k hk)) hst
  rw [e] at below
  have conc : ConcaveOn ℝ (Region m l h ways) fun v => ceiling m l h ways v + push κ0 κ1 κ2 v :=
    (ceiling_concave (fun k hk => (H.data.legal _ (mem k hk)).1.le) hl hlh F).add ((push_concave h2).subset (fun v hv => hv.1.1) (region_convex ways))
  have r := along_range hs hb
  have p := push_nonneg h0 h1 h2 (v := (a, b, along l h s b)) hb r.1 r.2
  have := planes_bound conc hθ hG hc hc1 hc0 inside
  linarith

/-! ## All the pieces -/

/-- The pieces, each with its number, cover all the offsets before `t0`. -/
def Covers (t0 m : ℝ) (pieces : List (ℝ × ℝ × ℝ)) : Prop := ∀ s, 0 < s → 0 < 1 + s * (t0 - m) → ∃ k ∈ pieces, s ∈ Icc k.1 k.2.1

/-- With pieces that cover all the offsets before `t0`, no Weibull with such an offset has a product of spacings whose log is above the highest of their numbers. -/
theorem offset_spacings_by_pieces {data : List OffsetRow} (h : PlainRows data) (F : FirstKnown data t0) (hm : t0 ≤ m) {pieces : List (ℝ × ℝ × ℝ)} (C : Covers t0 m pieces)
    (S : ∀ k ∈ pieces, Settles (madeRows data) t0 m k.1 k.2.1 k.2.2) {N : ℝ} (top : ∀ k ∈ pieces, k.2.2 ≤ N) {g α β : ℝ} (hg : g < t0) (ha : 0 < α) (hb : 0 < β) :
    offsetSpacings data g α β ≤ N := by
  have H : OffsetData (madeRows data) t0 := ⟨fun row hr => (madeRows_legal h row hr).1, fun row hr => (madeRows_legal h row hr).2.2, (madeRows_first F).1⟩
  obtain ⟨s, a, b, hs, h0, hb', e⟩ := is_member H hm hg ha hb
  rw [offsetSpacings_is h, e]
  obtain ⟨k, hk, hsk⟩ := C s hs h0
  exact (S k hk s hsk hs h0 a b hb').trans (top k hk)

/-- **The best answer proven piece by piece.** With such pieces, and a fit whose measure is no lower than that of the best limit law, there is a best Weibull with an offset, and its log product of
spacings is above that of the fit by no more than `N` is. -/
theorem offset_spacings_best_by_pieces {data : List OffsetRow} (h : PlainRows data) (F : FirstKnown data t0) (T : ¬TiedFirst data t0) (B : BetweenLater data t0) (hm : t0 ≤ m)
    {pieces : List (ℝ × ℝ × ℝ)} (C : Covers t0 m pieces) (S : ∀ k ∈ pieces, Settles (madeRows data) t0 m k.1 k.2.1 k.2.2) {N : ℝ} (top : ∀ k ∈ pieces, k.2.2 ≤ N)
    {mu sigma : ℝ} (M : IsBestLimit data mu sigma) {g0 α0 β0 : ℝ} (hg : g0 < t0) (ha : 0 < α0) (hb : 0 < β0) (above : lawSpacings data (gumbel mu sigma) ≤ offsetSpacings data g0 α0 β0) :
    ∃ gamma alpha beta, IsBestOffsetSpacings data t0 gamma alpha beta ∧ offsetSpacings data gamma alpha beta - offsetSpacings data g0 α0 β0 ≤ N - offsetSpacings data g0 α0 β0 := by
  obtain ⟨g, α, β, best⟩ := (offset_spacings_best_iff h F T B M).mpr ⟨g0, α0, β0, ⟨hg, ha, hb⟩, above⟩
  exact ⟨g, α, β, best, sub_le_sub_right (offset_spacings_by_pieces h F hm C S top best.1.1 best.1.2.1 best.1.2.2) _⟩

/-- **A condition that is enough**, after Theorem 12: if the measure rises in `s` from the best limit law, with `(a, b)` held, there is a best Weibull with an offset. -/
theorem offset_spacings_best_of_slope {data : List OffsetRow} (h : PlainRows data) (F : FirstKnown data t0) (T : ¬TiedFirst data t0) (B : BetweenLater data t0) {mu sigma : ℝ}
    (M : IsBestLimit data mu sigma) {d : ℝ} (hd : HasDerivWithinAt (fun s => farLogLik (madeRows data) m s ((m - mu) / sigma) (1 / sigma)) d (Ici 0) 0) (pos : 0 < d) :
    ∃ gamma alpha beta, IsBestOffsetSpacings data t0 gamma alpha beta := by
  have H := madeRows_held h F T B
  have up := (hasDerivWithinAt_iff_tendsto_slope.mp hd).eventually (lt_mem_nhds pos)
  have set_is : Ici (0:ℝ) \ {0} = Ioi 0 := by ext t; simp only [Set.mem_sdiff, mem_Ici, mem_singleton_iff, mem_Ioi]; exact ⟨fun h => lt_of_le_of_ne h.1 (Ne.symm h.2), fun h => ⟨h.le, h.ne'⟩⟩
  rw [set_is] at up
  have c : ContinuousAt (fun s : ℝ => 1 + s * (t0 - m)) 0 := by fun_prop
  have near : ∀ᶠ s in 𝓝[>] (0:ℝ), 0 < 1 + s * (t0 - m) := (c.eventually (lt_mem_nhds (by simp))).filter_mono nhdsWithin_le_nhds
  obtain ⟨s, h1, h2, hs⟩ := (up.and (near.and self_mem_nhdsWithin)).exists
  have hs : 0 < s := hs
  rw [slope_def_field, sub_zero] at h1
  have h3 := (div_pos_iff_of_pos_right hs).mp h1
  have hb : 0 < 1 / sigma := one_div_pos.mpr M.1
  rw [← is_limit_law H.data M.1, member_is H.data hs hb h2, ← spacings_is_law_likelihood h, ← offsetSpacings_is h] at h3
  have hg : m - 1 / s < t0 := by
    have e : 1 + s * (t0 - m) = s * (t0 - (m - 1 / s)) := by field_simp; ring
    rw [e] at h2
    linarith [(pos_iff_pos_of_mul_pos h2).mp hs]
  exact (offset_spacings_best_iff h F T B M).mpr ⟨_, _, _, ⟨hg, farScale_pos hs _ _, div_pos hb hs⟩, (sub_pos.mp h3).le⟩

end Surpyval.MeasureOffset

#print axioms Surpyval.MeasureOffset.member_is
#print axioms Surpyval.MeasureOffset.is_member
#print axioms Surpyval.MeasureOffset.limit_law_is
#print axioms Surpyval.MeasureOffset.piece_bound
#print axioms Surpyval.MeasureOffset.offset_spacings_by_pieces
#print axioms Surpyval.MeasureOffset.offset_spacings_best_by_pieces
#print axioms Surpyval.MeasureOffset.offset_spacings_best_of_slope
