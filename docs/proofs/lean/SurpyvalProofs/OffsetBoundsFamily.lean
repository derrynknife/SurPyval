import SurpyvalProofs.OffsetsMixturesAnalytic
import SurpyvalProofs.OffsetsMixturesLogNormal

/-!
# The bounds of a model with an offset: the family, and what a bound is

`docs/proofs/offset_bounds.rst`, "The unknowns", Proposition 1 and "One number is left". `L` is any law of the first page (the
smallest extreme value for a Weibull, the normal for a LogNormal, the logistic for a LogLogistic): `f₀ = L.φ`, `F₀ = L.F`. A member is an
offset `γ` with `p = (b m, b)`, so that `z = b log (x - γ) - p.1 = b (log (x - γ) - m)`; the page's `a` is `-p.1`.
-/

open Set Filter Topology Real

namespace Surpyval.OffsetBoundsFamily

open FirstPageRows OffsetsMixturesNoBest OffsetsMixturesOffsetRows OffsetsMixturesLogNormal

/-! ## Proposition 1 -/

/-- What starts below `v` on a connected set and is never `v` stays below. -/
lemma stays_below {Θ α : Type*} [TopologicalSpace Θ] [LinearOrder α] [TopologicalSpace α] [OrderClosedTopology α] {S : Set Θ} (hS : IsPreconnected S)
    {f : Θ → α} (hf : ContinuousOn f S) {v : α} {θ₀ : Θ} (h0 : θ₀ ∈ S) (hv : f θ₀ < v) (hne : ∀ θ ∈ S, f θ ≠ v) : ∀ θ ∈ S, f θ < v := by
  intro θ hθ
  by_contra hcon
  obtain ⟨η, hη, e⟩ := (hS.image f hf).ordConnected.out (mem_image_of_mem f h0) (mem_image_of_mem f hθ) ⟨hv.le, not_lt.mp hcon⟩
  exact hne η hη e

variable {Θ α : Type*} [TopologicalSpace Θ] [LinearOrder α] [TopologicalSpace α] [OrderClosedTopology α]

/-- `C`: the piece of the region `R = {nll ≤ l}` that holds the estimate. -/
noncomputable def piece (M : Set Θ) (nll : Θ → ℝ) (l : ℝ) (est : Θ) : Set Θ := connectedComponentIn {θ ∈ M | nll θ ≤ l} est

/-- **Proposition 1** of offset_bounds.rst, with `γ₁ = -∞`: `M` are the members, `γ` their offset. If no member with the offset `γ₂`
and none before it with `ψ = v` is in the region, `ψ < v` on the whole piece, and `ψ θ` is reached if a path in the region leads there. So the
bound, the least upper bound of `ψ` on the piece, is between the two. (`ψ` may have values in any ordered line, as minus infinity for a time that the
offset is past.) -/
theorem bound_between_far {M : Set Θ} {nll γ : Θ → ℝ} {ψ : Θ → α} {l γ₂ : ℝ} {v : α} {est θ' : Θ} (hγ : ContinuousOn γ M)
    (hψ : ContinuousOn ψ {θ ∈ M | γ θ < γ₂}) (hM : est ∈ M) (he : nll est < l) (hin : γ est < γ₂) (hv : ψ est < v)
    (h1 : ∀ θ ∈ M, γ θ = γ₂ → l < nll θ) (h2 : ∀ θ ∈ M, γ θ < γ₂ → ψ θ = v → l < nll θ) (h3 : JoinedIn {θ ∈ M | nll θ ≤ l} est θ') :
    (∀ θ ∈ piece M nll l est, γ θ < γ₂ ∧ ψ θ < v) ∧ θ' ∈ piece M nll l est ∧
      ∀ B, IsLUB (ψ '' piece M nll l est) B → ψ θ' ≤ B ∧ B ≤ v := by
  have hR : est ∈ {θ ∈ M | nll θ ≤ l} := ⟨hM, he.le⟩
  have sub : piece M nll l est ⊆ {θ ∈ M | nll θ ≤ l} := connectedComponentIn_subset _ _
  have pre : IsPreconnected (piece M nll l est) := isPreconnected_connectedComponentIn
  have mem : est ∈ piece M nll l est := mem_connectedComponentIn hR
  have a := stays_below pre (hγ.mono fun θ h => (sub h).1) mem hin fun θ h e => absurd (sub h).2 (not_le.mpr (h1 θ (sub h).1 e))
  have b := stays_below pre (hψ.mono fun θ h => ⟨(sub h).1, a θ h⟩) mem hv fun θ h e => absurd (sub h).2 (not_le.mpr (h2 θ (sub h).1 (a θ h) e))
  have c : θ' ∈ piece M nll l est := by
    have hp := (isPreconnected_range h3.somePath.continuous)
    exact hp.subset_connectedComponentIn ⟨0, h3.somePath.source⟩ (range_subset_iff.mpr h3.somePath_mem) ⟨1, h3.somePath.target⟩
  exact ⟨fun θ h => ⟨a θ h, b θ h⟩, c, fun B hB => ⟨hB.1 (mem_image_of_mem ψ c), hB.2 (by rintro _ ⟨θ, h, rfl⟩; exact (b θ h).le)⟩⟩

/-- **Proposition 1** of offset_bounds.rst: the same between two offsets that no member of the region has. -/
theorem bound_between {M : Set Θ} {nll γ : Θ → ℝ} {ψ : Θ → α} {l γ₁ γ₂ : ℝ} {v : α} {est θ' : Θ} (hγ : ContinuousOn γ M)
    (hψ : ContinuousOn ψ {θ ∈ M | γ₁ < γ θ ∧ γ θ < γ₂}) (hM : est ∈ M) (he : nll est < l) (hin1 : γ₁ < γ est) (hin2 : γ est < γ₂) (hv : ψ est < v)
    (h1 : ∀ θ ∈ M, γ θ = γ₁ ∨ γ θ = γ₂ → l < nll θ) (h2 : ∀ θ ∈ M, γ₁ < γ θ → γ θ < γ₂ → ψ θ = v → l < nll θ)
    (h3 : JoinedIn {θ ∈ M | nll θ ≤ l} est θ') :
    (∀ θ ∈ piece M nll l est, γ₁ < γ θ ∧ γ θ < γ₂ ∧ ψ θ < v) ∧ θ' ∈ piece M nll l est ∧
      ∀ B, IsLUB (ψ '' piece M nll l est) B → ψ θ' ≤ B ∧ B ≤ v := by
  have hR : est ∈ {θ ∈ M | nll θ ≤ l} := ⟨hM, he.le⟩
  have sub : piece M nll l est ⊆ {θ ∈ M | nll θ ≤ l} := connectedComponentIn_subset _ _
  have pre : IsPreconnected (piece M nll l est) := isPreconnected_connectedComponentIn
  have mem : est ∈ piece M nll l est := mem_connectedComponentIn hR
  have a := stays_below pre (hγ.mono fun θ h => (sub h).1) mem hin2 fun θ h e => absurd (sub h).2 (not_le.mpr (h1 θ (sub h).1 (Or.inr e)))
  have a' := stays_below pre (hγ.mono fun θ h => (sub h).1).neg mem (neg_lt_neg hin1) fun θ h e =>
    absurd (sub h).2 (not_le.mpr (h1 θ (sub h).1 (Or.inl (neg_injective e))))
  have a1 (θ : Θ) (h : θ ∈ piece M nll l est) : γ₁ < γ θ := neg_lt_neg_iff.mp (a' θ h)
  have b := stays_below pre (hψ.mono fun θ h => ⟨(sub h).1, a1 θ h, a θ h⟩) mem hv fun θ h e =>
    absurd (sub h).2 (not_le.mpr (h2 θ (sub h).1 (a1 θ h) (a θ h) e))
  have c : θ' ∈ piece M nll l est := by
    have hp := (isPreconnected_range h3.somePath.continuous)
    exact hp.subset_connectedComponentIn ⟨0, h3.somePath.source⟩ (range_subset_iff.mpr h3.somePath_mem) ⟨1, h3.somePath.target⟩
  exact ⟨fun θ h => ⟨a1 θ h, a θ h, b θ h⟩, c, fun B hB => ⟨hB.1 (mem_image_of_mem ψ c), hB.2 (by rintro _ ⟨θ, h, rfl⟩; exact (b θ h).le)⟩⟩

/-- After Proposition 1: "if `ψ` is the offset itself, 2 is what 1 says of `v`, and the other side is not needed". -/
theorem offset_bound_between {M : Set Θ} {nll γ : Θ → ℝ} {l v : ℝ} {est θ' : Θ} (hγ : ContinuousOn γ M) (hM : est ∈ M) (he : nll est < l)
    (hv : γ est < v) (h1 : ∀ θ ∈ M, γ θ = v → l < nll θ) (h3 : JoinedIn {θ ∈ M | nll θ ≤ l} est θ') :
    ∀ B, IsLUB (γ '' piece M nll l est) B → γ θ' ≤ B ∧ B ≤ v :=
  (bound_between_far hγ (hγ.mono fun _ h => h.1) hM he hv hv h1 (fun θ h _ e => h1 θ h e) h3).2.2

/-- Before "What is to be shown": what a quantity takes on the piece is an interval. -/
theorem piece_interval {M : Set Θ} {nll : Θ → ℝ} {ψ : Θ → α} {l : ℝ} {est : Θ} (hψ : ContinuousOn ψ (piece M nll l est)) :
    (ψ '' piece M nll l est).OrdConnected := (isPreconnected_connectedComponentIn.image ψ hψ).ordConnected

/-! ## The family -/

variable {L : FirstPageLaw.Law} {rows : List OffRow}

/-- The offset is before every failure at a known time, every time by which a unit was found failed, and the first time of a unit that failed
between two. A unit still running can have any time. -/
def Before (γ : ℝ) (r : OffRow) : Prop :=
  match r.seen with
  | .failedAt x => γ < x
  | .running _ => True
  | .failedBy x => γ < x
  | .failedBetween x x' => γ < x ∧ x < x'

/-- Minus the log-likelihood. -/
noncomputable def nll (L : FirstPageLaw.Law) (rows : List OffRow) (γ : ℝ) (p : ℝ × ℝ) : ℝ := -OffsetsMixturesOffsetRows.total L rows γ p

/-- The standard value of the time `x` at the offset `γ`, the location `m` and the shape `b`. -/
noncomputable def stdAt (γ m b x : ℝ) : ℝ := b * (log (x - γ) - m)

/-- What a unit adds, as the page lists it. -/
noncomputable def adds (L : FirstPageLaw.Law) (r : OffRow) (γ m b : ℝ) : ℝ :=
  match r.seen with
  | .failedAt x => log (x - γ) - log b - log (L.φ (stdAt γ m b x))
  | .running x => if x ≤ γ then 0 else -log (1 - L.F (stdAt γ m b x))
  | .failedBy x => -log (L.F (stdAt γ m b x))
  | .failedBetween x x' => -log (L.F (stdAt γ m b x + b * (log (x' - γ) - log (x - γ))) - L.F (stdAt γ m b x))

/-- "The unknowns" of offset_bounds.rst: `L` is the sum of what the units add. -/
theorem nll_is {γ : ℝ} (hr : ∀ r ∈ rows, Before γ r) (m b : ℝ) : nll L rows γ (b * m, b) = (rows.map fun r => r.n * adds L r γ m b).sum := by
  have e (x : ℝ) : b * log (x - γ) - b * m = stdAt γ m b x := by unfold stdAt; ring
  unfold nll OffsetsMixturesOffsetRows.total
  have neg (f : OffRow → ℝ) : ∀ rows : List OffRow, -(rows.map f).sum = (rows.map fun r => -f r).sum := by
    intro rows
    induction rows with
    | nil => simp
    | cons r rs ih => simp only [List.map_cons, List.sum_cons, neg_add, ih]
  rw [neg]
  congr 1
  refine List.map_congr_left fun r h => ?_
  have hb := hr r h
  obtain ⟨seen, n⟩ := r
  cases seen with
  | failedAt x => simp only [rowVal, adds, e, FirstPageLaw.Law.φ, log_exp]; ring
  | running x =>
    simp only [rowVal, adds, byAge]
    rcases le_or_gt x γ with h | h
    · rw [ite_eq_left (sub_nonpos.mpr h), ite_eq_left h]; simp
    · rw [ite_eq_right (not_le.mpr (sub_pos.mpr h)), ite_eq_right (not_le.mpr h), e]; ring
  | failedBy x =>
    have h : γ < x := hb
    simp only [rowVal, adds, byAge_of_pos L (sub_pos.mpr h), e]; ring
  | failedBetween x x' =>
    have h : γ < x ∧ x < x' := hb
    have e2 : stdAt γ m b x + b * (log (x' - γ) - log (x - γ)) = stdAt γ m b x' := by unfold stdAt; ring
    simp only [rowVal, adds, byAge_of_pos L (sub_pos.mpr h.1), byAge_of_pos L (sub_pos.mpr (h.1.trans h.2)), e, e2]; ring

lemma row_at_offset {γ : ℝ} {r : OffRow} (h : Before γ r) (p : ℝ × ℝ) :
    rowVal L r γ p = ((rowAt γ r).map (TimeRow.value L p.1 p.2)).sum - ages γ r := by
  obtain ⟨seen, n⟩ := r
  cases seen with
  | failedAt x => simp only [rowVal, rowAt, ages, TimeRow.value, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]; ring
  | running x =>
    simp only [rowVal, rowAt, ages]
    split_ifs with h
    · simp [byAge, h]
    · simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, TimeRow.value, place_coe, place_top,
        FirstPageLaw.Law.chance, FirstPageLaw.Law.Fe_top, FirstPageLaw.Law.Fe_coe, byAge_of_pos L (not_le.mp h), add_zero, sub_zero]
  | failedBy x =>
    have h : γ < x := h
    simp only [rowVal, rowAt, ages, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, TimeRow.value, place_coe, place_bot,
      FirstPageLaw.Law.chance, FirstPageLaw.Law.Fe_bot, FirstPageLaw.Law.Fe_coe, byAge_of_pos L (sub_pos.mpr h), add_zero, sub_zero]
  | failedBetween x x' =>
    have h : γ < x ∧ x < x' := h
    simp only [rowVal, rowAt, ages, OffsetsMixturesLogNormal.logEnd, ite_eq_right (not_le.mpr (sub_pos.mpr h.1)), List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
      TimeRow.value, place_coe, FirstPageLaw.Law.chance, FirstPageLaw.Law.Fe_coe, byAge_of_pos L (sub_pos.mpr h.1),
      byAge_of_pos L (sub_pos.mpr (h.1.trans h.2)), add_zero, sub_zero]

lemma nll_ell {γ : ℝ} (hr : ∀ r ∈ rows, Before γ r) (p : ℝ × ℝ) : nll L rows γ p = -ell L (rowsAt γ rows) p + (rows.map (ages γ)).sum := by
  have key : OffsetsMixturesOffsetRows.total L rows γ p = ell L (rowsAt γ rows) p - (rows.map (ages γ)).sum := by
    unfold OffsetsMixturesOffsetRows.total ell rowsAt
    induction rows with
    | nil => simp
    | cons r rs ih =>
      have h1 := ih fun r' h => hr r' (by simp [h])
      have h2 := row_at_offset (L := L) (hr r (by simp)) p
      simp only [List.map_cons, List.sum_cons, List.flatMap_cons, List.map_append, List.sum_append]
      rw [h1, h2]; ring
  rw [nll, key]; ring

lemma legal_at {γ : ℝ} (hn : ∀ r ∈ rows, 0 < r.n) (hr : ∀ r ∈ rows, Before γ r) : ∀ row ∈ rowsAt γ rows, row.Legal := by
  intro row h
  obtain ⟨r, hrm, h⟩ := List.mem_flatMap.mp h
  have hn := hn r hrm
  have hf := hr r hrm
  obtain ⟨seen, n⟩ := r
  cases seen with
  | failedAt x => simp only [rowAt, List.mem_singleton] at h; subst h; exact ⟨hn, trivial⟩
  | running x =>
    simp only [rowAt] at h
    split_ifs at h with hx
    · simp at h
    · simp only [List.mem_singleton] at h; subst h
      exact ⟨hn, EReal.coe_lt_top _, by simp⟩
  | failedBy x =>
    simp only [rowAt, List.mem_singleton] at h; subst h
    exact ⟨hn, EReal.bot_lt_coe _, by simp⟩
  | failedBetween a b =>
    have hf : γ < a ∧ a < b := hf
    simp only [rowAt, OffsetsMixturesLogNormal.logEnd, ite_eq_right (not_le.mpr (sub_pos.mpr hf.1)), List.mem_singleton] at h; subst h
    exact ⟨hn, EReal.coe_lt_coe_iff.mpr (log_lt_log (sub_pos.mpr hf.1) (by linarith [hf.2])), by simp⟩

/-- "The unknowns" of offset_bounds.rst: at one offset `L` is convex in `(a, b)`, and strictly where a failure is at a known time or two times differ. -/
theorem nll_convex {γ : ℝ} (hn : ∀ r ∈ rows, 0 < r.n) (hr : ∀ r ∈ rows, Before γ r) :
    ConvexOn ℝ half (nll L rows γ) ∧ (Spread (rowsAt γ rows) → StrictConvexOn ℝ half (nll L rows γ)) := by
  have hl := legal_at (γ := γ) hn hr
  refine ⟨((first_concave L hl).neg.add_const (rows.map (ages γ)).sum).congr fun p _ => ?_, fun h => ((first_strict_concave L hl h).neg.add_const (rows.map (ages γ)).sum).congr fun p _ => ?_⟩
  · rw [nll_ell hr]; rfl
  · rw [nll_ell hr]; rfl

lemma spread_of_failure {γ : ℝ} (h : ∃ r ∈ rows, ∃ x, r.seen = .failedAt x) : Spread (rowsAt γ rows) := by
  obtain ⟨r, hm, x, hs⟩ := h
  exact Or.inl ⟨⟨.at (log (x - γ)), r.n⟩, List.mem_flatMap.mpr ⟨r, hm, by simp [rowAt, hs]⟩, _, rfl⟩

/-- "The map from `(γ, a, b)` to the parameters is continuous both ways." -/
theorem coordinates_both_ways : ContinuousOn (fun q : ℝ × (ℝ × ℝ) => (q.1, (q.2.1 / q.2.2, q.2.2))) (univ ×ˢ half) ∧
    Continuous (fun q : ℝ × (ℝ × ℝ) => (q.1, (q.2.2 * q.2.1, q.2.2))) ∧
    ∀ m b : ℝ, 0 < b → b * m / b = m ∧ ∀ a : ℝ, b * (a / b) = a := by
  refine ⟨?_, by fun_prop, fun m b hb => ⟨by field_simp, fun a => by field_simp⟩⟩
  have h0 : ∀ q ∈ (univ : Set ℝ) ×ˢ half, q.2.2 ≠ 0 := fun q hq => ne_of_gt hq.2
  exact continuousOn_fst.prodMk ((ContinuousOn.div (f := fun q : ℝ × (ℝ × ℝ) => q.2.1) (g := fun q => q.2.2) (by fun_prop) (by fun_prop) h0).prodMk (by fun_prop))

/-! ## One number is left -/

/-- "One number is left" of offset_bounds.rst: with the standard value at `t` held at `z`, or the location at `m`, or the shape at `b`, each standard value is
`x g + h` with one free number `x`; and the members by which the share `F₀ zₚ` has failed at `t` are those whose offset is before `t` and whose standard
value at `t` is `zₚ`. -/
theorem one_number {γ : ℝ} (m b : ℝ) (hb : 0 < b) :
    (∀ t x, γ < t → γ < x → stdAt γ m b x = b * log ((x - γ) / (t - γ)) + stdAt γ m b t) ∧
    (∀ x, stdAt γ m b x = b * (log (x - γ) - m)) ∧ (∀ x, stdAt γ m b x = -(b * m) * 1 + b * log (x - γ)) ∧
    ∀ z t : ℝ, γ + exp (m + z / b) = t ↔ γ < t ∧ stdAt γ m b t = z := by
  refine ⟨fun t x ht hx => ?_, fun x => rfl, fun x => by unfold stdAt; ring, fun z t => ⟨?_, ?_⟩⟩
  · rw [log_div (by linarith) (by linarith)]; unfold stdAt; ring
  · rintro rfl
    refine ⟨by linarith [exp_pos (m + z / b)], ?_⟩
    rw [stdAt, add_sub_cancel_left, log_exp]; field_simp; ring
  · rintro ⟨ht, rfl⟩
    rw [stdAt, mul_div_cancel_left₀ _ hb.ne', add_sub_cancel, exp_log (sub_pos.mpr ht)]; ring

/-- The share failed by `t` is a rising function of the standard value there, so it is `p` exactly at the quantile; the survival falls and the
cumulative hazard rises with the standard value. "So its bounds are theirs." -/
theorem functions_of_standard : StrictMono L.F ∧ StrictAnti (fun z => 1 - L.F z) ∧ StrictMono fun z => -log (1 - L.F z) := by
  refine ⟨L.F_mono, fun a b h => sub_lt_sub_left (L.F_mono h) 1, fun a b h => ?_⟩
  exact neg_lt_neg (log_lt_log (sub_pos.mpr (L.F_lt_one b)) (sub_lt_sub_left (L.F_mono h) 1))

/-- In each case `L` is convex in the free number `x`: for the standard value `z` at `t` (and so the quantile) and for the location over `x = b > 0`, for the shape over
every `x = a`. -/
theorem held_convex {γ : ℝ} (hn : ∀ r ∈ rows, 0 < r.n) (hr : ∀ r ∈ rows, Before γ r) :
    (∀ t z, ConvexOn ℝ (Ioi 0) fun x => nll L rows γ (x * log (t - γ) - z, x)) ∧ (∀ m, ConvexOn ℝ (Ioi 0) fun x => nll L rows γ (x * m, x)) ∧
      ∀ b, 0 < b → ConvexOn ℝ univ fun x => nll L rows γ (-x, b) := by
  have hc := (nll_convex (L := L) (γ := γ) hn hr).1
  have line (u w : ℝ × ℝ) : ∃ g : ℝ →ᵃ[ℝ] ℝ × ℝ, ∀ x, g x = x • u + w :=
    ⟨(LinearMap.toSpanSingleton ℝ (ℝ × ℝ) u).toAffineMap + AffineMap.const ℝ ℝ w, fun x => by simp⟩
  have key (u w : ℝ × ℝ) {S : Set ℝ} (hS : Convex ℝ S) (h : ∀ x ∈ S, x • u + w ∈ half) : ConvexOn ℝ S fun x => nll L rows γ (x • u + w) := by
    obtain ⟨g, hg⟩ := line u w
    have := (hc.comp_affineMap g).subset (fun x hx => show g x ∈ half by rw [hg]; exact h x hx) hS
    exact this.congr fun x _ => by simp only [Function.comp, hg]
  refine ⟨fun t z => (key (log (t - γ), 1) (-z, 0) (convex_Ioi 0) fun x hx => ?_).congr fun x _ => ?_,
    fun m => (key (m, 1) (0, 0) (convex_Ioi 0) fun x hx => ?_).congr fun x _ => ?_, fun b hb => (key (-1, 0) (0, b) convex_univ fun x _ => ?_).congr fun x _ => ?_⟩
  · simpa [half] using hx
  · simp [sub_eq_add_neg]
  · simpa [half] using hx
  · simp
  · simpa [half] using hb
  · simp

/-- "A quantile held at `t` is held by no member with `γ ≥ t`." -/
theorem quantile_after_offset (γ m z b : ℝ) : γ < γ + exp (m + z / b) := by linarith [exp_pos (m + z / b)]

end Surpyval.OffsetBoundsFamily

#print axioms Surpyval.OffsetBoundsFamily.bound_between_far
#print axioms Surpyval.OffsetBoundsFamily.bound_between
#print axioms Surpyval.OffsetBoundsFamily.offset_bound_between
#print axioms Surpyval.OffsetBoundsFamily.piece_interval
#print axioms Surpyval.OffsetBoundsFamily.nll_is
#print axioms Surpyval.OffsetBoundsFamily.nll_convex
#print axioms Surpyval.OffsetBoundsFamily.coordinates_both_ways
#print axioms Surpyval.OffsetBoundsFamily.one_number
#print axioms Surpyval.OffsetBoundsFamily.functions_of_standard
#print axioms Surpyval.OffsetBoundsFamily.held_convex
#print axioms Surpyval.OffsetBoundsFamily.quantile_after_offset
