import SurpyvalProofs.Groups
import SurpyvalProofs.OneNumber

/-!
# Additive hazards with an Exponential baseline, in any windows

Theorems A15 and A16 of `docs/proofs/additive_distributional.rst`. The hazard of a unit is the number `λ + β ⬝ᵥ z`, its *rate*, so its life is an Exponential, and
its row is one of `Definitions.lean` (any kind of row, late entry and right truncation) at that rate. The log-likelihood is concave where every rate is above 0
(`window_exponential_concave`). Where the covariates name groups there is a best answer with every rate above 0 exactly if in each group some unit was seen alive for a
time, and some unit whose window does not end is known to have failed or the page's `M_g` is above 0 (`window_exponential_groups_iff`).

`Row.balance 1` is what a row adds to `M_g`, and `Row.FailedOpen` says that its unit is known to have failed in a window without an end (`OneNumber.lean`).
-/

open Real Set Filter Topology Matrix

namespace Surpyval.AdditiveWindows

variable {p : ℕ}

/-- The rate of a unit with the covariates `z`: its hazard at every age. -/
def rate (v : ℝ × (Fin p → ℝ)) (z : Fin p → ℝ) : ℝ := v.1 + v.2 ⬝ᵥ z

/-- The log-likelihood: each row at the Exponential with its rate (`1 / rate` is its scale, and its shape is 1). -/
noncomputable def expoLik (rows : List (PHRow p)) (v : ℝ × (Fin p → ℝ)) : ℝ := (rows.map fun r => r.row.logLik (1 / rate v r.z) 1).sum

lemma scaleAt_one (lam : ℝ) : scaleAt 1 lam = 1 / lam := by
  unfold scaleAt; rw [show (-1 : ℝ) / 1 = -1 by norm_num, rpow_neg_one, one_div]

lemma expoLik_rows (rows : List (PHRow p)) (v : ℝ × (Fin p → ℝ)) : expoLik rows v = rowsLik rows 1 (rate v) := by
  unfold expoLik rowsLik; simp only [scaleAt_one]

lemma rateLik_one (rows : List Row) (t : ℝ) : rateLik rows 1 t = logLik rows (1 / t) 1 := by unfold rateLik; rw [scaleAt_one]

/-- What a legal row adds is concave in the rate, and strictly but for a unit still running in a window without an end and a row that says nothing. -/
lemma row_concave {row : Row} (h : row.Legal) : ConcaveOn ℝ (Ioi 0) fun t => row.logLik (1 / t) 1 := by
  have := row_concave_rate h one_pos
  simpa only [scaleAt_one] using this

/-- **Theorem A15** of additive_distributional.rst. With an Exponential baseline and rows of any kind in any windows, with an end or without, the log-likelihood is
concave where every row's hazard is above 0. -/
theorem window_exponential_concave {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal) :
    ConcaveOn ℝ {v : ℝ × (Fin p → ℝ) | ∀ r ∈ rows, 0 < rate v r.z} (expoLik rows) := by
  have hr : ∀ (v w : ℝ × (Fin p → ℝ)) (a b : ℝ) (z : Fin p → ℝ), rate (a • v + b • w) z = a * rate v z + b * rate w z := by
    intro v w a b z
    simp only [rate, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, add_dotProduct, smul_dotProduct, smul_eq_mul]; ring
  have hpos : ∀ {x y a b : ℝ}, 0 < x → 0 < y → 0 ≤ a → 0 ≤ b → a + b = 1 → 0 < a * x + b * y := fun hx hy ha hb hab =>
    convex_Ioi (0 : ℝ) (mem_Ioi.2 hx) (mem_Ioi.2 hy) ha hb hab
  refine ⟨fun v hv w hw a b ha hb hab r hrow => ?_, fun v hv w hw a b ha hb hab => ?_⟩
  · rw [hr]; exact hpos (hv r hrow) (hw r hrow) ha hb hab
  · unfold expoLik
    simp only [hr, smul_eq_mul]
    rw [← List.sum_map_mul_left, ← List.sum_map_mul_left, ← List.sum_map_add]
    refine List.sum_le_sum fun r hrow => ?_
    exact (row_concave (h r hrow)).2 (mem_Ioi.2 (hv r hrow)) (mem_Ioi.2 (hw r hrow)) ha hb hab

/-- **Theorem A15** of additive_distributional.rst, what the page draws from it. A point with every hazard above 0 near which no other is higher is as high as any. -/
theorem window_exponential_top {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal) {v : ℝ × (Fin p → ℝ)} (hv : ∀ r ∈ rows, 0 < rate v r.z)
    (ht : ∀ᶠ w in 𝓝 v, expoLik rows w ≤ expoLik rows v) {w : ℝ × (Fin p → ℝ)} (hw : ∀ r ∈ rows, 0 < rate w r.z) : expoLik rows w ≤ expoLik rows v :=
  IsMaxOn.of_isLocalMaxOn_of_concaveOn (show v ∈ {v : ℝ × (Fin p → ℝ) | ∀ r ∈ rows, 0 < rate v r.z} from hv) (eventually_nhdsWithin_of_eventually_nhds ht)
    (window_exponential_concave h) hw

/-! ## Groups -/

/-- The unit was still running, in a window without an end. -/
def OpenRunning (row : Row) : Prop := row.r = ⊤ ∧ ∃ x, row.seen = .running x

/-- The log-likelihood is a number: `λ` and every rate are not below 0, and a rate of 0 is had only where every unit was still running in a window without an end,
or its row says nothing. -/
def ExpoFinite (rows : List (PHRow p)) (v : ℝ × (Fin p → ℝ)) : Prop :=
  0 ≤ v.1 ∧ ∀ r ∈ rows, 0 < rate v r.z ∨ rate v r.z = 0 ∧ (OpenRunning r.row ∨ ¬ r.row.Says)

/-- A best answer, among all points at which the log-likelihood is a number. -/
def IsExpoBest (rows : List (PHRow p)) (v : ℝ × (Fin p → ℝ)) : Prop := ExpoFinite rows v ∧ ∀ w, ExpoFinite rows w → expoLik rows w ≤ expoLik rows v

/-- The covariates name groups as on the page: the first group has 0 in all of them, and those of the others are none of them a combination of the rest. -/
def PageGroups (rows : List (PHRow p)) : Prop :=
  (∃ r ∈ rows, r.z = 0) ∧ LinearIndepOn ℝ id {z : Fin p → ℝ | z ≠ 0 ∧ ∃ r ∈ rows, r.z = z}

/-- Then any numbers for the groups are a constant and a mix of the covariates. -/
lemma PageGroups.names {rows : List (PHRow p)} (h : PageGroups rows) : NamesGroups rows := by
  classical
  intro w
  let b := Module.Basis.extend h.2
  let f : (Fin p → ℝ) →ₗ[ℝ] ℝ := b.constr ℝ fun z => w z.1 - w 0
  refine ⟨w 0, fun i => f (Pi.single i 1), fun r hr => ?_⟩
  have e : (fun i => f (Pi.single i 1)) ⬝ᵥ r.z = f r.z := by
    have : r.z = ∑ i, r.z i • (Pi.single i (1 : ℝ) : Fin p → ℝ) := by
      ext j; simp [Finset.sum_apply, Pi.single_apply]
    conv_rhs => rw [this, map_sum]
    simp only [map_smul, smul_eq_mul, dotProduct]
    exact Finset.sum_congr rfl fun i _ => mul_comm _ _
  rw [e]
  by_cases h0 : r.z = 0
  · rw [h0, map_zero, add_zero]
  · have hm : r.z ∈ h.2.extend (subset_univ _) := h.2.subset_extend _ ⟨h0, r, hr, rfl⟩
    have h1 : f (b ⟨r.z, hm⟩) = w r.z - w 0 := b.constr_basis ℝ _ _
    have h2 : b ⟨r.z, hm⟩ = r.z := Module.Basis.extend_apply_self h.2 _
    rw [h2] at h1
    rw [h1]; ring

/-- At a rate of 0 nothing is known to have failed there, and the page's sum is not above 0. -/
lemma still_row {row : Row} (h : row.Legal) (hs : OpenRunning row ∨ ¬ row.Says) : ¬ row.FailedOpen ∧ row.balance 1 ≤ 0 := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, hl, h⟩ := h
  have hn : 0 < n := hn
  cases seen with
  | failedAt x =>
    rcases hs with ⟨-, y, hy⟩ | hs
    · cases hy
    · exact absurd trivial hs
  | running x =>
    have hx : l ≤ x := h.1
    induction r with
    | top =>
      refine ⟨fun hf => ?_, ?_⟩
      · rcases hf.2 with hf | hf
        · exact zero_ne_one hf
        · exact hf rfl
      · simp only [Row.balance, Row.aliveAt, rpow_one]
        have := mul_nonneg hn.le (sub_nonneg.2 hx); linarith
    | coe r =>
      refine ⟨fun hf => WithTop.coe_ne_top hf.1, ?_⟩
      have hs : ¬ l < x := by
        rcases hs with ⟨hr, -⟩ | hs
        · exact absurd hr WithTop.coe_ne_top
        · exact hs
      have e : x = l := le_antisymm (not_lt.1 hs) hx
      subst e
      simp [Row.balance, Row.aliveAt, Row.exact, Row.goneBy, onEnd]
  | failedBy x =>
    have hs : ¬ (x : WithTop ℝ) < r := by
      rcases hs with ⟨-, y, hy⟩ | hs
      · cases hy
      · exact hs
    have e : (x : WithTop ℝ) = r := le_antisymm h.2 (not_lt.1 hs)
    subst e
    exact ⟨fun hf => WithTop.coe_ne_top hf.1, by simp [Row.balance, Row.aliveAt, Row.exact, Row.goneBy, onEnd]⟩
  | failedBetween a b =>
    have hs : ¬ (l < a ∨ (b : WithTop ℝ) < r) := by
      rcases hs with ⟨-, y, hy⟩ | hs
      · cases hy
      · exact hs
    push Not at hs
    have e : (b : WithTop ℝ) = r := le_antisymm h.2.2 hs.2
    have e' : a = l := le_antisymm hs.1 h.1
    subst e e'
    exact ⟨fun hf => WithTop.coe_ne_top hf.1, by simp [Row.balance, Row.aliveAt, Row.exact, Row.goneBy, onEnd]⟩

lemma sum_not_above {l : List ℝ} (h : ∀ x ∈ l, x ≤ 0) : l.sum ≤ 0 := by
  induction l with
  | nil => simp
  | cons a l ih => rw [List.sum_cons]; linarith [h a List.mem_cons_self, ih fun x hx => h x (List.mem_cons_of_mem _ hx)]

section Theorem

variable {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal) (hg : PageGroups rows) (hs : ∀ r ∈ rows, ∃ r' ∈ rows, r'.z = r.z ∧ r'.row.Says)

/-- What the theorem asks of the group with the covariates `z`: (a) some unit was seen alive for a time, and (b) some unit whose window does not end failed or was
found failed, or the page's `M_g` is above 0. -/
def GroupTells (rows : List (PHRow p)) (z : Fin p → ℝ) : Prop :=
  (∃ r ∈ rows, r.z = z ∧ r.row.l < r.row.aliveAt) ∧ ((∃ r ∈ rows, r.z = z ∧ r.row.FailedOpen) ∨ 0 < sumRows (groupRows rows z) (Row.balance 1))

include h in
lemma group_legal (z : Fin p → ℝ) : ∀ row ∈ groupRows rows z, row.Legal := by
  intro row hrow
  obtain ⟨r, hr, -, rfl⟩ := mem_groupRows.1 hrow
  exact h r hr

include h hs in
/-- One group alone has a best rate above 0 exactly if it tells. -/
lemma group_iff {r : PHRow p} (hr : r ∈ rows) :
    (∃ t, 0 < t ∧ ∀ s, 0 < s → rateLik (groupRows rows r.z) 1 s ≤ rateLik (groupRows rows r.z) 1 t) ↔ GroupTells rows r.z := by
  obtain ⟨r', hr', hz, hs'⟩ := hs r hr
  have := exponential_best_iff (group_legal h r.z) ⟨r'.row, mem_groupRows.2 ⟨r', hr', hz, rfl⟩, hs'⟩
  simp only [rateLik_one]
  rw [this]
  have ex : ∀ P : Row → Prop, (∃ row ∈ groupRows rows r.z, P row) ↔ ∃ r' ∈ rows, r'.z = r.z ∧ P r'.row := by
    intro P
    constructor
    · rintro ⟨row, hrow, hP⟩
      obtain ⟨r', h1, h2, rfl⟩ := mem_groupRows.1 hrow
      exact ⟨r', h1, h2, hP⟩
    · rintro ⟨r', h1, h2, hP⟩
      exact ⟨r'.row, mem_groupRows.2 ⟨r', h1, h2, rfl⟩, hP⟩
  rw [ex, ex, GroupTells]

include h hg in
/-- In a best answer with every rate above 0 each group has its own best rate. -/
lemma best_in_group {v : ℝ × (Fin p → ℝ)} (hv : IsExpoBest rows v) (hpos : ∀ r ∈ rows, 0 < rate v r.z) {r : PHRow p} (hr : r ∈ rows) {s : ℝ} (hs : 0 < s) :
    rateLik (groupRows rows r.z) 1 s ≤ rateLik (groupRows rows r.z) 1 (rate v r.z) := by
  classical
  obtain ⟨Z, hZ, hsum⟩ := rowsLik_groups rows
  obtain ⟨c, κ, hκ⟩ := hg.names fun z => if z = r.z then s else rate v z
  have hrates : ∀ r' ∈ rows, rate (c, κ) r'.z = if r'.z = r.z then s else rate v r'.z := hκ
  have hall : ∀ r' ∈ rows, 0 < rate (c, κ) r'.z := fun r' hr' => by
    rw [hrates r' hr']; split_ifs
    exacts [hs, hpos r' hr']
  have hc : 0 ≤ c := by
    obtain ⟨r0, h0, hz⟩ := hg.1
    have := hall r0 h0
    simp only [rate, hz, dotProduct_zero, add_zero] at this; exact this.le
  have h1 := hv.2 (c, κ) ⟨hc, fun r' hr' => Or.inl (hall r' hr')⟩
  rw [expoLik_rows, expoLik_rows, hsum, hsum, ← Finset.add_sum_erase Z _ ((hZ r.z).2 ⟨r, hr, rfl⟩),
    ← Finset.add_sum_erase Z (fun z => rateLik (groupRows rows z) 1 (rate v z)) ((hZ r.z).2 ⟨r, hr, rfl⟩)] at h1
  have h2 : ∑ z ∈ Z.erase r.z, rateLik (groupRows rows z) 1 (rate (c, κ) z) = ∑ z ∈ Z.erase r.z, rateLik (groupRows rows z) 1 (rate v z) := by
    refine Finset.sum_congr rfl fun z hz => ?_
    obtain ⟨hne, hz⟩ := Finset.mem_erase.1 hz
    obtain ⟨r', hr', rfl⟩ := (hZ z).1 hz
    rw [hrates r' hr', ite_eq_right hne]
  rw [h2, hrates r hr, ite_eq_left rfl] at h1
  linarith

include h hg hs in
/-- **Theorem A16** of additive_distributional.rst. An Exponential baseline, rows of any kind in any windows, and covariates that name groups, each with a row that says
something. There is a best answer, with every hazard above 0, exactly if in every group (a) some unit was seen alive for a time, and (b) some unit whose window
does not end failed or was found failed, or `M_g > 0`. -/
theorem window_exponential_groups_iff : (∃ v, IsExpoBest rows v ∧ ∀ r ∈ rows, 0 < rate v r.z) ↔ ∀ r ∈ rows, GroupTells rows r.z := by
  classical
  constructor
  · rintro ⟨v, hv, hpos⟩ r hr
    exact (group_iff h hs hr).1 ⟨_, hpos r hr, fun s hs' => best_in_group h hg hv hpos hr hs'⟩
  · intro hall
    have hex : ∀ z, ∃ t, 0 < t ∧ ((∃ r ∈ rows, r.z = z) → ∀ s, 0 < s → rateLik (groupRows rows z) 1 s ≤ rateLik (groupRows rows z) 1 t) := by
      intro z
      by_cases hz : ∃ r ∈ rows, r.z = z
      · obtain ⟨r, hr, rfl⟩ := hz
        obtain ⟨t, h0, ht⟩ := (group_iff h hs hr).2 (hall r hr)
        exact ⟨t, h0, fun _ => ht⟩
      · exact ⟨1, one_pos, fun h => absurd h hz⟩
    choose t h0 ht using hex
    obtain ⟨c, κ, hκ⟩ := hg.names t
    have hrates : ∀ r ∈ rows, rate (c, κ) r.z = t r.z := hκ
    have hpos : ∀ r ∈ rows, 0 < rate (c, κ) r.z := fun r hr => by rw [hrates r hr]; exact h0 _
    have hc : 0 ≤ c := by
      obtain ⟨r0, hr0, hz⟩ := hg.1
      have := hpos r0 hr0
      simp only [rate, hz, dotProduct_zero, add_zero] at this; exact this.le
    refine ⟨(c, κ), ⟨⟨hc, fun r hr => Or.inl (hpos r hr)⟩, fun w hw => ?_⟩, hpos⟩
    obtain ⟨Z, hZ, hsum⟩ := rowsLik_groups rows
    rw [expoLik_rows, expoLik_rows, hsum, hsum]
    refine Finset.sum_le_sum fun z hz => ?_
    obtain ⟨r, hr, rfl⟩ := (hZ z).1 hz
    rw [hrates r hr]
    refine ht r.z ⟨r, hr, rfl⟩ _ ?_
    -- a group that tells has a rate above 0
    rcases hw.2 r hr with h1 | ⟨h1, -⟩
    · exact h1
    · exfalso
      have hstill : ∀ r' ∈ rows, r'.z = r.z → ¬ r'.row.FailedOpen ∧ r'.row.balance 1 ≤ 0 := fun r' hr' hz' => by
        rcases hw.2 r' hr' with h2 | ⟨-, h2⟩
        · rw [hz', h1] at h2; exact absurd h2 (lt_irrefl _)
        · exact still_row (h r' hr') h2
      rcases (hall r hr).2 with ⟨r', hr', hz', hf⟩ | hb
      · exact (hstill r' hr' hz').1 hf
      · refine absurd hb (not_lt.2 (sum_not_above fun x hx => ?_))
        obtain ⟨row, hrow, rfl⟩ := List.mem_map.1 hx
        obtain ⟨r', hr', hz', rfl⟩ := mem_groupRows.1 hrow
        exact (hstill r' hr' hz').2

include h hg hs in
/-- **Theorem A16** of additive_distributional.rst, only one. Two best answers with every hazard above 0 give each unit the same hazard; and if no combination of the covariates
but that of zeros is 0 in every row, they are the same. -/
theorem window_exponential_groups_one {v w : ℝ × (Fin p → ℝ)} (hv : IsExpoBest rows v) (hv0 : ∀ r ∈ rows, 0 < rate v r.z) (hw : IsExpoBest rows w)
    (hw0 : ∀ r ∈ rows, 0 < rate w r.z) :
    (∀ r ∈ rows, rate v r.z = rate w r.z) ∧ ((∀ β : Fin p → ℝ, (∀ r ∈ rows, β ⬝ᵥ r.z = 0) → β = 0) → v = w) := by
  have h1 : ∀ r ∈ rows, rate v r.z = rate w r.z := by
    intro r hr
    by_contra hne
    obtain ⟨r', hr', hz, hs'⟩ := hs r hr
    have a := best_in_group h hg hv hv0 hr (hw0 r hr)
    have b := best_in_group h hg hw hw0 hr (hv0 r hr)
    have hpv := hv0 r hr
    have hpw := hw0 r hr
    have c := one_scale_top (group_legal h r.z) one_pos ⟨r'.row, mem_groupRows.2 ⟨r', hr', hz, rfl⟩, hs'⟩ (alpha := 1 / rate v r.z) (by positivity) ?_
      (a := 1 / rate w r.z) (by positivity) (fun e => hne (by rw [← one_div_one_div (rate v r.z), ← e, one_div_one_div]))
    · rw [← rateLik_one, ← rateLik_one] at c; linarith
    · filter_upwards [Ioi_mem_nhds (show 0 < 1 / rate v r.z by positivity)] with x hx
      have hx : 0 < x := hx
      have := best_in_group h hg hv hv0 hr (show 0 < 1 / x by positivity)
      rwa [rateLik_one, rateLik_one, one_div_one_div] at this
  refine ⟨h1, fun hi => ?_⟩
  have h2 : v.1 = w.1 := by
    obtain ⟨r0, hr0, hz⟩ := hg.1
    simpa [rate, hz] using h1 r0 hr0
  have h3 : v.2 - w.2 = 0 := hi _ fun r hr => by
    have := h1 r hr
    simp only [rate, h2] at this
    rw [sub_dotProduct]; linarith
  exact Prod.ext h2 (sub_eq_zero.1 h3)

end Theorem

end Surpyval.AdditiveWindows

#print axioms Surpyval.AdditiveWindows.window_exponential_concave
#print axioms Surpyval.AdditiveWindows.window_exponential_top
#print axioms Surpyval.AdditiveWindows.window_exponential_groups_iff
#print axioms Surpyval.AdditiveWindows.window_exponential_groups_one
