import SurpyvalProofs.RowsChanges

/-!
# Rows that say nothing: Theorems 4 and 5

`docs/proofs/rows.rst`, Theorem 4, on the rows whose chance is that of their window for every law of a family, and Theorem 5, on what
such rows may do to a result. The clauses (a) to (e) of Theorem 5 that are theorems about a formula are here too; the numbers of
Turnbull's estimate and Fleming-Harrington's under many silent rows are in `RowsSilentTurnbull.lean`.
-/

open MeasureTheory Set Surpyval.RowsTerms Surpyval.RowsChanges

namespace Surpyval.RowsSilent

/-! ## Theorem 4 -/

/-- The ages that agree with what is known of a unit, seen through the window from `l` to `r`: the set `K` of the table. -/
noncomputable def Known.ages (l r : EReal) : Known → Set EReal
  | .failedAt x => {x}
  | .running x => Ioc x r
  | .failedBy x => Ioc l x
  | .between a b => Ioc a b

/-- **Definition.** A row says nothing for a family of laws: for every law the chance of what is known is the chance of the window. -/
def SaysNothing (F : Set (Measure EReal)) (l r : EReal) (k : Known) : Prop :=
  (∀ x, k ≠ .failedAt x) ∧ ∀ P ∈ F, P.real (Known.ages l r k) = P.real (Ioc l r)

/-- A family that lives above `x₀`, and gives a chance to every range above it. -/
structure LivesAbove (F : Set (Measure EReal)) (x₀ : EReal) : Prop where
  life : ∀ P ∈ F, Life P
  above : ∀ P ∈ F, P (Iic x₀) = 0
  chance : ∀ P ∈ F, ∀ a b, x₀ ≤ a → a < b → 0 < P.real (Ioc a b)

/-- Then it adds 0 to the log-likelihood, whatever the law. -/
theorem silent_adds_zero {F : Set (Measure EReal)} {l r : EReal} {k : Known} (h : SaysNothing F l r k) {P : Measure EReal} (hP : P ∈ F)
    (f : EReal → ℝ) : k.value P f l r = 0 := by
  have := h.2 P hP
  cases k with
  | failedAt x => exact absurd rfl (h.1 x)
  | running x => simp only [Known.value, Known.ages] at *; rw [this, sub_self]
  | failedBy x => simp only [Known.value, Known.ages] at *; rw [this, sub_self]
  | between a b => simp only [Known.value, Known.ages] at *; rw [this, sub_self]

/-- So do the terms that the program makes of such a row, as it is typed (`row_value`). -/
theorem silent_row_adds_zero {F : Set (Measure EReal)} (hF : ∀ P ∈ F, Life P) {form : Form} {r : Typed} (hx : r.a = r.b → Finite r.a)
    (hf : form = .one → r.a = r.b) {t : Terms} (ht : take form r = some t) {k : Known} (hk : told form r = some k)
    (h : SaysNothing F r.tl r.tr k) {P : Measure EReal} (hP : P ∈ F) (f : EReal → ℝ) : t.value P f = 0 := by
  obtain ⟨k', h1, -, h2⟩ := row_value hx hf ht (hF P hP) f
  obtain rfl : k = k' := Option.some.inj (hk.symm.trans h1)
  rw [h2, silent_adds_zero h hP]

/-- What is known is a range of the window. -/
private lemma ages_range {l r : EReal} {k : Known} (hk : k.Legal l r) (hf : ∀ x, k ≠ .failedAt x) :
    ∃ a b, Known.ages l r k = Ioc a b ∧ l ≤ a ∧ a < b ∧ b ≤ r := by
  cases k with
  | failedAt x => exact absurd rfl (hf x)
  | running x => exact ⟨x, r, rfl, hk.1, hk.2, le_rfl⟩
  | failedBy x => exact ⟨l, x, rfl, le_rfl, hk.1, hk.2⟩
  | between a b => exact ⟨a, b, rfl, hk.1, hk.2.1, hk.2.2⟩

/-- **Theorem 4** of rows.rst. A legal row with a window that reaches above `x₀`, not a failure at a known age, says nothing if and only
if `K` and the window are the same above `x₀`. -/
theorem silent_iff {F : Set (Measure EReal)} (hF : F.Nonempty) {x₀ : EReal} (h : LivesAbove F x₀) {l r : EReal} {k : Known}
    (hk : k.Legal l r) (hf : ∀ x, k ≠ .failedAt x) :
    SaysNothing F l r k ↔ Known.ages l r k ∩ Ioi x₀ = Ioc l r ∩ Ioi x₀ := by
  obtain ⟨a, b, e, hla, hab, hbr⟩ := ages_range hk hf
  have sub : Ioc a b ⊆ Ioc l r := Ioc_subset_Ioc hla hbr
  unfold SaysNothing
  rw [e, and_iff_right hf]
  constructor
  · intro hs
    obtain ⟨P, hP⟩ := hF
    have := (h.life P hP).prob
    -- a range of the window that `K` has not is empty above `x₀`
    have none : ∀ u v, x₀ ≤ u → l ≤ u → v ≤ r → Disjoint (Ioc a b) (Ioc u v) → ¬u < v := fun u v h1 h2 h3 h4 h5 => by
      have h6 := measureReal_union (μ := P) h4 measurableSet_Ioc
      have h7 : P.real (Ioc a b ∪ Ioc u v) ≤ P.real (Ioc l r) :=
        measureReal_mono (union_subset sub (Ioc_subset_Ioc h2 h3))
      have h8 := h.chance P hP u v h1 h5
      rw [h6, hs P hP] at h7
      linarith
    refine Subset.antisymm (inter_subset_inter_left _ sub) fun y ⟨⟨h1, h2⟩, h3⟩ => ⟨⟨?_, ?_⟩, h3⟩
    · by_contra! hc
      refine none (max l x₀) y (le_max_right _ _) (le_max_left _ _) h2 ?_ (max_lt h1 h3)
      exact disjoint_left.mpr fun z hz hz' => absurd (hz'.2.trans hc) (not_le.mpr hz.1)
    · by_contra! hc
      refine none (max b x₀) y (le_max_right _ _) ((hla.trans hab.le).trans (le_max_left _ _)) h2 ?_ (max_lt hc h3)
      exact disjoint_left.mpr fun z hz hz' => absurd hz.2 (not_le.mpr ((le_max_left _ _).trans_lt hz'.1))
  · intro hs P hP
    have := (h.life P hP).prob
    -- a law of the family sees of a set only what is above `x₀`
    have only : ∀ A : Set EReal, P.real (A ∩ Ioi x₀) = P.real A := fun A => by
      have : A ∩ Ioi x₀ = A \ Iic x₀ := by ext y; simp
      rw [this, measureReal_def, measureReal_def, measure_sdiff_null (h.above P hP)]
    rw [← only, hs, only]

/-- A window that ends at `x₀` or before has no chance under any law of the family. -/
theorem silent_no_window {F : Set (Measure EReal)} {x₀ : EReal} (h : LivesAbove F x₀) {l r : EReal} (hr : r ≤ x₀) {P : Measure EReal}
    (hP : P ∈ F) : P.real (Ioc l r) = 0 := by
  have : P (Ioc l r) = 0 := measure_mono_null (fun y (hy : y ∈ Ioc l r) => hy.2.trans hr) (h.above P hP)
  rw [measureReal_def, this, ENNReal.toReal_zero]

/-- The table below Theorem 4. For a family that lives above `x₀`: running at `x₀` or before, seen from there or before; and for any
family: running at the entry age, a range as wide as the window, found failed by the end of the window. -/
theorem silent_table {F : Set (Measure EReal)} {x₀ : EReal} (h : LivesAbove F x₀) (l r : EReal) :
    (∀ x, x ≤ x₀ → l ≤ x → SaysNothing F l r (.running x)) ∧
    (∀ G : Set (Measure EReal), SaysNothing G l r (.running l) ∧ SaysNothing G l r (.between l r) ∧ SaysNothing G l r (.failedBy r)) := by
  refine ⟨fun x hx hl => ⟨fun _ => by simp, fun P hP => ?_⟩, fun G => ⟨?_, ?_, ?_⟩⟩
  · have := (h.life P hP).prob
    have only : ∀ A : Set EReal, P.real (A ∩ Ioi x₀) = P.real A := fun A => by
      have : A ∩ Ioi x₀ = A \ Iic x₀ := by ext y; simp
      rw [this, measureReal_def, measureReal_def, measure_sdiff_null (h.above P hP)]
    have e : Ioc x r ∩ Ioi x₀ = Ioc l r ∩ Ioi x₀ := by
      ext y; simp only [mem_inter_iff, mem_Ioc, mem_Ioi]
      exact ⟨fun ⟨⟨_, h2⟩, h3⟩ => ⟨⟨(hl.trans hx).trans_lt h3, h2⟩, h3⟩, fun ⟨⟨_, h2⟩, h3⟩ => ⟨⟨hx.trans_lt h3, h2⟩, h3⟩⟩
    rw [Known.ages, ← only, e, only]
  all_goals exact ⟨fun _ => by simp, fun P _ => rfl⟩

/-- Running at an age says something of a family that lives on the whole line, as a Normal, unless it is the entry age. -/
theorem silent_not_normal {F : Set (Measure EReal)} (hF : F.Nonempty) (h : LivesAbove F ⊥) {l r x : EReal} (hl : l < x) (hx : x < r) :
    ¬SaysNothing F l r (.running x) := by
  have hk : (Known.running x).Legal l r := ⟨hl.le, hx⟩
  rw [silent_iff hF h hk (fun _ => by simp)]
  intro he
  have : x ∈ Ioc l r ∩ Ioi ⊥ := ⟨⟨hl, hx.le⟩, bot_le.trans_lt hl⟩
  rw [← he] at this
  exact lt_irrefl _ this.1.1

/-! ## Theorem 5 -/

/-- **Theorem 5** of rows.rst. For anything worked out from data: putting in a row that says nothing at any place, or taking one away,
never changes it, if and only if it is always the result of the rows that say something. The data have some row that does. -/
theorem silent_result_iff {Row Result : Type*} (loud : Row → Bool) (T : List Row → Result) :
    (∀ A s B, loud s = false → (A ++ B).filter loud ≠ [] → T (A ++ s :: B) = T (A ++ B)) ↔
      ∀ D, D.filter loud ≠ [] → T D = T (D.filter loud) := by
  constructor
  · intro h D hD
    -- the rows seen so far are cleaned
    have : ∀ B A : List Row, (A ++ B).filter loud ≠ [] → T (A ++ B) = T (A ++ B.filter loud) := by
      intro B
      induction B with
      | nil => intro A _; rfl
      | cons s B ih =>
        intro A hA
        cases hs : loud s with
        | false =>
          have e : (A ++ B).filter loud ≠ [] := by simpa [List.filter_append, List.filter_cons, hs] using hA
          rw [h A s B hs e, ih A e, List.filter_cons]; simp [hs]
        | true =>
          have := ih (A ++ [s]) (by simpa using hA)
          simpa [List.filter_cons, hs] using this
    simpa using this D [] (by simpa using hD)
  · intro h A s B hs hAB
    have e : (A ++ s :: B).filter loud = (A ++ B).filter loud := by simp [List.filter_append, hs]
    rw [h _ (e ▸ hAB), h _ hAB, e]

/-! ### (a) The likelihood -/

lemma silent_sum (D : List Entry) (loud : Entry → Bool) (P : Measure EReal) (f : EReal → ℝ)
    (h0 : ∀ e ∈ D, loud e = false → e.terms.value P f = 0) :
    (D.map fun e => e.n * e.w * e.terms.value P f).sum = ((D.filter loud).map fun e => e.n * e.w * e.terms.value P f).sum := by
  induction D with
  | nil => rfl
  | cons e D ih =>
    have := ih fun a ha => h0 a (List.mem_cons_of_mem _ ha)
    cases he : loud e with
    | false => simp [he, h0 e List.mem_cons_self he, this]
    | true => simp [he, this]

/-- **Theorem 5 (a)**, without weights: with and without the rows whose terms are 0 under every law of the family, the log-likelihood is
the same function of the parameters. So its best answer, its regions and its derivatives are the same. -/
theorem silent_likelihood {Θ : Type*} (P : Θ → Measure EReal) (f : Θ → EReal → ℝ) (D : List Entry) (loud : Entry → Bool)
    (h0 : ∀ θ, ∀ e ∈ D, loud e = false → e.terms.value (P θ) (f θ) = 0) (hw : ∀ e ∈ D, e.w = 1)
    (hn : units D ≠ 0) (hn' : units (D.filter loud) ≠ 0) :
    (fun θ => ell (P θ) (f θ) D) = fun θ => ell (P θ) (f θ) (D.filter loud) := by
  funext θ
  rw [ell_eq_scale, ell_eq_scale, scale_one hw hn, scale_one (fun e he => hw e (List.mem_filter.mp he).1) hn',
    silent_sum D loud _ _ (h0 θ)]

/-- **Theorem 5 (a)**, with weights: it is another multiple of the same function, and the best answer is the same. -/
theorem silent_likelihood_weights {Θ : Type*} (P : Θ → Measure EReal) (f : Θ → EReal → ℝ) (D : List Entry) (loud : Entry → Bool)
    (h0 : ∀ θ, ∀ e ∈ D, loud e = false → e.terms.value (P θ) (f θ) = 0) (hk : 0 < scale D) (hk' : 0 < scale (D.filter loud)) :
    (∀ θ, ell (P θ) (f θ) D = scale D / scale (D.filter loud) * ell (P θ) (f θ) (D.filter loud)) ∧
    ∀ θ, (∀ τ, ell (P τ) (f τ) D ≤ ell (P θ) (f θ) D) ↔
      ∀ τ, ell (P τ) (f τ) (D.filter loud) ≤ ell (P θ) (f θ) (D.filter loud) := by
  have h : ∀ θ, ell (P θ) (f θ) D = scale D / scale (D.filter loud) * ell (P θ) (f θ) (D.filter loud) := fun θ => by
    rw [ell_eq_scale, ell_eq_scale, silent_sum D loud _ _ (h0 θ)]; field_simp
  refine ⟨h, fun θ => forall_congr' fun τ => ?_⟩
  rw [h, h, mul_le_mul_iff_right₀ (div_pos hk hk')]

/-! ### (b) The numbers at risk -/

/-- **Theorem 5 (b)**. Units that are running at `x₀` or before (`S`), where every failure is above `x₀`: at every age above `x₀` the units
at risk are the others, the same ones, and so are those that fail. So whatever goes by the units at risk and failing at the ages of the
failures, as each estimate, statistic and partial likelihood that the page names, is the same. -/
theorem silent_risk {ι : Type*} (entry age : ι → EReal) (failed : ι → Prop) (S : Set ι) {x₀ : EReal}
    (hS : ∀ i ∈ S, ¬failed i ∧ age i ≤ x₀) :
    (∀ x, x₀ < x → {i | entry i < x ∧ x ≤ age i} = {i | i ∉ S ∧ entry i < x ∧ x ≤ age i}) ∧
    (∀ x, {i | failed i ∧ age i = x} = {i | i ∉ S ∧ failed i ∧ age i = x}) ∧
    {x | ∃ i, failed i ∧ age i = x} = {x | ∃ i, i ∉ S ∧ failed i ∧ age i = x} := by
  have h2 : ∀ x, {i | failed i ∧ age i = x} = {i | i ∉ S ∧ failed i ∧ age i = x} := fun x => by
    ext i; exact ⟨fun h => ⟨fun hi => (hS i hi).1 h.1, h⟩, fun h => h.2⟩
  refine ⟨fun x hx => ?_, h2, ?_⟩
  · ext i; exact ⟨fun h => ⟨fun hi => absurd (h.2.trans (hS i hi).2) (not_le.mpr hx), h⟩, fun h => h.2⟩
  · ext x; exact exists_congr fun i => Set.ext_iff.mp (h2 x) i

/-! ### (d) Plotting positions -/

/-- The rank after failures with these numbers of units left at risk, each itself included, out of `N` units. -/
noncomputable def rank (N : ℝ) : List ℝ → ℝ → ℝ
  | [], i => i
  | r :: rest, i => rank N rest (i + (N + 1 - i) / (1 + r))

/-- `G`, in which the number of units does not occur. -/
noncomputable def bigG (rs : List ℝ) : ℝ := 1 - (rs.map fun r => r / (1 + r)).prod

/-- **Theorem 5 (d)**, the ranks: `i = (N + 1) G`. -/
theorem silent_rank (N : ℝ) (rs : List ℝ) (h : ∀ r ∈ rs, 0 < r) : rank N rs 0 = (N + 1) * bigG rs := by
  have : ∀ (rs : List ℝ) (i : ℝ), (∀ r ∈ rs, 0 < r) → N + 1 - rank N rs i = (N + 1 - i) * (rs.map fun r => r / (1 + r)).prod := by
    intro rs
    induction rs with
    | nil => intro i _; simp [rank]
    | cons r rs ih =>
      intro i hr
      have h1 : 0 < r := hr r List.mem_cons_self
      rw [rank, ih _ fun a ha => hr a (List.mem_cons_of_mem _ ha), List.map_cons, List.prod_cons]
      field_simp; ring
  have := this rs 0 h
  unfold bigG; linarith

/-- **Theorem 5 (d)**, the positions `(i - A) / (N + B)`: they are free of the number of units if and only if `A = 0` and `B = 1`. For
"only if" two values of `G` and two numbers of units are enough. -/
theorem silent_positions_iff (A B : ℝ) {G G' N N' : ℝ} (hG : G ≠ G') (hN : N ≠ N')
    (h : N + B ≠ 0) (h' : N' + B ≠ 0) :
    (∀ g ∈ ({G, G'} : Set ℝ), ((N + 1) * g - A) / (N + B) = ((N' + 1) * g - A) / (N' + B)) ↔ A = 0 ∧ B = 1 := by
  constructor
  · intro hall
    have key : ∀ g ∈ ({G, G'} : Set ℝ), g * (B - 1) + A = 0 := fun g hg => by
      have := hall g hg
      rw [div_eq_div_iff h h'] at this
      have h3 : (N - N') * (g * (B - 1) + A) = 0 := by linear_combination this
      exact (mul_eq_zero.mp h3).resolve_left (sub_ne_zero.mpr hN)
    have a := key G (by simp)
    have b := key G' (by simp)
    have h3 : (G - G') * (B - 1) = 0 := by linear_combination a - b
    have h4 := (mul_eq_zero.mp h3).resolve_left (sub_ne_zero.mpr hG)
    rw [h4] at a
    exact ⟨by linarith, by linarith⟩
  · rintro ⟨rfl, rfl⟩ g -
    rw [sub_zero, sub_zero, mul_div_cancel_left₀ _ h, mul_div_cancel_left₀ _ h']

/-! ### (e) Spacings -/

/-- **Theorem 5 (e)**. A unit running at 0 adds `log S(0) = 0` to the sum of the log spacings; the mean over `N + n` units is another
multiple of the mean over `N`. -/
theorem silent_spacings (total : ℝ) {S0 N n : ℝ} (h0 : S0 = 1) (hN : 0 < N) (hn : 0 ≤ n) :
    (total + n * Real.log S0) / (N + n) = N / (N + n) * (total / N) := by
  rw [h0, Real.log_one]; field_simp; ring

end Surpyval.RowsSilent

#print axioms Surpyval.RowsSilent.silent_adds_zero
#print axioms Surpyval.RowsSilent.silent_row_adds_zero
#print axioms Surpyval.RowsSilent.silent_iff
#print axioms Surpyval.RowsSilent.silent_no_window
#print axioms Surpyval.RowsSilent.silent_table
#print axioms Surpyval.RowsSilent.silent_not_normal
#print axioms Surpyval.RowsSilent.silent_result_iff
#print axioms Surpyval.RowsSilent.silent_likelihood
#print axioms Surpyval.RowsSilent.silent_likelihood_weights
#print axioms Surpyval.RowsSilent.silent_risk
#print axioms Surpyval.RowsSilent.silent_rank
#print axioms Surpyval.RowsSilent.silent_positions_iff
#print axioms Surpyval.RowsSilent.silent_spacings
