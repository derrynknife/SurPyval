import SurpyvalProofs.MultistateLawsNone

/-!
# Causes with a law each, and windows: no best answer, by a law that gathers in a window

Theorem 20, part 2, and Theorem 26 of `docs/proofs/multistate.rst`, for any families of laws: the law of one cause gathers just after the age at which
its windows open, or inside the last window.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.MultistateLaws

variable {K : Type*} [Fintype K] [DecidableEq K] {st : K → EReal} {F : K → ℝ → ℝ}

/-- If a law of `k` can bring every row as near as one likes to a number that it is not above now, and one row is below its number, some law of `k` is
better. -/
lemma better_of_near {m : ℕ} {rows : Fin m → Row K} (hn : ∀ i, 0 < (rows i).n) {k : K} {G : Set (ℝ → ℝ)} (hv : ∀ i, 0 < value F (rows i))
    {C D : Fin m → ℝ} (hC : ∀ i, value F (rows i) ≤ C i) (hs : ∃ i, value F (rows i) < C i)
    (hnear : ∀ ε, 0 < ε → ε < 1 → ∃ g ∈ G, ∀ i, C i - D i * ε ≤ value (Function.update F k g) (rows i)) :
    ∃ g ∈ G, lik rows F < lik rows (Function.update F k g) := by
  obtain ⟨δ, hδ, H⟩ := exists_margin hn hv hC hs
  have h1 : ∀ᶠ ε : ℝ in 𝓝 0, ∀ i, D i * ε < δ := eventually_all.mpr fun i => by
    have : Tendsto (fun ε : ℝ => D i * ε) (𝓝 0) (𝓝 (D i * 0)) := tendsto_id.const_mul (D i)
    rw [mul_zero] at this
    exact this.eventually (gt_mem_nhds hδ)
  obtain ⟨ε, ⟨h2, h3⟩, h4⟩ := ((h1.and (gt_mem_nhds one_pos)).filter_mono nhdsWithin_le_nhds |>.and
    (self_mem_nhdsWithin : Ioi (0 : ℝ) ∈ 𝓝[>] 0)).exists
  obtain ⟨g, hg, hi⟩ := hnear ε h4 h3
  exact ⟨g, hg, H _ fun i => by linarith [h2 i, hi i]⟩

section
variable (h : ∀ k, Life (st k) (F k))
include h

lemma value_nonneg {row : Row K} (hx : ∀ l r, row.seen = .unknown l r → l ≤ r) : 0 ≤ value F row :=
  div_nonneg (chance_nonneg h hx) (free_nonneg h _)

/-- As `value_update_ge`, for a bound that need not be above 0. -/
lemma value_update_ge' {k : K} {g : ℝ → ℝ} (hg : Life (st k) g) {row : Row K} (he : row.entry < ⊤) (hx : ∀ l r, row.seen = .unknown l r → l ≤ r)
    {v : ℝ} (hc : v ≤ chance (Function.update F k g) row.seen) : v / others F k row.entry ≤ value (Function.update F k g) row := by
  rcases le_or_gt 0 v with hv | hv
  · exact value_update_ge h hg he hv hc
  · exact (div_nonpos_of_nonpos_of_nonneg hv.le (others_nonneg h k _)).trans (value_nonneg (life_update h hg) hx)

/-- A chance with a factor of the law of `k` at the entry or later: at most what it is without `k`. -/
lemma value_le_without {k : K} {row : Row K} (he : row.entry < ⊤) {v : ℝ} (hc : chance F row.seen ≤ surv (F k) row.entry * v) :
    value F row ≤ v / others F k row.entry := by
  have h1 := others_pos h k he
  have h2 := (h k).surv_pos he
  unfold value
  rw [free_eq F k, div_le_div_iff₀ (mul_pos h2 h1) h1]
  nlinarith [mul_le_mul_of_nonneg_right hc h1.le]

lemma value_lt_without {k : K} {row : Row K} (he : row.entry < ⊤) {v : ℝ} (hc : chance F row.seen < surv (F k) row.entry * v) :
    value F row < v / others F k row.entry := by
  have h1 := others_pos h k he
  have h2 := (h k).surv_pos he
  unfold value
  rw [free_eq F k, div_lt_div_iff₀ (mul_pos h2 h1) h1]
  nlinarith [mul_lt_mul_of_pos_right hc h1]

/-- Another cause's window: at most the chance to be free of `k` at its start times its chance without `k`. -/
lemma within_le_share {k j : K} (hj : j ≠ k) (l r : EReal) :
    chance F (.within l r j) ≤ surv (F k) l * ∫ y in win l r, F j y * rest F k j y := by
  rw [← integral_const_mul]
  refine setIntegral_mono_on (first_integrable h j).integrableOn ((without_integrable h hj).const_mul _).integrableOn (measurable_win l r)
    fun y hy => ?_
  rw [others_eq F hj]
  have := mul_le_mul_of_nonneg_right ((h k).surv_anti hy.1.le) (mul_nonneg ((h j).nonneg y) (rest_nonneg h k j y))
  linarith

/-- A failure from `k` in a window has less than the chance of being free of the others at its start. -/
lemma within_lt [Nontrivial K] {k : K} {l r : EReal} (hlr : l < r) :
    chance F (.within l r k) < surv (F k) l * others F k l := by
  have hl : l < ⊤ := lt_of_lt_of_le hlr le_top
  refine lt_of_le_of_lt (within_mono h k le_rfl le_top) ?_
  -- the others are lower at some later age
  obtain ⟨j, hj⟩ := exists_ne k
  have ht : Tendsto (fun y : ℝ => others F k y) atTop (𝓝 0) := by
    refine squeeze_zero (fun y => others_nonneg h k y) (fun y => ?_) (h j).surv_atTop
    rw [others, ← Finset.mul_prod_erase _ _ (Finset.mem_erase.mpr ⟨hj, Finset.mem_univ j⟩)]
    exact mul_le_of_le_one_right ((h j).surv_nonneg _) (Finset.prod_le_one₀ (fun i _ => (h i).surv_nonneg _) fun i _ => (h i).surv_le_one _)
  obtain ⟨y₀, h1, -⟩ := EReal.lt_iff_exists_real_btwn.mp hl
  obtain ⟨y, h2, h3⟩ := ((ht.eventually (gt_mem_nhds (others_pos h k hl))).and (eventually_ge_atTop y₀)).exists
  have hy : l ≤ (y : EReal) := h1.le.trans (EReal.coe_le_coe_iff.mpr h3)
  rw [within_split h k hy le_top]
  have b1 := within_le h k hy
  have b2 := within_le h k (le_top : (y : EReal) ≤ ⊤)
  rw [(h k).surv_top, sub_zero] at b2
  have b3 := mul_lt_mul_of_pos_left h2 ((h k).surv_pos (EReal.coe_lt_top y))
  linarith

end

/-! ## Theorem 20, part 2 -/

/-- What part 2 of Theorem 20 asks of a row: a failure from `k` was in a window that opened at `τ₀` and holds `τ`; one from a cause not known, in a
window that opened then or before and holds `τ`; every other unit was last known to be running, or had its window end, at `τ₀` or before. No unit
entered after the first age that is known of it. -/
def AfterLook (k : K) (τ₀ : EReal) (τ : ℝ) (row : Row K) : Prop :=
  match row.seen with
  | .at y j => j ≠ k ∧ row.entry ≤ y ∧ (y : EReal) ≤ τ₀
  | .running y => row.entry ≤ y ∧ (y : EReal) ≤ τ₀
  | .within l r j => l < r ∧ row.entry ≤ l ∧ ((j = k ∧ l = τ₀ ∧ (τ : EReal) ≤ r) ∨ (j ≠ k ∧ r ≤ τ₀))
  | .unknown l r => l < r ∧ row.entry ≤ l ∧ l ≤ τ₀ ∧ (τ : EReal) ≤ r

/-- **Theorem 20, part 2** of multistate.rst, for any families: the cause `k` has no failure at a known age; all its windows, one at least, open at the
one age `τ₀`; and there is an age `τ > τ₀` that all of them hold, and those of a cause not known, which open at `τ₀` or before, hold too, while every
other unit was last known to be running, or had its window end, at `τ₀` or before. Units may have entered late. Whatever the laws of the others, there
is no best law of `k`, and so no best answer. -/
theorem laws_none_after_look [Nontrivial K] {m : ℕ} {rows : Fin m → Row K} (hn : ∀ i, 0 < (rows i).n) {J : Set (K → ℝ → ℝ)} {k : K}
    {G : Set (ℝ → ℝ)} (hJ : Allows J st k G) (hG : Gathers (st k) G) {τ₀ : EReal} {τ : ℝ} (hτ : τ₀ < τ) (hst : st k ≤ τ₀)
    (hrow : ∀ i, AfterLook k τ₀ τ (rows i)) (hex : ∃ i l r, (rows i).seen = .within l r k) :
    (∀ f ∈ J, 0 < lik rows f → ∃ g ∈ G, lik rows f < lik rows (Function.update f k g)) ∧ ¬∃ f, Best rows J f := by
  have main : ∀ f ∈ J, 0 < lik rows f → ∃ g ∈ G, lik rows f < lik rows (Function.update f k g) := by
    intro F hF hpos
    have h := hJ.life F hF
    have hx : ∀ i l r, (rows i).seen = .unknown l r → l ≤ r := fun i l r e => by
      have := hrow i; unfold AfterLook at this; rw [e] at this; exact this.1.le
    have hv : ∀ i, 0 < value F (rows i) := value_pos hn (fun i => value_nonneg h (hx i)) hpos
    have hτ₀ : τ₀ < ⊤ := hτ.trans (EReal.coe_lt_top τ)
    -- the numbers that the rows come near to
    let W : Seen K → ℝ := fun x => match x with
      | .at y j => F j y * rest F k j y
      | .running y => others F k y
      | .within l r j => if j = k then others F k τ₀ else ∫ y in win l r, F j y * rest F k j y
      | .unknown l _ => others F k l
    have hent : ∀ i, (rows i).entry < ⊤ := fun i => by
      have := hrow i
      unfold AfterLook at this
      split at this
      · exact lt_of_le_of_lt this.2.1 (EReal.coe_lt_top _)
      · exact lt_of_le_of_lt this.1 (EReal.coe_lt_top _)
      · exact lt_of_le_of_lt this.2.1 (this.1.trans_le le_top)
      · exact lt_of_le_of_lt this.2.1 (this.1.trans_le le_top)
    -- none is above its number, and those of `k` are below
    have up : ∀ i, chance F (rows i).seen ≤ surv (F k) (rows i).entry * W (rows i).seen ∧
        ((∃ l r, (rows i).seen = .within l r k) → chance F (rows i).seen < surv (F k) (rows i).entry * W (rows i).seen) := by
      intro i
      have hR := hrow i
      unfold AfterLook at hR
      cases e : (rows i).seen with
      | «at» y j =>
        rw [e] at hR
        obtain ⟨hj, he, -⟩ := hR
        refine ⟨?_, fun ⟨l, r, hh⟩ => by simp at hh⟩
        simp only [chance, W, others_eq F hj]
        have := mul_le_mul_of_nonneg_right ((h k).surv_anti he) (mul_nonneg ((h j).nonneg y) (rest_nonneg h k j y))
        linarith
      | running y =>
        rw [e] at hR
        refine ⟨?_, fun ⟨l, r, hh⟩ => by simp at hh⟩
        simp only [chance, W, free_eq F k]
        exact mul_le_mul_of_nonneg_right ((h k).surv_anti hR.1) (others_nonneg h k _)
      | within l r j =>
        rw [e] at hR
        obtain ⟨hlr, he, ⟨rfl, rfl, hr⟩ | ⟨hj, hr⟩⟩ := hR
        · have key : chance F (.within l r j) < surv (F j) (rows i).entry * others F j l :=
            (within_lt h hlr).trans_le (mul_le_mul_of_nonneg_right ((h j).surv_anti he) (others_nonneg h j _))
          simp only [W, ite_true]
          exact ⟨key.le, fun _ => key⟩
        · refine ⟨?_, fun ⟨l', r', hh⟩ => ?_⟩
          · simp only [W, ite_eq_right hj]
            exact (within_le_share h hj l r).trans (mul_le_mul_of_nonneg_right ((h k).surv_anti he)
              (setIntegral_nonneg (measurable_win _ _) fun y _ => mul_nonneg ((h j).nonneg y) (rest_nonneg h k j y)))
          · simp only [Seen.within.injEq] at hh; exact absurd hh.2.2 hj
      | unknown l r =>
        rw [e] at hR
        refine ⟨?_, fun ⟨l, r, hh⟩ => by simp at hh⟩
        simp only [chance, W]
        have h1 := free_nonneg h r
        have h2 := mul_le_mul_of_nonneg_right ((h k).surv_anti hR.2.1) (others_nonneg h k l)
        rw [free_eq F k l]; linarith
    refine better_of_near (C := fun i => W (rows i).seen / others F k (rows i).entry)
      (D := fun i => (3 + W (rows i).seen) / others F k (rows i).entry) hn hv
      (fun i => value_le_without h (hent i) (up i).1) ?_ fun ε h0 h1 => ?_
    · obtain ⟨i, hi⟩ := hex
      exact ⟨i, value_lt_without h (hent i) ((up i).2 hi)⟩
    -- a law of `k` that is, but for little, between `t` and `u`, just after `τ₀`
    obtain ⟨u', hu1, hu2⟩ := others_near h k hτ₀ (show others F k τ₀ - ε < others F k τ₀ by linarith)
    set u := min u' τ
    have hu3 : τ₀ < (u : EReal) := by
      rcases min_choice u' τ with e | e <;> simp only [u, e]
      exacts [hu1, hτ]
    have hu4 : others F k τ₀ - ε < others F k u := hu2.trans_le (others_anti h k (EReal.coe_le_coe_iff.mpr (min_le_left _ _)))
    obtain ⟨t, ht1, ht2⟩ := EReal.lt_iff_exists_real_btwn.mp hu3
    obtain ⟨g, hg, hl, hgt, hgu⟩ := hG t u (lt_of_le_of_lt hst ht1) (EReal.coe_lt_coe_iff.mp ht2) ε h0
    have hu := life_update h hl
    have early : ∀ {l : EReal}, l ≤ τ₀ → 1 - ε ≤ surv g l := fun hl' => hgt.trans (hl.surv_anti (hl'.trans ht1.le))
    have later : ∀ {r : EReal}, (τ : EReal) ≤ r → surv g r ≤ ε := fun hr =>
      (hl.surv_anti ((EReal.coe_le_coe_iff.mpr (min_le_right u' τ)).trans hr)).trans hgu
    refine ⟨g, hg, fun i => ?_⟩
    have hP := others_pos h k (hent i)
    have key : W (rows i).seen - (3 + W (rows i).seen) * ε ≤ chance (Function.update F k g) (rows i).seen := by
      have hR := hrow i
      unfold AfterLook at hR
      cases e : (rows i).seen with
      | «at» y j =>
        rw [e] at hR
        obtain ⟨hj, -, hy⟩ := hR
        simp only [chance, W, others_update_ne F hj, Function.update_of_ne hj]
        have := mul_le_mul_of_nonneg_right (early hy) (mul_nonneg ((h j).nonneg y) (rest_nonneg h k j y))
        linarith
      | running y =>
        rw [e] at hR
        simp only [chance, W, free_update]
        have := mul_le_mul_of_nonneg_right (early hR.2) (others_nonneg h k y)
        linarith
      | within l r j =>
        rw [e] at hR
        obtain ⟨hlr, he, ⟨rfl, rfl, hr⟩ | ⟨hj, hr⟩⟩ := hR
        · simp only [W, ite_true]
          have hur : (u : EReal) ≤ r := (EReal.coe_le_coe_iff.mpr (min_le_right u' τ)).trans hr
          refine le_trans ?_ ((within_ge hu j hu3.le).trans (within_mono hu j le_rfl hur))
          rw [others_update, Function.update_self]
          have a1 : 1 - 2 * ε ≤ surv g l - surv g u := by linarith [early (le_refl l)]
          have a2 := others_nonneg h j l
          have a3 := others_nonneg h j u
          have a4 := others_le_one h j u
          have a5 := mul_le_mul_of_nonneg_right a1 a3
          have a6 : 0 ≤ others F j l * ε := by positivity
          have a7 : others F j u * ε ≤ ε := mul_le_of_le_one_left h0.le a4
          linarith
        · simp only [W, ite_eq_right hj]
          have a0 : 0 ≤ ∫ y in win l r, F j y * rest F k j y :=
            setIntegral_nonneg (measurable_win _ _) fun y _ => mul_nonneg ((h j).nonneg y) (rest_nonneg h k j y)
          have a1 := within_update_ge h (l := l) hj hl hr
          have a2 := mul_le_mul_of_nonneg_right (early (le_refl τ₀)) a0
          linarith
      | unknown l r =>
        rw [e] at hR
        obtain ⟨hlr, -, hl', hr⟩ := hR
        simp only [chance, W, free_update]
        have a1 := mul_le_mul_of_nonneg_right (early hl') (others_nonneg h k l)
        have a2 := mul_le_of_le_one_right (hl.surv_nonneg r) (others_le_one h k r)
        have a3 := later hr
        linarith
    refine le_trans (le_of_eq ?_) (value_update_ge' h hl (hent i) (hx i) key)
    ring
  refine ⟨main, fun ⟨f, hf, hp, hbest⟩ => ?_⟩
  obtain ⟨g, hg, hlt⟩ := main f hf hp
  exact absurd (hbest _ (hJ.change f hf g hg)) (not_le.mpr hlt)

/-! ## Theorem 26 -/

/-- What Theorem 26 asks of what is known of a unit, of the causes `k` and `j` and the last window from `L` to `R`: a failure from `k` is in that window;
every other unit failed from `j`, or from a cause not known, in that window, or failed from `j` at `L` or before, or was last known to be running at `L`
or before. -/
def LastSeen (k : K) (L : EReal) (R : ℝ) : Seen K → Prop
  | .at y i => i ≠ k ∧ (y : EReal) ≤ L
  | .running y => (y : EReal) ≤ L
  | .within l r i => (l = L ∧ r = R) ∨ (i ≠ k ∧ l < r ∧ r ≤ L)
  | .unknown l r => l = L ∧ r = R

/-- What Theorem 26 asks of a row: that, and that the unit did not enter after the start. -/
def LastWindow (k : K) (L : EReal) (R : ℝ) (row : Row K) : Prop := row.entry = ⊥ ∧ LastSeen k L R row.seen

/-- What the proof of Theorem 26 says of each row: laws of `k` that gather at an age `t` of the last window give it a chance as near as one likes to one
that is no lower than it was, and higher for a failure from `k`. -/
lemma last_window_near (h : ∀ k, Life (st k) (F k)) {k j : K} (hjk : j ≠ k) (htwo : ∀ i, i = k ∨ i = j) {G : Set (ℝ → ℝ)} (hG : Gathers (st k) G)
    {L : EReal} {R : ℝ} (hLR : L < R) (hkp : 0 < chance F (.within L R k)) :
    ∃ W : Seen K → ℝ, (∀ x, LastSeen k L R x → chance F x ≤ W x ∧ ((∃ l r, x = .within l r k) → chance F x < W x)) ∧
      ∀ ε, 0 < ε → ∃ g ∈ G, Life (st k) g ∧ ∀ x, LastSeen k L R x → W x - (2 + W x) * ε ≤ chance (Function.update F k g) x := by
    have hoj : ∀ (F : K → ℝ → ℝ) l, others F k l = surv (F j) l := fun F l => by
      have : Finset.univ.erase k = {j} := by
        ext i; simp only [Finset.mem_erase, Finset.mem_univ, and_true, Finset.mem_singleton]
        exact ⟨fun hi => (htwo i).resolve_left hi, fun hi => hi ▸ hjk⟩
      simp [others, this]
    have hrest : ∀ l, rest F k j l = 1 := fun l => by
      have : (Finset.univ.erase j).erase k = ∅ := by
        ext i; simp only [Finset.mem_erase, Finset.mem_univ, and_true, Finset.notMem_empty, iff_false]
        rintro ⟨h1, h2⟩; exact (htwo i).elim h1 h2
      simp [rest, this]
    have hj := h j
    have hk := h k
    set p := chance F (.within L R k)
    set q := chance F (.within L R j)
    have hsum : p + q = surv (F k) L * surv (F j) L - surv (F k) R * surv (F j) R := by
      have h1 := free_split h hLR.le
      have h2 : (Finset.univ : Finset K) = {k, j} := by
        ext i; simpa using htwo i
      rw [h2, Finset.sum_pair hjk.symm, free_eq F k, free_eq F k, hoj, hoj] at h1
      linarith
    have hkR := hk.surv_pos (EReal.coe_lt_top R)
    have hjR := hj.surv_pos (EReal.coe_lt_top R)
    have hL : L < ⊤ := hLR.trans (EReal.coe_lt_top R)
    have hjL := hj.surv_pos hL
    -- the support of `k` starts before `R`
    have hskR : st k < R := by
      by_contra hcon
      refine hkp.ne' (setIntegral_eq_zero_of_forall_eq_zero fun y hy => ?_)
      rw [hk.zero y (hy.2.trans (not_lt.mp hcon)), zero_mul]
    -- an age at which to put all of `k`
    obtain ⟨t, ht1, ht2, hpt, hqt⟩ : ∃ t : ℝ, max L (st k) < (t : EReal) ∧ t ≤ R ∧ p < surv (F j) t ∧ q ≤ surv (F j) L - surv (F j) t := by
      have hqle : q ≤ surv (F j) L - surv (F j) R := by
        have h1 := within_le h j hLR.le
        have h2 := others_le_one h j L
        have h3 : 0 ≤ surv (F j) L - surv (F j) R := sub_nonneg.mpr (hj.surv_anti hLR.le)
        exact h1.trans (mul_le_of_le_one_right h3 h2)
      by_cases hc : p < surv (F j) R
      · exact ⟨R, max_lt hLR hskR, le_rfl, hc, hqle⟩
      · have hc := not_lt.mp hc
        set M := max L (st k)
        have hMR : M < R := max_lt hLR hskR
        -- `p` is below what `j` leaves at `M`
        have hpM : p < surv (F j) M := by
          have e : p = chance F (.within M R k) := by
            have : chance F (.within L M k) = 0 := setIntegral_eq_zero_of_forall_eq_zero fun y hy => by
              rcases le_max_iff.mp hy.2 with h' | h'
              · exact absurd hy.1 (not_lt.mpr h')
              · rw [hk.zero y h', zero_mul]
            rw [show p = _ from within_split h k (le_max_left L (st k)) hMR.le, this, zero_add]
          have h1 := within_le h k hMR.le
          rw [hoj] at h1
          have h2 := hj.surv_pos (hMR.trans (EReal.coe_lt_top R))
          have h3 := hk.surv_le_one M
          rw [e]
          refine lt_of_le_of_lt h1 ?_
          nlinarith
        have hq : p < surv (F j) L - q := by
          have h1 := mul_pos hkR hjR
          have h2 := mul_le_of_le_one_left hjL.le (hk.surv_le_one L)
          linarith
        obtain ⟨p', h1, h2⟩ := exists_between (lt_min hpM hq)
        obtain ⟨h3, h4⟩ := lt_min_iff.mp h2
        obtain ⟨u', hu1, hu2⟩ := hj.surv_near (hMR.trans (EReal.coe_lt_top R)) h3
        have hu : u' ≤ R := by
          by_contra hcon
          have := hj.surv_anti (EReal.coe_le_coe_iff.mpr (not_le.mp hcon).le)
          linarith
        obtain ⟨t, ht, e⟩ := intermediate_value_Icc' hu hj.surv_continuous.continuousOn (show p' ∈ Icc (surv (F j) R) (surv (F j) u') from
          ⟨by linarith, hu2.le⟩)
        simp only at e
        refine ⟨t, hu1.trans_le (EReal.coe_le_coe_iff.mpr ht.1), ht.2, by linarith, by linarith⟩
    have hLt : L < (t : EReal) := lt_of_le_of_lt (le_max_left _ _) ht1
    have htR : (t : EReal) ≤ R := EReal.coe_le_coe_iff.mpr ht2
    let W : Seen K → ℝ := fun x => match x with
      | .at y _ => F j y
      | .running y => surv (F j) y
      | .within l r i => if i = k then surv (F j) t else if l = L ∧ r = R then surv (F j) L - surv (F j) t else ∫ y in win l r, F j y
      | .unknown _ _ => surv (F j) L
    have up : ∀ x, LastSeen k L R x → chance F x ≤ W x ∧ ((∃ l r, x = .within l r k) → chance F x < W x) := by
      intro x hR
      cases x with
      | «at» y i' =>
        obtain rfl : i' = j := (htwo i').resolve_left hR.1
        exact ⟨mul_le_of_le_one_right (hj.nonneg y) (others_le_one h _ _), fun ⟨l, r, hh⟩ => by simp at hh⟩
      | running y =>
        refine ⟨?_, fun ⟨l, r, hh⟩ => by simp at hh⟩
        simp only [chance, W, free_eq F k, hoj]
        exact mul_le_of_le_one_left (hj.surv_nonneg _) (hk.surv_le_one _)
      | within l r i' =>
        by_cases hi : i' = k
        · subst hi
          obtain ⟨rfl, rfl⟩ := hR.resolve_right fun h => h.1 rfl
          simp only [W, ite_true]
          exact ⟨hpt.le, fun _ => hpt⟩
        · refine ⟨?_, fun ⟨l', r', hh⟩ => by simp only [Seen.within.injEq] at hh; exact absurd hh.2.2 hi⟩
          obtain rfl : i' = j := (htwo i').resolve_left hi
          simp only [W, ite_eq_right hi]
          split_ifs with hw
          · obtain ⟨rfl, rfl⟩ := hw; exact hqt
          · simpa [hrest] using within_le_without h hi l r
      | unknown l r =>
        obtain ⟨rfl, rfl⟩ := hR
        refine ⟨?_, fun ⟨l, r, hh⟩ => by simp at hh⟩
        simp only [chance, W]
        have h1 := free_nonneg h R
        have h2 := mul_le_of_le_one_left hjL.le (hk.surv_le_one l)
        rw [free_eq F k l, hoj]; linarith
    refine ⟨W, up, fun ε h0 => ?_⟩
    -- a law of `k` that is, but for little, just before `t`
    obtain ⟨u, hu1, hu2, hu3⟩ : ∃ u : ℝ, max L (st k) < (u : EReal) ∧ u < t ∧ surv (F j) u < surv (F j) t + ε := by
      have a1 := (hj.surv_continuous.tendsto t).eventually (gt_mem_nhds (show surv (F j) t < surv (F j) t + ε by linarith))
      have a2 := (continuous_coe_real_ereal.tendsto t).eventually (lt_mem_nhds ht1)
      obtain ⟨u, ⟨b1, b2⟩, b3⟩ := ((a1.and a2).filter_mono nhdsWithin_le_nhds |>.and (self_mem_nhdsWithin : Iio t ∈ 𝓝[<] t)).exists
      exact ⟨u, b2, b3, b1⟩
    have hLu : L < (u : EReal) := lt_of_le_of_lt (le_max_left _ _) hu1
    obtain ⟨g, hg, hl, hgu, hgt⟩ := hG u t (lt_of_le_of_lt (le_max_right _ _) hu1) hu2 ε h0
    have hu := life_update h hl
    have early : ∀ {l : EReal}, l ≤ L → 1 - ε ≤ surv g l := fun hl' => hgu.trans (hl.surv_anti (hl'.trans hLu.le))
    refine ⟨g, hg, hl, fun x hR => ?_⟩
    cases x with
    | «at» y i' =>
      obtain rfl : i' = j := (htwo i').resolve_left hR.1
      simp only [chance, W, others_update_ne F hR.1, Function.update_of_ne hR.1, hrest, mul_one]
      have := mul_le_mul_of_nonneg_right (early hR.2) (hj.nonneg y)
      linarith
    | running y =>
      simp only [chance, W, free_update, hoj]
      have := mul_le_mul_of_nonneg_right (early hR) (hj.surv_nonneg y)
      linarith
    | within l r i' =>
      by_cases hi : i' = k
      · subst hi
        obtain ⟨rfl, rfl⟩ := hR.resolve_right fun h => h.1 rfl
        simp only [W, ite_true]
        refine le_trans ?_ ((within_ge hu i' hLt.le).trans (within_mono hu i' le_rfl htR))
        rw [others_update, Function.update_self, hoj]
        have a1 : 1 - 2 * ε ≤ surv g l - surv g t := by linarith [early (le_refl l)]
        have a3 := hj.surv_nonneg t
        have a5 := mul_le_mul_of_nonneg_right a1 a3
        have a7 : surv (F j) t * ε ≤ ε := mul_le_of_le_one_left h0.le (hj.surv_le_one t)
        linarith
      · obtain rfl : i' = j := (htwo i').resolve_left hi
        simp only [W, ite_eq_right hi]
        split_ifs with hw
        · obtain ⟨rfl, rfl⟩ := hw
          refine le_trans ?_ ((within_update_ge h hi hl (le_refl (u : EReal))).trans (within_mono hu i' le_rfl
            (EReal.coe_le_coe_iff.mpr (hu2.le.trans ht2))))
          simp only [hrest, mul_one]
          have b1 : ∫ y in win l u, F i' y = surv (F i') l - surv (F i') u := by linarith [hj.surv_split hLu.le]
          rw [b1]
          have b2 : 0 ≤ surv (F i') l - surv (F i') u := sub_nonneg.mpr (hj.surv_anti hLu.le)
          have b3 := mul_le_mul_of_nonneg_right hgu b2
          have b4 : surv (F i') t ≤ surv (F i') u := hj.surv_anti (EReal.coe_le_coe_iff.mpr hu2.le)
          have b5 := mul_le_mul_of_nonneg_left b4 h0.le
          linarith
        · have hr := (hR.resolve_left hw).2.2
          have a1 := within_update_ge h (l := l) hi hl hr
          simp only [hrest, mul_one] at a1
          have a0 : 0 ≤ ∫ y in win l r, F i' y := setIntegral_nonneg (measurable_win _ _) fun y _ => hj.nonneg y
          have a2 := mul_le_mul_of_nonneg_right (early (le_refl L)) a0
          linarith
    | unknown l r =>
      obtain ⟨rfl, rfl⟩ := hR
      simp only [chance, W, free_update, hoj]
      have a1 := mul_le_mul_of_nonneg_right (early (le_refl l)) (hj.surv_nonneg l)
      have a2 := mul_le_of_le_one_right (hl.surv_nonneg R) (hj.surv_le_one R)
      have a3 := (hl.surv_anti htR).trans hgt
      linarith

/-- **Theorem 26** of multistate.rst, for any families: of two causes `k` and `j`, all the failures of `k`, one at least, are in one window from `L` to a
finite `R`, and every other unit is one of these: failed from `j`, or from a cause not known, in the same window; failed from `j` at `L` or before, at a
known age or in a window; last known to be running at `L` or before. Whatever the law of `j`, there is no best law of `k`, and so no best answer. -/
theorem laws_none_last_window {m : ℕ} {rows : Fin m → Row K} (hn : ∀ i, 0 < (rows i).n) {J : Set (K → ℝ → ℝ)} {k j : K} (hjk : j ≠ k)
    (htwo : ∀ i, i = k ∨ i = j) {G : Set (ℝ → ℝ)} (hJ : Allows J st k G) (hG : Gathers (st k) G) {L : EReal} {R : ℝ} (hLR : L < R)
    (hrow : ∀ i, LastWindow k L R (rows i)) (hex : ∃ i l r, (rows i).seen = .within l r k) :
    (∀ f ∈ J, 0 < lik rows f → ∃ g ∈ G, lik rows f < lik rows (Function.update f k g)) ∧ ¬∃ f, Best rows J f := by
  have main : ∀ f ∈ J, 0 < lik rows f → ∃ g ∈ G, lik rows f < lik rows (Function.update f k g) := by
    intro F hF hpos
    have h := hJ.life F hF
    have hx : ∀ i l r, (rows i).seen = .unknown l r → l ≤ r := fun i l r e => by
      have := (hrow i).2; rw [e] at this; obtain ⟨rfl, rfl⟩ := this; exact hLR.le
    have hv : ∀ i, 0 < value F (rows i) := value_pos hn (fun i => value_nonneg h (hx i)) hpos
    have hval : ∀ (F : K → ℝ → ℝ), (∀ k, Life (st k) (F k)) → ∀ i, value F (rows i) = chance F (rows i).seen := fun F h i => by
      rw [value, (hrow i).1, free_bot h, div_one]
    obtain ⟨i₀, l₀, r₀, e₀⟩ := hex
    have hkp : 0 < chance F (.within L R k) := by
      have h1 := hv i₀
      have h2 := (hrow i₀).2
      rw [hval F h i₀, e₀] at h1
      rw [e₀] at h2
      rcases h2 with ⟨rfl, rfl⟩ | h2
      · exact h1
      · exact absurd rfl h2.1
    obtain ⟨W, up, near⟩ := last_window_near h hjk htwo hG hLR hkp
    refine better_of_near (C := fun i => W (rows i).seen) (D := fun i => 2 + W (rows i).seen) hn hv
      (fun i => hval F h i ▸ (up _ (hrow i).2).1) ⟨i₀, hval F h i₀ ▸ (up _ (hrow i₀).2).2 ⟨l₀, r₀, e₀⟩⟩ fun ε h0 _ => ?_
    obtain ⟨g, hg, hl, hi⟩ := near ε h0
    exact ⟨g, hg, fun i => by rw [hval _ (life_update h hl) i]; exact hi _ (hrow i).2⟩
  refine ⟨main, fun ⟨f, hf, hp, hbest⟩ => ?_⟩
  obtain ⟨g, hg, hlt⟩ := main f hf hp
  exact absurd (hbest _ (hJ.change f hf g hg)) (not_le.mpr hlt)

end Surpyval.MultistateLaws
