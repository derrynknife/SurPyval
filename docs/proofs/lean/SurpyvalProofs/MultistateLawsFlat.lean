import SurpyvalProofs.MultistateLawsFamilies
import SurpyvalProofs.FirstPageMembers

/-!
# Causes with a law each, and windows: no best answer, by a law that flattens or a rate that grows

Theorem 20 of `docs/proofs/multistate.rst`, part 3 and its last sentence, on the Exponential and the Rayleigh.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.MultistateLaws

open FirstPageLaw FirstPageFamilies FirstPageRows FirstPageLooked

variable {K : Type*} [Fintype K] [DecidableEq K] {st : K → EReal} {F : K → ℝ → ℝ}

/-- If some laws of `k` bring every row to a limit, and the likelihood of the limits is higher than the present one, one of the laws is better. -/
lemma better_of_limit {m : ℕ} {rows : Fin m → Row K} {k : K} {g : ℕ → ℝ → ℝ} {C : Fin m → ℝ} (hC : ∀ i, 0 < C i)
    (hlt : lik rows F < ∏ i, C i ^ (rows i).n)
    (ht : ∀ i, Tendsto (fun a => value (Function.update F k (g a)) (rows i)) atTop (𝓝 (C i))) :
    ∃ a, lik rows F < lik rows (Function.update F k (g a)) := by
  have : Tendsto (fun a => lik rows (Function.update F k (g a))) atTop (𝓝 (∏ i, C i ^ (rows i).n)) :=
    tendsto_finsetProd _ fun i _ => (ht i).rpow_const (Or.inl (hC i).ne')
  exact (this.eventually (lt_mem_nhds hlt)).exists

/-- A window for `k` counts only from the start of the support. -/
lemma open_late (h : ∀ k, Life (st k) (F k)) {k : K} {l r : EReal} (hlr : l < r) (hr : st k < r) :
    chance F (.within l r k) = chance F (.within (max l (st k)) r k) := by
  rw [within_split h k (le_max_left l (st k)) (max_lt hlr hr).le]
  have : chance F (.within l (max l (st k)) k) = 0 := setIntegral_eq_zero_of_forall_eq_zero fun y hy => by
    rcases le_max_iff.mp hy.2 with h' | h'
    · exact absurd hy.1 (not_lt.mpr h')
    · rw [(h k).zero y h', zero_mul]
  rw [this, zero_add]

/-! ## A rate that grows without end -/

/-- The family `G` has laws of which ever less is left a while after any age, as a share of what was left at it. -/
def Speeds (s : EReal) (G : Set (ℝ → ℝ)) : Prop :=
  ∃ g : ℕ → ℝ → ℝ, (∀ i, g i ∈ G ∧ Life s (g i)) ∧
    ∀ (l : EReal) (t : ℝ), l < t → s < t → Tendsto (fun i => surv (g i) t / surv (g i) l) atTop (𝓝 0)

/-- What the last sentence of Theorem 20 asks of a row: a failure from `k`, or from a cause not known, in a window that opens when the unit entered, and
that ends in the support of `k`, which starts at `s`. -/
def AtOnce (k : K) (s : EReal) (row : Row K) : Prop :=
  match row.seen with
  | .within l r j => j = k ∧ l < r ∧ s < r ∧ row.entry = l
  | .unknown l r => l < r ∧ s < r ∧ row.entry = l
  | _ => False

/-- A row that no laws make certain: a failure known to be from `k`, or one from a cause not known in a window that ends. -/
def NotSure (k : K) (row : Row K) : Prop :=
  match row.seen with
  | .within _ _ j => j = k
  | .unknown _ r => r < ⊤
  | _ => False

/-- **Theorem 20, the last sentence**, for any families of which that of `k` has a rate that can grow without end. -/
theorem laws_none_at_once [Nontrivial K] {m : ℕ} {rows : Fin m → Row K} (hn : ∀ i, 0 < (rows i).n) {J : Set (K → ℝ → ℝ)} {k : K}
    {G : Set (ℝ → ℝ)} (hJ : Allows J st k G) (hG : Speeds (st k) G) (hrow : ∀ i, AtOnce k (st k) (rows i))
    (hex : ∃ i, NotSure k (rows i)) : ¬∃ f, Best rows J f := by
  rintro ⟨F, hF, hpos, hbest⟩
  have h := hJ.life F hF
  obtain ⟨g, hg, hfast⟩ := hG
  have hun : ∀ i l r, (rows i).seen = .unknown l r → l ≤ r := fun i l r e => by
    have := hrow i; unfold AtOnce at this; rw [e] at this; exact this.1.le
  have hv : ∀ i, 0 < value F (rows i) := value_pos hn (fun i => value_nonneg h (hun i)) hpos
  -- the share of a unit that is free of the others when `k` can come
  let C : Fin m → ℝ := fun i => match (rows i).seen with
    | .within l _ _ => others F k (max l (st k)) / others F k l
    | _ => 1
  have hfree : ∀ {F : K → ℝ → ℝ}, (∀ k, Life (st k) (F k)) → ∀ l, surv (F k) (max l (st k)) = surv (F k) l := fun h l => by
    rcases le_total l (st k) with h' | h'
    · rw [max_eq_right h', (h k).surv_start le_rfl, (h k).surv_start h']
    · rw [max_eq_left h']
  have hC : ∀ i, 0 < C i ∧ value F (rows i) ≤ C i ∧ (NotSure k (rows i) → value F (rows i) < C i) := by
    intro i
    have hR := hrow i
    unfold AtOnce at hR
    simp only [C, value]
    cases e : (rows i).seen with
    | «at» y j => rw [e] at hR; exact hR.elim
    | running y => rw [e] at hR; exact hR.elim
    | within l r j =>
      rw [e] at hR
      obtain ⟨rfl, hlr, hr, he⟩ := hR
      have hP := others_pos h j (hlr.trans_le le_top)
      have hS := (h j).surv_pos (hlr.trans_le le_top)
      have key : chance F (.within l r j) / free F l < others F j (max l (st j)) / others F j l := by
        rw [open_late h hlr hr, free_eq F j, div_lt_div_iff₀ (mul_pos hS hP) hP]
        have := within_lt h (k := j) (max_lt hlr hr)
        rw [hfree h] at this
        nlinarith [mul_lt_mul_of_pos_right this hP]
      simp only [he]
      exact ⟨div_pos (others_pos h j ((max_lt hlr hr).trans_le le_top)) hP, key.le, fun _ => key⟩
    | unknown l r =>
      rw [e] at hR
      refine ⟨one_pos, ?_, fun hs => ?_⟩
      · rw [hR.2.2, div_le_one (free_pos h (hR.1.trans_le le_top))]
        simp only [chance]; linarith [free_nonneg h r]
      · unfold NotSure at hs
        rw [e] at hs
        rw [hR.2.2, div_lt_one (free_pos h (hR.1.trans_le le_top))]
        simp only [chance]; linarith [free_pos h hs]
  have hlt : lik rows F < ∏ i, C i ^ (rows i).n := by
    obtain ⟨i, hi⟩ := hex
    exact Finset.prod_lt_prod₀ (fun i _ => rpow_pos_of_pos (hv i) _) (fun i _ => rpow_le_rpow (hv i).le (hC i).2.1 (hn i).le)
      ⟨i, Finset.mem_univ i, rpow_lt_rpow (hv i).le ((hC i).2.2 hi) (hn i)⟩
  obtain ⟨a, ha⟩ := better_of_limit (F := F) (k := k) (g := g) (fun i => (hC i).1) hlt fun i => by
    have hR := hrow i
    unfold AtOnce at hR
    simp only [C, value]
    cases e : (rows i).seen with
    | «at» y j => rw [e] at hR; exact hR.elim
    | running y => rw [e] at hR; exact hR.elim
    | within l r j =>
      rw [e] at hR
      obtain ⟨rfl, hlr, hr, he⟩ := hR
      simp only [he]
      set M := max l (st j)
      have hMr : M < r := max_lt hlr hr
      have hP := others_pos h j (hlr.trans_le le_top)
      refine tendsto_order.mpr ⟨fun c hc => ?_, fun c hc => Eventually.of_forall fun a => lt_of_le_of_lt ?_ hc⟩
      · -- an age just after the window opens
        obtain ⟨c', h1, h2⟩ := exists_between hc
        obtain ⟨t', h3, h4⟩ := others_near h j (hMr.trans_le le_top) ((lt_div_iff₀ hP).mp h2)
        obtain ⟨t, h5, h6⟩ := EReal.lt_iff_exists_real_btwn.mp (lt_min h3 hMr)
        have h7 : c' * others F j l < others F j t := h4.trans_le (others_anti h j (h6.le.trans (min_le_left _ _)))
        have h8 := (((hfast l t (lt_of_le_of_lt (le_max_left _ _) h5) (lt_of_le_of_lt (le_max_right _ _) h5)).const_sub 1).mul_const
          (others F j t / others F j l))
        rw [sub_zero, one_mul] at h8
        filter_upwards [h8.eventually (lt_mem_nhds (h1.trans ((lt_div_iff₀ hP).mpr h7)))] with a ha
        refine ha.trans_le ?_
        have hu := life_update h (hg a).2
        have hS := (hg a).2.surv_pos (hlr.trans_le le_top)
        rw [free_update, open_late hu hlr hr]
        have b1 := (within_ge hu j h5.le).trans (within_mono hu j le_rfl (h6.le.trans (min_le_right _ _)))
        have b2 := hfree hu l
        rw [others_update] at b1
        rw [b2] at b1
        rw [Function.update_self] at b1
        refine le_trans (le_of_eq ?_) (div_le_div_of_nonneg_right b1 (mul_pos hS hP).le)
        field_simp
      · have hu := life_update h (hg a).2
        have hS := (hg a).2.surv_pos (hlr.trans_le le_top)
        rw [free_update, open_late hu hlr hr, div_le_div_iff₀ (mul_pos hS hP) hP]
        have b1 := within_lt hu (k := j) hMr
        have b2 := hfree hu l
        rw [others_update] at b1
        rw [b2] at b1
        rw [Function.update_self] at b1
        nlinarith [mul_lt_mul_of_pos_right b1 hP]
    | unknown l r =>
      rw [e] at hR
      obtain ⟨hlr, hr, he⟩ := hR
      simp only [he, chance, free_update]
      have hP := others_pos h k (hlr.trans_le le_top)
      have h0 : Tendsto (fun a => surv (g a) r / surv (g a) l) atTop (𝓝 0) := by
        induction r with
        | bot => exact absurd hlr not_lt_bot
        | top => simp only [fun a => (hg a).2.surv_top, zero_div]; exact tendsto_const_nhds
        | coe t => exact hfast l t hlr hr
      have h1 := (h0.mul_const (others F k r / others F k l)).const_sub 1
      rw [zero_mul, sub_zero] at h1
      refine h1.congr fun a => ?_
      have hS := (hg a).2.surv_pos (hlr.trans_le le_top)
      field_simp
  exact absurd (hbest _ (hJ.change F hF _ (hg a).1)) (not_le.mpr ha)

/-- The Exponential (`β = 1`) and the Rayleigh (`β = 2`), or any Weibull of a given shape `β`: the survival is `exp (-λ x ^ β)`, with `λ = e ^ a`. -/
def rateFamily (β : ℝ) : Set (ℝ → ℝ) := {f | ∃ a : ℝ, f = scaleDens .log FirstPageMembers.smallest a β}

lemma rate_surv {a β : ℝ} (hβ : 0 < β) {x : ℝ} (hx : 0 < x) :
    surv (scaleDens .log FirstPageMembers.smallest a β) x = exp (-(exp a * x ^ β)) := by
  rw [scale_surv (c := .log) hβ (EReal.coe_lt_coe_iff.mpr hx)]
  simp only [FirstPageMembers.smallest, Clock.at]
  rw [exp_add, rpow_def_of_pos hx, mul_comm β]; ring_nf

lemma rate_speeds {β : ℝ} (hβ : 0 < β) : Speeds (start .log) (rateFamily β) := by
  have hl : ∀ i : ℕ, Life (start .log) (scaleDens .log FirstPageMembers.smallest i β) := fun i => scale_life hβ
  refine ⟨fun i => scaleDens .log FirstPageMembers.smallest i β, fun i => ⟨⟨_, rfl⟩, hl i⟩, fun l t hlt ht => ?_⟩
  have ht0 : 0 < t := EReal.coe_lt_coe_iff.mp ht
  have grow : ∀ u : ℝ, 0 < u → Tendsto (fun i : ℕ => exp (-(exp i * u))) atTop (𝓝 0) := fun u hu =>
    tendsto_exp_neg_atTop_nhds_zero.comp ((tendsto_exp_atTop.comp tendsto_natCast_atTop_atTop).atTop_mul_const hu)
  rcases le_or_gt l (start .log) with h | h
  · refine (grow (t ^ β) (rpow_pos_of_pos ht0 β)).congr fun i => ?_
    rw [(hl i).surv_start h, div_one, rate_surv hβ ht0]
  · lift l to ℝ using ⟨ne_top_of_lt hlt, ne_bot_of_gt h⟩
    have hl0 : 0 < l := EReal.coe_lt_coe_iff.mp h
    refine (grow (t ^ β - l ^ β) (sub_pos.mpr (rpow_lt_rpow hl0.le (EReal.coe_lt_coe_iff.mp hlt) hβ))).congr fun i => ?_
    rw [rate_surv hβ ht0, rate_surv hβ hl0, ← exp_sub]; congr 1; ring

/-- **Theorem 20, the last sentence** of multistate.rst. One of two or more causes, `k`, is an Exponential or a Rayleigh, and the others have any families
of laws with a density above 0 on their supports. Every failure is from `k`, or from a cause not known, in a window that opens when the unit entered (at the
start, or later), and no unit is known to have run; and one failure at least is known to be from `k`, or its window ends. Then there is no best answer. -/
theorem causes_none_at_once [Nontrivial K] {m : ℕ} {rows : Fin m → Row K} (hn : ∀ i, 0 < (rows i).n) {𝒢 : K → Set (ℝ → ℝ)}
    (h𝒢 : ∀ k, ∀ f ∈ 𝒢 k, Life (st k) f) {k : K} {β : ℝ} (hβ : 0 < β) (hk : 𝒢 k = rateFamily β) (hsk : st k = start .log)
    (hrow : ∀ i, AtOnce k (start .log) (rows i)) (hex : ∃ i, NotSure k (rows i)) : ¬∃ f, Best rows (lawsOf 𝒢) f := by
  have hG : Speeds (st k) (𝒢 k) := by rw [hk, hsk]; exact rate_speeds hβ
  exact laws_none_at_once hn (allows_of_family h𝒢 k) hG (by rw [hsk]; exact hrow) hex

/-! ## A law that flattens -/

/-- What part 3 of Theorem 20 asks of a row, where the support of `k` starts at `s`: a failure from `k` was found at a first look, at an age `r`; no
cause is not known; every other unit failed at a known age or in a window that opened after the start, or was still running. No unit entered late. -/
def FirstLook (k : K) (s : EReal) (row : Row K) : Prop :=
  row.entry = ⊥ ∧ match row.seen with
    | .at y j => j ≠ k ∧ s < y
    | .running y => s < y
    | .within l r j => (j = k ∧ l ≤ s ∧ s < r ∧ r < ⊤) ∨ (j ≠ k ∧ s < l ∧ l < r)
    | .unknown _ _ => False

/-- The age at which the unit was looked at (of a failure from `k`), or to which it was known to be running. -/
noncomputable def lookAge (k : K) (row : Row K) : ℝ :=
  match row.seen with
  | .at y _ => y
  | .running y => y
  | .within l r j => if j = k then r.toReal else l.toReal
  | .unknown l _ => l.toReal

/-- The unit was found failed from `k`. -/
def Own (k : K) (row : Row K) : Prop := ∃ l r, row.seen = .within l r k

open Classical in
/-- The rows of the cause `k` alone, in the time of the first page: its own failures as they are, and every other unit as still running. -/
noncomputable def aloneRow (c : Clock) (k : K) (row : Row K) : TimeRow :=
  ⟨if Own k row then .within ⊥ (c.at (lookAge k row) : ℝ) else .within (c.at (lookAge k row) : ℝ) ⊤, row.n⟩

omit [Fintype K] [DecidableEq K] in
lemma within_own {k : K} {row : Row K} {l r : EReal} {j : K} (e : row.seen = .within l r j) : Own k row ↔ j = k := by
  constructor
  · rintro ⟨l', r', h⟩
    rw [e] at h; simp only [Seen.within.injEq] at h; exact h.2.2
  · rintro rfl; exact ⟨l, r, e⟩

open Classical in
/-- **Theorem 20, part 3** of multistate.rst. The causes have any families of laws with a density above 0 on their supports, that of `k` all the laws of a
location and a slope, on the age or its log (`c`). The failures from `k`, one at least, were all found at a first look; no cause is not known; every other
cause's windows open after the start; some other unit is there. The rows alone have no best answer by the second part of the first page's Theorem 3: the
units found failed have a mean `y` not above that of those still running, and their ages are not all one. Then there is no best answer. -/
theorem causes_none_flat {m : ℕ} {rows : Fin m → Row K} (hn : ∀ i, 0 < (rows i).n) {𝒢 : K → Set (ℝ → ℝ)}
    (h𝒢 : ∀ k, ∀ f ∈ 𝒢 k, Life (st k) f) {k : K} {c : Clock} {L : Law} (hk : 𝒢 k = scaleFamily c L) (hsk : st k = start c)
    (hrow : ∀ i, FirstLook k (start c) (rows i)) (hown : ∃ i, Own k (rows i)) (hother : ∃ i, ¬Own k (rows i))
    (hmean : (∑ i with Own k (rows i), (rows i).n * c.at (lookAge k (rows i))) / (∑ i with Own k (rows i), (rows i).n)
      ≤ (∑ i with ¬Own k (rows i), (rows i).n * c.at (lookAge k (rows i))) / ∑ i with ¬Own k (rows i), (rows i).n)
    (hages : ∃ i i', lookAge k (rows i) ≠ lookAge k (rows i')) : ¬∃ f, Best rows (lawsOf 𝒢) f := by
  rintro ⟨F, hF, hpos, hbest⟩
  have hJ := allows_of_family h𝒢 k
  have h := hJ.life F hF
  obtain ⟨a, b, hb, hFk⟩ : F k ∈ scaleFamily c L := hk ▸ hF k
  have hun : ∀ i l r, (rows i).seen = .unknown l r → l ≤ r := fun i l r e => by
    have := (hrow i).2; rw [e] at this; exact this.elim
  have hval : ∀ {F : K → ℝ → ℝ}, (∀ k, Life (st k) (F k)) → ∀ i, value F (rows i) = chance F (rows i).seen := fun h i => by
    rw [value, (hrow i).1, free_bot h, div_one]
  have hv : ∀ i, 0 < value F (rows i) := value_pos hn (fun i => value_nonneg h (hun i)) hpos
  -- the ages are in the support
  have hage : ∀ i, start c < (lookAge k (rows i) : EReal) := fun i => by
    have := (hrow i).2
    unfold lookAge
    split <;> rename_i e <;> rw [e] at this
    · exact this.2
    · exact this
    · split_ifs with hj
      · obtain ⟨-, -, h1, h2⟩ := this.resolve_right fun h => h.1 hj
        rwa [EReal.coe_toReal h2.ne (ne_bot_of_gt h1)]
      · obtain ⟨-, h1, h2⟩ := this.resolve_left fun h => hj h.1
        rwa [EReal.coe_toReal (ne_top_of_lt h2) (ne_bot_of_gt h1)]
    · exact this.elim
  set u : Fin m → ℝ := fun i => c.at (lookAge k (rows i))
  have hu : ∃ i i', u i ≠ u i' := by
    obtain ⟨i, i', hne⟩ := hages
    refine ⟨i, i', ?_⟩
    rcases lt_or_gt_of_ne hne with h' | h'
    · exact (at_strict (hage i) h').ne
    · exact (at_strict (hage i') h').ne'
  -- the rows alone, on the first page
  set T : List TimeRow := List.ofFn fun i => aloneRow c k (rows i)
  have hmem : ∀ t ∈ T, ∃ i, t = aloneRow c k (rows i) := fun t ht => by
    obtain ⟨i, rfl⟩ := (List.mem_ofFn' _ _).mp ht; exact ⟨i, rfl⟩
  have legal : ∀ t ∈ T, t.Legal := fun t ht => by
    obtain ⟨i, rfl⟩ := hmem t ht
    refine ⟨hn i, ?_⟩
    unfold aloneRow
    split_ifs
    · exact ⟨EReal.bot_lt_coe _, fun h => absurd h.2 (EReal.coe_ne_top _)⟩
    · exact ⟨EReal.coe_lt_top _, fun h => absurd h.1 (EReal.coe_ne_bot _)⟩
  have looked : ∀ t ∈ T, Looked t := fun t ht => by
    obtain ⟨i, rfl⟩ := hmem t ht
    unfold aloneRow Looked
    split_ifs
    · exact Or.inl rfl
    · exact Or.inr rfl
  have hw : ∀ i, foundW (aloneRow c k (rows i)) = (if Own k (rows i) then (rows i).n else 0) ∧
      runW (aloneRow c k (rows i)) = (if ¬Own k (rows i) then (rows i).n else 0) ∧ lookTime (aloneRow c k (rows i)) = u i := fun i => by
    unfold aloneRow
    by_cases ho : Own k (rows i)
    · simp only [ho, ite_true, not_true, ite_false]
      exact ⟨rfl, rfl, EReal.toReal_coe _⟩
    · simp only [ho, ite_false, not_false_iff, ite_true]
      exact ⟨rfl, rfl, EReal.toReal_coe _⟩
  have eF : meanFound T = (∑ i with Own k (rows i), (rows i).n * u i) / ∑ i with Own k (rows i), (rows i).n := by
    simp only [meanFound, T, List.map_ofFn, List.sum_ofFn, Function.comp_def, hw, ite_mul, zero_mul, Finset.sum_filter]
  have eR : meanRunning T = (∑ i with ¬Own k (rows i), (rows i).n * u i) / ∑ i with ¬Own k (rows i), (rows i).n := by
    simp only [meanRunning, T, List.map_ofFn, List.sum_ofFn, Function.comp_def, hw, ite_mul, zero_mul, Finset.sum_filter]
  have hle : meanFound T ≤ meanRunning T := by rw [eF, eR]; exact hmean
  -- no one time explains them all
  have hnone : ¬∃ t : ℝ, ∀ row ∈ T, row.Explained t := by
    rintro ⟨t, ht⟩
    have h1 : ∀ i, Own k (rows i) → t ≤ u i := fun i hi => by
      have := ht _ ((List.mem_ofFn' _ _).mpr ⟨i, rfl⟩)
      unfold aloneRow TimeRow.Explained at this
      simp only [hi, ite_true] at this
      exact EReal.coe_le_coe_iff.mp this.2
    have h2 : ∀ i, ¬Own k (rows i) → u i ≤ t := fun i hi => by
      have := ht _ ((List.mem_ofFn' _ _).mpr ⟨i, rfl⟩)
      unfold aloneRow TimeRow.Explained at this
      simp only [hi, ite_false] at this
      exact EReal.coe_le_coe_iff.mp this.1
    have p1 : 0 < ∑ i with Own k (rows i), (rows i).n := Finset.sum_pos (fun i _ => hn i) (hown.imp fun i hi => by simpa using hi)
    have p2 : 0 < ∑ i with ¬Own k (rows i), (rows i).n := Finset.sum_pos (fun i _ => hn i) (hother.imp fun i hi => by simpa using hi)
    rw [div_le_div_iff₀ p1 p2] at hmean
    have b1 : ∑ i with Own k (rows i), (rows i).n * t ≤ ∑ i with Own k (rows i), (rows i).n * u i :=
      Finset.sum_le_sum fun i hi => mul_le_mul_of_nonneg_left (h1 i (Finset.mem_filter.mp hi).2) (hn i).le
    have b2 : ∑ i with ¬Own k (rows i), (rows i).n * u i ≤ ∑ i with ¬Own k (rows i), (rows i).n * t :=
      Finset.sum_le_sum fun i hi => mul_le_mul_of_nonneg_left (h2 i (Finset.mem_filter.mp hi).2) (hn i).le
    rw [← Finset.sum_mul] at b1 b2
    have hall : ∀ i, u i = t := by
      by_contra! hcon
      obtain ⟨i, hi⟩ := hcon
      by_cases ho : Own k (rows i)
      · have b3 : ∑ i with Own k (rows i), (rows i).n * t < ∑ i with Own k (rows i), (rows i).n * u i :=
          Finset.sum_lt_sum (fun i hi => mul_le_mul_of_nonneg_left (h1 i (Finset.mem_filter.mp hi).2) (hn i).le)
            ⟨i, by simpa using ho, mul_lt_mul_of_pos_left (lt_of_le_of_ne (h1 i ho) (Ne.symm hi)) (hn i)⟩
        rw [← Finset.sum_mul] at b3
        nlinarith [mul_lt_mul_of_pos_right b3 p2, mul_le_mul_of_nonneg_right b2 p1.le]
      · have b3 : ∑ i with ¬Own k (rows i), (rows i).n * u i < ∑ i with ¬Own k (rows i), (rows i).n * t :=
          Finset.sum_lt_sum (fun i hi => mul_le_mul_of_nonneg_left (h2 i (Finset.mem_filter.mp hi).2) (hn i).le)
            ⟨i, by simpa using ho, mul_lt_mul_of_pos_left (lt_of_le_of_ne (h2 i ho) hi) (hn i)⟩
        rw [← Finset.sum_mul] at b3
        nlinarith [mul_lt_mul_of_pos_right b3 p1, mul_le_mul_of_nonneg_right b1 p2.le]
    obtain ⟨i, i', hne⟩ := hu
    exact hne ((hall i).trans (hall i').symm)
  obtain ⟨a₀, s, hs, -, hflat, -⟩ := best_flat L legal looked hnone
  have hell : ell L T (-a, b) < ell L T (a₀, 0) := by
    have := hflat (-a, b) (show (0 : ℝ) < b from hb)
    have h2 : b * (s * (meanFound T - meanRunning T)) ≤ 0 :=
      mul_nonpos_of_nonneg_of_nonpos hb.le (mul_nonpos_of_nonneg_of_nonpos hs.le (by linarith))
    simp only at this; linarith
  -- the same as products
  let A : ℝ → ℝ → Fin m → ℝ := fun a b i => if Own k (rows i) then L.F (b * u i + a) else 1 - L.F (b * u i + a)
  have hA : ∀ a b i, 0 < A a b i := fun a b i => by
    simp only [A]; split_ifs
    exacts [L.F_pos _, sub_pos.mpr (L.F_lt_one _)]
  have eell : ∀ a b, ∏ i, A a b i ^ (rows i).n = exp (ell L T (-a, b)) := fun a b => by
    rw [ell, List.map_ofFn, List.sum_ofFn, exp_sum]
    refine Finset.prod_congr rfl fun i _ => ?_
    rw [rpow_def_of_pos (hA a b i), Function.comp_apply, TimeRow.value, aloneRow]
    simp only [A]
    split_ifs
    · simp only [place_bot, place_coe, Law.chance, Law.Fe_coe, Law.Fe_bot, sub_zero, sub_neg_eq_add]; rw [mul_comm (log _)]
    · simp only [place_top, place_coe, Law.chance, Law.Fe_coe, Law.Fe_top, sub_neg_eq_add]; rw [mul_comm (log _)]
  have hprod : ∏ i, A a b i ^ (rows i).n < ∏ i, A (-a₀) 0 i ^ (rows i).n := by
    rw [eell, eell, neg_neg]; exact exp_lt_exp.mpr hell
  -- what the others leave
  let W : Seen K → ℝ := fun x => match x with
    | .at y j => F j y * rest F k j y
    | .running y => others F k y
    | .within l r j => if j = k then others F k (start c) else ∫ y in win l r, F j y * rest F k j y
    | .unknown _ _ => 1
  have hstart : start c < ⊤ := hsk ▸ (h k).start
  have up : ∀ i, value F (rows i) ≤ A a b i * W (rows i).seen := by
    intro i
    have hR := (hrow i).2
    have hx := hage i
    rw [hval h i]
    cases e : (rows i).seen with
    | «at» y j =>
      rw [e] at hR
      have ho : ¬Own k (rows i) := fun ⟨l, r, h⟩ => by rw [e] at h; simp at h
      have ex : lookAge k (rows i) = y := by simp [lookAge, e]
      simp only [chance, W, others_eq F hR.1, A, ho, ite_false, u, ex]
      rw [hFk, scale_surv hb hR.2]
      exact (mul_left_comm _ _ _).le
    | running y =>
      rw [e] at hR
      have ho : ¬Own k (rows i) := fun ⟨l, r, h⟩ => by rw [e] at h; simp at h
      have ex : lookAge k (rows i) = y := by simp [lookAge, e]
      simp only [chance, W, free_eq F k, A, ho, ite_false, u, ex]
      rw [hFk, scale_surv hb hR]
    | within l r j =>
      rw [e] at hR
      by_cases hj : j = k
      · subst hj
        obtain ⟨-, h1, h2, h3⟩ := hR.resolve_right fun h => h.1 rfl
        lift r to ℝ using ⟨h3.ne, ne_bot_of_gt h2⟩
        have ho : Own j (rows i) := ⟨l, r, e⟩
        have ex : lookAge j (rows i) = r := by simp [lookAge, e]
        simp only [W, ite_true, A, ho, u, ex]
        rw [open_late h (lt_of_le_of_lt h1 h2) (hsk ▸ h2), hsk, max_eq_right h1]
        refine (within_le h j h2.le).trans (le_of_eq ?_)
        rw [(h j).surv_start (hsk ▸ le_rfl), hFk, scale_surv hb h2]; ring
      · obtain ⟨-, h1, h2⟩ := hR.resolve_left fun h => hj h.1
        lift l to ℝ using ⟨ne_top_of_lt h2, ne_bot_of_gt h1⟩
        have ho : ¬Own k (rows i) := fun h => hj ((within_own e).mp h)
        have ex : lookAge k (rows i) = l := by simp [lookAge, e, hj]
        simp only [W, hj, ite_false, A, ho, u, ex]
        refine (within_le_share h hj l r).trans (le_of_eq ?_)
        rw [hFk, scale_surv hb h1]
    | unknown l r => rw [e] at hR; exact hR.elim
  have hW : ∀ i, 0 < W (rows i).seen := fun i => by
    have h1 := (hv i).trans_le (up i)
    exact (pos_iff_pos_of_mul_pos h1).mp (hA a b i)
  have hlt : lik rows F < ∏ i, (A (-a₀) 0 i * W (rows i).seen) ^ (rows i).n := by
    refine lt_of_le_of_lt (Finset.prod_le_prod₀ (fun i _ => rpow_nonneg (hv i).le _) fun i _ => rpow_le_rpow (hv i).le (up i) (hn i).le) ?_
    simp only [mul_rpow (hA _ _ _).le (hW _).le, Finset.prod_mul_distrib]
    exact mul_lt_mul_of_pos_right hprod (Finset.prod_pos fun i _ => rpow_pos_of_pos (hW i) _)
  -- laws that flatten
  have hβ : ∀ i : ℕ, (0 : ℝ) < 1 / (i + 1) := fun i => by positivity
  set g : ℕ → ℝ → ℝ := fun i => scaleDens c L (-a₀) (1 / (i + 1))
  have hg : ∀ i, g i ∈ 𝒢 k ∧ Life (st k) (g i) := fun i => ⟨hk ▸ ⟨_, _, hβ i, rfl⟩, hsk ▸ scale_life (hβ i)⟩
  have hSlim : ∀ x : ℝ, start c < (x : EReal) → Tendsto (fun i => surv (g i) x) atTop (𝓝 (1 - L.F (-a₀))) := fun x hx => by
    have h1 : Tendsto (fun i : ℕ => 1 / ((i : ℝ) + 1) * c.at x + -a₀) atTop (𝓝 (0 * c.at x + -a₀)) :=
      (tendsto_one_div_add_atTop_nhds_zero_nat.mul_const _).add_const _
    rw [zero_mul, zero_add] at h1
    refine (((L.continuous_F.tendsto _).comp h1).const_sub 1).congr fun i => ?_
    rw [Function.comp_apply, scale_surv (hβ i) hx]
  obtain ⟨n, hbetter⟩ := better_of_limit (F := F) (k := k) (g := g) (fun i => mul_pos (hA (-a₀) 0 i) (hW i)) hlt fun i => by
    have hR := (hrow i).2
    have hx := hage i
    simp only [fun n => hval (life_update h (hg n).2) i]
    cases e : (rows i).seen with
    | «at» y j =>
      rw [e] at hR
      have ho : ¬Own k (rows i) := fun ⟨l, r, h⟩ => by rw [e] at h; simp at h
      simp only [chance, W, others_update_ne F hR.1, Function.update_of_ne hR.1, A, ho, ite_false, zero_mul, zero_add]
      refine ((hSlim y hR.2).mul_const (F j y * rest F k j y)).congr fun n => by ring
    | running y =>
      rw [e] at hR
      have ho : ¬Own k (rows i) := fun ⟨l, r, h⟩ => by rw [e] at h; simp at h
      simp only [chance, W, free_update, A, ho, ite_false, zero_mul, zero_add]
      exact (hSlim y hR).mul_const _
    | within l r j =>
      rw [e] at hR
      by_cases hj : j = k
      · subst hj
        obtain ⟨-, h1, h2, h3⟩ := hR.resolve_right fun h => h.1 rfl
        lift r to ℝ using ⟨h3.ne, ne_bot_of_gt h2⟩
        have ho : Own j (rows i) := ⟨l, r, e⟩
        simp only [W, ite_true, A, ho, zero_mul, zero_add]
        have hP := others_pos h j hstart
        have hF0 := L.F_pos (-a₀)
        have eq : ∀ n, chance (Function.update F j (g n)) (.within l r j) = chance (Function.update F j (g n)) (.within (start c) r j) := fun n => by
          rw [open_late (life_update h (hg n).2) (lt_of_le_of_lt h1 h2) (hsk ▸ h2), hsk, max_eq_right h1]
        simp only [eq]
        refine tendsto_order.mpr ⟨fun v hv' => ?_, fun v hv' => ?_⟩
        · obtain ⟨v', h4, h5⟩ := exists_between hv'
          obtain ⟨t', h6, h7⟩ := others_near h j hstart (show v' / L.F (-a₀) < others F j (start c) by rw [div_lt_iff₀ hF0]; linarith)
          set t := min t' r
          have h8 : start c < (t : EReal) := by
            rcases min_choice t' r with e | e <;> simp only [t, e]
            exacts [h6, h2]
          have h9 : v < L.F (-a₀) * others F j t := by
            have := h7.trans_le (others_anti h j (EReal.coe_le_coe_iff.mpr (min_le_left t' r)))
            rw [div_lt_iff₀ hF0] at this
            linarith
          have h10 := ((hSlim t h8).const_sub 1).mul_const (others F j t)
          rw [sub_sub_cancel] at h10
          filter_upwards [h10.eventually (lt_mem_nhds h9)] with n hn
          have hu := life_update h (hg n).2
          refine hn.trans_le (le_trans ?_ ((within_ge hu j h8.le).trans (within_mono hu j le_rfl (EReal.coe_le_coe_iff.mpr (min_le_right t' r)))))
          rw [others_update, Function.update_self, (hg n).2.surv_start (l := start c) (hsk ▸ le_rfl)]
        · have h10 := ((hSlim r h2).const_sub 1).mul_const (others F j (start c))
          rw [sub_sub_cancel] at h10
          filter_upwards [h10.eventually (gt_mem_nhds hv')] with n hn
          refine lt_of_le_of_lt ((within_le (life_update h (hg n).2) j h2.le).trans (le_of_eq ?_)) hn
          rw [others_update, Function.update_self, (hg n).2.surv_start (l := start c) (hsk ▸ le_rfl)]
      · obtain ⟨-, h1, h2⟩ := hR.resolve_left fun h => hj h.1
        have ho : ¬Own k (rows i) := fun h => hj ((within_own e).mp h)
        simp only [chance, W, hj, ite_false, A, ho, zero_mul, zero_add]
        rw [← integral_const_mul]
        refine tendsto_integral_of_dominated_convergence (fun y => F j y * rest F k j y)
          (fun n => (first_integrable (life_update h (hg n).2) j).integrableOn.aestronglyMeasurable) (without_integrable h hj).integrableOn
          (fun n => ae_of_all _ fun y => ?_) ?_
        · have a1 := mul_nonneg ((h j).nonneg y) (rest_nonneg h k j y)
          rw [others_update_ne F hj, Function.update_of_ne hj, Real.norm_eq_abs, mul_left_comm, abs_of_nonneg
            (mul_nonneg ((hg n).2.surv_nonneg _) a1)]
          exact mul_le_of_le_one_left a1 ((hg n).2.surv_le_one _)
        · refine (ae_restrict_iff' (measurable_win _ _)).mpr (ae_of_all _ fun y hy => ?_)
          refine ((hSlim y (h1.trans hy.1)).mul_const (F j y * rest F k j y)).congr fun n => ?_
          rw [others_update_ne F hj, Function.update_of_ne hj]; ring
    | unknown l r => rw [e] at hR; exact hR.elim
  exact absurd (hbest _ (hJ.change F hF _ (hg n).1)) (not_le.mpr hbetter)

end Surpyval.MultistateLaws

#print axioms Surpyval.MultistateLaws.causes_none_at_once
#print axioms Surpyval.MultistateLaws.causes_none_flat
