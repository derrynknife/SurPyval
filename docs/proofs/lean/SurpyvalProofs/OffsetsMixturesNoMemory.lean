import SurpyvalProofs.GeneralBest
import SurpyvalProofs.OffsetsMixturesHeld

/-!
# An Exponential or a Gompertz with an offset: the best offset is the first failure

Theorem 2 (b) of `docs/proofs/offsets_mixtures.rst`. The first section is about any likelihood that never falls as the offset
rises to `x₁` with the other parameters held. Then come the Exponential, on exact failures, running units and ranges with any
windows as the theorem names them, and the Gompertz on exact failures and running units with any late entry.
-/

open Real Set Filter Topology

namespace Surpyval.OffsetsMixturesNoMemory

open GeneralBest OffsetsMixturesHeld

/-! ## Any likelihood that never falls as the offset rises -/

section
variable {Θ : Type*} {f : ℝ → Θ → ℝ} {S : Set Θ} {x₁ : ℝ}

/-- `f γ θ` as a function of the pair. -/
def both (f : ℝ → Θ → ℝ) (q : ℝ × Θ) : ℝ := f q.1 q.2

lemma best_at_first_iff (h : ∀ θ ∈ S, MonotoneOn (fun γ => f γ θ) (Iic x₁)) {θ : Θ} :
    Highest (both f) (Iic x₁ ×ˢ S) (x₁, θ) ↔ Highest (f x₁) S θ :=
  ⟨fun ⟨hm, ht⟩ => ⟨hm.2, fun θ' h' => ht (x₁, θ') ⟨mem_Iic.mpr le_rfl, h'⟩⟩, fun ⟨hm, ht⟩ => ⟨⟨mem_Iic.mpr le_rfl, hm⟩, fun q hq =>
    (h q.2 hq.2 hq.1 (mem_Iic.mpr le_rfl) hq.1).trans (ht q.2 hq.2)⟩⟩

lemma best_exists_iff (h : ∀ θ ∈ S, MonotoneOn (fun γ => f γ θ) (Iic x₁)) :
    (∃ q, Highest (both f) (Iic x₁ ×ˢ S) q) ↔ ∃ θ, Highest (f x₁) S θ := by
  constructor
  · rintro ⟨⟨γ, θ⟩, hm, ht⟩
    exact ⟨θ, hm.2, fun θ' h' => (ht (x₁, θ') ⟨mem_Iic.mpr le_rfl, h'⟩).trans (h θ hm.2 hm.1 (mem_Iic.mpr le_rfl) hm.1)⟩
  · rintro ⟨θ, hθ⟩
    exact ⟨_, (best_at_first_iff h).mpr hθ⟩

variable [TopologicalSpace Θ]

/-- Where it rises strictly, its peaks are those with the offset at `x₁`. -/
lemma peaks_at_first (h : ∀ θ ∈ S, StrictMonoOn (fun γ => f γ θ) (Iic x₁)) {γ : ℝ} {θ : Θ} :
    IsTopOf (both f) (Iic x₁ ×ˢ S) (γ, θ) ↔ γ = x₁ ∧ IsTopOf (f x₁) S θ := by
  constructor
  · rintro ⟨hm, ht⟩
    obtain rfl : γ = x₁ := by
      by_contra hne
      have hlt : γ < x₁ := lt_of_le_of_ne hm.1 hne
      have hc : Tendsto (fun x : ℝ => (x, θ)) (𝓝[>] γ) (𝓝 (γ, θ)) :=
        ((by fun_prop : Continuous fun x : ℝ => (x, θ)).tendsto γ).mono_left nhdsWithin_le_nhds
      obtain ⟨x, hx, hx1, hx2⟩ := ((hc.eventually ht).and (Ioo_mem_nhdsGT hlt)).exists
      exact absurd (hx ⟨hx2.le, hm.2⟩) (not_le.mpr (h θ hm.2 hm.1 hx2.le hx1))
    refine ⟨rfl, hm.2, ?_⟩
    have hc : Tendsto (fun θ' : Θ => (γ, θ')) (𝓝 θ) (𝓝 (γ, θ)) := (by fun_prop : Continuous fun θ' : Θ => (γ, θ')).tendsto θ
    filter_upwards [hc.eventually ht] with θ' h' hS using h' ⟨hm.1, hS⟩
  · rintro ⟨rfl, hm, ht⟩
    refine ⟨⟨mem_Iic.mpr le_rfl, hm⟩, ?_⟩
    filter_upwards [(continuous_snd.tendsto (γ, θ)).eventually ht] with q h' hq
    exact ((h q.2 hq.2).monotoneOn hq.1 (mem_Iic.mpr le_rfl) hq.1).trans (h' hq.2)

/-- Where it is level up to `e`, a peak with the offset held before `e` is one in all parameters, and so it is at every other
offset before `e`. -/
lemma peaks_level {g : Θ → ℝ} {e : ℝ} (h : ∀ γ < e, ∀ θ ∈ S, f γ θ = g θ) {γ : ℝ} (hγ : γ < e) (hγx : γ ≤ x₁) {θ : Θ}
    (ht : IsTopOf g S θ) : IsTopOf (both f) (Iic x₁ ×ˢ S) (γ, θ) := by
  refine ⟨⟨hγx, ht.1⟩, ?_⟩
  filter_upwards [(continuous_snd.tendsto (γ, θ)).eventually ht.2,
    (continuous_fst.tendsto (γ, θ)).eventually (gt_mem_nhds hγ)] with q h1 h2 hq
  change f q.1 q.2 ≤ f γ θ
  rw [h _ h2 _ hq.2, h _ hγ _ ht.1]; exact h1 hq.2

/-- Peaks under a change of coordinates. -/
lemma isTopOf_homeo {X Y : Type*} [TopologicalSpace X] [TopologicalSpace Y] (e : X ≃ₜ Y) {F : Y → ℝ} {T : Set Y} {x : X} :
    IsTopOf (F ∘ e) (e ⁻¹' T) x ↔ IsTopOf F T (e x) := by
  refine and_congr Iff.rfl ?_
  rw [← e.map_nhds_eq x, eventually_map]; rfl

end

/-! ## The Exponential -/

/-- A row with a window: `n` units, in the data only because they failed after `l` (`⊥`: watched from the start) and by `u`
(`⊤`: no end). -/
structure WinRow where
  seen : Seen
  n : ℝ
  l : WithBot ℝ
  u : WithTop ℝ

/-- The chance to have failed by the start of a window. -/
def byStart (F : ℝ → ℝ) : WithBot ℝ → ℝ
  | ⊥ => 0
  | (l : ℝ) => F l

/-- The chance to have failed (`Exponential.ff`). -/
noncomputable def expF (rate w : ℝ) : ℝ := if w ≤ 0 then 0 else 1 - exp (-(rate * w))

/-- The density (`Exponential.df`); at the age 0 it is the rate. -/
noncomputable def expf (rate w : ℝ) : ℝ := if w < 0 then 0 else rate * exp (-(rate * w))

/-- The chance or density of what is known, where a unit still running at `x` in a window that ends at `u` is the range from
`x` to `u`. -/
def inWindow (F f : ℝ → ℝ) (u : WithTop ℝ) : Seen → ℝ
  | .failedAt x => f x
  | .running x => byEnd F u - F x
  | .failedBy x => F x
  | .failedBetween a b => F b - F a

/-- What a row adds to the log-likelihood with the offset `γ`. -/
noncomputable def winLik (F f : ℝ → ℝ) (r : WinRow) (γ : ℝ) : ℝ :=
  r.n * (log (inWindow (fun x => F (x - γ)) (fun x => f (x - γ)) r.u r.seen) -
    log (byEnd (fun x => F (x - γ)) r.u - byStart (fun x => F (x - γ)) r.l))

/-- The rows of Theorem 2 (b) for an Exponential: exact failures from `x₁` on, none of them at `x₁` in a window that ends there;
running units of any age, but from `x₁` on where the window has an end; and ranges that start at `x₁` or later. Each lies in its
window. -/
def WinRow.Fits (x₁ : ℝ) (r : WinRow) : Prop :=
  0 < r.n ∧ match r.seen with
    | .failedAt x => x₁ ≤ x ∧ r.l < x ∧ (x : WithTop ℝ) ≤ r.u ∧ (x₁ : WithTop ℝ) < r.u
    | .running x => r.l ≤ x ∧ (x : WithTop ℝ) < r.u ∧ (r.u = ⊤ ∨ x₁ ≤ x)
    | .failedBy _ => False
    | .failedBetween a b => x₁ ≤ a ∧ a < b ∧ r.l ≤ a ∧ (b : WithTop ℝ) ≤ r.u

/-- The later of the start of the window and the offset. -/
def start (l : WithBot ℝ) (γ : ℝ) : ℝ :=
  match l with
  | ⊥ => γ
  | (l : ℝ) => max l γ

lemma start_mono (l : WithBot ℝ) : Monotone (start l) := fun γ γ' h => by
  cases l with
  | bot => exact h
  | coe l => exact max_le_max_left l h

lemma start_le {l : WithBot ℝ} {γ x : ℝ} (hl : l ≤ x) (hγ : γ ≤ x) : start l γ ≤ x := by
  cases l with
  | bot => exact hγ
  | coe l => exact max_le (WithBot.coe_le_coe.mp hl) hγ

/-- `e^{-rate u}`, 0 for a window without an end. -/
noncomputable def endPart (rate : ℝ) : WithTop ℝ → ℝ
  | ⊤ => 0
  | (u : ℝ) => exp (-(rate * u))

/-- What the unit adds that the offset does not change, but for a unit still running that the offset passes. -/
noncomputable def expTop (rate γ : ℝ) (r : WinRow) : ℝ :=
  match r.seen with
  | .failedAt x => log rate - rate * x
  | .running x => log (exp (-(rate * max x γ)) - endPart rate r.u)
  | .failedBy _ => 0
  | .failedBetween a b => log (exp (-(rate * a)) - exp (-(rate * b)))

lemma expF_max (rate x γ : ℝ) : 1 - expF rate (x - γ) = exp (rate * γ) * exp (-(rate * max x γ)) := by
  unfold expF
  rw [← exp_add]
  split_ifs with h
  · rw [max_eq_right (by linarith)]; simp
  · rw [max_eq_left (by linarith)]; rw [sub_sub_cancel]; congr 1; ring

lemma window_is (rate γ : ℝ) {r : WinRow} (hu : (γ : WithTop ℝ) ≤ r.u) :
    byEnd (fun x => expF rate (x - γ)) r.u - byStart (fun x => expF rate (x - γ)) r.l =
      exp (rate * γ) * (exp (-(rate * start r.l γ)) - endPart rate r.u) := by
  have h1 : 1 - byStart (fun x => expF rate (x - γ)) r.l = exp (rate * γ) * exp (-(rate * start r.l γ)) := by
    cases r.l with
    | bot => simp [byStart, start, ← exp_add]
    | coe l => exact expF_max rate l γ
  have h2 : 1 - byEnd (fun x => expF rate (x - γ)) r.u = exp (rate * γ) * endPart rate r.u := by
    cases hr : r.u with
    | top => simp [byEnd, endPart]
    | coe u =>
      rw [hr] at hu
      have := expF_max rate u γ
      rw [max_eq_left (WithTop.coe_le_coe.mp hu)] at this
      exact this
  linear_combination h1 - h2

lemma start_lt_end {rate : ℝ} (hr : 0 < rate) {s : ℝ} {u : WithTop ℝ} (h : (s : WithTop ℝ) < u) :
    0 < exp (-(rate * s)) - endPart rate u := by
  cases u with
  | top => simp only [endPart, sub_zero]; exact exp_pos _
  | coe u =>
    have : s < u := WithTop.coe_lt_coe.mp h
    exact sub_pos.mpr (exp_lt_exp.mpr (neg_lt_neg (mul_lt_mul_of_pos_left this hr)))

/-- Where the window is open: the later of its start and the offset is before its end. -/
lemma fits_open {x₁ : ℝ} {r : WinRow} (h : r.Fits x₁) {γ : ℝ} (hγ : γ ≤ x₁) : (start r.l γ : WithTop ℝ) < r.u := by
  obtain ⟨seen, n, l, u⟩ := r
  obtain ⟨-, h⟩ := h
  cases seen with
  | failedAt x =>
    obtain ⟨h1, h2, h3, h4⟩ := h
    simp only at *
    cases l with
    | bot => exact lt_of_le_of_lt (WithTop.coe_le_coe.mpr hγ) h4
    | coe l =>
      change ((max l γ : ℝ) : WithTop ℝ) < u
      rcases max_choice l γ with e | e <;> rw [e]
      · exact lt_of_lt_of_le (WithTop.coe_lt_coe.mpr (WithBot.coe_lt_coe.mp h2)) h3
      · exact lt_of_le_of_lt (WithTop.coe_le_coe.mpr hγ) h4
  | running x =>
    obtain ⟨h1, h2, h3⟩ := h
    simp only at *
    rcases h3 with rfl | h3
    · exact WithTop.coe_lt_top _
    · exact lt_of_le_of_lt (WithTop.coe_le_coe.mpr (start_le h1 (hγ.trans h3))) h2
  | failedBy x => exact h.elim
  | failedBetween a b =>
    obtain ⟨h1, h2, h3, h4⟩ := h
    exact lt_of_lt_of_le (WithTop.coe_lt_coe.mpr (lt_of_le_of_lt (start_le h3 (hγ.trans h1)) h2)) h4

/-- A row's term for an Exponential, written out: the offset is only in the window's part, and where it passes a unit still
running. -/
lemma expLik_is {rate x₁ γ : ℝ} (hr : 0 < rate) {r : WinRow} (h : r.Fits x₁) (hγ : γ ≤ x₁) :
    winLik (expF rate) (expf rate) r γ =
      r.n * (expTop rate γ r - log (exp (-(rate * start r.l γ)) - endPart rate r.u)) := by
  have hop := fits_open h hγ
  have hE := start_lt_end hr hop
  have hγu : (γ : WithTop ℝ) ≤ r.u := by
    refine le_trans (WithTop.coe_le_coe.mpr ?_) hop.le
    cases r.l with
    | bot => exact le_rfl
    | coe l => exact le_max_right _ _
  have e0 := exp_pos (rate * γ)
  unfold winLik
  rw [window_is rate γ hγu, log_mul e0.ne' hE.ne', log_exp]
  congr 1
  obtain ⟨seen, n, l, u⟩ := r
  obtain ⟨-, h⟩ := h
  cases seen with
  | failedAt x =>
    have h1 : ¬x - γ < 0 := by have := h.1; linarith
    simp only [inWindow, expTop, expf, ite_eq_right h1]
    rw [log_mul hr.ne' (exp_ne_zero _), log_exp]; ring
  | running x =>
    simp only [inWindow, expTop]
    have h1 : byEnd (fun x => expF rate (x - γ)) u - expF rate (x - γ) =
        exp (rate * γ) * (exp (-(rate * max x γ)) - endPart rate u) := by
      have h2 := window_is rate γ (r := ⟨.running x, n, (x : ℝ), u⟩) hγu
      exact h2
    have h3 : (max x γ : WithTop ℝ) < u := by
      rcases h.2.2 with e | e
      · simp only at e; rw [e]; exact WithTop.coe_lt_top _
      · rw [max_eq_left (WithTop.coe_le_coe.mpr (hγ.trans e))]; exact h.2.1
    have h4 := start_lt_end hr (s := max x γ) h3
    rw [h1, log_mul e0.ne' h4.ne', log_exp]; ring
  | failedBy x => exact h.elim
  | failedBetween a b =>
    obtain ⟨h1, h2, h3, h4⟩ := h
    simp only [inWindow, expTop]
    have h5 : expF rate (b - γ) - expF rate (a - γ) = exp (rate * γ) * (exp (-(rate * a)) - exp (-(rate * b))) := by
      have e1 := expF_max rate a γ
      have e2 := expF_max rate b γ
      rw [max_eq_left (by linarith)] at e1 e2
      linear_combination e1 - e2
    have h6 : 0 < exp (-(rate * a)) - exp (-(rate * b)) :=
      sub_pos.mpr (exp_lt_exp.mpr (neg_lt_neg (mul_lt_mul_of_pos_left h2 hr)))
    rw [h5, log_mul e0.ne' h6.ne', log_exp]; ring

/-- A row that says something of an early offset: no late entry, and a failure, a range, or a unit seen running at `x₁` or
later. -/
def WinRow.Says (x₁ : ℝ) (r : WinRow) : Prop :=
  r.l = ⊥ ∧ match r.seen with
    | .running x => x₁ ≤ x
    | _ => True

/-- An Exponential row never falls as the offset rises to `x₁`; and it rises strictly from `γ` to `γ'` if the later of the
offset and the entry does, and the unit was not left behind. -/
lemma expRow_rises {rate x₁ : ℝ} (hr : 0 < rate) {r : WinRow} (h : r.Fits x₁) {γ γ' : ℝ} (hγ : γ ≤ γ') (hγ' : γ' ≤ x₁) :
    winLik (expF rate) (expf rate) r γ ≤ winLik (expF rate) (expf rate) r γ' ∧
      (start r.l γ < start r.l γ' → (∀ x, r.seen = .running x → x₁ ≤ x) →
        winLik (expF rate) (expf rate) r γ < winLik (expF rate) (expf rate) r γ') := by
  rw [expLik_is hr h (hγ.trans hγ'), expLik_is hr h hγ']
  have hn := h.1
  have hE := start_lt_end hr (fits_open h (hγ.trans hγ'))
  have hE' := start_lt_end hr (fits_open h hγ')
  have hs := start_mono r.l hγ
  by_cases hrun : ∃ x, r.seen = .running x ∧ x < x₁
  · -- a unit still running, its window has no end
    obtain ⟨x, hx, hxx⟩ := hrun
    have hf := h.2
    rw [hx] at hf
    obtain ⟨hl, -, hu⟩ := hf
    have hu : r.u = ⊤ := hu.resolve_right (not_le.mpr hxx)
    refine ⟨?_, fun _ hall => absurd (hall x hx) (not_le.mpr hxx)⟩
    refine mul_le_mul_of_nonneg_left ?_ hn.le
    simp only [expTop, hx, hu, endPart, sub_zero, log_exp]
    have key : max x γ' - start r.l γ' ≤ max x γ - start r.l γ := by
      rcases le_total γ' x with h1 | h1
      · rw [max_eq_left h1, max_eq_left (hγ.trans h1)]; linarith
      · have h2 : start r.l γ' = γ' := by
          cases hr' : r.l with
          | bot => rfl
          | coe l =>
            rw [hr'] at hl
            exact max_eq_right ((WithBot.coe_le_coe.mp hl).trans h1)
        have h3 : start r.l γ ≤ max x γ := start_le (hl.trans (WithBot.coe_le_coe.mpr (le_max_left _ _))) (le_max_right _ _)
        rw [h2, max_eq_right h1]; linarith
    nlinarith
  · push Not at hrun
    have e : expTop rate γ r = expTop rate γ' r := by
      unfold expTop
      cases hsn : r.seen with
      | running x =>
        have := hrun x hsn
        simp only [max_eq_left (hγ'.trans this), max_eq_left ((hγ.trans hγ').trans this)]
      | _ => rfl
    rw [e]
    refine ⟨mul_le_mul_of_nonneg_left (sub_le_sub_left (log_le_log hE' ?_) _) hn.le,
      fun hlt _ => mul_lt_mul_of_pos_left (sub_lt_sub_left (log_lt_log hE' ?_) _) hn⟩
    · exact sub_le_sub_right (exp_le_exp.mpr (neg_le_neg (mul_le_mul_of_nonneg_left hs hr.le))) _
    · exact sub_lt_sub_right (exp_lt_exp.mpr (neg_lt_neg (mul_lt_mul_of_pos_left hlt hr))) _

variable {ι : Type*} [Fintype ι]

/-- The log-likelihood of an Exponential with the offset `γ` and the rate. -/
noncomputable def expLik (rows : ι → WinRow) (γ rate : ℝ) : ℝ := ∑ i, winLik (expF rate) (expf rate) (rows i) γ

lemma expLik_mono {rows : ι → WinRow} {x₁ : ℝ} (h : ∀ i, (rows i).Fits x₁) :
    ∀ rate ∈ Ioi (0 : ℝ), MonotoneOn (fun γ => expLik rows γ rate) (Iic x₁) :=
  fun _ hr _ _ _ hγ' hle => Finset.sum_le_sum fun i _ => (expRow_rises hr (h i) hle hγ').1

/-- **Theorem 2 (b)** for an Exponential: with the rate held the likelihood is strictly lower at every offset before `x₁` than at `x₁`,
whether the units entered late or not. -/
theorem exponential_offset_lower {rows : ι → WinRow} {x₁ : ℝ} (h : ∀ i, (rows i).Fits x₁) (h1 : ∃ i, (rows i).seen = .failedAt x₁)
    {rate : ℝ} (hr : 0 < rate) {γ : ℝ} (hγ : γ < x₁) : expLik rows γ rate < expLik rows x₁ rate := by
  obtain ⟨i, hi⟩ := h1
  refine Finset.sum_lt_sum (fun j _ => (expRow_rises hr (h j) hγ.le le_rfl).1) ⟨i, Finset.mem_univ _, ?_⟩
  refine (expRow_rises hr (h i) hγ.le le_rfl).2 ?_ fun x hx => by rw [hi] at hx; cases hx
  have hf := (h i).2
  rw [hi] at hf
  have hl := hf.2.1
  cases hr' : (rows i).l with
  | bot => exact hγ
  | coe l =>
    rw [hr'] at hl
    have : l < x₁ := WithBot.coe_lt_coe.mp hl
    simp only [start, max_eq_right this.le]; exact max_lt this hγ

/-- **Theorem 2 (b)** of offsets_mixtures.rst for an Exponential: the highest point. For every rate the likelihood never falls
as the offset rises to `x₁`; there is a highest point exactly where the family without an offset has one on the ages less `x₁`
(the offset held there); and it is that one: a highest point has the offset `x₁`. -/
theorem exponential_offset_first {rows : ι → WinRow} {x₁ : ℝ} (h : ∀ i, (rows i).Fits x₁) (h1 : ∃ i, (rows i).seen = .failedAt x₁) :
    (∀ rate, 0 < rate → ∀ γ ≤ x₁, expLik rows γ rate ≤ expLik rows x₁ rate) ∧
    ((∃ q, Highest (both (expLik rows)) (Iic x₁ ×ˢ Ioi 0) q) ↔ ∃ rate, Highest (expLik rows x₁) (Ioi 0) rate) ∧
    (∀ γ rate, Highest (both (expLik rows)) (Iic x₁ ×ˢ Ioi 0) (γ, rate) ↔ γ = x₁ ∧ Highest (expLik rows x₁) (Ioi 0) rate) := by
  have hm := expLik_mono h
  have low (rate : ℝ) (hr : 0 < rate) (γ : ℝ) (hγ : γ < x₁) := exponential_offset_lower h h1 hr hγ
  refine ⟨fun rate hr γ hγ => hm rate hr hγ (mem_Iic.mpr le_rfl) hγ, best_exists_iff hm, fun γ rate => ⟨fun hq => ?_, ?_⟩⟩
  · obtain rfl : γ = x₁ := by
      by_contra hne
      exact absurd (hq.2 (x₁, rate) ⟨mem_Iic.mpr le_rfl, hq.1.2⟩) (not_le.mpr (low rate hq.1.2 γ (lt_of_le_of_ne hq.1.1 hne)))
    exact ⟨rfl, (best_at_first_iff hm).mp hq⟩
  · rintro ⟨rfl, hq⟩
    exact (best_at_first_iff hm).mpr hq

/-- **Theorem 2 (b)** for an Exponential: the peaks. If some row without a late entry is a failure, a range, or a unit seen
running at `x₁` or later, the peaks are those of the family without an offset on the ages less `x₁`, and no others. -/
theorem exponential_offset_peaks {rows : ι → WinRow} {x₁ : ℝ} (h : ∀ i, (rows i).Fits x₁) (hs : ∃ i, (rows i).Says x₁)
    {γ rate : ℝ} : IsTopOf (both (expLik rows)) (Iic x₁ ×ˢ Ioi 0) (γ, rate) ↔ γ = x₁ ∧ IsTopOf (expLik rows x₁) (Ioi 0) rate := by
  refine peaks_at_first fun rate hr γ hγ γ' hγ' hlt => ?_
  obtain ⟨i, hl, hsay⟩ := hs
  refine Finset.sum_lt_sum (fun j _ => (expRow_rises hr (h j) hlt.le hγ').1) ⟨i, Finset.mem_univ _, ?_⟩
  refine (expRow_rises hr (h i) hlt.le hγ').2 (by rw [hl]; exact hlt) fun x hx => ?_
  rw [hx] at hsay; exact hsay

/-- **Theorem 2 (b)** for an Exponential: every unit entered late, none before `e`. Then the likelihood is level in the offset
up to `e`, and lower than at `x₁` (`exponential_offset_lower`); and where the family has a peak with such an offset held, it
is a local maximum in both, at that offset and at every other one before `e`. -/
theorem exponential_offset_level {rows : ι → WinRow} {x₁ e : ℝ} (h : ∀ i, (rows i).Fits x₁) (he : ∀ i, (e : WithBot ℝ) ≤ (rows i).l)
    (hx : e ≤ x₁) : (∀ γ ≤ e, ∀ rate, 0 < rate → expLik rows γ rate = expLik rows e rate) ∧
      ∀ γ < e, ∀ rate, IsTopOf (expLik rows γ) (Ioi 0) rate →
        ∀ γ' < e, IsTopOf (both (expLik rows)) (Iic x₁ ×ˢ Ioi 0) (γ', rate) := by
  have level : ∀ γ ≤ e, ∀ rate, 0 < rate → expLik rows γ rate = expLik rows e rate := by
    intro γ hγ rate hr
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [expLik_is hr (h i) (hγ.trans hx), expLik_is hr (h i) hx]
    have hl := he i
    have e1 : start (rows i).l γ = start (rows i).l e := by
      cases hr' : (rows i).l with
      | bot => rw [hr'] at hl; simp at hl
      | coe l =>
        rw [hr'] at hl
        have hl : e ≤ l := WithBot.coe_le_coe.mp hl
        simp only [start, max_eq_left hl, max_eq_left (hγ.trans hl)]
    have e2 : expTop rate γ (rows i) = expTop rate e (rows i) := by
      unfold expTop
      cases hsn : (rows i).seen with
      | running x =>
        have hf := (h i).2
        rw [hsn] at hf
        have : e ≤ x := WithBot.coe_le_coe.mp (hl.trans hf.1)
        simp only [max_eq_left this, max_eq_left (hγ.trans this)]
      | _ => rfl
    rw [e1, e2]
  refine ⟨level, fun γ hγ rate ht γ' hγ' => ?_⟩
  refine peaks_level (g := expLik rows e) (fun γ h rate hr => level γ h.le rate hr) hγ' (hγ'.le.trans hx) ⟨ht.1, ?_⟩
  filter_upwards [ht.2] with r' h' hr'
  rw [← level γ hγ.le r' hr', ← level γ hγ.le rate ht.1]; exact h' hr'

end Surpyval.OffsetsMixturesNoMemory

#print axioms Surpyval.OffsetsMixturesNoMemory.exponential_offset_lower
#print axioms Surpyval.OffsetsMixturesNoMemory.exponential_offset_first
#print axioms Surpyval.OffsetsMixturesNoMemory.exponential_offset_peaks
#print axioms Surpyval.OffsetsMixturesNoMemory.exponential_offset_level
