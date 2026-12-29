import SurpyvalProofs.RegressionsCurves

/-!
# Proportional hazards of the other baselines: when the data are enough

Theorem 12 of `docs/proofs/regressions.rst`, with the number `F(θ)` of the page (`leastCost`). The curves are those of `RegressionsCurves.lean` (`Haz`), and the law of `z` is that of the smallest extreme value.

The proof is not the page's: there is no dual programme. Were the ceiling not to hold for any slope on the side of `z > 0`, the places at which it fails would close in on one where the rows agree at a cost that the hypothesis rules out (`cone_ceiling`).
-/

open Real Set Filter Topology Matrix

namespace Surpyval.RegressionsHazards

open Surpyval.LS Surpyval.RegressionsLaw Surpyval.RegressionsLine Surpyval.RegressionsConcave Surpyval.RegressionsBent Surpyval.RegressionsCurves

variable {ι : Type*} [Fintype ι] {p : ℕ} {D : ι → SeenRow p} {y1 yK : ℝ}

/-! ## The linear programme -/

/-- The number of an age: `u1` at `y1` and `u2` at later ages. -/
noncomputable def num (y1 u1 u2 x : ℝ) : ℝ := if x = y1 then u1 else u2

/-- `z ≤ 0` at every exact failure and running unit (a range is a running unit at its first age), those before `y1` left out. -/
def Feasible (D : ι → SeenRow p) (y1 u1 u2 : ℝ) (γ : Fin p → ℝ) : Prop := ∀ i, match (D i).seen with
  | .failedAt x => num y1 u1 u2 x + γ ⬝ᵥ (D i).z ≤ 0
  | .running x => y1 ≤ x → num y1 u1 u2 x + γ ⬝ᵥ (D i).z ≤ 0
  | .failedBy _ => True
  | .failedBetween l _ => y1 ≤ l → num y1 u1 u2 l + γ ⬝ᵥ (D i).z ≤ 0

/-- The sum of `n z⁻` over the exact failures and the units found failed (a range is one at its second age), those after `yK` with them. -/
noncomputable def cost (D : ι → SeenRow p) (y1 u1 u2 : ℝ) (γ : Fin p → ℝ) : ℝ := ∑ i, (D i).n * match (D i).seen with
  | .failedAt x => max (-(num y1 u1 u2 x + γ ⬝ᵥ (D i).z)) 0
  | .running _ => 0
  | .failedBy x => max (-(num y1 u1 u2 x + γ ⬝ᵥ (D i).z)) 0
  | .failedBetween _ r => max (-(num y1 u1 u2 r + γ ⬝ᵥ (D i).z)) 0

/-- `F(θ)` of the page: the least cost over the `γ` that are feasible with the number `θ` at `y1` and 1 at later ages; infinity if there is none. -/
noncomputable def leastCost (D : ι → SeenRow p) (y1 θ : ℝ) : EReal := ⨅ (γ : Fin p → ℝ) (_ : Feasible D y1 θ 1 γ), (cost D y1 θ 1 γ : EReal)

/-- `n_1`: the weight of the exact failures at `y1`. -/
noncomputable def firstWeight (D : ι → SeenRow p) (y1 : ℝ) : ℝ := ∑ i, match (D i).seen with | .failedAt x => if x = y1 then (D i).n else 0 | _ => 0

omit [Fintype ι] in
lemma num_smul (t u1 u2 x : ℝ) : num y1 (t * u1) (t * u2) x = t * num y1 u1 u2 x := by unfold num; split <;> rfl

lemma cost_nonneg (hD : ∀ i, (D i).Legal) (u1 u2 : ℝ) (γ : Fin p → ℝ) : 0 ≤ cost D y1 u1 u2 γ :=
  Finset.sum_nonneg fun i _ => mul_nonneg (hD i).1.le (by cases (D i).seen <;> simp only <;> positivity)

lemma cost_smul {t : ℝ} (ht : 0 ≤ t) (u1 u2 : ℝ) (γ : Fin p → ℝ) : cost D y1 (t * u1) (t * u2) (t • γ) = t * cost D y1 u1 u2 γ := by
  have e : ∀ x (z : Fin p → ℝ), num y1 (t * u1) (t * u2) x + (t • γ) ⬝ᵥ z = t * (num y1 u1 u2 x + γ ⬝ᵥ z) := fun x z => by rw [num_smul, smul_dotProduct, smul_eq_mul]; ring
  have k : ∀ x : ℝ, max (-(t * x)) 0 = t * max (-x) 0 := fun x => by rw [← mul_neg, mul_max_of_nonneg _ _ ht, mul_zero]
  unfold cost; rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  cases (D i).seen <;> simp only [e, k] <;> ring

omit [Fintype ι] in
lemma feasible_smul {t : ℝ} (ht : 0 ≤ t) {u1 u2 : ℝ} {γ : Fin p → ℝ} (h : Feasible D y1 u1 u2 γ) : Feasible D y1 (t * u1) (t * u2) (t • γ) := fun i => by
  have e : ∀ x (z : Fin p → ℝ), num y1 (t * u1) (t * u2) x + (t • γ) ⬝ᵥ z = t * (num y1 u1 u2 x + γ ⬝ᵥ z) := fun x z => by rw [num_smul, smul_dotProduct, smul_eq_mul]; ring
  have a := h i
  cases hs : (D i).seen <;> simp only [hs, e] at a ⊢
  · exact mul_nonpos_of_nonneg_of_nonpos ht a
  · exact fun hx => mul_nonpos_of_nonneg_of_nonpos ht (a hx)
  · exact fun hx => mul_nonpos_of_nonneg_of_nonpos ht (a hx)

/-! ## The ages -/

omit [Fintype ι] in
lemma ages_between (hy : Ends D y1 yK) (hD : ∀ i, (D i).Legal) {x : ℝ} (hx : x ∈ Ages D y1 yK) : y1 ≤ x ∧ x ≤ yK := by
  obtain ⟨i, hi⟩ := hx
  have hr := (hD i).2
  unfold Speaks at hi
  cases hs : (D i).seen <;> simp only [hs] at hi hr
  · subst hi; exact ⟨hy.first.2 ⟨i, .inl hs⟩, hy.last.2 ⟨i, .inl hs⟩⟩
  · obtain ⟨rfl, h⟩ := hi; exact ⟨h, hy.last.2 ⟨i, .inr (.inl hs)⟩⟩
  · obtain ⟨rfl, h⟩ := hi; exact ⟨hy.first.2 ⟨i, .inr (.inl hs)⟩, h⟩
  · rename_i l r
    rcases hi with ⟨rfl, h⟩ | ⟨rfl, h⟩
    · exact ⟨h, hy.last.2 ⟨i, .inr (.inr ⟨_, hs⟩)⟩⟩
    · exact ⟨hy.first.2 ⟨i, .inr (.inr ⟨_, hs⟩)⟩, h⟩

omit [Fintype ι] in
/-- With an exact failure `y1` is an age of what is left. -/
lemma first_mem (hy : Ends D y1 yK) (hE : ∃ i x, (D i).seen = .failedAt x) : y1 ∈ Ages D y1 yK := by
  obtain ⟨j, x, hx⟩ := hE
  have le : y1 ≤ yK := (hy.first.2 ⟨j, .inl hx⟩).trans (hy.last.2 ⟨j, .inl hx⟩)
  obtain ⟨i, h | h | ⟨l, h⟩⟩ := hy.first.1
  · exact ⟨i, by simp only [Speaks, h]⟩
  · exact ⟨i, by simp only [Speaks, h]; exact ⟨trivial, le⟩⟩
  · exact ⟨i, by simp only [Speaks, h]; exact .inr ⟨trivial, le⟩⟩

/-! ## The cone -/

/-- How far the rows are out, with a slope `M` where `z > 0`, for the numbers `u1` at `y1` and `u2` later. -/
noncomputable def push1 (D : ι → SeenRow p) (y1 u1 u2 : ℝ) (γ : Fin p → ℝ) : ℝ := ∑ i, (D i).n * match (D i).seen with
  | .failedAt x => max (num y1 u1 u2 x + γ ⬝ᵥ (D i).z) 0
  | .running x => if y1 ≤ x then max (num y1 u1 u2 x + γ ⬝ᵥ (D i).z) 0 else 0
  | .failedBy _ => 0
  | .failedBetween l _ => if y1 ≤ l then max (num y1 u1 u2 l + γ ⬝ᵥ (D i).z) 0 else 0

lemma push1_nonneg (hD : ∀ i, (D i).Legal) (u1 u2 : ℝ) (γ : Fin p → ℝ) : 0 ≤ push1 D y1 u1 u2 γ :=
  Finset.sum_nonneg fun i _ => mul_nonneg (hD i).1.le (by cases (D i).seen <;> simp only <;> positivity)

lemma push1_smul {t : ℝ} (ht : 0 ≤ t) (u1 u2 : ℝ) (γ : Fin p → ℝ) : push1 D y1 (t * u1) (t * u2) (t • γ) = t * push1 D y1 u1 u2 γ := by
  have e : ∀ x (z : Fin p → ℝ), num y1 (t * u1) (t * u2) x + (t • γ) ⬝ᵥ z = t * (num y1 u1 u2 x + γ ⬝ᵥ z) := fun x z => by rw [num_smul, smul_dotProduct, smul_eq_mul]; ring
  have k : ∀ x : ℝ, max (t * x) 0 = t * max x 0 := fun x => by rw [mul_max_of_nonneg _ _ ht, mul_zero]
  unfold push1; rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  cases (D i).seen <;> simp only [e, k]
  · ring
  · split <;> ring
  · ring
  · split <;> ring

lemma feasible_of_push1 (hD : ∀ i, (D i).Legal) {u1 u2 : ℝ} {γ : Fin p → ℝ} (h : push1 D y1 u1 u2 γ = 0) : Feasible D y1 u1 u2 γ := fun i => by
  have nn : ∀ i ∈ Finset.univ, 0 ≤ (D i).n * match (D i).seen with
      | .failedAt x => max (num y1 u1 u2 x + γ ⬝ᵥ (D i).z) 0
      | .running x => if y1 ≤ x then max (num y1 u1 u2 x + γ ⬝ᵥ (D i).z) 0 else 0
      | .failedBy _ => 0
      | .failedBetween l _ => if y1 ≤ l then max (num y1 u1 u2 l + γ ⬝ᵥ (D i).z) 0 else 0 := fun i _ =>
    mul_nonneg (hD i).1.le (by cases (D i).seen <;> simp only <;> positivity)
  have a := ((mul_eq_zero.1 ((Finset.sum_eq_zero_iff_of_nonneg nn).1 h i (Finset.mem_univ i))).resolve_left (hD i).1.ne')
  have k : ∀ x : ℝ, max x 0 = 0 → x ≤ 0 := fun x hx => hx ▸ le_max_left x 0
  cases hs : (D i).seen <;> simp only [hs] at a ⊢
  · exact k _ a
  · intro hx; rw [ite_eq_left hx] at a; exact k _ a
  · intro hx; rw [ite_eq_left hx] at a; exact k _ a

/-- What the exact failures at `y1` can gain, in units of `κ log b`. -/
noncomputable def gain (N u1 u2 : ℝ) : ℝ := N * max (min u2 (u2 - u1)) 0

lemma cont_num (x : ℝ) : Continuous fun q : ℝ × ℝ × (Fin p → ℝ) => num y1 q.1 q.2.1 x := by
  unfold num; by_cases h : x = y1
  · simp only [ite_eq_left h]; fun_prop
  · simp only [ite_eq_right h]; fun_prop

lemma cont_z (x : ℝ) (z : Fin p → ℝ) : Continuous fun q : ℝ × ℝ × (Fin p → ℝ) => num y1 q.1 q.2.1 x + q.2.2 ⬝ᵥ z := (cont_num x).add (by unfold dotProduct; fun_prop)

lemma cont_cost : Continuous fun q : ℝ × ℝ × (Fin p → ℝ) => cost D y1 q.1 q.2.1 q.2.2 := by
  refine continuous_finsetSum _ fun i _ => Continuous.const_mul ?_ _
  cases (D i).seen <;> simp only
  · exact (cont_z _ _).neg.max continuous_const
  · exact continuous_const
  · exact (cont_z _ _).neg.max continuous_const
  · exact (cont_z _ _).neg.max continuous_const

lemma cont_push1 : Continuous fun q : ℝ × ℝ × (Fin p → ℝ) => push1 D y1 q.1 q.2.1 q.2.2 := by
  refine continuous_finsetSum _ fun i _ => Continuous.const_mul ?_ _
  cases (D i).seen <;> simp only
  · exact (cont_z _ _).max continuous_const
  · exact cont_ite ((cont_z _ _).max continuous_const)
  · exact continuous_const
  · exact cont_ite ((cont_z _ _).max continuous_const)

/-- **The ceiling on the cone.** With no way out, and the least cost above the gain for every `θ < 1`, there is a slope `M` for `z > 0` with which the rows lose more than the failures at `y1` can gain, by a multiple of the size. -/
lemma cone_ceiling (hD : ∀ i, (D i).Legal) (hy : Ends D y1 yK) (hE : ∃ i x, (D i).seen = .failedAt x) (h2 : ∃ x ∈ Ages D y1 yK, x ≠ y1) (hno : ¬ BentWayOut D y1 yK) {N : ℝ}
    (hF : ∀ θ < 1, ∀ γ, Feasible D y1 θ 1 γ → N * min 1 (1 - θ) < cost D y1 θ 1 γ) :
    ∃ M ε : ℝ, 0 ≤ M ∧ 0 < ε ∧ ∀ (u1 u2 : ℝ) (γ : Fin p → ℝ), u1 ≤ u2 → gain N u1 u2 + ε * ‖(u1, u2, γ)‖ ≤ cost D y1 u1 u2 γ + M * push1 D y1 u1 u2 γ := by
  set Sp : Set (ℝ × ℝ × (Fin p → ℝ)) := Metric.sphere 0 1 ∩ {q | q.1 ≤ q.2.1} with hSp
  have cSp : IsCompact Sp := (isCompact_sphere _ _).inter_right (isClosed_le (by fun_prop) (by fun_prop))
  have cg : Continuous fun q : ℝ × ℝ × (Fin p → ℝ) => gain N q.1 q.2.1 := by unfold gain; fun_prop
  have cL : ∀ M : ℝ, Continuous fun q : ℝ × ℝ × (Fin p → ℝ) => cost D y1 q.1 q.2.1 q.2.2 + M * push1 D y1 q.1 q.2.1 q.2.2 := fun M => cont_cost.add (cont_push1.const_mul M)
  -- some whole number serves as `M`
  have key : ∃ M : ℕ, ∀ q ∈ Sp, gain N q.1 q.2.1 < cost D y1 q.1 q.2.1 q.2.2 + M * push1 D y1 q.1 q.2.1 q.2.2 := by
    by_contra hc
    push Not at hc
    set T : ℕ → Set (ℝ × ℝ × (Fin p → ℝ)) := fun M => {q ∈ Sp | cost D y1 q.1 q.2.1 q.2.2 + M * push1 D y1 q.1 q.2.1 q.2.2 ≤ gain N q.1 q.2.1} with hT
    have clT : ∀ M, IsClosed (T M) := fun M => cSp.isClosed.inter (isClosed_le (cL M) cg)
    obtain ⟨q, hq⟩ := IsCompact.nonempty_iInter_of_sequence_nonempty_isCompact_isClosed T
      (fun M q hq => ⟨hq.1, le_trans (by
        have := push1_nonneg (y1 := y1) hD q.1 q.2.1 q.2.2
        push_cast; nlinarith) hq.2⟩)
      (fun M => hc M) (cSp.of_isClosed_subset (clT 0) fun q hq => hq.1) clT
    have all : ∀ M : ℕ, q ∈ T M := fun M => mem_iInter.1 hq M
    obtain ⟨⟨qs, qle⟩, h0⟩ := all 0
    have qle' : q.1 ≤ q.2.1 := qle
    have P0 := push1_nonneg (y1 := y1) hD q.1 q.2.1 q.2.2
    have C0 := cost_nonneg (y1 := y1) hD q.1 q.2.1 q.2.2
    -- nothing of it is above 0
    have Pz : push1 D y1 q.1 q.2.1 q.2.2 = 0 := by
      by_contra hne
      have pos := lt_of_le_of_ne P0 (Ne.symm hne)
      obtain ⟨M, hM⟩ := exists_nat_gt (gain N q.1 q.2.1 / push1 D y1 q.1 q.2.1 q.2.2)
      rw [div_lt_iff₀ pos] at hM
      linarith [(all M).2]
    have feas := feasible_of_push1 hD Pz
    have le : cost D y1 q.1 q.2.1 q.2.2 ≤ gain N q.1 q.2.1 := by simpa [Pz] using h0
    rcases le_or_gt (min q.2.1 (q.2.1 - q.1)) 0 with hg | hg
    · -- no gain: the rows agree
      have g0 : gain N q.1 q.2.1 = 0 := by unfold gain; rw [max_eq_right hg, mul_zero]
      have cz : cost D y1 q.1 q.2.1 q.2.2 = 0 := le_antisymm (g0 ▸ le) C0
      have nn : ∀ i ∈ Finset.univ, 0 ≤ (D i).n * match (D i).seen with
          | .failedAt x => max (-(num y1 q.1 q.2.1 x + q.2.2 ⬝ᵥ (D i).z)) 0
          | .running _ => 0
          | .failedBy x => max (-(num y1 q.1 q.2.1 x + q.2.2 ⬝ᵥ (D i).z)) 0
          | .failedBetween _ r => max (-(num y1 q.1 q.2.1 r + q.2.2 ⬝ᵥ (D i).z)) 0 := fun i _ => mul_nonneg (hD i).1.le (by cases (D i).seen <;> simp only <;> positivity)
      have each := (Finset.sum_eq_zero_iff_of_nonneg nn).1 cz
      have k : ∀ x : ℝ, max (-x) 0 = 0 → 0 ≤ x := fun x hx => by have := le_max_left (-x) 0; linarith
      refine hno ⟨num y1 q.1 q.2.1, q.2.2, fun a ha b hb hab => ?_, ?_, fun i => ?_⟩
      · have a1 := (ages_between hy hD ha).1
        unfold num
        split
        · split; exacts [le_rfl, qle']
        · rename_i h
          have : b ≠ y1 := fun e => h (le_antisymm (e ▸ hab) a1)
          rw [ite_eq_right this]
      · by_contra hcon; push Not at hcon
        have z1 := hcon.1 y1 (first_mem hy hE)
        obtain ⟨x, hx, hxne⟩ := h2
        have z2 := hcon.1 x hx
        unfold num at z1 z2
        rw [ite_eq_left rfl] at z1; rw [ite_eq_right hxne] at z2
        have : q = 0 := Prod.ext z1 (Prod.ext z2 hcon.2)
        rw [this] at qs; simp at qs
      · have a := feas i
        have b := (mul_eq_zero.1 (each i (Finset.mem_univ i))).resolve_left (hD i).1.ne'
        unfold Agrees4
        cases hs : (D i).seen <;> simp only [hs] at a b ⊢
        · exact le_antisymm a (k _ b)
        · exact a
        · exact fun _ => k _ b
        · exact ⟨a, fun _ => k _ b⟩
    · -- a gain: at `θ = u1 / u2` it costs too little
      obtain ⟨u2p, dp⟩ := lt_min_iff.1 hg
      have t0 : 0 ≤ q.2.1⁻¹ := (inv_pos.2 u2p).le
      have e1 : q.2.1⁻¹ * q.2.1 = 1 := inv_mul_cancel₀ u2p.ne'
      have lt1 : q.2.1⁻¹ * q.1 < 1 := by rw [← e1]; exact mul_lt_mul_of_pos_left (by linarith) (inv_pos.2 u2p)
      have f' := feasible_smul t0 feas
      have c' := cost_smul (D := D) (y1 := y1) t0 q.1 q.2.1 q.2.2
      rw [e1] at f' c'
      have h := hF _ lt1 _ f'
      rw [c'] at h
      have e3 : gain N q.1 q.2.1 = q.2.1 * (N * min 1 (1 - q.2.1⁻¹ * q.1)) := by
        unfold gain
        rw [max_eq_left hg.le]
        have : min q.2.1 (q.2.1 - q.1) = q.2.1 * min 1 (1 - q.2.1⁻¹ * q.1) := by
          rw [mul_min_of_nonneg _ _ u2p.le, mul_one]; congr 1; field_simp
        rw [this]; ring
      rw [e3] at le
      have := mul_lt_mul_of_pos_left h u2p
      rw [← mul_assoc, ← mul_assoc, mul_inv_cancel₀ u2p.ne', one_mul] at this
      linarith
  obtain ⟨M, hM⟩ := key
  have ne : Sp.Nonempty := ⟨(0, 1, 0), by simp [Prod.norm_def], show (0 : ℝ) ≤ 1 from zero_le_one⟩
  obtain ⟨q, hq, hmin⟩ := cSp.exists_isMinOn ne ((cL M).sub cg).continuousOn
  have pos := sub_pos.2 (hM q hq)
  refine ⟨M, _, Nat.cast_nonneg M, pos, fun u1 u2 γ h12 => ?_⟩
  set r : ℝ × ℝ × (Fin p → ℝ) := (u1, u2, γ) with hr
  rcases eq_or_ne r 0 with h0 | h0
  · have a : u1 = 0 := congrArg (fun q => q.1) h0
    have b : u2 = 0 := congrArg (fun q => q.2.1) h0
    have := cost_nonneg (y1 := y1) hD u1 u2 γ
    have := mul_nonneg (Nat.cast_nonneg (α := ℝ) M) (push1_nonneg (y1 := y1) hD u1 u2 γ)
    rw [h0, norm_zero, mul_zero, add_zero, a, b] at *
    simp only [gain, sub_zero, min_self, max_self, mul_zero]; linarith
  · have hn : 0 < ‖r‖ := norm_pos_iff.2 h0
    have t0 : 0 ≤ ‖r‖⁻¹ := (inv_pos.2 hn).le
    have mem : ‖r‖⁻¹ • r ∈ Sp := ⟨by simp [norm_smul, hn.ne'], mul_le_mul_of_nonneg_left h12 t0⟩
    have h1 := hmin mem
    have c' := cost_smul (D := D) (y1 := y1) t0 u1 u2 γ
    have p' := push1_smul (D := D) (y1 := y1) t0 u1 u2 γ
    have g' : gain N (‖r‖⁻¹ * u1) (‖r‖⁻¹ * u2) = ‖r‖⁻¹ * gain N u1 u2 := by
      unfold gain
      rw [← mul_sub, ← mul_min_of_nonneg _ _ t0, show (0 : ℝ) = ‖r‖⁻¹ * 0 by ring, ← mul_max_of_nonneg _ _ t0]; ring
    change _ ≤ cost D y1 (‖r‖⁻¹ * u1) (‖r‖⁻¹ * u2) (‖r‖⁻¹ • γ) + M * push1 D y1 (‖r‖⁻¹ * u1) (‖r‖⁻¹ * u2) (‖r‖⁻¹ • γ) - gain N (‖r‖⁻¹ * u1) (‖r‖⁻¹ * u2) at h1
    rw [c', p', g'] at h1
    have h3 := mul_le_mul_of_nonneg_right h1 hn.le
    have e : (‖r‖⁻¹ * cost D y1 u1 u2 γ + M * (‖r‖⁻¹ * push1 D y1 u1 u2 γ) - ‖r‖⁻¹ * gain N u1 u2) * ‖r‖ = cost D y1 u1 u2 γ + M * push1 D y1 u1 u2 γ - gain N u1 u2 := by field_simp
    rw [e] at h3
    simp only [Pi.sub_apply] at h3 ⊢
    linarith

/-! ## The likelihood of the hazards -/

/-- `g_0`, `g_1` and `g_2` of the hazards are below a constant less any slope for `z > 0`, and less `z⁻`. -/
lemma min_far {M : ℝ} (hM : 0 ≤ M) : ∃ A : ℝ, 0 ≤ A ∧ (∀ z, minLaw.h z ≤ A - max (-z) 0 - M * max z 0) ∧ (∀ z, log (1 - minLaw.F z) ≤ A - M * max z 0) ∧ ∀ z, log (minLaw.F z) ≤ -max (-z) 0 := by
  have M1 : 0 < M + 1 := by linarith
  have L0 : 0 ≤ log (M + 1) := log_nonneg (by linarith)
  -- `e^z` is above its tangent with the slope `M + 1`
  have tan : ∀ z : ℝ, (M + 1) * z - (M + 1) * log (M + 1) ≤ exp z := fun z => by
    have := mul_le_mul_of_nonneg_left (add_one_le_exp (z - log (M + 1))) M1.le
    rw [exp_sub, exp_log M1, mul_div_cancel₀ _ M1.ne'] at this
    linarith
  refine ⟨(M + 1) * log (M + 1), by positivity, fun z => ?_, fun z => ?_, fun z => ?_⟩
  · show z - exp z ≤ _
    rcases le_total 0 z with hz | hz
    · rw [max_eq_left hz, max_eq_right (show -z ≤ 0 by linarith)]; linarith [tan z]
    · rw [max_eq_right hz, max_eq_left (show 0 ≤ -z by linarith)]; have : 0 ≤ (M + 1) * log (M + 1) := by positivity
      linarith [exp_pos z]
  · have e : log (1 - minLaw.F z) = -exp z := by show log (1 - (1 - exp (-exp z))) = _; rw [sub_sub_cancel, log_exp]
    rw [e]
    rcases le_total 0 z with hz | hz
    · rw [max_eq_left hz]; linarith [tan z]
    · rw [max_eq_right hz]; have : 0 ≤ (M + 1) * log (M + 1) := by positivity
      linarith [exp_pos z]
  · show log (1 - exp (-exp z)) ≤ _
    have q := one_sub_pos z
    rcases le_total 0 z with hz | hz
    · rw [max_eq_right (show -z ≤ 0 by linarith), neg_zero]; exact log_nonpos q.le (by linarith [exp_pos (-exp z)])
    · rw [max_eq_left (show 0 ≤ -z by linarith), neg_neg]
      have := log_le_log q (show 1 - exp (-exp z) ≤ exp z by linarith [add_one_le_exp (-exp z)])
      rwa [log_exp] at this

omit [Fintype ι] in
/-- An age that a unit was found failed at, or failed at, is not before `y1`; and after `y1` each age is `y2` or later, `y2` being the second age of what is left. -/
lemma later (hy : Ends D y1 yK) (hD : ∀ i, (D i).Legal) {y2 : ℝ} (hy2 : y2 ∈ Ages D y1 yK) (hleast : ∀ x ∈ Ages D y1 yK, x ≠ y1 → y2 ≤ x) (i : ι) :
    match (D i).seen with
    | .failedAt x => x ≠ y1 → y2 ≤ x
    | .running x => y1 ≤ x → x ≠ y1 → y2 ≤ x
    | .failedBy x => x ≠ y1 → y2 ≤ x
    | .failedBetween l r => (y1 ≤ l → l ≠ y1 → y2 ≤ l) ∧ (r ≠ y1 → y2 ≤ r) := by
  have top := (ages_between hy hD hy2).2
  cases hs : (D i).seen <;> simp only
  · exact fun h => hleast _ ⟨i, by simp only [Speaks, hs]⟩ h
  · exact fun h1 h => hleast _ ⟨i, by simp only [Speaks, hs]; exact ⟨trivial, h1⟩⟩ h
  · rename_i x
    intro h
    rcases le_or_gt x yK with h1 | h1
    · exact hleast _ ⟨i, by simp only [Speaks, hs]; exact ⟨trivial, h1⟩⟩ h
    · linarith
  · rename_i l r
    refine ⟨fun h1 h => hleast _ ⟨i, by simp only [Speaks, hs]; exact .inl ⟨trivial, h1⟩⟩ h, fun h => ?_⟩
    rcases le_or_gt r yK with h1 | h1
    · exact hleast _ ⟨i, by simp only [Speaks, hs]; exact .inr ⟨trivial, h1⟩⟩ h
    · linarith

/-- **The likelihood is below the count on the cone**: with `u1`, `u2`, `uL` the curve at `y1`, `y2` and an age `yL` not before any, what the exact failures add of `log b + λ`, a constant, a multiple of `uL - u2`, less the cost and `M` times the push. -/
lemma lik_cone (C : Curve) (hD : ∀ i, (D i).Legal) (hy : Ends D y1 yK) {y2 yL : ℝ} (hy2 : y2 ∈ Ages D y1 yK) (hleast : ∀ x ∈ Ages D y1 yK, x ≠ y1 → y2 ≤ x) (hyL : y2 ≤ yL) (hlast : ∀ x, FoundAt D x → x ≤ yL) {M : ℝ} (hM : 0 ≤ M) :
    ∃ A, ∀ θ : Fin (p + 2) → ℝ, 0 < θ 0 → bentLik minLaw C D θ ≤ (∑ i, (D i).n * match (D i).seen with | .failedAt x => log (θ 0) + log (C.ψ' (vOf θ x)) | _ => 0) + A
      + (∑ i, (D i).n) * (C.ψ (vOf θ yL) - C.ψ (vOf θ y2)) - (cost D y1 (C.ψ (vOf θ y1)) (C.ψ (vOf θ y2)) (gam θ) + M * push1 D y1 (C.ψ (vOf θ y1)) (C.ψ (vOf θ y2)) (gam θ)) := by
  obtain ⟨A, A0, h0, h1, h2⟩ := min_far hM
  refine ⟨(∑ i, (D i).n) * (2 * A), fun θ hb => ?_⟩
  set u := fun x => C.ψ (vOf θ x) with hu
  have um : Monotone u := fun a b hab => C.rises.monotone ((vOf_mono hb).monotone hab)
  have W0 : 0 ≤ u yL - u y2 := sub_nonneg.2 (um hyL)
  -- the number of an age on the cone is below its own, and by at most `uL - u2`
  have nle : ∀ x, (x ≠ y1 → y2 ≤ x) → num y1 (u y1) (u y2) x ≤ u x := fun x hx => by
    unfold num; split
    · rename_i h; rw [h]
    · rename_i h; exact um (hx h)
  have nge : ∀ x, x ≤ yL → u x ≤ num y1 (u y1) (u y2) x + (u yL - u y2) := fun x hx => by
    unfold num; split
    · rename_i h; rw [h]; linarith
    · linarith [um hx]
  have m1 : ∀ a b : ℝ, a ≤ b → M * max a 0 ≤ M * max b 0 := fun a b h => mul_le_mul_of_nonneg_left (max_le_max h le_rfl) hM
  have m2 : ∀ a b w : ℝ, 0 ≤ w → b ≤ a + w → max (-a) 0 - w ≤ max (-b) 0 := fun a b w hw h => by
    rcases le_total 0 (-a) with h' | h'
    · rw [max_eq_left h']; exact le_trans (by linarith) (le_max_left _ _)
    · rw [max_eq_right h']; exact le_trans (by linarith) (le_max_right _ _)
  have key : ∀ i, bentVal minLaw C (D i) θ ≤ (match (D i).seen with | .failedAt x => log (θ 0) + log (C.ψ' (vOf θ x)) | _ => 0) + 2 * A + (u yL - u y2)
      - ((match (D i).seen with
        | .failedAt x => max (-(num y1 (u y1) (u y2) x + gam θ ⬝ᵥ (D i).z)) 0
        | .running _ => 0
        | .failedBy x => max (-(num y1 (u y1) (u y2) x + gam θ ⬝ᵥ (D i).z)) 0
        | .failedBetween _ r => max (-(num y1 (u y1) (u y2) r + gam θ ⬝ᵥ (D i).z)) 0) + M * match (D i).seen with
        | .failedAt x => max (num y1 (u y1) (u y2) x + gam θ ⬝ᵥ (D i).z) 0
        | .running x => if y1 ≤ x then max (num y1 (u y1) (u y2) x + gam θ ⬝ᵥ (D i).z) 0 else 0
        | .failedBy _ => 0
        | .failedBetween l _ => if y1 ≤ l then max (num y1 (u y1) (u y2) l + gam θ ⬝ᵥ (D i).z) 0 else 0) := fun i => by
    have lat := later hy hD hy2 hleast i
    have hr := (hD i).2
    have found := fun x => hlast x
    unfold bentVal
    cases hs : (D i).seen <;> simp only [hs] at lat hr ⊢
    · rename_i x
      have b := h0 (u x + gam θ ⬝ᵥ (D i).z)
      have c := m1 _ _ (add_le_add_left (nle x lat) (gam θ ⬝ᵥ (D i).z))
      have d := m2 (num y1 (u y1) (u y2) x + gam θ ⬝ᵥ (D i).z) (u x + gam θ ⬝ᵥ (D i).z) _ W0 (by linarith [nge x (hlast x ⟨i, .inl hs⟩)])
      linarith
    · rename_i x
      have b := h1 (u x + gam θ ⬝ᵥ (D i).z)
      split
      · rename_i hx
        have c := m1 _ _ (add_le_add_left (nle x (lat hx)) (gam θ ⬝ᵥ (D i).z))
        linarith
      · have := mul_nonneg hM (le_max_right (u x + gam θ ⬝ᵥ (D i).z) 0); linarith
    · rename_i x
      have b := h2 (u x + gam θ ⬝ᵥ (D i).z)
      have d := m2 (num y1 (u y1) (u y2) x + gam θ ⬝ᵥ (D i).z) (u x + gam θ ⬝ᵥ (D i).z) _ W0 (by linarith [nge x (hlast x ⟨i, .inr (.inl hs)⟩)])
      linarith
    · rename_i l r
      have b1 := h1 (u l + gam θ ⬝ᵥ (D i).z)
      have b2 := h2 (u r + gam θ ⬝ᵥ (D i).z)
      have d := m2 (num y1 (u y1) (u y2) r + gam θ ⬝ᵥ (D i).z) (u r + gam θ ⬝ᵥ (D i).z) _ W0 (by linarith [nge r (hlast r ⟨i, .inr (.inr ⟨l, hs⟩)⟩)])
      -- `F2 - F1 ≤ (1 - F1) F2`
      set F1 := minLaw.F (u l + gam θ ⬝ᵥ (D i).z)
      set F2 := minLaw.F (u r + gam θ ⬝ᵥ (D i).z)
      have lt : F1 < F2 := minLaw.F_strictMono (by have : u l < u r := C.rises (vOf_mono hb hr); linarith)
      have p1 : 0 < F1 := minLaw.F_pos _
      have q1 : F1 < 1 := minLaw.F_lt_one _
      have q2 : F2 < 1 := minLaw.F_lt_one _
      have two : log (F2 - F1) ≤ log (1 - F1) + log F2 := by
        rw [← log_mul (by linarith) (by linarith)]
        exact log_le_log (by linarith) (by nlinarith)
      change log (F2 - F1) ≤ _
      split
      · rename_i hx
        have c := m1 _ _ (add_le_add_left (nle l (lat.1 hx)) (gam θ ⬝ᵥ (D i).z))
        linarith
      · have := mul_nonneg hM (le_max_right (u l + gam θ ⬝ᵥ (D i).z) 0); linarith
  refine (Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (key i) (hD i).1.le).trans_eq ?_
  simp only [mul_sub, mul_add, Finset.sum_sub_distrib, Finset.sum_add_distrib, cost, push1, Finset.mul_sum, Finset.sum_mul]
  have e : ∀ i, (D i).n * (M * (match (D i).seen with
        | .failedAt x => max (num y1 (u y1) (u y2) x + gam θ ⬝ᵥ (D i).z) 0
        | .running x => if y1 ≤ x then max (num y1 (u y1) (u y2) x + gam θ ⬝ᵥ (D i).z) 0 else 0
        | .failedBy _ => 0
        | .failedBetween l _ => if y1 ≤ l then max (num y1 (u y1) (u y2) l + gam θ ⬝ᵥ (D i).z) 0 else 0)) = M * ((D i).n * (match (D i).seen with
        | .failedAt x => max (num y1 (u y1) (u y2) x + gam θ ⬝ᵥ (D i).z) 0
        | .running x => if y1 ≤ x then max (num y1 (u y1) (u y2) x + gam θ ⬝ᵥ (D i).z) 0 else 0
        | .failedBy _ => 0
        | .failedBetween l _ => if y1 ≤ l then max (num y1 (u y1) (u y2) l + gam θ ⬝ᵥ (D i).z) 0 else 0)) := fun i => by ring
  simp only [e]
  ring

end Surpyval.RegressionsHazards
