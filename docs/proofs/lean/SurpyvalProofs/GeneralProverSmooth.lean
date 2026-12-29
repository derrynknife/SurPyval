import SurpyvalProofs.GeneralProverTwo
import SurpyvalProofs.GeneralProverRows

/-!
# Where the ranges of the slopes have two ends the formula is smooth

Lemma 5 (a) of `docs/proofs/general_prover.rst`: `smooth_there`. The parts of a formula are taken one by one (`GeneralProverTame.lean`, `GeneralProverTwo.lean`, `GeneralProverRows.lean`); here two ways to one part are put together (`fine₂_both`).
-/

open Set Filter Topology

namespace Surpyval.GeneralProver

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

variable {W : Set ι} {X : Set (ι → ℝ)} {f g : (ι → ℝ) → EReal} {V U : Span} {D E D' : ι → Option Span} {H K H' : ι → ι → Option Span} {strict turn : Prop}

omit [Fintype ι] in
lemma along_one {i : ι} (hi : i ∈ W) : Along W (Pi.single i (1:ℝ)) := fun k hk => Pi.single_eq_of_ne (fun e => hk (by rw [e]; exact hi)) _

lemma overlap_has {s t q : Option Span} {a : EReal} (h : Overlap s t q) (h1 : (ends s).has a) (h2 : (ends t).has a) : (ends q).has a := ⟨h.2.1.trans (max_le h1.1 h2.1), (le_min h1.2 h2.2).trans h.2.2.1⟩

lemma wider_has {s t q : Option Span} {a : EReal} (h : Wider s t q) (h1 : (ends s).has a) : (ends q).has a := ⟨h.2.1.trans h1.1, h1.2.trans h.2.2.1⟩

lemma wider_ends {s t q : Option Span} (h : Wider s t q) (b : Ends q) : Ends s := ⟨b.1.trans_le h.2.1, h.2.2.1.trans_lt b.2⟩

omit [Fintype ι] in
/-- Along a parameter in which a box has a width there is room in it. -/
lemma room {lo hi x : ι → ℝ} (hx : x ∈ Icc lo hi) {j : ι} (hj : lo j < hi j) : UniqueDiffWithinAt ℝ {t : ℝ | x + t • Pi.single j (1:ℝ) ∈ Icc lo hi} 0 := by
  have e : {t : ℝ | x + t • Pi.single j (1:ℝ) ∈ Icc lo hi} = Icc (lo j - x j) (hi j - x j) := by
    ext t
    simp only [mem_ofPred_eq, mem_Icc, Pi.le_def, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
    constructor
    · rintro ⟨h1, h2⟩
      have a := h1 j; have b := h2 j
      simp only [Pi.single_eq_same, mul_one] at a b
      constructor <;> linarith
    · rintro ⟨h1, h2⟩
      constructor <;> intro k <;> by_cases e : k = j
      · subst e; simp only [Pi.single_eq_same, mul_one]; linarith
      · simp only [Pi.single_eq_of_ne e, mul_zero, add_zero]; exact hx.1 k
      · subst e; simp only [Pi.single_eq_same, mul_one]; linarith
      · simp only [Pi.single_eq_of_ne e, mul_zero, add_zero]; exact hx.2 k
  rw [e]
  exact uniqueDiffOn_Icc (by linarith) 0 ⟨by linarith [hx.1 j], by linarith [hx.2 j]⟩

omit [Fintype ι] in
lemma room_box {lo hi : ι → ℝ} (h : ∀ i ∈ W, lo i < hi i) : Room W (Icc lo hi) := fun _ hx j hj => room hx (h j hj)

/-- Two ways to the second derivatives: they are the same, so both ranges hold them. -/
lemma fine₂_both (rm : Room W X ∨ turn ∧ Roomy W X) {G G' : (ι → ℝ) → ι → ℝ} {M M' : (ι → ℝ) → ι → ι → ℝ} (eG : ∀ x ∈ X, ∀ i ∈ W, G x i = G' x i) (m : Fine₂ W X H G M) (m' : Fine₂ W X K G' M') (sm : turn → Steady W X M) (sm' : turn → Steady W X M') (hH : ∀ i j, Overlap (H i j) (K i j) (H' i j)) :
    Fine₂ W X H' G M := by
  have at_room : ∀ i ∈ W, ∀ j ∈ W, ∀ x ∈ X, UniqueDiffWithinAt ℝ {t : ℝ | x + t • (Pi.single j 1 : ι → ℝ) ∈ X} 0 → M x i j = M' x i j := fun i hi j hj x hx r => by
    have d := m.der x hx _ (along_one hj) i hi
    have d' := m'.der x hx _ (along_one hj) i hi
    have e : ∀ t ∈ {t : ℝ | x + t • (Pi.single j 1 : ι → ℝ) ∈ X}, G (x + t • (Pi.single j 1 : ι → ℝ)) i = G' (x + t • (Pi.single j 1 : ι → ℝ)) i := fun t ht => eG _ ht i hi
    have k := r.eq_deriv _ d (d'.congr e (by simpa using eG x hx i hi))
    simpa [Pi.single_apply] using k
  have same : ∀ i ∈ W, ∀ j ∈ W, ∀ x ∈ X, M x i j = M' x i j := fun i hi j hj => by
    rcases rm with rm | ⟨t, rm⟩
    · exact fun x hx => at_room i hi j hj x hx (rm x hx j hj)
    · have := EqOn.of_subset_closure (f := fun x => M x i j) (g := fun x => M' x i j) (s := {x | x ∈ X ∧ ∀ j ∈ W, UniqueDiffWithinAt ℝ {t : ℝ | x + t • (Pi.single j 1 : ι → ℝ) ∈ X} 0}) (fun x hx => at_room i hi j hj x hx.1 (hx.2 j hj)) (sm t i hi j hj) (sm' t i hi j hj) (fun x hx => hx.1) rm
      exact fun x hx => this hx
  exact ⟨fun x hx i hi j hj => overlap_has (hH i j) (m.mem x hx i hi j hj) (by rw [same i hi j hj x hx]; exact m'.mem x hx i hi j hj), m.der, m.contG⟩

/-- **Lemma 5 (a)**: where the ranges of the slopes in the parameters `W` have two ends, and the box has a width in no other, the formula is next to every point of the box, going any way in these parameters, the same infinity throughout or a number, continuous, with slopes that the ranges hold; and with two ends for the ranges of the second derivatives
these slopes have slopes along every line in the box, which those ranges hold. (An overlap of two ranges counts as one with two ends only where both have two: `strict`.) -/
theorem smooth_there (h : Works X True turn f V D H) (one : ∀ x ∈ X, ∀ y ∈ X, y ∈ slice W x) (hE : ∀ i ∈ W, Ends (D i)) : Tame turn W X f D H := by
  induction h with
  | param c m V D hV hD =>
    refine Or.inr ⟨fun _ i => m i, ⟨fun x _ => Eventually.of_forall fun y => ⟨EReal.coe_ne_top _, EReal.coe_ne_bot _⟩, fun x _ => ?_, fun x _ i _ => (hD i).1, fun x _ v _ => ?_⟩, fun _ _ => ⟨fun _ _ _ => 0, ⟨fun x _ i _ j _ => none_has_zero, fun x _ v _ i _ => ?_, fun _ _ => continuousOn_const⟩, fun _ _ _ _ _ => continuousOn_const⟩⟩
    · simp only [EReal.toReal_coe]; exact (continuous_const.add (continuous_finsetSum _ fun j _ => continuous_const.mul (continuous_apply j))).continuousWithinAt
    · simp only [EReal.toReal_coe, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
      refine (HasDerivAt.fun_sum (u := Finset.univ) (A := fun j t => m j * (x j + t * v j)) (A' := fun j => m j * v j) fun j _ => ?_).const_add c
      simpa using (((hasDerivAt_id (0:ℝ)).mul_const (v j)).const_add (x j)).const_mul (m j)
    · simpa using hasDerivWithinAt_const (0:ℝ) _ (m i)
  | const c V hV => exact tame_level (fun x _ => Eventually.of_forall fun y => rfl) (fun x _ y _ => rfl) (fun i _ => none_has_zero) fun _ i _ j _ => none_has_zero
  | sum V' D' H' hf hg hV hD hH i1 i2 => exact tame_sum (i1 fun i hi => (sum_ends (hD i).2.1 (hE i hi)).1) (i2 fun i hi => (sum_ends (hD i).2.1 (hE i hi)).2) hD hH
  | mul V' D' H' hf hg hV zf zg hD jD hH i1 i2 => exact tame_mul hf hg one i1 i2 zf zg hD jD hH hE (.mul V' D' H' hf hg hV zf zg hD jD hH)
  | through φ P P₂ V' D' H' hf hφ hV hD hH i1 => exact tame_through hf one i1 hφ (fun i _ => hD i) (fun i _ j _ => hH i j) hE
  | two ψ P Q A B C V' D' H' hf hg hψ hV hD hH i1 i2 => exact tame_two hf hg one i1 i2 hψ hD hH hE
  | rows z V D H R V' D' H' hz hR lR hV hD hH i1 => exact tame_rows hz one i1 hR lR hD hH hE
  | @both f V U D E H K hf hg D' H' hD hH two i1 i2 =>
    obtain ⟨t1, t2⟩ := two trivial
    -- the slopes are one and the same, so both ranges hold them
    rcases i1 fun i hi => (t1 i (hE i hi)).1 with s1 | ⟨G, F, F2⟩
    · exact Or.inl s1
    rcases i2 fun i hi => (t1 i (hE i hi)).2 with ⟨c, hc, ff⟩ | ⟨G', F', F2'⟩
    · exact Or.inl ⟨c, hc, ff⟩
    have eG : ∀ x ∈ X, ∀ i ∈ W, G x i = G' x i := fun x hx i hi => by
      have hv : Along W (Pi.single i (1:ℝ)) := along_one hi
      simpa [Pi.single_apply] using (F.der x hx _ hv).unique (F'.der x hx _ hv)
    refine Or.inr ⟨G, ⟨F.near, F.cont, fun x hx i hi => overlap_has (hD i) (F.mem x hx i hi) (by rw [eG x hx i hi]; exact F'.mem x hx i hi), F.der⟩, fun rm h2 => ?_⟩
    obtain ⟨M, m, sm⟩ := F2 rm fun i hi j hj => (t2 i j (h2 i hi j hj)).1
    obtain ⟨M', m', sm'⟩ := F2' rm fun i hi j hj => (t2 i j (h2 i hi j hj)).2
    exact ⟨M, fine₂_both rm eG m m' sm sm' hH, sm⟩
  | wider hf V' D' H' hV hD hN hH i1 =>
    have back : ∀ {s q : Option Span}, (ends q).lo ≤ (ends s).lo → (ends s).hi ≤ (ends q).hi → Ends q → Ends s := fun a b c => ⟨c.1.trans_le a, b.trans_lt c.2⟩
    rcases i1 fun i hi => back (hD i).2.1 (hD i).2.2.1 (hE i hi) with a | ⟨G, F, k⟩
    · exact Or.inl a
    refine Or.inr ⟨G, ⟨F.near, F.cont, fun x hx i hi => ⟨(hD i).2.1.trans (F.mem x hx i hi).1, (F.mem x hx i hi).2.trans (hD i).2.2.1⟩, F.der⟩, fun rm hE' => ?_⟩
    obtain ⟨M, m, sm⟩ := k rm fun i hi j hj => back (hH i j).1 (hH i j).2.1 (hE' i hi j hj)
    exact ⟨M, ⟨fun x hx i hi j hj => ⟨(hH i j).1.trans (m.mem x hx i hi j hj).1, (m.mem x hx i hi j hj).2.trans (hH i j).2.1⟩, m.der, m.contG⟩, sm⟩
  | oneWay hf hg D' H' hD hH i1 i2 =>
    rcases i1 fun i hi => wider_ends (hD i) (hE i hi) with a | ⟨G, F, k⟩
    · exact Or.inl a
    refine Or.inr ⟨G, ⟨F.near, F.cont, fun x hx i hi => wider_has (hD i) (F.mem x hx i hi), F.der⟩, fun rm hE' => ?_⟩
    obtain ⟨M, m, sm⟩ := k rm fun i hi j hj => wider_ends (hH i j) (hE' i hi j hj)
    exact ⟨M, ⟨fun x hx i hi j hj => wider_has (hH i j) (m.mem x hx i hi j hj), m.der, m.contG⟩, sm⟩

end Surpyval.GeneralProver

#print axioms Surpyval.GeneralProver.smooth_there
