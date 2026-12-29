import SurpyvalProofs.MultistateFinal

/-!
# Any states without a way back, seen at visits: when there are best rates

Theorem 7 of `docs/proofs/multistate.rst`. The proof is not the page's: in a model without a way back the chance to be in a state `r` a time
`t` after any other is at most `C / (t Λ_r)`, `Λ_r` the total rate of leaving `r` and `C` a number that the rates do not enter
(`leave_mul_chance_le`).
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory Matrix

namespace Surpyval.MultistateVisits

variable {S ρ : Type*} [Fintype S] [DecidableEq S] [Fintype ρ]

attribute [local instance] Matrix.linftyOpNormedAddCommGroup Matrix.linftyOpNormedSpace Matrix.linftyOpNormedRing
  Matrix.linftyOpNormedAlgebra

/-- `b` can be reached from `a` (by no move at all, for `b = a`). -/
abbrev Reach (may : S → S → Prop) (a b : S) : Prop := Relation.ReflTransGen may a b

/-- No state can be come back to. -/
def NoReturn (may : S → S → Prop) : Prop := ∀ a, ¬ Relation.TransGen may a a

/-- The states in an order in which every move goes up. -/
lemma exists_rank {may : S → S → Prop} (h : NoReturn may) : ∃ rank : S → ℕ, ∀ a b, may a b → rank a < rank b := by
  classical
  refine ⟨fun a => (Finset.univ.filter fun c => Relation.TransGen may c a).card, fun a b hab => Finset.card_lt_card ?_⟩
  refine Finset.ssubset_iff_subset_ne.mpr ⟨fun c hc => ?_, fun he => ?_⟩
  · simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hc ⊢
    exact hc.tail hab
  · have ha : a ∈ Finset.univ.filter fun c => Relation.TransGen may c b := by
      simp only [Finset.mem_filter, Finset.mem_univ, true_and]; exact Relation.TransGen.single hab
    rw [← he] at ha
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at ha
    exact h a ha

/-- `x e^{-x t} ≤ 1 / t`. -/
lemma mul_exp_neg_le {x t : ℝ} (ht : 0 < t) : x * exp (-(x * t)) ≤ 1 / t := by
  have h1 := add_one_le_exp (x * t)
  have h2 : exp (-(x * t)) * exp (x * t) = 1 := by rw [← exp_add]; simp
  rw [le_div_iff₀ ht]
  nlinarith [exp_pos (-(x * t)), exp_pos (x * t)]

lemma forward_split (q : S → S → ℝ) (t : ℝ) (a r : S) :
    ∑ c, chance q t a c * gen q c r = (∑ c, if c = r then 0 else chance q t a c * q c r) - leave q r * chance q t a r := by
  have : ∀ c, chance q t a c * gen q c r
      = (if c = r then 0 else chance q t a c * q c r) - if c = r then leave q r * chance q t a r else 0 := fun c => by
    unfold gen; split_ifs with h
    · subst h; ring
    · ring
  simp_rw [this, Finset.sum_sub_distrib]
  simp

/-- **The bound behind Theorem 7**: without a way back, the total rate of leaving a state times the chance to be in it is at most `C / t`, `C` the same
for all rates. -/
lemma leave_mul_chance_le {may : S → S → Prop} (h : NoReturn may) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ q, Allowed may q → ∀ a r t, 0 < t → leave q r * chance q t a r ≤ C / t := by
  obtain ⟨rank, hrank⟩ := exists_rank h
  have key : ∀ k : ℕ, ∃ C : ℝ, 0 ≤ C ∧ ∀ q, Allowed may q → ∀ a r t, rank r < k → 0 < t → leave q r * chance q t a r ≤ C / t := by
    intro k
    induction k with
    | zero => exact ⟨0, le_rfl, fun q _ a r t hr => absurd hr (Nat.not_lt_zero _)⟩
    | succ k ih =>
      obtain ⟨C, hC, ih⟩ := ih
      set N : ℝ := (Fintype.card S : ℝ)
      have hN : 0 ≤ N := Nat.cast_nonneg _
      refine ⟨C + (2 + 2 * (N * C)), by positivity, fun q hq a r t hr ht => ?_⟩
      rcases Nat.lt_succ_iff_lt_or_eq.mp hr with h' | h'
      · exact (ih q hq a r t h' ht).trans (div_le_div_of_nonneg_right (by nlinarith [mul_nonneg hN hC]) ht.le)
      -- what comes into `r`, from the second half of the time on
      set L := leave q r
      have hL : 0 ≤ L := leave_nonneg hq.1 r
      set K := 2 * (N * C) / t
      have hin : ∀ s, t / 2 ≤ s → ∑ c, (if c = r then 0 else chance q s a c * q c r) ≤ K := fun s hs => by
        have hs0 : 0 < s := by linarith
        have h1 : ∀ c ∈ Finset.univ, (if c = r then 0 else chance q s a c * q c r) ≤ C / s := fun c _ => by
          split_ifs with hc
          · positivity
          · by_cases hm : may c r
            · have h2 := ih q hq a c s (by rw [← h']; exact hrank c r hm) hs0
              refine le_trans ?_ h2
              rw [mul_comm]
              refine mul_le_mul_of_nonneg_right ?_ (chance_nonneg hq.1 hs0.le a c)
              have := Finset.single_le_sum (f := fun d => if d = c then 0 else q c d)
                (fun d _ => by split_ifs; exacts [le_rfl, hq.1 c d]) (Finset.mem_univ r)
              rw [ite_eq_right (Ne.symm hc)] at this
              exact this
            · rw [hq.2 c r hm, mul_zero]; positivity
        refine (Finset.sum_le_sum h1).trans ?_
        rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
        have h3 : C / s ≤ C / (t / 2) := div_le_div_of_nonneg_left hC (by linarith) hs
        calc N * (C / s) ≤ N * (C / (t / 2)) := mul_le_mul_of_nonneg_left h3 hN
          _ = K := by simp only [K]; field_simp
      -- `e^{Λ s} (Λ P(s) - K)` falls over the second half
      have hz : ∀ s, HasDerivAt (fun s => exp (L * s) * (L * chance q s a r - K))
          (exp (L * s) * (L * (∑ c, (if c = r then 0 else chance q s a c * q c r) - K))) s := fun s => by
        have he : HasDerivAt (fun s : ℝ => exp (L * s)) (L * exp (L * s)) s := by
          have h : HasDerivAt (fun s : ℝ => L * s) L s := by simpa using (hasDerivAt_id s).const_mul L
          exact h.exp.congr_deriv (by ring)
        refine (he.mul (((chance_forward q s a r).const_mul L).sub_const K)).congr_deriv ?_
        rw [forward_split]; ring
      have hanti : AntitoneOn (fun s => exp (L * s) * (L * chance q s a r - K)) (Ici (t / 2)) :=
        antitoneOn_of_deriv_nonpos (convex_Ici _) (fun s _ => (hz s).continuousAt.continuousWithinAt)
          (fun s _ => (hz s).differentiableAt.differentiableWithinAt) fun s hs => by
            rw [(hz s).deriv]
            exact mul_nonpos_of_nonneg_of_nonpos (exp_pos _).le (mul_nonpos_of_nonneg_of_nonpos hL
              (by linarith [hin s (interior_subset hs)]))
      have h1 := hanti (mem_Ici.mpr le_rfl) (mem_Ici.mpr (by linarith : t / 2 ≤ t)) (by linarith)
      simp only at h1
      have h2 : exp (L * (t / 2)) = exp (L * t) * exp (-(L * (t / 2))) := by rw [← exp_add]; congr 1; ring
      rw [h2, mul_assoc] at h1
      have h3 := le_of_mul_le_mul_left h1 (exp_pos _)
      have hK : 0 ≤ K := by positivity
      have h4 : L * chance q (t / 2) a r - K ≤ L := by
        nlinarith [mul_le_mul_of_nonneg_left (chance_le_one hq.1 (by linarith : 0 ≤ t / 2) a r) hL]
      have h5 := mul_le_mul_of_nonneg_left h4 (exp_pos (-(L * (t / 2)))).le
      have h6 := mul_exp_neg_le (x := L) (t := t / 2) (by linarith)
      have h7 : 1 / (t / 2) = 2 / t := by field_simp
      rw [h7] at h6
      have h8 : (C + (2 + 2 * (N * C))) / t = C / t + 2 / t + K := by simp only [K]; ring
      rw [h8]
      have : 0 ≤ C / t := by positivity
      nlinarith
  obtain ⟨C, hC, h1⟩ := key (Finset.univ.sup rank + 1)
  exact ⟨C, hC, fun q hq a r t ht => h1 q hq a r t (Nat.lt_succ_of_le (Finset.le_sup (Finset.mem_univ r))) ht⟩

/-! ## The chances and the ways -/

lemma hasSum_chance (q : S → S → ℝ) (t : ℝ) (a b : S) :
    HasSum (fun k : ℕ => (k.factorial : ℝ)⁻¹ * ((t • gen q) ^ k) a b) (chance q t a b) := by
  have hs := NormedSpace.exp_series_hasSum_exp' (𝕂 := ℝ) (t • gen q)
  exact (Pi.hasSum.mp (Pi.hasSum.mp hs a) b)

lemma gen_zero {may : S → S → Prop} {q : S → S → ℝ} (hq : Allowed may q) {a b : S} (h : ¬ Reach may a b) : gen q a b = 0 := by
  unfold gen; split_ifs with hab
  · subst hab; exact absurd Relation.ReflTransGen.refl h
  · exact hq.2 a b fun hm => h (Relation.ReflTransGen.single hm)

lemma pow_zero_of_not_reach {may : S → S → Prop} {q : S → S → ℝ} (hq : Allowed may q) (t : ℝ) (k : ℕ) :
    ∀ a b, ¬ Reach may a b → ((t • gen q) ^ k) a b = 0 := by
  induction k with
  | zero =>
    intro a b h
    rw [pow_zero, Matrix.one_apply, ite_eq_right fun hab => h (by rw [hab])]
  | succ k ih =>
    intro a b h
    rw [pow_succ', Matrix.mul_apply]
    refine Finset.sum_eq_zero fun c _ => ?_
    by_cases hac : Reach may a c
    · rw [ih c b fun hcb => h (hac.trans hcb), mul_zero]
    · rw [Matrix.smul_apply, gen_zero hq hac, smul_zero, zero_mul]

/-- The rates out of a state that no way from `a` to `b` goes through do not enter the chance. -/
lemma chance_congr {may : S → S → Prop} {q q' : S → S → ℝ} (hq : Allowed may q) (hq' : Allowed may q') {a b : S}
    (h : ∀ r, Reach may a r → Reach may r b → q r = q' r) (t : ℝ) : chance q t a b = chance q' t a b := by
  have hpow : ∀ k : ℕ, ∀ x, Reach may a x → ((t • gen q) ^ k) x b = ((t • gen q') ^ k) x b := fun k => by
    induction k with
    | zero => intro x _; rw [pow_zero, pow_zero]
    | succ k ih =>
      intro x hx
      by_cases hxb : Reach may x b
      · have hr := h x hx hxb
        rw [pow_succ', pow_succ', Matrix.mul_apply, Matrix.mul_apply]
        refine Finset.sum_congr rfl fun c _ => ?_
        have hg : gen q x c = gen q' x c := by unfold gen leave; rw [hr]
        rw [Matrix.smul_apply, Matrix.smul_apply, hg]
        by_cases hc : Reach may x c
        · rw [ih c (hx.trans hc)]
        · rw [gen_zero hq' hc]; simp
      · rw [pow_zero_of_not_reach hq t _ x b hxb, pow_zero_of_not_reach hq' t _ x b hxb]
  have h1 := hasSum_chance q' t a b
  have h2 : (fun k : ℕ => (k.factorial : ℝ)⁻¹ * ((t • gen q') ^ k) a b) = fun k : ℕ => (k.factorial : ℝ)⁻¹ * ((t • gen q) ^ k) a b :=
    funext fun k => by rw [hpow k a Relation.ReflTransGen.refl]
  rw [h2] at h1
  exact (hasSum_chance q t a b).unique h1

/-- Over a time `s` and then a time `u`. -/
lemma chance_add (q : S → S → ℝ) (s u : ℝ) (a b : S) : chance q (s + u) a b = ∑ c, chance q s a c * chance q u c b := by
  have h : Commute (s • gen q) (u • gen q) := ((Commute.refl (gen q)).smul_left s).smul_right u
  rw [chance, add_smul, Matrix.exp_add_of_commute _ _ h, Matrix.mul_apply]
  rfl

lemma inflow_nonneg {q : S → S → ℝ} (hq : Rates q) {t : ℝ} (ht : 0 ≤ t) (a r : S) :
    ∑ c, (if c = r then 0 else chance q t a c * q c r) ≥ 0 :=
  Finset.sum_nonneg fun c _ => by split_ifs; exacts [le_rfl, mul_nonneg (chance_nonneg hq ht a c) (hq c r)]

/-- `e^{Λ t}` times the chance rises, by what comes in. -/
lemma lifted (q : S → S → ℝ) (a r : S) (t : ℝ) : HasDerivAt (fun t => exp (leave q r * t) * chance q t a r)
    (exp (leave q r * t) * ∑ c, if c = r then 0 else chance q t a c * q c r) t := by
  have he : HasDerivAt (fun s : ℝ => exp (leave q r * s)) (leave q r * exp (leave q r * t)) t := by
    have h : HasDerivAt (fun s : ℝ => leave q r * s) (leave q r) t := by simpa using (hasDerivAt_id t).const_mul (leave q r)
    exact h.exp.congr_deriv (by ring)
  refine (he.mul (chance_forward q t a r)).congr_deriv ?_
  rw [forward_split]; ring

lemma chance_self_pos {q : S → S → ℝ} (hq : Rates q) {t : ℝ} (ht : 0 ≤ t) (a : S) : 0 < chance q t a a := by
  have hm : MonotoneOn (fun t => exp (leave q a * t) * chance q t a a) (Ici 0) :=
    monotoneOn_of_deriv_nonneg (convex_Ici _) (fun s _ => (lifted q a a s).continuousAt.continuousWithinAt)
      (fun s _ => (lifted q a a s).differentiableAt.differentiableWithinAt) fun s hs => by
        rw [(lifted q a a s).deriv]
        exact mul_nonneg (exp_pos _).le (inflow_nonneg hq (interior_subset hs) a a)
  have := hm (mem_Ici.mpr le_rfl) (mem_Ici.mpr ht) ht
  simp only [mul_zero, exp_zero, one_mul, chance_zero, ite_true] at this
  exact (mul_pos_iff_of_pos_left (exp_pos _)).mp (lt_of_lt_of_le one_pos this)

lemma chance_step_pos {q : S → S → ℝ} (hq : Rates q) {t : ℝ} (ht : 0 < t) {c b : S} (hcb : c ≠ b) (h : 0 < q c b) :
    0 < chance q t c b := by
  have hm : StrictMonoOn (fun t => exp (leave q b * t) * chance q t c b) (Ici 0) :=
    strictMonoOn_of_deriv_pos (convex_Ici _) (fun s _ => (lifted q c b s).continuousAt.continuousWithinAt) fun s hs => by
      rw [(lifted q c b s).deriv]
      have hs0 : 0 ≤ s := interior_subset hs
      refine mul_pos (exp_pos _) (Finset.sum_pos' (fun d _ => by
        split_ifs; exacts [le_rfl, mul_nonneg (chance_nonneg hq hs0 c d) (hq d b)]) ⟨c, Finset.mem_univ _, ?_⟩)
      rw [ite_eq_right hcb]
      exact mul_pos (chance_self_pos hq hs0 c) h
  have := hm (mem_Ici.mpr le_rfl) (mem_Ici.mpr ht.le) ht
  simp only [mul_zero, exp_zero, chance_zero, ite_eq_right hcb] at this
  exact (mul_pos_iff_of_pos_left (exp_pos _)).mp this

/-- Where every rate that is allowed is above 0, so is the chance of every state that can be reached. -/
lemma chance_pos {may : S → S → Prop} {q : S → S → ℝ} (hq : Rates q) (hpos : ∀ a b, may a b → 0 < q a b) {t : ℝ} (ht : 0 < t)
    {a b : S} (h : Reach may a b) : 0 < chance q t a b := by
  induction h generalizing t with
  | refl => exact chance_self_pos hq ht.le a
  | @tail c b _ hcb ih =>
    by_cases hne : c = b
    · subst hne; exact ih ht
    have h1 := ih (t := t / 2) (by linarith)
    have h2 := chance_step_pos hq (t := t / 2) (by linarith) hne (hpos c b hcb)
    have h3 := chance_add q (t / 2) (t / 2) a b
    rw [add_halves] at h3
    rw [h3]
    exact Finset.sum_pos' (fun d _ => mul_nonneg (chance_nonneg hq (by linarith) a d) (chance_nonneg hq (by linarith) d b))
      ⟨c, Finset.mem_univ _, mul_pos h1 h2⟩

lemma chance_continuous (t : ℝ) (a b : S) : Continuous fun q : S → S → ℝ => chance q t a b := by
  have hl : ∀ a, Continuous fun q : S → S → ℝ => leave q a := fun a => continuous_finsetSum _ fun c _ => by
    split_ifs <;> fun_prop
  have hg : ∀ a b, Continuous fun q : S → S → ℝ => gen q a b := fun a b => by
    by_cases h : a = b
    · simp only [gen, h, ite_true]; exact (hl b).neg
    · simp only [gen, h, ite_false]; fun_prop
  have h1 : Continuous fun q : S → S → ℝ => t • gen q := Continuous.const_smul (continuous_matrix hg) t
  exact (NormedSpace.exp_continuous.comp h1).matrix_elem a b

/-! ## Theorem 7 -/

/-- A visit: seen in `a`, and a time `t` later in `b`; `n` is its weight. -/
structure Visit (S : Type*) where
  a : S
  b : S
  t : ℝ
  n : ℝ

/-- Some time goes by, and what is seen can happen. -/
def Visit.Legal (v : Visit S) (may : S → S → Prop) : Prop := 0 < v.t ∧ 0 < v.n ∧ Reach may v.a v.b

noncomputable def visitLik (v : ρ → Visit S) (q : S → S → ℝ) : ℝ := ∏ i, chance q (v i).t (v i).a (v i).b ^ (v i).n

/-- A unit can have been in `r`: it is on a way from the one state to the other of some two visits. -/
def CanHaveBeen (may : S → S → Prop) (v : ρ → Visit S) (r : S) : Prop := ∃ i, Reach may (v i).a r ∧ Reach may r (v i).b

/-- **Theorem 7** of multistate.rst. No state can be come back to, the rates are the same for every unit at every time, and no time of a move is
known. If every state that is left, and that a unit can have been in, was seen at some visit that is not its unit's first, there are best rates. -/
theorem visits_no_return_best_exists {may : S → S → Prop} (hno : NoReturn may) {v : ρ → Visit S} (hv : ∀ i, (v i).Legal may)
    (hseen : ∀ r, (∃ c, may r c) → CanHaveBeen may v r → ∃ i, (v i).b = r) :
    ∃ q, Allowed may q ∧ ∀ q', Allowed may q' → visitLik v q' ≤ visitLik v q := by
  classical
  obtain ⟨C, hC, hbound⟩ := leave_mul_chance_le hno
  set one : S → S → ℝ := fun a b => if may a b then 1 else 0
  have hone : Allowed may one := ⟨fun a b => by simp only [one]; split_ifs <;> norm_num, fun a b h => ite_eq_right h⟩
  have c0 : ∀ {q}, Allowed may q → ∀ i, 0 ≤ chance q (v i).t (v i).a (v i).b ∧ chance q (v i).t (v i).a (v i).b ≤ 1 :=
    fun hq i => ⟨chance_nonneg hq.1 (hv i).1.le _ _, chance_le_one hq.1 (hv i).1.le _ _⟩
  have hL1 : 0 < visitLik v one := Finset.prod_pos fun i _ => rpow_pos_of_pos
    (chance_pos hone.1 (fun a b h => by simp [one, h]) (hv i).1 (hv i).2.2) _
  -- the rates out of states that no unit can have been in put to 0
  set cut : (S → S → ℝ) → S → S → ℝ := fun q a b => if CanHaveBeen may v a then q a b else 0
  have hcut : ∀ {q}, Allowed may q → Allowed may (cut q) ∧ visitLik v (cut q) = visitLik v q := fun {q} hq => by
    have h1 : Allowed may (cut q) := ⟨fun a b => by simp only [cut]; split_ifs; exacts [hq.1 a b, le_rfl],
      fun a b h => by simp only [cut]; split_ifs; exacts [hq.2 a b h, rfl]⟩
    refine ⟨h1, Finset.prod_congr rfl fun i _ => ?_⟩
    rw [chance_congr h1 hq (fun r hr hr' => funext fun b => ite_eq_left ⟨i, hr, hr'⟩)]
  -- a bound for the total rate of each state that a unit can have been in
  have hU : ∀ r, ∃ U : ℝ, 0 ≤ U ∧ ∀ q, Allowed may q → visitLik v one ≤ visitLik v q → CanHaveBeen may v r → leave q r ≤ U := fun r => by
    by_cases h : (∃ c, may r c) ∧ CanHaveBeen may v r
    · obtain ⟨i, hi⟩ := hseen r h.1 h.2
      have hn := (hv i).2.1
      have ht := (hv i).1
      set x := visitLik v one ^ ((v i).n)⁻¹
      have hx : 0 < x := rpow_pos_of_pos hL1 _
      refine ⟨C / (v i).t / x, by positivity, fun q hq hle _ => ?_⟩
      have h1 : visitLik v q ≤ chance q (v i).t (v i).a (v i).b ^ (v i).n := by
        rw [visitLik, ← Finset.mul_prod_erase _ _ (Finset.mem_univ i)]
        exact mul_le_of_le_one_right (rpow_nonneg (c0 hq i).1 _) (Finset.prod_le_one₀
          (fun j _ => rpow_nonneg (c0 hq j).1 _) fun j _ => rpow_le_one (c0 hq j).1 (c0 hq j).2 (hv j).2.1.le)
      have h2 : x ≤ chance q (v i).t (v i).a (v i).b := by
        have := rpow_le_rpow hL1.le (hle.trans h1) (inv_nonneg.mpr hn.le)
        rwa [← rpow_mul (c0 hq i).1, mul_inv_cancel₀ hn.ne', rpow_one] at this
      have h3 := hbound q hq (v i).a r (v i).t ht
      rw [hi] at h2
      rw [le_div_iff₀ hx]
      exact (mul_le_mul_of_nonneg_left h2 (leave_nonneg hq.1 r)).trans h3
    · refine ⟨0, le_rfl, fun q hq _ hr => le_of_eq (Finset.sum_eq_zero fun c _ => ?_)⟩
      split_ifs
      · rfl
      · exact hq.2 r c fun hm => h ⟨⟨c, hm⟩, hr⟩
  choose U hU0 hU using hU
  -- the best in a closed box is the best
  set K : Set (S → S → ℝ) := {q | (∀ a b, q a b ∈ Icc (0 : ℝ) (max (U a) 1)) ∧ ∀ a b, ¬ may a b → q a b = 0}
  have hK : IsCompact K := by
    have h1 : IsCompact (Set.pi univ fun a : S => Set.pi univ fun _ : S => Icc (0 : ℝ) (max (U a) 1)) :=
      isCompact_univ_pi fun a => isCompact_univ_pi fun _ => isCompact_Icc
    refine h1.of_isClosed_subset ?_ fun q hq a _ b _ => hq.1 a b
    have e : K = (⋂ a, ⋂ b, {q : S → S → ℝ | q a b ∈ Icc (0 : ℝ) (max (U a) 1)}) ∩
        ⋂ a, ⋂ b, {q : S → S → ℝ | ¬ may a b → q a b = 0} := by
      ext q; simp [K]
    rw [e]
    refine (isClosed_iInter fun a => isClosed_iInter fun b => ?_).inter (isClosed_iInter fun a => isClosed_iInter fun b => ?_)
    · exact isClosed_Icc.preimage (by fun_prop : Continuous fun q : S → S → ℝ => q a b)
    · by_cases h : may a b
      · simp [h]
      · simp only [h, not_false_eq_true, true_implies]
        exact isClosed_eq (by fun_prop) continuous_const
  have hmem : one ∈ K := ⟨fun a b => ⟨hone.1 a b, by
    simp only [one]; split_ifs; exacts [le_max_right _ _, zero_le_one.trans (le_max_right _ _)]⟩, hone.2⟩
  have hc : Continuous (visitLik v) := continuous_finsetProd _ fun i _ =>
    (continuous_rpow_const (hv i).2.1.le).comp (chance_continuous _ _ _)
  obtain ⟨q, hq, hmax⟩ := hK.exists_isMaxOn ⟨_, hmem⟩ hc.continuousOn
  refine ⟨q, ⟨fun a b => (hq.1 a b).1, hq.2⟩, fun q' hq' => ?_⟩
  by_cases hle : visitLik v one ≤ visitLik v q'
  · obtain ⟨h1, h2⟩ := hcut hq'
    rw [← h2]
    refine isMaxOn_iff.mp hmax _ ⟨fun a b => ⟨h1.1 a b, ?_⟩, h1.2⟩
    simp only [cut]; split_ifs with hr
    · by_cases hab : b = a
      · subst hab
        rw [hq'.2 b b fun hm => hno b (Relation.TransGen.single hm)]
        exact zero_le_one.trans (le_max_right _ _)
      · have h3 := Finset.single_le_sum (f := fun d => if d = a then 0 else q' a d)
          (fun d _ => by split_ifs; exacts [le_rfl, hq'.1 a d]) (Finset.mem_univ b)
        simp only [hab, ite_false] at h3
        exact (h3.trans (hU a q' hq' hle hr)).trans (le_max_left _ _)
    · exact zero_le_one.trans (le_max_right _ _)
  · exact (not_le.mp hle).le.trans (isMaxOn_iff.mp hmax _ hmem)

end Surpyval.MultistateVisits

#print axioms Surpyval.MultistateVisits.leave_mul_chance_le
#print axioms Surpyval.MultistateVisits.visits_no_return_best_exists
