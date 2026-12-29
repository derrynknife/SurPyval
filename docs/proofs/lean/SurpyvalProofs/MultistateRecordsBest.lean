import SurpyvalProofs.MultistateRecords

/-!
# Any states without a way back: best rates where a visit saw one of several states, or times are known, or the rates change

The two paragraphs after Theorem 7 of `docs/proofs/multistate.rst`.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory Matrix

namespace Surpyval.MultistateVisits

variable {S P ρ : Type*} [Fintype S] [DecidableEq S] [Fintype P] [Fintype ρ] {may : S → S → Prop} {u : ρ → Unit' S P}

/-- No other state than `r` was seen. -/
def Only (r : S) (w : S → ℝ) : Prop := ∀ b, w b ≠ 0 → b = r

/-- The states that are allowed at all have the rate 1. -/
noncomputable def ones (may : S → S → Prop) : P → S → S → ℝ := by
  classical exact fun _ a b => if may a b then 1 else 0

lemma ones_allowed : AllowedIn may (ones may : P → S → S → ℝ) := fun p => by
  unfold ones
  exact ⟨fun a b => by dsimp only; split_ifs <;> norm_num, fun a b h => ite_eq_right h⟩

lemma unitLik_nonneg {q : P → S → S → ℝ} (hq : AllowedIn may q) {v : Unit' S P} (hv : v.Legal may) : 0 ≤ unitLik q v :=
  Finset.sum_nonneg fun a _ => mul_nonneg (hv.2.1 a) (back_nonneg hq hv.2.2.1 a)

lemma recordLik_ones_pos (hno : NoReturn may) (hu : ∀ i, (u i).Legal may) : 0 < recordLik u (ones may) := by
  refine Finset.prod_pos fun i _ => rpow_pos_of_pos ?_ _
  obtain ⟨-, h1, h2, a, h3, h4⟩ := hu i
  refine Finset.sum_pos' (fun a _ => mul_nonneg (h1 a) (back_nonneg ones_allowed h2 a)) ⟨a, Finset.mem_univ a, mul_pos (lt_of_le_of_ne (h1 a) h3.symm) ?_⟩
  exact back_pos hno ones_allowed (fun p a b h => by simp [ones, h]) h2 a h4

/-- The rates of all states that no unit can have been in put to 0. -/
noncomputable def cutTo (may : S → S → Prop) (u : ρ → Unit' S P) (q : P → S → S → ℝ) : P → S → S → ℝ := by
  classical exact fun p a b => if MayHaveBeen may u a then q p a b else 0

lemma cutTo_allowed {q : P → S → S → ℝ} (hq : AllowedIn may q) : AllowedIn may (cutTo may u q) := fun p => by
  unfold cutTo
  exact ⟨fun a b => by dsimp only; split_ifs; exacts [(hq p).1 a b, le_rfl], fun a b h => by dsimp only; split_ifs; exacts [(hq p).2 a b h, rfl]⟩

lemma cutTo_lik {q : P → S → S → ℝ} (hq : AllowedIn may q) : recordLik u (cutTo may u q) = recordLik u q := by
  refine Finset.prod_congr rfl fun i _ => ?_
  congr 1
  refine Finset.sum_congr rfl fun a _ => ?_
  by_cases ha : (u i).first a = 0
  · rw [ha, zero_mul, zero_mul]
  · rw [back_congr (cutTo_allowed hq) hq fun r hr p => ?_]
    funext b; unfold cutTo; exact ite_eq_left ⟨i, a, ha, hr⟩

lemma cutTo_leave {q : P → S → S → ℝ} {r : S} (hr : ¬MayHaveBeen may u r) (p : P) : leave (cutTo may u q p) r = 0 := by
  refine Finset.sum_eq_zero fun c _ => ?_
  unfold cutTo; rw [ite_eq_right hr]; simp

/-- If rates that are as good as rates of 1 are bounded, there are best rates. -/
lemma records_best_of_bound (hno : NoReturn may) (hu : ∀ i, (u i).Legal may) {B : ℝ}
    (hB : ∀ q, AllowedIn may q → (∀ r, ¬MayHaveBeen may u r → ∀ p, leave (q p) r = 0) → recordLik u (ones may) ≤ recordLik u q →
      ∀ p r, leave (q p) r ≤ B) :
    ∃ q, AllowedIn may q ∧ ∀ q', AllowedIn may q' → recordLik u q' ≤ recordLik u q := by
  set K : Set (P → S → S → ℝ) := {q | (∀ p a b, q p a b ∈ Icc (0 : ℝ) (max B 1)) ∧ ∀ p a b, ¬ may a b → q p a b = 0}
  have hK : IsCompact K := by
    have h1 : IsCompact (Set.pi univ fun _ : P => Set.pi univ fun _ : S => Set.pi univ fun _ : S => Icc (0 : ℝ) (max B 1)) :=
      isCompact_univ_pi fun _ => isCompact_univ_pi fun _ => isCompact_univ_pi fun _ => isCompact_Icc
    refine h1.of_isClosed_subset ?_ fun q hq p _ a _ b _ => hq.1 p a b
    have e : K = (⋂ p, ⋂ a, ⋂ b, {q : P → S → S → ℝ | q p a b ∈ Icc (0 : ℝ) (max B 1)}) ∩
        ⋂ p, ⋂ a, ⋂ b, {q : P → S → S → ℝ | ¬ may a b → q p a b = 0} := by
      ext q; simp [K]
    rw [e]
    refine (isClosed_iInter fun p => isClosed_iInter fun a => isClosed_iInter fun b => ?_).inter
      (isClosed_iInter fun p => isClosed_iInter fun a => isClosed_iInter fun b => ?_)
    · exact isClosed_Icc.preimage (by fun_prop : Continuous fun q : P → S → S → ℝ => q p a b)
    · by_cases h : may a b
      · simp [h]
      · simp only [h, not_false_eq_true, true_implies]
        exact isClosed_eq (by fun_prop) continuous_const
  have hmem : (ones may : P → S → S → ℝ) ∈ K := ⟨fun p a b => ⟨(ones_allowed p).1 a b, by
    unfold ones; split_ifs; exacts [le_max_right _ _, zero_le_one.trans (le_max_right _ _)]⟩, fun p => (ones_allowed p).2⟩
  obtain ⟨q, hq, hmax⟩ := hK.exists_isMaxOn ⟨_, hmem⟩ (recordLik_continuous fun i => (hu i).1).continuousOn
  refine ⟨q, fun p => ⟨fun a b => (hq.1 p a b).1, hq.2 p⟩, fun q' hq' => ?_⟩
  by_cases hle : recordLik u (ones may) ≤ recordLik u q'
  · rw [← cutTo_lik hq'] at hle ⊢
    have h1 := cutTo_allowed (u := u) hq'
    refine isMaxOn_iff.mp hmax _ ⟨fun p a b => ⟨(h1 p).1 a b, ?_⟩, fun p => (h1 p).2⟩
    by_cases hab : b = a
    · subst hab
      rw [(h1 p).2 b b fun hm => hno b (Relation.TransGen.single hm)]
      exact zero_le_one.trans (le_max_right _ _)
    · have h3 := Finset.single_le_sum (f := fun d => if d = a then 0 else cutTo may u q' p a d)
        (fun d _ => by split_ifs; exacts [le_rfl, (h1 p).1 a d]) (Finset.mem_univ b)
      simp only [hab, ite_false] at h3
      exact (h3.trans (hB _ h1 (fun r hr p => cutTo_leave hr p) hle p a)).trans (le_max_left _ _)
  · exact (not_le.mp hle).le.trans (isMaxOn_iff.mp hmax _ hmem)

/-- The likelihood is small where one gap of one unit has little chance. -/
lemma recordLik_le (hu : ∀ i, (u i).Legal may) {q : P → S → S → ℝ} (hq : AllowedIn may q) {c β : ℝ} (hc : 1 ≤ c) (hβ : 0 ≤ β)
    (hs : ∀ i, ∀ s ∈ (u i).steps, ∀ a, ∑ b, stepM q s a b ≤ c) {i : ρ} {l₁ l₂ : List (Step S P)} {s : Step S P}
    (e : (u i).steps = l₁ ++ s :: l₂) (h : ∀ a, lastW (u i).first l₁ a ≠ 0 → ∑ b, stepM q s a b * s.w b ≤ β) :
    recordLik u q ≤ (∏ j, ((∑ a, (u j).first a) * c ^ (u j).steps.length) ^ (u j).n) * β ^ (u i).n := by
  classical
  have hfirst : ∀ j, 0 ≤ ∑ a, (u j).first a := fun j => Finset.sum_nonneg fun a _ => (hu j).2.1 a
  have hc0 : 0 ≤ c := by linarith
  have hall : ∀ j, unitLik q (u j) ≤ (∑ a, (u j).first a) * c ^ (u j).steps.length := fun j => by
    rw [Finset.sum_mul]
    exact Finset.sum_le_sum fun a _ => mul_le_mul_of_nonneg_left (back_le hq hc (hu j).2.2.1 (hs j) a) ((hu j).2.1 a)
  have hone : unitLik q (u i) ≤ (∑ a, (u i).first a) * c ^ (u i).steps.length * β := by
    have hmem : ∀ x, x ∈ l₁ ∨ x = s ∨ x ∈ l₂ → x ∈ (u i).steps := fun x hx => by rw [e]; simpa using hx
    have hl := (hu i).2.2.1
    rw [Finset.sum_mul, Finset.sum_mul]
    refine Finset.sum_le_sum fun a _ => ?_
    by_cases ha : (u i).first a = 0
    · rw [ha]; simp
    · rw [mul_assoc]
      refine mul_le_mul_of_nonneg_left ?_ ((hu i).2.1 a)
      have h1 := back_le_at hq hc hβ (hl s (hmem s (by simp))) (l₂ := l₂) (fun x hx => hl x (hmem x (by simp [hx])))
        (fun x hx => hs i x (hmem x (by simp [hx]))) (l₁ := l₁) (v := (u i).first) (fun x hx => hl x (hmem x (by simp [hx])))
        (fun x hx => hs i x (hmem x (by simp [hx]))) h a ha
      rw [e]
      refine h1.trans (mul_le_mul_of_nonneg_right (pow_le_pow_right₀ hc ?_) hβ)
      simp only [List.length_append, List.length_cons]; omega
  rw [recordLik, ← Finset.mul_prod_erase _ _ (Finset.mem_univ i), ← Finset.mul_prod_erase _ _ (Finset.mem_univ i), mul_right_comm,
    ← mul_rpow (mul_nonneg (hfirst i) (by positivity)) hβ]
  refine mul_le_mul (rpow_le_rpow (unitLik_nonneg hq (hu i)) hone (hu i).1.le) ?_ (Finset.prod_nonneg fun j _ => rpow_nonneg (unitLik_nonneg hq (hu j)) _)
    (rpow_nonneg (mul_nonneg (mul_nonneg (hfirst i) (by positivity)) hβ) _)
  exact Finset.prod_le_prod₀ (fun j _ => rpow_nonneg (unitLik_nonneg hq (hu j)) _) fun j _ => rpow_le_rpow (unitLik_nonneg hq (hu j)) (hall j) (hu j).1.le

/-- **After Theorem 7** of multistate.rst: a visit that says only that the unit was in one of several states does no harm. No state can be come back to, the
rates are the same for every unit at every time (one period), and no time of a move is known. If every state that is left, and that a unit can have been in,
was seen at some visit that is not its unit's first, that state and no other, there are best rates. -/
theorem records_sets_best_exists {u : ρ → Unit' S Unit} (hno : NoReturn may) (hu : ∀ i, (u i).Legal may)
    (hvis : ∀ i, ∀ s ∈ (u i).steps, s.kind = .visit ∧ ∃ t, s.pieces = [(t, ())])
    (hseen : ∀ r, (∃ c, may r c) → MayHaveBeen may u r → ∃ i, ∃ s ∈ (u i).steps, Only r s.w) :
    ∃ q, AllowedIn may q ∧ ∀ q', AllowedIn may q' → recordLik u q' ≤ recordLik u q := by
  classical
  obtain ⟨C, hC, hbound⟩ := leave_mul_chance_le hno
  have hL1 := recordLik_ones_pos hno hu
  set A := ∏ j, ((∑ a, (u j).first a) * (1 : ℝ) ^ (u j).steps.length) ^ (u j).n
  have hA : 0 ≤ A := Finset.prod_nonneg fun j _ => rpow_nonneg (mul_nonneg (Finset.sum_nonneg fun a _ => (hu j).2.1 a) (by positivity)) _
  -- a bound for each state
  have key : ∀ r, ∃ B : ℝ, ∀ q, AllowedIn may q → (∀ r, ¬MayHaveBeen may u r → ∀ p, leave (q p) r = 0) → recordLik u (ones may) ≤ recordLik u q →
      leave (q ()) r ≤ B := by
    intro r
    by_cases h : (∃ c, may r c) ∧ MayHaveBeen may u r
    swap
    · refine ⟨0, fun q hq hz _ => ?_⟩
      by_cases h1 : MayHaveBeen may u r
      · have h2 : ∀ c, ¬ may r c := fun c hc => h ⟨⟨c, hc⟩, h1⟩
        exact (leave_final (hq ()) h2).le
      · exact (hz r h1 ()).le
    obtain ⟨i, s, hs, honly⟩ := hseen r h.1 h.2
    obtain ⟨l₁, l₂, e⟩ := List.append_of_mem hs
    obtain ⟨hk, t, ht⟩ := hvis i s hs
    have hleg := (hu i).2.2.1 s hs
    have ht0 : 0 < t := by obtain ⟨x, hx, hx0⟩ := hleg.2.1; rw [ht] at hx; simp only [List.mem_singleton] at hx; rw [hx] at hx0; exact hx0
    have hn := (hu i).1
    -- the likelihood is at most `A (C / (t Λ)) ^ n`
    have hlim : Tendsto (fun x : ℝ => A * (C / t / x) ^ (u i).n) atTop (𝓝 0) := by
      have h1 : Tendsto (fun x : ℝ => (C / t / x) ^ (u i).n) atTop (𝓝 (0 ^ (u i).n)) :=
        (tendsto_const_nhds.div_atTop tendsto_id).rpow_const (Or.inr hn.le)
      rw [zero_rpow hn.ne'] at h1
      simpa using h1.const_mul A
    obtain ⟨B, hB⟩ := eventually_atTop.mp ((hlim.eventually (gt_mem_nhds hL1)).and (eventually_gt_atTop 0))
    refine ⟨B, fun q hq _ hle => not_lt.mp fun hlt => ?_⟩
    obtain ⟨h1, h2⟩ := hB _ hlt.le
    refine absurd (hle.trans (recordLik_le hu hq le_rfl (β := C / t / leave (q ()) r) (by positivity) (fun j x hx a => ?_) e fun a _ => ?_)) (not_le.mpr h1)
    · exact (stepM_sum hq ((hu j).2.2.1 x hx) (T := ∑ p, ∑ c, leave (q p) c) (fun p c =>
        (Finset.single_le_sum (fun c _ => leave_nonneg (hq p).1 c) (Finset.mem_univ c)).trans
          (Finset.single_le_sum (f := fun p => ∑ c, leave (q p) c) (fun p _ => Finset.sum_nonneg fun c _ => leave_nonneg (hq p).1 c) (Finset.mem_univ p))) a).2 (hvis j x hx).1
    · rw [Finset.sum_eq_single r (fun b _ hb => by
        have : s.w b = 0 := by by_contra hc; exact hb (honly b hc)
        rw [this, mul_zero]) (by simp)]
      have h3 : stepM q s a r = chance (q ()) t a r := by
        unfold stepM; rw [hk, ht]; simp [gapM]
      have h4 := hbound (q ()) (hq ()) a r t ht0
      rw [h3, le_div_iff₀ h2]
      have h5 := mul_le_of_le_one_right (chance_nonneg (hq ()).1 ht0.le a r) (hleg.2.2 r).2
      nlinarith [mul_le_mul_of_nonneg_right h5 h2.le]
  choose B hB using key
  refine records_best_of_bound hno hu (B := ∑ r, max (B r) 0) fun q hq hz hle p r => ?_
  exact ((hB r q hq hz hle).trans (le_max_left _ _)).trans (Finset.single_le_sum (f := fun r => max (B r) 0) (fun r _ => le_max_right _ _) (Finset.mem_univ r))

/-- **After Theorem 7** of multistate.rst: where times are known, or the rates change at given times. No state can be come back to. If for every state that is
left, and that a unit can have been in, and in every period, a unit was seen in it, and no other, at both ends of a gap that reaches into the period, there
are best rates. -/
theorem records_known_times_best_exists (hno : NoReturn may) (hu : ∀ i, (u i).Legal may)
    (hseen : ∀ r, (∃ c, may r c) → MayHaveBeen may u r → ∀ p, ∃ i l₁ s l₂ t, (u i).steps = l₁ ++ s :: l₂ ∧ Only r (lastW (u i).first l₁) ∧ Only r s.w ∧
      (∀ p, s.kind ≠ .entered p) ∧ (t, p) ∈ s.pieces ∧ 0 < t) :
    ∃ q, AllowedIn may q ∧ ∀ q', AllowedIn may q' → recordLik u q' ≤ recordLik u q := by
  classical
  have hL1 := recordLik_ones_pos (P := P) hno hu
  -- the likelihood at the largest total rate `x`, that of the state `r` in the period `p`
  set N := ∑ j, ((u j).steps.length : ℝ) * (u j).n
  set A := ∏ j, (∑ a, (u j).first a) ^ (u j).n
  have key : ∀ (r : S) (p : P), ∃ B : ℝ, ∀ q, AllowedIn may q → (∀ r, ¬MayHaveBeen may u r → ∀ p, leave (q p) r = 0) →
      recordLik u (ones may) ≤ recordLik u q → (∀ p' r', leave (q p') r' ≤ leave (q p) r) → leave (q p) r ≤ B := by
    intro r p
    by_cases h : (∃ c, may r c) ∧ MayHaveBeen may u r
    swap
    · refine ⟨0, fun q hq hz _ _ => ?_⟩
      by_cases h1 : MayHaveBeen may u r
      · have h2 : ∀ c, ¬ may r c := fun c hc => h ⟨⟨c, hc⟩, h1⟩
        exact (leave_final (hq p) h2).le
      · exact (hz r h1 p).le
    obtain ⟨i, l₁, s, l₂, t, e, ho₁, ho₂, hk, hp, ht⟩ := hseen r h.1 h.2 p
    have hs : s ∈ (u i).steps := by rw [e]; simp
    have hleg := (hu i).2.2.1 s hs
    have hn := (hu i).1
    have hlim : Tendsto (fun x : ℝ => A * ((1 + x) ^ N * exp (-(t * (u i).n) * x))) atTop (𝓝 0) := by
      have h1 := tendsto_rpow_mul_exp_neg_mul_atTop_nhds_zero N (t * (u i).n) (mul_pos ht hn)
      have h2 := h1.comp (tendsto_atTop_add_const_left atTop 1 tendsto_id)
      have h3 := h2.const_mul (exp (t * (u i).n))
      rw [mul_zero] at h3
      have h4 := h3.const_mul A
      rw [mul_zero] at h4
      refine h4.congr fun x => ?_
      simp only [Function.comp_apply, id]
      rw [show -(t * (u i).n) * (1 + x) = -(t * (u i).n) + -(t * (u i).n) * x by ring, exp_add, exp_neg]
      have := (exp_pos (t * (u i).n)).ne'
      field_simp
    obtain ⟨B, hB⟩ := eventually_atTop.mp ((hlim.eventually (gt_mem_nhds hL1)).and (eventually_ge_atTop 0))
    refine ⟨B, fun q hq _ hle hmax => not_lt.mp fun hlt => ?_⟩
    obtain ⟨h1, h2⟩ := hB _ hlt.le
    set x := leave (q p) r
    have h3 := recordLik_le hu hq (c := 1 + x) (β := exp (-(x * t))) (by linarith) (exp_pos _).le
      (fun j y hy a => (stepM_sum hq ((hu j).2.2.1 y hy) (fun p' c => hmax p' c) a).1) e fun a ha => by
        obtain rfl := ho₁ a ha
        rw [Finset.sum_eq_single a (fun b _ hb => by
          have : s.w b = 0 := by by_contra hc; exact hb (ho₂ b hc)
          rw [this, mul_zero]) (by simp)]
        have h4 : stepM q s a a = stayM q s.pieces a := by
          unfold stepM
          split <;> rename_i e'
          · exact gapM_self hno hq _ a
          · simp [offM]
          · exact absurd e' (hk _)
        rw [h4]
        exact (mul_le_of_le_one_right (stayM_nonneg q _ a).le (hleg.2.2 a).2).trans ((stayM_le hq hleg.1 a).2 t p hp)
    refine absurd (hle.trans (h3.trans (le_of_eq ?_))) (not_le.mpr h1)
    have hx : 0 < 1 + x := by linarith
    have h5 : ∏ j, ((∑ a, (u j).first a) * (1 + x) ^ (u j).steps.length) ^ (u j).n = A * (1 + x) ^ N := by
      simp only [mul_rpow (Finset.sum_nonneg fun a _ => (hu _).2.1 a) (pow_nonneg hx.le _), Finset.prod_mul_distrib, A, N]
      congr 1
      rw [rpow_sum_of_pos hx]
      exact Finset.prod_congr rfl fun j _ => by rw [← rpow_natCast, ← rpow_mul hx.le]
    rw [h5, ← exp_mul, mul_assoc]
    congr 3; ring
  choose B hB using key
  refine records_best_of_bound hno hu (B := ∑ r, ∑ p, max (B r p) 0) fun q hq hz hle p r => ?_
  -- the largest of all total rates
  obtain ⟨⟨p₀, r₀⟩, -, hmax⟩ := Finset.exists_max_image (Finset.univ : Finset (P × S)) (fun x => leave (q x.1) x.2) ⟨(p, r), Finset.mem_univ _⟩
  have h1 := hB r₀ p₀ q hq hz hle fun p' r' => hmax (p', r') (Finset.mem_univ _)
  refine (hmax (p, r) (Finset.mem_univ _)).trans ((h1.trans (le_max_left _ 0)).trans ?_)
  exact (Finset.single_le_sum (f := fun p => max (B r₀ p) 0) (fun p _ => le_max_right _ _) (Finset.mem_univ p₀)).trans
    (Finset.single_le_sum (f := fun r => ∑ p, max (B r p) 0) (fun r _ => Finset.sum_nonneg fun p _ => le_max_right _ _) (Finset.mem_univ r₀))

end Surpyval.MultistateVisits

#print axioms Surpyval.MultistateVisits.records_sets_best_exists
#print axioms Surpyval.MultistateVisits.records_known_times_best_exists
