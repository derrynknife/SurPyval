import SurpyvalProofs.GeneralProverTame

/-!
# Smooth parts of a formula: the log of a sum of exponentials

For Lemma 5 (a) of `docs/proofs/general_prover.rst`: `tame_rows`. A row that is minus infinity on the box adds nothing, and one that is infinity makes the sum so. The exponentials of the others are numbers (`RowOk`), and the slope and the second derivative of the log are the mean of the rows' slopes, and the mean of their second derivatives with the
covariance of the slopes, for the shares.
-/

open Set Filter Topology

namespace Surpyval.GeneralProver

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

variable {W : Set ι} {X : Set (ι → ℝ)} {f : (ι → ℝ) → EReal} {D D' : ι → Option Span} {H H' : ι → ι → Option Span} {strict turn : Prop} {m : ℕ}

/-- The exponential of a row, as a number. -/
noncomputable def expOf (f : (ι → ℝ) → EReal) (y : ι → ℝ) : ℝ := (EReal.exp (f y)).toReal

/-- A row that is not infinity: its exponential is a number that is continuous and has the slope `e G`, with `G` in the ranges where it is not 0. -/
structure RowOk (W : Set ι) (X : Set (ι → ℝ)) (f : (ι → ℝ) → EReal) (D : ι → Option Span) (G : (ι → ℝ) → ι → ℝ) : Prop where
  near : ∀ x ∈ X, ∀ᶠ y in 𝓝[slice W x] x, f y ≠ ⊤
  cont : ∀ x ∈ X, ContinuousWithinAt (expOf f) (slice W x) x
  mem : ∀ x ∈ X, expOf f x = 0 ∨ ∀ i ∈ W, (ends (D i)).has (G x i)
  der : ∀ x ∈ X, ∀ v, Along W v → HasDerivAt (fun t : ℝ => expOf f (x + t • v)) (expOf f x * ∑ i, G x i * v i) 0

/-- The same for its second derivatives. -/
structure RowOk₂ (W : Set ι) (X : Set (ι → ℝ)) (f : (ι → ℝ) → EReal) (H : ι → ι → Option Span) (G : (ι → ℝ) → ι → ℝ) (K : (ι → ℝ) → ι → ι → ℝ) : Prop where
  mem : ∀ x ∈ X, expOf f x = 0 ∨ ∀ i ∈ W, ∀ j ∈ W, (ends (H i j)).has (K x i j)
  der : ∀ x ∈ X, ∀ v, Along W v → ∀ i ∈ W, HasDerivWithinAt (fun t : ℝ => G (x + t • v) i) (∑ j, K x i j * v j) {t | x + t • v ∈ X} 0
  contG : ∀ i ∈ W, ContinuousOn (fun x => G x i) X

omit [Fintype ι] [DecidableEq ι] in
lemma expOf_real {y : ι → ℝ} (h : f y ≠ ⊤ ∧ f y ≠ ⊥) : expOf f y = Real.exp (f y).toReal := by
  unfold expOf; rw [← is_real h, EReal.exp_coe, ENNReal.toReal_ofReal (Real.exp_pos _).le, EReal.toReal_coe]

/-- Each row is infinity throughout, or it is such a row, above 0 where it is not minus infinity throughout. -/
lemma row_ok (h : Tame turn W X f D H) : (∀ x ∈ X, ∀ᶠ y in 𝓝[slice W x] x, f y = ⊤) ∨ ∃ G, RowOk W X f D G ∧ ((∀ x ∈ X, ∀ᶠ y in 𝓝[slice W x] x, f y = ⊥) ∨ ∀ x ∈ X, ∀ᶠ y in 𝓝[slice W x] x, f y ≠ ⊥) ∧
    ((Room W X ∨ turn ∧ Roomy W X) → (∀ i ∈ W, ∀ j ∈ W, Ends (H i j)) → ∃ K, RowOk₂ W X f H G K ∧ (turn → Steady W X K)) := by
  rcases h with ⟨c, rfl | rfl, ff⟩ | ⟨G, F, F2⟩
  · exact Or.inl ff
  · right
    have e0 : ∀ x ∈ X, ∀ᶠ y in 𝓝[slice W x] x, expOf f y = 0 := fun x hx => (ff x hx).mono fun y hy => by unfold expOf; rw [hy]; simp
    have at0 : ∀ x ∈ X, expOf f x = 0 := fun x hx => (e0 x hx).self_of_nhdsWithin (self_slice x)
    refine ⟨fun _ _ => 0, ⟨fun x hx => (ff x hx).mono fun y hy => by rw [hy]; exact bot_ne_top, fun x hx => ?_, fun x hx => Or.inl (at0 x hx), fun x hx v hv => ?_⟩, Or.inl ff, fun _ _ => ⟨fun _ _ _ => 0, ⟨fun x hx => Or.inl (at0 x hx), fun x _ v _ i _ => ?_, fun _ _ => continuousOn_const⟩, fun _ _ _ _ _ => continuousOn_const⟩⟩
    · exact (continuousWithinAt_const (b := (0:ℝ))).congr_of_eventuallyEq (e0 x hx) (at0 x hx)
    · rw [at0 x hx, zero_mul]
      exact (hasDerivAt_const (0:ℝ) (0:ℝ)).congr_of_eventuallyEq ((to_slice x hv).eventually (e0 x hx))
    · simpa using hasDerivWithinAt_const (0:ℝ) _ (0:ℝ)
  · right
    refine ⟨G, ⟨fun x hx => (F.near x hx).mono fun y hy => hy.1, fun x hx => ?_, fun x hx => Or.inr (F.mem x hx), fun x hx v hv => ?_⟩, Or.inr fun x hx => (F.near x hx).mono fun y hy => hy.2, fun rm h2 => ?_⟩
    · have e : ∀ᶠ y in 𝓝[slice W x] x, expOf f y = Real.exp (f y).toReal := (F.near x hx).mono fun y hy => expOf_real hy
      exact (Real.continuous_exp.continuousAt.comp_continuousWithinAt (F.cont x hx)).congr_of_eventuallyEq e (e.self_of_nhdsWithin (self_slice x))
    · have e : ∀ᶠ y in 𝓝[slice W x] x, expOf f y = Real.exp (f y).toReal := (F.near x hx).mono fun y hy => expOf_real hy
      have d := (F.der x hx v hv).exp
      simp only [at_start] at d
      rw [e.self_of_nhdsWithin (self_slice x)]
      exact d.congr_of_eventuallyEq ((to_slice x hv).eventually e)
    · obtain ⟨K, k, sk⟩ := F2 rm h2
      exact ⟨K, ⟨fun x hx => Or.inr (k.mem x hx), k.der, k.contG⟩, sk⟩

/-- The range of a mean holds the mean, with shares that add up to 1; a row with the share 0 may have any slope. -/
lemma mean_holds {R d : Fin m → Span} {q : Span} (h : MeanSpan R d q) (hd : ∀ r, ∃ s, (d r).has s) {p g : Fin m → ℝ} (hp : ∀ r, (R r).has (p r)) (one : ∑ r, p r = 1) (hg : ∀ r, p r = 0 ∨ (d r).has (g r)) : q.has ((∑ r, p r * g r : ℝ) : EReal) := by
  obtain ⟨k, S, h1, h2, h3⟩ := h
  have part : ∀ r, (S r).has ((p r * (g r - k) : ℝ) : EReal) := fun r => by
    rcases hg r with e | e
    · obtain ⟨s, hs⟩ := hd r
      have := h1 r _ s (hp r) hs
      rw [e, EReal.coe_zero, zero_mul] at this
      rw [e, zero_mul]; exact this
    · have := h1 r _ _ (hp r) e
      rw [← EReal.coe_add, ← EReal.coe_mul] at this
      simpa [sub_eq_add_neg] using this
  have e : ∑ r, p r * g r = k + ∑ r, p r * (g r - k) := by
    simp only [mul_sub, Finset.sum_sub_distrib]; rw [← Finset.sum_mul, one]; ring
  constructor
  · refine h2.trans ((add_le_add le_rfl (Finset.sum_le_sum fun r _ => (part r).1)).trans (le_of_eq ?_))
    rw [← EReal.coe_finsetSum, ← EReal.coe_add, e]
  · rw [← EReal.neg_le_neg_iff]
    refine h3.trans ((add_le_add le_rfl (Finset.sum_le_sum fun r _ => EReal.neg_le_neg_iff.mpr (part r).2)).trans (le_of_eq ?_))
    simp only [← EReal.coe_neg]
    rw [← EReal.coe_finsetSum, ← EReal.coe_add, e]; congr 1
    rw [Finset.sum_neg_distrib]; ring

/-- With two ends for the mean every row has two. -/
lemma mean_ends {R d : Fin m → Span} {q : Span} (h : MeanSpan R d q) (hq : q.Bounded) (lR : ∀ r, ∃ p, (R r).has p ∧ p ≠ 0) (hd : ∀ r, ∃ s, (d r).has s) (r : Fin m) : (d r).Bounded := by
  obtain ⟨k, S, h1, h2, h3⟩ := h
  obtain ⟨p, hp, p0⟩ := lR r
  obtain ⟨s, hs⟩ := hd r
  refine two_ends hs fun s' hs' far => ?_
  have k1 := h1 r p s' hp hs'
  have far' : s' + ((-k : ℝ) : EReal) = ⊤ ∨ s' + ((-k : ℝ) : EReal) = ⊥ := by rcases far with rfl | rfl <;> simp
  have := far_times far' p0
  rw [mul_comm] at this
  rcases this with e | e <;> rw [e] at k1
  · have : -(S r).hi = ⊥ := by rw [top_le_iff.mp k1.2]; rfl
    rw [sum_bot (f := fun r => -(S r).hi) r this, EReal.add_bot] at h3
    have := le_bot_iff.mp h3
    rw [EReal.neg_eq_bot_iff] at this; exact hq.2.ne this
  · rw [sum_bot (f := fun r => (S r).lo) r (le_bot_iff.mp k1.1), EReal.add_bot] at h2
    exact hq.1.ne' (le_bot_iff.mp h2)

/-- The covariance about any two numbers. -/
lemma covariance {p s t : Fin m → ℝ} (one : ∑ r, p r = 1) (k l : ℝ) : ∑ r, p r * ((s r - k) * (t r - l)) - (∑ r, p r * (s r - k)) * ∑ r, p r * (t r - l) = ∑ r, p r * (s r * t r) - (∑ r, p r * s r) * ∑ r, p r * t r := by
  have e1 : ∑ r, p r * ((s r - k) * (t r - l)) = ∑ r, p r * (s r * t r) - l * ∑ r, p r * s r - k * ∑ r, p r * t r + k * l := by
    have : ∀ r, p r * ((s r - k) * (t r - l)) = p r * (s r * t r) - l * (p r * s r) - k * (p r * t r) + k * l * p r := fun r => by ring
    simp only [this, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, one, mul_one]
  have e2 : ∀ (u : Fin m → ℝ) (c : ℝ), ∑ r, p r * (u r - c) = ∑ r, p r * u r - c := fun u c => by
    simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, one, one_mul]
  rw [e1, e2, e2]; ring

/-- The share of a row at a point. -/
noncomputable def part (z : Fin m → (ι → ℝ) → EReal) (x : ι → ℝ) (r : Fin m) : ℝ := expOf (z r) x / ∑ q, expOf (z q) x

/-- **The log of a sum of exponentials.** -/
lemma tame_rows {z : Fin m → (ι → ℝ) → EReal} {V : Fin m → Span} {D : Fin m → ι → Option Span} {H : Fin m → ι → ι → Option Span} {R : Fin m → Span} (wz : ∀ r, Works X strict turn (z r) (V r) (D r) (H r)) (one : ∀ x ∈ X, ∀ y ∈ X, y ∈ slice W x)
    (tz : ∀ r, (∀ i ∈ W, Ends (D r i)) → Tame turn W X (z r) (D r) (H r)) (hR : SharesIn V R) (lR : ∀ r, ∃ p, (R r).has p ∧ p ≠ 0) (hD : ∀ i, (D' i = none ↔ ∀ r, D r i = none) ∧ MeanSpan R (fun r => ends (D r i)) (ends (D' i)) ∧ Alive (D' i))
    (hH : ∀ i j, (H' i j = none ↔ (∀ r, H r i j = none) ∧ ((∀ r, D r i = none) ∨ ∀ r, D r j = none)) ∧ BendSpan (i = j) R (fun r => H r i j) (fun r => D r i) (fun r => D r j) (H' i j) ∧ Alive (H' i j)) (hE : ∀ i ∈ W, Ends (D' i)) : Tame turn W X (fun x => lseX fun r => z r x) D' H' := by
  rcases X.eq_empty_or_nonempty with rfl | ⟨x₀, h₀⟩
  · exact Or.inr ⟨fun _ _ => 0, ⟨by simp, by simp, by simp, by simp⟩, fun _ _ => ⟨fun _ _ _ => 0, ⟨by simp, by simp, by simp⟩, fun _ => by simp [Steady]⟩⟩
  have alive : ∀ i r, ∃ s, (ends (D r i)).has s := fun i r => ends_some (works_alive (wz r) i)
  have bd : ∀ i ∈ W, ∀ r, Ends (D r i) := fun i hi r => mean_ends (hD i).2.1 (hE i hi) lR (alive i) r
  have rowsOk := fun r => row_ok (tz r fun i hi => bd i hi r)
  -- a row that is infinity
  by_cases top : ∃ r, ∀ x ∈ X, ∀ᶠ y in 𝓝[slice W x] x, z r y = ⊤
  · obtain ⟨r, hr⟩ := top
    exact Or.inl ⟨⊤, Or.inl rfl, fun x hx => (hr x hx).mono fun y hy => lse_top.mpr ⟨r, hy⟩⟩
  push Not at top
  have ok := fun r => (rowsOk r).resolve_left fun h => by obtain ⟨x, hx, k⟩ := top r; exact k ((h x hx).mono fun y hy c => c hy)
  choose G okG alt okK using ok
  -- all rows minus infinity
  by_cases bot : ∀ r, ∀ x ∈ X, ∀ᶠ y in 𝓝[slice W x] x, z r y = ⊥
  · exact Or.inl ⟨⊥, Or.inr rfl, fun x hx => (eventually_all.mpr fun r => bot r x hx).mono fun y hy => lse_bot.mpr hy⟩
  push Not at bot
  obtain ⟨r₀, x₁, hx₁, k₁⟩ := bot
  have up := (alt r₀).resolve_left fun h => k₁ ((h x₁ hx₁).mono fun y hy c => c hy)
  -- next to every point the sum is a number above 0
  have nr : ∀ x ∈ X, ∀ᶠ y in 𝓝[slice W x] x, 0 < ∑ r, expOf (z r) y ∧ lseX (fun r => z r y) = (Real.log (∑ r, expOf (z r) y) : ℝ) := fun x hx => by
    filter_upwards [eventually_all.mpr fun r => (okG r).near x hx, up x hx] with y h1 h2 using lse_real h1 ⟨r₀, h2⟩
  have pos : ∀ x ∈ X, 0 < ∑ r, expOf (z r) x := fun x hx => ((nr x hx).self_of_nhdsWithin (self_slice x)).1
  have pr : ∀ x ∈ X, (∀ r, (R r).has (part z x r)) ∧ ∑ r, part z x r = 1 ∧ ∀ r, 0 ≤ part z x r := fun x hx => by
    have n1 : ∀ r, z r x ≠ ⊤ := fun r => ((okG r).near x hx).self_of_nhdsWithin (self_slice x)
    have n2 : ∃ r, z r x ≠ ⊥ := ⟨r₀, (up x hx).self_of_nhdsWithin (self_slice x)⟩
    exact ⟨hR.1 (fun r => z r x) (fun r => ranges_hold_value (wz r) x hx) n1 n2, shares_add n1 n2, share_nonneg _⟩
  have zeroOr : ∀ x ∈ X, ∀ r, part z x r = 0 ∨ ∀ i ∈ W, (ends (D r i)).has (G r x i) := fun x hx r => ((okG r).mem x hx).imp (fun e => by unfold part; rw [e, zero_div]) id
  have contS : ∀ x ∈ X, ContinuousWithinAt (fun y => ∑ r, expOf (z r) y) (slice W x) x := fun x hx => tendsto_finsetSum _ fun r _ => (okG r).cont x hx
  refine Or.inr ⟨fun x i => ∑ r, part z x r * G r x i, ⟨fun x hx => (nr x hx).mono fun y hy => by simp only [hy.2]; exact ⟨EReal.coe_ne_top _, EReal.coe_ne_bot _⟩, fun x hx => ?_, fun x hx i hi => ?_, fun x hx v hv => ?_⟩, fun rm h2 => ?_⟩
  · refine ((contS x hx).log (pos x hx).ne').congr_of_eventuallyEq ((nr x hx).mono fun y hy => by simp only [hy.2, EReal.toReal_coe]) ?_
    simp only [((nr x hx).self_of_nhdsWithin (self_slice x)).2, EReal.toReal_coe]
  · exact mean_holds (hD i).2.1 (alive i) (pr x hx).1 (pr x hx).2.1 fun r => (zeroOr x hx r).imp id fun h => h i hi
  · have d := HasDerivAt.fun_sum (u := Finset.univ) fun r _ => (okG r).der x hx v hv
    have l := d.log (by simp only [at_start]; exact (pos x hx).ne')
    simp only [at_start] at l
    refine (l.congr_deriv ?_).congr_of_eventuallyEq (((to_slice x hv).eventually (nr x hx)).mono fun t ht => by simp only [ht.2, EReal.toReal_coe])
    unfold part
    rw [Finset.sum_div]
    simp only [Finset.sum_mul, Finset.mul_sum, Finset.sum_div]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun r _ => by ring
  have kk := fun r => okK r rm fun i hi j hj => (hH i j).2.1.1 (h2 i hi j hj) r
  choose K k sk using kk
  have contE : ∀ r, ContinuousOn (expOf (z r)) X := fun r x hx => ((okG r).cont x hx).mono fun y hy => one x hx y hy
  have contP : ∀ r, ContinuousOn (fun x => part z x r) X := fun r => (contE r).div (continuousOn_finsetSum _ fun q _ => contE q) fun x hx => (pos x hx).ne'
  refine ⟨fun x i j => ∑ r, part z x r * K r x i j + ∑ r, part z x r * (G r x i * G r x j) - (∑ r, part z x r * G r x i) * ∑ r, part z x r * G r x j, ⟨fun x hx i hi j hj => ?_, fun x hx v hv i hi => ?_, fun i hi => ?_⟩, fun t i hi j hj => ?_⟩
  · -- a row with the share 0 may have any numbers of its ranges
    have some' : ∀ {o : Option Span}, Ends o → Alive o → ∃ c : ℝ, (ends o).has c := fun {o} b l => by
      obtain ⟨a, ha⟩ := ends_some l
      exact ⟨a.toReal, by rw [is_real ⟨(ha.2.trans_lt b.2).ne, (b.1.trans_le ha.1).ne'⟩]; exact ha⟩
    obtain ⟨-, c, l, hb⟩ := (hH i j).2.1
    have pick : ∀ (o : Fin m → Option Span) (u : Fin m → ℝ), (∀ r, Ends (o r)) → (∀ r, Alive (o r)) → (∀ r, part z x r = 0 ∨ (ends (o r)).has (u r)) → ∃ u' : Fin m → ℝ, (∀ r, (ends (o r)).has (u' r)) ∧ ∀ r, part z x r * u' r = part z x r * u r := fun o u h1 h2 h3 => by
      have : ∀ r, ∃ c : ℝ, (ends (o r)).has c ∧ part z x r * c = part z x r * u r := fun r => by
        rcases h3 r with e | e
        · obtain ⟨c, hc⟩ := some' (h1 r) (h2 r); exact ⟨c, hc, by rw [e, zero_mul, zero_mul]⟩
        · exact ⟨u r, e, rfl⟩
      choose u' a b using this; exact ⟨u', a, b⟩
    obtain ⟨b, b1, b2⟩ := pick (fun r => H r i j) (fun r => K r x i j) (fun r => (hH i j).2.1.1 (h2 i hi j hj) r) (fun r => none_or_alive (wz r) i j) fun r => ((k r).mem x hx).imp (fun e => by unfold part; rw [e, zero_div]) fun h => h i hi j hj
    have pickD : ∀ i, ∃ u' : Fin m → ℝ, i ∈ W → (∀ r, (ends (D r i)).has (u' r)) ∧ ∀ r, part z x r * u' r = part z x r * G r x i := fun i => by
      by_cases hi : i ∈ W
      · obtain ⟨u, u1, u2⟩ := pick (fun r => D r i) (fun r => G r x i) (fun r => bd i hi r) (fun r => works_alive (wz r) i) fun r => (zeroOr x hx r).imp id fun h => h i hi
        exact ⟨u, fun _ => ⟨u1, u2⟩⟩
      · exact ⟨0, fun h => absurd h hi⟩
    choose U hU using pickD
    obtain ⟨u1, u2⟩ := hU i hi
    obtain ⟨w1, w2⟩ := hU j hj
    set u := U i
    set w := U j
    have q := hb (part z x) b u w (pr x hx).1 (pr x hx).2.2 (pr x hx).2.1 b1 u1 w1 (fun e => congrArg U e)
    rw [add_sub_assoc, covariance (pr x hx).2.1] at q
    rw [add_sub_assoc]
    convert q using 3
    · exact Finset.sum_congr rfl fun r _ => (b2 r).symm
    · congr 1
      · refine Finset.sum_congr rfl fun r _ => ?_
        have : part z x r * (u r * w r) = (part z x r * u r) * w r := by ring
        rw [this, u2]
        have : part z x r * G r x i * w r = G r x i * (part z x r * w r) := by ring
        rw [this, w2]; ring
      · congr 1
        · exact Finset.sum_congr rfl fun r _ => (u2 r).symm
        · exact Finset.sum_congr rfl fun r _ => (w2 r).symm
  · have dS := HasDerivAt.fun_sum (u := Finset.univ) fun r _ => (okG r).der x hx v hv
    have each := fun r => ((((okG r).der x hx v hv).fun_div dS (by simp only [at_start]; exact (pos x hx).ne')).hasDerivWithinAt (s := {t | x + t • v ∈ X})).fun_mul ((k r).der x hx v hv i hi)
    have d := HasDerivWithinAt.fun_sum (u := Finset.univ) fun r _ => each r
    simp only [at_start] at d
    refine d.congr_deriv ?_
    have S0 := (pos x hx).ne'
    set S := ∑ q, expOf (z q) x with hS
    have p : ∀ r, part z x r = expOf (z r) x / S := fun r => rfl
    set γ := ∑ q, part z x q * ∑ j, G q x j * v j with hγ
    have eS : ∑ q, expOf (z q) x * ∑ j, G q x j * v j = S * γ := by
      rw [hγ, Finset.mul_sum]; exact Finset.sum_congr rfl fun q _ => by rw [p]; field_simp
    rw [eS]
    have term : ∀ r, (expOf (z r) x * (∑ j, G r x j * v j) * S - expOf (z r) x * (S * γ)) / S ^ 2 * G r x i + expOf (z r) x / S * ∑ j, K r x i j * v j =
        part z x r * (G r x i * ∑ j, G r x j * v j) - γ * (part z x r * G r x i) + part z x r * ∑ j, K r x i j * v j := fun r => by rw [p]; field_simp
    simp only [term, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
    have r1 : ∑ r, part z x r * (G r x i * ∑ j, G r x j * v j) = ∑ j, (∑ r, part z x r * (G r x i * G r x j)) * v j := by
      simp only [Finset.mul_sum, Finset.sum_mul]; rw [Finset.sum_comm]; exact Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun r _ => by ring
    have r2 : γ = ∑ j, (∑ r, part z x r * G r x j) * v j := by
      rw [hγ]; simp only [Finset.mul_sum, Finset.sum_mul]; rw [Finset.sum_comm]; exact Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun r _ => by ring
    have r3 : ∑ r, part z x r * ∑ j, K r x i j * v j = ∑ j, (∑ r, part z x r * K r x i j) * v j := by
      simp only [Finset.mul_sum, Finset.sum_mul]; rw [Finset.sum_comm]; exact Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun r _ => by ring
    rw [r1, r3, r2, Finset.sum_mul, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun j _ => by ring
  · exact continuousOn_finsetSum _ fun r _ => (contP r).mul ((k r).contG i hi)
  · have a := continuousOn_finsetSum Finset.univ fun r _ => (contP r).mul (sk r t i hi j hj)
    have b := continuousOn_finsetSum Finset.univ fun r _ => (contP r).mul (((k r).contG i hi).mul ((k r).contG j hj))
    have c := continuousOn_finsetSum Finset.univ fun r _ => (contP r).mul ((k r).contG i hi)
    have e := continuousOn_finsetSum Finset.univ fun r _ => (contP r).mul ((k r).contG j hj)
    exact (a.add b).sub (c.mul e)

end Surpyval.GeneralProver
