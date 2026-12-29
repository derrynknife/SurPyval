import SurpyvalProofs.GeneralProverTame

/-!
# Smooth parts of a formula: a function of two parts

For Lemma 5 (a) of `docs/proofs/general_prover.rst`: `tame_two`. Where only one of the parts hangs on the parameters at hand it is a function of that part. Where both do, the ranges have two ends, so both are numbers there, and the chain rule is that of two variables.
-/

open Set Filter Topology

namespace Surpyval.GeneralProver

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

variable {W : Set ι} {X : Set (ι → ℝ)} {f g : (ι → ℝ) → EReal} {V U : Span} {D E D' : ι → Option Span} {H K H' : ι → ι → Option Span} {strict turn : Prop}

lemma pair_apply (a b u v : ℝ) : (a • ContinuousLinearMap.fst ℝ ℝ ℝ + b • ContinuousLinearMap.snd ℝ ℝ ℝ) (u, v) = a * u + b * v := rfl

lemma plus_none (a : EReal) : plus a 0 = a := by unfold plus; simp
lemma none_plus (a : EReal) : plus 0 a = a := by rw [plus_comm, plus_none]

/-- What is shown of a part is so for one that is the same next to every point of the box. -/
lemma tame_same {f' : (ι → ℝ) → EReal} (e : ∀ x ∈ X, ∀ᶠ y in 𝓝[slice W x] x, f' y = f y) (h : Tame turn W X f D H) : Tame turn W X f' D H := by
  rcases h with ⟨c, hc, ff⟩ | ⟨G, F, F2⟩
  · exact Or.inl ⟨c, hc, fun x hx => ((e x hx).and (ff x hx)).mono fun y hy => hy.1.trans hy.2⟩
  · refine Or.inr ⟨G, ⟨fun x hx => ((e x hx).and (F.near x hx)).mono fun y hy => by rw [hy.1]; exact hy.2, fun x hx => ?_, F.mem, fun x hx v hv => ?_⟩, F2⟩
    · exact (F.cont x hx).congr_of_eventuallyEq ((e x hx).mono fun y hy => by simp only [hy]) (by simp only [(e x hx).self_of_nhdsWithin (self_slice x)])
    · exact (F.der x hx v hv).congr_of_eventuallyEq (((to_slice x hv).eventually (e x hx)).mono fun t ht => by simp only [ht])

omit [DecidableEq ι] in
/-- Two numbers of one point, and a function of both. -/
lemma fine_two {G G' : (ι → ℝ) → ι → ℝ} {ψ : EReal → EReal → EReal} {P Q : Span} {h d₁ d₂ : ℝ × ℝ → ℝ} (vf : ∀ x ∈ X, V.has (f x)) (vg : ∀ x ∈ X, U.has (g x)) (F : Fine W X f D G) (F' : Fine W X g E G')
    (hs : ∀ z : ℝ × ℝ, V.has z.1 → U.has z.2 → (∀ᶠ y : ℝ × ℝ in 𝓝 z, ψ y.1 y.2 = h y) ∧ HasFDerivAt h (d₁ z • ContinuousLinearMap.fst ℝ ℝ ℝ + d₂ z • ContinuousLinearMap.snd ℝ ℝ ℝ) z ∧ P.has (d₁ z) ∧ Q.has (d₂ z)) (hD : ∀ i, TwoOf P Q (D i) (E i) (D' i)) :
    Fine W X (fun x => ψ (f x) (g x)) D' fun x i => d₁ ((f x).toReal, (g x).toReal) * G x i + d₂ ((f x).toReal, (g x).toReal) * G' x i := by
  have h1 := fun x hx => (F.near x hx).self_of_nhdsWithin (self_slice x)
  have h2 := fun x hx => (F'.near x hx).self_of_nhdsWithin (self_slice x)
  have in1 := fun x hx => (show V.has ((f x).toReal : EReal) by rw [is_real (h1 x hx)]; exact vf x hx)
  have in2 := fun x hx => (show U.has ((g x).toReal : EReal) by rw [is_real (h2 x hx)]; exact vg x hx)
  have at_z := fun x hx => hs ((f x).toReal, (g x).toReal) (in1 x hx) (in2 x hx)
  have both : ∀ x ∈ X, ContinuousWithinAt (fun y => ((f y).toReal, (g y).toReal)) (slice W x) x := fun x hx => (F.cont x hx).prodMk (F'.cont x hx)
  have nr : ∀ x ∈ X, ∀ᶠ y in 𝓝[slice W x] x, ψ (f y) (g y) = (h ((f y).toReal, (g y).toReal) : EReal) := fun x hx => by
    filter_upwards [F.near x hx, F'.near x hx, (both x hx).eventually (at_z x hx).1] with y k1 k2 k3
    simp only [is_real k1, is_real k2] at k3; exact k3
  refine ⟨fun x hx => (nr x hx).mono fun y hy => by simp only [hy]; exact ⟨EReal.coe_ne_top _, EReal.coe_ne_bot _⟩, fun x hx => ?_, fun x hx i hi => ?_, fun x hx v hv => ?_⟩
  · have c : ContinuousWithinAt (fun y => h ((f y).toReal, (g y).toReal)) (slice W x) x := ContinuousAt.comp_continuousWithinAt (f := fun y => ((f y).toReal, (g y).toReal)) (g := h) (at_z x hx).2.1.continuousAt (both x hx)
    exact c.congr_of_eventuallyEq ((nr x hx).mono fun y hy => by simp only [hy, EReal.toReal_coe]) (by simp only [(nr x hx).self_of_nhdsWithin (self_slice x), EReal.toReal_coe])
  · obtain ⟨S, T, s1, s2, s3⟩ := (hD i).2.1
    have := sum_holds s3 (s1 _ _ (at_z x hx).2.2.1 (F.mem x hx i hi)) (s2 _ _ (at_z x hx).2.2.2 (F'.mem x hx i hi))
    rw [← EReal.coe_mul, ← EReal.coe_mul, plus_real] at this; exact this
  · have e : (fun t : ℝ => (ψ (f (x + t • v)) (g (x + t • v))).toReal) =ᶠ[𝓝 0] fun t => h ((f (x + t • v)).toReal, (g (x + t • v)).toReal) := ((to_slice x hv).eventually (nr x hx)).mono fun t ht => by simp only [ht, EReal.toReal_coe]
    obtain ⟨Φ, hΦ⟩ : ∃ Φ : ℝ → ℝ × ℝ, Φ = fun t : ℝ => ((f (x + t • v)).toReal, (g (x + t • v)).toReal) := ⟨_, rfl⟩
    have Φ0 : Φ 0 = ((f x).toReal, (g x).toReal) := by rw [hΦ]; simp only [at_start]
    have dΦ : HasDerivAt Φ (∑ i, G x i * v i, ∑ i, G' x i * v i) 0 := by rw [hΦ]; exact (F.der x hx v hv).prodMk (F'.der x hx v hv)
    have k : HasFDerivAt h (d₁ ((f x).toReal, (g x).toReal) • ContinuousLinearMap.fst ℝ ℝ ℝ + d₂ ((f x).toReal, (g x).toReal) • ContinuousLinearMap.snd ℝ ℝ ℝ) (Φ 0) := by rw [Φ0]; exact (at_z x hx).2.1
    have c := k.comp_hasDerivAt (0:ℝ) dΦ
    have e' : (fun t : ℝ => h ((f (x + t • v)).toReal, (g (x + t • v)).toReal)) = h ∘ Φ := by rw [hΦ]; rfl
    rw [e'] at e
    refine (c.congr_deriv ?_).congr_of_eventuallyEq e
    simp only [pair_apply, Finset.mul_sum, add_mul, Finset.sum_add_distrib]
    congr 1 <;> exact Finset.sum_congr rfl fun i _ => by ring

omit [DecidableEq ι] in
lemma fine₂_two (one : ∀ x ∈ X, ∀ y ∈ X, y ∈ slice W x) {G G' : (ι → ℝ) → ι → ℝ} {M M' : (ι → ℝ) → ι → ι → ℝ} {P Q A B C : Span} {d₁ d₂ a b c : ℝ × ℝ → ℝ} (vf : ∀ x ∈ X, V.has (f x)) (vg : ∀ x ∈ X, U.has (g x)) (F : Fine W X f D G) (F' : Fine W X g E G')
    (m : Fine₂ W X H G M) (m' : Fine₂ W X K G' M') (hP : ∀ z : ℝ × ℝ, V.has z.1 → U.has z.2 → P.has (d₁ z) ∧ Q.has (d₂ z))
    (he : ∀ z : ℝ × ℝ, V.has z.1 → U.has z.2 → HasFDerivWithinAt d₁ (a z • ContinuousLinearMap.fst ℝ ℝ ℝ + b z • ContinuousLinearMap.snd ℝ ℝ ℝ) {z | V.has z.1 ∧ U.has z.2} z ∧
      HasFDerivWithinAt d₂ (b z • ContinuousLinearMap.fst ℝ ℝ ℝ + c z • ContinuousLinearMap.snd ℝ ℝ ℝ) {z | V.has z.1 ∧ U.has z.2} z ∧ A.has (a z) ∧ B.has (b z) ∧ C.has (c z))
    (hH : ∀ i j, Two2Span (i = j) P Q A B C (H i j) (K i j) (D i) (D j) (E i) (E j) (H' i j)) :
    Fine₂ W X H' (fun x i => d₁ ((f x).toReal, (g x).toReal) * G x i + d₂ ((f x).toReal, (g x).toReal) * G' x i) fun x i j =>
      (d₁ ((f x).toReal, (g x).toReal) * M x i j + a ((f x).toReal, (g x).toReal) * (G x i * G x j)) + ((d₂ ((f x).toReal, (g x).toReal) * M' x i j + c ((f x).toReal, (g x).toReal) * (G' x i * G' x j)) +
        (b ((f x).toReal, (g x).toReal) * (G x i * G' x j) + b ((f x).toReal, (g x).toReal) * (G x j * G' x i))) := by
  have h1 := fun x hx => (F.near x hx).self_of_nhdsWithin (self_slice x)
  have h2 := fun x hx => (F'.near x hx).self_of_nhdsWithin (self_slice x)
  have in1 := fun x hx => (show V.has ((f x).toReal : EReal) by rw [is_real (h1 x hx)]; exact vf x hx)
  have in2 := fun x hx => (show U.has ((g x).toReal : EReal) by rw [is_real (h2 x hx)]; exact vg x hx)
  have cz : ContinuousOn (fun y => ((f y).toReal, (g y).toReal)) X := (F.on one).prodMk (F'.on one)
  have into : MapsTo (fun y => ((f y).toReal, (g y).toReal)) X {z : ℝ × ℝ | V.has z.1 ∧ U.has z.2} := fun x hx => ⟨in1 x hx, in2 x hx⟩
  have c1 : ContinuousOn d₁ {z | V.has z.1 ∧ U.has z.2} := fun z hz => (he z hz.1 hz.2).1.continuousWithinAt
  have c2 : ContinuousOn d₂ {z | V.has z.1 ∧ U.has z.2} := fun z hz => (he z hz.1 hz.2).2.1.continuousWithinAt
  refine ⟨fun x hx i hi j hj => ?_, fun x hx v hv i hi => ?_, fun i hi => ((c1.comp cz into).mul (m.contG i hi)).add ((c2.comp cz into).mul (m'.contG i hi))⟩
  · obtain ⟨-, -, e1, e2, e3⟩ := he ((f x).toReal, (g x).toReal) (in1 x hx) (in2 x hx)
    obtain ⟨p1, p2⟩ := hP ((f x).toReal, (g x).toReal) (in1 x hx) (in2 x hx)
    have := hH i j _ _ _ _ _ _ _ _ _ _ _ p1 (m.mem x hx i hi j hj) e1 (F.mem x hx i hi) (F.mem x hx j hj) p2 (m'.mem x hx i hi j hj) e3 (F'.mem x hx i hi) (F'.mem x hx j hj) e2 (fun e => by rw [e]; exact ⟨rfl, rfl⟩)
    simp only [← EReal.coe_mul, plus_real, ← EReal.coe_add] at this
    exact this
  · obtain ⟨Φ, hΦ⟩ : ∃ Φ : ℝ → ℝ × ℝ, Φ = fun t : ℝ => ((f (x + t • v)).toReal, (g (x + t • v)).toReal) := ⟨_, rfl⟩
    have Φ0 : Φ 0 = ((f x).toReal, (g x).toReal) := by rw [hΦ]; simp only [at_start]
    have dΦ : HasDerivWithinAt Φ (∑ i, G x i * v i, ∑ i, G' x i * v i) {t | x + t • v ∈ X} 0 := by rw [hΦ]; exact ((F.der x hx v hv).prodMk (F'.der x hx v hv)).hasDerivWithinAt
    have go : MapsTo Φ {t | x + t • v ∈ X} {z : ℝ × ℝ | V.has z.1 ∧ U.has z.2} := fun t ht => by rw [hΦ]; exact into ht
    obtain ⟨e1, e2, -⟩ := he ((f x).toReal, (g x).toReal) (in1 x hx) (in2 x hx)
    rw [← Φ0] at e1 e2
    have k1 : HasDerivWithinAt (fun t => d₁ (Φ t)) _ {t | x + t • v ∈ X} 0 := e1.comp_hasDerivWithinAt (0:ℝ) dΦ go
    have k2 : HasDerivWithinAt (fun t => d₂ (Φ t)) _ {t | x + t • v ∈ X} 0 := e2.comp_hasDerivWithinAt (0:ℝ) dΦ go
    have p := (k1.mul (m.der x hx v hv i hi)).add (k2.mul (m'.der x hx v hv i hi))
    rw [Φ0, at_start] at p
    have r : (fun t : ℝ => d₁ ((f (x + t • v)).toReal, (g (x + t • v)).toReal) * G (x + t • v) i + d₂ ((f (x + t • v)).toReal, (g (x + t • v)).toReal) * G' (x + t • v) i) = fun t => d₁ (Φ t) * G (x + t • v) i + d₂ (Φ t) * G' (x + t • v) i := by rw [hΦ]
    rw [r]
    refine p.congr_deriv ?_
    simp only [pair_apply, add_mul, Finset.sum_add_distrib, Finset.mul_sum, Finset.sum_mul]
    have w : ∀ a₁ a₂ a₃ a₄ a₅ a₆ b₁ b₂ b₃ b₄ b₅ b₆ : ℝ, a₁ = b₂ → a₂ = b₅ → a₃ = b₁ → a₄ = b₆ → a₅ = b₄ → a₆ = b₃ → a₁ + a₂ + a₃ + (a₄ + a₅ + a₆) = b₁ + b₂ + (b₃ + b₄ + (b₅ + b₆)) := fun a₁ a₂ a₃ a₄ a₅ a₆ b₁ b₂ b₃ b₄ b₅ b₆ h1 h2 h3 h4 h5 h6 => by rw [h1, h2, h3, h4, h5, h6]; ring
    exact w _ _ _ _ _ _ _ _ _ _ _ _ (Finset.sum_congr rfl fun j _ => by ring) (Finset.sum_congr rfl fun j _ => by ring) (Finset.sum_congr rfl fun j _ => by ring) (Finset.sum_congr rfl fun j _ => by ring) (Finset.sum_congr rfl fun j _ => by ring) (Finset.sum_congr rfl fun j _ => by ring)

/-- **A function of two parts.** -/
lemma tame_two {ψ : EReal → EReal → EReal} {P Q A B C : Span} (wf : Works X strict turn f V D H) (wg : Works X strict turn g U E K) (one : ∀ x ∈ X, ∀ y ∈ X, y ∈ slice W x) (hf : (∀ i ∈ W, Ends (D i)) → Tame turn W X f D H) (hg : (∀ i ∈ W, Ends (E i)) → Tame turn W X g E K)
    (hψ : Known₂ turn ψ V U P Q A B C) (hD : ∀ i, TwoOf P Q (D i) (E i) (D' i))
    (hH : ∀ i j, (H' i j = none ↔ H i j = none ∧ K i j = none ∧ (D i = none ∨ D j = none) ∧ (E i = none ∨ E j = none) ∧ (D i = none ∨ E j = none) ∧ (D j = none ∨ E i = none)) ∧ Two2Span (i = j) P Q A B C (H i j) (K i j) (D i) (D j) (E i) (E j) (H' i j) ∧ Alive (H' i j))
    (hE : ∀ i ∈ W, Ends (D' i)) : Tame turn W X (fun x => ψ (f x) (g x)) D' H' := by
  rcases X.eq_empty_or_nonempty with rfl | ⟨x₀, h₀⟩
  · exact Or.inr ⟨fun _ _ => 0, ⟨by simp, by simp, by simp, by simp⟩, fun _ _ => ⟨fun _ _ _ => 0, ⟨by simp, by simp, by simp⟩, fun _ => by simp [Steady]⟩⟩
  have vf := ranges_hold_value wf
  have vg := ranges_hold_value wg
  obtain ⟨b₀, hb₀, bn⟩ := hψ.aliveB
  have K1 := hψ.first _ (vg x₀ h₀)
  have K2 := hψ.second _ (vf x₀ h₀)
  obtain ⟨p₀, hp₀, pn⟩ := K1.alive
  obtain ⟨q₀, hq₀, qn⟩ := K2.alive
  obtain ⟨a₀, ha₀, an⟩ := K1.alive₂
  obtain ⟨c₀, hc₀, cn⟩ := K2.alive₂
  have hz : (ends none).has 0 := ⟨le_rfl, le_rfl⟩
  -- only the first part hangs on the parameters
  by_cases nE : ∀ i ∈ W, E i = none
  · have gc : ∀ x ∈ X, g x = g x₀ := fun x hx => free_slice (fun i hi => works_free wg (nE i hi)) (one x₀ h₀ x hx)
    refine tame_same (f := fun x => ψ (f x) (g x₀)) (fun x hx => eventually_mem_nhdsWithin.mono fun y hy => by simp only [free_slice (fun i hi => works_free wg (nE i hi)) hy, gc x hx]) ?_
    refine tame_through (φ := fun t => ψ t (g x₀)) wf one hf K1 (fun i hi => ⟨?_, fun p s hp hs => ?_, (hD i).2.2⟩) (fun i hi j hj => ⟨?_, fun p h a s t hp hh ha hs ht hst => ?_, (hH i j).2.2⟩) hE
    · rw [(hD i).1]; simp [nE i hi]
    · obtain ⟨S, T, h1, h2, h3⟩ := (hD i).2.1
      have := sum_holds h3 (h1 p s hp hs) (h2 q₀ 0 hq₀ (by rw [nE i hi]; exact hz))
      rwa [mul_zero, plus_none] at this
    · rw [(hH i j).1]; simp [nE i hi, nE j hj, (none_bends wg (nE i hi) j).1]
    · have := (hH i j).2.1 p h a s t q₀ 0 c₀ 0 0 b₀ hp hh ha hs ht hq₀ (by rw [(none_bends wg (nE i hi) j).1]; exact hz) hc₀ (by rw [nE i hi]; exact hz) (by rw [nE j hj]; exact hz) hb₀ (fun e => ⟨hst e, rfl⟩)
      simpa only [mul_zero, add_zero, plus_none] using this
  -- only the second
  by_cases nD : ∀ i ∈ W, D i = none
  · have fc : ∀ x ∈ X, f x = f x₀ := fun x hx => free_slice (fun i hi => works_free wf (nD i hi)) (one x₀ h₀ x hx)
    refine tame_same (f := fun x => ψ (f x₀) (g x)) (fun x hx => eventually_mem_nhdsWithin.mono fun y hy => by simp only [free_slice (fun i hi => works_free wf (nD i hi)) hy, fc x hx]) ?_
    refine tame_through (φ := fun t => ψ (f x₀) t) wg one hg K2 (fun i hi => ⟨?_, fun p s hp hs => ?_, (hD i).2.2⟩) (fun i hi j hj => ⟨?_, fun p h a s t hp hh ha hs ht hst => ?_, (hH i j).2.2⟩) hE
    · rw [(hD i).1]; simp [nD i hi]
    · obtain ⟨S, T, h1, h2, h3⟩ := (hD i).2.1
      have := sum_holds h3 (h1 p₀ 0 hp₀ (by rw [nD i hi]; exact hz)) (h2 p s hp hs)
      rwa [mul_zero, none_plus] at this
    · rw [(hH i j).1]; simp [nD i hi, nD j hj, (none_bends wf (nD i hi) j).1]
    · have := (hH i j).2.1 p₀ 0 a₀ 0 0 p h a s t b₀ hp₀ (by rw [(none_bends wf (nD i hi) j).1]; exact hz) ha₀ (by rw [nD i hi]; exact hz) (by rw [nD j hj]; exact hz) hp hh ha hs ht hb₀ (fun e => ⟨rfl, hst e⟩)
      simpa only [mul_zero, zero_mul, add_zero, zero_add, plus_none, none_plus] using this
  -- both
  push Not at nE nD
  obtain ⟨j₀, hj₀, nE⟩ := nE
  obtain ⟨i₀, hi₀, nD⟩ := nD
  obtain ⟨Si, hSi⟩ := Option.ne_none_iff_exists'.mp nD
  obtain ⟨Sj, hSj⟩ := Option.ne_none_iff_exists'.mp nE
  obtain ⟨s₀, hs₀, sn⟩ := works_alive wf i₀ Si hSi
  obtain ⟨t₀, ht₀, tn⟩ := works_alive wg j₀ Sj hSj
  replace hs₀ : (ends (D i₀)).has s₀ := by rw [hSi]; exact hs₀
  replace ht₀ : (ends (E j₀)).has t₀ := by rw [hSj]; exact ht₀
  have parts : ∀ i ∈ W, ∃ S T : Span, S.Bounded ∧ T.Bounded ∧ (∀ p s, P.has p → (ends (D i)).has s → S.has (p * s)) ∧ ∀ p s, Q.has p → (ends (E i)).has s → T.has (p * s) := fun i hi => by
    obtain ⟨S, T, h1, h2, h3⟩ := (hD i).2.1
    have := sum_ends (s := some S) (t := some T) h3 (hE i hi)
    exact ⟨S, T, this.1, this.2, h1, h2⟩
  have Pb : P.Bounded := by
    obtain ⟨S, T, b1, -, h1, -⟩ := parts i₀ hi₀
    exact times_ends (fun s p hs hp => by rw [mul_comm]; exact h1 p s hp hs) b1 hs₀ sn hp₀
  have Qb : Q.Bounded := by
    obtain ⟨S, T, -, b2, -, h2⟩ := parts j₀ hj₀
    exact times_ends (fun s p hs hp => by rw [mul_comm]; exact h2 p s hp hs) b2 ht₀ tn hq₀
  obtain ⟨Vb, Ub⟩ := hψ.ends Pb Qb
  have tf := hf fun i hi => by
    obtain ⟨S, T, b1, -, h1, -⟩ := parts i hi
    obtain ⟨b, hb⟩ := ends_some (works_alive wf i)
    exact times_ends h1 b1 hp₀ pn hb
  have tg := hg fun i hi => by
    obtain ⟨S, T, -, b2, -, h2⟩ := parts i hi
    obtain ⟨b, hb⟩ := ends_some (works_alive wg i)
    exact times_ends h2 b2 hq₀ qn hb
  have fin : ∀ {S : Span} {c : EReal}, S.Bounded → S.has c → ¬(c = ⊤ ∨ c = ⊥) := fun b hc => by
    rintro (rfl | rfl)
    · exact lt_irrefl _ (hc.2.trans_lt b.2)
    · exact lt_irrefl _ (b.1.trans_le hc.1)
  rcases tf with ⟨c, hc, ff⟩ | ⟨G, F, F2⟩
  · exact absurd hc (fin Vb (by rw [← (ff x₀ h₀).self_of_nhdsWithin (self_slice x₀)]; exact vf x₀ h₀))
  rcases tg with ⟨c, hc, gg⟩ | ⟨G', F', F2'⟩
  · exact absurd hc (fin Ub (by rw [← (gg x₀ h₀).self_of_nhdsWithin (self_slice x₀)]; exact vg x₀ h₀))
  obtain ⟨h, d₁, d₂, hs, h2⟩ := hψ.smooth Pb Qb
  refine Or.inr ⟨_, fine_two vf vg F F' hs hD, fun rm e2 => ?_⟩
  obtain ⟨dn, hdn⟩ : ∃ dn : ι → EReal, ∀ i, (ends (D i)).has (dn i) := ⟨fun i => (ends_some (works_alive wf i)).choose, fun i => (ends_some (works_alive wf i)).choose_spec⟩
  obtain ⟨en, hen⟩ : ∃ en : ι → EReal, ∀ i, (ends (E i)).has (en i) := ⟨fun i => (ends_some (works_alive wg i)).choose, fun i => (ends_some (works_alive wg i)).choose_spec⟩
  obtain ⟨hn, hhn⟩ : ∃ hn : ι → ι → EReal, ∀ i j, (ends (H i j)).has (hn i j) := ⟨fun i j => (ends_some (none_or_alive wf i j)).choose, fun i j => (ends_some (none_or_alive wf i j)).choose_spec⟩
  obtain ⟨kn, hkn⟩ : ∃ kn : ι → ι → EReal, ∀ i j, (ends (K i j)).has (kn i j) := ⟨fun i j => (ends_some (none_or_alive wg i j)).choose, fun i j => (ends_some (none_or_alive wg i j)).choose_spec⟩
  -- no term of the sum is infinite
  have none_far : ∀ i ∈ W, ∀ j ∈ W, ∀ p h a s t p' k c s' t' b, P.has p → (ends (H i j)).has h → A.has a → (ends (D i)).has s → (ends (D j)).has t → Q.has p' → (ends (K i j)).has k → C.has c → (ends (E i)).has s' → (ends (E j)).has t' → B.has b → (i = j → s = t ∧ s' = t') →
      ¬(p * h = ⊤ ∨ p * h = ⊥) ∧ ¬(a * (s * t) = ⊤ ∨ a * (s * t) = ⊥) ∧ ¬(p' * k = ⊤ ∨ p' * k = ⊥) ∧ ¬(c * (s' * t') = ⊤ ∨ c * (s' * t') = ⊥) ∧ ¬(b * (s * t') = ⊤ ∨ b * (s * t') = ⊥) := fun i hi j hj p h a s t p' k c s' t' b h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11 h12 => by
    obtain ⟨l, u⟩ := (hH i j).2.1 p h a s t p' k c s' t' b h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11 h12
    have bd := e2 i hi j hj
    have l := bd.1.trans_le l
    have u := u.trans_lt bd.2
    refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;> rintro (e | e) <;> rw [e] at l u <;> first
      | (simp only [plus_top, top_plus] at u; exact lt_irrefl _ u)
      | (simp only [EReal.add_bot, EReal.bot_add] at l; exact lt_irrefl _ l)
  obtain ⟨M, m, sm⟩ := F2 rm fun i hi j hj => two_ends (hhn i j) fun h' hh' far => (none_far i hi j hj p₀ h' a₀ _ _ q₀ _ c₀ _ _ b₀ hp₀ hh' ha₀ (hdn i) (hdn j) hq₀ (hkn i j) hc₀ (hen i) (hen j) hb₀ (fun e => by rw [e]; exact ⟨rfl, rfl⟩)).1 (by rw [mul_comm]; exact far_times far pn)
  obtain ⟨M', m', sm'⟩ := F2' rm fun i hi j hj => two_ends (hkn i j) fun h' hh' far => (none_far i hi j hj p₀ _ a₀ _ _ q₀ h' c₀ _ _ b₀ hp₀ (hhn i j) ha₀ (hdn i) (hdn j) hq₀ hh' hc₀ (hen i) (hen j) hb₀ (fun e => by rw [e]; exact ⟨rfl, rfl⟩)).2.2.1 (by rw [mul_comm]; exact far_times far qn)
  have Ab : A.Bounded := two_ends ha₀ fun a' ha' far => (none_far i₀ hi₀ i₀ hi₀ p₀ _ a' _ _ q₀ _ c₀ _ _ b₀ hp₀ (hhn i₀ i₀) ha' hs₀ hs₀ hq₀ (hkn i₀ i₀) hc₀ (hen i₀) (hen i₀) hb₀ (fun _ => ⟨rfl, rfl⟩)).2.1 (far_times far (mul_ne_zero sn sn))
  have Cb : C.Bounded := two_ends hc₀ fun a' ha' far => (none_far j₀ hj₀ j₀ hj₀ p₀ _ a₀ _ _ q₀ _ a' _ _ b₀ hp₀ (hhn j₀ j₀) ha₀ (hdn j₀) (hdn j₀) hq₀ (hkn j₀ j₀) ha' ht₀ ht₀ hb₀ (fun _ => ⟨rfl, rfl⟩)).2.2.2.1 (far_times far (mul_ne_zero tn tn))
  have Bb : B.Bounded := two_ends hb₀ fun a' ha' far => by
    by_cases e : i₀ = j₀
    · subst e
      exact (none_far i₀ hi₀ i₀ hi₀ p₀ _ a₀ _ _ q₀ _ c₀ _ _ a' hp₀ (hhn i₀ i₀) ha₀ hs₀ hs₀ hq₀ (hkn i₀ i₀) hc₀ ht₀ ht₀ ha' (fun _ => ⟨rfl, rfl⟩)).2.2.2.2 (far_times far (mul_ne_zero sn tn))
    · exact (none_far i₀ hi₀ j₀ hj₀ p₀ _ a₀ _ _ q₀ _ c₀ _ _ a' hp₀ (hhn i₀ j₀) ha₀ hs₀ (hdn j₀) hq₀ (hkn i₀ j₀) hc₀ (hen i₀) ht₀ ha' (fun e' => absurd e' e)).2.2.2.2 (far_times far (mul_ne_zero sn tn))
  obtain ⟨a, b, c, ct, he⟩ := h2 Ab Bb Cb
  refine ⟨_, fine₂_two one vf vg F F' m m' (fun z h1 h2 => (hs z h1 h2).2.2) he fun i j => (hH i j).2.1, fun t i hi j hj => ?_⟩
  have cz : ContinuousOn (fun y => ((f y).toReal, (g y).toReal)) X := (F.on one).prodMk (F'.on one)
  have into : MapsTo (fun y => ((f y).toReal, (g y).toReal)) X {z : ℝ × ℝ | V.has z.1 ∧ U.has z.2} := fun x hx => by
    constructor
    · change V.has ((f x).toReal : EReal); rw [is_real ((F.near x hx).self_of_nhdsWithin (self_slice x))]; exact vf x hx
    · change U.has ((g x).toReal : EReal); rw [is_real ((F'.near x hx).self_of_nhdsWithin (self_slice x))]; exact vg x hx
  have c1 : ContinuousOn d₁ {z | V.has z.1 ∧ U.has z.2} := fun z hz => (he z hz.1 hz.2).1.continuousWithinAt
  have c2 : ContinuousOn d₂ {z | V.has z.1 ∧ U.has z.2} := fun z hz => (he z hz.1 hz.2).2.1.continuousWithinAt
  have ca := ct t a (by simp); have cb := ct t b (by simp); have cc := ct t c (by simp)
  exact (((c1.comp cz into).mul (sm t i hi j hj)).add ((ca.comp cz into).mul ((m.contG i hi).mul (m.contG j hj)))).add ((((c2.comp cz into).mul (sm' t i hi j hj)).add ((cc.comp cz into).mul ((m'.contG i hi).mul (m'.contG j hj)))).add
    (((cb.comp cz into).mul ((m.contG i hi).mul (m'.contG j hj))).add ((cb.comp cz into).mul ((m.contG j hj).mul (m'.contG i hi)))))

end Surpyval.GeneralProver
