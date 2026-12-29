import SurpyvalProofs.CopulasJointGauss

/-!
# Theorem 14 of copulas.rst

`docs/proofs/copulas.rst`, Theorem 14: when margins and copula fitted together have a best answer. Rows
of two series, each at a place or in a range, are given on the scale of the logs of the ages (for the
normal and the logistic, of the ages themselves too).
-/

open Real Set Filter Topology

namespace Surpyval.CopulasJoint

open FirstPageLaw FirstPageMembers CopulasRows
open CopulasGauss (Score)
open CopulasAMH (Side)
open CopulasFrankTwo (told)

variable {I : Type*} [Fintype I]

/-- The log-likelihood of margins and copula together, for a copula given by what it says of two places. -/
noncomputable def jointLik (L : Law) (lik : ℝ → Score → Score → ℝ) (one two : I → Score) (n : I → ℝ) (p : Par) : ℝ :=
  ∑ i, n i * (log (lik p.2.2.2.2 (put p.1 p.2.1 (one i)) (put p.2.2.1 p.2.2.2.1 (two i)))
    + ownLog L p.1 p.2.1 (one i) + ownLog L p.2.2.1 p.2.2.2.1 (two i))

/-- The parameters: scales above 0, the copula's number in `Θ`. -/
def Allowed (Θ : Set ℝ) : Set Par := {p | 0 < p.2.1 ∧ 0 < p.2.2.2.1 ∧ p.2.2.2.2 ∈ Θ}

/-- There is a best answer over the four parameters of the margins and that of the copula. -/
def JointBest (L : Law) (Θ : Set ℝ) (lik : ℝ → Score → Score → ℝ) (one two : I → Score) (n : I → ℝ) : Prop :=
  ∃ p ∈ Allowed Θ, ∀ q ∈ Allowed Θ, jointLik L lik one two n q ≤ jointLik L lik one two n p

/-- The condition `N > 2 m`: the rows seen in both series on any one line of the plane of the two ages
weigh less than half of all rows seen in both. -/
def OffLines (one two : I → Score) (n : I → ℝ) : Prop :=
  ∀ Q ⊆ bothRows one two, OnLine (fun i => spot (one i)) (fun i => spot (two i)) Q →
    2 * ∑ i ∈ Q, n i < ∑ i ∈ bothRows one two, n i

lemma Joint.jointBest {L : Law} {d E : ℝ → ℝ → ℝ} (J : Joint L d E) {one two : I → Score}
    (h1 : ∀ i, (one i).Legal) (h2 : ∀ i, (two i).Legal) {n : I → ℝ} (hn : ∀ i, 0 < n i)
    (line : OffLines one two n) : JointBest L J.Θ J.lik one two n :=
  J.best h1 h2 hn line

/-! ## One series turned -/

/-- The normal and the logistic: the law is its own mirror. -/
def Even (L : Law) : Prop := ∀ z, L.F (-z) = 1 - L.F z ∧ L.φ (-z) = L.φ z

lemma normal_even' : Even normal := fun z => ⟨normal_sym z, normal_even z⟩

lemma logistic_even : Even logistic := by
  have F : ∀ z, logistic.F (-z) = 1 - logistic.F z := fun z => by
    rw [(logistic_eq (-z)).1, (logistic_eq z).1, exp_neg]
    have := exp_pos z
    field_simp; ring
  refine fun z => ⟨F z, ?_⟩
  rw [(logistic_eq (-z)).2, (logistic_eq z).2, F z]; ring

lemma ownLog_turn {L : Law} (e : Even L) (m s : ℝ) (q : Score) : ownLog L (-m) s q.turn = ownLog L m s q := by
  cases q with
  | «at» y =>
    simp only [ownLog, Score.turn]
    rw [show (-y - -m) / s = -((y - m) / s) by ring, (e _).2]
  | range a b => rfl

lemma turn_twice (q : Score) : q.turn.turn = q := by cases q <;> simp [Score.turn]

/-- The copula with the second series turned, on a law that is its own mirror. -/
theorem Joint.best_one_turned {L : Law} (e : Even L) {d E : ℝ → ℝ → ℝ} (J : Joint L d E) {one two : I → Score}
    (h1 : ∀ i, (one i).Legal) (h2 : ∀ i, (two i).Legal) {n : I → ℝ} (hn : ∀ i, 0 < n i)
    (line : OffLines one two n) : JointBest L J.Θ (fun t s q => J.lik t s q.turn) one two n := by
  -- the same rows with the second series turned
  have both : bothRows one (fun i => (two i).turn) = bothRows one two := by
    classical
    ext i
    simp only [bothRows, Finset.mem_filter, Finset.mem_univ, true_and]
    cases one i <;> cases two i <;> simp [SeenBoth, Score.turn]
  have spots : ∀ i, spot (two i).turn = -spot (two i) := fun i => by cases two i <;> simp [spot, Score.turn]
  have line' : OffLines one (fun i => (two i).turn) n := by
    intro Q hQ ⟨a, b, c, ab, h⟩
    rw [both] at hQ ⊢
    refine line Q hQ ⟨a, -b, c, by simpa using ab, fun i hi => ?_⟩
    have := h i hi
    simp only [spots] at this
    linarith
  obtain ⟨p, hp, best⟩ := J.jointBest h1 (fun i => CopulasGauss.Score.turn_legal (h2 i)) hn line'
  have same : ∀ q : Par, jointLik L (fun t s q => J.lik t s q.turn) one two n q
      = jointLik L J.lik one (fun i => (two i).turn) n (q.1, q.2.1, -q.2.2.1, q.2.2.2.1, q.2.2.2.2) := by
    intro q
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [put_turn, ownLog_turn e]
  refine ⟨(p.1, p.2.1, -p.2.2.1, p.2.2.2.1, p.2.2.2.2), hp, fun q hq => ?_⟩
  rw [same, same]
  simp only [neg_neg]
  exact best _ hq

/-- Two halves of the range of the copula's number, each with a best answer. -/
lemma two_halves {L : Law} {A B : Set ℝ} {f g : ℝ → Score → Score → ℝ} {one two : I → Score}
    (h1 : ∀ i, (one i).Legal) (h2 : ∀ i, (two i).Legal) {n : I → ℝ}
    (hA : JointBest L A f one two n) (hB : JointBest L B g one two n)
    {Θ : Set ℝ} {lik : ℝ → Score → Score → ℝ} (cover : ∀ t ∈ Θ, t ∈ A ∨ -t ∈ B) (inA : A ⊆ Θ)
    (inB : ∀ t ∈ B, -t ∈ Θ) (ef : ∀ t ∈ A, ∀ s q : Score, s.Legal → q.Legal → lik t s q = f t s q)
    (eg : ∀ t ∈ B, ∀ s q : Score, s.Legal → q.Legal → lik (-t) s q = g t s q) :
    JointBest L Θ lik one two n := by
  obtain ⟨p, hp, bp⟩ := hA
  obtain ⟨q, hq, bq⟩ := hB
  have ep : ∀ p ∈ Allowed A, jointLik L lik one two n p = jointLik L f one two n p := fun p hp =>
    Finset.sum_congr rfl fun i _ => by rw [ef _ hp.2.2 _ _ (put_legal hp.1 (h1 i)) (put_legal hp.2.1 (h2 i))]
  let neg : Par → Par := fun p => (p.1, p.2.1, p.2.2.1, p.2.2.2.1, -p.2.2.2.2)
  have eq : ∀ p ∈ Allowed B, jointLik L lik one two n (neg p) = jointLik L g one two n p := fun p hp =>
    Finset.sum_congr rfl fun i _ => by
      simp only [neg]
      rw [eg _ hp.2.2 _ _ (put_legal hp.1 (h1 i)) (put_legal hp.2.1 (h2 i))]
  have pin : p ∈ Allowed Θ := ⟨hp.1, hp.2.1, inA hp.2.2⟩
  have qin : neg q ∈ Allowed Θ := ⟨hq.1, hq.2.1, inB _ hq.2.2⟩
  have all : ∀ r ∈ Allowed Θ, jointLik L lik one two n r ≤ jointLik L lik one two n p ∨
      jointLik L lik one two n r ≤ jointLik L lik one two n (neg q) := by
    intro r hr
    rcases cover _ hr.2.2 with k | k
    · left
      have hr' : r ∈ Allowed A := ⟨hr.1, hr.2.1, k⟩
      rw [ep r hr', ep p hp]; exact bp r hr'
    · right
      have hr' : neg r ∈ Allowed B := ⟨hr.1, hr.2.1, k⟩
      have : r = neg (neg r) := by simp [neg]
      rw [this, eq _ hr', eq q hq]; exact bq _ hr'
  rcases le_total (jointLik L lik one two n p) (jointLik L lik one two n (neg q)) with h | h
  · exact ⟨_, qin, fun r hr => (all r hr).elim (fun k => k.trans h) id⟩
  · exact ⟨_, pin, fun r hr => (all r hr).elim id fun k => k.trans h⟩

/-! ## The theorem -/

/-- What a copula with a generator says of two places: the chances of the law, in the copula. -/
noncomputable def byGen (L : Law) (G : ℝ → Gen) (t : ℝ) (s q : Score) : ℝ :=
  (G t).like (told (toSide L s) (toSide L q))

/-- The two ways that the page's first list has: the copula as it is, or with both series turned (`1 - u`
and `1 - v` in the place of `u` and `v`: on the mirrored law the places turned). -/
def AsIsOrTurned (L : Law) (Θ : Set ℝ) (lik : Law → ℝ → Score → Score → ℝ) (one two : I → Score) (n : I → ℝ) :
    Prop :=
  JointBest L Θ (lik L) one two n ∧ JointBest L Θ (fun t s q => lik L.mirror t s.turn q.turn) one two n

/-- `toSide` of a turned place on the mirrored law is the turned chance. -/
lemma toSide_turn (L : Law) (s : Score) : toSide L.mirror s.turn = CopulasFrankTwo.turn (toSide L s) := by
  have e : ∀ a : EReal, L.mirror.Fe (-a) = 1 - L.Fe a := by
    intro a
    induction a with
    | bot => show (1 : ℝ) = 1 - 0; norm_num
    | top => show (0 : ℝ) = 1 - 1; norm_num
    | coe y => rw [← EReal.coe_neg]; exact mirror_F L y
  cases s with
  | «at» y => simp only [toSide, Score.turn, CopulasFrankTwo.turn, mirror_F]
  | range a b => simp only [toSide, Score.turn, CopulasFrankTwo.turn, e]

/-- For a law that is its own mirror, on the law itself. -/
lemma toSide_turn_even {L : Law} (h : Even L) (s : Score) : toSide L s.turn = CopulasFrankTwo.turn (toSide L s) := by
  have e : ∀ a : EReal, L.Fe (-a) = 1 - L.Fe a := by
    intro a
    induction a with
    | bot => show (1 : ℝ) = 1 - 0; norm_num
    | top => show (0 : ℝ) = 1 - 1; norm_num
    | coe y => rw [← EReal.coe_neg]; exact (h y).1
  cases s with
  | «at» y => simp only [toSide, Score.turn, CopulasFrankTwo.turn, (h y).1]
  | range a b => simp only [toSide, Score.turn, CopulasFrankTwo.turn, e]

section

variable {L : Law} (h : Tame L) {one two : I → Score} (h1 : ∀ i, (one i).Legal) (h2 : ∀ i, (two i).Legal)
  {n : I → ℝ} (hn : ∀ i, 0 < n i) (line : OffLines one two n)

include h h1 h2 hn line

/-- **Theorem 14, 1** of copulas.rst: the Clayton, as it is and with both series turned. -/
theorem fourteen_clayton : AsIsOrTurned L (Ici 0) (fun L => byGen L claytonAll) one two n :=
  ⟨(claytonJ h).jointBest h1 h2 hn line, ((claytonJ h.mirror).turned (clayton_raw h.mirror)).jointBest h1 h2 hn line⟩

/-- **Theorem 14, 1** of copulas.rst: the Gumbel. -/
theorem fourteen_gumbel : AsIsOrTurned L (Ici 1) (fun L => byGen L gumbel) one two n :=
  ⟨(gumbelJ h).jointBest h1 h2 hn line, ((gumbelJ h.mirror).turned (gumbel_raw h.mirror)).jointBest h1 h2 hn line⟩

/-- **Theorem 14, 1** of copulas.rst: the Joe. -/
theorem fourteen_joe : AsIsOrTurned L (Ici 1) (fun L => byGen L joe) one two n :=
  ⟨(joeJ h).jointBest h1 h2 hn line, ((joeJ h.mirror).turned
    (Raw.of_mirror (clayton_raw h.mirror.mirror))).jointBest h1 h2 hn line⟩

/-- **Theorem 14, 1** of copulas.rst: the AMH. -/
theorem fourteen_amh : AsIsOrTurned L (Icc (-1) 1)
    (fun L t s q => CopulasAMH.like t (toSide L s) (toSide L q)) one two n :=
  ⟨(amhJ h).jointBest h1 h2 hn line, ((amhJ h.mirror).turned (clayton_raw h.mirror)).jointBest h1 h2 hn line⟩

/-- **Theorem 14, 2** of copulas.rst: the Frank over all `θ`, with the normal or the logistic law. -/
theorem fourteen_frank (e : Even L) :
    JointBest L univ (fun t s q => CopulasFrankTwo.like t (toSide L s) (toSide L q)) one two n := by
  refine two_halves h1 h2 ((frankJ h).jointBest h1 h2 hn line) ((frankJ h).best_one_turned e h1 h2 hn line)
    (fun t _ => (le_total 0 t).imp (fun k => mem_Ici.mpr k) fun k => mem_Ici.mpr (by linarith))
    (subset_univ _) (fun _ _ => mem_univ _) (fun t ht s q hs hq => ?_) fun t ht s q hs hq => ?_
  · exact CopulasFrankTwo.like_right ht (toSide_legal L hs) (toSide_legal L hq)
  · have hs' := toSide_legal L hs
    have hq' := toSide_legal L hq
    show CopulasFrankTwo.like (-t) (toSide L s) (toSide L q)
      = (frankAll t).like (told (toSide L s) (toSide L q.turn))
    rw [CopulasFrankTwo.like_turned ht hs' hq', toSide_turn_even e]
    exact CopulasFrankTwo.like_right ht hs' (CopulasFrankTwo.turn_legal hq')

/-- **Theorem 14, 2** of copulas.rst: the Gaussian over `-1 < ρ < 1`, with the normal or the logistic law. -/
theorem fourteen_gauss (e : Even L) :
    JointBest L (Ioo (-1) 1) (fun r s q => CopulasGauss.like r (toScore L s) (toScore L q)) one two n := by
  have odd : ∀ z, nscore L (-z) = -nscore L z := fun z => normal.F_mono.injective (by
    rw [nscore_spec, (e z).1, normal_sym, nscore_spec])
  have odd' : ∀ a : EReal, endScore L (-a) = -endScore L a := by
    intro a
    induction a with
    | bot => rfl
    | top => rfl
    | coe y =>
      rw [← EReal.coe_neg]
      show ((nscore L (-y) : ℝ) : EReal) = -((nscore L y : ℝ) : EReal)
      rw [odd, EReal.coe_neg]
  have tr : ∀ q : Score, toScore L q.turn = (toScore L q).turn := fun q => by
    cases q with
    | «at» y => simp only [toScore, Score.turn, odd]
    | range a b => simp only [toScore, Score.turn, odd']
  refine two_halves h1 h2 ((gaussJ h).jointBest h1 h2 hn line) ((gaussJ h).best_one_turned e h1 h2 hn line)
    (fun t ht => (le_total 0 t).imp (fun k => ⟨k, ht.2⟩) fun k => ⟨by linarith, by linarith [ht.1]⟩)
    (fun t ht => ⟨by linarith [ht.1], ht.2⟩) (fun t ht => ⟨by linarith [ht.2], by linarith [ht.1]⟩)
    (fun t ht s q hs hq => rfl) fun t ht s q hs hq => ?_
  show CopulasGauss.like (-t) (toScore L s) (toScore L q) = CopulasGauss.like t (toScore L s) (toScore L q.turn)
  rw [tr]
  exact CopulasGauss.like_turn ⟨by linarith [ht.1], ht.2⟩ (toScore_legal L hs) (toScore_legal L hq)

/-- **Theorem 14, 2** of copulas.rst: any of the others with one series turned, with the normal or the
logistic law. The likelihood is that of the chances with `1 - v` in the place of `v` (`toSide_turn_even`). -/
theorem fourteen_one_turned (e : Even L) :
    JointBest L (Ici 0) (fun t s q => byGen L claytonAll t s q.turn) one two n ∧
    JointBest L (Ici 1) (fun t s q => byGen L gumbel t s q.turn) one two n ∧
    JointBest L (Ici 1) (fun t s q => byGen L joe t s q.turn) one two n ∧
    JointBest L (Icc (-1) 1) (fun t s q => CopulasAMH.like t (toSide L s) (toSide L q.turn)) one two n :=
  ⟨(claytonJ h).best_one_turned e h1 h2 hn line, (gumbelJ h).best_one_turned e h1 h2 hn line,
    (joeJ h).best_one_turned e h1 h2 hn line, (amhJ h).best_one_turned e h1 h2 hn line⟩

end

end Surpyval.CopulasJoint

#print axioms Surpyval.CopulasJoint.fourteen_clayton
#print axioms Surpyval.CopulasJoint.fourteen_gumbel
#print axioms Surpyval.CopulasJoint.fourteen_joe
#print axioms Surpyval.CopulasJoint.fourteen_amh
#print axioms Surpyval.CopulasJoint.fourteen_frank
#print axioms Surpyval.CopulasJoint.fourteen_gauss
#print axioms Surpyval.CopulasJoint.fourteen_one_turned
