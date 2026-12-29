import SurpyvalProofs.GeneralProverShares

/-!
# What the code works out over a box

Theorem 1 and Lemma 5 (b) of `docs/proofs/general_prover.rst`. A formula is built from the parameters and constants by sums, products and functions, and the code gives over a box `X` a range `V` of its value, ranges `D i` of its slopes and `H i j` of its second derivatives. `Works X strict turn f V D H` are the rules by which it does so. Each
asks only that the new range *holds* what the rule gives, so ranges that rounding has made wider meet it too. `none` is the range of a slope in a parameter that a part of the formula does not depend on; any other holds a number that is not 0 (`Alive`), as rounding widens every range that would be 0 alone.

* `ranges_hold_value`: Theorem 1 for the value.
* `slopes_say`: the claim in the proof of Lemma 5 (b), and `slope_up`, `slope_down`: Lemma 5 (b). `slope_there`: Theorem 1 for the slopes, wherever one exists on a side of `X` with a width.
-/

open Set Filter Topology

namespace Surpyval.GeneralProver

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- The range of a slope that may be none at all, which is 0. -/
noncomputable def ends (o : Option Span) : Span := o.getD Span.zero

/-- A range that is there holds a number other than 0. -/
def Alive (o : Option Span) : Prop := ∀ S, o = some S → ∃ a, S.has a ∧ a ≠ 0

/-- The range of a sum. -/
def SumSpan (S T Q : Span) : Prop := Q.lo ≤ S.lo + T.lo ∧ plus S.hi T.hi ≤ Q.hi

/-- Of slopes that may be none. -/
def SumOf (s t q : Option Span) : Prop := (q = none ↔ s = none ∧ t = none) ∧ SumSpan (ends s) (ends t) (ends q) ∧ Alive q

/-- Where 0 can meet infinity in a product. -/
def Jump (V U : Span) : Prop := (V.has 0 ∧ (U.has ⊤ ∨ U.has ⊥)) ∨ (U.has 0 ∧ (V.has ⊤ ∨ V.has ⊥))

/-- The second derivative of a product: `f'' g + f' g' + f' g' + f g''`. -/
def Mul2Span (V U : Span) (hf hg dfi dgj dfj dgi q : Option Span) : Prop := ∀ a u p r p' r' v b, (ends hf).has a → U.has u → (ends dfi).has p → (ends dgj).has r → (ends dfj).has p' → (ends dgi).has r' → V.has v → (ends hg).has b →
  (ends q).lo ≤ a * u + (p * r + p' * r') + v * b ∧ plus (plus (a * u) (plus (p * r) (p' * r'))) (v * b) ≤ (ends q).hi

/-- What is known of a function on the range `V`, with the ranges `P` and `P₂` of its first two derivatives. Either nothing is said of its slopes (`P` is everything, as the code has it where the function can jump or its argument can leave its domain), or `P` holds them (`Through`). Where `P` has two ends the function is a number next to every number
of `V` and has a slope there, in `P`; and where `P₂` has, that slope has one too, in `P₂`; with `turn` the second is continuous on the range (`GeneralProverTurned.lean` asks for that). -/
structure Known (turn : Prop) (φ : EReal → EReal) (V P P₂ : Span) : Prop where
  alive : ∃ p, P.has p ∧ p ≠ 0
  alive₂ : ∃ p, P₂.has p ∧ p ≠ 0
  slopes : P = Span.all ∨ Through φ V P
  flat₂ : P.Bounded → ∀ c, V.has c → c = ⊤ ∨ c = ⊥ → φ c ≠ ⊤ → φ c ≠ ⊥ → P₂.has 0
  smooth : P.Bounded → ∃ h d : ℝ → ℝ, (∀ t : ℝ, V.has t → (∀ᶠ s : ℝ in 𝓝 t, φ s = h s) ∧ HasDerivAt h (d t) t ∧ P.has (d t)) ∧
    (P₂.Bounded → ∃ e : ℝ → ℝ, (turn → ContinuousOn e {s | V.has s}) ∧ ∀ t : ℝ, V.has t → HasDerivWithinAt d (e t) {s | V.has s} t ∧ P₂.has (e t))

/-- A slope's range that has two ends, or is that of none. -/
def Ends (o : Option Span) : Prop := (ends o).Bounded

/-- The second derivative of a function of a part: `φ' f'' + φ'' f' f'`. In one parameter twice (`same`) the two slopes are the same number: there the code takes the square. -/
def Fun2Span (same : Prop) (P P₂ : Span) (hf dfi dfj q : Option Span) : Prop := ∀ p a p₂ s t, P.has p → (ends hf).has a → P₂.has p₂ → (ends dfi).has s → (ends dfj).has t → (same → s = t) → (ends q).lo ≤ p * a + p₂ * (s * t) ∧ plus (p * a) (p₂ * (s * t)) ≤ (ends q).hi

/-- **What is known of a function of two parts** on the ranges `V` and `U`: `P` and `Q` hold its slopes in the first and the second, `A`, `B`, `C` its second derivatives, `B` the mixed one. With the one or the other held it is known as a function of one part; and where `P` and `Q` have two ends each, so have `V` and `U`, and it is next to
every pair of numbers of these ranges a function `h` with a derivative there, whose two parts `d₁`, `d₂` have derivatives on the ranges if `A`, `B` and `C` have two ends as well. -/
structure Known₂ (turn : Prop) (ψ : EReal → EReal → EReal) (V U P Q A B C : Span) : Prop where
  first : ∀ c, U.has c → Known turn (fun t => ψ t c) V P A
  second : ∀ a, V.has a → Known turn (fun t => ψ a t) U Q C
  aliveB : ∃ p, B.has p ∧ p ≠ 0
  ends : P.Bounded → Q.Bounded → V.Bounded ∧ U.Bounded
  smooth : P.Bounded → Q.Bounded → ∃ (h d₁ d₂ : ℝ × ℝ → ℝ), (∀ z : ℝ × ℝ, V.has z.1 → U.has z.2 → (∀ᶠ y : ℝ × ℝ in 𝓝 z, ψ y.1 y.2 = h y) ∧
      HasFDerivAt h (d₁ z • ContinuousLinearMap.fst ℝ ℝ ℝ + d₂ z • ContinuousLinearMap.snd ℝ ℝ ℝ) z ∧ P.has (d₁ z) ∧ Q.has (d₂ z)) ∧
    (A.Bounded → B.Bounded → C.Bounded → ∃ a b c : ℝ × ℝ → ℝ, (turn → ∀ k ∈ [a, b, c], ContinuousOn k {z | V.has z.1 ∧ U.has z.2}) ∧ ∀ z : ℝ × ℝ, V.has z.1 → U.has z.2 →
      HasFDerivWithinAt d₁ (a z • ContinuousLinearMap.fst ℝ ℝ ℝ + b z • ContinuousLinearMap.snd ℝ ℝ ℝ) {z | V.has z.1 ∧ U.has z.2} z ∧
      HasFDerivWithinAt d₂ (b z • ContinuousLinearMap.fst ℝ ℝ ℝ + c z • ContinuousLinearMap.snd ℝ ℝ ℝ) {z | V.has z.1 ∧ U.has z.2} z ∧ A.has (a z) ∧ B.has (b z) ∧ C.has (c z))

/-- What two ranges leave, or a wider range. -/
def Overlap (s t q : Option Span) : Prop := (q = none ↔ s = none ∧ t = none) ∧ (ends q).lo ≤ max (ends s).lo (ends t).lo ∧ min (ends s).hi (ends t).hi ≤ (ends q).hi ∧ Alive q

/-- The range `s` of the first way, or a wider one; `t` is that of the second. -/
def Wider (s t q : Option Span) : Prop := (q = none ↔ s = none ∧ t = none) ∧ (ends q).lo ≤ (ends s).lo ∧ (ends s).hi ≤ (ends q).hi ∧ Alive q

/-- The slope of a function of two parts: `ψ₁ f' + ψ₂ g'`, each worked out by itself and then added. -/
def TwoOf (P Q : Span) (df dg q : Option Span) : Prop := (q = none ↔ df = none ∧ dg = none) ∧ (∃ S T, (∀ p s, P.has p → (ends df).has s → S.has (p * s)) ∧ (∀ p s, Q.has p → (ends dg).has s → T.has (p * s)) ∧ SumSpan S T (ends q)) ∧ Alive q

/-- Its second derivative: `ψ₁ f'' + ψ₁₁ f' f' + ψ₂ g'' + ψ₂₂ g' g' + ψ₁₂ (f' g' + g' f')`. -/
def Two2Span (same : Prop) (P Q A B C : Span) (hf hg dfi dfj dgi dgj q : Option Span) : Prop := ∀ p h a s t p' k c s' t' b, P.has p → (ends hf).has h → A.has a → (ends dfi).has s → (ends dfj).has t → Q.has p' → (ends hg).has k → C.has c → (ends dgi).has s' → (ends dgj).has t' → B.has b → (same → s = t ∧ s' = t') →
  (ends q).lo ≤ (p * h + a * (s * t)) + ((p' * k + c * (s' * t')) + (b * (s * t') + b * (t * s'))) ∧
    plus (plus (p * h) (a * (s * t))) (plus (plus (p' * k) (c * (s' * t'))) (plus (b * (s * t')) (b * (t * s')))) ≤ (ends q).hi

/-- The second derivative of the log of a sum of exponentials: the mean of the rows' and the covariance of their slopes, worked out about two numbers. With an end that is infinite in one of the rows' it has one itself. -/
def BendSpan {m : ℕ} (same : Prop) (R : Fin m → Span) (h di dj : Fin m → Option Span) (q : Option Span) : Prop := (Ends q → ∀ r, Ends (h r)) ∧ ∃ k l : ℝ, ∀ p b s t : Fin m → ℝ, (∀ r, (R r).has (p r)) → (∀ r, 0 ≤ p r) → ∑ r, p r = 1 → (∀ r, (ends (h r)).has (b r)) → (∀ r, (ends (di r)).has (s r)) → (∀ r, (ends (dj r)).has (t r)) → (same → s = t) →
  (ends q).has ((∑ r, p r * b r + ∑ r, p r * ((s r - k) * (t r - l)) - (∑ r, p r * (s r - k)) * ∑ r, p r * (t r - l) : ℝ) : EReal)

/-- **The rules of the code** over the box `X`. With `strict` an overlap has two ends only where both of its ranges do (`both`); without it nothing is asked there, and Theorem 1 and Lemma 5 (b) hold all the same. `turn` is for the turned parameters, see `Known`. -/
inductive Works (X : Set (ι → ℝ)) (strict turn : Prop) : ((ι → ℝ) → EReal) → Span → (ι → Option Span) → (ι → ι → Option Span) → Prop
  /-- a parameter: its slope is 1 in itself, and none in the others. Or, where the code works in `u` with the parameters `c + S u`, a number and a sum of products of `u` with the row `s` of `S`, its slopes -/
  | param (c : ℝ) (s : ι → ℝ) (V : Span) (D : ι → Option Span) (hV : ∀ x ∈ X, V.has ((c + ∑ j, s j * x j : ℝ) : EReal)) (hD : ∀ j, (ends (D j)).has (s j) ∧ Alive (D j)) : Works X strict turn (fun x => ((c + ∑ j, s j * x j : ℝ) : EReal)) V D fun _ _ => none
  /-- a constant -/
  | const (c : ℝ) (V : Span) (hV : V.has c) : Works X strict turn (fun _ => (c : EReal)) V (fun _ => none) fun _ _ => none
  /-- a sum, `∞ - ∞` being `∞` -/
  | sum {f g V U D E H K} (V' : Span) (D' : ι → Option Span) (H' : ι → ι → Option Span) (hf : Works X strict turn f V D H) (hg : Works X strict turn g U E K) (hV : SumSpan V U V') (hD : ∀ i, SumOf (D i) (E i) (D' i)) (hH : ∀ i j, SumOf (H i j) (K i j) (H' i j)) :
      Works X strict turn (fun x => plus (f x) (g x)) V' D' H'
  /-- a product, 0 times infinity being 0; where that can come up nothing is said of the derivatives, but for a factor that is 0. The range that is 0 alone is that of a constant -/
  | mul {f g V U D E H K} (V' : Span) (D' : ι → Option Span) (H' : ι → ι → Option Span) (hf : Works X strict turn f V D H) (hg : Works X strict turn g U E K) (hV : ∀ a b, V.has a → U.has b → V'.has (a * b))
      (zf : (∀ a, V.has a → a = 0) → ∀ i, D i = none) (zg : (∀ a, U.has a → a = 0) → ∀ i, E i = none)
      (hD : ∀ i, (D' i = none ↔ D i = none ∧ E i = none) ∧ MulSpan V U (ends (D i)) (ends (E i)) (ends (D' i)) ∧ Alive (D' i)) (jD : Jump V U → (∀ a, V.has a → a = 0) ∨ (∀ a, U.has a → a = 0) ∨ ∀ i, D' i = none ∨ D' i = some Span.all)
      (hH : ∀ i j, (H' i j = none ↔ H i j = none ∧ K i j = none ∧ (D i = none ∨ E j = none) ∧ (D j = none ∨ E i = none)) ∧ Mul2Span V U (H i j) (K i j) (D i) (E j) (D j) (E i) (H' i j) ∧ Alive (H' i j)) :
      Works X strict turn (fun x => f x * g x) V' D' H'
  /-- a function of a part, with the ranges `P` and `P₂` of its first two derivatives -/
  | through {f V D H} (φ : EReal → EReal) (P P₂ V' : Span) (D' : ι → Option Span) (H' : ι → ι → Option Span) (hf : Works X strict turn f V D H) (hφ : Known turn φ V P P₂) (hV : ∀ a, V.has a → V'.has (φ a))
      (hD : ∀ i, (D' i = none ↔ D i = none) ∧ (∀ p s, P.has p → (ends (D i)).has s → (ends (D' i)).has (p * s)) ∧ Alive (D' i))
      (hH : ∀ i j, (H' i j = none ↔ H i j = none ∧ (D i = none ∨ D j = none)) ∧ Fun2Span (i = j) P P₂ (H i j) (D i) (D j) (H' i j) ∧ Alive (H' i j)) : Works X strict turn (fun x => φ (f x)) V' D' H'
  /-- a function of two parts, as a power -/
  | two {f g V U D E H K} (ψ : EReal → EReal → EReal) (P Q A B C V' : Span) (D' : ι → Option Span) (H' : ι → ι → Option Span) (hf : Works X strict turn f V D H) (hg : Works X strict turn g U E K) (hψ : Known₂ turn ψ V U P Q A B C) (hV : ∀ a b, V.has a → U.has b → V'.has (ψ a b))
      (hD : ∀ i, TwoOf P Q (D i) (E i) (D' i))
      (hH : ∀ i j, (H' i j = none ↔ H i j = none ∧ K i j = none ∧ (D i = none ∨ D j = none) ∧ (E i = none ∨ E j = none) ∧ (D i = none ∨ E j = none) ∧ (D j = none ∨ E i = none)) ∧ Two2Span (i = j) P Q A B C (H i j) (K i j) (D i) (D j) (E i) (E j) (H' i j) ∧ Alive (H' i j)) :
      Works X strict turn (fun x => ψ (f x) (g x)) V' D' H'
  /-- the log of a sum of exponentials of rows, `R` the ranges of their shares -/
  | rows {m : ℕ} (z : Fin m → (ι → ℝ) → EReal) (V : Fin m → Span) (D : Fin m → ι → Option Span) (H : Fin m → ι → ι → Option Span) (R : Fin m → Span) (V' : Span) (D' : ι → Option Span) (H' : ι → ι → Option Span) (hz : ∀ r, Works X strict turn (z r) (V r) (D r) (H r))
      (hR : SharesIn V R) (lR : ∀ r, ∃ p, (R r).has p ∧ p ≠ 0) (hV : ∀ a : Fin m → EReal, (∀ r, (V r).has (a r)) → V'.has (lseX a)) (hD : ∀ i, (D' i = none ↔ ∀ r, D r i = none) ∧ MeanSpan R (fun r => ends (D r i)) (ends (D' i)) ∧ Alive (D' i))
      (hH : ∀ i j, (H' i j = none ↔ (∀ r, H r i j = none) ∧ ((∀ r, D r i = none) ∨ ∀ r, D r j = none)) ∧ BendSpan (i = j) R (fun r => H r i j) (fun r => D r i) (fun r => D r j) (H' i j) ∧ Alive (H' i j)) : Works X strict turn (fun x => lseX fun r => z r x) V' D' H'
  /-- two ways to one range: the overlap -/
  | both {f V U D E H K} (hf : Works X strict turn f V D H) (hg : Works X strict turn f U E K) (D' : ι → Option Span) (H' : ι → ι → Option Span) (hD : ∀ i, Overlap (D i) (E i) (D' i)) (hH : ∀ i j, Overlap (H i j) (K i j) (H' i j))
      (two : strict → (∀ i, Ends (D' i) → Ends (D i) ∧ Ends (E i)) ∧ ∀ i j, Ends (H' i j) → Ends (H i j) ∧ Ends (K i j)) :
      Works X strict turn f ⟨max V.lo U.lo, min V.hi U.hi⟩ D' H'
  /-- any wider range: also one that rounding leaves of a slope that is not there -/
  | wider {f V D H} (hf : Works X strict turn f V D H) (V' : Span) (D' : ι → Option Span) (H' : ι → ι → Option Span) (hV : V'.lo ≤ V.lo ∧ V.hi ≤ V'.hi) (hD : ∀ i, (D' i = none → D i = none) ∧ (ends (D' i)).lo ≤ (ends (D i)).lo ∧ (ends (D i)).hi ≤ (ends (D' i)).hi ∧ Alive (D' i))
      (hN : ∀ i j, D' i = none → H' i j = none ∧ H' j i = none) (hH : ∀ i j, (ends (H' i j)).lo ≤ (ends (H i j)).lo ∧ (ends (H i j)).hi ≤ (ends (H' i j)).hi ∧ Alive (H' i j)) : Works X strict turn f V' D' H'
  /-- a part worked out in two ways, with the derivatives of the first way alone (the code takes these where the second way has none) -/
  | oneWay {f V U D E H K} (hf : Works X strict turn f V D H) (hg : Works X strict turn f U E K) (D' : ι → Option Span) (H' : ι → ι → Option Span) (hD : ∀ i, Wider (D i) (E i) (D' i)) (hH : ∀ i j, Wider (H i j) (K i j) (H' i j)) :
      Works X strict turn f ⟨max V.lo U.lo, min V.hi U.hi⟩ D' H'

variable {X : Set (ι → ℝ)} {strict turn : Prop} {f : (ι → ℝ) → EReal} {V : Span} {D : ι → Option Span} {H : ι → ι → Option Span}

lemma sum_holds {S T Q : Span} (h : SumSpan S T Q) {a b : EReal} (ha : S.has a) (hb : T.has b) : Q.has (plus a b) := by
  refine ⟨h.1.trans ((add_le_add ha.1 hb.1).trans ?_), (plus_mono ha.2 hb.2).trans h.2⟩
  -- Mathlib's sum is not above this one
  induction a with
  | top => rw [top_plus]; exact le_top
  | bot => rw [EReal.bot_add]; exact bot_le
  | coe a =>
    induction b with
    | top => rw [plus_top]; exact le_top
    | bot => rw [EReal.add_bot]; exact bot_le
    | coe b => rw [plus_real, EReal.coe_add]

omit [DecidableEq ι] in
/-- **Theorem 1, the value**: the range holds the formula's value at every point of the box. -/
theorem ranges_hold_value (h : Works X strict turn f V D H) : ∀ x ∈ X, V.has (f x) := by
  induction h with
  | param c s V D hV hD => exact hV
  | const c V hV => exact fun x _ => hV
  | sum V' D' H' hf hg hV hD hH i1 i2 => exact fun x hx => sum_holds hV (i1 x hx) (i2 x hx)
  | mul V' D' H' hf hg hV zf zg hD jD hH i1 i2 => exact fun x hx => hV _ _ (i1 x hx) (i2 x hx)
  | through φ P P₂ V' D' H' hf hφ hV hD hH i1 => exact fun x hx => hV _ (i1 x hx)
  | two ψ P Q A B C V' D' H' hf hg hψ hV hD hH i1 i2 => exact fun x hx => hV _ _ (i1 x hx) (i2 x hx)
  | rows z V D H R V' D' H' hz hR lR hV hD hH i1 => exact fun x hx => hV _ fun r => i1 r x hx
  | both hf hg D' H' hD hH two i1 i2 => exact fun x hx => ⟨max_le (i1 x hx).1 (i2 x hx).1, le_min (i1 x hx).2 (i2 x hx).2⟩
  | wider hf V' D' H' hV hD hN hH i1 => exact fun x hx => ⟨hV.1.trans (i1 x hx).1, (i1 x hx).2.trans hV.2⟩
  | oneWay hf hg D' H' hD hH i1 i2 => exact fun x hx => ⟨max_le (i1 x hx).1 (i2 x hx).1, le_min (i1 x hx).2 (i2 x hx).2⟩

omit [DecidableEq ι] in
/-- Every range of a slope that is there holds a number other than 0. -/
lemma works_alive (h : Works X strict turn f V D H) : ∀ i, Alive (D i) := by
  induction h with
  | param c s V D hV hD => exact fun i => (hD i).2
  | const c V hV => intro j T hT; exact absurd hT (by simp)
  | sum V' D' H' hf hg hV hD hH i1 i2 => exact fun i => (hD i).2.2
  | mul V' D' H' hf hg hV zf zg hD jD hH i1 i2 => exact fun i => (hD i).2.2
  | through φ P P₂ V' D' H' hf hφ hV hD hH i1 => exact fun i => (hD i).2.2
  | two ψ P Q A B C V' D' H' hf hg hψ hV hD hH i1 i2 => exact fun i => (hD i).2.2
  | rows z V D H R V' D' H' hz hR lR hV hD hH i1 => exact fun i => (hD i).2.2
  | both hf hg D' H' hD hH two i1 i2 => exact fun i => (hD i).2.2.2
  | wider hf V' D' H' hV hD hN hH i1 => exact fun i => (hD i).2.2.2
  | oneWay hf hg D' H' hD hH i1 i2 => exact fun i => (hD i).2.2.2

lemma ends_some {o : Option Span} (h : Alive o) : ∃ a, (ends o).has a := by
  cases o with
  | none => exact ⟨0, le_rfl, le_rfl⟩
  | some S => obtain ⟨a, ha, -⟩ := h S rfl; exact ⟨a, ha⟩

/-- One step: a function of a part, with any range that holds the products. -/
lemma rises_known {φ : EReal → EReal} {P P₂ S : Span} {o : Option Span} {w : ℝ} {a b : EReal} (hw : 0 < w) (hφ : Known turn φ V P P₂) (lo : Alive o) (h : Rises (ends o) w a b) (ha : V.has a) (hb : V.has b) (hS : ∀ p s, P.has p → (ends o).has s → S.has (p * s)) : Rises S w (φ a) (φ b) := by
  obtain ⟨p, hp, p0⟩ := hφ.alive
  rcases hφ.slopes with rfl | hk
  · cases o with
    | none =>
      have m := hS p 0 hp ⟨le_rfl, le_rfl⟩
      rw [mul_zero] at m
      rw [(rises_none hw).mp h]; exact rises_stay hw m _
    | some T =>
      obtain ⟨c, hc, c0⟩ := lo T rfl
      have t := hS ⊤ c ⟨bot_le, le_rfl⟩ hc
      have b := hS ⊥ c ⟨le_rfl, bot_le⟩ hc
      rcases lt_or_gt_of_ne c0 with c0 | c0
      · rw [EReal.top_mul_of_neg c0] at t; rw [EReal.bot_mul_of_neg c0] at b
        exact rises_of (Or.inl (le_bot_iff.mp t.1)) (Or.inl (top_le_iff.mp b.2))
      · rw [EReal.top_mul_of_pos c0] at t; rw [EReal.bot_mul_of_pos c0] at b
        exact rises_of (Or.inl (le_bot_iff.mp b.1)) (Or.inl (top_le_iff.mp t.2))
  · obtain ⟨c, hc⟩ := ends_some lo
    exact rises_through hw hk h ha hb hp hc hS

/-- **The claim in the proof of Lemma 5 (b)**: between two points of the box that differ in one parameter alone every part of the formula moves as its range of slopes allows. -/
theorem slopes_say (h : Works X strict turn f V D H) {x : ι → ℝ} {i : ι} {s : ℝ} (hx : x ∈ X) (hs : Function.update x i s ∈ X) (hlt : x i < s) : Rises (ends (D i)) (s - x i) (f x) (f (Function.update x i s)) := by
  have hw : 0 < s - x i := sub_pos.mpr hlt
  induction h with
  | param c m V D hV hD =>
    rw [rises_real hw]
    convert (hD i).1 using 2
    have e : ∑ j, m j * Function.update x i s j = ∑ j, m j * x j + m i * (s - x i) := by
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i), ← Finset.add_sum_erase (Finset.univ) (fun j => m j * x j) (Finset.mem_univ i), Function.update_self]
      have : ∑ j ∈ Finset.univ.erase i, m j * Function.update x i s j = ∑ j ∈ Finset.univ.erase i, m j * x j := Finset.sum_congr rfl fun j hj => by rw [Function.update_of_ne (Finset.ne_of_mem_erase hj)]
      rw [this]; ring
    rw [e]; field_simp; ring
  | const c V hV => exact (rises_none hw).mpr rfl
  | sum V' D' H' hf hg hV hD hH i1 i2 => exact rises_plus i1 i2 (hD i).2.1.1 (hD i).2.1.2
  | @mul f g V U D E H K V' D' H' hf hg hV zf zg hD jD hH i1 i2 =>
    obtain ⟨a, ha⟩ := ends_some (works_alive hf i)
    obtain ⟨b, hb⟩ := ends_some (works_alive hg i)
    have mf := ranges_hold_value hf
    have mg := ranges_hold_value hg
    -- a factor that is 0
    have still : ∀ {u v p t : EReal}, U.has u → V.has v → (ends (D i)).has p → (ends (E i)).has t → p * u + v * t = 0 → plus (p * u) (v * t) = 0 → Rises (ends (D' i)) (s - x i) (0:EReal) 0 := fun hu hv hs ht e1 e2 => by
      have k := (hD i).2.1 _ _ _ _ hs hu hv ht
      rw [e1, e2] at k; exact rises_stay hw k 0
    have z0 : plus 0 0 = 0 := by rw [← EReal.coe_zero, plus_real, add_zero]
    by_cases z1 : ∀ a, V.has a → a = 0
    · have e1 := z1 _ (mf _ hx); have e2 := z1 _ (mf _ hs)
      have hz : (ends (D i)).has 0 := by rw [zf z1 i]; exact ⟨le_rfl, le_rfl⟩
      have := still (mg _ hx) (mf _ hx) hz hb (by rw [e1, zero_mul, zero_mul, add_zero]) (by rw [e1, zero_mul, zero_mul, z0])
      beta_reduce; rw [e1, e2, zero_mul, zero_mul]; exact this
    by_cases z2 : ∀ a, U.has a → a = 0
    · have e1 := z2 _ (mg _ hx); have e2 := z2 _ (mg _ hs)
      have hz : (ends (E i)).has 0 := by rw [zg z2 i]; exact ⟨le_rfl, le_rfl⟩
      have := still (mg _ hx) (mf _ hx) ha hz (by rw [e1, mul_zero, mul_zero, add_zero]) (by rw [e1, mul_zero, mul_zero, z0])
      beta_reduce; rw [e1, e2, mul_zero, mul_zero]; exact this
    by_cases j : Jump V U
    · rcases ((jD j).resolve_left z1).resolve_left z2 i with e | e
      · obtain ⟨e1, e2⟩ := (hD i).1.mp e
        rw [e1] at i1; rw [e2] at i2
        beta_reduce; rw [e, (rises_none hw).mp i1, (rises_none hw).mp i2]; exact (rises_none hw).mpr rfl
      · rw [e]; exact rises_of (Or.inl rfl) (Or.inl rfl)
    · exact rises_mul hw i1 i2 (ranges_hold_value hf _ hx) (ranges_hold_value hf _ hs) (ranges_hold_value hg _ hx) (ranges_hold_value hg _ hs) ha hb (hD i).2.1 (fun h k => j (Or.inl ⟨k, h⟩)) (fun h k => j (Or.inr ⟨k, h⟩))
  | through φ P P₂ V' D' H' hf hφ hV hD hH i1 => exact rises_known hw hφ (works_alive hf i) i1 (ranges_hold_value hf _ hx) (ranges_hold_value hf _ hs) (hD i).2.1
  | @two f g V U D E H K ψ P Q A B C V' D' H' hf hg hψ hV hD hH i1 i2 =>
    -- first the one part, then the other
    obtain ⟨S, T, h1, h2, h3⟩ := (hD i).2.1
    have mf := ranges_hold_value hf
    have mg := ranges_hold_value hg
    exact rises_trans (rises_known (φ := fun t => ψ t (g x)) hw (hψ.first _ (mg _ hx)) (works_alive hf i) i1 (mf _ hx) (mf _ hs) h1) (rises_known (φ := fun t => ψ (f (Function.update x i s)) t) hw (hψ.second _ (mf _ hs)) (works_alive hg i) i2 (mg _ hx) (mg _ hs) h2) h3.1 h3.2
  | rows z V D H R V' D' H' hz hR lR hV hD hH i1 => exact rises_rows hw hR (fun r => ends_some (works_alive (hz r) i)) (fun r => ranges_hold_value (hz r) _ hx) (fun r => ranges_hold_value (hz r) _ hs) (hD i).2.1 i1
  | both hf hg D' H' hD hH two i1 i2 => exact rises_wider (rises_both i1 i2) (hD i).2.1 (hD i).2.2.1
  | wider hf V' D' H' hV hD hN hH i1 => exact rises_wider i1 (hD i).2.1 (hD i).2.2.1
  | oneWay hf hg D' H' hD hH i1 i2 => exact rises_wider i1 (hD i).2.1 (hD i).2.2.1

/-- **Lemma 5 (b)**, upwards: where the lower end of the range of the slope in a parameter is at least `δ > 0`, and the value is above minus infinity, going up in this parameter alone adds at least `δ` times the way. -/
theorem slope_up (h : Works X strict turn f V D H) {x : ι → ℝ} {i : ι} {s δ : ℝ} (hx : x ∈ X) (hs : Function.update x i s ∈ X) (hlt : x i < s) (hδ : (δ : EReal) ≤ (ends (D i)).lo) : f x + ((δ * (s - x i) : ℝ) : EReal) ≤ f (Function.update x i s) :=
  (slopes_say h hx hs hlt δ).1 hδ

/-- **Lemma 5 (b)**, downwards: with the upper end at most `-δ`, going down in the parameter adds at least `δ` times the way. -/
theorem slope_down (h : Works X strict turn f V D H) {x : ι → ℝ} {i : ι} {s δ : ℝ} (hx : x ∈ X) (hs : Function.update x i s ∈ X) (hlt : s < x i) (hδ : (ends (D i)).hi ≤ ((-δ : ℝ) : EReal)) : f x + ((δ * (x i - s) : ℝ) : EReal) ≤ f (Function.update x i s) := by
  have k := slopes_say h (x := Function.update x i s) (i := i) (s := x i) hs (by simpa using hx) (by simpa using hlt)
  have := (k (-δ)).2 hδ
  simp only [Function.update_idem, Function.update_eq_self, Function.update_self] at this
  have := add_le_add this (le_refl (((δ * (x i - s) : ℝ)) : EReal))
  rw [add_assoc, ← EReal.coe_add] at this
  have z : -δ * (x i - s) + δ * (x i - s) = 0 := by ring
  rwa [z, EReal.coe_zero, add_zero] at this

/-- **Theorem 1, the slopes**: where the formula is a number on the box next to a point, along a parameter in which the box has a width there, and has a slope there (from inside the box), the range holds it. -/
theorem slope_there (h : Works X strict turn f V D H) {x : ι → ℝ} {i : ι} {A : Set ℝ} {F : ℝ → ℝ} {m : ℝ} (hx : x ∈ X) (hA : ∀ s ∈ A, Function.update x i s ∈ X ∧ f (Function.update x i s) = F s) (hxA : x i ∈ A) (wide : (𝓝[A \ {x i}] (x i)).NeBot) (hd : HasDerivWithinAt F m A (x i)) :
    (ends (D i)).has m := by
  have k := hasDerivWithinAt_iff_tendsto_slope.mp hd
  have q : ∀ s ∈ A \ {x i}, (ends (D i)).has ((slope F (x i) s : ℝ) : EReal) := fun s hs => by
    have e0 : f x = F (x i) := by simpa using (hA (x i) hxA).2
    rcases lt_or_gt_of_ne hs.2 with hlt | hlt
    · have r := slopes_say h (x := Function.update x i s) (i := i) (s := x i) (hA s hs.1).1 (by simpa using hx) (by simpa using hlt)
      simp only [Function.update_idem, Function.update_eq_self, Function.update_self] at r
      rw [(hA s hs.1).2, e0, rises_real (sub_pos.mpr hlt)] at r
      rw [slope_def_field, ← neg_sub (F (x i)), ← neg_sub (x i), neg_div_neg_eq]; exact r
    · have r := slopes_say h (i := i) hx (hA s hs.1).1 hlt
      rw [(hA s hs.1).2, e0, rises_real (sub_pos.mpr hlt)] at r
      rw [slope_def_field]; exact r
  have k' : Tendsto (fun s => ((slope F (x i) s : ℝ) : EReal)) (𝓝[A \ {x i}] (x i)) (𝓝 (m : EReal)) := (continuous_coe_real_ereal.tendsto m).comp k
  exact ⟨ge_of_tendsto k' (eventually_mem_nhdsWithin.mono fun s hs => (q s hs).1), le_of_tendsto k' (eventually_mem_nhdsWithin.mono fun s hs => (q s hs).2)⟩

/-- A plain parameter. -/
lemma Works.plain (i : ι) (V S : Span) (hV : ∀ x ∈ X, V.has (x i)) (hS : S.has 1) : Works X strict turn (fun x => (x i : EReal)) V (Function.update (fun _ => none) i (some S)) fun _ _ => none := by
  have e : ∀ x : ι → ℝ, (0 + ∑ j, (if j = i then (1:ℝ) else 0) * x j) = x i := fun x => by simp
  have := Works.param (X := X) (strict := strict) (turn := turn) 0 (fun j => if j = i then 1 else 0) V (Function.update (fun _ => none) i (some S)) (fun x hx => by rw [e]; exact hV x hx) fun j => by
    by_cases h : j = i
    · subst h; rw [Function.update_self, ite_eq_left rfl]
      exact ⟨hS, fun T hT => ⟨1, by rw [← Option.some.inj hT]; exact hS, one_ne_zero⟩⟩
    · rw [Function.update_of_ne h, ite_eq_right h]; exact ⟨⟨le_rfl, le_rfl⟩, fun T hT => absurd hT (by simp)⟩
  simpa only [e] using this

omit [DecidableEq ι] in
/-- What holds over a box holds over a part of it. -/
theorem Works.part {Y : Set (ι → ℝ)} (h : Works X strict turn f V D H) (hY : Y ⊆ X) : Works Y strict turn f V D H := by
  induction h with
  | param c s V D hV hD => exact .param c s V D (fun x hx => hV x (hY hx)) hD
  | const c V hV => exact .const c V hV
  | sum V' D' H' hf hg hV hD hH i1 i2 => exact .sum V' D' H' i1 i2 hV hD hH
  | mul V' D' H' hf hg hV zf zg hD jD hH i1 i2 => exact .mul V' D' H' i1 i2 hV zf zg hD jD hH
  | through φ P P₂ V' D' H' hf hφ hV hD hH i1 => exact .through φ P P₂ V' D' H' i1 hφ hV hD hH
  | two ψ P Q A B C V' D' H' hf hg hψ hV hD hH i1 i2 => exact .two ψ P Q A B C V' D' H' i1 i2 hψ hV hD hH
  | rows z V D H R V' D' H' hz hR lR hV hD hH i1 => exact .rows z V D H R V' D' H' i1 hR lR hV hD hH
  | both hf hg D' H' hD hH two i1 i2 => exact .both i1 i2 D' H' hD hH two
  | wider hf V' D' H' hV hD hN hH i1 => exact .wider i1 V' D' H' hV hD hN hH
  | oneWay hf hg D' H' hD hH i1 i2 => exact .oneWay i1 i2 D' H' hD hH

end Surpyval.GeneralProver

#print axioms Surpyval.GeneralProver.ranges_hold_value
#print axioms Surpyval.GeneralProver.slopes_say
#print axioms Surpyval.GeneralProver.slope_up
#print axioms Surpyval.GeneralProver.slope_down
#print axioms Surpyval.GeneralProver.slope_there
