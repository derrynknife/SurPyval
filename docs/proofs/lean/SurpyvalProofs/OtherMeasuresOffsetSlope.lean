import SurpyvalProofs.OtherMeasuresOffsetPiece

/-!
# Spacings with an offset: that there is no best answer

`docs/proofs/other_measures.rst`, Theorems 14 and 15. `held` is the page's `V`: `U` with each range and each tie put on one of its two linear functions. On the first piece it touches `U` at the best limit law, and its slope there in `t` holds `U` down.
-/

open Set Filter Topology Real

namespace Surpyval.OtherMeasuresOffsetSlope

open Surpyval.DirectSpacingsLaw Surpyval.DirectSpacingsFit Surpyval.GeneralLogConcave
open Surpyval.OtherMeasuresOffsetCurve Surpyval.OtherMeasuresOffsetChord Surpyval.OtherMeasuresOffsetShape Surpyval.OtherMeasuresOffsetPiece
open Surpyval.OtherMeasuresOffsetRate (FirstKnown)

variable (m l h : ℝ) (K : Law)

/-- The linear function on which a row is put: the upper one for `true`. -/
noncomputable def side (on : Bool) (x : ℝ) : ℝ × ℝ × ℝ → ℝ := if on then high m l h x else low m l h x

/-- The page's `V`, for a choice of sides for the ranges and for the ties. -/
noncomputable def held (d : Data) (σ : Fin d.k → Bool) (τ : Fin (d.k + 1) → Bool) (q : ℝ × ℝ × ℝ) : ℝ :=
  log (K.F (high m l h (d.x 0) q)) +
    ∑ j : Fin d.k, rangeAt m l h K (d.x j.castSucc) (d.x j.succ) (side m l h (σ j) (d.x j.castSucc) q) q +
    log (1 - K.F (low m l h (d.x (Fin.last d.k)) q)) +
    ∑ j, ((d.n j : ℝ) - 1) * (K.h (side m l h (τ j) (d.x j) q) + log (steep m l h (d.x j) q)) +
    ∑ c, d.m c * if d.runs c then (if 0 < 1 + h * (d.age c - m) then log (1 - K.F (low m l h (d.age c) q)) else 0) else log (K.F (high m l h (d.age c) q))

variable {m l h K} {d : Data} {t₀ : ℝ} {σ : Fin d.k → Bool} {τ : Fin (d.k + 1) → Bool}

/-! ## Rows that touch -/

/-- A slope: a function of the direction that is a part for `(a, b)` and a part for `t`. -/
def Slope (g : ℝ × ℝ × ℝ → ℝ) : Prop := ∀ a b t : ℝ, g (a, b, t) = g (a, b, 0) + t * g (0, 0, 1)

/-- On `S`, `f` is below its value at `y` and the slope `g`; and `v`, with the same value at `y`, has that slope there. -/
structure Touch (S : Set (ℝ × ℝ × ℝ)) (y : ℝ × ℝ × ℝ) (f v g : ℝ × ℝ × ℝ → ℝ) : Prop where
  below : ∀ q ∈ S, f q ≤ f y + g (q - y)
  same : v y = f y
  slope : ∀ w, HasDerivAt (fun r : ℝ => v (y + r • w)) (g w) 0
  parts : Slope g

variable {S : Set (ℝ × ℝ × ℝ)} {y : ℝ × ℝ × ℝ}

namespace Touch

lemma add {f v g f' v' g' : ℝ × ℝ × ℝ → ℝ} (A : Touch S y f v g) (B : Touch S y f' v' g') : Touch S y (fun q => f q + f' q) (fun q => v q + v' q) fun w => g w + g' w where
  below q hq := by linarith [A.below q hq, B.below q hq]
  same := by rw [A.same, B.same]
  slope w := (A.slope w).add (B.slope w)
  parts a b t := by beta_reduce; rw [A.parts a b t, B.parts a b t]; ring

lemma mul {f v g : ℝ × ℝ × ℝ → ℝ} (A : Touch S y f v g) {n : ℝ} (hn : 0 ≤ n) : Touch S y (fun q => n * f q) (fun q => n * v q) fun w => n * g w where
  below q hq := by have := mul_le_mul_of_nonneg_left (A.below q hq) hn; linarith
  same := by rw [A.same]
  slope w := (A.slope w).const_mul n
  parts a b t := by beta_reduce; rw [A.parts a b t]; ring

lemma const (c : ℝ) : Touch S y (fun _ => c) (fun _ => c) fun _ => 0 where
  below _ _ := by simp
  same := rfl
  slope _ := hasDerivAt_const _ _
  parts _ _ _ := by simp

lemma sum {ι : Type} (s : Finset ι) {f v g : ι → ℝ × ℝ × ℝ → ℝ} (A : ∀ i, Touch S y (f i) (v i) (g i)) : Touch S y (fun q => ∑ i ∈ s, f i q) (fun q => ∑ i ∈ s, v i q) fun w => ∑ i ∈ s, g i w := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using const 0
  | insert i s hi ih => simp only [Finset.sum_insert hi]; exact (A i).add ih

end Touch

/-! ## The linear functions along a line -/

lemma lineAt_along (α β : ℝ) (y w : ℝ × ℝ × ℝ) (r : ℝ) : lineAt α β (y + r • w) = lineAt α β y + r * lineAt α β w := by
  simp only [lineAt, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul]; ring
lemma lineOf_along (α β : ℝ) (y w : ℝ × ℝ × ℝ) (r : ℝ) : lineOf α β (y + r • w) = lineOf α β y + r * lineOf α β w := by
  simp only [lineOf, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul]; ring
lemma lineAt_sub (α β : ℝ) (q y : ℝ × ℝ × ℝ) : lineAt α β (q - y) = lineAt α β q - lineAt α β y := by
  simp only [lineAt, Prod.fst_sub, Prod.snd_sub]; ring
lemma lineOf_sub (α β : ℝ) (q y : ℝ × ℝ × ℝ) : lineOf α β (q - y) = lineOf α β q - lineOf α β y := by
  simp only [lineOf, Prod.fst_sub, Prod.snd_sub]; ring

lemma along_slope {f : ℝ → ℝ} {y₀ v : ℝ} (hf : ∀ r, f r = y₀ + r * v) : HasDerivAt f v 0 := by
  have e : f = fun r => y₀ + r * v := funext hf
  rw [e]; exact (((hasDerivAt_id (0:ℝ)).mul_const v).const_add y₀).congr_deriv (one_mul v)

/-- A concave function with a slope is below its tangent. -/
lemma tangent {f : ℝ → ℝ} {T : Set ℝ} (hf : ConcaveOn ℝ T f) {x z s : ℝ} (hx : x ∈ T) (hz : z ∈ T) (hs : HasDerivAt f s x) : f z ≤ f x + s * (z - x) := by
  refine GeneralBest.le_tangent hf hx hz ?_
  have k : HasDerivAt (fun t : ℝ => x + t • (z - x)) (z - x) 0 := along_slope (y₀ := x) fun r => by rw [smul_eq_mul]
  have := HasDerivAt.comp (0:ℝ) (h₂ := f) (h := fun t : ℝ => x + t • (z - x)) (by simpa using hs) k
  exact this

/-- One concave function of one linear function. -/
lemma touch_one {f : ℝ → ℝ} {T : Set ℝ} (hf : ConcaveOn ℝ T f) {g : ℝ × ℝ × ℝ → ℝ} (ha : ∀ y w : ℝ × ℝ × ℝ, ∀ r : ℝ, g (y + r • w) = g y + r * g w) (hsub : ∀ q y, g (q - y) = g q - g y) (hp : Slope g) {s : ℝ} (hy : g y ∈ T) (hS : ∀ q ∈ S, g q ∈ T) (hs : HasDerivAt f s (g y)) :
    Touch S y (fun q => f (g q)) (fun q => f (g q)) fun w => s * g w where
  below q hq := by rw [hsub]; exact tangent hf hy (hS q hq) hs
  same := rfl
  slope w := by
    have := HasDerivAt.comp (0:ℝ) (h₂ := f) (h := fun r : ℝ => g (y + r • w)) (by simpa using hs) (along_slope (ha y w))
    exact this
  parts a b t := by beta_reduce; rw [hp a b t]; ring

lemma lineAt_parts (α β : ℝ) : Slope (lineAt α β) := fun a b t => by simp only [lineAt]; ring
lemma lineOf_parts (α β : ℝ) : Slope (lineOf α β) := fun a b t => by simp only [lineOf]; ring

/-! ## `U` below its tangent plane at the start -/

/-- The slope in the place of the log of the chance from `p` to `p + w`. -/
noncomputable def rangeTurn (K : Law) (p w : ℝ) : ℝ := (K.phi (p + w) - K.phi p) / (K.F (p + w) - K.F p)

/-- The sides are right at the law `(a, b, l)`: a row whose value rises with its place is on the upper linear function, and one whose value falls on the lower one. -/
structure Right (m l : ℝ) (K : Law) (d : Data) (σ : Fin d.k → Bool) (τ : Fin (d.k + 1) → Bool) (a b : ℝ) : Prop where
  ranges : ∀ j : Fin d.k, let p := place m (a, b, l) (d.x j.castSucc); let w := place m (a, b, l) (d.x j.succ) - p
    if σ j then 0 ≤ rangeTurn K p w else rangeTurn K p w ≤ 0
  ties : ∀ j, 2 ≤ d.n j → if τ j then 0 ≤ K.h1 (place m (a, b, l) (d.x j)) else K.h1 (place m (a, b, l) (d.x j)) ≤ 0

lemma side_line (on : Bool) (x : ℝ) : ∃ α β, side m l h on x = lineAt α β := by
  cases on
  · exact ⟨_, _, rfl⟩
  · exact ⟨_, _, rfl⟩

lemma side_start (on : Bool) (x a b : ℝ) : side m l h on x (a, b, 0) = place m (a, b, l) x := by
  cases on <;> simp [side, high, low, lineAt, place]

lemma side_cap {on : Bool} {x p s : ℝ} {q : ℝ × ℝ × ℝ} (hp : p ∈ Icc (low m l h x q) (high m l h x q)) (hs : if on then 0 ≤ s else s ≤ 0) (z : ℝ) : s * (p - z) ≤ s * (side m l h on x q - z) := by
  cases on
  · exact mul_le_mul_of_nonpos_left (by simp only [side]; simpa using hp.1) (by simpa using hs)
  · exact mul_le_mul_of_nonneg_left (by simp only [side]; simpa using hp.2) (by simpa using hs)

/-- `U` and `V` touch at the start of the piece, with the same slope into it. -/
lemma ceil_touch (P : Piece m l h t₀) (ht : FirstKnown d t₀) {a b : ℝ} (hb : 0 < b) (R : Right m l K d σ τ a b) :
    ∃ g, Touch (Ground m l h d) (a, b, 0) (ceil m l h K d) (held m l h K d σ τ) g := by
  have L := law_general K
  have after : ∀ j, t₀ ≤ d.x j := fun j => ht.before.trans (d.ordered.monotone (Fin.zero_le j))
  have hq : ((a, b, l) : ℝ × ℝ × ℝ) ∈ Laws m t₀ := ⟨hb, P.start, room_of P.start P.order.le P.before⟩
  have S0 : ∀ z, 1 - K.F z ≠ 0 := fun z => by have := K.F_add_S z; have := K.S_pos z; intro h; linarith
  have found : ∀ x, ∃ g, Touch (Ground m l h d) (a, b, 0) (fun q => log (K.F (high m l h x q))) (fun q => log (K.F (high m l h x q))) g := fun x =>
    ⟨_, touch_one L.log_below_concave (lineAt_along _ _) (lineAt_sub _ _) (lineAt_parts _ _) (mem_univ _) (fun _ _ => mem_univ _) ((K.hasDerivAt_F _).log (K.F_pos _).ne')⟩
  have runs : ∀ x, ∃ g, Touch (Ground m l h d) (a, b, 0) (fun q => log (1 - K.F (low m l h x q))) (fun q => log (1 - K.F (low m l h x q))) g := fun x =>
    ⟨_, touch_one L.log_above_concave (lineAt_along _ _) (lineAt_sub _ _) (lineAt_parts _ _) (mem_univ _) (fun _ _ => mem_univ _) (((K.hasDerivAt_F _).const_sub 1).log (S0 _))⟩
  have w0 : ∀ j : Fin d.k, width m l h (d.x j.castSucc) (d.x j.succ) (a, b, 0) = place m (a, b, l) (d.x j.succ) - place m (a, b, l) (d.x j.castSucc) := fun j => by simp only [width, lineOf, place]; ring
  have wpos : ∀ j : Fin d.k, 0 < place m (a, b, l) (d.x j.succ) - place m (a, b, l) (d.x j.castSucc) := fun j => sub_pos.2 (place_lt hq (after _) (d.ordered Fin.castSucc_lt_succ))
  have spos : ∀ j, 0 < steep m l h (d.x j) (a, b, 0) := fun j => by
    have e : steep m l h (d.x j) (a, b, 0) = b / room m (a, b, l) (d.x j) := by simp only [steep, lineOf, room]; ring
    rw [e]; exact div_pos hb (room_pos hq (after j))
  have same : ∀ x, low m l h x (a, b, 0) = high m l h x (a, b, 0) := fun x => by simp [low, high, lineAt]
  have cF : Continuous K.F := continuous_iff_continuousAt.2 fun w => (K.hasDerivAt_F w).continuousAt
  have ranges : ∀ j : Fin d.k, ∃ g, Touch (Ground m l h d) (a, b, 0) (cap (rangeAt m l h K (d.x j.castSucc) (d.x j.succ)) (low m l h (d.x j.castSucc)) (high m l h (d.x j.castSucc)))
      (fun q => rangeAt m l h K (d.x j.castSucc) (d.x j.succ) (side m l h (σ j) (d.x j.castSucc) q) q) g := fun j => by
    set x := d.x j.castSucc
    set x' := d.x j.succ
    obtain ⟨α, β, es⟩ := side_line (m := m) (l := l) (h := h) (σ j) x
    set p₀ := place m (a, b, l) x
    set w₀ := place m (a, b, l) x' - p₀ with hw0
    have W0 : 0 < w₀ := wpos j
    have H0 : 0 < K.F (p₀ + w₀) - K.F p₀ := sub_pos.2 (K.F_strictMono (by linarith))
    have e0 : side m l h (σ j) x (a, b, 0) = p₀ := side_start _ _ _ _
    have eW : width m l h x x' (a, b, 0) = w₀ := w0 j
    have eH : high m l h x (a, b, 0) = p₀ := side_start true _ _ _
    have start : cap (rangeAt m l h K x x') (low m l h x) (high m l h x) (a, b, 0) = log (K.F (p₀ + w₀) - K.F p₀) := by rw [cap_same (same x), eH, rangeAt, eW]
    refine ⟨fun v => rangeTurn K p₀ w₀ * side m l h (σ j) x v + K.phi (p₀ + w₀) / (K.F (p₀ + w₀) - K.F p₀) * width m l h x x' v, ?_, ?_, fun v => ?_, fun a' b' t' => ?_⟩
    · intro q hqG
      have W := hqG.2.2.1 j
      obtain ⟨p, hp, e⟩ := cap_reached (G := rangeAt m l h K x x') (q := q) (Continuous.continuousOn (((cF.comp (continuous_id.add continuous_const)).sub cF).log fun p => (sub_pos.2 (K.F_strictMono (lt_add_of_pos_right p W))).ne')) (P.low_le_high hqG.2.1 (P.rooms (after j.castSucc)))
      rw [e, start]
      have k := GeneralBest.le_tangent L.log_range_concave (show ((p₀, p₀ + w₀) : ℝ × ℝ) ∈ {q : ℝ × ℝ | q.1 < q.2} from lt_add_of_pos_right p₀ W0) (show ((p, p + width m l h x x' q) : ℝ × ℝ) ∈ {q : ℝ × ℝ | q.1 < q.2} from lt_add_of_pos_right p W)
        (m := (K.phi (p₀ + w₀) * (p + width m l h x x' q - (p₀ + w₀)) - K.phi p₀ * (p - p₀)) / (K.F (p₀ + w₀) - K.F p₀)) (by
          have a1 : HasDerivAt (fun r : ℝ => p₀ + r * (p - p₀)) (p - p₀) 0 := along_slope fun r => rfl
          have a2 : HasDerivAt (fun r : ℝ => p₀ + w₀ + r * (p + width m l h x x' q - (p₀ + w₀))) (p + width m l h x x' q - (p₀ + w₀)) 0 := along_slope fun r => rfl
          have b1 := HasDerivAt.comp (0:ℝ) (h₂ := K.F) (by simpa using K.hasDerivAt_F p₀) a1
          have b2 := HasDerivAt.comp (0:ℝ) (h₂ := K.F) (by simpa using K.hasDerivAt_F (p₀ + w₀)) a2
          have c := (b2.sub b1).log (by simpa using H0.ne')
          simp only [Function.comp_def, Pi.sub_apply, zero_mul, add_zero] at c
          simpa using c)
      have c := side_cap (m := m) (l := l) (h := h) hp (R.ranges j) p₀
      have f1 : side m l h (σ j) x (q - (a, b, 0)) = side m l h (σ j) x q - p₀ := by rw [es, lineAt_sub, ← es, e0]
      have f2 : width m l h x x' (q - (a, b, 0)) = width m l h x x' q - w₀ := by rw [← eW]; exact lineOf_sub _ _ _ _
      rw [f1, f2]
      have split : (K.phi (p₀ + w₀) * (p + width m l h x x' q - (p₀ + w₀)) - K.phi p₀ * (p - p₀)) / (K.F (p₀ + w₀) - K.F p₀) =
          rangeTurn K p₀ w₀ * (p - p₀) + K.phi (p₀ + w₀) / (K.F (p₀ + w₀) - K.F p₀) * (width m l h x x' q - w₀) := by unfold rangeTurn; field_simp; ring
      rw [split] at k
      exact k.trans (by linarith)
    · rw [start, e0, rangeAt, eW]
    · have a1 : HasDerivAt (fun r : ℝ => side m l h (σ j) x ((a, b, 0) + r • v)) (side m l h (σ j) x v) 0 := along_slope fun r => by rw [es]; exact lineAt_along _ _ _ _ _
      have a2 : HasDerivAt (fun r : ℝ => width m l h x x' ((a, b, 0) + r • v)) (width m l h x x' v) 0 := along_slope fun r => lineOf_along _ _ _ _ _
      have z1 : side m l h (σ j) x ((a, b, 0) + (0:ℝ) • v) = p₀ := by rw [zero_smul, add_zero, e0]
      have z2 : width m l h x x' ((a, b, 0) + (0:ℝ) • v) = w₀ := by rw [zero_smul, add_zero, eW]
      have b1 := HasDerivAt.comp (0:ℝ) (h₂ := K.F) (by rw [z1]; exact K.hasDerivAt_F p₀) a1
      have b2 := HasDerivAt.comp (0:ℝ) (h₂ := K.F) (h₂' := K.phi (p₀ + w₀)) (by simp only [Pi.add_apply, z1, z2]; exact K.hasDerivAt_F (p₀ + w₀)) (a1.add a2)
      have c := (b2.sub b1).log (by simp only [Function.comp_apply, Pi.sub_apply, Pi.add_apply, z1, z2]; exact H0.ne')
      simp only [Function.comp_apply, Pi.sub_apply, Pi.add_apply, z1, z2] at c
      refine c.congr_deriv ?_
      unfold rangeTurn; field_simp; ring
    · beta_reduce
      have p2 : width m l h x x' (a', b', t') = width m l h x x' (a', b', 0) + t' * width m l h x x' (0, 0, 1) := lineOf_parts _ _ a' b' t'
      rw [es, lineAt_parts α β a' b' t', p2]; ring
  have ties : ∀ j, ∃ g, Touch (Ground m l h d) (a, b, 0) (fun q => ((d.n j : ℝ) - 1) * (cap (fun p _ => K.h p) (low m l h (d.x j)) (high m l h (d.x j)) q + log (steep m l h (d.x j) q)))
      (fun q => ((d.n j : ℝ) - 1) * (K.h (side m l h (τ j) (d.x j) q) + log (steep m l h (d.x j) q))) g := fun j => by
    rcases (d.some_failed j).eq_or_lt with e | e
    · have : (d.n j : ℝ) - 1 = 0 := by rw [← e]; simp
      simp only [this, zero_mul]; exact ⟨_, Touch.const 0⟩
    · have n0 : 0 ≤ (d.n j : ℝ) - 1 := by have : (1:ℝ) ≤ d.n j := by exact_mod_cast d.some_failed j
                                          linarith
      obtain ⟨α, β, es⟩ := side_line (m := m) (l := l) (h := h) (τ j) (d.x j)
      set p₀ := place m (a, b, l) (d.x j)
      have e0 : side m l h (τ j) (d.x j) (a, b, 0) = p₀ := side_start _ _ _ _
      have eH : high m l h (d.x j) (a, b, 0) = p₀ := side_start true _ _ _
      have one : Touch (Ground m l h d) (a, b, 0) (cap (fun p _ => K.h p) (low m l h (d.x j)) (high m l h (d.x j))) (fun q => K.h (side m l h (τ j) (d.x j) q)) fun v => K.h1 p₀ * side m l h (τ j) (d.x j) v := by
        refine ⟨fun q hqG => ?_, ?_, fun v => ?_, fun a' b' t' => ?_⟩
        · obtain ⟨p, hp, ec⟩ := cap_reached (G := fun p _ => K.h p) (q := q) (Continuous.continuousOn (continuous_iff_continuousAt.2 fun w => (K.d1 w).continuousAt)) (P.low_le_high hqG.2.1 (P.rooms (after j)))
          rw [ec, cap_same (same _), eH, es, lineAt_sub, ← es, e0]
          exact (tangent (log_dens_concave K) (mem_univ p₀) (mem_univ p) (K.d1 p₀)).trans (by linarith [side_cap (m := m) (l := l) (h := h) hp (R.ties j e) p₀])
        · rw [cap_same (same _), eH, e0]
        · have a1 : HasDerivAt (fun r : ℝ => side m l h (τ j) (d.x j) ((a, b, 0) + r • v)) (side m l h (τ j) (d.x j) v) 0 := along_slope fun r => by rw [es]; exact lineAt_along _ _ _ _ _
          exact HasDerivAt.comp (0:ℝ) (h₂ := K.h) (by rw [zero_smul, add_zero, e0]; exact K.d1 p₀) a1
        · beta_reduce; rw [es, lineAt_parts α β a' b' t']; ring
      exact ⟨_, (one.add (touch_one strictConcaveOn_log_Ioi.concaveOn (lineOf_along _ _) (lineOf_sub _ _) (lineOf_parts _ _) (spos j) (fun q hq => hq.2.2.2 j e) (hasDerivAt_log (spos j).ne'))).mul n0⟩
  have cens : ∀ c, ∃ g, Touch (Ground m l h d) (a, b, 0) (fun q => if d.runs c then (if 0 < 1 + h * (d.age c - m) then log (1 - K.F (low m l h (d.age c) q)) else 0) else log (K.F (high m l h (d.age c) q)))
      (fun q => if d.runs c then (if 0 < 1 + h * (d.age c - m) then log (1 - K.F (low m l h (d.age c) q)) else 0) else log (K.F (high m l h (d.age c) q))) g := fun c => by
    by_cases h1 : d.runs c = true
    · by_cases h2 : 0 < 1 + h * (d.age c - m)
      · simp only [h1, h2, ite_true]; exact runs _
      · simp only [h1, h2, ite_true, ite_false]; exact ⟨_, Touch.const 0⟩
    · simp only [ite_eq_right h1]; exact found _
  obtain ⟨g1, T1⟩ := found (d.x 0)
  choose g2 T2 using ranges
  obtain ⟨g3, T3⟩ := runs (d.x (Fin.last d.k))
  choose g4 T4 using ties
  choose g5 T5 using cens
  exact ⟨_, (((T1.add (Touch.sum _ T2)).add T3).add (Touch.sum _ T4)).add (Touch.sum _ fun c => (T5 c).mul (d.some_seen c).le)⟩

/-- **Theorem 14** of other_measures.rst. On the first piece, from `s = 0`, with no offset at or past the age of a unit still running, let `(a₀, b₀)` be the best limit law, and `g` the slope in `t` of `V` there, for the right sides. It is the slope of `U` in `t` too, into the piece;
and every member of the piece has a measure of at most `M₀ + g t`. -/
theorem slope_holds (P : Piece m 0 h t₀) (ht : FirstKnown d t₀) (hr : ∀ c, d.runs c = true → 0 < 1 + h * (d.age c - m)) {a₀ b₀ : ℝ} (hb : 0 < b₀) (best : ∀ a b, 0 < b → height K m d (a, b, 0) ≤ height K m d (a₀, b₀, 0))
    (R : Right m 0 K d σ τ a₀ b₀) {g : ℝ} (hg : HasDerivAt (fun t => held m 0 h K d σ τ (a₀, b₀, t)) g 0) :
    HasDerivWithinAt (fun t => ceil m 0 h K d (a₀, b₀, t)) g (Ici 0) 0 ∧ (∀ q ∈ Ground m 0 h d, ceil m 0 h K d q ≤ height K m d (a₀, b₀, 0) + g * q.2.2) ∧
      ∀ q : ℝ × ℝ × ℝ, 0 < q.2.1 → q.2.2 ∈ Icc 0 h → height K m d q ≤ height K m d (a₀, b₀, 0) + g * (q.2.1 * along 0 h q.2.2) := by
  obtain ⟨G, T⟩ := ceil_touch P ht hb R
  have M := ceil_at_start (K := K) P ht hr (a := a₀) hb
  -- in `(a, b)` the slope is 0
  have flat : ∀ a b, G (a, b, 0) = 0 := fun a b => by
    have s := T.slope (a, b, 0)
    have e : (fun r : ℝ => held m 0 h K d σ τ ((a₀, b₀, 0) + r • (a, b, 0))) =ᶠ[𝓝 0] fun r => height K m d (a₀ + r * a, b₀ + r * b, 0) := by
      have c : ContinuousAt (fun r : ℝ => b₀ + r * b) 0 := by fun_prop
      filter_upwards [c.eventually_const_lt (show 0 < b₀ + 0 * b by simpa using hb)] with r hr'
      have f1 : ((a₀, b₀, 0) : ℝ × ℝ × ℝ) + r • (a, b, 0) = (a₀ + r * a, b₀ + r * b, 0) := by simp
      rw [f1, ← ceil_at_start (K := K) P ht hr (a := a₀ + r * a) hr']
      have same : ∀ x, low m 0 h x (a₀ + r * a, b₀ + r * b, 0) = high m 0 h x (a₀ + r * a, b₀ + r * b, 0) := fun x => by simp [low, high, lineAt]
      have sd : ∀ on x, side m 0 h on x (a₀ + r * a, b₀ + r * b, 0) = high m 0 h x (a₀ + r * a, b₀ + r * b, 0) := fun on x => by cases on <;> simp [side, same]
      simp only [held, ceil, sd, cap_same (same _)]
    have top : IsLocalMax (fun r : ℝ => height K m d (a₀ + r * a, b₀ + r * b, 0)) 0 := by
      have c : ContinuousAt (fun r : ℝ => b₀ + r * b) 0 := by fun_prop
      filter_upwards [c.eventually_const_lt (show 0 < b₀ + 0 * b by simpa using hb)] with r hr'
      simpa using best _ _ hr'
    exact top.hasDerivAt_eq_zero (s.congr_of_eventuallyEq e.symm)
  have gt : G (0, 0, 1) = g := by
    have s := T.slope (0, 0, 1)
    have e : (fun r : ℝ => held m 0 h K d σ τ ((a₀, b₀, 0) + r • (0, 0, 1))) = fun t => held m 0 h K d σ τ (a₀, b₀, t) := funext fun r => by congr 1; simp
    rw [e] at s; exact s.unique hg
  have below : ∀ q ∈ Ground m 0 h d, ceil m 0 h K d q ≤ height K m d (a₀, b₀, 0) + g * q.2.2 := fun q hq => by
    have := T.below q hq
    rw [M] at this
    have e : G (q - (a₀, b₀, 0)) = g * q.2.2 := by
      have : q - (a₀, b₀, 0) = (q.1 - a₀, q.2.1 - b₀, q.2.2) := by ext <;> simp
      rw [this, T.parts, flat, gt]; ring
    rwa [e] at this
  refine ⟨?_, below, fun q hb' hs => ?_⟩
  · -- between `V`, which it is not below, and the line
    have start : held m 0 h K d σ τ (a₀, b₀, 0) = height K m d (a₀, b₀, 0) := by rw [T.same, M]
    have q0 : ((a₀, b₀, 0) : ℝ × ℝ × ℝ) ∈ Laws m t₀ := ⟨hb, le_rfl, by simp [room]⟩
    have after : ∀ j, t₀ ≤ d.x j := fun j => ht.before.trans (d.ordered.monotone (Fin.zero_le j))
    have near : ∀ᶠ t in 𝓝[>] (0:ℝ), ((a₀, b₀, t) : ℝ × ℝ × ℝ) ∈ Ground m 0 h d := by
      have line : ∀ α β, ContinuousAt (fun t : ℝ => lineOf α β (a₀, b₀, t)) 0 := fun α β => by unfold lineOf; fun_prop
      have w : ∀ᶠ t in 𝓝 (0:ℝ), ∀ j : Fin d.k, 0 < width m 0 h (d.x j.castSucc) (d.x j.succ) (a₀, b₀, t) := eventually_all.2 fun j => (line _ _).eventually_const_lt (by
        have : place m (a₀, b₀, 0) (d.x j.castSucc) < place m (a₀, b₀, 0) (d.x j.succ) := place_lt q0 (after _) (d.ordered Fin.castSucc_lt_succ)
        simp only [place] at this
        simp only [lineOf]; linarith)
      have s : ∀ᶠ t in 𝓝 (0:ℝ), ∀ j, 0 < steep m 0 h (d.x j) (a₀, b₀, t) := eventually_all.2 fun j => (line _ _).eventually_const_lt (by simp [lineOf, hb])
      filter_upwards [nhdsWithin_le_nhds w, nhdsWithin_le_nhds s, self_mem_nhdsWithin] with t h1 h2 h3
      exact ⟨hb, le_of_lt h3, h1, fun j _ => h2 j⟩
    have lower : ∀ t, ((a₀, b₀, t) : ℝ × ℝ × ℝ) ∈ Ground m 0 h d → held m 0 h K d σ τ (a₀, b₀, t) ≤ ceil m 0 h K d (a₀, b₀, t) := fun t hG => by
      have ord : ∀ j, low m 0 h (d.x j) (a₀, b₀, t) ≤ high m 0 h (d.x j) (a₀, b₀, t) := fun j => P.low_le_high hG.2.1 (P.rooms (after j))
      have sd : ∀ on j, side m 0 h on (d.x j) (a₀, b₀, t) ∈ Icc (low m 0 h (d.x j) (a₀, b₀, t)) (high m 0 h (d.x j) (a₀, b₀, t)) := fun on j => by
        cases on
        · exact ⟨le_rfl, ord j⟩
        · exact ⟨ord j, le_rfl⟩
      have cF : Continuous K.F := continuous_iff_continuousAt.2 fun w => (K.hasDerivAt_F w).continuousAt
      unfold held ceil
      refine add_le_add (add_le_add (add_le_add (add_le_add le_rfl (Finset.sum_le_sum fun j _ => ?_)) le_rfl) (Finset.sum_le_sum fun j _ => ?_)) le_rfl
      · exact le_cap (G := rangeAt m 0 h K (d.x j.castSucc) (d.x j.succ)) (Continuous.continuousOn (((cF.comp (continuous_id.add continuous_const)).sub cF).log fun p => (sub_pos.2 (K.F_strictMono (lt_add_of_pos_right p (hG.2.2.1 j)))).ne')) (sd _ _)
      · refine mul_le_mul_of_nonneg_left (add_le_add (le_cap (G := fun p _ => K.h p) (Continuous.continuousOn (continuous_iff_continuousAt.2 fun w => (K.d1 w).continuousAt)) (sd _ _)) le_rfl) ?_
        have : (1:ℝ) ≤ d.n j := by exact_mod_cast d.some_failed j
        linarith
    rw [← hasDerivWithinAt_Ioi_iff_Ici, hasDerivWithinAt_iff_tendsto_slope' (by simp)]
    have v := (hasDerivWithinAt_iff_tendsto_slope' (by simp : (0:ℝ) ∉ Ioi 0)).1 hg.hasDerivWithinAt
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le' v tendsto_const_nhds ?_ ?_ <;> filter_upwards [near, self_mem_nhdsWithin] with t hG (t0 : 0 < t)
    · simp only [slope_def_field, sub_zero, start, M]
      exact div_le_div_of_nonneg_right (by linarith [lower t hG]) t0.le
    · simp only [slope_def_field, sub_zero, M]
      rw [div_le_iff₀ t0]
      have := below _ hG; simp only at this; linarith
  · obtain ⟨hG, -, k⟩ := ceil_above (K := K) P ht hb' hs
    exact k.trans (below _ hG)

/-- **Theorem 14** of other_measures.rst, what follows: if that slope is below 0, every member with its offset in the first piece is below the best limit law. -/
theorem first_piece_below (P : Piece m 0 h t₀) (ht : FirstKnown d t₀) (hr : ∀ c, d.runs c = true → 0 < 1 + h * (d.age c - m)) {a₀ b₀ : ℝ} (hb : 0 < b₀) (best : ∀ a b, 0 < b → height K m d (a, b, 0) ≤ height K m d (a₀, b₀, 0))
    (R : Right m 0 K d σ τ a₀ b₀) {g : ℝ} (hg : HasDerivAt (fun t => held m 0 h K d σ τ (a₀, b₀, t)) g 0) (g0 : g < 0) {q : ℝ × ℝ × ℝ} (hq : 0 < q.2.1) (hs : q.2.2 ∈ Ioc 0 h) : height K m d q < height K m d (a₀, b₀, 0) := by
  have := (slope_holds P ht hr hb best R hg).2.2 q hq ⟨hs.1.le, hs.2⟩
  have a : 0 < along 0 h q.2.2 := div_pos (by simpa using hs.1) (sub_pos.2 P.order)
  have := mul_neg_of_neg_of_pos g0 (mul_pos hq a)
  linarith

end Surpyval.OtherMeasuresOffsetSlope

#print axioms Surpyval.OtherMeasuresOffsetSlope.slope_holds
#print axioms Surpyval.OtherMeasuresOffsetSlope.first_piece_below
