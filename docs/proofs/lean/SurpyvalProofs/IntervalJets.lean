import Mathlib

/-!
# A function of three variables with its slopes and second derivatives, in intervals

Interval arithmetic that the kernel of Lean can run, for Theorem 31 of `docs/proofs/counts.rst`. A number `x` is held by two whole numbers: `lo ≤ x 2^80 ≤ hi`, each step rounded outward. A `Jet` holds a value, its three slopes and its six second derivatives. `Ex` are expressions made of the variables, fractions, sums, products, `exp` and `log`; `jet e X` encloses one over a box `X`, and `jet_sound` says that it does.
-/

open Real Set Filter Topology

namespace Surpyval.IntervalJets

/-! ## Intervals -/

/-- `2^80`. -/
def S : ℤ := 1208925819614629174706176

lemma S_pos : (0 : ℝ) < (S : ℝ) := by unfold S; norm_num

structure I where
  lo : ℤ
  hi : ℤ

/-- The number is in the interval. -/
def I.Has (X : I) (x : ℝ) : Prop := (X.lo : ℝ) ≤ x * S ∧ x * S ≤ X.hi

/-- `a / n`, rounded up. -/
def up (a n : ℤ) : ℤ := -((-a) / n)

lemma le_up {a n : ℤ} (hn : 0 < n) : (a : ℝ) / n ≤ (up a n : ℝ) := by
  have h := Int.ediv_mul_le (-a) hn.ne'
  have n0 : (0 : ℝ) < n := by exact_mod_cast hn
  have h : (((-a) / n : ℤ) : ℝ) * n ≤ -a := by exact_mod_cast h
  rw [div_le_iff₀ n0]; unfold up; push_cast; linarith

lemma dn_le {a n : ℤ} (hn : 0 < n) : ((a / n : ℤ) : ℝ) ≤ (a : ℝ) / n := by
  have h := Int.ediv_mul_le a hn.ne'
  have n0 : (0 : ℝ) < n := by exact_mod_cast hn
  rw [le_div_iff₀ n0]; exact_mod_cast h

def I.add (X Y : I) : I := ⟨X.lo + Y.lo, X.hi + Y.hi⟩
def I.neg (X : I) : I := ⟨-X.hi, -X.lo⟩
def I.mul (X Y : I) : I := ⟨min (min (X.lo * Y.lo) (X.lo * Y.hi)) (min (X.hi * Y.lo) (X.hi * Y.hi)) / S, up (max (max (X.lo * Y.lo) (X.lo * Y.hi)) (max (X.hi * Y.lo) (X.hi * Y.hi))) S⟩
/-- Over a whole number `n > 0`. -/
def I.over (X : I) (n : ℤ) : I := ⟨X.lo / n, up X.hi n⟩
/-- The fraction `p / n`, `n > 0`. -/
def I.frac (p n : ℤ) : I := ⟨p * S / n, up (p * S) n⟩
/-- `1 / x`, for an interval above 0. -/
def I.inv (X : I) : I := ⟨S * S / X.hi, up (S * S) X.lo⟩

variable {X Y : I} {x y : ℝ}

lemma I.Has.add (hx : X.Has x) (hy : Y.Has y) : (X.add Y).Has (x + y) := by
  unfold I.Has I.add at *; push_cast; rw [add_mul]; exact ⟨add_le_add hx.1 hy.1, add_le_add hx.2 hy.2⟩

lemma I.Has.neg (hx : X.Has x) : X.neg.Has (-x) := by
  unfold I.Has I.neg at *; push_cast; rw [neg_mul]; exact ⟨neg_le_neg hx.2, neg_le_neg hx.1⟩

lemma mul_between {a b c d x y : ℝ} (hx : a ≤ x ∧ x ≤ b) (hy : c ≤ y ∧ y ≤ d) : min (min (a * c) (a * d)) (min (b * c) (b * d)) ≤ x * y ∧ x * y ≤ max (max (a * c) (a * d)) (max (b * c) (b * d)) := by
  have side : ∀ z : ℝ, min (z * c) (z * d) ≤ z * y ∧ z * y ≤ max (z * c) (z * d) := fun z => by
    rcases le_total 0 z with h | h
    · exact ⟨(min_le_left _ _).trans (mul_le_mul_of_nonneg_left hy.1 h), (mul_le_mul_of_nonneg_left hy.2 h).trans (le_max_right _ _)⟩
    · exact ⟨(min_le_right _ _).trans (mul_le_mul_of_nonpos_left hy.2 h), (mul_le_mul_of_nonpos_left hy.1 h).trans (le_max_left _ _)⟩
  rcases le_total 0 y with h | h
  · exact ⟨(min_le_left _ _).trans ((side a).1.trans (mul_le_mul_of_nonneg_right hx.1 h)), (mul_le_mul_of_nonneg_right hx.2 h).trans ((side b).2.trans (le_max_right _ _))⟩
  · exact ⟨(min_le_right _ _).trans ((side b).1.trans (mul_le_mul_of_nonpos_right hx.2 h)), (mul_le_mul_of_nonpos_right hx.1 h).trans ((side a).2.trans (le_max_left _ _))⟩

lemma S_int : (0 : ℤ) < S := by unfold S; norm_num

lemma I.Has.mul (hx : X.Has x) (hy : Y.Has y) : (X.mul Y).Has (x * y) := by
  have h := mul_between hx hy
  have e : x * y * S = x * S * (y * S) / S := by have := S_pos.ne'; field_simp
  unfold I.Has I.mul; rw [e]
  constructor
  · refine (dn_le S_int).trans (div_le_div_of_nonneg_right ?_ S_pos.le)
    push_cast; exact h.1
  · refine le_trans (div_le_div_of_nonneg_right ?_ S_pos.le) (le_up S_int)
    push_cast; exact h.2

lemma I.Has.over (hx : X.Has x) {n : ℤ} (hn : 0 < n) : (X.over n).Has (x / n) := by
  have n0 : (0 : ℝ) < n := by exact_mod_cast hn
  unfold I.Has I.over at *
  rw [show x / (n : ℝ) * S = x * S / n by ring]
  exact ⟨(dn_le hn).trans (div_le_div_of_nonneg_right hx.1 n0.le), (div_le_div_of_nonneg_right hx.2 n0.le).trans (le_up hn)⟩

lemma I.has_frac (p : ℤ) {n : ℤ} (hn : 0 < n) : (I.frac p n).Has ((p : ℝ) / n) := by
  unfold I.Has I.frac
  rw [show (p : ℝ) / n * S = ((p * S : ℤ) : ℝ) / n by push_cast; ring]
  exact ⟨dn_le hn, le_up hn⟩

lemma I.Has.pos (hx : X.Has x) (h : 0 < X.lo) : 0 < x := by
  have : (0 : ℝ) < X.lo := by exact_mod_cast h
  exact pos_of_mul_pos_left (this.trans_le hx.1) S_pos.le

lemma I.Has.inv (hx : X.Has x) (h : 0 < X.lo) : X.inv.Has x⁻¹ := by
  have x0 := hx.pos h
  have l0 : (0 : ℝ) < X.lo := by exact_mod_cast h
  have hh : 0 < X.hi := by have : (0 : ℝ) < X.hi := (l0.trans_le hx.1).trans_le hx.2; exact_mod_cast this
  have h0 : (0 : ℝ) < X.hi := by exact_mod_cast hh
  have s := S_pos
  unfold I.Has I.inv
  constructor
  · refine (dn_le hh).trans ?_
    push_cast; rw [div_le_iff₀ h0, inv_mul_eq_div, div_mul_eq_mul_div, le_div_iff₀ x0]; nlinarith [hx.2]
  · refine le_trans ?_ (le_up h)
    push_cast; rw [le_div_iff₀ l0, inv_mul_eq_div, div_mul_eq_mul_div, div_le_iff₀ x0]; nlinarith [hx.1]

/-! ## `exp` and `log` -/

/-- `y^m / m!`, and the sum of those before it. -/
def series (Y : I) : ℕ → I × I
  | 0 => (⟨S, S⟩, ⟨0, 0⟩)
  | m + 1 => match series Y m with
    | (t, s) => ((t.mul Y).over (m + 1), s.add t)

lemma series_has (hy : Y.Has y) (m : ℕ) : (series Y m).1.Has (y ^ m / m.factorial) ∧ (series Y m).2.Has (∑ i ∈ Finset.range m, y ^ i / i.factorial) := by
  induction m with
  | zero => simp [series, I.Has]
  | succ m ih =>
    have h := (ih.1.mul hy).over (n := (m : ℤ) + 1) (by positivity)
    refine ⟨?_, by rw [Finset.sum_range_succ]; exact ih.2.add ih.1⟩
    have e : y ^ (m + 1) / ((m + 1).factorial : ℝ) = y ^ m / (m.factorial : ℝ) * y / (((m : ℤ) + 1 : ℤ) : ℝ) := by
      rw [Nat.factorial_succ]; push_cast
      have := Nat.cast_ne_zero (R := ℝ).mpr m.factorial_ne_zero
      field_simp; ring
    rw [e]; exact h

def I.wide (X : I) (n : ℤ) : I := ⟨X.lo - n, X.hi + n⟩

def I.sq (X : I) : I := X.mul X

/-- `e^x`, by 22 terms at `x / 64`, squared six times. -/
def I.exp (X : I) : I := (((series (X.over 64) 22).2.wide 2000).sq.sq.sq).sq.sq.sq

/-- `|x / 64| ≤ 1`. -/
def I.small (X : I) : Bool := decide (-S ≤ (X.over 64).lo) && decide ((X.over 64).hi ≤ S)

lemma I.Has.exp (hx : X.Has x) (h : X.small = true) : X.exp.Has (Real.exp x) := by
  have hy : (X.over 64).Has (x / 64) := by simpa using hx.over (n := 64) (by norm_num)
  simp only [I.small, Bool.and_eq_true, decide_eq_true_eq] at h
  have h1 : (-S : ℝ) ≤ (X.over 64).lo := by exact_mod_cast h.1
  have h2 : ((X.over 64).hi : ℝ) ≤ S := by exact_mod_cast h.2
  have s := S_pos
  set y := x / 64 with hyd
  have b : |y| ≤ 1 := abs_le.mpr ⟨by have := h1.trans hy.1; nlinarith, by have := hy.2.trans h2; nlinarith⟩
  have t := Real.exp_bound b (n := 22) (by norm_num)
  have t2 : |Real.exp y - ∑ m ∈ Finset.range 22, y ^ m / m.factorial| * S ≤ 2000 := by
    have p : |y| ^ 22 ≤ 1 := pow_le_one₀ (abs_nonneg _) b
    have q : ((Nat.succ 22 : ℕ) : ℝ) / ((Nat.factorial 22 : ℕ) * (22 : ℕ)) * S ≤ 2000 := by unfold S; norm_num [Nat.factorial]
    have q0 : 0 ≤ ((Nat.succ 22 : ℕ) : ℝ) / ((Nat.factorial 22 : ℕ) * (22 : ℕ)) := by positivity
    calc _ ≤ |y| ^ 22 * (((Nat.succ 22 : ℕ) : ℝ) / ((Nat.factorial 22 : ℕ) * (22 : ℕ))) * S := mul_le_mul_of_nonneg_right t s.le
      _ ≤ 1 * (((Nat.succ 22 : ℕ) : ℝ) / ((Nat.factorial 22 : ℕ) * (22 : ℕ))) * S := by gcongr
      _ ≤ 2000 := by rw [one_mul]; exact q
  have base : ((series (X.over 64) 22).2.wide 2000).Has (Real.exp y) := by
    have hs := (series_has hy 22).2
    rw [← abs_of_pos s, ← abs_mul, sub_mul, abs_le] at t2
    unfold I.Has I.wide at *
    push_cast
    exact ⟨by linarith [hs.1, t2.1], by linarith [hs.2, t2.2]⟩
  have sq : ∀ {Z : I} {z : ℝ}, Z.Has (Real.exp z) → Z.sq.Has (Real.exp (2 * z)) := fun h => by
    rw [two_mul, Real.exp_add]; exact h.mul h
  have := sq (sq (sq (sq (sq (sq base)))))
  rwa [show 2 * (2 * (2 * (2 * (2 * (2 * y))))) = x by rw [hyd]; ring] at this

/-- `log x`, near a guess `c / 2^80` of it: `z = x e^(-c)` is near 1, and `1 - 1/z ≤ log z ≤ z - 1`. -/
def I.log (X : I) (c : ℤ) : I := match X.mul (I.exp ⟨-c, -c⟩) with
  | Z => ⟨c + S - up (S * S) Z.lo, c + Z.hi - S⟩

def I.logOk (X : I) (c : ℤ) : Bool := I.small ⟨-c, -c⟩ && decide (0 < (X.mul (I.exp ⟨-c, -c⟩)).lo)

lemma I.Has.log (hx : X.Has x) {c : ℤ} (h : X.logOk c = true) : 0 < x ∧ (X.log c).Has (Real.log x) := by
  simp only [I.logOk, Bool.and_eq_true, decide_eq_true_eq] at h
  have s := S_pos
  have hc : (⟨-c, -c⟩ : I).Has (-(c / S)) := by
    unfold I.Has; simp only; push_cast
    have : -((c : ℝ) / S) * S = -c := by field_simp
    rw [this]; exact ⟨le_rfl, le_rfl⟩
  have hz := hx.mul (hc.exp h.1)
  have z0 := hz.pos h.2
  have x0 : 0 < x := pos_of_mul_pos_left z0 (exp_pos _).le
  refine ⟨x0, ?_⟩
  set z := x * Real.exp (-(c / S))
  have e : Real.log x * S = c + Real.log z * S := by
    rw [Real.log_mul x0.ne' (exp_pos _).ne', Real.log_exp]; field_simp; ring
  have i := hz.inv h.2
  have l1 := Real.one_sub_inv_le_log_of_pos z0
  have l2 := Real.log_le_sub_one_of_pos z0
  unfold I.Has I.log at *
  simp only at *
  rw [e]; push_cast
  unfold I.inv at i
  simp only at i
  constructor
  · nlinarith [i.2]
  · nlinarith [hz.2]

/-! ## Jets -/

structure Jet where
  f : I
  g0 : I
  g1 : I
  g2 : I
  h00 : I
  h01 : I
  h02 : I
  h11 : I
  h12 : I
  h22 : I
  ok : Bool

/-- Points and directions. -/
abbrev V := ℝ × ℝ × ℝ

/-- `v` is in the value of the jet, and there are slopes and second derivatives in it with which `D1 d` and `D2 d` are the first and second derivatives along any `d`. -/
def Jet.Has (j : Jet) (v : ℝ) (D1 D2 : V → ℝ) : Prop := j.f.Has v ∧ ∃ g0 g1 g2 h00 h01 h02 h11 h12 h22 : ℝ, (j.g0.Has g0 ∧ j.g1.Has g1 ∧ j.g2.Has g2) ∧ (j.h00.Has h00 ∧ j.h01.Has h01 ∧ j.h02.Has h02 ∧ j.h11.Has h11 ∧ j.h12.Has h12 ∧ j.h22.Has h22) ∧
  (∀ d, D1 d = g0 * d.1 + g1 * d.2.1 + g2 * d.2.2) ∧ ∀ d, D2 d = h00 * (d.1 * d.1) + h11 * (d.2.1 * d.2.1) + h22 * (d.2.2 * d.2.2) + 2 * h01 * (d.1 * d.2.1) + 2 * h02 * (d.1 * d.2.2) + 2 * h12 * (d.2.1 * d.2.2)

def zero : I := ⟨0, 0⟩
def one : I := ⟨S, S⟩

lemma has_zero : zero.Has 0 := by unfold I.Has zero; simp
lemma has_one : one.Has 1 := by unfold I.Has one; simp

def Jet.add (a b : Jet) : Jet := ⟨a.f.add b.f, a.g0.add b.g0, a.g1.add b.g1, a.g2.add b.g2, a.h00.add b.h00, a.h01.add b.h01, a.h02.add b.h02, a.h11.add b.h11, a.h12.add b.h12, a.h22.add b.h22, a.ok && b.ok⟩

/-- `f h' + f' h + g_i g'_j + g_j g'_i`. -/
def mix (f f' h h' gi gj gi' gj' : I) : I := ((f.mul h').add (f'.mul h)).add ((gi.mul gj').add (gj.mul gi'))

def Jet.mul (a b : Jet) : Jet := ⟨a.f.mul b.f, (a.f.mul b.g0).add (b.f.mul a.g0), (a.f.mul b.g1).add (b.f.mul a.g1), (a.f.mul b.g2).add (b.f.mul a.g2),
  mix a.f b.f a.h00 b.h00 a.g0 a.g0 b.g0 b.g0, mix a.f b.f a.h01 b.h01 a.g0 a.g1 b.g0 b.g1, mix a.f b.f a.h02 b.h02 a.g0 a.g2 b.g0 b.g2,
  mix a.f b.f a.h11 b.h11 a.g1 a.g1 b.g1 b.g1, mix a.f b.f a.h12 b.h12 a.g1 a.g2 b.g1 b.g2, mix a.f b.f a.h22 b.h22 a.g2 a.g2 b.g2 b.g2, a.ok && b.ok⟩

/-- A function of `a` with the value `F` and the derivatives `D` and `E`. -/
def Jet.through (a : Jet) (F D E : I) (ok : Bool) : Jet := ⟨F, D.mul a.g0, D.mul a.g1, D.mul a.g2,
  (D.mul a.h00).add (E.mul (a.g0.mul a.g0)), (D.mul a.h01).add (E.mul (a.g0.mul a.g1)), (D.mul a.h02).add (E.mul (a.g0.mul a.g2)),
  (D.mul a.h11).add (E.mul (a.g1.mul a.g1)), (D.mul a.h12).add (E.mul (a.g1.mul a.g2)), (D.mul a.h22).add (E.mul (a.g2.mul a.g2)), a.ok && ok⟩

variable {a b : Jet} {v v' : ℝ} {D1 D2 D1' D2' : V → ℝ}

lemma Jet.Has.add (ha : a.Has v D1 D2) (hb : b.Has v' D1' D2') : (a.add b).Has (v + v') (fun d => D1 d + D1' d) fun d => D2 d + D2' d := by
  obtain ⟨f, g0, g1, g2, h00, h01, h02, h11, h12, h22, ⟨a0, a1, a2⟩, ⟨b00, b01, b02, b11, b12, b22⟩, e1, e2⟩ := ha
  obtain ⟨f', g0', g1', g2', h00', h01', h02', h11', h12', h22', ⟨a0', a1', a2'⟩, ⟨b00', b01', b02', b11', b12', b22'⟩, e1', e2'⟩ := hb
  exact ⟨f.add f', _, _, _, _, _, _, _, _, _, ⟨a0.add a0', a1.add a1', a2.add a2'⟩, ⟨b00.add b00', b01.add b01', b02.add b02', b11.add b11', b12.add b12', b22.add b22'⟩, fun d => by simp only; rw [e1, e1']; ring, fun d => by simp only; rw [e2, e2']; ring⟩

lemma Jet.Has.mul (ha : a.Has v D1 D2) (hb : b.Has v' D1' D2') : (a.mul b).Has (v * v') (fun d => D1 d * v' + v * D1' d) fun d => (D2 d * v' + D1 d * D1' d) + (D1 d * D1' d + v * D2' d) := by
  obtain ⟨f, g0, g1, g2, h00, h01, h02, h11, h12, h22, ⟨a0, a1, a2⟩, ⟨b00, b01, b02, b11, b12, b22⟩, e1, e2⟩ := ha
  obtain ⟨f', g0', g1', g2', h00', h01', h02', h11', h12', h22', ⟨a0', a1', a2'⟩, ⟨b00', b01', b02', b11', b12', b22'⟩, e1', e2'⟩ := hb
  have m : ∀ {H H' Gi Gj Gi' Gj' : I} {h h' gi gj gi' gj' : ℝ}, H.Has h → H'.Has h' → Gi.Has gi → Gj.Has gj → Gi'.Has gi' → Gj'.Has gj' → (mix a.f b.f H H' Gi Gj Gi' Gj').Has (v * h' + v' * h + (gi * gj' + gj * gi')) := fun h1 h2 h3 h4 h5 h6 => ((f.mul h2).add (f'.mul h1)).add ((h3.mul h6).add (h4.mul h5))
  exact ⟨f.mul f', _, _, _, _, _, _, _, _, _, ⟨(f.mul a0').add (f'.mul a0), (f.mul a1').add (f'.mul a1), (f.mul a2').add (f'.mul a2)⟩, ⟨m b00 b00' a0 a0 a0' a0', m b01 b01' a0 a1 a0' a1', m b02 b02' a0 a2 a0' a2', m b11 b11' a1 a1 a1' a1', m b12 b12' a1 a2 a1' a2', m b22 b22' a2 a2 a2' a2'⟩,
    fun d => by simp only; rw [e1, e1']; ring, fun d => by simp only; rw [e1, e1', e2, e2']; ring⟩

lemma Jet.Has.through (ha : a.Has v D1 D2) {F D E : I} {w p q : ℝ} (hF : F.Has w) (hD : D.Has p) (hE : E.Has q) (ok : Bool) : (a.through F D E ok).Has w (fun d => p * D1 d) fun d => q * D1 d * D1 d + p * D2 d := by
  obtain ⟨f, g0, g1, g2, h00, h01, h02, h11, h12, h22, ⟨a0, a1, a2⟩, ⟨b00, b01, b02, b11, b12, b22⟩, e1, e2⟩ := ha
  have m : ∀ {H Gi Gj : I} {h gi gj : ℝ}, H.Has h → Gi.Has gi → Gj.Has gj → ((D.mul H).add (E.mul (Gi.mul Gj))).Has (p * h + q * (gi * gj)) := fun h1 h2 h3 => (hD.mul h1).add (hE.mul (h2.mul h3))
  exact ⟨hF, _, _, _, _, _, _, _, _, _, ⟨hD.mul a0, hD.mul a1, hD.mul a2⟩, ⟨m b00 a0 a0, m b01 a0 a1, m b02 a0 a2, m b11 a1 a1, m b12 a1 a2, m b22 a2 a2⟩, fun d => by simp only; rw [e1]; ring, fun d => by simp only; rw [e1, e2]; ring⟩

/-! ## Expressions -/

/-- A function of the three variables. `log c e` has a guess `c / 2^80` of the value. -/
inductive Ex
  | x0
  | x1
  | x2
  | frac (p n : ℤ)
  | add (a b : Ex)
  | mul (a b : Ex)
  | exp (a : Ex)
  | log (c : ℤ) (a : Ex)

/-- The value. -/
noncomputable def Ex.val : Ex → V → ℝ
  | x0, x => x.1
  | x1, x => x.2.1
  | x2, x => x.2.2
  | frac p n, _ => p / n
  | add a b, x => a.val x + b.val x
  | mul a b, x => a.val x * b.val x
  | exp a, x => Real.exp (a.val x)
  | log _ a, x => Real.log (a.val x)

/-- The derivative along `d`. -/
noncomputable def Ex.d1 : Ex → V → V → ℝ
  | x0, _, d => d.1
  | x1, _, d => d.2.1
  | x2, _, d => d.2.2
  | frac _ _, _, _ => 0
  | add a b, x, d => a.d1 x d + b.d1 x d
  | mul a b, x, d => a.d1 x d * b.val x + a.val x * b.d1 x d
  | exp a, x, d => Real.exp (a.val x) * a.d1 x d
  | log _ a, x, d => (a.val x)⁻¹ * a.d1 x d

/-- The second one. -/
noncomputable def Ex.d2 : Ex → V → V → ℝ
  | x0, _, _ => 0
  | x1, _, _ => 0
  | x2, _, _ => 0
  | frac _ _, _, _ => 0
  | add a b, x, d => a.d2 x d + b.d2 x d
  | mul a b, x, d => (a.d2 x d * b.val x + a.d1 x d * b.d1 x d) + (a.d1 x d * b.d1 x d + a.val x * b.d2 x d)
  | exp a, x, d => Real.exp (a.val x) * a.d1 x d * a.d1 x d + Real.exp (a.val x) * a.d2 x d
  | log _ a, x, d => -((a.val x)⁻¹ * (a.val x)⁻¹) * a.d1 x d * a.d1 x d + (a.val x)⁻¹ * a.d2 x d

/-- Every log is of a number above 0. -/
def Ex.Fine : Ex → V → Prop
  | add a b, x => a.Fine x ∧ b.Fine x
  | mul a b, x => a.Fine x ∧ b.Fine x
  | exp a, x => a.Fine x
  | log _ a, x => a.Fine x ∧ 0 < a.val x
  | _, _ => True

/-- The enclosure over the box `X × Y × Z`. -/
def Ex.jet : Ex → I → I → I → Jet
  | x0, X, _, _ => ⟨X, one, zero, zero, zero, zero, zero, zero, zero, zero, true⟩
  | x1, _, Y, _ => ⟨Y, zero, one, zero, zero, zero, zero, zero, zero, zero, true⟩
  | x2, _, _, Z => ⟨Z, zero, zero, one, zero, zero, zero, zero, zero, zero, true⟩
  | frac p n, _, _, _ => ⟨I.frac p n, zero, zero, zero, zero, zero, zero, zero, zero, zero, decide (0 < n)⟩
  | add a b, X, Y, Z => (a.jet X Y Z).add (b.jet X Y Z)
  | mul a b, X, Y, Z => (a.jet X Y Z).mul (b.jet X Y Z)
  | exp a, X, Y, Z => match a.jet X Y Z with
    | j => match j.f.exp with
      | F => j.through F F F j.f.small
  | log c a, X, Y, Z => match a.jet X Y Z with
    | j => match j.f.inv with
      | D => j.through (j.f.log c) D (D.mul D).neg (decide (0 < j.f.lo) && j.f.logOk c)

/-- **The enclosure holds** at every point of the box. -/
theorem jet_sound (e : Ex) {X Y Z : I} {x : V} (hx : X.Has x.1) (hy : Y.Has x.2.1) (hz : Z.Has x.2.2) (h : (e.jet X Y Z).ok = true) : e.Fine x ∧ (e.jet X Y Z).Has (e.val x) (e.d1 x) (e.d2 x) := by
  have o := has_one
  have z := has_zero
  induction e with
  | x0 => exact ⟨trivial, hx, 1, 0, 0, 0, 0, 0, 0, 0, 0, ⟨o, z, z⟩, ⟨z, z, z, z, z, z⟩, fun d => by simp [Ex.d1], fun d => by simp [Ex.d2]⟩
  | x1 => exact ⟨trivial, hy, 0, 1, 0, 0, 0, 0, 0, 0, 0, ⟨z, o, z⟩, ⟨z, z, z, z, z, z⟩, fun d => by simp [Ex.d1], fun d => by simp [Ex.d2]⟩
  | x2 => exact ⟨trivial, hz, 0, 0, 1, 0, 0, 0, 0, 0, 0, ⟨z, z, o⟩, ⟨z, z, z, z, z, z⟩, fun d => by simp [Ex.d1], fun d => by simp [Ex.d2]⟩
  | frac p n =>
    have hn : 0 < n := by simpa [Ex.jet] using h
    exact ⟨trivial, I.has_frac p hn, 0, 0, 0, 0, 0, 0, 0, 0, 0, ⟨z, z, z⟩, ⟨z, z, z, z, z, z⟩, fun d => by simp [Ex.d1], fun d => by simp [Ex.d2]⟩
  | add a b iha ihb =>
    simp only [Ex.jet, Jet.add, Bool.and_eq_true] at h
    have ha := iha h.1; have hb := ihb h.2
    exact ⟨⟨ha.1, hb.1⟩, ha.2.add hb.2⟩
  | mul a b iha ihb =>
    simp only [Ex.jet, Jet.mul, Bool.and_eq_true] at h
    have ha := iha h.1; have hb := ihb h.2
    exact ⟨⟨ha.1, hb.1⟩, ha.2.mul hb.2⟩
  | exp a ih =>
    simp only [Ex.jet, Jet.through, Bool.and_eq_true] at h
    have ha := ih h.1
    have hF := ha.2.1.exp h.2
    exact ⟨ha.1, ha.2.through hF hF hF _⟩
  | log c a ih =>
    simp only [Ex.jet, Jet.through, Bool.and_eq_true, decide_eq_true_eq] at h
    have ha := ih h.1
    have hF := ha.2.1.log h.2.2
    have hD := ha.2.1.inv h.2.1
    exact ⟨⟨ha.1, hF.1⟩, ha.2.through hF.2 hD (hD.mul hD).neg _⟩

/-- `d1` and `d2` are the derivatives along a line. -/
lemma line_deriv (e : Ex) (p d : V) (t : ℝ) (h : e.Fine (p + t • d)) : HasDerivAt (fun t : ℝ => e.val (p + t • d)) (e.d1 (p + t • d) d) t ∧ HasDerivAt (fun t : ℝ => e.d1 (p + t • d) d) (e.d2 (p + t • d) d) t := by
  have lin : ∀ a b : ℝ, HasDerivAt (fun t : ℝ => a + t * b) b t := fun a b => by simpa using ((hasDerivAt_id t).mul_const b).const_add a
  induction e with
  | x0 => exact ⟨lin _ _, hasDerivAt_const _ _⟩
  | x1 => exact ⟨lin _ _, hasDerivAt_const _ _⟩
  | x2 => exact ⟨lin _ _, hasDerivAt_const _ _⟩
  | frac p n => exact ⟨hasDerivAt_const _ _, hasDerivAt_const _ _⟩
  | add a b iha ihb => exact ⟨(iha h.1).1.add (ihb h.2).1, (iha h.1).2.add (ihb h.2).2⟩
  | mul a b iha ihb =>
    obtain ⟨a1, a2⟩ := iha h.1
    obtain ⟨b1, b2⟩ := ihb h.2
    exact ⟨a1.mul b1, (a2.mul b1).add (a1.mul b2)⟩
  | exp a ih =>
    obtain ⟨a1, a2⟩ := ih h
    exact ⟨a1.exp, a1.exp.mul a2⟩
  | log c a ih =>
    obtain ⟨a1, a2⟩ := ih h.1
    have n := h.2.ne'
    refine ⟨(a1.log n).congr_deriv (by simp only [Ex.d1]; rw [div_eq_inv_mul]), ((a1.inv n).mul a2).congr_deriv ?_⟩
    simp only [Ex.d2, Pi.inv_apply]; field_simp

/-- The value is continuous where the logs are fine. -/
lemma val_continuous (e : Ex) {K : Set V} (h : ∀ x ∈ K, e.Fine x) : ContinuousOn e.val K := by
  induction e with
  | x0 => exact continuous_fst.continuousOn
  | x1 => exact (continuous_fst.comp continuous_snd).continuousOn
  | x2 => exact (continuous_snd.comp continuous_snd).continuousOn
  | frac p n => exact continuousOn_const
  | add a b iha ihb => exact (iha fun x hx => (h x hx).1).add (ihb fun x hx => (h x hx).2)
  | mul a b iha ihb => exact (iha fun x hx => (h x hx).1).mul (ihb fun x hx => (h x hx).2)
  | exp a ih => exact continuous_exp.comp_continuousOn (ih h)
  | log c a ih => exact (ih fun x hx => (h x hx).1).log fun x hx => (h x hx).2.ne'

end Surpyval.IntervalJets

#print axioms Surpyval.IntervalJets.jet_sound
