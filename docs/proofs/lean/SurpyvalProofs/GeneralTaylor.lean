import SurpyvalProofs.GeneralIntervals

/-!
# First-order Taylor forms for the kernel

A number that depends on up to three numbers `η` between -1 and 1 is kept as a centre, a slope in each `η` and a radius, all whole numbers over `2 ^ 40`: `Near η x X` says that `X` is within the radius of the
centre and the slopes. The rules are algebra. As the error of a product is of the second order, far fewer boxes are needed than with intervals.
Everything is written with `Nat.add`, `Nat.mul`, `Nat.sub`, `Nat.div` and `Nat.shiftRight`, which the kernel does fast.
-/

set_option linter.unusedVariables false

namespace Surpyval.GeneralTaylor

open GeneralIntervals

/-- Centre, three slopes (each as a difference of two whole numbers) and radius, over `2 ^ 40`. -/
structure Ta where
  cp : ℕ
  cm : ℕ
  ap : ℕ
  am : ℕ
  bp : ℕ
  bm : ℕ
  dp : ℕ
  dm : ℕ
  r : ℕ

/-- The three numbers. -/
structure Eta where
  a : ℝ
  b : ℝ
  d : ℝ
  ha : |a| ≤ 1
  hb : |b| ≤ 1
  hd : |d| ≤ 1

noncomputable section

abbrev SS : ℝ := 2 ^ 40

def cen (x : Ta) : ℝ := (x.cp : ℝ) - x.cm

def slo (η : Eta) (x : Ta) : ℝ := ((x.ap : ℝ) - x.am) * η.a + ((x.bp : ℝ) - x.bm) * η.b + ((x.dp : ℝ) - x.dm) * η.d

/-- `X` is within the radius of the centre and the slopes. -/
def Near (η : Eta) (x : Ta) (X : ℝ) : Prop := |X * SS - (cen x + slo η x)| ≤ x.r

/-- The size of the slopes. -/
def len (x : Ta) : ℕ := Ta.rec (fun _ _ ap am bp bm dp dm _ => Nat.add (Nat.add (Nat.add ap am) (Nat.add bp bm)) (Nat.add dp dm)) x

lemma len_eq (x : Ta) : ((len x : ℕ) : ℝ) = x.ap + x.am + (x.bp + x.bm) + (x.dp + x.dm) := by
  obtain ⟨_, _, ap, am, bp, bm, dp, dm, _⟩ := x
  show ((ap + am + (bp + bm) + (dp + dm) : ℕ) : ℝ) = _
  push_cast; ring

lemma part_le (p m : ℕ) {h : ℝ} (hh : |h| ≤ 1) : |((p : ℝ) - m) * h| ≤ p + m := by
  rw [abs_mul]
  have h1 : |(p : ℝ) - m| ≤ p + m := by
    rw [abs_le]; constructor <;> linarith [Nat.cast_nonneg (α := ℝ) p, Nat.cast_nonneg (α := ℝ) m]
  calc _ ≤ ((p : ℝ) + m) * 1 := mul_le_mul h1 hh (abs_nonneg _) (by positivity)
    _ = _ := mul_one _

lemma slo_le (η : Eta) (x : Ta) : |slo η x| ≤ len x := by
  rw [len_eq]
  have h1 := part_le x.ap x.am η.ha
  have h2 := part_le x.bp x.bm η.hb
  have h3 := part_le x.dp x.dm η.hd
  unfold slo
  exact (abs_add_three _ _ _).trans (by linarith)

lemma cen_le (x : Ta) : |cen x| ≤ x.cp + x.cm := by
  have := part_le x.cp x.cm (h := 1) (by simp)
  rwa [mul_one] at this

/-! ### Sums -/

def add (x y : Ta) : Ta := Ta.rec (fun cp cm ap am bp bm dp dm r => Ta.rec (fun cp' cm' ap' am' bp' bm' dp' dm' r' =>
  Ta.mk (Nat.sub (Nat.add cp cp') (Nat.add cm cm')) (Nat.sub (Nat.add cm cm') (Nat.add cp cp'))
    (Nat.sub (Nat.add ap ap') (Nat.add am am')) (Nat.sub (Nat.add am am') (Nat.add ap ap'))
    (Nat.sub (Nat.add bp bp') (Nat.add bm bm')) (Nat.sub (Nat.add bm bm') (Nat.add bp bp'))
    (Nat.sub (Nat.add dp dp') (Nat.add dm dm')) (Nat.sub (Nat.add dm dm') (Nat.add dp dp')) (Nat.add r r')) y) x

lemma cast_diff (a b : ℕ) : ((a - b : ℕ) : ℝ) - ((b - a : ℕ) : ℝ) = (a : ℝ) - b := by
  rcases le_total a b with h | h
  · rw [Nat.sub_eq_zero_of_le h, Nat.cast_sub h]; simp
  · rw [Nat.sub_eq_zero_of_le h, Nat.cast_sub h]; simp

lemma diff_sum (p q m n : ℕ) : ((Nat.sub (Nat.add p q) (Nat.add m n) : ℕ) : ℝ) - (Nat.sub (Nat.add m n) (Nat.add p q) : ℕ) = ((p : ℝ) - m) + ((q : ℝ) - n) := by
  have := cast_diff (p + q) (m + n)
  simp only [Nat.sub_eq, Nat.add_eq]; rw [this]; push_cast; ring

theorem Near.add {η : Eta} {x y : Ta} {X Y : ℝ} (hx : Near η x X) (hy : Near η y Y) : Near η (add x y) (X + Y) := by
  obtain ⟨cp, cm, ap, am, bp, bm, dp, dm, r⟩ := x
  obtain ⟨cp', cm', ap', am', bp', bm', dp', dm', r'⟩ := y
  unfold Near cen slo at *
  simp only [GeneralTaylor.add] at *
  rw [diff_sum, diff_sum, diff_sum, diff_sum]
  have : ((Nat.add r r' : ℕ) : ℝ) = r + r' := by simp only [Nat.add_eq]; push_cast; ring
  rw [this]
  have h := (abs_add_le _ _).trans (add_le_add hx hy)
  refine le_trans (le_of_eq ?_) h
  congr 1; ring

def neg (x : Ta) : Ta := Ta.rec (fun cp cm ap am bp bm dp dm r => Ta.mk cm cp am ap bm bp dm dp r) x

theorem Near.neg {η : Eta} {x : Ta} {X : ℝ} (hx : Near η x X) : Near η (neg x) (-X) := by
  obtain ⟨cp, cm, ap, am, bp, bm, dp, dm, r⟩ := x
  unfold Near cen slo at *
  simp only [GeneralTaylor.neg] at *
  rw [← abs_neg]
  refine le_trans (le_of_eq ?_) hx
  congr 1; ring

def sub (x y : Ta) : Ta := add x (neg y)

theorem Near.sub {η : Eta} {x y : Ta} {X Y : ℝ} (hx : Near η x X) (hy : Near η y Y) : Near η (sub x y) (X - Y) := by
  rw [sub_eq_add_neg]; exact hx.add hy.neg

/-! ### Numbers and variables -/

/-- A number within `r` of `(p - m) / 2 ^ 40`. -/
def num (p m r : ℕ) : Ta := Ta.mk p m 0 0 0 0 0 0 r

theorem near_num {p m r : ℕ} {X : ℝ} (h : |X * SS - ((p : ℝ) - m)| ≤ r) (η : Eta) : Near η (num p m r) X := by
  unfold Near cen slo num; simpa using h

/-- More room. -/
def wid (x : Ta) (e : ℕ) : Ta := Ta.rec (fun cp cm ap am bp bm dp dm r => Ta.mk cp cm ap am bp bm dp dm (Nat.add r e)) x

theorem Near.wid {η : Eta} {x : Ta} {X Y : ℝ} {e : ℕ} (hx : Near η x X) (h : |Y - X| * SS ≤ e) : Near η (wid x e) Y := by
  obtain ⟨cp, cm, ap, am, bp, bm, dp, dm, r⟩ := x
  unfold Near cen slo at *
  simp only [GeneralTaylor.wid] at *
  have : ((Nat.add r e : ℕ) : ℝ) = r + e := by simp only [Nat.add_eq]; push_cast; ring
  rw [this]
  have h2 : |(Y - X) * SS| ≤ e := by rwa [abs_mul, abs_of_pos (by positivity : (0 : ℝ) < SS)]
  have := (abs_add_le _ _).trans (add_le_add hx h2)
  refine le_trans (le_of_eq ?_) this
  congr 1; ring

/-! ### Products -/

def mP (p m q n : ℕ) : ℕ := Nat.add (Nat.mul p q) (Nat.mul m n)
def mM (p m q n : ℕ) : ℕ := Nat.add (Nat.mul p n) (Nat.mul m q)

/-- A difference over `2 ^ 80`, rounded to one over `2 ^ 40`. -/
def rnd {α : Type} (f : ℕ → ℕ → α) (a b : ℕ) : α := f (Nat.shiftRight (Nat.sub a b) 40) (Nat.shiftRight (Nat.sub b a) 40)

lemma rnd_le (a b : ℕ) : |((Nat.shiftRight (Nat.sub a b) 40 : ℕ) : ℝ) - (Nat.shiftRight (Nat.sub b a) 40 : ℕ) - ((a : ℝ) - b) / SS| ≤ 1 := by
  have key : ∀ n : ℕ, |((Nat.shiftRight n 40 : ℕ) : ℝ) - (n : ℝ) / SS| ≤ 1 := fun n => by
    have h1 := shift_le 40 n
    have h2 := le_shift 40 n
    have hS : (0 : ℝ) < SS := by positivity
    rw [Nat.cast_succ] at h2
    rw [abs_le]; constructor
    · have : (n : ℝ) / SS ≤ (Nat.shiftRight n 40 : ℕ) + 1 := by rw [div_le_iff₀ hS]; exact h2
      linarith
    · have : ((Nat.shiftRight n 40 : ℕ) : ℝ) ≤ (n : ℝ) / SS := by rw [le_div_iff₀ hS]; exact h1
      linarith
  have z : ((Nat.shiftRight 0 40 : ℕ) : ℝ) = 0 := by norm_num [Nat.shiftRight_eq_div_pow]
  simp only [Nat.sub_eq]
  rcases le_total a b with h | h
  · rw [Nat.sub_eq_zero_of_le h, z]
    have := key (b - a)
    rw [Nat.cast_sub h] at this
    rw [← abs_neg]; refine le_trans (le_of_eq ?_) this; congr 1; ring
  · rw [Nat.sub_eq_zero_of_le h, z]
    have := key (a - b)
    rw [Nat.cast_sub h] at this
    refine le_trans (le_of_eq ?_) this; congr 1; ring

def mul (x y : Ta) : Ta := Ta.rec (fun cp cm ap am bp bm dp dm r => Ta.rec (fun cp' cm' ap' am' bp' bm' dp' dm' r' =>
  (fun L L' =>
  rnd (fun c1 c2 => rnd (fun a1 a2 => rnd (fun b1 b2 => rnd (fun d1 d2 => Ta.mk c1 c2 a1 a2 b1 b2 d1 d2
     (Nat.add 5 (Nat.shiftRight (Nat.add (Nat.mul r (Nat.add (Nat.add cp' cm') (Nat.add L' r'))) (Nat.add (Nat.mul (Nat.add cp cm) r') (Nat.mul L (Nat.add L' r')))) 40)))
     (Nat.add (mP cp cm dp' dm') (mP cp' cm' dp dm)) (Nat.add (mM cp cm dp' dm') (mM cp' cm' dp dm)))
     (Nat.add (mP cp cm bp' bm') (mP cp' cm' bp bm)) (Nat.add (mM cp cm bp' bm') (mM cp' cm' bp bm)))
     (Nat.add (mP cp cm ap' am') (mP cp' cm' ap am)) (Nat.add (mM cp cm ap' am') (mM cp' cm' ap am)))
     (mP cp cm cp' cm') (mM cp cm cp' cm'))
   (Nat.add (Nat.add (Nat.add ap am) (Nat.add bp bm)) (Nat.add dp dm)) (Nat.add (Nat.add (Nat.add ap' am') (Nat.add bp' bm')) (Nat.add dp' dm'))) y) x

lemma mPM (p m q n : ℕ) : ((mP p m q n : ℕ) : ℝ) - (mM p m q n : ℕ) = ((p : ℝ) - m) * ((q : ℝ) - n) := by
  unfold mP mM; simp only [Nat.add_eq, Nat.mul_eq]; push_cast; ring

lemma mPM2 (p m q n p' m' q' n' : ℕ) : ((Nat.add (mP p m q n) (mP p' m' q' n') : ℕ) : ℝ) - (Nat.add (mM p m q n) (mM p' m' q' n') : ℕ) =
    ((p : ℝ) - m) * ((q : ℝ) - n) + ((p' : ℝ) - m') * ((q' : ℝ) - n') := by
  rw [← mPM, ← mPM]; simp only [Nat.add_eq]; push_cast; ring

theorem Near.mul {η : Eta} {x y : Ta} {X Y : ℝ} (hx : Near η x X) (hy : Near η y Y) : Near η (mul x y) (X * Y) := by
  have sx := slo_le η x; have sy := slo_le η y
  have cx := cen_le x; have cy := cen_le y
  rw [len_eq] at sx sy
  obtain ⟨cp, cm, ap, am, bp, bm, dp, dm, r⟩ := x
  obtain ⟨cp', cm', ap', am', bp', bm', dp', dm', r'⟩ := y
  unfold Near at *
  have hS : (0 : ℝ) < SS := by positivity
  simp only [GeneralTaylor.mul, rnd]
  have e0 := rnd_le (mP cp cm cp' cm') (mM cp cm cp' cm')
  have ea := rnd_le (Nat.add (mP cp cm ap' am') (mP cp' cm' ap am)) (Nat.add (mM cp cm ap' am') (mM cp' cm' ap am))
  have eb := rnd_le (Nat.add (mP cp cm bp' bm') (mP cp' cm' bp bm)) (Nat.add (mM cp cm bp' bm') (mM cp' cm' bp bm))
  have ed := rnd_le (Nat.add (mP cp cm dp' dm') (mP cp' cm' dp dm)) (Nat.add (mM cp cm dp' dm') (mM cp' cm' dp dm))
  rw [mPM] at e0; rw [mPM2] at ea eb ed
  set R : ℕ := Nat.add (Nat.mul r (Nat.add (Nat.add cp' cm') (Nat.add (Nat.add (Nat.add (Nat.add ap' am') (Nat.add bp' bm')) (Nat.add dp' dm')) r')))
    (Nat.add (Nat.mul (Nat.add cp cm) r') (Nat.mul (Nat.add (Nat.add (Nat.add ap am) (Nat.add bp bm)) (Nat.add dp dm))
      (Nat.add (Nat.add (Nat.add (Nat.add ap' am') (Nat.add bp' bm')) (Nat.add dp' dm')) r'))) with hR
  have eR := le_shift 40 R
  have Rv : (R : ℝ) = r * (cp' + cm' + (ap' + am' + (bp' + bm') + (dp' + dm') + r')) + ((cp + cm) * r' + (ap + am + (bp + bm) + (dp + dm)) * (ap' + am' + (bp' + bm') + (dp' + dm') + r')) := by
    rw [hR]; simp only [Nat.add_eq, Nat.mul_eq]; push_cast; ring
  unfold cen slo at *
  simp only at *
  have ha := η.ha; have hb := η.hb; have hd := η.hd
  generalize η.a = a at *
  generalize η.b = b at *
  generalize η.d = d at *
  generalize ((Nat.shiftRight (Nat.sub (mP cp cm cp' cm') (mM cp cm cp' cm')) 40 : ℕ) : ℝ) - _ = C at *
  generalize ((Nat.shiftRight (Nat.sub (Nat.add (mP cp cm ap' am') (mP cp' cm' ap am)) (Nat.add (mM cp cm ap' am') (mM cp' cm' ap am))) 40 : ℕ) : ℝ) - _ = A at *
  generalize ((Nat.shiftRight (Nat.sub (Nat.add (mP cp cm bp' bm') (mP cp' cm' bp bm)) (Nat.add (mM cp cm bp' bm') (mM cp' cm' bp bm))) 40 : ℕ) : ℝ) - _ = B at *
  generalize ((Nat.shiftRight (Nat.sub (Nat.add (mP cp cm dp' dm') (mP cp' cm' dp dm)) (Nat.add (mM cp cm dp' dm') (mM cp' cm' dp dm))) 40 : ℕ) : ℝ) - _ = D at *
  -- the slopes' parts
  set c := (cp : ℝ) - cm
  set c' := (cp' : ℝ) - cm'
  set s := ((ap : ℝ) - am) * a + ((bp : ℝ) - bm) * b + ((dp : ℝ) - dm) * d with hs
  set s' := ((ap' : ℝ) - am') * a + ((bp' : ℝ) - bm') * b + ((dp' : ℝ) - dm') * d with hs'
  set ρ := X * SS - (c + s) with hρ
  set ρ' := Y * SS - (c' + s') with hρ'
  have l1 : ∀ {u v h : ℝ}, |u - v| ≤ 1 → |h| ≤ 1 → |v * h - u * h| ≤ 1 := fun {u v h} h1 h2 => by
    rw [← sub_mul, abs_mul, abs_sub_comm]; calc _ ≤ 1 * 1 := mul_le_mul h1 h2 (abs_nonneg _) zero_le_one
      _ = 1 := one_mul 1
  have ta := l1 ea ha
  have tb := l1 eb hb
  have td := l1 ed hd
  -- what is left out
  have q : |(ρ * (c' + s') + (c + s) * ρ' + ρ * ρ' + s * s') / SS| ≤ (R : ℝ) / SS := by
    rw [abs_div, abs_of_pos hS]
    refine div_le_div_of_nonneg_right ?_ hS.le
    have b1 : |ρ * (c' + s')| ≤ r * (cp' + cm' + (ap' + am' + (bp' + bm') + (dp' + dm'))) := by
      rw [abs_mul]; exact mul_le_mul hx ((abs_add_le _ _).trans (add_le_add cy sy)) (abs_nonneg _) (by positivity)
    have b2 : |(c + s) * ρ'| ≤ (cp + cm + (ap + am + (bp + bm) + (dp + dm))) * r' := by
      rw [abs_mul]; exact mul_le_mul ((abs_add_le _ _).trans (add_le_add cx sx)) hy (abs_nonneg _) (by positivity)
    have b3 : |ρ * ρ'| ≤ r * r' := by rw [abs_mul]; exact mul_le_mul hx hy (abs_nonneg _) (by positivity)
    have b4 : |s * s'| ≤ (ap + am + (bp + bm) + (dp + dm)) * (ap' + am' + (bp' + bm') + (dp' + dm')) := by
      rw [abs_mul]; exact mul_le_mul sx sy (abs_nonneg _) (by positivity)
    have := (abs_add_le (ρ * (c' + s') + (c + s) * ρ' + ρ * ρ') (s * s')).trans (add_le_add ((abs_add_three _ _ _).trans (add_le_add (add_le_add b1 b2) b3)) b4)
    refine this.trans (le_of_eq ?_)
    rw [Rv]; ring
  have eR2 : (R : ℝ) / SS ≤ (Nat.shiftRight R 40 : ℕ) + 1 := by
    rw [div_le_iff₀ hS]; rw [Nat.cast_succ] at eR; exact eR
  have fin : ((Nat.add 5 (Nat.shiftRight R 40) : ℕ) : ℝ) = 5 + (Nat.shiftRight R 40 : ℕ) := by simp only [Nat.add_eq]; push_cast; ring
  rw [fin]
  have id : X * Y * SS - (C + (A * a + B * b + D * d)) = (c * c' / SS - C) + ((c * ((ap' : ℝ) - am') + c' * ((ap : ℝ) - am)) / SS * a - A * a)
      + ((c * ((bp' : ℝ) - bm') + c' * ((bp : ℝ) - bm)) / SS * b - B * b) + ((c * ((dp' : ℝ) - dm') + c' * ((dp : ℝ) - dm)) / SS * d - D * d)
      + (ρ * (c' + s') + (c + s) * ρ' + ρ * ρ' + s * s') / SS := by
    have hX : X = (ρ + (c + s)) / SS := by rw [hρ]; field_simp; ring
    have hY : Y = (ρ' + (c' + s')) / SS := by rw [hρ']; field_simp; ring
    rw [hX, hY, hs, hs']; field_simp; ring
  rw [id]
  rw [abs_sub_comm] at e0
  have t := (abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add ((abs_add_three _ _ _).trans (add_le_add (add_le_add e0 ta) tb)) td)) q)
  linarith

/-! ### What a check says -/

/-- The least value is above 0. -/
def pos (x : Ta) : Bool := Ta.rec (fun cp cm ap am bp bm dp dm r => Nat.ble (Nat.succ (Nat.add cm (Nat.add r (Nat.add (Nat.add (Nat.add ap am) (Nat.add bp bm)) (Nat.add dp dm))))) cp) x

theorem Near.pos {η : Eta} {x : Ta} {X : ℝ} (hx : Near η x X) (h : pos x = true) : 0 < X := by
  have sx := slo_le η x
  rw [len_eq] at sx
  obtain ⟨cp, cm, ap, am, bp, bm, dp, dm, r⟩ := x
  have h' : cm + (r + (ap + am + (bp + bm) + (dp + dm))) < cp := Nat.le_of_ble_eq_true h
  have h2 : (cm : ℝ) + (r + (ap + am + (bp + bm) + (dp + dm))) < cp := by exact_mod_cast h'
  unfold Near cen at hx
  simp only at hx sx
  have h3 := abs_le.mp hx; have h4 := abs_le.mp sx
  have : 0 < X * SS := by linarith [h3.1, h4.1]
  exact pos_of_mul_pos_left this (by positivity)

/-! ### Divisions, roots and exponentials: with what follows as an argument, as they can fail -/

/-- A bound of the size. -/
def mag (x : Ta) : ℕ := Ta.rec (fun cp cm ap am bp bm dp dm r => Nat.add (Nat.add cp cm) (Nat.add (Nat.add (Nat.add (Nat.add ap am) (Nat.add bp bm)) (Nat.add dp dm)) r)) x

theorem Near.mag {η : Eta} {x : Ta} {X : ℝ} (hx : Near η x X) : |X| * SS ≤ mag x := by
  have sx := slo_le η x; have cx := cen_le x
  rw [len_eq] at sx
  obtain ⟨cp, cm, ap, am, bp, bm, dp, dm, r⟩ := x
  have e : ((GeneralTaylor.mag ⟨cp, cm, ap, am, bp, bm, dp, dm, r⟩ : ℕ) : ℝ) = cp + cm + (ap + am + (bp + bm) + (dp + dm) + r) := by
    show ((cp + cm + (ap + am + (bp + bm) + (dp + dm) + r) : ℕ) : ℝ) = _
    push_cast; ring
  rw [e]
  unfold Near at hx
  simp only at hx sx cx
  have hS : (0 : ℝ) < SS := by positivity
  rw [← abs_of_pos hS, ← abs_mul]
  have := (abs_add_three (X * SS - (cen ⟨cp, cm, ap, am, bp, bm, dp, dm, r⟩ + slo η ⟨cp, cm, ap, am, bp, bm, dp, dm, r⟩)) (cen ⟨cp, cm, ap, am, bp, bm, dp, dm, r⟩) (slo η ⟨cp, cm, ap, am, bp, bm, dp, dm, r⟩)).trans
    (add_le_add (add_le_add hx cx) sx)
  rw [show X * SS - (cen ⟨cp, cm, ap, am, bp, bm, dp, dm, r⟩ + slo η ⟨cp, cm, ap, am, bp, bm, dp, dm, r⟩) + cen ⟨cp, cm, ap, am, bp, bm, dp, dm, r⟩ + slo η ⟨cp, cm, ap, am, bp, bm, dp, dm, r⟩ = X * SS by ring] at this
  linarith

/-- The least value, if it is above 0. -/
def low (x : Ta) : ℕ := Ta.rec (fun cp cm ap am bp bm dp dm r => Nat.sub cp (Nat.add cm (Nat.add r (Nat.add (Nat.add (Nat.add ap am) (Nat.add bp bm)) (Nat.add dp dm))))) x

theorem Near.low {η : Eta} {x : Ta} {X : ℝ} (hx : Near η x X) (h : 0 < low x) : ((low x : ℕ) : ℝ) ≤ X * SS := by
  have sx := slo_le η x
  rw [len_eq] at sx
  obtain ⟨cp, cm, ap, am, bp, bm, dp, dm, r⟩ := x
  have h' : 0 < cp - (cm + (r + (ap + am + (bp + bm) + (dp + dm)))) := h
  have e : ((GeneralTaylor.low ⟨cp, cm, ap, am, bp, bm, dp, dm, r⟩ : ℕ) : ℝ) = cp - (cm + (r + (ap + am + (bp + bm) + (dp + dm)))) := by
    show ((cp - (cm + (r + (ap + am + (bp + bm) + (dp + dm)))) : ℕ) : ℝ) = _
    rw [Nat.cast_sub (by omega)]; push_cast; ring
  rw [e]
  unfold Near cen at hx
  simp only at hx sx
  have h3 := abs_le.mp hx; have h4 := abs_le.mp sx
  linarith [h3.1, h4.1]

/-- A whole number, computed before it is used. -/
def frc (n : ℕ) (k : ℕ → Bool) : Bool := Nat.rec (k 0) (fun m _ => k (Nat.succ m)) n

lemma frc_eq (n : ℕ) (k : ℕ → Bool) : frc n k = k n := by cases n <;> rfl

/-- `n > 0`, and then `k n`. -/
def frcPos (n : ℕ) (k : ℕ → Bool) : Bool := Nat.rec false (fun m _ => k (Nat.succ m)) n

lemma frcPos_true {n : ℕ} {k : ℕ → Bool} (h : frcPos n k = true) : 0 < n ∧ k n = true := by
  cases n with
  | zero => exact absurd h (by simp [frcPos])
  | succ n => exact ⟨Nat.succ_pos n, h⟩

def frcTa (x : Ta) (k : Ta → Bool) : Bool := Ta.rec (fun cp cm ap am bp bm dp dm r => frc cp fun cp => frc cm fun cm => frc ap fun ap => frc am fun am => frc bp fun bp => frc bm fun bm =>
  frc dp fun dp => frc dm fun dm => frc r fun r => k (Ta.mk cp cm ap am bp bm dp dm r)) x

lemma frcTa_eq (x : Ta) (k : Ta → Bool) : frcTa x k = k x := by
  obtain ⟨cp, cm, ap, am, bp, bm, dp, dm, r⟩ := x
  simp only [frcTa, frc_eq]

/-- `1 / X = w (2 - w X) + (1 - w X)² / X`, with `w` near `1 / X`. -/
def inv (x : Ta) (k : Ta → Bool) : Bool :=
  frcPos (low x) fun lo => frc (Nat.div (Nat.pow 2 80) (Ta.rec (fun cp _ _ _ _ _ _ _ _ => cp) x)) fun w =>
    frcTa (mul (num w 0 0) x) fun q => frc (mag (sub (num (Nat.pow 2 40) 0 0) q)) fun D =>
      frcTa (wid (mul (num w 0 0) (sub (num (Nat.pow 2 41) 0 0) q)) (Nat.succ (Nat.div (Nat.mul D D) lo))) k

lemma near_nat (n : ℕ) {X : ℝ} (h : X * SS = n) (η : Eta) : Near η (num n 0 0) X := near_num (by rw [h]; simp) η

theorem inv_spec {η : Eta} {x : Ta} {X : ℝ} (hx : Near η x X) {k : Ta → Bool} (h : inv x k = true) : 0 < X ∧ ∃ y, Near η y (1 / X) ∧ k y = true := by
  have hS : (0 : ℝ) < SS := by positivity
  obtain ⟨h0, h⟩ := frcPos_true h
  simp only [frc_eq, frcTa_eq] at h
  have lo := hx.low h0
  have hlo : (0 : ℝ) < (low x : ℕ) := by exact_mod_cast h0
  have hX : 0 < X := pos_of_mul_pos_left (lt_of_lt_of_le hlo lo) hS.le
  refine ⟨hX, _, ?_, h⟩
  generalize Nat.div (Nat.pow 2 80) _ = w
  set W : ℝ := (w : ℝ) / SS with hW
  have nw : Near η (num w 0 0) W := near_nat w (by rw [hW]; field_simp) η
  have q := nw.mul hx
  have one : Near η (num (Nat.pow 2 40) 0 0) 1 := near_nat _ (by show 1 * SS = ((2 ^ 40 : ℕ) : ℝ); push_cast; ring) η
  have two : Near η (num (Nat.pow 2 41) 0 0) 2 := near_nat _ (by show 2 * SS = ((2 ^ 41 : ℕ) : ℝ); push_cast; norm_num) η
  have dv := (one.sub q).mag
  refine (nw.mul (two.sub q)).wid ?_
  set D : ℕ := mag (sub (num (Nat.pow 2 40) 0 0) (mul (num w 0 0) x)) with hD
  have e : 1 / X - W * (2 - W * X) = (1 - W * X) ^ 2 / X := by field_simp; ring
  rw [e, abs_of_nonneg (by positivity)]
  have hdiv := (Nat.lt_mul_div_succ (D * D) h0).le
  have hd2 : (D : ℝ) * D ≤ (low x : ℕ) * ((Nat.div (Nat.mul D D) (low x) : ℕ) + 1) := by
    have : D * D ≤ low x * (Nat.div (Nat.mul D D) (low x) + 1) := hdiv
    exact_mod_cast this
  rw [Nat.cast_succ]
  have sq : (1 - W * X) ^ 2 * SS ^ 2 ≤ D * D := by
    have h1 : (|1 - W * X| * SS) * (|1 - W * X| * SS) ≤ D * D := mul_le_mul dv dv (by positivity) (by positivity)
    calc _ = (|1 - W * X| * SS) * (|1 - W * X| * SS) := by rw [← sq_abs (1 - W * X)]; ring
      _ ≤ _ := h1
  rw [div_mul_eq_mul_div, div_le_iff₀ hX]
  refine le_of_mul_le_mul_right ?_ hS
  calc (1 - W * X) ^ 2 * SS * SS = (1 - W * X) ^ 2 * SS ^ 2 := by ring
    _ ≤ (D : ℝ) * D := sq
    _ ≤ ((low x : ℕ) : ℝ) * ((Nat.div (Nat.mul D D) (low x) : ℕ) + 1) := hd2
    _ ≤ (X * SS) * ((Nat.div (Nat.mul D D) (low x) : ℕ) + 1) := mul_le_mul_of_nonneg_right lo (by positivity)
    _ = _ := by ring

/-- One step of Newton for a root of `c`, over `2 ^ 40`. -/
def rootStep (c w : ℕ) : ℕ := Nat.div (Nat.add w (Nat.div (Nat.mul c (Nat.pow 2 40)) w)) 2

/-- `√X = (X + w²) / (2 w) - (√X - w)² / (2 w)`, with `w` near `√X`. -/
def root (x : Ta) (k : Ta → Bool) : Bool :=
  (fun c => frcPos (rootStep c (rootStep c (rootStep c (rootStep c (rootStep c (rootStep c (Nat.pow 2 40))))))) fun w =>
    frc (mag (sub x (num (Nat.shiftRight (Nat.mul w w) 40) 0 1))) fun M => frc (Nat.succ (Nat.div (Nat.mul M (Nat.pow 2 40)) w)) fun q =>
      frcTa (wid (add (mul (num (Nat.div (Nat.pow 2 80) (Nat.mul 2 w)) 0 1) x) (num (Nat.div w 2) 0 1)) (Nat.succ (Nat.div (Nat.mul q q) (Nat.mul 2 w)))) k)
    (Ta.rec (fun cp _ _ _ _ _ _ _ _ => cp) x)

lemma div_near {a b : ℕ} (hb : 0 < b) : |(a : ℝ) / b - ((Nat.div a b : ℕ) : ℝ)| ≤ 1 := by
  have hb' : (0 : ℝ) < b := by exact_mod_cast hb
  have h1 : ((Nat.div a b : ℕ) : ℝ) ≤ (a : ℝ) / b := Nat.cast_div_le
  have h2 : (a : ℝ) / b ≤ (Nat.div a b : ℕ) + 1 := by
    rw [div_le_iff₀ hb']
    have : a ≤ b * (Nat.div a b + 1) := (Nat.lt_mul_div_succ a hb).le
    calc (a : ℝ) ≤ b * ((Nat.div a b : ℕ) + 1) := by exact_mod_cast this
      _ = _ := by ring
  rw [abs_le]; constructor <;> linarith

theorem root_spec {η : Eta} {x : Ta} {X : ℝ} (hx : Near η x X) (h0 : 0 ≤ X) {k : Ta → Bool} (h : root x k = true) : ∃ y, Near η y √X ∧ k y = true := by
  have hS : (0 : ℝ) < SS := by positivity
  unfold root at h
  beta_reduce at h
  obtain ⟨hw, h⟩ := frcPos_true h
  simp only [frc_eq, frcTa_eq] at h
  refine ⟨_, ?_, h⟩
  revert hw
  generalize rootStep _ _ = w
  intro hw
  have hw' : (0 : ℝ) < w := by exact_mod_cast hw
  set W : ℝ := (w : ℝ) / SS with hW
  have hWp : 0 < W := by positivity
  have n1 : Near η (num (Nat.shiftRight (Nat.mul w w) 40) 0 1) (W ^ 2) := by
    refine near_num ?_ η
    have h1 := shift_le 40 (Nat.mul w w); have h2 := le_shift 40 (Nat.mul w w)
    have hm : ((Nat.mul w w : ℕ) : ℝ) = w * w := by simp only [Nat.mul_eq]; push_cast; ring
    rw [hm] at h1 h2; rw [Nat.cast_succ] at h2
    have e : W ^ 2 * SS = (w : ℝ) * w / SS := by rw [hW]; field_simp
    rw [e, Nat.cast_zero, sub_zero, Nat.cast_one, abs_le]
    constructor
    · have : ((Nat.shiftRight (Nat.mul w w) 40 : ℕ) : ℝ) ≤ (w : ℝ) * w / SS := by rw [le_div_iff₀ hS]; exact h1
      linarith
    · have : (w : ℝ) * w / SS ≤ (Nat.shiftRight (Nat.mul w w) 40 : ℕ) + 1 := by rw [div_le_iff₀ hS]; exact h2
      linarith
  have M := (hx.sub n1).mag
  have n2 : Near η (num (Nat.div (Nat.pow 2 80) (Nat.mul 2 w)) 0 1) (1 / (2 * W)) := by
    refine near_num ?_ η
    have := div_near (a := 2 ^ 80) (b := 2 * w) (by omega)
    have e : 1 / (2 * W) * SS = ((2 ^ 80 : ℕ) : ℝ) / ((2 * w : ℕ) : ℝ) := by rw [hW]; push_cast; field_simp; norm_num
    rw [e, Nat.cast_zero, sub_zero, Nat.cast_one]; exact this
  have n3 : Near η (num (Nat.div w 2) 0 1) (W / 2) := by
    refine near_num ?_ η
    have := div_near (a := w) (b := 2) two_pos
    have e : W / 2 * SS = (w : ℝ) / ((2 : ℕ) : ℝ) := by rw [hW]; push_cast; field_simp
    rw [e, Nat.cast_zero, sub_zero, Nat.cast_one]; exact this
  refine ((n2.mul hx).add n3).wid ?_
  set m : ℕ := mag (sub x (num (Nat.shiftRight (Nat.mul w w) 40) 0 1)) with hm
  set q : ℕ := Nat.succ (Nat.div (Nat.mul m (Nat.pow 2 40)) w) with hq
  have r2 := Real.mul_self_sqrt h0
  have r0 := Real.sqrt_nonneg X
  have e : √X - (1 / (2 * W) * X + W / 2) = -((√X - W) ^ 2 / (2 * W)) := by
    have : X = √X * √X := r2.symm
    rw [show 1 / (2 * W) * X = 1 / (2 * W) * (√X * √X) by rw [r2]]; field_simp; ring
  rw [e, abs_neg, abs_of_nonneg (by positivity)]
  have near : |√X - W| * SS ≤ q := by
    have h1 : |√X - W| * W ≤ |X - W ^ 2| := by
      have : X - W ^ 2 = (√X - W) * (√X + W) := by nlinarith
      rw [this, abs_mul, abs_of_nonneg (by linarith : 0 ≤ √X + W)]
      exact mul_le_mul_of_nonneg_left (by linarith) (abs_nonneg _)
    have h2 : m * 2 ^ 40 ≤ w * q := (Nat.lt_mul_div_succ (m * 2 ^ 40) hw).le
    have h3 : (m : ℝ) * SS ≤ w * q := by
      have h := (Nat.cast_le (α := ℝ)).mpr h2
      have e : ((m * 2 ^ 40 : ℕ) : ℝ) = (m : ℝ) * SS := by rw [Nat.cast_mul]; norm_num
      rw [e, Nat.cast_mul] at h; exact h
    have h4 : |√X - W| * SS * w ≤ q * w := by
      calc |√X - W| * SS * w = (|√X - W| * W) * SS * SS := by rw [hW]; field_simp
        _ ≤ |X - W ^ 2| * SS * SS := by gcongr
        _ ≤ m * SS := by gcongr
        _ ≤ _ := by linarith
    exact le_of_mul_le_mul_right h4 hw'
  have h5 : (√X - W) ^ 2 * SS ^ 2 ≤ q * q := by
    have := mul_le_mul near near (by positivity) (by positivity)
    calc _ = (|√X - W| * SS) * (|√X - W| * SS) := by rw [← sq_abs (√X - W)]; ring
      _ ≤ _ := this
  have h6 : (q : ℝ) * q ≤ (2 * w) * ((Nat.div (Nat.mul q q) (Nat.mul 2 w) : ℕ) + 1) := by
    have : q * q ≤ (2 * w) * (Nat.div (Nat.mul q q) (Nat.mul 2 w) + 1) := (Nat.lt_mul_div_succ (q * q) (by omega : 0 < 2 * w)).le
    exact_mod_cast this
  rw [Nat.cast_succ, div_mul_eq_mul_div, div_le_iff₀ (by positivity)]
  refine le_of_mul_le_mul_right ?_ hS
  calc (√X - W) ^ 2 * SS * SS = (√X - W) ^ 2 * SS ^ 2 := by ring
    _ ≤ _ := h5.trans h6
    _ = _ := by rw [hW]; field_simp

/-! ### `e^(-Y)`, `(1 - e^(-Y)) / Y`, `2 (e^(-Y) - 1 + Y) / Y²` -/

lemma exp_two {x : ℝ} (hx : |x| ≤ 1) : |Real.exp x - 1 - x| ≤ 3 / 4 * x ^ 2 := by
  have h := Real.exp_bound hx (n := 2) two_pos
  norm_num [Finset.sum_range_succ] at h
  rw [show Real.exp x - 1 - x = Real.exp x - (1 + x) by ring]
  linarith

/-- What `g j` changes by, to the first order. -/
theorem g_near (j : ℕ) (y : ℝ) {D : ℝ} (hy : 0 ≤ y) (hD : |D| ≤ 1) :
    |g (j + 1) (y + D) - (g (j + 1) y - D * (g (j + 1) y - ((j + 1 : ℝ) / (j + 2)) * g (j + 2) y))| ≤ 3 / 4 * D ^ 2 * (2 / ((j + 2) * (j + 3))) := by
  open MeasureTheory intervalIntegral in
  have hc : ∀ f : ℝ → ℝ, Continuous f → IntervalIntegrable f volume 0 1 := fun f h => h.intervalIntegrable _ _
  have e2 : ((j + 1 : ℝ) / (j + 2)) * g (j + 2) y = ∫ s in (0 : ℝ)..1, ((j : ℝ) + 1) * s ^ (j + 1) * Real.exp (-(y * (1 - s))) := by
    rw [show j + 2 = (j + 1) + 1 by ring, g_succ, ← intervalIntegral.integral_const_mul]
    refine intervalIntegral.integral_congr fun s _ => ?_
    push_cast; field_simp; ring
  rw [e2, g_succ, g_succ]
  rw [← intervalIntegral.integral_sub (hc _ (by fun_prop)) (hc _ (by fun_prop)), ← intervalIntegral.integral_const_mul, ← intervalIntegral.integral_sub (hc _ (by fun_prop)) (hc _ (by fun_prop)),
    ← intervalIntegral.integral_sub (hc _ (by fun_prop)) (hc _ (by fun_prop))]
  have b : ∀ s ∈ Set.uIoc (0 : ℝ) 1, ‖((j : ℝ) + 1) * s ^ j * Real.exp (-((y + D) * (1 - s))) - (((j : ℝ) + 1) * s ^ j * Real.exp (-(y * (1 - s))) -
      D * (((j : ℝ) + 1) * s ^ j * Real.exp (-(y * (1 - s))) - ((j : ℝ) + 1) * s ^ (j + 1) * Real.exp (-(y * (1 - s)))))‖ ≤ ((j : ℝ) + 1) * (3 / 4 * D ^ 2) * (s ^ j * (1 - s) ^ 2) := by
    intro s hs
    rw [Set.uIoc_of_le zero_le_one] at hs
    have h0 := hs.1.le; have h1 : 0 ≤ 1 - s := by linarith [hs.2]
    have e : ((j : ℝ) + 1) * s ^ j * Real.exp (-((y + D) * (1 - s))) - (((j : ℝ) + 1) * s ^ j * Real.exp (-(y * (1 - s))) -
      D * (((j : ℝ) + 1) * s ^ j * Real.exp (-(y * (1 - s))) - ((j : ℝ) + 1) * s ^ (j + 1) * Real.exp (-(y * (1 - s))))) =
        ((j : ℝ) + 1) * s ^ j * Real.exp (-(y * (1 - s))) * (Real.exp (-(D * (1 - s))) - 1 - -(D * (1 - s))) := by
      rw [show -((y + D) * (1 - s)) = -(y * (1 - s)) + -(D * (1 - s)) by ring, Real.exp_add]; ring
    rw [e, Real.norm_eq_abs, abs_mul, abs_of_nonneg (by positivity)]
    have small : |-(D * (1 - s))| ≤ 1 := by
      rw [abs_neg, abs_mul, abs_of_nonneg h1]
      calc |D| * (1 - s) ≤ 1 * 1 := mul_le_mul hD (by linarith) h1 zero_le_one
        _ = 1 := one_mul 1
    have q := exp_two small
    have ex : Real.exp (-(y * (1 - s))) ≤ 1 := Real.exp_le_one_iff.mpr (by have := mul_nonneg hy h1; linarith)
    calc _ ≤ ((j : ℝ) + 1) * s ^ j * 1 * (3 / 4 * (-(D * (1 - s))) ^ 2) := by gcongr
      _ = _ := by ring
  rw [Set.uIoc_of_le zero_le_one] at b
  have t := intervalIntegral.norm_integral_le_of_norm_le (μ := MeasureTheory.volume) zero_le_one (Filter.Eventually.of_forall b) (hc _ (by fun_prop))
  rw [Real.norm_eq_abs] at t
  refine t.trans (le_of_eq ?_)
  have e : (fun s : ℝ => ((j : ℝ) + 1) * (3 / 4 * D ^ 2) * (s ^ j * (1 - s) ^ 2)) = fun s => ((j : ℝ) + 1) * (3 / 4 * D ^ 2) * (s ^ j - 2 * s ^ (j + 1) + s ^ (j + 2)) := by funext s; ring
  rw [e, intervalIntegral.integral_const_mul, intervalIntegral.integral_add (hc _ (by fun_prop)) (hc _ (by fun_prop)), intervalIntegral.integral_sub (hc _ (by fun_prop)) (hc _ (by fun_prop)),
    intervalIntegral.integral_const_mul, integral_pow, integral_pow, integral_pow]
  push_cast; simp; field_simp; ring

theorem g0_near (y : ℝ) {D : ℝ} (hD : |D| ≤ 1) : |g 0 (y + D) - (g 0 y - D * g 0 y)| ≤ 3 / 4 * D ^ 2 * g 0 y := by
  rw [g_zero, g_zero]
  have e : Real.exp (-(y + D)) - (Real.exp (-y) - D * Real.exp (-y)) = Real.exp (-y) * (Real.exp (-D) - 1 - -D) := by
    rw [show -(y + D) = -y + -D by ring, Real.exp_add]; ring
  have q := exp_two (x := -D) (by rwa [abs_neg])
  rw [e, abs_mul, abs_of_pos (Real.exp_pos _)]
  calc _ ≤ Real.exp (-y) * (3 / 4 * (-D) ^ 2) := mul_le_mul_of_nonneg_left q (Real.exp_pos _).le
    _ = _ := by ring

/-- From `y` to `2 y`. -/
theorem g_three_double (y : ℝ) : g 3 (2 * y) = (3 * (g 2 y * (1 + g 1 y)) + 2 * g 3 y) / 8 := by
  rcases eq_or_ne y 0 with rfl | hy
  · have h1 := g_step 1 0; have h2 := g_step 2 0; have h3 := g_step 3 0; simp at h1 h2 h3; simp [h1, h2, h3]; norm_num
  · have a := g_step 2 y; have b := g_step 2 (2 * y); have c := g_two_double y
    have d := g_step 1 y; have e := g_step 0 y
    push_cast at a b d e
    have h : y * (g 3 (2 * y) - (3 * (g 2 y * (1 + g 1 y)) + 2 * g 3 y) / 8) = 0 := by
      have a' : y * g 3 y = 3 * (1 - g 2 y) := by linarith
      have b' : 2 * y * g 3 (2 * y) = 3 * (1 - g 2 (2 * y)) := by linarith
      have d' : y * g 2 y = 2 * (1 - g 1 y) := by linarith
      have e' : g 0 y = 1 - y * g 1 y := by linarith
      rw [c] at b'
      linear_combination b' / 2 - a' / 4 - (3 / 8) * (1 + g 1 y) * d'
    rcases mul_eq_zero.mp h with h | h
    · exact absurd h hy
    · linarith

/-- Four doublings, over `2 ^ 44`, of bounds of `g 0`, ..., `g 3`; then over `2 ^ 40`. -/
def dbL (n : ℕ) (k : ℕ → ℕ → ℕ → ℕ → Bool) : ℕ → ℕ → ℕ → ℕ → Bool :=
  Nat.rec (fun u v w q => k (Nat.shiftRight u 4) (Nat.shiftRight v 4) (Nat.shiftRight w 4) (Nat.shiftRight q 4))
    (fun _ ih u v w q => frc (Nat.shiftRight (Nat.mul u u) 44) fun u' => frc (Nat.div (Nat.shiftRight (Nat.mul v (Nat.add (Nat.pow 2 44) u)) 44) 2) fun v' =>
      frc (Nat.div (Nat.add (Nat.shiftRight (Nat.mul v v) 44) w) 2) fun w' =>
      frc (Nat.div (Nat.add (Nat.mul 3 (Nat.shiftRight (Nat.mul w (Nat.add (Nat.pow 2 44) v)) 44)) (Nat.mul 2 q)) 8) fun q' => ih u' v' w' q') n

def dbH (n : ℕ) (k : ℕ → ℕ → ℕ → ℕ → Bool) : ℕ → ℕ → ℕ → ℕ → Bool :=
  Nat.rec (fun u v w q => k (Nat.succ (Nat.shiftRight u 4)) (Nat.succ (Nat.shiftRight v 4)) (Nat.succ (Nat.shiftRight w 4)) (Nat.succ (Nat.shiftRight q 4)))
    (fun _ ih u v w q => frc (Nat.succ (Nat.shiftRight (Nat.mul u u) 44)) fun u' => frc (Nat.succ (Nat.div (Nat.succ (Nat.shiftRight (Nat.mul v (Nat.add (Nat.pow 2 44) u)) 44)) 2)) fun v' =>
      frc (Nat.succ (Nat.div (Nat.add (Nat.succ (Nat.shiftRight (Nat.mul v v) 44)) w) 2)) fun w' =>
      frc (Nat.succ (Nat.div (Nat.add (Nat.mul 3 (Nat.succ (Nat.shiftRight (Nat.mul w (Nat.add (Nat.pow 2 44) v)) 44))) (Nat.mul 2 q)) 8)) fun q' => ih u' v' w' q') n

lemma _root_.Surpyval.GeneralIntervals.Lo.shift4 {a : ℕ} {X : ℝ} (h : Lo 44 a X) : Lo 40 (Nat.shiftRight a 4) X := by
  have := shift_le 4 a
  unfold Lo at *
  have h2 : X * 2 ^ 44 = (X * 2 ^ 40) * 2 ^ 4 := by ring
  rw [h2] at h
  exact le_of_mul_le_mul_right (this.trans h) (by positivity)

lemma _root_.Surpyval.GeneralIntervals.Hi.shift4 {a : ℕ} {X : ℝ} (h : Hi 44 a X) : Hi 40 (Nat.succ (Nat.shiftRight a 4)) X := by
  have := le_shift 4 a
  unfold Hi at *
  have h2 : X * 2 ^ 44 = (X * 2 ^ 40) * 2 ^ 4 := by ring
  rw [h2] at h
  exact le_of_mul_le_mul_right (h.trans this) (by positivity)

lemma _root_.Surpyval.GeneralIntervals.Lo.timesNat {p a : ℕ} {X : ℝ} (n : ℕ) (h : Lo p a X) : Lo p (Nat.mul n a) (n * X) := by
  simp only [Lo, Nat.mul_eq] at *; push_cast
  rw [mul_assoc]; exact mul_le_mul_of_nonneg_left h (Nat.cast_nonneg n)

lemma _root_.Surpyval.GeneralIntervals.Hi.timesNat {p a : ℕ} {X : ℝ} (n : ℕ) (h : Hi p a X) : Hi p (Nat.mul n a) (n * X) := by
  simp only [Hi, Nat.mul_eq] at *; push_cast
  rw [mul_assoc]; exact mul_le_mul_of_nonneg_left h (Nat.cast_nonneg n)

lemma dbL_succ (n : ℕ) (k : ℕ → ℕ → ℕ → ℕ → Bool) (u v w q : ℕ) : dbL (n + 1) k u v w q = dbL n k (Nat.shiftRight (Nat.mul u u) 44)
    (Nat.div (Nat.shiftRight (Nat.mul v (Nat.add (Nat.pow 2 44) u)) 44) 2) (Nat.div (Nat.add (Nat.shiftRight (Nat.mul v v) 44) w) 2)
    (Nat.div (Nat.add (Nat.mul 3 (Nat.shiftRight (Nat.mul w (Nat.add (Nat.pow 2 44) v)) 44)) (Nat.mul 2 q)) 8) := by
  conv_lhs => unfold dbL
  dsimp only
  rw [frc_eq, frc_eq, frc_eq, frc_eq]; rfl

lemma dbH_succ (n : ℕ) (k : ℕ → ℕ → ℕ → ℕ → Bool) (u v w q : ℕ) : dbH (n + 1) k u v w q = dbH n k (Nat.succ (Nat.shiftRight (Nat.mul u u) 44))
    (Nat.succ (Nat.div (Nat.succ (Nat.shiftRight (Nat.mul v (Nat.add (Nat.pow 2 44) u)) 44)) 2)) (Nat.succ (Nat.div (Nat.add (Nat.succ (Nat.shiftRight (Nat.mul v v) 44)) w) 2))
    (Nat.succ (Nat.div (Nat.add (Nat.mul 3 (Nat.succ (Nat.shiftRight (Nat.mul w (Nat.add (Nat.pow 2 44) v)) 44))) (Nat.mul 2 q)) 8)) := by
  conv_lhs => unfold dbH
  dsimp only
  rw [frc_eq, frc_eq, frc_eq, frc_eq]; rfl

lemma dbL_spec (n : ℕ) (k : ℕ → ℕ → ℕ → ℕ → Bool) : ∀ {u v w q : ℕ} {y : ℝ}, Lo 44 u (g 0 y) → Lo 44 v (g 1 y) → Lo 44 w (g 2 y) → Lo 44 q (g 3 y) → dbL n k u v w q = true →
    ∃ u' v' w' q', Lo 40 u' (g 0 (2 ^ n * y)) ∧ Lo 40 v' (g 1 (2 ^ n * y)) ∧ Lo 40 w' (g 2 (2 ^ n * y)) ∧ Lo 40 q' (g 3 (2 ^ n * y)) ∧ k u' v' w' q' = true := by
  induction n with
  | zero => intro u v w q y hu hv hw hq h; exact ⟨_, _, _, _, by simpa using hu.shift4, by simpa using hv.shift4, by simpa using hw.shift4, by simpa using hq.shift4, h⟩
  | succ n ih =>
    intro u v w q y hu hv hw hq h
    have e : (2 : ℝ) ^ (n + 1) * y = 2 ^ n * (2 * y) := by ring
    rw [e]
    rw [dbL_succ] at h
    refine ih (y := 2 * y) ?_ ?_ ?_ ?_ h
    · rw [g_zero_double]; exact hu.mul hu (g_nonneg _ _)
    · rw [g_one_double]; exact (hv.mul ((lo_one 44).add hu) (g_nonneg _ _)).divNat two_pos
    · rw [g_two_double]; exact ((hv.mul hv (g_nonneg _ _)).add hw).divNat two_pos
    · rw [g_three_double]
      exact (((hw.mul ((lo_one 44).add hv) (g_nonneg _ _)).timesNat 3).add (hq.timesNat 2)).divNat (by norm_num : 0 < 8)

lemma dbH_spec (n : ℕ) (k : ℕ → ℕ → ℕ → ℕ → Bool) : ∀ {u v w q : ℕ} {y : ℝ}, Hi 44 u (g 0 y) → Hi 44 v (g 1 y) → Hi 44 w (g 2 y) → Hi 44 q (g 3 y) → dbH n k u v w q = true →
    ∃ u' v' w' q', Hi 40 u' (g 0 (2 ^ n * y)) ∧ Hi 40 v' (g 1 (2 ^ n * y)) ∧ Hi 40 w' (g 2 (2 ^ n * y)) ∧ Hi 40 q' (g 3 (2 ^ n * y)) ∧ k u' v' w' q' = true := by
  induction n with
  | zero => intro u v w q y hu hv hw hq h; exact ⟨_, _, _, _, by simpa using hu.shift4, by simpa using hv.shift4, by simpa using hw.shift4, by simpa using hq.shift4, h⟩
  | succ n ih =>
    intro u v w q y hu hv hw hq h
    have e : (2 : ℝ) ^ (n + 1) * y = 2 ^ n * (2 * y) := by ring
    rw [e]
    rw [dbH_succ] at h
    have p0 := g_nonneg 0 y; have p1 := g_nonneg 1 y
    refine ih (y := 2 * y) ?_ ?_ ?_ ?_ h
    · rw [g_zero_double]; exact hu.mul hu (g_nonneg _ _)
    · rw [g_one_double]; exact (hv.mul ((hi_one 44).add hu) (by linarith)).divNat two_pos
    · rw [g_two_double]; exact ((hv.mul hv (g_nonneg _ _)).add hw).divNat two_pos
    · rw [g_three_double]
      exact (((hw.mul ((hi_one 44).add hv) (by linarith)).timesNat 3).add (hq.timesNat 2)).divNat (by norm_num : 0 < 8)

/-- A number between two bounds. -/
def btw (l h : ℕ) : Ta := num (Nat.div (Nat.add l h) 2) 0 (Nat.succ (Nat.sub h l))

lemma near_btw {l h : ℕ} {X : ℝ} (hl : Lo 40 l X) (hh : Hi 40 h X) (η : Eta) : Near η (btw l h) X := by
  refine near_num ?_ η
  unfold Lo at hl; unfold Hi at hh
  have lh : l ≤ h := by exact_mod_cast hl.trans hh
  have e1 : ((Nat.succ (Nat.sub h l) : ℕ) : ℝ) = h - l + 1 := by simp only [Nat.sub_eq, Nat.cast_succ]; rw [Nat.cast_sub lh]
  have m := div_near (a := l + h) (b := 2) two_pos
  have m' : |((l : ℝ) + h) / 2 - ((Nat.div (Nat.add l h) 2 : ℕ) : ℝ)| ≤ 1 := by simpa using m
  rw [e1, Nat.cast_zero, sub_zero]
  have lh' : (l : ℝ) ≤ h := by exact_mod_cast lh
  have := abs_le.mp m'
  rw [abs_le]; constructor <;> linarith [this.1, this.2]

/-- `g 0`, `g 1`, `g 2` at `Y`, whose centre is not below 0 and whose slopes and radius are at most 1. -/
def gs (y : Ta) (k : Ta → Ta → Ta → Bool) : Bool :=
  (fun a => frc (mag (sub y (num a 0 0))) fun D => cond (Nat.ble D (Nat.pow 2 40)) (
    dbL 4 (fun l0 l1 l2 l3 => dbH 4 (fun h0 h1 h2 h3 => frcTa (sub y (num a 0 0)) fun d =>
      frc (Nat.succ (Nat.shiftRight (Nat.mul D D) 40)) fun e =>
      frcTa (btw l0 h0) fun g0 => frcTa (btw l1 h1) fun g1 => frcTa (btw l2 h2) fun g2 => frcTa (btw l3 h3) fun g3 =>
        frcTa (wid (sub g0 (mul d g0)) (Nat.succ (Nat.shiftRight (Nat.mul e h0) 40))) fun G0 => frcTa (wid (sub g1 (mul d (sub g1 (mul (num (Nat.pow 2 39) 0 0) g2)))) (Nat.succ (Nat.div e 4))) fun G1 =>
          frcTa (wid (sub g2 (mul d (sub g2 (mul (num 733007751850 0 1) g3)))) (Nat.succ (Nat.div e 8))) fun G2 => k G0 G1 G2)
      (gb 44 a 7 true 0) (gb 44 a 7 true 1) (gb 44 a 7 true 2) (gb 44 a 7 true 3))
      (gb 44 a 7 false 0) (gb 44 a 7 false 1) (gb 44 a 7 false 2) (gb 44 a 7 false 3)) false)
    (Ta.rec (fun cp _ _ _ _ _ _ _ _ => cp) y)

theorem gs_spec {η : Eta} {y : Ta} {Y : ℝ} (hy : Near η y Y) {k : Ta → Ta → Ta → Bool} (h : gs y k = true) :
    ∃ x0 x1 x2, Near η x0 (g 0 Y) ∧ Near η x1 (g 1 Y) ∧ Near η x2 (g 2 Y) ∧ k x0 x1 x2 = true := by
  have hS : (0 : ℝ) < SS := by positivity
  unfold gs at h
  beta_reduce at h
  revert h
  generalize (Ta.rec (fun cp _ _ _ _ _ _ _ _ => cp) y : ℕ) = a
  intro h
  rw [frc_eq] at h
  cases hD : Nat.ble (mag (sub y (num a 0 0))) (Nat.pow 2 40) with
  | false => rw [hD] at h; exact absurd h (by simp)
  | true =>
    rw [hD] at h
    rw [Bool.cond_true] at h
    set c : ℝ := (a : ℝ) / SS with hc
    have c0 : 0 ≤ c := by positivity
    have na : Near η (num a 0 0) c := near_nat a (by rw [hc]; field_simp) η
    have nd := hy.sub na
    have hyc : (c / 2 ^ 4) * 2 ^ 44 = a := by rw [hc]; field_simp
    have b := gb_spec hyc 7
    have ec : (2 : ℝ) ^ 4 * (c / 2 ^ 4) = c := by ring
    obtain ⟨l0, l1, l2, l3, L0, L1, L2, L3, h⟩ := dbL_spec 4 _ (b 0).2 (b 1).2 (b 2).2 (b 3).2 h
    obtain ⟨h0, h1, h2, h3, H0, H1, H2, H3, h⟩ := dbH_spec 4 _ (b 0).1 (b 1).1 (b 2).1 (b 3).1 h
    rw [ec] at L0 L1 L2 L3 H0 H1 H2 H3
    simp only [frc_eq, frcTa_eq] at h
    have g0 := near_btw L0 H0 η; have g1 := near_btw L1 H1 η; have g2 := near_btw L2 H2 η; have g3 := near_btw L3 H3 η
    -- the distance from the centre
    set D : ℕ := mag (sub y (num a 0 0)) with hDd
    have dm := nd.mag
    have big : (D : ℝ) ≤ SS := by
      have h1 := (Nat.cast_le (α := ℝ)).mpr (Nat.le_of_ble_eq_true hD)
      have e : ((Nat.pow 2 40 : ℕ) : ℝ) = SS := by show ((2 ^ 40 : ℕ) : ℝ) = _; norm_num
      rwa [e] at h1
    have d1 : |Y - c| ≤ 1 := by
      have h2 : |Y - c| * SS ≤ 1 * SS := by linarith
      exact le_of_mul_le_mul_right h2 hS
    have dd : (Y - c) ^ 2 * SS ≤ (Nat.succ (Nat.shiftRight (Nat.mul D D) 40) : ℕ) := by
      have h1 := le_shift 40 (Nat.mul D D)
      have hm : ((Nat.mul D D : ℕ) : ℝ) = D * D := by simp only [Nat.mul_eq]; push_cast; ring
      rw [hm] at h1
      have h2 : (|Y - c| * SS) * (|Y - c| * SS) ≤ D * D := mul_le_mul dm dm (by positivity) (by positivity)
      refine le_of_mul_le_mul_right ?_ hS
      calc (Y - c) ^ 2 * SS * SS = (|Y - c| * SS) * (|Y - c| * SS) := by rw [← sq_abs (Y - c)]; ring
        _ ≤ _ := h2.trans h1
    have eY : Y = c + (Y - c) := by ring
    have half : Near η (num (Nat.pow 2 39) 0 0) (1 / 2) := near_nat _ (by show 1 / 2 * SS = ((2 ^ 39 : ℕ) : ℝ); push_cast; norm_num) η
    have twothird : Near η (num 733007751850 0 1) (2 / 3) := near_num (by rw [abs_le]; constructor <;> norm_num) η
    set E : ℕ := Nat.succ (Nat.shiftRight (Nat.mul D D) 40) with hE
    refine ⟨_, _, _, ?_, ?_, ?_, h⟩
    · refine (g0.sub (nd.mul g0)).wid ?_
      have t := g0_near c d1
      rw [← eY] at t
      have h1 := le_shift 40 (Nat.mul E h0)
      have hm : ((Nat.mul E h0 : ℕ) : ℝ) = E * h0 := by simp only [Nat.mul_eq]; push_cast; ring
      rw [hm] at h1
      have p0 := g_nonneg 0 c
      refine le_of_mul_le_mul_right ?_ hS
      calc _ ≤ 3 / 4 * (Y - c) ^ 2 * g 0 c * SS * SS := by gcongr
        _ = 3 / 4 * (((Y - c) ^ 2 * SS) * (g 0 c * SS)) := by ring
        _ ≤ 1 * (((Y - c) ^ 2 * SS) * (g 0 c * SS)) := mul_le_mul_of_nonneg_right (by norm_num) (by positivity)
        _ ≤ E * h0 := by rw [one_mul]; exact mul_le_mul dd H0 (by positivity) (Nat.cast_nonneg _)
        _ ≤ _ := h1
    · refine (g1.sub (nd.mul (g1.sub (half.mul g2)))).wid ?_
      have t := g_near 0 c c0 d1
      rw [← eY] at t
      norm_num at t
      have q := div_near (a := E) (b := 4) (by norm_num)
      have q2 := (abs_le.mp q).2
      rw [Nat.cast_succ]
      push_cast at q2
      calc _ ≤ 3 / 4 * (Y - c) ^ 2 * (1 / 3) * SS := mul_le_mul_of_nonneg_right t hS.le
        _ = ((Y - c) ^ 2 * SS) / 4 := by ring
        _ ≤ (E : ℝ) / 4 := by linarith
        _ ≤ _ := by linarith
    · refine (g2.sub (nd.mul (g2.sub (twothird.mul g3)))).wid ?_
      have t := g_near 1 c c0 d1
      rw [← eY] at t
      norm_num at t
      have q := div_near (a := E) (b := 8) (by norm_num)
      have q2 := (abs_le.mp q).2
      rw [Nat.cast_succ]
      push_cast at q2
      calc _ ≤ 3 / 4 * (Y - c) ^ 2 * (1 / 6) * SS := mul_le_mul_of_nonneg_right t hS.le
        _ = ((Y - c) ^ 2 * SS) / 8 := by ring
        _ ≤ (E : ℝ) / 8 := by linarith
        _ ≤ _ := by linarith

/-! ### An example

`e^(-x) (1 + x + x²/2) < 1 + 1/100` for `x` from 0 to 1, by 16 boxes: the pattern for any other inequality. First the check on a box, as a chain of the rules; then what it says, rule by rule; then all boxes by one `decide +kernel`. -/

/-- `x = (2 i + 1) / 32 + η.a / 32`. -/
def exX (i : ℕ) : Ta := Ta.mk (Nat.mul (Nat.succ (Nat.mul 2 i)) (Nat.pow 2 35)) 0 (Nat.pow 2 35) 0 0 0 0 0 0

def exCheck (i : ℕ) : Bool :=
  gs (exX i) fun g0 _ _ => pos (sub (num 1110506744053 0 1) (mul g0 (add (num (Nat.pow 2 40) 0 0) (add (exX i) (mul (num (Nat.pow 2 39) 0 0) (mul (exX i) (exX i)))))))

lemma exCheck_spec {i : ℕ} (h : exCheck i = true) (η : Eta) : Real.exp (-((2 * i + 1) / 32 + η.a / 32)) * (1 + ((2 * i + 1) / 32 + η.a / 32) + ((2 * i + 1) / 32 + η.a / 32) ^ 2 / 2) < 1 + 1 / 100 := by
  set X : ℝ := (2 * i + 1) / 32 + η.a / 32 with hX
  have nx : Near η (exX i) X := by
    unfold Near cen slo exX
    simp only [Nat.mul_eq, Nat.succ_eq_add_one, Nat.pow_eq]
    rw [hX]; push_cast
    have e : ((2 * (i : ℝ) + 1) / 32 + η.a / 32) * SS - ((2 * (i : ℝ) + 1) * 34359738368 - 0 + ((34359738368 - 0) * η.a + (0 - 0) * η.b + (0 - 0) * η.d)) = 0 := by ring
    rw [e]; simp
  obtain ⟨g0, _, _, h0, -, -, h⟩ := gs_spec nx h
  have n1 : Near η (num 1110506744053 0 1) (1 + 1 / 100) := near_num (by rw [abs_le]; constructor <;> norm_num) η
  have one : Near η (num (Nat.pow 2 40) 0 0) 1 := near_nat _ (by show 1 * SS = ((2 ^ 40 : ℕ) : ℝ); push_cast; ring) η
  have half : Near η (num (Nat.pow 2 39) 0 0) (1 / 2) := near_nat _ (by show 1 / 2 * SS = ((2 ^ 39 : ℕ) : ℝ); push_cast; norm_num) η
  have := (n1.sub (h0.mul (one.add (nx.add (half.mul (nx.mul nx)))))).pos h
  rw [g_zero] at this
  have e : Real.exp (-X) * (1 + X + X ^ 2 / 2) = Real.exp (-X) * (1 + (X + 1 / 2 * (X * X))) := by ring
  rw [e]; linarith

theorem exBoxes : allBelow 16 exCheck = true := by decide +kernel

theorem example_exp {x : ℝ} (h0 : 0 ≤ x) (h1 : x < 1) : Real.exp (-x) * (1 + x + x ^ 2 / 2) < 1 + 1 / 100 := by
  set i := ⌊16 * x⌋₊ with hi
  have a := Nat.floor_le (show 0 ≤ 16 * x by linarith)
  have b := Nat.lt_floor_add_one (16 * x)
  rw [← hi] at a b
  have lt : i < 16 := by
    have : (i : ℝ) < 16 := by linarith
    exact_mod_cast this
  have := exCheck_spec (allBelow_spec exBoxes i lt) ⟨32 * x - (2 * i + 1), 0, 0, by rw [abs_le]; constructor <;> linarith, by simp, by simp⟩
  rwa [show (2 * (i : ℝ) + 1) / 32 + (32 * x - (2 * i + 1)) / 32 = x by ring] at this

end

end Surpyval.GeneralTaylor

#print axioms Surpyval.GeneralTaylor.example_exp
