import SurpyvalProofs.CountsConvexLogs
import SurpyvalProofs.CountsWindowBetaIff

/-!
# The BetaGeometric in windows: three squares and the convex functions on them

Theorem 28 of `docs/proofs/counts.rst`. `α`, `β` and 1, divided by the largest of the three, are `A`, `B` and `T`; the square is named by the largest, and a point of it has the other two as its coordinates `(x, y)`, each from 0 to 1. The page's `(u, v)` are their logs (`ex (u, v) = (e^u, e^v)`), and an edge (`u = -∞` or `v = -∞`) is `x = 0` or `y = 0`.
-/

open Real Set Filter Topology

namespace Surpyval.CountsBetaParts

open CountsConvexLogs

/-- Which of `α`, `β` and 1 is the largest. -/
inductive Square
  | alpha
  | beta
  | one

/-- `A`: `α` over the largest. -/
def Square.A : Square → ℝ × ℝ → ℝ
  | alpha, _ => 1
  | beta, x => x.1
  | one, x => x.1

/-- `B`: `β` over the largest. -/
def Square.B : Square → ℝ × ℝ → ℝ
  | alpha, x => x.1
  | beta, _ => 1
  | one, x => x.2

/-- `T`: 1 over the largest. -/
def Square.T : Square → ℝ × ℝ → ℝ
  | alpha, x => x.2
  | beta, x => x.2
  | one, _ => 1

/-- `g_j = B + j T`. -/
def gOf (q : Square) (j : ℕ) (x : ℝ × ℝ) : ℝ := q.B x + j * q.T x

/-- `h_j = A + B + j T`. -/
def hOf (q : Square) (j : ℕ) (x : ℝ × ℝ) : ℝ := q.A x + q.B x + j * q.T x

/-- `R(s, t)`: the product of the `ρ_j = g_j / h_j`. -/
noncomputable def rOf (q : Square) (s t : ℕ) (x : ℝ × ℝ) : ℝ := ∏ j ∈ Finset.Icc s t, gOf q j x / hOf q j x

/-- `M(s, t)`. -/
noncomputable def mOf (q : Square) (s t : ℕ) (x : ℝ × ℝ) : ℝ := ∑ y ∈ Finset.Icc s t, (∏ j ∈ Finset.Ico s y, gOf q j x) * ∏ j ∈ Finset.Ioc y t, hOf q j x

/-- `Ψ_j`, with the page's `k_j`. -/
noncomputable def psi (q : Square) (k : ℕ → ℝ) (j : ℕ) (x : ℝ × ℝ) : ℝ := log (hOf q j x) - (1 - k j) * log (gOf q j x)

/-- `G`, with the page's `K`. -/
noncomputable def bigG (q : Square) (k : ℕ → ℝ) (K : ℝ) (s t : ℕ) (x : ℝ × ℝ) : ℝ := -log (1 - rOf q s t x) + K * ∑ j ∈ Finset.Icc s t, psi q k j x

/-- The point with the logs `(u, v)`. -/
noncomputable def ex (w : ℝ × ℝ) : ℝ × ℝ := (exp w.1, exp w.2)

/-- Not outside of the square on the side of 0. -/
def Low (x : ℝ × ℝ) : Prop := 0 ≤ x.1 ∧ 0 ≤ x.2

/-- On no edge. -/
def Off (x : ℝ × ℝ) : Prop := 0 < x.1 ∧ 0 < x.2

variable {q : Square} {x x' : ℝ × ℝ} {j s t : ℕ} {k : ℕ → ℝ} {K : ℝ}

lemma Off.low (h : Off x) : Low x := ⟨h.1.le, h.2.le⟩

lemma ex_off (w : ℝ × ℝ) : Off (ex w) := ⟨exp_pos _, exp_pos _⟩

lemma abt_low (h : Low x) : 0 ≤ q.A x ∧ 0 ≤ q.B x ∧ 0 ≤ q.T x := by
  cases q <;> simp [Square.A, Square.B, Square.T, h.1, h.2]

lemma abt_off (h : Off x) : 0 < q.A x ∧ 0 < q.B x ∧ 0 < q.T x := by
  cases q <;> simp [Square.A, Square.B, Square.T, h.1, h.2]

lemma abt_mono (h : x ≤ x') : q.A x ≤ q.A x' ∧ q.B x ≤ q.B x' ∧ q.T x ≤ q.T x' := by
  cases q <;> simp [Square.A, Square.B, Square.T, h.1, h.2]

lemma g_nonneg (h : Low x) : 0 ≤ gOf q j x := by obtain ⟨-, h2, h3⟩ := abt_low (q := q) h; unfold gOf; positivity
lemma h_nonneg (h : Low x) : 0 ≤ hOf q j x := by obtain ⟨h1, h2, h3⟩ := abt_low (q := q) h; unfold hOf; positivity
lemma g_pos (h : Off x) : 0 < gOf q j x := by obtain ⟨-, h2, h3⟩ := abt_off (q := q) h; unfold gOf; positivity
lemma h_eq : hOf q j x = q.A x + gOf q j x := by unfold hOf gOf; ring
lemma h_pos (h : Off x) : 0 < hOf q j x := by rw [h_eq]; exact add_pos (abt_off h).1 (g_pos h)

/-- From the second trial on `h_j` is above 0 on the edges too. -/
lemma h_pos_later (h : Low x) (hj : 1 ≤ j) : 0 < hOf q j x := by
  have : (1 : ℝ) ≤ j := by exact_mod_cast hj
  have h1 := h.1
  have h2 := h.2
  unfold hOf; cases q <;> simp only [Square.A, Square.B, Square.T] <;> nlinarith [mul_nonneg (by linarith : (0 : ℝ) ≤ j) h2]

lemma g_mono (h : x ≤ x') : gOf q j x ≤ gOf q j x' := by
  obtain ⟨-, h2, h3⟩ := abt_mono (q := q) h
  exact add_le_add h2 (mul_le_mul_of_nonneg_left h3 (Nat.cast_nonneg j))

lemma h_mono (h : x ≤ x') : hOf q j x ≤ hOf q j x' := by rw [h_eq, h_eq]; exact add_le_add (abt_mono h).1 (g_mono h)

/-! ## `1 - R` -/

lemma m_step (hst : s ≤ t) : mOf q s (t + 1) x = mOf q s t x * hOf q (t + 1) x + ∏ j ∈ Finset.Icc s t, gOf q j x := by
  unfold mOf
  rw [← Finset.insert_Icc_right_eq_Icc_add_one (by omega : s ≤ t + 1), Finset.sum_insert (by simp), Finset.Ioc_self, Finset.prod_empty, mul_one, add_comm, Finset.sum_mul]
  congr 1
  · refine Finset.sum_congr rfl fun y hy => ?_
    have : Finset.Ioc y (t + 1) = insert (t + 1) (Finset.Ioc y t) := by have := (Finset.mem_Icc.mp hy).2; ext z; simp only [Finset.mem_Ioc, Finset.mem_insert]; omega
    rw [this, Finset.prod_insert (by simp)]; ring

/-- The product of the `h_j` less that of the `g_j` is `A M`. -/
lemma telescope (hst : s ≤ t) : ∏ j ∈ Finset.Icc s t, hOf q j x - ∏ j ∈ Finset.Icc s t, gOf q j x = q.A x * mOf q s t x := by
  induction t, hst using Nat.le_induction with
  | base => simp [mOf, h_eq]
  | succ t hst ih =>
    have e : Finset.Icc s (t + 1) = insert (t + 1) (Finset.Icc s t) := by ext z; simp only [Finset.mem_Icc, Finset.mem_insert]; omega
    rw [m_step hst, e, Finset.prod_insert (by simp), Finset.prod_insert (by simp), mul_add, ← mul_assoc, ← ih, h_eq]; ring

/-- The page's form of `1 - R(s, t)`. -/
lemma one_sub_r (hst : s ≤ t) (h : Off x) : 1 - rOf q s t x = q.A x * mOf q s t x / ∏ j ∈ Finset.Icc s t, hOf q j x := by
  have : 0 < ∏ j ∈ Finset.Icc s t, hOf q j x := Finset.prod_pos fun j _ => h_pos h
  unfold rOf
  rw [← telescope hst, Finset.prod_div_distrib, eq_div_iff this.ne', sub_mul, one_mul, div_mul_cancel₀ _ this.ne']

lemma m_pos (hst : s ≤ t) (h : Low x) : 0 < mOf q s t x := by
  have h1 : 0 < ∏ j ∈ Finset.Ioc s t, hOf q j x := Finset.prod_pos fun j hj => h_pos_later h (by have := (Finset.mem_Ioc.mp hj).1; omega)
  have := Finset.single_le_sum (f := fun y => (∏ j ∈ Finset.Ico s y, gOf q j x) * ∏ j ∈ Finset.Ioc y t, hOf q j x) (fun y _ => mul_nonneg (Finset.prod_nonneg fun j _ => g_nonneg h) (Finset.prod_nonneg fun j _ => h_nonneg h)) (Finset.left_mem_Icc.mpr hst)
  simp only [Finset.Ico_self, Finset.prod_empty, one_mul] at this
  exact h1.trans_le this

lemma m_mono (h : Low x) (hx : x ≤ x') : mOf q s t x ≤ mOf q s t x' :=
  Finset.sum_le_sum fun _ _ => mul_le_mul (Finset.prod_le_prod₀ (fun _ _ => g_nonneg h) fun _ _ => g_mono hx) (Finset.prod_le_prod₀ (fun _ _ => h_nonneg h) fun _ _ => h_mono hx) (Finset.prod_nonneg fun _ _ => h_nonneg h) (Finset.prod_nonneg fun _ _ => (g_nonneg h).trans (g_mono hx))

/-! ## Theorem 28 (a) -/

section
variable {D : Set (ℝ × ℝ)}

lemma logConv_abt (hD : Convex ℝ D) : LogConv D (fun w => q.A (ex w)) ∧ LogConv D (fun w => q.B (ex w)) ∧ LogConv D fun w => q.T (ex w) := by
  have h1 : LogConv D fun w : ℝ × ℝ => exp w.1 := logConv_exp hD (LinearMap.fst ℝ ℝ ℝ)
  have h2 : LogConv D fun w : ℝ × ℝ => exp w.2 := logConv_exp hD (LinearMap.snd ℝ ℝ ℝ)
  have h3 : LogConv D fun _ : ℝ × ℝ => (1 : ℝ) := logConv_const hD zero_le_one
  cases q <;> [exact ⟨h3, h1, h2⟩; exact ⟨h1, h3, h2⟩; exact ⟨h1, h2, h3⟩]

lemma logConv_g (hD : Convex ℝ D) (j : ℕ) : LogConv D fun w => gOf q j (ex w) :=
  (logConv_abt hD).2.1.add ((logConv_const hD (Nat.cast_nonneg j)).mul (logConv_abt hD).2.2)

lemma logConv_h (hD : Convex ℝ D) (j : ℕ) : LogConv D fun w => hOf q j (ex w) :=
  ((logConv_abt hD).1.add (logConv_abt hD).2.1).add ((logConv_const hD (Nat.cast_nonneg j)).mul (logConv_abt hD).2.2)

lemma logConv_m (hD : Convex ℝ D) (s t : ℕ) : LogConv D fun w => mOf q s t (ex w) :=
  logConv_sum hD fun _ _ => (logConv_prod hD fun j _ => logConv_g hD j).mul (logConv_prod hD fun j _ => logConv_h hD j)

lemma ex_mono {w w' : ℝ × ℝ} (h : w ≤ w') : ex w ≤ ex w' := ⟨exp_le_exp.mpr h.1, exp_le_exp.mpr h.2⟩

lemma ex_low (w : ℝ × ℝ) : Low (ex w) := (ex_off w).low

/-- **Theorem 28 (a)** of counts.rst. On each square `log A`, `log g_j`, `log h_j` and `log M(s, t)` are convex in `(u, v)` together, and none falls in `u` or in `v`. -/
theorem betaGeo_logs_convex (q : Square) : (ConvexOn ℝ univ (fun w => log (q.A (ex w))) ∧ Monotone fun w => log (q.A (ex w))) ∧
    (∀ j, ConvexOn ℝ univ (fun w => log (gOf q j (ex w))) ∧ Monotone fun w => log (gOf q j (ex w))) ∧ (∀ j, ConvexOn ℝ univ (fun w => log (hOf q j (ex w))) ∧ Monotone fun w => log (hOf q j (ex w))) ∧
    ∀ s t, s ≤ t → ConvexOn ℝ univ (fun w => log (mOf q s t (ex w))) ∧ Monotone fun w => log (mOf q s t (ex w)) :=
  ⟨⟨(logConv_abt convex_univ).1.log fun w _ => (abt_off (ex_off w)).1, fun _ _ h => log_le_log (abt_off (ex_off _)).1 (abt_mono (ex_mono h)).1⟩,
    fun j => ⟨(logConv_g convex_univ j).log fun w _ => g_pos (ex_off w), fun _ _ h => log_le_log (g_pos (ex_off _)) (g_mono (ex_mono h))⟩,
    fun j => ⟨(logConv_h convex_univ j).log fun w _ => h_pos (ex_off w), fun _ _ h => log_le_log (h_pos (ex_off _)) (h_mono (ex_mono h))⟩,
    fun s t hst => ⟨(logConv_m convex_univ s t).log fun w _ => m_pos hst (ex_low w), fun _ _ h => log_le_log (m_pos hst (ex_low _)) (m_mono (ex_low _) (ex_mono h))⟩⟩

/-! ## A bent function of a difference of two convex ones -/

/-- `Φ` is a function of `P - S` that lies above its tangents, whose slopes `μ` are from 0 to `K`: then `Φ + K S` is convex. -/
lemma bent_convex {P S Φ μ : ℝ × ℝ → ℝ} (hP : ConvexOn ℝ D P) (hS : ConvexOn ℝ D S) (tan : ∀ z ∈ D, ∀ x ∈ D, Φ z + μ z * (P x - S x - (P z - S z)) ≤ Φ x) (hμ : ∀ z ∈ D, 0 ≤ μ z ∧ μ z ≤ K) :
    ConvexOn ℝ D fun x => Φ x + K * S x := by
  refine ⟨hP.1, fun x hx y hy a b ha hb hab => ?_⟩
  have hz := hP.1 hx hy ha hb hab
  set z := a • x + b • y
  obtain ⟨m0, m1⟩ := hμ z hz
  have p := mul_le_mul_of_nonneg_left (hP.2 hx hy ha hb hab) m0
  have r := mul_le_mul_of_nonneg_left (hS.2 hx hy ha hb hab) (sub_nonneg.mpr m1)
  have t1 := mul_le_mul_of_nonneg_left (tan z hz x hx) ha
  have t2 := mul_le_mul_of_nonneg_left (tan z hz y hy) hb
  simp only [smul_eq_mul] at p r ⊢
  have e : Φ z + μ z * 0 = (a + b) * Φ z := by rw [hab]; ring
  have e2 : μ z * (P z - S z) = (a + b) * (μ z * (P z - S z)) := by rw [hab]; ring
  nlinarith

/-- And if `P` and `S` do not fall from `z` to `x`, neither does `Φ + K S`. -/
lemma bent_mono {P S Φ : ℝ × ℝ → ℝ} {μ : ℝ} {z x : ℝ × ℝ} (hP : P z ≤ P x) (hS : S z ≤ S x) (tan : Φ z + μ * (P x - S x - (P z - S z)) ≤ Φ x) (h0 : 0 ≤ μ) (h1 : μ ≤ K) : Φ z + K * S z ≤ Φ x + K * S x := by
  nlinarith [mul_le_mul_of_nonneg_left hP h0, mul_le_mul_of_nonneg_left hS (sub_nonneg.mpr h1)]

/-- The log of a sum is above its tangent in the logs of the two terms. -/
lemma two_logs {a b a' b' : ℝ} (ha : 0 < a) (hb : 0 < b) (ha' : 0 < a') (hb' : 0 < b') : a / (a + b) * (log a' - log a) + b / (a + b) * (log b' - log b) ≤ log (a' + b') - log (a + b) := by
  have s0 : 0 < a + b := by positivity
  have s1 : 0 < a' + b' := by positivity
  have l : ∀ c c' : ℝ, 0 < c → 0 < c' → log c' - log c - (log (a' + b') - log (a + b)) ≤ c' * (a + b) / (c * (a' + b')) - 1 := fun c c' h h' => by
    have := log_le_sub_one_of_pos (show 0 < c' * (a + b) / (c * (a' + b')) by positivity)
    rwa [log_div (by positivity) (by positivity), log_mul h'.ne' s0.ne', log_mul h.ne' s1.ne', show log c' + log (a + b) - (log c + log (a' + b')) = log c' - log c - (log (a' + b') - log (a + b)) by ring] at this
  have p1 := mul_le_mul_of_nonneg_left (l a a' ha ha') (show 0 ≤ a / (a + b) by positivity)
  have p2 := mul_le_mul_of_nonneg_left (l b b' hb hb') (show 0 ≤ b / (a + b) by positivity)
  have e : a / (a + b) * (a' * (a + b) / (a * (a' + b')) - 1) + b / (a + b) * (b' * (a + b) / (b * (a' + b')) - 1) = 0 := by field_simp; ring
  have e2 : a / (a + b) + b / (a + b) = 1 := by field_simp
  set L := log (a' + b') - log (a + b)
  have e3 : L = a / (a + b) * L + b / (a + b) * L := by rw [← add_mul, e2, one_mul]
  nlinarith

/-! ## Theorem 28 (b) and (c) -/

lemma fail_tangent {z x : ℝ × ℝ} (hz : Off z) (hx : Off x) (j : ℕ) :
    log (hOf q j z) - log (gOf q j z) + q.A z / hOf q j z * (log (q.A x) - log (gOf q j x) - (log (q.A z) - log (gOf q j z))) ≤ log (hOf q j x) - log (gOf q j x) := by
  have t := two_logs (abt_off (q := q) hz).1 (g_pos (q := q) (j := j) hz) (abt_off (q := q) hx).1 (g_pos (q := q) (j := j) hx)
  rw [← h_eq, ← h_eq] at t
  have e : gOf q j z / hOf q j z = 1 - q.A z / hOf q j z := by have := h_pos (q := q) (j := j) hz; rw [eq_sub_iff_add_eq, ← add_div, add_comm, ← h_eq, div_self this.ne']
  rw [e] at t
  linarith

lemma psi_eq (k : ℕ → ℝ) (x : ℝ × ℝ) : psi q k j x = log (hOf q j x) - log (gOf q j x) + k j * log (gOf q j x) := by unfold psi; ring

/-- The page's condition of (b) on a point: `A / h_j ≤ k_j ≤ 1`, multiplied out so that it can be asked on an edge. -/
def Near (q : Square) (k : ℕ → ℝ) (j : ℕ) (x : ℝ × ℝ) : Prop := q.A x ≤ k j * hOf q j x ∧ k j ≤ 1

lemma Near.slope (h : Near q k j x) (hx : Off x) : 0 ≤ q.A x / hOf q j x ∧ q.A x / hOf q j x ≤ k j :=
  ⟨div_nonneg (abt_off hx).1.le (h_pos hx).le, by rw [div_le_iff₀ (h_pos hx)]; exact h.1⟩

lemma near_of (hx : Off x) (h : q.A x / hOf q j x ≤ k j) (h1 : k j ≤ 1) : Near q k j x := ⟨by rwa [div_le_iff₀ (h_pos hx)] at h, h1⟩

lemma psi_convex (hD : Convex ℝ D) (h : ∀ w ∈ D, Near q k j (ex w)) : ConvexOn ℝ D fun w => psi q k j (ex w) := by
  have c := bent_convex (K := k j) (P := fun w => log (q.A (ex w))) (S := fun w => log (gOf q j (ex w))) (Φ := fun w => log (hOf q j (ex w)) - log (gOf q j (ex w))) (μ := fun w => q.A (ex w) / hOf q j (ex w))
    ((logConv_abt hD).1.log fun w _ => (abt_off (ex_off w)).1) ((logConv_g hD j).log fun w _ => g_pos (ex_off w)) (fun z _ x _ => fail_tangent (ex_off z) (ex_off x) j) fun z hz => (h z hz).slope (ex_off z)
  exact c.congr fun w _ => (psi_eq k _).symm

/-- `Ψ_j` does not fall, from an edge on as well. -/
lemma psi_mono (hx : Low x) (hxx : x ≤ x') (hh : 0 < hOf q j x) (h : Near q k j x) : psi q k j x ≤ psi q k j x' := by
  rcases (g_nonneg (q := q) (j := j) hx).eq_or_lt with g0 | g0
  · -- no chance to pass: `k_j = 1`
    have : k j = 1 := le_antisymm h.2 (by have h1 := h.1; rw [h_eq, ← g0, add_zero] at h1 hh; nlinarith)
    unfold psi; rw [this]; simp only [sub_self, zero_mul, sub_zero]
    exact log_le_log hh (h_mono hxx)
  · have g1 := g0.trans_le (g_mono (q := q) (j := j) hxx)
    have a0 := (abt_low (q := q) hx).1
    -- `log h' - log h ≥ (1 - k) (log g' - log g)`
    have lg := log_le_log g0 (g_mono (q := q) (j := j) hxx)
    have hle : gOf q j x / hOf q j x * (log (gOf q j x') - log (gOf q j x)) ≤ log (hOf q j x') - log (hOf q j x) := by
      rcases a0.eq_or_lt with a0 | a0
      · have e : hOf q j x = gOf q j x := by rw [h_eq, ← a0, zero_add]
        rw [e, div_self g0.ne', one_mul]
        have := log_le_log g1 (show gOf q j x' ≤ hOf q j x' by rw [h_eq]; linarith [(abt_mono (q := q) hxx).1])
        linarith
      · have a1 := a0.trans_le (abt_mono (q := q) hxx).1
        have t := two_logs a0 g0 a1 g1
        rw [← h_eq, ← h_eq] at t
        have := mul_nonneg (div_nonneg a0.le hh.le) (sub_nonneg.mpr (log_le_log a0 (abt_mono (q := q) hxx).1))
        linarith
    have : 1 - k j ≤ gOf q j x / hOf q j x := by
      rw [le_div_iff₀ hh]; have := h.1; have e := h_eq (q := q) (j := j) (x := x); linarith
    have := mul_le_mul_of_nonneg_right this (sub_nonneg.mpr lg)
    unfold psi; linarith

/-- **Theorem 28 (b)** of counts.rst. On a box (or any convex set of `(u, v)`) in which `A / h_j ≤ k_j ≤ 1`, `Ψ_j = log h_j - (1 - k_j) log g_j` is convex, and falls in neither. -/
theorem betaGeo_psi_convex (hD : Convex ℝ D) (h : ∀ w ∈ D, q.A (ex w) / hOf q j (ex w) ≤ k j) (h1 : k j ≤ 1) : ConvexOn ℝ D (fun w => psi q k j (ex w)) ∧ MonotoneOn (fun w => psi q k j (ex w)) D :=
  ⟨psi_convex hD fun w hw => near_of (ex_off w) (h w hw) h1, fun w hw _ _ hle => psi_mono (ex_low w) (ex_mono hle) (h_pos (ex_off w)) (near_of (ex_off w) (h w hw) h1)⟩

lemma r_mem (hst : s ≤ t) (hx : Off x) : 0 < rOf q s t x ∧ rOf q s t x < 1 := by
  refine ⟨Finset.prod_pos fun j _ => div_pos (g_pos hx) (h_pos hx), ?_⟩
  have := one_sub_r (q := q) hst hx
  have p : 0 < q.A x * mOf q s t x / ∏ j ∈ Finset.Icc s t, hOf q j x := div_pos (mul_pos (abt_off hx).1 (m_pos hst hx.low)) (Finset.prod_pos fun j _ => h_pos hx)
  linarith

lemma pass_tangent {R R' : ℝ} (h : 0 < R ∧ R < 1) (h' : 0 < R' ∧ R' < 1) : -log (1 - R) + R / (1 - R) * (log R' - log R) ≤ -log (1 - R') := by
  have p : 0 < 1 - R := by linarith [h.2]
  have t := two_logs h.1 p h'.1 (by linarith [h'.2] : 0 < 1 - R')
  simp only [add_sub_cancel, log_one, sub_self, div_one] at t
  have := mul_le_mul_of_nonneg_left t (one_div_pos.mpr p).le
  have e : 1 / (1 - R) * (R * (log R' - log R) + (1 - R) * (log (1 - R') - log (1 - R))) = R / (1 - R) * (log R' - log R) + (log (1 - R') - log (1 - R)) := by field_simp
  rw [e, mul_zero] at this; linarith

lemma log_r (hg : ∀ j ∈ Finset.Icc s t, 0 < gOf q j x) (hh : ∀ j ∈ Finset.Icc s t, 0 < hOf q j x) : log (rOf q s t x) = ∑ j ∈ Finset.Icc s t, k j * log (gOf q j x) - ∑ j ∈ Finset.Icc s t, psi q k j x := by
  unfold rOf
  rw [log_prod fun j hj => (div_pos (hg j hj) (hh j hj)).ne', ← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun j hj => by rw [log_div (hg j hj).ne' (hh j hj).ne']; unfold psi; ring

lemma sum_convex {ι : Type*} {F : Finset ι} {f : ι → ℝ × ℝ → ℝ} (hD : Convex ℝ D) (h : ∀ i ∈ F, ConvexOn ℝ D (f i)) : ConvexOn ℝ D fun w => ∑ i ∈ F, f i w := by
  classical
  induction F using Finset.induction_on with
  | empty => simpa using convexOn_const 0 hD
  | insert a F ha ih =>
    simp only [Finset.sum_insert ha]
    exact (h a (Finset.mem_insert_self _ _)).add (ih fun i hi => h i (Finset.mem_insert_of_mem hi))

lemma near_nonneg (h : Near q k j x) (hx : Off x) : 0 ≤ k j := (h.slope hx).1.trans (h.slope hx).2

lemma bigG_convex (hD : Convex ℝ D) (hst : s ≤ t) (h : ∀ w ∈ D, ∀ j ∈ Finset.Icc s t, Near q k j (ex w)) (hK : ∀ w ∈ D, rOf q s t (ex w) / (1 - rOf q s t (ex w)) ≤ K) : ConvexOn ℝ D fun w => bigG q k K s t (ex w) := by
  rcases D.eq_empty_or_nonempty with rfl | ⟨w0, hw0⟩
  · exact ⟨hD, fun x hx => hx.elim⟩
  have l := fun w => log_r (q := q) (k := k) (s := s) (t := t) (fun j _ => g_pos (ex_off w)) fun j _ => h_pos (ex_off w)
  refine bent_convex (K := K) (P := fun w => ∑ j ∈ Finset.Icc s t, k j * log (gOf q j (ex w))) (S := fun w => ∑ j ∈ Finset.Icc s t, psi q k j (ex w)) (Φ := fun w => -log (1 - rOf q s t (ex w))) (μ := fun w => rOf q s t (ex w) / (1 - rOf q s t (ex w)))
    (sum_convex hD fun j hj => ((logConv_g hD j).log fun w _ => g_pos (ex_off w)).smul (near_nonneg (h w0 hw0 j hj) (ex_off _))) (sum_convex hD fun j hj => psi_convex hD fun w hw => h w hw j hj) (fun z _ x _ => ?_) fun z hz => ⟨?_, hK z hz⟩
  · rw [← l z, ← l x]; exact pass_tangent (r_mem hst (ex_off _)) (r_mem hst (ex_off _))
  · have := r_mem (q := q) hst (ex_off z); exact div_nonneg this.1.le (by linarith [this.2])

/-- `G` does not fall, from an edge with `A > 0` on as well. -/
lemma bigG_mono (hx : Low x) (hxx : x ≤ x') (hst : s ≤ t) (hx' : Off x') (hA : 0 < q.A x) (h : ∀ j ∈ Finset.Icc s t, Near q k j x) (hK : rOf q s t x / (1 - rOf q s t x) ≤ K) : bigG q k K s t x ≤ bigG q k K s t x' := by
  have hh : ∀ j, 0 < hOf q j x := fun j => by rw [h_eq]; exact add_pos_of_pos_of_nonneg hA (g_nonneg hx)
  have r1 := r_mem (q := q) hst hx'
  have hS : ∑ j ∈ Finset.Icc s t, psi q k j x ≤ ∑ j ∈ Finset.Icc s t, psi q k j x' := Finset.sum_le_sum fun j hj => psi_mono hx hxx (hh j) (h j hj)
  by_cases hg : ∀ j ∈ Finset.Icc s t, 0 < gOf q j x
  · have r0 : 0 < rOf q s t x ∧ rOf q s t x < 1 := ⟨Finset.prod_pos fun j hj => div_pos (hg j hj) (hh j), by
      unfold rOf
      have : Finset.Icc s t = insert s (Finset.Ioc s t) := by ext z; simp only [Finset.mem_Icc, Finset.mem_insert, Finset.mem_Ioc]; omega
      have le : ∀ j, gOf q j x / hOf q j x < 1 := fun j => by rw [div_lt_one (hh j), h_eq]; linarith
      rw [this, Finset.prod_insert (by simp)]
      exact (mul_le_of_le_one_right (div_nonneg (g_nonneg hx) (hh s).le) (Finset.prod_le_one₀ (fun j _ => div_nonneg (g_nonneg hx) (hh j).le) fun j _ => (le j).le)).trans_lt (le s)⟩
    refine bent_mono (μ := rOf q s t x / (1 - rOf q s t x)) (P := fun x => ∑ j ∈ Finset.Icc s t, k j * log (gOf q j x)) (S := fun x => ∑ j ∈ Finset.Icc s t, psi q k j x) (Φ := fun x => -log (1 - rOf q s t x)) ?_ hS ?_ (div_nonneg r0.1.le (by linarith [r0.2])) hK
    · refine Finset.sum_le_sum fun j hj => mul_le_mul_of_nonneg_left (log_le_log (hg j hj) (g_mono hxx)) ?_
      have := (h j hj).1; by_contra hn; nlinarith [hh j]
    · rw [← log_r (fun j _ => g_pos hx') (fun j _ => h_pos hx'), ← log_r hg fun j _ => hh j]; exact pass_tangent r0 r1
  · push Not at hg
    obtain ⟨j, hj, h0⟩ := hg
    have r0 : rOf q s t x = 0 := Finset.prod_eq_zero hj (by rw [le_antisymm h0 (g_nonneg hx), zero_div])
    rw [r0, zero_div] at hK
    unfold bigG; rw [r0, sub_zero, log_one, neg_zero]
    have := log_nonpos (by linarith [r1.2] : 0 ≤ 1 - rOf q s t x') (by linarith [r1.1])
    linarith [mul_le_mul_of_nonneg_left hS hK]

/-- **Theorem 28 (c)** of counts.rst. On a box (or any convex set of `(u, v)`) in which also `R / (1 - R) ≤ K`, `G = -log (1 - R) + K ∑ Ψ_j` is convex, and falls in neither. -/
theorem betaGeo_G_convex (hD : Convex ℝ D) (hst : s ≤ t) (h : ∀ w ∈ D, ∀ j ∈ Finset.Icc s t, q.A (ex w) / hOf q j (ex w) ≤ k j) (h1 : ∀ j ∈ Finset.Icc s t, k j ≤ 1) (hK : ∀ w ∈ D, rOf q s t (ex w) / (1 - rOf q s t (ex w)) ≤ K) :
    ConvexOn ℝ D (fun w => bigG q k K s t (ex w)) ∧ MonotoneOn (fun w => bigG q k K s t (ex w)) D :=
  have n := fun w hw j hj => near_of (ex_off w) (h w hw j hj) (h1 j hj)
  ⟨bigG_convex hD hst n hK, fun w hw _ _ hle => bigG_mono (ex_low w) (ex_mono hle) hst (ex_off _) (abt_off (ex_off w)).1 (n w hw) (hK w hw)⟩

end

/-! ## Theorem 28 (d) -/

lemma pass_mono {a a' g g' : ℝ} (ha : 0 ≤ a') (hg : 0 ≤ g) (h1 : a' ≤ a) (h2 : g ≤ g') (h : 0 < a + g) (h' : 0 < a' + g') : g / (a + g) ≤ g' / (a' + g') := by
  rw [div_le_div_iff₀ h h']; nlinarith [mul_le_mul h2 h1 ha (hg.trans h2)]

lemma fail_eq (h : 0 < hOf q j x) : q.A x / hOf q j x = 1 - gOf q j x / hOf q j x := by
  rw [eq_sub_iff_add_eq, ← add_div, ← h_eq, div_self h.ne']

/-- The page's order on a square: in which direction `ρ_j` rises. -/
def Square.rises : Square → ℝ × ℝ → ℝ × ℝ → Prop
  | alpha, x, x' => x.1 ≤ x'.1 ∧ x.2 ≤ x'.2
  | _, x, x' => x'.1 ≤ x.1 ∧ x.2 ≤ x'.2

lemma rho_rises (hx : Low x) (hx' : Low x') (h : q.rises x x') (h0 : 0 < hOf q j x) (h1 : 0 < hOf q j x') : gOf q j x / hOf q j x ≤ gOf q j x' / hOf q j x' := by
  have jj : (0 : ℝ) ≤ j := Nat.cast_nonneg j
  have ha := (abt_low (q := q) hx').1
  have hg := g_nonneg (q := q) (j := j) hx
  rw [h_eq] at h0 h1 ⊢; rw [h_eq]
  refine pass_mono ha hg ?_ ?_ h0 h1
  · cases q <;> simp only [Square.A] <;> [exact le_rfl; exact h.1; exact h.1]
  · unfold gOf
    cases q <;> simp only [Square.B, Square.T] <;> [exact add_le_add h.1 (mul_le_mul_of_nonneg_left h.2 jj); exact add_le_add le_rfl (mul_le_mul_of_nonneg_left h.2 jj); exact add_le_add h.2 le_rfl]

/-- **Theorem 28 (d)** of counts.rst. In the square where `α` is the largest `R(s, t)` rises with both numbers; in the other two it falls with `A` and rises with the other. The chance `A / h_j` does the opposite. (On an edge too, where the `h_j` are above 0.) -/
theorem betaGeo_square_rises (hx : Low x) (hx' : Low x') (h : q.rises x x') : ((∀ j ∈ Finset.Icc s t, 0 < hOf q j x ∧ 0 < hOf q j x') → rOf q s t x ≤ rOf q s t x') ∧ (0 < hOf q j x → 0 < hOf q j x' → q.A x' / hOf q j x' ≤ q.A x / hOf q j x) :=
  ⟨fun H => Finset.prod_le_prod₀ (fun _ _ => div_nonneg (g_nonneg hx) (h_nonneg hx)) fun j hj => rho_rises hx hx' h (H j hj).1 (H j hj).2, fun h0 h1 => by rw [fail_eq h0, fail_eq h1]; linarith [rho_rises (j := j) hx hx' h h0 h1]⟩

open CountsWindowBeta in
/-- **Theorem 28 (d)** of counts.rst, first sentence: the chance `R(s, t)` to pass the trials from `s` to `t` rises with `β` and falls with `α`. -/
theorem betaGeo_pass_rises {α α' β β' : ℝ} (ha : 0 < α') (hb : 0 < β) (h1 : α' ≤ α) (h2 : β ≤ β') (s t : ℕ) : ∏ j ∈ Finset.Icc s t, rho α β j ≤ ∏ j ∈ Finset.Icc s t, rho α' β' j := by
  refine Finset.prod_le_prod₀ (fun j _ => (rho_mem (ha.trans_le h1) hb j).1.le) fun j _ => ?_
  have jj : (0 : ℝ) ≤ j := Nat.cast_nonneg j
  unfold rho; rw [add_assoc, add_assoc]
  exact pass_mono ha.le (by positivity) h1 (by linarith) (by linarith) (by linarith)

/-- **Theorem 28 (d)** of counts.rst, last sentence: on a box the highest values of `R(s, t)` and of `A / h_j` are at corners. -/
theorem betaGeo_box_corners {x0 x1 : ℝ × ℝ} (h0 : Low x0) (h1 : Off x1) (hx : Off x) (b0 : x0 ≤ x) (b1 : x ≤ x1) :
    (rOf .alpha s t x ≤ rOf .alpha s t x1 ∧ Square.A .alpha x / hOf .alpha j x ≤ Square.A .alpha x0 / hOf .alpha j x0) ∧
      ∀ q, q = Square.beta ∨ q = Square.one → rOf q s t x ≤ rOf q s t (x0.1, x1.2) ∧ q.A x / hOf q j x ≤ q.A (x1.1, x0.2) / hOf q j (x1.1, x0.2) := by
  refine ⟨⟨(betaGeo_square_rises (q := .alpha) (j := j) hx.low h1.low ⟨b1.1, b1.2⟩).1 fun j _ => ⟨h_pos hx, h_pos h1⟩, (betaGeo_square_rises (q := .alpha) (s := s) (t := t) h0 hx.low ⟨b0.1, b0.2⟩).2 ?_ (h_pos hx)⟩, fun q hq => ?_⟩
  · rw [h_eq]; exact add_pos_of_pos_of_nonneg one_pos (g_nonneg h0)
  · have c1 : Low (x0.1, x1.2) := ⟨h0.1, h1.2.le⟩
    have c2 : Low (x1.1, x0.2) := ⟨h1.1.le, h0.2⟩
    have g1 : ∀ j, 0 < hOf q j (x0.1, x1.2) := fun j => by
      have := h0.1; have := h1.2; have jj : (0 : ℝ) ≤ j := Nat.cast_nonneg j
      rcases hq with rfl | rfl <;> simp only [hOf, Square.A, Square.B, Square.T] <;> positivity
    have g2 : 0 < hOf q j (x1.1, x0.2) := by
      have := h0.2; have := h1.1; have jj : (0 : ℝ) ≤ j := Nat.cast_nonneg j
      rcases hq with rfl | rfl <;> simp only [hOf, Square.A, Square.B, Square.T] <;> positivity
    have o1 : q.rises x (x0.1, x1.2) := by rcases hq with rfl | rfl <;> exact ⟨b0.1, b1.2⟩
    have o2 : q.rises (x1.1, x0.2) x := by rcases hq with rfl | rfl <;> exact ⟨b1.1, b0.2⟩
    exact ⟨(betaGeo_square_rises (j := j) hx.low c1 o1).1 fun j _ => ⟨h_pos hx, g1 j⟩, (betaGeo_square_rises (s := s) (t := t) c2 hx.low o2).2 g2 (h_pos hx)⟩

end Surpyval.CountsBetaParts

#print axioms Surpyval.CountsBetaParts.betaGeo_logs_convex
#print axioms Surpyval.CountsBetaParts.betaGeo_psi_convex
#print axioms Surpyval.CountsBetaParts.betaGeo_G_convex
#print axioms Surpyval.CountsBetaParts.betaGeo_square_rises
#print axioms Surpyval.CountsBetaParts.betaGeo_pass_rises
#print axioms Surpyval.CountsBetaParts.betaGeo_box_corners
