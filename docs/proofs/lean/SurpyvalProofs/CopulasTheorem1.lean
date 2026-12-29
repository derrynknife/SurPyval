import SurpyvalProofs.CopulasExist

/-!
# Theorem 1 for the Archimedean copulas

`docs/proofs/copulas.rst`, Theorem 1 (a), (b), (c), its last statement and its corollary, for any
family that runs to perfect dependence as `Runs` says, any number of series and any rows without
truncation.
-/

open Set Filter Topology

namespace Surpyval.CopulasRows

/-- A row with its count or weight. -/
structure Row where
  told : Says
  n : ℝ

def Row.Legal (r : Row) : Prop := r.told.Legal ∧ 0 < r.n

/-- The log-likelihood at one parameter. -/
noncomputable def logLik (rows : List Row) (G : Gen) : ℝ :=
  (rows.map fun r => r.n * Real.log (G.like r.told)).sum

/-- `S` of the page: the powers of the rows, by their weights. -/
noncomputable def powerSum (rows : List Row) : ℝ := (rows.map fun r => r.n * r.told.power).sum

section Family

variable {G : ℝ → Gen} {γ : ℝ → ℝ} (hG : Runs G γ)
include hG

/-- The log-likelihood of a row that is not ruled out is its power times `log θ`, and a constant,
and what tends to 0. -/
lemma row_limit {s : Says} (hs : s.Legal) (hc : ∃ p, s.Can p) :
    ∃ c, Tendsto (fun θ => Real.log ((G θ).like s) - s.power * Real.log θ) atTop (𝓝 c) := by
  obtain ⟨u, hu⟩ := hc
  by_cases h0 : s.seen = []
  · obtain ⟨l, r⟩ := s
    simp only at h0
    subst h0
    by_cases hr : Room r
    · refine ⟨Real.log (shared 1 r), ?_⟩
      simpa [Says.power, hr] using (ranges_limit hG r hs.2).log (shared_pos hs.2 hr).ne'
    · obtain ⟨L, hL, h⟩ := touch_limit hG hs.2 hu.2 hr
      refine ⟨Real.log L, (h.log hL.ne').congr' ?_⟩
      filter_upwards [hG.good, eventually_gt_atTop 0] with θ g ht
      rw [Real.log_mul ht.ne' (g.like_pos hs).ne']
      simp [Says.power, hr]; ring
  · refine ⟨_, ((seen_limit hG hs h0 hu).log (seen_limit_pos hG hs h0 hu).ne').congr' ?_⟩
    filter_upwards [hG.good, eventually_gt_atTop 0] with θ g ht
    have h1 : 1 ≤ s.seen.length := List.length_pos_iff.mpr h0
    rw [Real.log_div (g.like_pos hs).ne' (pow_pos ht _).ne', Real.log_pow, Nat.cast_sub h1]
    simp [Says.power, h0]

/-- Every row's log-likelihood is at most `c + N log θ`, less `d θ` with `d > 0` if it is ruled
out. -/
lemma row_upper {s : Says} (hs : s.Legal) : ∃ c N d : ℝ, 0 ≤ d ∧ ((∀ p, ¬s.Can p) → 0 < d) ∧
    ∀ᶠ θ in atTop, Real.log ((G θ).like s) ≤ c + N * Real.log θ - d * θ := by
  by_cases h : ∃ p, s.Can p
  · obtain ⟨c, hc⟩ := row_limit hG hs h
    refine ⟨c + 1, s.power, 0, le_rfl, fun hn => absurd h (not_exists.mpr hn), ?_⟩
    filter_upwards [hc.eventually_lt_const (lt_add_one c)] with θ h1
    linarith
  · obtain ⟨d, hd, C, hC, N, h1⟩ := out_bound hG hs (not_exists.mp h)
    refine ⟨Real.log C, N, d, hd.le, fun _ => hd, ?_⟩
    filter_upwards [h1, hG.good, eventually_gt_atTop 0] with θ h2 g ht
    have := Real.log_le_log (g.like_pos hs) h2
    rw [Real.log_mul (by positivity) (Real.exp_ne_zero _), Real.log_mul hC.ne' (by positivity),
      Real.log_pow, Real.log_exp] at this
    linarith

lemma rows_upper {rows : List Row} (hr : ∀ r ∈ rows, r.Legal) : ∃ c N d : ℝ, 0 ≤ d ∧
    ((∃ r ∈ rows, ∀ p, ¬r.told.Can p) → 0 < d) ∧
    ∀ᶠ θ in atTop, logLik rows (G θ) ≤ c + N * Real.log θ - d * θ := by
  induction rows with
  | nil => exact ⟨0, 0, 0, le_rfl, by simp, Eventually.of_forall fun θ => by simp [logLik]⟩
  | cons r rows ih =>
    obtain ⟨c, N, d, hd, hd', h⟩ := ih fun q hq => hr q (List.mem_cons_of_mem _ hq)
    obtain ⟨h1, h2⟩ := hr r List.mem_cons_self
    obtain ⟨c', N', e, he, he', h'⟩ := row_upper hG h1
    refine ⟨r.n * c' + c, r.n * N' + N, r.n * e + d, by positivity, ?_, ?_⟩
    · rintro ⟨q, hq, hout⟩
      rcases List.mem_cons.mp hq with rfl | hq
      · have := mul_pos h2 (he' hout); linarith
      · have := hd' ⟨q, hq, hout⟩
        have := mul_nonneg h2.le he; linarith
    · filter_upwards [h, h'] with θ a b
      have := mul_le_mul_of_nonneg_left b h2.le
      simp only [logLik, List.map_cons, List.sum_cons] at a ⊢
      nlinarith

/-- **Theorem 1 (a)** of copulas.rst. If some row is ruled out, the log-likelihood tends to minus
infinity. -/
theorem ruled_out {rows : List Row} (hr : ∀ r ∈ rows, r.Legal)
    (h : ∃ r ∈ rows, ∀ p, ¬r.told.Can p) :
    Tendsto (fun θ => logLik rows (G θ)) atTop atBot := by
  obtain ⟨c, N, d, -, hd, hle⟩ := rows_upper hG hr
  have hd := hd h
  have lim : Tendsto (fun θ : ℝ => c + N * Real.log θ - d * θ) atTop atBot := by
    have o := (Real.isLittleO_log_id_atTop.const_mul_left N).def (half_pos hd)
    refine tendsto_atBot_mono' atTop ?_
      (tendsto_atBot_add_const_left atTop c (tendsto_neg_atTop_atBot.comp
        (tendsto_id.const_mul_atTop (half_pos hd))))
    filter_upwards [o, eventually_ge_atTop 0] with θ h1 h2
    simp only [id, Real.norm_eq_abs, abs_of_nonneg h2] at h1
    simp only [Function.comp, id]
    linarith [le_abs_self (N * Real.log θ)]
  exact tendsto_atBot_mono' atTop hle lim

/-- The log-likelihood is `S log θ`, and a constant, and what tends to 0. -/
lemma rows_limit {rows : List Row} (hr : ∀ r ∈ rows, r.Legal)
    (h : ∀ r ∈ rows, ∃ p, r.told.Can p) :
    ∃ c, Tendsto (fun θ => logLik rows (G θ) - powerSum rows * Real.log θ) atTop (𝓝 c) := by
  induction rows with
  | nil => exact ⟨0, by simp [logLik, powerSum]⟩
  | cons r rows ih =>
    obtain ⟨c, hc⟩ := ih (fun q hq => hr q (List.mem_cons_of_mem _ hq))
      fun q hq => h q (List.mem_cons_of_mem _ hq)
    obtain ⟨c', hc'⟩ := row_limit hG (hr r List.mem_cons_self).1 (h r List.mem_cons_self)
    refine ⟨r.n * c' + c, ((hc'.const_mul r.n).add hc).congr fun θ => ?_⟩
    simp only [logLik, powerSum, List.map_cons, List.sum_cons]; ring

/-- **Theorem 1 (b)** of copulas.rst, `S > 0`: no row is ruled out, and the log-likelihood has no
bound. -/
theorem power_up {rows : List Row} (hr : ∀ r ∈ rows, r.Legal)
    (h : ∀ r ∈ rows, ∃ p, r.told.Can p) (hS : 0 < powerSum rows) :
    Tendsto (fun θ => logLik rows (G θ)) atTop atTop := by
  obtain ⟨c, hc⟩ := rows_limit hG hr h
  refine (hc.add_atTop (Real.tendsto_log_atTop.const_mul_atTop hS)).congr fun θ => by ring

/-- **Theorem 1 (b)** of copulas.rst, `S < 0`. -/
theorem power_down {rows : List Row} (hr : ∀ r ∈ rows, r.Legal)
    (h : ∀ r ∈ rows, ∃ p, r.told.Can p) (hS : powerSum rows < 0) :
    Tendsto (fun θ => logLik rows (G θ)) atTop atBot := by
  obtain ⟨c, hc⟩ := rows_limit hG hr h
  refine (hc.add_atBot (Real.tendsto_log_atTop.const_mul_atTop_of_neg hS)).congr fun θ => by ring

/-- **Theorem 1 (b)** of copulas.rst, `S = 0`: the limit is finite. -/
theorem power_none {rows : List Row} (hr : ∀ r ∈ rows, r.Legal)
    (h : ∀ r ∈ rows, ∃ p, r.told.Can p) (hS : powerSum rows = 0) :
    ∃ B, Tendsto (fun θ => logLik rows (G θ)) atTop (𝓝 B) := by
  obtain ⟨c, hc⟩ := rows_limit hG hr h
  exact ⟨c, by simpa [hS] using hc⟩

end Family

/-! ## (c): rows that stay below their limit -/

/-- With a range that says something the value is below `D k`. -/
lemma rng_lt {D : ℕ → ℝ → ℝ} {tau : ℝ → ℝ} (hD : Chain D) (ht : Falls tau)
    (pos : ∀ k ≥ 0, ∀ t > 0, 0 < D k t) {r : List (ℝ × ℝ)} (hr : Legal r)
    (h : ∃ p ∈ r, p ≠ (0, 1)) (k : ℕ) {t : ℝ} (h0 : 0 < t) : rng D tau k r t < D k t := by
  obtain ⟨⟨a, b⟩, hp, hne⟩ := h
  have perm := List.perm_cons_erase hp
  have hr' : Legal ((a, b) :: r.erase (a, b)) := fun x hx => hr x (perm.mem_iff.mpr hx)
  obtain ⟨h1, h2, h3⟩ := hr'.head
  simp only at h1 h2 h3
  have tb := ht.nonneg (u := b) ⟨h1.trans_lt h2, h3⟩
  rw [rng_perm perm]
  have le := rng_le hD ht pos _ hr'.tail (Nat.zero_le k) t h0
  have anti := rng_anti hD ht pos hr'.tail (k := k) (by omega)
  have s1 : rng D tau k (r.erase (a, b)) (t + tau b) ≤ rng D tau k (r.erase (a, b)) t :=
    anti.antitoneOn h0 (mem_Ioi.mpr (by linarith)) (by linarith)
  by_cases a0 : a = 0
  · have hb : b < 1 := lt_of_le_of_ne h3 fun e => hne (by rw [a0, e])
    have s2 := anti h0 (mem_Ioi.mpr (by linarith [ht.pos ⟨h1.trans_lt h2, hb⟩] : (0 : ℝ) < t + tau b))
      (by linarith [ht.pos ⟨h1.trans_lt h2, hb⟩])
    simp only [rng, if_pos a0, sub_zero]
    exact s2.trans_le le
  · have ta := ht.nonneg (u := a) ⟨lt_of_le_of_ne h1 (Ne.symm a0), (h2.trans_le h3).le⟩
    have := rng_pos_anti hD ht 0 pos _ hr'.tail k (Nat.zero_le k) (t + tau a) (by linarith)
    simp only [rng, a0, ite_false]
    linarith

/-- The three kinds of row of Theorem 1 (c), each with the limit of its likelihood: seen in one
series, inside every range, one of which says something; or seen in none, with ranges that all start
at 0 or all end at 1, two of which say something. -/
inductive Below : Says → ℝ → Prop
  | one (u : ℝ) (r : List (ℝ × ℝ)) : (∀ p ∈ r, p.1 < u ∧ u < p.2) → (∃ p ∈ r, p ≠ (0, 1)) →
      Below ⟨[u], r⟩ 1
  | low (r : List (ℝ × ℝ)) : (∀ p ∈ r, p.1 = 0) →
      (∃ p q rest, r.Perm (p :: q :: rest) ∧ p ≠ (0, 1) ∧ q ≠ (0, 1)) → Below ⟨[], r⟩ (upper 1 r)
  | high (r : List (ℝ × ℝ)) : (∀ p ∈ r, p.2 = 1) →
      (∃ p q rest, r.Perm (p :: q :: rest) ∧ p ≠ (0, 1) ∧ q ≠ (0, 1)) →
      Below ⟨[], r⟩ (1 - lower r)

lemma other_says {r : List (ℝ × ℝ)} (h : ∃ p q rest, r.Perm (p :: q :: rest) ∧ p ≠ (0, 1) ∧ q ≠ (0, 1))
    (m : ℝ × ℝ) : ∃ x ∈ r.erase m, x ≠ (0, 1) := by
  obtain ⟨p, q, rest, hp, h1, h2⟩ := h
  by_cases e : p = m
  · refine ⟨q, ?_, h2⟩
    rw [← e, (hp.erase p).mem_iff]; simp
  · exact ⟨p, (List.mem_erase_of_ne e).mpr (hp.mem_iff.mpr (by simp)), h1⟩

lemma upper_eq {r : List (ℝ × ℝ)} (hr : Legal r) {p : ℝ × ℝ} (hp : p ∈ r)
    (h : ∀ q ∈ r, p.2 ≤ q.2) : upper 1 r = p.2 := by
  refine le_antisymm ?_ (le_upper (hr p hp).2.2 h)
  clear h hr
  induction r with
  | nil => simp at hp
  | cons q r ih =>
    rcases List.mem_cons.mp hp with rfl | hp
    · exact min_le_left _ _
    · exact (min_le_right _ _).trans (ih hp)

/-- A row of these kinds is below its limit at every parameter. -/
lemma below_limit {G : Gen} (hG : G.Good) {s : Says} {B : ℝ} (hs : s.Legal) (h : Below s B) :
    G.like s < B := by
  have pos : ∀ k ≥ 0, ∀ t > 0, 0 < G.D k t := fun k _ => hG.pos k
  cases h with
  | one u r h1 h2 =>
    have hu : u ∈ Ioo (0 : ℝ) 1 := hs.1 u (by simp)
    have t0 := hG.falls.pos hu
    have lt := rng_lt hG.chain hG.falls pos hs.2 h2 1 t0
    -- `g D 1 = 1`, the slope of `psi (tau u) = u`
    have d1 := (hG.chain 0 (G.tau u) t0).comp u (hG.slope u hu)
    have d2 : HasDerivAt (G.D 0 ∘ G.tau) 1 u := by
      refine (hasDerivAt_id u).congr_of_eventuallyEq ?_
      filter_upwards [isOpen_Ioo.mem_nhds hu] with v hv using hG.inv v ⟨hv.1, hv.2.le⟩
    have e := d1.unique d2
    have := mul_lt_mul_of_pos_left lt (hG.gpos u hu)
    simp only [Gen.like, List.map_cons, List.map_nil, List.prod_cons, List.prod_nil, mul_one,
      List.length_cons, List.length_nil, zero_add, List.sum_cons, List.sum_nil, add_zero]
    simp only [zero_add] at e
    linarith
  | low r h1 h2 =>
    have hr : Legal r := hs.2
    obtain ⟨p, q, rest, hperm, hp, hq⟩ := id h2
    have ne : r.toFinset.Nonempty := ⟨p, by simpa using hperm.mem_iff.mpr (by simp)⟩
    obtain ⟨m, hm, hmin⟩ := r.toFinset.exists_min_image Prod.snd ne
    simp only [List.mem_toFinset] at hm hmin
    rw [upper_eq hr hm hmin]
    have hpr : p ∈ r := hperm.mem_iff.mpr (by simp)
    have p1 : p.2 < 1 := lt_of_le_of_ne (hr p hpr).2.2 fun e => hp (Prod.ext (h1 p hpr) e)
    have m1 : m.2 ∈ Ioo (0 : ℝ) 1 :=
      ⟨(hr m hm).1.trans_lt (hr m hm).2.1, (hmin p hpr).trans_lt p1⟩
    have t0 := hG.falls.pos m1
    have hl : Legal (r.erase m) := fun x hx => hr x (List.mem_of_mem_erase hx)
    have lt := rng_lt hG.chain hG.falls pos hl (other_says h2 m) 0 t0
    simp only [Gen.like, List.map_nil, List.prod_nil, List.length_nil, List.sum_nil, one_mul]
    rw [rng_perm (List.perm_cons_erase hm)]
    obtain ⟨a, b⟩ := m
    have a0 : a = 0 := h1 _ hm
    simp only [rng, a0, ite_true, sub_zero, zero_add] at lt ⊢
    rw [← a0]
    rw [← a0] at lt
    exact lt.trans_eq (hG.inv b ⟨m1.1, m1.2.le⟩)
  | high r h1 h2 =>
    have hr : Legal r := hs.2
    obtain ⟨p, q, rest, hperm, hp, hq⟩ := id h2
    have ne : r.toFinset.Nonempty := ⟨p, by simpa using hperm.mem_iff.mpr (by simp)⟩
    obtain ⟨m, hm, hmax⟩ := r.toFinset.exists_max_image Prod.fst ne
    simp only [List.mem_toFinset] at hm hmax
    have hpr : p ∈ r := hperm.mem_iff.mpr (by simp)
    have low : lower r = m.1 := le_antisymm (lower_le (hr m hm).1 hmax) (le_lower m hm)
    rw [low]
    have p1 : 0 < p.1 := lt_of_le_of_ne (hr p hpr).1 fun e => hp (Prod.ext e.symm (h1 p hpr))
    have m1 : m.1 ∈ Ioo (0 : ℝ) 1 :=
      ⟨p1.trans_le (hmax p hpr), (hr m hm).2.1.trans_le (hr m hm).2.2⟩
    have t0 := hG.falls.pos m1
    have hl : Legal (r.erase m) := fun x hx => hr x (List.mem_of_mem_erase hx)
    have o := other_says h2 m
    -- `D 0` less what the other ranges make of it falls
    have anti : StrictAntiOn (fun t => G.D 0 t - rng G.D G.tau 0 (r.erase m) t) (Ici 0) := by
      refine strictAntiOn_of_deriv_neg (convex_Ici 0) (hG.cont.sub (hG.rng_cont _ hl))
        fun t ht => ?_
      rw [interior_Ici] at ht
      rw [((hG.chain 0 t ht).fun_sub (rng_slope hG.chain hG.falls 0 _ hl t ht)).deriv]
      linarith [rng_lt hG.chain hG.falls pos hl o 1 ht]
    have lt := anti (mem_Ici.mpr le_rfl) (mem_Ici.mpr t0.le) t0
    simp only [Gen.like, List.map_nil, List.prod_nil, List.length_nil, List.sum_nil, one_mul]
    rw [rng_perm (List.perm_cons_erase hm)]
    obtain ⟨a, b⟩ := m
    have b1 : b = 1 := h1 _ hm
    subst b1
    simp only at m1 t0
    simp only [rng, m1.1.ne', ite_false, zero_add, hG.falls.one] at lt ⊢
    rw [hG.zero, hG.inv a ⟨m1.1, m1.2.le⟩] at lt
    linarith

section Family

variable {G : ℝ → Gen} {γ : ℝ → ℝ} (hG : Runs G γ)
include hG

/-- Its likelihood tends to that limit, which is above 0. -/
lemma below_tends {s : Says} {B : ℝ} (hs : s.Legal) (h : Below s B) :
    0 < B ∧ Tendsto (fun θ => (G θ).like s) atTop (𝓝 B) := by
  cases h with
  | one u r h1 h2 =>
    have hu : u ∈ Ioo (0 : ℝ) 1 := hs.1 u (by simp)
    have hc : (⟨[u], r⟩ : Says).Can u := ⟨by simp, fun p hp => ⟨(h1 p hp).1.le, (h1 p hp).2.le⟩⟩
    have lim := seen_limit hG hs (by simp) hc
    have flatt : ∀ q : List (ℝ × ℝ), (∀ p ∈ q, p.1 < u ∧ u < p.2) →
        rng (logs (γ u)) flat 1 (q.map (place u)) 1 = logs (γ u) 1 1 := by
      intro q hq
      induction q with
      | nil => rfl
      | cons p q ih =>
        have hp := hq p List.mem_cons_self
        simp only [List.map_cons, place, hp.1.ne, hp.2.ne', ite_false, rng, ite_true, sub_zero,
          flat_one, add_zero]
        exact ih fun x hx => hq x (List.mem_cons_of_mem _ hx)
    simp only [List.length_cons, List.length_nil, zero_add, Nat.sub_self, pow_zero, div_one,
      pow_one, Nat.cast_one, flatt r h1] at lim
    refine ⟨one_pos, ?_⟩
    convert lim using 2
    have := (hG.gpos u hu).ne'
    simp [logs, this]
  | low r h1 h2 =>
    have hr : Legal r := hs.2
    have l0 : lower r = 0 :=
      le_antisymm (lower_le le_rfl fun p hp => (h1 p hp).le) (lower_nonneg r)
    have up : 0 < upper 1 r := by
      clear h2 l0 h1
      induction r with
      | nil => exact one_pos
      | cons p r ih => exact lt_min (hr.head.1.trans_lt hr.head.2.1) (ih ⟨by simp, hr.tail⟩ hr.tail)
    have := ranges_limit hG r hr
    rw [shared, l0, sub_zero, max_eq_right up.le] at this
    exact ⟨up, this⟩
  | high r h1 h2 =>
    have hr : Legal r := hs.2
    have u1 : upper 1 r = 1 := by
      refine le_antisymm ?_ (le_upper le_rfl fun p hp => (h1 p hp).ge)
      clear h1 h2 hr hs
      induction r with
      | nil => exact le_rfl
      | cons p r ih => exact (min_le_right _ _).trans ih
    have low : lower r < 1 := by
      clear h2 u1 h1
      induction r with
      | nil => exact one_pos
      | cons p r ih => exact max_lt (hr.head.2.1.trans_le hr.head.2.2) (ih ⟨by simp, hr.tail⟩ hr.tail)
    have := ranges_limit hG r hr
    rw [shared, u1, max_eq_right (by linarith)] at this
    exact ⟨by linarith, this⟩

/-- **Theorem 1 (c)** of copulas.rst. If every row is of one of the kinds of `Below`, the
log-likelihood tends to a limit and is below it at every parameter: there is no best answer. -/
theorem below_everywhere {rows : List Row} (hr : ∀ r ∈ rows, r.Legal) (h0 : rows ≠ [])
    (h : ∀ r ∈ rows, ∃ B, Below r.told B) :
    ∃ L, Tendsto (fun θ => logLik rows (G θ)) atTop (𝓝 L) ∧
      ∀ g : Gen, g.Good → logLik rows g < L := by
  have all : ∃ L, Tendsto (fun θ => logLik rows (G θ)) atTop (𝓝 L) ∧
      ∀ g : Gen, g.Good → logLik rows g ≤ L ∧ (rows ≠ [] → logLik rows g < L) := by
    clear h0
    induction rows with
    | nil => exact ⟨0, by simp [logLik], fun g _ => by simp [logLik]⟩
    | cons r rows ih =>
      obtain ⟨L, h1, h2⟩ := ih (fun q hq => hr q (List.mem_cons_of_mem _ hq))
        fun q hq => h q (List.mem_cons_of_mem _ hq)
      obtain ⟨B, hB⟩ := h r List.mem_cons_self
      obtain ⟨l1, l2⟩ := hr r List.mem_cons_self
      obtain ⟨b0, t⟩ := below_tends hG l1 hB
      have lt : ∀ g : Gen, g.Good → logLik (r :: rows) g < r.n * Real.log B + L := by
        intro g hg
        have a := Real.log_lt_log (hg.like_pos l1) (below_limit hg l1 hB)
        have b := (h2 g hg).1
        simp only [logLik, List.map_cons, List.sum_cons] at b ⊢
        nlinarith
      refine ⟨r.n * Real.log B + L, ?_, fun g hg => ⟨(lt g hg).le, fun _ => lt g hg⟩⟩
      simpa [logLik] using ((t.log b0.ne').const_mul r.n).add h1
  obtain ⟨L, h1, h2⟩ := all
  exact ⟨L, h1, fun g hg => (h2 g hg).2 h0⟩

end Family

/-! ## The last statement -/

/-- **Theorem 1** of copulas.rst, last statement, for a range `θ ≥ θ₀` with one end that is not
reached. With a finite limit `B` there is a best answer exactly if some parameter is as good as
it. -/
theorem best_iff_reaches {f : ℝ → ℝ} {t0 B : ℝ} (hc : ContinuousOn f (Ici t0))
    (hB : Tendsto f atTop (𝓝 B)) :
    (∃ t ∈ Ici t0, ∀ s ∈ Ici t0, f s ≤ f t) ↔ ∃ t ∈ Ici t0, B ≤ f t := by
  constructor
  · rintro ⟨t, ht, h⟩
    exact ⟨t, ht, le_of_tendsto hB ((eventually_ge_atTop t0).mono fun s hs => h s hs)⟩
  · rintro ⟨t, ht, h⟩
    rcases h.eq_or_lt with h | h
    · by_cases hx : ∃ x ∈ Ici t0, B < f x
      · obtain ⟨x, hx, hlt⟩ := hx
        obtain ⟨M, hM⟩ := (hB.eventually_lt_const hlt).exists_forall_of_atTop
        obtain ⟨y, hy, hmax⟩ := isCompact_Icc.exists_isMaxOn
          (nonempty_Icc.mpr (hx.trans (le_max_left x M)))
          (hc.mono Icc_subset_Ici_self)
        refine ⟨y, hy.1, fun s hs => ?_⟩
        rcases le_total s (max x M) with h1 | h1
        · exact hmax ⟨hs, h1⟩
        · exact (hM s ((le_max_right _ _).trans h1)).le.trans (hmax ⟨hx, le_max_left _ _⟩)
      · push Not at hx
        exact ⟨t, ht, fun s hs => (hx s hs).trans_eq h⟩
    · obtain ⟨M, hM⟩ := (hB.eventually_lt_const h).exists_forall_of_atTop
      obtain ⟨y, hy, hmax⟩ := isCompact_Icc.exists_isMaxOn
        (nonempty_Icc.mpr (ht.trans (le_max_left t M)))
        (hc.mono Icc_subset_Ici_self)
      refine ⟨y, hy.1, fun s hs => ?_⟩
      rcases le_total s (max t M) with h1 | h1
      · exact hmax ⟨hs, h1⟩
      · exact (hM s ((le_max_right _ _).trans h1)).le.trans (hmax ⟨ht, le_max_left _ _⟩)

/-- With the limit minus infinity there is a best answer. -/
theorem best_of_falling {f : ℝ → ℝ} {t0 : ℝ} (hc : ContinuousOn f (Ici t0))
    (hB : Tendsto f atTop atBot) : ∃ t ∈ Ici t0, ∀ s ∈ Ici t0, f s ≤ f t := by
  obtain ⟨M, hM⟩ := (hB.eventually_lt_atBot (f t0)).exists_forall_of_atTop
  obtain ⟨y, hy, hmax⟩ := isCompact_Icc.exists_isMaxOn (nonempty_Icc.mpr (le_max_left t0 M))
    (hc.mono Icc_subset_Ici_self)
  refine ⟨y, hy.1, fun s hs => ?_⟩
  rcases le_total s (max t0 M) with h1 | h1
  · exact hmax ⟨hs, h1⟩
  · exact (hM s ((le_max_right _ _).trans h1)).le.trans (hmax ⟨le_rfl, le_max_left _ _⟩)

/-- With the limit infinity there is none. -/
theorem none_of_rising {f : ℝ → ℝ} {t0 : ℝ} (hB : Tendsto f atTop atTop) :
    ¬∃ t ∈ Ici t0, ∀ s ∈ Ici t0, f s ≤ f t := by
  rintro ⟨t, ht, h⟩
  obtain ⟨s, h1, h2⟩ := ((hB.eventually_gt_atTop (f t)).and (eventually_ge_atTop t0)).exists
  exact absurd (h s h2) (not_le.mpr h1)

end Surpyval.CopulasRows

#print axioms Surpyval.CopulasRows.ruled_out
#print axioms Surpyval.CopulasRows.power_up
#print axioms Surpyval.CopulasRows.power_down
#print axioms Surpyval.CopulasRows.power_none
#print axioms Surpyval.CopulasRows.below_everywhere
#print axioms Surpyval.CopulasRows.best_iff_reaches
