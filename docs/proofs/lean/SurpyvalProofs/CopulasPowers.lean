import SurpyvalProofs.CopulasLimits

/-!
# What a row does as a copula tends to perfect dependence

`docs/proofs/copulas.rst`, Lemmas 2 and 3, for any family of Archimedean copulas with the three
properties of `Runs`: a row that perfect dependence rules out has a likelihood that falls as
`e^(-d θ)`, and any other that of a power of `θ` times a number above 0.
-/

open Set Filter Topology

namespace Surpyval.CopulasRows

/-- A family that runs to perfect dependence as `θ → ∞`: seen from one probability `u`, `tau` at a
larger one is smaller by more than a power; `g / tau` is `θ / γ`; and `psi` at `t` times `tau u` is
`u` less `γ log t / θ`. -/
structure Runs (G : ℝ → Gen) (γ : ℝ → ℝ) : Prop where
  good : ∀ᶠ θ in atTop, (G θ).Good
  gpos : ∀ u ∈ Ioo (0 : ℝ) 1, 0 < γ u
  ratio : ∀ u ∈ Ioo (0 : ℝ) 1, Tendsto (fun θ => (G θ).g u / (θ * (G θ).tau u)) atTop (𝓝 (γ u)⁻¹)
  apart : ∀ u w, 0 < u → u < w → w ≤ 1 →
    ∃ d > 0, ∀ᶠ θ in atTop, (G θ).tau w ≤ Real.exp (-(d * θ)) * (G θ).tau u
  near : ∀ u ∈ Ioo (0 : ℝ) 1, ∀ t > 0,
    Tendsto (fun θ => θ * ((G θ).D 0 (t * (G θ).tau u) - u)) atTop (𝓝 (-(γ u * Real.log t)))

/-- Some probability is in all that the row says. -/
def Says.Can (s : Says) (p : ℝ) : Prop := (∀ u ∈ s.seen, u = p) ∧ Holds p s.ranges

/-- The ranges share an interval of positive length. -/
def Room (r : List (ℝ × ℝ)) : Prop := ∃ x y, x < y ∧ ∀ p ∈ r, p.1 ≤ x ∧ y ≤ p.2

/-- The power of `θ` that a row goes with. -/
noncomputable def Says.power (s : Says) : ℝ :=
  open Classical in if s.seen ≠ [] then (s.seen.length : ℝ) - 1 else if Room s.ranges then 0 else -1

/-! ## The scaled chain at `u` -/

/-- `θ (psi - u)` and its derivatives, in the number of times `tau u`. -/
noncomputable def scaled (G : ℝ → Gen) (u θ : ℝ) : ℕ → ℝ → ℝ
  | 0, t => θ * ((G θ).D 0 (t * (G θ).tau u) - u)
  | k + 1, t => θ * (G θ).tau u ^ (k + 1) * (G θ).D (k + 1) (t * (G θ).tau u)

/-- What it tends to: `-γ log t` and its derivatives. -/
noncomputable def logs (c : ℝ) : ℕ → ℝ → ℝ
  | 0, t => -(c * Real.log t)
  | k + 1, t => c * k.factorial / t ^ (k + 1)

lemma logs_chain (c : ℝ) : Chain (logs c) := by
  intro k t ht
  cases k with
  | zero =>
    refine ((Real.hasDerivAt_log ht.ne').const_mul c).fun_neg.congr_deriv ?_
    simp [logs, div_eq_mul_inv]
  | succ k =>
    have := (((hasDerivAt_id t).fun_pow (k + 1)).fun_inv (pow_ne_zero (k + 1) ht.ne')).const_mul
      (c * k.factorial)
    refine (this.congr_of_eventuallyEq (Eventually.of_forall fun s => ?_)).congr_deriv ?_
    · simp [logs, div_eq_mul_inv]
    · simp only [logs, id, Nat.factorial_succ, Nat.add_one_sub_one, Nat.cast_mul]
      have := ht.ne'
      field_simp
      ring

lemma logs_pos {c : ℝ} (hc : 0 < c) : ∀ k ≥ 1, ∀ t > 0, 0 < logs c k t := by
  intro k hk t ht
  obtain ⟨k, rfl⟩ := Nat.exists_eq_succ_of_ne_zero (by omega : k ≠ 0)
  simp only [logs]
  have : 0 < (k.factorial : ℝ) := by exact_mod_cast k.factorial_pos
  positivity

lemma logs_far (c : ℝ) : ∀ k ≥ 1, Tendsto (logs c k) atTop (𝓝 0) := by
  intro k hk
  obtain ⟨k, rfl⟩ := Nat.exists_eq_succ_of_ne_zero (by omega : k ≠ 0)
  exact tendsto_const_nhds.div_atTop (tendsto_pow_atTop (by omega))

section Family

variable {G : ℝ → Gen} {γ : ℝ → ℝ} (hG : Runs G γ)
include hG

lemma scaled_chain {u : ℝ} (hu : u ∈ Ioo (0 : ℝ) 1) : ∀ᶠ θ in atTop, Chain (scaled G u θ) := by
  filter_upwards [hG.good] with θ h k t ht
  have hp := h.falls.pos hu
  have inner : HasDerivAt (fun t => t * (G θ).tau u) ((G θ).tau u) t := by
    simpa using (hasDerivAt_id t).mul_const ((G θ).tau u)
  have d := (h.chain k (t * (G θ).tau u) (mul_pos ht hp)).comp t inner
  cases k with
  | zero =>
    refine ((d.sub_const u).const_mul θ).congr_deriv ?_
    simp [scaled]; ring
  | succ k =>
    refine (d.const_mul (θ * (G θ).tau u ^ (k + 1))).congr_deriv ?_
    simp only [scaled]; ring

lemma scaled_pos {u : ℝ} (hu : u ∈ Ioo (0 : ℝ) 1) :
    ∀ᶠ θ in atTop, ∀ k ≥ 1, ∀ t > 0, 0 < scaled G u θ k t := by
  filter_upwards [hG.good, eventually_gt_atTop 0] with θ h h0 k hk t ht
  obtain ⟨k, rfl⟩ := Nat.exists_eq_succ_of_ne_zero (by omega : k ≠ 0)
  have hp := h.falls.pos hu
  exact mul_pos (mul_pos h0 (pow_pos hp _)) (h.pos _ _ (mul_pos ht hp))

lemma shifts {u : ℝ} (hu : u ∈ Ioo (0 : ℝ) 1) :
    Shifts atTop (fun θ w => (G θ).tau w / (G θ).tau u) u where
  falls := by
    filter_upwards [hG.good] with θ h
    have hp := h.falls.pos hu
    exact ⟨by rw [h.falls.one, zero_div], fun a ha b hb hab =>
      div_lt_div_of_pos_right (h.falls.anti ha hb hab) hp⟩
  below := by
    intro a ha hau
    obtain ⟨d, hd, he⟩ := hG.apart a u ha hau hu.2.le
    refine tendsto_atTop_mono' atTop ?_
      (Real.tendsto_exp_atTop.comp (tendsto_id.const_mul_atTop hd))
    filter_upwards [hG.good, he] with θ h h1
    have hp := h.falls.pos hu
    rw [le_div_iff₀ hp]
    calc Real.exp (d * θ) * (G θ).tau u
        ≤ Real.exp (d * θ) * (Real.exp (-(d * θ)) * (G θ).tau a) :=
          mul_le_mul_of_nonneg_left h1 (Real.exp_pos _).le
      _ = (G θ).tau a := by rw [← mul_assoc, ← Real.exp_add]; simp
  here := by
    filter_upwards [hG.good] with θ h
    exact div_self (h.falls.pos hu).ne'
  above := by
    intro b hub hb
    obtain ⟨d, hd, he⟩ := hG.apart u b hu.1 hub hb
    have lim : Tendsto (fun θ => Real.exp (-(d * θ))) atTop (𝓝 0) :=
      Real.tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.const_mul_atTop hd)
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds lim ?_ ?_
    · filter_upwards [hG.good] with θ h
      exact div_nonneg (h.falls.nonneg ⟨hu.1.trans hub, hb⟩) (h.falls.pos hu).le
    · filter_upwards [hG.good, he] with θ h h1
      rwa [div_le_iff₀ (h.falls.pos hu)]

end Family

/-! ## Scaling the ranges -/

/-- What the ranges make of the constant 1. -/
noncomputable def ones : List (ℝ × ℝ) → ℝ
  | [] => 1
  | (a, _) :: r => ones r - if a = 0 then 0 else ones r

lemma rng_affine {D F : ℕ → ℝ → ℝ} {tau : ℝ → ℝ} {k : ℕ} {c m e : ℝ} (hm : m ≠ 0)
    (h : ∀ s, F k s = c * D k (s * m) + e) (r : List (ℝ × ℝ)) :
    ∀ s, rng F (fun w => tau w / m) k r s = c * rng D tau k r (s * m) + e * ones r := by
  induction r with
  | nil => intro s; simp [rng, ones, h]
  | cons p r ih =>
    obtain ⟨a, b⟩ := p
    intro s
    simp only [rng, ones, ih, add_mul, div_mul_cancel₀ _ hm]
    split_ifs <;> ring

/-! ## A row that is not ruled out -/

section Family

variable {G : ℝ → Gen} {γ : ℝ → ℝ} (hG : Runs G γ)
include hG

/-- **Lemma 2** of copulas.rst, `k ≥ 1`: `k` series are seen, all at `u`, and every range holds `u`.
The likelihood over `θ^(k - 1)` tends to a number above 0. -/
theorem seen_limit {s : Says} (hs : s.Legal) (h0 : s.seen ≠ []) {u : ℝ} (hc : s.Can u) :
    Tendsto (fun θ => (G θ).like s / θ ^ (s.seen.length - 1)) atTop
      (𝓝 ((γ u)⁻¹ ^ s.seen.length *
        rng (logs (γ u)) flat s.seen.length (s.ranges.map (place u)) s.seen.length)) := by
  obtain ⟨seen, r⟩ := s
  have eq : seen = List.replicate seen.length u := List.eq_replicate_iff.mpr ⟨rfl, hc.1⟩
  set k := seen.length with hk
  have hk1 : 1 ≤ k := List.length_pos_iff.mpr h0
  have hu : u ∈ Ioo (0 : ℝ) 1 := by
    obtain ⟨v, hv⟩ := List.exists_mem_of_ne_nil _ h0
    rw [← hc.1 v hv]; exact hs.1 v hv
  have main := rng_limit (scaled_chain hG hu) (scaled_pos hG hu) (logs_chain (γ u))
    (by simpa [scaled, logs] using hG.near u hu) (logs_far (γ u)) (shifts hG hu) hu.1 hk1 r hs.2
    hc.2 (k : ℝ) (by exact_mod_cast hk1) (fun _ => (k : ℝ)) tendsto_const_nhds
  refine (((hG.ratio u hu).pow k).mul main).congr' ?_
  filter_upwards [hG.good, eventually_gt_atTop 0] with θ h ht
  have hp := h.falls.pos hu
  have sc := rng_affine (D := (G θ).D) (F := scaled G u θ) (tau := (G θ).tau) (k := k)
    (c := θ * (G θ).tau u ^ k) (m := (G θ).tau u) (e := 0) hp.ne' (fun s => by
      obtain ⟨j, hj⟩ := Nat.exists_eq_succ_of_ne_zero (by omega : k ≠ 0)
      rw [hj]; simp [scaled]) r k
  rw [sc, zero_mul, add_zero]
  have pr : (seen.map (G θ).g).prod = (G θ).g u ^ k := by
    rw [eq]; simp [hk]
  have su : (seen.map (G θ).tau).sum = k * (G θ).tau u := by
    rw [eq]; simp [hk]
  simp only [Gen.like]
  rw [pr, su, ← hk, div_pow, mul_pow]
  obtain ⟨j, hj⟩ := Nat.exists_eq_succ_of_ne_zero (by omega : k ≠ 0)
  rw [hj]
  have := hp.ne'
  have := ht.ne'
  simp only [Nat.succ_eq_add_one, Nat.add_sub_cancel]
  field_simp
  ring

lemma seen_limit_pos {s : Says} (hs : s.Legal) (h0 : s.seen ≠ []) {u : ℝ} (hc : s.Can u) :
    0 < (γ u)⁻¹ ^ s.seen.length *
      rng (logs (γ u)) flat s.seen.length (s.ranges.map (place u)) s.seen.length := by
  have hu : u ∈ Ioo (0 : ℝ) 1 := by
    obtain ⟨v, hv⟩ := List.exists_mem_of_ne_nil _ h0
    rw [← hc.1 v hv]; exact hs.1 v hv
  have hk1 : 1 ≤ s.seen.length := List.length_pos_iff.mpr h0
  exact mul_pos (pow_pos (inv_pos.mpr (hG.gpos u hu)) _)
    (rng_pos_anti (logs_chain _) flat_falls 1 (logs_pos (hG.gpos u hu)) _
      (place_legal fun p hp => (hs.2 p hp).2.1) _ hk1 _ (by exact_mod_cast hk1))

/-- `psi` of a bounded number of times `tau m` tends to `m`. -/
lemma psi_near {m : ℝ} (hm : m ∈ Ioc (0 : ℝ) 1) (n : ℕ) {T : ℝ → ℝ}
    (h1 : ∀ᶠ θ in atTop, (G θ).tau m ≤ T θ) (h2 : ∀ᶠ θ in atTop, T θ ≤ (n + 1) * (G θ).tau m) :
    Tendsto (fun θ => (G θ).D 0 (T θ)) atTop (𝓝 m) := by
  have low : Tendsto (fun θ => (G θ).D 0 ((n + 1) * (G θ).tau m)) atTop (𝓝 m) := by
    rcases hm.2.eq_or_lt with rfl | h
    · refine tendsto_const_nhds.congr' ?_
      filter_upwards [hG.good] with θ g
      rw [g.falls.one, mul_zero, g.zero]
    · have a := (hG.near m ⟨hm.1, h⟩ (n + 1) (by positivity)).mul tendsto_inv_atTop_zero
      rw [mul_zero] at a
      have b := a.add_const m
      rw [zero_add] at b
      refine b.congr' ?_
      filter_upwards [eventually_gt_atTop 0] with θ ht
      field_simp
      ring
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' low tendsto_const_nhds ?_ ?_
  · filter_upwards [hG.good, h1, h2] with θ g a b
    have n0 := g.falls.nonneg hm
    exact (g.rng_anti0 (r := []) (fun _ h => by simp at h)).antitoneOn (mem_Ici.mpr (n0.trans a))
      (mem_Ici.mpr (by positivity)) b
  · filter_upwards [hG.good, h1] with θ g a
    have n0 := g.falls.nonneg hm
    calc (G θ).D 0 (T θ) ≤ (G θ).D 0 ((G θ).tau m) :=
          (g.rng_anti0 (r := []) (fun _ h => by simp at h)).antitoneOn (mem_Ici.mpr n0)
            (mem_Ici.mpr (n0.trans a)) a
      _ = m := g.inv m hm

end Family

/-- The highest number below all upper ends and `m`, and the lowest above all lower ends and 0. -/
noncomputable def upper (m : ℝ) (r : List (ℝ × ℝ)) : ℝ := r.foldr (fun p x => min p.2 x) m
noncomputable def lower (r : List (ℝ × ℝ)) : ℝ := r.foldr (fun p x => max p.1 x) 0

/-- The length of what the ranges and `[0, m]` share. -/
noncomputable def shared (m : ℝ) (r : List (ℝ × ℝ)) : ℝ := max 0 (upper m r - lower r)

lemma upper_min (m b : ℝ) (r : List (ℝ × ℝ)) : upper (min m b) r = min b (upper m r) := by
  induction r with
  | nil => simp [upper, min_comm]
  | cons p r ih => simp only [upper, List.foldr_cons] at ih ⊢; rw [ih]; exact min_left_comm _ _ _

lemma lower_nonneg (r : List (ℝ × ℝ)) : 0 ≤ lower r := by
  induction r with
  | nil => exact le_rfl
  | cons p r ih => exact ih.trans (le_max_right _ _)

lemma shared_cons {m a b : ℝ} (hab : a < b) (r : List (ℝ × ℝ)) :
    shared m ((a, b) :: r) = shared (min m b) r - if a = 0 then 0 else shared (min m a) r := by
  have l0 := lower_nonneg r
  have e : shared m ((a, b) :: r) = max 0 (min b (upper m r) - max a (lower r)) := rfl
  rw [e, shared, shared, upper_min, upper_min]
  split_ifs with h
  · rw [h, max_eq_right l0, sub_zero]
  · rcases le_total a (lower r) with h1 | h1 <;> rcases le_total b (upper m r) with h2 | h2 <;>
      rcases le_total a (upper m r) with h3 | h3 <;>
      simp only [min_def, max_def] <;> split_ifs <;> linarith

lemma le_upper {x m : ℝ} {r : List (ℝ × ℝ)} (hm : x ≤ m) (h : ∀ p ∈ r, x ≤ p.2) :
    x ≤ upper m r := by
  induction r with
  | nil => exact hm
  | cons p r ih =>
    exact le_min (h p List.mem_cons_self)
      (ih fun q hq => h q (List.mem_cons_of_mem _ hq))

lemma lower_le {x : ℝ} {r : List (ℝ × ℝ)} (hx : 0 ≤ x) (h : ∀ p ∈ r, p.1 ≤ x) : lower r ≤ x := by
  induction r with
  | nil => exact hx
  | cons p r ih =>
    exact max_le (h p List.mem_cons_self)
      (ih fun q hq => h q (List.mem_cons_of_mem _ hq))

lemma le_lower {r : List (ℝ × ℝ)} : ∀ p ∈ r, p.1 ≤ lower r := by
  induction r with
  | nil => simp
  | cons p r ih =>
    intro q hq
    rcases List.mem_cons.mp hq with rfl | h
    · exact le_max_left _ _
    · exact (ih q h).trans (le_max_right _ _)

lemma shared_pos {r : List (ℝ × ℝ)} (hr : Legal r) (h : Room r) : 0 < shared 1 r := by
  obtain ⟨x, y, hxy, hp⟩ := h
  have : lower r < upper 1 r := by
    rcases r with _ | ⟨p, r⟩
    · norm_num [lower, upper]
    · have h1 := hr p List.mem_cons_self
      have h2 := hp p List.mem_cons_self
      exact (lower_le (h1.1.trans h2.1) fun q hq => (hp q hq).1).trans_lt
        (hxy.trans_le (le_upper (h2.2.trans h1.2.2) fun q hq => (hp q hq).2))
  exact lt_max_of_lt_right (sub_pos.mpr this)

section Family

variable {G : ℝ → Gen} {γ : ℝ → ℝ} (hG : Runs G γ)
include hG

/-- Rows seen in no series: the likelihood tends to the length that the ranges share. -/
theorem ranges_limit (r : List (ℝ × ℝ)) (hr : Legal r) :
    Tendsto (fun θ => (G θ).like ⟨[], r⟩) atTop (𝓝 (shared 1 r)) := by
  have main : ∀ m ∈ Ioc (0 : ℝ) 1, ∀ n : ℕ, ∀ T : ℝ → ℝ, (∀ᶠ θ in atTop, (G θ).tau m ≤ T θ) →
      (∀ᶠ θ in atTop, T θ ≤ (n + 1) * (G θ).tau m) →
      Tendsto (fun θ => rng (G θ).D (G θ).tau 0 r (T θ)) atTop (𝓝 (shared m r)) := by
    induction r with
    | nil =>
      intro m hm n T h1 h2
      have : shared m [] = m := by simp [shared, upper, lower, hm.1.le]
      rw [this]
      exact psi_near hG hm n h1 h2
    | cons p r ih =>
      obtain ⟨a, b⟩ := p
      obtain ⟨p1, p2, p3⟩ := hr.head
      simp only at p1 p2 p3
      intro m hm n T h1 h2
      have step : ∀ v ∈ Ioc (0 : ℝ) 1,
          Tendsto (fun θ => rng (G θ).D (G θ).tau 0 r (T θ + (G θ).tau v)) atTop
            (𝓝 (shared (min m v) r)) := by
        intro v hv
        have hm' : min m v ∈ Ioc (0 : ℝ) 1 := ⟨lt_min hm.1 hv.1, (min_le_left _ _).trans hm.2⟩
        refine ih hr.tail (min m v) hm' (n + 1) _ ?_ ?_
        · filter_upwards [hG.good, h1] with θ g a1
          have a2 := g.falls.nonneg hm
          have a3 := g.falls.nonneg hv
          rcases min_choice m v with e | e <;> rw [e] <;> linarith
        · filter_upwards [hG.good, h2] with θ g a1
          have a2 := g.falls.anti.antitoneOn hm' hm (min_le_left _ _)
          have a3 := g.falls.anti.antitoneOn hm' hv (min_le_right _ _)
          have : ((n : ℝ) + 1) * (G θ).tau m ≤ (n + 1) * (G θ).tau (min m v) :=
            mul_le_mul_of_nonneg_left a2 (by positivity)
          push_cast
          linarith
      have tb := step b ⟨p1.trans_lt p2, p3⟩
      rw [shared_cons p2]
      by_cases a0 : a = 0
      · simpa [rng, a0] using tb
      · have ta := step a ⟨lt_of_le_of_ne p1 (Ne.symm a0), (p2.trans_le p3).le⟩
        simpa [rng, a0] using tb.sub ta
  have := main 1 ⟨one_pos, le_rfl⟩ 0 (fun _ => 0)
    (hG.good.mono fun θ g => by rw [g.falls.one])
    (hG.good.mono fun θ g => by rw [g.falls.one, mul_zero])
  simpa [Gen.like] using this

omit hG in
/-- Ranges that hold one probability and have no room have it for an upper and for a lower end. -/
lemma ends_there {r : List (ℝ × ℝ)} {u : ℝ} (hu : Holds u r) (hn : ¬Room r) :
    (∃ p ∈ r, p.2 = u) ∧ ∃ p ∈ r, p.1 = u := by
  constructor
  · by_contra h
    push Not at h
    refine hn ⟨u, upper (u + 1) r, ?_, fun p hp => ⟨(hu p hp).1, ?_⟩⟩
    · clear hn
      induction r with
      | nil => simp [upper]
      | cons p r ih =>
        exact lt_min (lt_of_le_of_ne (hu p List.mem_cons_self).2 (h p List.mem_cons_self).symm)
          (ih (fun q hq => hu q (List.mem_cons_of_mem _ hq))
            fun q hq => h q (List.mem_cons_of_mem _ hq))
    · clear hn h hu
      induction r with
      | nil => simp at hp
      | cons q r ih =>
        rcases List.mem_cons.mp hp with rfl | hp
        · exact min_le_left _ _
        · exact (min_le_right _ _).trans (ih hp)
  · by_contra h
    push Not at h
    refine hn ⟨r.foldr (fun p x => max p.1 x) (u - 1), u, ?_, fun p hp => ⟨?_, (hu p hp).2⟩⟩
    · clear hn
      induction r with
      | nil => simp
      | cons p r ih =>
        exact max_lt (lt_of_le_of_ne (hu p List.mem_cons_self).1 (h p List.mem_cons_self))
          (ih (fun q hq => hu q (List.mem_cons_of_mem _ hq))
            fun q hq => h q (List.mem_cons_of_mem _ hq))
    · clear hn h hu
      induction r with
      | nil => simp at hp
      | cons q r ih =>
        rcases List.mem_cons.mp hp with rfl | hp
        · exact le_max_left _ _
        · exact (ih hp).trans (le_max_right _ _)

/-- **Lemma 2** of copulas.rst, `k = 0`: no series is seen, and the ranges share `u` only. The
likelihood times `θ` tends to a number above 0. -/
theorem touch_limit' {r : List (ℝ × ℝ)} (hr : Legal r) {u : ℝ} (hu : Holds u r) (hn : ¬Room r) :
    ∃ a b rest, r.Perm ((a, u) :: (u, b) :: rest) ∧ a < u ∧ u < b ∧
      0 < rng (logs (γ u)) flat 0 (rest.map (place u)) 1
        - rng (logs (γ u)) flat 0 (rest.map (place u)) 2 ∧
      Tendsto (fun θ => θ * (G θ).like ⟨[], r⟩) atTop
        (𝓝 (rng (logs (γ u)) flat 0 (rest.map (place u)) 1
          - rng (logs (γ u)) flat 0 (rest.map (place u)) 2)) := by
  obtain ⟨⟨p, hp, e1⟩, q, hq, e2⟩ := ends_there hu hn
  obtain ⟨a, b'⟩ := p
  obtain ⟨a', b⟩ := q
  simp only at e1 e2
  subst e1
  have p1 := hr _ hp
  have q1 := hr _ hq
  simp only at p1 q1
  rw [e2] at q1 hq
  have hu1 : b' ∈ Ioo (0 : ℝ) 1 := ⟨p1.1.trans_lt p1.2.1, q1.2.1.trans_le q1.2.2⟩
  have hne : (b', b) ≠ (a, b') := fun h => by
    have := (Prod.mk.inj h).1; linarith [p1.2.1]
  have hq' : (b', b) ∈ r.erase (a, b') := (List.mem_erase_of_ne hne).mpr hq
  set rest := (r.erase (a, b')).erase (b', b) with hrest
  have perm : r.Perm ((a, b') :: (b', b) :: rest) :=
    (List.perm_cons_erase hp).trans ((List.perm_cons_erase hq').cons _)
  have hr' : Legal ((a, b') :: (b', b) :: rest) := fun x hx => hr x (perm.mem_iff.mpr hx)
  have hu' : Holds b' rest := fun x hx => hu x (perm.mem_iff.mpr (by simp [hx]))
  have hl : Legal rest := hr'.tail.tail
  have c1 := scaled_chain hG hu1
  have c2 := scaled_pos hG hu1
  have c3 : ∀ t > 0, Tendsto (fun θ => scaled G b' θ 0 t) atTop (𝓝 (logs (γ b') 0 t)) := by
    simpa [scaled, logs] using hG.near b' hu1
  have sh := shifts hG hu1
  have up := sh.above b q1.2.1 q1.2.2
  have d1 := rng_diff_limit c1 c2 (logs_chain (γ b')) c3 (logs_far (γ b')) sh hu1.1 rest hl hu'
    1 one_pos 2 two_pos (fun θ => 1 + (G θ).tau b / (G θ).tau b') (fun _ => 2)
    (by simpa using up.const_add 1) tendsto_const_nhds
  have falls := rng_anti (logs_chain (γ b')) flat_falls (logs_pos (hG.gpos b' hu1))
    (place_legal (u := b') (r := rest) fun p hp => (hl p hp).2.1) (k := 0) (by omega)
    (mem_Ioi.mpr one_pos) (mem_Ioi.mpr two_pos) one_lt_two
  refine ⟨a, b, rest, perm, p1.2.1, q1.2.1, sub_pos.mpr falls, ?_⟩
  -- the part with the lower end of the first range
  have d2 : Tendsto (fun θ => if a = 0 then 0 else
      rng (scaled G b' θ) (fun w => (G θ).tau w / (G θ).tau b') 0 rest
        ((G θ).tau a / (G θ).tau b' + (G θ).tau b / (G θ).tau b')
      - rng (scaled G b' θ) (fun w => (G θ).tau w / (G θ).tau b') 0 rest
        ((G θ).tau a / (G θ).tau b' + 1)) atTop (𝓝 0) := by
    by_cases a0 : a = 0
    · simp [a0]
    · simp only [a0, ite_false]
      have big := sh.below a (lt_of_le_of_ne p1.1 (Ne.symm a0)) p1.2.1
      have f := far_out c1 c2 (chain_limit c1 c2 (logs_chain _) c3) (logs_far (γ b')) le_rfl big
      have w := ((up.sub_const 1).abs).mul f
      rw [mul_zero] at w
      refine squeeze_zero_norm' ?_ w
      filter_upwards [c1, c2, sh.falls, big.eventually_gt_atTop 0, hG.good] with θ i1 i2 i3 i4 g
      have nb := i3.nonneg (u := b) ⟨hu1.1.trans q1.2.1, q1.2.2⟩
      have := rng_lip i1 i3 i2 hl (x := (G θ).tau a / (G θ).tau b' + (G θ).tau b / (G θ).tau b')
        (y := (G θ).tau a / (G θ).tau b' + 1) (by linarith) (by linarith)
      rw [add_sub_add_left_eq_sub] at this
      refine this.trans (mul_le_mul_of_nonneg_left ?_ (abs_nonneg _))
      refine (rng_anti (r := []) (tau := flat) (k := 1) i1 flat_falls (k0 := 1) i2
        (fun _ h => by simp at h) (by omega)).antitoneOn (mem_Ioi.mpr i4)
        (mem_Ioi.mpr (lt_min (by linarith) (by linarith))) (le_min (by linarith) (by linarith))
  have := d1.sub d2
  rw [sub_zero] at this
  refine this.congr' ?_
  filter_upwards [hG.good] with θ g
  have hp := (g.falls.pos hu1).ne'
  have sc := rng_affine (D := (G θ).D) (F := scaled G b' θ) (tau := (G θ).tau) (k := 0)
    (c := θ) (m := (G θ).tau b') (e := -(θ * b')) hp (fun s => by simp [scaled]; ring) rest
  simp only [sc, Gen.like, List.map_nil, List.prod_nil, List.length_nil, List.sum_nil, one_mul]
  rw [rng_perm perm]
  simp only [rng, hu1.1.ne', ite_false, zero_add, add_mul, div_mul_cancel₀ _ hp, one_mul, two_mul]
  split_ifs <;> ring

/-- The same, without the number. -/
theorem touch_limit {r : List (ℝ × ℝ)} (hr : Legal r) {u : ℝ} (hu : Holds u r) (hn : ¬Room r) :
    ∃ L > 0, Tendsto (fun θ => θ * (G θ).like ⟨[], r⟩) atTop (𝓝 L) := by
  obtain ⟨a, b, rest, -, -, -, h1, h2⟩ := touch_limit' hG hr hu hn
  exact ⟨_, h1, h2⟩

end Family

end Surpyval.CopulasRows
