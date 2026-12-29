import SurpyvalProofs.CopulasPowers

/-!
# When an Archimedean copula has a best answer

`docs/proofs/copulas.rst`, Lemma 3 and Theorem 1, for any family that runs to perfect dependence as
`Runs` says. The four families of the page are shown to in `CopulasFamilies.lean`.
-/

open Set Filter Topology

namespace Surpyval.CopulasRows

/-! ## Rows that are ruled out -/

lemma prod_le_of_mem {l : List ℝ} (h : ∀ x ∈ l, 0 ≤ x ∧ x ≤ 1) {e : ℝ} (he : ∃ x ∈ l, x ≤ e) :
    l.prod ≤ e := by
  induction l with
  | nil => simp at he
  | cons x l ih =>
    have hx := h x List.mem_cons_self
    have hl := fun y hy => h y (List.mem_cons_of_mem _ hy)
    have p0 : 0 ≤ l.prod := List.prod_nonneg fun y hy => (hl y hy).1
    have p1 : l.prod ≤ 1 := by
      clear ih he
      induction l with
      | nil => simp
      | cons y l ih =>
        have hy := hl y List.mem_cons_self
        have hl' := fun z hz => hl z (List.mem_cons_of_mem _ hz)
        have q0 : 0 ≤ l.prod := List.prod_nonneg fun z hz => (hl' z hz).1
        have := ih (fun z hz => by
          rcases List.mem_cons.mp hz with rfl | hz
          · exact hx
          · exact hl' z hz) hl' q0
        rw [List.prod_cons]; nlinarith
    rw [List.prod_cons]
    obtain ⟨y, hy, hye⟩ := he
    rcases List.mem_cons.mp hy with rfl | hy
    · nlinarith
    · have := ih hl ⟨y, hy, hye⟩
      nlinarith

lemma le_sum_of_mem' {l : List ℝ} (h : ∀ x ∈ l, 0 ≤ x) {x : ℝ} (hx : x ∈ l) : x ≤ l.sum := by
  induction l with
  | nil => simp at hx
  | cons y l ih =>
    have hy := h y List.mem_cons_self
    have hl := fun z hz => h z (List.mem_cons_of_mem _ hz)
    rw [List.sum_cons]
    rcases List.mem_cons.mp hx with rfl | hx
    · linarith [List.sum_nonneg hl]
    · linarith [ih hl hx]

/-- The ranges fall by at most the way times the next derivative. -/
lemma rng_drop {D : ℕ → ℝ → ℝ} {tau : ℝ → ℝ} (hD : Chain D) (ht : Falls tau)
    (pos : ∀ k ≥ 0, ∀ t > 0, 0 < D k t) {r : List (ℝ × ℝ)} (hr : Legal r) (k : ℕ) {x y : ℝ}
    (hx : 0 < x) (h : x ≤ y) : rng D tau k r x - rng D tau k r y ≤ (y - x) * D (k + 1) x := by
  rcases h.eq_or_lt with rfl | h
  · simp
  obtain ⟨z, hz, e⟩ := exists_hasDerivAt_eq_slope (rng D tau k r)
    (fun y => -(rng D tau (k + 1) r y)) h
    (fun z hz => (rng_slope hD ht k r hr z (hx.trans_le hz.1)).continuousAt.continuousWithinAt)
    (fun z hz => rng_slope hD ht k r hr z (hx.trans hz.1))
  have hxy : 0 < y - x := by linarith
  rw [eq_div_iff hxy.ne'] at e
  have p2 := rng_le hD ht pos r hr (k := k + 1) (by omega) z (hx.trans hz.1)
  have p3 : D (k + 1) z ≤ D (k + 1) x := (rng_anti (r := []) (k := k + 1) hD ht (k0 := 0) pos
      (fun _ h => by simp at h) (by omega)).antitoneOn (mem_Ioi.mpr hx)
      (mem_Ioi.mpr (hx.trans hz.1)) hz.1.le
  nlinarith

section Family

variable {G : ℝ → Gen} {γ : ℝ → ℝ} (hG : Runs G γ)
include hG

/-- The densities of the series seen are at most a power of `θ` times the `tau`s. -/
lemma prod_g_le {l : List ℝ} (hl : ∀ u ∈ l, u ∈ Ioo (0 : ℝ) 1) :
    ∃ C > 0, ∀ᶠ θ in atTop, (l.map (G θ).g).prod ≤ C * θ ^ l.length * (l.map (G θ).tau).prod := by
  induction l with
  | nil => exact ⟨1, one_pos, Eventually.of_forall fun θ => by simp⟩
  | cons u l ih =>
    obtain ⟨C, hC, h⟩ := ih fun v hv => hl v (List.mem_cons_of_mem _ hv)
    have hu := hl u List.mem_cons_self
    have up := (hG.ratio u hu).eventually_lt_const (lt_add_one _)
    have p := inv_pos.mpr (hG.gpos u hu)
    refine ⟨C * ((γ u)⁻¹ + 1), by positivity, ?_⟩
    filter_upwards [h, up, hG.good, eventually_gt_atTop 0] with θ h1 h2 g h3
    have t0 := g.falls.pos hu
    have p0 := (g.prod_g_pos fun v hv => hl v (List.mem_cons_of_mem _ hv)).le
    rw [div_lt_iff₀ (mul_pos h3 t0)] at h2
    simp only [List.map_cons, List.prod_cons, List.length_cons]
    calc (G θ).g u * (l.map (G θ).g).prod
        ≤ (((γ u)⁻¹ + 1) * (θ * (G θ).tau u)) * (C * θ ^ l.length * (l.map (G θ).tau).prod) :=
          mul_le_mul h2.le h1 p0 (by positivity)
      _ = _ := by ring

/-- `∏ g (u j)` times a power of `1 / T`, `T` at least the sum of the `tau`s: small if one of the
`tau`s is small against `T`. -/
lemma seen_small {l : List ℝ} (hl : ∀ u ∈ l, u ∈ Ioo (0 : ℝ) 1) {T : ℝ → ℝ} {d : ℝ}
    (hT : ∀ᶠ θ in atTop, 0 < T θ ∧ (l.map (G θ).tau).sum ≤ T θ)
    (hu : ∃ u ∈ l, ∀ᶠ θ in atTop, (G θ).tau u ≤ Real.exp (-(d * θ)) * T θ) :
    ∃ C > 0, ∀ᶠ θ in atTop, (l.map (G θ).g).prod * (((l.length : ℝ) + 1) / T θ) ^ l.length
      ≤ C * θ ^ l.length * Real.exp (-(d * θ)) := by
  obtain ⟨C, hC, h⟩ := prod_g_le hG hl
  obtain ⟨u, hul, hu⟩ := hu
  refine ⟨C * ((l.length : ℝ) + 1) ^ l.length, by positivity, ?_⟩
  filter_upwards [h, hT, hu, hG.good, eventually_gt_atTop 0] with θ h1 ⟨h2, h3⟩ h4 g h5
  have tn : ∀ v ∈ l, 0 ≤ (G θ).tau v := fun v hv => (g.falls.pos (hl v hv)).le
  have small : (l.map (G θ).tau).prod / T θ ^ l.length ≤ Real.exp (-(d * θ)) := by
    have e : (l.map (G θ).tau).prod / T θ ^ l.length = (l.map fun v => (G θ).tau v / T θ).prod := by
      clear h1 h3 h hT hl hul tn
      induction l with
      | nil => simp
      | cons v l ih =>
        simp only [List.map_cons, List.prod_cons, List.length_cons, pow_succ, ← ih]
        have := h2.ne'
        field_simp
    rw [e]
    refine prod_le_of_mem (fun x hx => ?_) ⟨(G θ).tau u / T θ, List.mem_map.mpr ⟨u, hul, rfl⟩, ?_⟩
    · obtain ⟨v, hv, rfl⟩ := List.mem_map.mp hx
      refine ⟨div_nonneg (tn v hv) h2.le, (div_le_one h2).mpr ?_⟩
      refine (le_sum_of_mem' (l := l.map (G θ).tau) (fun x hx => ?_)
        (List.mem_map.mpr ⟨v, hv, rfl⟩)).trans h3
      obtain ⟨w, hw, rfl⟩ := List.mem_map.mp hx
      exact tn w hw
    · rwa [div_le_iff₀ h2]
  calc (l.map (G θ).g).prod * (((l.length : ℝ) + 1) / T θ) ^ l.length
      ≤ (C * θ ^ l.length * (l.map (G θ).tau).prod) * (((l.length : ℝ) + 1) / T θ) ^ l.length :=
        mul_le_mul_of_nonneg_right h1 (by positivity)
    _ = (C * ((l.length : ℝ) + 1) ^ l.length * θ ^ l.length)
          * ((l.map (G θ).tau).prod / T θ ^ l.length) := by rw [div_pow]; ring
    _ ≤ (C * ((l.length : ℝ) + 1) ^ l.length * θ ^ l.length) * Real.exp (-(d * θ)) :=
        mul_le_mul_of_nonneg_left small (by positivity)
    _ = _ := by ring

omit hG in
/-- Ranges that share no point have two among them that are apart. -/
lemma two_apart {r : List (ℝ × ℝ)} (h : ∀ x, ¬Holds x r) :
    ∃ p ∈ r, ∃ q ∈ r, q.2 < p.1 := by
  by_contra hn
  push Not at hn
  rcases r.eq_nil_or_concat with h0 | h0
  · exact h 0 fun p hp => by simp [h0] at hp
  · obtain ⟨p, hp, hmax⟩ : ∃ p ∈ r, ∀ q ∈ r, q.1 ≤ p.1 := by
      have : r.toFinset.Nonempty := by
        obtain ⟨l, b, rfl⟩ := h0
        exact ⟨b, by simp⟩
      obtain ⟨p, hp, h⟩ := r.toFinset.exists_max_image Prod.fst this
      exact ⟨p, by simpa using hp, fun q hq => h q (by simpa using hq)⟩
    exact h p.1 fun q hq => ⟨hmax q hq, hn p hp q hq⟩

/-- **Lemma 3** of copulas.rst, first sentence: a row that perfect dependence rules out has a
likelihood of at most `C θ^N e^(-d θ)`, with `d > 0`, from some `θ` on. -/
theorem out_bound {s : Says} (hs : s.Legal) (h : ∀ p, ¬s.Can p) :
    ∃ d > 0, ∃ C > 0, ∃ N : ℕ, ∀ᶠ θ in atTop,
      (G θ).like s ≤ C * θ ^ N * Real.exp (-(d * θ)) := by
  obtain ⟨l, r⟩ := s
  obtain ⟨hl, hr⟩ := hs
  simp only at hl hr
  rcases eq_or_ne l [] with rfl | hne
  · -- no series is seen: two ranges are apart
    obtain ⟨p, hp, q, hq, hpq⟩ := two_apart fun x hx => h x ⟨by simp, hx⟩
    obtain ⟨a2, b2⟩ := p
    obtain ⟨a1, b1⟩ := q
    have hp' := hr _ hp
    have hq' := hr _ hq
    simp only at hpq hp' hq'
    have ne : (a1, b1) ≠ (a2, b2) := fun e => by
      have := (Prod.mk.inj e).2; linarith [hp'.2.1]
    have hq2 : (a1, b1) ∈ r.erase (a2, b2) := (List.mem_erase_of_ne ne).mpr hq
    set rest := (r.erase (a2, b2)).erase (a1, b1)
    have perm : r.Perm ((a2, b2) :: (a1, b1) :: rest) :=
      (List.perm_cons_erase hp).trans ((List.perm_cons_erase hq2).cons _)
    have hr' : Legal ((a2, b2) :: (a1, b1) :: rest) := fun x hx => hr x (perm.mem_iff.mpr hx)
    have b1p : 0 < b1 := hq'.1.trans_lt hq'.2.1
    have b1' : b1 ∈ Ioo (0 : ℝ) 1 := ⟨b1p, hpq.trans (hp'.2.1.trans_le hp'.2.2)⟩
    have a2' : a2 ∈ Ioo (0 : ℝ) 1 := ⟨b1p.trans hpq, hp'.2.1.trans_le hp'.2.2⟩
    obtain ⟨d, hd, hA⟩ := hG.apart b1 a2 b1p hpq a2'.2.le
    refine ⟨d, hd, 2, two_pos, 0, ?_⟩
    filter_upwards [hG.good, hA] with θ g h1
    have t1 := g.falls.pos b1'
    have t2 := g.falls.pos a2'
    have t3 := g.falls.nonneg (u := b2) ⟨a2'.1.trans hp'.2.1, hp'.2.2⟩
    have t4 : (G θ).tau b2 ≤ (G θ).tau a2 :=
      g.falls.anti.antitoneOn ⟨a2'.1, a2'.2.le⟩ ⟨a2'.1.trans hp'.2.1, hp'.2.2⟩ hp'.2.1.le
    have hl' : Legal rest := hr'.tail.tail
    have pos : ∀ k ≥ 0, ∀ t > 0, 0 < (G θ).D k t := fun k _ => g.pos k
    have drop := rng_drop g.chain g.falls pos hl' 0
      (x := (G θ).tau b2 + (G θ).tau b1) (y := (G θ).tau a2 + (G θ).tau b1)
      (by linarith) (by linarith)
    have low : (if a1 = 0 then 0 else rng (G θ).D (G θ).tau 0 rest ((G θ).tau a2 + (G θ).tau a1))
        ≤ if a1 = 0 then 0 else rng (G θ).D (G θ).tau 0 rest ((G θ).tau b2 + (G θ).tau a1) := by
      split_ifs with a0
      · exact le_rfl
      · have t5 := g.falls.nonneg (u := a1) ⟨lt_of_le_of_ne hq'.1 (Ne.symm a0),
          (hq'.2.1.trans_le hq'.2.2).le⟩
        exact (g.rng_anti0 hl').antitoneOn (mem_Ici.mpr (by linarith))
          (mem_Ici.mpr (by linarith)) (by linarith)
    have pb := g.power_bound 1 (t := (G θ).tau b2 + (G θ).tau b1) (by linarith)
    have like : (G θ).like ⟨[], r⟩ ≤ (G θ).tau a2 * (G θ).D 1 ((G θ).tau b2 + (G θ).tau b1) := by
      simp only [Gen.like, List.map_nil, List.prod_nil, List.length_nil, List.sum_nil, one_mul]
      rw [rng_perm perm]
      simp only [rng, a2'.1.ne', ite_false, zero_add] at drop low ⊢
      have := (pos 1 (by omega) ((G θ).tau b2 + (G θ).tau b1) (by linarith))
      nlinarith
    refine like.trans ?_
    have key : (G θ).D 1 ((G θ).tau b2 + (G θ).tau b1) ≤ 2 / (G θ).tau b1 := by
      refine pb.trans ?_
      rw [pow_one]
      norm_num
      exact div_le_div_of_nonneg_left two_pos.le t1 (by linarith)
    calc (G θ).tau a2 * (G θ).D 1 ((G θ).tau b2 + (G θ).tau b1)
        ≤ (Real.exp (-(d * θ)) * (G θ).tau b1) * (2 / (G θ).tau b1) :=
          mul_le_mul h1 key (pos 1 (by omega) _ (by linarith)).le
            (mul_nonneg (Real.exp_pos _).le t1.le)
      _ = 2 * θ ^ 0 * Real.exp (-(d * θ)) := by field_simp
  · obtain ⟨u, hul⟩ := List.exists_mem_of_ne_nil _ hne
    have hu := hl u hul
    have sumpos : ∀ᶠ θ in atTop, 0 < (l.map (G θ).tau).sum :=
      hG.good.mono fun θ g => g.sum_tau_pos hl hne
    have mem : ∀ v ∈ l, ∀ θ, (G θ).Good → (G θ).tau v ≤ (l.map (G θ).tau).sum := fun v hv θ g =>
      le_sum_of_mem' (fun x hx => by
        obtain ⟨w, hw, rfl⟩ := List.mem_map.mp hx
        exact (g.falls.pos (hl w hw)).le) (List.mem_map.mpr ⟨v, hv, rfl⟩)
    by_cases same : ∀ v ∈ l, v = u
    · -- all are seen at `u`, and a range does not hold it
      have : ¬Holds u r := fun hh => h u ⟨same, hh⟩
      simp only [Holds, not_forall] at this
      obtain ⟨⟨a, b⟩, hp, hab⟩ := this
      have hp' := hr _ hp
      simp only at hab hp'
      have perm := List.perm_cons_erase hp
      have hr' : Legal ((a, b) :: r.erase (a, b)) := fun x hx => hr x (perm.mem_iff.mpr hx)
      have b0 : 0 < b := hp'.1.trans_lt hp'.2.1
      rcases lt_or_ge b u with hbu | hbu
      · -- the range is below `u`
        obtain ⟨d, hd, hA⟩ := hG.apart b u b0 hbu hu.2.le
        obtain ⟨C, hC, hs⟩ := seen_small hG hl (T := fun θ => (l.map (G θ).tau).sum + (G θ).tau b)
          (d := d) (by
            filter_upwards [hG.good, sumpos] with θ g p
            have := g.falls.nonneg (u := b) ⟨b0, hp'.2.2⟩
            exact ⟨by linarith, by linarith⟩) ⟨u, hul, by
            filter_upwards [hA, sumpos] with θ h1 p
            refine h1.trans (mul_le_mul_of_nonneg_left (by linarith) (Real.exp_pos _).le)⟩
        refine ⟨d, hd, C, hC, l.length, ?_⟩
        filter_upwards [hG.good, hs, sumpos] with θ g h1 p
        refine le_trans ?_ h1
        have tb := g.falls.nonneg (u := b) ⟨b0, hp'.2.2⟩
        have pos : ∀ k ≥ 0, ∀ t > 0, 0 < (G θ).D k t := fun k _ => g.pos k
        refine mul_le_mul_of_nonneg_left ?_ (g.prod_g_pos hl).le
        simp only
        rw [rng_perm perm]
        have k1 : rng (G θ).D (G θ).tau l.length ((a, b) :: r.erase (a, b)) (l.map (G θ).tau).sum
            ≤ rng (G θ).D (G θ).tau l.length (r.erase (a, b))
              ((l.map (G θ).tau).sum + (G θ).tau b) := by
          simp only [rng]
          split_ifs with a0
          · simp
          · have ta := g.falls.nonneg (u := a) ⟨lt_of_le_of_ne hp'.1 (Ne.symm a0),
              (hp'.2.1.trans_le hp'.2.2).le⟩
            linarith [rng_pos_anti g.chain g.falls 0 pos _ hr'.tail l.length (Nat.zero_le _)
              ((l.map (G θ).tau).sum + (G θ).tau a) (by linarith)]
        exact (k1.trans (rng_le g.chain g.falls pos _ hr'.tail (Nat.zero_le _) _ (by linarith))).trans
          (g.power_bound _ (by linarith))
      · -- the range is above `u`
        have hau : u < a := by
          by_contra hn
          exact hab ⟨not_lt.mp hn, hbu⟩
        have a0 : 0 < a := hu.1.trans hau
        have a1 : a ≤ 1 := (hp'.2.1.trans_le hp'.2.2).le
        obtain ⟨d, hd, hA⟩ := hG.apart u a hu.1 hau a1
        obtain ⟨C, hC, hs⟩ := prod_g_le hG hl
        refine ⟨d, hd, C * ((l.length : ℝ) + 2) ^ (l.length + 1), by positivity, l.length, ?_⟩
        filter_upwards [hG.good, hs, sumpos, hA, eventually_gt_atTop 0] with θ g h1 p h2 h3
        have pos : ∀ k ≥ 0, ∀ t > 0, 0 < (G θ).D k t := fun k _ => g.pos k
        have tb := g.falls.nonneg (u := b) ⟨b0, hp'.2.2⟩
        have ta := g.falls.nonneg (u := a) ⟨a0, a1⟩
        have tab := g.falls.anti.antitoneOn ⟨a0, a1⟩ ⟨b0, hp'.2.2⟩ hp'.2.1.le
        set S := (l.map (G θ).tau).sum with hS
        have k1 : rng (G θ).D (G θ).tau l.length r S ≤ (G θ).tau a * (G θ).D (l.length + 1) S := by
          rw [rng_perm perm]
          simp only [rng, a0.ne', ite_false]
          have := rng_drop g.chain g.falls pos hr'.tail l.length (x := S + (G θ).tau b)
            (y := S + (G θ).tau a) (by linarith) (by linarith)
          have m : (G θ).D (l.length + 1) (S + (G θ).tau b) ≤ (G θ).D (l.length + 1) S :=
            (rng_anti (r := []) (k := l.length + 1) g.chain g.falls (k0 := 0) pos
              (fun _ h => by simp at h) (by omega)).antitoneOn (mem_Ioi.mpr p)
              (mem_Ioi.mpr (by linarith)) (by linarith)
          have q := pos (l.length + 1) (by omega) (S + (G θ).tau b) (by linarith)
          nlinarith
        have prodle : (l.map (G θ).tau).prod ≤ S ^ l.length := by
          have : ∀ m : List ℝ, (∀ x ∈ m, 0 ≤ x ∧ x ≤ S) → m.prod ≤ S ^ m.length := by
            intro m hm
            induction m with
            | nil => simp
            | cons x m ih =>
              have hx := hm x List.mem_cons_self
              have hm' := fun y hy => hm y (List.mem_cons_of_mem _ hy)
              rw [List.prod_cons, List.length_cons, pow_succ, mul_comm]
              exact mul_le_mul (ih hm') hx.2 hx.1 (by positivity)
          have := this (l.map (G θ).tau) (fun x hx => by
            obtain ⟨w, hw, rfl⟩ := List.mem_map.mp hx
            exact ⟨(g.falls.pos (hl w hw)).le, mem w hw θ g⟩)
          simpa using this
        have pb := g.power_bound (l.length + 1) p
        have tu : (G θ).tau a ≤ Real.exp (-(d * θ)) * S :=
          h2.trans (mul_le_mul_of_nonneg_left (mem u hul θ g) (Real.exp_pos _).le)
        have cast : (((l.length + 1 : ℕ) : ℝ) + 1) = (l.length : ℝ) + 2 := by push_cast; ring
        rw [cast] at pb
        have Dn := (pos (l.length + 1) (by omega) S p).le
        calc (l.map (G θ).g).prod * rng (G θ).D (G θ).tau l.length r S
            ≤ (C * θ ^ l.length * S ^ l.length) * ((Real.exp (-(d * θ)) * S)
                * (((l.length : ℝ) + 2) / S) ^ (l.length + 1)) := by
              refine mul_le_mul (h1.trans (mul_le_mul_of_nonneg_left prodle (by positivity)))
                (k1.trans (mul_le_mul tu pb Dn (by positivity))) ?_ (by positivity)
              exact (rng_pos_anti g.chain g.falls 0 pos r hr l.length (Nat.zero_le _) S p).le
          _ = C * ((l.length : ℝ) + 2) ^ (l.length + 1) * θ ^ l.length * Real.exp (-(d * θ)) := by
              have := p.ne'
              rw [div_pow]
              field_simp
              ring
    · -- two are seen at different probabilities
      push Not at same
      obtain ⟨v, hvl, hvu⟩ := same
      have hv := hl v hvl
      obtain ⟨x, hx, y, hy, hxy⟩ : ∃ x ∈ l, ∃ y ∈ l, x < y := by
        rcases lt_or_gt_of_ne hvu with h | h
        · exact ⟨v, hvl, u, hul, h⟩
        · exact ⟨u, hul, v, hvl, h⟩
      obtain ⟨d, hd, hA⟩ := hG.apart x y (hl x hx).1 hxy (hl y hy).2.le
      obtain ⟨C, hC, hs⟩ := seen_small hG hl (T := fun θ => (l.map (G θ).tau).sum) (d := d)
        (sumpos.mono fun θ p => ⟨p, le_rfl⟩) ⟨y, hy, by
          filter_upwards [hA, hG.good] with θ h1 g
          exact h1.trans (mul_le_mul_of_nonneg_left (mem x hx θ g) (Real.exp_pos _).le)⟩
      refine ⟨d, hd, C, hC, l.length, ?_⟩
      filter_upwards [hG.good, hs, sumpos] with θ g h1 p
      refine le_trans ?_ h1
      have pos : ∀ k ≥ 0, ∀ t > 0, 0 < (G θ).D k t := fun k _ => g.pos k
      exact mul_le_mul_of_nonneg_left ((rng_le g.chain g.falls pos _ hr (Nat.zero_le _) _ p).trans
        (g.power_bound _ p)) (g.prod_g_pos hl).le

end Family

end Surpyval.CopulasRows
