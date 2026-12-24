/-!
The decision rules of `eligibility.py`, with proofs of what they can never do.

This models what happens after a scheme's text has been read into rules. It says nothing
about whether the text was read correctly. `tests/lean_agreement.py` checks that the
Python code gives the same results on random cases.
-/

namespace Eligibility

inductive Status where
  | met | notMet | unknown
  deriving DecidableEq, Repr

inductive Level where
  | likely | possible | unlikely | unknown
  deriving DecidableEq, Repr

inductive Value where
  | num (n : Int)
  | bool (b : Bool)
  | text (s : String)
  deriving DecidableEq, Repr

inductive Rule where
  | atLeast (n : Int)
  | atMost (n : Int)
  | equals (b : Bool)
  | oneOf (names : List String)
  /-- A condition the code leaves for a person to check. -/
  | manual
  deriving DecidableEq, Repr

structure Criterion where
  key : Nat
  rule : Rule
  status : Status
  deriving DecidableEq, Repr

/-- `_evaluate`: a fact that is missing or contradictory is `none`. -/
def evaluate : Option Value → Rule → Status
  | some (.num v), .atLeast n => if n ≤ v then .met else .notMet
  | some (.num v), .atMost n => if v ≤ n then .met else .notMet
  | some (.bool v), .equals b => if v = b then .met else .notMet
  | some (.text v), .oneOf names => if v ∈ names then .met else .notMet
  | _, _ => .unknown

/-- The side (`true` for a minimum) and value of a numeric limit. -/
def Rule.limit : Rule → Option (Bool × Int)
  | .atLeast n => some (true, n)
  | .atMost n => some (false, n)
  | _ => none

/-- All limits a scheme states on one side for one fact. -/
def limits (all : List Criterion) (key : Nat) (low : Bool) : List Int :=
  all.filterMap fun c =>
    match c.rule.limit with
    | some (side, n) => if c.key = key ∧ side = low then some n else none
    | none => none

/-- `a` rules out no one that `b` lets through. -/
def looser (low : Bool) (a b : Int) : Bool :=
  if low then decide (a ≤ b) else decide (b ≤ a)

/-- Every minimum lies above every maximum, so nobody could pass. -/
def impossible (all : List Criterion) (key : Nat) : Bool :=
  let lows := limits all key true
  let highs := limits all key false
  !lows.isEmpty && !highs.isEmpty && lows.all fun l => highs.all fun h => decide (h < l)

def toManual (c : Criterion) : Criterion :=
  { c with rule := .manual, status := .unknown }

/-- `_merge_conflicting_limits`: only the loosest of several different limits can count. -/
def mergeFrom (all : List Criterion) : List (Nat × Bool) → List Criterion → List Criterion
  | _, [] => []
  | seen, c :: rest =>
    match c.rule.limit with
    | none => c :: mergeFrom all seen rest
    | some (low, n) =>
      if impossible all c.key then
        toManual c :: mergeFrom all seen rest
      else if (limits all c.key low).all (fun m => decide (m = n)) then
        c :: mergeFrom all seen rest
      else if (limits all c.key low).all (looser low n) && !seen.contains (c.key, low) then
        (if c.status = .met then toManual c else c) :: mergeFrom all ((c.key, low) :: seen) rest
      else
        mergeFrom all seen rest

def merge (all : List Criterion) : List Criterion := mergeFrom all [] all

/-- The key of the state rule, which alone never makes a scheme "possible". -/
def stateKey : Nat := 0

/-- `_assessment_level`. -/
def level (cs : List Criterion) : Level :=
  if cs.any (fun c => decide (c.status = .notMet)) then .unlikely
  else if !cs.isEmpty && cs.all (fun c => decide (c.status = .met)) then .likely
  else if cs.any (fun c => decide (c.status = .unknown))
      && cs.any (fun c => decide (c.status = .met) && decide (c.key ≠ stateKey)) then .possible
  else .unknown

/-- Rules paired with the fact each one is about, assessed for one person. -/
def assess (facts : Nat → Option Value) (rules : List (Nat × Rule)) : Level :=
  level (merge (rules.map fun r => ⟨r.1, r.2, evaluate (facts r.1) r.2⟩))

/-! ### Proofs -/

/-- "Likely" is said only when there are rules and every one of them is met. -/
theorem likely_only_if_all_met (cs : List Criterion) (h : level cs = .likely) :
    cs ≠ [] ∧ ∀ c ∈ cs, c.status = .met := by
  unfold level at h
  split at h
  · cases h
  · split at h
    · rename_i hall
      simp only [Bool.and_eq_true, Bool.not_eq_true', List.isEmpty_eq_false_iff,
        List.all_eq_true, decide_eq_true_eq] at hall
      exact hall
    · split at h <;> cases h

/-- A rule that clearly fails always gives "unlikely". -/
theorem failed_rule_is_unlikely (cs : List Criterion) (c : Criterion)
    (hc : c ∈ cs) (hs : c.status = .notMet) : level cs = .unlikely := by
  have h : cs.any (fun c => decide (c.status = .notMet)) = true := by
    simp only [List.any_eq_true, decide_eq_true_eq]
    exact ⟨c, hc, hs⟩
  simp [level, h]

/-- "Unlikely" is said only when some rule clearly fails. -/
theorem unlikely_only_if_a_rule_fails (cs : List Criterion) (h : level cs = .unlikely) :
    ∃ c ∈ cs, c.status = .notMet := by
  unfold level at h
  split at h
  · rename_i hany
    simpa only [List.any_eq_true, decide_eq_true_eq] using hany
  · split at h
    · cases h
    · split at h <;> cases h

/-- A missing answer is never a failed rule. -/
theorem missing_fact_never_fails (r : Rule) : evaluate none r = .unknown := by
  cases r <;> rfl

/-- What merging keeps as a failed limit is an original rule, at least as loose as the rest. -/
theorem kept_failure (all : List Criterion) (seen : List (Nat × Bool)) (cs : List Criterion)
    (c : Criterion) (hc : c ∈ mergeFrom all seen cs) (hs : c.status = .notMet) :
    c ∈ cs ∧ ∀ low n, c.rule.limit = some (low, n) →
      ∀ m ∈ limits all c.key low, looser low n m = true := by
  induction cs generalizing seen with
  | nil => simp [mergeFrom] at hc
  | cons d rest ih =>
    have later : ∀ seen', c ∈ mergeFrom all seen' rest →
        c ∈ d :: rest ∧ ∀ low n, c.rule.limit = some (low, n) →
          ∀ m ∈ limits all c.key low, looser low n m = true := by
      intro seen' h
      exact ⟨List.mem_cons_of_mem _ (ih seen' h).1, (ih seen' h).2⟩
    have notManual : c ≠ toManual d := by
      intro h
      rw [h] at hs
      cases hs
    unfold mergeFrom at hc
    split at hc
    · rename_i hlimit
      rcases List.mem_cons.mp hc with rfl | h
      · refine ⟨List.mem_cons_self .., ?_⟩
        intro low n hl
        rw [hlimit] at hl
        cases hl
      · exact later _ h
    · rename_i low n hlimit
      split at hc
      · rcases List.mem_cons.mp hc with h | h
        · exact absurd h notManual
        · exact later _ h
      · split at hc
        · rename_i hsame
          rcases List.mem_cons.mp hc with rfl | h
          · refine ⟨List.mem_cons_self .., ?_⟩
            intro low' n' hl m hm
            rw [hlimit] at hl
            cases hl
            have : m = n := by simpa using List.all_eq_true.mp hsame m hm
            subst this
            cases low <;> simp [looser]
          · exact later _ h
        · split at hc
          · rename_i hloose
            simp only [Bool.and_eq_true] at hloose
            rcases List.mem_cons.mp hc with h | h
            · split at h
              · exact absurd h notManual
              · subst h
                refine ⟨List.mem_cons_self .., ?_⟩
                intro low' n' hl m hm
                rw [hlimit] at hl
                cases hl
                exact List.all_eq_true.mp hloose.1 m hm
            · exact later _ h
          · exact later _ hc

theorem mem_limits {all : List Criterion} {d : Criterion} {low : Bool} {m : Int}
    (hd : d ∈ all) (hl : d.rule.limit = some (low, m)) : m ∈ limits all d.key low := by
  unfold limits
  rw [List.mem_filterMap]
  exact ⟨d, hd, by simp [hl]⟩

/-- Failing the looser of two limits means failing both. -/
theorem fails_tighter {v : Option Value} {r s : Rule} {low : Bool} {n m : Int}
    (hr : r.limit = some (low, n)) (hs : s.limit = some (low, m))
    (hloose : looser low n m = true) (hfail : evaluate v r = .notMet) :
    evaluate v s = .notMet := by
  cases r <;> cases s <;> simp_all [Rule.limit] <;>
    (obtain ⟨rfl, rfl⟩ := hr) <;> simp_all [looser] <;>
    (rcases v with _ | (x | x | x)) <;> simp_all [evaluate] <;> omega

/-- When a scheme states different limits for different groups, a person ruled out by the
merged limit fails every one of them. So meeting any single limit is enough to stay in. -/
theorem ruled_out_only_if_every_group_fails (facts : Nat → Option Value) (all : List Criterion)
    (hstatus : ∀ c ∈ all, c.status = evaluate (facts c.key) c.rule)
    (c : Criterion) (hc : c ∈ merge all) (hs : c.status = .notMet)
    (low : Bool) (n : Int) (hl : c.rule.limit = some (low, n)) :
    ∀ d ∈ all, d.key = c.key → ∀ m, d.rule.limit = some (low, m) → d.status = .notMet := by
  intro d hd hkey m hm
  obtain ⟨hmem, hloose⟩ := kept_failure all [] all c hc hs
  have hin : m ∈ limits all c.key low := hkey ▸ mem_limits hd hm
  have hcfail : evaluate (facts c.key) c.rule = .notMet := by rw [← hstatus c hmem]; exact hs
  rw [hstatus d hd, hkey]
  exact fails_tighter hl hm (hloose low n hl m hin) hcfail

/-- End to end: "unlikely" always rests on a stated rule and a known fact that fails it. -/
theorem unlikely_needs_a_known_fact (facts : Nat → Option Value) (rules : List (Nat × Rule))
    (h : assess facts rules = .unlikely) :
    ∃ r ∈ rules, ∃ v, facts r.1 = some v ∧ evaluate (some v) r.2 = .notMet := by
  obtain ⟨c, hc, hs⟩ := unlikely_only_if_a_rule_fails _ h
  have hmem := (kept_failure _ _ _ c hc hs).1
  obtain ⟨r, hr, rfl⟩ := List.mem_map.mp hmem
  refine ⟨r, hr, ?_⟩
  cases hv : facts r.1 with
  | none =>
    simp only [hv, missing_fact_never_fails] at hs
    cases hs
  | some v =>
    simp only [hv] at hs
    exact ⟨v, rfl, hs⟩

/-- Someone who has told the app nothing is never told a scheme is unlikely. -/
theorem no_answers_never_unlikely (rules : List (Nat × Rule)) :
    assess (fun _ => none) rules ≠ .unlikely := by
  intro h
  obtain ⟨_, _, _, hv, _⟩ := unlikely_needs_a_known_fact _ rules h
  cases hv

#print axioms unlikely_needs_a_known_fact
#print axioms ruled_out_only_if_every_group_fails

end Eligibility
