import Eligibility

/-! Reads cases written by `tests/lean_agreement.py` and prints what the proved rules decide. -/

open Eligibility

def parseValue : List String → Option Value
  | ["n", v] => v.toInt?.map .num
  | ["b", v] => some (.bool (v == "1"))
  | ["t", v] => some (.text v)
  | _ => none

def parseRule : List String → Option Rule
  | ["ge", v] => v.toInt?.map .atLeast
  | ["le", v] => v.toInt?.map .atMost
  | ["eq", v] => some (.equals (v == "1"))
  | "in" :: names => some (.oneOf names)
  | ["manual"] => some .manual
  | _ => none

/-- `key:part:part`, or `none` when the text is malformed. -/
def parseEntry (parse : List String → Option α) (entry : String) : Option (Nat × α) :=
  match entry.splitOn ":" with
  | key :: rest => do return (← key.toNat?, ← parse rest)
  | [] => none

def parseList (parse : List String → Option α) (text : String) : Option (List (Nat × α)) :=
  if text.isEmpty then some [] else (text.splitOn ";").mapM (parseEntry parse)

def Eligibility.Status.name : Status → String
  | .met => "met" | .notMet => "not_met" | .unknown => "unknown"

def Eligibility.Level.name : Level → String
  | .likely => "likely" | .possible => "possible" | .unlikely => "unlikely" | .unknown => "unknown"

def decideCase (line : String) : Option String :=
  match line.splitOn "|" with
  | [factText, ruleText] => do
    let facts ← parseList parseValue factText
    let rules ← parseList parseRule ruleText
    let lookup := fun key => (facts.find? fun f => f.1 == key).map (·.2)
    let kept := merge (rules.map fun r => ⟨r.1, r.2, evaluate (lookup r.1) r.2⟩)
    let statuses := " ".intercalate (kept.map (·.status.name))
    return s!"{(assess lookup rules).name}|{statuses}"
  | _ => none

def main : IO UInt32 := do
  let input ← (← IO.getStdin).readToEnd
  for line in input.splitOn "\n" do
    let line := line.trimAscii.toString
    if !line.isEmpty then
      match decideCase line with
      | some result => IO.println result
      | none => IO.eprintln s!"malformed case: {line}"; return 1
  return 0
