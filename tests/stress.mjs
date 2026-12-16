import assert from "node:assert/strict"
import { readFileSync } from "node:fs"
import { predict } from "../public/predict.mjs"

const model = JSON.parse(readFileSync(new URL("../public/model.json", import.meta.url)))
const groups = new Map()
const identities = new Set()
const epsilon = 1e-9
for (const fighter of model.roster) {
  assert(!identities.has(fighter.id), `Duplicate roster ID ${fighter.id}`)
  identities.add(fighter.id)
  const group = groups.get(fighter.division) ?? []
  group.push(fighter)
  groups.set(fighter.division, group)
}
let scenarios = 0
for (const fighters of groups.values()) {
  for (const [index, first] of fighters.entries()) {
    for (let other = index + 1; other < fighters.length; other++) {
      const second = fighters[other]
      for (const rounds of [3, 5]) {
        const forward = predict(model, first, second, rounds)
        const reverse = predict(model, second, first, rounds)
        const probability = forward.outcomes.reduce((sum, value) => sum + value.probability, 0)
        assert(Math.abs(probability - 1) < epsilon)
        for (const [i, outcome] of forward.outcomes.entries()) {
          assert(outcome.probability >= 0 && outcome.probability <= 1)
          if (outcome.method === "decision") assert.equal(outcome.round, null)
          else assert(outcome.round >= 1 && outcome.round <= rounds)
          const reverseIndex = (i + forward.outcomes.length / 2) % forward.outcomes.length
          assert.equal(outcome.winner, reverse.outcomes[reverseIndex].winner)
          assert(Math.abs(outcome.probability - reverse.outcomes[reverseIndex].probability) < epsilon)
        }
        scenarios++
      }
    }
  }
}
const [first] = model.roster
const crossDivision = model.roster.find(fighter => fighter.division !== first.division)
assert.throws(() => predict(model, first, first, 3), RangeError)
assert.throws(() => predict(model, first, crossDivision, 3), RangeError)
console.log(`Validated ${scenarios.toLocaleString()} same-division pair and round combinations.`)
