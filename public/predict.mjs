function dot(first, second) {
  return first.reduce((sum, value, index) => sum + value * second[index], 0)
}

function advantages(first, second, interactions) {
  const differences = first.map((value, index) => value - second[index])
  for (const [attack, allowed] of interactions) {
    differences.push(first[attack] * second[allowed] - second[attack] * first[allowed])
  }
  return differences
}

function conditional(model, first, second, divisions, interactions) {
  if (model.type === "division") return model.division[first.division]
  const input = [
    ...first.features,
    ...second.features,
    ...advantages(first.features, second.features, interactions),
    ...divisions.map(({ id }) => Number(id === first.division)),
  ]
  const logits = model.weights.map((weights, index) => dot(input, weights) + model.offsets[index])
  const max = Math.max(...logits)
  const weights = logits.map(logit => Math.exp(logit - max))
  const sum = weights.reduce((total, weight) => total + weight, 0)
  const fitted = weights.map(weight => weight / sum)
  if (model.type !== "blend") return fitted
  const prior = model.division[first.division]
  return fitted.map((probability, index) => (
    model.share * probability + (1 - model.share) * prior[index]
  ))
}

export function predict(model, first, second, rounds) {
  if (!first || !second || first.id === second.id || first.division !== second.division) {
    throw new RangeError("Choose two different fighters in the same division.")
  }
  const matchup = model.method[rounds]
  if (!matchup) throw new RangeError("Choose three or five rounds.")
  const score = dot(advantages(first.features, second.features, model.interactions), model.winner)
  const firstWins = 1 / (1 + Math.exp(-score))
  const sides = [[first, second, firstWins], [second, first, 1 - firstWins]]
  return {
    probabilities: sides.map(([winner, , probability]) => ({ winner: winner.id, probability })),
    methodModel: matchup.type,
    outcomes: sides.flatMap(([winner, opponent, probability]) => {
      const values = conditional(matchup, winner, opponent, model.divisions, model.interactions)
      return matchup.labels.map((label, index) => {
        const [method, round] = label.split("-")
        return { winner: winner.id, method, round: round ? Number(round) : null,
          probability: probability * values[index] }
      })
    }),
  }
}
