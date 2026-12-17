import { predict } from "./predict.mjs"

const get = id => document.getElementById(id)
const percent = new Intl.NumberFormat("en", { style: "percent", maximumFractionDigits: 1 })
const dates = new Intl.DateTimeFormat("en", { dateStyle: "medium", timeZone: "UTC" })
const day = iso => dates.format(new Date(iso))
const form = get("matchup")
const division = get("division")
const fighters = [get("first"), get("second")]
const status = get("status")
const results = get("results")

function tableRow(label, values) {
  const row = document.createElement("tr")
  const heading = document.createElement("th")
  heading.scope = "row"
  heading.textContent = label
  row.append(heading)
  for (const value of values) {
    const cell = document.createElement("td")
    cell.textContent = percent.format(value)
    row.append(cell)
  }
  return row
}

function initialize(model) {
  const roster = new Map(model.roster.map(fighter => [fighter.id, fighter]))
  const classes = new Map()
  for (const fighter of model.roster) {
    if (!classes.has(fighter.division)) classes.set(fighter.division, [])
    classes.get(fighter.division).push(fighter)
  }
  for (const item of model.divisions) {
    if (classes.get(item.id)?.length >= 2) {
      const label = item.id.startsWith("men-") ? `Men’s ${item.name}` : item.name
      division.add(new Option(`${label} · ${item.limit} lb`, item.id))
    }
  }
  division.value = classes.has("men-lightweight") ? "men-lightweight" : division.options[0].value
  get("snapshot").textContent = `Data through ${day(model.asOf)}`
  get("coverage").textContent = `${model.roster.length.toLocaleString()} recent competitors. The historical snapshot has ${model.coverage.sourceBouts.toLocaleString()} recorded bouts.`
  const { winner, testBouts, testFrom, testThrough } = model.backtest
  get("holdout").textContent = `Historical replay picked the winner in ${percent.format(winner.accuracy)} of ${testBouts.toLocaleString()} bouts from ${day(testFrom)} to ${day(testThrough)}. It uses earlier bouts and fighter ID links dated before each test year, with ages omitted. Log loss was ${winner.logLoss.toFixed(3)}. Current predictions use a fresh refit through ${day(model.asOf)}.`

  function updateChoices() {
    fighters.forEach((select, side) => {
      const peer = fighters[1 - side].value
      for (const option of select.options) option.disabled = option.value !== "" && option.value === peer
      const athlete = roster.get(select.value)
      get(side ? "second-depth" : "first-depth").textContent = athlete
        ? `${athlete.bouts} modeled UFC ${athlete.bouts === 1 ? "bout" : "bouts"} · Last fought ${day(athlete.lastFight)}`
        : ""
    })
    results.hidden = true
    status.textContent = ""
  }

  function fillFighters() {
    for (const select of fighters) {
      select.replaceChildren(new Option("Select a fighter", ""))
      for (const fighter of classes.get(division.value)) select.add(new Option(fighter.name, fighter.id))
    }
    updateChoices()
  }

  division.addEventListener("change", fillFighters)
  for (const select of [...fighters, get("rounds")]) select.addEventListener("change", updateChoices)
  form.addEventListener("submit", event => {
    event.preventDefault()
    try {
      const selected = fighters.map(select => roster.get(select.value))
      const rounds = Number(get("rounds").value)
      const prediction = predict(model, ...selected, rounds)
      selected.forEach((fighter, side) => {
        const prefix = side ? "second" : "first"
        for (const suffix of ["name", "column", "round-column"]) {
          get(`${prefix}-${suffix}`).textContent = fighter.name
        }
        get(`${prefix}-prob`).textContent = percent.format(prediction.probabilities[side].probability)
      })
      get("bar").style.width = percent.format(prediction.probabilities[0].probability)
      const totals = match => selected.map(fighter => prediction.outcomes
        .filter(outcome => outcome.winner === fighter.id && match(outcome))
        .reduce((sum, outcome) => sum + outcome.probability, 0))
      get("methods").replaceChildren(...[
        ["KO/TKO", "ko"], ["Submission", "submission"], ["Decision", "decision"],
      ].map(([label, method]) => tableRow(label, totals(outcome => outcome.method === method))))
      get("finish-rounds").replaceChildren(...Array.from({ length: rounds }, (_, index) => (
        tableRow(`Round ${index + 1}`, totals(outcome => outcome.round === index + 1))
      )))
      const notes = []
      if (prediction.methodModel === "division") notes.push("Method and finish-round estimates use weight-class averages.")
      if (prediction.methodModel === "blend") notes.push("Method and finish-round estimates combine the two fighters’ histories with weight-class averages.")
      if (selected.some(fighter => fighter.bouts < 3)) notes.push("At least one fighter has fewer than three modeled UFC bouts.")
      if (selected.some(fighter => !fighter.knownAge)) notes.push("The model uses a default age of 30 for fighters whose age is unavailable.")
      get("result-note").textContent = notes.join(" ")
      get("result-note").hidden = notes.length === 0
      results.hidden = false
      get("result-title").focus()
      status.textContent = ""
    } catch (error) {
      status.textContent = error.message
    }
  })
  fillFighters()
  get("matchup-fields").disabled = false
}

try {
  const response = await fetch(new URL("./model.json", import.meta.url))
  if (!response.ok) throw new Error(`HTTP ${response.status}`)
  initialize(await response.json())
} catch {
  status.textContent = "The matchup model couldn’t load. Reload the page to try again."
}
