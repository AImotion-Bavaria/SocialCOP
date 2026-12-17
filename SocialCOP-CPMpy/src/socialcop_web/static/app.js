const state = {
  projectGroups: [{ name: "Fahrzeugabsicherung", projects: ["DigitalCar", "ADAS Integration"] }],
  participants: [
    { name: "DigitalCar", preferences: [10, 6, 0], deadline: 1 },
    { name: "Battery Validation", preferences: [4, 10, 7], deadline: 3 },
    { name: "ADAS Integration", preferences: [9, 0, 0], deadline: 2 },
    { name: "Thermal Testing", preferences: [2, 9, 6], deadline: 3 }
  ],
  resources: [
    { name: "Versuchsträger A", capacity: 1, availableFrom: 0, availableTo: 3 },
    { name: "E-Antriebsprüfstand", capacity: 1, availableFrom: 1, availableTo: 3 },
    { name: "SIL-Testumgebung", capacity: 1, availableFrom: 0, availableTo: 2 }
  ],
  planningStart: "2027-03-01",
  planningMode: "once",
  dailyLocks: [],
  planningWeeks: 4,
  locks: {},
  customConstraints: [
    { type: "intent", kind: "platform_count", platform: "Versuchsträger A", scope: "weekly", limit: 1 },
    { type: "minimum_utility", participant: "ADAS Integration", resources: [], minimum: 8 }
  ],
  constraintDescriptions: {},
  graphRuleToReveal: null,
  solveVersion: 0,
  lastPayload: null,
  lastResult: null,
  revisions: [],
  revisionSequence: 0
};

const $ = selector => document.querySelector(selector);
const esc = value => String(value).replace(/[&<>'"]/g, char => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", "'": "&#39;", '"': "&quot;"
})[char]);

function render() {
  renderProjectGroups();
  const resourceHeaders = state.resources.map((resource, index) => `
    <th>
      <label class="field-label">Absicherungsplattform</label>
      <input data-rname="${index}" value="${esc(resource.name)}" aria-label="Name von Platz ${index + 1}">
      <label class="field-label capacity-label">Verfügbare Plätze</label>
      <input class="capacity" data-cap="${index}" type="number" min="0" max="${state.planningMode === "daily" ? 50 : 1}" value="${resource.capacity}" aria-label="Kapazität von ${esc(resource.name)}">
      <button class="remove" data-rmres="${index}" title="Diese Plattform entfernen">Plattform entfernen</button>
    </th>`).join("");

  const rows = state.participants.map((participant, personIndex) => `
    <tr>
      <td class="person-cell">
        <label class="field-label">Projekt / Testteam</label>
        <input data-pname="${personIndex}" value="${esc(participant.name)}" aria-label="Name von Person ${personIndex + 1}">
        <button class="remove" data-rmperson="${personIndex}" title="Dieses Projekt entfernen">Projekt entfernen</button>
      </td>
      ${participant.preferences.map((value, resourceIndex) => `
        <td>
          <label class="mobile-label">Bewertung für ${esc(state.resources[resourceIndex].name)}</label>
          <input class="rating" data-pref="${personIndex}:${resourceIndex}" type="number" min="0" max="10" value="${value}" aria-label="Bewertung von ${esc(participant.name)} für ${esc(state.resources[resourceIndex].name)}">
          <small class="rating-word">${ratingWord(value)}</small>
        </td>`).join("")}
    </tr>`).join("");

  $("#matrixWrap").innerHTML = `
    <table class="matrix">
      <thead><tr><th>Projekt</th>${resourceHeaders}</tr></thead>
      <tbody>${rows}</tbody>
    </table>`;
  bindInputs();
  renderTemporalEditors();
  renderRuleExamples();
  if (state.lastPayload) setPlanNotice("Szenario geändert. Bitte den Plan neu berechnen.");
}

function weekSlots() {
  const start = new Date(`${state.planningStart}T12:00:00`);
  return Array.from({ length: state.planningWeeks }, (_, index) => {
    const date = new Date(start);
    date.setDate(start.getDate() + index * (state.planningMode === "daily" ? 1 : 7));
    const firstThursday = new Date(date.getFullYear(), 0, 4);
    const week = 1 + Math.round(((date - firstThursday) / 86400000 - 3 + ((firstThursday.getDay() + 6) % 7)) / 7);
    const iso = `${date.getFullYear()}-${String(date.getMonth() + 1).padStart(2, "0")}-${String(date.getDate()).padStart(2, "0")}`;
    return { index, iso, date: date.toLocaleDateString("de-DE", { day: "2-digit", month: "2-digit", year: "numeric" }), label: state.planningMode === "daily" ? `Tag ${index + 1}` : `KW ${String(week).padStart(2, "0")}` };
  });
}

function slotOptions(selected) {
  return weekSlots().map(slot => `<option value="${slot.index}" ${slot.index === selected ? "selected" : ""}>${slot.label} · ${slot.date}</option>`).join("");
}

function renderTemporalEditors() {
  $("#planningMode").value = state.planningMode;
  $("#horizonUnit").textContent = state.planningMode === "daily" ? "Anzahl Tage" : "Anzahl Kalenderwochen";
  $("#dailyHelp").hidden = state.planningMode !== "daily";
  $("#planningDescription").textContent = state.planningMode === "daily" ? "Jedes Projekt erhält an jedem Planungstag genau eine Ressource." : "Jedes Projekt erhält einmal im Zeitraum eine Ressource vor seinem Meilenstein.";
  $("#planningStart").value = state.planningStart;
  $("#planningWeeks").value = state.planningWeeks;
  $("#deadlineEditor").innerHTML = state.participants.map((participant, index) => `<label class="temporal-row"><span>${esc(participant.name)}</span><select data-deadline="${index}">${slotOptions(Math.min(participant.deadline, state.planningWeeks - 1))}</select></label>`).join("");
  $("#availabilityEditor").innerHTML = state.resources.map((resource, index) => `<div class="temporal-row availability"><span>${esc(resource.name)}</span><label>von<select data-from="${index}">${slotOptions(Math.min(resource.availableFrom, state.planningWeeks - 1))}</select></label><label>bis<select data-to="${index}">${slotOptions(Math.min(resource.availableTo, state.planningWeeks - 1))}</select></label></div>`).join("");
  document.querySelectorAll("[data-deadline]").forEach(element => { element.disabled = state.planningMode === "daily"; element.onchange = () => state.participants[+element.dataset.deadline].deadline = +element.value; });
  document.querySelectorAll("[data-from]").forEach(element => element.onchange = () => state.resources[+element.dataset.from].availableFrom = +element.value);
  document.querySelectorAll("[data-to]").forEach(element => element.onchange = () => state.resources[+element.dataset.to].availableTo = +element.value);
}

function ratingWord(value) {
  if (value === 0) return "inkompatibel";
  if (value <= 2) return "kaum geeignet";
  if (value <= 4) return "eher schlecht";
  if (value <= 6) return "in Ordnung";
  if (value <= 8) return "gut";
  return "sehr gut";
}

function mapRuleNames(value, projects, slots, key = "") {
  if (Array.isArray(value)) return value.map(item => mapRuleNames(item, projects, slots, key));
  if (value && typeof value === "object") return Object.fromEntries(Object.entries(value).map(([field, item]) => [field, mapRuleNames(item, projects, slots, field)]));
  if (["project", "participant", "projects"].includes(key)) return projects.has(value) ? projects.get(value) : value;
  if (key === "resources") return slots.has(value) ? slots.get(value) : value;
  return value;
}

function renameEntity(kind, index, rawName) {
  const items = kind === "project" ? state.participants : state.resources;
  const name = rawName.trim();
  if (!name || name.length > 100 || items.some((item, i) => i !== index && item.name.toLowerCase() === name.toLowerCase())) {
    render();
    setPlanNotice("Bitte einen eindeutigen Namen mit 1 bis 100 Zeichen eingeben.");
    return false;
  }
  const old = items[index].name;
  const before = buildPayload("utilitarian", false).resources;
  items[index].name = name;
  const after = buildPayload("utilitarian", false).resources;
  const projects = new Map(kind === "project" ? [[old, name]] : []);
  const slots = new Map(before.map((slot, i) => [slot.name, after[i].name]));
  state.customConstraints = state.customConstraints.map(rule => mapRuleNames(rule, projects, slots));
  if (kind === "platform") state.customConstraints.forEach(rule => {
    if (rule.type === "intent" && rule.platform === old) rule.platform = name;
  });
  state.constraintDescriptions = {};
  if (kind === "project") {
    state.dailyLocks.forEach(lock => { if (lock.participant === old) lock.participant = name; });
    state.projectGroups.forEach(group => group.projects = group.projects.map(member => member === old ? name : member));
    if (Object.hasOwn(state.locks, old)) {
      const lock = state.locks[old];
      delete state.locks[old];
      Object.defineProperty(state.locks, name, {value: lock, enumerable: true, writable: true, configurable: true});
    }
  }
  render();
  renderCustomRules();
  return true;
}

function removeEntity(kind, index) {
  const items = kind === "project" ? state.participants : state.resources;
  if (items.length <= 1) return false;
  const name = items[index].name;
  const projects = new Map(kind === "project" ? [[name, null]] : []);
  const slots = new Map(buildPayload("utilitarian", false).resources.filter(slot => kind === "platform" && slot.platform === name).map(slot => [slot.name, null]));
  if (state.customConstraints.some(rule => (kind === "platform" && rule.type === "intent" && rule.platform === name) || JSON.stringify(mapRuleNames(rule, projects, slots)) !== JSON.stringify(rule))) {
    setPlanNotice("Diese Auswahl wird von aktiven Regeln verwendet. Bitte die betroffenen Regeln zuerst anpassen oder entfernen.");
    return false;
  }
  items.splice(index, 1);
  if (kind === "project") {
    state.dailyLocks = state.dailyLocks.filter(lock => lock.participant !== name);
    delete state.locks[name];
    state.projectGroups.forEach(group => group.projects = group.projects.filter(member => member !== name));
  } else {
    state.dailyLocks = state.dailyLocks.filter(lock => lock.resourceIndex !== index);
    state.dailyLocks.forEach(lock => { if (lock.resourceIndex > index) lock.resourceIndex--; });
    state.participants.forEach(project => project.preferences.splice(index, 1));
    for (const [project, lock] of Object.entries(state.locks)) {
      if (lock.resourceIndex === index) delete state.locks[project];
      else if (lock.resourceIndex > index) lock.resourceIndex--;
    }
  }
  render();
  setPlanNotice("Szenario geändert. Betroffene Fixierungen wurden entfernt; bitte neu berechnen.");
  return true;
}

function renderProjectGroups() {
  const host = $("#projectGroups");
  if (!host) return;
  host.innerHTML = state.projectGroups.map((group, index) => `<fieldset><legend>Projektgruppe ${index + 1}</legend><label>Name <input data-group-name="${index}" value="${esc(group.name)}"></label><button class="ghost" data-group-remove="${index}">Gruppe entfernen</button><div>${state.participants.map(project => `<label><input type="checkbox" data-group-member="${index}" data-project="${esc(project.name)}" ${group.projects.includes(project.name) ? "checked" : ""}>${esc(project.name)}</label>`).join(" ")}</div></fieldset>`).join("");
  host.querySelectorAll("[data-group-name]").forEach(input => input.onchange = () => {
    const name = input.value.trim(), index = +input.dataset.groupName;
    if (!name || name.length > 100 || state.projectGroups.some((group, i) => i !== index && group.name.toLowerCase() === name.toLowerCase())) {
      setPlanNotice("Gruppennamen müssen eindeutig sein und 1 bis 100 Zeichen enthalten.");
    } else {
      const old = state.projectGroups[index].name;
      state.projectGroups[index].name = name;
      state.customConstraints.forEach(rule => { if (rule.type === "intent" && rule.kind === "group_utility" && rule.group === old) rule.group = name; });
      renderCustomRules();
    }
    renderProjectGroups();
  });
  host.querySelectorAll("[data-group-member]").forEach(input => input.onchange = () => {
    const group = state.projectGroups[+input.dataset.groupMember];
    group.projects = group.projects.filter(name => name !== input.dataset.project);
    if (input.checked) group.projects.push(input.dataset.project);
    setPlanNotice("Gruppenmitglieder geändert. Dauerhafte Regeln werden bei der nächsten Berechnung erneut angewendet.");
  });
  host.querySelectorAll("[data-group-remove]").forEach(button => button.onclick = () => {
    const name = state.projectGroups[+button.dataset.groupRemove].name;
    if (state.customConstraints.some(rule => rule.type === "intent" && rule.group === name && rule.scope === "dynamic")) {
      setPlanNotice("Diese Gruppe hat dauerhafte Regeln. Bitte diese zuerst ausdrücklich entfernen oder ändern.");
      return;
    }
    state.projectGroups.splice(+button.dataset.groupRemove, 1);
    renderProjectGroups();
  });
}

function uniqueEntityName(prefix, items) {
  let number = 1;
  while (items.some(item => item.name.toLowerCase() === `${prefix} ${number}`.toLowerCase())) number++;
  return `${prefix} ${number}`;
}

function bindInputs() {
  document.querySelectorAll("[data-pname]").forEach(element => element.onchange = () => {
    renameEntity("project", +element.dataset.pname, element.value);
  });
  document.querySelectorAll("[data-rname]").forEach(element => element.onchange = () => {
    renameEntity("platform", +element.dataset.rname, element.value);
  });
  document.querySelectorAll("[data-cap]").forEach(element => element.oninput = () => {
    element.value = Math.max(0, Math.min(state.planningMode === "daily" ? 50 : 1, Math.trunc(+element.value)));
    state.resources[+element.dataset.cap].capacity = +element.value;
  });
  document.querySelectorAll("[data-pref]").forEach(element => element.oninput = () => {
    const [personIndex, resourceIndex] = element.dataset.pref.split(":").map(Number);
    state.participants[personIndex].preferences[resourceIndex] = +element.value;
    element.nextElementSibling.textContent = ratingWord(+element.value);
  });
  document.querySelectorAll("[data-rmperson]").forEach(element => element.onclick = () => {
    if (state.participants.length > 1) {
      removeEntity("project", +element.dataset.rmperson);
    }
  });
  document.querySelectorAll("[data-rmres]").forEach(element => element.onclick = () => {
    if (state.resources.length > 1) {
      removeEntity("platform", +element.dataset.rmres);
    }
  });
}

$("#addPerson").onclick = () => {
  state.participants.push({ name: uniqueEntityName("Projekt", state.participants), preferences: state.resources.map(() => 0), deadline: state.planningWeeks - 1 });
  render();
};
$("#addResource").onclick = () => {
  state.resources.push({ name: uniqueEntityName("Plattform", state.resources), capacity: 1, availableFrom: 0, availableTo: state.planningWeeks - 1 });
  state.participants.forEach(person => person.preferences.push(0));
  render();
  setPlanNotice("Neue Plattform: Zuordnungen sind zunächst gesperrt (0). Bitte nur technisch geeignete Kombinationen mit einer positiven Bewertung freigeben.");
};
$("#minimum").oninput = event => $("#minimumValue").value = event.target.value;
if ($("#addGroup")) $("#addGroup").onclick = () => {
  state.projectGroups.push({name: uniqueEntityName("Gruppe", state.projectGroups), projects: []});
  renderProjectGroups();
};
$("#planningStart").onchange = event => { state.planningStart = event.target.value; renderTemporalEditors(); };
$("#planningMode").onchange = event => {
  state.planningMode = event.target.value;
  state.locks = {};
  state.dailyLocks = [];
  render();
  setPlanNotice("Planungsmodus geändert. Bitte den Plan neu berechnen; vorhandene Regeln werden erneut geprüft.");
};
$("#planningWeeks").onchange = event => {
  state.planningWeeks = Math.max(1, Math.min(12, +event.target.value));
  state.participants.forEach(project => project.deadline = Math.min(project.deadline, state.planningWeeks - 1));
  state.resources.forEach(resource => { resource.availableFrom = Math.min(resource.availableFrom, state.planningWeeks - 1); resource.availableTo = Math.min(resource.availableTo, state.planningWeeks - 1); });
  renderTemporalEditors();
};
$("#loadConflict").onclick = () => {
  state.projectGroups = [];
  state.locks = {};
  state.customConstraints = [];
  state.constraintDescriptions = {};
  renderCustomRules();
  state.participants = [
    { name: "DigitalCar", preferences: [10], deadline: 0 },
    { name: "Battery Validation", preferences: [9], deadline: 0 },
    { name: "ADAS Integration", preferences: [8], deadline: 0 }
  ];
  state.planningWeeks = 1;
  state.resources = [{ name: "Versuchsträger A", capacity: 1, availableFrom: 0, availableTo: 0 }];
  $("#minimum").value = 0;
  $("#minimumValue").value = 0;
  render();
};

function metrics(values) {
  return `<div class="metrics">
    <div class="metric"><b>${values.utilitarian}</b><span>Utilitarian Score</span><small>Summe der Projekteignungen.</small></div>
    <div class="metric"><b>${values.rawls}/10</b><span>Rawls Score</span><small>Niedrigste Projekteignung.</small></div>
    <div class="metric"><b>[${values.leximin.join(", ")}]</b><span>Leximin-Profil</span><small>Eignungen vom schwächsten zum stärksten Projekt.</small></div>
    <div class="metric"><b>${values.envy_pairs}</b><span>Neidpaare</span><small>0 entspricht Neidfreiheit.</small></div>
    <div class="metric"><b>${values.proportional}/${values.proportional_total}</b><span>Proportionalität</span><small>Projekte mit mindestens proportionalem Anteil.</small></div>
    <div class="metric"><b>${values.gini}</b><span>Gini-Index</span><small>0 entspricht vollständiger Gleichverteilung.</small></div>
  </div>`;
}

function buildPayload(objective, explain = true) {
  const slots = weekSlots();
  const resources = state.resources.flatMap(resource => slots.map(slot => ({
    name: `${resource.name} — ${slot.label} (${slot.date})`,
    platform: resource.name, week_index: state.planningMode === "daily" ? Math.floor((slot.index + (new Date(`${state.planningStart}T12:00:00`).getDay() + 6) % 7) / 7) : slot.index, week_label: slot.label, date: slot.date,
    ...(state.planningMode === "daily" ? {day: slot.iso} : {}),
    capacity: slot.index >= resource.availableFrom && slot.index <= resource.availableTo ? (state.planningMode === "daily" ? resource.capacity : Math.min(resource.capacity, 1)) : 0
  })));
  const participants = state.participants.map(project => ({
    name: project.name,
    preferences: state.resources.flatMap((resource, resourceIndex) => slots.map(slot =>
      state.planningMode === "daily" || slot.index <= project.deadline ? project.preferences[resourceIndex] : 0
    ))
  }));
  const locks = Object.entries(state.locks).map(([projectName, lock]) => ({
    participant: state.participants.findIndex(project => project.name === projectName),
    resource: lock.resourceIndex * slots.length + lock.slotIndex
  })).filter(lock => lock.participant >= 0 && lock.resource >= 0 && lock.resource < resources.length);
  return {
    participants, resources, objective, project_groups: structuredClone(state.projectGroups),
    envy_free: $("#envyFree").checked,
    minimum_utility: +$("#minimum").value,
    locks: state.planningMode === "daily" ? state.dailyLocks.filter(lock => lock.slotIndex < slots.length).map(lock => ({participant: state.participants.findIndex(p => p.name === lock.participant), resource: lock.resourceIndex * slots.length + lock.slotIndex})) : locks,
    explain, custom_constraints: structuredClone(state.customConstraints),
    planning: state.planningMode === "daily" ? { mode: "daily", start: state.planningStart, days: slots.map(slot => slot.iso) } : { start: state.planningStart, weeks: state.planningWeeks }
  };
}

function objectiveName(objective) {
  return {
    utilitarian: "Gesamtzufriedenheit",
    rawls: "niedrigste Einzelbewertung",
    nash: "Nash-Ausgleichswert"
    ,leximin: "Leximin-Profil"
  }[objective];
}

function comparison(results, selected) {
  const strategies = [
    { key: "utilitarian", name: "Gesamteignung", goal: "Maximiert die Summe aller Bewertungen." },
    { key: "rawls", name: "Rawls", goal: "Maximiert die niedrigste Einzelbewertung." },
    { key: "leximin", name: "Leximin", goal: "Verbessert zuerst die niedrigste, dann die zweitniedrigste Bewertung usw." },
    { key: "nash", name: "Nash", goal: "Maximiert das Produkt der Bewertungen." }
  ];
  const number = value => new Intl.NumberFormat("de-DE", { maximumFractionDigits: 3 }).format(value);
  const rows = strategies.map((strategy, index) => ({ ...strategy, index: index + 1,
    result: results.find(result => result.objective === strategy.key) }));
  const valid = rows.filter(row => row.result?.status === "optimal" &&
    Number.isFinite(row.result.metrics?.utilitarian) && Number.isFinite(row.result.metrics?.rawls));
  const daily = valid.some(row => row.result.metric_scope === "participant_day") || state.planningMode === "daily";
  const fallbackCount = state.participants.length * (daily ? weekSlots().length : 1);
  const assignmentCount = Math.max(1, ...valid.map(row => row.result.assignments?.length || fallbackCount));
  const maximum = assignmentCount * 10;
  const scope = daily ? "Projekt und Tag" : "Projekt";
  const groups = [];
  valid.forEach(row => {
    const total = row.result.metrics.utilitarian;
    const minimum = row.result.metrics.rawls;
    let group = groups.find(item => item.total === total && item.minimum === minimum);
    if (!group) { group = { total, minimum, rows: [] }; groups.push(group); }
    group.rows.push(row);
  });
  const x = value => 88 + value / maximum * 640;
  const y = value => 300 - value / 10 * 260;
  const placed = [];
  const points = groups.map(group => {
    const px = x(group.total), py = y(group.minimum);
    const label = group.rows.map(row => row.index).join(" · ");
    const width = label.length * 7 + 16;
    const candidates = [[14, -32], [14, 12], [-width - 14, -32], [-width - 14, 12], [14, -58], [14, 38]];
    let box;
    for (const [dx, dy] of candidates) {
      const candidate = { x: Math.max(90, Math.min(726 - width, px + dx)),
        y: Math.max(42, Math.min(274, py + dy)), width, height: 24 };
      box = candidate;
      if (!placed.some(other => candidate.x < other.x + other.width + 5 && candidate.x + width + 5 > other.x &&
          candidate.y < other.y + other.height + 5 && candidate.y + 29 > other.y)) break;
    }
    placed.push(box);
    const chosen = group.rows.some(row => row.key === selected);
    const description = `${group.rows.map(row => `${row.index}: ${row.name}`).join("; ")}. Gesamtbewertung ${number(group.total)} Punkte. Niedrigste Bewertung ${number(group.minimum)} von 10.${chosen ? " Enthält die ausgewählte Strategie." : ""}`;
    return `<g class="fairness-point ${chosen ? "is-selected" : ""}" tabindex="0" role="img" aria-label="${esc(description)}">
      <title>${esc(description)}</title>
      <line x1="${px}" y1="${py}" x2="${box.x + width / 2}" y2="${box.y + 12}" class="fairness-leader"/>
      <circle cx="${px}" cy="${py}" r="${chosen ? 8 : 6}"/>
      <rect x="${box.x}" y="${box.y}" width="${width}" height="24" rx="5"/>
      <text x="${box.x + width / 2}" y="${box.y + 16}" text-anchor="middle">${label}</text>
    </g>`;
  }).join("");
  const chosen = valid.find(row => row.key === selected);
  const samePoint = valid.length > 1 && groups.length === 1;
  const summary = chosen ? `<p class="fairness-summary"><b>Ausgewählt: ${esc(chosen.name)}.</b> ${number(chosen.result.metrics.utilitarian)} Punkte insgesamt; die niedrigste Bewertung beträgt ${number(chosen.result.metrics.rawls)} von 10 je ${scope}.</p>` : "";
  const chart = valid.length ? `<figure class="fairness-figure">
    <div class="fairness-plot-scroll" role="region" aria-label="Diagramm zum Strategievergleich" tabindex="0">
      <svg class="fairness-plot" viewBox="0 0 800 400" role="img" aria-labelledby="fairnessPlotTitle fairnessPlotDescription">
        <title id="fairnessPlotTitle">Gesamtbewertung und niedrigste Einzelbewertung im Vergleich</title>
        <desc id="fairnessPlotDescription">Die waagerechte Achse zeigt die Summe von 0 bis ${maximum} Punkten. Die senkrechte Achse zeigt die niedrigste Bewertung von 0 bis 10. Weiter rechts bedeutet eine höhere Summe, weiter oben eine höhere Mindestbewertung. Die Ziffern verweisen auf die Strategien in der Tabelle. Identische Koordinaten werden zusammengefasst.</desc>
        ${[0, 2, 4, 6, 8, 10].map(tick => `<line x1="88" y1="${y(tick)}" x2="728" y2="${y(tick)}" class="fairness-grid"/><text x="74" y="${y(tick) + 4}" text-anchor="end" class="fairness-tick">${tick}</text>`).join("")}
        ${[0, 1, 2, 3, 4, 5].map(tick => `<line x1="${x(maximum * tick / 5)}" y1="40" x2="${x(maximum * tick / 5)}" y2="300" class="fairness-grid"/><text x="${x(maximum * tick / 5)}" y="324" text-anchor="middle" class="fairness-tick">${number(maximum * tick / 5)}</text>`).join("")}
        <path d="M88 40 V300 H728" class="fairness-axes"/>
        <text x="408" y="357" text-anchor="middle" class="fairness-axis-title">Gesamtbewertung: Summe aller Bewertungen (Punkte) →</text>
        <text transform="translate(25 170) rotate(-90)" text-anchor="middle" class="fairness-axis-title">Niedrigste Einzelbewertung (0–10) →</text>
        ${points}
      </svg>
    </div>
    <figcaption><b>So liest du das Diagramm:</b> Weiter rechts = höhere Gesamtbewertung. Weiter oben = bessere Bewertung für das am schlechtesten bewertete ${daily ? "Projekt an einem Tag" : "Projekt"}. Orange markiert den Punkt der ausgewählten Strategie. Die Ziffern gehören zur Tabelle.</figcaption>
  </figure>` : '<p class="fairness-summary">Es liegen noch keine optimalen Ergebnisse für den Diagrammvergleich vor.</p>';
  return `<section class="comparison" aria-labelledby="fairnessHeading">
    <div class="comparison-head"><div><span class="result-step">STRATEGIEN VERGLEICHEN</span><h3 id="fairnessHeading">Gesamtbewertung oder Mindestbewertung?</h3></div>
      <p>Alle Strategien verwenden dieselben Projekte, Bewertungen und Regeln. Sie unterscheiden sich darin, welches Ziel sie optimieren.</p></div>
    ${summary}${chart}
    ${samePoint ? '<p class="fairness-overlap"><b>Alle berechneten Strategien liegen auf demselben Punkt.</b> Gesamt- und Mindestbewertung sind identisch. Die Zuweisungen oder andere Kennzahlen können sich trotzdem unterscheiden.</p>' : groups.some(group => group.rows.length > 1) ? '<p class="fairness-overlap">Mehrere Ziffern an einem Punkt bedeuten: Diese Strategien haben dieselbe Gesamt- und Mindestbewertung. Ihre Zuweisungen können sich unterscheiden.</p>' : ""}
    ${valid.length ? `<p class="fairness-scale">Die Summe umfasst ${assignmentCount} Bewertungen${daily ? " (eine je Projekt und Tag)" : " (eine je Projekt)"}. Die waagerechte Skala reicht deshalb bis ${maximum} Punkte (${assignmentCount} × 10). Dieser rechnerische Höchstwert muss unter den geltenden Regeln nicht erreichbar sein. Das Diagramm zeigt zwei Kennzahlen, keine Rangfolge aller Fairnesskriterien.</p>` : ""}
    <div class="fairness-table-scroll"><table class="fairness-table"><caption>Exakte Ergebnisse und Optimierungsziele der vier Strategien</caption>
      <thead><tr><th scope="col">Strategie und Ziel</th><th scope="col">Gesamt<br>(Punkte) ↑</th><th scope="col">Minimum<br>(von 10) ↑</th><th scope="col">Neidvergleiche ↓</th><th scope="col">Gini ↓</th></tr></thead>
      <tbody>${rows.map(row => {
        const result = row.result;
        const available = valid.includes(row);
        return `<tr class="${row.key === selected ? "selected" : ""}"><th scope="row"><span class="fairness-key">${row.index}</span> ${esc(row.name)}${row.key === selected ? '<span class="fairness-selected">ausgewählt</span>' : ""}<small>${esc(row.goal)}</small></th>${available ? `<td>${number(result.metrics.utilitarian)}</td><td>${number(result.metrics.rawls)}</td><td>${Number.isFinite(result.metrics.envy_pairs) ? number(result.metrics.envy_pairs) : "–"}</td><td>${Number.isFinite(result.metrics.gini) ? number(result.metrics.gini) : "–"}</td>` : '<td colspan="4">Kein optimales Ergebnis verfügbar; nicht eingezeichnet.</td>'}</tr>`;
      }).join("")}</tbody></table></div>
    <details class="fairness-definitions"><summary>Was bedeuten die weiteren Kennzahlen?</summary><p><b>Neidvergleiche:</b> Anzahl gerichteter Vergleiche, bei denen ein Projekt die Zuweisung eines anderen höher bewertet als seine eigene${daily ? "; je Tag gezählt" : ""}. 0 bedeutet: kein solcher Vergleich.</p><p><b>Gini:</b> Ungleichheit der zugeteilten Bewertungen${daily ? " über alle Projekt-Tage" : ""}. 0 bedeutet gleiche Bewertungen; höhere Werte bedeuten größere Unterschiede. Gleiche Bewertungen können auch gemeinsam niedrig sein.</p><p>↑ = höherer Kennzahlenwert; ↓ = bei dieser Kennzahl ist ein niedrigerer Wert günstiger. Die gewählte Strategie optimiert ihr angegebenes Ziel, nicht automatisch alle Kennzahlen zugleich.</p></details>
  </section>`;
}

function timeline(assignments) {
  const slots = weekSlots();
  const assignmentMap = new Map();
  assignments.forEach(item => assignmentMap.set(item.resource, [...(assignmentMap.get(item.resource) || []), item]));
  const header = slots.map(slot => `<div class="calendar-head"><b>${slot.label}</b><small>${slot.date}</small></div>`).join("");
  const rows = state.resources.map((resource, resourceIndex) => `<div class="calendar-row">
    <div class="calendar-resource"><b>${esc(resource.name)}</b><small>Kapazität ${resource.capacity}</small></div>
    ${slots.map(slot => {
      const key = `${resource.name} — ${slot.label} (${slot.date})`;
      const items = assignmentMap.get(key) || [];
      const available = resource.capacity > 0 && slot.index >= resource.availableFrom && slot.index <= resource.availableTo;
      return `<div class="calendar-cell ${available ? "" : "unavailable"}" data-drop-resource="${resourceIndex}" data-drop-slot="${slot.index}">
        ${items.length ? items.map(item => { const locked = state.planningMode === "daily" ? state.dailyLocks.some(lock => lock.participant === item.participant && lock.slotIndex === slot.index) : state.locks[item.participant]; return `<div class="calendar-card ${locked ? "locked" : ""}" style="--project-color:${projectColor(item.participant)}" draggable="true" data-project="${esc(item.participant)}"><b>${esc(item.participant)}</b><span>Eignung ${item.utility}/10</span>${locked ? '<small>🔒 manuell fixiert</small>' : '<small>↔ verschieben</small>'}</div>`; }).join("") : `<span class="empty-slot">${available ? "frei" : "nicht verfügbar"}</span>`}
      </div>`;
    }).join("")}
  </div>`).join("");
  return `<section class="timeline-section"><div class="calendar-title"><div><span class="result-step">INTERAKTIVER ALLOKATIONSKALENDER</span><h3>Zuweisungen per Drag-and-drop ändern</h3><p>Ziehe eine Projektkarte auf eine andere Plattform oder Kalenderwoche. CPMpy prüft die Änderung sofort.</p></div>${(Object.keys(state.locks).length + state.dailyLocks.length) ? '<button id="clearLocks" class="ghost">Manuelle Änderungen zurücksetzen</button>' : ""}</div><div class="calendar-scroll"><div class="calendar-grid" style="--weeks:${slots.length}"><div class="calendar-corner">Plattform / Zeit</div>${header}${rows}</div></div></section>`;
}

function bindCalendar() {
  document.querySelectorAll(".calendar-card").forEach(card => card.addEventListener("dragstart", event => {
    event.dataTransfer.setData("text/plain", card.dataset.project);
    event.dataTransfer.setData("application/json", JSON.stringify({slot: +card.closest(".calendar-cell").dataset.dropSlot}));
    event.dataTransfer.effectAllowed = "move";
  }));
  document.querySelectorAll(".calendar-cell:not(.unavailable)").forEach(cell => {
    cell.addEventListener("dragover", event => { event.preventDefault(); cell.classList.add("drag-over"); });
    cell.addEventListener("dragleave", () => cell.classList.remove("drag-over"));
    cell.addEventListener("drop", async event => {
      event.preventDefault();
      cell.classList.remove("drag-over");
      const project = event.dataTransfer.getData("text/plain");
      if (state.planningMode === "daily") {
        const origin = JSON.parse(event.dataTransfer.getData("application/json") || "{}");
        if (origin.slot !== +cell.dataset.dropSlot) {
          setPlanNotice("Im Tagesmodus bitte innerhalb desselben Tages verschieben.");
          return;
        }
        state.dailyLocks = state.dailyLocks.filter(lock => lock.participant !== project || lock.slotIndex !== +cell.dataset.dropSlot);
        state.dailyLocks.push({participant: project, resourceIndex: +cell.dataset.dropResource, slotIndex: +cell.dataset.dropSlot});
      } else state.locks[project] = { resourceIndex: +cell.dataset.dropResource, slotIndex: +cell.dataset.dropSlot };
      await solveScenario(false, { before: state.lastResult, project });
    });
  });
  const clear = $("#clearLocks");
  if (clear) clear.onclick = async () => {
    state.locks = {};
    state.dailyLocks = [];
    await solveScenario(false, { before: state.lastResult });
  };
}

function manualMoveExplanation(move, result, objective) {
  if (!move) return "";
  const title = move.project ? `Manuelle Verschiebung von ${move.project}` : "Manuelle Fixierungen zurückgesetzt";
  if (result.status === "infeasible") {
    return `<h3>${esc(title)}</h3><p>Mit dieser Änderung gibt es keinen zulässigen Plan.</p>`;
  }
  if (move.before?.status !== "optimal") return "";

  const assignmentKey = assignment => JSON.stringify([assignment.participant, assignment.day]);
  const previous = new Map(move.before.assignments.map(assignment => [assignmentKey(assignment), assignment.resource]));
  const changes = result.assignments.flatMap(assignment => {
    const from = previous.get(assignmentKey(assignment));
    if (from === assignment.resource) return [];
    const label = assignment.day ? `${assignment.participant} (${assignment.day})` : assignment.participant;
    return [`<li>${esc(label)}: ${from === undefined ? "" : `${esc(from)} → `}${esc(assignment.resource)}</li>`];
  });
  const before = move.before.metrics[objective];
  const after = result.metrics[objective];
  const score = value => Array.isArray(value) ? `[${value.join(", ")}]` : String(value);
  return `<section class="plain-help manual-move-explanation" aria-live="polite">
    <h3>${esc(title)}</h3>
    <p>Vergleich mit dem zuvor angezeigten Plan. ${esc(objectiveName(objective))} (${esc(score(before))} → ${esc(score(after))}).</p>
    ${changes.length ? `<ul>${changes.join("")}</ul>` : "<p>Die Zuordnungen bleiben gleich.</p>"}
  </section>`;
}

function alternativeExplanation(alternative) {
  if (alternative.explanation_type === "mus") {
    return `<details class="counterfactual impossible">
      <summary><b>${esc(alternative.resource)}</b> · nicht möglich</summary>
      <p>${esc(alternative.explanation)}</p>
      <p class="method-label">Minimale Konfliktmenge (MUS)</p>
      <ul>${alternative.conflict.map(item => `<li>${esc(item.description)}</li>`).join("")}</ul>
    </details>`;
  }
  const direction = alternative.objective_change === 0
    ? "bleibt gleich"
    : `${alternative.objective_change > 0 ? "+" : ""}${alternative.objective_change}`;
  return `<details class="counterfactual possible">
    <summary><b>${esc(alternative.resource)}</b> · als Gegenwelt berechnen</summary>
    <p>${esc(alternative.explanation)}</p>
    <p><b>Auswirkung auf ${objectiveName(alternative.objective)}:</b> ${direction}</p>
    <p class="method-label">Dafür notwendige Änderungen</p>
    <ul>${alternative.reassignments.map(change => `<li>${esc(change.participant)}: ${esc(change.from)} → ${esc(change.to)}</li>`).join("")}</ul>
    <p class="counter-metrics">Neue Werte: Gesamt ${alternative.metrics.utilitarian}, niedrigste Bewertung ${alternative.metrics.rawls}/10, Nash ${alternative.metrics.nash}</p>
  </details>`;
}

function assignmentExplanationPanels(assignment, index) {
  return `<details class="assignment-analysis" data-assignment-alternatives="${index}">
    <summary>Warum diese Zuordnung? Alternativen, MUS und CFE</summary>
    <p>Was wäre, wenn ${esc(assignment.participant)} eine andere Plattform${assignment.day ? " an diesem Tag" : " oder ein anderes Zeitfenster"} erhält? Möglich: Gegenwelt mit Umplanungen (CFE). Unmöglich: widersprüchliche Regeln (MUS).</p>
    <div class="assignment-alternatives" aria-live="polite">Beim Aufklappen werden die Alternativen mit CPMpy geprüft. Die Verteilung bleibt unverändert.</div>
  </details><details class="assignment-analysis" data-assignment-utility="${index}">
    <summary>Warum diese Bewertung?</summary><div class="assignment-utility-answer" aria-live="polite"></div>
  </details>`;
}

function bindAssignmentExplanations() {
  const scenario = state.lastPayload;
  const displayed = state.lastResult;
  if (!scenario || !displayed?.assignments) return;
  const referenceAssignments = structuredClone(displayed.assignments);
  const current = () => state.lastPayload === scenario && state.lastResult === displayed &&
    JSON.stringify(buildPayload(document.querySelector("[name=objective]:checked").value, true)) === JSON.stringify(scenario);
  // Bound solver concurrency across all expanded project cards.
  const queue = [];
  let active = 0;
  const drain = () => {
    while (active < 2 && queue.length) {
      const task = queue.shift();
      active++;
      Promise.resolve().then(task).finally(() => { active--; drain(); });
    }
  };
  const enqueue = task => { queue.push(task); drain(); };
  const outdated = "Der Plan wurde geändert. Bitte zuerst neu berechnen und die Erklärung erneut aufklappen.";
  const request = async intent => {
    if (!current()) throw new Error(outdated);
    const response = await fetch("/api/explain", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ intent, scenario, reference_assignments: referenceAssignments })
    });
    const result = await response.json();
    if (!current()) throw new Error(outdated);
    if (!response.ok) throw new Error(result.error || "Die Erklärung konnte nicht berechnet werden.");
    return result;
  };
  document.querySelectorAll("[data-assignment-alternatives]").forEach(panel => {
    const assignment = displayed.assignments[+panel.dataset.assignmentAlternatives];
    const container = panel.querySelector(".assignment-alternatives");
    let entries;
    panel.addEventListener("toggle", () => {
      if (!panel.open) return;
      if (!current()) { container.textContent = outdated; entries = undefined; return; }
      if (!entries) {
        const alternatives = scenario.resources.filter(resource => resource.name !== assignment.resource &&
          (!assignment.day || resource.day === assignment.day));
        container.textContent = "";
        entries = alternatives.map(resource => {
          const details = document.createElement("details");
          details.className = "counterfactual";
          const summary = document.createElement("summary");
          const name = document.createElement("b");
          name.textContent = resource.name;
          const status = document.createElement("span");
          status.className = "alternative-status";
          status.textContent = "Prüfung ausstehend";
          summary.append(name, status);
          const body = document.createElement("div");
          body.className = "inline-evidence";
          details.append(summary, body);
          container.append(details);
          const entry = { done: false, loading: false };
          entry.load = () => {
            if (entry.loading || entry.done) return;
            entry.loading = true;
            status.textContent = "Wird geprüft …";
            body.textContent = "CPMpy prüft diese Alternative zum angezeigten Plan …";
            enqueue(async () => {
              try {
                const result = await request({ action: "counterfactual", participant: assignment.participant, resource: resource.name });
                const feasible = result.evidence?.status === "optimal";
                const impossible = result.evidence?.status === "infeasible";
                entry.done = feasible || impossible;
                details.className = `counterfactual ${feasible ? "possible" : impossible ? "impossible" : ""}`;
                status.textContent = feasible ? "Möglich · CFE" : impossible ? "Nicht möglich · MUS" : "Prüfung nicht abgeschlossen";
                body.innerHTML = `${feasible ? '<p class="method-label">Kontrafaktische Erklärung (CFE)</p>' : ""}${evidenceView(result)}`;
                if (!entry.done) addRetry();
              } catch (error) {
                status.textContent = "Nicht geprüft";
                body.textContent = error.message;
                if (current()) addRetry();
              } finally { entry.loading = false; }
            });
          };
          const addRetry = () => {
            const button = document.createElement("button");
            button.type = "button";
            button.className = "ghost";
            button.textContent = "Erneut prüfen";
            button.onclick = () => { button.remove(); entry.load(); };
            body.append(button);
          };
          return entry;
        });
        if (!entries.length) container.textContent = "Im berechneten Modell gibt es für diese Zuweisung keine weitere Plattform oder kein weiteres Zeitfenster.";
      }
      entries.forEach(entry => entry.load());
    });
  });
  document.querySelectorAll("[data-assignment-utility]").forEach(panel => {
    const assignment = displayed.assignments[+panel.dataset.assignmentUtility];
    const answer = panel.querySelector(".assignment-utility-answer");
    let done = false, loading = false;
    panel.addEventListener("toggle", () => {
      if (!panel.open) return;
      if (!current()) { answer.textContent = outdated; done = false; return; }
      if (done || loading) return;
      loading = true;
      answer.textContent = "CPMpy prüft die Bewertung …";
      enqueue(async () => {
        try {
          const result = await request({ action: "utility_explanation", participant: assignment.participant, resource: assignment.resource });
          answer.innerHTML = evidenceView(result);
          done = result.evidence?.status === "optimal";
        } catch (error) { answer.textContent = error.message; }
        finally { loading = false; }
      });
    });
  });
}

function intentRuleLabel(rule) {
  if (rule.kind === "group_utility") {
    const scope = rule.scope === "dynamic" ? "dauerhaft für alle jeweiligen Mitglieder" : `nur für ${rule.projects.join(", ")}`;
    return `Gruppe ${rule.group}: ${{ge:"mindestens",le:"höchstens",eq:"genau"}[rule.op]} ${rule.value} Punkte; ${scope}`;
  }
  return `${rule.platform}: höchstens ${rule.limit} Projekte; ${{weekly:"pro Woche",total:"insgesamt",unresolved:"Zeitumfang ungeklärt; vor jeder Berechnung geprüft"}[rule.scope]}; einschließlich neuer Projekte`;
}

function renderIntentReview(host, result, current) {
  host.innerHTML = `<h3>Gespeicherte Bedeutung erneut klären</h3><p>${esc(result.message || "Die Änderung macht eine offene Bedeutung relevant.")}</p>`;
  (result.intent_reviews || []).forEach(review => {
    const description = document.createElement("p");
    description.textContent = `${review.question}: ${review.message}`;
    host.append(description);
    (review.witness || []).forEach(row => {
      const line = document.createElement("p");
      line.textContent = `${row.project}: ${row.slot}`;
      host.append(line);
    });
    if (review.status === "equivalent_in_context") return;
    ["Pro Kalenderwoche", "Insgesamt im Planungshorizont"].forEach((label, index) => {
      const button = document.createElement("button");
      button.className = "secondary";
      button.textContent = label;
      button.onclick = async () => {
        if (!current() || JSON.stringify(state.customConstraints[review.index]) !== JSON.stringify(review.rule)) {
          host.textContent = "Szenario geändert. Bitte erneut berechnen.";
          return;
        }
        state.customConstraints[review.index] = {...review.rule, scope: index ? "total" : "weekly"};
        renderCustomRules();
        await solveScenario(false);
      };
      host.append(button);
    });
  });
}

function renderCustomRules() {
  const rules = $("#customRules");
  const labels = { require: "Erlaubte Zeitfenster", forbid: "Verbotene Zeitfenster", minimum_utility: "Mindestbewertung" };
  rules.innerHTML = state.customConstraints.map((rule, index) => `<div class="active-rule"><span class="pill">${rule.scope === "unresolved" ? "Bedeutung offen" : "Aktiv"} ${index + 1}</span><div class="rule-copy">${esc(rule.type === "intent" ? intentRuleLabel(rule) : rule.type === "expression" ? (state.constraintDescriptions[JSON.stringify(rule)] || JSON.stringify(rule.expression)) : `${rule.participant}: ${labels[rule.type]} ${rule.resources.join("; ")} ${rule.minimum === null ? "" : rule.minimum}`)} </div><button class="ghost" data-remove-rule="${index}">Entfernen</button></div>`).join("");
  rules.querySelectorAll("[data-remove-rule]").forEach(button => button.onclick = async () => {
    state.customConstraints.splice(+button.dataset.removeRule, 1);
    renderCustomRules();
    $("#result").classList.add("hidden");
    await solveScenario(false);
  });
}

$("#addConstraint").onclick = () => {
  const editor = $("#constraintEditor");
  const open = editor.classList.contains("hidden");
  editor.classList.toggle("hidden", !open);
  $("#addConstraint").setAttribute("aria-expanded", String(open));
  if (open) {
    renderRuleExamples();
    $("#constraintQuestion").focus();
  }
};
async function requestConstraint(context = null) {
  const button = $("#checkConstraint");
  const answer = $("#constraintAnswer");
  const currentScenario = () => buildPayload(document.querySelector("[name=objective]:checked").value, true);
  const scenario = context ? context.scenario : currentScenario();
  const question = context ? context.question : $("#constraintQuestion").value;
  const clarifications = context ? context.clarifications : [];
  if (JSON.stringify(currentScenario()) !== JSON.stringify(scenario) || $("#constraintQuestion").value !== question) {
    answer.classList.remove("hidden");
    answer.textContent = "Regel oder Szenario geaendert. Bitte mit Regel pruefen neu beginnen.";
    return;
  }
  button.disabled = true;
  answer.classList.remove("hidden");
  setRuleStage("checking");
  answer.textContent = "Regel wird zerlegt; eindeutige Teilbedingungen werden danach mit CPMpy geprueft ...";
  try {
    const response = await fetch("/api/constraints/propose", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, scenario, clarifications })
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Regel konnte nicht geprueft werden.");
    if (JSON.stringify(currentScenario()) !== JSON.stringify(scenario) || $("#constraintQuestion").value !== question) {
      answer.textContent = "Eingaben waehrend der Pruefung geaendert. Bitte erneut pruefen.";
      return;
    }
    const related = result.related_rules?.length
      ? `<details open><summary>Verknüpfte bestehende Regeln</summary><ul>${result.related_rules.map(rule => `<li>${esc(rule.description)}</li>`).join("")}</ul></details>`
      : "";
    const planningKnowledge = (result.planning_knowledge || []).map(item => `<section class="evidence-card">
      <h4>Planungswissen · ${esc(item.title)}</h4><p>${esc(item.description)}</p>
      <p><b>Zu klären</b> ${esc(item.scope_question)}</p><p>${esc(item.model_note)}</p>
      <small>${esc(item.source)}</small>
    </section>`).join("");
    const documentation = result.documentation?.length
      ? `<details open><summary>Passende Dokumentation im Second Brain</summary><ul>${result.documentation.map(item =>
        `<li><b>${esc(item.title)}</b> <small>(${esc(item.filename)})</small>
          ${item.excerpt ? `<blockquote class="brain-document-text">${esc(item.excerpt)}${item.excerpt_truncated ? " …" : ""}</blockquote>` : ""}</li>`
      ).join("")}</ul></details>`
      : "";
    if (result.status === "needs_clarification") {
      setRuleStage("clarify");
      answer.innerHTML = `<p><b>Rueckfrage:</b> ${esc(result.question)}</p><p>Urspruengliche Regel: ${esc(question)}</p>${planningKnowledge}${related}${documentation}`;
      if (result.scope_evidence) {
        const evidence = document.createElement("p");
        evidence.textContent = result.scope_evidence.message;
        answer.append(evidence);
        if (result.scope_evidence.status === "distinguishable") {
          const interpretations = result.scope_evidence.interpretations || [];
          if (interpretations.length) {
            const comparison = document.createElement("ul");
            comparison.setAttribute("aria-label", "Geltungsbereiche im Vergleich");
            interpretations.forEach(interpretation => {
              const row = document.createElement("li");
              row.textContent = `${interpretation.scope}: ${interpretation.allows_witness ? "Beispielplan erlaubt" : "Beispielplan unzulässig"}`;
              comparison.append(row);
            });
            answer.append(comparison);
          }
          const assignments = document.createElement("ul");
          assignments.setAttribute("aria-label", "Beispielplan");
          (result.scope_evidence.witness || []).forEach(item => {
            const row = document.createElement("li");
            row.textContent = `${item.project}: ${item.slot}`;
            assignments.append(row);
          });
          answer.append(assignments);
        }
      }
      clarifications.forEach(entry => {
        const previous = document.createElement("p");
        previous.textContent = `${entry.question} ? ${entry.answer}`;
        answer.append(previous);
      });
      const input = document.createElement("input");
      input.setAttribute("aria-label", "Antwort auf die Rueckfrage");
      input.placeholder = "Antwort eingeben";
      const submit = document.createElement("button");
      submit.className = "secondary";
      submit.textContent = "Antwort senden";
      const controls = [input, submit];
      const send = async value => {
        if (!value.trim()) { input.focus(); return; }
        controls.forEach(control => control.disabled = true);
        await requestConstraint({ question, scenario, clarifications: [...clarifications, { question: result.question, answer: value.trim() }] });
      };
      (result.options || []).forEach(option => {
        const choice = document.createElement("button");
        choice.className = "ghost";
        choice.textContent = option;
        choice.onclick = () => send(option);
        controls.push(choice);
        answer.append(choice);
      });
      submit.onclick = () => send(input.value);
      input.onkeydown = event => { if (event.key === "Enter") { event.preventDefault(); send(input.value); } };
      answer.append(input, submit);
      input.focus();
      return;
    }
    const decomposition = result.decomposition?.length ? `<p><b>Erkannte Teilbedingungen:</b></p><ol>${result.decomposition.map(part => `<li>${esc(part.text)}</li>`).join("")}</ol>` : "";
    const explanation = result.evidence?.status === "infeasible"
      ? evidenceView(result)
      : `<p>${esc(result.answer).replace(/\n/g, "<br>")}</p>`;
    answer.innerHTML = decomposition + explanation + constraintReview(result) + planningKnowledge + related + documentation;
    setRuleStage(result.feasible ? "proposal" : "error");
    if (result.feasible) {
      answer.insertAdjacentHTML("beforeend", "<p><b>Noch nicht aktiv:</b> Die erkannte Regel muss erst uebernommen werden.</p>");
      const apply = document.createElement("button");
      apply.className = "secondary";
      apply.textContent = "Regel uebernehmen und berechnen";
      answer.append(apply);
      apply.onclick = async () => {
        apply.disabled = true;
        if (JSON.stringify(currentScenario()) !== JSON.stringify(scenario) || $("#constraintQuestion").value !== question) {
          answer.append(" Eingaben geaendert. Bitte die Regel erneut pruefen.");
          return;
        }
        state.constraintDescriptions[JSON.stringify(result.rule)] = result.description;
        state.customConstraints.push(result.rule);
        state.graphRuleToReveal = result.rule;
        renderCustomRules();
        $("#result").classList.add("hidden");
        setRuleStage("active");
        answer.textContent = "Regel aktiv. Der Plan wird neu berechnet.";
        await solveScenario(false);
      };
    }
  } catch (error) {
    setRuleStage("error");
    answer.textContent = error.message;
  } finally {
    button.disabled = false;
  }
}
$("#checkConstraint").onclick = () => requestConstraint();

function constraintReview(result) {
  const scope = result.constraint_scope;
  const effect = result.evidence?.effect;
  const scopeLabels = {
    weekly: "Pro Kalenderwoche", total: "Insgesamt im Planungshorizont",
    unresolved: "Offen · Bedeutungen sind im aktuellen Szenario gleichwertig",
    dynamic: "Aktuelle und zukünftige Gruppenmitglieder",
    snapshot: "Nur die festgelegten Gruppenmitglieder",
    week_comparison: "Vergleich von Kalenderwochen"
  };
  const fields = scope ? [
    ["Projekte", scope.all_projects ? ["Alle aktuellen und künftig hinzugefügten Projekte"] : scope.projects],
    ["Projektgruppen", scope.groups], ["Plattformen", scope.platforms], ["Zeitfenster", scope.slots],
    ["Auslegung", scopeLabels[scope.scope] ? [scopeLabels[scope.scope]] : []]
  ].filter(([, values]) => values?.length) : [];
  const summary = {
    restricts: "Die Regel schränkt die Planung ein. CPMpy hat einen bisher zulässigen Plan gefunden, der gegen die neue Regel verstößt.",
    implied: "Die Regel folgt bereits aus den aktiven Bedingungen. Sie schließt im aktuellen Szenario keinen weiteren Plan aus.",
    conflict: "Die neue Regel macht das bisher erfüllbare Modell unlösbar.",
    baseline_infeasible: "Das bisherige Modell ist bereits unlösbar.",
    unknown: "CPMpy konnte die zusätzliche Wirkung der Regel nicht abschließend bestimmen."
  }[effect?.status];
  return `${fields.length ? `<section class="evidence-card"><h4>Erkannter Geltungsbereich</h4>
    <dl>${fields.map(([title, values]) => `<dt><b>${title}</b></dt><dd>${esc(values.join(", "))}</dd>`).join("")}</dl>
  </section>` : ""}
  ${summary ? `<section class="evidence-card"><h4>Wirkung auf zulässige Pläne</h4><p>${summary}</p>
    ${effect.witness?.length ? `<details><summary>Beispiel für einen ausgeschlossenen Plan</summary>
      <ul>${effect.witness.map(item => `<li>${esc(item.project)} → ${esc(item.slot)}</li>`).join("")}</ul></details>` : ""}
  </section>` : ""}`;
}

function evidenceView(result) {
  const evidence = result.evidence || {};
  const intent = result.intent || {};
  const heading = evidence.analysis_type === "utility" ? "Warum diese Bewertung?" : evidence.status === "infeasible" ? "Unter diesen Regeln nicht moeglich" : evidence.status === "optimal" ? "Im gespeicherten Modell zulässig" : "Weitere Angaben erforderlich";
  const rules = (title, items, help) => items?.length ? `<section class="evidence-card conflicting"><h4>${title}</h4><p>${help}</p><ul>${items.map(rule => `<li>${esc(rule.description)}</li>`).join("")}</ul></section>` : "";
  const changes = evidence.reassignments || [];
  return `<div class="answer-meta">${esc(intent.participant || "Aktuelles Szenario")} ${intent.resource ? ` / ${esc(intent.resource)}` : ""} &middot; Quelle: CPMpy</div>
    <h3>${heading}</h3><p>${esc(result.answer || "").replace(/\n/g, "<br>")}</p>
    ${changes.length ? `<section class="evidence-card feasible"><h4>So aendert sich die Verteilung</h4>${changes.map(change => `<div class="reassignment"><b>${esc(change.participant)}</b><span>Von: ${esc(change.from)}</span><span>Nach: ${esc(change.to)}</span></div>`).join("")}</section>` : ""}
    ${evidence.assignment_evidence?.length ? `<section class="evidence-card"><h4>Zugrunde gelegte Eignungsbewertungen</h4><p>Positive Bewertungen erlauben eine Zuordnung; 0 sperrt sie. Eine fehlende technische Einschränkung kann die Berechnung nicht ersetzen.</p><ul>${evidence.assignment_evidence.map(row => `<li>${esc(row.participant)}: ${esc(row.resource)} — ${row.utility}/10</li>`).join("")}</ul></section>` : ""}
    ${rules("Konfliktmenge (MUS)", evidence.conflict, "Diese Bedingungen widersprechen sich gemeinsam. Entfernt man eine davon, ist diese Teilmenge widerspruchsfrei. Im Gesamtmodell können weitere Konflikte bestehen.")}
    ${rules("Eine mögliche Korrektur des Gesamtmodells (MCS)", evidence.correction_set, "Das Entfernen aller hier genannten Regeln macht das Gesamtmodell lösbar. Andere Korrekturmengen können existieren. Es wird keine Regel automatisch entfernt.")}
    ${evidence.correction_set?.length === 0 && evidence.status === "infeasible" ? "<p>Die festen Bedingungen sind bereits unvereinbar. Es gibt keine Korrekturmenge.</p>" : ""}`;
}

function llmPanel() {
  const scenario = state.lastPayload;
  return `<section class="llm-panel" id="explanationWorkspace"><span class="result-step">ENTSCHEIDUNGEN NACHVOLLZIEHEN</span><h3>Warum diese Zuordnung und keine andere?</h3>
    <p>Waehle eine konkrete Alternative. CPMpy berechnet sie neu und zeigt Umplanungen oder Konflikte. Diese Auswahl funktioniert auch ohne Sprachmodell.</p>
    <div class="explain-tools"><label>Projekt<select id="explainProject">${(scenario?.participants || []).map(p => `<option value="${esc(p.name)}">${esc(p.name)}</option>`).join("")}</select></label>
    <label>Alternative Plattform / Zeitfenster<select id="explainSlot">${(scenario?.resources || []).map(r => `<option value="${esc(r.name)}">${esc(r.name)}</option>`).join("")}</select></label>
    <button id="explainAlternative" class="secondary">Alternative pruefen</button></div>
    <div class="prompt-chips"><button data-explain-action="summary">Aktuelle Zuweisung</button><button data-explain-action="conflict">Konflikte pruefen</button></div>
    <details class="natural-question"><summary>Eigene Frage formulieren ? lokales LLM</summary><p>Das Sprachmodell erkennt die Frage; die Antwort wird aus Solver-Ergebnissen erstellt.</p>
    <div class="llm-input"><textarea id="llmQuestion" rows="2" aria-label="Frage zum Plan" placeholder="Kann Thermal Testing eine fruehere Woche erhalten? Bitte Plattform und KW nennen."></textarea><button id="askLlm" class="secondary">Frage pruefen</button></div></details>
    <div id="llmAnswer" class="llm-answer hidden" role="status"></div></section>`;
}

function bindLlmPanel() {
  const scenario = state.lastPayload;
  const referenceAssignments = state.lastResult?.status === "optimal" && state.lastResult.assignments?.length ? structuredClone(state.lastResult.assignments) : undefined;
  let requestVersion = 0;
  const request = async (intent = null) => {
    const version = ++requestVersion;
    const answer = $("#llmAnswer");
    const current = () => state.lastPayload === scenario && JSON.stringify(buildPayload(document.querySelector("[name=objective]:checked").value, true)) === JSON.stringify(scenario);
    answer.classList.remove("hidden");
    if (!current()) { answer.textContent = "Der Plan ist nicht aktuell. Bitte zuerst neu berechnen."; return; }
    answer.textContent = intent ? "CPMpy prueft die Alternative ..." : "Ollama erkennt die Frage; danach prueft CPMpy ...";
    const buttons = [$("#explainAlternative"), $("#askLlm")];
    buttons.forEach(button => button.disabled = true);
    try {
      const response = await fetch(intent ? "/api/explain" : "/api/chat", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(intent ? { intent, scenario, reference_assignments: referenceAssignments } : { question: $("#llmQuestion").value, scenario, reference_assignments: referenceAssignments })
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || "Die Abfrage konnte nicht berechnet werden.");
      if (version !== requestVersion || !current()) { answer.textContent = "Der Plan wurde inzwischen geaendert. Bitte erneut pruefen."; return; }
      answer.innerHTML = evidenceView(result);
    } catch (error) {
      if (version === requestVersion) answer.textContent = error.message;
    } finally {
      if (version === requestVersion) buttons.forEach(button => button.disabled = false);
    }
  };
  $("#explainAlternative").onclick = () => request({ action: "counterfactual", participant: $("#explainProject").value, resource: $("#explainSlot").value });
  $("#askLlm").onclick = () => request();
  document.querySelectorAll("[data-explain-utility]").forEach(button => button.onclick = async () => {
    $("#explainProject").value = button.dataset.explainUtility;
    $("#explanationWorkspace").scrollIntoView({ behavior: "smooth", block: "start" });
    await request({action: "utility_explanation", participant: button.dataset.explainUtility, resource: null});
  });
  document.querySelectorAll("[data-explain-action]").forEach(button => button.onclick = () => request({ action: button.dataset.explainAction, participant: null, resource: null }));
  document.querySelectorAll("[data-explain-project]").forEach(button => button.onclick = () => {
    $("#explainProject").value = button.dataset.explainProject;
    if (button.dataset.explainCurrent) {
      const currentResource = scenario.resources.find(r => r.name === button.dataset.explainCurrent);
      const alternative = scenario.resources.find(r => r.name !== button.dataset.explainCurrent && (!currentResource?.day || r.day === currentResource.day));
      $("#explainSlot").value = alternative?.name || button.dataset.explainCurrent;
    }
    $("#explanationWorkspace").scrollIntoView({ behavior: "smooth", block: "start" });
    $("#explainSlot").focus();
  });
}

function bindModelExport(output) {
  const payload = state.lastPayload;
  if (!payload) return;
  const toolbar = document.createElement("div");
  toolbar.className = "toolbar";
  const button = document.createElement("button");
  button.className = "secondary";
  button.textContent = "CPMpy-Modell speichern";
  const status = document.createElement("span");
  status.setAttribute("role", "status");
  toolbar.append(button, status);
  output.prepend(toolbar);
  button.onclick = async () => {
    button.disabled = true;
    status.textContent = "Modell wird exportiert ...";
    try {
      const response = await fetch("/api/model/export", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });
      if (!response.ok) throw new Error((await response.json()).error || "Export fehlgeschlagen");
      const url = URL.createObjectURL(await response.blob());
      const link = document.createElement("a");
      link.href = url;
      link.download = "socialcop-model.pickle";
      document.body.append(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      status.textContent = "Download gestartet.";
    } catch (error) {
      status.textContent = `Export fehlgeschlagen: ${error.message}`;
    } finally {
      button.disabled = false;
    }
  };
}

function show(data, comparisons = [], manualExplanation = "") {
  const output = $("#result");
  state.lastResult = data;
  output.classList.remove("hidden");
  if (data.error) {
    output.innerHTML = `<div class="error"><b>Bitte Eingaben prüfen</b><p>${esc(data.error)}</p></div>`;
    if (state.customConstraints.length) {
      output.insertAdjacentHTML("beforeend", llmPanel());
      bindLlmPanel();
    }
    return;
  }
  if (data.status === "infeasible") {
    output.innerHTML = `<div class="conflict">
      ${manualExplanation}
      <span class="result-step">03 · ERGEBNIS</span><h2>So ist keine Verteilung möglich</h2>
      <p>Diese Anforderungen widersprechen sich:</p>
      <ol>${data.conflict.map(item => `<li>${esc(item.description)}</li>`).join("")}</ol>
      ${data.correction_set?.length === 0 ? "<p>Die festen Bedingungen sind bereits unvereinbar. Es gibt keine Korrekturmenge.</p>" : ""}
      <p class="method-label">Was erklärt die Konfliktmenge (MUS)?</p><p>Die Liste zeigt eine inklusionsminimale widersprüchliche Teilmenge der Anforderungen. Entfernt man eine ihrer Bedingungen, ist diese Teilmenge widerspruchsfrei. Das Gesamtmodell kann trotzdem wegen weiterer Konflikte unlösbar bleiben.</p>
      ${data.correction_set?.length ? `<p class="method-label">Eine mögliche Korrektur des Gesamtmodells (MCS)</p><p>Das Entfernen aller folgenden Regeln macht das Gesamtmodell lösbar. Keine echte Teilmenge dieser Liste genügt dafür. Diese Korrekturmenge ist inklusionsminimal; andere Korrekturmengen können existieren, auch mit weniger Regeln:</p><ul>${data.correction_set.map(item => `<li>${esc(item.description)}</li>`).join("")}</ul>` : ""}
      <p class="next-tip"><b>Was kann ich tun?</b> Prüfe, welche Anforderungen fachlich geändert werden dürfen, und berechne danach erneut. Technische Unverträglichkeiten dürfen nicht einfach aufgehoben werden. Die Korrekturmenge ist eine Diagnose; es wird keine Regel automatisch geändert.</p>
      ${(Object.keys(state.locks).length + state.dailyLocks.length) ? '<button id="undoMove" class="secondary">Letzte manuelle Verschiebungen zurücksetzen</button>' : ""}
    </div>${llmPanel()}`;
    const undo = $("#undoMove");
    if (undo) undo.onclick = async () => { state.locks = {}; state.dailyLocks = []; await solveScenario(false); };
    bindLlmPanel();
    bindModelExport(output);
    output.scrollIntoView({ behavior: "smooth" });
    return;
  }
  output.innerHTML = `
    <div class="status-head"><div><span class="result-step">03 · ALLOKATIONSENTSCHEIDUNG</span><h2>OSIRIS-X schlägt diese Verteilung vor</h2></div><span class="pill">Formal geprüft</span></div>
    <div class="plain-help"><b>Beruecksichtigte Zusatzregeln: ${data.applied_constraints?.length || 0}</b>${(data.applied_constraints || []).map(rule => `<p>${esc(rule.description)}</p>`).join("")}</div>
    ${data.metric_scope === "participant_day" ? "<p>Fairnesswerte beziehen sich auf Projekt-Tage; die Gesamteignung summiert alle Tage.</p>" : ""}${metrics(data.metrics)}
    ${comparison(comparisons, document.querySelector("[name=objective]:checked").value)}
    ${manualExplanation}
    ${timeline(data.assignments)}
    <h3 class="section-title">Welches Projekt erhält welche Plattform?</h3>
    <div class="assignments">${data.assignments.map((assignment, index) => `
      <article class="assignment">
        <h3>${esc(assignment.participant)}</h3>
        <div class="resource">erhält ${esc(assignment.resource)}</div>
        <div class="score-line"><b>${assignment.utility}/10</b><span>${ratingWord(assignment.utility)}</span></div>
        <p>Die Zuweisung erfuellt die aktiven Regeln des berechneten Szenarios.</p>
        ${assignmentExplanationPanels(assignment, index)}
      </article>`).join("")}</div>
    <details class="additional-plan-questions"><summary>Weitere Fragen zum Plan</summary>${llmPanel()}</details>`;
  bindCalendar();
  bindLlmPanel();
  bindAssignmentExplanations();
  bindModelExport(output);
  output.scrollIntoView({ behavior: "smooth" });
}

async function solveScenario(scrollToResult = true, manualMove = null) {
  const version = ++state.solveVersion;
  const selectedObjective = document.querySelector("[name=objective]:checked").value;
  const payload = buildPayload(selectedObjective, true);
  const stillCurrent = () => version === state.solveVersion && JSON.stringify(buildPayload(document.querySelector("[name=objective]:checked").value, true)) === JSON.stringify(payload);
  const button = $("#solve");
  button.disabled = true;
  setPlanNotice("Plan und Fairnessziele werden berechnet ...", true);
  button.querySelector("span").textContent = "Szenarien werden berechnet …";
  try {
    const response = await fetch("/api/solve", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ...payload, explain: false })
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Berechnung fehlgeschlagen");
    if (!stillCurrent()) return;
    if (result.status === "needs_clarification") {
      const host = $("#result");
      host.classList.remove("hidden");
      state.lastResult = result;
      renderIntentReview(host, result, stillCurrent);
      setPlanNotice("Die Modelländerung braucht eine ausdrückliche Klärung. Es wurde kein neuer Plan übernommen.");
      return;
    }
    let comparisons = [];
    if (result.status === "optimal") {
      comparisons = await Promise.all(["utilitarian", "rawls", "leximin", "nash"].map(async objective => {
        const comparisonResponse = await fetch("/api/solve", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ ...payload, objective, explain: false })
        });
        return { ...(await comparisonResponse.json()), objective };
      }));
    }
    if (!stillCurrent()) {
      if (version === state.solveVersion) setPlanNotice("Eingaben während der Berechnung geändert. Bitte erneut berechnen.");
      return;
    }
    state.lastPayload = payload;
    if (result.status === "optimal") recordModelRevision(payload);
    show(result, comparisons, manualMoveExplanation(manualMove, result, selectedObjective));
    setPlanNotice("", false);
    if (!scrollToResult) {
      const target = document.querySelector(".manual-move-explanation") || document.querySelector(".timeline-section");
      target?.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  } catch (error) {
    if (stillCurrent()) { show({ error: error.message }); setPlanNotice(error.message, false); }
  } finally {
    if (version !== state.solveVersion) return;
    button.disabled = false;
    button.querySelector("span").textContent = "Allokation berechnen";
  }
}

$("#solve").onclick = () => solveScenario(true);

function editorSnapshot() {
  return structuredClone({ participants: state.participants, resources: state.resources, projectGroups: state.projectGroups,
    planningStart: state.planningStart, planningWeeks: state.planningWeeks, planningMode: state.planningMode, dailyLocks: state.dailyLocks,
    locks: state.locks, customConstraints: state.customConstraints,
    constraintDescriptions: state.constraintDescriptions,
    objective: document.querySelector("[name=objective]:checked").value,
    minimum: +$("#minimum").value, envyFree: $("#envyFree").checked });
}

function recordModelRevision(payload) {
  const previous = state.revisions.at(-1);
  if (previous && JSON.stringify(previous.payload) === JSON.stringify(payload)) return;
  state.revisions.push({ id: ++state.revisionSequence, payload: structuredClone(payload), editor: editorSnapshot() });
  if (state.revisions.length > 20) state.revisions.shift();
  renderModelRevisions();
}

function renderModelRevisions() {
  const select = $("#modelRevision");
  if (!select) return;
  select.innerHTML = state.revisions.map(item => `<option value="${item.id}">Stand ${item.id} · ${esc(objectiveName(item.payload.objective))} · ${item.payload.custom_constraints.length} Zusatzregeln</option>`).join("");
  select.value = String(state.revisions.at(-1)?.id || "");
  $("#restoreRevision").disabled = !state.revisions.length;
  $("#revisionStatus").textContent = state.revisions.length ? `Letzter erfolgreicher Modellstand: ${state.revisions.at(-1).id}. ${state.revisions.length}/20 Stände in dieser Sitzung gespeichert. Neuladen beendet die Sitzung; das CPMpy-Modell lässt sich im Ergebnis herunterladen.` : "Bitte zuerst einen zulässigen Plan berechnen.";
}

async function restoreModelRevision() {
  const revision = state.revisions.find(item => item.id === +$("#modelRevision").value);
  if (!revision) return;
  const snapshot = structuredClone(revision.editor);
  const { objective, minimum, envyFree, ...fields } = snapshot;
  Object.assign(state, fields);
  document.querySelectorAll("[name=objective]").forEach(input => input.checked = input.value === objective);
  $("#minimum").value = minimum;
  $("#minimumValue").value = minimum;
  $("#envyFree").checked = envyFree;
  $("#constraintAnswer").classList.add("hidden");
  $("#adaptationAnswer").classList.add("hidden");
  setRuleStage("draft");
  render();
  renderCustomRules();
  await solveScenario(false);
}

async function previewModelAdaptation() {
  const answer = $("#adaptationAnswer");
  const button = $("#previewAdaptation");
  answer.classList.remove("hidden");
  const revision = state.revisions.at(-1);
  if (!revision) { answer.textContent = "Bitte zuerst einen zulässigen Ausgangsplan berechnen."; return; }
  const currentPayload = () => buildPayload(document.querySelector("[name=objective]:checked").value, true);
  const candidate = currentPayload();
  const current = () => state.revisions.at(-1) === revision && JSON.stringify(candidate) === JSON.stringify(currentPayload());
  button.disabled = true;
  answer.textContent = "CPMpy prüft Ausgangsmodell und Entwurf ...";
  try {
    const response = await fetch("/api/model/preview", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ baseline: revision.payload, candidate }) });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Vorschau fehlgeschlagen.");
    if (!current()) { answer.textContent = "Der Entwurf wurde geändert. Bitte erneut prüfen."; return; }
    if (result.after?.status === "needs_clarification") {
      renderIntentReview(answer, result.after, current);
      return;
    }
    if (!result.changes.length) { answer.textContent = "Keine Änderungen gegenüber dem letzten erfolgreichen Modellstand."; return; }
    const labels = { utilitarian: "Gesamteignung", rawls: "Mindesteignung", envy_pairs: "Neidpaare", gini: "Gini" };
    answer.innerHTML = `<h3>${result.can_apply ? "Entwurf ist zulässig · noch nicht übernommen" : "Entwurf ist widersprüchlich"}</h3>
      <p>Geändert: ${result.changes.map(change => esc(change.label)).join(", ")}.</p>
      <ul>${result.changes.filter(change => ["objective", "minimum_utility", "envy_free"].includes(change.field)).map(change => {
        const value = raw => change.field === "objective" ? objectiveName(raw) : typeof raw === "boolean" ? (raw ? "aktiv" : "inaktiv") : raw;
        return `<li>${esc(change.label)}: ${esc(value(change.before))} → ${esc(value(change.after))}</li>`;
      }).join("")}</ul>
      ${!result.same_population ? "<p>Projekte oder Bewertungen wurden geändert. Kennzahlen beruhen deshalb auf unterschiedlichen Bewertungsgrundlagen.</p>" : ""}
      ${Object.keys(result.metric_deltas).length ? `<table class="adaptation-metrics"><thead><tr><th>Kennzahl</th><th>Vorher</th><th>Entwurf</th><th>Differenz</th></tr></thead><tbody>${Object.entries(result.metric_deltas).map(([key, delta]) => `<tr><th>${labels[key]}</th><td>${esc(result.before.metrics[key])}</td><td>${esc(result.after.metrics[key])}</td><td>${delta > 0 ? "+" : ""}${Number(delta.toFixed(4))}</td></tr>`).join("")}</tbody></table>` : ""}
      ${result.reassignments.length ? `<h4>Veränderte Zuweisungen</h4><ul>${result.reassignments.map(change => `<li>${esc(change.participant)}: ${esc(change.from || "neu")} → ${esc(change.to || "entfällt")}</li>`).join("")}</ul>` : ""}
      ${result.can_apply ? "<p>Die Vorschau ändert den bisherigen Modellstand nicht. Bei mehreren optimalen Lösungen kann die neue Berechnung eine gleich gute Verteilung wählen.</p>" : evidenceView({ evidence: result.after, answer: "Der bisherige erfolgreiche Modellstand bleibt in der Historie erhalten. Passe den Entwurf an oder stelle einen gespeicherten Stand wieder her." })}`;
    if (result.intent_effects?.length) {
      const effects = document.createElement("div");
      result.intent_effects.forEach(effect => {
        const row = document.createElement("p");
        row.textContent = `${effect.description} Neu einbezogen: ${effect.added.join(", ") || "keine"}. Nicht mehr einbezogen: ${effect.removed.join(", ") || "keine"}.`;
        effects.append(row);
      });
      answer.append(effects);
    }
    if (result.can_apply) {
      const apply = document.createElement("button");
      apply.className = "secondary";
      apply.textContent = "Entwurf übernehmen und Plan berechnen";
      apply.onclick = async () => {
        if (!current()) { answer.textContent = "Eingaben geändert. Bitte erneut prüfen."; return; }
        apply.disabled = true;
        await solveScenario(false);
        answer.textContent = state.lastResult?.status === "optimal" && JSON.stringify(state.lastPayload) === JSON.stringify(candidate) ? "Anpassung berechnet. Der neue Modellstand ist gespeichert." : "Anpassung nicht abgeschlossen. Bitte den Berechnungsstatus prüfen.";
      };
      answer.append(apply);
    }
  } catch (error) { answer.textContent = error.message; }
  finally { button.disabled = false; }
}

function projectColor(name) {
  const colors = ["#167563", "#3971ad", "#995a9c", "#b87525", "#5867aa", "#ab5268"];
  return colors[Math.max(0, state.participants.findIndex(item => item.name === name)) % colors.length];
}

function setRuleStage(stage) {
  const labels = { draft: "Entwurf", checking: "Wird geprüft", clarify: "Rückfrage offen", proposal: "Geprüft · noch nicht aktiv", active: "Regel aktiv", error: "Prüfung nicht erfolgreich" };
  const label = $("#ruleStageLabel");
  if (label) label.textContent = labels[stage] || labels.draft;
  const step = stage === "clarify" || stage === "error" ? "checking" : stage;
  document.querySelectorAll("[data-rule-step]").forEach(item => item.classList.toggle("current", item.dataset.ruleStep === step));
}

function renderRuleExamples() {
  const container = $("#constraintExamples");
  if (!container) return;
  const names = state.participants.map(item => item.name);
  const examples = names.length ? [`${names[0]} muss eine Mindestbewertung von 6 erhalten.`] : [];
  if (names.length > 1) examples.unshift(`${names[0]} muss vor ${names[1]} stattfinden.`);
  const platform = state.resources.find((resource, index) =>
    resource.name && resource.capacity > 0 &&
    resource.availableFrom < Math.min(resource.availableTo, state.planningWeeks - 1) &&
    state.participants.filter(project => project.preferences[index] > 0).length > 1);
  if (state.planningMode !== "daily" && platform) {
    examples.unshift(`Höchstens 1 Projekt auf ${platform.name}`);
  }
  container.innerHTML = examples.map((text, index) => `<button type="button" class="ghost" data-rule-example="${index}">${esc(text)}</button>`).join("");
  container.querySelectorAll("[data-rule-example]").forEach(button => button.onclick = () => {
    $("#constraintQuestion").value = examples[+button.dataset.ruleExample];
    $("#constraintAnswer").classList.add("hidden");
    setRuleStage("draft");
    $("#constraintQuestion").focus();
  });
}

function setPlanNotice(message, busy = false) {
  const notice = $("#planNotice");
  if (!notice) return;
  notice.textContent = message;
  notice.classList.toggle("hidden", !message);
  notice.classList.toggle("busy", busy);
}

async function refreshConnection() {
  const status = $("#connectionStatus");
  const button = $("#refreshConnection");
  button.disabled = true;
  status.textContent = "Lokales Modell wird geprüft ...";
  status.classList.remove("ready");
  try {
    const response = await fetch("/api/llm/status");
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Status nicht verfügbar");
    status.textContent = `${result.model} · ${result.ready ? "verfügbar" : "nicht verfügbar"}`;
    status.title = result.message;
    status.classList.toggle("ready", result.ready);
  } catch (error) {
    status.textContent = "Modellstatus nicht verfügbar";
    status.title = error.message;
  } finally { button.disabled = false; }
}

let graphRequest = 0;
let graphOverviewObserver;

function graphConnectionPoints(start, end, lane, gap = 32) {
  const direction = Math.sign(end.left - start.left);
  const middle = box => box.top + box.height / 2;
  const from = [direction < 0 ? start.left : start.right, middle(start)];
  const to = [direction > 0 ? end.left : end.right, middle(end)];
  if (!direction) {
    const side = Math.max(start.right, end.right) + Math.min(10, gap / 2);
    return [from, [side, from[1]], [side, to[1]], to];
  }
  if (lane !== null && Math.abs(end.left - start.left) > Math.max(start.width, end.width) + gap + 4) {
    const offset = Math.min(12, gap / 2);
    const sourceGutter = from[0] + direction * offset;
    const targetGutter = to[0] - direction * offset;
    return [from, [sourceGutter, from[1]], [sourceGutter, lane],
      [targetGutter, lane], [targetGutter, to[1]], to];
  }
  return [from, to];
}

async function loadKnowledgeGraph() {
  const request = ++graphRequest;
  const status = $("#graphStatus");
  const picker = $("#graphNode");
  const graph = $("#knowledgeGraph");
  const pendingRule = state.graphRuleToReveal;
  const ruleIndex = state.customConstraints.lastIndexOf(pendingRule);
  const revealKey = ruleIndex >= 0 ? ["rule", `custom:${ruleIndex}`] : null;
  const previous = revealKey ? JSON.stringify(revealKey) : picker.selectedOptions[0]?.dataset.key;
  status.textContent = "Knowledge Graph wird geladen …";
  picker.disabled = true;
  graph.replaceChildren();
  graphOverviewObserver?.disconnect();
  $("#graphOverview").replaceChildren();
  try {
    const scenario = buildPayload($("[name=objective]:checked").value, false);
    const response = await fetch("/api/brain/graph", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(scenario)
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Knowledge Graph konnte nicht geladen werden.");
    if (request !== graphRequest || $("#brainPage").classList.contains("hidden")) return;
    renderKnowledgeGraph(data, previous);
    if (revealKey && data.nodes[Number(picker.value)]?.key
      && JSON.stringify(data.nodes[Number(picker.value)].key) === previous) {
      $("#graphOverview").querySelector('[aria-pressed="true"]')?.scrollIntoView({ block: "nearest", inline: "nearest" });
      if (state.graphRuleToReveal === pendingRule) state.graphRuleToReveal = null;
    }
    status.textContent = data.constraint_error || (data.nodes.length ? "" : "Dieses Szenario enthält noch keine Knoten.");
  } catch (error) {
    if (request === graphRequest) status.textContent = error.message;
  }
}

function renderKnowledgeGraph(data, previous) {
  const picker = $("#graphNode");
  const graph = $("#knowledgeGraph");
  const overview = $("#graphOverview");
  const labels = { group: "Projektgruppe", project: "Projekt", platform: "Plattform",
    slot: "Zeitfenster", week: "Kalenderwoche", day: "Tag", rule: "Regel",
    fair: "Fairnessregel", hard: "Feste Bedingung", lock: "Manuelle Fixierung",
    guidance: "Planungsvorgabe", activity: "Aktivität", source: "Quelle", document: "Dokument" };
  const indices = new Map(data.nodes.map((node, index) => [JSON.stringify(node.key), index]));
  const indexFor = key => indices.get(JSON.stringify(key));
  const edges = data.edges.map(([from, to, relation]) => [indexFor(from), indexFor(to), relation]);
  const label = node => node.key[0] === "rule" ? node.label : `${labels[node.key[0]]} · ${node.label}`;
  picker.innerHTML = data.nodes.map((node, index) =>
    `<option value="${index}" data-key="${esc(JSON.stringify(node.key))}">${esc(label(node))}</option>`).join("");
  picker.disabled = !data.nodes.length;
  if (!data.nodes.length) return;
  const preferred = data.nodes.find(node => node.key[0] === "guidance")
    || data.nodes.find(node => node.key[0] === "rule")
    || data.nodes.find(node => node.key[0] === "platform") || data.nodes[0];
  picker.value = String(indices.get(previous) ?? indices.get(JSON.stringify(preferred.key)));

  const columns = [["Fairnessregeln", "fair"], ["Präferenzen", "rule", "lock"], ["Feste Bedingungen", "hard"],
    ["Planungswissen", "guidance", "source"], ["Dokumentation", "document"], ["Aktivitäten", "activity"],
    ["Projekte und Gruppen", "project", "group"],
    ["Plattformen", "platform"], ["Zeitfenster", "slot"], ["Zeiträume", "week", "day"]];
  const cards = data.nodes.map((node, index) =>
    `<button type="button" class="graph-overview-node" data-overview-node="${index}" aria-pressed="false" title="${esc(node.description || label(node))}">${esc(node.label)}${["rule", "lock"].includes(node.key[0]) && node.description
      ? `<small class="graph-preference-description">${esc(node.description)}</small>` : ""}</button>`);
  const visibleColumns = columns.flatMap(([title, ...kinds]) => {
    const members = cards.filter((_, index) => kinds.includes(data.nodes[index].key[0]));
    if (!members.length && (!kinds.includes("fair") || !data.constraints)) return [];
    return [`<section class="graph-overview-column"><h3>${title}</h3>${members.length
      ? members.join("") : '<p class="graph-empty">Keine Fairnessregeln aktiv</p>'}</section>`];
  });
  overview.innerHTML = `<div class="graph-overview" style="--graph-columns:${visibleColumns.length}">
    <div class="graph-overview-edges" aria-hidden="true"></div>${visibleColumns.join("")}</div>`;
  const diagram = overview.querySelector(".graph-overview");
  const edgeLayer = overview.querySelector(".graph-overview-edges");
  const buttons = Array.from(overview.querySelectorAll("[data-overview-node]"));
  const redrawEdges = () => {
    if (!diagram || !edgeLayer || !buttons.length) return;
    const frame = diagram.getBoundingClientRect();
    const gap = parseFloat(getComputedStyle(diagram).columnGap);
    const boxes = new Map(buttons.map(button => [
      Number(button.dataset.overviewNode), button.getBoundingClientRect()
    ]));
    const selected = Number(picker.value);
    const quiet = [], highlighted = [];
    for (const [from, to] of edges) {
      const start = boxes.get(from), end = boxes.get(to);
      if (!start || !end) continue;
      const active = from === selected || to === selected;
      const lane = active ? frame.top + 10 + (highlighted.length % 6) * 6 : null;
      const points = graphConnectionPoints(start, end, lane, gap);
      const segments = points.slice(1).map(([endX, endY], index) => {
        const [startX, startY] = points[index];
        const dx = endX - startX, dy = endY - startY;
        const arrow = index === points.length - 2 ? " arrowhead" : "";
        return `<span class="graph-overview-edge${active ? " active" : ""}${arrow}" style="left:${startX - frame.left}px;top:${startY - frame.top}px;width:${Math.hypot(dx, dy)}px;transform:translateY(-50%) rotate(${Math.atan2(dy, dx)}rad)"></span>`;
      }).join("");
      (active ? highlighted : quiet).push(segments);
    }
    edgeLayer.innerHTML = quiet.join("") + highlighted.join("");
  };
  if (diagram && typeof ResizeObserver !== "undefined") {
    graphOverviewObserver = new ResizeObserver(redrawEdges);
    graphOverviewObserver.observe(diagram);
  }

  const draw = () => {
    const selected = Number(picker.value);
    const node = data.nodes[selected];
    const [kind, identifier] = node.key;
    const rules = (data.constraints?.[kind] || []).filter(rule => rule.id.split(":")[0] === identifier);
    const neighbors = new Set(edges.flatMap(([from, to]) => from === selected ? [to] : to === selected ? [from] : []));
    buttons.forEach(button => {
      const index = Number(button.dataset.overviewNode);
      button.setAttribute("aria-pressed", String(index === selected));
      button.classList.toggle("connected", neighbors.has(index));
    });
    redrawEdges();
    const column = (direction, heading, neighbors) => `<div class="graph-neighbors ${direction}">
      <h3>${heading}</h3>
      ${neighbors.length ? `<div class="graph-links">${neighbors.map(([index, relation]) =>
        `<button type="button" class="graph-node" data-graph-node="${index}">${relation ? `<small>${esc(relation)}</small>` : ""}${esc(label(data.nodes[index]))}</button>`).join("")}</div>`
        : "<p>Keine Verbindungen</p>"}
    </div>`;
    graph.innerHTML = `
      ${column("incoming", "Eingehende Verbindungen", edges.filter(([, to]) => to === selected).map(([from, , relation]) => [from, relation]))}
      <div class="graph-focus"><span>${esc(labels[node.key[0]])}</span><strong>${esc(node.label)}</strong>
        ${node.key[0] === "document"
          ? `<p><a href="#brain-doc-${esc(node.key[1])}" data-open-document="${esc(node.key[1])}">Dokument öffnen</a></p>`
          : node.description ? `<p>${esc(node.description)}</p>` : ""}
        ${rules.length === 1 ? `<p>${esc(rules[0].description)}</p>` : ""}
        ${rules.length > 1 ? `<details><summary>${rules.length} Bedingungen</summary>
          <ul>${rules.map(rule => `<li>${esc(rule.description)}</li>`).join("")}</ul></details>` : ""}
      </div>
      ${column("outgoing", "Ausgehende Verbindungen", edges.filter(([from]) => from === selected).map(([, to, relation]) => [to, relation]))}
    `;
    bindBrainDocumentLinks(graph);
    graph.querySelectorAll("[data-graph-node]").forEach(button => button.onclick = () => {
      picker.value = button.dataset.graphNode;
      draw();
      picker.focus();
    });
  };
  buttons.forEach(button => button.onclick = () => {
    picker.value = button.dataset.overviewNode;
    draw();
  });
  picker.onchange = draw;
  draw();
}

function showWorkspacePage() {
  const brainPage = window.location.pathname === "/second-brain";
  $("#planningPage").classList.toggle("hidden", brainPage);
  $("#brainPage").classList.toggle("hidden", !brainPage);
  document.querySelectorAll('.workspace-nav a[href^="#"]').forEach(link => link.classList.toggle("hidden", brainPage));
  if (brainPage) {
    $("#openBrain").setAttribute("aria-current", "page");
    loadBrain();
    loadKnowledgeGraph();
  } else {
    $("#openBrain").removeAttribute("aria-current");
  }
}

async function loadBrain() {
  try {
    const response = await fetch('/api/brain');
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'Wiki konnte nicht geladen werden.');
    $('#brainStatus').textContent = `${data.sources.length} Quellen, ${data.pages.length} Wiki-Seiten, ${data.pending.length} unbearbeitet.`;
    const documents = new Map((data.documents || []).map(doc => [doc.id, doc]));
    const documentHost = $('#brainDocuments');
    documentHost.innerHTML = Array.from(documents.values(), doc => `<details class="evidence-card" id="brain-doc-${esc(doc.id)}">
      <summary>${esc(doc.title)} <small>· ${esc(doc.filename)}${doc.example ? ' · Beispiel' : ''}</small></summary>
      <pre class="brain-document-text">${esc(doc.text)}</pre>
      ${data.document_links?.[doc.id]?.length ? `<ul>${data.document_links[doc.id].map(id =>
        `<li><a href="#brain-doc-${esc(id)}" data-open-document="${esc(id)}">${esc(documents.get(id).title)}</a></li>`).join("")}</ul>` : ""}
    </details>`).join('');
    bindBrainDocumentLinks(documentHost);
    $('#brainPages').innerHTML = data.pages.filter(page => !documents.has(page.id)).map(page => `<details><summary>${esc(page.content.split('\n')[0].replace(/^# /, ''))}</summary><pre style="white-space:pre-wrap">${esc(page.content)}</pre></details>`).join('');
    for (const selector of ['#revisionOldSource', '#revisionNewSource']) {
      const select = $(selector), previous = select.value;
      select.innerHTML = data.sources.map(source => `<option value="${esc(source.id)}">${esc(source.title)} (${esc(source.id)})</option>`).join('');
      if (data.sources.some(source => source.id === previous)) select.value = previous;
    }
  } catch (error) { $('#brainStatus').textContent = error.message; }
}

function bindBrainDocumentLinks(host) {
  host.querySelectorAll("[data-open-document]").forEach(link => link.onclick = event => {
    const details = document.getElementById(`brain-doc-${link.dataset.openDocument}`);
    if (!details) return;
    event.preventDefault();
    details.open = true;
    details.scrollIntoView({ behavior: "smooth", block: "start" });
    details.querySelector("summary").focus({ preventScroll: true });
  });
}

async function importBrainMarkdown() {
  const input = $("#brainMarkdownFiles");
  const button = $("#brainImportMarkdown");
  const status = $("#brainImportStatus");
  const files = Array.from(input.files);
  if (!files.length) {
    status.textContent = "Wähle mindestens eine Markdown-Datei aus.";
    return;
  }
  button.disabled = true;
  input.disabled = true;
  status.textContent = "Dokumentation wird importiert …";
  const imported = [], errors = [];
  try {
    for (const file of files) {
      try {
        if (file.size > 200000) throw new Error("Die Datei ist zu groß.");
        const response = await fetch("/api/brain/import-markdown", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ filename: file.name, text: await file.text() })
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || "Import fehlgeschlagen.");
        imported.push(data.title);
      } catch (error) {
        errors.push(`${file.name}: ${error.message}`);
      }
    }
    if (imported.length) await Promise.all([loadBrain(), loadKnowledgeGraph()]);
    status.textContent = [imported.length ? `Im Wiki und Graphen verfügbar: ${imported.join(", ")}.` : "", ...errors].filter(Boolean).join(" ");
    if (!errors.length) input.value = "";
  } finally {
    button.disabled = false;
    input.disabled = false;
  }
}
async function revisionAction(action) {
  try {
    const scenario = buildPayload(document.querySelector('[name=objective]:checked').value, true);
    const payload = action === 'create' ? {scenario, rule_index: Number($('#revisionRule').value) - 1,
      proposed_expression: JSON.parse($('#revisionCandidate').value),
      old_source: {source: $('#revisionOldSource').value, excerpt: $('#revisionOldExcerpt').value},
      new_source: {source: $('#revisionNewSource').value, excerpt: $('#revisionNewExcerpt').value}} :
      {id: $('#revisionId').value.trim(), scenario};
    const response = await fetch(`/api/brain/reviews/${action}`, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'Prüfung fehlgeschlagen.');
    $('#revisionId').value = data.id;
    $('#revisionOutput').textContent = JSON.stringify(data, null, 2);
  } catch (error) { $('#revisionOutput').textContent = error.message; }
}

async function brainAction(action, payload = {}) {
  try {
    $('#brainStatus').textContent = 'Verarbeitung läuft ...';
    const response = await fetch(`/api/brain/${action}`, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'Aktion fehlgeschlagen.');
    $('#brainOutput').textContent = data.text || (data.issues ? [data.note, ...data.issues].join('\n') : JSON.stringify(data, null, 2));
    await loadBrain();
  } catch (error) { $('#brainStatus').textContent = error.message; }
}

document.addEventListener?.("DOMContentLoaded", () => {
  renderCustomRules();
  $('#brainCapture').onclick = () => brainAction('capture', {title: $('#brainTitle').value, text: $('#brainText').value});
  $("#brainImportMarkdown").onclick = importBrainMarkdown;
  $('#brainSync').onclick = () => brainAction('sync');
  $('#brainLint').onclick = () => brainAction('lint');
  $('#brainDigest').onclick = () => brainAction('digest');
  $('#revisionCreate').onclick = () => revisionAction('create');
  $('#revisionCheck').onclick = () => revisionAction('check');
  for (const selector of ["#openBrain", "#openKnowledgeGraph", "#backToPlanning"]) {
    $(selector).onclick = event => {
      if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      if (window.location.pathname !== event.currentTarget.pathname) {
        window.history.pushState(null, "", event.currentTarget.pathname);
        showWorkspacePage();
        window.scrollTo(0, 0);
        $(event.currentTarget.pathname === "/second-brain" ? "#graphTitle" : "#openBrain").focus();
      }
    };
  }
  window.addEventListener("popstate", showWorkspacePage);
  showWorkspacePage();
  $("#previewAdaptation").onclick = previewModelAdaptation;
  $("#restoreRevision").onclick = restoreModelRevision;
  renderModelRevisions();
  $("#refreshConnection").onclick = refreshConnection;
  $("#navRules").onclick = () => {
    $("#constraintEditor").classList.remove("hidden");
    $("#addConstraint").setAttribute("aria-expanded", "true");
    $("#constraintQuestion").focus();
  };
  document.addEventListener("input", event => {
    if (event.target.id === "constraintQuestion") { setRuleStage("draft"); return; }
    if (event.target.closest("#setup, #planning, .fairness-panel") && !event.target.closest("#constraintEditor")) {
      if (state.lastPayload) setPlanNotice("Eingaben geändert. Bitte den Plan neu berechnen.");
    }
  });
  refreshConnection();
});

render();
