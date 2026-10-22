const state = {
  projectGroups: [],
  participants: [
    { name: "DigitalCar", preferences: [10, 6, 0], deadline: 1 },
    { name: "Battery Validation", preferences: [4, 10, 7], deadline: 3 },
    { name: "ADAS Integration", preferences: [9, 3, 10], deadline: 2 },
    { name: "Thermal Testing", preferences: [2, 9, 6], deadline: 3 }
  ],
  resources: [
    { name: "Versuchsträger A", capacity: 1, availableFrom: 0, availableTo: 3 },
    { name: "E-Antriebsprüfstand", capacity: 1, availableFrom: 1, availableTo: 3 },
    { name: "SIL-Testumgebung", capacity: 1, availableFrom: 0, availableTo: 2 }
  ],
  planningStart: "2027-03-01",
  planningWeeks: 4,
  locks: {},
  customConstraints: [],
  constraintDescriptions: {},
  solveVersion: 0,
  lastPayload: null,
  lastResult: null,
  fairnessZoom: 1,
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
      <input class="capacity" data-cap="${index}" type="number" min="0" max="1" value="${resource.capacity}" aria-label="Kapazität von ${esc(resource.name)}">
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
  updateWorkspaceSummary();
  renderRuleExamples();
  if (state.lastPayload) setPlanNotice("Szenario geändert. Bitte den Plan neu berechnen.");
}

function weekSlots() {
  const start = new Date(`${state.planningStart}T12:00:00`);
  return Array.from({ length: state.planningWeeks }, (_, index) => {
    const date = new Date(start);
    date.setDate(start.getDate() + index * 7);
    const firstThursday = new Date(date.getFullYear(), 0, 4);
    const week = 1 + Math.round(((date - firstThursday) / 86400000 - 3 + ((firstThursday.getDay() + 6) % 7)) / 7);
    return { index, date: date.toLocaleDateString("de-DE", { day: "2-digit", month: "2-digit", year: "numeric" }), label: `KW ${String(week).padStart(2, "0")}` };
  });
}

function slotOptions(selected) {
  return weekSlots().map(slot => `<option value="${slot.index}" ${slot.index === selected ? "selected" : ""}>${slot.label} · ${slot.date}</option>`).join("");
}

function renderTemporalEditors() {
  $("#planningStart").value = state.planningStart;
  $("#planningWeeks").value = state.planningWeeks;
  $("#deadlineEditor").innerHTML = state.participants.map((participant, index) => `<label class="temporal-row"><span>${esc(participant.name)}</span><select data-deadline="${index}">${slotOptions(Math.min(participant.deadline, state.planningWeeks - 1))}</select></label>`).join("");
  $("#availabilityEditor").innerHTML = state.resources.map((resource, index) => `<div class="temporal-row availability"><span>${esc(resource.name)}</span><label>von<select data-from="${index}">${slotOptions(Math.min(resource.availableFrom, state.planningWeeks - 1))}</select></label><label>bis<select data-to="${index}">${slotOptions(Math.min(resource.availableTo, state.planningWeeks - 1))}</select></label></div>`).join("");
  document.querySelectorAll("[data-deadline]").forEach(element => element.onchange = () => state.participants[+element.dataset.deadline].deadline = +element.value);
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
  state.constraintDescriptions = {};
  if (kind === "project") {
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
  if (state.customConstraints.some(rule => JSON.stringify(mapRuleNames(rule, projects, slots)) !== JSON.stringify(rule))) {
    setPlanNotice("Diese Auswahl wird von aktiven Regeln verwendet. Bitte die betroffenen Regeln zuerst anpassen oder entfernen.");
    return false;
  }
  items.splice(index, 1);
  if (kind === "project") {
    delete state.locks[name];
    state.projectGroups.forEach(group => group.projects = group.projects.filter(member => member !== name));
  } else {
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
    } else state.projectGroups[index].name = name;
    renderProjectGroups();
  });
  host.querySelectorAll("[data-group-member]").forEach(input => input.onchange = () => {
    const group = state.projectGroups[+input.dataset.groupMember];
    group.projects = group.projects.filter(name => name !== input.dataset.project);
    if (input.checked) group.projects.push(input.dataset.project);
  });
  host.querySelectorAll("[data-group-remove]").forEach(button => button.onclick = () => {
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
    element.value = Math.max(0, Math.min(1, Math.trunc(+element.value)));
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
  state.participants.push({ name: uniqueEntityName("Projekt", state.participants), preferences: state.resources.map(() => 5), deadline: state.planningWeeks - 1 });
  render();
};
$("#addResource").onclick = () => {
  state.resources.push({ name: uniqueEntityName("Plattform", state.resources), capacity: 1, availableFrom: 0, availableTo: state.planningWeeks - 1 });
  state.participants.forEach(person => person.preferences.push(5));
  render();
};
$("#minimum").oninput = event => $("#minimumValue").value = event.target.value;
if ($("#addGroup")) $("#addGroup").onclick = () => {
  state.projectGroups.push({name: uniqueEntityName("Gruppe", state.projectGroups), projects: []});
  renderProjectGroups();
};
$("#planningStart").onchange = event => { state.planningStart = event.target.value; renderTemporalEditors(); };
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
    platform: resource.name, week_index: slot.index, week_label: slot.label, date: slot.date,
    capacity: slot.index >= resource.availableFrom && slot.index <= resource.availableTo ? Math.min(resource.capacity, 1) : 0
  })));
  const participants = state.participants.map(project => ({
    name: project.name,
    preferences: state.resources.flatMap((resource, resourceIndex) => slots.map(slot =>
      slot.index <= project.deadline ? project.preferences[resourceIndex] : 0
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
    locks, explain, custom_constraints: structuredClone(state.customConstraints),
    planning: { start: state.planningStart, weeks: state.planningWeeks }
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

function clampFairnessZoom(value) {
  return Math.min(1.8, Math.max(0.8, Number(value.toFixed(2))));
}

function applyFairnessZoom(nextZoom) {
  state.fairnessZoom = clampFairnessZoom(nextZoom);
  const viewports = document.querySelectorAll(".tradeoff-chart-viewport");
  viewports.forEach(viewport => {
    viewport.style.setProperty("--fairness-zoom", state.fairnessZoom.toFixed(2));
    const stage = viewport.querySelector(".tradeoff-chart-stage");
    const chart = viewport.querySelector(".tradeoff-chart");
    if (stage) {
      stage.style.width = `${520 * state.fairnessZoom}px`;
      stage.style.height = `${210 * state.fairnessZoom}px`;
    }
    if (chart) {
      chart.style.setProperty("--fairness-zoom", state.fairnessZoom.toFixed(2));
    }
  });
  document.querySelectorAll(".zoom-button[data-zoom='reset']").forEach(button => {
    button.textContent = `${Math.round(state.fairnessZoom * 100)}%`;
  });
}

function bindFairnessZoomControls() {
  document.querySelectorAll(".zoom-button").forEach(button => {
    button.addEventListener("click", () => {
      if (button.dataset.zoom === "in") {
        applyFairnessZoom(state.fairnessZoom + 0.25);
      } else if (button.dataset.zoom === "out") {
        applyFairnessZoom(state.fairnessZoom - 0.25);
      } else {
        applyFairnessZoom(1);
      }
    });
  });
}

function bindFairnessChartPan() {
  const viewport = document.querySelector(".tradeoff-chart-viewport");
  if (!viewport) return;

  let dragging = false;
  let startX = 0;
  let startY = 0;
  let startScrollLeft = 0;
  let startScrollTop = 0;

  const beginDrag = event => {
    if (event.button !== undefined && event.button !== 0) return;
    dragging = true;
    viewport.classList.add("dragging");
    if (typeof viewport.setPointerCapture === "function" && event.pointerId !== undefined) {
      viewport.setPointerCapture(event.pointerId);
    }
    startX = event.clientX;
    startY = event.clientY;
    startScrollLeft = viewport.scrollLeft;
    startScrollTop = viewport.scrollTop;
    viewport.style.cursor = "grabbing";
  };

  const moveDrag = event => {
    if (!dragging) return;
    event.preventDefault();
    const deltaX = event.clientX - startX;
    const deltaY = event.clientY - startY;
    viewport.scrollLeft = startScrollLeft - deltaX;
    viewport.scrollTop = startScrollTop - deltaY;
  };

  const stopDragging = () => {
    if (!dragging) return;
    dragging = false;
    viewport.classList.remove("dragging");
    viewport.style.cursor = "";
  };

  viewport.addEventListener("pointerdown", beginDrag);
  viewport.addEventListener("mousedown", beginDrag);
  viewport.addEventListener("pointermove", moveDrag);
  viewport.addEventListener("mousemove", moveDrag);
  viewport.addEventListener("pointerup", stopDragging);
  viewport.addEventListener("mouseup", stopDragging);
  viewport.addEventListener("pointerleave", stopDragging);
  viewport.addEventListener("pointercancel", stopDragging);
}

function comparison(results, selected) {
  const labels = { utilitarian: "Utilitaristisch", rawls: "Rawls", leximin: "Leximin", nash: "Nash" };
  const labelOffsets = {
    utilitarian: { x: 18, y: -12 },
    rawls: { x: 12, y: 18 },
    leximin: { x: -18, y: -10 },
    nash: { x: -8, y: 18 }
  };
  return `
    <section class="comparison">
      <div class="comparison-head">
        <div><span class="result-step">FAIRNESS-VERGLEICH</span><h3>Vier Strategien für dasselbe Szenario</h3></div>
        <p>Die Position eines Punktes zeigt den Trade-off zwischen Gesamteignung und Schutz des schwächsten Projekts.</p>
      </div>
      <div class="comparison-controls">
        <div class="zoom-controls" aria-label="Zoom-Steuerung für Fairnessvergleich">
          <button type="button" class="zoom-button" data-zoom="out" aria-label="Fairness-Chart verkleinern">−</button>
          <button type="button" class="zoom-button" data-zoom="reset" aria-label="Fairness-Chart zurücksetzen">${Math.round(state.fairnessZoom * 100)}%</button>
          <button type="button" class="zoom-button" data-zoom="in" aria-label="Fairness-Chart vergrößern">+</button>
        </div>
      </div>
      <div class="tradeoff-chart-viewport" style="--fairness-zoom:${state.fairnessZoom.toFixed(2)};">
        <div class="tradeoff-chart-stage" style="width:${520 * state.fairnessZoom}px;height:${210 * state.fairnessZoom}px;">
          <div class="tradeoff-chart">${results.map(result => {
            if (result.status !== "optimal") return "";
            const left = Math.max(4, Math.min(94, result.metrics.utilitarian / (state.participants.length * 10) * 100));
            const bottom = Math.max(4, Math.min(90, result.metrics.rawls * 9));
            const offset = labelOffsets[result.objective] || { x: 0, y: 0 };
            return `<div class="pareto-point ${result.objective === selected ? "selected" : ""}" style="left:${left}%;bottom:${bottom}%;--label-offset-x:${offset.x}px;--label-offset-y:${offset.y}px;" title="${labels[result.objective]}"><i></i><span>${labels[result.objective]}</span></div>`;
          }).join("")}<span class="axis x">Gesamteignung →</span><span class="axis y">Schwächstes Projekt →</span></div>
        </div>
      </div>
      <div class="comparison-table"><div class="comparison-row head"><b>Strategie</b><b>Gesamt</b><b>Minimum</b><b>Neid</b><b>Gini</b></div>${results.map(result => result.status === "optimal" ? `<div class="comparison-row ${result.objective === selected ? "selected" : ""}"><b>${labels[result.objective]}</b><span>${result.metrics.utilitarian}</span><span>${result.metrics.rawls}/10</span><span>${result.metrics.envy_pairs}</span><span>${result.metrics.gini}</span></div>` : "").join("")}</div>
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
        ${items.length ? items.map(item => { const locked = state.locks[item.participant]; return `<div class="calendar-card ${locked ? "locked" : ""}" style="--project-color:${projectColor(item.participant)}" draggable="true" data-project="${esc(item.participant)}"><b>${esc(item.participant)}</b><span>Eignung ${item.utility}/10</span>${locked ? '<small>🔒 manuell fixiert</small>' : '<small>↔ verschieben</small>'}</div>`; }).join("") : `<span class="empty-slot">${available ? "frei" : "nicht verfügbar"}</span>`}
      </div>`;
    }).join("")}
  </div>`).join("");
  return `<section class="timeline-section"><div class="calendar-title"><div><span class="result-step">INTERAKTIVER ALLOKATIONSKALENDER</span><h3>Zuweisungen per Drag-and-drop ändern</h3><p>Ziehe eine Projektkarte auf eine andere Plattform oder Kalenderwoche. CPMpy prüft die Änderung sofort.</p></div>${Object.keys(state.locks).length ? '<button id="clearLocks" class="ghost">Manuelle Änderungen zurücksetzen</button>' : ""}</div><div class="calendar-scroll"><div class="calendar-grid" style="--weeks:${slots.length}"><div class="calendar-corner">Plattform / Zeit</div>${header}${rows}</div></div></section>`;
}

function bindCalendar() {
  document.querySelectorAll(".calendar-card").forEach(card => card.addEventListener("dragstart", event => {
    event.dataTransfer.setData("text/plain", card.dataset.project);
    event.dataTransfer.effectAllowed = "move";
  }));
  document.querySelectorAll(".calendar-cell:not(.unavailable)").forEach(cell => {
    cell.addEventListener("dragover", event => { event.preventDefault(); cell.classList.add("drag-over"); });
    cell.addEventListener("dragleave", () => cell.classList.remove("drag-over"));
    cell.addEventListener("drop", async event => {
      event.preventDefault();
      cell.classList.remove("drag-over");
      const project = event.dataTransfer.getData("text/plain");
      state.locks[project] = { resourceIndex: +cell.dataset.dropResource, slotIndex: +cell.dataset.dropSlot };
      await solveScenario(false);
    });
  });
  const clear = $("#clearLocks");
  if (clear) clear.onclick = async () => { state.locks = {}; await solveScenario(false); };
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

function renderCustomRules() {
  const rules = $("#customRules");
  const labels = { require: "Erlaubte Zeitfenster", forbid: "Verbotene Zeitfenster", minimum_utility: "Mindestbewertung" };
  rules.innerHTML = state.customConstraints.map((rule, index) => `<div class="active-rule"><span class="pill">Aktiv ${index + 1}</span><div class="rule-copy">${esc(rule.type === "expression" ? (state.constraintDescriptions[JSON.stringify(rule)] || JSON.stringify(rule.expression)) : `${rule.participant}: ${labels[rule.type]} ${rule.resources.join("; ")} ${rule.minimum === null ? "" : rule.minimum}`)} </div><button class="ghost" data-remove-rule="${index}">Entfernen</button></div>`).join("");
  updateWorkspaceSummary();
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
  if (open) $("#constraintQuestion").focus();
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
    if (result.status === "needs_clarification") {
      setRuleStage("clarify");
      answer.innerHTML = `<p><b>Rueckfrage:</b> ${esc(result.question)}</p><p>Urspruengliche Regel: ${esc(question)}</p>`;
      if (result.scope_evidence) {
        const evidence = document.createElement("p");
        evidence.textContent = result.scope_evidence.message;
        answer.append(evidence);
        if (result.scope_evidence.status === "distinguishable") {
          const assignments = document.createElement("ul");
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
    answer.innerHTML = `${result.decomposition?.length ? `<p><b>Erkannte Teilbedingungen:</b></p><ol>${result.decomposition.map(part => `<li>${esc(part.text)}</li>`).join("")}</ol>` : ""}<p>${esc(result.answer).replace(/\n/g, "<br>")}</p>`;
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

function evidenceView(result) {
  const evidence = result.evidence || {};
  const intent = result.intent || {};
  const heading = evidence.status === "infeasible" ? "Unter diesen Regeln nicht moeglich" : evidence.status === "optimal" ? "Mit CPMpy geprueft" : "Weitere Angaben erforderlich";
  const rules = (title, items, help) => items?.length ? `<section class="evidence-card conflicting"><h4>${title}</h4><p>${help}</p><ul>${items.map(rule => `<li>${esc(rule.description)}</li>`).join("")}</ul></section>` : "";
  const changes = evidence.reassignments || [];
  return `<div class="answer-meta">${esc(intent.participant || "Aktuelles Szenario")} ${intent.resource ? ` / ${esc(intent.resource)}` : ""} &middot; Quelle: CPMpy</div>
    <h3>${heading}</h3><p>${esc(result.answer || "").replace(/\n/g, "<br>")}</p>
    ${changes.length ? `<section class="evidence-card feasible"><h4>So aendert sich die Verteilung</h4>${changes.map(change => `<div class="reassignment"><b>${esc(change.participant)}</b><span>Von: ${esc(change.from)}</span><span>Nach: ${esc(change.to)}</span></div>`).join("")}</section>` : ""}
    ${rules("Konfliktmenge (MUS)", evidence.conflict, "Diese Bedingungen widersprechen sich gemeinsam. Keine davon kann aus dieser Konfliktmenge entfernt werden, ohne den Widerspruch aufzuheben.")}
    ${rules("M?gliche Korrektur (MCS)", evidence.correction_set, "Das Entfernen dieser Regelmenge macht das Modell loesbar. Es wird hier keine Regel automatisch entfernt.")}`;
}

function llmPanel() {
  const scenario = state.lastPayload;
  return `<section class="llm-panel" id="explanationWorkspace"><span class="result-step">ENTSCHEIDUNGEN NACHVOLLZIEHEN</span><h3>Was waere, wenn ...?</h3>
    <p>Waehle eine konkrete Alternative. CPMpy berechnet sie neu und zeigt Umplanungen oder Konflikte. Diese Auswahl funktioniert auch ohne Sprachmodell.</p>
    <div class="explain-tools"><label>Projekt<select id="explainProject">${(scenario?.participants || []).map(p => `<option value="${esc(p.name)}">${esc(p.name)}</option>`).join("")}</select></label>
    <label>Gewuenschte Plattform / Woche<select id="explainSlot">${(scenario?.resources || []).map(r => `<option value="${esc(r.name)}">${esc(r.name)}</option>`).join("")}</select></label>
    <button id="explainAlternative" class="secondary">Alternative pruefen</button></div>
    <div class="prompt-chips"><button data-explain-action="summary">Aktuelle Zuweisung</button><button data-explain-action="conflict">Konflikte pruefen</button></div>
    <details class="natural-question"><summary>Eigene Frage formulieren ? lokales LLM</summary><p>Das Sprachmodell erkennt die Frage; die Antwort wird aus Solver-Ergebnissen erstellt.</p>
    <div class="llm-input"><textarea id="llmQuestion" rows="2" aria-label="Frage zum Plan" placeholder="Kann Thermal Testing eine fruehere Woche erhalten? Bitte Plattform und KW nennen."></textarea><button id="askLlm" class="secondary">Frage pruefen</button></div></details>
    <div id="llmAnswer" class="llm-answer hidden" role="status"></div></section>`;
}

function bindLlmPanel() {
  const scenario = state.lastPayload;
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
        body: JSON.stringify(intent ? { intent, scenario } : { question: $("#llmQuestion").value, scenario })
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
  document.querySelectorAll("[data-explain-action]").forEach(button => button.onclick = () => request({ action: button.dataset.explainAction, participant: null, resource: null }));
  document.querySelectorAll("[data-explain-project]").forEach(button => button.onclick = () => {
    $("#explainProject").value = button.dataset.explainProject;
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

function show(data, comparisons = []) {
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
      <span class="result-step">03 · ERGEBNIS</span><h2>So ist keine Verteilung möglich</h2>
      <p>Diese Anforderungen widersprechen sich:</p>
      <ol>${data.conflict.map(item => `<li>${esc(item.description)}</li>`).join("")}</ol>
      <p class="method-label">Warum ist das eine Erklärung?</p><p>Die Liste ist eine minimale Konfliktmenge (MUS): Nimmt man eine der genannten Bedingungen heraus, besteht genau dieser Widerspruch nicht mehr.</p>
      ${data.correction_set?.length ? `<p class="method-label">Minimale Korrekturmenge (MCS)</p><p>Wird die folgende inklusionsminimale Regelmenge gelockert, ist das Szenario wieder lösbar:</p><ul>${data.correction_set.map(item => `<li>${esc(item.description)}</li>`).join("")}</ul>` : ""}
      <p class="next-tip"><b>Was kann ich tun?</b> Ändere eine der genannten Bedingungen und berechne erneut.</p>
      ${Object.keys(state.locks).length ? '<button id="undoMove" class="secondary">Letzte manuelle Verschiebungen zurücksetzen</button>' : ""}
    </div>${llmPanel()}`;
    const undo = $("#undoMove");
    if (undo) undo.onclick = async () => { state.locks = {}; await solveScenario(false); };
    bindLlmPanel();
    bindModelExport(output);
    output.scrollIntoView({ behavior: "smooth" });
    return;
  }
  output.innerHTML = `
    <div class="status-head"><div><span class="result-step">03 · ALLOKATIONSENTSCHEIDUNG</span><h2>OSIRIS-X schlägt diese Verteilung vor</h2></div><span class="pill">Formal geprüft</span></div>
    <div class="plain-help"><b>Beruecksichtigte Zusatzregeln: ${data.applied_constraints?.length || 0}</b>${(data.applied_constraints || []).map(rule => `<p>${esc(rule.description)}</p>`).join("")}</div>
    ${metrics(data.metrics)}
    ${comparison(comparisons, document.querySelector("[name=objective]:checked").value)}
    ${timeline(data.assignments)}
    <h3 class="section-title">Welches Projekt erhält welche Plattform?</h3>
    <div class="assignments">${data.assignments.map(assignment => `
      <article class="assignment">
        <h3>${esc(assignment.participant)}</h3>
        <div class="resource">erhält ${esc(assignment.resource)}</div>
        <div class="score-line"><b>${assignment.utility}/10</b><span>${ratingWord(assignment.utility)}</span></div>
        <p>Die Zuweisung erfuellt die aktiven Regeln des berechneten Szenarios.</p>
        <button class="ghost" data-explain-project="${esc(assignment.participant)}">Alternative untersuchen</button>
      </article>`).join("")}</div>${llmPanel()}`;
  bindCalendar();
  bindLlmPanel();
  bindModelExport(output);
  bindFairnessZoomControls();
  applyFairnessZoom(state.fairnessZoom);
  bindFairnessChartPan();
  output.scrollIntoView({ behavior: "smooth" });
}

async function solveScenario(scrollToResult = true) {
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
    show(result, comparisons);
    setPlanNotice("", false);
    updateWorkspaceSummary();
    if (!scrollToResult) document.querySelector(".timeline-section")?.scrollIntoView({ behavior: "smooth", block: "start" });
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
    planningStart: state.planningStart, planningWeeks: state.planningWeeks,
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

function updateWorkspaceSummary() {
  const summary = $("#workspaceSummary");
  if (!summary) return;
  summary.innerHTML = [[state.participants.length, "Projekte"], [state.resources.length, "Plattformen"], [state.planningWeeks, "Kalenderwochen"], [state.customConstraints.length, "Aktive Zusatzregeln"]].map(([value, label]) => `<div class="summary-item"><b>${value}</b><span>${label}</span></div>`).join("");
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

document.addEventListener?.("DOMContentLoaded", () => {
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
      updateWorkspaceSummary();
      if (state.lastPayload) setPlanNotice("Eingaben geändert. Bitte den Plan neu berechnen.");
    }
  });
  refreshConnection();
});

render();
