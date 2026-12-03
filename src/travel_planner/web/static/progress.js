const log = document.getElementById("progress");
const pending = document.getElementById("pending");

const labels = {
  parse: "Reading the request",
  researcher: "Researcher searching the guide",
  logistics: "Logistics checking weather and transport",
  planner: "Planner drafting the days",
  budget: "Budget converting and adding up costs",
  critic: "Critic checking the draft",
  await_approval: "Ready for your review",
  human_review: "Recording your decision",
};

function describe(event) {
  if (event.node === "critic") {
    if (!event.issues || event.issues.length === 0) return "no problems found";
    return event.issues.length + " issue(s), " + (event.repairing ? "sent back for repair" : "left for you");
  }
  if (event.feasibility === "infeasible") return "judged not feasible";
  return (event.tool_calls || []).join(", ");
}

function addRow(text, detail) {
  const row = document.createElement("li");
  row.className = "log__row";
  row.innerHTML = "<span class='log__node'></span><span class='log__detail'></span>";
  row.children[0].textContent = text;
  row.children[1].textContent = detail;
  log.appendChild(row);
}

if (log) {
  const source = new EventSource(log.dataset.events);
  source.addEventListener("progress", (message) => {
    const event = JSON.parse(message.data);
    if (event.node in labels) addRow(labels[event.node], describe(event));
  });
  for (const name of ["plan", "done"]) {
    source.addEventListener(name, () => {
      source.close();
      window.location.reload();
    });
  }
  source.addEventListener("error", (message) => {
    source.close();
    pending.textContent = message.data ? JSON.parse(message.data).message : "Connection lost. Reload the page.";
  });
}
