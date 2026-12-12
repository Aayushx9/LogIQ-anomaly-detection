// Static site health check: read saved Python output; no model runs in the browser.
fetch("./data/demo-summary.json")
  .then((response) => { if (!response.ok) throw new Error("Saved demo summary unavailable"); return response.json(); })
  .then((summary) => { document.documentElement.dataset.runRows = String(summary.rows); })
  .catch(() => { document.documentElement.dataset.runRows = "unavailable"; });
