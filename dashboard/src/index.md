---
title: CenAlert Dashboard
style: styles/cenalert.css
---
<nav class="cp-topbar">
  <a class="cp-brand" href="/"><img src="./logo-umichlab.svg" alt="Censored Planet Logo"></a>
  <span class="cp-product">CenAlert</span>
  <div class="cp-nav" onkeydown="if (event.key === 'Escape' && this.classList.contains('open')) { this.classList.remove('open'); this.firstElementChild.setAttribute('aria-expanded', 'false'); this.firstElementChild.focus(); }" onfocusout="if (!this.contains(event.relatedTarget)) { this.classList.remove('open'); this.firstElementChild.setAttribute('aria-expanded', 'false'); }">
    <button class="cp-menu" type="button" aria-label="Menu" aria-expanded="false" aria-controls="cp-nav-links" onclick="this.setAttribute('aria-expanded', String(this.parentElement.classList.toggle('open')))"><svg width="18" height="18" viewBox="0 0 18 18" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" aria-hidden="true"><path d="M3 5h12M3 9h12M3 13h12"/></svg></button>
    <div class="cp-nav-links" id="cp-nav-links" onclick="if (event.target.closest('a')) { this.parentElement.classList.remove('open'); this.previousElementSibling.setAttribute('aria-expanded', 'false'); }">
      <a href="#about">About</a>
      <a href="https://censoredplanet.org/papers/cenalert.pdf" target="_blank" rel="noopener noreferrer">Paper <span aria-hidden="true">↗</span></a>
      <a href="https://github.com/censoredplanet/cenalert" target="_blank" rel="noopener noreferrer">GitHub <span aria-hidden="true">↗</span></a>
    </div>
  </div>
  <button class="cp-theme" type="button" aria-label="Switch between light and dark mode" title="Switch between light and dark mode" onclick="const r = document.documentElement; const dark = r.dataset.theme ? r.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches; r.dataset.theme = dark ? 'light' : 'dark'; try { localStorage.setItem('cenalert-theme', r.dataset.theme); } catch {}"><svg class="i-moon" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M20.5 14.5A8.5 8.5 0 0 1 9.5 3.5a8.5 8.5 0 1 0 11 11z"/></svg><svg class="i-sun" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2.5v2M12 19.5v2M4.6 4.6l1.4 1.4M18 18l1.4 1.4M2.5 12h2M19.5 12h2M4.6 19.4L6 18M18 6l1.4-1.4"/></svg></button>
</nav>

```js
// Self-hosted IBM Plex Sans (SIL Open Font License, see fonts/), loaded
// without any third-party request.
const plexFaces = [
  [FileAttachment("fonts/ibm-plex-sans-latin-wght-normal.woff2"), "U+0000-00FF,U+0131,U+0152-0153,U+02BB-02BC,U+02C6,U+02DA,U+02DC,U+0304,U+0308,U+0329,U+2000-206F,U+20AC,U+2122,U+2191,U+2193,U+2212,U+2215,U+FEFF,U+FFFD"],
  [FileAttachment("fonts/ibm-plex-sans-latin-ext-wght-normal.woff2"), "U+0100-02BA,U+02BD-02C5,U+02C7-02CC,U+02CE-02D7,U+02DD-02FF,U+0304,U+0308,U+0329,U+1D00-1DBF,U+1E00-1E9F,U+1EF2-1EFF,U+2020,U+20A0-20AB,U+20AD-20C0,U+2113,U+2C60-2C7F,U+A720-A7FF"],
];
// .href rather than await: Framework doesn't see an await inside a loop body
// and would compile this cell as a plain function.
const exportFonts = plexFaces.map(([file, unicodeRange]) => {
  const face = new FontFace("IBM Plex Sans", `url(${file.href}) format("woff2")`, {
    weight: "100 700",
    style: "normal",
    display: "swap",
    unicodeRange,
  });
  document.fonts.add(face);
  face.load().catch(() => {});
  return { family: "IBM Plex Sans", url: file.href, unicodeRange };
});
setExportFonts(exportFonts);
```

```js
import { utcParse, utcFormat } from "npm:d3-time-format";
import { fetchCenalertCountries } from "./components/queries.js";
import { fetchCenalertEvents } from "./components/queries.js";
import { fetchCenalertTimeseries } from "./components/queries.js";
import { formatDMYdots } from "./components/utils.js";
import { createDetailOpener } from "./components/detail-view.js";
import { downloadLinks } from "./components/data-download.js";
import { updateURL } from "./components/utils.js";
import { createSearchVolumeChart } from "./components/time-series-chart.js";
import { exportChartPng, setExportFonts } from "./components/chart-export.js";

const params = new URLSearchParams(window.location.search);
const countryParam = (params.get("country") ?? "").trim();
const urlEvent = params.get("event");
const urlRange = params.get("range") ?? "present";
const startParam = (params.get("start") ?? "").trim();
const endParam = (params.get("end") ?? "").trim();
const parseISO = utcParse("%Y-%m-%d");
const fmtDMY = utcFormat("%d.%m.%Y");

const countryCodes = await FileAttachment("data/country-codes.csv").csv({
  typed: true,
});
const nameByCode = new Map(countryCodes.map((d) => [d.code, d.name]));
const countriesNew = await fetchCenalertCountries();
const tsCache = new Map();
const countriesList = [...new Set(countriesNew)]
  .filter((code) => code)
  .map((raw) => {
    const code = String(raw).trim().toUpperCase();
    return { code, name: nameByCode.get(code) ?? code };
  })
  .sort((a, b) => a.name.localeCompare(b.name));

const countryNameToCode = {};
for (const { name, code } of countriesList) {
  countryNameToCode[name] = code;
}

const countries = countriesList.map((c) => c.name);
const requestedName =
  countriesList.find((c) => c.code === countryParam.toUpperCase())?.name ??
  countryParam;
let defaultCountry = countries.includes("Russia") ? "Russia" : countries[0];
if (countries.includes(requestedName)) {
  defaultCountry = requestedName;
}

const DAY = 24 * 60 * 60 * 1000;
```

```js
const countryInput = Inputs.select(countries, {
  label: "Country",
  value: defaultCountry ?? countries[0],
  onchange: () => {}
});
const countryGenerator = Generators.input(countryInput);

// The country picker doubles as the page title. The title is plain text;
// the real <select> sits invisibly on top of it at normal size, so the
// list that opens uses ordinary-sized text.
const countryName = html`<span class="cp-country-name" aria-hidden="true"></span>`;
function syncCountryName() {
  const select = countryInput.querySelector("select");
  countryName.textContent = select?.selectedOptions[0]?.text ?? "";
}
countryInput.addEventListener("input", syncCountryName);
syncCountryName();

const dateRangeOptions = [
  { label: "Past 60 days", value: "present" },
  { label: "Past year", value: "year" },
  { label: "All time", value: "all" },
  { label: "Custom", value: "custom" },
];

const initialRange =
  dateRangeOptions.find(o => o.value === urlRange) ??
  dateRangeOptions[0];

// Shown as a row of buttons (see .cp-range in cenalert.css).
const dateRangeInput = Inputs.radio(dateRangeOptions, {
  label: "Date range",
  format: d => d.label,
  value: initialRange,
});
const dateRangeGenerator = Generators.input(dateRangeInput);
```
```js
async function getTimeseriesForCountry(code) {
  if (!tsCache.has(code)) {
    const data = await fetchCenalertTimeseries({ country: code });
    const series = data.map((d) => ({
      ...d,
      date: parseISO(d.date),
      topic: "vpn",
    }));
    tsCache.set(code, series);
  }
  return tsCache.get(code);
}
```
```js
const countryCode = countryNameToCode[countryGenerator];
const events = await fetchCenalertEvents({
  country: countryCode,
});
const timeseriesFetched = await getTimeseriesForCountry(countryCode);
const allDates = timeseriesFetched
  .map(d => d.date)
  .filter(d => d instanceof Date && !isNaN(d));
const earliestDate = new Date(Math.min(...allDates.map(d => d.getTime())));
const latestDate = new Date(Math.max(...allDates.map(d => d.getTime())));

latestDate.setDate(latestDate.getDate() + 1);
```
```js
// A date from the URL is honoured only if it parses and sits inside the range
// this country's series actually covers; anything else is ignored.
const dateFromParam = (value) => {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(value)) return null;
  const parsed = new Date(value);
  if (Number.isNaN(+parsed) || parsed < earliestDate || parsed > latestDate) {
    return null;
  }
  return parsed;
};
const fmtParam = (d) =>
  d instanceof Date && !Number.isNaN(+d) ? d.toISOString().slice(0, 10) : null;

if (!globalThis.customDateState) {
  globalThis.customDateState = {
    start: dateFromParam(startParam),
    end: dateFromParam(endParam),
  };
}
const storedDates = globalThis.customDateState;
const customStartDateInput = Inputs.date({
  label: "Start date",
  value: storedDates.start ?? null,
  min: earliestDate,
  max: latestDate
});
const customEndDateInput = Inputs.date({
  label: "End date",
  value: storedDates.end ?? null,
  min: earliestDate,
  max: latestDate
});

customStartDateInput.addEventListener?.("input", e => {
  storedDates.start = e.target.valueAsDate;
  updateURL({ start: fmtParam(storedDates.start) });
});
customEndDateInput.addEventListener?.("input", e => {
  storedDates.end = e.target.valueAsDate;
  updateURL({ end: fmtParam(storedDates.end) });
});

const customStartDate = Generators.input(customStartDateInput);
const customEndDate = Generators.input(customEndDateInput);

dateRangeGenerator;
customStartDate;
customEndDate;
```

```js
dateRangeGenerator;
customStartDate;
customEndDate;
const now = new Date();
let startDate, endDate;
if (dateRangeGenerator.value === "present") {
  endDate = now;
  startDate = new Date(now);
  startDate.setDate(now.getDate() - 60);
} else if (dateRangeGenerator.value === "year") {
  endDate = now;
  startDate = new Date(now);
  startDate.setFullYear(now.getFullYear() - 1);
} else if (dateRangeGenerator.value === "all") {
  endDate = now;
}
else if (dateRangeGenerator.value === "custom") {
  if (customStartDate && customEndDate) {
    startDate = customStartDate;
    endDate = customEndDate;

    if (startDate > endDate) {
      alert("⚠️ The end date cannot be before the start date. Please select valid dates.");
      const temp = startDate;
      startDate = endDate;
      endDate = temp;
    }
  } else {
    startDate = null;
    endDate = null;
  }
}
```


```js
const timeseries = (await getTimeseriesForCountry(countryCode))
  .map(d => ({
    ...d,
    topic: "vpn"
  }))
  .filter(d => {
    if (!d.date) return false;
    return (!startDate || d.date >= startDate) && (!endDate || d.date <= endDate);
  })
  .sort((a, b) => a.date - b.date);

```

```js
let selectedEventKey = null;
if (urlEvent) {
  const matched = events.find(ev =>
    ev.__matchKey === urlEvent || ev.dateLabel === urlEvent || ev.startDate === urlEvent
  );
  if (matched) selectedEventKey = matched.__matchKey || matched.dateLabel || matched.startDate;
}

if (!selectedEventKey && events.length > 0) {
  selectedEventKey = events[0].__matchKey || events[0].dateLabel || events[0].startDate;
}

showCountryDetail(countryCode, countryInput.value, selectedEventKey, { scrollIntoView: false });
```

```js
const zoomedAnomalies = events
  .map((d) => {
    const s = parseISO(String(d.startDate)) ?? new Date(d.startDate);
    const e = parseISO(String(d.endDate)) ?? new Date(d.endDate ?? d.startDate);
    return { ...d, s, e, id: `${d.country}-${s}-${e}` };
  })
  .filter((d) => {
    if (dateRangeGenerator.value === "all") return true;
    return !(d.e < startDate || d.s > endDate);
  })
  .map((d) => {
    if (startDate && endDate) {
      return {
        ...d,
        s: new Date(Math.max(d.s.getTime(), startDate.getTime())),
        e: new Date(Math.min(d.e.getTime(), endDate.getTime()))
      };
    }
    return d;
  });

// Severity level (0–3) for each band, by impact quartile within the country,
// matching the levels shown in the event list.
{
  const impacts = events.map((d) => +d.impact).filter(Number.isFinite).sort(d3.ascending);
  const [q1, q2, q3] = [0.25, 0.5, 0.75].map((p) => d3.quantile(impacts, p) ?? 0);
  for (const d of zoomedAnomalies) {
    const n = +d.impact;
    d.level = n >= q3 ? 3 : n >= q2 ? 2 : n >= q1 ? 1 : 0;
  }
}

const fmtYMD = d3.utcFormat("%Y.%m.%d");
```


<section class="cp-page-head">
  <div class="cp-country">${countryName}${countryInput}</div>
  <div class="cp-controls">
    <div class="cp-range">${dateRangeInput}</div>
    ${dateRangeInput.value.value === "custom"
      ? html`<div class="date-range-custom">${customStartDateInput}${customEndDateInput}</div>`
      : ""}
  </div>
</section>
<section class="cp-panel">
  <header class="cp-panel-head">
    <div>
      <h2 class="cp-title-info">Search Interest for “VPN” <button type="button" class="impact-info info-left" aria-label="About this data" onclick="this.classList.toggle('open')" onblur="this.classList.remove('open')" data-tip="Search interest from Google Trends. Values are relative, so they show how interest rises and falls rather than numbers of searches.">i</button></h2>
      <p class="cp-panel-sub">Google Trends data, ${
        timeseries.length ? (() => {
          const [a, b] = d3.extent(timeseries, d => d.date);
          const long = d3.utcFormat("%b %-d, %Y");
          return a.getUTCFullYear() === b.getUTCFullYear()
            ? `${d3.utcFormat("%b %-d")(a)} – ${long(b)}`
            : `${long(a)} – ${long(b)}`;
        })() : "No observations in this date range"
      }</p>
    </div>
    <div class="highlight-toggle-wrapper">${highlightToggle}</div>
  </header>
  <div class="cp-panel-body">${searchVolumeContainer}</div>
  <div class="cp-panel-foot">${searchVolumeFooter}</div>
</section>

```js
const highlightToggle = Inputs.toggle({
  label: "Show event highlights",
  value: true,
});


const searchVolumeContainer = document.createElement("div");
searchVolumeContainer.id = "search-volume-container";
searchVolumeContainer.style.minHeight = "60px";
```

```js
const logoUrl = FileAttachment("logo-umichlab.svg").href;
const fmtExport = d3.utcFormat("%Y.%m.%d");
const fmtFile = d3.utcFormat("%Y%m%d");
const safe = (s) => String(s).replace(/[^\w-]+/g, "-").replace(/^-|-$/g, "");

const searchVolumeFooter = downloadLinks(
  timeseries, "cp-cenalert", "search-volume",
  countryInput.value, startDate ?? earliestDate, endDate ?? latestDate,
);

const exportPngLink = html`<a href="#">Download chart (PNG)</a>`;
exportPngLink.onclick = async (event) => {
  event.preventDefault();
  const chart = searchVolumeContainer.querySelector("svg");
  if (!chart) return;

  const [from, to] = d3.extent(timeseries, (d) => d.date);
  await exportChartPng({
    chart,
    logoUrl,
    title: `Search Volume — ${countryInput.value}`,
    meta: [
      ["Country", countryInput.value],
      ["Period", `${fmtExport(from)} – ${fmtExport(to)}`],
      ["Keyword", "VPN"],
      ["Event highlights", highlightToggle.value ? "shown" : "hidden"],
    ],
    filename: `cp-cenalert-search-volume-${safe(countryInput.value)}-${fmtFile(from)}-${fmtFile(to)}`,
  });
};

// Match the events panel's footer: plain "Download …" links, no separators.
searchVolumeFooter.querySelector("span")?.remove();
searchVolumeFooter.querySelector("a").textContent = "Download data (JSON)";
searchVolumeFooter.classList.add("cp-downloads");
searchVolumeFooter.replaceChildren(exportPngLink, ...searchVolumeFooter.querySelectorAll("a"));
```

```js
function renderSearchVolumePlot() {
  searchVolumeContainer.innerHTML = "";
  if (!timeseries.length) {
    searchVolumeContainer.replaceChildren(html`<div class="empty"><strong>No observations in this date range.</strong> Choose “All time” or a custom range.</div>`);
    return;
  }

  const width = Math.min(
    Math.max(320, searchVolumeContainer.clientWidth || window.innerWidth - 80),
    1200,
  );
  const showHighlight = Boolean(highlightToggle.value);
  const chart = createSearchVolumeChart(timeseries, {
    zoomedAnomalies,
    showHighlight,
    width,
    onPlotClick: (clickedDate) => {
      const selectedEvent = events.find(ev => {
        const evStart = parseISO(ev.startDate) ?? new Date(ev.startDate);
        const evEnd = parseISO(ev.endDate) ?? new Date(ev.endDate ?? ev.startDate);
        return +evStart <= +clickedDate && +clickedDate <= +evEnd + DAY;
      });

      if (selectedEvent) {
        const name = countryInput.value;
        const code = countryNameToCode[name] ?? countryCode;
        showCountryDetail(code, name, selectedEvent.startDate, { scrollIntoView: true });
      }
    }
  });

  searchVolumeContainer.appendChild(chart);
}
```

```js
renderSearchVolumePlot();

highlightToggle.oninput = renderSearchVolumePlot;

let _tip = document.getElementById("table-tooltip");
if (!_tip) {
  _tip = document.createElement("div");
  _tip.id = "table-tooltip";
  document.body.appendChild(_tip);
}

if (!window._tableTooltipBound) {
  window._tableTooltipBound = true;
  document.addEventListener("mouseover", (e) => {
    const el = e.target.closest(".cell-ellipsis");
    if (!el) return;
    const text = el.dataset.full || el.textContent || "";
    if (!text.trim()) return;
    _tip.textContent = text;
    _tip.style.opacity = "1";
  });

  document.addEventListener("mousemove", (e) => {
    if (_tip.style.opacity !== "1") return;
    const pad = 16;
    const vw = innerWidth,
      vh = innerHeight;
    const x = Math.min(e.clientX + 12, vw - pad);
    const y = Math.min(e.clientY + 18, vh - pad);
    _tip.style.left = `${x}px`;
    _tip.style.top = `${y}px`;
  });

  document.addEventListener("mouseout", (e) => {
    if (e.target.closest(".cell-ellipsis")) {
      _tip.style.opacity = "0";
    }
  });
}

countryInput.onchange = () => {
  updateURL({ country: countryNameToCode[countryInput.value] }, true);
};

dateRangeInput.onchange = () => {
  const range = dateRangeInput.value.value;

  updateURL(
    range === "custom"
      ? {
          range,
          start: fmtParam(storedDates.start),
          end: fmtParam(storedDates.end),
        }
      : { range, start: null, end: null },
    true,
  );

};

```

```js
const PX_PADDING = -20;

const eventCounts = events.reduce((acc, d) => {
  const code = String(d.country).toUpperCase();
  acc[code] = (acc[code] || 0) + 1;
  return acc;
}, {});

const enriched = events.map((d) => ({
  ...d,
  countryName: nameByCode.get(String(d.country).toUpperCase()) || d.country,
}));

const formatImpact = new Intl.NumberFormat("de-AT", {
  minimumFractionDigits: 2,
  maximumFractionDigits: 2,
  useGrouping: false,
}).format;

const detailSection = html`<section class="cp-panel detail-view"></section>`;

const openDetail = createDetailOpener({
  html, d3, Plot, resize,
  DAY, PX_PADDING,
  events, formatImpact,
  detailSection, formatDMYdots, logoUrl
});

async function showCountryDetail(code, name, selectedEventKey, opts = { scrollIntoView: false }) {
  const prevScrollY = window.scrollY;
  if (!timeseries.length) {
    detailSection.replaceChildren(html`<div class="empty"><strong>No events in this date range.</strong> Choose a longer range to see earlier events.</div>`);
    return;
  }
 const fullSeries = (await getTimeseriesForCountry(code))
  .map(d => ({
    ...d,
    topic: "vpn"
  }))
  .sort((a, b) => a.date - b.date);
  const hasAnyEvents = Array.isArray(timeseries) && timeseries.length > 0;

  openDetail(code, name, fullSeries, timeseries, hasAnyEvents, selectedEventKey);
  if (opts.scrollIntoView) {
    // After the pane has laid out, so the page scrolls to where it ends up.
    requestAnimationFrame(() =>
      detailSection.scrollIntoView({ behavior: "smooth", block: "start" })
    );
    return;
  }
  window.scrollTo(0, prevScrollY);
}

display(detailSection);
```

<section id="about" class="cp-about">
  <div class="cp-about-col">
    <h2>About CenAlert</h2>
    <p>CenAlert is an open-source system that detects Internet censorship from the way people respond to it. It monitors Google Trends for sudden surges in searches for VPNs and other circumvention tools, flags each surge as an event, and, where possible, matches it to news reports of the restriction behind it.</p>
    <p>Because it relies on what people search for rather than on network measurements, CenAlert can surface disruptions in regions that are hard to monitor directly. Its timely, prioritized alerts are meant to support advocacy and rapid response, especially as traditional reporting channels come under increasing pressure.</p>
    <a class="paper-link" href="https://censoredplanet.org/papers/cenalert.pdf" target="_blank" rel="noopener noreferrer">Read the CenAlert paper <span aria-hidden="true">↗</span></a>
  </div>
  <div class="cp-about-col">
    <h2>How to Read This</h2>
    <p>A detected event means searches for VPNs rose well above their usual level, not that censorship has been confirmed. These surges closely track censorship, but some reflect other access problems, such as geoblocked services or reactions to new Internet laws.</p>
    <p>Matching events to news reports is currently done manually. Events marked “No matching report” have not been linked to a known incident. Impact levels compare each event with others in the same country.</p>
  </div>
</section>
