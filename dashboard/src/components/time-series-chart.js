import * as Plot from 'npm:@observablehq/plot';
import * as d3 from 'npm:d3';
import * as htl from 'npm:htl';

const DAY = 24 * 60 * 60 * 1000;
const fmtDay = d3.utcFormat('%b %-d, %Y');
const fmtShort = d3.utcFormat('%b %-d');

function rangeLabel(s, e) {
  if (!e || +e === +s) return fmtDay(s);
  if (s.getUTCFullYear() === e.getUTCFullYear())
    return `${fmtShort(s)} – ${fmtDay(e)}`;
  return `${fmtDay(s)} – ${fmtDay(e)}`;
}

/**
 * The main "search interest" chart: one line, detected events as shaded
 * bands, and a small tooltip that follows the pointer. Returns a wrapper
 * element holding the chart's <svg> and its tooltip.
 */
export function createSearchVolumeChart(
  timeseries,
  { zoomedAnomalies = [], showHighlight = true, width = 800, onPlotClick } = {},
) {
  const yMax = d3.max(timeseries, (d) => d.rate) || 1;
  const [first, last] = d3.extent(timeseries, (d) => d.date);
  const monthly = last - first > 120 * DAY;
  // Space the date ticks by the room available: about one per 80px. Past a
  // year per slot, step in whole years and label just the year.
  const slots = Math.max(2, Math.floor((width - 60) / 80));
  const monthsPerSlot = Math.ceil(d3.utcMonth.count(first, last) / slots);
  const yearly = monthly && monthsPerSlot >= 12;
  const interval = yearly
    ? d3.utcYear.every(Math.ceil(monthsPerSlot / 12))
    : monthly
      ? // A step that divides the year, so ticks land on the same months
        d3.utcMonth.every([1, 2, 3, 4, 6, 12].find((m) => m >= monthsPerSlot))
      : d3.utcWeek.every(
          Math.max(1, Math.ceil(d3.utcWeek.count(first, last) / slots)),
        );
  const yTop = yMax * 1.06;
  // Thinner line as more days share each pixel, so long ranges such as
  // All time stay readable rather than turning into a solid band.
  const daysPerPx = timeseries.length / Math.max(1, width - 56);
  const lineWidth = daysPerPx < 0.6 ? 2.25 : daysPerPx < 2 ? 1.6 : 1.1;
  const bands = showHighlight ? zoomedAnomalies : [];
  const bandAt = (date) =>
    bands.find((b) => date >= b.s && date < new Date(+b.e + DAY));

  const marks = [
    Plot.rectY(bands, {
      x1: 's',
      x2: (b) => new Date(+b.e + DAY),
      y1: 0,
      y2: yTop,
      // Shaded by severity, on the same red scale as the event list.
      fill: (b) => `var(--sev-${b.level ?? 3})`,
      fillOpacity: 0.22,
    }),
    // Time is marked by dashed verticals; the frame is the left and bottom axes.
    Plot.gridX({
      ticks: interval,
      strokeOpacity: 0.14,
      strokeDasharray: '3,4',
    }),
    Plot.frame({ anchor: 'left', strokeOpacity: 0.3 }),
    Plot.ruleY([0], { strokeOpacity: 0.3 }),
    Plot.lineY(timeseries, {
      x: 'date',
      y: 'rate',
      stroke: 'var(--cp-series)',
      strokeWidth: lineWidth,
      strokeLinejoin: 'round',
      strokeLinecap: 'round',
    }),
    Plot.ruleX(
      timeseries,
      Plot.pointerX({ x: 'date', strokeOpacity: 0.2, strokeDasharray: '3,3' }),
    ),
    Plot.dot(
      timeseries,
      Plot.pointerX({
        x: 'date',
        y: 'rate',
        r: 4,
        fill: 'var(--cp-series)',
        stroke: 'var(--theme-background-alt)',
        strokeWidth: 2,
      }),
    ),
  ];

  const plotSvg = Plot.plot({
    className: 'search-chart',
    width,
    height: Math.round(Math.min(340, Math.max(240, width * 0.26))),
    marginTop: 12,
    marginLeft: 44,
    marginRight: 12,
    marginBottom: 32,
    style: { fontSize: '13px', overflow: 'visible' },
    x: {
      label: null,
      tickSize: 0,
      tickPadding: 8,
      ticks: interval,
      // One line per tick: month names (year on January), or week dates.
      tickFormat: yearly
        ? d3.utcFormat('%Y')
        : monthly
          ? (d) =>
              d.getUTCMonth() === 0
                ? d3.utcFormat('%b %Y')(d)
                : d3.utcFormat('%b')(d)
          : d3.utcFormat('%b %-d'),
    },
    y: {
      label: null,
      tickSize: 0,
      tickPadding: 8,
      ticks: 3,
      domain: [0, yTop],
    },
    color: { type: 'identity' },
    marks,
  });

  const tooltip = htl.html`<div class="chart-tooltip" hidden></div>`;
  const legend = htl.html`<div class="chart-legend">
    <span><i class="lg-line"></i>Search interest</span>
    ${
      bands.length
        ? htl.html`<span><i class="lg-band"></i>Detected event, shaded by severity</span>`
        : ''
    }
  </div>`;
  const wrap = htl.html`<div class="search-chart-wrap">${legend}${plotSvg}${tooltip}</div>`;

  plotSvg.addEventListener('input', () => {
    const d = plotSvg.value;
    if (!d) {
      tooltip.hidden = true;
      wrap.style.cursor = '';
      return;
    }
    const band = bandAt(d.date);
    wrap.style.cursor = band && onPlotClick ? 'pointer' : '';
    tooltip.replaceChildren(
      htl.html`<span class="chart-tooltip-date">${fmtDay(d.date)}</span>`,
      htl.html`<strong>${d.rate != null ? d.rate.toFixed(1) : 'N/A'}</strong>`,
      band
        ? htl.html`<span class="chart-tooltip-other">
            Event, ${rangeLabel(band.s, band.e)}. Click to open
          </span>`
        : '',
    );
    const box = plotSvg.getBoundingClientRect();
    const host = wrap.getBoundingClientRect();
    const k = box.width / (+plotSvg.getAttribute('width') || box.width);
    const px = box.left - host.left + plotSvg.scale('x').apply(d.date) * k;
    const py = box.top - host.top + plotSvg.scale('y').apply(d.rate) * k;
    tooltip.hidden = false;
    const w = tooltip.offsetWidth;
    const h = tooltip.offsetHeight;
    tooltip.style.left = `${Math.max(0, Math.min(host.width - w, px - w / 2))}px`;
    tooltip.style.top = `${Math.max(0, py - h - 12)}px`;
  });
  wrap.addEventListener('pointerleave', () => {
    tooltip.hidden = true;
    wrap.style.cursor = '';
  });

  // Plot pins its hover point on mouse down and unpins it on the next one,
  // which would swallow every second click on an event. Keep the pointer
  // unpinned, so each click opens the event under it.
  wrap.addEventListener('pointerdown', (event) => event.stopPropagation(), {
    capture: true,
  });

  if (onPlotClick) {
    wrap.addEventListener('click', (event) => {
      let date = plotSvg.value?.date;
      if (!date) {
        const box = plotSvg.getBoundingClientRect();
        const k = box.width / (+plotSvg.getAttribute('width') || box.width);
        date = plotSvg.scale('x').invert((event.clientX - box.left) / k);
      }
      if (date) onPlotClick(date);
    });
  }

  return wrap;
}
