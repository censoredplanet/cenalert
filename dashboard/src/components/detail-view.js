import { downloadLinks } from './data-download.js';
import { exportChartPng } from './chart-export.js';

// Title case: capitalise important words, keep short words lowercase unless
// they open or close the title. Only first letters change, so names such as
// "WhatsApp" or "VPN" are left as they are.
const SMALL_WORDS = new Set(
  'a an and as at but by for from in into nor of on onto or over per the to up via vs with'.split(
    ' ',
  ),
);
export function titleCase(text) {
  if (!text) return text;
  const words = String(text).split(' ');
  return words
    .map((word, i) => {
      const bare = word.replace(/^[^\p{L}]+/u, '').toLowerCase();
      const edge = i === 0 || i === words.length - 1;
      if (!edge && SMALL_WORDS.has(bare)) return word;
      return word
        .split('-')
        .map((part) => part.replace(/\p{L}/u, (c) => c.toUpperCase()))
        .join('-');
    })
    .join(' ');
}

export function createDetailOpener(deps) {
  const {
    html,
    d3,
    Plot,
    resize,
    DAY,
    PX_PADDING,
    events,
    formatImpact,
    detailSection,
    startDate,
    endDate,
    logoUrl,
  } = deps;

  // Bring a card into view inside the event list only. scrollIntoView would
  // also scroll the page, and several of those at once can leave the page
  // somewhere unexpected (Firefox, long lists).
  function revealInList(card, { center = false, smooth = false } = {}) {
    const box = card?.closest('.events-scroller');
    if (!box) return;
    const c = card.getBoundingClientRect();
    const b = box.getBoundingClientRect();
    let top = box.scrollTop;
    let left = box.scrollLeft;
    if (center) {
      top += c.top - b.top - (b.height - c.height) / 2;
      left += c.left - b.left - 16;
    } else {
      if (c.top < b.top) top += c.top - b.top - 8;
      else if (c.bottom > b.bottom) top += c.bottom - b.bottom + 8;
      if (c.left < b.left) left += c.left - b.left - 16;
      else if (c.right > b.right) left += c.right - b.right + 16;
    }
    box.scrollTo({ top, left, behavior: smooth ? 'smooth' : 'auto' });
  }

  function updateEventUrl(selectedEvent) {
    const params = new URLSearchParams(window.location.search);

    if (!selectedEvent) {
      if (params.has('event')) {
        params.delete('event');
        const newUrl = params.toString()
          ? `${window.location.pathname}?${params.toString()}`
          : window.location.pathname;
        window.history.replaceState({}, '', newUrl);
      }
      return;
    }

    params.set(
      'event',
      selectedEvent.__matchKey || selectedEvent.dateLabel || '',
    );
    const newUrl = `${window.location.pathname}?${params.toString()}`;
    window.history.replaceState({}, '', newUrl);
  }

  function renderDetail(code, name, countryEvents, countryHasAnyEvents) {
    const rangeStart = d3.min(countryEvents, (d) => d.date);
    const rangeEnd = d3.max(countryEvents, (d) => d.date);
    detailSection.innerHTML = '';
    const fmtHeadShort = d3.utcFormat('%b %-d');
    const fmtHeadLong = d3.utcFormat('%b %-d, %Y');
    const dateRangeLabel =
      rangeStart && rangeEnd
        ? rangeStart.getUTCFullYear() === rangeEnd.getUTCFullYear()
          ? `${fmtHeadShort(rangeStart)} – ${fmtHeadLong(rangeEnd)}`
          : `${fmtHeadLong(rangeStart)} – ${fmtHeadLong(rangeEnd)}`
        : '';
    const detailHeader = html`<header class="cp-panel-head">
      <div>
        <h2>Detected Events</h2>
        ${dateRangeLabel
          ? html`<p class="cp-panel-sub">
              ${countryEvents.length}
              ${countryEvents.length === 1 ? 'event' : 'events'},
              ${dateRangeLabel}
            </p>`
          : ''}
      </div>
    </header>`;

    detailSection.append(detailHeader);
    if (!countryEvents.length) {
      if (!countryHasAnyEvents) {
        detailSection.append(
          html`<div class="empty">
            <strong>No events detected for ${name}.</strong>
            CenAlert hasn't found a surge in VPN searches here yet.
          </div>`,
        );
      } else {
        detailSection.append(
          html`<div class="empty">
            <strong>No events in this date range.</strong>
            Choose a longer range to see earlier events.
          </div>`,
        );
      }
      return;
    }
    const container = html`<div class="detail-grid">
      <div class="left-col">
        <div class="events-scroller"></div>
      </div>
      <div class="main-col">
        <div class="center-col">
          <div class="graph-wrap"></div>
        </div>
      </div>
    </div>`;

    detailSection.append(container);

    const scroller = container.querySelector('.events-scroller');
    const graphWrap = container.querySelector('.graph-wrap');

    // Event card (center column): header, chart, details, downloads.
    const eventHead = html`<div class="event-head">
      <h3 class="event-head-title">Rate over time</h3>
    </div>`;
    const rightBody = html`<div class="right-body"></div>`;
    const eventDetails = html`<div class="event-details"></div>`;
    let storyObserver = null;

    const cleanEvents = countryEvents.map((d) => ({
      country: name,
      startDate: d.startDate,
      endDate: d.endDate,
      who: d.who,
      description: d.description,
      impact: d.title,
    }));

    const eventsJson = downloadLinks(
      cleanEvents,
      'cp-cenalert',
      'events',
      name,
      rangeStart,
      rangeEnd,
    ).querySelector('a');
    eventsJson.textContent = 'Download all events (JSON)';
    const chartPng = html`<a href="#">Download chart (PNG)</a>`;
    const eventFooter = html`<div class="event-footer">
      ${chartPng}${eventsJson}
    </div>`;

    graphWrap.before(eventHead);
    graphWrap.append(rightBody, eventDetails, eventFooter);

    // Sizes used by the "Rate over time" chart in the center column.
    const margin = { top: 24, right: 10, bottom: 24, left: 20 };
    const baseMinRow = (graphWrap.clientWidth || 480) < 640 ? 50 : 100;
    const isMobile = window.matchMedia('(max-width: 768px)').matches;

    // Styling for the selected-event chart.
    // Impact level as a four-bar meter (filled bars = level).
    const meter = (q) =>
      html`<span class="sev-meter level-${q}" aria-hidden="true"
        ><i></i><i></i><i></i><i></i
      ></span>`;

    const CHART = {
      line: 'var(--cp-series)',
      bandOpacity: 0.14,
      height: 300,
    };
    // Event list (left column): one card per event.
    const impactLabels = ['Low', 'Moderate', 'High', 'Severe'];
    const fmtShort = d3.utcFormat('%b %-d');
    const fmtLong = d3.utcFormat('%b %-d, %Y');

    function friendlyRange(d) {
      const s = d.startDate || d.date;
      const e = d.endDate || s;
      if (!s) return d.dateLabel;
      if (+s === +e) return fmtLong(s);
      if (
        s.getUTCFullYear() === e.getUTCFullYear() &&
        s.getUTCMonth() === e.getUTCMonth()
      )
        return `${fmtShort(s)} – ${e.getUTCDate()}, ${e.getUTCFullYear()}`;
      if (s.getUTCFullYear() === e.getUTCFullYear())
        return `${fmtShort(s)} – ${fmtLong(e)}`;
      return `${fmtLong(s)} – ${fmtLong(e)}`;
    }

    // Each restriction type keeps one colour everywhere. Red is left out
    // on purpose: it means severity.
    const TYPE_COLORS = {
      filtering: '#2563eb',
      shutdown: '#7c3aed',
      geoblocking: '#0891b2',
      throttling: '#b45309',
      other: '#64748b',
    };
    const TYPE_FALLBACK = [
      '#4d7c0f',
      '#be185d',
      '#0f766e',
      '#9333ea',
      '#a16207',
    ];
    function typeColor(category) {
      const key = readable(category).toLowerCase();
      if (TYPE_COLORS[key]) return TYPE_COLORS[key];
      let h = 0;
      for (const ch of key) h = (h * 31 + ch.charCodeAt(0)) >>> 0;
      return TYPE_FALLBACK[h % TYPE_FALLBACK.length];
    }
    const typePill = (category) =>
      html`<span class="event-type" style=${{ '--type': typeColor(category) }}
        >${capitalize(category)}</span
      >`;

    // Label fields arrive as codes such as "noncompliance_with_court_order":
    // show them as words, capitalised ("Noncompliance with court order").
    const readable = (v) =>
      String(v ?? '')
        .replace(/_+/g, ' ')
        .replace(/\s+/g, ' ')
        .trim();
    const capitalize = (v) => {
      const text = readable(v);
      return text ? text.charAt(0).toUpperCase() + text.slice(1) : '';
    };

    // Headline for the details pane. Matched reports without a title get
    // one from their restriction type.
    function headline(d) {
      if (!d.matched) return 'Spike in VPN Searches';
      if (d.eventTitle) return d.eventTitle;
      const type = String(d.category ?? '').trim();
      return type && type.toLowerCase() !== 'other'
        ? `Reported ${titleCase(readable(type))}`
        : 'Reported Event';
    }

    // Card text for a matched report without a title: the start of its
    // description, else its cause.
    function cardSummary(d) {
      const text = String(d.description || '').trim();
      if (text) return text.split(/(?<=[.!?])\s/)[0];
      if (d.cause) return capitalize(d.cause);
      return 'Matched to a report';
    }

    const stopPin = (event) => event.stopPropagation();

    function hostOf(url) {
      try {
        return new URL(url).hostname.replace(/^www\./, '');
      } catch {
        return '';
      }
    }

    function renderSummary(d) {
      const q = d.impactQuartile ?? 0;
      const services = d.affectedServices ?? [];
      const sources = (d.sources ?? []).filter((x) => x && (x.name || x.url));

      const titleEl = html`<h3 class="event-head-title">${headline(d)}</h3>`;
      const info = html`<button
        type="button"
        class="impact-info"
        aria-label="About the impact level"
        data-tip=${`The impact score reflects how high and how long VPN searches surged. The level compares this event with others in ${name}.`}
      >
        i
      </button>`;
      info.onclick = () => info.classList.toggle('open');
      info.onblur = () => info.classList.remove('open');
      eventHead.replaceChildren(
        html`<div class="eh-row">
          <div class="eh-main">
            ${titleEl}
            <div class="eh-date">
              ${name}, ${friendlyRange(d)}
              ${d.matched
                ? ''
                : html`<span class="eh-status"
                    >Not yet matched to a report</span
                  >`}
            </div>
          </div>
          <span class="impact-chip level-${q}">
            <span class="sev-pill">${meter(q)} ${impactLabels[q]} impact</span>
            ${info}
          </span>
        </div>`,
      );
      eventHead.className = `event-head level-${q}`;
      const sourceLinks = sources.map(({ name, url }) => {
        const label = name || hostOf(url) || url;
        const linkable =
          typeof url === 'string' && /^https?:\/\/\S+$/i.test(url);
        return linkable
          ? html`<a
              href=${url}
              target="_blank"
              rel="noopener noreferrer"
              title=${hostOf(url)}
              >${label}<span aria-hidden="true"> ↗</span></a
            >`
          : html`<span>${label}</span>`;
      });

      const facts = [
        ['Impact score', d.title],
        ['Restriction', d.category ? typePill(d.category) : null],
        ['Cause', capitalize(d.cause)],
        ['Justification', capitalize(d.justification)],
        ['Services', services.map(readable).join(', ')],
        [
          'Sources',
          sourceLinks.length
            ? html`<span class="event-source-list">${sourceLinks}</span>`
            : null,
        ],
      ].filter(([, v]) => v);

      // On phones a long description is clamped to a few lines, so the
      // facts stay in view; "Show more" opens the rest.
      const context = d.description
        ? html`<p class="event-context">${d.description}</p>`
        : null;
      const moreButton = context
        ? html`<button
            type="button"
            class="story-toggle"
            aria-expanded="false"
            hidden
          >
            Show more
          </button>`
        : null;
      const story = [context, moreButton].filter(Boolean);

      // Several sentences of context sit beside the table, not above it.
      eventDetails.classList.toggle(
        'split',
        facts.length > 0 && (d.description ?? '').length > 160,
      );
      eventDetails.replaceChildren(
        ...(story.length || facts.length
          ? [
              story.length
                ? html`<div class="event-story">${story}</div>`
                : null,
              facts.length
                ? html`<dl class="event-facts">
                    ${facts.map(
                      ([label, value]) =>
                        html`<div class="event-fact">
                          <dt>${label}</dt>
                          <dd>${value}</dd>
                        </div>`,
                    )}
                  </dl>`
                : null,
            ].filter(Boolean)
          : []),
      );

      storyObserver?.disconnect();
      if (context) {
        const wrap = context.parentElement;
        moreButton.addEventListener('click', () => {
          const open = wrap.classList.toggle('expanded');
          moreButton.textContent = open ? 'Show less' : 'Show more';
          moreButton.setAttribute('aria-expanded', String(open));
        });
        const check = () => {
          if (wrap.classList.contains('expanded')) return;
          moreButton.hidden = context.scrollHeight <= context.clientHeight + 1;
        };
        storyObserver = new ResizeObserver(check);
        storyObserver.observe(context);
      }
    }

    const list = html`<ol class="event-list"></ol>`;
    const cards = countryEvents.map((d, i) => {
      const q = d.impactQuartile ?? 0;
      const card = html`<li
        class="node event-row level-${q}"
        tabindex="0"
        role="button"
        aria-label=${`${impactLabels[q]} impact event, ${friendlyRange(d)}`}
      >
        <div class="event-row-meta">
          <span class="event-level"
            >${meter(q)}${impactLabels[q]}<span
              class="event-score"
              title="Impact score"
              >${d.title}</span
            ></span
          >
          ${d.matched && d.category ? typePill(d.category) : ''}
        </div>
        <div class="event-dates">${friendlyRange(d)}</div>
        ${!d.matched
          ? html`<div class="event-title unlabeled">No matching report</div>`
          : d.eventTitle
            ? html`<div class="event-title">${d.eventTitle}</div>`
            : html`<div class="event-title untitled">${cardSummary(d)}</div>`}
      </li>`;
      card.__data__ = { ...d, i };
      return card;
    });
    // Month headings between groups of events, newest first.
    const fmtMonth = d3.utcFormat('%B %Y');
    let lastMonth = null;
    for (const card of cards) {
      const d = card.__data__;
      const month = fmtMonth(d.startDate || d.date);
      if (month !== lastMonth) {
        list.append(
          html`<li class="event-month" aria-hidden="true">${month}</li>`,
        );
        lastMonth = month;
      }
      list.append(card);
    }

    for (const card of cards) {
      const d = card.__data__;
      card.addEventListener('keydown', (event) => {
        if (event.key === 'Enter' || event.key === ' ') {
          event.preventDefault();
          card.click();
        } else if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
          // Move through the list and open each event as you go.
          event.preventDefault();
          const i = cards.indexOf(card) + (event.key === 'ArrowDown' ? 1 : -1);
          const next = cards[i];
          if (!next) return;
          next.focus({ preventScroll: true });
          revealInList(next);
          if (!next.classList.contains('active')) next.click();
        }
      });
      card.addEventListener('click', () => {
        revealInList(card);
        const wasActive = card.classList.contains('active');
        for (const c of cards) {
          c.classList.remove('active');
          c.removeAttribute('aria-current');
        }
        if (!wasActive) {
          card.classList.add('active');
          card.setAttribute('aria-current', 'true');
        }
        renderRight(d);
        renderSummary(d);
        updateEventUrl(d);
      });
    }
    function renderRight(selectedEvent = null) {
      const fmtYMD = d3.utcFormat('%Y.%m.%d');
      const bodyEl = graphWrap.querySelector('.right-body');
      const mobileExtra = window.matchMedia('(max-width: 768px)').matches
        ? 120
        : 0;

      bodyEl.innerHTML = '';

      const seriesnew = deps.seriesForSelectedCountry;

      if (!seriesnew?.length) {
        bodyEl.append(html`<div class="empty">No time series.</div>`);
        return;
      }
      let seriesFiltered = seriesnew;
      if (startDate || endDate) {
        seriesFiltered = seriesnew.filter((d) => {
          if (!d.date) return false;
          return (
            (!startDate || d.date >= startDate) &&
            (!endDate || d.date <= endDate)
          );
        });
      }
      const height = selectedEvent
        ? isMobile
          ? 230
          : CHART.height
        : margin.top +
          margin.bottom +
          baseMinRow +
          9 +
          PX_PADDING +
          mobileExtra;

      let series = seriesFiltered;
      let x0, x1, s, e;
      if (selectedEvent) {
        s = selectedEvent.startDate || selectedEvent.date;
        e =
          selectedEvent.endDate ||
          selectedEvent.startDate ||
          selectedEvent.date;
        // A month of lead-up, two weeks after (as far as the data goes).
        const [first, last] = d3.extent(seriesFiltered, (d) => d.date);
        x0 = new Date(Math.max(s.getTime() - 30 * DAY, Math.min(+first, +s)));
        x1 = new Date(
          Math.min(e.getTime() + 14 * DAY, Math.max(+last, e.getTime() + DAY)),
        );
        const slice = seriesFiltered.filter(
          (d) => d.date >= x0 && d.date <= x1,
        );
        if (slice.length) series = slice;
      }

      const yMax = d3.max(series, (d) => d.rate) || 1;
      const yTop = yMax * 1.06;
      const marks = [];

      // Other detected events inside the window: faint, clickable bands.
      const others = selectedEvent
        ? countryEvents.filter((o) => {
            if (o.__matchKey === selectedEvent.__matchKey) return false;
            const os = o.startDate || o.date;
            const oe = new Date(+(o.endDate || os) + DAY);
            return os && oe > x0 && os < x1;
          })
        : [];
      const otherAt = (date) =>
        others.find((o) => {
          const os = o.startDate || o.date;
          return date >= os && date < new Date(+(o.endDate || os) + DAY);
        });
      if (others.length)
        marks.push(
          Plot.rectY(others, {
            x1: (o) => (o.startDate < x0 ? x0 : o.startDate),
            x2: (o) => {
              const end = new Date(+(o.endDate || o.startDate) + DAY);
              return end > x1 ? x1 : end;
            },
            y1: 0,
            y2: yTop,
            fill: 'currentColor',
            fillOpacity: 0.05,
          }),
        );

      if (selectedEvent) {
        const bandEnd = new Date(+e + DAY);
        const band = `var(--sev-${selectedEvent.impactQuartile ?? 0})`;
        marks.push(
          Plot.rectY([{ s, e: bandEnd }], {
            x1: 's',
            x2: 'e',
            y1: 0,
            y2: yTop,
            fill: band,
            fillOpacity: CHART.bandOpacity,
          }),
        );
      }

      marks.push(
        Plot.frame({ anchor: 'left', strokeOpacity: 0.3 }),
        Plot.ruleY([0], { strokeOpacity: 0.3 }),
        Plot.lineY(series, {
          x: 'date',
          y: 'rate',
          stroke: CHART.line,
          strokeWidth: 2.5,
          strokeLinejoin: 'round',
          strokeLinecap: 'round',
        }),
        Plot.ruleX(
          series,
          Plot.pointerX({
            x: 'date',
            strokeOpacity: 0.2,
            strokeDasharray: '3,3',
          }),
        ),
        Plot.dot(
          series,
          Plot.pointerX({
            x: 'date',
            y: 'rate',
            r: 4.5,
            fill: CHART.line,
            stroke: 'var(--theme-background-alt)',
            strokeWidth: 2,
          }),
        ),
      );
      // Weekly date ticks, or every other week when the chart is narrow.
      const weekTicks = (w) => d3.utcWeek.every(w < 560 ? 2 : 1);
      const chart = resize((chartWidth) =>
        Plot.plot({
          className: 'event-chart',
          width: chartWidth,
          height,
          marginTop: 12,
          marginLeft: 40,
          marginRight: 12,
          marginBottom: 32,
          style: { fontSize: '13px', overflow: 'visible' },
          x: {
            label: null,
            tickSize: 0,
            tickPadding: 8,
            ticks: weekTicks(chartWidth),
            tickFormat: d3.utcFormat('%b %-d'),
            ...(selectedEvent ? { domain: [x0, x1] } : {}),
          },
          y: {
            label: null,
            tickSize: 0,
            tickPadding: 8,
            ticks: 3,
            domain: [0, yTop],
          },
          marks: [
            Plot.gridX({
              ticks: weekTicks(chartWidth),
              strokeOpacity: 0.14,
              strokeDasharray: '3,4',
            }),
            ...marks,
          ],
        }),
      );

      // Custom tooltip, driven by the pointer marks' "input" events.
      const fmtTipDay = d3.utcFormat('%b %-d, %Y');
      const tooltip = html`<div class="chart-tooltip" hidden></div>`;
      bodyEl.append(chart, tooltip);
      bodyEl.oninput = (event) => {
        const svg = event.target.closest?.('svg');
        const d = svg?.value;
        if (!svg || !d || typeof svg.scale !== 'function') {
          tooltip.hidden = true;
          return;
        }
        const other = otherAt(d.date);
        bodyEl.style.cursor = other ? 'pointer' : '';
        tooltip.replaceChildren(
          html`<span class="chart-tooltip-date">${fmtTipDay(d.date)}</span>`,
          html`<strong>${d.rate != null ? d.rate.toFixed(1) : 'N/A'}</strong>`,
          other
            ? html`<span class="chart-tooltip-other">
                ${impactLabels[other.impactQuartile ?? 0]} event. Click to open
              </span>`
            : '',
        );
        const box = svg.getBoundingClientRect();
        const host = bodyEl.getBoundingClientRect();
        const k = box.width / (+svg.getAttribute('width') || box.width);
        const px = box.left - host.left + svg.scale('x').apply(d.date) * k;
        const py = box.top - host.top + svg.scale('y').apply(d.rate) * k;
        tooltip.hidden = false;
        const w = tooltip.offsetWidth;
        const h = tooltip.offsetHeight;
        tooltip.style.left = `${Math.max(0, Math.min(host.width - w, px - w / 2))}px`;
        tooltip.style.top = `${Math.max(0, py - h - 12)}px`;
      };
      bodyEl.onpointerleave = () => {
        tooltip.hidden = true;
        bodyEl.style.cursor = '';
      };
      // As in the main chart: don't let Plot pin the pointer on mouse down.
      bodyEl.addEventListener('pointerdown', stopPin, { capture: true });
      bodyEl.onclick = (event) => {
        const svg = event.target.closest?.('svg');
        const other = svg?.value && otherAt(svg.value.date);
        if (!other) return;
        const card = cards.find(
          (c) => c.__data__.__matchKey === other.__matchKey,
        );
        if (!card) return;
        card.click();
        revealInList(card, { smooth: true });
      };

      const impactLabels = ['Low', 'Moderate', 'High', 'Severe'];
      const level = impactLabels[selectedEvent.impactQuartile ?? 0];
      chartPng.onclick = async (clickEvent) => {
        clickEvent.preventDefault();
        const svg = bodyEl.querySelector('svg');
        if (!svg) return;
        await exportChartPng({
          chart: svg,
          logoUrl,
          title: `${name} — ${selectedEvent.matched ? headline(selectedEvent) : selectedEvent.dateLabel}`,
          meta: [
            ['Country', name],
            ['Date', friendlyRange(selectedEvent)],
            ['Impact score', selectedEvent.title || '—'],
            ['Level', level],
          ],
          notes: selectedEvent.description || '',
          notesLabel: 'Context',
          filename: `cp-cenalert-event-${name.replace(/[^\w-]+/g, '-')}-${
            selectedEvent.startISO ?? fmtYMD(selectedEvent.date)
          }`,
        });
      };
    }

    renderRight(countryEvents.length ? countryEvents[0] : null);
    scroller.append(list);

    // When the list scrolls, fade its bottom edge so a cut-off card reads
    // as "more below" rather than as clipped.
    const updateFade = () =>
      scroller.classList.toggle(
        'more-below',
        scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight > 2,
      );
    scroller.addEventListener('scroll', updateFade, { passive: true });
    new ResizeObserver(updateFade).observe(scroller);

    // Size the list to its cards, but never taller than the chart and
    // event card beside it; past that it scrolls.
    const leftCol = container.querySelector('.left-col');
    const mainCol = container.querySelector('.main-col');
    const wide = window.matchMedia('(min-width: 901px)');
    const fitList = () => {
      leftCol.style.maxHeight = wide.matches
        ? `${mainCol.getBoundingClientRect().height}px`
        : '';
    };
    fitList();
    new ResizeObserver(fitList).observe(mainCol);
    wide.addEventListener('change', fitList);
  }

  function openDetail(
    code,
    name,
    fullseries,
    timeseries,
    countryHasAnyEvents,
    selectedEventKey,
  ) {
    const fmtYMDdots = d3.utcFormat('%Y.%m.%d');
    const startDate = d3.min(timeseries, (d) => d.date);
    const endDate = d3.max(timeseries, (d) => d.date);

    const rawEvents = events.filter(
      (d) => String(d.country).toUpperCase() === code,
    );
    const impacts = rawEvents
      .map((d) => Number(d.impact))
      .filter((n) => Number.isFinite(n))
      .sort(d3.ascending);

    const q1 = d3.quantile(impacts, 0.25) ?? 0;
    const q2 = d3.quantile(impacts, 0.5) ?? 0;
    const q3 = d3.quantile(impacts, 0.75) ?? 0;

    const countryEvents = rawEvents
      .map((d) => {
        const nImpact = Number(d.impact);
        const start = d.startDate ? fmtYMDdots(new Date(d.startDate)) : null;
        const end = d.endDate ? fmtYMDdots(new Date(d.endDate)) : null;
        const dateLabel =
          start && end && start !== end
            ? `${start} - ${end}`
            : start || end || '—';

        // Determine Quartile (0=Low, 1=Moderate, 2=High, 3=Severe)
        let q = 0;
        if (nImpact >= q3) q = 3;
        else if (nImpact >= q2) q = 2;
        else if (nImpact >= q1) q = 1;
        else q = 0;

        return {
          date: new Date(d.peak || d.start),
          dateLabel,
          startISO: d.startDate || null,
          endISO: d.endDate || null,
          startDate: d.startDate ? new Date(d.startDate) : null,
          endDate: d.endDate ? new Date(d.endDate) : null,
          code: 'Impact',
          title: Number.isFinite(nImpact)
            ? formatImpact(nImpact).replace(/,/g, '.')
            : '—',
          who: d.reportedBy || '',
          impact: nImpact,
          impactQuartile: q,
          description: d.description || '',
          eventTitle: titleCase(d.title),
          // The API's own flag: matched to a report by date, even when that
          // report has no title of its own.
          matched: d.labelMatched ?? Boolean(d.title),
          category: d.category,
          cause: d.cause,
          justification: d.justification,
          affectedServices: d.affectedServices,
          sources: d.sources,
          __matchKey: d.startDate
            ? String(d.startDate)
            : d.peak
              ? String(d.peak)
              : dateLabel,
        };
      })
      .filter((d) => {
        const s = d.startDate || d.date;
        const e = d.endDate || d.date;
        if (!s || !e) return false;
        return (!startDate || e >= startDate) && (!endDate || s <= endDate);
      })
      .sort((a, b) => b.date - a.date || a.title.localeCompare(b.title));

    deps.seriesForSelectedCountry = fullseries;
    renderDetail(code, name, countryEvents, countryHasAnyEvents);
    detailSection.hidden = false;

    if (selectedEventKey) {
      const nodes = Array.from(detailSection.querySelectorAll('.node'));
      let targetNode = null;

      for (const n of nodes) {
        const d = d3.select(n).datum();
        if (!d) continue;
        if (d.__matchKey && String(d.__matchKey) === String(selectedEventKey)) {
          targetNode = n;
          break;
        }
        if (d.dateLabel && d.dateLabel === selectedEventKey) {
          targetNode = n;
          break;
        }
      }

      if (targetNode) {
        targetNode.dispatchEvent(new MouseEvent('click', { bubbles: true }));
        // Centre it in the list once the list has its final height.
        requestAnimationFrame(() =>
          requestAnimationFrame(() =>
            revealInList(targetNode, { center: true }),
          ),
        );
      } else {
        const first = detailSection.querySelector('.node');
        if (first)
          first.dispatchEvent(new MouseEvent('click', { bubbles: true }));
      }
    }
  }
  return openDetail;
}
