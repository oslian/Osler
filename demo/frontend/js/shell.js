/* Oslian shell: Home, global view switching, the guided demo and the
 * workflow-transition disclosure. Medication Safety (#view-rx) is rendered by
 * the inline script in templates/index.html; the Synthetic FHIR Stream
 * (#view-stream) by /static/stream/main.js. Nothing crosses between them.
 */
(function () {
  'use strict';

  function el(id) { return document.getElementById(id); }

  function workflowRow(n, title, lead, details, action, label) {
    return '<li class="wrow">' +
      '<span class="k">' + n + '</span>' +
      '<div><h2>' + title + '</h2><p>' + lead + '</p>' +
        '<details class="more"><summary>More details</summary><ul class="wcard-list">' +
          details.map(function (d) { return '<li>' + d + '</li>'; }).join('') +
        '</ul></details></div>' +
      '<button class="btn" type="button" data-shell="' + action + '">' + label + '</button>' +
    '</li>';
  }

  /* Home is static, so it is written once; the 3D body on it is the same figure
   * Monitoring and the drug view draw, unlit, and picking an organ opens
   * Monitoring at that organ. It loads the organ map, never a forecast model. */
  function renderHome() {
    var root = el('view-home');
    if (!root || root.firstChild) return;
    root.innerHTML =
      '<div class="shell"><div class="home"><div class="home-split">' +
        '<div class="home-main">' +
          '<div class="home-lead">' +
            '<h1 class="display">Medication safety rules and organ-by-organ forecasts, on research cases</h1>' +
            '<p class="home-sub">Two separate demonstrations, each with its own cases and engine. Nothing here is a diagnosis or a treatment recommendation.</p>' +
          '</div>' +
          '<ol class="workflow-list">' +
            workflowRow('01', 'Medication Safety',
              'Pick a case and see which drugs fit it and which are held for safety, with each drug\'s FDA label',
              ['Illustrative case scenarios', 'Symbolic medication-safety engine',
               'Drugs from NLM MED-RT and FDA labels', 'Independent of the forecast runtime', 'No automated prescribing'],
              'go-rx', 'Explore medication safety') +
            workflowRow('02', 'Monitoring',
              'Watch a synthetic patient\'s values arrive, organ by organ, with the model\'s forecasts',
              ['Live synthetic FHIR R4 stream, not a hospital connection',
               'Retrospective replay of a deidentified public eICU demo case',
               'Anatomy and clinical-function navigation with a full chart for every signal',
               '42 forecast cells that were frozen and then replicated on external hospital databases',
               'A forecast every 6 hours of stay; points only, no interval; no clinical alerts'],
              'go-stream', 'Open monitoring') +
          '</ol>' +
          '<div class="home-foot">' +
            '<button class="btn primary" type="button" data-shell="start-guided">Start guided demo</button>' +
            '<details class="more"><summary>What the guided demo does</summary>' +
            '<p class="note">Walks both chapters in order: the medication-safety method first, then the synthetic ' +
            'FHIR stream. The change of case and model pathway between them is disclosed and has to be ' +
            'acknowledged. No forecast reaches the medication engine; on request it reads five measured values ' +
            'of the monitored patient and lists them. This page loads no forecast model and opens no stream.</p></details>' +
          '</div>' +
        '</div>' +
        '<figure class="home-body"><div id="homeAnatomy"></div>' +
          '<figcaption>Drag to turn the body; pick an organ to open Monitoring there</figcaption></figure>' +
      '</div></div></div>';
    mountHomeBody();
  }

  function mountHomeBody() {
    var host = el('homeAnatomy');
    var organs = fetch('/api/model/anatomy', { headers: { Accept: 'application/json' } })
      .then(function (r) { if (!r.ok) throw new Error('anatomy ' + r.status); return r.json(); });
    Promise.all([import('/static/js/stream/anatomy.js'), organs])
      .then(function (loaded) { loaded[0].buildAnatomy(host, loaded[1].organs, openOrgan); })
      .catch(function () {
        host.innerHTML = '<p class="note">The 3D body could not be loaded; both workflows above work without it.</p>';
      });
  }

  function openOrgan(organId) {
    setView('stream');
    if (window.OslianStream && window.OslianStream.showOrgan) window.OslianStream.showOrgan(organId);
  }

  function setView(name) {
    document.body.setAttribute('data-view', name);
    Array.prototype.forEach.call(document.querySelectorAll('.nav-view'), function (b) {
      var on = b.getAttribute('data-view') === name;
      b.classList.toggle('active', on);
      b.setAttribute('aria-current', on ? 'true' : 'false');
    });
    if (name === 'stream' && window.OslianStream) window.OslianStream.open();
  }

  var guided = null;
  function startGuided() {
    guided = { chapter: 1 };
    setView('rx');
    if (window.OslerRx && window.OslerRx.runDefaultScenario) window.OslerRx.runDefaultScenario();
    else if (window.OslerRx && window.OslerRx.openCasePicker) window.OslerRx.openCasePicker();
  }

  var returnFocus = null;
  function requestStreamTransition() {
    returnFocus = document.activeElement;
    var scrim = el('transitionScrim');
    if (!scrim) { commitTransition(); return; }
    scrim.setAttribute('data-open', '1');
    var ack = el('transitionAck');
    if (ack) ack.focus();
  }
  function closeTransition(opts) {
    var scrim = el('transitionScrim');
    if (scrim) scrim.setAttribute('data-open', '0');
    if (!(opts && opts.restoreFocus === false) && returnFocus && returnFocus.focus) returnFocus.focus();
    returnFocus = null;
  }
  function commitTransition() {
    closeTransition({ restoreFocus: false });
    if (guided) guided.chapter = 2;
    setView('stream');
  }

  document.addEventListener('click', function (e) {
    var nav = e.target.closest ? e.target.closest('.nav-view') : null;
    if (nav) { setView(nav.getAttribute('data-view')); return; }
    var t = e.target.closest ? e.target.closest('[data-shell]') : null;
    if (!t) return;
    var action = t.getAttribute('data-shell');
    if (action === 'go-rx') setView('rx');
    else if (action === 'go-stream') setView('stream');
    else if (action === 'start-guided') startGuided();
  });
  var ack = el('transitionAck'), cancel = el('transitionCancel'), close = el('transitionClose');
  if (ack) ack.addEventListener('click', commitTransition);
  if (cancel) cancel.addEventListener('click', closeTransition);
  if (close) close.addEventListener('click', closeTransition);
  document.addEventListener('keydown', function (e) {
    if (e.key === 'Escape' && el('transitionScrim') && el('transitionScrim').getAttribute('data-open') === '1') closeTransition();
  });

  renderHome();
  // deep link: #stream[?organ=<id>&run=<run_id>&view=all] opens the stream view directly
  var hash = String(window.location.hash || '');
  if (hash.indexOf('#stream') === 0) setView('stream');
  else if (hash === '#rx') setView('rx');
  else setView('home');

  window.OslianViews = { setView: setView, startGuided: startGuided, requestStreamTransition: requestStreamTransition };
})();
