/* ui.js — page chrome: reveals, pop-up windows, nav state, reading
   progress, scrollytelling, and the hero driver.

   The hero driver draws the forest into a small buffer, watches its own
   frame time and steps quality down, so the page under it scrolls freely. */
(function () {
  "use strict";

  var reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  /* ---------------------------------------------------------- reveal */
  (function reveals() {
    var els = document.querySelectorAll(".reveal");
    if (!els.length) return;
    if (reduced || !("IntersectionObserver" in window)) {
      els.forEach(function (el) { el.classList.add("in"); });
      return;
    }
    var obs = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        if (e.isIntersecting) { e.target.classList.add("in"); obs.unobserve(e.target); }
      });
    }, { rootMargin: "0px 0px -9% 0px", threshold: 0.05 });
    els.forEach(function (el) { obs.observe(el); });
  })();

  /* --------------------------------------------------- pop-up windows
     Any element with data-modal="<id>" opens the block of that id from the
     hidden #defs store: glossary terms and the experiment write-ups alike.
     The block's own nodes MOVE into the dialog and move back on close. A
     copy would leave a chart canvas blank and duplicate its id, so moving
     keeps each chart bound to the code that draws it. */
  (function dialogs() {
    var store = document.getElementById("defs");
    var scrim = document.getElementById("scrim");
    var modal = document.getElementById("modal");
    if (!store || !scrim || !modal) return;
    var body = modal.querySelector(".modal-body");
    var closeBtn = modal.querySelector(".modal-x");
    var root = document.documentElement;
    var FADE_MS = 320;
    var FOCUSABLE = 'button, a[href], summary, input, select, textarea, [tabindex]:not([tabindex="-1"])';

    var shown = null;   /* the store block whose nodes sit in the dialog */
    var trail = [];     /* pop-ups opened beneath the current one */
    var opener = null;  /* where focus returns when the last pop-up closes */
    var hideTimer = 0;

    function isOpen() { return modal.classList.contains("on"); }

    /* the direct child of the store that holds el, or null */
    function blockOf(el) {
      while (el && el.parentNode !== store) el = el.parentNode;
      return el || null;
    }

    function putBack() {
      if (!shown) return;
      while (body.firstChild) shown.appendChild(body.firstChild);
      shown = null;
    }

    function fill(block) {
      if (shown !== block) {
        putBack();
        while (block.firstChild) body.appendChild(block.firstChild);
        shown = block;
      }
      var h = body.querySelector("h2[id], h3[id], h4[id]");
      if (h) modal.setAttribute("aria-labelledby", h.id);
      else modal.removeAttribute("aria-labelledby");
      modal.classList.toggle("wide", block.hasAttribute("data-wide"));
      body.scrollTop = 0;
    }

    /* charts size themselves on resize; tell them their canvas moved */
    function repaint() { window.dispatchEvent(new Event("resize")); }

    /* the rest of the page goes inert, so focus and screen readers stay
       inside the dialog */
    function setInert(on) {
      [].forEach.call(document.body.children, function (el) {
        if (el === modal || el === scrim || el.tagName === "SCRIPT") return;
        if (on) el.setAttribute("inert", ""); else el.removeAttribute("inert");
      });
    }

    function open(id, from) {
      var block = document.getElementById(id);
      if (!block || block.parentNode !== store) return false;
      clearTimeout(hideTimer);
      if (isOpen() && shown && shown !== block) {
        trail.push({ block: shown, from: from, top: body.scrollTop });
      } else if (!isOpen()) {
        trail = [];
        opener = from || document.querySelector('[data-modal="' + id + '"]');
      }
      fill(block);
      scrim.hidden = false; modal.hidden = false;
      root.style.overflow = "hidden";
      setInert(true);
      repaint();
      requestAnimationFrame(function () {
        scrim.classList.add("on"); modal.classList.add("on");
        closeBtn.focus({ preventScroll: true });
      });
      return true;
    }

    function closeAll(keepScroll) {
      trail = [];
      scrim.classList.remove("on"); modal.classList.remove("on");
      root.style.overflow = "";
      setInert(false);
      var to = opener; opener = null;
      if (to && to.focus && document.contains(to)) to.focus({ preventScroll: !!keepScroll });
      hideTimer = setTimeout(function () {
        scrim.hidden = true; modal.hidden = true; putBack();
      }, reduced ? 0 : FADE_MS);
    }

    /* Esc and the close button step back one pop-up; the last one closes */
    function back() {
      if (!trail.length) { closeAll(false); return; }
      var prev = trail.pop();
      fill(prev.block);
      body.scrollTop = prev.top;
      repaint();
      if (prev.from && prev.from.focus && body.contains(prev.from)) {
        prev.from.focus({ preventScroll: true });
      } else {
        closeBtn.focus({ preventScroll: true });
      }
    }

    document.addEventListener("click", function (e) {
      var t = e.target.closest && e.target.closest("[data-modal]");
      if (t) {
        if (open(t.getAttribute("data-modal"), t)) e.preventDefault();
        return;
      }
      /* a link to a place on this page closes the dialog and is followed */
      var a = e.target.closest && e.target.closest('a[href^="#"]');
      if (a && modal.contains(a) && isOpen()) closeAll(true);
    });
    scrim.addEventListener("click", function () { closeAll(false); });
    closeBtn.addEventListener("click", back);

    document.addEventListener("keydown", function (e) {
      if (!isOpen()) return;
      if (e.key === "Escape") { e.preventDefault(); back(); return; }
      if (e.key !== "Tab") return;
      /* keep tab focus inside the dialog */
      var f = [].filter.call(modal.querySelectorAll(FOCUSABLE), function (n) {
        return n === closeBtn || n.offsetParent !== null;
      });
      if (!f.length) return;
      var first = f[0], last = f[f.length - 1], at = document.activeElement;
      if (!modal.contains(at)) { e.preventDefault(); first.focus(); }
      else if (e.shiftKey && at === first) { e.preventDefault(); last.focus(); }
      else if (!e.shiftKey && at === last) { e.preventDefault(); first.focus(); }
    });

    /* A #hash that names something inside a pop-up opens that pop-up; one
       that names something inside a closed drop-down opens the drop-down. */
    function route() {
      var id;
      try { id = decodeURIComponent(location.hash.slice(1)); } catch (err) { return; }
      if (!id) return;
      var el = document.getElementById(id);
      if (!el) return;
      var block = blockOf(el);
      if (block) {
        open(block.id, null);
        if (el !== block) {
          requestAnimationFrame(function () {
            body.scrollTop += el.getBoundingClientRect().top - body.getBoundingClientRect().top - 18;
          });
        }
        return;
      }
      var opened = false;
      for (var d = el; d && d !== document.body; d = d.parentNode) {
        if (d.tagName === "DETAILS" && !d.open) { d.open = true; opened = true; }
      }
      if (opened) el.scrollIntoView();
    }
    route();
    addEventListener("hashchange", route);
  })();

  /* a chart inside a drop-down has no width until the drop-down opens */
  document.addEventListener("toggle", function (e) {
    var d = e.target;
    if (d.open && d.querySelector && d.querySelector("canvas")) {
      window.dispatchEvent(new Event("resize"));
    }
  }, true);

  /* --------------------------------------- nav state + read progress */
  (function chrome() {
    var nav = document.querySelector(".nav");
    var bar = document.querySelector(".progress");
    var links = [].slice.call(document.querySelectorAll(".nav-links a[href^='#']"));
    var targets = links.map(function (a) {
      return document.querySelector(a.getAttribute("href"));
    });
    var ticking = false, shownBest = -2;

    /* Every read comes before the first write. A read that follows a write
       makes the browser lay the whole page out on the spot, which cost up to
       45 ms a frame on this long page. */
    function frame() {
      ticking = false;
      var y = window.scrollY || window.pageYOffset;
      var h = document.documentElement.scrollHeight - window.innerHeight;
      var best = -1, bestTop = -Infinity;
      for (var i = 0; i < targets.length; i++) {
        if (!targets[i]) continue;
        var top = targets[i].getBoundingClientRect().top - 140;
        if (top <= 0 && top > bestTop) { bestTop = top; best = i; }
      }

      if (nav) nav.classList.toggle("solid", y > 90);
      if (bar) bar.style.transform = "scaleX(" + (h > 0 ? Math.min(1, y / h) : 0) + ")";
      if (best !== shownBest) {
        shownBest = best;
        links.forEach(function (a, i) { a.classList.toggle("on", i === best); });
      }
    }
    addEventListener("scroll", function () {
      if (!ticking) { ticking = true; requestAnimationFrame(frame); }
    }, { passive: true });
    addEventListener("resize", frame, { passive: true });
    frame();
  })();

  /* ------------------------------------------------ scrollytelling */
  (function scrolly() {
    var steps = [].slice.call(document.querySelectorAll("[data-step]"));
    if (!steps.length) return;
    var onStep = function (i) {
      steps.forEach(function (s, j) {
        s.querySelector(".stepcard").classList.toggle("on", j === i);
      });
      if (window.bcfScrollyStep) window.bcfScrollyStep(i);
    };
    if (reduced || !("IntersectionObserver" in window)) {
      steps.forEach(function (s) { s.querySelector(".stepcard").classList.add("on"); });
      if (window.bcfScrollyStep) window.bcfScrollyStep(steps.length - 1);
      return;
    }
    var obs = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        if (e.isIntersecting) onStep(steps.indexOf(e.target));
      });
    }, { rootMargin: "-45% 0px -45% 0px", threshold: 0 });
    steps.forEach(function (s) { obs.observe(s); });
    onStep(0);
  })();

  /* ------------------------------------------------- the hero forest */
  (function hero() {
    var canvas = document.getElementById("forestGL");
    var host = document.getElementById("hero");
    if (!canvas || !host || typeof window.initForest !== "function") return;

    /* The shader's cost grows with the number of pixels it fills, and the GPU
       that draws it is the same one that scrolls the page. Filling the hero at
       near screen resolution took 50 ms a frame on a fanless laptop and held
       the whole page at 20 frames a second while the hero was in view.
       The scene is fog and soft light, so it is drawn into a small buffer and
       the browser stretches it. PIXEL_BUDGETS caps that buffer; the driver
       starts at the first entry and steps down if frames arrive late. */
    var PIXEL_BUDGETS = [620000, 400000, 250000];
    var MAX_SCALE = 0.88;
    var CALIBRATION_FRAMES = 14;   /* frames timed with nothing drawn */
    var WARMUP_FRAMES = 40;        /* frames ignored after each change */
    var WINDOW_FRAMES = 48;        /* frames per verdict */
    var LATE_SHARE = 0.3;          /* share of late frames that counts as slow */

    var lowPower = navigator.hardwareConcurrency && navigator.hardwareConcurrency <= 4;
    var level = (lowPower || innerWidth < 720) ? 1 : 0;
    var steps = lowPower ? 12 : (innerWidth < 720 ? 13 : 16);

    function scaleFor(budget) {
      var dpr = Math.min(window.devicePixelRatio || 1, 1.6);
      var full = canvas.clientWidth * dpr * canvas.clientHeight * dpr;
      return Math.min(MAX_SCALE, Math.sqrt(budget / Math.max(1, full)));
    }

    function start() {
      var forest = window.initForest(canvas, { scale: scaleFor(PIXEL_BUDGETS[level]), steps: steps });
      if (!forest) return;                     /* poster image stays */

      /* reduced motion still gets the scene, just held still */
      if (reduced) {
        forest.render(6.2);
        canvas.classList.add("on");
        return;
      }

      var t0 = performance.now(), visible = true, stopped = false, raf = 0;
      var walkTarget = 0, parTarget = [0, 0];
      var lastT = t0, base = 0, calib = [], seen = 0, late = 0, skip = WARMUP_FRAMES;

      var io = new IntersectionObserver(function (e) {
        visible = e[0].isIntersecting;
        if (visible && !raf && !stopped) { lastT = performance.now(); raf = requestAnimationFrame(loop); }
      }, { threshold: 0.01 });
      io.observe(host);

      addEventListener("resize", function () {
        if (!stopped) forest.setScale(scaleFor(PIXEL_BUDGETS[level]));
      }, { passive: true });

      if (matchMedia("(hover: hover)").matches) {
        addEventListener("pointermove", function (e) {
          parTarget[0] = (e.clientX / innerWidth) * 2 - 1;
          parTarget[1] = (e.clientY / innerHeight) * 2 - 1;
        }, { passive: true });
      }

      /* A late frame is judged against this screen's own rhythm, measured
         before anything is drawn, so a 120 Hz screen and a browser that
         holds every page at 30 frames a second are both read correctly. */
      function stepDown() {
        seen = 0; late = 0; skip = WARMUP_FRAMES;
        if (level + 1 < PIXEL_BUDGETS.length) {
          level++;
          forest.steps = Math.max(11, forest.steps - 2);
          forest.setScale(scaleFor(PIXEL_BUDGETS[level]));
          return;
        }
        /* still slow at the smallest buffer: leave the still image */
        stopped = true;
        canvas.classList.remove("on");
        io.disconnect();
      }

      /* The camera drifts slowly and the fog is soft, so 30 fps is
         indistinguishable from 60 here and halves the GPU load. */
      var FRAME_MS = 1000 / 30, acc = 0;

      function loop(now) {
        raf = 0;
        if (!visible || stopped) return;
        var dt = now - lastT; lastT = now;

        if (calib) {                            /* timing the idle rhythm */
          calib.push(dt);
          if (calib.length >= CALIBRATION_FRAMES) {
            calib.sort(function (a, b) { return a - b; });
            base = calib[calib.length >> 1];
            calib = null;
            forest.render(0);                   /* one frame before the fade */
            canvas.classList.add("on");
            t0 = now;
          }
          raf = requestAnimationFrame(loop);
          return;
        }

        if (skip > 0) { skip--; }
        else {
          seen++;
          if (dt > base * 1.45 + 2) late++;
          if (seen >= WINDOW_FRAMES) {
            if (late / seen > LATE_SHARE) { stepDown(); if (stopped) return; }
            else { seen = 0; late = 0; }
          }
        }

        acc += dt;
        if (acc < FRAME_MS) { raf = requestAnimationFrame(loop); return; }
        acc = Math.min(acc - FRAME_MS, FRAME_MS);

        /* scrolling walks the camera forward down the path; read here, where
           the loop already runs only while the hero is on screen */
        walkTarget = (window.scrollY || 0) * 0.0085;
        forest.walk += (walkTarget - forest.walk) * 0.06;
        forest.par[0] += (parTarget[0] - forest.par[0]) * 0.045;
        forest.par[1] += (parTarget[1] - forest.par[1]) * 0.045;
        forest.render((now - t0) / 1000);
        raf = requestAnimationFrame(loop);
      }

      lastT = performance.now();
      raf = requestAnimationFrame(loop);
    }

    /* The poster is already on screen. The shader is compiled only once the
       page has loaded and the browser is idle, so opening the page and the
       first scroll never wait for it. */
    function whenIdle() {
      if ("requestIdleCallback" in window) requestIdleCallback(start, { timeout: 1500 });
      else setTimeout(start, 300);
    }
    if (document.readyState === "complete") whenIdle();
    else addEventListener("load", whenIdle, { once: true });
  })();

  /* ------------------------------------- copy-to-clipboard on <pre> */
  document.querySelectorAll("pre[data-copy]").forEach(function (pre) {
    pre.addEventListener("click", function () {
      var txt = pre.textContent;
      if (navigator.clipboard) navigator.clipboard.writeText(txt);
      var was = pre.dataset.copy;
      pre.dataset.copy = "copied";
      setTimeout(function () { pre.dataset.copy = was; }, 1400);
    });
  });
})();
