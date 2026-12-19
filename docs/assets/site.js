/* moononnx site: finishing (theme) tray, language, and the reading guards. */
(() => {
  const root = document.documentElement;
  const store = {
    get(key) {
      try { return sessionStorage.getItem(key); } catch { return null; }
    },
    set(key, value) {
      try { sessionStorage.setItem(key, value); } catch { /* storage may be blocked */ }
    },
  };

  /* ————— easter egg: 15% of visits wear the faceted-die mark instead ————— */
  const EGG_KEY = "moononnx:egg";
  let egg = store.get(EGG_KEY);
  if (egg == null) {
    egg = Math.random() < 0.15 ? "1" : "0";
    store.set(EGG_KEY, egg);
  }
  if (egg === "1") {
    document.querySelectorAll(".brand img, .foot-id img").forEach((img) => {
      const src = img.getAttribute("src") || "";
      if (src.endsWith("assets/logo.svg")) img.setAttribute("src", src.replace(/logo\.svg$/, "logo-egg.svg"));
    });
  }

  /* ————— language: static English first, first visit follows the browser ————— */
  const LANG_KEY = "moononnx:lang";
  const browserLang = () => {
    const raw = (navigator.languages && navigator.languages[0]) || navigator.language || "en";
    return /^zh/i.test(raw) ? "zh" : "en";
  };
  let lang = store.get(LANG_KEY) || browserLang();
  const langHooks = [];
  const labels = {
    title: { en: "", zh: "" },
  };
  const localText = (en, zh) => (lang === "zh" ? zh : en);

  function applyLang() {
    root.lang = lang === "zh" ? "zh-CN" : "en";
    document.querySelectorAll("[data-en]").forEach((el) => {
      const next = lang === "zh" ? (el.getAttribute("data-zh") || el.getAttribute("data-en")) : el.getAttribute("data-en");
      if (next != null && el.innerHTML !== next) el.innerHTML = next;
    });
    document.querySelectorAll("[data-en-aria]").forEach((el) => {
      const next = lang === "zh" ? (el.getAttribute("data-zh-aria") || el.getAttribute("data-en-aria")) : el.getAttribute("data-en-aria");
      if (next != null) el.setAttribute("aria-label", next);
    });
    document.querySelectorAll("[data-en-title]").forEach((el) => {
      const next = lang === "zh" ? (el.getAttribute("data-zh-title") || el.getAttribute("data-en-title")) : el.getAttribute("data-en-title");
      if (next != null) el.setAttribute("title", next);
    });
    document.querySelectorAll("[data-en-ph]").forEach((el) => {
      const next = lang === "zh" ? (el.getAttribute("data-zh-ph") || el.getAttribute("data-en-ph")) : el.getAttribute("data-en-ph");
      if (next != null) el.setAttribute("placeholder", next);
    });
    if (document.body) {
      const enT = document.body.getAttribute("data-title-en");
      const zhT = document.body.getAttribute("data-title-zh");
      if (enT) document.title = lang === "zh" && zhT ? zhT : enT;
    }
    document.querySelectorAll("[data-lang-toggle]").forEach((btn) => {
      btn.textContent = lang === "zh" ? "EN" : "中文";
      btn.setAttribute("aria-label", localText("Switch language to Chinese", "切换语言为英文"));
    });
    langHooks.forEach((fn) => { try { fn(lang); } catch (err) { console.error(err); } });
  if (typeof labelRail === "function") labelRail();
  }
  document.querySelectorAll("[data-lang-toggle]").forEach((btn) => {
    btn.addEventListener("click", () => {
      lang = lang === "zh" ? "en" : "zh";
      store.set(LANG_KEY, lang);
      applyLang();
    });
  });

  /* ————— finishing tray: auto / ivory / noir / scheduled + timezone ————— */
  const FINISH_KEY = "moononnx:finish";
  const TZ_KEY = "moononnx:tz";
  const darkQuery = window.matchMedia("(prefers-color-scheme: dark)");
  let finish = store.get(FINISH_KEY) || "system";
  let timezone = store.get(TZ_KEY) || Intl.DateTimeFormat().resolvedOptions().timeZone || "UTC";
  const finishNames = {
    system: ["Auto", "自动"],
    light: ["Ivory", "象牙"],
    dark: ["Noir", "黑漆"],
    scheduled: ["Timed", "定时"],
  };
  function scheduledIsDay() {
    try {
      const hour = Number(new Intl.DateTimeFormat("en-GB", { timeZone: timezone, hour: "2-digit", hour12: false }).format(new Date()));
      return hour >= 7 && hour < 19;
    } catch {
      const h = new Date().getHours();
      return h >= 7 && h < 19;
    }
  }
  function resolveFinish() {
    if (finish === "light" || finish === "dark") return finish;
    if (finish === "scheduled") return scheduledIsDay() ? "light" : "dark";
    return darkQuery.matches ? "dark" : "light";
  }
  function applyFinish() {
    root.dataset.theme = resolveFinish();
    root.dataset.finish = finish;
    document.querySelectorAll("[data-finish-opt]").forEach((btn) => {
      const on = btn.getAttribute("data-finish-opt") === finish;
      btn.classList.toggle("on", on);
      btn.setAttribute("aria-pressed", on ? "true" : "false");
    });
    document.querySelectorAll("[data-finish-label]").forEach((el) => {
      el.textContent = localText(finishNames[finish][0], finishNames[finish][1]);
    });
    const tzSelect = document.getElementById("finish-tz");
    if (tzSelect) tzSelect.value = timezone;
  }
  const finishBtn = document.getElementById("finish-trigger");
  const finishPop = document.getElementById("finish-pop");
  function setPop(open) {
    if (!finishBtn || !finishPop) return;
    finishPop.hidden = !open;
    finishBtn.setAttribute("aria-expanded", open ? "true" : "false");
  }
  if (finishBtn && finishPop) {
    finishBtn.addEventListener("click", (event) => {
      event.stopPropagation();
      setPop(finishPop.hidden);
    });
    finishPop.addEventListener("click", (event) => event.stopPropagation());
    document.addEventListener("click", () => setPop(false));
    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape") {
        setPop(false);
        finishBtn.focus();
      }
    });
  }
  document.querySelectorAll("[data-finish-opt]").forEach((btn) => {
    btn.addEventListener("click", () => {
      finish = btn.getAttribute("data-finish-opt");
      store.set(FINISH_KEY, finish);
      applyFinish();
    });
  });
  const tzSelect = document.getElementById("finish-tz");
  if (tzSelect) {
    const zones = typeof Intl.supportedValuesOf === "function"
      ? Intl.supportedValuesOf("timeZone")
      : ["UTC", "Asia/Shanghai", "Asia/Tokyo", "Europe/London", "Europe/Paris", "America/New_York", "America/Los_Angeles"];
    const list = zones.includes("UTC") ? zones : ["UTC", ...zones];
    if (!list.includes(timezone)) list.unshift(timezone);
    const options = list.map((zone) => {
      const option = document.createElement("option");
      option.value = zone;
      option.textContent = zone.replace(/_/g, " ");
      return option;
    });
    tzSelect.replaceChildren(...options);
    tzSelect.value = timezone;
    tzSelect.addEventListener("change", () => {
      timezone = tzSelect.value;
      store.set(TZ_KEY, timezone);
      applyFinish();
    });
  }
  if (darkQuery.addEventListener) darkQuery.addEventListener("change", applyFinish);
  setInterval(() => { if (finish === "scheduled") applyFinish(); }, 30000);

  /* ————— no selection, no dragging, Ctrl/Cmd+A only inside code or fields ————— */
  document.addEventListener("dragstart", (event) => {
    const target = event.target;
    if (target && target.closest && target.closest("img, svg, canvas, a")) event.preventDefault();
  });
  let lastPre = null;
  document.addEventListener("pointerdown", (event) => {
    const target = event.target;
    lastPre = target && target.closest ? target.closest("pre") : null;
  }, true);
  document.addEventListener("keydown", (event) => {
    if (!(event.ctrlKey || event.metaKey) || event.altKey) return;
    if (event.key.toLowerCase() !== "a") return;
    const target = event.target;
    if (target && target.closest && target.closest("input, textarea")) return;
    event.preventDefault();
    const selection = window.getSelection();
    const focusNode = selection && selection.anchorNode;
    const anchorEl = focusNode ? (focusNode.nodeType === 1 ? focusNode : focusNode.parentElement) : null;
    const anchorPre = anchorEl && anchorEl.closest ? anchorEl.closest("pre") : null;
    const pre = (target && target.closest ? target.closest("pre") : null) || anchorPre || lastPre;
    if (pre) {
      lastPre = pre;
      const range = document.createRange();
      range.selectNodeContents(pre);
      if (selection) { selection.removeAllRanges(); selection.addRange(range); }
    }
  });

  /* ————— reading positions for the manual and API rails ————— */
  const railLinks = new Map(
    [...document.querySelectorAll(".itinerary a[href^='#']")].map((link) => [link.getAttribute("href").slice(1), link])
  );
  const chapters = [...document.querySelectorAll(".chapter[id]")].filter((ch) => railLinks.has(ch.id));
  function markChapter() {
    if (!chapters.length) return;
    let current = chapters[0];
    for (const chapter of chapters) {
      if (chapter.getBoundingClientRect().top <= 130) current = chapter;
    }
    for (const [id, link] of railLinks) {
      if (id === current.id) link.setAttribute("aria-current", "true");
      else link.removeAttribute("aria-current");
    }
  }
  if (chapters.length) {
    addEventListener("scroll", markChapter, { passive: true });
    addEventListener("resize", markChapter);
  }

  /* ————— the brass rail is the page scrollbar: draggable, keyboardable ————— */
  const rail = document.createElement("div");
  rail.className = "rail";
  rail.id = "rail";
  rail.tabIndex = 0;
  rail.setAttribute("role", "scrollbar");
  rail.setAttribute("aria-orientation", "vertical");
  rail.setAttribute("aria-controls", "main");
  rail.setAttribute("aria-valuemin", "0");
  rail.setAttribute("aria-valuemax", "100");
  rail.setAttribute("aria-valuenow", "0");
  const railScale = document.createElement("div");
  railScale.className = "rail-scale";
  railScale.setAttribute("aria-hidden", "true");
  const railPad = document.createElement("div");
  railPad.className = "rail-pad";
  railPad.setAttribute("aria-hidden", "true");
  rail.append(railScale, railPad);
  document.body.appendChild(rail);
  const calm = window.matchMedia("(prefers-reduced-motion: reduce)");
  const railMax = () => Math.max(0, document.documentElement.scrollHeight - window.innerHeight);
  function railShare() {
    const max = railMax();
    return max > 0 ? Math.min(1, Math.max(0, window.scrollY / max)) : 0;
  }
  function railGeometry() {
    const inset = 10;
    const height = Math.max(34, Math.min(96, Math.round((innerHeight / Math.max(1, document.documentElement.scrollHeight)) * (innerHeight - inset * 2))));
    railPad.style.height = height + "px";
    return { inset, height, travel: Math.max(0, innerHeight - height - inset * 2) };
  }
  let railQueued = false;
  function paintRail() {
    const geo = railGeometry();
    const share = railShare();
    railPad.style.transform = `translateY(${(geo.inset + share * geo.travel).toFixed(1)}px)`;
    const percent = Math.round(share * 100);
    rail.setAttribute("aria-valuenow", String(percent));
    rail.setAttribute("aria-valuetext", `${percent}%`);
  }
  function queueRail() {
    if (railQueued) return;
    railQueued = true;
    requestAnimationFrame(() => { railQueued = false; paintRail(); });
  }
  addEventListener("scroll", queueRail, { passive: true });
  addEventListener("resize", paintRail);
  let grab = 0;
  let dragging = false;
  function scrollToShare(share, smooth) {
    window.scrollTo({ top: Math.min(1, Math.max(0, share)) * railMax(), behavior: smooth && !calm.matches ? "smooth" : "auto" });
  }
  function shareFromPointer(clientY) {
    const geo = railGeometry();
    const y = clientY - rail.getBoundingClientRect().top;
    const offset = y - geo.inset - grab;
    return geo.travel > 0 ? Math.min(1, Math.max(0, offset / geo.travel)) : 0;
  }
  rail.addEventListener("pointerdown", (event) => {
    if (event.pointerType === "mouse" && event.button !== 0) return;
    const geo = railGeometry();
    const y = event.clientY - rail.getBoundingClientRect().top;
    const top = geo.inset + railShare() * geo.travel;
    grab = y >= top && y <= top + geo.height ? y - top : geo.height / 2;
    dragging = true;
    rail.classList.add("is-dragging");
    scrollToShare(shareFromPointer(event.clientY), false);
    paintRail();
    try { rail.setPointerCapture(event.pointerId); } catch (err) { /* ignore */ }
    event.preventDefault();
  });
  rail.addEventListener("pointermove", (event) => {
    if (!dragging) return;
    scrollToShare(shareFromPointer(event.clientY), false);
    paintRail();
  });
  const stopDrag = (event) => {
    if (!dragging) return;
    dragging = false;
    rail.classList.remove("is-dragging");
    try { rail.releasePointerCapture(event.pointerId); } catch (err) { /* ignore */ }
  };
  rail.addEventListener("pointerup", stopDrag);
  rail.addEventListener("pointercancel", stopDrag);
  rail.addEventListener("keydown", (event) => {
    const keys = { ArrowDown: 48, ArrowUp: -48, PageDown: innerHeight * 0.88, PageUp: -innerHeight * 0.88 };
    if (event.key === "Home") { event.preventDefault(); scrollToShare(0, true); return; }
    if (event.key === "End") { event.preventDefault(); scrollToShare(1, true); return; }
    if (event.key in keys) {
      event.preventDefault();
      window.scrollBy({ top: keys[event.key], behavior: calm.matches ? "auto" : "smooth" });
    }
  });
  function labelRail() {
    rail.setAttribute("aria-label", localText("Page scroll", "页面滚动"));
  }

  window.MoonSite = {
    get lang() { return lang; },
    t(en, zh) { return lang === "zh" ? zh : en; },
    onLang(fn) { langHooks.push(fn); },
    applyLang,
    applyFinish,
  };

  applyFinish();
  applyLang();
  labelRail();
  paintRail();
  markChapter();
})();
