"use strict";
// Exercise actual renderer events in isolation, without a browser or network.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const source = fs.readFileSync(process.argv[2], "utf8");
const start = source.indexOf("function svgChart(");
const end = source.indexOf('\nel("provenance")', start);
assert(start >= 0 && end > start);
class Element {
  constructor(tag) {
    this.tag = tag;
    this.children = [];
    this.attributes = {};
    this.events = {};
    this.style = {};
    this.offsetWidth = 220;
    this.offsetHeight = 100;
  }
  setAttribute(key, value) {
    this.attributes[key] = value;
  }
  addEventListener(key, handler) {
    this.events[key] = handler;
  }
  append(child) {
    this.children.push(child);
  }
  replaceChildren(...children) {
    this.children = children;
  }
  getBoundingClientRect() {
    return { left: 100, top: 100, width: 10, height: 10 };
  }
}
const container = new Element("div");
const context = {
  document: {
    createElement: (tag) => new Element(tag),
    createElementNS: (_, tag) => new Element(tag),
  },
  window: { innerWidth: 320, innerHeight: 240 },
  el: () => container,
};
vm.createContext(context);
vm.runInContext(source.slice(start, end), context);
const point = {
  x: 0.967791588105292,
  y: 0.9355877616747182,
  n: 621,
  tip: "Правильно 581 із 621\n<script>text</script>",
};
for (const bars of [false, true]) {
  context.svgChart(
    "chart",
    [point, { x: null, y: null }],
    "Впевненість",
    "Правильність",
    0,
    0,
    false,
    bars,
  );
  const [svg, tooltip] = container.children;
  const mark = svg.children.find((n) => n.attributes.tabindex === "0");
  assert(mark);
  assert.equal(tooltip.hidden, true);
  mark.events.pointerenter({ clientX: 319, clientY: 239 });
  assert.equal(tooltip.hidden, false);
  for (const text of [
    "0.967791588105292",
    "0.9355877616747182",
    "581 із 621",
    "<script>text</script>",
  ])
    assert(tooltip.textContent.includes(text));
  assert.equal(tooltip.children.length, 0);
  assert(parseFloat(tooltip.style.left) + tooltip.offsetWidth <= 312);
  assert(parseFloat(tooltip.style.top) + tooltip.offsetHeight <= 232);
  mark.events.pointermove({ clientX: 0, clientY: 0 });
  assert.equal(tooltip.style.left, "12px");
  mark.events.pointerleave();
  assert.equal(tooltip.hidden, true);
  mark.events.focus();
  assert.equal(tooltip.hidden, false);
  mark.events.keydown({ key: "Escape" });
  assert.equal(tooltip.hidden, true);
  mark.events.click({ clientX: 50, clientY: 50 });
  assert.equal(tooltip.hidden, false);
  mark.events.blur();
  assert.equal(tooltip.hidden, true);
  mark.events.pointerenter({ clientX: 50, clientY: 50 });
  svg.events.pointerleave();
  assert.equal(tooltip.hidden, true);
  context.svgChart("chart", [], "x", "y");
  assert(!container.children.includes(tooltip));
  assert.equal(container.children[1].hidden, true);
}
console.log("Tooltip event and exact-value checks passed");
