/*
 * The icons a view names (`ICONS` of models/nlu/tools/views.py, the same names) : constant drawings, never content.
 * A part has the class of its color (styles.css) : a sun behind a cloud keeps both.
 */
var CLOUD = "M7 18h10a4 4 0 0 0 .6-7.95A6 6 0 0 0 6.2 11.1 3.5 3.5 0 0 0 7 18z";
var HIGH_CLOUD = "M7 14.5h10a4 4 0 0 0 .6-7.95A6 6 0 0 0 6.2 7.6 3.5 3.5 0 0 0 7 14.5z";

function part(color, path) { return '<path class="icon__' + color + '" d="' + path + '"/>'; }

var DRAWINGS = {
  sun: part("sun", "M12 8a4 4 0 1 0 0 8 4 4 0 0 0 0-8zM12 2.5v2M12 19.5v2M2.5 12h2M19.5 12h2M5.3 5.3l1.4 1.4M17.3 17.3l1.4 1.4M5.3 18.7l1.4-1.4M17.3 6.7l1.4-1.4"),
  moon: part("sun", "M20 14.2A8.2 8.2 0 0 1 9.8 4 8.2 8.2 0 1 0 20 14.2z"),
  partly: part("sun", "M8 3v1.5M2.8 8.2h1.5M4.3 4.5l1.1 1.1M11.7 4.5l-1.1 1.1M5 10.5a3.4 3.4 0 0 1 5.6-3.7")
    + part("cloud", "M9 20h8.5a3.6 3.6 0 0 0 .5-7.15A5.4 5.4 0 0 0 7.8 13.8 3.15 3.15 0 0 0 9 20z"),
  cloud: part("cloud", CLOUD),
  fog: part("cloud", HIGH_CLOUD + "M5 18h14M8 21.3h8"),
  drizzle: part("cloud", HIGH_CLOUD) + part("water", "M9 18v1.2M15 18v1.2M12 20.3v1.2"),
  rain: part("cloud", HIGH_CLOUD) + part("water", "M8.6 17.5l-1.3 3.6M12.9 17.5l-1.3 3.6M17.2 17.5l-1.3 3.6"),
  snow: part("cloud", HIGH_CLOUD) + part("water", "M8 18.2h.01M8 21.3h.01M12 19.8h.01M16 18.2h.01M16 21.3h.01"),
  storm: part("cloud", HIGH_CLOUD) + part("sun", "M13 14.5l-3 4h3.6l-2.4 3.7"),
  wind: part("cloud", "M3 9h10.5a2.75 2.75 0 1 0-2.7-3.3M3 13h15a2.75 2.75 0 1 1-2.7 3.3M3 17h7.5a2.2 2.2 0 1 1-2.1 2.7"),
  drop: part("water", "M12 3.2s6 6.3 6 10.8a6 6 0 0 1-12 0c0-4.5 6-10.8 6-10.8z"),
  temperature: part("line", "M14 14.2V5a2 2 0 1 0-4 0v9.2a4 4 0 1 0 4 0zM12 9v8"),
  clock: part("line", "M12 3.5a8.5 8.5 0 1 0 0 17 8.5 8.5 0 0 0 0-17zM12 7.5V12l3 2"),
  calendar: part("line", "M5 5.5h14a1 1 0 0 1 1 1V19a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V6.5a1 1 0 0 1 1-1zM4 10h16M8 3.5v4M16 3.5v4"),
  place: part("line", "M12 21s7-6.2 7-11.5a7 7 0 0 0-14 0C5 14.8 12 21 12 21zM12 7.2a2.4 2.4 0 1 0 0 4.8 2.4 2.4 0 0 0 0-4.8z"),
  star: part("sun", "M12 3.5l2.6 5.4 5.9.8-4.3 4.1 1 5.9L12 16.9l-5.2 2.8 1-5.9L3.5 9.7l5.9-.8z"),
  check: part("ok", "M5 12.5l4.5 4.5L19 7.5"),
  alert: part("sun", "M12 4L2.8 19.5h18.4zM12 10v4.5M12 17h.01"),
  info: part("line", "M12 3.5a8.5 8.5 0 1 0 0 17 8.5 8.5 0 0 0 0-17zM12 11v5M12 8h.01")
};

/* The icon `name`, told by `alt` to who does not see it (null : an unknown name, or none). */
export function iconNode(name, alt) {
  if (!Object.prototype.hasOwnProperty.call(DRAWINGS, name)) return null;
  var node = document.createElement("span");
  node.className = "icon";
  node.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true">' + DRAWINGS[name] + "</svg>";
  if (alt) {
    node.setAttribute("role", "img");
    node.setAttribute("aria-label", alt);
    node.title = alt;
  }
  return node;
}
