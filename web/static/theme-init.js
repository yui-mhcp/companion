/*
 * Pre-paint preferences. Loaded synchronously in <head> (after config.js, which gives the storage
 * prefix) so the first paint already carries the right theme and text size (no flash). The
 * interactive controls are in the menu (js/main.js).
 *   - theme : the stored choice, else dark (the default of the app, whatever the system says) ;
 *   - text size : the stored scale of the base font size (1 = the default, already enlarged).
 *
 * `window.applyTheme(theme)` is the single place where a theme is applied (here, then by the menu) :
 *   - `data-theme`, which selects the tokens of styles.css ;
 *   - the `color-scheme` meta, narrowed to that theme alone : the document then declares one scheme,
 *     the one the native controls — and the on-screen keyboard of iPadOS — can follow ;
 *   - the `theme-color` meta (the browser chrome, the status bar of the installed app) : the
 *     background of the theme, otherwise the default of the deployment stays until a toggle.
 * The stylesheet is loaded before this script, which waits for it : its tokens are readable here.
 */
(function () {
  var root = document.documentElement;

  window.applyTheme = function (theme) {
    root.setAttribute("data-theme", theme);
    var scheme = document.querySelector('meta[name="color-scheme"]');
    if (scheme) scheme.setAttribute("content", theme);
    var chrome = document.querySelector('meta[name="theme-color"]');
    var bg = getComputedStyle(root).getPropertyValue("--bg").trim();
    if (chrome && bg) chrome.setAttribute("content", bg);
  };

  var theme = "dark";
  try {
    var prefix = (window.APP_CONFIG && window.APP_CONFIG.storage_prefix) || "app";
    theme = localStorage.getItem(prefix + "-theme") === "light" ? "light" : "dark";
    var scale = parseFloat(localStorage.getItem(prefix + "-font-scale"));
    if (scale > 0) root.style.setProperty("--font-scale", String(scale));
  } catch (e) {}
  window.applyTheme(theme);
})();
