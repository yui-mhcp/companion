/*
 * The theme of the pages served before the session (the login, an invitation) : the one chosen in
 * the menu of the app (same origin, same key as `theme-init.js`), else dark — like the app, never
 * the theme of the system. Loaded in <head>, after the styles : the chrome of the browser takes the
 * background of the theme before the first paint. The prefix of the keys is the one of the
 * deployment (`data-prefix` of the page).
 */
(() => {
  try {
    const root = document.documentElement;
    const prefix = root.getAttribute("data-prefix") || "app";
    const theme = localStorage.getItem(prefix + "-theme") === "light" ? "light" : "dark";
    root.setAttribute("data-theme", theme);
    document.querySelector('meta[name="color-scheme"]').setAttribute("content", theme);
    const bg = getComputedStyle(root).getPropertyValue("--bg").trim();
    if (bg) document.querySelector('meta[name="theme-color"]').setAttribute("content", bg);
  } catch (e) {}
})();
