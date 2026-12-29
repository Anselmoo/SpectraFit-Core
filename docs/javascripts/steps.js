// Shows the figures of a worked example one step at a time (docs/examples, drawn by
// docs/_render_examples.py). Without this script they stand below each other, as those of
// .sf-steps--all always do.
document$.subscribe(() => {
  for (const steps of document.querySelectorAll(".sf-steps:not([data-ready], .sf-steps--all)")) {
    steps.dataset.ready = "";
    const figures = [...steps.querySelectorAll("figure")];
    const bar = Object.assign(document.createElement("div"), { className: "sf-cat__examples" });
    bar.setAttribute("role", "group");
    bar.setAttribute("aria-label", "Steps");
    const show = (chosen) =>
      figures.forEach((figure, i) => {
        figure.hidden = i !== chosen;
        figure.style.display = i === chosen ? "" : "none"; // the theme's display beats the attribute
        bar.children[i].setAttribute("aria-pressed", i === chosen);
      });
    figures.forEach((figure, i) => {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = `${i + 1}  ${figure.dataset.step}`;
      button.addEventListener("click", () => show(i));
      bar.append(button);
    });
    steps.prepend(bar);
    show(0);
  }
});
