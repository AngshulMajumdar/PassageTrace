document.querySelectorAll("pre").forEach(function (p) {
  p.tabIndex = 0;
  if (!navigator.clipboard) return;
  var d = document.createElement("div"), b = document.createElement("button");
  d.className = "code"; b.type = "button"; b.textContent = "Copy";
  p.parentNode.insertBefore(d, p); d.appendChild(p); d.appendChild(b);
  b.onclick = function () {
    navigator.clipboard.writeText(p.innerText.trim()).then(function () {
      b.textContent = "Copied"; setTimeout(function () { b.textContent = "Copy"; }, 1500);
    });
  };
});
var marks = document.querySelectorAll(".mk"), margin = document.querySelector(".margin");
marks.forEach(function (m) {
  m.onclick = function () {
    marks.forEach(function (x) { x.setAttribute("aria-pressed", x === m); });
    margin.dataset.k = m.dataset.k;
    margin.innerHTML = document.getElementById("n-" + m.dataset.k).innerHTML;
  };
  m.onkeydown = function (e) {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); m.onclick(); }
  };
});
