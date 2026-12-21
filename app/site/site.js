const el = id => document.getElementById(id);
const labels = {1:"1 рубль",2:"2 рубля",5:"5 рублей",10:"10 рублей",100:"100 рублей",1000:"1000 рублей",5000:"5000 рублей"};
const samplePath = n => "/examples/" + n + (n >= 100 ? ".jpg" : ".png");
let version = 0, objectURL;
function renderScores(container, scores) {
  container.replaceChildren();
  for (const [value, probability] of scores) {
    const row = document.createElement("div");
    row.className = "row" + (scores[0][0] === value ? " top" : "");
    const label = document.createElement("span");
    label.textContent = value + " ₽";
    const track = document.createElement("div"), bar = document.createElement("div");
    track.className = "track"; bar.className = "bar";
    bar.style.width = (probability * 100) + "%";
    track.append(bar);
    const score = document.createElement("span");
    score.textContent = probability.toLocaleString("ru-RU",{style:"percent",minimumFractionDigits:1,maximumFractionDigits:1});
    row.append(label,track,score); container.append(row);
  }
}
async function analyze(file, nominal) {
  const request = ++version;
  const sample = nominal !== undefined;
  el("answer").textContent = "…";
  el("scores").replaceChildren();
  el("cnn-scores").replaceChildren();
  el("cnn-section").hidden = true;
  el("scores-note").textContent = "";
  el("status").textContent = "Распознаём изображение…";
  el("preview").hidden = true;
  el("filename").textContent = sample ? "Пример · " + labels[nominal] : file.name;
  for (const btn of el("examples").children) btn.setAttribute("aria-pressed", String(sample && btn.dataset.value === String(nominal)));
  try {
    let source;
    if (sample) {
      source = samplePath(nominal);
      const response = await fetch(source);
      if (!response.ok) throw Error("Не удалось открыть пример.");
      file = await response.blob();
    }
    if (file.size > 12*1024*1024) throw Error("Выберите изображение размером до 12 МБ.");
    const response = await fetch("/predict",{method:"POST",body:file});
    const result = await response.json();
    if (request !== version) return;
    if (!response.ok) throw Error(result.error || "Распознавание не удалось.");
    if (objectURL) URL.revokeObjectURL(objectURL);
    objectURL = sample ? null : URL.createObjectURL(file);
    if (result.kind === "banknote") {
      el("preview").src = "data:image/jpeg;base64," + result.preview;
      el("preview").classList.remove("example");
      el("preview").hidden = false;
      el("method").textContent = "Сопоставление признаков";
      el("scores-heading").textContent = "Сходство с эталонами купюр";
      el("scores").classList.add("banknote");
      renderScores(el("scores"),result.scores);
      el("scores-note").textContent = "Проценты показывают долю найденных совпадений между тремя номиналами. Это не вероятность CNN и не проверка подлинности.";
      el("answer").textContent = (result.clear ? "" : "Возможно, ") + labels[result.nominal];
      el("status").textContent = result.clear ? "Купюра сопоставлена с изображением Банка России." : "Совпадение слабое. Попробуйте снять купюру целиком и чётко.";
      return;
    }
    el("method").textContent = "ResNet-18";
    el("scores-heading").textContent = "Оценки ResNet-18 по монетам";
    el("scores").classList.remove("banknote");
    el("cnn-section").hidden = false;
    el("preview").src = result.found ? "data:image/jpeg;base64," + result.preview : source || objectURL;
    el("preview").classList.toggle("example",sample);
    el("preview").hidden = false;
    el("answer").textContent = (result.clear ? "" : "Возможно, ") + labels[result.scores[0][0]];
    renderScores(el("scores"),result.scores);
    renderScores(el("cnn-scores"),result.cnn_scores);
    el("status").textContent = !result.clear ? "Модель сомневается. Для монеты снимите сторону с цифрой прямо сверху; купюру снимите целиком." : result.found ? "Монета найдена. На превью показан фрагмент для распознавания." : "";
  } catch (error) {
    if (request === version) {
      el("answer").textContent = "—";
      el("status").textContent = error.message || "Не удалось связаться с приложением.";
    }
  }
}
for (const n of [1,2,5,10,100,1000,5000]) {
  const b=document.createElement("button"), img=document.createElement("img");
  img.alt=""; img.src=samplePath(n);
  b.className="sample" + (n >= 100 ? " banknote" : ""); b.dataset.value=n; b.append(img,labels[n]); b.onclick=()=>analyze(null,n);
  el("examples").append(b);
}
el("choose").onclick=()=>el("file").click();
el("file").onchange=event=>{const file=event.target.files[0];if(file)analyze(file);event.target.value="";};
const drop=el("drop");
drop.ondragover=e=>{e.preventDefault();drop.classList.add("drag");};
drop.ondragleave=()=>drop.classList.remove("drag");
drop.ondrop=e=>{e.preventDefault();drop.classList.remove("drag");if(e.dataTransfer.files[0])analyze(e.dataTransfer.files[0]);};
analyze(null,10);
