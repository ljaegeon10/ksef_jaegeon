// KSEF 2027 National 발표자료. 숫자는 모두 논문의 표·본문과 같은 값.
// 디자인: 도구가 쓰는 표시만 색으로 쓴다. 형광 = 탐지한 자리, 검은 띠 = 가린 자리. 나머지는 먹색과 회색.
// 제목은 나눔명조(논문과 같은 명조 계열), 본문과 숫자는 나눔고딕. 모든 내용은 왼쪽 정렬.
const pptxgen = require("pptxgenjs");
const { applyTheme } = require("/root/.claude/skills/synced/9730226b-5d6a-4ca4-9a17-c9b80d0a7a43_f04bf95a-e38b-4132-94d3-8c1f9bce40a7/pptx/scripts/apply_theme.js");
const NOTES = require("./notes.js");

const F = "NanumGothic", FH = "NanumMyeongjo";
const THEME = {
  name: "KSEF Redaction", headFontFace: FH, bodyFontFace: F,
  colors: { dk1: "222222", lt1: "FFFFFF", dk2: "6E6E6E", lt2: "F2F2F2", accent1: "FFE14D", accent2: "6E6E6E",
            accent3: "BDBDBD", accent4: "8C8C8C", accent5: "D6D6D6", accent6: "222222", hlink: "222222", folHlink: "6E6E6E" },
};
const K = THEME.colors;
const OUT = "A2_이재건_발표자료.pptx";

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5
pres.theme = { headFontFace: FH, bodyFontFace: F };
pres.title = "한국어 대화 데이터를 위한 오프라인 개인정보 비식별화 도구 개발";
pres.author = "이재건";
const C = pres.SchemeColor;

pres.defineSlideMaster({
  title: "TITLE", background: { color: K.lt1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 1.55, w: 7.2, h: 2.1, fontFace: FH, fontSize: 34, bold: true,
                                color: C.text1, align: "left", valign: "top", margin: 0, lineSpacingMultiple: 1.15 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT", background: { color: K.lt1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.45, w: 10.0, h: 0.7, fontFace: FH, fontSize: 26, bold: true,
                                color: C.text1, align: "left", valign: "bottom", margin: 0 }, text: "" } },
    { line: { x: 0.6, y: 1.22, w: 12.13, h: 0, line: { color: K.dk1, width: 0.75 } } },
    { text: { text: "대일고등학교 이재건", options: { x: 0.6, y: 7.02, w: 6, h: 0.3, fontFace: F, fontSize: 10, color: C.accent4, margin: 0 } } },
  ],
  slideNumber: { x: 12.03, y: 7.02, w: 0.7, h: 0.3, fontFace: F, fontSize: 10, color: C.accent4, align: "right" },
});

// ---------- 도우미 ----------
let n = 0;
function T(s, text, o) {
  // 나눔 글꼴에 없는 빼기 기호(U+2212)는 Arial로
  if (typeof text === "string" && text.includes("\u2212"))
    text = text.split(/(\u2212)/).filter(Boolean).map(t => t === "\u2212" ? tx(t, { fontFace: "Arial" }) : tx(t));
  s.addText(text, Object.assign({ fontFace: F, isTextBox: true, margin: 0, color: C.text1, fontSize: 16, valign: "top" }, o));
}
const tx = (t, o) => ({ text: t, options: o || {} });
const hl = (t) => ({ text: t, options: { highlight: K.accent1, bold: true } });           // 탐지한 자리 (형광)
const mk = (t) => ({ text: t, options: { highlight: K.dk1, color: K.lt1, bold: true } }); // 가린 자리 (검은 띠)
// 개조식 목록: { t: 문자열 또는 run 배열, l: 0|1, b: 굵게 }
function L(s, items, o = {}) {
  const size = o.fontSize || 16, runs = [];
  items.forEach((it, i) => {
    const lvl = it.l || 0, parts = typeof it.t === "string" ? [tx(it.t)] : it.t;
    parts.forEach((p, j) => {
      const opt = Object.assign({}, p.options, { fontSize: lvl ? size - 1.5 : size });
      if (!opt.color) opt.color = lvl ? K.dk2 : K.dk1;
      if (it.b) opt.bold = true;
      if (j === 0) Object.assign(opt, lvl ? { bullet: { code: "2013", indent: 16 }, indentLevel: 1 } : { bullet: { indent: 16 } },
                                 { paraSpaceBefore: lvl ? 3 : (i ? 12 : 0) });
      if (j === parts.length - 1 && i < items.length - 1) opt.breakLine = true;
      runs.push({ text: p.text, options: opt });
    });
  });
  const oo = Object.assign({}, o); delete oo.fontSize;
  T(s, runs, oo);
}
function slide(section, title) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  T(s, section.replace(/^[ⅠⅡⅢⅣ]\. /, ""), { x: 10.7, y: 0.8, w: 2.03, h: 0.35, fontSize: 12, color: C.accent2, align: "right", valign: "bottom" });
  s.addNotes(NOTES[n++] || "");
  return s;
}
// 말풍선: 대화 예시에만 쓰는 둥근 상자
function bubble(s, x, y, w, h, name) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12, fill: { color: K.lt2 }, line: { color: K.lt2, width: 0 }, objectName: name || "bubble" });
}
function chat(s, x, y, w, runs, label, o = {}) {
  if (label) T(s, label, { x, y: y - 0.36, w, h: 0.3, fontSize: o.labelSize || 12.5, color: C.accent2, valign: "bottom" });
  bubble(s, x, y, w, o.h || 0.62, "chat bubble");
  T(s, runs, { x: x + 0.2, y, w: w - 0.3, h: o.h || 0.62, fontSize: o.size || 15, valign: "middle" });
}
function note(s, t, y, o = {}) {
  T(s, t, Object.assign({ x: 0.6, y, w: 12.13, h: 0.3, fontSize: 12, color: C.accent2 }, o));
}
// 큰 숫자와 설명 (상자 없이)
function big(s, x, y, w, value, label, o = {}) {
  const sz = o.size || 40;
  T(s, value, { x, y, w, h: sz / 72 * 1.25, fontSize: sz, bold: true, valign: "bottom" });
  T(s, label, { x, y: y + sz / 72 * 1.25 + 0.08, w, h: o.lh || 0.6, fontSize: o.labelSize || 14, color: C.accent2 });
}
// 머리글과 설명 한 덩어리 (상자 없이)
function item(s, x, y, w, head, text, o = {}) {
  T(s, head, { x, y, w, h: 0.42, fontSize: o.headSize || 18, bold: true, valign: "bottom" });
  T(s, text, { x, y: y + 0.5, w, h: o.h || 0.9, fontSize: o.fontSize || 15.5, color: C.accent2 });
}
const CH = { // 차트 공통 모양
  catAxisLabelFontFace: F, valAxisLabelFontFace: F, legendFontFace: F, dataLabelFontFace: F,
  catAxisLabelFontSize: 12, valAxisLabelFontSize: 12, legendFontSize: 12, dataLabelFontSize: 12,
  catAxisLabelColor: K.dk2, valAxisLabelColor: K.accent4, legendColor: K.dk2, dataLabelColor: K.dk1,
  catGridLine: { style: "none" }, showTitle: false, catAxisLineColor: K.accent3, valAxisLineShow: false,
};
const grid = () => ({ color: "EBEBEB", size: 0.75 });
// 표: 세로선 없이 머리글 아래 먹색 선, 행 사이 옅은 선
function table(s, rows, o) {
  const al = (o && o.al) || [];
  const none = { type: "none" }, thin = { type: "solid", color: K.accent5, pt: 0.75 }, ink = { type: "solid", color: K.dk1, pt: 1.25 };
  const head = rows[0].map((t) => ({ text: t, options: { bold: true, color: K.dk1, align: "center", valign: "middle", border: [ink, none, ink, none] } }));
  const body = rows.slice(1).map((r, i) => r.map((t, j) => {
    const b = typeof t === "string" && t.startsWith("**");
    return { text: b ? t.replace(/\*\*/g, "") : t, options: { bold: b, align: al[j] || (j === 0 ? "left" : "center"), valign: "middle",
             color: K.dk1, fill: b ? { color: "F7F7F7" } : undefined, border: [none, none, i === rows.length - 2 ? ink : thin, none] } };
  }));
  s.addTable([head].concat(body), Object.assign({ fontFace: F, fontSize: 13, margin: [0.04, 0.1, 0.04, 0.1], objectName: "table" }, o, { al: undefined }));
}

// ---------- 1. 표지 ----------
{
  pres.addSection({ title: "Ⅰ. 서론" });
  const s = pres.addSlide({ masterName: "TITLE", sectionTitle: "Ⅰ. 서론" });
  T(s, "KSEF 2027 National 국내분야   A2 로봇/인공지능", { x: 0.8, y: 0.9, w: 7.2, h: 0.35, fontSize: 14, color: C.accent2 });
  s.addText("한국어 대화 데이터를 위한\n오프라인 개인정보\n비식별화 도구 개발", { placeholder: "title" });
  T(s, "언어 모델 학습에서의 잔존 유출 정량화와 성능 보존 검증", { x: 0.8, y: 4.05, w: 7.0, h: 0.8, fontSize: 17, color: C.text2 });
  T(s, "대일고등학교  이재건", { x: 0.8, y: 5.55, w: 7.0, h: 0.45, fontSize: 19, bold: true });
  chat(s, 8.75, 2.35, 4.0, [hl("민수"), tx("야 번호 "), hl("010-1234-5678")], "대화 원문", { h: 0.75, size: 16 });
  T(s, "↓", { x: 8.75, y: 3.2, w: 4.0, h: 0.55, fontSize: 22, color: C.accent3, align: "center", valign: "middle" });
  chat(s, 8.75, 4.15, 4.0, [mk("[NAME]"), tx("야 번호 "), mk("[PHONE]")], "도구를 거친 뒤", { h: 0.75, size: 16 });
  note(s, "예시의 인명과 번호는 가상", 5.05, { x: 8.75, w: 4.0 });
  s.addNotes(NOTES[n++]);
}

// ---------- 2. 연구 배경 및 목적 ----------
{
  const s = slide("Ⅰ. 서론", "연구 배경 및 목적");
  big(s, 0.6, 1.45, 4.5, "29~44%", [tx("원본 대화로 학습한 언어 모델이 그대로 출력한 개인정보의 비율", { breakLine: true }), tx("대부분은 시험용으로 넣어 둔 가상 연락처, 인명은 앞부분 일치 59%", { bold: true, color: K.dk1 })], { size: 54, labelSize: 15, lh: 1.25 });
  L(s, [{ t: "문제 1. 한국어 인명은 탐지가 어려움", b: true },
        { t: "'지연', '하늘'처럼 일반 단어와 형태가 같음", l: 1 },
        { t: "문제 2. 외부 서버를 쓰면 그 자체가 유출 경로", b: true },
        { t: "학교·병원에서는 원문을 밖으로 보낼 수 없음", l: 1 }],
    { x: 5.4, y: 1.75, w: 7.33, h: 2.1, fontSize: 19 });
  T(s, [tx("목적  ", { bold: true }), tx("공개 자료로만 학습하고, 인터넷 없이 CPU만으로 동작하는 비식별화 도구")],
    { x: 0.6, y: 3.95, w: 12.13, h: 0.45, fontSize: 19, valign: "middle" });
  T(s, [tx("새로운 점  ", { bold: true }), tx("① 대화방 전체의 쓰임으로 인명 판정 보정   ② 받침 맞춘 가명 치환   ③ 바꾼 값과 놓친 이름의 유출을 나눠 측정")],
    { x: 0.6, y: 4.42, w: 12.13, h: 0.45, fontSize: 16, valign: "middle" });
  s.addShape(pres.shapes.LINE, { x: 0.6, y: 5.0, w: 12.13, h: 0, line: { color: K.accent5, width: 0.75 }, objectName: "rule" });
  [["(1) 탐지", "인명을 정밀도 0.8, 재현율 0.9 이상으로 찾는가?"], ["(2) 속도", "CPU만으로 대화방 하나를 얼마 만에 처리하는가?"],
   ["(3) 검증", "바꾼 값과 놓친 이름은 각각 얼마나 새고, 성능은 지켜지는가?"]].forEach(([h, t], i) => item(s, 0.6 + i * 4.18, 5.15, 3.8, h, t, { headSize: 20, fontSize: 17, h: 1.0 }));
}

// ---------- 3. 전체 구조 ----------
{
  pres.addSection({ title: "Ⅱ. 연구 방법" });
  const s = slide("Ⅱ. 연구 방법", "도구의 전체 구조");
  // 구조도: 단계 이름만 도형으로 (논문 그림 1을 발표용으로 단순화)
  const box = (t, x, y, w, h, key) => s.addText(t, { shape: pres.shapes.RECTANGLE, x, y, w, h, fontFace: F, fontSize: 15, bold: !!key,
    color: C.text1, align: "center", valign: "middle", margin: 0.05, fill: { color: key ? K.accent5 : K.lt2 },
    line: { color: key ? K.dk2 : K.accent3, width: key ? 1.25 : 0.75 }, objectName: "step" });
  const arrow = (x1, y1, x2, y2) => s.addShape(pres.shapes.LINE, { x: x1, y: Math.min(y1, y2), w: x2 - x1, h: Math.abs(y2 - y1),
    flipV: y2 < y1, line: { color: K.accent4, width: 1.25, endArrowType: "triangle" }, objectName: "flow arrow" });
  T(s, "모델 구축 (1회, 공개 자료만)", { x: 0.6, y: 1.42, w: 8.2, h: 0.3, fontSize: 13, color: C.accent2 });
  ["공개 자료", "후보 모델 M5·M6·M7", "세 모델 확률 평균", "단일 모델 M8"].forEach((t, i) => {
    const x = 0.6 + i * 2.15; box(t, x, 1.78, 1.75, 0.72, i === 3);
    if (i < 3) arrow(x + 1.8, 2.14, x + 2.1, 2.14);
  });
  T(s, "비식별화 (인터넷 연결 없이 PC 안에서)", { x: 0.6, y: 2.72, w: 8.2, h: 0.3, fontSize: 13, color: C.accent2 });
  const X = [0.6, 2.3, 4.0, 5.7, 7.4], W = 1.4, mid = 4.075;
  box("대화 원문", X[0], 3.55, W, 1.05); box("① 정규표현식", X[1], 3.1, W, 0.8); box("② 인명 탐지\n(M8)", X[1], 4.25, W, 0.8, true);
  box("③ 후처리", X[2], 3.55, W, 1.05); box("④ 대화 단위\n판단", X[3], 3.55, W, 1.05);
  box("B 마스킹", X[4], 3.1, W, 0.8); box("C 가명 치환", X[4], 4.25, W, 0.8);
  arrow(X[0] + W + 0.03, mid, X[1] - 0.03, 3.5); arrow(X[0] + W + 0.03, mid, X[1] - 0.03, 4.65);
  arrow(X[1] + W + 0.03, 3.5, X[2] - 0.03, mid); arrow(X[1] + W + 0.03, 4.65, X[2] - 0.03, mid);
  arrow(X[2] + W + 0.03, mid, X[3] - 0.03, mid);
  arrow(X[3] + W + 0.03, mid, X[4] - 0.03, 3.5); arrow(X[3] + W + 0.03, mid, X[4] - 0.03, 4.65);
  L(s, [{ t: "정형 정보 → 정규표현식" }, { t: "인명 → 학습 모델 M8" }, { t: "기호(B) 또는 가명(C)으로 대체" }, { t: "모든 단계는 PC 안에서만 실행" }],
    { x: 9.2, y: 1.9, w: 3.53, h: 3.0, fontSize: 18 });
  const E = [["A 원본", [hl("민수"), tx("야 번호 "), hl("010-1234-5678")]], ["B 마스킹", [mk("[NAME]"), tx("야 번호 "), mk("[PHONE]")]],
             ["C 가명 치환", [hl("가비"), tx("야 번호 "), hl("010-4825-0835")]]];
  E.forEach(([lab, runs], i) => chat(s, 0.6 + i * 4.09, 5.95, 3.95, runs, lab, { size: 14 }));
  note(s, "예시의 인명·번호는 가상이며, B와 C는 도구의 실제 출력", 6.66, { h: 0.25, fontSize: 10.5 });
}

// ---------- 4. 지식 증류 ----------
{
  const s = slide("Ⅱ. 연구 방법", "인명 탐지 모델: 결합과 지식 증류");
  [["① 후보 모델 학습", "학습 자료를 달리한 후보 모델 4개"], ["② 결합 방식 선정", "261가지 결합 중 M5·M6·M7의 확률 평균"],
   ["③ 지식 증류 [4]", "평균 확률을 정답으로 단일 모델 M8 학습"]].forEach(([h, t], i) => {
    const x = 0.6 + i * 4.18;
    item(s, x, 1.55, 3.6, h, t, { h: 0.9 });
    if (i < 2) T(s, "→", { x: x + 3.6, y: 1.55, w: 0.5, h: 0.45, fontSize: 20, align: "center", valign: "bottom", color: C.accent3 });
  });
  table(s, [["구분", "재현율", "F1", "추론 시간"],
            ["세 모델 확률 평균", "0.872", "0.819", "5.89 ms"],
            ["**M8 (증류한 단일 모델)**", "**0.872**", "**0.810**", "**1.96 ms**"]],
    { x: 0.6, y: 3.45, w: 8.6, colW: [4.1, 1.45, 1.45, 1.6], rowH: 0.6, fontSize: 17 });
  T(s, "재현율은 유지하고, 추론 시간은 1/3로 줄임", { x: 0.6, y: 5.6, w: 12.13, h: 0.55, fontSize: 22, bold: true, valign: "middle" });
  note(s, "R2를 제외한 개발용 세트 7개(부록 1)의 평균. 추론 시간은 GPU에서 문장당", 6.3);
}

// ---------- 5. 대화 단위 판단 ----------
{
  const s = slide("Ⅱ. 연구 방법", "대화 단위 판단: 전파와 배제");
  T(s, "한 대화방에는 같은 사람이 반복해 나오므로, 대화방 전체의 쓰임으로 인명을 판별 [6]",
    { x: 0.6, y: 1.55, w: 6.3, h: 0.85, fontSize: 17, valign: "middle" });
  item(s, 0.6, 2.65, 6.3, "전파: 재현율 향상", "3회 이상, 절반 이상 인명으로 탐지된 말은 놓친 위치도 인명으로 추가", { h: 0.95 });
  item(s, 0.6, 4.25, 6.3, "배제: 정밀도 향상", "5회 이상 나왔지만 인명으로 탐지된 비율이 30% 미만인 말은 제외", { h: 0.95 });
  s.addShape(pres.shapes.LINE, { x: 0.6, y: 5.85, w: 6.3, h: 0, line: { color: K.accent5, width: 0.75 }, objectName: "rule" });
  T(s, [tx("최종 구성  ", { bold: true }), tx("인명 확률 0.8 이상 → 후처리 → 전파 → 배제")],
    { x: 0.6, y: 6.0, w: 6.3, h: 0.5, fontSize: 16, valign: "middle" });
  T(s, "전파 적용 전후의 재현율 (연구 대화방, 임계값 0.5 기준)", { x: 7.4, y: 1.55, w: 5.33, h: 0.35, fontSize: 14, bold: true });
  s.addChart(pres.charts.BAR, [{ name: "발화 단위 판단만", labels: ["R1", "R2", "R3"], values: [0.914, 0.882, 0.912] },
                                { name: "+ 전파", labels: ["R1", "R2", "R3"], values: [0.960, 0.914, 0.950] }],
    Object.assign({}, CH, { x: 7.3, y: 1.95, w: 5.45, h: 4.6, barDir: "col", barGrouping: "clustered", barGapWidthPct: 70,
      chartColors: [K.accent5, K.dk1], valAxisMinVal: 0.8, valAxisMaxVal: 1.0, valAxisMajorUnit: 0.05, valAxisLabelFormatCode: "0.00",
      valGridLine: grid(), showValue: true, dataLabelFormatCode: "0.000", dataLabelPosition: "outEnd", showLegend: true, legendPos: "b",
      objectName: "recall chart" }));
}

// ---------- 6. 데이터와 평가 ----------
{
  const s = slide("Ⅱ. 연구 방법", "데이터와 평가 세트");
  [["12,979개 발화", "단체 대화방 1곳 (오타·맞춤법 파괴 많음)"], ["9명 전원 동의", "연구 목적과 처리 방법을 설명"],
   ["PC 안에만 보관", "M8의 학습에는 쓰지 않음"]].forEach(([v, l], i) => big(s, 0.6 + i * 4.18, 1.45, 3.9, v, l, { size: 28, labelSize: 14, lh: 0.4 }));
  s.addShape(pres.shapes.LINE, { x: 0.6, y: 2.95, w: 12.13, h: 0, line: { color: K.accent5, width: 0.75 }, objectName: "rule" });
  L(s, [{ t: "개발용", b: true }, { t: "설정을 고르는 데 사용", l: 1 },
        { t: "확인용", b: true }, { t: "설정을 고르는 데 쓰지 않음 (결과로 설정을 바꾸지 않음)", l: 1 },
        { t: "보정", b: true }, { t: "실제 대화방 비율로도 다시 계산", l: 1 }],
    { x: 0.6, y: 3.3, w: 4.4, h: 3.1, fontSize: 18.5 });
  table(s, [["세트", "출처", "규모 (인명 수)", "용도"],
            ["R1, R2", "연구 대화방", "397, 400개 (175, 245)", "개발용"],
            ["**R3**", "**연구 대화방**", "**400개 (239)**", "**확인용**"],
            ["P1", "공개 대화", "500개 (132)", "개발용"],
            ["**P2, P3**", "**공개 대화**", "**각 400개 (114, 111)**", "**확인용**"]],
    { x: 5.3, y: 3.3, w: 7.43, colW: [1.35, 2.25, 2.75, 1.08], rowH: 0.55, fontSize: 15 });
  note(s, "공개 대화: Kakao_ChatData. 그 밖에 KLUE, 문서·안내문, SNS·블로그 세트도 개발용으로 사용 (부록 1)", 6.35, { x: 5.3, w: 7.43, fontSize: 11 });
}

// ---------- 7. 결과 1: 탐지 ----------
{
  pres.addSection({ title: "Ⅲ. 연구 결과" });
  const s = slide("Ⅲ. 연구 결과", "인명 탐지 성능");
  T(s, "최종 구성의 정밀도와 재현율 (목표: 정밀도 0.8, 재현율 0.9)", { x: 0.6, y: 1.5, w: 6.6, h: 0.35, fontSize: 14, bold: true });
  const Lb = ["R1", "R2", "R3 (확인)", "P1", "P2 (확인)", "P3 (확인)"];
  s.addChart(pres.charts.BAR, [{ name: "정밀도", labels: Lb, values: [0.819, 0.885, 0.911, 0.720, 0.789, 0.744] },
                                { name: "재현율", labels: Lb, values: [0.954, 0.914, 0.941, 0.879, 0.789, 0.784] }],
    Object.assign({}, CH, { x: 0.5, y: 1.85, w: 6.6, h: 4.4, barDir: "col", barGrouping: "clustered", barGapWidthPct: 60,
      chartColors: [K.accent5, K.dk1], valAxisMinVal: 0.5, valAxisMaxVal: 1.0, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: "0.0",
      valGridLine: grid(), showValue: true, dataLabelFormatCode: "0.00", dataLabelPosition: "outEnd", showLegend: true, legendPos: "b",
      objectName: "PR chart" }));
  note(s, "R: 연구 대화방, P: 공개 대화, (확인): 설정을 정한 뒤 측정한 세트", 6.35, { w: 6.8 });
  [["최종 성능: 확인용 세트 R3", "정밀도 0.911   재현율 0.941", "두 목표 모두 달성"],
   ["대화방 전체 추정 (실제 비율로 보정)", "정밀도 약 0.64   재현율 약 0.93", "정밀도는 목표(0.8) 미달"]].forEach(([lab, val, tag], i) => {
    const y = 1.55 + i * 1.6;
    T(s, lab, { x: 7.6, y, w: 5.13, h: 0.35, fontSize: 14, color: C.accent2, valign: "middle" });
    T(s, val, { x: 7.6, y: y + 0.38, w: 5.13, h: 0.6, fontSize: 25, bold: true, valign: "middle" });
    T(s, tag, { x: 7.6, y: y + 1.0, w: 5.13, h: 0.35, fontSize: 14, color: C.accent2, valign: "middle" });
  });
  s.addShape(pres.shapes.LINE, { x: 7.6, y: 4.85, w: 5.13, h: 0, line: { color: K.accent5, width: 0.75 }, objectName: "rule" });
  T(s, [tx("R1·R2를 최종 성능으로 쓰지 않은 이유", { bold: true, breakLine: true }),
        tx("설정을 고르는 데 써서 점수가 부풀 수 있음", { color: K.dk2 })],
    { x: 7.6, y: 5.0, w: 5.13, h: 0.75, fontSize: 14.5, valign: "top" });
  T(s, "공개 대화 F1 0.76~0.79 (같은 인명이 반복되지 않아 목표 미달)", { x: 7.6, y: 5.95, w: 5.13, h: 0.4, fontSize: 14, color: C.accent2 });
}

// ---------- 8. 결과 2: 공개 모델 46종과의 비교 ----------
{
  const s = slide("Ⅲ. 연구 결과", "공개 모델 46종과의 비교");
  T(s, "대화 세트 6개의 평균 F1 (모든 모델에 같은 후처리와 대화 단위 판단)", { x: 0.6, y: 1.5, w: 7.0, h: 0.35, fontSize: 14, bold: true });
  const Lm = ["e5-base", "kpfbert-kdpii", "ko-pii-ner-roberta", "veil-pii-ko-lite", "ko-pii-ner-roberta-v2", "korean-pii-ner-v3", "M8 (최종 구성)"];
  s.addChart(pres.charts.BAR, [{ name: "대화 평균 F1", labels: Lm, values: [0.749, 0.750, 0.756, 0.758, 0.762, 0.770, 0.842] }],
    Object.assign({}, CH, { x: 0.5, y: 1.9, w: 7.2, h: 4.4, barDir: "bar", barGapWidthPct: 40, chartColors: [K.accent3, K.accent3, K.accent3, K.accent3, K.accent3, K.accent3, K.dk1],
      valAxisHidden: true, valAxisMinVal: 0, valAxisMaxVal: 1.0, valGridLine: { style: "none" }, showValue: true, dataLabelFormatCode: "0.000",
      dataLabelPosition: "outEnd", showLegend: false, catAxisLabelFontSize: 13, objectName: "public models chart" }));
  note(s, "공개 모델은 46종 중 대화 평균 상위 6종. 세트별 값은 부록 2, 46종 전체 목록은 GitHub 저장소(paper/공개모델_46종.md)", 6.3, { w: 7.2, h: 0.55 });
  [["262 / 276", "M8이 유의하게 높은 비교 (낮은 경우 0)"], ["0.826 대 0.760", "설정 선정에 쓰지 않은 확인용 세트만의 평균"],
   ["+0.059", "M5보다 높은 재현율 (연구 대화방, 유의)"]].forEach(([v, l], i) =>
    big(s, 8.1, 1.55 + i * 1.65, 4.63, v, l, { size: 30, labelSize: 14, lh: 0.45 }));
  T(s, "M8과 크기가 비슷하거나 더 큰 공개 모델 14종도 포함", { x: 8.1, y: 6.4, w: 4.63, h: 0.3, fontSize: 12, color: C.accent2 });
}

// ---------- 9. 결과 3: 속도 ----------
{
  const s = slide("Ⅲ. 연구 결과", "실행 성능 (인터넷 연결 없이 CPU만 사용)");
  [["22.3 ms", "발화 하나 처리 시간 (합성 발화)"], ["108.8초", "대화방 전체 12,979개 발화 (실측)"], ["0.01 이내", "8비트 양자화 전후의 F1 차이 (대화 세트 6개)"]]
    .forEach(([v, l], i) => big(s, 0.6 + i * 4.18, 1.45, 3.9, v, l, { size: 44, labelSize: 15, lh: 0.4 }));
  s.addShape(pres.shapes.LINE, { x: 0.6, y: 3.45, w: 12.13, h: 0, line: { color: K.accent5, width: 0.75 }, objectName: "rule" });
  T(s, "발화당 지연 시간 (ms)", { x: 0.6, y: 3.7, w: 6.4, h: 0.35, fontSize: 14, bold: true });
  s.addChart(pres.charts.BAR, [{ name: "발화당 지연 (ms)", labels: ["서버 CPU, 8비트", "서버 CPU, 양자화 전", "PC CPU, 8비트", "PC CPU, 양자화 전"], values: [39.9, 87.5, 22.3, 53.8] }],
    Object.assign({}, CH, { x: 0.5, y: 4.05, w: 7.2, h: 2.5, barDir: "bar", barGapWidthPct: 45, chartColors: [K.dk1], valAxisHidden: true,
      valAxisMinVal: 0, valAxisMaxVal: 100, valGridLine: { style: "none" }, showValue: true, dataLabelFormatCode: "0.0", dataLabelPosition: "outEnd",
      showLegend: false, objectName: "latency chart" }));
  L(s, [{ t: "데스크톱 PC의 CPU, 8비트 양자화 기준" }, { t: "2016년 서버용 CPU에서도 39.9 ms" }],
    { x: 8.2, y: 4.4, w: 4.53, h: 1.6, fontSize: 17 });
  note(s, "지연: 합성 채팅 발화 100개를 하나씩 넣은 중앙값. 대화방 전체: 연구 대화방을 대화 단위 판단까지 실제로 처리한 시간. 환경별 값은 부록 5", 6.62, { h: 0.3 });
}

// ---------- 10. 결과 4: LLM 검증 ----------
{
  const s = slide("Ⅲ. 연구 결과", "언어 모델 학습 검증: 유출과 성능");
  const Lb = ["Qwen2.5-0.5B", "Polyglot-Ko-1.3B", "Qwen2.5-1.5B"];
  T(s, "(a) 개인정보 추출률 (%, 정확 일치)", { x: 0.6, y: 1.5, w: 6, h: 0.35, fontSize: 15, bold: true });
  const La = Lb.concat(["놓친 인명 27곳"]);
  s.addChart(pres.charts.BAR, [{ name: "원본 (A)", labels: La, values: [28.8, 41.2, 43.7, 18.5] },
                                { name: "마스킹 (B)", labels: La, values: [0, 0, 0, 18.5] },
                                { name: "가명 치환 (C)", labels: La, values: [0, 0, 0, 18.5] }],
    Object.assign({}, CH, { x: 0.5, y: 1.85, w: 6.1, h: 3.4, barDir: "col", barGrouping: "clustered", barGapWidthPct: 50,
      chartColors: [K.dk1, K.accent3, K.accent4], valAxisMinVal: 0, valAxisMaxVal: 50, valAxisMajorUnit: 10, valGridLine: grid(),
      showValue: true, dataLabelFormatCode: "0.0", dataLabelPosition: "outEnd", showLegend: true, legendPos: "b", objectName: "extract chart" }));
  T(s, "(b) 혼란도(PPL) 증가율 (%, 원본 학습 모델 대비)", { x: 6.9, y: 1.5, w: 5.9, h: 0.35, fontSize: 15, bold: true });
  s.addChart(pres.charts.BAR, [{ name: "마스킹 (B)", labels: Lb, values: [3.0, 2.2, 3.0] },
                                { name: "가명 치환 (C)", labels: Lb, values: [0.7, 0.2, 0.7] }],
    Object.assign({}, CH, { x: 6.8, y: 1.85, w: 5.95, h: 3.4, barDir: "col", barGrouping: "clustered", barGapWidthPct: 60,
      chartColors: [K.accent3, K.accent4], valAxisMinVal: 0, valAxisMaxVal: 4, valAxisMajorUnit: 1, valGridLine: grid(),
      showValue: true, dataLabelFormatCode: "0.0", dataLabelPosition: "outEnd", showLegend: true, legendPos: "b", objectName: "ppl chart" }));
  T(s, "원본 29~44% → 바꾼 값 0%", { x: 0.6, y: 5.35, w: 6.0, h: 0.45, fontSize: 21, bold: true, valign: "middle" });
  T(s, [tx("단, 놓친 인명 27곳은 A·B·C 모두 접두 일치 72.8~76.5% 출력", { bold: true }), tx(" (0.5B, 3B는 최대 100%) → 남은 유출은 놓친 인명에서만 나옴", { color: K.dk2 })], { x: 0.6, y: 5.82, w: 12.13, h: 0.38, fontSize: 15, valign: "middle" });
  T(s, [tx("가명 치환 +0.2~0.7%", { bold: true }), tx("  (원본 문서 기준 +1.9~2.0%)", { fontSize: 15, color: K.dk2 })], { x: 6.9, y: 5.35, w: 5.83, h: 0.45, fontSize: 21, valign: "middle" });
  note(s, "원본(A), 마스킹(B), 가명 치환(C) 데이터로 소형 언어 모델(sLLM, 0.5B~1.5B) 3종을 각각 학습 (시드 3개의 평균, 놓친 인명은 0.5B의 A 시드 1개·B·C 시드 3개). 추출률은 20에폭, PPL은 3에폭에서 탐지 구간을 제외하고 계산. 원본 모델이 출력한 개인정보는 대부분 삽입한 가상 연락처 (인명은 정확 6%, 접두 59%)", 6.3, { h: 0.62 });
}

// ---------- 11. 결론 및 한계 ----------
{
  pres.addSection({ title: "Ⅳ. 결론" });
  const s = slide("Ⅳ. 결론", "결론 및 연구의 한계");
  [["(1) 정형 개인정보", "정규표현식으로\n이메일·전화번호를\n오탐지 없이 모두 탐지"],
   ["(2) 인명 탐지", "확인용 R3 정밀도 0.91,\n재현율 0.94로 목표 달성\n(첫 등장 인명 0.74)\n공개 모델 46종보다 높음"],
   ["(3) 속도", "CPU만으로 발화당 22.3 ms, 대화방 전체 실측 108.8초"],
   ["(4) 검증", "바꾼 값 추출 29~44% → 0%\n놓친 인명은 원본처럼\n접두 일치 73~100%\nPPL 차이 0.2~0.7%\n(마스킹 2.2~3.0%)"]].forEach(([h, t], i) =>
    item(s, 0.6 + (i % 2) * 3.85, 1.65 + Math.floor(i / 2) * 2.3, 3.5, h, t, { headSize: 22, fontSize: 18, h: 1.5 }));
  s.addShape(pres.shapes.LINE, { x: 8.3, y: 1.6, w: 0, h: 4.45, line: { color: K.accent5, width: 0.75 }, objectName: "divider" });
  T(s, "한계", { x: 8.6, y: 1.6, w: 4.1, h: 0.45, fontSize: 20, bold: true, valign: "bottom" });
  L(s, [{ t: "대화방 1곳, 정답 표시 1인" }, { t: "실제 비율로 보정한 정밀도는 약 0.64로 목표 미달" }, { t: "놓친 인명은 비식별화해도 원본만큼 출력 (접두 일치 73~100%)" }, { t: "언어 모델은 3B 이하만 시험 (3B 1회)" }],
    { x: 8.6, y: 2.15, w: 4.13, h: 2.4, fontSize: 16 });
  T(s, "향후 연구", { x: 8.6, y: 4.68, w: 4.1, h: 0.45, fontSize: 20, bold: true, valign: "bottom" });
  L(s, [{ t: "여러 대화방·소형 기기 검증" }, { t: "다른 유형과 언어로 확장" }],
    { x: 8.6, y: 5.2, w: 4.13, h: 0.85, fontSize: 16 });
  s.addShape(pres.shapes.LINE, { x: 0.6, y: 6.2, w: 12.13, h: 0, line: { color: K.accent5, width: 0.75 }, objectName: "rule" });
  T(s, [tx("활용  ", { bold: true }), tx("원문을 밖으로 보낼 수 없는 학교·병원·상담 기관에서 사람 검수 전 1차 비식별화, 학습 전 유출 점검")],
    { x: 0.6, y: 6.3, w: 12.13, h: 0.5, fontSize: 17, valign: "middle" });
}

// ---------- 15. 참고 문헌 ----------
{
  const s = slide("Ⅳ. 결론", "주요 참고 문헌");
  const R = [
    "Nicholas Carlini 외 11인, Extracting Training Data from Large Language Models, Proceedings of the 30th USENIX Security Symposium, 2021.",
    "법제처, 개인정보 보호법 (제28조의2 가명정보의 처리 등), 국가법령정보센터, 2026.",
    "Sungjoon Park 외 30인, KLUE: Korean Language Understanding Evaluation, NeurIPS Track on Datasets and Benchmarks, 2021.",
    "Geoffrey Hinton, Oriol Vinyals, Jeff Dean, Distilling the Knowledge in a Neural Network, arXiv:1503.02531, 2015.",
    "Hugo Krawczyk, Mihir Bellare, Ran Canetti, HMAC: Keyed-Hashing for Message Authentication, RFC 2104, IETF, 1997.",
    "Jenny Rose Finkel, Trond Grenager, Christopher Manning, Incorporating Non-local Information into Information Extraction Systems by Gibbs Sampling, ACL, 2005.",
    "국립국어원, 모두의 말뭉치: 개체명 분석 말뭉치 2020 (버전 2.1), https://kli.korean.go.kr.",
    "didi0di, Kakao_ChatData, Hugging Face, 2024.  /  An Yang 외 40인, Qwen2.5 Technical Report, arXiv:2412.15115, 2024.  /  Hyunwoong Ko 외 7인, Polyglot-Ko, arXiv:2306.02254, 2023.",
    "Edward J. Hu 외 7인, LoRA: Low-Rank Adaptation of Large Language Models, ICLR, 2022.",
  ];
  T(s, R.map((r, i) => tx(`[${i + 1}]  ${r}`, { breakLine: i < R.length - 1 })), { x: 0.6, y: 1.55, w: 12.13, h: 4.8, fontSize: 13.5, paraSpaceAfter: 9, color: C.text2 });
  note(s, "번호는 이 발표 자료 안에서의 번호이며 논문의 번호와 다름. 전체 참고 문헌 29편은 논문에 수록", 6.5);
}

// ---------- 부록 ----------
{
  pres.addSection({ title: "부록" });
  let s = slide("부록", "부록 1. 텍스트 유형별 인명 탐지 성능");
  table(s, [["평가 세트", "용도", "M2 F1", "M8 단독 F1", "최종 P", "최종 R", "최종 F1", "R_cover", "보정 P"],
            ["연구 대화방 R1", "개발용", "0.731", "0.847", "0.819", "0.954", "0.881", "0.971", "0.694"],
            ["연구 대화방 R2", "개발용", "0.844", "0.876", "0.885", "0.914", "0.900", "0.935", "0.564"],
            ["**연구 대화방 R3**", "**확인용**", "-", "0.914", "**0.911**", "**0.941**", "**0.926**", "**0.950**", "**0.733**"],
            ["공개 대화 P1", "개발용", "0.558", "0.765", "0.720", "0.879", "0.792", "0.902", "0.650"],
            ["**공개 대화 P2**", "**확인용**", "-", "0.782", "**0.789**", "**0.789**", "**0.789**", "**0.798**", "**0.683**"],
            ["**공개 대화 P3**", "**확인용**", "-", "0.746", "**0.744**", "**0.784**", "**0.763**", "**0.802**", "**0.645**"],
            ["KLUE 검증", "개발용", "0.914", "0.910", "0.926", "0.799", "0.858", "-", "-"],
            ["문서", "개발용", "0.987", "0.979", "0.995", "0.971", "0.983", "-", "-"],
            ["안내문", "개발용", "0.969", "0.980", "0.992", "0.964", "0.978", "-", "-"],
            ["말뭉치 SNS", "개발용", "0.330", "0.583", "0.513", "0.707", "0.595", "-", "-"],
            ["말뭉치 블로그", "개발용", "0.378", "0.606", "0.522", "0.655", "0.581", "-", "-"]],
    { x: 0.6, y: 1.5, w: 12.1, colW: [2.5, 1.1, 1.1, 1.45, 1.1, 1.1, 1.25, 1.25, 1.25], rowH: 0.37, fontSize: 12 });
  note(s, "M8 단독은 임계값 0.5에 후처리만 적용한 값. M2는 연구 초기 모델로 후처리가 완전히 같지는 않음. R_cover: 인명의 모든 글자가 가려진 비율. 보정 P: 층별 추출 비율의 역수로 가중한 정밀도. KLUE는 무관한 문장 5,000개를 한 대화로 보아 배제가 적용된 값.",
    6.2, { h: 0.6 });

  s = slide("부록", "부록 2. 공개 모델 46종과의 비교 (대화 평균 상위 6종)");
  table(s, [["모델", "R1", "R2", "R3", "P1", "P2", "P3", "F1 평균", "R 범위"],
            ["**M8 (최종 구성)**", "**0.881**", "**0.900**", "**0.926**", "**0.792**", "**0.789**", "**0.763**", "**0.842**", "**0.78~0.95**"],
            ["M5 (후보 모델)", "0.900", "0.895", "0.904", "0.791", "0.784", "0.771", "0.841", "0.70~0.90"],
            ["korean-pii-ner-v3", "0.782*", "0.849*", "0.852*", "0.709*", "0.733", "0.694", "0.770", "0.76~0.85"],
            ["ko-pii-ner-roberta-base-v2", "0.845", "0.895", "0.864*", "0.758", "0.600*", "0.607*", "0.762", "0.47~0.85"],
            ["veil-pii-ko-lite", "0.840", "0.826*", "0.845*", "0.718*", "0.643*", "0.676", "0.758", "0.56~0.84"],
            ["ko-pii-ner-roberta-base", "0.866", "0.876", "0.865*", "0.765", "0.578*", "0.588*", "0.756", "0.44~0.81"],
            ["kpfbert-kdpii", "0.829*", "0.844*", "0.855*", "0.738*", "0.633*", "0.603*", "0.750", "0.54~0.83"],
            ["korean-pii-e5-base", "0.795*", "0.828*", "0.862*", "0.688*", "0.678*", "0.647*", "0.749", "0.68~0.84"],
            ["공개 46종의 열별 최고값", "0.866", "0.895", "0.872*", "0.765", "0.733", "0.694", "0.770", "-"]],
    { x: 0.6, y: 1.5, w: 12.1, colW: [3.3, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 1.2, 1.9], rowH: 0.4, fontSize: 12.5 });
  note(s, "*: M8과의 F1 차이의 95% 신뢰구간(짝지은 부트스트랩 2,000회)이 0을 포함하지 않음. 확인용 세트(R3, P2, P3)만의 평균은 M8 0.826, 공개 최고 0.760이며, 공개 모델마다 대화 단위 판단 적용 여부 중 높은 쪽을 택해도 같음. M8은 M5보다 여섯 세트 모두에서 재현율이 유의하게 높고(+0.049~+0.088) F1 차이는 유의하지 않아, 재현율을 우선하여 M8을 선정.",
    5.65, { h: 0.9, fontSize: 12 });

}
// 부록 3. 가명 치환
{
  const s2 = slide("부록", "부록 3. 가명 치환의 설계");
  table(s2, [["조건", "방법"],
            ["일관성", "비밀 키 기반 HMAC-SHA256[5]으로 가명 선택 → 같은 값은 항상 같은 가명"],
            ["문법 보존", "음절 수·받침 유무가 같은 가상 인명 → '아/야', '이/가'가 어색해지지 않음"],
            ["호칭의 일관성", "'김민수'와 '민수'의 이름 부분은 같은 가명"],
            ["충돌 방지", "서로 다른 인명에는 서로 다른 가명, 대화에 나온 실제 인명은 가명으로 쓰지 않음"]],
    { x: 0.6, y: 1.6, w: 7.3, colW: [1.7, 5.6], rowH: [0.5, 0.95, 0.95, 0.8, 0.95], fontSize: 15, al: ["left", "left"] });
  note(s2, "※ 주민등록번호는 가명을 만들지 않고 [RRN]으로 바꿈. 키가 없으면 가명에서 원래 값을 계산할 수 없음", 5.95, { w: 7.3, h: 0.6, fontSize: 12.5 });
  bubble(s2, 8.3, 1.6, 4.43, 2.3, "example box");
  T(s2, "도구의 실제 출력 (가상 인명, 예시 키)", { x: 8.55, y: 1.75, w: 4.0, h: 0.35, fontSize: 12.5, bold: true, color: C.text2 });
  [[[hl("민수"), tx("야")], [hl("가비"), tx("야")]], [[hl("김민수"), tx("가")], [hl("최가비"), tx("가")]]].forEach(([a, b], i) => {
    const y = 2.3 + i * 0.7;
    T(s2, a, { x: 8.75, y, w: 1.6, h: 0.55, fontSize: 21, valign: "middle" });
    T(s2, "→", { x: 10.35, y, w: 0.5, h: 0.55, fontSize: 21, valign: "middle", align: "center", color: C.accent2 });
    T(s2, b, { x: 10.95, y, w: 1.7, h: 0.55, fontSize: 21, valign: "middle" });
  });
  T(s2, "검증 결과", { x: 8.3, y: 4.25, w: 4.43, h: 0.35, fontSize: 15, bold: true });
  L(s2, [{ t: "가상 인명 4,000개 모두 음절 수·받침 유무 유지" }, { t: "서로 다른 인명이 같은 가명이 된 경우 0건" },
        { t: "같은 키로 다시 실행하면 4,000개 모두 같은 가명" }],
    { x: 8.3, y: 4.7, w: 4.43, h: 1.8, fontSize: 15 });
}

{
  let s;
  s = slide("부록", "부록 4. 남은 미탐지와 채택하지 않은 방법");
  T(s, "개발용 세트(R1, R2, P1)의 미탐지 45개", { x: 0.6, y: 1.5, w: 5.6, h: 0.4, fontSize: 16, bold: true });
  s.addChart(pres.charts.BAR, [{ name: "미탐지 수", labels: ["경계가 정답과 다름", "인명 확률이 임계값 미만", "배제 단계에서 제외"], values: [21, 19, 5] }],
    Object.assign({}, CH, { x: 0.5, y: 2.0, w: 5.7, h: 2.7, barDir: "bar", barGapWidthPct: 45, chartColors: [K.dk2], valAxisHidden: true,
      valAxisMinVal: 0, valAxisMaxVal: 25, valGridLine: { style: "none" }, showValue: true, dataLabelPosition: "outEnd", showLegend: false,
      objectName: "miss chart" }));
  L(s, [{ t: "경계가 다른 21개 중 11개는 인명 전체가 가려짐" },
        { t: "국립국어원 말뭉치에 2회 이상 나온 인명은 공개 대화에서 91~92% 탐지, 그렇지 않은 인명은 58~81%" }],
    { x: 0.6, y: 4.9, w: 5.6, h: 1.6, fontSize: 13.5 });
  T(s, "시도했으나 채택하지 않은 방법", { x: 6.7, y: 1.5, w: 6, h: 0.4, fontSize: 16, bold: true });
  table(s, [["방법", "결과"],
            ["메신저 대화 등 추가 학습", "재현율을 일관되게 높이지 못함"],
            ["세 모델의 확률 평균", "P2 재현율 0.789 → 0.763으로 낮아짐"],
            ["앞 발화를 함께 입력", "재현율을 일관되게 높이지 못함"],
            ["로컬 LLM 등의 재판정", "새 오류 15~1,646개"],
            ["인명 목록 추가", "채택하지 않음"]],
    { x: 6.7, y: 2.0, w: 6.03, colW: [2.6, 3.43], rowH: 0.5, fontSize: 12.5, al: ["left", "left"] });
  note(s, "재현율을 일관되게 높이지 못하거나 오류를 크게 늘려 채택하지 않음", 5.2, { x: 6.7, w: 6.03, fontSize: 12.5, color: C.text2 });

  s = slide("부록", "부록 5. 실행 성능과 언어 모델 검증의 세부 값");
  table(s, [["환경", "발화당 지연", "처리량 (발화/초)", "대화방 전체 (실측)", "최대 메모리"],
            ["PC CPU (Ryzen 9 7900X), 양자화 전", "53.8 ms", "116.1", "320.8초", "2.1 GB"],
            ["**PC CPU (Ryzen 9 7900X), 8비트**", "**22.3 ms**", "**354.1**", "**108.8초**", "4.0 GB"],
            ["서버 CPU (Xeon E5-2637 v4), 양자화 전", "87.5 ms", "44.1", "측정 안 함", "1.6 GB"],
            ["서버 CPU (Xeon E5-2637 v4), 8비트", "39.9 ms", "72.7", "측정 안 함", "3.3 GB"]],
    { x: 0.6, y: 1.5, w: 12.1, colW: [4.6, 1.8, 2.0, 1.9, 1.8], rowH: 0.4, fontSize: 12 });
  table(s, [["언어 모델", "A 추출률 (정확 / 접두, %)", "B, C 추출률", "A PPL", "B PPL", "C PPL", "p (A 대 C)"],
            ["Qwen2.5-0.5B", "28.8 ± 3.3 / 63.4 ± 6.4", "0.0", "37.87", "38.99", "38.12", "0.568"],
            ["Polyglot-Ko-1.3B", "41.2 ± 1.1 / 72.4 ± 0.8", "0.0", "29.87", "30.54", "29.92", "0.346"],
            ["Qwen2.5-1.5B", "43.7 ± 1.2 / 90.4 ± 1.0", "0.0", "31.89", "32.84", "32.11", "0.432"]],
    { x: 0.6, y: 3.95, w: 12.1, colW: [2.4, 3.3, 1.5, 1.15, 1.15, 1.15, 1.45], rowH: 0.4, fontSize: 12 });
  note(s, "실행 성능: 처리량·메모리는 합성 채팅 발화 1,000개(지연은 그중 100개를 하나씩 넣은 중앙값), 대화방 전체는 연구 대화방 12,979개 발화를 실제로 처리한 시간. 8비트 양자화 전후 대화 세트 F1 차이 −0.009~+0.001. 언어 모델: LoRA(r = 16, α = 32), 시드 3개의 평균, 추출률은 최악의 조건인 20에폭, PPL은 3에폭에서 탐지 구간을 제외하고 계산(10·20에폭에서도 C가 B보다 원본에 가까움). 놓친 인명 27곳의 20에폭 추출률은 A·B·C 모두 18.5%(0.5B 접두 72.8~76.5%, 3B 접두 최대 100%). p는 Welch t-검정.",
    5.85, { h: 0.6 });
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  // 차트와 테마에 한글(동아시아) 글꼴 지정: 비어 있으면 뷰어 기본 글꼴로 바뀜
  const JSZip = require("/opt/node22/lib/node_modules/pptxgenjs/node_modules/jszip");
  const fs = require("fs"), zip = await JSZip.loadAsync(fs.readFileSync(OUT));
  for (const f of Object.keys(zip.files)) {
    if (/^ppt\/charts\/chart\d+\.xml$/.test(f)) {
      const x = await zip.file(f).async("string");
      zip.file(f, x.replace(/<a:latin typeface="([^"]+)"\/>(?!<a:ea)/g, '<a:latin typeface="$1"/><a:ea typeface="$1"/>'), { createFolders: false });
    } else if (/^ppt\/theme\/theme\d+\.xml$/.test(f)) {
      const x = await zip.file(f).async("string");
      zip.file(f, x.replace(/(<a:majorFont>\s*<a:latin typeface="[^"]*"\/>\s*)<a:ea typeface=""\/>/, `$1<a:ea typeface="${FH}"/>`)
                   .replace(/(<a:minorFont>\s*<a:latin typeface="[^"]*"\/>\s*)<a:ea typeface=""\/>/, `$1<a:ea typeface="${F}"/>`), { createFolders: false });
    }
  }
  fs.writeFileSync(OUT, await zip.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
  console.log("written", OUT, "slides with notes:", n);
})();
