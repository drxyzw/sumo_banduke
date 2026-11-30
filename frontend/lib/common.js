// 全ページ共通: モデル名・色・段名・位置コードの日本語表示
export const MODELS = [
  {id: "stay", ja: "据え置き", base: true, color: "#8c8c8c", dash: "2,3"},
  {id: "net_half", ja: "勝ち越し幅×半枚", base: true, color: "#b0b0b0", dash: "6,3"},
  {id: "net_fit", ja: "勝ち越し幅の線形 (1本)", base: true, color: "#E69F00", dash: "6,3"},
  {id: "region_slope", ja: "位置帯別の傾き", base: true, color: "#CC79A7", dash: "6,3"},
  {id: "linear", ja: "線形 (交互作用)", base: false, color: "#0072B2", dash: null},
  {id: "lgbm", ja: "LightGBM", base: false, color: "#D55E00", dash: null},
  {id: "rf", ja: "ランダムフォレスト", base: false, color: "#009E73", dash: null}
];
export const MODEL_IDS = MODELS.map(m => m.id);
export const modelJa = Object.fromEntries(MODELS.map(m => [m.id, m.ja]));
export const modelColor = Object.fromEntries(MODELS.map(m => [m.id, m.color]));
export const modelDash = Object.fromEntries(MODELS.map(m => [m.id, m.dash]));
export const modelBase = Object.fromEntries(MODELS.map(m => [m.id, m.base]));

export const DIVISIONS = [
  {id: "all", ja: "全段"}, {id: "Makuuchi", ja: "幕内"}, {id: "Juryo", ja: "十両"}, {id: "Makushita", ja: "幕下"},
  {id: "Sandanme", ja: "三段目"}, {id: "Jonidan", ja: "序二段"}, {id: "Jonokuchi", ja: "序ノ口"}
];
export const divJa = Object.fromEntries(DIVISIONS.map(d => [d.id, d.ja]));

export const METRICS = [
  {id: "exact", ja: "完全一致率 (地位・枚数・東西まで一致)", fmt: ".1%", better: "high"},
  {id: "w1", ja: "±1枠以内の率", fmt: ".1%", better: "high"},
  {id: "mae", ja: "平均絶対誤差 (枠)", fmt: ".2f", better: "low"},
  {id: "qwk", ja: "QWK (段内の順位の二次重み付きκ)", fmt: ".3f", better: "high"},
  {id: "k_div", ja: "昇降κ (昇進/同じ/陥落)", fmt: ".3f", better: "high"},
  {id: "k_stat", ja: "関取の地位κ (横綱〜十両〜幕下以下)", fmt: ".3f", better: "high"}
];
export const metricById = Object.fromEntries(METRICS.map(m => [m.id, m]));

const CLASS_JA = {Y: "横綱", O: "大関", S: "関脇", K: "小結", M: "前頭", J: "十両", Ms: "幕下", Sd: "三段目", Jd: "序二段", Jk: "序ノ口"};
// 位置コード (例 "M5E") → {cls, num, side}
export function parseCode(code) {
  if (!code) return null;
  const m = /^([A-Za-z]+?)(\d+)([EW])$/.exec(code);
  return m ? {cls: m[1], num: +m[2], side: m[3]} : null;
}
// 位置コード → 「前頭5枚目 東」「大関2枚目 西」など。API の枚数だけでは張出と本来の2枚目を区別できないので、2以上は中立に「N枚目」と書く
export function codeJa(code) {
  const p = parseCode(code);
  if (!p) return "—";
  const side = p.side === "E" ? "東" : "西";
  const c = CLASS_JA[p.cls];
  if (["Y", "O", "S", "K"].includes(p.cls)) return `${c}${p.num > 1 ? p.num + "枚目" : ""} ${side}`;
  if (p.cls === "M" && p.num === 1) return `前頭筆頭 ${side}`;
  return `${c}${p.num}枚目 ${side}`;
}
export function codeRank(code) {   // 東西を除いた地位・枚数 (行ラベル)
  const p = parseCode(code);
  if (!p) return "";
  const c = CLASS_JA[p.cls];
  if (["Y", "O", "S", "K"].includes(p.cls)) return `${c}${p.num > 1 ? p.num + "枚目" : ""}`;
  if (p.cls === "M" && p.num === 1) return "前頭筆頭";
  return `${c}${p.num}枚目`;
}
export function bashoJa(b) {      // "202507" → "2025年7月場所"
  return `${b.slice(0, 4)}年${+b.slice(4)}月場所`;
}
export const DECADES = ["1960s", "1970s", "1980s", "1990s", "2000s", "2010s", "2020s"];
export const decJa = d => d === "all" ? "全期間" : d.replace("s", "年代");

export const FEATURE_JA = {
  wins: "勝ち星", losses: "負け星", net: "勝ち越し幅", win_rate: "勝率", absences: "休場日数", pos_a: "位置 (モデル区分内)",
  pos_b: "位置 (番付全体)", pos_c: "位置 (固定ラベル)", rank_number: "枚数", class_idx: "地位", kk: "勝ち越し", mk: "負け越し",
  full_kyujo: "全休", kyujo_any: "一部休場", yusho: "優勝", jun_yusho: "次点", sansho: "三賞", p1_wins: "前場所の勝ち星",
  p1_net: "前場所の勝ち越し幅", p1_pos_c: "前場所の位置", p2_wins: "2場所前の勝ち星", w3: "3場所の勝ち星合計", net3: "3場所の勝ち越し幅合計",
  sanyaku_w3: "三役での3場所勝ち星", kadoban: "角番", n_div_next: "次場所の段の人数 (オラクル)", n_div_t: "段の人数",
  d_cap: "段の人数の増減 (オラクル)", n_leave_div: "段を去る人数 (オラクル)", n_leave_mdiv: "モデル区分を去る人数 (オラクル)",
  n_strong_below: "下位の好成績者数", age: "年齢", career_basho: "キャリア (場所数)", n_seen: "番付登場回数", year: "年", month: "場所月",
  west: "西", draws: "引分", sched: "取組数"
};
export const featJa = f => FEATURE_JA[f] ?? f;

export function legend(ids, extra = {}) {
  const ms = MODELS.filter(m => ids.includes(m.id));
  return ms.map(m => `<span><span class="sw" style="border-top-color:${m.color};border-top-style:${m.dash ? "dashed" : "solid"}"></span>${m.ja}</span>`).join("");
}
