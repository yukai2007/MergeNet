// Rebuild with Node.js >=18 and pptxgenjs@3.12.0:
//   npm install --no-save pptxgenjs@3.12.0
//   node docs/MergeNet_32GPU_paper_briefing.zh-CN.js
const fs = require('fs');
const path = require('path');
const PptxGenJS = require('pptxgenjs');

const pptx = new PptxGenJS();
pptx.layout = 'LAYOUT_WIDE';
pptx.author = 'MergeNet research team';
pptx.company = 'Research briefing';
pptx.subject = 'Paper-first external baseline study and 32-GPU decision gate';
pptx.title = 'MergeNet：图像原生路由支撑能否形成更优 token-reduction Pareto？';
pptx.lang = 'zh-CN';
pptx.theme = {
  headFontFace: 'Microsoft YaHei',
  bodyFontFace: 'Microsoft YaHei',
  lang: 'zh-CN',
};
pptx.defineLayout({ name: 'MERGENET_WIDE', width: 13.333, height: 7.5 });
pptx.layout = 'MERGENET_WIDE';

const C = {
  paper: 'FFFDF8',
  paper2: 'F7F4ED',
  ink: '13263A',
  muted: '617080',
  teal: '287C67',
  tealPale: 'DCEFE7',
  blue: '2B6F9F',
  bluePale: 'DFEEF7',
  coral: 'DF6B57',
  coralPale: 'F7DFD9',
  gold: 'D69B28',
  goldPale: 'F7EBC9',
  gray: 'EEF1EF',
  white: 'FFFFFF',
  line: 'D6DCD9',
  darkGray: '435466',
};

const STATUS = {
  Completed: { fill: C.tealPale, color: C.teal },
  Pilot: { fill: C.goldPale, color: C.gold },
  Planned: { fill: C.bluePale, color: C.blue },
};

const Shape = pptx.ShapeType;
const deckDir = fs.existsSync(path.join(__dirname, 'assets'))
  ? __dirname
  : path.resolve(__dirname, '..');
const asset = (name) => path.join(deckDir, 'assets', name);
const defaultOut = path.basename(__dirname) === 'work'
  ? path.join(__dirname, 'output', 'MergeNet_32GPU_paper_briefing.zh-CN.pptx')
  : path.join(__dirname, 'MergeNet_32GPU_paper_briefing.zh-CN.pptx');
const outPath = process.argv[2] || defaultOut;

function tx(slide, text, x, y, w, h, opts = {}) {
  slide.addText(text, {
    x, y, w, h,
    fontFace: 'Microsoft YaHei',
    fontSize: 16,
    color: C.ink,
    margin: 0,
    breakLine: false,
    valign: 'mid',
    ...opts,
  });
}

function rect(slide, x, y, w, h, fill, radius = 0.12, line = fill) {
  slide.addShape(radius > 0 ? Shape.roundRect : Shape.rect, {
    x, y, w, h,
    rectRadius: radius,
    fill: { color: fill },
    line: { color: line, width: line === fill ? 0.5 : 1 },
  });
}

function line(slide, x, y, w, h, color = C.line, width = 1.2, endArrowType) {
  const options = { x, y, w, h, line: { color, width } };
  if (endArrowType) options.line.endArrowType = endArrowType;
  slide.addShape(Shape.line, options);
}

function circle(slide, x, y, d, fill, textValue = '', color = C.white, fs = 12) {
  slide.addShape(Shape.ellipse, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill } });
  if (textValue) tx(slide, textValue, x, y, d, d, { fontSize: fs, bold: true, color, align: 'center' });
}

function statusPill(slide, textValue, x, y, w = 1.12) {
  const s = STATUS[textValue];
  rect(slide, x, y, w, 0.28, s.fill, 0.14, s.fill);
  tx(slide, textValue, x, y + 0.005, w, 0.27, { fontSize: 9.5, bold: true, color: s.color, align: 'center' });
}

function tag(slide, textValue, x, y, w, fill, color = C.ink) {
  rect(slide, x, y, w, 0.28, fill, 0.14, fill);
  tx(slide, textValue, x, y + 0.01, w, 0.26, { fontSize: 9.5, bold: true, color, align: 'center' });
}

function addHeader(slide, section, title, subtitle, page) {
  slide.background = { color: C.paper };
  tx(slide, `MERGENET · ${section}`, 0.58, 0.27, 4.4, 0.22, { fontSize: 9.5, bold: true, color: C.teal, charSpacing: 1.6 });
  tx(slide, title, 0.58, 0.54, 11.95, 0.48, { fontSize: 25, bold: true, color: C.ink, breakLine: false });
  if (subtitle) tx(slide, subtitle, 0.58, 1.06, 11.95, 0.30, { fontSize: 11.5, color: C.muted });
  tx(slide, `${page} / 16`, 12.03, 7.20, 0.72, 0.17, { fontSize: 8.5, color: C.muted, align: 'right' });
}

function addFooter(slide, citation) {
  line(slide, 0.58, 7.05, 12.17, 0, C.line, 0.6);
  tx(slide, citation, 0.58, 7.08, 11.25, 0.27, { fontSize: 6.5, color: C.muted, valign: 'top' });
}

function callout(slide, x, y, w, h, value, label, accent = C.teal, pale = C.tealPale) {
  rect(slide, x, y, w, h, pale, 0.14, pale);
  tx(slide, value, x + 0.18, y + 0.13, w - 0.36, 0.39, { fontSize: 22, bold: true, color: accent });
  tx(slide, label, x + 0.18, y + 0.54, w - 0.36, h - 0.65, { fontSize: 10.5, color: C.darkGray, valign: 'top' });
}

function dotLine(slide, x, y, w, textValue, color = C.teal, fs = 11.5) {
  circle(slide, x, y + 0.07, 0.11, color);
  tx(slide, textValue, x + 0.22, y, w - 0.22, 0.31, { fontSize: fs, color: C.ink, valign: 'top' });
}

function containBox(imgW, imgH, x, y, w, h) {
  const s = Math.min(w / imgW, h / imgH);
  const rw = imgW * s;
  const rh = imgH * s;
  return { x: x + (w - rw) / 2, y: y + (h - rh) / 2, w: rw, h: rh };
}

function imageContained(slide, name, imgW, imgH, x, y, w, h) {
  const b = containBox(imgW, imgH, x, y, w, h);
  const altText = name.replace(/\.[^.]+$/, '').replaceAll('_', ' ');
  slide.addImage({ path: asset(name), altText, ...b });
}

function stageLabel(slide, x, y, num, label, color, pale) {
  circle(slide, x, y, 0.34, color, num, C.white, 10);
  tx(slide, label, x + 0.45, y - 0.01, 1.65, 0.36, { fontSize: 11, bold: true, color });
  rect(slide, x, y + 0.49, 2.22, 0.08, pale, 0.04, pale);
}

// 1. Cover
{
  const s = pptx.addSlide();
  s.background = { color: C.paper };
  rect(s, 0, 0, 13.333, 0.16, C.teal, 0, C.teal);
  tx(s, 'MERGENET · 32-GPU CO-AUTHOR BRIEFING', 0.72, 0.55, 7.0, 0.28, { fontSize: 10.5, bold: true, color: C.teal, charSpacing: 1.8 });
  tx(s, '图像原生路由支撑，能否形成\n更优的 token-reduction Pareto？', 0.72, 1.14, 8.55, 1.55, { fontSize: 31, bold: true, color: C.ink, valign: 'top', breakLine: true });
  tx(s, '论文问题优先 · 外部方法同协议验证 · 分阶段使用 32 卡', 0.74, 2.93, 8.5, 0.42, { fontSize: 15, color: C.darkGray });
  rect(s, 0.72, 3.60, 7.70, 1.08, C.coralPale, 0.16, C.coralPale);
  tx(s, '当前结论：值得做严格验证；尚未证明 SOTA', 0.98, 3.79, 7.18, 0.36, { fontSize: 19.5, bold: true, color: C.coral });
  tx(s, '请求批准正式 Wave 1，用结果决定后续波次，而不是为既定结论背书。', 0.98, 4.18, 7.18, 0.26, { fontSize: 11.5, color: C.ink });

  // decision motif
  rect(s, 9.35, 0.78, 3.24, 5.78, C.ink, 0.18, C.ink);
  tx(s, 'DECISION', 9.72, 1.13, 2.5, 0.26, { fontSize: 10, bold: true, color: C.gold, charSpacing: 1.7 });
  tx(s, '4 × 8 GPU', 9.72, 1.65, 2.5, 0.54, { fontSize: 28, bold: true, color: C.white });
  tx(s, '四个独立作业\n不改变全局 batch 合同', 9.72, 2.23, 2.44, 0.70, { fontSize: 12.5, color: 'D9E3E8', valign: 'top', breakLine: true });
  line(s, 9.72, 3.16, 2.45, 0, '506577', 0.8);
  statusPill(s, 'Completed', 9.72, 3.48, 1.12);
  tx(s, '机制证据 / 工程门', 10.98, 3.47, 1.30, 0.30, { fontSize: 9.8, color: C.white });
  statusPill(s, 'Pilot', 9.72, 4.02, 1.12);
  tx(s, 'ImageNet 早期轨迹', 10.98, 4.01, 1.30, 0.30, { fontSize: 9.8, color: C.white });
  statusPill(s, 'Planned', 9.72, 4.56, 1.12);
  tx(s, '外部 matched 比较', 10.98, 4.55, 1.35, 0.30, { fontSize: 9.8, color: C.white });
  rect(s, 9.72, 5.28, 2.35, 0.72, C.gold, 0.13, C.gold);
  tx(s, '批准正式 Wave 1', 9.84, 5.43, 2.10, 0.38, { fontSize: 12, bold: true, color: C.white, align: 'center' });
  tx(s, '数据截至 2026-08-28 · 论文口径审计版', 0.74, 6.86, 8.2, 0.25, { fontSize: 9.5, color: C.muted });
  tx(s, '1 / 16', 12.03, 7.20, 0.72, 0.17, { fontSize: 8.5, color: C.muted, align: 'right' });
}

// 2. Paper question
{
  const s = pptx.addSlide();
  addHeader(s, '01 · PAPER QUESTION', '先回答论文问题，不从实现故事倒推贡献', '一个可证伪的主假设，拆成三个彼此不能替代的证据层。', 2);
  rect(s, 0.72, 1.60, 11.90, 1.25, C.ink, 0.17, C.ink);
  tx(s, '主假设', 0.98, 1.83, 1.0, 0.30, { fontSize: 12, bold: true, color: C.gold });
  tx(s, '在固定全局 token 预算下，把 learned soft routing 限制到原始 2-D patch 网格的有效边，\n能否比最强公开 token reduction 方法保留更多视觉信息，同时不牺牲真实效率？', 2.02, 1.78, 10.10, 0.72, { fontSize: 17.5, bold: true, color: C.white, valign: 'top', breakLine: true });

  const cards = [
    ['01', '几何机制', 'R3 vs Global / Flat', '内部消融回答“为什么”', C.teal, C.tealPale],
    ['02', '外部竞争力', 'DTEM / ToMe / modern', '同协议结果承载论文主张', C.coral, C.coralPale],
    ['03', '文献坐标', '官方 p16 原生协议', '只做背景，不假装同表排名', C.blue, C.bluePale],
  ];
  cards.forEach((c, i) => {
    const x = 0.72 + i * 4.05;
    rect(s, x, 3.25, 3.76, 2.75, c[5], 0.17, c[5]);
    circle(s, x + 0.24, 3.52, 0.48, c[4], c[0], C.white, 11);
    tx(s, c[1], x + 0.88, 3.48, 2.55, 0.38, { fontSize: 18, bold: true, color: c[4] });
    tx(s, c[2], x + 0.27, 4.15, 3.20, 0.36, { fontSize: 13, bold: true, color: C.ink, align: 'center' });
    line(s, x + 0.40, 4.72, 2.96, 0, 'C9D3D0', 0.8);
    tx(s, c[3], x + 0.32, 4.95, 3.10, 0.58, { fontSize: 11.5, color: C.darkGray, align: 'center', valign: 'top' });
  });
  rect(s, 0.72, 6.25, 11.90, 0.48, C.paper2, 0.12, C.paper2);
  tx(s, '判定原则：内部 Global / Flat 不能替代外部 baseline；公开数字不能替代 matched run。', 0.98, 6.34, 11.38, 0.29, { fontSize: 12.5, bold: true, color: C.ink, align: 'center' });
  addFooter(s, '可执行协议：COAUTHOR_32GPU_HANDOFF.zh-CN.md；外部方法边界：docs/EXTERNAL_BASELINE_POSITIONING.md（cutoff 2026-08-28）。');
}

// 3. Lineage
{
  const s = pptx.addSlide();
  addHeader(s, '02 · RELATED WORK', '我们站在一条成熟的方法谱系上', '剪枝、合并、可学习速率、信息保护和空间先验都已有工作；我们的空白必须更窄。', 3);
  line(s, 1.00, 3.26, 11.15, 0, C.line, 3);
  const events = [
    {x:1.05, year:'2021–22', title:'动态 token / latent', names:'DynamicViT · EViT\nTokenLearner · TCFormer', color:C.blue, pale:C.bluePale, top:false},
    {x:3.55, year:'2023', title:'快速全局合并', names:'ToMe\nproportional attention', color:C.teal, pale:C.tealPale, top:true},
    {x:5.76, year:'2023', title:'学习层间速率', names:'DiffRate\nprune + merge schedule', color:C.gold, pale:C.goldPale, top:false},
    {x:7.98, year:'2024', title:'学习合并特征', names:'DTEM\n64-D decoupled metric', color:C.coral, pale:C.coralPale, top:true},
    {x:10.22, year:'2024–26', title:'信息 / 空间 / 恢复', names:'MCTF · PiToMe · ALGM\nPM-ViT · MergeVQ', color:C.teal, pale:C.tealPale, top:false},
  ];
  events.forEach((e) => {
    circle(s, e.x, 3.07, 0.38, e.color);
    const y = e.top ? 1.65 : 3.72;
    const h = 1.20;
    line(s, e.x + 0.19, e.top ? 2.85 : 3.44, 0, e.top ? -0.40 : 0.28, e.color, 1.2);
    rect(s, e.x - 0.30, y, 2.08, h, e.pale, 0.13, e.pale);
    tx(s, e.year, e.x - 0.08, y + 0.13, 1.52, 0.25, { fontSize: 10, bold: true, color: e.color, align: 'center' });
    tx(s, e.title, e.x - 0.10, y + 0.42, 1.60, 0.27, { fontSize: 11.5, bold: true, color: C.ink, align: 'center' });
    tx(s, e.names, e.x - 0.12, y + 0.73, 1.68, 0.38, { fontSize: 8.7, color: C.darkGray, align: 'center', valign: 'top', breakLine: true });
  });
  rect(s, 0.92, 5.36, 11.45, 1.20, C.coralPale, 0.15, C.coralPale);
  tx(s, 'FIRST-CLAIM BLOCKERS', 1.17, 5.56, 1.95, 0.24, { fontSize: 10.5, bold: true, color: C.coral, charSpacing: 0.8 });
  tx(s, '空间 / local：DSM · ALGM · GTP-ViT · Token Adapter · PM-ViT · CubistMerge · NAP/MAT', 3.08, 5.51, 8.86, 0.31, { fontSize: 11.4, bold: true, color: C.ink });
  tx(s, 'latent / recovery：TokenLearner · LookupViT · MergeVQ', 3.08, 5.88, 8.86, 0.28, { fontSize: 10.7, bold: true, color: C.darkGray });
  tx(s, '所以问题不是“是否首次 spatial”，而是：DTEM-style learned router 的可达支撑是否应由原图 true-grid R3 约束？', 1.19, 6.23, 10.95, 0.26, { fontSize: 10.8, color: C.coral, align: 'center', bold: true });
  addFooter(s, '一手来源：DynamicViT / TokenLearner (NeurIPS 2021)；TCFormer (CVPR 2022)；ToMe (ICLR 2023, facebookresearch/ToMe)；DiffRate (ICCV 2023)；DTEM (NeurIPS 2024, movinghoon/DTEM)；ALGM/MCTF/PiToMe/PM-ViT/MergeVQ 官方论文。');
}

// 4. DTEM predecessor
{
  const s = pptx.addSlide();
  addHeader(s, '03 · CLOSEST PREDECESSOR', 'DTEM 是直接前身，不是脚注', '公开 MergeNet 源码沿用 DTEM 的 64-D decoupled merge embedding；新贡献必须从这个起点陈述。', 4);
  tag(s, 'INHERITED · PRIOR WORK', 0.76, 1.54, 2.10, C.coralPale, C.coral);
  const nodes = [
    ['ViT\nfeatures', 0.84, C.paper2, C.ink],
    ['64-D decoupled\nmerge embedding', 2.67, C.coralPale, C.coral],
    ['relaxed\nsoft grouping', 5.12, C.coralPale, C.coral],
    ['hard merge\nat inference', 7.31, C.paper2, C.ink],
  ];
  nodes.forEach((n, i) => {
    rect(s, n[1], 2.13, i === 1 ? 2.08 : 1.67, 0.91, n[2], 0.15, n[2]);
    tx(s, n[0], n[1] + 0.10, 2.25, (i === 1 ? 1.88 : 1.47), 0.64, { fontSize: 11.5, bold: true, color: n[3], align: 'center', breakLine: true });
    if (i < nodes.length - 1) {
      const nextX = nodes[i + 1][1];
      line(s, n[1] + (i === 1 ? 2.08 : 1.67), 2.58, nextX - (n[1] + (i === 1 ? 2.08 : 1.67)) - 0.09, 0, C.muted, 1.5, 'triangle');
    }
  });
  rect(s, 9.48, 1.70, 3.07, 1.73, C.ink, 0.17, C.ink);
  tx(s, 'DTEM 已经证明', 9.75, 1.94, 2.53, 0.32, { fontSize: 13, bold: true, color: C.gold });
  tx(s, '学习独立的 merge metric\n可优于直接用 ViT key', 9.75, 2.37, 2.53, 0.68, { fontSize: 15, bold: true, color: C.white, breakLine: true, valign: 'top' });

  tag(s, 'WHAT DTEM DOES NOT CONTAIN', 0.76, 3.71, 2.40, C.tealPale, C.teal);
  const deltas = [
    ['①', '原始网格 R3 支撑', '先屏蔽非法边，再排名 / 归一化 / 传输'],
    ['②', 'dense-local → latent-global', '把全分辨率局部建模与短序列全局建模分段'],
    ['③', '固定 carrier + recovery', '392 carriers；代表 token cross-attend 完整 local K/V'],
  ];
  deltas.forEach((d, i) => {
    const x = 0.78 + i * 4.04;
    rect(s, x, 4.18, 3.74, 1.55, C.tealPale, 0.15, C.tealPale);
    circle(s, x + 0.22, 4.42, 0.38, C.teal, d[0], C.white, 10);
    tx(s, d[1], x + 0.74, 4.37, 2.70, 0.33, { fontSize: 13, bold: true, color: C.teal });
    tx(s, d[2], x + 0.24, 4.88, 3.25, 0.60, { fontSize: 10.5, color: C.darkGray, valign: 'top' });
  });
  rect(s, 0.78, 6.04, 11.84, 0.54, C.goldPale, 0.13, C.goldPale);
  tx(s, '这些模块不是各自 first：latent / clustering 已有 TokenLearner、TCFormer；recovery 已有 PM-ViT、MergeVQ。\n主张是 true-grid R3 support + fixed carriers + local→latent 的组合及其因果消融。', 1.02, 6.08, 11.34, 0.45, { fontSize: 10.8, bold: true, color: C.ink, align: 'center', breakLine: true });
  addFooter(s, 'DTEM：Learning to Merge Tokens via Decoupled Embedding for Efficient Vision Transformers, NeurIPS 2024；官方仓库 movinghoon/DTEM；本地 locked commit 13f20463…（无 LICENSE 文件）。');
}

// 5. Gap
{
  const s = pptx.addSlide();
  addHeader(s, '04 · PRECISE GAP', '差异不在“更聪明地打分”，而在路由支撑集合', '排序前先决定哪些边可以存在；这是可解释、可测试、可被否证的结构假设。', 5);

  // left: global semantic graph
  rect(s, 0.74, 1.62, 5.63, 4.66, C.paper2, 0.17, C.paper2);
  tag(s, 'COMMON: GLOBAL / SEMANTIC SUPPORT', 1.00, 1.88, 2.92, C.gray, C.darkGray);
  tx(s, '候选边先全局开放，再由相似度 / 重要性选择', 1.01, 2.31, 4.98, 0.35, { fontSize: 13, bold: true, color: C.ink });
  const ptsA = [[1.28,3.00],[2.10,2.88],[2.88,3.36],[3.64,2.82],[4.52,3.28],[5.32,2.92],[1.62,4.10],[2.55,4.34],[3.44,4.06],[4.25,4.55],[5.45,4.06]];
  [[0,5],[1,8],[2,9],[3,6],[4,10],[6,4],[7,3],[8,0],[9,1],[10,2]].forEach(([a,b]) => line(s, ptsA[a][0]+0.10,ptsA[a][1]+0.10,ptsA[b][0]-ptsA[a][0],ptsA[b][1]-ptsA[a][1], 'A8B4BB', 0.8));
  ptsA.forEach((p,i) => circle(s,p[0],p[1],0.20,i%3===0?C.coral:C.muted));
  tx(s, '空间连续性不是硬约束', 1.13, 5.25, 4.84, 0.36, { fontSize: 14, bold: true, color: C.coral, align: 'center' });
  tx(s, 'ToMe 明确指出：合并区域不保证空间连续', 1.13, 5.67, 4.84, 0.26, { fontSize: 10.5, color: C.muted, align: 'center' });

  // right: 2D grid support
  rect(s, 6.72, 1.62, 5.90, 4.66, C.tealPale, 0.17, C.tealPale);
  tag(s, 'MERGENET: TRUE-2D R3 SUPPORT', 6.98, 1.88, 2.80, C.teal, C.white);
  tx(s, '只允许原始 28×28 网格上的欧氏 R≤3 边', 6.98, 2.31, 5.12, 0.35, { fontSize: 13, bold: true, color: C.ink });
  const gx = 7.43, gy = 2.88, step = 0.43;
  for (let r=0;r<7;r++) for(let c=0;c<9;c++) {
    const d = Math.sqrt((r-3)*(r-3)+(c-4)*(c-4));
    const fill = d <= 3 ? (d < 0.1 ? C.coral : C.teal) : 'B8C9C3';
    circle(s, gx+c*step, gy+r*step, d < 0.1 ? 0.19 : 0.12, fill);
  }
  circle(s, gx+4*step-0.44, gy+3*step-0.44, 1.07, C.paper, '', C.white);
  s.addShape(Shape.ellipse, { x: gx+4*step-0.47, y: gy+3*step-0.47, w:1.13,h:1.13, fill:{color:C.white,transparency:100}, line:{color:C.gold,width:2,dash:'dash'} });
  circle(s, gx+4*step, gy+3*step, 0.22, C.coral);
  tx(s, '非法边 = 0 概率，不进入 softmax', 7.07, 5.25, 5.20, 0.36, { fontSize: 14, bold: true, color: C.teal, align: 'center' });
  tx(s, 'LocalBlock 的序列窗口 ≠ true-2D 创新；创新指 DTEM routing geometry。', 7.03, 5.64, 5.28, 0.44, { fontSize: 10.2, color: C.darkGray, align: 'center' });

  rect(s, 0.74, 6.47, 11.88, 0.36, C.coralPale, 0.10, C.coralPale);
  tx(s, '可证伪预测：在 token/MAC matched 条件下，R3 应优于 DTEM/ToMe 的全局支撑，同时保持可测效率。', 0.98, 6.52, 11.40, 0.24, { fontSize: 11.5, bold: true, color: C.ink, align: 'center' });
  addFooter(s, 'ToMe ICLR 2023 PDF p18：merged regions need not be spatially contiguous；DTEM NeurIPS 2024 pp2–5；MergeNet true-2D 实现与 invariant tests：release b76e2bbb…。');
}

// 6. Architecture
{
  const s = pptx.addSlide();
  addHeader(s, '05 · FINAL ARCHITECTURE', '最终版：DTEM-style learned metric + true-2D transport + hybrid backbone', '继承组件与新增组件用颜色分开；所有模块均为 PowerPoint 原生可编辑图形。', 6);
  tag(s, '输入 / 主干', 0.77, 1.50, 1.10, C.gray, C.darkGray);
  tag(s, '继承 DTEM', 2.02, 1.50, 1.24, C.coralPale, C.coral);
  tag(s, 'MergeNet 新增', 3.41, 1.50, 1.42, C.tealPale, C.teal);
  tag(s, '预算 / 输出', 4.98, 1.50, 1.32, C.goldPale, C.gold);

  const y = 2.20;
  const flow = [
    {x:0.58,w:1.15,t:'224²\nimage',fill:C.paper2,c:C.ink,lab:'INPUT'},
    {x:1.92,w:1.12,t:'p8\n28×28',fill:C.paper2,c:C.ink,lab:'784 PATCHES'},
    {x:3.24,w:1.42,t:'6 × dense\nlocal blocks',fill:C.tealPale,c:C.teal,lab:'FULL TOKENS'},
    {x:4.88,w:1.48,t:'64-D learned\nmerge metric',fill:C.coralPale,c:C.coral,lab:'DTEM PRIOR'},
    {x:6.59,w:1.55,t:'true-2D R3\nsparse transport',fill:C.tealPale,c:C.teal,lab:'NEW SUPPORT'},
    {x:8.38,w:1.23,t:'392\ncarriers',fill:C.goldPale,c:C.gold,lab:'FIXED BUDGET'},
    {x:9.84,w:1.39,t:'full-feature\ncross-attn',fill:C.tealPale,c:C.teal,lab:'RECOVERY'},
    {x:11.44,w:1.29,t:'6 × global\nlatent blocks',fill:C.bluePale,c:C.blue,lab:'CLASSIFIER'},
  ];
  flow.forEach((f,i) => {
    rect(s,f.x,y,f.w,1.15,f.fill,0.15,f.fill);
    tx(s,f.lab,f.x+0.05,y+0.10,f.w-0.10,0.20,{fontSize:7.8,bold:true,color:f.c,align:'center',charSpacing:0.8});
    tx(s,f.t,f.x+0.08,y+0.38,f.w-0.16,0.58,{fontSize:11.3,bold:true,color:f.c,align:'center',breakLine:true,valign:'mid'});
    if(i<flow.length-1) line(s,f.x+f.w,y+0.57,flow[i+1].x-(f.x+f.w)-0.08,0,C.muted,1.4,'triangle');
  });

  // three contribution bands
  stageLabel(s,0.78,4.02,'A','密集局部理解',C.teal,C.tealPale);
  stageLabel(s,4.27,4.02,'B','几何约束路由',C.coral,C.coralPale);
  stageLabel(s,7.76,4.02,'C','载体瓶颈与恢复',C.gold,C.goldPale);
  stageLabel(s,10.76,4.02,'D','短序列全局建模',C.blue,C.bluePale);
  tx(s,'局部块仍在 784 tokens\n先保护视觉细节',0.80,4.78,2.60,0.75,{fontSize:11.5,bold:true,color:C.ink,align:'center',breakLine:true,valign:'top'});
  tx(s,'R3 有效边先验\n再做 soft transport',4.31,4.78,2.54,0.75,{fontSize:11.5,bold:true,color:C.ink,align:'center',breakLine:true,valign:'top'});
  tx(s,'固定 392 carriers\n回看完整 local K/V',7.73,4.78,2.58,0.75,{fontSize:11.5,bold:true,color:C.ink,align:'center',breakLine:true,valign:'top'});
  tx(s,'昂贵全局块只跑\n压缩后的 latent',10.55,4.78,2.30,0.75,{fontSize:11.5,bold:true,color:C.ink,align:'center',breakLine:true,valign:'top'});

  rect(s,0.78,5.88,11.98,0.77,C.ink,0.14,C.ink);
  tx(s,'论文创新 = true-grid R3 support × fixed carriers × local→latent 的组合及因果消融。\nDTEM metric、latent bottleneck 和 recovery 各自都有 prior art，不能单独声称新颖。',1.05,5.98,11.44,0.54,{fontSize:11.7,bold:true,color:C.white,align:'center',breakLine:true});
  addFooter(s,'实现锚点：MergeNet release b76e2bbb…；DTEM: movinghoon/DTEM 13f20463…；latent / recovery prior：TokenLearner (NeurIPS 2021)、TCFormer (CVPR 2022)、PM-ViT、MergeVQ (CVPR 2025)。');
}

// 7. Claim ladder
{
  const s = pptx.addSlide();
  addHeader(s, '06 · CONTRIBUTION CONTRACT', '创新点按“继承 → 新机制 → 新架构 → 实证主张”分级', '每一层只在对应证据完成后升级措辞，避免论文 claim 先于实验。', 7);
  const rows = [
    {y:1.56,n:'A',ttl:'继承基础',txt:'DTEM-style decoupled embedding 让 merge routing 可学习。',evi:'PRIOR WORK',fill:C.coralPale,c:C.coral,state:'Completed'},
    {y:2.70,n:'B',ttl:'新机制',txt:'在原始图像网格上约束 learned routing 的 true-2D R3 support。',evi:'CIFAR MECHANISM',fill:C.tealPale,c:C.teal,state:'Completed'},
    {y:3.84,n:'C',ttl:'组合架构',txt:'R3 support × fixed carriers × dense-local→latent-global 的受控组合。',evi:'IMAGENET PILOT',fill:C.goldPale,c:C.gold,state:'Pilot'},
    {y:4.98,n:'D',ttl:'外部竞争力',txt:'在 matched p8 下形成优于最强复现外部方法的 accuracy–cost Pareto 点。',evi:'EXTERNAL STUDY',fill:C.bluePale,c:C.blue,state:'Planned'},
  ];
  rows.forEach((r,i)=>{
    circle(s,0.80,r.y+0.15,0.54,r.c,r.n,C.white,16);
    rect(s,1.55,r.y,10.94,0.92,r.fill,0.14,r.fill);
    tx(s,r.ttl,1.80,r.y+0.16,1.35,0.28,{fontSize:14,bold:true,color:r.c});
    tx(s,r.txt,3.15,r.y+0.14,6.60,0.34,{fontSize:12.3,bold:true,color:C.ink});
    tx(s,r.evi,3.15,r.y+0.52,3.5,0.19,{fontSize:8.2,bold:true,color:r.c,charSpacing:1.0});
    statusPill(s,r.state,10.96,r.y+0.30,1.12);
    if(i<rows.length-1) line(s,1.07,r.y+0.69,0,0.47,C.line,2);
  });
  rect(s,0.78,6.26,11.72,0.48,C.coralPale,0.12,C.coralPale);
  tx(s,'今天只能支持 B/C 的动机与可行性；D 尚未发生，因此不能写“我们已超过 SOTA”。',1.00,6.35,11.28,0.29,{fontSize:12.5,bold:true,color:C.coral,align:'center'});
  addFooter(s,'Claim 边界：docs/EXTERNAL_BASELINE_POSITIONING.md；一手 lineage：DTEM NeurIPS 2024 与 ToMe ICLR 2023。');
}

// 8. Competitor matrix
{
  const s = pptx.addSlide();
  addHeader(s, '07 · COMPETITOR LANDSCAPE', '外部 baseline 按科学轴比较，而不是挑一个容易赢的对手', '主表必须包含 DTEM、ToMe 和至少一个现代强 comparator；Global/Flat 只属于机制消融。', 8);
  const x0=0.52,y0=1.55;
  const widths=[1.05,1.08,1.00,1.52,0.92,1.12,1.95,1.55,1.67];
  const headers=['方法','家族','学习\nmerge 特征','路由支撑','预算','恢复 / 融合','官方 ImageNet 协议','官方代码 / license','论文角色'];
  let xx=x0;
  headers.forEach((h,i)=>{rect(s,xx,y0,widths[i],0.60,C.ink,0.02,C.ink);tx(s,h,xx+0.03,y0+0.04,widths[i]-0.06,0.52,{fontSize:8.7,bold:true,color:C.white,align:'center',breakLine:true});xx+=widths[i];});
  const data=[
    ['ToMe','hard merge','否','global cosine','fixed r','size weighted','scratch 300e / OTS','official / CC-NC','P0 必选'],
    ['DTEM','soft→hard','64-D','global bipartite','fixed r','size weighted','pretrained + 30e FT','official / no license','直接前身'],
    ['MCTF','fusion','否','global criteria','fixed r','bidirectional','pretrained + 30e FT','official / MIT','强候选'],
    ['PiToMe','merge','否','semantic energy','fixed ratio','size weighted','pretrained OTS / retrain','official / CC-NC','强候选'],
    ['DiffRate','prune+merge','rate proxy','global','learned','merge+prune','3e search + 30e FT','official / no license','正交候选'],
    ['ALGM','local→global','否','2×2 then global','adaptive','unmerge','segmentation','official / audit pending','空间 prior'],
    ['PM-ViT','prune+merge','矩阵','learned global','keep rate','reconstruct','pretrained + distill FT','official / Apache-2.0','恢复 prior'],
    ['MergeNet','soft route','64-D','true-2D R3','392 fixed','cross-attn','scratch 300e p8 target','local / Apache-2.0','目标方法'],
  ];
  const rh=0.515;
  data.forEach((row,r)=>{
    const y=y0+0.60+r*rh;
    const isMain=['ToMe','DTEM','MergeNet'].includes(row[0]);
    const fill=row[0]==='MergeNet'?C.tealPale:(row[0]==='DTEM'?C.coralPale:(isMain?C.bluePale:(r%2?C.paper2:C.white)));
    xx=x0;
    row.forEach((v,i)=>{
      rect(s,xx,y,widths[i],rh,fill,0,C.line);
      tx(s,v,xx+0.04,y+0.035,widths[i]-0.08,rh-0.07,{fontSize:i===6||i===7?7.1:7.8,bold:isMain&&(i===0||i===8),color:i===0?(row[0]==='MergeNet'?C.teal:(row[0]==='DTEM'?C.coral:C.blue)):C.ink,align:i===0?'left':'center'});
      xx+=widths[i];
    });
  });
  const yy=5.77;
  rect(s,0.72,yy,7.50,0.73,C.gray,0.13,C.gray);
  tx(s,'内部机制消融（不进入外部主表）',0.97,yy+0.12,2.28,0.24,{fontSize:11,bold:true,color:C.darkGray});
  tag(s,'Global support',3.32,yy+0.13,1.42,C.white,C.darkGray);
  tag(s,'Flat ±8 window',4.90,yy+0.13,1.47,C.white,C.darkGray);
  tx(s,'回答 geometry，不回答 SOTA',6.55,yy+0.14,1.42,0.28,{fontSize:9.5,bold:true,color:C.coral,align:'center'});
  rect(s,8.46,yy,4.10,0.73,C.goldPale,0.13,C.goldPale);
  tx(s,'P0 最小主表：DTEM + ToMe + modern strong + Dense + R3',8.72,yy+0.11,3.58,0.48,{fontSize:10.5,bold:true,color:C.ink,align:'center'});
  addFooter(s,'方法与许可证边界：docs/EXTERNAL_BASELINE_POSITIONING.md。P0：DTEM（直接前身）→ ToMe（scratch anchor）→ MCTF/PiToMe → DiffRate。');
}

// 9. Published context
{
  const s = pptx.addSlide();
  addHeader(s, '08 · PUBLISHED CONTEXT', '官方 p16 数字与 matched p8 计划必须分栏', '两侧 patch size、初始化、训练和 FLOPs 口径不同；这页提供坐标，不制造排行榜。', 9);
  rect(s,0.68,1.55,7.02,4.93,C.bluePale,0.16,C.bluePale);
  tag(s,'PUBLISHED p16 · CONTEXT ONLY',0.95,1.82,2.28,C.blue,C.white);
  tx(s,'方法 / 点',0.99,2.28,1.52,0.24,{fontSize:9,bold:true,color:C.muted});
  tx(s,'Top-1',2.66,2.28,0.72,0.24,{fontSize:9,bold:true,color:C.muted,align:'center'});
  tx(s,'GFLOPs',3.44,2.28,0.80,0.24,{fontSize:9,bold:true,color:C.muted,align:'center'});
  tx(s,'初始化 + 训练',4.40,2.28,2.84,0.24,{fontSize:9,bold:true,color:C.muted});
  const pub=[
    ['ToMe r13','79.42','2.71','scratch · 300e default DeiT'],
    ['DTEM r12','79.85','2.91','pretrained · 30e E2E FT'],
    ['MCTF r16','80.10','2.60','pretrained · 30e FT + consistency'],
    ['PiToMe trained','79.80','2.90','pretrained · retrained protocol'],
    ['DiffRate 2.9G','79.83','2.90','pretrained · 3e search + 30e FT'],
    ['PM-ViT keep .6','79.60','3.00','pretrained · 60e soft-distill FT'],
  ];
  pub.forEach((r,i)=>{
    const y=2.62+i*0.54;
    rect(s,0.94,y,6.49,0.43,i%2?C.white:'F4F8FA',0.04,i%2?C.white:'F4F8FA');
    tx(s,r[0],1.02,y+0.04,1.49,0.33,{fontSize:9.8,bold:i<2,color:i===1?C.coral:(i===0?C.blue:C.ink)});
    tx(s,r[1],2.67,y+0.04,0.69,0.33,{fontSize:10.2,bold:true,color:C.ink,align:'center'});
    tx(s,r[2],3.45,y+0.04,0.76,0.33,{fontSize:9.8,color:C.ink,align:'center'});
    tx(s,r[3],4.40,y+0.04,2.78,0.33,{fontSize:8.4,color:C.darkGray});
  });
  tx(s,'这些数字不能与 MergeNet p8 直接作差',1.00,6.02,6.30,0.30,{fontSize:12,bold:true,color:C.coral,align:'center'});

  rect(s,7.96,1.55,4.72,4.93,C.tealPale,0.16,C.tealPale);
  tag(s,'CONTROLLED p8 · CLAIM-BEARING',8.24,1.82,2.46,C.teal,C.white);
  tx(s,'同一 ImageNet-1k 合同',8.26,2.31,4.05,0.32,{fontSize:15,bold:true,color:C.teal});
  const rows=['224² / patch 8 / 784 patches','DeiT-S-scale · scratch · no KD','300 epochs · same batch / seeds / HW','OP-T：matched token trajectory','OP-C：full-model MACs ±3%','Top-1/5 + latency + throughput + VRAM'];
  rows.forEach((t,i)=>dotLine(s,8.27,2.84+i*0.48,3.92,t,i<3?C.teal:C.gold,10.6));
  rect(s,8.26,5.88,4.10,0.42,C.coralPale,0.10,C.coralPale);
  tx(s,'当前：结果列为空，严禁预填 SOTA',8.45,5.96,3.72,0.25,{fontSize:11,bold:true,color:C.coral,align:'center'});
  line(s,7.82,1.64,0,4.75,C.coral,2.2);
  tx(s,'≠',7.61,3.66,0.42,0.42,{fontSize:23,bold:true,color:C.coral,align:'center'});
  addFooter(s,'公开数值逐项转录自原论文：ToMe p16；DTEM p14；MCTF p6；PiToMe p9；DiffRate pp6–7；PM-ViT 官方 README。跨协议数字只作背景。');
}

// 10. Mechanism evidence
{
  const s = pptx.addSlide();
  addHeader(s, '09 · MECHANISM EVIDENCE', 'CIFAR 结果支持“值得测”，不支持“已经 SOTA”', '预注册 R3 在两种结构 × 五种分辨率上持续优于 Global / Flat；但 true-2D sweep 只有一个训练 seed。', 10);
  const stats=[
    ['+1.835 pp','R3 vs Global\n10 / 10 cells',C.teal,C.tealPale],
    ['+0.932 pp','R3 vs Flat ±8\n9 win / 1 tie',C.blue,C.bluePale],
    ['30 / 30','R2–R4 vs Global\nrobust region',C.gold,C.goldPale],
    ['60 / 60','trained routing checks\n0 out-of-radius mass',C.coral,C.coralPale],
  ];
  stats.forEach((m,i)=>callout(s,0.66+i*3.15,1.52,2.93,0.98,m[0],m[1],m[2],m[3]));
  rect(s,0.66,2.73,12.02,3.46,C.white,0.14,C.line);
  imageContained(s,'accuracy_geometry_summary.png',3923,1226,0.84,2.92,11.66,2.99);
  rect(s,0.66,6.36,12.02,0.42,C.coralPale,0.10,C.coralPale);
  tx(s,'边界：2 个 architecture/compression regime × 5 resolutions；single seed descriptive evidence；不是外部 ImageNet 竞争性证据。',0.91,6.43,11.52,0.26,{fontSize:10.8,bold:true,color:C.coral,align:'center'});
  addFooter(s,'本地冻结图：accuracy_geometry_summary.png；正式 sweep：seed 42, epoch-199 EMA；完整 60-run 训练与路由审计见 release docs/assets 与 formal campaign report。');
}

// 11. Readiness & pilot
{
  const s = pptx.addSlide();
  addHeader(s, '10 · READINESS, NOT RESULT', 'ImageNet 证据说明“能稳定跑”，还没说明“能赢”', '工程门和早期轨迹决定是否值得进入 matched study；短 probe 不与 300e 公开终点比较。', 11);
  const gates=[
    ['Completed','4 models × 100 real optimizer updates','forward / backward / optimizer 正常'],
    ['Completed','exact resume gate','optimizer · EMA · scaler 一致恢复'],
    ['Completed','spatial invariant + sparse/dense tests','true-2D 支撑约束可审计'],
    ['Pilot','R3 earlier trajectory','epoch 173 EMA 79.206；未完成、非主结果'],
  ];
  gates.forEach((g,i)=>{
    const x=0.67+i*3.09;
    rect(s,x,1.54,2.87,1.07,i<3?C.tealPale:C.goldPale,0.14,i<3?C.tealPale:C.goldPale);
    statusPill(s,g[0],x+0.16,1.69,0.95);
    tx(s,g[1],x+0.16,2.03,2.53,0.26,{fontSize:10.7,bold:true,color:C.ink});
    tx(s,g[2],x+0.16,2.31,2.53,0.20,{fontSize:8.3,color:C.muted});
  });
  rect(s,0.67,2.83,5.87,3.32,C.white,0.12,C.line);
  imageContained(s,'training_convergence.png',3948,1830,0.79,2.96,5.63,2.94);
  rect(s,6.77,2.83,5.90,3.32,C.white,0.12,C.line);
  imageContained(s,'trained_routing_distance_vs_radius.png',3123,1870,6.90,2.96,5.64,2.94);
  rect(s,0.67,6.35,12.00,0.42,C.goldPale,0.10,C.goldPale);
  tx(s,'30e screen 未形成对比：仅 Global 跑完但终态 step 回执失败，Dense / R3 / Flat 未启动。不从中得出性能结论。',0.94,6.42,11.46,0.26,{fontSize:10.3,bold:true,color:C.coral,align:'center'});
  addFooter(s,'图与 readiness 口径：docs/EXPERIMENTS.md 与 COAUTHOR_32GPU_HANDOFF.zh-CN.md。四个 smoke 只是工程门，不是 accuracy。');
}

// 12. Fair benchmark
{
  const s = pptx.addSlide();
  addHeader(s, '11 · FAIR BENCHMARK', '两条赛道：一个承载 claim，一个校验文献坐标', 'Track A 与 Track B 使用不同初始化/patch/训练语义，结果永不混成同一排行榜。', 12);
  rect(s,0.71,1.55,5.78,4.73,C.tealPale,0.16,C.tealPale);
  tag(s,'TRACK A · CONTROLLED p8',0.99,1.83,2.17,C.teal,C.white);
  statusPill(s,'Planned',5.11,1.83,1.05);
  tx(s,'Claim-bearing',0.99,2.26,3.0,0.37,{fontSize:18,bold:true,color:C.teal});
  const a=[
    ['数据/模型','ImageNet-1k · p8 · DeiT-S scale'],
    ['训练','scratch · no-KD · 300e · same seeds'],
    ['OP-T','392 final patches；attention-token AUC 7068'],
    ['OP-C','完整模型 MACs 与 R3 在 ±3% 内'],
    ['测量','Top-1/5 · p50/p95 · img/s · VRAM'],
    ['统计','3 paired seeds；预注册 go/no-go'],
  ];
  a.forEach((r,i)=>{
    const y=2.78+i*0.48;
    tx(s,r[0],1.00,y,0.92,0.27,{fontSize:9.5,bold:true,color:C.teal});
    tx(s,r[1],2.00,y,3.98,0.27,{fontSize:10.4,bold:i===2||i===3,color:C.ink});
  });

  rect(s,6.82,1.55,5.80,4.73,C.bluePale,0.16,C.bluePale);
  tag(s,'TRACK B · OFFICIAL p16',7.10,1.83,2.17,C.blue,C.white);
  statusPill(s,'Planned',11.24,1.83,1.05);
  tx(s,'Reproduction / context',7.10,2.26,3.7,0.37,{fontSize:18,bold:true,color:C.blue});
  const b=[
    ['目标','复现官方 checkpoint / native recipe'],
    ['方法','DTEM · ToMe · modern comparator'],
    ['作用','验证 adapter 与文献相对位置'],
    ['披露','upstream commit / license / env / hash'],
    ['禁止','不与 p8 数字直接作差或排位'],
    ['输出','official reproduction + mismatch log'],
  ];
  b.forEach((r,i)=>{
    const y=2.78+i*0.48;
    tx(s,r[0],7.11,y,0.92,0.27,{fontSize:9.5,bold:true,color:C.blue});
    tx(s,r[1],8.11,y,3.98,0.27,{fontSize:10.4,bold:i===4,color:i===4?C.coral:C.ink});
  });
  line(s,6.63,1.70,0,4.43,C.coral,2.1);
  tx(s,'≠',6.42,3.69,0.42,0.42,{fontSize:23,bold:true,color:C.coral,align:'center'});
  rect(s,0.71,6.48,11.91,0.34,C.paper2,0.10,C.paper2);
  tx(s,'同一个结论只能由 Track A 产生；Track B 只负责证明“我们确实跑对了别人”。',0.96,6.53,11.42,0.23,{fontSize:11.3,bold:true,color:C.ink,align:'center'});
  addFooter(s,'后续外部对比边界：docs/EXTERNAL_BASELINE_POSITIONING.md；OP-T / OP-C 需同时记录 physical/logical tokens 和实测 latency/throughput/memory。');
}

// 13. Executable roster
{
  const s = pptx.addSlide();
  addHeader(s, '12 · EXECUTABLE ROSTER', '本地可执行不等于已经有论文结果', '每个 baseline 必须经过 provenance → CPU smoke → official reproduction → matched p8 adapter 四道门。', 13);
  const cols=[0.65,2.03,3.52,5.13,6.78,8.52,10.40,12.06];
  const hd=['方法','上游锁定','License','CPU p8 F/B','官方 p16','matched p8','角色'];
  const widths=[1.32,1.42,1.55,1.59,1.68,1.82,1.22];
  hd.forEach((h,i)=>{rect(s,cols[i],1.55,widths[i],0.55,C.ink,0.02,C.ink);tx(s,h,cols[i]+0.03,1.60,widths[i]-0.06,0.44,{fontSize:8.6,bold:true,color:C.white,align:'center'});});
  const rows=[
    ['DTEM','13f20463…','无 LICENSE','Completed','Planned','Planned','直接前身'],
    ['ToMe','af95e4b1…','CC BY-NC 4.0','Completed','Planned','Planned','scratch anchor'],
    ['MCTF','2004da0c…','MIT','Completed','Planned','Planned','strong merge'],
    ['EViT','5ca95a7c…','Apache-2.0','Pilot','Planned','Planned','prune/fuse'],
    ['PiToMe','550b5dee…','CC BY-NC 4.0','Planned','Planned','p8 deferred','modern merge'],
    ['DiffRate','91ae3e37…','无 LICENSE','Planned','Planned','p8 deferred','rate anchor'],
  ];
  rows.forEach((r,ri)=>{
    const y=2.10+ri*0.57;
    const fill=ri%2?C.paper2:C.white;
    r.forEach((v,i)=>{
      rect(s,cols[i],y,widths[i],0.52,fill,0,C.line);
      if(['Completed','Pilot','Planned'].includes(v)) statusPill(s,v,cols[i]+0.18,y+0.12,widths[i]-0.36);
      else tx(s,v,cols[i]+0.05,y+0.045,widths[i]-0.10,0.43,{fontSize:i===6?7.8:8.4,bold:i===0,color:i===0?(ri===0?C.coral:(ri===1?C.blue:C.ink)):C.ink,align:'center'});
    });
  });

  rect(s,0.68,5.70,5.64,0.90,C.tealPale,0.14,C.tealPale);
  statusPill(s,'Completed',0.91,5.91,1.07);
  tx(s,'ToMe / DTEM / MCTF p8 CPU forward + backward',2.12,5.84,3.90,0.31,{fontSize:10.4,bold:true,color:C.ink});
  tx(s,'MCTF exact 785→393 · strict reload · 152 trainable tensor grads',2.12,6.18,3.90,0.23,{fontSize:8.0,color:C.darkGray});
  rect(s,6.57,5.70,6.01,0.90,C.coralPale,0.14,C.coralPale);
  tx(s,'法律 / 语义门',6.83,5.90,1.18,0.28,{fontSize:11,bold:true,color:C.coral});
  tx(s,'DTEM 无 LICENSE：可做本地科研复现，不可把上游源码打包公开。\np8 是 matched adaptation，不能标成官方原始结果。',8.05,5.84,4.24,0.60,{fontSize:9.3,bold:true,color:C.ink,breakLine:true,valign:'top'});
  addFooter(s,'研究侧 adapter 审计：ToMe/DTEM/MCTF full CPU F/B gate 已通过；它们尚未进入本 release 的正式 GPU campaign，均非 accuracy 结果。');
}

// 14. Schedule
{
  const s = pptx.addSlide();
  addHeader(s, '13 · 32-GPU EXECUTION', '32 卡拆成 4 个独立 8-GPU 作业', '保持每个方法的科学 batch 合同；并行提速，而不是把实验改成一个 32-GPU recipe。', 14);
  rect(s,0.68,1.53,12.00,0.70,C.ink,0.14,C.ink);
  tx(s,'GPU 0–7',0.98,1.72,1.45,0.28,{fontSize:12,bold:true,color:C.white,align:'center'});
  tx(s,'GPU 8–15',3.64,1.72,1.45,0.28,{fontSize:12,bold:true,color:C.white,align:'center'});
  tx(s,'GPU 16–23',6.33,1.72,1.45,0.28,{fontSize:12,bold:true,color:C.white,align:'center'});
  tx(s,'GPU 24–31',9.04,1.72,1.45,0.28,{fontSize:12,bold:true,color:C.white,align:'center'});
  tx(s,'4 × world_size=8',10.84,1.72,1.50,0.28,{fontSize:11,bold:true,color:C.gold,align:'center'});

  const stages=[
    {y:2.52,lab:'WAVE 1',time:'seed 42 · 4 jobs',fill:C.tealPale,c:C.teal,jobs:['MergeNet R3','MergeNet Global','Dense DeiT-S/8','Flat ±8']},
    {y:3.52,lab:'WAVE 2',time:'paired seeds · 4 jobs',fill:C.bluePale,c:C.blue,jobs:['R3 seed 43','R3 seed 44','Global seed 43','Global seed 44']},
    {y:4.52,lab:'WAVE 3',time:'dense seeds · 2 jobs',fill:C.goldPale,c:C.gold,jobs:['Dense seed 43','Dense seed 44','epoch-299 gate','外部 baseline 另案']},
  ];
  stages.forEach(st=>{
    rect(s,0.68,st.y,1.82,0.78,st.fill,0.12,st.fill);
    tx(s,st.lab,0.84,st.y+0.13,1.48,0.23,{fontSize:11,bold:true,color:st.c});
    tx(s,st.time,0.84,st.y+0.42,1.48,0.20,{fontSize:9.5,color:C.darkGray});
    st.jobs.forEach((job,j)=>{
      const x=2.70+j*2.47;
      rect(s,x,st.y,2.24,0.78,C.white,0.11,C.line);
      tx(s,job,x+0.10,st.y+0.17,2.04,0.42,{fontSize:10.5,bold:true,color:C.ink,align:'center'});
    });
  });
  line(s,2.50,2.28,0,3.20,C.line,1.2);
  rect(s,0.68,5.70,3.75,0.84,C.goldPale,0.13,C.goldPale);
  tx(s,'≈600 A100-h / 300e run',0.92,5.85,3.26,0.29,{fontSize:15,bold:true,color:C.gold,align:'center'});
  tx(s,'需按学长实际卡型重新标定',0.92,6.18,3.26,0.20,{fontSize:8.8,color:C.muted,align:'center'});
  rect(s,4.66,5.70,3.77,0.84,C.tealPale,0.13,C.tealPale);
  tx(s,'Wave 1 ≈2,400 A100-h',4.92,5.85,3.26,0.29,{fontSize:15,bold:true,color:C.teal,align:'center'});
  tx(s,'理想 3.1d · 对外 4–5d',4.92,6.18,3.26,0.20,{fontSize:8.8,color:C.muted,align:'center'});
  rect(s,8.66,5.70,4.02,0.84,C.coralPale,0.13,C.coralPale);
  tx(s,'10 runs ≈6,000 A100-h',8.92,5.85,3.50,0.29,{fontSize:14,bold:true,color:C.coral,align:'center'});
  tx(s,'理想 9.4d · 对外 10–12d',8.92,6.18,3.50,0.20,{fontSize:8.8,color:C.muted,align:'center'});
  addFooter(s,'唯一执行真源：COAUTHOR_32GPU_HANDOFF.zh-CN.md + scripts/submit_formal_matrix_slurm.sh。每个 run 独立 world_size=8；首 100 steps 后重新校准 ETA。');
}

// 15. Go/no-go
{
  const s = pptx.addSlide();
  addHeader(s, '14 · FOLLOW-UP EXTERNAL GATE', '内部 10-run 完成后，再启动外部 matched study', '本页是后续 DTEM / ToMe / MCTF 对比的预声明门，不是当前 4/4/2 scheduler 的启动条件。', 15);
  rect(s,0.70,1.54,12.00,0.74,C.ink,0.14,C.ink);
  tx(s,'EXPAND 条件：R3 在 matched external baseline 面前非支配，并满足以下至少一条',1.00,1.72,11.41,0.32,{fontSize:15,bold:true,color:C.white,align:'center'});
  const gates=[
    ['ACCURACY-FIRST','≥ +0.30 pp','vs strongest matched external','realized speed 不差于 5%',C.teal,C.tealPale],
    ['SPEED-FIRST','≥ 1.15× throughput','或 latency 至少降低 13%','accuracy 损失 ≤ 0.20 pp',C.blue,C.bluePale],
    ['PARETO-FIRST','3 个预注册点中 ≥2 个','R3 为 non-dominated','同时报告实测 memory',C.gold,C.goldPale],
  ];
  gates.forEach((g,i)=>{
    const x=0.70+i*4.05;
    rect(s,x,2.59,3.78,2.12,g[5],0.16,g[5]);
    tag(s,g[0],x+0.22,2.83,1.67,g[4],C.white);
    tx(s,g[1],x+0.23,3.31,3.30,0.40,{fontSize:21,bold:true,color:g[4],align:'center'});
    tx(s,g[2],x+0.28,3.80,3.20,0.27,{fontSize:10.6,bold:true,color:C.ink,align:'center'});
    tx(s,g[3],x+0.28,4.18,3.20,0.27,{fontSize:10.2,color:C.darkGray,align:'center'});
  });
  rect(s,0.70,5.02,12.00,0.88,C.coralPale,0.15,C.coralPale);
  tag(s,'STOP BROAD-SOTA',0.96,5.28,1.75,C.coral,C.white);
  tx(s,'若 R3 比最强 matched external 差 ≥0.50 pp，且没有 ≥10% speed advantage：停止宽 SOTA 扩展。',2.95,5.22,9.34,0.37,{fontSize:14,bold:true,color:C.coral,align:'center'});
  tx(s,'几何机制论文仍可能成立，但主张必须收窄；负结果照实报告。',2.95,5.61,9.34,0.22,{fontSize:10.2,color:C.ink,align:'center'});
  rect(s,0.70,6.18,12.00,0.50,C.paper2,0.12,C.paper2);
  tx(s,'统计门：paired 3 seeds + 置信区间 + realized-cost audit；单 seed 只能称 promising。',0.98,6.28,11.45,0.29,{fontSize:11.5,bold:true,color:C.ink,align:'center'});
  addFooter(s,'Go/no-go 来自预注册 benchmark protocol；阈值在外部主实验启动前冻结。');
}

// 16. Ask
{
  const s = pptx.addSlide();
  s.background = { color: C.paper };
  tx(s,'MERGENET · DECISION',0.68,0.42,4.2,0.24,{fontSize:10,bold:true,color:C.teal,charSpacing:1.7});
  tx(s,'请求批准：正式 10-run 三波训练',0.68,0.93,8.55,0.58,{fontSize:28,bold:true,color:C.ink});
  tx(s,'用 32 卡快速完成内部因果矩阵，并为后续外部 matched baseline 做决策。',0.70,1.57,10.68,0.38,{fontSize:15,color:C.darkGray});

  const asks=[
    ['01','Wave 1：四个 8-GPU 独立作业','R3 · Global · Dense · Flat，全部 seed 42',C.teal,C.tealPale],
    ['02','epoch-299 artifact gate 后继续','Wave 2 = R3/Global 43–44；Wave 3 = Dense 43–44',C.blue,C.bluePale],
    ['03','外部方法保持独立研究轨','DTEM / ToMe / MCTF 不伪装成本次已就绪任务',C.coral,C.coralPale],
  ];
  asks.forEach((a,i)=>{
    const y=2.27+i*1.12;
    rect(s,0.70,y,8.15,0.90,a[4],0.15,a[4]);
    circle(s,0.95,y+0.19,0.51,a[3],a[0],C.white,10);
    tx(s,a[1],1.69,y+0.12,3.20,0.30,{fontSize:15,bold:true,color:a[3]});
    tx(s,a[2],4.93,y+0.12,3.58,0.49,{fontSize:10.7,bold:true,color:C.ink,align:'right'});
  });

  rect(s,9.28,2.27,3.34,3.14,C.ink,0.18,C.ink);
  tx(s,'今天可以说',9.61,2.62,2.68,0.28,{fontSize:11,bold:true,color:C.gold});
  tx(s,'true-2D routing 有强机制先验，\n项目值得做 matched external study。',9.61,3.02,2.68,0.87,{fontSize:16,bold:true,color:C.white,breakLine:true,valign:'top'});
  line(s,9.61,4.10,2.62,0,'506577',0.8);
  tx(s,'今天不能说',9.61,4.31,2.68,0.28,{fontSize:11,bold:true,color:C.coral});
  tx(s,'“已成为 SOTA”',9.61,4.70,2.68,0.38,{fontSize:20,bold:true,color:C.coral,align:'center'});

  rect(s,0.70,5.95,11.92,0.68,C.goldPale,0.14,C.goldPale);
  tx(s,'交付节奏：T0+2h 速度报告 · T0+4–5d Wave 1 · T0+10–12d 全部 10-run。',0.96,6.11,11.42,0.35,{fontSize:14,bold:true,color:C.ink,align:'center'});
  tx(s,'执行真源：COAUTHOR_32GPU_HANDOFF.zh-CN.md · scripts/submit_formal_matrix_slurm.sh · docs/EXTERNAL_BASELINE_POSITIONING.md',0.70,6.86,11.30,0.20,{fontSize:7.6,color:C.muted});
  tx(s,'16 / 16',12.03,7.20,0.72,0.17,{fontSize:8.5,color:C.muted,align:'right'});
}

async function main() {
  await pptx.writeFile({ fileName: outPath });
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
